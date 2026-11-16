//! Domain packages: small LoRA updates to every matrix of a shared chat model, trained on one domain's
//! conversations while the model itself stays frozen, so a user downloads the model once and then only the
//! packages they need. Several packages can answer together: each gives its next-token distribution and they are
//! mixed by weight.
//!
//! Conversations are JSONL, one `{"messages": [{"role", "content"}, ...]}` per line, written with the model's chat
//! template (`<|im_start|>role\n...<|im_end|>\n`; see `Template`). The loss and
//! every score count only the assistant's replies.
//!
//! A package folder holds `pack.safetensors` (`layers.{i}.{q,k,v,o,gate,up,down}.{a,b}`) and `pack.json`. A
//! published one (`save_q4`, what users download) holds `pack.q4.safetensors` instead: each factor at 4 bits (see
//! `quantise4`), with its shape.
//!
//! A package can also add product-key memory layers (`crate::memory`) beside some layers' FFNs, for facts:
//! `memory.{i}.{query,keys,values,out}` in the same files, and their shape in `pack.json`'s `memory`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::memory::{Background, FactBookInfo, FactBookVars, MemoryInfo, MemoryVars, SparseAdam};
use crate::model::{KvCache, LayerLora, Lora, Masks, Model};
use crate::{Common, Lcg, load_as};

pub const SYSTEM: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

/// The chat template's parts that differ between bases (both use `<|im_start|>role\n...<|im_end|>\n`):
/// SmolLM2-Instruct adds its default system prompt; Qwen3 has none, and starts every reply with an empty
/// thinking block, which is how its template turns thinking off.
pub struct Template {
    pub system: Option<&'static str>,
    pub reply_start: &'static str,
}

impl Template {
    /// Qwen3's when the tokenizer has `<think>`, else SmolLM2's.
    pub fn of(tok: &Tokenizer) -> Self {
        if tok.token_to_id("<think>").is_some() {
            Self { system: None, reply_start: "<think>\n\n</think>\n\n" }
        } else {
            Self { system: Some(SYSTEM), reply_start: "" }
        }
    }
}
/// The frozen model runs in bf16 (half the memory of f32, so 512-token windows fit a 24 GB GPU while training);
/// the packages' own factors stay f32 and are rounded to it on the way in, as QLoRA trains.
const COMPUTE: DType = DType::BF16;
/// The matrices a package can update, in the order its files list them: a Llama layer's seven, then a Qwen3.5
/// DeltaNet's query-key-value, z and output projections and an attention layer's output gate (`Model::lora_shapes`).
const MATRICES: [&str; 11] = ["q", "k", "v", "o", "gate", "up", "down", "qkv", "z", "out", "g"];
/// A block's matrices: a layer's feed-forward part, changed whole (`Package::with_blocks`).
const BLOCK_MATRICES: [&str; 3] = ["gate", "up", "down"];
/// The scale of a whole matrix's change, unless the package says another.
pub const BLOCK_SCALE: f64 = 0.05;

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct Conversation {
    messages: Vec<Message>,
}

/// A conversation as token ids, and which of them the loss counts (the assistant's replies and their end mark).
#[derive(Clone)]
pub struct Chat {
    pub ids: Vec<u32>,
    pub scored: Vec<bool>,
}

/// Reads conversations from `path` and writes each with the chat template, at most `max_len` tokens.
pub fn read_chats(path: &Path, tok: &Tokenizer, max_len: usize, max_n: Option<usize>) -> Result<Vec<Chat>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let enc = |s: &str| -> Result<Vec<u32>> { Ok(tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec()) };
    let tpl = Template::of(tok);
    let mut chats = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()).take(max_n.unwrap_or(usize::MAX)) {
        let c: Conversation = serde_json::from_str(line).with_context(|| format!("a line of {}", path.display()))?;
        let (mut ids, mut scored) = (Vec::new(), Vec::new());
        let mut push = |s: &str, score: bool| -> Result<()> {
            let t = enc(s)?;
            scored.extend(std::iter::repeat_n(score, t.len()));
            ids.extend(t);
            Ok(())
        };
        if let Some(sys) = tpl.system.filter(|_| c.messages.first().is_none_or(|m| m.role != "system")) {
            push(&format!("<|im_start|>system\n{sys}<|im_end|>\n"), false)?;
        }
        for m in &c.messages {
            let assistant = m.role == "assistant";
            push(&format!("<|im_start|>{}\n{}", m.role, if assistant { tpl.reply_start } else { "" }), false)?;
            push(&format!("{}<|im_end|>", m.content), assistant)?;
            push("\n", false)?;
        }
        ids.truncate(max_len);
        scored.truncate(max_len);
        if scored.iter().any(|&s| s) {
            chats.push(Chat { ids, scored });
        }
    }
    if chats.is_empty() {
        bail!("{} has no conversations with an assistant reply", path.display());
    }
    Ok(chats)
}

/// Conversations packed whole into windows of `len` tokens (the rest padded and not scored).
fn pack_windows(chats: &[Chat], len: usize, pad: u32) -> Vec<Chat> {
    let mut out = Vec::new();
    let mut cur = Chat { ids: Vec::new(), scored: Vec::new() };
    for c in chats {
        if !cur.ids.is_empty() && cur.ids.len() + c.ids.len() > len {
            out.push(std::mem::replace(&mut cur, Chat { ids: Vec::new(), scored: Vec::new() }));
        }
        cur.ids.extend(&c.ids);
        cur.scored.extend(&c.scored);
    }
    if !cur.ids.is_empty() {
        out.push(cur);
    }
    for w in &mut out {
        w.scored.resize(len, false);
        w.ids.resize(len, pad);
    }
    out
}

/// A package's LoRA factors per layer and matrix, and its memory layers if it has any, as trainable variables.
pub struct Package {
    pub scale: f64,
    /// `factors[layer][matrix]` = (a `[rank, in]`, b `[out, rank]`).
    pub factors: Vec<Vec<(Var, Var)>>,
    /// Which matrix each of `factors[layer]` updates (in `MATRICES`' order).
    pub names: Vec<Vec<&'static str>>,
    /// Which of `factors[layer]` are whole matrices (a block, `with_blocks`): `b` is the matrix's full change
    /// `[out, in]`, `a` the identity (never trained, never saved), and its scale is `block_scale`.
    pub full: Vec<Vec<bool>>,
    pub block_scale: f64,
    pub memory_info: Option<MemoryInfo>,
    /// One per layer in `memory_info.layers`, in that order.
    pub memory: Vec<MemoryVars>,
    /// Facts written one-shot (`factmem`), if any.
    pub facts: Option<FactBookVars>,
}

impl Package {
    /// A new package for `model`: `a` random, `b` zero, so it starts as no change at all. Rank 0 has no LoRA
    /// factors (a package of memory layers only).
    pub fn new(model: &Model, rank: usize, dev: &Device) -> Result<Self> {
        let (mut factors, mut names) = (Vec::new(), Vec::new());
        for l in (0..model.cfg.num_hidden_layers).filter(|_| rank > 0) {
            let (mut layer, mut named) = (Vec::new(), Vec::new());
            for (name, (out, inp)) in model.lora_shapes(l)? {
                let a = Var::from_tensor(&(Tensor::randn(0f32, 1.0, (rank, inp), dev)? / (inp as f64).sqrt())?)?;
                let b = Var::from_tensor(&Tensor::zeros((out, rank), DType::F32, dev)?)?;
                layer.push((a, b));
                named.push(name);
            }
            factors.push(layer);
            names.push(named);
        }
        // LoRA's alpha / rank with alpha = 2·rank.
        let full = names.iter().map(|n| vec![false; n.len()]).collect();
        Ok(Self { scale: 2.0, factors, names, full, block_scale: BLOCK_SCALE, memory_info: None, memory: Vec::new(), facts: None })
    }

    /// A package whose feed-forward matrices (gate, up, down) in the layers `blocks` are changed whole, the other
    /// matrices at `rank` (0: not at all). A whole matrix's change starts at zero and is scaled by `block_scale`,
    /// so AdamW's step on it is the learning rate times that (a whole matrix wants a far smaller step than a
    /// factor: at 3e-4 and 0.05, 1.5e-5 an element).
    pub fn with_blocks(model: &Model, rank: usize, blocks: &[usize], block_scale: f64, dev: &Device) -> Result<Self> {
        Self::with_blocks_of(model, rank, blocks, false, block_scale, dev)
    }

    /// `with_blocks`, and with `mixer` the layers' mixers' output projections (attention's `o`, a DeltaNet's `out`)
    /// whole too: what a layer added with its outputs zeroed (scripts/add_layer.py) needs to say anything.
    pub fn with_blocks_of(model: &Model, rank: usize, blocks: &[usize], mixer: bool, block_scale: f64, dev: &Device) -> Result<Self> {
        let nl = model.cfg.num_hidden_layers;
        if let Some(l) = blocks.iter().find(|&&l| l >= nl) {
            bail!("no layer {l} to make a block of (the model has {nl})");
        }
        let mut pack = Self::new(model, rank, dev)?;
        if blocks.is_empty() {
            return Ok(pack);
        }
        if rank == 0 {
            (pack.factors, pack.names, pack.full) = ((0..nl).map(|_| Vec::new()).collect(), vec![Vec::new(); nl], vec![Vec::new(); nl]);
        }
        for &l in blocks {
            for (name, (out, inp)) in model.lora_shapes(l)?.into_iter().filter(|(n, _)| BLOCK_MATRICES.contains(n) || (mixer && ["o", "out"].contains(n))) {
                let pair = (Var::from_tensor(&Tensor::eye(inp, DType::F32, dev)?)?, Var::from_tensor(&Tensor::zeros((out, inp), DType::F32, dev)?)?);
                match pack.names[l].iter().position(|n| *n == name) {
                    Some(j) => (pack.factors[l][j], pack.full[l][j]) = (pair, true),
                    None => {
                        pack.factors[l].push(pair);
                        pack.names[l].push(name);
                        pack.full[l].push(true);
                    }
                }
            }
        }
        pack.block_scale = block_scale;
        Ok(pack)
    }

    /// Leaves the package its whole matrices and, of the others, only the matrices named (`MATRICES`' names; "mixer": a layer's attention or DeltaNet
    /// matrices, "ffn": its feed-forward ones), for asking which part of a layer a package needs.
    pub fn keep_only(&mut self, only: &[String]) -> Result<()> {
        let mut names: Vec<&str> = Vec::new();
        for o in only {
            match o.as_str() {
                "mixer" => names.extend(["q", "k", "v", "o", "qkv", "z", "out", "g"]),
                "ffn" => names.extend(BLOCK_MATRICES),
                n if MATRICES.contains(&n) => names.push(MATRICES[MATRICES.iter().position(|m| *m == n).unwrap()]),
                n => bail!("no matrix called {n} (mixer, ffn, or one of {MATRICES:?})"),
            }
        }
        for l in 0..self.names.len() {
            let keep: Vec<bool> = self.names[l].iter().zip(&self.full[l]).map(|(n, &full)| full || names.contains(n)).collect();
            let mut k = keep.iter();
            self.factors[l].retain(|_| *k.next().unwrap());
            let mut k = keep.iter();
            self.names[l].retain(|_| *k.next().unwrap());
            let mut k = keep.iter();
            self.full[l].retain(|_| *k.next().unwrap());
        }
        if self.factors.iter().all(Vec::is_empty) {
            bail!("--only {only:?} leaves the package no matrix");
        }
        Ok(())
    }

    /// The layers with a whole matrix.
    pub fn blocks(&self) -> Vec<usize> {
        self.full.iter().enumerate().filter(|(_, f)| f.iter().any(|&x| x)).map(|(l, _)| l).collect()
    }

    /// Adds a new memory (values zero, so still no change) at each of `info.layers`.
    pub fn add_memory(&mut self, model: &Model, info: &MemoryInfo, dev: &Device) -> Result<()> {
        info.check(model.cfg.num_hidden_layers)?;
        self.memory = info.layers.iter().map(|&l| MemoryVars::new(info, l, model.cfg.hidden_size, dev)).collect::<Result<_>>()?;
        self.memory_info = Some(info.clone());
        Ok(())
    }

    pub fn params(&self) -> usize {
        self.factors.iter().flatten().zip(self.full.iter().flatten()).map(|((a, b), &full)| if full { b.elem_count() } else { a.elem_count() + b.elem_count() }).sum::<usize>()
            + self.memory.iter().map(MemoryVars::params).sum::<usize>()
            + self.fact_tensors().iter().map(|(_, t)| t.elem_count()).sum::<usize>()
    }

    /// Every variable, memory values included.
    pub fn vars(&self) -> Vec<Var> {
        let mut v = self.dense_vars();
        v.extend(self.memory.iter().map(|m| m.values.clone()));
        v
    }

    /// The variables AdamW trains: all but the memory values, which train sparsely.
    pub fn dense_vars(&self) -> Vec<Var> {
        let mut v: Vec<Var> = self.factors.iter().flatten().zip(self.full.iter().flatten()).flat_map(|((a, b), &full)| if full { vec![b.clone()] } else { vec![a.clone(), b.clone()] }).collect();
        v.extend(self.memory.iter().flat_map(MemoryVars::dense_vars));
        v
    }

    /// The masks that apply this package (in `dtype`, the model's).
    pub fn masks(&self, n_layers: usize, dtype: DType) -> Result<Masks> {
        self.masks_traced(n_layers, dtype, false, false)
    }

    /// `masks` with the factors detached from their variables: for positions read only as context while training
    /// (`--long`), so no graph is kept for them and their intermediates are freed as they go.
    pub fn masks_detached(&self, n_layers: usize, dtype: DType) -> Result<Masks> {
        let mut masks = self.masks_traced(n_layers, dtype, false, false)?;
        for lora in masks.lora.iter_mut().flatten() {
            for name in self.names.iter().flatten() {
                if let Some(Some(l)) = lora.slot_mut(name).map(|s| s.as_mut()) {
                    (l.a, l.b) = (l.a.detach(), l.b.detach());
                }
            }
        }
        Ok(masks)
    }

    /// The same, with the memories recording which slots they read if `trace` (see `MemoryVars::take_trace`), and
    /// their output's size if `norms` (`MemoryVars::take_norms`).
    pub fn masks_traced(&self, n_layers: usize, dtype: DType, trace: bool, norms: bool) -> Result<Masks> {
        let mut masks = Masks::none(n_layers);
        if let Some(info) = &self.memory_info {
            for m in &self.memory {
                masks.memory[m.layer] = Some(m.memory(info, dtype, trace, norms)?);
            }
        }
        if let Some(f) = &self.facts {
            masks.facts[f.layer] = Some(f.book(false)?);
        }
        for (l, (layer, names)) in self.factors.iter().zip(&self.names).enumerate() {
            let mut lora = LayerLora::default();
            for ((name, (a, b)), &full) in names.iter().zip(layer).zip(&self.full[l]) {
                let (a, scale) = if full { (a.as_tensor().detach(), self.block_scale) } else { (a.as_tensor().clone(), self.scale) };
                *lora.slot_mut(name).context("a matrix packages don't update")? = Some(Lora { a: a.to_dtype(dtype)?, b: b.as_tensor().to_dtype(dtype)?, scale });
            }
            masks.lora[l] = Some(lora);
        }
        Ok(masks)
    }

    pub fn save(&self, dir: &Path, info: &PackInfo) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut t = HashMap::new();
        for (l, layer) in self.factors.iter().enumerate() {
            for ((m, (a, b)), &full) in self.names[l].iter().zip(layer).zip(&self.full[l]) {
                if !full {
                    t.insert(format!("layers.{l}.{m}.a"), a.as_tensor().copy()?);
                }
                t.insert(format!("layers.{l}.{m}.b"), b.as_tensor().copy()?);
            }
        }
        if !self.blocks().is_empty() {
            t.insert("block_scale".into(), Tensor::new(&[self.block_scale as f32], &Device::Cpu)?);
        }
        for (k, v) in self.memory_tensors() {
            t.insert(k, v.as_tensor().copy()?);
        }
        for (k, v) in self.fact_tensors() {
            t.insert(k, v.copy()?);
        }
        candle_core::safetensors::save(&t, dir.join("pack.safetensors"))?;
        std::fs::write(dir.join("pack.json"), serde_json::to_string_pretty(info)?)?;
        Ok(())
    }

    /// Writes the package as it is published: `pack.json`, and every factor at 4 bits in `pack.q4.safetensors`
    /// (`<name>` the packed weights, U8; `<name>.scale` the group scales, F16; `<name>.shape`, U32).
    pub fn save_q4(&self, dir: &Path, info: &PackInfo) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut t = HashMap::new();
        let mut named = Vec::new();
        for (l, layer) in self.factors.iter().enumerate() {
            for ((m, (a, b)), &full) in self.names[l].iter().zip(layer).zip(&self.full[l]) {
                if !full {
                    named.push((format!("layers.{l}.{m}.a"), a));
                }
                named.push((format!("layers.{l}.{m}.b"), b));
            }
        }
        if !self.blocks().is_empty() {
            t.insert("block_scale".into(), Tensor::new(&[self.block_scale as f32], &Device::Cpu)?);
        }
        let named: Vec<(String, &Tensor)> = named.into_iter().chain(self.memory_tensors()).map(|(k, v)| (k, v.as_tensor())).collect();
        // A fact book decides by cosine, which 4-bit keys would move by a few hundredths: keys and edits at f16,
        // limits as they are.
        for (k, v) in self.fact_tensors() {
            let v = v.to_device(&Device::Cpu)?;
            t.insert(k.clone(), if k.ends_with(".limits") { v } else { v.to_dtype(DType::F16)? });
        }
        for (k, v) in named {
            let shape: Vec<u32> = v.dims().iter().map(|&d| d as u32).collect();
            let (q, scales) = quantise4(&v.flatten_all()?.to_vec1::<f32>()?);
            t.insert(format!("{k}.scale"), Tensor::from_vec(scales.clone(), scales.len(), &Device::Cpu)?);
            t.insert(format!("{k}.shape"), Tensor::new(shape.as_slice(), &Device::Cpu)?);
            t.insert(k, Tensor::from_vec(q.clone(), q.len(), &Device::Cpu)?);
        }
        candle_core::safetensors::save(&t, dir.join("pack.q4.safetensors"))?;
        std::fs::write(dir.join("pack.json"), serde_json::to_string_pretty(info)?)?;
        Ok(())
    }

    /// Loads a package folder, trained (`pack.safetensors`) or published (`pack.q4.safetensors`).
    pub fn load(dir: &Path, dev: &Device) -> Result<(Self, PackInfo)> {
        let info: PackInfo = serde_json::from_slice(&std::fs::read(dir.join("pack.json")).with_context(|| format!("{} isn't a package", dir.display()))?)?;
        let q4 = !dir.join("pack.safetensors").is_file() && dir.join("pack.q4.safetensors").is_file();
        let t = candle_core::safetensors::load(dir.join(if q4 { "pack.q4.safetensors" } else { "pack.safetensors" }), &Device::Cpu)?;
        let tensor = |k: &str| t.get(k).with_context(|| format!("{} has no {k}", dir.display()));
        let get = |k: String| -> Result<Var> {
            let x = if q4 {
                let shape: Vec<usize> = tensor(&format!("{k}.shape"))?.to_vec1::<u32>()?.into_iter().map(|d| d as usize).collect();
                let scales = tensor(&format!("{k}.scale"))?.to_vec1::<half::f16>()?;
                let n = shape.iter().product();
                Tensor::from_vec(dequantise4(&tensor(&k)?.to_vec1::<u8>()?, &scales, n), shape, dev)?
            } else {
                tensor(&k)?.to_dtype(DType::F32)?.to_device(dev)?
            };
            Ok(Var::from_tensor(&x)?)
        };
        // Each layer's matrices are the ones its file has (a Llama layer's seven; a Qwen3.5 layer's by its kind).
        // A whole matrix (a block) has no `a` in the file: the identity.
        let blocks = t.contains_key("block_scale");
        let names: Vec<Vec<&'static str>> = (0..info.layers).filter(|_| info.rank > 0 || blocks).map(|l| MATRICES.iter().copied().filter(|m| t.contains_key(&format!("layers.{l}.{m}.b"))).collect()).collect();
        let full: Vec<Vec<bool>> = names.iter().enumerate().map(|(l, ms)| ms.iter().map(|m| !t.contains_key(&format!("layers.{l}.{m}.a"))).collect()).collect();
        let factors = names
            .iter()
            .enumerate()
            .map(|(l, ms)| {
                ms.iter()
                    .zip(&full[l])
                    .map(|(m, &whole)| {
                        let b = get(format!("layers.{l}.{m}.b"))?;
                        let a = if whole { Var::from_tensor(&Tensor::eye(b.dim(1)?, DType::F32, dev)?)? } else { get(format!("layers.{l}.{m}.a"))? };
                        Ok((a, b))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let block_scale = match t.get("block_scale") {
            Some(x) => x.to_dtype(DType::F32)?.to_vec1::<f32>()?[0] as f64,
            None => BLOCK_SCALE,
        };
        let mut memory = Vec::new();
        for &l in info.memory.iter().flat_map(|m| &m.layers) {
            let k = |p: &str| format!("memory.{l}.{p}");
            let out = if t.contains_key(&k("out")) { Some(get(k("out"))?) } else { None };
            memory.push(MemoryVars { layer: l, query: get(k("query"))?, keys: get(k("keys"))?, values: get(k("values"))?, out, trace: Default::default(), norms: Default::default() });
        }
        let facts = match &info.facts {
            Some(fi) => {
                let mut f = FactBookVars::new(fi.layer, fi.threshold);
                if fi.facts > 0 {
                    // Stored unrounded in both files (f16 in the published one).
                    let raw = |k: String| -> Result<Tensor> { Ok(tensor(&k)?.to_dtype(DType::F32)?.to_device(dev)?) };
                    (f.keys, f.values) = (Some(raw(format!("facts.{}.keys", fi.layer))?), Some(raw(format!("facts.{}.values", fi.layer))?));
                    // Books written before facts had limits of their own: the threshold alone.
                    let limits = format!("facts.{}.limits", fi.layer);
                    f.limits = Some(if t.contains_key(&limits) { tensor(&limits)?.to_dtype(DType::F32)?.to_device(dev)? } else { Tensor::zeros(fi.facts, DType::F32, dev)? });
                }
                Some(f)
            }
            None => None,
        };
        Ok((Self { scale: info.scale, factors, names, full, block_scale, memory_info: info.memory.clone(), memory, facts }, info))
    }

    /// The fact book's tensors with their names in the package's files (none while it is empty).
    fn fact_tensors(&self) -> Vec<(String, &Tensor)> {
        match &self.facts {
            Some(FactBookVars { layer, keys: Some(k), values: Some(v), limits: Some(l), .. }) => {
                vec![(format!("facts.{layer}.keys"), k), (format!("facts.{layer}.values"), v), (format!("facts.{layer}.limits"), l)]
            }
            _ => Vec::new(),
        }
    }

    /// The memories' tensors with their names in the package's files.
    fn memory_tensors(&self) -> Vec<(String, &Var)> {
        let mut v = Vec::new();
        for m in &self.memory {
            let l = m.layer;
            v.extend([(format!("memory.{l}.query"), &m.query), (format!("memory.{l}.keys"), &m.keys), (format!("memory.{l}.values"), &m.values)]);
            v.extend(m.out.as_ref().map(|o| (format!("memory.{l}.out"), o)));
        }
        v
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct PackInfo {
    pub domain: String,
    pub base: String,
    pub layers: usize,
    pub rank: usize,
    pub scale: f64,
    pub params: usize,
    /// Bytes at 4 bits (with an f16 scale per 32), as it would be streamed.
    pub bytes_4bit: usize,
    pub train_tokens: usize,
    pub steps: usize,
    /// Assistant-token perplexity on the held-out conversations' test half: the base alone and with the package.
    pub base_ppl: f64,
    pub ppl: f64,
    /// The base was rounded to this many bits while training (and for `base_ppl` and `ppl`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_bits: Option<usize>,
    /// The model whose distribution it learned from, and the plain text it read besides conversations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Its memory layers' shape, if it has any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryInfo>,
    /// Its fact book's layer, threshold and size, if it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facts: Option<FactBookInfo>,
}

/// Mean negative log-likelihood per scored token of each window, and the token count, for logits `[b, t, V]`.
pub(crate) fn masked_nll(logits: &Tensor, ids: &Tensor, scored: &Tensor) -> Result<(Tensor, Tensor)> {
    let t = ids.dim(1)?;
    let logp = candle_nn::ops::log_softmax(&logits.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?.contiguous()?;
    let targets = ids.narrow(1, 1, t - 1)?.contiguous()?.unsqueeze(2)?;
    let nll = logp.gather(&targets, 2)?.squeeze(2)?.neg()?;
    let w = scored.narrow(1, 1, t - 1)?;
    Ok(((nll * &w)?.sum_all()?, w.sum_all()?))
}

/// Log-probabilities of each scored next token of `chat` under `masks` (one entry per scored token).
pub fn token_logps(model: &Model, masks: &Masks, chat: &Chat) -> Result<Vec<f32>> {
    let dev = &model.device;
    let ids = Tensor::new(chat.ids.as_slice(), dev)?.unsqueeze(0)?;
    let logits = model.forward(&ids, masks, None)?.squeeze(0)?;
    let t = chat.ids.len();
    let logp = candle_nn::ops::log_softmax(&logits.narrow(0, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
    let targets = Tensor::new(&chat.ids[1..], dev)?.unsqueeze(1)?;
    let lp = logp.gather(&targets, 1)?.squeeze(1)?.to_vec1::<f32>()?;
    Ok(lp.into_iter().zip(&chat.scored[1..]).filter(|(_, s)| **s).map(|(l, _)| l).collect())
}

/// Assistant-token perplexity of `chats` under `masks`.
pub fn perplexity(model: &Model, masks: &Masks, chats: &[Chat]) -> Result<f64> {
    let (mut nll, mut n) = (0f64, 0usize);
    for c in chats {
        let lp = token_logps(model, masks, c)?;
        nll -= lp.iter().map(|&x| x as f64).sum::<f64>();
        n += lp.len();
    }
    Ok((nll / n.max(1) as f64).exp())
}

/// Progress of `train`.
pub enum Event {
    Status(String),
    Started { trainable: usize, windows: usize, base: f64 },
    /// Smoothed training loss.
    Step { step: usize, loss: f32 },
    /// Validation perplexity, and whether it is the best so far (kept).
    Eval { step: usize, ppl: f64, saved: bool },
}

pub struct TrainSettings {
    pub common: Common,
    pub domain: String,
    pub data: PathBuf,
    pub rank: usize,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub eval_every: usize,
    pub out: PathBuf,
    /// Train against the base with its layers rounded to this many bits (4: as the browser chat runs it, see
    /// `rounded_base`), so the package learns to make up for the rounding too.
    pub base_bits: Option<usize>,
    /// Conversations longer than a window (`seq_len`) trained in pieces of `seq_len`, each reading the pieces before
    /// it as context only (no gradient goes back into them), up to this many tokens in all; 0: cut at `seq_len`.
    pub long: usize,
    /// Learn from this model's next-token distribution (it must share the base's tokenizer, e.g.
    /// SmolLM2-1.7B-Instruct for the 360M) instead of from the training text's tokens alone.
    pub teacher: Option<String>,
    /// Weight of the teacher's distribution in the loss; the rest is plain next-token cross-entropy.
    pub kd: f64,
    /// Plain text to learn from too (documents separated by blank lines, every token counted), e.g.
    /// `data/knowledge/<domain>.txt`, as this share of the windows.
    pub text: Option<PathBuf>,
    pub text_share: f64,
    /// Also save the weights as they are every this many steps, into `<out>-step<N>` (0: never).
    pub save_every: usize,
    /// Memory layers to add, and how to train them.
    pub memory: Option<MemorySettings>,
    /// Qwen3.5: keep only each layer's input in a step's forward pass and run the layer again in the backward pass
    /// (`Model::backward_checkpointed`): one layer's intermediates at a time, for a third more work a step.
    pub recompute: bool,
    /// Weight of a joint-embedding term beside the next-token loss (0: none; after LLM-JEPA, arXiv 2509.14252): a step
    /// also reads one request alone and one of the replies the data has for it alone, and pulls what a small head
    /// (trained with the package, then thrown away) makes of the model's state where the reply would start toward the
    /// frozen base's mean state over that reply (1 - their cosine, each side less a fixed mean).
    pub jepa: f64,
    /// The most tokens of a reply that term reads; a request may have what is left of `seq_len`.
    pub jepa_len: usize,
    /// The term on every this-many-th step.
    pub jepa_every: usize,
    /// The layer whose output both states are read from.
    pub jepa_layer: usize,
    /// What the order of the windows and the package's starting factors are drawn from (29: as every package so far).
    pub seed: u64,
    /// Only requests the data answers at least this many times take part: with 2, a request's target is any of
    /// several programs written for it, so what they share and not one's wording.
    pub jepa_min: usize,
    /// The term as a contrast (`scripts/jepa_pairs.py`'s file: a request with programs written for it that work and
    /// that fail): the request's state is brought to the working ones' and away from the failing ones' and others'.
    pub jepa_pairs: Option<PathBuf>,
    /// The most tokens of a program read for the contrast's targets.
    pub jepa_code_len: usize,
    /// Layers whose feed-forward matrices the package changes whole (`Package::with_blocks`), and that change's scale.
    pub blocks: Vec<usize>,
    pub block_scale: f64,
    /// A copy saved on the way (`save_every`: `<out>-step<N>`) to go on from: its weights, the schedule from its
    /// step, the optimiser afresh behind a short warm-up, and the term's head if the copy has one.
    pub resume: Option<PathBuf>,
    /// Only these matrices get the package's update (`Package::keep_only`); empty: all.
    pub only: Vec<String>,
    /// The blocks' mixers' output projections whole too (`Package::with_blocks_of`).
    pub block_mixer: bool,
}

/// A conversation's two views for the joint-embedding term: everything up to where its first reply starts (the
/// reply's opening included, which stands for LLM-JEPA's predictor tokens), and that reply alone, cut at `code_cap`.
/// None for a request longer than `text_cap` or a reply too short to say anything.
fn views(c: &Chat, text_cap: usize, code_cap: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let first = c.scored.iter().position(|&x| x)?;
    let end = c.scored[first..].iter().position(|&x| !x).map_or(c.ids.len(), |n| first + n);
    (first >= 4 && first <= text_cap && end - first >= 16).then(|| (c.ids[..first].to_vec(), c.ids[first..end.min(first + code_cap)].to_vec()))
}

/// The head of the joint-embedding term: `x + w2 · gelu(w1 · x + b1)`, starting as no change.
struct ViewHead {
    w1: Var,
    b1: Var,
    w2: Var,
}

impl ViewHead {
    fn new(hidden: usize, dev: &Device) -> candle_core::Result<Self> {
        let mid = 256.min(hidden);
        Ok(Self { w1: Var::randn(0f32, 0.02, (mid, hidden), dev)?, b1: Var::zeros(mid, DType::F32, dev)?, w2: Var::zeros((hidden, mid), DType::F32, dev)? })
    }

    fn vars(&self) -> Vec<Var> {
        vec![self.w1.clone(), self.b1.clone(), self.w2.clone()]
    }

    /// For one state `[hidden]` or several `[n, hidden]`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if x.rank() == 1 {
            return self.forward(&x.unsqueeze(0)?)?.squeeze(0);
        }
        let mid = x.matmul(&self.w1.t()?)?.broadcast_add(self.b1.as_tensor())?.gelu()?;
        x + mid.matmul(&self.w2.t()?)?
    }
}

/// Layer `layer`'s output over `ids` read alone under `masks`, each position scaled to unit root-mean-square
/// (`[t, hidden]`, f32).
fn view_state(model: &Model, masks: &Masks, ids: &[u32], layer: usize) -> candle_core::Result<Tensor> {
    let h = model.forward_upto(&Tensor::new(ids, &model.device)?.unsqueeze(0)?, masks, layer)?.squeeze(0)?.to_dtype(DType::F32)?;
    h.broadcast_div(&(h.sqr()?.mean_keepdim(1)? + 1e-6)?.sqrt()?)
}

/// The state at a request's last token under `masks`, and the frozen base's (`base`) mean state over a reply read
/// alone, which gets no gradient (both `[hidden]`).
fn view_states(model: &Model, masks: &Masks, base: &Masks, text: &[u32], code: &[u32], layer: usize) -> candle_core::Result<(Tensor, Tensor)> {
    Ok((view_state(model, masks, text, layer)?.narrow(0, text.len() - 1, 1)?.squeeze(0)?, view_state(model, base, code, layer)?.mean(0)?.detach()))
}

fn cosine(a: &Tensor, b: &Tensor) -> candle_core::Result<Tensor> {
    (a * b)?.sum_all()? / (a.sqr()?.sum_all()?.sqrt()? * b.sqr()?.sum_all()?.sqrt()?)?
}

/// Over `pairs` (a request and one of its replies): the mean cosine of what `head` makes of a request's state with
/// that reply's state and with the next pair's, each side less `centre`'s means (or, without one, its mean over these
/// pairs, which is returned): whether the term tells a request's replies from another's.
fn view_gap(model: &Model, masks: &Masks, base: &Masks, head: &ViewHead, pairs: &[(&[u32], &[u32])], layer: usize, centre: Option<&(Tensor, Tensor)>) -> Result<(f64, f64, (Tensor, Tensor))> {
    let n = pairs.len();
    let states = pairs.iter().map(|(t, c)| view_states(model, masks, base, t, c, layer)).collect::<candle_core::Result<Vec<_>>>()?;
    let mean = |side: Vec<Tensor>| Tensor::stack(&side, 0)?.mean(0)?.detach().copy();
    let (ma, mb) = match centre {
        Some(c) => c.clone(),
        None => (mean(states.iter().map(|s| s.0.clone()).collect())?, mean(states.iter().map(|s| s.1.clone()).collect())?),
    };
    let (mut own, mut other) = (0f64, 0f64);
    for i in 0..n {
        let a = head.forward(&(&states[i].0 - &ma)?)?;
        own += cosine(&a, &(&states[i].1 - &mb)?)?.to_scalar::<f32>()? as f64;
        other += cosine(&a, &(&states[(i + 1) % n].1 - &mb)?)?.to_scalar::<f32>()? as f64;
    }
    drop(states);
    // Its blocks are other shapes than a step's: handed back, so the pool isn't fragmented when the steps go on.
    crate::trim_gpu_pool(&model.device);
    Ok((own / n.max(1) as f64, other / n.max(1) as f64, (ma, mb)))
}

/// The joint-embedding term as a contrast: requests, each with the rows of `bank` that are programs written for it
/// that work and that fail; `bank` holds the frozen base's mean state over every program, less their mean and of
/// unit length; `ma` is the mean of the base's request states.
struct Contrast {
    groups: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)>,
    held: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)>,
    bank: Tensor,
    ma: Tensor,
}

const CONTRAST_TEMPERATURE: f64 = 0.1;

fn unit_rows(x: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_div(&(x.sqr()?.sum_keepdim(1)? + 1e-12)?.sqrt()?)
}

impl Contrast {
    /// Reads `path` ({question, good: [..], bad: [..]} a line), the last 48 requests held out.
    fn read(path: &Path, tok: &Tokenizer, model: &Model, none: &Masks, layer: usize, text_cap: usize, code_len: usize, on: &mut dyn FnMut(String)) -> Result<Self> {
        let enc = |t: &str| -> Result<Vec<u32>> { Ok(tok.encode(t, false).map_err(anyhow::Error::msg)?.get_ids().to_vec()) };
        let tpl = Template::of(tok);
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut groups = Vec::new();
        let mut bank = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let mut ids = enc(&format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}", v["question"].as_str().unwrap_or(""), tpl.reply_start))?;
            let keep = ids.len().saturating_sub(text_cap);
            ids.drain(..keep);
            let mut rows = |key: &str| -> Result<Vec<u32>> {
                let mut at = Vec::new();
                for a in v[key].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
                    let mut code = enc(&format!("{}<|im_end|>", a.as_str().unwrap_or("")))?;
                    code.truncate(code_len);
                    at.push(bank.len() as u32);
                    bank.push(view_state(model, none, &code, layer)?.mean(0)?.detach());
                    if bank.len() % 500 == 0 {
                        on(format!("  {} programs read for the contrast", bank.len()));
                    }
                }
                Ok(at)
            };
            let (good, bad) = (rows("good")?, rows("bad")?);
            if !good.is_empty() && !bad.is_empty() {
                groups.push((ids, good, bad));
            }
        }
        if groups.len() < 100 {
            bail!("--jepa-pairs: only {} requests have a program that works and one that fails", groups.len());
        }
        let bank = Tensor::stack(&bank, 0)?;
        let bank = unit_rows(&bank.broadcast_sub(&bank.mean_keepdim(0)?)?)?.detach();
        let some = groups.iter().take(256).map(|g| view_state(model, none, &g.0, layer)?.narrow(0, g.0.len() - 1, 1)?.affine(1.0, 0.0)?.detach().squeeze(0)).collect::<candle_core::Result<Vec<_>>>()?;
        let ma = Tensor::stack(&some, 0)?.mean_keepdim(0)?.detach();
        let held = groups.split_off(groups.len() - 48);
        Ok(Self { groups, held, bank, ma })
    }

    /// One request's loss (the working programs' share of the softmax over them, the failing ones and `others`, as
    /// minus its log), and its highest cosine with a working and with a failing program.
    fn loss(&self, model: &Model, masks: &Masks, head: &ViewHead, g: &(Vec<u32>, Vec<u32>, Vec<u32>), others: &[u32], layer: usize) -> candle_core::Result<(Tensor, f32, f32)> {
        let a = view_state(model, masks, &g.0, layer)?.narrow(0, g.0.len() - 1, 1)?;
        let x = unit_rows(&head.forward(&a.broadcast_sub(&self.ma)?)?)?;
        let idx: Vec<u32> = g.1.iter().chain(&g.2).chain(others).copied().collect();
        let cos = self.bank.index_select(&Tensor::new(idx.as_slice(), &model.device)?, 0)?.matmul(&x.t()?)?.squeeze(1)?;
        let e = (&cos / CONTRAST_TEMPERATURE)?.exp()?;
        let loss = (e.sum_all()?.log()? - e.narrow(0, 0, g.1.len())?.sum_all()?.log()?)?;
        let c = cos.detach().to_vec1::<f32>()?;
        let best = |r: std::ops::Range<usize>| c[r].iter().copied().fold(f32::MIN, f32::max);
        Ok((loss, best(0..g.1.len()), best(g.1.len()..g.1.len() + g.2.len())))
    }

    /// Over the held-out requests: how often the best working program is nearer than the best failing one, and the
    /// two's mean cosines.
    fn held_out(&self, model: &Model, masks: &Masks, head: &ViewHead, layer: usize) -> Result<(f64, f64, f64)> {
        let (mut right, mut good, mut bad) = (0f64, 0f64, 0f64);
        for g in &self.held {
            let (_, a, b) = self.loss(model, masks, head, g, &[], layer)?;
            right += if a > b { 1.0 } else if a == b { 0.5 } else { 0.0 };
            good += a as f64;
            bad += b as f64;
        }
        crate::trim_gpu_pool(&model.device);
        let n = self.held.len().max(1) as f64;
        Ok((right / n, good / n, bad / n))
    }
}

/// `chats`' requests of at most `text_cap` tokens, each with the replies the data has for it (cut at `code_cap`), those
/// with at least `min` of them, in the data's order.
fn view_groups(chats: &[Chat], text_cap: usize, code_cap: usize, min: usize) -> Vec<(Vec<u32>, Vec<Vec<u32>>)> {
    let mut groups: Vec<(Vec<u32>, Vec<Vec<u32>>)> = Vec::new();
    let mut at = std::collections::HashMap::<Vec<u32>, usize>::new();
    for (text, code) in chats.iter().filter_map(|c| views(c, text_cap, code_cap)) {
        let i = *at.entry(text.clone()).or_insert_with(|| {
            groups.push((text, Vec::new()));
            groups.len() - 1
        });
        groups[i].1.push(code);
    }
    groups.retain(|g| g.1.len() >= min.max(1));
    groups
}

/// What `view_probe` reads and writes.
pub struct ProbeSettings {
    pub common: Common,
    /// Folder with train.jsonl, whose requests with several replies the head learns from (the last 48 held out).
    pub data: PathBuf,
    /// The package the requests' states are read under (none: the base alone). Replies are always read by the base.
    pub pack: Option<PathBuf>,
    pub layer: usize,
    pub len: usize,
    pub min: usize,
    pub steps: usize,
    /// Answers to score (`pack-answer`'s {question, answer}), and where each one's cosine goes.
    pub answers: Vec<PathBuf>,
    pub out: Option<PathBuf>,
}

/// How much a model already knows, where a reply would start, of what the reply will be: only the joint-embedding
/// term's head is trained (the model, and the package if one is given, frozen) to bring a request's state at `layer`
/// to the frozen base's mean state over a program written for it; then, on requests held out, the cosine with their
/// own programs and with others', and how often a program's best-matching request is its own. With `answers`, each
/// answer's cosine with what the head makes of its question's state (the head as a judge of candidates).
pub fn view_probe(s: &ProbeSettings, on: &mut dyn FnMut(String)) -> Result<()> {
    let (model, tok) = load_as(&s.common, Some(COMPUTE))?;
    let dev = model.device.clone();
    let nl = model.cfg.num_hidden_layers;
    let none = rounded_base(&model)?;
    let masks = match &s.pack {
        Some(dir) => {
            let mut m = load_masks(&model, dir)?;
            (m.attn, m.mlp) = (none.attn.clone(), none.mlp.clone());
            m
        }
        None => rounded_base(&model)?,
    };
    let _ = nl;
    let seq = s.common.seq_len;
    let text_cap = seq.saturating_sub(s.len);
    let train = read_chats(&s.data.join("train.jsonl"), &tok, 2048.max(seq), None)?;
    let mut groups = view_groups(&train, text_cap, s.len, s.min);
    if groups.len() < 100 {
        bail!("only {} requests of at most {text_cap} tokens have {} replies or more", groups.len(), s.min);
    }
    let held = groups.split_off(groups.len() - 48);
    on(format!("{} requests with {} replies or more ({} replies), 48 more held out; states at layer {}{}", groups.len(), s.min, groups.iter().map(|g| g.1.len()).sum::<usize>(), s.layer, s.pack.as_ref().map_or(String::new(), |p| format!(", requests read under {}", p.display()))));
    let request = |ids: &[u32]| -> candle_core::Result<Tensor> { view_state(&model, &masks, ids, s.layer)?.narrow(0, ids.len() - 1, 1)?.squeeze(0)?.detach().copy() };
    let reply = |ids: &[u32]| -> candle_core::Result<Tensor> { view_state(&model, &none, ids, s.layer)?.mean(0)?.detach().copy() };
    // Every state once: [requests, hidden], and every reply's with its request's row.
    let read = |groups: &[(Vec<u32>, Vec<Vec<u32>>)]| -> candle_core::Result<(Tensor, Tensor, Vec<u32>)> {
        let a = Tensor::stack(&groups.iter().map(|g| request(&g.0)).collect::<candle_core::Result<Vec<_>>>()?, 0)?;
        let mut owner = Vec::new();
        let mut b = Vec::new();
        for (i, g) in groups.iter().enumerate() {
            for c in &g.1 {
                b.push(reply(c)?);
                owner.push(i as u32);
            }
        }
        Ok((a, Tensor::stack(&b, 0)?, owner))
    };
    let (a, b, owner) = read(&groups)?;
    let (ha, hb, howner) = read(&held)?;
    let (ma, mb) = (a.mean_keepdim(0)?, b.mean_keepdim(0)?);
    let (a, b, ha, hb) = (a.broadcast_sub(&ma)?, b.broadcast_sub(&mb)?, ha.broadcast_sub(&ma)?, hb.broadcast_sub(&mb)?);
    let unit = |x: &Tensor| x.broadcast_div(&(x.sqr()?.sum_keepdim(1)? + 1e-12)?.sqrt()?);
    // Held-out requests against held-out replies: mean cosine with their own and with the others', and how often a
    // reply's best request is its own.
    let score = |head: &ViewHead| -> candle_core::Result<(f64, f64, f64)> {
        let sim = unit(&head.forward(&ha)?)?.matmul(&unit(&hb)?.t()?)?.to_vec2::<f32>()?;
        let (mut own, mut other, mut n_other, mut right) = (0f64, 0f64, 0usize, 0usize);
        for (r, &g) in howner.iter().enumerate() {
            let best = (0..sim.len()).max_by(|&x, &y| sim[x][r].total_cmp(&sim[y][r])).unwrap();
            right += (best == g as usize) as usize;
            for (q, row) in sim.iter().enumerate() {
                if q == g as usize {
                    own += row[r] as f64;
                } else {
                    other += row[r] as f64;
                    n_other += 1;
                }
            }
        }
        let n = howner.len() as f64;
        Ok((own / n, other / n_other.max(1) as f64, right as f64 / n))
    };
    let head = ViewHead::new(model.cfg.hidden_size, &dev)?;
    let (own, other, right) = score(&head)?;
    on(format!("before any training: cosine of a held-out request with its own programs {own:.4}, with others' {other:.4}; a program's best request is its own {:.1}% of the time (chance {:.1}%)", 100.0 * right, 100.0 / held.len() as f64));
    let mut opt = AdamW::new(head.vars(), ParamsAdamW { lr: 1e-3, weight_decay: 0.0, ..Default::default() })?;
    let mut rng = Lcg(31);
    let n = owner.len();
    for step in 1..=s.steps {
        let pick: Vec<u32> = (0..64).map(|_| ((rng.next() * n as f32) as usize % n) as u32).collect();
        let rows = Tensor::new(pick.as_slice(), &dev)?;
        let reqs = Tensor::new(pick.iter().map(|&r| owner[r as usize]).collect::<Vec<_>>().as_slice(), &dev)?;
        let (x, y) = (unit(&head.forward(&a.index_select(&reqs, 0)?)?)?, unit(&b.index_select(&rows, 0)?)?);
        let loss = ((x * y)?.sum(1)?.mean(0)?.affine(-1.0, 1.0))?;
        opt.backward_step(&loss)?;
        if step % 500 == 0 || step == s.steps {
            let (own, other, right) = score(&head)?;
            on(format!("head step {step}: 1 - cosine {:.4} in training; held out: own {own:.4}, others' {other:.4}, best request its own {:.1}%", loss.to_scalar::<f32>()?, 100.0 * right));
        }
    }
    if let Some(out) = &s.out {
        let enc = |t: &str| -> Result<Vec<u32>> { Ok(tok.encode(t, false).map_err(anyhow::Error::msg)?.get_ids().to_vec()) };
        let tpl = Template::of(&tok);
        let mut lines = Vec::new();
        for f in &s.answers {
            let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
            for (i, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
                let v: serde_json::Value = serde_json::from_str(line)?;
                let (q, ans) = (v["question"].as_str().unwrap_or(""), v["answer"].as_str().unwrap_or(""));
                let mut text = enc(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{}", tpl.reply_start))?;
                let keep = text.len().saturating_sub(text_cap);
                text.drain(..keep);
                let mut code = enc(&format!("{ans}<|im_end|>"))?;
                code.truncate(s.len);
                let x = unit(&head.forward(&request(&text)?.unsqueeze(0)?.broadcast_sub(&ma)?)?)?;
                let y = unit(&reply(&code)?.unsqueeze(0)?.broadcast_sub(&mb)?)?;
                let cos = (x * y)?.sum_all()?.to_scalar::<f32>()?;
                lines.push(serde_json::json!({ "file": f, "n": i, "question": q, "cosine": cos }).to_string());
            }
        }
        std::fs::write(out, lines.join("\n") + "\n")?;
        on(format!("{} answers' cosines in {}", lines.len(), out.display()));
    }
    Ok(())
}

/// The frozen base's states of whole programs, for asking outside whether a state says a program works: for each
/// conversation ({messages}) or answer ({question, answer}) of `files`, the reply read alone up to `len` tokens, its
/// mean state and its last token's at each of `layers`, as `mean<layer>` and `last<layer>` (`[rows, hidden]`, in the
/// files' order) in `out`.
pub fn view_dump(common: &Common, files: &[PathBuf], layers: &[usize], len: usize, out: &Path, on: &mut dyn FnMut(String)) -> Result<()> {
    let (model, tok) = load_as(common, Some(COMPUTE))?;
    let none = rounded_base(&model)?;
    let mut rows: Vec<Vec<u32>> = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let ans = match v["answer"].as_str() {
                Some(a) => a,
                None => v["messages"].as_array().and_then(|m| m.iter().rev().find(|m| m["role"] == "assistant")).and_then(|m| m["content"].as_str()).unwrap_or(""),
            };
            let mut ids = tok.encode(format!("{ans}<|im_end|>"), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
            ids.truncate(len);
            rows.push(ids);
        }
    }
    let top = layers.iter().copied().max().unwrap_or(0);
    let mut kept: Vec<Vec<Tensor>> = vec![Vec::new(); 2 * layers.len()];
    for (i, ids) in rows.iter().enumerate() {
        for (k, &l) in layers.iter().enumerate() {
            let h = view_state(&model, &none, ids, l)?;
            kept[2 * k].push(h.mean(0)?.detach().to_device(&Device::Cpu)?);
            kept[2 * k + 1].push(h.narrow(0, ids.len() - 1, 1)?.squeeze(0)?.affine(1.0, 0.0)?.detach().to_device(&Device::Cpu)?);
        }
        if (i + 1) % 200 == 0 {
            on(format!("{} of {} replies read (layers up to {top})", i + 1, rows.len()));
        }
    }
    let mut named = std::collections::HashMap::new();
    for (k, &l) in layers.iter().enumerate() {
        named.insert(format!("mean{l}"), Tensor::stack(&kept[2 * k], 0)?);
        named.insert(format!("last{l}"), Tensor::stack(&kept[2 * k + 1], 0)?);
    }
    candle_core::safetensors::save(&named, out)?;
    on(format!("{} replies' states at layers {layers:?} in {}", rows.len(), out.display()));
    Ok(())
}

/// `grads` with only `vars`' gradients, detached. A backward pass also leaves a gradient for every frozen weight, each
/// made from the pass's activations and keeping their graph alive (18 of a 24 GB GPU after a 512-token Qwen3.5 step):
/// dropped here, so the pass's memory is free before another runs.
fn only_vars(grads: candle_core::backprop::GradStore, vars: &[Var], dev: &Device) -> candle_core::Result<candle_core::backprop::GradStore> {
    let mut clean = Var::zeros((), DType::F32, dev)?.backward()?;
    for v in vars {
        if let Some(g) = grads.get(v) {
            clean.insert(v, g.detach());
        }
    }
    Ok(clean)
}

/// How `train` adds and trains a package's memory layers.
pub struct MemorySettings {
    pub info: MemoryInfo,
    /// Value rows trained per step and memory: the batch's most TF-IDF-distinctive slots against `background`
    /// (0: every slot the batch read).
    pub train_slots: usize,
    /// Learning rate of the values (sparse Adam), warmed up and decayed as the rest is.
    pub lr: f64,
    /// Ordinary conversations (a folder with train.jsonl), whose reads count as the background.
    pub background: PathBuf,
    pub background_windows: usize,
}

/// `path`'s documents (separated by blank lines), each followed by `<|endoftext|>`, cut into windows of `len`
/// tokens with every token counted.
fn text_windows(path: &Path, tok: &Tokenizer, len: usize, eos: u32) -> Result<Vec<Chat>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let docs: Vec<&str> = text.split("\n\n").map(str::trim).filter(|d| !d.is_empty()).collect();
    let mut ids = Vec::new();
    for chunk in docs.chunks(512) {
        for e in tok.encode_batch(chunk.to_vec(), false).map_err(anyhow::Error::msg)? {
            ids.extend_from_slice(e.get_ids());
            ids.push(eos);
        }
    }
    Ok(ids.chunks_exact(len).map(|w| Chat { ids: w.to_vec(), scored: vec![true; len] }).collect())
}

/// Mean KL divergence from the teacher's next-token distribution to the student's over the scored positions,
/// for logits `[b, t, V]` of both.
fn masked_kl(student: &Tensor, teacher: &Tensor, scored: &Tensor) -> Result<Tensor> {
    let t = scored.dim(1)?;
    let s = candle_nn::ops::log_softmax(&student.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
    let q = candle_nn::ops::log_softmax(&teacher.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
    let kl = (q.exp()? * (q - s)?)?.sum(D::Minus1)?;
    let w = scored.narrow(1, 1, t - 1)?;
    Ok(((kl * &w)?.sum_all()? / w.sum_all()?)?)
}

/// Masks that replace every layer's matrices of `model` with their 4-bit rounding (`tiny::round4`, the browser
/// chat's, `web::quantize`), in the model's dtype.
pub fn rounded_base(model: &Model) -> Result<Masks> {
    use crate::model::{AttnWeights, MlpWeights};
    let n = model.cfg.num_hidden_layers;
    let mut m = Masks::none(n);
    if model.is_hybrid() {
        // A Qwen3.5 folder holds the page's 4-bit weights already (`chat-export --rust-model`).
        return Ok(m);
    }
    let r = |w: &Tensor| -> Result<Tensor> { Ok(crate::tiny::round4(w)?.to_dtype(w.dtype())?) };
    for i in 0..n {
        let w = model.layer_weights(i);
        m.attn[i] = Some(AttnWeights { q: r(&w.q)?, k: r(&w.k)?, v: r(&w.v)?, o: r(&w.o)? });
        m.mlp[i] = Some(MlpWeights { ln2: w.ln2.clone(), gate: r(&w.gate)?, up: r(&w.up)?, down: r(&w.down)? });
    }
    Ok(m)
}

/// Trains a package on `data/train.jsonl`, keeping the checkpoint best on the first half of `data/eval.jsonl`
/// and reporting the second half.
pub fn train(s: &TrainSettings, stop: &AtomicBool, ev: &mut dyn FnMut(Event)) -> Result<PackInfo> {
    let mut on = |m: String| ev(Event::Status(m));
    on(format!("Loading {} in bf16", s.common.model));
    let (mut model, tok) = load_as(&s.common, Some(COMPUTE))?;
    let dev = model.device.clone();
    let nl = model.cfg.num_hidden_layers;
    let seq = s.common.seq_len;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    if s.long > seq && (s.batch != 1 || s.teacher.is_some() || s.memory.is_some()) {
        bail!("--long trains one window a step (--batch 1), without a teacher or memory layers");
    }
    let train = read_chats(&s.data.join("train.jsonl"), &tok, seq.max(s.long), None)?;
    let train_tokens: usize = train.iter().map(|c| c.scored.iter().filter(|&&x| x).count()).sum();
    // Conversations that fit a window are packed into windows as before; longer ones (with `long`) become pieces of
    // `seq`, each with the tokens before it (`prefixes`), read as context when it is trained.
    let (short, long): (Vec<Chat>, Vec<Chat>) = train.iter().cloned().partition(|c| c.ids.len() <= seq);
    let mut windows = pack_windows(&short, seq, pad);
    let mut prefixes: Vec<Vec<u32>> = vec![Vec::new(); windows.len()];
    for c in &long {
        for start in (0..c.ids.len()).step_by(seq) {
            let end = (start + seq).min(c.ids.len());
            // The loss scores next tokens from the window's second position on, so a piece needs a scored token there
            // (one starting on a reply's last token, its end mark, would have none: 0/0, and every weight NaN).
            if !c.scored[(start + 1).min(end)..end].iter().any(|&x| x) {
                continue;
            }
            let (mut ids, mut scored) = (c.ids[start..end].to_vec(), c.scored[start..end].to_vec());
            ids.resize(seq, pad);
            scored.resize(seq, false);
            windows.push(Chat { ids, scored });
            prefixes.push(c.ids[..start].to_vec());
        }
    }
    if !long.is_empty() {
        on(format!("{} conversations longer than {seq} tokens (cut at {}) in {} pieces, each read after the ones before it", long.len(), s.long, windows.len() - pack_windows(&short, seq, pad).len()));
    }
    let text = match &s.text {
        Some(p) => {
            let w = text_windows(p, &tok, seq, pad)?;
            on(format!("{}: {} windows of text ({:.1}M tokens), {:.0}% of each batch", p.display(), w.len(), (w.len() * seq) as f64 / 1e6, 100.0 * s.text_share));
            w
        }
        None => Vec::new(),
    };
    let teacher = match &s.teacher {
        Some(id) => {
            on(format!("Loading the teacher {id} in bf16"));
            let (t, ttok) = load_as(&Common { model: id.clone(), ..s.common.clone() }, Some(COMPUTE))?;
            if ttok.get_vocab_size(true) != tok.get_vocab_size(true) || t.cfg.vocab_size != model.cfg.vocab_size {
                bail!("the teacher {id} doesn't share {}'s tokenizer", s.common.model);
            }
            Some(t)
        }
        None => None,
    };
    let eval = read_chats(&s.data.join("eval.jsonl"), &tok, seq, None)?;
    let (val, test) = eval.split_at(eval.len() / 2);
    on(format!("{}: {} conversations ({train_tokens} reply tokens) in {} windows of {seq}; {} + {} held out", s.domain, train.len(), windows.len(), val.len(), test.len()));
    // The joint-embedding term's requests, each with the replies the data has for it; 48 of them are kept out of the
    // term (not of the next-token loss) to see whether it tells a request's replies from another's.
    let text_cap = seq.saturating_sub(s.jepa_len);
    let mut groups: Vec<(Vec<u32>, Vec<Vec<u32>>)> = Vec::new();
    if s.jepa > 0.0 && s.jepa_pairs.is_none() {
        groups = view_groups(&train, text_cap, s.jepa_len, s.jepa_min);
        if groups.len() < 100 {
            bail!("--jepa: only {} requests of at most {text_cap} tokens have {} replies or more", groups.len(), s.jepa_min);
        }
    }
    let held: Vec<(Vec<u32>, Vec<Vec<u32>>)> = groups.split_off(groups.len().saturating_sub(48));
    if s.jepa > 0.0 && s.jepa_pairs.is_none() {
        on(format!("Joint-embedding term, weight {} on every {} step(s), layer {}: {} requests with {} replies or more ({} replies; a request at most {text_cap} tokens, a reply cut at {}), 48 more held out", s.jepa, s.jepa_every, s.jepa_layer, groups.len(), s.jepa_min, groups.iter().map(|g| g.1.len()).sum::<usize>(), s.jepa_len));
    }
    let held_pairs: Vec<(&[u32], &[u32])> = held.iter().map(|g| (g.0.as_slice(), g.1[g.1.len() - 1].as_slice())).collect();

    if s.seed != 29 {
        dev.set_seed(s.seed)?;
    }
    let mut pack = Package::with_blocks_of(&model, s.rank, &s.blocks, s.block_mixer, s.block_scale, &dev)?;
    if !s.only.is_empty() {
        pack.keep_only(&s.only)?;
        on(format!("Only the matrices {:?}", s.only));
    }
    if !s.blocks.is_empty() {
        on(format!("Whole feed-forward matrices in layers {:?} (scale {}), the rest at rank {}", s.blocks, s.block_scale, s.rank));
    }
    let mut start = 0usize;
    if let Some(dir) = &s.resume {
        let (saved, saved_info) = Package::load(dir, &dev)?;
        if saved.names != pack.names || saved.full != pack.full || saved_info.rank != s.rank {
            bail!("{} isn't a copy of this run: its rank, matrices or blocks differ", dir.display());
        }
        if s.memory.is_some() {
            bail!("--resume doesn't go on with memory layers");
        }
        if saved_info.steps == 0 || saved_info.steps >= s.steps {
            bail!("{} was saved at step {}, and the run has {} steps", dir.display(), saved_info.steps, s.steps);
        }
        start = saved_info.steps;
        pack = saved;
        on(format!("Going on from {} at step {start}", dir.display()));
    }
    let background = match &s.memory {
        Some(m) => {
            pack.add_memory(&model, &m.info, &dev)?;
            let bg = read_chats(&m.background.join("train.jsonl"), &tok, seq, None)?;
            let mut bg = pack_windows(&bg, seq, pad);
            bg.truncate(m.background_windows);
            on(format!(
                "Memory at layers {:?}: {} slots of {} each, {} heads reading {} a token; {} trained a step, against {} windows of {}",
                m.info.layers,
                m.info.slots(),
                m.info.value_dim,
                m.info.heads,
                m.info.topk,
                if m.train_slots == 0 { "every slot read".to_string() } else { format!("the {} most distinctive", m.train_slots) },
                bg.len(),
                m.background.display()
            ));
            bg
        }
        None => Vec::new(),
    };
    let base = match s.base_bits {
        None => None,
        Some(4) => Some(rounded_base(&model)?),
        Some(b) => bail!("--base-bits {b}: only 4 is supported"),
    };
    // The package's masks on the base it trains against.
    let on_base = |mut m: Masks| -> Masks {
        if let Some(b) = &base {
            (m.attn, m.mlp) = (b.attn.clone(), b.mlp.clone());
        }
        m
    };
    let none = on_base(Masks::none(nl));
    let base_val = perplexity(&model, &none, val)?;
    let mem: usize = pack.memory.iter().map(MemoryVars::params).sum();
    let what = if mem > 0 { format!("Rank {} + memory: {} + {mem}", s.rank, pack.params() - mem) } else { format!("Rank {}: {}", s.rank, pack.params()) };
    on(format!("{what} parameters ({:.2} MB at 4 bits). Base perplexity on the validation half {base_val:.3}", bytes_4bit(pack.params()) as f64 / 1e6));
    ev(Event::Started { trainable: pack.params(), windows: windows.len(), base: base_val });

    let info = |base_ppl, ppl, steps| pack_info(s, &pack, nl, train_tokens, base_ppl, ppl, steps);
    let vars = pack.vars();
    let mut opt = AdamW::new(pack.dense_vars(), ParamsAdamW { lr: s.lr, weight_decay: 0.0, ..Default::default() })?;
    let mut sparse = pack.memory.iter().map(|m| SparseAdam::new(&m.values, s.memory.as_ref().map_or(0.0, |x| x.lr))).collect::<Result<Vec<_>>>()?;
    // How often ordinary conversations read each slot, counted again at every check, since the keys move.
    let mut bg = read_background(&model, &on_base(pack.masks_traced(nl, COMPUTE, true, true)?), &pack, &background)?;
    let usage = |bg: &[Background], pack: &Package| {
        bg.iter()
            .zip(&pack.memory)
            .map(|(b, m)| {
                let [y, f, r] = m.take_norms();
                format!("layer {}: {} slots read, output {y:.3} a token (FFN {f:.2}, residual {r:.1})", m.layer, b.df.iter().filter(|&&d| d > 0).count())
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    if !bg.is_empty() {
        ev(Event::Status(format!("  memory on the background: {}", usage(&bg, &pack))));
    }
    let copy = |vars: &[Var]| vars.iter().map(|v| v.as_tensor().copy()).collect::<candle_core::Result<Vec<_>>>();
    let mut best = (base_val, 0usize);
    let mut snapshot = copy(&vars)?;
    // Going on from a saved copy takes another order of the windows, not the first steps' again.
    let mut rng = Lcg(s.seed + start as u64);
    // Its own generator, so the windows picked are the same with and without the term.
    let mut view_rng = Lcg(31);
    let mut view_avg = None::<f64>;
    // The term's target is the frozen base's state of a reply, and both sides have a fixed mean taken off (the base's,
    // over 256 training pairs). With the package's own state of the reply as the target every request was brought to
    // every reply within forty steps (cosine 0.94 with its own, 0.92 with another's), and with running means the
    // states ran ahead of them (1 - cosine 0.02 while held-out pairs stayed at 0.17).
    let head = ViewHead::new(model.cfg.hidden_size, &dev)?;
    let head_vars = head.vars();
    if let Some(f) = s.resume.as_ref().map(|d| d.join("head.safetensors")).filter(|f| f.is_file()) {
        let t = candle_core::safetensors::load(&f, &dev)?;
        for (i, v) in head_vars.iter().enumerate() {
            v.set(t.get(&format!("head.{i}")).with_context(|| format!("{} has no head.{i}", f.display()))?)?;
        }
    }
    let mut head_opt = AdamW::new(head_vars.clone(), ParamsAdamW { lr: 1e-3, weight_decay: 0.0, ..Default::default() })?;
    let mut centre = None::<(Tensor, Tensor)>;
    let mut contrast = None::<Contrast>;
    if let (true, Some(path)) = (s.jepa > 0.0, &s.jepa_pairs) {
        let c = Contrast::read(path, &tok, &model, &none, s.jepa_layer, text_cap.max(seq / 2), s.jepa_code_len, &mut |m| ev(Event::Status(m)))?;
        ev(Event::Status(format!("Joint-embedding term as a contrast, weight {} on every {} step(s), layer {}: {} requests with a program that works and one that fails ({} programs, cut at {} tokens), 48 more held out", s.jepa, s.jepa_every, s.jepa_layer, c.groups.len(), c.bank.dim(0)?, s.jepa_code_len)));
        let (right, good, bad) = c.held_out(&model, &none, &head, s.jepa_layer)?;
        ev(Event::Status(format!("  held-out requests: the working program nearer than the failing one {:.1}% of the time (cosine {good:.4} against {bad:.4})", 100.0 * right)));
        contrast = Some(c);
    }
    if s.jepa > 0.0 && s.jepa_pairs.is_none() {
        let some: Vec<(&[u32], &[u32])> = groups.iter().take(256).map(|g| (g.0.as_slice(), g.1[0].as_slice())).collect();
        centre = Some(view_gap(&model, &none, &none, &head, &some, s.jepa_layer, None)?.2);
        let (own, other, _) = view_gap(&model, &none, &none, &head, &held_pairs, s.jepa_layer, centre.as_ref())?;
        ev(Event::Status(format!("  centred cosine of a held-out request with a reply of its own {own:.4}, with another's {other:.4}")));
    }
    let (mut avg, mut steps_run) = (None::<f64>, 0);
    let warm = (s.steps / 20).max(1);
    for step in start + 1..=s.steps {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Linear warm-up, then linear decay to a tenth.
        let lr = if step <= warm { s.lr * step as f64 / warm as f64 } else { s.lr * (1.0 - 0.9 * (step - warm) as f64 / (s.steps - warm).max(1) as f64) };
        // Going on from a saved copy, AdamW starts afresh: 200 steps up to the schedule's rate.
        let lr = if start > 0 { lr * ((step - start) as f64 / 200.0).min(1.0) } else { lr };
        opt.set_learning_rate(lr);
        let picked: Vec<(&Chat, &[u32])> = (0..s.batch)
            .map(|_| {
                if !text.is_empty() && (rng.next() as f64) < s.text_share {
                    (&text[(rng.next() * text.len() as f32) as usize % text.len()], &[][..])
                } else {
                    let i = (rng.next() * windows.len() as f32) as usize % windows.len();
                    (&windows[i], prefixes[i].as_slice())
                }
            })
            .collect();
        let pick: Vec<&Chat> = picked.iter().map(|p| p.0).collect();
        let prefix = picked[0].1;
        let ids = Tensor::new(pick.iter().map(|w| w.ids.clone()).collect::<Vec<_>>(), &dev)?;
        let scored = Tensor::new(pick.iter().map(|w| w.scored.iter().map(|&x| x as u8 as f32).collect::<Vec<_>>()).collect::<Vec<_>>(), &dev)?;
        // The step's graph and gradients are let go at the end of this block, before any check below runs (for
        // Qwen3.5 at 512 tokens they take most of a 24 GB GPU).
        let l = {
            let masks = on_base(pack.masks_traced(nl, COMPUTE, !pack.memory.is_empty(), false)?);
            // The pieces before this one, read as context only: their keys, values and DeltaNet states hold no
            // graph, so the step costs what a window costs, and this piece's tokens are trained after them.
            let mut cache = None;
            if !prefix.is_empty() {
                let mut c = KvCache::new();
                model.forward_cached(&Tensor::new(prefix, &dev)?.unsqueeze(0)?, &on_base(pack.masks_detached(nl, COMPUTE)?), &mut c)?;
                c.detach()?;
                cache = Some(c);
            }
            let mut loss_of = |logits: &Tensor| -> candle_core::Result<Tensor> {
                let (nll, n) = masked_nll(logits, &ids, &scored).map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
                match &teacher {
                    Some(t) => {
                        let kl = masked_kl(logits, &t.forward(&ids, &Masks::none(t.cfg.num_hidden_layers), None)?.detach(), &scored).map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
                        (kl * s.kd)? + ((nll / n)? * (1.0 - s.kd))?
                    }
                    // At least 1, so a window with nothing to score gives no loss rather than NaN.
                    None => nll / n.maximum(1f32)?,
                }
            };
            model.grad = true;
            let step_out = if s.recompute {
                model.backward_checkpointed(&ids, &masks, cache.as_ref(), &vars, &mut loss_of)
            } else {
                let logits = match cache.as_mut() {
                    None => model.forward(&ids, &masks, None),
                    Some(c) => model.forward_cached(&ids, &masks, c),
                };
                logits.and_then(|l| loss_of(&l)).and_then(|loss| Ok((loss.backward()?, loss))).map(|(g, l)| (l, g))
            };
            model.grad = false;
            let (loss, mut grads) = step_out.context("the step's pass")?;
            drop(cache);
            // The step's graph is let go before the views are read: the two don't fit the GPU together.
            let l = loss.to_scalar::<f32>()? as f64;
            drop(loss);
            if (!groups.is_empty() || contrast.is_some()) && step % s.jepa_every.max(1) == 0 {
                grads = only_vars(grads, &vars, &dev)?;
                model.grad = true;
                let out = match &contrast {
                    Some(c) => {
                        let g = &c.groups[(view_rng.next() * c.groups.len() as f32) as usize % c.groups.len()];
                        let n = c.bank.dim(0)?;
                        let others: Vec<u32> = (0..16).map(|_| ((view_rng.next() * n as f32) as usize % n) as u32).filter(|r| !g.1.contains(r) && !g.2.contains(r)).collect();
                        c.loss(&model, &masks, &head, g, &others, s.jepa_layer).and_then(|(l, _, _)| {
                            let lj = (l * s.jepa)?;
                            Ok((lj.backward()?, lj))
                        })
                    }
                    None => {
                        let (text, codes) = &groups[(view_rng.next() * groups.len() as f32) as usize % groups.len()];
                        let code = &codes[(view_rng.next() * codes.len() as f32) as usize % codes.len()];
                        let (ma, mb) = centre.as_ref().expect("the views' means");
                        view_states(&model, &masks, &none, text, code, s.jepa_layer).and_then(|(a, b)| {
                            let lj = cosine(&head.forward(&(&a - ma)?)?, &(&b - mb)?)?.affine(-s.jepa, s.jepa)?;
                            Ok((lj.backward()?, lj))
                        })
                    }
                };
                model.grad = false;
                let (g2, lj) = out.context("the joint-embedding term's pass")?;
                let all: Vec<Var> = vars.iter().chain(&head_vars).cloned().collect();
                let g2 = only_vars(g2, &all, &dev)?;
                for v in &vars {
                    if let Some(g) = g2.get(v) {
                        let sum = match grads.remove(v) {
                            Some(g1) => (g1 + g)?,
                            None => g.clone(),
                        };
                        grads.insert(v, sum);
                    }
                }
                head_opt.set_learning_rate(1e-3 * lr / s.lr);
                head_opt.step(&g2)?;
                let lj = lj.to_scalar::<f32>()? as f64 / s.jepa;
                view_avg = Some(view_avg.map_or(lj, |a| 0.95 * a + 0.05 * lj));
                drop(g2);
            }
            opt.step(&grads)?;
            if let Some(ms) = &s.memory {
                // Reads up to each window's last scored token: later ones (padding) change no loss.
                let keep: Vec<bool> = pick.iter().flat_map(|w| {
                    let last = w.scored.iter().rposition(|&x| x).unwrap_or(0);
                    (0..w.ids.len()).map(move |p| p < last)
                }).collect();
                for ((m, o), b) in pack.memory.iter().zip(&mut sparse).zip(&bg) {
                    let rows = b.pick(&m.take_trace(Some(&keep))?, ms.train_slots);
                    o.lr = ms.lr * lr / s.lr;
                    if let Some(g) = grads.get(&m.values) {
                        o.step(&m.values, g, &rows)?;
                    }
                }
            }
            // Without waiting for the GPU here, the memory pool doesn't reuse the step's freed blocks but reserves
            // new ones: at 1,024 tokens a step uses 11.8 GB, yet the pool grew by 0.5–1.7 GB a step until it ran out.
            dev.synchronize()?;
            l
        };
        avg = Some(avg.map_or(l, |a| 0.95 * a + 0.05 * l));
        steps_run = step;
        // The pool keeps every block freed; the steps' shapes repeat, yet what it holds grew until Qwen3.5 (whose
        // step takes 21 of a 24 GB GPU) ran out after about a thousand steps. Handing it all back now and then
        // keeps it from growing.
        if step % 50 == 0 {
            crate::trim_gpu_pool(&dev);
        }
        if step % 20 == 0 {
            ev(Event::Step { step, loss: avg.unwrap() as f32 });
            let mem = crate::gpu_pool_usage(&dev).map_or(String::new(), |(u, r)| format!(", GPU pool {:.1} / {:.1} GB", u as f64 / 1e9, r as f64 / 1e9));
            let view = view_avg.map_or(String::new(), |v| format!(", {} {v:.4}", if contrast.is_some() { "contrast" } else { "1 - centred cosine" }));
            ev(Event::Status(format!("step {step}/{}: loss {:.4} (ppl {:.3}){view}{mem}", s.steps, avg.unwrap(), avg.unwrap().exp())));
        }
        if step % s.eval_every == 0 || step == s.steps {
            let ppl = perplexity(&model, &on_base(pack.masks_detached(nl, COMPUTE)?), val)?;
            let saved = ppl < best.0;
            if saved {
                best = (ppl, step);
                snapshot = copy(&vars)?;
            }
            ev(Event::Eval { step, ppl, saved });
            ev(Event::Status(format!("  validation perplexity {ppl:.3} (base {base_val:.3}){}", if saved { ", kept" } else { "" })));
            if let Some(c) = &contrast {
                let (right, good, bad) = c.held_out(&model, &on_base(pack.masks_detached(nl, COMPUTE)?), &head, s.jepa_layer)?;
                ev(Event::Status(format!("  held-out requests: the working program nearer than the failing one {:.1}% of the time (cosine {good:.4} against {bad:.4})", 100.0 * right)));
            } else if s.jepa > 0.0 {
                let (own, other, _) = view_gap(&model, &on_base(pack.masks_detached(nl, COMPUTE)?), &none, &head, &held_pairs, s.jepa_layer, centre.as_ref())?;
                ev(Event::Status(format!("  centred cosine of a held-out request with a reply of its own {own:.4}, with another's {other:.4}")));
            }
            if !pack.memory.is_empty() {
                let trained: Vec<String> = sparse.iter().map(|o| o.rows_trained().to_string()).collect();
                bg = read_background(&model, &on_base(pack.masks_traced(nl, COMPUTE, true, true)?), &pack, &background)?;
                ev(Event::Status(format!("  memory value rows trained so far: {}; on the background: {}", trained.join(", "), usage(&bg, &pack))));
            }
        }
        if s.save_every > 0 && step % s.save_every == 0 {
            // Recorded with the validation half's perplexity, since the test half is only measured at the end.
            let ppl = perplexity(&model, &on_base(pack.masks_detached(nl, COMPUTE)?), val)?;
            let dir = PathBuf::from(format!("{}-step{step}", s.out.display()));
            pack.save(&dir, &info(base_val, ppl, step))?;
            if s.jepa > 0.0 {
                let t: HashMap<String, Tensor> = head_vars.iter().enumerate().map(|(i, v)| Ok((format!("head.{i}"), v.as_tensor().copy()?))).collect::<candle_core::Result<_>>()?;
                candle_core::safetensors::save(&t, dir.join("head.safetensors"))?;
            }
            ev(Event::Status(format!("  saved step {step} as {}", dir.display())));
        }
    }
    for (v, t) in vars.iter().zip(snapshot) {
        v.set(&t)?;
    }
    ev(Event::Status("Measuring the test half".into()));
    let base_ppl = perplexity(&model, &none, test)?;
    let ppl = perplexity(&model, &on_base(pack.masks_detached(nl, COMPUTE)?), test)?;
    let info = info(base_ppl, ppl, steps_run);
    pack.save(&s.out, &info)?;
    ev(Event::Status(format!("Test half: perplexity {base_ppl:.3} -> {ppl:.3} ({:+.1}%), best step {}; saved {}", 100.0 * (ppl / base_ppl - 1.0), best.1, s.out.display())));
    Ok(info)
}

/// How often each of `pack`'s memories reads each slot over `windows`, under `masks` (the package's, traced).
fn read_background(model: &Model, masks: &Masks, pack: &Package, windows: &[Chat]) -> Result<Vec<Background>> {
    let Some(info) = &pack.memory_info else { return Ok(Vec::new()) };
    let mut per = vec![Vec::new(); pack.memory.len()];
    for w in windows {
        model.forward(&Tensor::new(w.ids.as_slice(), &model.device)?.unsqueeze(0)?, masks, None)?;
        for (p, m) in per.iter_mut().zip(&pack.memory) {
            p.push(m.take_trace(None)?);
        }
    }
    Ok(per.iter().map(|p| Background::new(info.slots(), p)).collect())
}

/// What `pack.json` records for a package of `s` (`ppl` against `base_ppl` on whichever text it was measured on).
fn pack_info(s: &TrainSettings, pack: &Package, layers: usize, train_tokens: usize, base_ppl: f64, ppl: f64, steps: usize) -> PackInfo {
    PackInfo {
        domain: s.domain.clone(),
        base: s.common.model.clone(),
        layers,
        rank: s.rank,
        scale: pack.scale,
        params: pack.params(),
        bytes_4bit: bytes_4bit(pack.params()),
        train_tokens,
        steps,
        base_ppl,
        ppl,
        base_bits: s.base_bits,
        teacher: s.teacher.clone(),
        text: s.text.as_ref().map(|p| p.display().to_string()),
        memory: pack.memory_info.clone(),
        facts: pack.facts.as_ref().map(FactBookVars::info),
    }
}

/// The packages in `dir` (folders holding a pack.json), sorted by name.
pub fn list(dir: &Path) -> Vec<(PathBuf, PackInfo)> {
    let mut found: Vec<(PathBuf, PackInfo)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let info = serde_json::from_slice(&std::fs::read(p.join("pack.json")).ok()?).ok()?;
            Some((p, info))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// The base model for packages, loaded as they run (bf16 on the GPU; f32 on the CPU, which has no bf16 matmul),
/// with its tokenizer.
pub fn load_base(common: &Common) -> Result<(Model, Tokenizer)> {
    load_as(common, Some(if common.gpu { COMPUTE } else { DType::F32 }))
}

/// The masks of the package in `dir`, for `model`.
pub fn load_masks(model: &Model, dir: &Path) -> Result<Masks> {
    let (pack, info) = Package::load(dir, &model.device)?;
    if info.layers != model.cfg.num_hidden_layers {
        bail!("{} was trained on {}, with {} layers", dir.display(), info.base, info.layers);
    }
    let mut masks = pack.masks(model.cfg.num_hidden_layers, model.dtype())?;
    // A package loads as trainable `Var`s, and whatever is computed from one keeps its autograd graph, inputs and
    // all. Here it is only read: with Qwen3.5's DeltaNet state carried from token to token, that graph held every
    // earlier token's activations (1.5 GB more a token for 25 rows, out of GPU memory after six tokens).
    for lora in masks.lora.iter_mut().flatten() {
        for name in MATRICES {
            if let Some(Some(u)) = lora.slot_mut(name) {
                (u.a, u.b) = (u.a.detach(), u.b.detach());
            }
        }
    }
    Ok(masks)
}

/// `chat` (user and assistant turns alternating, user first) with the chat template, ready for the assistant's
/// next reply.
pub fn chat_prompt(tok: &Tokenizer, chat: &[String]) -> String {
    chat_prompt_as(tok, chat, None, false)
}

/// `chat_prompt` with `system` instead of the template's system prompt (if given), and with `think` (a model with
/// thinking blocks) the reply starting to think: its `<think>` left open, as Qwen's template does with thinking on.
pub fn chat_prompt_as(tok: &Tokenizer, chat: &[String], system: Option<&str>, think: bool) -> String {
    let tpl = Template::of(tok);
    let mut prompt = system.or(tpl.system).map_or(String::new(), |s| format!("<|im_start|>system\n{s}<|im_end|>\n"));
    for (i, t) in chat.iter().enumerate() {
        prompt += &if i % 2 == 0 { format!("<|im_start|>user\n{t}<|im_end|>\n") } else { format!("<|im_start|>assistant\n{}{t}<|im_end|>\n", tpl.reply_start) };
    }
    let start = if think && tpl.reply_start.starts_with("<think>") { "<think>\n" } else { tpl.reply_start };
    prompt + "<|im_start|>assistant\n" + start
}

/// Writes the assistant's next reply in `chat` (the turns so far, user first and alternating, ending with the
/// user's) with the chat template, from the next-token distributions of every
/// `(masks, weight)` in `mix` averaged by weight (one entry: that package, or the base with `Masks::none`).
/// Samples at `temperature` (0: always the likeliest) among tokens at least a twentieth as likely as the best,
/// and calls `on` with the reply so far after every token. Stops at the end of the reply or after `max_tokens`.
#[allow(clippy::too_many_arguments)]
pub fn reply(model: &Model, tok: &Tokenizer, mix: &[(&Masks, f64)], chat: &[String], max_tokens: usize, temperature: f64, seed: u64, stop: &AtomicBool, on: &mut dyn FnMut(&str)) -> Result<String> {
    reply_to(model, tok, mix, &chat_prompt(tok, chat), max_tokens, temperature, seed, stop, on)
}

/// `reply` from a prompt already written out (`chat-serve` writes its own: any roles, a system prompt), which must
/// end where the reply starts.
#[allow(clippy::too_many_arguments)]
pub fn reply_to(model: &Model, tok: &Tokenizer, mix: &[(&Masks, f64)], prompt: &str, max_tokens: usize, temperature: f64, seed: u64, stop: &AtomicBool, on: &mut dyn FnMut(&str)) -> Result<String> {
    let ids = tok.encode(prompt, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    let end = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")];
    let total: f64 = mix.iter().map(|m| m.1).sum::<f64>().max(1e-9);
    let mut caches: Vec<KvCache> = mix.iter().map(|_| KvCache::new()).collect();
    let mut rng = Lcg(seed);
    let (mut out, mut next) = (Vec::new(), ids);
    for _ in 0..max_tokens {
        if stop.load(Ordering::Relaxed) || out.len() + next.len() >= model.cfg.max_position_embeddings {
            break;
        }
        let input = Tensor::new(next.as_slice(), &model.device)?.unsqueeze(0)?;
        let mut probs: Option<Tensor> = None;
        for ((masks, w), cache) in mix.iter().zip(&mut caches) {
            let logits = model.forward_cached(&input, masks, cache)?.squeeze(0)?;
            let last = logits.get(logits.dim(0)? - 1)?.to_dtype(DType::F32)?;
            let p = (candle_nn::ops::softmax_last_dim(&last)? * (w / total))?;
            probs = Some(match probs {
                Some(acc) => (acc + p)?,
                None => p,
            });
        }
        let probs = probs.context("nothing to mix")?.to_vec1::<f32>()?;
        let best = probs.iter().copied().fold(0f32, f32::max);
        let t = if temperature <= 0.0 {
            probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
        } else {
            let w: Vec<f64> = probs.iter().map(|&p| if p >= best / 20.0 { (p as f64).powf(1.0 / temperature) } else { 0.0 }).collect();
            let mut r = rng.next() as f64 * w.iter().sum::<f64>();
            let mut pick = 0;
            for (i, x) in w.iter().enumerate() {
                r -= x;
                if *x > 0.0 && r <= 0.0 {
                    pick = i;
                    break;
                }
            }
            pick as u32
        };
        if end.contains(&Some(t)) {
            break;
        }
        out.push(t);
        next = vec![t];
        on(&tok.decode(&out, false).map_err(anyhow::Error::msg)?);
    }
    Ok(tok.decode(&out, false).map_err(anyhow::Error::msg)?)
}

/// Weights per f16 scale at 4 bits.
const Q4_GROUP: usize = 32;

/// 4-bit rounding as packages are streamed: each group of 32 consecutive weights shares an f16 scale (its largest
/// magnitude / 7), and each weight becomes the nearest of −7..7 times it, two a byte, low nibble first, plus 8
/// (as `front-end/embedder/pack-model.mjs` packs its model).
pub fn quantise4(x: &[f32]) -> (Vec<u8>, Vec<half::f16>) {
    let mut q = vec![0u8; x.len().div_ceil(2)];
    let mut scales = Vec::with_capacity(x.len().div_ceil(Q4_GROUP));
    for (g, group) in x.chunks(Q4_GROUP).enumerate() {
        let h = half::f16::from_f32(group.iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0);
        scales.push(h);
        let scale = h.to_f32();
        for (j, &v) in group.iter().enumerate() {
            let i = g * Q4_GROUP + j;
            let level = if scale > 0.0 { (v / scale).round().clamp(-7.0, 7.0) as i32 } else { 0 };
            q[i / 2] |= ((level + 8) as u8) << ((i % 2) * 4);
        }
    }
    (q, scales)
}

pub fn dequantise4(q: &[u8], scales: &[half::f16], n: usize) -> Vec<f32> {
    (0..n).map(|i| (((q[i / 2] >> ((i % 2) * 4)) & 15) as i32 - 8) as f32 * scales[i / Q4_GROUP].to_f32()).collect()
}

pub(crate) fn bytes_4bit(params: usize) -> usize {
    params / 2 + params / 32 * 2
}

/// One set of masks whose LoRA updates are those of `masks` added together, each times `weight`: several packages
/// in one pass instead of a pass each, their factors stacked (ranks add up). The first one's fact books and
/// memories are kept; the others' aren't merged.
pub fn summed(masks: &[&Masks], weight: f64) -> Result<Masks> {
    let mut out = (*masks.first().context("nothing to sum")?).clone();
    let both = |us: Vec<&Lora>| -> Result<Option<Lora>> {
        if us.is_empty() {
            return Ok(None);
        }
        let a = Tensor::cat(&us.iter().map(|u| u.a.clone()).collect::<Vec<_>>(), 0)?;
        let b = Tensor::cat(&us.iter().map(|u| (&u.b * (u.scale * weight))).collect::<candle_core::Result<Vec<_>>>()?, 1)?;
        Ok(Some(Lora { a, b, scale: 1.0 }))
    };
    for l in 0..out.lora.len() {
        let layers: Vec<&LayerLora> = masks.iter().filter_map(|m| m.lora[l].as_ref()).collect();
        if layers.is_empty() {
            continue;
        }
        let mut sum = LayerLora::default();
        for (j, (name, _)) in LayerLora::default().named().into_iter().enumerate() {
            let us: Vec<&Lora> = layers.iter().filter_map(|x| x.named()[j].1.as_ref()).collect();
            *sum.slot_mut(name).expect("a named update") = both(us)?;
        }
        out.lora[l] = Some(sum);
    }
    Ok(out)
}

/// Assistant-token perplexity of each eval file under the base, each package alone, and all packages mixed with
/// equal weights (next-token distributions averaged), or in one pass with their updates added, whole and each
/// at 1/k (`summed`). Returns rows of (name, perplexity per file).
pub fn eval(common: &Common, packs: &[PathBuf], files: &[PathBuf], max_n: Option<usize>, on: &mut dyn FnMut(String)) -> Result<Vec<(String, Vec<f64>)>> {
    let (model, tok) = load_as(common, Some(COMPUTE))?;
    let dev = model.device.clone();
    let nl = model.cfg.num_hidden_layers;
    let sets = files.iter().map(|f| read_chats(f, &tok, common.seq_len, max_n)).collect::<Result<Vec<_>>>()?;
    let mut loaded = Vec::new();
    for p in packs {
        let (pack, info) = Package::load(p, &dev)?;
        if info.base != common.model {
            bail!("{} was trained on {}, not {}", p.display(), info.base, common.model);
        }
        loaded.push((info.domain.clone(), pack.masks(nl, COMPUTE)?));
    }
    let mut rows: Vec<(String, Vec<f64>)> = Vec::new();
    // Per file, per masks: every scored token's log-probability, kept for the mixtures.
    let mut lps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); sets.len()];
    let mut all_masks = vec![("base".to_string(), Masks::none(nl))];
    let k = loaded.len();
    if k > 1 {
        let each: Vec<&Masks> = loaded.iter().map(|x| &x.1).collect();
        let (whole, part) = (summed(&each, 1.0)?, summed(&each, 1.0 / k as f64)?);
        loaded.extend([(format!("all {k} summed"), whole), (format!("all {k} summed, each 1/{k}"), part)]);
    }
    all_masks.extend(loaded);
    for (name, masks) in &all_masks {
        on(format!("Scoring {name}"));
        let mut row = Vec::new();
        for (fi, set) in sets.iter().enumerate() {
            let mut v = Vec::new();
            for c in set {
                v.extend(token_logps(&model, masks, c)?);
            }
            row.push((-v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64).exp());
            lps[fi].push(v);
        }
        rows.push((name.clone(), row));
    }
    if k > 1 {
        // Every package mixed with equal weights: what a router that can't tell them apart would give.
        let mut row = Vec::new();
        for per in &lps {
            let n = per[0].len();
            let mut nll = 0f64;
            for t in 0..n {
                let m = (1..=k).map(|j| per[j][t] as f64).fold(f64::MIN, f64::max);
                let s: f64 = (1..=k).map(|j| (per[j][t] as f64 - m).exp()).sum();
                nll -= m + (s / k as f64).ln();
            }
            row.push((nll / n as f64).exp());
        }
        rows.push((format!("all {k} mixed equally"), row));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;
    use crate::model::{AttnWeights, MlpWeights};

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
    }

    /// A published package loads as its factors rounded to 4 bits, with at most 15 levels per group.
    #[test]
    fn q4_package_round_trip() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let pack = Package::new(&model, 3, &dev).unwrap();
        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.3, b.shape(), &dev).unwrap()).unwrap();
        }
        let info = PackInfo { domain: "t".into(), base: "t".into(), layers: model.cfg.num_hidden_layers, rank: 3, scale: pack.scale, params: pack.params(), bytes_4bit: 0, train_tokens: 0, steps: 0, base_ppl: 0.0, ppl: 0.0, base_bits: None, teacher: None, text: None, memory: None, facts: None };
        let dir = std::env::temp_dir().join(format!("q4-pack-{}", std::process::id()));
        pack.save_q4(&dir, &info).unwrap();
        let (back, _) = Package::load(&dir, &dev).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        for ((a0, b0), (a1, b1)) in pack.factors.iter().flatten().zip(back.factors.iter().flatten()) {
            for (x, y) in [(a0, a1), (b0, b1)] {
                assert_eq!(x.shape(), y.shape());
                let (x, y) = (x.as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap(), y.as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap());
                for (gx, gy) in x.chunks(Q4_GROUP).zip(y.chunks(Q4_GROUP)) {
                    let max = gx.iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(gx.iter().zip(gy).all(|(a, b)| (a - b).abs() <= max / 14.0 * 1.01 + 1e-6), "off by more than half a level");
                    let levels: std::collections::HashSet<i32> = gy.iter().map(|v| (v / (max / 7.0)).round() as i32).collect();
                    assert!(levels.len() <= 15);
                }
            }
        }
    }

    /// A long conversation's piece trained after the pieces before it (`--long`): read after cached, detached context,
    /// its logits are those of the same positions in one pass over the whole, and its loss reaches the package's key
    /// and value factors (which a cache written in place would cut off).
    #[test]
    fn a_piece_after_cached_context_matches_one_pass() {
        let mut model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let pack = Package::new(&model, 2, &dev).unwrap();
        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.3, b.shape(), &dev).unwrap()).unwrap();
        }
        let ids: Vec<u32> = (0..40u32).map(|i| (i * 7 + 3) % 50).collect();
        let row = |r: std::ops::Range<usize>| Tensor::new(&ids[r], &dev).unwrap().unsqueeze(0).unwrap();
        let full = model.forward(&row(0..40), &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        let mut cache = KvCache::new();
        model.forward_cached(&row(0..24), &pack.masks_detached(nl, DType::F32).unwrap(), &mut cache).unwrap();
        cache.detach().unwrap();
        model.grad = true;
        let piece = model.forward_cached(&row(24..40), &pack.masks(nl, DType::F32).unwrap(), &mut cache).unwrap();
        model.grad = false;
        let d = max_diff(&piece, &full.narrow(1, 24, 16).unwrap());
        assert!(d < 1e-4, "the piece's logits differ from one pass's by {d}");
        let grads = piece.sqr().unwrap().mean_all().unwrap().backward().unwrap();
        for want in ["k", "v"] {
            let reached = pack.factors.iter().zip(&pack.names).any(|(layer, names)| {
                layer.iter().zip(names).any(|((a, _), n)| *n == want && grads.get(a).is_some_and(|g| g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0))
            });
            assert!(reached, "no gradient reached the {want} factors");
        }
    }

    /// A package loaded to answer with gives the same output as its training masks, from factors that keep no
    /// autograd graph: a Qwen3.5 DeltaNet state carried between tokens would otherwise hold every token's activations.
    /// The joint-embedding term's views are the request up to where the reply starts and the reply alone, and the
    /// term gives the package's factors a gradient.
    #[test]
    fn views_split_a_conversation_and_their_cosine_trains() {
        let model = { let mut m = crate::model::tests::tiny_model(); m.grad = true; m };
        let ids: Vec<u32> = (1..41).collect();
        let scored: Vec<bool> = (0..40).map(|i| (10..34).contains(&i)).collect();
        let (text, code) = views(&Chat { ids: ids.clone(), scored: scored.clone() }, 16, 20).unwrap();
        assert_eq!(text, ids[..10]);
        assert_eq!(code, ids[10..30]);
        assert!(views(&Chat { ids, scored }, 8, 20).is_none());
        let dev = Device::Cpu;
        let pack = Package::new(&model, 2, &dev).unwrap();
        // b starts at zero, so a's gradient is zero and b's is not.
        let masks = pack.masks_traced(model.cfg.num_hidden_layers, model.dtype(), false, false).unwrap();
        let (a, b) = view_states(&model, &masks, &Masks::none(model.cfg.num_hidden_layers), &text, &code, 2).unwrap();
        let head = ViewHead::new(model.cfg.hidden_size, &dev).unwrap();
        assert!(max_diff(&head.forward(&a).unwrap(), &a) == 0.0, "the head starts as no change");
        let cos = cosine(&head.forward(&a).unwrap(), &b).unwrap();
        let c = cos.to_scalar::<f32>().unwrap();
        assert!((-1.0..=1.0).contains(&c));
        let grads = cos.affine(-1.0, 1.0).unwrap().backward().unwrap();
        let moved = pack.vars().iter().filter(|v| grads.get(v).is_some_and(|g| g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0)).count();
        assert!(moved > 0, "no factor got a gradient");
    }

    #[test]
    fn loaded_package_keeps_no_graph() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let pack = Package::new(&model, 2, &dev).unwrap();
        for layer in &pack.factors {
            for (_, b) in layer {
                b.set(&Tensor::randn(0f32, 0.5, b.dims(), &dev).unwrap()).unwrap();
            }
        }
        let info = PackInfo { domain: "t".into(), base: "t".into(), layers: nl, rank: 2, scale: pack.scale, params: pack.params(), bytes_4bit: 0, train_tokens: 0, steps: 0, base_ppl: 0.0, ppl: 0.0, base_bits: None, teacher: None, text: None, memory: None, facts: None };
        let dir = std::env::temp_dir().join(format!("graph-pack-{}", std::process::id()));
        pack.save(&dir, &info).unwrap();
        let loaded = load_masks(&model, &dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let mut n = 0;
        for lora in loaded.lora.iter().flatten() {
            for (_, u) in lora.named() {
                if let Some(u) = u {
                    assert!(!u.a.track_op() && !u.b.track_op(), "a loaded package's factors keep a graph");
                    n += 1;
                }
            }
        }
        assert_eq!(n, nl * 7);
        let want = model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        let got = model.forward(&ids, &loaded, None).unwrap();
        assert!(!got.track_op());
        assert!(max_diff(&want, &got) == 0.0);
    }

    fn small_memory() -> MemoryInfo {
        MemoryInfo { layers: vec![1], keys: 8, heads: 2, key_dim: 8, value_dim: 4, topk: 3 }
    }

    /// A package with a fact book starts as no change, its edits change the output, and it loads back exactly, or
    /// at f16 as published.
    #[test]
    fn fact_book_package_round_trip() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let hid = model.cfg.hidden_size;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let mut pack = Package::new(&model, 0, &dev).unwrap();
        pack.facts = Some(FactBookVars::new(1, -1.0));
        let base = model.forward(&ids, &Masks::none(nl), None).unwrap();
        assert!(max_diff(&base, &model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);
        // A threshold of -1 fires everywhere, so the edit reaches every token.
        let fb = pack.facts.as_mut().unwrap();
        fb.push(&Tensor::randn(0f32, 1.0, hid, &dev).unwrap(), &Tensor::randn(0f32, 1.0, hid, &dev).unwrap(), -1.0).unwrap();
        let with = model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        assert!(max_diff(&base, &with) > 1e-2, "the fact book should change the output");
        let info = PackInfo { domain: "t".into(), base: "t".into(), layers: nl, rank: 0, scale: pack.scale, params: pack.params(), bytes_4bit: 0, train_tokens: 0, steps: 0, base_ppl: 0.0, ppl: 0.0, base_bits: None, teacher: None, text: None, memory: None, facts: pack.facts.as_ref().map(FactBookVars::info) };
        let dir = std::env::temp_dir().join(format!("facts-pack-{}", std::process::id()));
        pack.save(&dir, &info).unwrap();
        let (back, binfo) = Package::load(&dir, &dev).unwrap();
        assert_eq!(binfo.facts, info.facts);
        assert!(max_diff(&with, &model.forward(&ids, &back.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);
        // Published: keys and edits at f16, so close but not exact.
        std::fs::remove_file(dir.join("pack.safetensors")).unwrap();
        pack.save_q4(&dir, &info).unwrap();
        let (q, _) = Package::load(&dir, &dev).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let d = max_diff(&with, &model.forward(&ids, &q.masks(nl, DType::F32).unwrap(), None).unwrap());
        assert!(d > 0.0 && d < 1e-2, "the f16 fact book is off by {d}");
    }

    /// A package with memory starts as no change, its memory changes the output once values are set, and it
    /// loads back exactly (f32) or rounded to 4 bits per group.
    #[test]
    fn memory_package_round_trip() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let base = model.forward(&ids, &Masks::none(nl), None).unwrap();
        let mut pack = Package::new(&model, 2, &dev).unwrap();
        pack.add_memory(&model, &small_memory(), &dev).unwrap();
        assert!(max_diff(&base, &model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);
        let v = &pack.memory[0].values;
        v.set(&Tensor::randn(0f32, 1.0, v.shape(), &dev).unwrap()).unwrap();
        let with = model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        assert!(max_diff(&base, &with) > 1e-2, "the memory should change the output");

        let mut info = PackInfo { domain: "t".into(), base: "t".into(), layers: nl, rank: 2, scale: pack.scale, params: pack.params(), bytes_4bit: 0, train_tokens: 0, steps: 0, base_ppl: 0.0, ppl: 0.0, base_bits: None, teacher: None, text: None, memory: None, facts: None };
        info.memory = pack.memory_info.clone();
        let dir = std::env::temp_dir().join(format!("mem-pack-{}", std::process::id()));
        pack.save(&dir, &info).unwrap();
        let (back, _) = Package::load(&dir, &dev).unwrap();
        assert!(max_diff(&with, &model.forward(&ids, &back.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);
        std::fs::remove_file(dir.join("pack.safetensors")).unwrap();
        pack.save_q4(&dir, &info).unwrap();
        let (q, _) = Package::load(&dir, &dev).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let (a, b) = (pack.memory[0].values.as_tensor(), q.memory[0].values.as_tensor());
        assert_eq!(a.shape(), b.shape());
        assert_eq!(q.memory[0].keys.as_tensor().dims(), &[2, 2, 8, 4]);
        let max = a.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff(a, b) <= max / 14.0 * 1.01, "values off by more than half a level");
    }

    /// Through the whole model, the traced lookups are the slots whose value rows get a gradient, and a sparse
    /// step moves only the rows picked.
    #[test]
    fn memory_trains_only_picked_rows() {
        let mut model = tiny_model();
        model.grad = true;
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let mut pack = Package::new(&model, 2, &dev).unwrap();
        pack.add_memory(&model, &small_memory(), &dev).unwrap();
        let m = &pack.memory[0];
        m.values.set(&Tensor::randn(0f32, 1.0, m.values.shape(), &dev).unwrap()).unwrap();
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let logits = model.forward(&ids, &pack.masks_traced(nl, DType::F32, true, false).unwrap(), None).unwrap();
        let grads = logits.sqr().unwrap().sum_all().unwrap().backward().unwrap();
        let read = m.take_trace(None).unwrap();
        let g = grads.get(&m.values).unwrap();
        let rows_with_grad: Vec<u32> = g.abs().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap().iter().enumerate().filter(|(_, s)| **s > 0.0).map(|(i, _)| i as u32).collect();
        assert_eq!(rows_with_grad, Background::new(64, &[]).pick(&read, 0));
        let picked = Background::new(64, &[read.clone()]).pick(&read, 2);
        assert_eq!(picked.len(), 2);
        let before = m.values.as_tensor().copy().unwrap();
        SparseAdam::new(&m.values, 0.1).unwrap().step(&m.values, g, &picked).unwrap();
        let moved = (m.values.as_tensor() - &before).unwrap().abs().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap();
        let moved: Vec<u32> = moved.iter().enumerate().filter(|(_, s)| **s > 0.0).map(|(i, _)| i as u32).collect();
        assert_eq!(moved, picked);
    }

    /// A new package changes nothing, and a trained one equals the base with its updates merged in.
    #[test]
    fn package_is_its_merged_weights() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let base = model.forward(&ids, &Masks::none(nl), None).unwrap();
        let pack = Package::new(&model, 2, &dev).unwrap();
        assert!(max_diff(&base, &model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);

        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.3, b.shape(), &dev).unwrap()).unwrap();
        }
        let with = model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        let mut merged = Masks::none(nl);
        for l in 0..nl {
            let w = model.layer_weights(l);
            let m = |j: usize, w: &Tensor| -> Tensor {
                let (a, b) = &pack.factors[l][j];
                (w + (b.as_tensor().matmul(a.as_tensor()).unwrap() * pack.scale).unwrap()).unwrap()
            };
            merged.attn[l] = Some(AttnWeights { q: m(0, &w.q), k: m(1, &w.k), v: m(2, &w.v), o: m(3, &w.o) });
            merged.mlp[l] = Some(MlpWeights { ln2: w.ln2.clone(), gate: m(4, &w.gate), up: m(5, &w.up), down: m(6, &w.down) });
        }
        let reference = model.forward(&ids, &merged, None).unwrap();
        assert!(max_diff(&base, &with) > 1e-2, "the update should change the output");
        assert!(max_diff(&with, &reference) < 1e-4, "LoRA path differs from merged weights by {}", max_diff(&with, &reference));
    }

    /// A package of whole blocks: it starts as no change, is the layer with its feed-forward matrices replaced, trains
    /// only those matrices' changes, and comes back from its file the same.
    #[test]
    fn block_package_is_its_replaced_ffn() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let base = model.forward(&ids, &Masks::none(nl), None).unwrap();
        let pack = Package::with_blocks(&model, 0, &[1], 0.5, &dev).unwrap();
        assert_eq!(pack.blocks(), vec![1]);
        assert!(max_diff(&base, &model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap()) == 0.0);
        let w = model.layer_weights(1);
        assert_eq!(pack.params(), w.gate.elem_count() + w.up.elem_count() + w.down.elem_count());
        assert_eq!(pack.dense_vars().len(), 3, "only the three changes train, not the identities");

        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.3, b.shape(), &dev).unwrap()).unwrap();
        }
        let with = model.forward(&ids, &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        let mut replaced = Masks::none(nl);
        let m = |name: &str, w: &Tensor| -> Tensor {
            let j = pack.names[1].iter().position(|n| *n == name).unwrap();
            (w + (pack.factors[1][j].1.as_tensor() * 0.5).unwrap()).unwrap()
        };
        replaced.mlp[1] = Some(MlpWeights { ln2: w.ln2.clone(), gate: m("gate", &w.gate), up: m("up", &w.up), down: m("down", &w.down) });
        let reference = model.forward(&ids, &replaced, None).unwrap();
        assert!(max_diff(&base, &with) > 1e-2, "the block should change the output");
        assert!(max_diff(&with, &reference) < 1e-4, "the block differs from the replaced matrices by {}", max_diff(&with, &reference));

        let dir = std::env::temp_dir().join(format!("ap-block-{}", std::process::id()));
        let info = PackInfo { domain: "t".into(), base: "t".into(), layers: nl, rank: 0, scale: pack.scale, params: pack.params(), bytes_4bit: 0, train_tokens: 0, steps: 0, base_ppl: 0.0, ppl: 0.0, base_bits: None, teacher: None, text: None, memory: None, facts: None };
        pack.save(&dir, &info).unwrap();
        let (loaded, _) = Package::load(&dir, &dev).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((loaded.blocks(), loaded.block_scale), (vec![1], 0.5));
        assert!(max_diff(&with, &model.forward(&ids, &loaded.masks(nl, DType::F32).unwrap(), None).unwrap()) < 1e-6);

        // With thin factors on the other matrices too: the block's three replace that layer's three.
        let both = Package::with_blocks(&model, 2, &[1], 0.5, &dev).unwrap();
        assert_eq!(both.names[1].len(), both.names[0].len());
        assert_eq!(both.full[1].iter().filter(|&&f| f).count(), 3);
        assert!(both.full[0].iter().all(|&f| !f));
    }

    /// Summed updates: one package alone is itself, two copies at half weight each are it too, and two different
    /// packages in one pass add their merged weights' changes.
    #[test]
    fn summed_packages_add_their_updates() {
        let model = tiny_model();
        let dev = Device::Cpu;
        let nl = model.cfg.num_hidden_layers;
        let ids = Tensor::new(&[[3u32, 7, 1, 20, 4, 9]], &dev).unwrap();
        let random = || {
            let p = Package::new(&model, 2, &dev).unwrap();
            for (_, b) in p.factors.iter().flatten() {
                b.set(&Tensor::randn(0f32, 0.3, b.shape(), &dev).unwrap()).unwrap();
            }
            p.masks(nl, DType::F32).unwrap()
        };
        let (a, b) = (random(), random());
        let run = |m: &Masks| model.forward(&ids, m, None).unwrap();
        assert!(max_diff(&run(&a), &run(&summed(&[&a], 1.0).unwrap())) < 1e-5);
        assert!(max_diff(&run(&a), &run(&summed(&[&a, &a], 0.5).unwrap())) < 1e-5);
        // Both updates merged into the weights by hand.
        let mut merged = Masks::none(nl);
        for l in 0..nl {
            let w = model.layer_weights(l);
            let (la, lb) = (a.lora[l].as_ref().unwrap(), b.lora[l].as_ref().unwrap());
            let d = |u: &Lora| (u.b.matmul(&u.a).unwrap() * u.scale).unwrap();
            let m = |w: &Tensor, x: &Lora, y: &Lora| (w + d(x)).unwrap().add(&d(y)).unwrap();
            merged.attn[l] = Some(AttnWeights { q: m(&w.q, la.q.as_ref().unwrap(), lb.q.as_ref().unwrap()), k: m(&w.k, la.k.as_ref().unwrap(), lb.k.as_ref().unwrap()), v: m(&w.v, la.v.as_ref().unwrap(), lb.v.as_ref().unwrap()), o: m(&w.o, la.o.as_ref().unwrap(), lb.o.as_ref().unwrap()) });
            merged.mlp[l] = Some(MlpWeights { ln2: w.ln2.clone(), gate: m(&w.gate, la.gate.as_ref().unwrap(), lb.gate.as_ref().unwrap()), up: m(&w.up, la.up.as_ref().unwrap(), lb.up.as_ref().unwrap()), down: m(&w.down, la.down.as_ref().unwrap(), lb.down.as_ref().unwrap()) });
        }
        assert!(max_diff(&run(&summed(&[&a, &b], 1.0).unwrap()), &run(&merged)) < 1e-4);
    }
}

/// Settings for `train_base`.
pub struct BaseSettings {
    pub common: Common,
    /// Folders with train.jsonl and eval.jsonl, one per domain.
    pub data: Vec<PathBuf>,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub eval_every: usize,
    /// Held-out conversations per domain, split into a validation half (choosing the checkpoint) and a test half.
    pub held_out: usize,
    /// Steps a run saved at `common.model` has done already: the windows they drew are skipped and the
    /// learning-rate schedule goes on from there (with a short warm-up, as Adam starts afresh).
    pub resume_step: usize,
    pub out: PathBuf,
}

/// Fine-tunes every weight of a chat model on the conversations of all the `s.data` domains together (windows drawn
/// at random, so each domain counts by its size), in f32 with AdamW. Keeps the checkpoint with the lowest geometric
/// mean of the domains' validation perplexities, reports each domain's test half before and after, and saves a
/// Hugging Face folder (`model.safetensors`, the original's `config.json` and `tokenizer.json`) any command loads.
pub fn train_base(s: &BaseSettings, stop: &AtomicBool, on: &mut dyn FnMut(String)) -> Result<()> {
    on(format!("Loading {} in f32", s.common.model));
    let (mut model, tok) = load_as(&s.common, Some(DType::F32))?;
    let dev = model.device.clone();
    let nl = model.cfg.num_hidden_layers;
    let seq = s.common.seq_len;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (mut train, mut val, mut test, mut names) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for d in &s.data {
        let name = d.file_name().map_or(d.display().to_string(), |n| n.to_string_lossy().into_owned());
        let t = read_chats(&d.join("train.jsonl"), &tok, seq, None)?;
        let mut e = read_chats(&d.join("eval.jsonl"), &tok, seq, Some(s.held_out))?;
        let te = e.split_off(e.len() / 2);
        on(format!("  {name}: {} conversations, {} + {} held out", t.len(), e.len(), te.len()));
        train.extend(t);
        val.push(e);
        test.push(te);
        names.push(name);
    }
    // Shuffled before packing, so a window mixes domains as the steps will.
    let mut rng = Lcg(31);
    for i in (1..train.len()).rev() {
        train.swap(i, (rng.next() * (i + 1) as f32) as usize % (i + 1));
    }
    let windows = pack_windows(&train, seq, pad);
    let none = Masks::none(nl);
    // Checks run each conversation at its own length; trimmed around, so they don't fragment the training's pool.
    let mean_ppl = |model: &Model, sets: &[Vec<Chat>]| -> Result<(f64, Vec<f64>)> {
        crate::trim_gpu_pool(&dev);
        let p = sets.iter().map(|c| perplexity(model, &none, c)).collect::<Result<Vec<f64>>>()?;
        crate::trim_gpu_pool(&dev);
        Ok(((p.iter().map(|x| x.ln()).sum::<f64>() / p.len() as f64).exp(), p))
    };
    let (base_val, _) = mean_ppl(&model, &val)?;
    let (_, base_test) = mean_ppl(&model, &test)?;
    let vars = model.make_trainable_all()?;
    let params: usize = vars.iter().map(|v| v.elem_count()).sum();
    on(format!("{} windows of {seq}; {params} trainable parameters; validation perplexity (geometric mean) {base_val:.3}", windows.len()));

    let mut opt = AdamW::new(vars.clone(), ParamsAdamW { lr: s.lr, weight_decay: 0.01, ..Default::default() })?;
    // Saved at every check that improves, so a run that stops early (or runs out of memory) keeps its best model.
    let save = |model: &Model| -> Result<()> {
        std::fs::create_dir_all(&s.out)?;
        model.save(&s.out.join("model.safetensors"))?;
        for f in ["config.json", "tokenizer.json"] {
            std::fs::copy(crate::model_file(&s.common.model, f)?, s.out.join(f))?;
        }
        Ok(())
    };
    let copy = |vars: &[Var]| vars.iter().map(|v| v.as_tensor().copy()).collect::<candle_core::Result<Vec<_>>>();
    let (mut best, mut snapshot) = ((base_val, 0usize), copy(&vars)?);
    let mut avg = None::<f64>;
    let warm = (s.steps / 20).max(1);
    // The windows are drawn from a fixed sequence, so a resumed run would otherwise see the first run's again.
    for _ in 0..s.resume_step * s.batch {
        rng.next();
    }
    let t0 = std::time::Instant::now();
    for step in s.resume_step + 1..=s.steps {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let lr = if step <= warm { s.lr * step as f64 / warm as f64 } else { s.lr * (1.0 - 0.9 * (step - warm) as f64 / (s.steps - warm).max(1) as f64) };
        let lr = if s.resume_step > 0 { lr * ((step - s.resume_step) as f64 / warm as f64).min(1.0) } else { lr };
        opt.set_learning_rate(lr);
        let pick: Vec<&Chat> = (0..s.batch).map(|_| &windows[(rng.next() * windows.len() as f32) as usize % windows.len()]).collect();
        let ids = Tensor::new(pick.iter().map(|w| w.ids.clone()).collect::<Vec<_>>(), &dev)?;
        let scored = Tensor::new(pick.iter().map(|w| w.scored.iter().map(|&x| x as u8 as f32).collect::<Vec<_>>()).collect::<Vec<_>>(), &dev)?;
        model.grad = true;
        let logits = model.forward(&ids, &none, None)?;
        model.grad = false;
        let (nll, n) = masked_nll(&logits, &ids, &scored)?;
        let loss = (nll / n)?;
        opt.backward_step(&loss)?;
        dev.synchronize()?;
        let l = loss.to_scalar::<f32>()? as f64;
        avg = Some(avg.map_or(l, |a| 0.98 * a + 0.02 * l));
        // In use stays level, but the pool's reserve kept growing (from 9.6 to 18.5 GB over 14,000 steps at batch 2,
        // fragmentation), and with another run on the GPU it ran out of memory. So after the first step it may keep
        // only 1 GB more than that step needed.
        if step == s.resume_step + 1 {
            if let Some((_, reserved)) = crate::gpu_pool_usage(&dev) {
                crate::cap_gpu_pool(&dev, reserved + (1 << 30));
            }
        }
        if step % 50 == 0 {
            let mem = crate::gpu_pool_usage(&dev).map_or(String::new(), |(u, r)| format!(", GPU pool {:.2} GB in use, {:.2} GB reserved", u as f64 / 1e9, r as f64 / 1e9));
            on(format!("step {step}/{}: loss {:.4} (ppl {:.3}), {:.0} s{mem}", s.steps, avg.unwrap(), avg.unwrap().exp(), t0.elapsed().as_secs_f64()));
        }
        if step % s.eval_every == 0 || step == s.steps {
            let (ppl, _) = mean_ppl(&model, &val)?;
            let kept = ppl < best.0;
            if kept {
                best = (ppl, step);
                snapshot = copy(&vars)?;
                save(&model)?;
            }
            on(format!("  validation perplexity {ppl:.3} (base {base_val:.3}){}", if kept { ", kept" } else { "" }));
        }
    }
    for (v, t) in vars.iter().zip(snapshot) {
        v.set(&t)?;
    }
    let (after, per) = mean_ppl(&model, &test)?;
    let before = (base_test.iter().map(|x| x.ln()).sum::<f64>() / base_test.len() as f64).exp();
    on(format!("Test halves, base -> trained (best step {}):", best.1));
    for ((n, b), a) in names.iter().zip(&base_test).zip(&per) {
        on(format!("  {n:12} {b:8.3} -> {a:8.3} ({:+.1}%)", 100.0 * (a / b - 1.0)));
    }
    on(format!("  {:12} {before:8.3} -> {after:8.3} ({:+.1}%)", "mean", 100.0 * (after / before - 1.0)));
    save(&model)?;
    let info = serde_json::json!({
        "from": s.common.model, "data": s.data, "steps": best.1, "resumed_at": s.resume_step, "lr": s.lr, "batch": s.batch, "seq_len": seq,
        "test": names.iter().zip(base_test.iter().zip(&per)).map(|(n, (b, a))| (n.clone(), [*b, *a])).collect::<HashMap<_, _>>(),
    });
    std::fs::write(s.out.join("base-train.json"), serde_json::to_string_pretty(&info)?)?;
    on(format!("Saved {}", s.out.display()));
    Ok(())
}
