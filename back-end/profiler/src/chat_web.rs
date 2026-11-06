//! The browser chat's base model (`front-end/chat/chat.html`): a chat model in `guesser.bin`'s format (src/web.rs) with every
//! layer's matrices at 4 bits, the embedding at int8 and the whole vocabulary (`tok.teacher_ids` is every id), plus
//! `tok.bytes` (u8) and `tok.bytes_ends` (u32 `[vocab]`): each token's bytes, empty for special tokens, so the page
//! can show what it writes. Written as `models/<name>-<hash>.bin` into the published site, with `models/base.json`
//! naming it, so it is cached for good and replaced by publishing a new one.
//!
//! Also writes cases `front-end/chat/chat-selftest.mjs` checks the page against: the prompt's tokens and the last position's
//! logits for a few conversations, from the same 4-bit weights in Rust, with no package and with each package given,
//! and a few tokens written greedily.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::model::{KvCache, Masks, Model};
use crate::{pack, web};

pub struct ExportSettings {
    pub model: String,
    /// The published site (`pack-publish --out`).
    pub out: PathBuf,
    /// Positions the page keeps (its rotary table and each conversation's keys and values).
    pub context: usize,
    /// Published package folders to write test cases for.
    pub packs: Vec<PathBuf>,
    /// Conversations to measure what 4 bits cost on (assistant-token perplexity), with and without the packages.
    pub eval: Option<PathBuf>,
    pub gpu: bool,
    pub selftest: PathBuf,
    /// A hybrid model's embedding (tied to its output layer): 8 bits, or 4.
    pub embed_bits: u32,
    /// Bits of a 4-bit matrix's group scales: 16 (f16), or 8 (a byte into a table of 256 per matrix, 2026-11-06).
    pub scale_bits: u32,
    /// For a hybrid model: the mean square of each layer matrix's input per column, on calibration text
    /// (`scripts/qwen35_reference.py stats`), which its 4-bit scales are chosen by.
    pub input_stats: Option<PathBuf>,
    /// For a hybrid model: layer matrices already rounded to 4 bits (`name` f32, or u8 codes, and `name.scale` f16 per group;
    /// `scripts/qwen35_reference.py gptq`), stored as they are.
    pub rounded: Option<PathBuf>,
    /// For a hybrid model: the tokens to keep (`{"keep": [original ids]}`, `scripts/qwen35_reference.py vocab`); the
    /// rest, their embedding rows and the merges that make them are left out.
    pub keep_tokens: Option<PathBuf>,
    /// For a hybrid model: also write it as the page stores it (every weight as the page computes with it, the
    /// vocabulary as cut) to this folder, as a model the Rust tools load (`pack-train --model <folder>`).
    pub rust_model: Option<PathBuf>,
    /// Write the model as one of the site's other models (base.json's `others`, offered in the chat's settings)
    /// rather than the one the chat starts with; the published packages aren't for it.
    pub as_other: bool,
}

const CHATS: [&[&str]; 4] = [
    &["Hey, how are you?"],
    &["My landlord kept my deposit for normal wear and tear. Can he do that?"],
    &["What should I cook tonight?", "Something quick with chicken, please.", "Sounds good, how long does it take?"],
    // For fact books: one written from the WW2 facts fires here.
    &["Where was Raphael Lemkin born?"],
];

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// Each token's bytes: the byte-level alphabet's characters mapped back (special tokens: none).
fn token_bytes(tok: &Tokenizer, vocab: usize) -> Vec<Vec<u8>> {
    let back: HashMap<char, u8> = web::byte_chars().into_iter().enumerate().map(|(b, c)| (c, b as u8)).collect();
    let special: std::collections::HashSet<u32> = tok.get_added_tokens_decoder().keys().copied().collect();
    (0..vocab as u32)
        .map(|i| if special.contains(&i) { Vec::new() } else { tok.id_to_token(i).map_or(Vec::new(), |t| t.chars().filter_map(|c| back.get(&c).copied()).collect()) })
        .collect()
}

pub fn export(s: &ExportSettings) -> Result<()> {
    let raw: Value = serde_json::from_slice(&std::fs::read(crate::model_file(&s.model, "config.json")?)?)?;
    if raw["model_type"] == "qwen3_5" {
        return export_hybrid(s, &raw);
    }
    let cfg = crate::load_config(&s.model)?;
    if cfg.qk_norm {
        bail!("the page can't run query/key norms (Qwen3) yet");
    }
    let tj: Value = serde_json::from_slice(&std::fs::read(crate::model_file(&s.model, "tokenizer.json")?)?)?;
    let tok = Tokenizer::from_file(crate::model_file(&s.model, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
    let (byte_ids, merges) = web::bpe_tables(&tj)?;
    let mut weights = HashMap::new();
    for f in crate::weight_files(&s.model)? {
        weights.extend(candle_core::safetensors::load(f, &Device::Cpu)?);
    }
    if cfg.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }
    eprintln!("Quantizing {} ({} tensors)", s.model, weights.len());
    let q = web::quantize(&weights, true)?;
    if s.embed_bits != 8 || s.scale_bits != 16 || s.input_stats.is_some() || s.rounded.is_some() || s.keep_tokens.is_some() {
        bail!("--embed-bits, --scale-bits, --input-stats, --rounded and --keep-tokens are for Qwen3.5 models; this model is exported as its packages were trained against");
    }
    let mut page_cfg = cfg.clone();
    page_cfg.weight_bits = Some(4);
    page_cfg.max_position_embeddings = s.context.min(cfg.max_position_embeddings);

    let mut p = web::Packer { header: Vec::new(), data: Vec::new() };
    pack_quantized(&mut p, &q);
    let vocab = cfg.vocab_size;
    p.u16("tok.byte_ids", &[256], &byte_ids);
    p.u16("tok.merges", &[merges.len(), 3], &merges.concat());
    p.u16("tok.teacher_ids", &[vocab], &(0..vocab as u16).collect::<Vec<_>>());
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    for b in token_bytes(&tok, vocab) {
        bytes.extend(b);
        ends.push(bytes.len() as u32);
    }
    p.add("tok.bytes", "u8", &[bytes.len()], &bytes);
    p.u32("tok.bytes_ends", &[vocab], &ends);
    let id = |t: &str| tok.token_to_id(t).with_context(|| format!("{} has no {t}", s.model));
    let meta = json!({
        "config": page_cfg,
        "model": s.model,
        "chat": { "system": pack::SYSTEM, "im_start": id("<|im_start|>")?, "im_end": id("<|im_end|>")?, "stop": [id("<|im_end|>")?, id("<|endoftext|>")?] },
    });
    let file = p.finish(meta);
    let slug = s.model.rsplit('/').next().unwrap_or(&s.model).to_lowercase();
    let path = format!("models/{slug}-{:08x}.bin", fnv64(&file) as u32);
    std::fs::create_dir_all(s.out.join("models"))?;
    std::fs::write(s.out.join(&path), &file)?;
    std::fs::write(s.out.join("models/base.json"), serde_json::to_string_pretty(&json!({ "model": s.model, "path": path, "bytes": file.len() }))?)?;
    eprintln!("Wrote {} ({:.1} MB)", s.out.join(&path).display(), file.len() as f64 / 1e6);

    // The page's weights, back in f32, and what they give.
    let dev = if s.gpu { crate::device(true)? } else { Device::Cpu };
    let nl = cfg.num_hidden_layers;
    let page = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(q.dequantized(&dev)?, DType::F32, &dev))?;
    let packs = s
        .packs
        .iter()
        .map(|d| {
            let (p, info) = pack::Package::load(d, &dev)?;
            if info.memory.is_some() {
                anyhow::bail!("{} has memory layers, which the page doesn't run yet", d.display());
            }
            Ok((d.clone(), p.masks(nl, DType::F32)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let none = Masks::none(nl);
    let last_logits = |m: &Masks, ids: &[u32]| -> Result<Vec<f32>> {
        let l = page.forward(&Tensor::new(ids, &dev)?.unsqueeze(0)?, m, None)?.squeeze(0)?;
        Ok(l.get(ids.len() - 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
    };
    let greedy = |m: &Masks, ids: &[u32], n: usize| -> Result<Vec<u32>> {
        let mut cache = KvCache::new();
        let (mut out, mut next) = (Vec::new(), ids.to_vec());
        for _ in 0..n {
            let l = page.forward_cached(&Tensor::new(next.as_slice(), &dev)?.unsqueeze(0)?, m, &mut cache)?.squeeze(0)?;
            let l = l.get(l.dim(0)? - 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let t = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(t);
            next = vec![t];
        }
        Ok(out)
    };
    let site = |d: &Path| d.strip_prefix(&s.out).unwrap_or(d).display().to_string();
    let mut cases = Vec::new();
    for (i, turns) in CHATS.iter().enumerate() {
        // Users' turns only; the assistant's between them are left empty, as a short test.
        let chat: Vec<String> = turns.iter().enumerate().flat_map(|(j, t)| if j + 1 < turns.len() { vec![t.to_string(), "OK.".into()] } else { vec![t.to_string()] }).collect();
        let prompt = pack::chat_prompt(&tok, &chat);
        let ids = tok.encode(prompt.as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        let mut with = Vec::new();
        for (d, m) in &packs {
            with.push(json!({ "pack": site(d), "logits": last_logits(m, &ids)?, "greedy": if i == 1 || i == 3 { json!(greedy(m, &ids, 12)?) } else { json!(null) } }));
        }
        cases.push(json!({ "chat": chat, "prompt": prompt, "ids": ids, "logits": last_logits(&none, &ids)?, "greedy": greedy(&none, &ids, 12)?, "packs": with }));
        eprintln!("Case {}: {} prompt tokens", i + 1, ids.len());
    }
    let pieces = ["Hello, world!", " naïve café — “quotes” …", "I'm   here\n\nok", "It's 2024: $1,234.56", "emoji 🙂 日本語", "tabs\tand\r\nlines"];
    let tokenizer: Vec<Value> = pieces.iter().map(|t| Ok(json!({ "text": t, "ids": tok.encode(*t, false).map_err(anyhow::Error::msg)?.get_ids() }))).collect::<Result<_>>()?;
    std::fs::write(&s.selftest, serde_json::to_string(&json!({ "model": path, "cases": cases, "tokenizer": tokenizer }))?)?;
    eprintln!("Wrote {}", s.selftest.display());

    if let Some(e) = &s.eval {
        let chats = pack::read_chats(e, &tok, 512, Some(200))?;
        let full = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(weights.into_iter().map(|(k, v)| Ok((k, v.to_device(&dev)?))).collect::<Result<_>>()?, DType::F32, &dev))?;
        println!("Assistant-token perplexity on {} conversations of {}:", chats.len(), e.display());
        println!("  {:30} {:>10} {:>10}", "", "f32", "4-bit page");
        println!("  {:30} {:>10.3} {:>10.3}", "base", pack::perplexity(&full, &none, &chats)?, pack::perplexity(&page, &none, &chats)?);
        for (d, m) in &packs {
            println!("  {:30} {:>10.3} {:>10.3}", site(d), pack::perplexity(&full, m, &chats)?, pack::perplexity(&page, m, &chats)?);
        }
    }
    Ok(())
}

/// Every quantized weight into the file: int8 matrices with a scale per row, f32 vectors, 4-bit matrices with a scale
/// per 32 weights (f16, or a byte into a table of 256).
fn pack_quantized(p: &mut web::Packer, q: &web::Quantized) {
    // The embedding first, whichever form it takes: the GPU binds the file in two windows, the first from the file's
    // start to the embedding's end (chat-gpu.js), so an embedding at 4 bits written after the layers put every layer
    // matrix outside its window (2026-11-06: the phones' 2B answered "!!!!" on the GPU).
    let emb = "model.embed_tokens.weight";
    let i8 = |p: &mut web::Packer, (name, [rows, cols], w, scales): &(String, [usize; 2], Vec<i8>, Vec<f32>)| {
        p.add(name, "i8", &[*rows, *cols], &w.iter().map(|&x| x as u8).collect::<Vec<_>>());
        p.f32(&format!("{name}.scale"), &[*rows], scales);
    };
    let q4 = |p: &mut web::Packer, (name, [rows, cols], packed, scales): &(String, [usize; 2], Vec<u8>, Vec<half::f16>)| {
        p.add(name, "q4", &[*rows, *cols], packed);
        // A scale per group of 32: f16, or (`scales_to_bytes`) a byte into the matrix's table of 256 f32.
        if let Some((bytes, table)) = q.tables.get(name) {
            p.add(&format!("{name}.scale"), "u8", &[*rows, cols / 32], bytes);
            p.f32(&format!("{name}.table"), &[256], table);
        } else {
            p.add(&format!("{name}.scale"), "f16", &[*rows, cols / 32], &scales.iter().flat_map(|s| s.to_bits().to_le_bytes()).collect::<Vec<_>>());
        }
    };
    for m in q.matrices.iter().filter(|m| m.0 == emb) {
        i8(p, m);
    }
    for m in q.q4.iter().filter(|m| m.0 == emb) {
        q4(p, m);
    }
    for m in q.matrices.iter().filter(|m| m.0 != emb) {
        i8(p, m);
    }
    for (name, v) in &q.vectors {
        p.f32(name, &[v.len()], v);
    }
    for m in q.q4.iter().filter(|m| m.0 != emb) {
        q4(p, m);
    }
}

/// The pre-tokenizer's split pattern as a JavaScript regular expression (used with the flags `gu`): Qwen's, its
/// case-blind contractions `(?i:'s|…)` spelled out, since older browsers can't read `(?i:…)`.
fn js_pattern(tj: &Value) -> Result<String> {
    let parts = tj["pre_tokenizer"]["pretokenizers"].as_array().context("the pre-tokenizer isn't a sequence")?;
    let split = parts.iter().find(|p| p["type"] == "Split").context("the pre-tokenizer has no split pattern")?;
    if split["behavior"] != "Isolated" || split["invert"] != false {
        bail!("the pre-tokenizer splits {} (invert {}), not as isolated pieces", split["behavior"], split["invert"]);
    }
    if parts.iter().any(|p| p["type"] == "ByteLevel" && p["use_regex"] != false) || parts.len() != 2 {
        bail!("the pre-tokenizer isn't one split pattern then bytes: {}", tj["pre_tokenizer"]);
    }
    let re = split["pattern"]["Regex"].as_str().context("the split pattern isn't a regex")?;
    let rest = re.strip_prefix("(?i:'s|'t|'re|'ve|'m|'ll|'d)").with_context(|| format!("a split pattern the page can't read: {re}"))?;
    if rest.contains("(?") && !rest.contains("(?!") {
        bail!("a split pattern the page can't read: {re}");
    }
    Ok(format!("'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]){rest}"))
}

/// The tokenizer cut to the tokens in `keep` (original ids; every kept token's merge parts must be kept too),
/// renumbered in their order: its vocabulary, the merges that make kept tokens, and its added tokens.
fn trim_tokenizer(tj: &Value, keep: &std::collections::BTreeSet<u32>) -> Result<Value> {
    let page: HashMap<u32, u32> = keep.iter().enumerate().map(|(i, &o)| (o, i as u32)).collect();
    let vocab: HashMap<String, u32> = serde_json::from_value(tj["model"]["vocab"].clone()).context("reading the vocabulary")?;
    let mut out = tj.clone();
    out["model"]["vocab"] = Value::Object(vocab.iter().filter_map(|(t, i)| page.get(i).map(|p| (t.clone(), json!(p)))).collect());
    let kept = |t: &str| vocab.get(t).is_some_and(|i| page.contains_key(i));
    let mut merges = Vec::new();
    for m in tj["model"]["merges"].as_array().context("no merges")? {
        let (a, b) = match m {
            Value::String(x) => x.split_once(' ').context("a merge without a space")?,
            Value::Array(x) if x.len() == 2 => (x[0].as_str().context("merge")?, x[1].as_str().context("merge")?),
            _ => bail!("can't read merge {m}"),
        };
        if kept(&format!("{a}{b}")) {
            if !kept(a) || !kept(b) {
                bail!("{a:?} + {b:?} is kept but not both its parts");
            }
            merges.push(m.clone());
        }
    }
    out["model"]["merges"] = json!(merges);
    for a in out["added_tokens"].as_array_mut().context("no added tokens")? {
        let o = a["id"].as_u64().context("an added token without an id")? as u32;
        a["id"] = json!(page.get(&o).with_context(|| format!("added token {} isn't kept", a["content"]))?);
    }
    Ok(out)
}

/// Qwen3.5 (`model_type` "qwen3_5"), its text model only (the vision tower and the multi-token prediction head are left
/// out): Gated DeltaNet layers and gated attention layers, which the page runs on the CPU (`Hybrid` in
/// guesser-wasm). As the page reads them: the zero-centred norms (applied as 1 + w) stored as 1 + w, each attention
/// layer's q_proj split into its queries (`q_proj`) and its output gate (`gate_proj`), the DeltaNet's
/// in_proj_qkv and in_proj_z as `qkv_proj` and `z_proj`, A_log as −exp(A_log) (`neg_a`), the DeltaNet's small b and a projections at int8 (`in_b`, `in_a`), its convolution in f32, and the
/// embedding cut to the tokenizer's vocabulary (the rest is padding). The test cases' logits are Rust's, on the
/// weights as the page stores them (`model.rs`'s Qwen3.5, within 4e-5 of PyTorch: `cargo test qwen35_matches_pytorch`),
/// alone and with each package in `--packs`; `scripts/qwen35_reference.py` can write PyTorch's for the base instead.
/// `--rust-model` also writes those weights as a model folder the Rust tools load (`pack-train --model <folder>`).
fn export_hybrid(s: &ExportSettings, raw: &Value) -> Result<()> {
    let c = &raw["text_config"];
    let num = |k: &str| c[k].as_u64().map(|v| v as usize).with_context(|| format!("{} has no text_config.{k}", s.model));
    let (h, layers, nh, nkv, hd) = (num("hidden_size")?, num("num_hidden_layers")?, num("num_attention_heads")?, num("num_key_value_heads")?, num("head_dim")?);
    let (lk, lv, dk, dv, conv) = (num("linear_num_key_heads")?, num("linear_num_value_heads")?, num("linear_key_head_dim")?, num("linear_value_head_dim")?, num("linear_conv_kernel_dim")?);
    let types: Vec<String> = serde_json::from_value(c["layer_types"].clone()).context("reading layer_types")?;
    if types.len() != layers || types.iter().any(|t| t != "linear_attention" && t != "full_attention") {
        bail!("{}: layer types the page doesn't know: {types:?}", s.model);
    }
    if lk > lv || lv % lk != 0 {
        bail!("{}: {lk} DeltaNet key heads for {lv} value heads; each key head serves a whole number of value heads", s.model);
    }
    if lk != lv {
        eprintln!("{}: {lk} DeltaNet key heads for {lv} value heads (each shared by {})", s.model, lv / lk);
    }
    if c["attn_output_gate"] != true || c["tie_word_embeddings"] != true || c["attention_bias"] == true || !c["mlp_only_layers"].as_array().is_none_or(|a| a.is_empty()) {
        bail!("{}: the page runs gated attention without biases and tied embeddings, every layer with its mixer", s.model);
    }
    let rope = &c["rope_parameters"];
    if rope["rope_type"] != "default" {
        bail!("{}: {} rope scaling isn't supported", s.model, rope["rope_type"]);
    }
    let theta = rope["rope_theta"].as_f64().context("no rope_theta")?;
    // Multimodal rotary positions: a text token's three positions (time, height, width) are the same, so the
    // rotation is the plain one over the first `rotary` dimensions of each head.
    let rotary = (hd as f64 * rope["partial_rotary_factor"].as_f64().unwrap_or(1.0)).round() as usize;
    let mut tj: Value = serde_json::from_slice(&std::fs::read(crate::model_file(&s.model, "tokenizer.json")?)?)?;
    // The page's tokens: the kept ones, numbered in their order (each page id's original id in `original`).
    let original: Vec<u32> = match &s.keep_tokens {
        Some(f) => {
            let keep: Value = serde_json::from_slice(&std::fs::read(f).with_context(|| format!("reading {}", f.display()))?)?;
            let keep: std::collections::BTreeSet<u32> = serde_json::from_value(keep["keep"].clone()).context("no `keep` list")?;
            tj = trim_tokenizer(&tj, &keep)?;
            keep.into_iter().collect()
        }
        None => (0..Tokenizer::from_file(crate::model_file(&s.model, "tokenizer.json")?).map_err(anyhow::Error::msg)?.get_vocab_size(true) as u32).collect(),
    };
    let tok: Tokenizer = tj.to_string().parse().map_err(|e: tokenizers::Error| anyhow::anyhow!("the cut tokenizer: {e}"))?;
    let normalize = match tj["normalizer"]["type"].as_str() {
        None => Value::Null,
        Some("NFC") => json!("NFC"),
        Some(n) => bail!("{}: a {n} normalizer, which the page doesn't apply", s.model),
    };
    let pattern = js_pattern(&tj)?;
    let (byte_ids, merges) = web::bpe_tables_wide(&tj)?;
    let vocab = tok.get_vocab_size(true);

    // The files mapped, each tensor read when wanted (a 4B's are 8 GB, and its f32 copy below 16 GB).
    let all = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&crate::weight_files(&s.model)?)? };
    let get = |name: &str| -> Result<Tensor> {
        Ok(all.load(&format!("model.language_model.{name}"), &Device::Cpu).with_context(|| format!("{} has no {name}", s.model))?.to_dtype(DType::F32)?)
    };
    let mut w: HashMap<String, Tensor> = HashMap::new();
    if original.len() != vocab {
        bail!("{} tokens kept, but the tokenizer cut to them has {vocab}", original.len());
    }
    w.insert("model.embed_tokens.weight".into(), get("embed_tokens.weight")?.index_select(&Tensor::new(original.as_slice(), &Device::Cpu)?, 0)?);
    w.insert("model.norm.weight".into(), get("norm.weight")?.affine(1.0, 1.0)?);
    for (l, kind) in types.iter().enumerate() {
        let (from, to) = (|n: &str| format!("layers.{l}.{n}"), |n: &str| format!("model.layers.{l}.{n}"));
        for n in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            w.insert(to(n), get(&from(n))?.affine(1.0, 1.0)?);
        }
        for n in ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"] {
            w.insert(to(n), get(&from(n))?);
        }
        if kind == "full_attention" {
            // Each head's rows: its queries, then its gate.
            let q = get(&from("self_attn.q_proj.weight"))?.reshape((nh, 2, hd, h))?;
            w.insert(to("self_attn.q_proj.weight"), q.narrow(1, 0, 1)?.contiguous()?.reshape((nh * hd, h))?);
            w.insert(to("self_attn.gate_proj.weight"), q.narrow(1, 1, 1)?.contiguous()?.reshape((nh * hd, h))?);
            for n in ["self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"] {
                w.insert(to(n), get(&from(n))?);
            }
            for n in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                w.insert(to(n), get(&from(n))?.affine(1.0, 1.0)?);
            }
        } else {
            // Named …_proj.weight so they are stored at 4 bits, as every layer matrix.
            for (n, page) in [("in_proj_qkv", "qkv_proj"), ("in_proj_z", "z_proj"), ("out_proj", "out_proj")] {
                w.insert(to(&format!("linear_attn.{page}.weight")), get(&from(&format!("linear_attn.{n}.weight")))?);
            }
            w.insert(to("linear_attn.in_b.weight"), get(&from("linear_attn.in_proj_b.weight"))?);
            w.insert(to("linear_attn.in_a.weight"), get(&from("linear_attn.in_proj_a.weight"))?);
            w.insert(to("linear_attn.conv1d.weight"), get(&from("linear_attn.conv1d.weight"))?.flatten_all()?);
            w.insert(to("linear_attn.neg_a"), get(&from("linear_attn.A_log"))?.exp()?.neg()?);
            w.insert(to("linear_attn.dt_bias"), get(&from("linear_attn.dt_bias"))?);
            w.insert(to("linear_attn.norm.weight"), get(&from("linear_attn.norm.weight"))?);
        }
    }
    drop(all);
    eprintln!("Quantizing {} ({} tensors of its text model, the embedding at {} bits)", s.model, w.len(), s.embed_bits);
    let mut q = web::quantize(&w, true)?;
    // Matrices rounded by GPTQ (`--rounded`) are stored as given (KL from the original on held-out teacher answers
    // 0.060); the rest get each group's scale chosen by the error it leaves, weighted by the inputs given their
    // statistics, instead of the largest weight (0.158 -> 0.140, 0.122 weighted).
    let load = |f: &Option<PathBuf>| -> Result<HashMap<String, Tensor>> {
        match f {
            Some(f) => candle_core::safetensors::load(f, &Device::Cpu).with_context(|| format!("reading {}", f.display())),
            None => Ok(HashMap::new()),
        }
    };
    let (stats, rounded) = (load(&s.input_stats)?, load(&s.rounded)?);
    let mut given = 0;
    for (name, [_, cols], packed, scales) in q.q4.iter_mut() {
        if let (Some(v), Some(sc)) = (rounded.get(name.as_str()), rounded.get(&format!("{name}.scale"))) {
            *scales = sc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(half::f16::from_f32).collect();
            // The values (f32), or their codes (u8: value / scale + 8).
            *packed = match v.dtype() {
                DType::U8 => web::pack4_codes(&v.flatten_all()?.to_vec1::<u8>()?),
                _ => web::pack4(&v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, scales),
            }
            .with_context(|| format!("{name} in {}", s.rounded.as_ref().unwrap().display()))?;
            given += 1;
            continue;
        }
        let x = w[name.as_str()].flatten_all()?.to_vec1::<f32>()?;
        let col = stats.get(name.as_str()).map(|t| t.to_dtype(DType::F32)?.to_vec1::<f32>()).transpose()?;
        if let (Some(f), None) = (&s.input_stats, &col) {
            bail!("{} has no statistics for {name}", f.display());
        }
        (*packed, *scales) = web::quantize4_search(&x, *cols, col.as_deref());
    }
    if s.rounded.is_some() {
        eprintln!("{given} of {} layer matrices rounded as given", q.q4.len());
    }
    match s.embed_bits {
        8 => {}
        4 => {
            // As a layer matrix: 4 bits in groups of 32, an f16 scale each. Rounded by GPTQ for its use as the output
            // layer where `--rounded` has it (qwen35_reference.py gptq-embed: the full vocabulary's rows, of which
            // the kept tokens' are taken; rounded to nearest the 2B's embedding cost KL 0.0485 -> 0.0676, 2026-11-06).
            let name = "model.embed_tokens.weight";
            let at = q.matrices.iter().position(|m| m.0 == name).context("no embedding")?;
            q.matrices.remove(at);
            let entry = if let (Some(v), Some(sc)) = (rounded.get(name), rounded.get(&format!("{name}.scale"))) {
                let idx = Tensor::new(original.as_slice(), &Device::Cpu)?;
                let (v, sc) = (v.index_select(&idx, 0)?, sc.index_select(&idx, 0)?);
                let shape = [v.dim(0)?, v.dim(1)?];
                let scales: Vec<half::f16> = sc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(half::f16::from_f32).collect();
                let packed = match v.dtype() {
                    DType::U8 => web::pack4_codes(&v.flatten_all()?.to_vec1::<u8>()?),
                    _ => web::pack4(&v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, &scales),
                }
                .context("the embedding as rounded")?;
                eprintln!("the embedding rounded as given");
                (name.to_string(), shape, packed, scales)
            } else {
                let e = web::quantize(&HashMap::from([("model.layers.embed_proj.weight".to_string(), w[name].clone())]), true)?;
                let (_, shape, packed, scales) = e.q4.into_iter().next().context("the embedding wasn't rounded to 4 bits")?;
                (name.to_string(), shape, packed, scales)
            };
            q.q4.push(entry);
        }
        b => bail!("--embed-bits {b}: 8 or 4"),
    }
    match s.scale_bits {
        16 => {}
        8 => q.scales_to_bytes(),
        b => bail!("--scale-bits {b}: 16 or 8"),
    }
    drop(w);
    let mut p = web::Packer { header: Vec::new(), data: Vec::new() };
    pack_quantized(&mut p, &q);
    p.u32("tok.byte_ids", &[256], &byte_ids);
    p.u32("tok.merges", &[merges.len(), 3], &merges.concat());
    p.u32("tok.teacher_ids", &[vocab], &(0..vocab as u32).collect::<Vec<_>>());
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    for b in token_bytes(&tok, vocab) {
        bytes.extend(b);
        ends.push(bytes.len() as u32);
    }
    p.add("tok.bytes", "u8", &[bytes.len()], &bytes);
    p.u32("tok.bytes_ends", &[vocab], &ends);
    // Each token's id in the model's own tokenizer (for tools; the page doesn't read it).
    p.u32("tok.original_ids", &[vocab], &original);
    let id = |t: &str| tok.token_to_id(t).with_context(|| format!("{} has no {t}", s.model));
    let page_cfg = json!({
        "model_type": "qwen3_5_text",
        "hidden_size": h,
        "intermediate_size": num("intermediate_size")?,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rotary_dim": rotary,
        "rope_theta": theta,
        "rms_norm_eps": c["rms_norm_eps"],
        "vocab_size": vocab,
        "max_position_embeddings": s.context.min(num("max_position_embeddings")?),
        "tie_word_embeddings": true,
        "weight_bits": 4,
        "layer_types": types.clone(),
        "linear_num_heads": lv,
        "linear_num_key_heads": lk,
        "linear_key_head_dim": dk,
        "linear_value_head_dim": dv,
        "linear_conv_kernel_dim": conv,
    });
    let meta = json!({
        "config": page_cfg,
        "model": s.model,
        "tokenizer": { "pattern": pattern, "normalize": normalize, "split_digits": false },
        // No system turn by default; the reply starts after an empty thinking block (non-thinking mode).
        "chat": { "system": null, "im_start": id("<|im_start|>")?, "im_end": id("<|im_end|>")?, "stop": [id("<|im_end|>")?, id("<|endoftext|>")?], "think": [id("<think>")?, id("</think>")?] },
    });
    let file = p.finish(meta);
    let slug = s.model.rsplit('/').next().unwrap_or(&s.model).to_lowercase();
    let path = format!("models/{slug}-{:08x}.bin", fnv64(&file) as u32);
    // The page's file, and base.json naming it (its other keys, such as the site's `context`, kept). 9e4747c dropped
    // these by mistake, so from 2026-11-02 to 11-03 a Qwen3.5 export wrote no page file.
    std::fs::create_dir_all(s.out.join("models"))?;
    std::fs::write(s.out.join(&path), &file)?;
    let base_json = s.out.join("models/base.json");
    let mut base: serde_json::Map<String, Value> = std::fs::read(&base_json).ok().and_then(|t| serde_json::from_slice(&t).ok()).unwrap_or_default();
    if s.as_other {
        let entry = json!({ "model": s.model, "path": path, "bytes": file.len(), "packages": false });
        let mut others: Vec<Value> = base.get("others").and_then(|o| serde_json::from_value(o.clone()).ok()).unwrap_or_default();
        others.retain(|o| o["model"] != entry["model"]);
        others.push(entry);
        base.insert("others".into(), Value::Array(others));
    } else {
        base.insert("model".into(), json!(s.model));
        base.insert("path".into(), json!(path));
        base.insert("bytes".into(), json!(file.len()));
    }
    std::fs::write(&base_json, serde_json::to_string_pretty(&Value::Object(base))?)?;
    eprintln!("Wrote {} ({:.1} MB)", s.out.join(&path).display(), file.len() as f64 / 1e6);
    // `model::Config` with Qwen3.5's layers (`HybridConfig`): norms as stored (1 + w), each attention layer's queries
    // and gate apart, so the Rust model runs the weights as the page does.
    let rust_cfg = json!({
        "model_type": "qwen3_5_text",
        "source": s.model,
        "page_file": path,
        "hidden_size": h,
        "intermediate_size": num("intermediate_size")?,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": c["rms_norm_eps"],
        "rope_theta": theta,
        "max_position_embeddings": num("max_position_embeddings")?.min(32768),
        "tie_word_embeddings": true,
        "qk_norm": true,
        "hybrid": { "layer_types": types, "rotary_dim": rotary, "linear_num_heads": lv, "linear_num_key_heads": lk, "linear_key_head_dim": dk, "linear_value_head_dim": dv, "linear_conv_kernel_dim": conv },
    });
    if let Some(dir) = &s.rust_model {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&rust_cfg)?)?;
        std::fs::write(dir.join("tokenizer.json"), tj.to_string())?;
        candle_core::safetensors::save(&q.dequantized(&Device::Cpu)?, dir.join("model.safetensors"))?;
        eprintln!("Wrote {} (the page's weights, f32, for the Rust tools)", dir.display());
    }
    // The page's weights in Rust (`model.rs`'s Qwen3.5, which `cargo test qwen35_matches_pytorch` checks against
    // PyTorch), and what they give, alone and with each package.
    let dev = if s.gpu { crate::device(true)? } else { Device::Cpu };
    let cfg: crate::model::Config = serde_json::from_value(rust_cfg)?;
    let page = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(q.dequantized(&dev)?, DType::F32, &dev))?;
    let nl = cfg.num_hidden_layers;
    let packs = s.packs.iter().map(|d| Ok((d.clone(), pack::Package::load(d, &dev)?.0.masks(nl, DType::F32)?))).collect::<Result<Vec<_>>>()?;
    let none = Masks::none(nl);
    let last_logits = |m: &Masks, ids: &[u32]| -> Result<Vec<f32>> {
        let l = page.forward(&Tensor::new(ids, &dev)?.unsqueeze(0)?, m, None)?.squeeze(0)?;
        Ok(l.get(ids.len() - 1)?.to_vec1::<f32>()?)
    };
    let greedy = |m: &Masks, ids: &[u32], n: usize| -> Result<Vec<u32>> {
        let mut cache = KvCache::new();
        let (mut out, mut next) = (Vec::new(), ids.to_vec());
        for _ in 0..n {
            let l = page.forward_cached_last(&Tensor::new(next.as_slice(), &dev)?.unsqueeze(0)?, m, &mut cache)?.squeeze(0)?.to_vec1::<f32>()?;
            let t = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(t);
            next = vec![t];
        }
        Ok(out)
    };
    let site = |d: &Path| d.strip_prefix(&s.out).unwrap_or(d).display().to_string();
    let mut cases = Vec::new();
    for (i, turns) in CHATS.iter().enumerate() {
        let chat: Vec<String> = turns.iter().enumerate().flat_map(|(j, t)| if j + 1 < turns.len() { vec![t.to_string(), "OK.".into()] } else { vec![t.to_string()] }).collect();
        let prompt = pack::chat_prompt(&tok, &chat);
        let ids = tok.encode(prompt.as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        let mut with = Vec::new();
        for (d, m) in &packs {
            with.push(json!({ "pack": site(d), "logits": last_logits(m, &ids)?, "greedy": if i == 1 || i == 3 { json!(greedy(m, &ids, 12)?) } else { json!(null) } }));
        }
        cases.push(json!({ "chat": chat, "prompt": prompt, "ids": ids, "logits": last_logits(&none, &ids)?, "greedy": greedy(&none, &ids, 12)?, "packs": with }));
        eprintln!("Case {}: {} prompt tokens", i + 1, ids.len());
    }
    let pieces = [
        "Hello, world!", " naïve café — “quotes” …", "I'm   here\n\nok", "It's 2024: $1,234.56", "emoji 🙂 日本語", "tabs\tand\r\nlines",
        "I'M SURE YOU'LL", "cafe\u{301} and e\u{301}clair", "x+y=z, -word, (a)b", "a\n\n\n  b\n", "  two  spaces  ", "३४५ ١٢٣ 12345",
    ];
    let tokenizer: Vec<Value> = pieces.iter().map(|t| Ok(json!({ "text": t, "ids": tok.encode(*t, false).map_err(anyhow::Error::msg)?.get_ids() }))).collect::<Result<_>>()?;
    let stem = s.selftest.file_stem().map_or("chat-selftest".into(), |x| x.to_string_lossy().to_string());
    let selftest = s.selftest.with_file_name(format!("{stem}-{slug}.json"));
    std::fs::write(&selftest, serde_json::to_string(&json!({ "model": path, "cases": cases, "tokenizer": tokenizer }))?)?;
    eprintln!("Wrote {} (PyTorch's logits for the base instead: runs/tts-venv312/bin/python -I scripts/qwen35_reference.py {} {} {})", selftest.display(), s.model, s.out.join(&path).display(), selftest.display());
    Ok(())
}
