//! Turn a compressed model (the original weights plus `Masks`) into one that is physically smaller.
//!
//! Masks only multiply removed parts by zero, so the model keeps its size. Here every removed part is
//! taken out of the weights instead:
//!
//! - FFN neurons that are masked out or whose down_proj column is zero lose their gate/up rows and down column,
//!   so each layer gets its own intermediate size.
//! - Attention heads that are masked out or whose q rows or o_proj columns are zero lose those rows/columns,
//!   and key/value heads no remaining query head reads are dropped. Heads can go unevenly from the kv groups,
//!   so each layer stores which kv head every remaining query head uses.
//! - Low-rank weights (from `attn` low rank or `linearize`) are stored as two factors, which is where their
//!   saving comes from. They are found numerically, so masks must come from an f32 model: bf16 rounding
//!   makes every matrix look full rank.
//! - Skipped layers are left out; layers with nothing left of their attention or FFN skip that half.
//!
//! The result is saved as `config.json` (the Llama config plus a per-layer description), `model.safetensors`
//! and `tokenizer.json`, and loaded by `CompactModel::load`. Hugging Face transformers can't read it, since
//! Llama there needs every layer the same size.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::linearize::to_mat;
use crate::model::{Config, KvCache, LayerWeights, Masks, Model, attend, causal_mask, linear_ffn, rope, rope_tables};

/// A weight matrix, stored whole or as two low-rank factors (`x → down → up`).
enum Proj {
    Dense(Linear),
    Factored { down: Linear, up: Linear },
}

impl Proj {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Proj::Dense(l) => l.forward(x),
            Proj::Factored { down, up } => up.forward(&down.forward(x)?),
        }
    }

    fn tensors(&self, name: &str, out: &mut Vec<(String, Tensor)>) {
        match self {
            Proj::Dense(l) => out.push((format!("{name}.weight"), l.weight().clone())),
            Proj::Factored { down, up } => {
                out.push((format!("{name}.down.weight"), down.weight().clone()));
                out.push((format!("{name}.up.weight"), up.weight().clone()));
            }
        }
    }

    fn load(t: &mut Tensors, name: &str) -> Result<Self> {
        match t.take(&format!("{name}.weight")) {
            Some(w) => Ok(Proj::Dense(Linear::new(w, None))),
            None => Ok(Proj::Factored { down: Linear::new(t.need(&format!("{name}.down.weight"))?, None), up: Linear::new(t.need(&format!("{name}.up.weight"))?, None) }),
        }
    }

    /// Rank if factored.
    fn rank(&self) -> Option<usize> {
        match self {
            Proj::Dense(_) => None,
            Proj::Factored { down, .. } => Some(down.weight().dim(0).unwrap_or(0)),
        }
    }
}

/// Stores `w` `[m, n]` (f32, CPU) as two factors if its numerical rank makes that smaller, else whole.
///
/// A randomized range finder with k = the break-even rank columns captures W's whole range exactly when its
/// rank is below k; then an SVD of the small k×n projection gives the exact rank and factors.
fn factor(w: &Tensor) -> Result<Proj> {
    let (m, n) = w.dims2()?;
    let k = (m * n) / (m + n);
    let dense = || Ok(Proj::Dense(Linear::new(w.clone(), None)));
    if k < 2 {
        return dense();
    }
    let norm = w.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? as f64;
    if norm == 0.0 {
        return dense();
    }
    let omega = Tensor::randn(0f32, 1.0, (n, k), w.device())?;
    let y = to_mat(&w.matmul(&omega)?)?;
    let q = y.qr().q(); // [m, k]
    let wm = to_mat(w)?;
    let b = q.transpose() * &wm; // [k, n]
    let resid = (&wm - &q * &b).norm() / norm;
    if resid > 1e-4 {
        return dense();
    }
    let svd = b.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let s = &svd.singular_values;
    let smax = s.max();
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    let r = order.iter().take_while(|&&i| s[i] > 1e-5 * smax).count().max(1);
    if r * (m + n) >= m * n {
        return dense();
    }
    let ur = DMatrix::from_fn(k, r, |i, j| u[(i, order[j])]);
    let up = &q * ur; // [m, r]
    let down = DMatrix::from_fn(r, n, |i, j| s[order[i]] * vt[(order[i], j)]); // [r, n]
    let t = |a: &DMatrix<f64>| -> Result<Tensor> {
        let v: Vec<f32> = a.transpose().as_slice().iter().map(|&x| x as f32).collect(); // row-major
        Ok(Tensor::from_vec(v, (a.nrows(), a.ncols()), w.device())?)
    };
    Ok(Proj::Factored { down: Linear::new(t(&down)?, None), up: Linear::new(t(&up)?, None) })
}

struct Attn {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    n_heads: usize,
    /// Kv head of each query head, as given and as an index tensor (`None` for the usual equal groups).
    kv_map: Vec<usize>,
    kv_index: Option<Tensor>,
}

enum Ffn {
    Mlp { gate: Linear, up: Linear, down: Linear },
    /// A linear stand-in (see `linearize`) with its bias and its fixed position-0 output.
    Linear { w: Proj, bias: Tensor, first: Tensor },
}

struct Layer {
    ln1: RmsNorm,
    attn: Option<Attn>,
    ln2: RmsNorm,
    ffn: Option<Ffn>,
}

/// Per-layer facts saved in config.json that the tensor shapes don't tell.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LayerSpec {
    /// Kv head used by each query head; empty when the layer has no attention left.
    pub kv_map: Vec<usize>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Spec {
    /// Hugging Face id of the model this was compressed from.
    pub source: String,
    pub layers: Vec<LayerSpec>,
}

/// A compressed model with every layer its own size. Inference only.
pub struct CompactModel {
    embed: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    pub cfg: Config,
    pub spec: Spec,
    pub device: Device,
}

/// Whether kv_map is the usual GQA layout: equal consecutive groups of query heads per kv head.
fn standard_map(map: &[usize]) -> bool {
    let n_kv = map.iter().max().map_or(0, |m| m + 1);
    n_kv > 0 && map.len().is_multiple_of(n_kv) && map.iter().enumerate().all(|(i, &g)| g == i / (map.len() / n_kv))
}

fn index_tensor(map: &[usize], device: &Device) -> Result<Option<Tensor>> {
    if standard_map(map) {
        return Ok(None);
    }
    Ok(Some(Tensor::new(map.iter().map(|&g| g as u32).collect::<Vec<_>>(), device)?))
}

fn to_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?)
}

fn select(t: &Tensor, dim: usize, idx: &[usize]) -> Result<Tensor> {
    let idx = Tensor::new(idx.iter().map(|&i| i as u32).collect::<Vec<_>>(), t.device())?;
    Ok(t.index_select(&idx, dim)?.contiguous()?)
}

/// Squared norm of each row of `t` `[rows, cols]` (dim 1) or each column (dim 0).
fn sq_norms(t: &Tensor, over: usize) -> Result<Vec<f32>> {
    to_vec(&t.sqr()?.sum(over)?)
}

/// One original layer, with its masks applied, as a compact layer. `masks` is `None` for inserted layers.
fn compact_layer(cfg: &Config, w: LayerWeights, masks: Option<(&Masks, usize)>) -> Result<(Layer, LayerSpec)> {
    let cpu = |t: &Tensor| -> Result<Tensor> { Ok(t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?) };
    let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.n_kv_heads(), cfg.head_dim());
    let pick = |f: fn(&Masks) -> &Vec<Option<Tensor>>| masks.and_then(|(m, i)| f(m)[i].as_ref());
    let replaced = masks.and_then(|(m, i)| m.attn[i].as_ref());
    let (q, k, v, mut o) = match replaced {
        Some(a) => (cpu(&a.q)?, cpu(&a.k)?, cpu(&a.v)?, cpu(&a.o)?),
        None => (cpu(&w.q)?, cpu(&w.k)?, cpu(&w.v)?, cpu(&w.o)?),
    };
    let h = q.dim(1)?;

    // Attention: scale o_proj by the head mask, then keep heads with something left in q and o.
    let head_mask = match pick(|m| &m.heads) {
        Some(m) => to_vec(m)?,
        None => vec![1.0; nh],
    };
    if head_mask.iter().any(|&x| x != 1.0) {
        let scale: Vec<f32> = head_mask.iter().flat_map(|&s| std::iter::repeat_n(s, hd)).collect();
        o = o.broadcast_mul(&Tensor::new(scale, &Device::Cpu)?.unsqueeze(0)?)?;
    }
    let q_rows = sq_norms(&q, 1)?;
    let o_cols = sq_norms(&o, 0)?;
    let block = |v: &[f32], j: usize| v[j * hd..(j + 1) * hd].iter().sum::<f32>();
    let heads: Vec<usize> = (0..nh).filter(|&j| head_mask[j] != 0.0 && block(&q_rows, j) > 0.0 && block(&o_cols, j) > 0.0).collect();
    let rep = nh / nkv;
    let mut groups: Vec<usize> = heads.iter().map(|&j| j / rep).collect();
    groups.dedup();
    let kv_map: Vec<usize> = heads.iter().map(|&j| groups.iter().position(|&g| g == j / rep).unwrap()).collect();
    let attn = if heads.is_empty() {
        None
    } else {
        let rows = |hs: &[usize]| hs.iter().flat_map(|&j| j * hd..(j + 1) * hd).collect::<Vec<_>>();
        let (qr, kvr) = (rows(&heads), rows(&groups));
        Some(Attn {
            q: factor(&select(&q, 0, &qr)?)?,
            k: factor(&select(&k, 0, &kvr)?)?,
            v: factor(&select(&v, 0, &kvr)?)?,
            o: factor(&select(&o, 1, &qr)?)?,
            n_heads: heads.len(),
            kv_index: index_tensor(&kv_map, &Device::Cpu)?,
            kv_map: kv_map.clone(),
        })
    };

    let ffn = match pick(|m| &m.ffn_linear) {
        Some(lin) => {
            let lin = cpu(lin)?;
            Some(Ffn::Linear {
                w: factor(&lin.narrow(1, 0, h)?.contiguous()?)?,
                bias: lin.narrow(1, h, 1)?.squeeze(1)?.contiguous()?,
                first: lin.narrow(1, h + 1, 1)?.squeeze(1)?.contiguous()?,
            })
        }
        None => {
            let mut down = cpu(pick(|m| &m.down).unwrap_or(&w.down))?;
            let (gate, up) = (cpu(&w.gate)?, cpu(&w.up)?);
            let n = gate.dim(0)?;
            let mask = match pick(|m| &m.ffn) {
                Some(m) => to_vec(m)?,
                None => vec![1.0; n],
            };
            if mask.iter().any(|&x| x != 1.0) {
                down = down.broadcast_mul(&Tensor::new(mask.clone(), &Device::Cpu)?.unsqueeze(0)?)?;
            }
            let (dc, ur, gr) = (sq_norms(&down, 0)?, sq_norms(&up, 1)?, sq_norms(&gate, 1)?);
            let keep: Vec<usize> = (0..n).filter(|&j| mask[j] != 0.0 && dc[j] > 0.0 && ur[j] > 0.0 && gr[j] > 0.0).collect();
            if keep.is_empty() {
                None
            } else {
                Some(Ffn::Mlp { gate: Linear::new(select(&gate, 0, &keep)?, None), up: Linear::new(select(&up, 0, &keep)?, None), down: Linear::new(select(&down, 1, &keep)?, None) })
            }
        }
    };
    let layer = Layer { ln1: RmsNorm::new(cpu(&w.ln1)?, cfg.rms_norm_eps), attn, ln2: RmsNorm::new(cpu(&w.ln2)?, cfg.rms_norm_eps), ffn };
    Ok((layer, LayerSpec { kv_map: if heads.is_empty() { Vec::new() } else { kv_map } }))
}

/// safetensors contents by name, handed out one by one so leftovers can be reported.
struct Tensors(HashMap<String, Tensor>);

impl Tensors {
    fn take(&mut self, name: &str) -> Option<Tensor> {
        self.0.remove(name)
    }

    fn need(&mut self, name: &str) -> Result<Tensor> {
        self.take(name).with_context(|| format!("model.safetensors is missing {name}"))
    }
}

impl CompactModel {
    /// Builds the compact form of `model` run with `masks`, on the CPU in f32. Masks must be f32 (see the
    /// module docs). Inserted layers that are switched on are kept as ordinary layers.
    pub fn from_masked(model: &Model, masks: &Masks, source: &str) -> Result<Self> {
        if model.vocab_map.is_some() {
            bail!("a tiny student can't be exported: it has its own smaller vocabulary");
        }
        let all_f32 = masks.ffn.iter().chain(&masks.heads).chain(&masks.down).chain(&masks.ffn_linear).flatten().all(|t| t.dtype() == DType::F32)
            && masks.attn.iter().flatten().all(|a| a.q.dtype() == DType::F32);
        if !all_f32 {
            bail!("export needs masks built from an f32 model: low-rank weights can't be told apart from full ones in bf16");
        }
        if model.cfg.repeat() > 1 {
            bail!("a model whose layers run more than once (layer_repeat) can't be exported");
        }
        if model.stream.is_some() {
            bail!("a model with an addressable stream (stream_slots) can't be exported");
        }
        if model.cfg.attn_gate || model.cfg.ngram_buckets.is_some() || model.cfg.qk_norm {
            bail!("a model with gated attention, n-gram input embeddings or query/key norms (Qwen3) can't be exported");
        }
        if masks.mlp.iter().any(Option::is_some) {
            bail!("export can't save layers whose FFN was replaced by another one");
        }
        let cfg = model.cfg.clone();
        let (mut layers, mut specs) = (Vec::new(), Vec::new());
        for i in 0..cfg.num_hidden_layers {
            if !masks.skip[i] {
                let (l, s) = compact_layer(&cfg, model.layer_weights(i), Some((masks, i)))?;
                layers.push(l);
                specs.push(s);
            }
            for j in (0..model.added.len()).filter(|&j| model.added[j].after == i && !masks.added_off.get(j).copied().unwrap_or(false)) {
                let (l, s) = compact_layer(&cfg, model.added_weights(j), None)?;
                layers.push(l);
                specs.push(s);
            }
        }
        let cpu = |t: Tensor| -> Result<Tensor> { Ok(t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?) };
        let (norm, lm_head) = model.unembedding();
        let embed = cpu(model.embeddings())?;
        let lm_head = if cfg.tie_word_embeddings { embed.clone() } else { cpu(lm_head)? };
        let mut cfg = cfg;
        cfg.num_hidden_layers = layers.len();
        let (cos, sin) = rope_tables(&cfg, DType::F32, &Device::Cpu)?;
        Ok(Self {
            embed: Embedding::new(embed, cfg.hidden_size),
            layers,
            norm: RmsNorm::new(cpu(norm)?, cfg.rms_norm_eps),
            lm_head: Linear::new(lm_head, None),
            cos,
            sin,
            spec: Spec { source: source.to_string(), layers: specs },
            cfg,
            device: Device::Cpu,
        })
    }

    /// Every tensor under its saved name.
    fn named(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![("model.embed_tokens.weight".to_string(), self.embed.embeddings().clone()), ("model.norm.weight".to_string(), self.norm.weight().clone())];
        if !self.cfg.tie_word_embeddings {
            out.push(("lm_head.weight".into(), self.lm_head.weight().clone()));
        }
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            if let Some(a) = &l.attn {
                out.push((format!("{p}.input_layernorm.weight"), l.ln1.weight().clone()));
                for (n, w) in [("q_proj", &a.q), ("k_proj", &a.k), ("v_proj", &a.v), ("o_proj", &a.o)] {
                    w.tensors(&format!("{p}.self_attn.{n}"), &mut out);
                }
            }
            match &l.ffn {
                Some(Ffn::Mlp { gate, up, down }) => {
                    for (n, w) in [("gate_proj", gate), ("up_proj", up), ("down_proj", down)] {
                        out.push((format!("{p}.mlp.{n}.weight"), w.weight().clone()));
                    }
                }
                Some(Ffn::Linear { w, bias, first }) => {
                    w.tensors(&format!("{p}.mlp.linear"), &mut out);
                    out.push((format!("{p}.mlp.linear.bias"), bias.clone()));
                    out.push((format!("{p}.mlp.first"), first.clone()));
                }
                None => {}
            }
            if l.ffn.is_some() {
                out.push((format!("{p}.post_attention_layernorm.weight"), l.ln2.weight().clone()));
            }
        }
        out
    }

    /// The dtype the weights are in.
    pub fn embed_dtype(&self) -> DType {
        self.embed.embeddings().dtype()
    }

    /// Number of stored parameters.
    pub fn params(&self) -> usize {
        self.named().iter().map(|(_, t)| t.elem_count()).sum()
    }

    /// One line per layer: heads, kv heads, FFN size or kind, low-rank factors.
    pub fn describe_layers(&self) -> Vec<String> {
        self.layers
            .iter()
            .map(|l| {
                let attn = match &l.attn {
                    None => "no attention".to_string(),
                    Some(a) => {
                        let n_kv = a.kv_map.iter().max().map_or(0, |m| m + 1);
                        let ranks: Vec<String> =
                            [("q", &a.q), ("k", &a.k), ("v", &a.v), ("o", &a.o)].iter().filter_map(|(n, p)| p.rank().map(|r| format!("{n}:r{r}"))).collect();
                        let ranks = if ranks.is_empty() { String::new() } else { format!(" [{}]", ranks.join(" ")) };
                        format!("{:>2} heads / {} kv{ranks}", a.n_heads, n_kv)
                    }
                };
                let ffn = match &l.ffn {
                    None => "no FFN".to_string(),
                    Some(Ffn::Mlp { gate, .. }) => format!("FFN {} neurons", gate.weight().dim(0).unwrap_or(0)),
                    Some(Ffn::Linear { w, .. }) => match w.rank() {
                        Some(r) => format!("linear FFN rank {r}"),
                        None => "linear FFN full rank".into(),
                    },
                };
                format!("{attn:<30} {ffn}")
            })
            .collect()
    }

    /// Writes `config.json`, `model.safetensors` (in `dtype`) and a copy of `tokenizer` into `dir`.
    pub fn save(&self, dir: &Path, dtype: DType, tokenizer: Option<&Path>) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let mut cfg = serde_json::to_value(&self.cfg)?;
        cfg["model_type"] = "llama".into();
        cfg["activation_profiler"] = serde_json::to_value(&self.spec)?;
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        let tensors = self.named().into_iter().map(|(n, t)| Ok((n, t.to_dtype(dtype)?))).collect::<Result<HashMap<_, _>>>()?;
        candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))?;
        if let Some(t) = tokenizer {
            std::fs::copy(t, dir.join("tokenizer.json")).with_context(|| format!("copying {}", t.display()))?;
        }
        Ok(())
    }

    /// Whether `dir` holds a model written by `save`.
    pub fn is_compact_dir(dir: &Path) -> bool {
        std::fs::read(dir.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|v| v.get("activation_profiler").is_some())
    }

    /// Loads a model written by `save`, converted to `dtype` on `device`.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).with_context(|| format!("reading {}/config.json", dir.display()))?)?;
        let cfg: Config = serde_json::from_value(raw.clone())?;
        let spec: Spec = serde_json::from_value(raw.get("activation_profiler").cloned().context("not a compressed model: config.json has no activation_profiler section")?)?;
        if spec.layers.len() != cfg.num_hidden_layers {
            bail!("config.json describes {} layers but num_hidden_layers is {}", spec.layers.len(), cfg.num_hidden_layers);
        }
        let file = dir.join("model.safetensors");
        let tensors = candle_core::safetensors::load(&file, device).with_context(|| format!("reading {}", file.display()))?;
        Self::from_tensors(cfg, spec, tensors, dtype, device)
    }

    /// A copy in `dtype` on `device` (models are built on the CPU in f32).
    pub fn to(&self, dtype: DType, device: &Device) -> Result<Self> {
        let tensors = self.named().into_iter().map(|(n, t)| Ok((n, t.to_device(device)?))).collect::<Result<_>>()?;
        Self::from_tensors(self.cfg.clone(), self.spec.clone(), tensors, dtype, device)
    }

    /// Assembles a model from tensors named as `save` writes them.
    fn from_tensors(cfg: Config, spec: Spec, tensors: HashMap<String, Tensor>, dtype: DType, device: &Device) -> Result<Self> {
        let mut t = Tensors(tensors.into_iter().map(|(n, x)| Ok((n, x.to_dtype(dtype)?.to_device(device)?))).collect::<Result<_>>()?);
        let eps = cfg.rms_norm_eps;
        let mut layers = Vec::new();
        for (i, s) in spec.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let ones = || Tensor::ones(cfg.hidden_size, dtype, device);
            let attn = if s.kv_map.is_empty() {
                None
            } else {
                Some(Attn {
                    q: Proj::load(&mut t, &format!("{p}.self_attn.q_proj"))?,
                    k: Proj::load(&mut t, &format!("{p}.self_attn.k_proj"))?,
                    v: Proj::load(&mut t, &format!("{p}.self_attn.v_proj"))?,
                    o: Proj::load(&mut t, &format!("{p}.self_attn.o_proj"))?,
                    n_heads: s.kv_map.len(),
                    kv_index: index_tensor(&s.kv_map, device)?,
                    kv_map: s.kv_map.clone(),
                })
            };
            let ln1 = if attn.is_some() { t.need(&format!("{p}.input_layernorm.weight"))? } else { ones()? };
            let ffn = if let Some(gate) = t.take(&format!("{p}.mlp.gate_proj.weight")) {
                Some(Ffn::Mlp { gate: Linear::new(gate, None), up: Linear::new(t.need(&format!("{p}.mlp.up_proj.weight"))?, None), down: Linear::new(t.need(&format!("{p}.mlp.down_proj.weight"))?, None) })
            } else if let Some(bias) = t.take(&format!("{p}.mlp.linear.bias")) {
                Some(Ffn::Linear { w: Proj::load(&mut t, &format!("{p}.mlp.linear"))?, bias, first: t.need(&format!("{p}.mlp.first"))? })
            } else {
                None
            };
            let ln2 = if ffn.is_some() { t.need(&format!("{p}.post_attention_layernorm.weight"))? } else { ones()? };
            layers.push(Layer { ln1: RmsNorm::new(ln1, eps), attn, ln2: RmsNorm::new(ln2, eps), ffn });
        }
        let embed = t.need("model.embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings { embed.clone() } else { t.need("lm_head.weight")? };
        let norm = t.need("model.norm.weight")?;
        if let Some(extra) = t.0.keys().next() {
            bail!("model.safetensors has a tensor this config doesn't use: {extra}");
        }
        let (cos, sin) = rope_tables(&cfg, dtype, device)?;
        Ok(Self {
            embed: Embedding::new(embed, cfg.hidden_size),
            layers,
            norm: RmsNorm::new(norm, eps),
            lm_head: Linear::new(lm_head, None),
            cos,
            sin,
            cfg,
            spec,
            device: device.clone(),
        })
    }

    /// Full-sequence forward pass returning logits `[b, t, vocab]`.
    pub fn forward(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        self.forward_inner(ids, None)
    }

    /// Forward pass over tokens that follow the positions already in `cache`; see `Model::forward_cached`.
    pub fn forward_cached(&self, ids: &Tensor, cache: &mut KvCache) -> candle_core::Result<Tensor> {
        let t = ids.dim(1)?;
        let logits = self.forward_inner(ids, Some(cache))?;
        cache.len += t;
        Ok(logits)
    }

    fn forward_inner(&self, ids: &Tensor, mut cache: Option<&mut KvCache>) -> candle_core::Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let offset = cache.as_ref().map_or(0, |c| c.len);
        if offset + t > self.cfg.max_position_embeddings {
            candle_core::bail!("{} positions is more than the model's {}", offset + t, self.cfg.max_position_embeddings);
        }
        let hd = self.cfg.head_dim();
        let mut h = self.embed.forward(ids)?;
        let (cos, sin) = (self.cos.narrow(0, offset, t)?, self.sin.narrow(0, offset, t)?);
        let mask = causal_mask(t, offset, h.dtype(), &self.device)?;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(a) = &l.attn {
                let x = l.ln1.forward(&h)?;
                let split = |y: Tensor, n: usize| y.reshape((b, t, n, hd))?.transpose(1, 2)?.contiguous();
                let n_kv = a.kv_map.iter().max().map_or(0, |m| m + 1);
                let q = rope(&split(a.q.forward(&x)?, a.n_heads)?, &cos, &sin, false)?;
                let k = rope(&split(a.k.forward(&x)?, n_kv)?, &cos, &sin, false)?;
                let v = split(a.v.forward(&x)?, n_kv)?;
                let slot = cache.as_deref_mut().map(|c| c.slot(i));
                let y = attend(&q, k, v, a.kv_index.as_ref(), mask.as_ref(), slot, false)?;
                h = (h + a.o.forward(&y.transpose(1, 2)?.reshape((b, t, a.n_heads * hd))?)?)?;
            }
            if let Some(f) = &l.ffn {
                let x = l.ln2.forward(&h)?;
                let m = match f {
                    Ffn::Mlp { gate, up, down } => down.forward(&(gate.forward(&x)?.silu()? * up.forward(&x)?)?)?,
                    Ffn::Linear { w, bias, first } => linear_ffn(&x, offset, |x| w.forward(x)?.broadcast_add(bias), first)?,
                };
                h = (h + m)?;
            }
        }
        self.lm_head.forward(&self.norm.forward(&h)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::AttnWeights;
    use crate::model::tests::{max_diff, tiny_model};

    fn ids() -> Tensor {
        Tensor::new((0..11u32).map(|i| (i * 7 + 2) % 50).collect::<Vec<_>>(), &Device::Cpu).unwrap().unsqueeze(0).unwrap()
    }

    /// `w` projected onto a random rank-`r` subspace of its outputs, like the low-rank methods produce.
    fn low_rank(w: &Tensor, r: usize) -> Tensor {
        let m = w.dim(0).unwrap();
        let basis = Tensor::randn(0f32, 1.0, (m, r), &Device::Cpu).unwrap();
        let q = to_mat(&basis).unwrap().qr().q();
        let q = Tensor::from_vec(q.transpose().as_slice().iter().map(|&x| x as f32).collect::<Vec<_>>(), (m, r), &Device::Cpu).unwrap();
        q.matmul(&q.t().unwrap().matmul(w).unwrap()).unwrap()
    }

    fn zero_rows(w: &Tensor, rows: std::ops::Range<usize>) -> Tensor {
        let keep: Vec<f32> = (0..w.dim(0).unwrap()).map(|i| (!rows.contains(&i)) as u8 as f32).collect();
        w.broadcast_mul(&Tensor::new(keep, &Device::Cpu).unwrap().unsqueeze(1).unwrap()).unwrap()
    }

    /// Masks touching every kind of compression in the three layers of the tiny model.
    fn mixed_masks(model: &Model) -> Masks {
        let (h, hd) = (model.cfg.hidden_size, model.cfg.head_dim());
        let mut m = Masks::none(3);
        // Layer 0: heads 2 and 3 removed (their whole kv group goes), merged FFN with zeroed down columns,
        // and a mask that both removes and rescales neurons.
        let w = model.layer_weights(0);
        let o_t = zero_rows(&w.o.t().unwrap(), 2 * hd..4 * hd).t().unwrap().contiguous().unwrap();
        m.attn[0] = Some(AttnWeights { q: zero_rows(&w.q, 2 * hd..4 * hd), k: w.k.clone(), v: w.v.clone(), o: o_t });
        m.down[0] = Some(zero_rows(&w.down.t().unwrap(), 0..10).t().unwrap().contiguous().unwrap());
        m.ffn[0] = Some(Tensor::new((0..64).map(|j| [1.0f32, 0.0, 0.5][j % 3]).collect::<Vec<_>>(), &Device::Cpu).unwrap());
        // Layer 1: low-rank q/k/v/o and a rank-4 linear FFN.
        let w = model.layer_weights(1);
        m.attn[1] = Some(AttnWeights { q: low_rank(&w.q, 3), k: low_rank(&w.k, 3), v: low_rank(&w.v, 3), o: low_rank(&w.o, 3) });
        let lin = Tensor::randn(0f32, 0.3, (h, h + 1), &Device::Cpu).unwrap();
        let lin = Tensor::cat(&[&low_rank(&lin.narrow(1, 0, h).unwrap().contiguous().unwrap(), 4), &lin.narrow(1, h, 1).unwrap(), &Tensor::randn(0f32, 1.0, (h, 1), &Device::Cpu).unwrap()], 1).unwrap();
        m.ffn_linear[1] = Some(lin);
        // Layer 2: one head masked out, which leaves the kv groups uneven (heads 0 | 2, 3).
        m.heads[2] = Some(Tensor::new(&[1f32, 0.0, 1.0, 1.0], &Device::Cpu).unwrap());
        m
    }

    #[test]
    fn factor_finds_low_rank_and_keeps_full_rank_whole() {
        let w = Tensor::randn(0f32, 1.0, (40, 30), &Device::Cpu).unwrap();
        assert!(factor(&w).unwrap().rank().is_none());
        let lr = low_rank(&w, 5);
        let p = factor(&lr).unwrap();
        assert_eq!(p.rank(), Some(5));
        let x = Tensor::randn(0f32, 1.0, (3, 30), &Device::Cpu).unwrap();
        assert!(max_diff(&p.forward(&x).unwrap(), &x.matmul(&lr.t().unwrap()).unwrap()) < 1e-4);
        // Rank too high to pay off as factors.
        assert!(factor(&low_rank(&w, 20)).unwrap().rank().is_none());
    }

    #[test]
    fn compact_model_matches_the_masked_model() {
        let model = tiny_model();
        let masks = mixed_masks(&model);
        let want = model.forward(&ids(), &masks, None).unwrap();
        let c = CompactModel::from_masked(&model, &masks, "tiny").unwrap();
        let got = c.forward(&ids()).unwrap();
        assert!(max_diff(&want, &got) < 1e-3, "{}", max_diff(&want, &got));
        assert_eq!(c.spec.layers[0].kv_map, vec![0, 0]);
        assert_eq!(c.spec.layers[2].kv_map, vec![0, 1, 1]);
        assert!(c.params() < model.cfg.total_params());
        let lines = c.describe_layers();
        assert!(lines[0].contains("2 heads / 1 kv") && lines[0].contains("FFN 36 neurons"), "{}", lines[0]);
        assert!(lines[1].contains("q:r3") && lines[1].contains("linear FFN rank 4"), "{}", lines[1]);
    }

    #[test]
    fn compact_model_cached_matches_full() {
        let model = tiny_model();
        let c = CompactModel::from_masked(&model, &mixed_masks(&model), "tiny").unwrap();
        let x = ids();
        let want = c.forward(&x).unwrap();
        let mut cache = KvCache::new();
        let parts: Vec<Tensor> = [(0, 4), (4, 1), (5, 6)].iter().map(|&(a, n)| c.forward_cached(&x.narrow(1, a, n).unwrap(), &mut cache).unwrap()).collect();
        assert!(max_diff(&want, &Tensor::cat(&parts, 1).unwrap()) < 1e-4);
    }

    #[test]
    fn skipped_and_inserted_layers_and_empty_halves() {
        let mut model = tiny_model();
        for v in model.insert_layer(0).unwrap() {
            v.set(&Tensor::randn(0f32, 0.3, v.shape(), &Device::Cpu).unwrap()).unwrap();
        }
        let mut masks = Masks::none(3);
        masks.skip[1] = true;
        masks.heads[2] = Some(Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap());
        masks.ffn[0] = Some(Tensor::zeros(64, DType::F32, &Device::Cpu).unwrap());
        let want = model.forward(&ids(), &masks, None).unwrap();
        let c = CompactModel::from_masked(&model, &masks, "tiny").unwrap();
        assert_eq!(c.cfg.num_hidden_layers, 3); // layer 0, the inserted one, layer 2
        assert!(c.describe_layers()[0].contains("no FFN"));
        assert!(c.describe_layers()[2].contains("no attention"));
        assert!(max_diff(&want, &c.forward(&ids()).unwrap()) < 1e-3);
    }

    #[test]
    fn save_and_load_round_trip() {
        let model = tiny_model();
        let c = CompactModel::from_masked(&model, &mixed_masks(&model), "tiny").unwrap();
        let dir = std::env::temp_dir().join(format!("ap-export-{}", std::process::id()));
        c.save(&dir, DType::F32, None).unwrap();
        assert!(CompactModel::is_compact_dir(&dir));
        let back = CompactModel::load(&dir, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(back.params(), c.params());
        assert_eq!(back.spec.source, "tiny");
        assert!(max_diff(&c.forward(&ids()).unwrap(), &back.forward(&ids()).unwrap()) < 1e-6);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn copy_to_another_dtype_keeps_outputs() {
        let model = tiny_model();
        let c = CompactModel::from_masked(&model, &mixed_masks(&model), "tiny").unwrap();
        let same = c.to(DType::F32, &Device::Cpu).unwrap();
        assert_eq!(same.params(), c.params());
        assert!(max_diff(&c.forward(&ids()).unwrap(), &same.forward(&ids()).unwrap()) < 1e-6);
        // The CPU can't run bf16 matmuls, so only check the conversion here.
        let half = c.to(DType::BF16, &Device::Cpu).unwrap();
        assert_eq!(half.embed_dtype(), DType::BF16);
        assert_eq!(half.params(), c.params());
    }

    #[test]
    fn refuses_bf16_masks() {
        let model = tiny_model();
        let mut masks = Masks::none(3);
        masks.ffn[0] = Some(Tensor::ones(64, DType::BF16, &Device::Cpu).unwrap());
        assert!(CompactModel::from_masked(&model, &masks, "tiny").is_err());
    }
}
