//! Desktop explorer for a profiled model: the layer stack coloured by a profile, the raw weight
//! matrices of every layer, and the strongest weight paths between heads and FFN neurons.
//!
//! A "connection" from unit A to a later unit B is the size of the direct path through the residual
//! stream: ‖W_read(B) · W_write(A)‖, with B's RMSNorm gain folded in. It ignores the norm's scaling
//! by the residual size, RoPE (a rotation, so norms are unchanged) and nonlinearities, so it shows
//! how strongly A *can* drive B through the weights; optionally scaled by A's measured activation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use anyhow::{Result, anyhow, bail};
use candle_core::Tensor;
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Ui, Vec2, epaint::CubicBezierShape, pos2, vec2,
};
use tokenizers::Tokenizer;

mod pack_tab;
mod tiny_tab;

use crate::model::{AttnWeights, Config, KvCache, LayerWeights, Masks, Model};
use crate::{Common, Lcg, Profile, attn, bench, heal, linearize, load_as, merge, save_compact, search, train};

// Network view geometry, in world units before pan/zoom. Each layer is one band: attention heads on
// top, FFN neurons below, in forward-pass order.
const W: f32 = 1200.0;
const TOP: f32 = 52.0;
const BAND: f32 = 80.0;
const KV_Y: f32 = 9.0;
const HEAD_Y: (f32, f32) = (14.0, 38.0);
const FFN_Y: (f32, f32) = (48.0, 72.0);
const GUTTER_L: f32 = 96.0;
const GUTTER_R: f32 = 150.0;

const OUT_COLOR: Color32 = Color32::from_rgb(0xf0, 0x8a, 0x24);
const IN_COLOR: Color32 = Color32::from_rgb(0xc2, 0x4f, 0xd8);
const ADDED_COLOR: Color32 = Color32::from_rgb(0x2f, 0xa8, 0x6b);

// Ramps match the HTML report: one blue hue for importance, red/blue around gray for differences.
const SEQ_LIGHT: [u32; 8] = [0xeef4fd, 0xcde2fb, 0x9ec5f4, 0x6da7ec, 0x3987e5, 0x256abf, 0x184f95, 0x0d366b];
const SEQ_DARK: [u32; 8] = [0x18202c, 0x0d366b, 0x184f95, 0x256abf, 0x3987e5, 0x6da7ec, 0x9ec5f4, 0xcde2fb];
const DIV_LIGHT: [u32; 7] = [0x9e2a2a, 0xe34948, 0xf2a3a2, 0xf0efec, 0x86b6ef, 0x2a78d6, 0x104281];
const DIV_DARK: [u32; 7] = [0xf4aaaa, 0xe66767, 0xa83434, 0x383835, 0x1c5cab, 0x3987e5, 0x9ec5f4];

/// Models offered in the picker: Llama-architecture models this code supports, smallest first.
const MODELS: [(&str, &str); 10] = [
    ("HuggingFaceTB/SmolLM2-135M", "135M, base"),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "135M, chat-tuned"),
    ("HuggingFaceTB/SmolLM2-360M", "360M, base"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "360M, chat-tuned"),
    ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "1.1B, base"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "1.1B, chat-tuned"),
    ("HuggingFaceTB/SmolLM2-1.7B", "1.7B, base"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "1.7B, chat-tuned"),
    // Ungated copies of Meta's weights. 16 GB in bf16: GPU only.
    ("unsloth/Llama-3.1-8B", "8B, base, GPU"),
    ("unsloth/Llama-3.1-8B-Instruct", "8B, chat-tuned, GPU"),
];

/// Everything the GUI needs for one model.
pub struct Loaded {
    /// The only copy of the weights, used by every view: bf16 on the GPU, or f32 on the CPU without one.
    pub model: Model,
    pub tok: Tokenizer,
    pub profiles: Vec<(String, Profile)>,
}

/// Loads a model for the GUI, with its saved profiles from this folder; with none, profiles it on a
/// text file from data/ and saves the profile for next time. `on` gets status messages.
pub fn load_model(model_id: &str, gpu: bool, on: &mut dyn FnMut(String)) -> Result<Loaded> {
    on(format!("Loading {model_id} {}(the first time downloads it from Hugging Face)", if gpu { "onto the GPU " } else { "" }));
    let common = Common { model: model_id.to_string(), seq_len: 256, max_windows: Some(40), gpu };
    // Refuse up front rather than run out part-way: bf16 on the GPU, f32 on the CPU, plus room to profile.
    let bf16 = crate::prefetch(model_id)?;
    let (need, room, place) = if gpu { (bf16, 3 << 29, "GPU memory") } else { (2 * bf16, 2 << 30, "RAM") };
    if let Some(free) = crate::free_memory(&crate::device(gpu)?)
        && need + room > free
    {
        let gb = |b: usize| b as f64 / (1u64 << 30) as f64;
        let hint = if gpu { "" } else { " Start the GUI with --gpu to load it in bf16 on the GPU instead." };
        bail!("{model_id} needs about {:.1} GB of {place} ({:.1} GB of weights) and {:.1} GB is free.{hint}", gb(need + room), gb(need), gb(free));
    }
    let (model, tok) = crate::load(&common)?;
    let mut profiles = saved_profiles(model_id);
    if profiles.is_empty() {
        let files = TrainUi::new().files;
        let data = files.iter().find(|f| f.ends_with("code_calib.txt")).or(files.first()).cloned().ok_or_else(|| {
            anyhow!("no profile for {model_id} in this folder, and no .txt files in data/ to profile it on")
        })?;
        on(format!("Profiling {model_id} on {data} (once; the profile is saved for next time)"));
        let windows = crate::windows(std::path::Path::new(&data), &tok, &common)?;
        let p = crate::build_profile(&model, &windows, model_id, &data, false)?;
        // A folder on disk is named by its last two parts (tiny-2mb/alpha-1 -> tiny-2mb-alpha-1).
        let parts: Vec<&str> = model_id.trim_end_matches('/').rsplit('/').take(if std::path::Path::new(model_id).is_dir() { 2 } else { 1 }).collect();
        let short = parts.into_iter().rev().collect::<Vec<_>>().join("-").to_lowercase();
        let stem = std::path::Path::new(&data).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let name = format!("{short}-{stem}");
        std::fs::create_dir_all(PROFILES_DIR)?;
        std::fs::write(format!("{PROFILES_DIR}/{name}.json"), serde_json::to_string(&p)?)?;
        profiles.push((name, p));
    }
    Ok(Loaded { model, tok, profiles })
}

/// The typed model id or folder, tidied: trimmed, `~` expanded and without a trailing slash.
fn model_path(typed: &str) -> String {
    let t = typed.trim();
    let t = match (t.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => t.to_string(),
    };
    if t.len() > 1 { t.trim_end_matches('/').to_string() } else { t }
}

/// Whether `dir` holds a model the GUI can load: Hugging Face layout (not an export), or a tiny student.
fn is_model_dir(dir: &std::path::Path) -> bool {
    crate::tiny::is_student(dir)
        || dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && (dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file())
        && !crate::export::CompactModel::is_compact_dir(dir)
}

/// Model folders under `root`, up to three levels down, skipping hidden folders and build output.
fn local_models(root: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut walk = vec![(root.to_path_buf(), 0)];
    while let Some((d, depth)) = walk.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for p in entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
            if p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.') || n == "target") {
                continue;
            }
            if is_model_dir(&p) {
                out.push(p.strip_prefix(root).unwrap_or(&p).to_string_lossy().into_owned());
            } else if depth < 3 {
                walk.push((p, depth + 1));
            }
        }
    }
    out.sort();
    out
}

/// Where the GUI keeps the profiles it makes, and finds them again.
const PROFILES_DIR: &str = "runs/profiles";

/// Profiles in `PROFILES_DIR` for `model_id`, by file name.
fn saved_profiles(model_id: &str) -> Vec<(String, Profile)> {
    let Ok(dir) = std::fs::read_dir(PROFILES_DIR) else { return Vec::new() };
    let mut out: Vec<(String, Profile)> = dir
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        // Profiles are a few MB; skip anything much larger without reading it.
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() < 64 << 20))
        .filter_map(|p| {
            let prof: Profile = serde_json::from_slice(&std::fs::read(&p).ok()?).ok()?;
            let name = p.file_stem()?.to_string_lossy().into_owned();
            (prof.model == model_id).then_some((name, prof))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// `model` (on the GPU or the CPU) serves every view: weights, paths and predictions.
pub fn run(profiles: Vec<(String, Profile)>, model: Model, tokenizer: Tokenizer) -> Result<()> {
    let app = Window { app: Some(App::from_loaded(Loaded { model, tok: tokenizer, profiles })?), loading: None };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1560.0, 980.0]).with_title("activation-profiler"),
        ..Default::default()
    };
    eframe::run_native("activation-profiler", options, Box::new(|_| Ok(Box::new(app))))
        .map_err(|e| anyhow!("GUI failed: {e}"))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Unit {
    Head { layer: usize, head: usize },
    Neuron { layer: usize, idx: usize },
}

impl Unit {
    fn layer(self) -> usize {
        match self {
            Unit::Head { layer, .. } | Unit::Neuron { layer, .. } => layer,
        }
    }

    fn label(self) -> String {
        match self {
            Unit::Head { layer, head } => format!("L{layer} head {head}"),
            Unit::Neuron { layer, idx } => format!("L{layer} neuron {idx}"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Dir {
    Out,
    In,
}

// ---------------------------------------------------------------------------------------------
// Weights

struct LayerNet {
    /// The model's own weight tensors (shared, not copied), on its device and in its dtype.
    w: LayerWeights,
    /// Frobenius norms of each unit's read and write weights (reads with the norm gain folded in), for
    /// normalising path strengths.
    head_read: Vec<f32>,
    ffn_read: Vec<f32>,
    head_write: Vec<f32>,
    ffn_write: Vec<f32>,
}

struct Net {
    cfg: Config,
    layers: Vec<LayerNet>,
    final_norm: Tensor,
    lm_head: Tensor,
    /// lm_head row → tokenizer id, for a model with its own smaller vocabulary (a tiny student).
    token_ids: Option<Vec<Option<u32>>>,
}

/// Sum of squares of each row of `[rows, cols]`, in f32 whatever the dtype.
fn row_sq(t: &Tensor) -> candle_core::Result<Tensor> {
    t.to_dtype(candle_core::DType::F32)?.sqr()?.sum(1)
}

/// Each row's sum of squares with `gain` `[cols]` multiplied into the columns, as f32 values.
fn gained_row_sq(t: &Tensor, gain: &Tensor) -> candle_core::Result<Vec<f32>> {
    let t = t.to_dtype(candle_core::DType::F32)?;
    t.broadcast_mul(&gain.to_dtype(candle_core::DType::F32)?.unsqueeze(0)?)?.sqr()?.sum(1)?.to_vec1()
}

impl Net {
    /// Views of `model`'s weights. Holds the model's tensors rather than copies, so it adds no memory beyond
    /// a few norms per unit, and works on whichever device and dtype the model was loaded in.
    fn new(model: &Model) -> Result<Self> {
        let cfg = model.cfg.clone();
        let (nh, nkv, hd, ni) = (cfg.num_attention_heads, cfg.n_kv_heads(), cfg.head_dim(), cfg.intermediate_size);
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let w = model.layer_weights(i);
                // Per head: its q rows, plus the k and v rows of its KV group, times the input norm gain.
                let per_head = |rows: Vec<f32>, n: usize| -> Vec<f32> { rows.chunks(hd).take(n).map(|c| c.iter().sum()).collect() };
                let q = per_head(gained_row_sq(&w.q, &w.ln1)?, nh);
                let k = per_head(gained_row_sq(&w.k, &w.ln1)?, nkv);
                let v = per_head(gained_row_sq(&w.v, &w.ln1)?, nkv);
                let head_read = (0..nh).map(|h| (q[h] + k[h / (nh / nkv)] + v[h / (nh / nkv)]).sqrt()).collect();
                let (g, u) = (gained_row_sq(&w.gate, &w.ln2)?, gained_row_sq(&w.up, &w.ln2)?);
                let ffn_read = (0..ni).map(|j| (g[j] + u[j]).sqrt()).collect();
                let o = w.o.to_dtype(candle_core::DType::F32)?;
                let head_write = o.sqr()?.sum(0)?.reshape((nh, hd))?.sum(1)?.sqrt()?.to_vec1()?;
                let ffn_write = w.down.to_dtype(candle_core::DType::F32)?.sqr()?.sum(0)?.sqrt()?.to_vec1()?;
                Ok(LayerNet { w, head_read, ffn_read, head_write, ffn_write })
            })
            .collect::<Result<Vec<_>>>()?;
        let (final_norm, lm_head) = model.unembedding();
        let token_ids = model.vocab_map.as_ref().map(|m| m.tokenizer_ids.clone());
        Ok(Self { cfg, layers, final_norm, lm_head, token_ids })
    }

    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }

    /// What a unit adds to the residual stream: `[hidden, r]`.
    fn writes(&self, u: Unit) -> candle_core::Result<Tensor> {
        let hd = self.cfg.head_dim();
        match u {
            Unit::Head { layer, head } => self.layers[layer].w.o.narrow(1, head * hd, hd)?.contiguous(),
            Unit::Neuron { layer, idx } => self.layers[layer].w.down.narrow(1, idx, 1)?.contiguous(),
        }
    }

    /// How a unit reads the residual stream, with its norm gain folded in: `[r, hidden]`. A head reads
    /// through its q rows and the k and v rows of its KV group.
    fn reads(&self, u: Unit) -> candle_core::Result<Tensor> {
        let hd = self.cfg.head_dim();
        let (rows, gain) = match u {
            Unit::Head { layer, head } => {
                let w = &self.layers[layer].w;
                let g = head / (self.cfg.num_attention_heads / self.cfg.n_kv_heads());
                (Tensor::cat(&[w.q.narrow(0, head * hd, hd)?, w.k.narrow(0, g * hd, hd)?, w.v.narrow(0, g * hd, hd)?], 0)?, &w.ln1)
            }
            Unit::Neuron { layer, idx } => {
                let w = &self.layers[layer].w;
                (Tensor::cat(&[w.gate.narrow(0, idx, 1)?, w.up.narrow(0, idx, 1)?], 0)?, &w.ln2)
            }
        };
        rows.broadcast_mul(&gain.unsqueeze(0)?)
    }

    /// Path strength from `u` to every later unit (Out) or from every earlier unit into `u` (In).
    /// Attention runs before the FFN, so a layer's heads also feed its own neurons.
    fn links(&self, u: Unit, dir: Dir) -> Result<Vec<(Unit, f32)>> {
        let (nh, nkv, hd, nl) = (self.cfg.num_attention_heads, self.cfg.n_kv_heads(), self.cfg.head_dim(), self.n_layers());
        let lu = u.layer();
        let is_head = matches!(u, Unit::Head { .. });
        // Sums of squares of `x` `[rows, r]` over each block of `block` rows, in f32.
        let blocks = |x: Tensor, block: usize| -> candle_core::Result<Vec<f32>> {
            let n = x.dim(0)? / block;
            row_sq(&x)?.reshape((n, block))?.sum(1)?.to_vec1()
        };
        let mut out = Vec::new();
        match dir {
            Dir::Out => {
                let w = self.writes(u)?;
                for m in lu..nl {
                    let lw = &self.layers[m].w;
                    if m > lu || is_head {
                        // Folding the norm gain into the written vector instead of into gate and up.
                        let x = w.broadcast_mul(&lw.ln2.unsqueeze(1)?)?;
                        let (g, up) = (row_sq(&lw.gate.matmul(&x)?)?.to_vec1::<f32>()?, row_sq(&lw.up.matmul(&x)?)?.to_vec1::<f32>()?);
                        out.extend(g.iter().zip(&up).enumerate().map(|(j, (g, up))| (Unit::Neuron { layer: m, idx: j }, (g + up).sqrt())));
                    }
                    if m > lu {
                        let x = w.broadcast_mul(&lw.ln1.unsqueeze(1)?)?;
                        let q = blocks(lw.q.matmul(&x)?, hd)?;
                        let k = blocks(lw.k.matmul(&x)?, hd)?;
                        let v = blocks(lw.v.matmul(&x)?, hd)?;
                        out.extend((0..nh).map(|h| (Unit::Head { layer: m, head: h }, (q[h] + k[h / (nh / nkv)] + v[h / (nh / nkv)]).sqrt())));
                    }
                }
            }
            Dir::In => {
                let r = self.reads(u)?;
                for m in 0..=lu {
                    if m < lu || !is_head {
                        let s = r.matmul(&self.layers[m].w.o)?.to_dtype(candle_core::DType::F32)?.sqr()?.sum(0)?.reshape((nh, hd))?.sum(1)?;
                        let s = s.sqrt()?.to_vec1::<f32>()?;
                        out.extend((0..nh).map(|h| (Unit::Head { layer: m, head: h }, s[h])));
                    }
                    if m < lu {
                        let s = r.matmul(&self.layers[m].w.down)?.to_dtype(candle_core::DType::F32)?.sqr()?.sum(0)?.sqrt()?.to_vec1::<f32>()?;
                        out.extend(s.iter().enumerate().map(|(j, &s)| (Unit::Neuron { layer: m, idx: j }, s)));
                    }
                }
            }
        }
        Ok(out)
    }

    fn read_norm(&self, u: Unit) -> f32 {
        match u {
            Unit::Head { layer, head } => self.layers[layer].head_read[head],
            Unit::Neuron { layer, idx } => self.layers[layer].ffn_read[idx],
        }
    }

    fn write_norm(&self, u: Unit) -> f32 {
        match u {
            Unit::Head { layer, head } => self.layers[layer].head_write[head],
            Unit::Neuron { layer, idx } => self.layers[layer].ffn_write[idx],
        }
    }

    /// Tokens (tokenizer ids) a neuron's down_proj column pushes up and down when read straight out through the
    /// unembedding.
    fn logit_lens(&self, layer: usize, idx: usize, k: usize) -> Result<(Vec<(u32, f32)>, Vec<(u32, f32)>)> {
        let v = self.layers[layer].w.down.narrow(1, idx, 1)?.broadcast_mul(&self.final_norm.unsqueeze(1)?)?;
        let logits = self.lm_head.matmul(&v)?.squeeze(1)?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?;
        let tok = |row: usize| self.token_ids.as_ref().map_or(Some(row as u32), |t| t[row]);
        let mut rows: Vec<usize> = (0..logits.len()).filter(|&r| tok(r).is_some()).collect();
        rows.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let pick = |r: &usize| (tok(*r).unwrap(), logits[*r]);
        Ok((rows.iter().take(k).map(pick).collect(), rows.iter().rev().take(k).map(pick).collect()))
    }
}

// ---------------------------------------------------------------------------------------------
// Profiles

struct Prof {
    name: String,
    model: String,
    data: String,
    tokens: usize,
    perplexity: f64,
    bi: Vec<f32>,
    ffn: Vec<Vec<f32>>,
    heads: Vec<Vec<f32>>,
    ffn_rms: Vec<Vec<f32>>,
    head_rms: Vec<Vec<f32>>,
    ffn_med: Vec<f32>,
    head_mean: Vec<f32>,
    /// Neuron ids per layer, weakest first.
    order: Vec<Vec<usize>>,
    /// 0 = weakest neuron of its layer, 1 = strongest.
    rank: Vec<Vec<f32>>,
    ffn_log: (f32, f32),
    head_log: (f32, f32),
}

impl Prof {
    fn new(name: String, p: Profile) -> Self {
        let ffn: Vec<Vec<f32>> = p.layers.iter().map(|l| l.ffn_wanda.clone()).collect();
        let heads: Vec<Vec<f32>> = p.layers.iter().map(|l| l.head_score.clone()).collect();
        let order: Vec<Vec<usize>> = ffn
            .iter()
            .map(|r| {
                let mut o: Vec<usize> = (0..r.len()).collect();
                o.sort_by(|&a, &b| r[a].total_cmp(&r[b]));
                o
            })
            .collect();
        let rank = order
            .iter()
            .map(|o| {
                let mut r = vec![0.0; o.len()];
                for (k, &j) in o.iter().enumerate() {
                    r[j] = k as f32 / (o.len() - 1).max(1) as f32;
                }
                r
            })
            .collect();
        let ffn_med = ffn.iter().zip(&order).map(|(r, o)| r[o[o.len() / 2]]).collect();
        let head_mean = heads.iter().map(|r| r.iter().sum::<f32>() / r.len() as f32).collect();
        let log_range = |rows: &[Vec<f32>]| {
            rows.iter().flatten().filter(|x| **x > 0.0).map(|x| x.log10()).fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)))
        };
        Self {
            name,
            model: p.model.clone(),
            data: p.data.clone(),
            tokens: p.tokens,
            perplexity: p.perplexity,
            bi: p.layers.iter().map(|l| l.block_influence).collect(),
            ffn_log: log_range(&ffn),
            head_log: log_range(&heads),
            ffn_rms: p.layers.iter().map(|l| l.ffn_rms.clone()).collect(),
            head_rms: p.layers.iter().map(|l| l.head_rms.clone()).collect(),
            ffn,
            heads,
            ffn_med,
            head_mean,
            order,
            rank,
        }
    }

    fn act(&self, u: Unit) -> f32 {
        match u {
            Unit::Head { layer, head } => self.head_rms[layer][head],
            Unit::Neuron { layer, idx } => self.ffn_rms[layer][idx],
        }
    }

    fn score(&self, u: Unit) -> f32 {
        match u {
            Unit::Head { layer, head } => self.heads[layer][head],
            Unit::Neuron { layer, idx } => self.ffn[layer][idx],
        }
    }

    /// Score relative to the layer's typical unit (median neuron or mean head).
    fn rel(&self, u: Unit) -> f32 {
        match u {
            Unit::Head { layer, .. } => self.score(u) / self.head_mean[layer],
            Unit::Neuron { layer, .. } => self.score(u) / self.ffn_med[layer],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scale {
    Layer,
    Model,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    Sorted,
    Index,
}

/// Position on the colour ramp (0..1) of one unit under the current colour settings.
fn unit_t(a: &Prof, b: Option<&Prof>, scale: Scale, u: Unit) -> f32 {
    if let Some(b) = b {
        return to_t((a.rel(u) / b.rel(u)).log2(), -2.0, 2.0);
    }
    match (scale, u) {
        (Scale::Layer, _) => to_t(a.rel(u).log2(), -2.0, 3.0),
        (Scale::Model, Unit::Head { .. }) => to_t(a.score(u).log10(), a.head_log.0, a.head_log.1),
        (Scale::Model, Unit::Neuron { .. }) => to_t(a.score(u).log10(), a.ffn_log.0, a.ffn_log.1),
    }
}

fn to_t(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_nan() { 0.5 } else { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) }
}

fn hex(c: u32) -> [f32; 3] {
    [(c >> 16) as f32, ((c >> 8) & 0xff) as f32, (c & 0xff) as f32]
}

fn ramp(stops: &[u32], t: f32) -> Color32 {
    let x = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
    let k = (x.floor() as usize).min(stops.len() - 2);
    let f = x - k as f32;
    let (a, b) = (hex(stops[k]), hex(stops[k + 1]));
    let c = |i: usize| (a[i] + (b[i] - a[i]) * f).round() as u8;
    Color32::from_rgb(c(0), c(1), c(2))
}

fn seq(dark: bool) -> &'static [u32] {
    if dark { &SEQ_DARK } else { &SEQ_LIGHT }
}

fn div(dark: bool) -> &'static [u32] {
    if dark { &DIV_DARK } else { &DIV_LIGHT }
}

fn text_on(bg: Color32) -> Color32 {
    let l = 0.2126 * bg.r() as f32 + 0.7152 * bg.g() as f32 + 0.0722 * bg.b() as f32;
    if l > 140.0 { Color32::from_gray(20) } else { Color32::from_gray(240) }
}

// ---------------------------------------------------------------------------------------------
// Pan / zoom

#[derive(Clone, Copy)]
struct View {
    pan: Vec2,
    zoom: f32,
    /// Extra horizontal zoom, so the 1,500+ neurons of a row can be spread out without making layers huge.
    stretch: f32,
}

impl View {
    fn fit(area: Rect, world: Vec2, width_only: bool) -> Self {
        let zx = area.width() / world.x;
        let zoom = if width_only { zx } else { zx.min(area.height() / world.y) };
        Self { pan: Vec2::ZERO, zoom, stretch: 1.0 }
    }

    fn scale(&self) -> Vec2 {
        vec2(self.zoom * self.stretch, self.zoom)
    }

    fn to_screen(&self, origin: Pos2, w: Pos2) -> Pos2 {
        let s = self.scale();
        origin + self.pan + vec2(w.x * s.x, w.y * s.y)
    }

    fn to_world(&self, origin: Pos2, p: Pos2) -> Pos2 {
        let (s, d) = (self.scale(), p - origin - self.pan);
        pos2(d.x / s.x, d.y / s.y)
    }

    /// Changes zoom (and stretch) while keeping the world point under `anchor` fixed.
    fn rezoom(&mut self, area: Rect, anchor: Pos2, zoom: f32, stretch: f32) {
        let w = self.to_world(area.min, anchor);
        self.zoom = zoom.clamp(0.02, 400.0);
        self.stretch = stretch.clamp(1.0, 60.0);
        let s = self.scale();
        self.pan = anchor - area.min - vec2(w.x * s.x, w.y * s.y);
    }

    /// Drag pans, scroll pans, Ctrl+scroll / pinch zooms. Keeps the content from leaving the screen.
    fn interact(&mut self, ui: &Ui, resp: &egui::Response, area: Rect, world: Vec2) {
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta(), i.zoom_delta()));
            if zoom != 1.0 {
                if let Some(p) = resp.hover_pos() {
                    self.rezoom(area, p, self.zoom * zoom, self.stretch);
                }
            } else {
                self.pan += scroll;
            }
        }
        let s = self.scale();
        let clamp = |pan: f32, content: f32, avail: f32| {
            if content <= avail { pan.clamp(0.0, avail - content) } else { pan.clamp(avail - content - 80.0, 80.0) }
        };
        self.pan.x = clamp(self.pan.x, world.x * s.x, area.width());
        self.pan.y = clamp(self.pan.y, world.y * s.y, area.height());
    }
}

// ---------------------------------------------------------------------------------------------
// App

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Network,
    Weights,
    Predict,
    Train,
    Compress,
    Tiny,
    Packages,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Show {
    Out,
    In,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mat {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl Mat {
    const ALL: [Mat; 7] = [Mat::Q, Mat::K, Mat::V, Mat::O, Mat::Gate, Mat::Up, Mat::Down];

    fn name(self) -> &'static str {
        match self {
            Mat::Q => "q_proj",
            Mat::K => "k_proj",
            Mat::V => "v_proj",
            Mat::O => "o_proj",
            Mat::Gate => "gate_proj",
            Mat::Up => "up_proj",
            Mat::Down => "down_proj",
        }
    }

    fn get(self, w: &LayerWeights) -> &Tensor {
        match self {
            Mat::Q => &w.q,
            Mat::K => &w.k,
            Mat::V => &w.v,
            Mat::O => &w.o,
            Mat::Gate => &w.gate,
            Mat::Up => &w.up,
            Mat::Down => &w.down,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct FfnKey {
    a: usize,
    b: Option<usize>,
    scale: Scale,
    order: Order,
    prune: f32,
    dark: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct MatKey {
    layer: usize,
    mat: Mat,
    order: Order,
    ffn: FfnKey,
}

/// An image split into textures no bigger than the GPU allows (often 8192 a side, less than an 8B model's
/// 14336 FFN neurons), each with the part of the image it covers as fractions of the whole.
struct Tiled(Vec<(TextureHandle, Rect)>);

impl Tiled {
    fn new(ctx: &egui::Context, name: &str, [w, h]: [usize; 2], px: &[Color32], opts: TextureOptions) -> Self {
        let max = ctx.input(|i| i.max_texture_side).max(1);
        let mut tiles = Vec::new();
        for y0 in (0..h).step_by(max) {
            for x0 in (0..w).step_by(max) {
                let (tw, th) = ((w - x0).min(max), (h - y0).min(max));
                let tile = (y0..y0 + th).flat_map(|y| px[y * w + x0..y * w + x0 + tw].iter().copied()).collect();
                let tex = ctx.load_texture(format!("{name}-{x0}-{y0}"), ColorImage::new([tw, th], tile), opts);
                let frac = |x: usize, y: usize| pos2(x as f32 / w as f32, y as f32 / h as f32);
                tiles.push((tex, Rect::from_min_max(frac(x0, y0), frac(x0 + tw, y0 + th))));
            }
        }
        Self(tiles)
    }

    /// Draws the whole image stretched over `rect`.
    fn paint(&self, p: &egui::Painter, rect: Rect) {
        for (tex, f) in &self.0 {
            let r = Rect::from_min_max(rect.lerp_inside(f.min.to_vec2()), rect.lerp_inside(f.max.to_vec2()));
            p.image(tex.id(), r, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), Color32::WHITE);
        }
    }
}

struct MatTex {
    key: MatKey,
    tex: Tiled,
    values: Vec<Vec<f32>>,
    rows: usize,
    cols: usize,
    rms: f32,
    min: f32,
    max: f32,
}

/// (unit, direction, profile, scale by activation, normalise)
type LinkKey = (Unit, Dir, usize, bool, bool);

type Lens = (Vec<(String, f32)>, Vec<(String, f32)>);

/// Next-token prediction for the text in the Predict tab.
struct Prediction {
    /// The prompt split into tokens, as the model sees it.
    tokens: Vec<String>,
    /// Top candidates (token, probability), most likely first.
    top: Vec<(String, f32)>,
    /// Same, with the FFN prune slider applied; `None` when the slider is at 0.
    pruned: Option<Vec<(String, f32)>>,
}

const PREDICT_K: usize = 20;

/// A continuation of the Predict prompt, grown by one token per side each frame.
struct Generation {
    /// `App::pred_serial` it was started for; a newer prediction makes it stale.
    serial: u64,
    prompt: Vec<u32>,
    /// Generated tokens for the original model and for the modified one.
    out: [Vec<u32>; 2],
    /// A side is done when it has produced end-of-text (the modified side also when nothing is modified).
    done: [bool; 2],
    /// Tokens to generate per side.
    target: usize,
    /// Per side: keys and values of the text so far, and where in prompt + output the cached text starts
    /// (it moves on when the text outgrows the model's context).
    cache: [KvCache; 2],
    start: [usize; 2],
}

/// Settings and progress of the Train tab.
struct TrainUi {
    /// .txt files found in data/.
    files: Vec<String>,
    data: String,
    /// Empty for none.
    eval: String,
    add: usize,
    steps: usize,
    batch: usize,
    lr: f64,
    eval_every: usize,
    out: String,
    job: Option<TrainJob>,
    /// The current or last run, for the chart.
    run: Option<TrainRun>,
}

impl TrainUi {
    fn new() -> Self {
        let mut files: Vec<String> = std::fs::read_dir("data")
            .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "txt")).collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
            .map(|p: PathBuf| p.to_string_lossy().into_owned())
            .collect();
        files.sort();
        let pick = |want: &str| files.iter().find(|f| f.ends_with(want)).cloned();
        Self {
            data: pick("code_calib.txt").or_else(|| files.first().cloned()).unwrap_or_default(),
            eval: pick("code_eval.txt").unwrap_or_default(),
            files,
            add: 2,
            steps: 100,
            batch: 4,
            lr: 2e-4,
            eval_every: 20,
            out: "added.safetensors".into(),
            job: None,
            run: None,
        }
    }
}

struct TrainJob {
    rx: mpsc::Receiver<TrainMsg>,
    stop: Arc<AtomicBool>,
}

enum TrainMsg {
    Event(train::Event),
    Done(std::result::Result<train::Outcome, String>),
}

/// Settings and results of the Compress tab.
struct CompressUi {
    data: String,
    eval: String,
    size: usize,
    /// Groups per layer to try, comma separated.
    counts: String,
    job: Option<Job<merge::Event, merge::Outcome>>,
    run: Option<CompressRun>,
    mode: CompressMode,
    /// Linearize: ranks to try ("full" or numbers) and how many FFNs to replace, comma separated.
    ranks: String,
    layers: String,
    lin_job: Option<Job<linearize::Event, linearize::Outcome>>,
    lin_run: Option<LinRun>,
    /// Attention: heads removed per layer to try, comma separated.
    heads: String,
    attn_job: Option<Job<attn::Event, attn::Outcome>>,
    attn_run: Option<AttnRun>,
    /// Search: options to combine, comma separated, and the linear stand-ins' rank.
    s_groups: String,
    s_lin_rank: usize,
    s_lin_layers: String,
    s_heads: String,
    /// Largest validation perplexity increase allowed when picking a model, in percent.
    s_max_increase: f64,
    search_job: Option<Job<search::Event, search::Outcome>>,
    search_run: Option<SearchRun>,
    /// Healing the picked search candidate.
    heal_steps: usize,
    heal_lr: f64,
    heal_batch: usize,
    heal_job: Option<Job<heal::Event, heal::Outcome>>,
    /// Progress for the chart, and which candidate is being healed.
    heal_run: Option<(TrainRun, usize)>,
    /// Where Export saves a model, the export running now, and the last export's status or result.
    export_dir: String,
    export_job: Option<Job<String, String>>,
    export_status: Option<std::result::Result<String, String>>,
    /// Benchmark settings: the model loaded into Predict or an exported folder, optional held-out text and
    /// questions, decode length.
    b_loaded: bool,
    b_dir: String,
    b_eval: String,
    b_tasks: String,
    /// 0 for all questions.
    b_max_questions: usize,
    b_decode: usize,
    bench_job: Option<Job<bench::Event, bench::Report>>,
    bench_run: Option<BenchRun>,
}

/// Progress and results of a benchmark.
#[derive(Default)]
struct BenchRun {
    /// What is being benchmarked.
    label: String,
    status: String,
    frac: f32,
    report: Option<bench::Report>,
    error: Option<String>,
}

/// Builds a Compress result's masks for a given (f32) copy of the model.
type MaskFn = Box<dyn FnOnce(&Model) -> Result<Masks> + Send>;

enum Build {
    /// Masks to build from an f32 CPU copy of the model, loaded with these settings.
    Masks(MaskFn, Common),
    /// A healed model (already f32) and its masks.
    Healed(Arc<(Model, Masks)>),
}

/// Predict-tab changes applied on top of a Compress result: layers switched off and the FFN prune slider's
/// masks. Added layers aren't carried over.
struct Extras {
    skip: Vec<bool>,
    ffn: Vec<Option<Vec<f32>>>,
    added_on: usize,
}

impl Extras {
    fn apply(&self, masks: &mut Masks) -> Result<()> {
        masks.skip = self.skip.clone();
        for (l, keep) in self.ffn.iter().enumerate() {
            let Some(keep) = keep else { continue };
            masks.ffn[l] = Some(match masks.ffn[l].take() {
                Some(old) => (Tensor::new(keep.as_slice(), old.device())? * old)?,
                None => Tensor::new(keep.as_slice(), &candle_core::Device::Cpu)?,
            });
        }
        Ok(())
    }
}

/// A compressed model to build in the background.
struct CompactSource {
    build: Build,
    /// Predict-tab changes to include, for the model the Predict tab runs.
    extras: Option<Extras>,
}

impl CompactSource {
    /// Builds the model on the CPU in f32, reporting progress through `on`.
    fn build(self, model_id: &str, label: &str, on: &mut dyn FnMut(String)) -> Result<crate::export::CompactModel> {
        if self.extras.as_ref().is_some_and(|e| e.added_on > 0) {
            on("Note: added layers aren't included".into());
        }
        let with_extras = |mut masks: Masks| -> Result<Masks> {
            if let Some(e) = &self.extras {
                e.apply(&mut masks)?;
            }
            Ok(masks)
        };
        match self.build {
            Build::Masks(f, common) => {
                // Refuse rather than have the system kill the whole GUI for running out of RAM.
                let f32_bytes = 2 * crate::prefetch(&common.model)?;
                if let Some(free) = crate::free_memory(&candle_core::Device::Cpu)
                    && f32_bytes + (2 << 30) > free
                {
                    let gb = |b: usize| b as f64 / (1u64 << 30) as f64;
                    bail!("building needs an f32 copy of {model_id} in RAM, about {:.1} GB, and {:.1} GB is free", gb(f32_bytes), gb(free));
                }
                on(format!("Loading an f32 copy of {model_id}"));
                let (model, _) = load_as(&common, Some(candle_core::DType::F32))?;
                on(format!("Building: {label}"));
                let masks = with_extras(f(&model)?)?;
                crate::export::CompactModel::from_masked(&model, &masks, model_id)
            }
            Build::Healed(h) => {
                on(format!("Building: {label}"));
                let masks = with_extras(h.1.clone())?;
                crate::export::CompactModel::from_masked(&h.0, &masks, model_id)
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompressMode {
    Merge,
    Linearize,
    Attention,
    Search,
    Bench,
}

/// Progress and results of a search run.
#[derive(Default)]
struct SearchRun {
    status: String,
    frac: f32,
    base: Option<(f64, f64)>,
    candidates: Vec<search::Candidate>,
    /// Shared so an export can build a candidate's masks in the background.
    outcome: Option<Arc<search::Outcome>>,
    error: Option<String>,
}

/// Progress and results of an attention compression run.
#[derive(Default)]
struct AttnRun {
    status: String,
    frac: f32,
    /// Head counts the run will measure.
    expected: usize,
    base: Option<f64>,
    rows: Vec<attn::Row>,
    outcome: Option<Arc<attn::Outcome>>,
    error: Option<String>,
}

/// A background computation reporting progress events of type `E` and finishing with an `O`.
struct Job<E, O> {
    rx: mpsc::Receiver<JobMsg<E, O>>,
    stop: Arc<AtomicBool>,
}

enum JobMsg<E, O> {
    Event(E),
    Done(std::result::Result<O, String>),
}

impl<E: Send + 'static, O: Send + 'static> Job<E, O> {
    /// Runs `f` on a new thread, repainting the GUI whenever it reports progress.
    fn spawn(ctx: &egui::Context, f: impl FnOnce(&AtomicBool, &mut dyn FnMut(E)) -> Result<O> + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_t, ctx) = (stop.clone(), ctx.clone());
        std::thread::spawn(move || {
            let send = |m| {
                let _ = tx.send(m);
                ctx.request_repaint();
            };
            let r = f(&stop_t, &mut |e| send(JobMsg::Event(e)));
            send(JobMsg::Done(r.map_err(|e| format!("{e:#}"))));
        });
        Self { rx, stop }
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

/// Progress and results of a linearize run.
#[derive(Default)]
struct LinRun {
    status: String,
    frac: f32,
    /// Rows the run will measure.
    expected: usize,
    base: Option<f64>,
    calib_base: f64,
    ranks: Vec<usize>,
    layer_err: Vec<Vec<f64>>,
    layer_ppl: Vec<Vec<f64>>,
    rows: Vec<linearize::Row>,
    outcome: Option<Arc<linearize::Outcome>>,
    error: Option<String>,
}

#[derive(Default)]
struct CompressRun {
    status: String,
    frac: f32,
    /// Group counts the run will measure.
    expected: usize,
    base: Option<f64>,
    rows: Vec<merge::Row>,
    /// Kept after the run so any row can be applied (and exported in the background).
    outcome: Option<Arc<merge::Outcome>>,
    error: Option<String>,
}

/// Which Compress result is loaded into the Predict tab.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AppliedKey {
    /// Method and groups per layer.
    Merge(merge::Method, usize),
    /// Rank and number of FFNs replaced.
    Linear(usize, usize),
    /// Method and heads removed per layer.
    Attn(attn::Method, usize),
    /// Index into the search candidates.
    Search(usize),
}

/// A Compress result loaded into the Predict tab.
struct Applied {
    key: AppliedKey,
    label: String,
    /// Neurons removed from every layer by a merge.
    neurons: usize,
    down: Vec<Option<Tensor>>,
    /// Linear stand-ins for whole FFNs, and the parameters each one saves.
    linear: Vec<Option<Tensor>>,
    linear_saved: usize,
    /// Replacement attention weights, and the parameters they save per layer.
    attn: Vec<Option<AttnWeights>>,
    attn_saved: usize,
    /// After healing: the fine-tuned model and the masks to run it with, used instead of the overrides.
    /// Shared so it can be exported in the background.
    healed: Option<Arc<(Model, Masks)>>,
}

#[derive(Default)]
struct TrainRun {
    status: String,
    steps: usize,
    after: Vec<usize>,
    out: PathBuf,
    base: Option<f64>,
    trainable: usize,
    windows: usize,
    /// (step, smoothed training loss)
    loss: Vec<(usize, f32)>,
    /// (step, held-out perplexity, saved as best)
    evals: Vec<(usize, f64, bool)>,
    result: Option<std::result::Result<String, String>>,
}

struct App {
    net: Net,
    /// Runs the Predict tab's forward passes; on the GPU when the GUI was started with --gpu.
    model: Model,
    tok: Tokenizer,
    profs: Vec<Prof>,
    a: usize,
    b: Option<usize>,
    scale: Scale,
    order: Order,
    prune: f32,
    tab: Tab,
    show: Show,
    k_neurons: usize,
    k_heads: usize,
    max_dist: usize,
    by_activation: bool,
    normalize: bool,
    selected: Option<Unit>,
    raw_links: HashMap<(Unit, Dir), Vec<(Unit, f32)>>,
    /// Scaled per the current settings and sorted strongest first.
    links: HashMap<LinkKey, Vec<(Unit, f32)>>,
    lens: HashMap<Unit, Lens>,
    error: Option<String>,
    net_view: Option<View>,
    net_area: Rect,
    w_view: Option<View>,
    w_layer: usize,
    w_mat: Mat,
    w_tex: Option<MatTex>,
    ffn_key: Option<FfnKey>,
    ffn_tex: Vec<Tiled>,
    /// Neuron shown in column c of layer L, and the inverse.
    cols: Vec<Vec<usize>>,
    pos: Vec<Vec<usize>>,
    /// Layers switched off (skipped in the forward pass), per layer.
    off: Vec<bool>,
    /// Trained layers from `train` switched off, indexed like `Model::added`.
    added_off: Vec<bool>,
    prompt: String,
    /// (prompt, prune %, profile, layers off, added layers off) the current prediction was computed for.
    pred_key: Option<(String, f32, usize, Vec<bool>, Vec<bool>)>,
    pred: Option<Prediction>,
    /// Counts recomputed predictions, so a continuation knows when the prompt or settings changed.
    pred_serial: u64,
    generation: Option<Generation>,
    /// Start a continuation automatically whenever the prompt or settings change.
    gen_auto: bool,
    gen_len: usize,
    /// Sampling temperature; 0 always takes the most likely token.
    gen_temp: f32,
    rng: Lcg,
    train: TrainUi,
    tiny: tiny_tab::TinyUi,
    pack: pack_tab::PackUi,
    compress: CompressUi,
    applied: Option<Applied>,
    /// Model id (or local folder) in the picker, and a model being loaded to replace this one.
    model_pick: String,
    /// Model folders found on disk, offered in the picker after the Hugging Face ones.
    local_models: Vec<String>,
    /// A model being checked and downloaded before switching to it: the job, the model and its status.
    fetching: Option<(Job<String, ()>, String, String)>,
    /// A downloaded model to switch to; the window drops this app first, then loads it.
    switch_to: Option<String>,
}

impl App {
    fn new(net: Net, model: Model, profs: Vec<Prof>, tok: Tokenizer) -> Self {
        let nl = net.n_layers();
        let n_added = model.added.len();
        let train = TrainUi::new();
        Self {
            net,
            model,
            tok,
            profs,
            a: 0,
            b: None,
            scale: Scale::Layer,
            order: Order::Sorted,
            prune: 0.0,
            tab: Tab::Network,
            show: Show::Both,
            k_neurons: 16,
            k_heads: 6,
            max_dist: nl,
            by_activation: true,
            normalize: false,
            selected: None,
            raw_links: HashMap::new(),
            links: HashMap::new(),
            lens: HashMap::new(),
            error: None,
            net_view: None,
            net_area: Rect::NOTHING,
            w_view: None,
            w_layer: 0,
            w_mat: Mat::Gate,
            w_tex: None,
            ffn_key: None,
            ffn_tex: Vec::new(),
            cols: Vec::new(),
            pos: Vec::new(),
            off: vec![false; nl],
            added_off: vec![false; n_added],
            prompt: "The capital of France is".to_string(),
            pred_key: None,
            pred: None,
            pred_serial: 0,
            generation: None,
            gen_auto: true,
            gen_len: 40,
            gen_temp: 0.0,
            rng: Lcg(5),
            compress: CompressUi {
                data: train.data.clone(),
                eval: train.eval.clone(),
                size: 4,
                counts: "16,32,64,128,256".into(),
                job: None,
                run: None,
                mode: CompressMode::Merge,
                ranks: "full,256,128,64".into(),
                layers: "1,2,4,8".into(),
                lin_job: None,
                lin_run: None,
                heads: "1,2,3,4".into(),
                attn_job: None,
                attn_run: None,
                s_groups: "0,32,64,128".into(),
                s_lin_rank: 64,
                s_lin_layers: "0,1,2,4".into(),
                s_heads: "0,1,2,3".into(),
                s_max_increase: 10.0,
                search_job: None,
                search_run: None,
                heal_steps: 200,
                heal_lr: 2e-5,
                heal_batch: 4,
                heal_job: None,
                heal_run: None,
                export_dir: "compressed".into(),
                export_job: None,
                export_status: None,
                b_loaded: true,
                b_dir: "compressed".into(),
                b_eval: String::new(),
                b_tasks: String::new(),
                b_max_questions: 500,
                b_decode: 256,
                bench_job: None,
                bench_run: None,
            },
            applied: None,
            tiny: tiny_tab::TinyUi::new(&train.files),
            pack: pack_tab::PackUi::new(),
            train,
            model_pick: String::new(),
            local_models: local_models(std::path::Path::new(".")),
            fetching: None,
            switch_to: None,
        }
    }

    fn from_loaded(l: Loaded) -> Result<Self> {
        let net = Net::new(&l.model)?;
        let model_id = l.profiles.first().map(|p| p.1.model.clone()).unwrap_or_default();
        let profs: Vec<Prof> = l.profiles.into_iter().map(|(name, p)| Prof::new(name, p)).collect();
        let mut app = App::new(net, l.model, profs, l.tok);
        app.model_pick = model_id;
        Ok(app)
    }

    /// Whether any background job is running; switching models waits for them.
    fn busy(&self) -> bool {
        let c = &self.compress;
        self.train.job.is_some()
            || c.job.is_some()
            || c.lin_job.is_some()
            || c.attn_job.is_some()
            || c.search_job.is_some()
            || c.heal_job.is_some()
            || c.export_job.is_some()
            || c.bench_job.is_some()
            || self.tiny.busy()
            || self.pack.busy()
    }

    /// The model picker: a list of supported models and model folders found on disk, or any Hugging Face id
    /// or folder typed in.
    fn model_picker(&mut self, ui: &mut Ui) {
        let current = self.profs[self.a].model.clone();
        let loading = self.fetching.is_some();
        ui.add_enabled_ui(!loading && !self.busy(), |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("model-pick").selected_text(self.model_pick.rsplit('/').next().unwrap_or("").to_string()).width(170.0).show_ui(
                    ui,
                    |ui| {
                        for (id, note) in MODELS {
                            ui.selectable_value(&mut self.model_pick, id.to_string(), format!("{id}  ·  {note}"));
                        }
                        if !self.local_models.is_empty() {
                            ui.separator();
                            ui.label(RichText::new("On disk").small().weak());
                            for dir in &self.local_models {
                                let kind = if crate::tiny::is_student(std::path::Path::new(dir)) { "tiny student" } else { "local folder" };
                                ui.selectable_value(&mut self.model_pick, dir.clone(), format!("{dir}  ·  {kind}"));
                            }
                        }
                    },
                );
                let pick = model_path(&self.model_pick);
                let can = !pick.is_empty() && pick != current;
                if ui.add_enabled(can, egui::Button::new("Load")).clicked() {
                    // Download while this model stays usable; only loading the weights needs it gone.
                    let id = pick.clone();
                    let job = Job::spawn(ui.ctx(), move |_, on| {
                        on(format!("Fetching {id} (the first time downloads it from Hugging Face)"));
                        crate::prefetch(&id).map(|_| ())
                    });
                    self.fetching = Some((job, pick, "Starting".into()));
                }
            });
            ui.horizontal(|ui| {
                let w = ui.available_width() - 70.0;
                ui.add(egui::TextEdit::singleline(&mut self.model_pick).hint_text("or a Hugging Face id or folder on disk").desired_width(w)).on_hover_text(
                    "A Hugging Face id like HuggingFaceTB/SmolLM2-135M, or a folder holding config.json, tokenizer.json and \
                     model.safetensors (e.g. one downloaded with huggingface-cli or saved by transformers), or a tiny student from the Tiny tab (it uses its teacher's tokenizer). Llama-architecture \
                     models only (model_type \"llama\"). The GUI keeps one copy: about 2 bytes per parameter of GPU memory \
                     with --gpu (an 8B model needs 16 GB), or 4 bytes of RAM without. The current model is unloaded \
                     while the new one loads, and comes back if the new one doesn't fit.",
                );
                if ui.button("Rescan").on_hover_text("Look for model folders on disk again").clicked() {
                    self.local_models = local_models(std::path::Path::new("."));
                }
            });
            let pick = model_path(&self.model_pick);
            if !pick.is_empty() && std::path::Path::new(&pick).is_dir() {
                ui.label(RichText::new(format!("Loads from the folder {pick}")).small().weak());
            }
        });
        if let Some((_, _, status)) = &self.fetching {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(status).small());
            });
        } else if self.busy() {
            ui.label(RichText::new("Wait for the running job to finish to switch models.").small().weak());
        }
    }

    /// Asks the window to switch once the picked model is downloaded.
    fn poll_fetch(&mut self) {
        let Some((job, id, status)) = &mut self.fetching else { return };
        let mut done = None;
        for m in job.rx.try_iter() {
            match m {
                JobMsg::Event(s) => *status = s,
                JobMsg::Done(r) => done = Some(r),
            }
        }
        match done {
            Some(Ok(())) => self.switch_to = Some(id.clone()),
            Some(Err(e)) => self.error = Some(format!("loading {id} failed: {e}")),
            None => return,
        }
        self.fetching = None;
    }

    fn cfg(&self) -> &Config {
        &self.net.cfg
    }

    fn prof_b(&self) -> Option<&Prof> {
        self.b.filter(|&b| b != self.a).map(|b| &self.profs[b])
    }

    fn color(&self, u: Unit, dark: bool) -> Color32 {
        let (a, b) = (&self.profs[self.a], self.prof_b());
        let t = unit_t(a, b, self.scale, u);
        ramp(if b.is_some() { div(dark) } else { seq(dark) }, t)
    }

    fn pruned(&self, u: Unit) -> bool {
        matches!(u, Unit::Neuron { layer, idx } if self.prune > 0.0 && self.profs[self.a].rank[layer][idx] < self.prune / 100.0)
    }

    /// Parameters removed by the switched-off layers and the FFN prune slider (neurons in layers that
    /// are off aren't counted twice).
    fn removed_params(&self) -> usize {
        let cfg = self.cfg();
        let rank = &self.profs[self.a].rank;
        (0..cfg.num_hidden_layers)
            .map(|l| {
                let attn_saved = self.applied.as_ref().map_or(0, |a| a.attn_saved);
                if self.off[l] {
                    cfg.params_per_layer()
                } else if let Some(a) = self.applied.as_ref().filter(|a| a.linear[l].is_some()) {
                    a.linear_saved
                } else {
                    let merged = self.applied.as_ref().map_or(0, |a| a.neurons);
                    (rank[l].iter().filter(|&&r| r < self.prune / 100.0).count() + merged).min(cfg.intermediate_size)
                        * cfg.params_per_neuron()
                        + attn_saved
                }
            })
            .sum()
    }

    fn added_on(&self) -> usize {
        self.added_off.iter().filter(|&&off| !off).count()
    }

    /// Whether anything differs from the original pretrained model.
    fn modified(&self) -> bool {
        self.prune > 0.0 || self.off.contains(&true) || self.added_on() > 0 || self.applied.is_some()
    }

    /// Model size before and after pruning and adding layers.
    fn size_summary(&self, ui: &mut Ui) {
        let total = self.cfg().total_params();
        let now = total - self.removed_params() + self.added_on() * self.cfg().params_per_layer();
        let fmt = |n: usize| format!("{:.1}M params · {:.0} MB f32 / {:.0} MB bf16", n as f64 / 1e6, n as f64 * 4.0 / 1e6, n as f64 * 2.0 / 1e6);
        egui::Grid::new("size").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
            ui.label("Original");
            ui.monospace(fmt(total));
            ui.end_row();
            ui.label("Modified");
            if self.modified() {
                ui.monospace(fmt(now));
                ui.end_row();
                ui.label("");
                let pct = 100.0 * (now as f64 / total as f64 - 1.0);
                ui.label(RichText::new(format!("{pct:+.1}% parameters")).strong());
            } else {
                ui.label(RichText::new("unchanged").weak());
            }
            ui.end_row();
        });
        ui.label(
            RichText::new("Pruning is done with masks, so these are the sizes a compacted model would have; the loaded weights don't shrink.")
                .small()
                .weak(),
        );
    }

    /// Rebuilds the per-layer FFN strips (one texel per neuron) when a colour setting changes.
    fn refresh_ffn(&mut self, ctx: &egui::Context, dark: bool) {
        let key = FfnKey { a: self.a, b: self.b.filter(|&b| b != self.a), scale: self.scale, order: self.order, prune: self.prune, dark };
        if self.ffn_key == Some(key) {
            return;
        }
        let (nl, nn) = (self.net.n_layers(), self.cfg().intermediate_size);
        let a = &self.profs[self.a];
        let b = self.prof_b();
        self.cols = (0..nl)
            .map(|l| match (self.order, b) {
                (Order::Index, _) => (0..nn).collect(),
                (Order::Sorted, None) => a.order[l].clone(),
                (Order::Sorted, Some(b)) => {
                    let d: Vec<f32> = (0..nn).map(|j| a.rel(Unit::Neuron { layer: l, idx: j }) / b.rel(Unit::Neuron { layer: l, idx: j })).collect();
                    let mut o: Vec<usize> = (0..nn).collect();
                    o.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
                    o
                }
            })
            .collect();
        self.pos = self.cols.iter().map(|c| {
            let mut p = vec![0; c.len()];
            for (i, &j) in c.iter().enumerate() {
                p[j] = i;
            }
            p
        }).collect();
        let pruned = if dark { Color32::from_rgb(0x34, 0x39, 0x43) } else { Color32::from_rgb(0xd5, 0xd9, 0xe0) };
        let opts = TextureOptions::NEAREST.with_mipmap_mode(Some(egui::TextureFilter::Linear));
        self.ffn_tex = (0..nl)
            .map(|l| {
                let px: Vec<Color32> = self.cols[l]
                    .iter()
                    .map(|&j| {
                        let u = Unit::Neuron { layer: l, idx: j };
                        if self.pruned(u) { pruned } else { self.color(u, dark) }
                    })
                    .collect();
                let mut opts = opts;
                opts.minification = egui::TextureFilter::Linear;
                Tiled::new(ctx, &format!("ffn-{l}"), [nn, 1], &px, opts)
            })
            .collect();
        self.ffn_key = Some(key);
    }

    /// Computes (and caches) connections of the selected unit, and the logit lens of a selected neuron.
    fn ensure_links(&mut self) {
        let Some(u) = self.selected else { return };
        for dir in [Dir::Out, Dir::In] {
            let key = (u, dir, self.a, self.by_activation, self.normalize);
            if self.links.contains_key(&key) {
                continue;
            }
            if !self.raw_links.contains_key(&(u, dir)) {
                match self.net.links(u, dir) {
                    Ok(v) => {
                        self.raw_links.insert((u, dir), v);
                    }
                    Err(e) => {
                        self.error = Some(format!("computing connections: {e}"));
                        continue;
                    }
                }
            }
            // The source unit's activation scales the flow; normalising divides out the size of the
            // other unit's weights, leaving how well the two are aligned.
            let p = &self.profs[self.a];
            let mut v: Vec<(Unit, f32)> = self.raw_links[&(u, dir)]
                .iter()
                .map(|&(t, x)| {
                    let src = if dir == Dir::Out { u } else { t };
                    let act = if self.by_activation { p.act(src) } else { 1.0 };
                    let norm = match (self.normalize, dir) {
                        (false, _) => 1.0,
                        (true, Dir::Out) => self.net.read_norm(t),
                        (true, Dir::In) => self.net.write_norm(t),
                    };
                    (t, x * act / norm.max(1e-12))
                })
                .collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            self.links.insert(key, v);
        }
        if let Unit::Neuron { layer, idx } = u
            && !self.lens.contains_key(&u)
        {
            match self.net.logit_lens(layer, idx, 12) {
                Ok((up, down)) => {
                    let name = |v: Vec<(u32, f32)>| {
                        v.into_iter().map(|(id, x)| (self.tok.decode(&[id], false).unwrap_or_default(), x)).collect()
                    };
                    let lens = (name(up), name(down));
                    self.lens.insert(u, lens);
                }
                Err(e) => self.error = Some(format!("logit lens: {e}")),
            }
        }
    }

    /// Strongest connections of the selected unit in one direction, split into the top neurons and top heads.
    fn top_links(&self, dir: Dir) -> Vec<(Unit, f32)> {
        let Some(u) = self.selected else { return Vec::new() };
        let Some(all) = self.links.get(&(u, dir, self.a, self.by_activation, self.normalize)) else { return Vec::new() };
        let near = |v: &&(Unit, f32)| v.0.layer().abs_diff(u.layer()) <= self.max_dist;
        let pick = |head: bool, k: usize| {
            all.iter().filter(near).filter(|(x, _)| matches!(x, Unit::Head { .. }) == head).take(k).copied().collect::<Vec<_>>()
        };
        let mut v = pick(false, self.k_neurons);
        v.extend(pick(true, self.k_heads));
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    fn select(&mut self, u: Option<Unit>) {
        self.selected = u;
        if let Some(u) = u {
            self.w_layer = u.layer();
        }
    }

    /// Selects a unit and scrolls the network view so it is on screen.
    fn focus(&mut self, u: Unit) {
        self.select(Some(u));
        self.tab = Tab::Network;
        if let Some(v) = &mut self.net_view {
            let w = anchor(&self.pos, self.net.cfg.num_attention_heads, self.net.cfg.intermediate_size, u, true);
            let s = v.scale();
            let area = self.net_area;
            v.pan = vec2(area.width() / 2.0 - w.x * s.x, area.height() / 2.0 - w.y * s.y);
        }
    }

    // --- side panels -----------------------------------------------------------------------

    fn controls(&mut self, ui: &mut Ui) {
        let a = &self.profs[self.a];
        ui.add_space(6.0);
        ui.label(RichText::new("activation-profiler").small().weak());
        ui.heading(self.cfg_model_name());
        ui.label(
            RichText::new(format!(
                "{} layers · {} heads ({} KV) · {} neurons/layer · hidden {}",
                self.cfg().num_hidden_layers,
                self.cfg().num_attention_heads,
                self.cfg().n_kv_heads(),
                self.cfg().intermediate_size,
                self.cfg().hidden_size
            ))
            .small(),
        );
        ui.label(
            RichText::new(format!("{} on {} · {} tokens · ppl {:.2}", a.name, a.data, a.tokens, a.perplexity)).small().weak(),
        );
        ui.add_space(4.0);
        self.model_picker(ui);
        ui.separator();

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Network, "Network");
            ui.selectable_value(&mut self.tab, Tab::Weights, "Weights");
            ui.selectable_value(&mut self.tab, Tab::Predict, "Predict");
            let label = if self.train.job.is_some() { "Train ⏵" } else { "Train" };
            ui.selectable_value(&mut self.tab, Tab::Train, label);
            let c = &self.compress;
            let busy = c.job.is_some() || c.lin_job.is_some() || c.attn_job.is_some() || c.search_job.is_some() || c.heal_job.is_some();
            let label = if busy { "Compress ⏵" } else { "Compress" };
            ui.selectable_value(&mut self.tab, Tab::Compress, label);
            let label = if self.tiny.busy() { "Tiny ⏵" } else { "Tiny" };
            ui.selectable_value(&mut self.tab, Tab::Tiny, label);
            let label = if self.pack.busy() { "Packages ⏵" } else { "Packages" };
            ui.selectable_value(&mut self.tab, Tab::Packages, label);
        });
        ui.add_space(4.0);

        egui::Grid::new("profile").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label("Profile");
            egui::ComboBox::from_id_salt("pa").selected_text(self.profs[self.a].name.clone()).show_ui(ui, |ui| {
                for (i, p) in self.profs.iter().enumerate() {
                    ui.selectable_value(&mut self.a, i, &p.name);
                }
            });
            ui.end_row();
            ui.label("Compare");
            let b_name = self.b.map_or("nothing".to_string(), |b| self.profs[b].name.clone());
            egui::ComboBox::from_id_salt("pb").selected_text(b_name).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.b, None, "nothing");
                for (i, p) in self.profs.iter().enumerate() {
                    ui.selectable_value(&mut self.b, Some(i), &p.name);
                }
            });
            ui.end_row();
            ui.label("Colour");
            ui.add_enabled_ui(self.prof_b().is_none(), |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.scale, Scale::Layer, "within layer");
                    ui.selectable_value(&mut self.scale, Scale::Model, "whole model");
                });
            });
            ui.end_row();
            ui.label("Neurons");
            let sorted = if self.prof_b().is_some() { "by difference" } else { "weak to strong" };
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.order, Order::Sorted, sorted);
                ui.selectable_value(&mut self.order, Order::Index, "by index");
            });
            ui.end_row();
            ui.label("Prune");
            ui.add(egui::Slider::new(&mut self.prune, 0.0..=90.0).step_by(5.0).suffix("% FFN"));
            ui.end_row();
        });
        self.legend(ui);

        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Layers").strong());
            ui.label(RichText::new("click to turn off").small().weak());
            if self.off.contains(&true) && ui.small_button("all on").clicked() {
                self.off.fill(false);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            let off_color = Color32::from_rgb(0xe3, 0x49, 0x48);
            for l in 0..self.off.len() {
                let label = RichText::new(format!("L{l}")).monospace().small();
                let label = if self.off[l] { label.strikethrough().color(off_color) } else { label };
                let bi = self.profs[self.a].bi[l];
                if ui.selectable_label(self.off[l], label).on_hover_text(format!("block influence {bi:.3} (lower = changes the residual stream less)")).clicked() {
                    self.off[l] = !self.off[l];
                }
            }
        });
        if !self.added_off.is_empty() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Added layers").strong().color(ADDED_COLOR));
                ui.label(RichText::new("trained with `train`").small().weak());
            });
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                for j in 0..self.added_off.len() {
                    let after = self.model.added[j].after;
                    let label = RichText::new(format!("+ after L{after}")).monospace().small();
                    let label = if self.added_off[j] { label.strikethrough().weak() } else { label.color(ADDED_COLOR) };
                    if ui.selectable_label(!self.added_off[j], label).on_hover_text("Click to switch this trained layer on or off").clicked() {
                        self.added_off[j] = !self.added_off[j];
                    }
                }
            });
        }
        ui.add_space(4.0);
        self.size_summary(ui);

        ui.separator();
        ui.label(RichText::new("Connections of the selected unit").strong());
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.show, Show::Out, RichText::new("writes into").color(OUT_COLOR));
            ui.selectable_value(&mut self.show, Show::In, RichText::new("reads from").color(IN_COLOR));
            ui.selectable_value(&mut self.show, Show::Both, "both");
        });
        let nl = self.net.n_layers();
        ui.add(egui::Slider::new(&mut self.k_neurons, 0..=80).text("top neurons"));
        ui.add(egui::Slider::new(&mut self.k_heads, 0..=40).text("top heads"));
        ui.add(egui::Slider::new(&mut self.max_dist, 0..=nl).text("max layers apart"));
        ui.checkbox(&mut self.by_activation, "scale by measured activation")
            .on_hover_text("Off: weights only (what could flow). On: also times the source unit's activation RMS from the profile (what does flow).");
        ui.checkbox(&mut self.normalize, "normalise by the other unit's weight size")
            .on_hover_text("Divides out how big the other unit's read (or write) weights are, so you see how well the two are aligned rather than which late-layer units simply have the largest weights.");

        if self.tab == Tab::Network {
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Neuron spread");
                if let Some(v) = &mut self.net_view {
                    let mut s = v.stretch;
                    if ui.add(egui::Slider::new(&mut s, 1.0..=60.0).logarithmic(true).suffix("×")).changed() {
                        let area = self.net_area;
                        v.rezoom(area, area.center(), v.zoom, s);
                    }
                }
            });
            if ui.button("Fit width").clicked() {
                self.net_view = None;
            }
        }

        ui.separator();
        ui.label(
            RichText::new(
                "Click a head or neuron to select it, or a layer label (L0, L1, …) to turn that layer off. Drag or scroll to move, Ctrl+scroll to zoom, \
                 double-click an FFN row to spread its neurons out.\n\n\
                 Lines are direct weight paths through the residual stream: \
                 the size of (reader weights × writer weights), input-norm gains included.",
            )
            .small()
            .weak(),
        );
        if let Some(e) = &self.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
    }

    fn cfg_model_name(&self) -> String {
        let m = &self.profs[self.a].model;
        m.rsplit('/').next().unwrap_or(m).to_string()
    }

    fn legend(&self, ui: &mut Ui) {
        let dark = ui.visuals().dark_mode;
        let b = self.prof_b();
        let stops = if b.is_some() { div(dark) } else { seq(dark) };
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width().min(260.0), 12.0), Sense::hover());
        let n = 48;
        for i in 0..n {
            let x0 = rect.left() + rect.width() * i as f32 / n as f32;
            let x1 = rect.left() + rect.width() * (i + 1) as f32 / n as f32 + 0.5;
            ui.painter().rect_filled(
                Rect::from_min_max(pos2(x0, rect.top()), pos2(x1, rect.bottom())),
                0.0,
                ramp(stops, (i as f32 + 0.5) / n as f32),
            );
        }
        let a = &self.profs[self.a];
        let (lo, mid, hi) = match (b, self.scale) {
            (Some(b), _) => (format!("4× {}", b.name), "same".to_string(), format!("4× {}", a.name)),
            (None, Scale::Layer) => ("¼× median".into(), "".into(), "8× median".into()),
            (None, Scale::Model) => (format!("{:.3}", 10f32.powf(a.ffn_log.0)), "log".into(), format!("{:.1}", 10f32.powf(a.ffn_log.1))),
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(lo).small());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(hi).small());
                ui.centered_and_justified(|ui| ui.label(RichText::new(mid).small()));
            });
        });
        let what = if b.is_some() {
            "Which profile uses each unit more (scores normalised per layer)."
        } else {
            "Importance: neurons = activation RMS × down_proj column norm (Wanda); heads = output RMS × o_proj norm."
        };
        ui.label(RichText::new(what).small().weak());
    }

    fn details(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        let Some(u) = self.selected else {
            ui.heading("Nothing selected");
            ui.label(RichText::new("Click any head or neuron in the network view, or a row/column in the weights view.").weak());
            self.layer_summary(ui);
            return;
        };
        let a = &self.profs[self.a];
        ui.heading(u.label());
        let cfg = self.cfg();
        egui::Grid::new("sel").num_columns(2).spacing([10.0, 3.0]).show(ui, |ui| {
            ui.label("score");
            ui.monospace(format!("{:.4}", a.score(u)));
            ui.end_row();
            match u {
                Unit::Neuron { layer, idx } => {
                    ui.label("vs layer median");
                    ui.monospace(format!("{:.2}×", a.rel(u)));
                    ui.end_row();
                    ui.label("rank in layer");
                    ui.monospace(format!("{:.0}% (0 = weakest)", a.rank[layer][idx] * 100.0));
                    ui.end_row();
                    ui.label("activation RMS");
                    ui.monospace(format!("{:.4}", a.ffn_rms[layer][idx]));
                    ui.end_row();
                }
                Unit::Head { layer, head } => {
                    ui.label("vs layer mean");
                    ui.monospace(format!("{:.2}×", a.rel(u)));
                    ui.end_row();
                    ui.label("output RMS");
                    ui.monospace(format!("{:.4}", a.head_rms[layer][head]));
                    ui.end_row();
                    let rep = cfg.num_attention_heads / cfg.n_kv_heads();
                    let g = head / rep;
                    ui.label("KV group");
                    ui.monospace(format!("kv{g}, shared by heads {}–{}", g * rep, g * rep + rep - 1));
                    ui.end_row();
                }
            }
            if let Some(b) = self.prof_b() {
                ui.label(format!("on {}", b.name));
                let r = a.rel(u) / b.rel(u);
                ui.monospace(format!(
                    "{:.4} ({})",
                    b.score(u),
                    if r >= 1.0 { format!("{r:.2}× more on {}", a.name) } else { format!("{:.2}× more on {}", 1.0 / r, b.name) }
                ));
                ui.end_row();
            }
        });
        ui.horizontal(|ui| {
            let mats: &[Mat] = match u {
                Unit::Head { .. } => &[Mat::Q, Mat::K, Mat::V, Mat::O],
                Unit::Neuron { .. } => &[Mat::Gate, Mat::Up, Mat::Down],
            };
            ui.label("weights:");
            for &m in mats {
                if ui.small_button(m.name()).clicked() {
                    self.tab = Tab::Weights;
                    self.w_layer = u.layer();
                    self.w_mat = m;
                }
            }
        });

        if let Some((up, down)) = self.lens.get(&u) {
            ui.separator();
            ui.label(RichText::new("Logit lens: tokens its output pushes").strong())
                .on_hover_text("down_proj column through the final norm and lm_head, skipping the layers after it.");
            let show = |ui: &mut Ui, title: &str, v: &[(String, f32)]| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(title).small().weak());
                    for (t, _) in v {
                        ui.label(RichText::new(format!("{:?}", t)).monospace().small());
                    }
                });
            };
            show(ui, "up", up);
            show(ui, "down", down);
        }

        let mut go = None;
        for (dir, title, color) in [(Dir::Out, "Writes most into (later units)", OUT_COLOR), (Dir::In, "Reads most from (earlier units)", IN_COLOR)] {
            if (dir == Dir::Out && self.show == Show::In) || (dir == Dir::In && self.show == Show::Out) {
                continue;
            }
            let links = self.top_links(dir);
            ui.separator();
            ui.label(RichText::new(title).strong().color(color));
            if links.is_empty() {
                ui.label(RichText::new("none in range").weak());
            }
            let max = links.first().map_or(1.0, |l| l.1);
            egui::ScrollArea::vertical().id_salt(title).max_height(260.0).show(ui, |ui| {
                for (t, s) in links {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(vec2(48.0, 8.0), Sense::hover());
                        ui.painter().rect_filled(Rect::from_min_size(r.min, vec2(48.0 * s / max, 8.0)), 1.0, color);
                        if ui.selectable_label(false, RichText::new(t.label()).monospace()).clicked() {
                            go = Some(t);
                        }
                        ui.label(RichText::new(format!("{s:.3}")).small().weak());
                    });
                }
            });
        }
        if let Some(t) = go {
            self.focus(t);
        }
    }

    fn layer_summary(&self, ui: &mut Ui) {
        let a = &self.profs[self.a];
        ui.separator();
        ui.label(RichText::new("Layers least changing the residual stream").strong());
        let mut order: Vec<usize> = (1..a.bi.len() - 1).collect();
        order.sort_by(|&x, &y| a.bi[x].total_cmp(&a.bi[y]));
        for l in order.iter().take(6) {
            ui.monospace(format!("L{l:<3} block influence {:.4}", a.bi[*l]));
        }
    }

    // --- network view ----------------------------------------------------------------------

    fn network(&mut self, ui: &mut Ui) {
        let dark = ui.visuals().dark_mode;
        let (nl, nh, nkv, nn) = (self.net.n_layers(), self.cfg().num_attention_heads, self.cfg().n_kv_heads(), self.cfg().intermediate_size);
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let full = resp.rect;
        let area = Rect::from_min_max(pos2(full.left() + GUTTER_L, full.top()), pos2(full.right() - GUTTER_R, full.bottom()));
        self.net_area = area;
        let world = vec2(W, TOP + nl as f32 * BAND + 48.0);
        let mut view = self.net_view.unwrap_or_else(|| View::fit(area, world, true));
        let hover_world = resp.hover_pos().filter(|p| area.contains(*p)).map(|p| view.to_world(area.min, p));
        let hover = hover_world.and_then(|w| self.hit(w));
        if resp.double_clicked()
            && let (Some(Unit::Neuron { .. }), Some(p)) = (hover, resp.hover_pos())
        {
            let s = if view.stretch < 4.0 { 16.0 } else { 1.0 };
            view.rezoom(area, p, view.zoom, s);
        }
        view.interact(ui, &resp, area, world);
        self.net_view = Some(view);
        if resp.clicked() {
            match resp.interact_pointer_pos().filter(|p| p.x < area.left()) {
                // Clicking the layer label in the left gutter switches that layer on or off.
                Some(p) => {
                    let l = ((view.to_world(area.min, p).y - TOP) / BAND).floor();
                    if l >= 0.0 && (l as usize) < nl {
                        self.off[l as usize] = !self.off[l as usize];
                    }
                }
                None => self.select(hover),
            }
        }

        let o = area.min;
        let at = |x: f32, y: f32| view.to_screen(o, pos2(x, y));
        let p = painter.with_clip_rect(area);
        let vis = ui.visuals();
        let (ink, text, weak) = (vis.strong_text_color(), vis.text_color(), vis.weak_text_color());
        let band_bg = if dark { Color32::from_white_alpha(7) } else { Color32::from_black_alpha(9) };
        let box_bg = if dark { Color32::from_white_alpha(14) } else { Color32::from_black_alpha(14) };
        let mono = |s: f32| FontId::monospace(s);
        let s = view.scale();
        let hw = W / nh as f32;
        let rep = nh / nkv;
        let spine = full.left() + GUTTER_L - 14.0;

        // Embedding at the top, LM head at the bottom, residual stream as a spine down the left gutter.
        let emb = Rect::from_two_pos(at(0.0, 10.0), at(W, 38.0));
        let lm_y = TOP + nl as f32 * BAND + 8.0;
        let lm = Rect::from_two_pos(at(0.0, lm_y), at(W, lm_y + 28.0));
        let resid = Stroke::new(3.0, weak.gamma_multiply(0.6));
        painter.vline(spine, emb.center().y..=lm.center().y, resid);
        for (r, label) in [
            (emb, format!("token embedding  {} × {}", self.cfg().vocab_size, self.cfg().hidden_size)),
            (lm, format!("final norm + lm_head  {} × {}", self.cfg().hidden_size, self.cfg().vocab_size)),
        ] {
            p.rect_filled(r, 3.0, box_bg);
            // Keep the label inside the box; a box narrower than the label (zoomed far out) just centres it.
            let x = if r.width() > 400.0 { area.center().x.clamp(r.left() + 200.0, r.right() - 200.0) } else { r.center().x };
            p.text(pos2(x, r.center().y), Align2::CENTER_CENTER, label, mono(12.0), text);
            painter.hline(spine..=area.left(), r.center().y, resid);
        }
        painter.text(pos2(full.left() + 8.0, full.top() + 10.0), Align2::LEFT_TOP, "layer", mono(11.0), weak);
        painter.text(pos2(full.left() + 8.0, full.top() + 24.0), Align2::LEFT_TOP, "| = residual", mono(10.0), weak);

        let a = &self.profs[self.a];
        let mut lowest: Vec<usize> = (1..nl - 1).collect();
        lowest.sort_by(|&x, &y| a.bi[x].total_cmp(&a.bi[y]));
        lowest.truncate(4);
        let bi_x = full.right() - GUTTER_R + 14.0;
        let bi_w = GUTTER_R - 70.0;
        painter.text(pos2(bi_x, full.top() + 10.0), Align2::LEFT_TOP, "block influence", mono(11.0), weak);

        for l in 0..nl {
            let y0 = TOP + l as f32 * BAND;
            let (sy0, sy1) = (at(0.0, y0).y, at(0.0, y0 + BAND).y);
            if sy1 < full.top() || sy0 > full.bottom() {
                continue;
            }
            // Band across the whole width, gutters included, so each layer reads as one row.
            if l % 2 == 0 {
                painter.rect_filled(Rect::from_x_y_ranges(full.x_range(), sy0..=sy1), 0.0, band_bg);
            }
            painter.hline(full.x_range(), sy0, Stroke::new(1.0, band_bg.gamma_multiply(2.0)));
            let (hy0, hy1) = (at(0.0, y0 + HEAD_Y.0).y, at(0.0, y0 + HEAD_Y.1).y);
            let (fy0, fy1) = (at(0.0, y0 + FFN_Y.0).y, at(0.0, y0 + FFN_Y.1).y);
            let label_size = (BAND * s.y * 0.28).clamp(10.0, 18.0);
            let off_color = Color32::from_rgb(0xe3, 0x49, 0x48);
            let (label, label_color) = if self.off[l] { (format!("L{l} off"), off_color) } else { (format!("L{l}"), ink) };
            painter.text(pos2(full.left() + 10.0, (sy0 + sy1) / 2.0), Align2::LEFT_CENTER, label, mono(label_size), label_color);
            for (yy0, yy1, name) in [(hy0, hy1, "attn"), (fy0, fy1, "ffn")] {
                let cy = (yy0 + yy1) / 2.0;
                painter.hline(spine..=area.left(), cy, Stroke::new(1.0, weak.gamma_multiply(0.7)));
                painter.circle_filled(pos2(spine, cy), 3.0, weak);
                if yy1 - yy0 >= 9.0 {
                    painter.text(pos2(spine - 7.0, cy), Align2::RIGHT_CENTER, name, mono(9.5), weak);
                }
            }

            // KV-group brackets: heads under one bracket share the same k and v weights.
            let ky = at(0.0, y0 + KV_Y).y;
            for g in 0..nkv {
                let (x0, x1) = (at((g * rep) as f32 * hw + 3.0, 0.0).x, at(((g + 1) * rep) as f32 * hw - 3.0, 0.0).x);
                let st = Stroke::new(1.0, weak);
                p.hline(x0..=x1, ky, st);
                p.vline(x0, ky..=hy0 - 1.0, st);
                p.vline(x1, ky..=hy0 - 1.0, st);
                if hy0 - sy0 > 12.0 {
                    p.text(pos2((x0 + x1) / 2.0, ky), Align2::CENTER_BOTTOM, format!("kv{g}"), mono(9.5), weak);
                }
            }
            for h in 0..nh {
                let u = Unit::Head { layer: l, head: h };
                let r = Rect::from_two_pos(at(h as f32 * hw + 2.0, y0 + HEAD_Y.0), at((h + 1) as f32 * hw - 2.0, y0 + HEAD_Y.1));
                let c = self.color(u, dark);
                p.rect_filled(r, 2.0, c);
                if r.width() > 26.0 && r.height() > 11.0 {
                    p.text(r.center(), Align2::CENTER_CENTER, format!("h{h}"), mono(10.0), text_on(c));
                }
            }
            let fr = Rect::from_two_pos(at(0.0, y0 + FFN_Y.0), at(W, y0 + FFN_Y.1));
            self.ffn_tex[l].paint(&p, fr);
            if fr.width() / nn as f32 > 6.0 && fr.height() > 11.0 {
                // Zoomed in far enough to label individual neurons.
                let c0 = ((area.left() - fr.left()) / fr.width() * nn as f32).floor().max(0.0) as usize;
                let c1 = (((area.right() - fr.left()) / fr.width() * nn as f32).ceil() as usize).min(nn);
                let cw = fr.width() / nn as f32;
                for c in c0..c1 {
                    let x = fr.left() + (c as f32 + 0.5) * cw;
                    if cw > 30.0 || c % ((30.0 / cw).ceil() as usize) == 0 {
                        p.text(pos2(x, fr.center().y), Align2::CENTER_CENTER, self.cols[l][c].to_string(), mono(9.0), weak);
                    }
                }
            }

            let bi = a.bi[l];
            let by = (sy0 + sy1) / 2.0;
            let bh = ((sy1 - sy0) * 0.25).clamp(3.0, 10.0);
            painter.rect_filled(Rect::from_min_size(pos2(bi_x, by - bh / 2.0), vec2((bi * bi_w).max(1.5), bh)), 2.0, ramp(seq(dark), 0.6));
            let mut note = format!("{bi:.3}");
            if lowest.contains(&l) {
                note += " low";
            }
            painter.text(pos2(bi_x + bi * bi_w + 5.0, by), Align2::LEFT_CENTER, note, mono(10.0), if lowest.contains(&l) { ink } else { weak });

            if self.off[l] {
                let band = Rect::from_x_y_ranges(area.x_range(), sy0..=sy1);
                p.rect_filled(band, 0.0, vis.panel_fill.gamma_multiply(0.75));
                p.text(band.center(), Align2::CENTER_CENTER, "layer off (skipped)", mono(label_size), off_color);
            }
            // Trained layers inserted after this one run between this band and the next.
            let added: Vec<usize> = (0..self.added_off.len()).filter(|&j| self.model.added[j].after == l).collect();
            for (k, &j) in added.iter().enumerate() {
                let on = !self.added_off[j];
                let color = if on { ADDED_COLOR } else { weak };
                let y = sy1 - 3.0 - 7.0 * k as f32;
                painter.hline(spine..=area.right(), y, Stroke::new(if on { 3.0 } else { 1.0 }, color));
                let label = if on { "+ added layer (trained)" } else { "+ added layer (off)" };
                p.text(pos2(area.center().x, y - 2.0), Align2::CENTER_BOTTOM, label, mono(10.0), color);
            }
        }

        // Connections of the selected unit.
        if let Some(sel) = self.selected {
            let (nh_, nn_) = (nh, nn);
            let anchor_s = |u: Unit, top: bool| {
                let w = anchor(&self.pos, nh_, nn_, u, top);
                at(w.x, w.y)
            };
            for (dir, color) in [(Dir::In, IN_COLOR), (Dir::Out, OUT_COLOR)] {
                if (dir == Dir::Out && self.show == Show::In) || (dir == Dir::In && self.show == Show::Out) {
                    continue;
                }
                let links = self.top_links(dir);
                let max = links.first().map_or(1.0, |l| l.1).max(1e-12);
                for &(t, st) in links.iter().rev() {
                    let n = st / max;
                    let (p0, p3) = match dir {
                        Dir::Out => (anchor_s(sel, false), anchor_s(t, true)),
                        Dir::In => (anchor_s(t, false), anchor_s(sel, true)),
                    };
                    let dy = ((p3.y - p0.y) * 0.5).max(20.0);
                    let stroke = Stroke::new(0.7 + 3.3 * n, color.gamma_multiply(0.25 + 0.75 * n));
                    p.add(CubicBezierShape::from_points_stroke([p0, p0 + vec2(0.0, dy), p3 - vec2(0.0, dy), p3], false, Color32::TRANSPARENT, stroke));
                    self.mark(&p, &at, t, Stroke::new(2.0, color));
                }
            }
            self.mark(&p, &at, sel, Stroke::new(2.5, ink));
        }
        if let Some(h) = hover {
            self.mark(&p, &at, h, Stroke::new(1.5, ink));
            let tip = self.tooltip(h);
            resp.on_hover_ui_at_pointer(|ui| {
                ui.label(RichText::new(tip).monospace().small());
            });
        }
    }

    /// Outlines a head, or draws a tick through a neuron's column (visible even when columns are sub-pixel).
    fn mark(&self, p: &egui::Painter, at: &dyn Fn(f32, f32) -> Pos2, u: Unit, stroke: Stroke) {
        let (nh, nn) = (self.cfg().num_attention_heads, self.cfg().intermediate_size);
        let y0 = TOP + u.layer() as f32 * BAND;
        match u {
            Unit::Head { head, .. } => {
                let hw = W / nh as f32;
                let r = Rect::from_two_pos(at(head as f32 * hw + 2.0, y0 + HEAD_Y.0), at((head + 1) as f32 * hw - 2.0, y0 + HEAD_Y.1));
                p.rect_stroke(r.expand(1.0), 3.0, stroke, StrokeKind::Outside);
            }
            Unit::Neuron { layer, idx } => {
                let c = self.pos[layer][idx] as f32;
                let (x0, x1) = (at(c / nn as f32 * W, 0.0).x, at((c + 1.0) / nn as f32 * W, 0.0).x);
                let (ya, yb) = (at(0.0, y0 + FFN_Y.0).y, at(0.0, y0 + FFN_Y.1).y);
                if x1 - x0 > 4.0 {
                    p.rect_stroke(Rect::from_x_y_ranges(x0..=x1, ya..=yb), 1.0, stroke, StrokeKind::Outside);
                } else {
                    p.vline((x0 + x1) / 2.0, ya - 3.0..=yb + 3.0, stroke);
                }
            }
        }
    }

    fn hit(&self, w: Pos2) -> Option<Unit> {
        let (nl, nh, nn) = (self.net.n_layers(), self.cfg().num_attention_heads, self.cfg().intermediate_size);
        if w.x < 0.0 || w.x >= W || w.y < TOP {
            return None;
        }
        let layer = ((w.y - TOP) / BAND) as usize;
        if layer >= nl {
            return None;
        }
        let y = w.y - TOP - layer as f32 * BAND;
        if (HEAD_Y.0..HEAD_Y.1).contains(&y) {
            return Some(Unit::Head { layer, head: ((w.x / W * nh as f32) as usize).min(nh - 1) });
        }
        if (FFN_Y.0..FFN_Y.1).contains(&y) {
            let c = ((w.x / W * nn as f32) as usize).min(nn - 1);
            return Some(Unit::Neuron { layer, idx: self.cols[layer][c] });
        }
        None
    }

    fn tooltip(&self, u: Unit) -> String {
        let a = &self.profs[self.a];
        let mut s = format!("{}\nscore {:.4} · {:.2}× layer {}", u.label(), a.score(u), a.rel(u), if matches!(u, Unit::Head { .. }) { "mean" } else { "median" });
        if let Unit::Neuron { layer, idx } = u {
            s += &format!("\nrank {:.0}% (0 = weakest)", a.rank[layer][idx] * 100.0);
            if self.pruned(u) {
                s += &format!("\ncut at {:.0}% pruning", self.prune);
            }
        }
        if let Some(b) = self.prof_b() {
            let r = a.rel(u) / b.rel(u);
            s += &if r >= 1.0 { format!("\n{r:.2}× more on {}", a.name) } else { format!("\n{:.2}× more on {}", 1.0 / r, b.name) };
        }
        for (dir, word) in [(Dir::Out, "writes into"), (Dir::In, "reads from")] {
            if let Some(i) = self.top_links(dir).iter().position(|(t, _)| *t == u) {
                s += &format!("\n#{} unit the selection {word}", i + 1);
            }
        }
        s
    }

    // --- weights view ----------------------------------------------------------------------

    /// The model and masks for one side of the comparison: the original, or with every modification on
    /// (layers off, the prune slider, added layers, and a loaded Compress result, healed or not).
    fn side(&self, modified: bool) -> Result<(&Model, Masks)> {
        let nl = self.cfg().num_hidden_layers;
        if !modified {
            let mut masks = Masks::none(nl);
            masks.added_off = vec![true; self.model.added.len()];
            return Ok((&self.model, masks));
        }
        let (m, mut masks) = match self.applied.as_ref().and_then(|a| a.healed.as_ref()) {
            Some(h) => (&h.0, h.1.clone()),
            None => {
                let mut masks = Masks::none(nl);
                masks.added_off = self.added_off.clone();
                if let Some(a) = &self.applied {
                    masks.down = a.down.clone();
                    masks.ffn_linear = a.linear.clone();
                    masks.attn = a.attn.clone();
                }
                (&self.model, masks)
            }
        };
        masks.skip = self.off.clone();
        if self.prune > 0.0 {
            let dtype = m.unembedding().1.dtype();
            for (l, rank) in self.profs[self.a].rank.iter().enumerate() {
                let keep: Vec<f32> = rank.iter().map(|&r| if r < self.prune / 100.0 { 0.0 } else { 1.0 }).collect();
                let keep = Tensor::new(keep, &m.device)?.to_dtype(dtype)?;
                masks.ffn[l] = Some(match masks.ffn[l].take() {
                    Some(old) => (old * keep)?,
                    None => keep,
                });
            }
        }
        Ok((m, masks))
    }

    /// Next-token probabilities after `ids`, from the original model or the modified one.
    fn probs(&self, ids: &[u32], modified: bool) -> Result<Vec<f32>> {
        let (m, masks) = self.side(modified)?;
        let input = Tensor::new(ids, &m.device)?.unsqueeze(0)?;
        let logits = m.forward(&input, &masks, None)?.squeeze(0)?;
        let last = logits.get(ids.len() - 1)?.to_dtype(candle_core::DType::F32)?;
        Ok(candle_nn::ops::softmax_last_dim(&last)?.to_vec1::<f32>()?)
    }

    /// Next-token probabilities after `ids`, reusing and extending `cache`, which must hold a prefix of `ids`
    /// computed with the same side.
    fn probs_cached(&self, ids: &[u32], modified: bool, cache: &mut KvCache) -> Result<Vec<f32>> {
        let (m, masks) = self.side(modified)?;
        let new = &ids[cache.len..];
        let input = Tensor::new(new, &m.device)?.unsqueeze(0)?;
        let logits = m.forward_cached(&input, &masks, cache)?.squeeze(0)?;
        let last = logits.get(new.len() - 1)?.to_dtype(candle_core::DType::F32)?;
        Ok(candle_nn::ops::softmax_last_dim(&last)?.to_vec1::<f32>()?)
    }

    /// Top next tokens after `ids`, from the original model or the modified one.
    fn next_tokens(&self, ids: &[u32], modified: bool) -> Result<Vec<(String, f32)>> {
        let probs = self.probs(ids, modified)?;
        let mut order: Vec<u32> = (0..probs.len() as u32).collect();
        order.sort_by(|&a, &b| probs[b as usize].total_cmp(&probs[a as usize]));
        Ok(order
            .into_iter()
            .take(PREDICT_K)
            .map(|id| (self.tok.decode(&[id], false).unwrap_or_default(), probs[id as usize]))
            .collect())
    }

    fn run_prediction(&self) -> Result<Option<Prediction>> {
        let enc = self.tok.encode(self.prompt.as_str(), false).map_err(anyhow::Error::msg)?;
        let ids = enc.get_ids();
        if ids.is_empty() {
            return Ok(None);
        }
        let ids = &ids[ids.len().saturating_sub(self.cfg().max_position_embeddings)..];
        let tokens = ids.iter().map(|&id| self.tok.decode(&[id], false).unwrap_or_default()).collect();
        let top = self.next_tokens(ids, false)?;
        let pruned = if self.modified() { Some(self.next_tokens(ids, true)?) } else { None };
        Ok(Some(Prediction { tokens, top, pruned }))
    }

    fn predict(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("Next-token prediction");
        let device = if self.model.device.is_cuda() { "GPU (CUDA, bf16)" } else { "CPU (f32)" };
        ui.label(RichText::new(format!("Type some text; the model's most likely next tokens update as you type. Running on {device}.")).weak());
        ui.add_space(4.0);
        ui.add(egui::TextEdit::multiline(&mut self.prompt).desired_width(f32::INFINITY).desired_rows(3));

        let key = (self.prompt.clone(), self.prune, self.a, self.off.clone(), self.added_off.clone());
        if self.pred_key.as_ref() != Some(&key) {
            match self.run_prediction() {
                Ok(p) => self.pred = p,
                Err(e) => self.error = Some(format!("prediction failed: {e}")),
            }
            self.pred_key = Some(key);
            self.pred_serial += 1;
            self.generation = None;
            if self.gen_auto {
                self.start_generation(self.gen_len);
            }
        }
        let Some(pred) = &self.pred else {
            ui.label(RichText::new("Enter some text to see predictions.").weak());
            return;
        };

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} tokens:", pred.tokens.len())).small().weak());
            ui.spacing_mut().item_spacing.x = 2.0;
            for t in &pred.tokens {
                ui.label(RichText::new(format!("{t:?}")).monospace().small().background_color(ui.visuals().faint_bg_color));
            }
        });
        ui.separator();

        let list = |ui: &mut Ui, title: String, v: &[(String, f32)], color: Color32| {
            ui.vertical(|ui| {
                ui.label(RichText::new(title).strong());
                egui::Grid::new(ui.next_auto_id()).num_columns(3).spacing([10.0, 3.0]).show(ui, |ui| {
                    for (t, p) in v {
                        ui.label(RichText::new(format!("{t:?}")).monospace());
                        let (r, _) = ui.allocate_exact_size(vec2(160.0, 10.0), Sense::hover());
                        ui.painter().rect_filled(r, 1.0, ui.visuals().faint_bg_color);
                        ui.painter().rect_filled(Rect::from_min_size(r.min, vec2(160.0 * p, 10.0)), 1.0, color);
                        ui.monospace(format!("{:5.1}%", p * 100.0));
                        ui.end_row();
                    }
                });
            });
        };
        ui.horizontal_top(|ui| {
            list(ui, "Original model".to_string(), &pred.top, ui.visuals().selection.bg_fill);
            if let Some(pruned) = &pred.pruned {
                ui.add_space(24.0);
                let mut what = Vec::new();
                if self.prune > 0.0 {
                    what.push(format!("{:.0}% weakest FFN neurons ({})", self.prune, self.profs[self.a].name));
                }
                let off: Vec<String> = (0..self.off.len()).filter(|&l| self.off[l]).map(|l| format!("L{l}")).collect();
                if !off.is_empty() {
                    what.push(format!("layers {} off", off.join(", ")));
                }
                let added: Vec<String> =
                    (0..self.added_off.len()).filter(|&j| !self.added_off[j]).map(|j| format!("L{}", self.model.added[j].after)).collect();
                if !added.is_empty() {
                    what.push(format!("trained layers after {}", added.join(", ")));
                }
                if let Some(a) = &self.applied {
                    what.push(a.label.clone());
                }
                let color = if self.prune == 0.0 && !self.off.contains(&true) && self.applied.is_none() { ADDED_COLOR } else { OUT_COLOR };
                list(ui, format!("Modified: {}", what.join(" + ")), pruned, color);
            }
        });
        if pred.pruned.is_none() {
            ui.add_space(8.0);
            ui.label(
                RichText::new("Move the prune slider, turn layers off, switch on trained layers or apply a result from the Compress tab to compare against the original model.").small().weak(),
            );
        }
        ui.add_space(10.0);
        ui.separator();
        self.continuation(ui);
        ui.add_space(10.0);
        ui.separator();
        self.size_summary(ui);
    }

    /// Starts generating `target` tokens after the prompt for both sides.
    fn start_generation(&mut self, target: usize) {
        let Ok(enc) = self.tok.encode(self.prompt.as_str(), false) else { return };
        if enc.get_ids().is_empty() {
            return;
        }
        let modified = self.modified();
        self.generation = Some(Generation {
            serial: self.pred_serial,
            prompt: enc.get_ids().to_vec(),
            out: [Vec::new(), Vec::new()],
            done: [false, !modified],
            target,
            cache: [KvCache::new(), KvCache::new()],
            start: [0, 0],
        });
    }

    /// Adds one token to each unfinished side. Returns whether there is more to do.
    fn step_generation(&mut self) -> Result<bool> {
        let Some(mut g) = self.generation.take() else { return Ok(false) };
        let eos = self.tok.token_to_id("<|endoftext|>");
        let max = self.cfg().max_position_embeddings;
        for side in 0..2 {
            if g.done[side] || g.out[side].len() >= g.target {
                continue;
            }
            let ids: Vec<u32> = g.prompt.iter().chain(&g.out[side]).copied().collect();
            if ids.len() - g.start[side] > max {
                // Out of context: start over on the last half of it, so this happens once every max/2 tokens.
                g.start[side] = ids.len() - max / 2;
                g.cache[side] = KvCache::new();
            }
            let probs = self.probs_cached(&ids[g.start[side]..], side == 1, &mut g.cache[side]);
            let probs = match probs {
                Ok(p) => p,
                Err(e) => {
                    self.generation = Some(g);
                    return Err(e);
                }
            };
            let t = sample(&probs, self.gen_temp, &mut self.rng);
            g.out[side].push(t);
            g.done[side] |= Some(t) == eos;
        }
        let more = (0..2).any(|s| !g.done[s] && g.out[s].len() < g.target);
        self.generation = Some(g);
        Ok(more)
    }

    fn continuation(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Continuation").strong());
            ui.checkbox(&mut self.gen_auto, "auto-continue").on_hover_text("Start writing a continuation whenever the text or settings change.");
            ui.add(egui::Slider::new(&mut self.gen_len, 5..=20000).logarithmic(true).suffix(" tokens"))
                .on_hover_text("Tokens per Continue. Each new token reruns the whole text, so very long runs get slower as they grow.");
            ui.add(egui::Slider::new(&mut self.gen_temp, 0.0..=1.5).text("temperature"))
                .on_hover_text("0 always takes the most likely token. Higher values sample more freely.");
        });
        let stale = self.generation.as_ref().is_some_and(|g| g.serial != self.pred_serial);
        let running = !stale && self.generation.as_ref().is_some_and(|g| (0..2).any(|s| !g.done[s] && g.out[s].len() < g.target));
        ui.horizontal(|ui| {
            if running {
                if ui.button("Stop").clicked()
                    && let Some(g) = &mut self.generation
                {
                    g.target = g.out[0].len().max(g.out[1].len());
                }
            } else if ui.button("Continue").on_hover_text("Write more tokens").clicked() {
                match &mut self.generation {
                    Some(g) if !stale => {
                        g.target = g.out[0].len().max(g.out[1].len()) + self.gen_len;
                    }
                    _ => self.start_generation(self.gen_len),
                }
            }
            let has_original = self.generation.as_ref().is_some_and(|g| !g.out[0].is_empty());
            if ui.add_enabled(has_original, egui::Button::new("Use original's text as prompt")).clicked()
                && let Some(g) = &self.generation
            {
                self.prompt.push_str(&self.tok.decode(&g.out[0], false).unwrap_or_default());
            }
            if self.generation.is_some() && ui.button("Clear").clicked() {
                self.generation = None;
            }
        });
        if running {
            match self.step_generation() {
                Ok(_) => ui.ctx().request_repaint(),
                Err(e) => {
                    self.error = Some(format!("generation failed: {e}"));
                    self.generation = None;
                }
            }
        }
        let Some(g) = &self.generation else {
            ui.label(RichText::new("Press Continue to have the model keep writing.").small().weak());
            return;
        };
        let vis = ui.visuals().clone();
        let tail: String = {
            let p = self.prompt.trim_end_matches('\n');
            let start = p.char_indices().rev().nth(80).map_or(0, |(i, _)| i);
            format!("{}{}", if start > 0 { "…" } else { "" }, &p[start..])
        };
        let show = |ui: &mut Ui, title: &str, ids: &[u32], color: Color32| {
            ui.vertical(|ui| {
                let text = self.tok.decode(ids, false).unwrap_or_default();
                ui.horizontal(|ui| {
                    ui.label(RichText::new(title).strong());
                    if ui.add_enabled(!text.is_empty(), egui::Button::new("Copy").small()).on_hover_text("Copy this model's continuation").clicked() {
                        ui.ctx().copy_text(text.clone());
                    }
                    if ui.add_enabled(!text.is_empty(), egui::Button::new("Copy with prompt").small())
                        .on_hover_text("Copy the full prompt followed by this model's continuation")
                        .clicked()
                    {
                        ui.ctx().copy_text(format!("{}{text}", self.prompt));
                    }
                });
                let mut job = egui::text::LayoutJob::default();
                let font = FontId::monospace(13.0);
                job.append(&tail, 0.0, egui::TextFormat { font_id: font.clone(), color: vis.weak_text_color(), ..Default::default() });
                job.append(&text, 0.0, egui::TextFormat { font_id: font, color, ..Default::default() });
                // Follows new tokens while scrolled to the bottom; scrolling up stays put until you return.
                egui::ScrollArea::vertical()
                    .id_salt(("continuation", title))
                    .max_height(320.0)
                    .auto_shrink([false, true])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        job.wrap.max_width = ui.available_width();
                        ui.add(egui::Label::new(job).selectable(true));
                    });
            });
        };
        let modified = !g.done[1] || !g.out[1].is_empty();
        if modified {
            ui.columns(2, |cols| {
                show(&mut cols[0], "Original model", &g.out[0], vis.strong_text_color());
                show(&mut cols[1], "Modified model", &g.out[1], OUT_COLOR);
            });
        } else {
            show(ui, "Original model", &g.out[0], vis.strong_text_color());
        }
    }

    fn start_training(&mut self, ctx: &egui::Context) {
        let t = &self.train;
        let after = train::spread(self.cfg().num_hidden_layers, t.add);
        let out = PathBuf::from(&t.out);
        let settings = train::Settings {
            common: Common { model: self.profs[0].model.clone(), seq_len: 256, max_windows: None, gpu: self.model.device.is_cuda() },
            data: t.data.clone().into(),
            eval: (!t.eval.is_empty()).then(|| t.eval.clone().into()),
            after: after.clone(),
            steps: t.steps,
            batch: t.batch,
            lr: t.lr,
            eval_every: t.eval_every,
            out: out.clone(),
        };
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_t, ctx) = (stop.clone(), ctx.clone());
        std::thread::spawn(move || {
            let send = |m| {
                let _ = tx.send(m);
                ctx.request_repaint();
            };
            let r = train::run(&settings, &stop_t, |e| send(TrainMsg::Event(e)));
            send(TrainMsg::Done(r.map_err(|e| format!("{e:#}"))));
        });
        let steps = t.steps;
        self.train.job = Some(TrainJob { rx, stop });
        self.train.run = Some(TrainRun { status: "Starting".into(), steps, after, out, ..Default::default() });
    }

    /// Applies progress from the training thread; when it finishes, loads the new layers for Predict.
    fn poll_training(&mut self) {
        let Some(job) = &self.train.job else { return };
        let msgs: Vec<TrainMsg> = job.rx.try_iter().collect();
        let Some(run) = &mut self.train.run else { return };
        let mut done = None;
        for m in msgs {
            match m {
                TrainMsg::Event(train::Event::Status(s)) => run.status = s,
                TrainMsg::Event(train::Event::Started { trainable, windows, base }) => {
                    (run.trainable, run.windows, run.base) = (trainable, windows, base);
                    run.status = "Training".into();
                }
                TrainMsg::Event(train::Event::Step { step, loss }) => {
                    run.loss.push((step, loss));
                    run.status = format!("Step {step} of {}", run.steps);
                }
                TrainMsg::Event(train::Event::Eval { step, ppl, saved }) => run.evals.push((step, ppl, saved)),
                TrainMsg::Done(r) => done = Some(r),
            }
        }
        let Some(r) = done else { return };
        self.train.job = None;
        run.result = Some(r.and_then(|o| {
            self.model.added.clear();
            self.model.load_added(&run.out).map_err(|e| format!("training finished, but loading {} failed: {e}", run.out.display()))?;
            let stopped = if o.steps_run < run.steps { format!("Stopped after step {}. ", o.steps_run) } else { String::new() };
            let what = match (o.base, o.best) {
                (Some(base), Some((ppl, step))) if step > 0 => format!(
                    "Held-out perplexity {base:.2} → {ppl:.2} ({:+.1}%), best at step {step}.",
                    100.0 * (ppl / base - 1.0)
                ),
                (Some(base), _) => format!(
                    "Training never beat the original model (perplexity {base:.2}), so the last step was saved. \
                     Try a lower learning rate or more training text."
                ),
                (None, _) => "No held-out text, so the last step was saved.".into(),
            };
            Ok(format!("{stopped}{what} Saved to {} and loaded: compare in the Predict tab.", run.out.display()))
        }));
        run.status = "Finished".into();
        self.added_off = vec![false; self.model.added.len()];
        self.pred_key = None;
    }

    fn train_tab(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("Train new layers");
        ui.label(
            RichText::new(
                "Adds copies of existing layers whose output starts at zero, then trains only those on your text; \
                 the original weights stay frozen. Every few steps it checks the held-out text and keeps the best \
                 checkpoint, so the layers stop before they just memorise the training text.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(
                Color32::from_rgb(0xe3, 0x49, 0x48),
                "Running on the CPU, so training will be very slow. Restart the GUI with --gpu to train on your NVIDIA card.",
            );
        }
        ui.add_space(6.0);
        let running = self.train.job.is_some();
        let nl = self.cfg().num_hidden_layers;
        let t = &mut self.train;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("train-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Training text");
                file_pick(ui, "train-data", &mut t.data, &t.files, false);
                ui.end_row();
                ui.label("Held-out text").on_hover_text("Different text from the training text, used only to check progress.");
                file_pick(ui, "train-eval", &mut t.eval, &t.files, true);
                ui.end_row();
                if !t.eval.is_empty() && t.eval == t.data {
                    ui.label("");
                    ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), "Use different text here, or the check can't catch memorising.");
                    ui.end_row();
                }
                ui.label("New layers");
                ui.horizontal(|ui| {
                    ui.add(egui::Slider::new(&mut t.add, 1..=6));
                    let after: Vec<String> = train::spread(nl, t.add).iter().map(|l| format!("L{l}")).collect();
                    ui.label(RichText::new(format!("inserted after {}", after.join(", "))).weak());
                });
                ui.end_row();
                ui.label("Steps");
                ui.add(egui::Slider::new(&mut t.steps, 10..=1000).logarithmic(true))
                    .on_hover_text("Extra steps only cost time: the best checkpoint is kept.");
                ui.end_row();
                ui.label("Learning rate");
                ui.add(egui::Slider::new(&mut t.lr, 1e-5..=1e-3).logarithmic(true).custom_formatter(|v, _| format!("{v:.0e}")))
                    .on_hover_text("How big each adjustment is. Lower it if the held-out line never drops below the original.");
                ui.end_row();
                ui.label("Batch");
                ui.add(egui::Slider::new(&mut t.batch, 1..=8).suffix(" windows"))
                    .on_hover_text("Windows of 256 tokens per step. 4 needs about 13 GB of GPU memory; 8 doesn't fit in 24 GB.");
                ui.end_row();
                ui.label("Check every");
                ui.add(egui::Slider::new(&mut t.eval_every, 5..=100).suffix(" steps"));
                ui.end_row();
                ui.label("Save to");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut t.out).desired_width(220.0));
                    if std::path::Path::new(&t.out).exists() {
                        ui.label(RichText::new("exists, will be replaced").small().weak());
                    }
                });
                ui.end_row();
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if running {
                let stopping = self.train.job.as_ref().is_some_and(|j| j.stop.load(Ordering::Relaxed));
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked()
                    && let Some(j) = &self.train.job
                {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else if ui.add_enabled(!self.train.data.is_empty(), egui::Button::new(RichText::new("Start training").strong())).clicked() {
                self.start_training(ui.ctx());
            }
            if let Some(run) = &self.train.run {
                ui.label(&run.status);
                if run.trainable > 0 {
                    ui.label(
                        RichText::new(format!(
                            "· layers after {} · {:.1}M trainable params · {} training windows",
                            run.after.iter().map(|l| format!("L{l}")).collect::<Vec<_>>().join(", "),
                            run.trainable as f64 / 1e6,
                            run.windows
                        ))
                            .weak(),
                    );
                }
            }
        });
        let Some(run) = &self.train.run else { return };
        if running {
            let done = run.loss.last().map_or(0, |l| l.0);
            ui.add(egui::ProgressBar::new(done as f32 / run.steps.max(1) as f32).desired_height(6.0));
        }
        if let Some(r) = &run.result {
            match r {
                Ok(msg) => ui.label(RichText::new(msg).strong()),
                Err(e) => ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e),
            };
        }
        ui.add_space(8.0);
        train_chart(ui, run);
    }

    fn start_compress(&mut self, ctx: &egui::Context) {
        let c = &self.compress;
        let counts = parse_counts(&c.counts);
        let settings = merge::Settings {
            common: self.job_common(),
            data: c.data.clone().into(),
            eval: c.eval.clone().into(),
            size: c.size,
            counts: counts.clone(),
        };
        self.compress.job = Some(Job::spawn(ctx, move |stop, on| merge::run(&settings, stop, on)));
        self.compress.run = Some(CompressRun { status: "Starting".into(), expected: counts.len(), ..Default::default() });
    }

    fn start_linearize(&mut self, ctx: &egui::Context) {
        let c = &self.compress;
        let (ranks, layers) = (parse_ranks(&c.ranks), parse_counts(&c.layers));
        let settings = linearize::Settings {
            common: self.job_common(),
            data: c.data.clone().into(),
            eval: c.eval.clone().into(),
            ranks: ranks.clone(),
            layers: layers.clone(),
        };
        self.compress.lin_job = Some(Job::spawn(ctx, move |stop, on| linearize::run(&settings, stop, on)));
        let expected = ranks.len() * layers.len();
        self.compress.lin_run = Some(LinRun { status: "Starting".into(), expected, ..Default::default() });
    }

    fn start_attn(&mut self, ctx: &egui::Context) {
        let c = &self.compress;
        let heads = parse_counts(&c.heads);
        let settings = attn::Settings { common: self.job_common(), data: c.data.clone().into(), eval: c.eval.clone().into(), heads: heads.clone() };
        self.compress.attn_job = Some(Job::spawn(ctx, move |stop, on| attn::run(&settings, stop, on)));
        self.compress.attn_run = Some(AttnRun { status: "Starting".into(), expected: heads.len(), ..Default::default() });
    }

    fn start_search(&mut self, ctx: &egui::Context) {
        let c = &self.compress;
        let settings = search::Settings {
            common: self.job_common(),
            data: c.data.clone().into(),
            eval: c.eval.clone().into(),
            groups: parse_counts(&c.s_groups),
            lin_rank: c.s_lin_rank,
            lin_layers: parse_counts(&c.s_lin_layers),
            heads: parse_counts(&c.s_heads),
        };
        self.compress.search_job = Some(Job::spawn(ctx, move |stop, on| search::run(&settings, stop, on)));
        self.compress.search_run = Some(SearchRun { status: "Starting".into(), ..Default::default() });
    }

    /// Heals search candidate `i` in the background; the result is loaded into Predict when it finishes.
    fn start_heal(&mut self, ctx: &egui::Context, i: usize) {
        let masks = match self.search_applied(i) {
            Some(Ok(a)) => {
                let mut m = Masks::none(self.cfg().num_hidden_layers);
                (m.down, m.ffn_linear, m.attn) = (a.down, a.linear, a.attn);
                m
            }
            Some(Err(e)) => {
                self.error = Some(format!("preparing the model to heal: {e}"));
                return;
            }
            None => return,
        };
        let c = &self.compress;
        let settings = heal::Settings {
            common: self.job_common(),
            data: c.data.clone().into(),
            eval: c.eval.clone().into(),
            steps: c.heal_steps,
            batch: c.heal_batch,
            lr: c.heal_lr,
            eval_every: (c.heal_steps / 8).max(5),
        };
        let steps = c.heal_steps;
        self.compress.heal_job = Some(Job::spawn(ctx, move |stop, on| heal::run(&settings, masks, stop, on)));
        self.compress.heal_run = Some((TrainRun { status: "Starting".into(), steps, ..Default::default() }, i));
    }

    /// Model and device settings for background jobs: the GUI's model, on the GPU if the GUI uses it.
    fn job_common(&self) -> Common {
        Common { model: self.profs[0].model.clone(), seq_len: 256, max_windows: None, gpu: self.model.device.is_cuda() }
    }

    /// Applies progress from the compression threads.
    fn poll_compress(&mut self) {
        if let (Some(job), Some(run)) = (&self.compress.job, &mut self.compress.run) {
            let mut done = false;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(merge::Event::Status(s, f)) => (run.status, run.frac) = (s, f),
                    JobMsg::Event(merge::Event::Base(b)) => run.base = Some(b),
                    JobMsg::Event(merge::Event::Row(r)) => run.rows.push(r),
                    JobMsg::Done(Ok(o)) => {
                        run.status = if o.rows.len() < run.expected { "Stopped".into() } else { "Finished".into() };
                        run.frac = 1.0;
                        run.outcome = Some(Arc::new(o));
                        done = true;
                    }
                    JobMsg::Done(Err(e)) => {
                        run.status = "Failed".into();
                        run.error = Some(e);
                        done = true;
                    }
                }
            }
            if done {
                self.compress.job = None;
            }
        }
        if let (Some(job), Some(run)) = (&self.compress.lin_job, &mut self.compress.lin_run) {
            let mut done = false;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(linearize::Event::Status(s, f)) => (run.status, run.frac) = (s, f),
                    JobMsg::Event(linearize::Event::Fitted { base, calib_base, ranks, layer_err, layer_ppl }) => {
                        (run.base, run.calib_base, run.ranks, run.layer_err, run.layer_ppl) =
                            (Some(base), calib_base, ranks, layer_err, layer_ppl);
                    }
                    JobMsg::Event(linearize::Event::Row(r)) => run.rows.push(r),
                    JobMsg::Done(Ok(o)) => {
                        run.status = if o.rows.len() < run.expected { "Stopped".into() } else { "Finished".into() };
                        run.frac = 1.0;
                        run.outcome = Some(Arc::new(o));
                        done = true;
                    }
                    JobMsg::Done(Err(e)) => {
                        run.status = "Failed".into();
                        run.error = Some(e);
                        done = true;
                    }
                }
            }
            if done {
                self.compress.lin_job = None;
            }
        }
        if let (Some(job), Some(run)) = (&self.compress.attn_job, &mut self.compress.attn_run) {
            let mut done = false;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(attn::Event::Status(s, f)) => (run.status, run.frac) = (s, f),
                    JobMsg::Event(attn::Event::Base(b)) => run.base = Some(b),
                    JobMsg::Event(attn::Event::Row(r)) => run.rows.push(r),
                    JobMsg::Done(Ok(o)) => {
                        run.status = if o.rows.len() < run.expected { "Stopped".into() } else { "Finished".into() };
                        run.frac = 1.0;
                        run.outcome = Some(Arc::new(o));
                        done = true;
                    }
                    JobMsg::Done(Err(e)) => {
                        run.status = "Failed".into();
                        run.error = Some(e);
                        done = true;
                    }
                }
            }
            if done {
                self.compress.attn_job = None;
            }
        }
        if let (Some(job), Some(run)) = (&self.compress.search_job, &mut self.compress.search_run) {
            let mut done = false;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(search::Event::Status(s, f)) => (run.status, run.frac) = (s, f),
                    JobMsg::Event(search::Event::Base { val, test }) => run.base = Some((val, test)),
                    JobMsg::Event(search::Event::Candidate(c)) => run.candidates.push(c),
                    JobMsg::Event(search::Event::Frontier(all)) => run.candidates = all,
                    JobMsg::Done(Ok(o)) => {
                        run.status = format!("Finished: {} candidates", o.candidates.len());
                        run.frac = 1.0;
                        run.candidates = o.candidates.clone();
                        run.outcome = Some(Arc::new(o));
                        done = true;
                    }
                    JobMsg::Done(Err(e)) => {
                        run.status = "Failed".into();
                        run.error = Some(e);
                        done = true;
                    }
                }
            }
            if done {
                self.compress.search_job = None;
            }
        }
        let mut healed = None;
        if let (Some(job), Some((run, _))) = (&self.compress.heal_job, &mut self.compress.heal_run) {
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(heal::Event::Status(s)) => run.status = s,
                    JobMsg::Event(heal::Event::Started { trainable, windows, base, before }) => {
                        (run.trainable, run.windows, run.base) = (trainable, windows, Some(base));
                        run.evals.push((0, before, false));
                        run.status = "Healing".into();
                    }
                    JobMsg::Event(heal::Event::Step { step, loss }) => {
                        run.loss.push((step, loss));
                        run.status = format!("Step {step} of {}", run.steps);
                    }
                    JobMsg::Event(heal::Event::Eval { step, ppl, saved }) => run.evals.push((step, ppl, saved)),
                    JobMsg::Done(r) => {
                        run.status = "Finished".into();
                        healed = Some(r);
                    }
                }
            }
        }
        if let Some(r) = healed {
            self.compress.heal_job = None;
            let (i, steps) = self.compress.heal_run.as_ref().map(|(run, i)| (*i, run.steps)).unwrap();
            let result = r.and_then(|o| {
                let stopped = if o.steps_run < steps { format!("Stopped after step {}. ", o.steps_run) } else { String::new() };
                let (base, before, after) = o.test;
                let (cb, ca) = o.test_cmp;
                let mut a = match self.search_applied(i) {
                    Some(a) => a.map_err(|e| format!("{e:#}"))?,
                    None => return Err("the search results are gone".into()),
                };
                a.label = format!("{} + healed", a.label);
                a.healed = Some(Arc::new((o.model, o.masks)));
                self.applied = Some(a);
                self.pred_key = None;
                Ok(format!(
                    "{stopped}Test perplexity: original {base:.2} · compressed {before:.2} ({:+.1}%) · healed {after:.2} ({:+.1}%), best at step {}. \
                     Against the original: KL {:.3} → {:.3} nats/token, same top-1 token {:.1}% → {:.1}%. Loaded into the Predict tab.",
                    100.0 * (before / base - 1.0),
                    100.0 * (after / base - 1.0),
                    o.best.1,
                    cb.kl,
                    ca.kl,
                    100.0 * cb.top1,
                    100.0 * ca.top1
                ))
            });
            self.compress.heal_run.as_mut().unwrap().0.result = Some(result);
        }
    }

    /// Applies progress from the export and benchmark threads.
    fn poll_export_bench(&mut self) {
        let c = &mut self.compress;
        if let Some(job) = &c.export_job {
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(s) => c.export_status = Some(Ok(s)),
                    JobMsg::Done(r) => {
                        if r.is_ok() {
                            // Point the benchmark at what was just written, in case it's used next.
                            c.b_dir = c.export_dir.clone();
                        }
                        c.export_status = Some(r);
                        c.export_job = None;
                        break;
                    }
                }
            }
        }
        if let (Some(job), Some(run)) = (&c.bench_job, &mut c.bench_run) {
            let mut done = false;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(bench::Event::Status(s, f)) => (run.status, run.frac) = (s, f),
                    JobMsg::Done(Ok(r)) => {
                        (run.status, run.frac, run.report) = ("Finished".into(), 1.0, Some(r));
                        done = true;
                    }
                    JobMsg::Done(Err(e)) => {
                        run.status = if job.stopping() { "Stopped".into() } else { "Failed".into() };
                        if !job.stopping() {
                            run.error = Some(e);
                        }
                        done = true;
                    }
                }
            }
            if done {
                c.bench_job = None;
            }
        }
    }

    /// What it takes to build a compressed model in the background, and a name for it. `Some(key)` is that
    /// Compress result as it is; `None` is the model the Predict tab runs: the loaded result (healed or not)
    /// with the layers switched off and the FFN prune slider on top.
    fn compact_source(&self, what: Option<AppliedKey>) -> Option<(String, CompactSource)> {
        let (key, extras) = match what {
            Some(key) => (key, None),
            None => {
                let a = self.applied.as_ref()?;
                if let Some(h) = &a.healed {
                    return Some((a.label.clone(), CompactSource { build: Build::Healed(h.clone()), extras: Some(self.predict_extras()) }));
                }
                (a.key, Some(self.predict_extras()))
            }
        };
        // The masks are rebuilt from an f32 CPU copy of the model: in bf16, low-rank weights can't be told apart
        // from full-rank ones. Each arm hands the thread what it needs to build them.
        let c = &self.compress;
        let n = self.cfg().num_hidden_layers;
        let (label, f): (String, MaskFn) = match key {
            AppliedKey::Merge(method, groups) => {
                let o = c.run.as_ref()?.outcome.clone()?;
                let f: MaskFn = Box::new(move |m| {
                    let mut masks = Masks::none(n);
                    masks.down = o.overrides(m, method, groups)?;
                    Ok(masks)
                });
                (format!("{} ({groups} groups/layer)", method.name()), f)
            }
            AppliedKey::Linear(rank, k) => {
                let o = c.lin_run.as_ref()?.outcome.clone()?;
                let f: MaskFn = Box::new(move |m| {
                    let mut masks = Masks::none(n);
                    masks.ffn_linear = o.overrides(m, rank, &o.pick(rank, k))?;
                    Ok(masks)
                });
                (format!("{k} linear FFNs"), f)
            }
            AppliedKey::Attn(method, heads) => {
                let o = c.attn_run.as_ref()?.outcome.clone()?;
                let f: MaskFn = Box::new(move |m| {
                    let mut masks = Masks::none(n);
                    masks.attn = o.overrides(m, method, heads)?;
                    Ok(masks)
                });
                (format!("attention {} ({heads} heads/layer)", method.name()), f)
            }
            AppliedKey::Search(i) => {
                let o = c.search_run.as_ref()?.outcome.clone()?;
                let cand = o.candidates[i].clone();
                let label = cand.describe();
                (label, Box::new(move |m| o.masks(m, &cand)))
            }
        };
        let common = Common { gpu: false, ..self.job_common() };
        Some((label, CompactSource { build: Build::Masks(f, common), extras }))
    }

    /// The Predict tab's changes on top of a Compress result, as plain data a background thread can use.
    fn predict_extras(&self) -> Extras {
        let ffn = if self.prune > 0.0 {
            self.profs[self.a].rank.iter().map(|rank| Some(rank.iter().map(|&r| if r < self.prune / 100.0 { 0.0 } else { 1.0 }).collect())).collect()
        } else {
            vec![None; self.cfg().num_hidden_layers]
        };
        Extras { skip: self.off.clone(), ffn, added_on: self.added_on() }
    }

    /// Exports a Compress result (see `compact_source`) to the export folder in the background.
    fn start_export(&mut self, ctx: &egui::Context, what: Option<AppliedKey>) {
        let dir = PathBuf::from(self.compress.export_dir.trim());
        if dir.as_os_str().is_empty() {
            self.compress.export_status = Some(Err("choose a folder to export to".into()));
            return;
        }
        let Some((label, src)) = self.compact_source(what) else { return };
        let model_id = self.profs[0].model.clone();
        let before = self.cfg().total_params();
        let job: Job<String, String> = Job::spawn(ctx, move |_stop, on| {
            let compact = src.build(&model_id, &label, on)?;
            on(format!("Saving: {label}"));
            save_compact(&compact, before, &dir)
        });
        self.compress.export_job = Some(job);
        self.compress.export_status = Some(Ok("Starting".into()));
    }

    /// The export folder field and the last export's status.
    fn export_line(&mut self, ui: &mut Ui) {
        let c = &mut self.compress;
        ui.horizontal(|ui| {
            ui.label("Export folder").on_hover_text(
                "Export saves a model with the removed parts physically taken out (config.json, model.safetensors, tokenizer.json). \
                 Run it with the Benchmark section.",
            );
            ui.add_enabled(c.export_job.is_none(), egui::TextEdit::singleline(&mut c.export_dir).desired_width(260.0));
            let dir = std::path::Path::new(c.export_dir.trim());
            if dir.join("model.safetensors").exists() {
                ui.label(RichText::new("has a model already; Export replaces it").small().weak());
            }
        });
        match &c.export_status {
            Some(Ok(s)) => {
                let busy = if c.export_job.is_some() { "⏵ " } else { "" };
                ui.label(RichText::new(format!("{busy}{s}")).small());
            }
            Some(Err(e)) => {
                ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), format!("Export failed: {e}"));
            }
            None => {}
        }
    }

    fn start_bench(&mut self, ctx: &egui::Context) {
        let source = if self.compress.b_loaded {
            match self.compact_source(None) {
                Some(s) => Some(s),
                None => return,
            }
        } else {
            None
        };
        let c = &self.compress;
        let opt = |s: &str| if s.trim().is_empty() { None } else { Some(PathBuf::from(s.trim())) };
        let settings = bench::Settings {
            dir: c.b_dir.trim().into(),
            eval: opt(&c.b_eval),
            tasks: opt(&c.b_tasks),
            max_questions: if c.b_max_questions == 0 { None } else { Some(c.b_max_questions) },
            seq_len: 256,
            max_windows: None,
            batch: 8,
            decode: c.b_decode,
            gpu: self.model.device.is_cuda(),
        };
        let label = match &source {
            Some((label, _)) => format!("{label} (loaded into Predict)"),
            None => settings.dir.display().to_string(),
        };
        let model_id = self.profs[0].model.clone();
        self.compress.bench_job = Some(Job::spawn(ctx, move |stop, on| match source {
            None => bench::run(&settings, stop, on),
            Some((label, src)) => {
                // Built in memory exactly as Export would save it, then moved to the benchmark's device.
                let compact = src.build(&model_id, &label, &mut |s| on(bench::Event::Status(s, 0.0)))?;
                let dev = crate::device(settings.gpu)?;
                let dtype = if dev.is_cuda() { candle_core::DType::BF16 } else { candle_core::DType::F32 };
                let compact = compact.to(dtype, &dev)?;
                bench::run_compact(&compact, &settings, stop, |e| on(e))
            }
        }));
        self.compress.bench_run = Some(BenchRun { label, status: "Starting".into(), ..Default::default() });
    }

    fn bench_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Compares a model saved with Export against the original it came from: size, speed (prefill of 8 × 256 tokens, \
                 and generating one token at a time with a KV cache), perplexity, KL divergence from the original and how often \
                 both pick the same next token, plus accuracy on multiple-choice questions if you give some.",
            )
            .weak(),
        );
        ui.add_space(6.0);
        let running = self.compress.bench_job.is_some();
        let files = &self.train.files;
        let c = &mut self.compress;
        let is_model = crate::export::CompactModel::is_compact_dir(std::path::Path::new(c.b_dir.trim()));
        let loaded = self.applied.as_ref().map(|a| a.label.clone());
        let ready = if c.b_loaded { loaded.is_some() } else { is_model };
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("bench-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Model");
                ui.vertical(|ui| {
                    let text = match &loaded {
                        Some(l) => format!("The model loaded into Predict: {l}"),
                        None => "The model loaded into Predict (nothing is loaded)".into(),
                    };
                    ui.radio_value(&mut c.b_loaded, true, text).on_hover_text(
                        "Builds the smaller model in memory, exactly as Export would save it, including layers switched off \
                         and the FFN prune slider in the Predict tab. Nothing is written to disk.",
                    );
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut c.b_loaded, false, "An exported folder:");
                        ui.add_enabled(!c.b_loaded, egui::TextEdit::singleline(&mut c.b_dir).desired_width(260.0));
                        if !c.b_loaded && !c.b_dir.trim().is_empty() && !is_model {
                            ui.label(RichText::new("no exported model here").small().weak());
                        }
                    });
                });
                ui.end_row();
                ui.label("Held-out text").on_hover_text("For perplexity, KL divergence and top-1 agreement. Optional.");
                file_pick(ui, "bench-eval", &mut c.b_eval, files, true);
                ui.end_row();
                ui.label("Questions").on_hover_text(
                    "A JSONL file with one {\"context\", \"choices\", \"answer\"} object per line; HellaSwag's \
                     hellaswag_val.jsonl works as it is. Optional.",
                );
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.b_tasks).desired_width(260.0).hint_text("path to a .jsonl file"));
                    ui.label("use at most");
                    ui.add(egui::DragValue::new(&mut c.b_max_questions).range(0..=100_000)).on_hover_text("0 uses every question");
                });
                ui.end_row();
                ui.label("Decode length");
                ui.add(egui::Slider::new(&mut c.b_decode, 16..=2048).logarithmic(true).suffix(" tokens"));
                ui.end_row();
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if let Some(j) = &self.compress.bench_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let btn = ui.add_enabled(ready, egui::Button::new(RichText::new("Run benchmark").strong()));
                if btn.clicked() {
                    self.start_bench(ui.ctx());
                }
            }
            if let Some(run) = &self.compress.bench_run {
                ui.label(&run.status);
            }
        });
        if !running && !ready {
            let msg = if self.compress.b_loaded {
                "Nothing is loaded into Predict. Press \"apply\" on a result in Merge, Linearize, Attention or Search first, then come back here.".to_string()
            } else {
                format!(
                    "There's no exported model in \"{}\". Export one with the \"export\" button next to \"Loaded into Predict\", or pick the loaded model above.",
                    self.compress.b_dir.trim()
                )
            };
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), msg);
        }
        let Some(run) = &self.compress.bench_run else { return };
        if running {
            ui.add(egui::ProgressBar::new(run.frac).desired_height(6.0));
            ui.label(RichText::new("Speed numbers are most reliable with the GUI left alone while it runs.").small().weak());
        }
        if let Some(e) = &run.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        let Some(r) = &run.report else { return };
        ui.add_space(10.0);
        ui.label(RichText::new(format!("{} → {} ({})", r.source, run.label, r.device)).strong());
        egui::Grid::new("bench-results").num_columns(4).striped(true).spacing([24.0, 6.0]).show(ui, |ui| {
            for t in ["", "original", "compressed", ""] {
                ui.label(RichText::new(t).small().weak());
            }
            ui.end_row();
            for (what, a, b, note) in r.rows() {
                ui.label(what);
                ui.label(RichText::new(a).monospace());
                ui.label(RichText::new(b).monospace().strong());
                ui.label(RichText::new(note).weak());
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        egui::CollapsingHeader::new(format!("Layers of the compressed model ({})", r.layer_lines.len())).show(ui, |ui| {
            for (i, l) in r.layer_lines.iter().enumerate() {
                ui.label(RichText::new(format!("{i:>3}  {l}")).monospace().small());
            }
        });
    }

    /// Loads a Compress result into the Predict tab, or removes it if it is already loaded.
    fn apply_compression(&mut self, key: AppliedKey) {
        self.pred_key = None;
        if self.applied.as_ref().is_some_and(|a| a.key == key) {
            self.applied = None;
            return;
        }
        let nl = self.cfg().num_hidden_layers;
        let applied = match key {
            AppliedKey::Merge(method, groups) => {
                let Some(o) = self.compress.run.as_ref().and_then(|r| r.outcome.as_ref()) else { return };
                o.overrides(&self.model, method, groups).map(|down| Applied {
                    key,
                    label: format!("{} ({groups} groups/layer)", method.name()),
                    neurons: groups * (o.size - 1),
                    down,
                    linear: vec![None; nl],
                    linear_saved: 0,
                    attn: vec![None; nl],
                    attn_saved: 0,
                    healed: None,
                })
            }
            AppliedKey::Linear(rank, k) => {
                let Some(o) = self.compress.lin_run.as_ref().and_then(|r| r.outcome.as_ref()) else { return };
                let layers = o.pick(rank, k);
                let label = format!(
                    "FFN of {} linear ({})",
                    layers.iter().map(|l| format!("L{l}")).collect::<Vec<_>>().join(", "),
                    rank_name(rank, self.cfg().hidden_size)
                );
                o.overrides(&self.model, rank, &layers).map(|linear| Applied {
                    key,
                    label,
                    neurons: 0,
                    down: vec![None; nl],
                    linear,
                    linear_saved: linearize::saved_per_layer(self.cfg(), rank),
                    attn: vec![None; nl],
                    attn_saved: 0,
                    healed: None,
                })
            }
            AppliedKey::Attn(method, heads) => {
                let Some(o) = self.compress.attn_run.as_ref().and_then(|r| r.outcome.as_ref()) else { return };
                o.overrides(&self.model, method, heads).map(|attn| Applied {
                    key,
                    label: format!("attention {} ({heads} heads/layer)", method.name()),
                    neurons: 0,
                    down: vec![None; nl],
                    linear: vec![None; nl],
                    linear_saved: 0,
                    attn,
                    attn_saved: heads * self.cfg().params_per_head(),
                    healed: None,
                })
            }
            AppliedKey::Search(i) => match self.search_applied(i) {
                Some(a) => a,
                None => return,
            },
        };
        match applied {
            Ok(a) => self.applied = Some(a),
            Err(e) => self.error = Some(format!("applying compression: {e}")),
        }
    }

    /// Search candidate `i` as a loadable result (without healing).
    fn search_applied(&self, i: usize) -> Option<Result<Applied>> {
        let o = self.compress.search_run.as_ref()?.outcome.as_ref()?;
        let c = &o.candidates[i];
        Some(o.masks(&self.model, c).map(|m| Applied {
            key: AppliedKey::Search(i),
            label: c.describe(),
            neurons: c.groups * 3,
            down: m.down,
            linear: m.ffn_linear,
            linear_saved: linearize::saved_per_layer(self.cfg(), o.lin_rank),
            attn: m.attn,
            attn_saved: c.attn.map_or(0, |a| a.1) * self.cfg().params_per_head(),
            healed: None,
        }))
    }

    /// The loaded result, with buttons to remove it or export it, and the export folder.
    fn applied_line(&mut self, ui: &mut Ui) {
        let Some(a) = &self.applied else { return };
        let (mut remove, mut export) = (false, false);
        let exporting = self.compress.export_job.is_some();
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Loaded into Predict: {}", a.label)).color(ADDED_COLOR));
            remove = ui.small_button("remove").clicked();
            export = ui
                .add_enabled(!exporting, egui::Button::new("export").small())
                .on_hover_text("Save this model, physically smaller, to the export folder")
                .clicked();
        });
        self.export_line(ui);
        if remove {
            self.applied = None;
            self.pred_key = None;
        } else if export {
            self.start_export(ui.ctx(), None);
        }
    }

    fn compress_tab(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let busy = |b: bool| if b { " ⏵" } else { "" };
            let c = &self.compress;
            let (m, l, a) = (busy(c.job.is_some()), busy(c.lin_job.is_some()), busy(c.attn_job.is_some()));
            let sr = busy(c.search_job.is_some() || c.heal_job.is_some() || c.export_job.is_some());
            let b = busy(c.bench_job.is_some());
            ui.selectable_value(&mut self.compress.mode, CompressMode::Merge, RichText::new(format!("Merge neurons{m}")).heading());
            ui.add_space(8.0);
            ui.selectable_value(&mut self.compress.mode, CompressMode::Linearize, RichText::new(format!("Linearize layers{l}")).heading());
            ui.add_space(8.0);
            ui.selectable_value(&mut self.compress.mode, CompressMode::Attention, RichText::new(format!("Attention{a}")).heading());
            ui.add_space(8.0);
            ui.selectable_value(&mut self.compress.mode, CompressMode::Search, RichText::new(format!("Search{sr}")).heading());
            ui.add_space(8.0);
            ui.selectable_value(&mut self.compress.mode, CompressMode::Bench, RichText::new(format!("Benchmark{b}")).heading());
        });
        ui.add_space(4.0);
        match self.compress.mode {
            CompressMode::Merge => self.merge_section(ui),
            CompressMode::Linearize => self.linearize_section(ui),
            CompressMode::Attention => self.attn_section(ui),
            CompressMode::Search => self.search_section(ui),
            CompressMode::Bench => self.bench_section(ui),
        }
    }

    fn merge_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Merges groups of FFN neurons that fire together into one neuron each: the kept neuron's output weights \
                 are refitted by least squares so the layer's output on the calibration text changes as little as possible. \
                 Each setting is compared with two controls: pruning the same number of lowest-scoring (Wanda) neurons, \
                 and deleting the same groups without the refit.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(
                Color32::from_rgb(0xe3, 0x49, 0x48),
                "Running on the CPU, so measuring perplexity will be slow. Restart the GUI with --gpu to use your NVIDIA card.",
            );
        }
        ui.add_space(6.0);
        let running = self.compress.job.is_some();
        let n = self.cfg().intermediate_size;
        let files = &self.train.files;
        let c = &mut self.compress;
        let counts = parse_counts(&c.counts);
        let too_many = counts.last().is_some_and(|&g| g * c.size > n);
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("compress-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Calibration text").on_hover_text("The merges are fitted to the activations this text produces.");
                file_pick(ui, "compress-data", &mut c.data, files, false);
                ui.end_row();
                ui.label("Held-out text").on_hover_text("Different text, used only to measure perplexity.");
                file_pick(ui, "compress-eval", &mut c.eval, files, false);
                ui.end_row();
                if !c.eval.is_empty() && c.eval == c.data {
                    ui.label("");
                    ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), "Use different text here, or the results will look better than they are.");
                    ui.end_row();
                }
                ui.label("Group size");
                ui.horizontal(|ui| {
                    ui.add(egui::Slider::new(&mut c.size, 2..=8));
                    ui.label(RichText::new(format!("{} neurons merged into 1", c.size)).weak());
                });
                ui.end_row();
                ui.label("Groups per layer").on_hover_text("Comma-separated; each count is one row of results.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.counts).desired_width(220.0));
                    let pct: Vec<String> =
                        counts.iter().map(|&g| format!("{:.0}%", 100.0 * (g * (c.size - 1)) as f64 / n as f64)).collect();
                    if !pct.is_empty() {
                        ui.label(RichText::new(format!("removes {} of each layer's neurons", pct.join(", "))).weak());
                    }
                });
                ui.end_row();
                if too_many {
                    ui.label("");
                    ui.colored_label(
                        Color32::from_rgb(0xe3, 0x49, 0x48),
                        format!("Layers have {n} neurons, so at most {} groups of {}.", n / c.size, c.size),
                    );
                    ui.end_row();
                }
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if running {
                let stopping = self.compress.job.as_ref().is_some_and(|j| j.stop.load(Ordering::Relaxed));
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked()
                    && let Some(j) = &self.compress.job
                {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let c = &self.compress;
                let ready = !c.data.is_empty() && !c.eval.is_empty() && !counts.is_empty() && !too_many;
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Run compression").strong())).clicked() {
                    self.start_compress(ui.ctx());
                }
            }
            if let Some(run) = &self.compress.run {
                ui.label(&run.status);
                if let Some(b) = run.base {
                    ui.label(RichText::new(format!("· original perplexity {b:.2}")).weak());
                }
            }
        });
        self.applied_line(ui);
        let Some(run) = &self.compress.run else { return };
        if running {
            ui.add(egui::ProgressBar::new(run.frac).desired_height(6.0));
        }
        if let Some(e) = &run.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        let Some(base) = run.base else { return };
        if run.rows.is_empty() {
            return;
        }

        ui.add_space(10.0);
        ui.label(RichText::new("Held-out perplexity (lower is better), KL divergence from the original and top-1 agreement").strong());
        let cfg = self.cfg().clone();
        let can_apply = run.outcome.is_some();
        let mut apply = None;
        egui::Grid::new("compress-results").num_columns(3 + merge::METHODS.len()).striped(true).spacing([18.0, 6.0]).show(ui, |ui| {
            for h in ["groups/layer", "neurons gone", "params gone"] {
                ui.label(RichText::new(h).small().weak());
            }
            for m in merge::METHODS {
                ui.label(RichText::new(m.name()).small().strong().color(method_color(m, ui.visuals().dark_mode)));
            }
            ui.end_row();
            for r in &run.rows {
                let params = (r.removed * cfg.params_per_neuron() * cfg.num_hidden_layers) as f64;
                ui.monospace(r.groups.to_string());
                ui.monospace(format!("{} ({:.0}%)", r.removed, 100.0 * r.removed as f64 / cfg.intermediate_size as f64));
                ui.monospace(format!("{:.1}%", 100.0 * params / cfg.total_params() as f64));
                let best = (0..r.ppl.len()).min_by(|&a, &b| r.ppl[a].total_cmp(&r.ppl[b])).unwrap();
                for (mi, &m) in merge::METHODS.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let text = RichText::new(format!("{:.2} ({:+.0}%)", r.ppl[mi], 100.0 * (r.ppl[mi] / base - 1.0))).monospace();
                        ui.label(if mi == best { text.strong() } else { text }).on_hover_text(format!(
                            "FFN output error on the calibration text: {:.1}% of the output (mean over layers)",
                            r.err[mi]
                        ));
                        metric_label(ui, r.kl[mi], r.top1[mi]);
                        let on = self.applied.as_ref().is_some_and(|a| a.key == AppliedKey::Merge(m, r.groups));
                        let btn = ui
                            .add_enabled(can_apply, egui::Button::new(RichText::new(if on { "loaded" } else { "apply" }).small()).selected(on))
                            .on_hover_text("Load these weights into the Predict tab to compare against the original model");
                        if btn.clicked() {
                            apply = Some(AppliedKey::Merge(m, r.groups));
                        }
                    });
                }
                ui.end_row();
            }
        });
        ui.add_space(10.0);
        let dark = ui.visuals().dark_mode;
        let series: Vec<(&str, Color32)> = merge::METHODS.iter().map(|&m| (m.name(), method_color(m, dark))).collect();
        let points: Vec<SweepPoint> = run
            .rows
            .iter()
            .map(|r| SweepPoint {
                x: 100.0 * r.removed as f32 / cfg.intermediate_size as f32,
                title: format!("{} groups/layer", r.groups),
                ppl: r.ppl.to_vec(),
            })
            .collect();
        sweep_chart(ui, base, "of FFN neurons removed", &series, &points);
        if let Some(key) = apply {
            self.apply_compression(key);
        }
    }

    fn linearize_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Replaces whole FFN blocks with a linear map fitted to what each one does on the calibration text. \
                 A rank-r map keeps far fewer parameters than the FFN it replaces. Every layer is first tried on its \
                 own, then the least damaging ones are replaced together. Position 0 gets a fixed output instead: \
                 many layers write a huge \"attention sink\" vector there that no linear map can reproduce.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(
                Color32::from_rgb(0xe3, 0x49, 0x48),
                "Running on the CPU, so trying every layer will be slow. Restart the GUI with --gpu to use your NVIDIA card.",
            );
        }
        ui.add_space(6.0);
        let running = self.compress.lin_job.is_some();
        let cfg = self.cfg().clone();
        let (h, nl) = (cfg.hidden_size, cfg.num_hidden_layers);
        let files = &self.train.files;
        let c = &mut self.compress;
        let (ranks, layers) = (parse_ranks(&c.ranks), parse_counts(&c.layers));
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("linearize-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Calibration text").on_hover_text("The linear maps are fitted to what the FFNs do on this text.");
                file_pick(ui, "linearize-data", &mut c.data, files, false);
                ui.end_row();
                ui.label("Held-out text").on_hover_text("Different text, used only to measure perplexity.");
                file_pick(ui, "linearize-eval", &mut c.eval, files, false);
                ui.end_row();
                ui.label("Ranks").on_hover_text("Comma-separated; \"full\" is a full matrix. Lower ranks keep fewer parameters.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.ranks).desired_width(220.0));
                    let ffn = 3 * h * cfg.intermediate_size;
                    let kept: Vec<String> = ranks
                        .iter()
                        .map(|&r| format!("{} keeps {:.1}%", rank_name(r, h), 100.0 * linearize::linear_params(&cfg, r) as f64 / ffn as f64))
                        .collect();
                    if !kept.is_empty() {
                        ui.label(RichText::new(format!("of an FFN's {:.2}M params: {}", ffn as f64 / 1e6, kept.join(", "))).weak());
                    }
                });
                ui.end_row();
                ui.label("FFNs to replace").on_hover_text("Comma-separated counts; each is one row of results.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.layers).desired_width(220.0));
                    ui.label(RichText::new(format!("of {nl} layers, least damaging first")).weak());
                });
                ui.end_row();
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if let Some(j) = &self.compress.lin_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let c = &self.compress;
                let ready = !c.data.is_empty() && !c.eval.is_empty() && !ranks.is_empty() && !layers.is_empty();
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Run linearize").strong())).clicked() {
                    self.start_linearize(ui.ctx());
                }
            }
            if let Some(run) = &self.compress.lin_run {
                ui.label(&run.status);
                if let Some(b) = run.base {
                    ui.label(RichText::new(format!("· original perplexity {b:.2}")).weak());
                }
            }
        });
        self.applied_line(ui);
        let Some(run) = &self.compress.lin_run else { return };
        if running {
            ui.add(egui::ProgressBar::new(run.frac).desired_height(6.0));
        }
        if let Some(e) = &run.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        if run.layer_ppl.is_empty() {
            return;
        }
        ui.add_space(10.0);
        ui.label(RichText::new("Damage from replacing one layer's FFN on its own").strong());
        ui.label(RichText::new(format!("Calibration perplexity increase (original {:.2}). Lower layers here are the most linear in practice.", run.calib_base)).small().weak());
        layer_chart(ui, run, h);

        let Some(base) = run.base else { return };
        if run.rows.is_empty() {
            return;
        }
        ui.add_space(10.0);
        ui.label(RichText::new("Replacing several FFNs together: held-out perplexity").strong());
        let can_apply = run.outcome.is_some();
        let mut apply = None;
        egui::Grid::new("linearize-results").num_columns(8).striped(true).spacing([18.0, 6.0]).show(ui, |ui| {
            for t in ["rank", "FFNs replaced", "params gone", "perplexity", "KL", "top-1", "layers", ""] {
                ui.label(RichText::new(t).small().weak());
            }
            ui.end_row();
            for r in &run.rows {
                ui.monospace(rank_name(r.rank, h));
                ui.monospace(r.replaced.len().to_string());
                ui.monospace(format!("{:.1}%", 100.0 * r.params_removed as f64 / cfg.total_params() as f64));
                ui.monospace(format!("{:.2} ({:+.0}%)", r.ppl, 100.0 * (r.ppl / base - 1.0)));
                ui.monospace(format!("{:.3}", r.kl));
                ui.monospace(format!("{:.1}%", 100.0 * r.top1));
                ui.label(RichText::new(r.replaced.iter().map(|l| format!("L{l}")).collect::<Vec<_>>().join(" ")).small());
                let key = AppliedKey::Linear(r.rank, r.replaced.len());
                let on = self.applied.as_ref().is_some_and(|a| a.key == key);
                let btn = ui
                    .add_enabled(can_apply, egui::Button::new(RichText::new(if on { "loaded" } else { "apply" }).small()).selected(on))
                    .on_hover_text("Load these weights into the Predict tab to compare against the original model");
                if btn.clicked() {
                    apply = Some(key);
                }
                ui.end_row();
            }
        });
        if let Some(key) = apply {
            self.apply_compression(key);
        }
    }

    fn attn_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Three ways to shrink the attention blocks, at the same parameter cost. Head prune removes the heads \
                 whose output carries the least energy. Prune + refit removes the heads the others can best stand in \
                 for and re-solves o_proj by least squares so they do. Low rank cuts q, k, v and o to lower rank, \
                 fitted to their real inputs; lower-rank k and v would also shrink the KV cache.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(
                Color32::from_rgb(0xe3, 0x49, 0x48),
                "Running on the CPU, so measuring perplexity will be slow. Restart the GUI with --gpu to use your NVIDIA card.",
            );
        }
        ui.add_space(6.0);
        let running = self.compress.attn_job.is_some();
        let cfg = self.cfg().clone();
        let nh = cfg.num_attention_heads;
        let per_layer = attn::attn_params(&cfg);
        let files = &self.train.files;
        let c = &mut self.compress;
        let heads = parse_counts(&c.heads);
        let too_many = heads.last().is_some_and(|&k| k >= nh);
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("attn-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Calibration text").on_hover_text("Heads are chosen and weights fitted on this text.");
                file_pick(ui, "attn-data", &mut c.data, files, false);
                ui.end_row();
                ui.label("Held-out text").on_hover_text("Different text, used only to measure perplexity.");
                file_pick(ui, "attn-eval", &mut c.eval, files, false);
                ui.end_row();
                ui.label("Heads per layer").on_hover_text("Comma-separated; low rank removes the same number of parameters.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.heads).desired_width(220.0));
                    let pct: Vec<String> =
                        heads.iter().map(|&k| format!("{:.0}%", 100.0 * (k * cfg.params_per_head()) as f64 / per_layer as f64)).collect();
                    if !pct.is_empty() {
                        ui.label(RichText::new(format!("of {nh}: removes {} of attention params", pct.join(", "))).weak());
                    }
                });
                ui.end_row();
                if too_many {
                    ui.label("");
                    ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), format!("Layers have {nh} heads, so remove at most {}.", nh - 1));
                    ui.end_row();
                }
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if let Some(j) = &self.compress.attn_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let c = &self.compress;
                let ready = !c.data.is_empty() && !c.eval.is_empty() && !heads.is_empty() && !too_many;
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Run attention compression").strong())).clicked() {
                    self.start_attn(ui.ctx());
                }
            }
            if let Some(run) = &self.compress.attn_run {
                ui.label(&run.status);
                if let Some(b) = run.base {
                    ui.label(RichText::new(format!("· original perplexity {b:.2}")).weak());
                }
            }
        });
        self.applied_line(ui);
        let Some(run) = &self.compress.attn_run else { return };
        if running {
            ui.add(egui::ProgressBar::new(run.frac).desired_height(6.0));
        }
        if let Some(e) = &run.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        let Some(base) = run.base else { return };
        if run.rows.is_empty() {
            return;
        }

        ui.add_space(10.0);
        ui.label(RichText::new("Held-out perplexity (lower is better), KL divergence from the original and top-1 agreement").strong());
        let dark = ui.visuals().dark_mode;
        let can_apply = run.outcome.is_some();
        let mut apply = None;
        egui::Grid::new("attn-results").num_columns(3 + attn::METHODS.len()).striped(true).spacing([18.0, 6.0]).show(ui, |ui| {
            for h in ["heads/layer", "attention params", "model params"] {
                ui.label(RichText::new(h).small().weak());
            }
            for m in attn::METHODS {
                ui.label(RichText::new(m.name()).small().strong().color(attn_color(m, dark)));
            }
            ui.end_row();
            for r in &run.rows {
                ui.monospace(r.heads.to_string());
                ui.monospace(format!("-{:.0}%", 100.0 * r.params_removed as f64 / (per_layer * cfg.num_hidden_layers) as f64));
                ui.monospace(format!("-{:.1}%", 100.0 * r.params_removed as f64 / cfg.total_params() as f64));
                let best = (0..r.ppl.len()).min_by(|&a, &b| r.ppl[a].total_cmp(&r.ppl[b])).unwrap();
                for (mi, &m) in attn::METHODS.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let text = RichText::new(format!("{:.2} ({:+.0}%)", r.ppl[mi], 100.0 * (r.ppl[mi] / base - 1.0))).monospace();
                        let label = ui.label(if mi == best { text.strong() } else { text });
                        if let Some(e) = r.err.get(mi) {
                            label.on_hover_text(format!("Attention output error on the calibration text: {e:.1}% of the output (mean over layers)"));
                        }
                        metric_label(ui, r.kl[mi], r.top1[mi]);
                        let key = AppliedKey::Attn(m, r.heads);
                        let on = self.applied.as_ref().is_some_and(|a| a.key == key);
                        let btn = ui
                            .add_enabled(can_apply, egui::Button::new(RichText::new(if on { "loaded" } else { "apply" }).small()).selected(on))
                            .on_hover_text("Load these weights into the Predict tab to compare against the original model");
                        if btn.clicked() {
                            apply = Some(key);
                        }
                    });
                }
                ui.end_row();
            }
        });
        ui.add_space(10.0);
        let series: Vec<(&str, Color32)> = attn::METHODS.iter().map(|&m| (m.name(), attn_color(m, dark))).collect();
        let points: Vec<SweepPoint> = run
            .rows
            .iter()
            .map(|r| SweepPoint {
                x: 100.0 * r.params_removed as f32 / (per_layer * cfg.num_hidden_layers) as f32,
                title: format!("{} heads/layer", r.heads),
                ppl: r.ppl.to_vec(),
            })
            .collect();
        sweep_chart(ui, base, "of attention params removed", &series, &points);
        if let Some(key) = apply {
            self.apply_compression(key);
        }
    }

    fn search_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Tries every combination of the options below together (FFN neuron merging, linear FFN stand-ins and \
                 attention compression) and keeps the Pareto-optimal ones: models nothing else beats on both size and \
                 perplexity. Candidates are compared on the first half of the held-out text; the optimal ones are then \
                 measured on the second half, which the choice never saw.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(
                Color32::from_rgb(0xe3, 0x49, 0x48),
                "Running on the CPU, so a search will take a long time. Restart the GUI with --gpu to use your NVIDIA card.",
            );
        }
        ui.add_space(6.0);
        let running = self.compress.search_job.is_some();
        let cfg = self.cfg().clone();
        let files = &self.train.files;
        let c = &mut self.compress;
        let count = |s: &str| {
            let mut v = parse_counts(s);
            v.insert(0, 0);
            v.dedup();
            v.len()
        };
        let heads_opts = 1 + 2 * (count(&c.s_heads) - 1);
        let total = count(&c.s_groups) * count(&c.s_lin_layers) * heads_opts - 1;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("search-settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Calibration text");
                file_pick(ui, "search-data", &mut c.data, files, false);
                ui.end_row();
                ui.label("Held-out text").on_hover_text("Split in two: the first half chooses, the second half reports.");
                file_pick(ui, "search-eval", &mut c.eval, files, false);
                ui.end_row();
                ui.label("Merge groups/layer").on_hover_text("Groups of 4 FFN neurons merged into 1; 0 is none.");
                ui.add(egui::TextEdit::singleline(&mut c.s_groups).desired_width(220.0));
                ui.end_row();
                ui.label("Linear FFNs").on_hover_text("How many FFNs to replace with linear maps; 0 is none.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut c.s_lin_layers).desired_width(220.0));
                    ui.label("at rank");
                    ui.add(egui::DragValue::new(&mut c.s_lin_rank).range(1..=cfg.hidden_size));
                });
                ui.end_row();
                ui.label("Attention heads/layer").on_hover_text("Each count is tried with prune + refit and with low rank; 0 is none.");
                ui.add(egui::TextEdit::singleline(&mut c.s_heads).desired_width(220.0));
                ui.end_row();
                ui.label("");
                // Measured on an RTX 4090: about a minute of fitting, then under a second per combination.
                ui.label(RichText::new(format!("{total} combinations, roughly {} min on a GPU", 1 + total / 60)).weak());
                ui.end_row();
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if let Some(j) = &self.compress.search_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let c = &self.compress;
                let ready = !c.data.is_empty() && !c.eval.is_empty() && total > 0;
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Run search").strong())).clicked() {
                    self.start_search(ui.ctx());
                }
            }
            if let Some(run) = &self.compress.search_run {
                ui.label(&run.status);
            }
        });
        self.applied_line(ui);
        let Some(run) = &self.compress.search_run else { return };
        if running {
            ui.add(egui::ProgressBar::new(run.frac).desired_height(6.0));
        }
        if let Some(e) = &run.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        let Some((base_val, base_test)) = run.base else { return };
        if run.candidates.is_empty() {
            return;
        }

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Pick the smallest model within").strong());
            ui.add(egui::Slider::new(&mut self.compress.s_max_increase, 1.0..=100.0).logarithmic(true).suffix("% perplexity"));
        });
        let run = self.compress.search_run.as_ref().unwrap();
        let limit = base_val * (1.0 + self.compress.s_max_increase / 100.0);
        let pick = run
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.pareto && c.val_ppl <= limit)
            .max_by_key(|(_, c)| c.params_removed)
            .map(|(i, _)| i);
        let pct = |p: usize| 100.0 * p as f64 / cfg.total_params() as f64;
        match pick.map(|i| &run.candidates[i]) {
            Some(c) => {
                ui.label(RichText::new(format!("→ {}: {:.1}% fewer parameters", c.describe(), pct(c.params_removed))).color(ADDED_COLOR).strong());
            }
            None if run.outcome.is_some() => {
                ui.label(RichText::new("No candidate stays within that limit.").weak());
            }
            None => {}
        }
        ui.add_space(6.0);
        search_chart(ui, run, base_val, &cfg, pick);

        if run.outcome.is_none() {
            return;
        }
        ui.add_space(10.0);
        ui.label(RichText::new("Pareto-optimal models").strong());
        ui.label(RichText::new(format!("Original perplexity {base_val:.2} on validation, {base_test:.2} on test.")).small().weak());
        let mut front: Vec<usize> = (0..run.candidates.len()).filter(|&i| run.candidates[i].pareto).collect();
        front.sort_by_key(|&i| run.candidates[i].params_removed);
        let mut apply = None;
        let mut export = None;
        let exporting = self.compress.export_job.is_some();
        egui::Grid::new("search-results").num_columns(8).striped(true).spacing([18.0, 6.0]).show(ui, |ui| {
            ui.label(RichText::new("params gone").small().weak());
            ui.label(RichText::new("validation").small().weak());
            ui.label(RichText::new("test").small().weak());
            ui.label(RichText::new("KL").small().weak()).on_hover_text("KL divergence from the original's next-token predictions on the test half, in nats per token");
            ui.label(RichText::new("top-1").small().weak()).on_hover_text("How often this model's most likely next token is the original's, on the test half");
            ui.label("");
            ui.label("");
            ui.label(RichText::new("configuration").small().weak());
            ui.end_row();
            for &i in &front {
                let c = &run.candidates[i];
                let text = |s: String| if Some(i) == pick { RichText::new(s).monospace().strong() } else { RichText::new(s).monospace() };
                ui.label(text(format!("{:.1}%", pct(c.params_removed))));
                ui.label(text(format!("{:.2} ({:+.1}%)", c.val_ppl, 100.0 * (c.val_ppl / base_val - 1.0))));
                ui.label(text(c.test_ppl.map_or("-".into(), |t| format!("{t:.2} ({:+.1}%)", 100.0 * (t / base_test - 1.0)))));
                ui.label(text(c.test_kl.map_or("-".into(), |k| format!("{k:.3}"))));
                ui.label(text(c.test_top1.map_or("-".into(), |t| format!("{:.1}%", 100.0 * t))));
                let key = AppliedKey::Search(i);
                let on = self.applied.as_ref().is_some_and(|a| a.key == key);
                let btn = ui
                    .add(egui::Button::new(RichText::new(if on { "loaded" } else { "apply" }).small()).selected(on))
                    .on_hover_text("Load this model into the Predict tab to compare against the original");
                if btn.clicked() {
                    apply = Some(key);
                }
                let btn = ui
                    .add_enabled(!exporting, egui::Button::new(RichText::new("export").small()))
                    .on_hover_text("Save this model, physically smaller, to the export folder below");
                if btn.clicked() {
                    export = Some(i);
                }
                ui.label(c.describe());
                ui.end_row();
            }
        });
        if let Some(key) = apply {
            self.apply_compression(key);
        }
        if self.applied.is_none() {
            ui.add_space(4.0);
            self.export_line(ui);
        }
        if let Some(i) = export {
            self.start_export(ui.ctx(), Some(AppliedKey::Search(i)));
        }
        self.heal_panel(ui, pick);
    }

    /// Fine-tunes the picked model to recover quality, with a live chart.
    fn heal_panel(&mut self, ui: &mut Ui, pick: Option<usize>) {
        ui.add_space(12.0);
        ui.separator();
        ui.label(RichText::new("Heal the picked model").strong());
        ui.label(
            RichText::new(
                "A short fine-tune: the remaining full-size weights learn to match the original model's predictions on the \
                 calibration text. Removed neurons and heads stay removed and linear or low-rank parts stay frozen, so the size \
                 doesn't change. The best checkpoint on the validation half is kept.",
            )
            .small()
            .weak(),
        );
        let running = self.compress.heal_job.is_some();
        let c = &mut self.compress;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("heal-settings").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Steps");
                ui.add(egui::Slider::new(&mut c.heal_steps, 25..=2000).logarithmic(true))
                    .on_hover_text("Extra steps only cost time: the best checkpoint is kept.");
                ui.end_row();
                ui.label("Learning rate");
                ui.add(egui::Slider::new(&mut c.heal_lr, 1e-6..=2e-4).logarithmic(true).custom_formatter(|v, _| format!("{v:.0e}")));
                ui.end_row();
                ui.label("Batch");
                ui.add(egui::Slider::new(&mut c.heal_batch, 1..=8).suffix(" windows"))
                    .on_hover_text("Windows of 256 tokens per step. Healing holds two f32 copies of the model plus optimizer state.");
                ui.end_row();
            });
        });
        let search_done = self.compress.search_run.as_ref().is_some_and(|r| r.outcome.is_some());
        ui.horizontal(|ui| {
            if let Some(j) = &self.compress.heal_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else if let Some(i) = pick.filter(|_| search_done) {
                let name = self.compress.search_run.as_ref().unwrap().candidates[i].describe();
                if ui.button(RichText::new("Heal").strong()).on_hover_text(name.clone()).clicked() {
                    self.start_heal(ui.ctx(), i);
                }
                ui.label(RichText::new(name).weak());
            } else {
                ui.label(RichText::new("Run a search and pick a model with the slider above first.").weak());
            }
        });
        let Some((run, _)) = &self.compress.heal_run else { return };
        ui.label(&run.status);
        if running {
            let done = run.loss.last().map_or(0, |l| l.0);
            ui.add(egui::ProgressBar::new(done as f32 / run.steps.max(1) as f32).desired_height(6.0));
        }
        if let Some(r) = &run.result {
            match r {
                Ok(msg) => ui.label(RichText::new(msg).strong()),
                Err(e) => ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e),
            };
        }
        let healed = self.applied.as_ref().is_some_and(|a| a.healed.is_some());
        if healed && !running {
            let enabled = self.compress.export_job.is_none();
            let btn = ui
                .add_enabled(enabled, egui::Button::new("Export healed model"))
                .on_hover_text(format!("Save the healed model, physically smaller, to {}", self.compress.export_dir));
            if btn.clicked() {
                self.start_export(ui.ctx(), None);
            }
        }
        let Some((run, _)) = &self.compress.heal_run else { return };
        ui.add_space(6.0);
        train_chart(ui, run);
    }

    fn mat_tex(&mut self, ctx: &egui::Context) -> Result<()> {
        let key = MatKey { layer: self.w_layer, mat: self.w_mat, order: self.order, ffn: self.ffn_key.unwrap() };
        if self.w_tex.as_ref().is_some_and(|t| t.key == key) {
            return Ok(());
        }
        let t = self.w_mat.get(&self.net.layers[self.w_layer].w);
        let raw = t.to_dtype(candle_core::DType::F32)?.to_vec2::<f32>()?;
        let (rows, cols) = (raw.len(), raw[0].len());
        // Neuron axes follow the network view's column order, so strong neurons line up on one side.
        let perm = &self.cols[self.w_layer];
        let values: Vec<Vec<f32>> = match self.w_mat {
            Mat::Gate | Mat::Up => perm.iter().map(|&j| raw[j].clone()).collect(),
            Mat::Down => raw.iter().map(|r| perm.iter().map(|&j| r[j]).collect()).collect(),
            _ => raw,
        };
        let n = (rows * cols) as f32;
        let rms = (values.iter().flatten().map(|x| x * x).sum::<f32>() / n).sqrt();
        let (min, max) = values.iter().flatten().fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let stops = div(key.ffn.dark);
        let px: Vec<Color32> = values.iter().flatten().map(|&x| ramp(stops, 0.5 + 0.5 * (x / (3.0 * rms)).clamp(-1.0, 1.0))).collect();
        let opts = TextureOptions { minification: egui::TextureFilter::Linear, ..TextureOptions::NEAREST }
            .with_mipmap_mode(Some(egui::TextureFilter::Linear));
        let tex = Tiled::new(ctx, "weights", [cols, rows], &px, opts);
        if self.w_tex.as_ref().is_none_or(|t| t.key.mat != key.mat) {
            self.w_view = None;
        }
        self.w_tex = Some(MatTex { key, tex, values, rows, cols, rms, min, max });
        Ok(())
    }

    fn weights(&mut self, ui: &mut Ui) {
        let nl = self.net.n_layers();
        ui.horizontal(|ui| {
            ui.label("Layer");
            ui.add(egui::DragValue::new(&mut self.w_layer).range(0..=nl - 1).prefix("L"));
            if ui.small_button("<").clicked() {
                self.w_layer = self.w_layer.saturating_sub(1);
            }
            if ui.small_button(">").clicked() {
                self.w_layer = (self.w_layer + 1).min(nl - 1);
            }
            ui.separator();
            ui.label("attention");
            for m in [Mat::Q, Mat::K, Mat::V, Mat::O] {
                ui.selectable_value(&mut self.w_mat, m, m.name());
            }
            ui.separator();
            ui.label("ffn");
            for m in [Mat::Gate, Mat::Up, Mat::Down] {
                ui.selectable_value(&mut self.w_mat, m, m.name());
            }
            ui.separator();
            if ui.button("Fit").clicked() {
                self.w_view = None;
            }
        });
        debug_assert!(Mat::ALL.contains(&self.w_mat));
        if let Err(e) = self.mat_tex(ui.ctx()) {
            self.error = Some(format!("reading weights: {e}"));
            return;
        }
        let Some(mt) = &self.w_tex else { return };
        let (rows, cols) = (mt.rows, mt.cols);
        let cfg = self.cfg();
        let (nh, nkv, hd, h) = (cfg.num_attention_heads, cfg.n_kv_heads(), cfg.head_dim(), cfg.hidden_size);
        let neuron_order = match self.order {
            Order::Sorted if self.prof_b().is_some() => "neurons sorted by difference",
            Order::Sorted => "neurons sorted weakest to strongest",
            Order::Index => "neurons by index",
        };
        let (row_axis, col_axis) = match self.w_mat {
            Mat::Q => (format!("rows: query dims, {nh} heads × {hd}"), format!("cols: residual dims ({h})")),
            Mat::K | Mat::V => (format!("rows: {nkv} KV heads × {hd}, each shared by {} query heads", nh / nkv), format!("cols: residual dims ({h})")),
            Mat::O => (format!("rows: residual dims ({h})"), format!("cols: head outputs, {nh} heads × {hd}")),
            Mat::Gate | Mat::Up => (format!("rows: {rows} neurons ({neuron_order})"), format!("cols: residual dims ({h})")),
            Mat::Down => (format!("rows: residual dims ({h})"), format!("cols: {cols} neurons ({neuron_order})")),
        };
        ui.label(
            RichText::new(format!(
                "L{} {}  [{rows} × {cols}] = {} params · rms {:.4} · min {:.3} · max {:.3}   |   {row_axis} · {col_axis} · colour clipped at ±3 rms (red negative, blue positive)",
                self.w_layer,
                self.w_mat.name(),
                rows * cols,
                mt.rms,
                mt.min,
                mt.max
            ))
            .small()
            .weak(),
        );

        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let full = resp.rect;
        let area = Rect::from_min_max(pos2(full.left() + 56.0, full.top() + 22.0), full.max);
        let world = vec2(cols as f32, rows as f32);
        let mut view = self.w_view.unwrap_or_else(|| View::fit(area, world, false));
        view.interact(ui, &resp, area, world);
        self.w_view = Some(view);
        let at = |x: f32, y: f32| view.to_screen(area.min, pos2(x, y));
        let p = painter.with_clip_rect(area);
        mt.tex.paint(&p, Rect::from_two_pos(at(0.0, 0.0), at(cols as f32, rows as f32)));

        let vis = ui.visuals();
        let (ink, weak) = (vis.strong_text_color(), vis.weak_text_color());
        let mono = FontId::monospace(10.0);
        let sep = Stroke::new(1.0, weak.gamma_multiply(0.8));
        // Head boundaries on whichever axis is per-head.
        let (head_rows, head_cols) = match self.w_mat {
            Mat::Q => (Some((nh, "h")), None),
            Mat::K | Mat::V => (Some((nkv, "kv")), None),
            Mat::O => (None, Some((nh, "h"))),
            _ => (None, None),
        };
        if let Some((n, pre)) = head_rows {
            for i in 0..n {
                let (y0, y1) = (at(0.0, (i * hd) as f32).y, at(0.0, ((i + 1) * hd) as f32).y);
                if i > 0 {
                    p.hline(area.x_range(), y0, sep);
                }
                painter.text(pos2(area.left() - 6.0, (y0 + y1) / 2.0), Align2::RIGHT_CENTER, format!("{pre}{i}"), mono.clone(), weak);
            }
        }
        if let Some((n, pre)) = head_cols {
            for i in 0..n {
                let (x0, x1) = (at((i * hd) as f32, 0.0).x, at(((i + 1) * hd) as f32, 0.0).x);
                if i > 0 {
                    p.vline(x0, area.y_range(), sep);
                }
                painter.text(pos2((x0 + x1) / 2.0, area.top() - 4.0), Align2::CENTER_BOTTOM, format!("{pre}{i}"), mono.clone(), weak);
            }
        }

        // Highlight the selected unit's slice when it lives in this layer.
        let mut hl = Vec::new();
        if let Some(u) = self.selected.filter(|u| u.layer() == self.w_layer) {
            match (u, self.w_mat) {
                (Unit::Head { head, .. }, Mat::Q) => hl.push((true, head * hd, hd)),
                (Unit::Head { head, .. }, Mat::K | Mat::V) => hl.push((true, head / (nh / nkv) * hd, hd)),
                (Unit::Head { head, .. }, Mat::O) => hl.push((false, head * hd, hd)),
                (Unit::Neuron { layer, idx }, Mat::Gate | Mat::Up) => hl.push((true, self.pos[layer][idx], 1)),
                (Unit::Neuron { layer, idx }, Mat::Down) => hl.push((false, self.pos[layer][idx], 1)),
                _ => {}
            }
        }
        for (is_row, start, len) in hl {
            let r = if is_row {
                Rect::from_two_pos(at(0.0, start as f32), at(cols as f32, (start + len) as f32))
            } else {
                Rect::from_two_pos(at(start as f32, 0.0), at((start + len) as f32, rows as f32))
            };
            p.rect_stroke(r, 0.0, Stroke::new(2.0, OUT_COLOR), StrokeKind::Outside);
        }

        let Some(hp) = resp.hover_pos().filter(|p| area.contains(*p)) else { return };
        let w = view.to_world(area.min, hp);
        if w.x < 0.0 || w.y < 0.0 || w.x >= cols as f32 || w.y >= rows as f32 {
            return;
        }
        let (r, c) = (w.y as usize, w.x as usize);
        let value = mt.values[r][c];
        let l = self.w_layer;
        let neuron = |i: usize| self.cols[l][i];
        let (row_name, col_name, unit) = match self.w_mat {
            Mat::Q => (format!("head {} dim {}", r / hd, r % hd), format!("residual dim {c}"), Some(Unit::Head { layer: l, head: r / hd })),
            Mat::K | Mat::V => (format!("kv{} dim {}", r / hd, r % hd), format!("residual dim {c}"), Some(Unit::Head { layer: l, head: r / hd * (nh / nkv) })),
            Mat::O => (format!("residual dim {r}"), format!("head {} dim {}", c / hd, c % hd), Some(Unit::Head { layer: l, head: c / hd })),
            Mat::Gate | Mat::Up => (format!("neuron {}", neuron(r)), format!("residual dim {c}"), Some(Unit::Neuron { layer: l, idx: neuron(r) })),
            Mat::Down => (format!("residual dim {r}"), format!("neuron {}", neuron(c)), Some(Unit::Neuron { layer: l, idx: neuron(c) })),
        };
        let cell = Rect::from_two_pos(at(c as f32, r as f32), at(c as f32 + 1.0, r as f32 + 1.0));
        if cell.width() > 3.0 {
            p.rect_stroke(cell, 0.0, Stroke::new(1.0, ink), StrokeKind::Outside);
        }
        let tip = format!("{} [{r}, {c}] = {value:+.5}  ({:+.2} rms)\nrow: {row_name}\ncol: {col_name}\nclick to select", self.w_mat.name(), value / mt.rms);
        let clicked = resp.clicked();
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(tip).monospace().small());
        });
        if clicked {
            self.select(unit);
        }
    }
}

/// Group counts typed as "16, 32, 64": positive, sorted, without duplicates.
/// KL divergence and top-1 agreement in small text, explained on hover.
fn metric_label(ui: &mut Ui, kl: f64, top1: f64) {
    ui.label(RichText::new(format!("KL {kl:.3} · {:.0}%", 100.0 * top1)).small().weak()).on_hover_text(
        "KL divergence from the original's next-token predictions (nats per token, lower is better) and how often this \
         model's most likely next token is the original's",
    );
}

fn parse_counts(s: &str) -> Vec<usize> {
    let mut v: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&g| g > 0).collect();
    v.sort();
    v.dedup();
    v
}

/// Ranks typed as "full, 256, 64": full is `usize::MAX`; largest first, without duplicates.
fn parse_ranks(s: &str) -> Vec<usize> {
    let mut v: Vec<usize> = s
        .split(',')
        .filter_map(|x| {
            let x = x.trim();
            if x.eq_ignore_ascii_case("full") { Some(usize::MAX) } else { x.parse().ok() }
        })
        .filter(|&r| r > 0)
        .collect();
    v.sort_by(|a, b| b.cmp(a));
    v.dedup();
    v
}

fn rank_name(r: usize, hidden: usize) -> String {
    if r >= hidden { "full rank".into() } else { format!("rank {r}") }
}

/// One colour per rank line, in order.
fn rank_color(i: usize, dark: bool) -> Color32 {
    const LIGHT: [u32; 4] = [0x104281, 0x2a78d6, 0x86b6ef, 0xeb6834];
    const DARK: [u32; 4] = [0x9ec5f4, 0x3987e5, 0x1c5cab, 0xd95926];
    let [r, g, b] = hex(if dark { DARK } else { LIGHT }[i % 4]).map(|x| x as u8);
    Color32::from_rgb(r, g, b)
}

/// Calibration perplexity increase when each layer's FFN alone is replaced, one line per rank.
fn layer_chart(ui: &mut Ui, run: &LinRun, hidden: usize) {
    let vis = ui.visuals().clone();
    let (text, weak) = (vis.text_color(), vis.weak_text_color());
    let grid = vis.widgets.noninteractive.bg_stroke.color;
    ui.horizontal(|ui| {
        for (i, &r) in run.ranks.iter().enumerate() {
            let (rect, _) = ui.allocate_exact_size(vec2(18.0, 10.0), Sense::hover());
            ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(2.0, rank_color(i, vis.dark_mode)));
            ui.label(RichText::new(rank_name(r, hidden)).small().color(text));
            ui.add_space(10.0);
        }
    });
    let nl = run.layer_ppl.len();
    let inc = |l: usize, ri: usize| 100.0 * (run.layer_ppl[l][ri] / run.calib_base - 1.0);
    let all: Vec<f64> = (0..nl).flat_map(|l| (0..run.ranks.len()).map(move |ri| (l, ri))).map(|(l, ri)| inc(l, ri)).collect();
    let y_min = all.iter().copied().fold(0.0, f64::min);
    let y_max = all.iter().copied().fold(1.0, f64::max) * 1.08;

    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width().max(200.0), 260.0), Sense::hover());
    let plot = Rect::from_min_max(resp.rect.min + vec2(48.0, 10.0), resp.rect.max - vec2(20.0, 24.0));
    let at = |l: f32, v: f64| {
        pos2(
            plot.left() + (l + 0.5) / nl as f32 * plot.width(),
            plot.bottom() - ((v - y_min) / (y_max - y_min)) as f32 * plot.height(),
        )
    };
    let raw = (y_max - y_min) / 4.0;
    let mag = 10f64.powf(raw.log10().floor());
    let tick = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|&t| t >= raw).unwrap_or(raw);
    let mut v = (y_min / tick).ceil() * tick;
    while v <= y_max {
        let y = at(0.0, v).y;
        painter.hline(plot.x_range(), y, Stroke::new(if v == 0.0 { 1.5 } else { 1.0 }, grid));
        painter.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{v:+.0}%"), FontId::proportional(11.0), weak);
        v += tick;
    }
    for l in (0..nl).step_by(if nl > 16 { 2 } else { 1 }) {
        painter.text(at(l as f32, y_min) + vec2(0.0, 4.0), Align2::CENTER_TOP, format!("L{l}"), FontId::proportional(10.0), weak);
    }
    for ri in 0..run.ranks.len() {
        let c = rank_color(ri, vis.dark_mode);
        let pts: Vec<Pos2> = (0..nl).map(|l| at(l as f32, inc(l, ri))).collect();
        for &p in &pts {
            painter.circle_filled(p, 2.5, c);
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.5, c)));
    }
    if let Some(p) = resp.hover_pos().filter(|p| plot.expand(4.0).contains(*p)) {
        let l = (((p.x - plot.left()) / plot.width() * nl as f32).floor().max(0.0) as usize).min(nl - 1);
        painter.vline(at(l as f32, 0.0).x, plot.y_range(), Stroke::new(1.0, weak));
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(format!("Layer {l}: FFN replaced alone")).strong());
            for (ri, &r) in run.ranks.iter().enumerate() {
                ui.label(format!(
                    "{:<10} ppl {:.2} ({:+.1}%) · misses {:.1}% of output variance",
                    rank_name(r, hidden),
                    run.layer_ppl[l][ri],
                    inc(l, ri),
                    run.layer_err[l][ri]
                ));
            }
        });
    }
}

fn attn_color(m: attn::Method, dark: bool) -> Color32 {
    match m {
        attn::Method::HeadPrune => method_color(merge::Method::Wanda, dark),
        attn::Method::HeadRefit => ADDED_COLOR,
        attn::Method::LowRank => method_color(merge::Method::GroupPrune, dark),
    }
}

fn method_color(m: merge::Method, dark: bool) -> Color32 {
    match (m, dark) {
        (merge::Method::Wanda, false) => Color32::from_rgb(0x2a, 0x78, 0xd6),
        (merge::Method::Wanda, true) => Color32::from_rgb(0x39, 0x87, 0xe5),
        (merge::Method::GroupPrune, false) => Color32::from_rgb(0xeb, 0x68, 0x34),
        (merge::Method::GroupPrune, true) => Color32::from_rgb(0xd9, 0x59, 0x26),
        (merge::Method::Merge, _) => ADDED_COLOR,
    }
}

/// One measured setting in a sweep chart.
struct SweepPoint {
    /// Percent removed, the x position.
    x: f32,
    /// Heading of the tooltip.
    title: String,
    /// Perplexity per series.
    ppl: Vec<f64>,
}

/// Held-out perplexity against the percentage removed, one line per series, on a log scale.
fn sweep_chart(ui: &mut Ui, base: f64, x_label: &str, series: &[(&str, Color32)], points: &[SweepPoint]) {
    let vis = ui.visuals().clone();
    let (text, weak) = (vis.text_color(), vis.weak_text_color());
    let grid = vis.widgets.noninteractive.bg_stroke.color;
    ui.horizontal(|ui| {
        for &(name, c) in series {
            let (r, _) = ui.allocate_exact_size(vec2(18.0, 10.0), Sense::hover());
            ui.painter().hline(r.x_range(), r.center().y, Stroke::new(2.0, c));
            ui.label(RichText::new(name).small().color(text));
            ui.add_space(10.0);
        }
        let (r, _) = ui.allocate_exact_size(vec2(18.0, 10.0), Sense::hover());
        for k in 0..3 {
            let x = r.left() + k as f32 * 7.0;
            ui.painter().hline(x..=x + 4.0, r.center().y, Stroke::new(2.0, weak));
        }
        ui.label(RichText::new("original model").small().color(text));
    });

    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width().max(200.0), 280.0), Sense::hover());
    let plot = Rect::from_min_max(resp.rect.min + vec2(44.0, 10.0), resp.rect.max - vec2(90.0, 24.0));
    let x_max = points.iter().map(|p| p.x).fold(1.0f32, f32::max) * 1.05;
    let y_max = points.iter().flat_map(|p| p.ppl.iter().copied()).fold(base, f64::max) * 1.08;
    let y_min = base * 0.95;
    let (l_min, l_max) = (y_min.ln(), y_max.ln());
    let at = |x: f32, v: f64| {
        let t = ((v.ln() - l_min) / (l_max - l_min)) as f32;
        pos2(plot.left() + x / x_max * plot.width(), plot.bottom() - t * plot.height())
    };

    // Gridlines at 1-2-5 steps that fall inside the range.
    let mut ticks = Vec::new();
    let mut mag = 10f64.powf(y_min.log10().floor());
    while mag <= y_max {
        for m in [1.0, 2.0, 5.0] {
            let v = m * mag;
            if v >= y_min && v <= y_max {
                ticks.push(v);
            }
        }
        mag *= 10.0;
    }
    if ticks.len() < 3 {
        let step = (y_max - y_min) / 4.0;
        ticks = (0..=4).map(|k| y_min + step * k as f64).collect();
    }
    for v in ticks {
        let y = at(0.0, v).y;
        painter.hline(plot.x_range(), y, Stroke::new(1.0, grid));
        painter.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{v:.0}"), FontId::proportional(11.0), weak);
    }
    for k in 0..=4 {
        let x = x_max * k as f32 / 4.0;
        painter.text(at(x, y_min) + vec2(0.0, 4.0), Align2::CENTER_TOP, format!("{x:.0}%"), FontId::proportional(11.0), weak);
    }
    painter.text(pos2(plot.right(), plot.bottom() + 4.0), Align2::LEFT_TOP, format!("  {x_label}"), FontId::proportional(11.0), weak);

    let y = at(0.0, base).y;
    let mut x = plot.left();
    while x < plot.right() {
        painter.hline(x..=(x + 5.0).min(plot.right()), y, Stroke::new(1.5, weak));
        x += 9.0;
    }
    painter.text(pos2(plot.right() + 6.0, y), Align2::LEFT_CENTER, format!("original {base:.2}"), FontId::proportional(11.0), weak);

    for (si, &(name, c)) in series.iter().enumerate() {
        let mut pts = vec![at(0.0, base)];
        pts.extend(points.iter().map(|p| at(p.x, p.ppl[si])));
        for &p in &pts[1..] {
            painter.circle(p, 3.5, c, Stroke::new(1.5, vis.panel_fill));
        }
        if let Some(&last) = pts.last() {
            painter.text(last + vec2(8.0, 0.0), Align2::LEFT_CENTER, name, FontId::proportional(11.0), text);
        }
        painter.add(egui::Shape::line(pts, Stroke::new(2.0, c)));
    }

    // Tooltip for the nearest measured setting.
    if let Some(p) = resp.hover_pos().filter(|p| plot.expand(4.0).contains(*p))
        && let Some(r) = points.iter().min_by(|a, b| (at(a.x, base).x - p.x).abs().total_cmp(&(at(b.x, base).x - p.x).abs()))
    {
        painter.vline(at(r.x, base).x, plot.y_range(), Stroke::new(1.0, weak));
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(format!("{} · {:.0}% {x_label}", r.title, r.x)).strong());
            for (si, &(name, _)) in series.iter().enumerate() {
                ui.label(format!("{name:<14} {:.2} ({:+.0}%)", r.ppl[si], 100.0 * (r.ppl[si] / base - 1.0)));
            }
            ui.label(RichText::new(format!("original model  {base:.2}")).weak());
        });
    }
}

/// Every search candidate as a dot (validation perplexity against parameters removed), the Pareto
/// frontier as a line, and the picked model ringed.
fn search_chart(ui: &mut Ui, run: &SearchRun, base: f64, cfg: &Config, pick: Option<usize>) {
    let vis = ui.visuals().clone();
    let (text, weak) = (vis.text_color(), vis.weak_text_color());
    let grid = vis.widgets.noninteractive.bg_stroke.color;
    let (c_all, c_front) = (weak.gamma_multiply(0.6), ADDED_COLOR);
    let pct = |p: usize| 100.0 * p as f32 / cfg.total_params() as f32;
    let cands = &run.candidates;

    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width().max(200.0), 300.0), Sense::hover());
    let plot = Rect::from_min_max(resp.rect.min + vec2(44.0, 10.0), resp.rect.max - vec2(20.0, 24.0));
    let x_max = cands.iter().map(|c| pct(c.params_removed)).fold(1.0f32, f32::max) * 1.05;
    let y_max = cands.iter().map(|c| c.val_ppl).fold(base, f64::max) * 1.08;
    let y_min = base * 0.95;
    let (l_min, l_max) = (y_min.ln(), y_max.ln());
    let at = |x: f32, v: f64| {
        let t = ((v.ln() - l_min) / (l_max - l_min)) as f32;
        pos2(plot.left() + x / x_max * plot.width(), plot.bottom() - t * plot.height())
    };
    let mut ticks = Vec::new();
    let mut mag = 10f64.powf(y_min.log10().floor());
    while mag <= y_max {
        ticks.extend([1.0, 2.0, 5.0].iter().map(|m| m * mag).filter(|v| *v >= y_min && *v <= y_max));
        mag *= 10.0;
    }
    if ticks.len() < 3 {
        ticks = (0..=4).map(|k| y_min + (y_max - y_min) * k as f64 / 4.0).collect();
    }
    for v in ticks {
        let y = at(0.0, v).y;
        painter.hline(plot.x_range(), y, Stroke::new(1.0, grid));
        painter.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{v:.0}"), FontId::proportional(11.0), weak);
    }
    for k in 0..=4 {
        let x = x_max * k as f32 / 4.0;
        painter.text(at(x, y_min) + vec2(0.0, 4.0), Align2::CENTER_TOP, format!("{x:.0}%"), FontId::proportional(11.0), weak);
    }
    painter.text(pos2(plot.right(), plot.bottom() + 4.0), Align2::RIGHT_TOP, "of parameters removed", FontId::proportional(11.0), weak);
    let y = at(0.0, base).y;
    let mut x = plot.left();
    while x < plot.right() {
        painter.hline(x..=(x + 5.0).min(plot.right()), y, Stroke::new(1.5, weak));
        x += 9.0;
    }

    for c in cands.iter().filter(|c| !c.pareto) {
        painter.circle_filled(at(pct(c.params_removed), c.val_ppl), 2.5, c_all);
    }
    let mut front: Vec<&search::Candidate> = cands.iter().filter(|c| c.pareto).collect();
    front.sort_by_key(|c| c.params_removed);
    let mut pts = vec![at(0.0, base)];
    pts.extend(front.iter().map(|c| at(pct(c.params_removed), c.val_ppl)));
    painter.add(egui::Shape::line(pts.clone(), Stroke::new(2.0, c_front)));
    for &p in &pts[1..] {
        painter.circle(p, 3.5, c_front, Stroke::new(1.5, vis.panel_fill));
    }
    if let Some(c) = pick.map(|i| &cands[i]) {
        painter.circle_stroke(at(pct(c.params_removed), c.val_ppl), 8.0, Stroke::new(2.0, text));
    }

    if let Some(p) = resp.hover_pos().filter(|p| plot.expand(4.0).contains(*p))
        && let Some(c) = cands.iter().min_by(|a, b| {
            let d = |c: &search::Candidate| at(pct(c.params_removed), c.val_ppl).distance(p);
            d(a).total_cmp(&d(b))
        })
    {
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(c.describe()).strong());
            ui.label(format!("{:.1}% of parameters removed", pct(c.params_removed)));
            ui.label(format!("validation perplexity {:.2} ({:+.1}%)", c.val_ppl, 100.0 * (c.val_ppl / base - 1.0)));
            if c.pareto {
                ui.label(RichText::new("Pareto-optimal").color(c_front));
            }
        });
    }
}

/// Picks a token from next-token probabilities: the most likely at temperature 0, else a sample.
fn sample(probs: &[f32], temp: f32, rng: &mut Lcg) -> u32 {
    if temp <= 0.0 {
        return (0..probs.len()).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap_or(0) as u32;
    }
    let w: Vec<f64> = probs.iter().map(|&p| (p as f64).powf(1.0 / temp as f64)).collect();
    let mut r = rng.next() as f64 * w.iter().sum::<f64>();
    for (i, x) in w.iter().enumerate() {
        r -= x;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// A file picker: the .txt files in data/, plus a box to type any path.
fn file_pick(ui: &mut Ui, id: &str, value: &mut String, files: &[String], allow_none: bool) {
    ui.horizontal(|ui| {
        let shown = if value.is_empty() { "(none)".to_string() } else { value.clone() };
        egui::ComboBox::from_id_salt(id).selected_text(shown).width(220.0).show_ui(ui, |ui| {
            if allow_none {
                ui.selectable_value(value, String::new(), "(none)");
            }
            for f in files {
                ui.selectable_value(value, f.clone(), f);
            }
        });
        ui.add(egui::TextEdit::singleline(value).hint_text("or type a path").desired_width(220.0));
    });
}

/// Where a unit sits in network-view world coordinates: top or bottom edge of its cell, horizontally centred.
/// Perplexity per step: the training text (smoothed), the held-out checks, and the original model.
fn train_chart(ui: &mut Ui, run: &TrainRun) {
    let vis = ui.visuals().clone();
    let (c_train, c_eval) = if vis.dark_mode {
        (Color32::from_rgb(0x39, 0x87, 0xe5), Color32::from_rgb(0xd9, 0x59, 0x26))
    } else {
        (Color32::from_rgb(0x2a, 0x78, 0xd6), Color32::from_rgb(0xeb, 0x68, 0x34))
    };
    let (text, weak) = (vis.text_color(), vis.weak_text_color());
    let grid = vis.widgets.noninteractive.bg_stroke.color;

    ui.label(RichText::new("Perplexity (lower is better)").strong());
    ui.horizontal(|ui| {
        let swatch = |ui: &mut Ui, c: Color32, label: &str, dashed: bool| {
            let (r, _) = ui.allocate_exact_size(vec2(18.0, 10.0), Sense::hover());
            if dashed {
                for k in 0..3 {
                    let x = r.left() + k as f32 * 7.0;
                    ui.painter().hline(x..=x + 4.0, r.center().y, Stroke::new(2.0, c));
                }
            } else {
                ui.painter().hline(r.x_range(), r.center().y, Stroke::new(2.0, c));
            }
            ui.label(RichText::new(label).small().color(text));
            ui.add_space(10.0);
        };
        swatch(ui, c_train, "training text (smoothed)", false);
        swatch(ui, c_eval, "held-out text (● = saved as best)", false);
        if run.base.is_some() {
            swatch(ui, weak, "original model", true);
        }
    });

    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width().max(200.0), 280.0), Sense::hover());
    let plot = Rect::from_min_max(resp.rect.min + vec2(44.0, 10.0), resp.rect.max - vec2(80.0, 24.0));
    let train_ppl: Vec<(usize, f64)> = run.loss.iter().map(|&(s, l)| (s, (l as f64).exp())).collect();
    let y_max = train_ppl
        .iter()
        .map(|p| p.1)
        .chain(run.evals.iter().map(|e| e.1))
        .chain(run.base)
        .fold(1.0f64, f64::max)
        * 1.1;
    let x_max = run.steps.max(1) as f32;
    let at = |step: usize, v: f64| {
        pos2(plot.left() + step as f32 / x_max * plot.width(), plot.bottom() - (v / y_max) as f32 * plot.height())
    };

    // Recessive grid and axis labels.
    let raw = y_max / 4.0;
    let mag = 10f64.powf(raw.log10().floor());
    let tick = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|&t| t >= raw).unwrap_or(raw);
    let mut v = 0.0;
    while v <= y_max {
        let y = at(0, v).y;
        painter.hline(plot.x_range(), y, Stroke::new(1.0, grid));
        painter.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{v}"), FontId::proportional(11.0), weak);
        v += tick;
    }
    for k in 0..=4 {
        let step = run.steps * k / 4;
        painter.text(at(step, 0.0) + vec2(0.0, 4.0), Align2::CENTER_TOP, step.to_string(), FontId::proportional(11.0), weak);
    }
    painter.text(pos2(plot.right(), plot.bottom() + 4.0), Align2::LEFT_TOP, "  step", FontId::proportional(11.0), weak);

    if let Some(b) = run.base {
        let y = at(0, b).y;
        let mut x = plot.left();
        while x < plot.right() {
            painter.hline(x..=(x + 5.0).min(plot.right()), y, Stroke::new(1.5, weak));
            x += 9.0;
        }
        painter.text(pos2(plot.right() + 6.0, y), Align2::LEFT_CENTER, format!("original {b:.2}"), FontId::proportional(11.0), weak);
    }
    if train_ppl.len() > 1 {
        let pts: Vec<Pos2> = train_ppl.iter().map(|&(s, v)| at(s, v)).collect();
        painter.add(egui::Shape::line(pts, Stroke::new(2.0, c_train)));
    }
    if let Some(&(s, v)) = train_ppl.last() {
        painter.text(at(s, v) + vec2(6.0, 0.0), Align2::LEFT_CENTER, "training", FontId::proportional(11.0), text);
    }
    if run.evals.len() > 1 {
        let pts: Vec<Pos2> = run.evals.iter().map(|&(s, v, _)| at(s, v)).collect();
        painter.add(egui::Shape::line(pts, Stroke::new(2.0, c_eval)));
    }
    for &(s, v, saved) in &run.evals {
        let p = at(s, v);
        if saved {
            painter.circle(p, 4.5, c_eval, Stroke::new(2.0, vis.panel_fill));
        } else {
            painter.circle(p, 3.5, vis.panel_fill, Stroke::new(2.0, c_eval));
        }
    }
    if let Some(&(s, v, _)) = run.evals.last() {
        painter.text(at(s, v) + vec2(8.0, 0.0), Align2::LEFT_CENTER, "held-out", FontId::proportional(11.0), text);
    }
    if run.loss.is_empty() {
        painter.text(plot.center(), Align2::CENTER_CENTER, "The chart fills in as training runs", FontId::proportional(13.0), weak);
    }

    // Crosshair and tooltip at the nearest step.
    if let Some(p) = resp.hover_pos().filter(|p| plot.expand(4.0).contains(*p))
        && !train_ppl.is_empty()
    {
        let step = (((p.x - plot.left()) / plot.width() * x_max).round().max(1.0) as usize).min(train_ppl.last().unwrap().0);
        painter.vline(at(step, 0.0).x, plot.y_range(), Stroke::new(1.0, weak));
        let tr = train_ppl.iter().find(|t| t.0 == step).map(|t| t.1);
        let ev = run.evals.iter().rev().find(|e| e.0 <= step);
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(format!("step {step}")).strong());
            if let Some(tr) = tr {
                ui.label(format!("training text  {tr:.2}"));
            }
            if let Some(&(s, v, saved)) = ev {
                ui.label(format!("held-out text  {v:.2}{}", if s == step { "" } else { " (last check)" }));
                if saved {
                    ui.label(RichText::new("saved as best at that check").small().weak());
                }
            }
            if let Some(b) = run.base {
                ui.label(RichText::new(format!("original model  {b:.2}")).weak());
            }
        });
    }
}

fn anchor(pos: &[Vec<usize>], nh: usize, nn: usize, u: Unit, top: bool) -> Pos2 {
    let y0 = TOP + u.layer() as f32 * BAND;
    match u {
        Unit::Head { head, .. } => pos2((head as f32 + 0.5) * W / nh as f32, y0 + if top { HEAD_Y.0 } else { HEAD_Y.1 }),
        Unit::Neuron { layer, idx } => {
            pos2((pos[layer][idx] as f32 + 0.5) / nn as f32 * W, y0 + if top { FFN_Y.0 } else { FFN_Y.1 })
        }
    }
}

/// The window: the app for the loaded model, or a loading screen while switching models. The old app,
/// and with it the old model, is dropped before the new model loads, so the two never have to fit in
/// memory together.
struct Window {
    app: Option<App>,
    loading: Option<Loading>,
}

struct Loading {
    job: Job<String, Loaded>,
    model: String,
    status: String,
    gpu: bool,
    /// The model to go back to if this one fails to load.
    fallback: Option<String>,
    /// Why the model picked failed, while going back to the previous one (or when that failed too).
    failed: Option<String>,
    /// Going back failed too (or there was nothing to go back to): only retrying is left.
    stuck: bool,
}

impl Loading {
    fn start(ctx: &egui::Context, model: String, gpu: bool, fallback: Option<String>, failed: Option<String>) -> Self {
        let id = model.clone();
        let job = Job::spawn(ctx, move |_, on| load_model(&id, gpu, &mut |s| on(s)));
        Self { job, model, status: "Starting".into(), gpu, fallback, failed, stuck: false }
    }
}

impl Window {
    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(app) = &mut self.app
            && let Some(model) = app.switch_to.take()
        {
            let (previous, gpu) = (app.profs[app.a].model.clone(), app.model.device.is_cuda());
            self.app = None;
            self.loading = Some(Loading::start(ctx, model, gpu, Some(previous), None));
        }
        let Some(l) = &mut self.loading else { return };
        let mut done = None;
        for m in l.job.rx.try_iter() {
            match m {
                JobMsg::Event(s) => l.status = s,
                JobMsg::Done(r) => done = Some(r),
            }
        }
        let Some(r) = done else { return };
        match r.and_then(|loaded| App::from_loaded(loaded).map_err(|e| format!("{e:#}"))) {
            Ok(mut app) => {
                app.error = l.failed.take();
                (self.app, self.loading) = (Some(app), None);
            }
            Err(e) => {
                let failed = Some(match &l.failed {
                    Some(first) => format!("{first}\n\nGoing back to {} failed too: {e}", l.model),
                    None => format!("loading {} failed: {e}", l.model),
                });
                match l.fallback.take() {
                    Some(prev) => self.loading = Some(Loading::start(ctx, prev, l.gpu, None, failed)),
                    None => (l.failed, l.stuck) = (failed, true),
                }
            }
        }
    }
}

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        self.poll(ui.ctx());
        if let Some(app) = &mut self.app {
            return app.ui(ui, frame);
        }
        let Some(l) = &mut self.loading else { return };
        let mut retry = false;
        egui::CentralPanel::default().show(ui, |ui| {
            ui.add_space(ui.available_height() / 3.0);
            ui.vertical_centered(|ui| {
                if !l.stuck {
                    ui.spinner();
                    ui.label(RichText::new(format!("Loading {}", l.model)).strong());
                    ui.label(RichText::new(&l.status).weak());
                }
                if let Some(e) = &l.failed {
                    ui.add_space(8.0);
                    ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
                }
                if l.stuck {
                    retry = ui.button(format!("Try {} again", l.model)).clicked();
                }
            });
        });
        if retry {
            *l = Loading::start(ui.ctx(), l.model.clone(), l.gpu, None, None);
        }
    }
}

impl App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.poll_fetch();
        let dark = ui.visuals().dark_mode;
        self.refresh_ffn(ui.ctx(), dark);
        self.ensure_links();
        self.poll_training();
        self.poll_compress();
        self.poll_export_bench();
        self.poll_tiny();
        self.poll_pack();
        egui::Panel::left("controls").default_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
        });
        egui::Panel::right("details").default_size(320.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("details-scroll").show(ui, |ui| self.details(ui));
        });
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Network => self.network(ui),
            Tab::Weights => self.weights(ui),
            Tab::Predict => {
                egui::ScrollArea::vertical().id_salt("predict-scroll").show(ui, |ui| self.predict(ui));
            }
            Tab::Train => {
                egui::ScrollArea::vertical().id_salt("train-scroll").show(ui, |ui| self.train_tab(ui));
            }
            Tab::Compress => {
                egui::ScrollArea::both().id_salt("compress-scroll").show(ui, |ui| self.compress_tab(ui));
            }
            Tab::Tiny => {
                egui::ScrollArea::both().id_salt("tiny-scroll").show(ui, |ui| self.tiny_tab(ui));
            }
            Tab::Packages => {
                egui::ScrollArea::vertical().id_salt("pack-scroll").show(ui, |ui| self.pack_tab(ui));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::CompactModel;
    use crate::model::tests::{max_diff, tiny_model};

    /// The path strengths and norms the old Net computed from precomputed `[q|k|v]·ln1` and `[gate|up]·ln2`
    /// copies, here built by hand, match the copy-free Net.
    #[test]
    fn net_matches_precomputed_read_weights() {
        let model = tiny_model();
        let net = Net::new(&model).unwrap();
        let cfg = &model.cfg;
        let (nh, nkv, hd, ni, nl) = (cfg.num_attention_heads, cfg.n_kv_heads(), cfg.head_dim(), cfg.intermediate_size, cfg.num_hidden_layers);
        let ws: Vec<LayerWeights> = (0..nl).map(|i| model.layer_weights(i)).collect();
        let head_in = |w: &LayerWeights| {
            let mut parts = Vec::new();
            for h in 0..nh {
                let g = h / (nh / nkv);
                parts.extend([w.q.narrow(0, h * hd, hd).unwrap(), w.k.narrow(0, g * hd, hd).unwrap(), w.v.narrow(0, g * hd, hd).unwrap()]);
            }
            Tensor::cat(&parts, 0).unwrap().broadcast_mul(&w.ln1.unsqueeze(0).unwrap()).unwrap()
        };
        let ffn_in = |w: &LayerWeights| Tensor::cat(&[&w.gate, &w.up], 0).unwrap().broadcast_mul(&w.ln2.unsqueeze(0).unwrap()).unwrap();
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-4 * (1.0 + b.abs());
        for (l, w) in ws.iter().enumerate() {
            let hr: Vec<f32> = head_in(w).sqr().unwrap().sum(1).unwrap().reshape((nh, 3 * hd)).unwrap().sum(1).unwrap().sqrt().unwrap().to_vec1().unwrap();
            let sq: Vec<f32> = ffn_in(w).sqr().unwrap().sum(1).unwrap().to_vec1().unwrap();
            assert!(hr.iter().zip(&net.layers[l].head_read).all(|(a, b)| close(*b, *a)));
            assert!((0..ni).all(|j| close(net.layers[l].ffn_read[j], (sq[j] + sq[ni + j]).sqrt())));
        }
        // Out of a head and a neuron in layer 0, and into a head and a neuron in the last layer.
        let units = [Unit::Head { layer: 0, head: 3 }, Unit::Neuron { layer: 0, idx: 5 }, Unit::Head { layer: nl - 1, head: 1 }, Unit::Neuron { layer: nl - 1, idx: 7 }];
        for (u, dir) in units.into_iter().zip([Dir::Out, Dir::Out, Dir::In, Dir::In]) {
            let got = net.links(u, dir).unwrap();
            let want: Vec<(Unit, f32)> = match dir {
                Dir::Out => {
                    let wr = net.writes(u).unwrap();
                    let mut v = Vec::new();
                    for m in u.layer()..nl {
                        if m > u.layer() || matches!(u, Unit::Head { .. }) {
                            let sq: Vec<f32> = ffn_in(&ws[m]).matmul(&wr).unwrap().sqr().unwrap().sum(1).unwrap().to_vec1().unwrap();
                            v.extend((0..ni).map(|j| (Unit::Neuron { layer: m, idx: j }, (sq[j] + sq[ni + j]).sqrt())));
                        }
                        if m > u.layer() {
                            let s: Vec<f32> = head_in(&ws[m]).matmul(&wr).unwrap().sqr().unwrap().sum(1).unwrap().reshape((nh, 3 * hd)).unwrap().sum(1).unwrap().sqrt().unwrap().to_vec1().unwrap();
                            v.extend((0..nh).map(|h| (Unit::Head { layer: m, head: h }, s[h])));
                        }
                    }
                    v
                }
                Dir::In => {
                    let r = match u {
                        Unit::Head { layer, head } => head_in(&ws[layer]).narrow(0, 3 * head * hd, 3 * hd).unwrap(),
                        Unit::Neuron { layer, idx } => {
                            let f = ffn_in(&ws[layer]);
                            Tensor::cat(&[f.narrow(0, idx, 1).unwrap(), f.narrow(0, ni + idx, 1).unwrap()], 0).unwrap()
                        }
                    };
                    let mut v = Vec::new();
                    for m in 0..=u.layer() {
                        if m < u.layer() || matches!(u, Unit::Neuron { .. }) {
                            let s: Vec<f32> = r.matmul(&ws[m].o).unwrap().sqr().unwrap().sum(0).unwrap().reshape((nh, hd)).unwrap().sum(1).unwrap().sqrt().unwrap().to_vec1().unwrap();
                            v.extend((0..nh).map(|h| (Unit::Head { layer: m, head: h }, s[h])));
                        }
                        if m < u.layer() {
                            let s: Vec<f32> = r.matmul(&ws[m].down).unwrap().sqr().unwrap().sum(0).unwrap().sqrt().unwrap().to_vec1().unwrap();
                            v.extend(s.iter().enumerate().map(|(j, &s)| (Unit::Neuron { layer: m, idx: j }, s)));
                        }
                    }
                    v
                }
            };
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(g, w)| g.0 == w.0 && close(g.1, w.1)), "{u:?} {dir:?}");
        }
    }

    /// An 8B model's FFN strip (14336 neurons) and a gate matrix split under an 8192 texture limit into tiles
    /// that each cover their own size's share of the image, together covering all of it.
    #[test]
    fn tiles_respect_the_texture_limit() {
        let ctx = egui::Context::default();
        let input = egui::RawInput { max_texture_side: Some(8192), ..Default::default() };
        let _ = ctx.run_ui(input, |_| {});
        let opts = TextureOptions::NEAREST;
        for [w, h] in [[14336, 1], [14336, 4096], [100, 9000], [64, 64]] {
            let px: Vec<Color32> = (0..w * h).map(|i| Color32::from_rgb((i % 251) as u8, (i / w % 253) as u8, 7)).collect();
            let t = Tiled::new(&ctx, "t", [w, h], &px, opts);
            assert_eq!(t.0.len(), w.div_ceil(8192) * h.div_ceil(8192));
            let mut area = 0.0;
            for (tex, f) in &t.0 {
                let [tw, th] = tex.size();
                assert!(tw <= 8192 && th <= 8192);
                assert_eq!(((f.width() * w as f32).round() as usize, (f.height() * h as f32).round() as usize), (tw, th));
                area += f.width() * f.height();
            }
            assert!((area - 1.0).abs() < 1e-4, "{w}x{h}: tiles cover {area}");
        }
    }

    #[test]
    fn predict_extras_carry_into_the_built_model() {
        let model = tiny_model();
        let dev = candle_core::Device::Cpu;
        // A Compress result with its own FFN mask in layer 0, plus Predict-tab changes: layer 1 off and a prune mask.
        let mut masks = Masks::none(3);
        masks.ffn[0] = Some(Tensor::new((0..64).map(|j| (j % 2) as f32).collect::<Vec<_>>(), &dev).unwrap());
        let prune: Vec<f32> = (0..64).map(|j| (j % 3 != 0) as u8 as f32).collect();
        let extras = Extras { skip: vec![false, true, false], ffn: vec![Some(prune.clone()), None, None], added_on: 0 };
        let mut built = masks.clone();
        extras.apply(&mut built).unwrap();

        // The same thing set up by hand: both masks multiplied, layer 1 skipped.
        let mut want = Masks::none(3);
        want.skip[1] = true;
        let both: Vec<f32> = (0..64).map(|j| (j % 2) as f32 * prune[j]).collect();
        want.ffn[0] = Some(Tensor::new(both, &dev).unwrap());
        let ids = Tensor::new(&[1u32, 5, 9, 2, 7], &dev).unwrap().unsqueeze(0).unwrap();
        let expected = model.forward(&ids, &want, None).unwrap();
        assert!(max_diff(&expected, &model.forward(&ids, &built, None).unwrap()) < 1e-5);

        let compact = CompactModel::from_masked(&model, &built, "tiny").unwrap();
        assert_eq!(compact.cfg.num_hidden_layers, 2);
        assert!(max_diff(&expected, &compact.forward(&ids).unwrap()) < 1e-3);
    }
}
