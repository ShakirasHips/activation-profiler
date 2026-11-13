//! A minimal Llama-architecture transformer (Llama, SmolLM, Qwen2-style without biases, Qwen3)
//! written so every FFN neuron, attention head and layer can be both observed and masked.

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{D, DType, Device, Module, Result, Tensor, Var};
use candle_nn::{Embedding, RmsNorm, VarBuilder, embedding, rms_norm};
use serde::{Deserialize, Serialize};

/// A projection `x·Wᵀ (+ b)`: its weight as stored, or at 8 bits on the GPU (`QUANT=q8`, see [`proj`]).
#[derive(Clone, Debug)]
pub(crate) enum Linear {
    Dense(candle_nn::Linear),
    Q8(QMatMul),
}

impl Linear {
    fn new(w: Tensor, b: Option<Tensor>) -> Self {
        Self::Dense(candle_nn::Linear::new(w, b))
    }

    pub(crate) fn weight(&self) -> &Tensor {
        match self {
            Self::Dense(l) => l.weight(),
            Self::Q8(_) => panic!("a model loaded with QUANT=q8 keeps its layers' matrices at 8 bits and can only be run forward"),
        }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => l.forward(x),
            // candle's quantized kernels read a contiguous input and give f32.
            Self::Q8(q) => q.forward(&x.contiguous()?)?.to_dtype(x.dtype()),
        }
    }
}

fn linear_no_bias(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear::Dense(candle_nn::linear_no_bias(i, o, vb)?))
}

/// Whether `QUANT=q8` is set (`load_as` refuses any other value).
pub fn quant_q8() -> bool {
    std::env::var("QUANT").is_ok_and(|v| v == "q8")
}

/// A layer's q/k/v/o or gate/up/down projection. With `QUANT=q8` set when a model loads on the GPU, its matrix is
/// kept as Q8_0 (blocks of 32 weights at 8 bits with an f16 scale, 8.5 bits a weight) and multiplied by candle's
/// quantized kernels (llama.cpp's MMVQ and MMQ, which read bf16 input): an 8B model's layers take 7.4 GB instead
/// of 13.9, for the commands that only run a model forward, such as the teacher and the judges.
pub(crate) fn proj(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    if !quant_q8() || !vb.device().is_cuda() || i % GgmlDType::Q8_0.block_size() != 0 {
        return linear_no_bias(i, o, vb);
    }
    let w = vb.get((o, i), "weight")?.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    Ok(Linear::Q8(QMatMul::from_qtensor(QTensor::quantize_onto(&w, GgmlDType::Q8_0, vb.device())?)?))
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// How rotary frequencies are stretched for long contexts (Llama 3.1 and later).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<RopeScaling>,
    /// Each stored layer runs this many times in a row, with the same weights (tiny students trained that way, for
    /// more depth at the same size). Missing means once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_repeat: Option<usize>,
    /// Tokens per window a tiny student last trained on, so the page reads that much context. Missing for others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_context: Option<usize>,
    /// Slots in an addressable residual stream (see `Stream`). Missing or 1 means the usual single stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_slots: Option<usize>,
    /// Bits per weight the page stores the layers' matrices at, when not 8 (a tiny student trained for 4: its
    /// saved matrices are already rounded that way, see `tiny::round4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_bits: Option<usize>,
    /// Each attention head's output is scaled by a sigmoid gate worked out from the layer's input (`g_proj`, one row
    /// per head), as in Gated Attention (Qiu et al., 2025), which lets a head output nothing without an attention sink.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attn_gate: bool,
    /// Rows of hashed n-gram input embeddings (see `ngram_bucket`): each token's input also gets the rows of the
    /// bigram and trigram of model ids ending at it, as in the Over-Tokenized Transformer (Huang et al., 2025).
    /// The output layer is unchanged. Missing means none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_buckets: Option<usize>,
    /// Each head's queries and keys go through an RMSNorm of their own (`q_norm`, `k_norm`, over the head's
    /// dimensions) before the rotation, as in Qwen3. Set when a Qwen3 config is loaded.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub qk_norm: bool,
    /// Qwen3.5's layers: Gated DeltaNet ones and gated attention ones (see `HybridConfig`). Missing for the rest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridConfig>,
}

/// A Qwen3.5 text model as the chat page stores it (`chat-export --rust-model`): each layer's mixer is a Gated DeltaNet
/// (`crate::hybrid`) or gated attention (each head's output times a sigmoid gate of its own, `gate_proj`, rotation of
/// the first `rotary_dim` dimensions only); norms stored as the page applies them.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct HybridConfig {
    /// "linear_attention" (a DeltaNet) or "full_attention", per layer.
    pub layer_types: Vec<String>,
    pub rotary_dim: usize,
    /// DeltaNet value heads, their key and value sizes, and the convolution's width; `linear_num_key_heads` where
    /// the keys (and queries) have fewer heads, each shared by value heads in a row (the 4B: 16 for 32), else as many.
    pub linear_num_heads: usize,
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
}

/// `rope_scaling` from a Hugging Face config: "linear" divides every frequency by `factor`; "llama3" divides
/// only the low ones, blending in between. Other kinds are refused when the config is loaded.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct RopeScaling {
    #[serde(alias = "type")]
    pub rope_type: String,
    pub factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_freq_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_freq_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_max_position_embeddings: Option<usize>,
}

impl RopeScaling {
    pub const SUPPORTED: [&str; 3] = ["default", "linear", "llama3"];

    fn apply(&self, freq: f64) -> f64 {
        match self.rope_type.as_str() {
            "linear" => freq / self.factor,
            "llama3" => {
                let (low, high) = (self.low_freq_factor.unwrap_or(1.0), self.high_freq_factor.unwrap_or(4.0));
                let old = self.original_max_position_embeddings.unwrap_or(8192) as f64;
                let wavelen = 2.0 * std::f64::consts::PI / freq;
                if wavelen < old / high {
                    freq
                } else if wavelen > old / low {
                    freq / self.factor
                } else {
                    let smooth = (old / wavelen - low) / (high - low);
                    (1.0 - smooth) * freq / self.factor + smooth * freq
                }
            }
            _ => freq,
        }
    }
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_max_pos() -> usize {
    4096
}

impl Config {
    /// How many times each stored layer runs (see `layer_repeat`).
    pub fn repeat(&self) -> usize {
        self.layer_repeat.unwrap_or(1).max(1)
    }

    /// Slots in the residual stream (see `stream_slots`).
    pub fn slots(&self) -> usize {
        self.stream_slots.unwrap_or(1).max(1)
    }

    /// Parameters of the addressable stream's starting slots, queries and biases (0 for a single stream).
    pub fn stream_params(&self) -> usize {
        let (s, h, n) = (self.slots(), self.hidden_size, 2 * self.num_hidden_layers);
        if s < 2 { 0 } else { (s - 1) * h + (2 * n + 1) * (h + s) }
    }

    /// Whether layer `l` is a Gated DeltaNet (Qwen3.5).
    pub fn is_delta(&self, l: usize) -> bool {
        self.hybrid.as_ref().is_some_and(|h| h.layer_types.get(l).is_some_and(|t| t == "linear_attention"))
    }

    /// Dimensions of each head the rotation turns (all of them but in Qwen3.5).
    pub fn rotary(&self) -> usize {
        self.hybrid.as_ref().map_or(self.head_dim(), |h| h.rotary_dim)
    }

    /// A DeltaNet's (value heads, key size, value size, convolution width).
    pub fn delta_dims(&self) -> (usize, usize, usize, usize) {
        let h = self.hybrid.as_ref().expect("a Qwen3.5 config");
        (h.linear_num_heads, h.linear_key_head_dim, h.linear_value_head_dim, h.linear_conv_kernel_dim)
    }

    /// A DeltaNet's key heads (as many as its value heads unless the config says fewer).
    pub fn delta_key_heads(&self) -> usize {
        let h = self.hybrid.as_ref().expect("a Qwen3.5 config");
        h.linear_num_key_heads.unwrap_or(h.linear_num_heads)
    }

    pub fn n_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Parameters in one FFN neuron (one row of gate & up, one column of down).
    pub fn params_per_neuron(&self) -> usize {
        3 * self.hidden_size
    }

    /// Parameters removed with one query head (its q rows and o columns; k/v are shared under GQA).
    pub fn params_per_head(&self) -> usize {
        2 * self.head_dim() * self.hidden_size
    }

    pub fn params_per_layer(&self) -> usize {
        let (h, hd) = (self.hidden_size, self.head_dim());
        let attn = 2 * h * self.num_attention_heads * hd + 2 * h * self.n_kv_heads() * hd;
        let gate = if self.attn_gate { self.num_attention_heads * h } else { 0 };
        attn + gate + 3 * h * self.intermediate_size + 2 * h
    }

    pub fn total_params(&self) -> usize {
        let embed = self.vocab_size * self.hidden_size;
        let head = if self.tie_word_embeddings { 0 } else { embed };
        let ngram = self.ngram_buckets.unwrap_or(0) * self.hidden_size;
        embed + head + ngram + self.num_hidden_layers * self.params_per_layer() + self.hidden_size + self.stream_params()
    }
}

/// Per-layer masks applied during the forward pass. `None` means "keep everything".
#[derive(Clone)]
pub struct Masks {
    pub ffn: Vec<Option<Tensor>>,
    pub heads: Vec<Option<Tensor>>,
    pub skip: Vec<bool>,
    /// Added layers switched off, indexed like `Model::added`; missing entries count as on.
    pub added_off: Vec<bool>,
    /// Replacement down_proj weights `[hidden, intermediate]` per layer, e.g. from `merge`.
    pub down: Vec<Option<Tensor>>,
    /// Linear stand-ins `[hidden, hidden + 2]` that replace a layer's whole FFN, from `linearize`: the
    /// first `hidden` columns map the FFN's normed input, then a bias column, then a fixed output for the
    /// first position. Many layers write a huge, nearly constant vector at position 0 (an "attention sink")
    /// that no linear map of the input reproduces, so it is stored as is.
    pub ffn_linear: Vec<Option<Tensor>>,
    /// Replacement attention weights per layer, from `attn`.
    pub attn: Vec<Option<AttnWeights>>,
    /// Replacement post-attention norm and FFN weights per layer, e.g. another layer's, from `depth`.
    pub mlp: Vec<Option<MlpWeights>>,
    /// Low-rank updates per layer, from a package (`pack`).
    pub lora: Vec<Option<LayerLora>>,
    /// Product-key memories added to the FFN's output per layer, from a package (`memory`).
    pub memory: Vec<Option<crate::memory::Memory>>,
    /// Vectors added to the FFN's output per layer, broadcast to `[b, t, hidden]` (e.g. a fact edit being worked
    /// out, `factmem`).
    pub ffn_add: Vec<Option<Tensor>>,
    /// Fact books per layer, from a package (`memory::FactBook`).
    pub facts: Vec<Option<crate::memory::FactBook>>,
}

/// A low-rank update to one weight matrix, `W + scale·B·A` as LoRA adds it: `a` `[rank, in]`, `b` `[out, rank]`.
#[derive(Clone)]
pub struct Lora {
    pub a: Tensor,
    pub b: Tensor,
    pub scale: f64,
}

impl Lora {
    /// `y`, the matrix's own output for `x`, plus the update's.
    fn add(&self, x: &Tensor, y: Tensor) -> Result<Tensor> {
        let d = Linear::new(self.b.clone(), None).forward(&Linear::new(self.a.clone(), None).forward(x)?)?;
        y + (d * self.scale)?
    }
}

/// The LoRA updates of one layer's matrices.
#[derive(Clone, Default)]
pub struct LayerLora {
    pub q: Option<Lora>,
    pub k: Option<Lora>,
    pub v: Option<Lora>,
    pub o: Option<Lora>,
    pub gate: Option<Lora>,
    pub up: Option<Lora>,
    pub down: Option<Lora>,
    /// A Qwen3.5 DeltaNet's query-key-value, z and output projections.
    pub qkv: Option<Lora>,
    pub z: Option<Lora>,
    pub out: Option<Lora>,
    /// A Qwen3.5 attention layer's output gate (`gate_proj`).
    pub g: Option<Lora>,
}

impl LayerLora {
    /// The update of the matrix a package calls `name` (see `pack`), or None for a name it doesn't use.
    pub fn slot_mut(&mut self, name: &str) -> Option<&mut Option<Lora>> {
        Some(match name {
            "q" => &mut self.q,
            "k" => &mut self.k,
            "v" => &mut self.v,
            "o" => &mut self.o,
            "gate" => &mut self.gate,
            "up" => &mut self.up,
            "down" => &mut self.down,
            "qkv" => &mut self.qkv,
            "z" => &mut self.z,
            "out" => &mut self.out,
            "g" => &mut self.g,
            _ => return None,
        })
    }

    /// Every update, with its name.
    pub fn named(&self) -> [(&'static str, &Option<Lora>); 11] {
        [
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("o", &self.o),
            ("gate", &self.gate),
            ("up", &self.up),
            ("down", &self.down),
            ("qkv", &self.qkv),
            ("z", &self.z),
            ("out", &self.out),
            ("g", &self.g),
        ]
    }
}

/// `l` applied to `x`, with `lora`'s update if there is one.
pub(crate) fn lin(l: &Linear, x: &Tensor, lora: Option<&Lora>) -> Result<Tensor> {
    let y = l.forward(x)?;
    match lora {
        Some(u) => u.add(x, y),
        None => Ok(y),
    }
}

/// Post-attention norm gain `[hidden]` and gate/up/down weights `[out, in]` as stored by Hugging Face.
#[derive(Clone)]
pub struct MlpWeights {
    pub ln2: Tensor,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

/// q/k/v/o weights `[out, in]` as stored by Hugging Face.
#[derive(Clone)]
pub struct AttnWeights {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
}

impl Masks {
    pub fn none(n_layers: usize) -> Self {
        Self { ffn: vec![None; n_layers], heads: vec![None; n_layers], skip: vec![false; n_layers], added_off: Vec::new(), down: vec![None; n_layers], ffn_linear: vec![None; n_layers], attn: vec![None; n_layers], mlp: vec![None; n_layers], lora: vec![None; n_layers], memory: vec![None; n_layers], ffn_add: vec![None; n_layers], facts: vec![None; n_layers] }
    }
}

/// Running sums of activation statistics for one layer, accumulated over all calibration tokens.
#[derive(Clone)]
pub struct LayerStats {
    pub ffn_abs_sum: Vec<f64>,
    pub ffn_sq_sum: Vec<f64>,
    pub ffn_max: Vec<f32>,
    pub head_sq_sum: Vec<f64>,
    /// Sum over tokens of 1 - cos(h_in, h_out): the "Block Influence" metric from ShortGPT.
    pub bi_sum: f64,
    pub tokens: usize,
    /// Sum over tokens of `actᵀ·act` `[intermediate, intermediate]`, kept only after `with_gram`.
    pub gram: Option<Tensor>,
    gram_on: bool,
    /// FFN input/output moments for fitting a linear stand-in, kept only after `with_linear`. Positions
    /// after the first: with x the normed FFN input plus a constant 1 and y the FFN output, Σ xᵀx
    /// `[hidden+1, hidden+1]`, Σ yᵀx `[hidden, hidden+1]` and Σ |y|². Then Σ y at position 0, and its count.
    pub lin: Option<LinMoments>,
    lin_on: bool,
    /// Attention moments, kept only after `with_attn`: Σ xxᵀ of the normed attention input `[hidden, hidden]`
    /// and Σ zzᵀ of the concatenated head outputs before o_proj `[heads·head_dim, heads·head_dim]`.
    pub attn: Option<(Tensor, Tensor)>,
    attn_on: bool,
    /// The last window's FFN input before its norm, neuron activations and FFN output, each `[b, t, ·]`,
    /// kept only after `with_capture` and replaced on every forward pass.
    pub captured: Option<(Tensor, Tensor, Tensor)>,
    capture_on: bool,
}

#[derive(Clone)]
pub struct LinMoments {
    pub xx: Tensor,
    pub yx: Tensor,
    pub yy: f64,
    pub first_sum: Tensor,
    pub first_n: usize,
}

/// What one layer's forward pass produced.
struct LayerOut {
    /// Residual stream after the layer.
    h: Tensor,
    /// Per-head outputs before o_proj.
    heads: Tensor,
    /// FFN activations fed into down_proj.
    act: Tensor,
    /// Attention input (after the norm).
    attn_in: Tensor,
    /// FFN input before and after the norm, and output.
    ffn_pre: Tensor,
    ffn_in: Tensor,
    ffn_out: Tensor,
}

impl LayerStats {
    pub fn new(cfg: &Config) -> Self {
        Self {
            ffn_abs_sum: vec![0.0; cfg.intermediate_size],
            ffn_sq_sum: vec![0.0; cfg.intermediate_size],
            ffn_max: vec![0.0; cfg.intermediate_size],
            head_sq_sum: vec![0.0; cfg.num_attention_heads],
            bi_sum: 0.0,
            tokens: 0,
            gram: None,
            gram_on: false,
            lin: None,
            lin_on: false,
            attn: None,
            attn_on: false,
            captured: None,
            capture_on: false,
        }
    }

    /// Also accumulate the attention input and head-output moments, used by `attn`.
    pub fn with_attn(mut self) -> Self {
        self.attn_on = true;
        self
    }

    /// Also accumulate the FFN's input/output moments, used by `linearize`.
    pub fn with_linear(mut self) -> Self {
        self.lin_on = true;
        self
    }

    /// Also keep the last window's FFN inputs, activations and outputs, used by `depth`.
    pub fn with_capture(mut self) -> Self {
        self.capture_on = true;
        self
    }

    /// Also accumulate the FFN activation Gram matrix (how every pair of neurons co-fires), used by `merge`.
    pub fn with_gram(mut self) -> Self {
        self.gram_on = true;
        self
    }

    fn record(&mut self, h_in: &Tensor, out: &LayerOut) -> Result<()> {
        // act: [b, t, intermediate]; heads: [b, n_heads, t, head_dim]
        let (h_out, heads) = (&out.h, &out.heads);
        if self.capture_on {
            self.captured = Some((out.ffn_pre.clone(), out.act.clone(), out.ffn_out.clone()));
        }
        let act = out.act.to_dtype(DType::F32)?.flatten_to(1)?;
        if self.attn_on {
            let x = out.attn_in.to_dtype(DType::F32)?.flatten_to(1)?;
            let (b, nh, t, hd) = out.heads.dims4()?;
            let z = out.heads.to_dtype(DType::F32)?.transpose(1, 2)?.reshape((b * t, nh * hd))?;
            let (xx, zz) = (x.t()?.contiguous()?.matmul(&x)?, z.t()?.contiguous()?.matmul(&z)?);
            self.attn = Some(match self.attn.take() {
                Some((a, c)) => ((a + xx)?, (c + zz)?),
                None => (xx, zz),
            });
        }
        let t = out.ffn_in.dim(1)?;
        if self.lin_on && t > 1 {
            let (x_all, y_all) = (out.ffn_in.to_dtype(DType::F32)?, out.ffn_out.to_dtype(DType::F32)?);
            let first = y_all.narrow(1, 0, 1)?.flatten_to(1)?;
            let x = x_all.narrow(1, 1, t - 1)?.flatten_to(1)?;
            let y = y_all.narrow(1, 1, t - 1)?.flatten_to(1)?;
            let x = Tensor::cat(&[&x, &Tensor::ones((x.dim(0)?, 1), DType::F32, x.device())?], 1)?;
            let m = LinMoments {
                xx: x.t()?.contiguous()?.matmul(&x)?,
                yx: y.t()?.contiguous()?.matmul(&x)?,
                yy: y.sqr()?.sum_all()?.to_scalar::<f32>()? as f64,
                first_sum: first.sum(0)?,
                first_n: first.dim(0)?,
            };
            self.lin = Some(match self.lin.take() {
                Some(a) => LinMoments {
                    xx: (a.xx + m.xx)?,
                    yx: (a.yx + m.yx)?,
                    yy: a.yy + m.yy,
                    first_sum: (a.first_sum + m.first_sum)?,
                    first_n: a.first_n + m.first_n,
                },
                None => m,
            });
        }
        if self.gram_on {
            let g = act.t()?.contiguous()?.matmul(&act)?;
            self.gram = Some(match self.gram.take() {
                Some(acc) => (acc + g)?,
                None => g,
            });
        }
        let abs = act.abs()?;
        add_into(&mut self.ffn_abs_sum, &abs.sum(0)?.to_vec1::<f32>()?);
        add_into(&mut self.ffn_sq_sum, &act.sqr()?.sum(0)?.to_vec1::<f32>()?);
        for (m, v) in self.ffn_max.iter_mut().zip(abs.max(0)?.to_vec1::<f32>()?) {
            *m = m.max(v);
        }
        let heads = heads.to_dtype(DType::F32)?;
        add_into(&mut self.head_sq_sum, &heads.sqr()?.sum((0, 2, 3))?.to_vec1::<f32>()?);

        let (h_in, h_out) = (h_in.to_dtype(DType::F32)?, h_out.to_dtype(DType::F32)?);
        let dot = (&h_in * &h_out)?.sum(D::Minus1)?;
        let norms = (h_in.sqr()?.sum(D::Minus1)?.sqrt()? * h_out.sqr()?.sum(D::Minus1)?.sqrt()?)?;
        let cos = (dot / norms)?;
        self.bi_sum += cos.affine(-1.0, 1.0)?.sum_all()?.to_scalar::<f32>()? as f64;
        self.tokens += act.dim(0)?;
        Ok(())
    }
}

fn add_into(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += *x as f64;
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    /// Per-head output gates (`Config::attn_gate`).
    g: Option<Linear>,
    /// Per-head query and key norms (`Config::qk_norm`).
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    /// Qwen3.5's output gate: each head's output times sigmoid of its own rows `[heads · head_dim, hidden]`.
    out_gate: Option<Linear>,
    /// Dimensions of each head the rotation turns (the first ones; the rest pass as they are).
    rotary: usize,
    eps: f64,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
}

impl Attention {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (h, hd, nh, nkv) = (cfg.hidden_size, cfg.head_dim(), cfg.num_attention_heads, cfg.n_kv_heads());
        Ok(Self {
            q: proj(h, nh * hd, vb.pp("q_proj"))?,
            k: proj(h, nkv * hd, vb.pp("k_proj"))?,
            v: proj(h, nkv * hd, vb.pp("v_proj"))?,
            o: proj(nh * hd, h, vb.pp("o_proj"))?,
            g: if cfg.attn_gate { Some(linear_no_bias(h, nh, vb.pp("g_proj"))?) } else { None },
            qk_norm: if cfg.qk_norm {
                Some((rms_norm(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?, rms_norm(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?))
            } else {
                None
            },
            out_gate: if cfg.hybrid.is_some() { Some(proj(h, nh * hd, vb.pp("gate_proj"))?) } else { None },
            rotary: cfg.rotary(),
            eps: cfg.rms_norm_eps,
            n_heads: nh,
            n_kv: nkv,
            hd,
        })
    }

    /// Returns (attention output, per-head outputs before o_proj).
    /// `grad` swaps the fused kernels for plain tensor ops that support backprop.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        head_mask: Option<&Tensor>,
        weights: Option<&AttnWeights>,
        lora: Option<&LayerLora>,
        cache: Option<&mut KvSlot>,
        grad: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let swap = |w: fn(&AttnWeights) -> &Tensor| weights.map(|a| Linear::new(w(a).clone(), None));
        let (sq, sk, sv, so) = (swap(|a| &a.q), swap(|a| &a.k), swap(|a| &a.v), swap(|a| &a.o));
        let (q_proj, k_proj, v_proj, o_proj) =
            (sq.as_ref().unwrap_or(&self.q), sk.as_ref().unwrap_or(&self.k), sv.as_ref().unwrap_or(&self.v), so.as_ref().unwrap_or(&self.o));
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.hd))?.transpose(1, 2)?.contiguous();
        let up = |f: fn(&LayerLora) -> &Option<Lora>| lora.and_then(|l| f(l).as_ref());
        let (mut q, mut k) = (split(lin(q_proj, x, up(|l| &l.q))?, self.n_heads)?, split(lin(k_proj, x, up(|l| &l.k))?, self.n_kv)?);
        if let Some((qn, kn)) = &self.qk_norm {
            (q, k) = (norm(qn, &q, self.eps, grad)?, norm(kn, &k, self.eps, grad)?);
        }
        let turn = |y: &Tensor| -> Result<Tensor> {
            if self.rotary == self.hd {
                return rope(y, cos, sin, grad);
            }
            let r = rope(&y.narrow(3, 0, self.rotary)?.contiguous()?, cos, sin, grad)?;
            Tensor::cat(&[&r, &y.narrow(3, self.rotary, self.hd - self.rotary)?], 3)?.contiguous()
        };
        let (q, k) = (turn(&q)?, turn(&k)?);
        let v = split(lin(v_proj, x, up(|l| &l.v))?, self.n_kv)?;
        let mut y = attend(&q, k, v, None, mask, cache, grad)?;
        if let Some(g) = &self.out_gate {
            y = (y * candle_nn::ops::sigmoid(&split(lin(g, x, up(|l| &l.g))?, self.n_heads)?)?)?;
        }
        if let Some(g) = &self.g {
            // [b, t, heads] -> [b, heads, t, 1]
            let gate = candle_nn::ops::sigmoid(&g.forward(x)?)?.transpose(1, 2)?.unsqueeze(3)?;
            y = y.broadcast_mul(&gate)?;
        }
        if let Some(m) = head_mask {
            y = y.broadcast_mul(&m.reshape((1, self.n_heads, 1, 1))?)?;
        }
        let out = y.transpose(1, 2)?.reshape((b, t, self.n_heads * self.hd))?;
        Ok((lin(o_proj, &out, up(|l| &l.o))?, y))
    }
}

/// Keys and values (after rotation, before sharing out to query heads) of the positions seen so far in one layer.
pub type KvSlot = Option<KvBuf>;

/// Preallocated key and value buffers `[b, kv_heads, capacity, head_dim]`, of which the first `len` positions are
/// filled. New positions are written in place, and capacity doubles when it runs out, so a step costs the same
/// however long the text is.
#[derive(Clone)]
pub struct KvBuf {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl KvBuf {
    /// Adds `k`/`v` `[b, kv_heads, t, head_dim]` and returns views of everything so far.
    fn append(slot: &mut KvSlot, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, h, t, d) = k.dims4()?;
        let need = slot.as_ref().map_or(0, |s| s.len) + t;
        let cap = slot.as_ref().map_or(0, |s| s.k.dim(2).unwrap_or(0));
        if need > cap {
            let new_cap = need.max(2 * cap).max(64);
            let (nk, nv) = (Tensor::zeros((b, h, new_cap, d), k.dtype(), k.device())?, Tensor::zeros((b, h, new_cap, d), v.dtype(), v.device())?);
            if let Some(old) = slot.as_ref().filter(|s| s.len > 0) {
                nk.slice_set(&old.k.narrow(2, 0, old.len)?.contiguous()?, 2, 0)?;
                nv.slice_set(&old.v.narrow(2, 0, old.len)?.contiguous()?, 2, 0)?;
            }
            let len = slot.as_ref().map_or(0, |s| s.len);
            *slot = Some(KvBuf { k: nk, v: nv, len });
        }
        let buf = slot.as_mut().unwrap();
        buf.k.slice_set(&k.contiguous()?, 2, buf.len)?;
        buf.v.slice_set(&v.contiguous()?, 2, buf.len)?;
        buf.len += t;
        Ok((buf.k.narrow(2, 0, buf.len)?, buf.v.narrow(2, 0, buf.len)?))
    }

    /// `append` by concatenation (new tensors, so gradients flow through them), for a training step after context.
    fn join(slot: &mut KvSlot, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (k, v) = match slot.as_ref().filter(|s| s.len > 0) {
            Some(old) => (Tensor::cat(&[&old.k.narrow(2, 0, old.len)?, k], 2)?, Tensor::cat(&[&old.v.narrow(2, 0, old.len)?, v], 2)?),
            None => (k.clone(), v.clone()),
        };
        *slot = Some(KvBuf { len: k.dim(2)?, k: k.clone(), v: v.clone() });
        Ok((k, v))
    }
}

/// Keys and values of earlier positions for every layer, so generation only has to run each new token.
#[derive(Default, Clone)]
pub struct KvCache {
    slots: Vec<KvSlot>,
    /// Positions already processed.
    pub len: usize,
    /// The last model ids of each row, oldest first, for a model with n-gram input embeddings.
    tail: Vec<Vec<u32>>,
    /// For a batch of left-padded prompts: `[b, 1, 1, prompt length]`, a large negative number at each row's
    /// padding and 0 elsewhere, in the model's dtype (see [`KvCache::padded`]). Positions after it are never padding.
    pub pad: Option<Tensor>,
    /// A Qwen3.5 model's DeltaNet states, by layer (attention layers' stay empty).
    delta: Vec<Option<crate::hybrid::DeltaState>>,
}

impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// A cache for prompts left-padded to one length, `pads[i]` positions of padding at the start of row `i`: no
    /// position attends to them. Rotary embeddings are relative, so a row's shifted positions don't matter. The
    /// padding is masked with a finite number, so padded positions themselves (which see only padding) stay finite.
    pub fn padded(pads: &[usize], len: usize, dtype: DType, device: &Device) -> Result<Self> {
        let m: Vec<f32> = pads.iter().flat_map(|&p| (0..len).map(move |j| if j < p { -1e30 } else { 0.0 })).collect();
        let pad = Tensor::from_vec(m, (pads.len(), 1, 1, len), device)?.to_dtype(dtype)?;
        Ok(Self { pad: Some(pad), ..Self::default() })
    }

    /// Allocates room for `capacity` positions of `b` rows in the first `slots` slots now, so the buffers never grow:
    /// growing copies them into ones twice the size, and a GPU memory pool that keeps every freed size then holds
    /// nearly twice the final cache.
    pub fn reserve(&mut self, slots: usize, b: usize, cfg: &Config, capacity: usize, dtype: DType, device: &Device) -> Result<()> {
        let shape = (b, cfg.n_kv_heads(), capacity, cfg.head_dim());
        // A DeltaNet layer keeps no keys and values.
        for i in (0..slots).filter(|&i| !cfg.is_delta(i)) {
            *self.slot(i) = Some(KvBuf { k: Tensor::zeros(shape, dtype, device)?, v: Tensor::zeros(shape, dtype, device)?, len: 0 });
        }
        Ok(())
    }

    /// Every tensor in the cache let go of the graph that made it: positions read only as context for a training
    /// step (`pack::train`'s --long pieces).
    pub fn detach(&mut self) -> Result<()> {
        for s in self.slots.iter_mut().flatten() {
            (s.k, s.v) = (s.k.narrow(2, 0, s.len)?.detach(), s.v.narrow(2, 0, s.len)?.detach());
        }
        for d in self.delta.iter_mut().flatten() {
            *d = d.detached();
        }
        Ok(())
    }

    /// Layer `l`'s DeltaNet state.
    fn delta_slot(&mut self, l: usize) -> &mut Option<crate::hybrid::DeltaState> {
        if self.delta.len() <= l {
            self.delta.resize(l + 1, None);
        }
        &mut self.delta[l]
    }

    /// Slot `i`, counting layers in the order they run (inserted layers included).
    pub fn slot(&mut self, i: usize) -> &mut KvSlot {
        if self.slots.len() <= i {
            self.slots.resize(i + 1, None);
        }
        &mut self.slots[i]
    }
}

/// Rotary position embedding of `y` `[b, heads, t, hd]` with the `cos`/`sin` rows of its positions.
pub fn rope(y: &Tensor, cos: &Tensor, sin: &Tensor, grad: bool) -> Result<Tensor> {
    if grad { candle_nn::rotary_emb::rope_slow(y, cos, sin) } else { candle_nn::rotary_emb::rope(y, cos, sin) }
}

/// Scaled dot-product attention of `q` `[b, heads, t, hd]` over `k`/`v` `[b, kv_heads, t, hd]` (already
/// rotated), returning the per-head outputs `[b, heads, t, hd]`. With a cache, the cached earlier positions
/// are attended to as well and the new keys and values are added to it. `kv_map` gives each query head's
/// key/value head; without it, query heads share kv heads in equal consecutive groups (GQA).
pub fn attend(
    q: &Tensor,
    k: Tensor,
    v: Tensor,
    kv_map: Option<&Tensor>,
    mask: Option<&Tensor>,
    cache: Option<&mut KvSlot>,
    grad: bool,
) -> Result<Tensor> {
    let (k, v) = match cache {
        // Training after cached context (`pack::train`'s --long pieces): the new keys and values are joined to the
        // cached ones by concatenation, which carries their gradient (written into the buffer in place, it wouldn't).
        Some(slot) if grad => KvBuf::join(slot, &k, &v)?,
        Some(slot) => KvBuf::append(slot, &k, &v)?,
        None => (k, v),
    };
    let (b, n_heads, t, hd) = q.dims4()?;
    let (n_kv, len) = (k.dim(1)?, k.dim(2)?);
    let scale = 1.0 / (hd as f64).sqrt();
    match kv_map {
        Some(m) => {
            let (k, v) = (k.contiguous()?.index_select(m, 1)?, v.contiguous()?.index_select(m, 1)?);
            let weights = attention_weights(q, &k, scale, grad, |att| match mask {
                Some(m) => att.broadcast_add(m),
                None => Ok(att),
            })?;
            weights.matmul(&v)
        }
        None => {
            // Query heads sharing a kv head are consecutive, so grouping them as rows of one matrix per kv head
            // attends without copying the keys and values out to every query head.
            let rep = n_heads / n_kv;
            let qg = q.reshape((b, n_kv, rep * t, hd))?;
            let weights = attention_weights(&qg, &k, scale, grad, |att| match mask {
                // A per-row mask `[b, 1, t, len]` needs a dimension for the query heads in each group.
                Some(m) if m.rank() == 4 => att.reshape((b, n_kv, rep, t, len))?.broadcast_add(&m.unsqueeze(1)?)?.reshape((b, n_kv, rep * t, len)),
                Some(m) => att.reshape((b, n_kv, rep, t, len))?.broadcast_add(m)?.reshape((b, n_kv, rep * t, len)),
                None => Ok(att),
            })?;
            weights.matmul(&v)?.reshape((b, n_heads, t, hd))
        }
    }
}

/// `softmax(mask(q·kᵀ × scale))` over the last dimension. When training, it's worked out outside the graph and
/// joined to it as one step with its own backward ([`AttentionWeights`]), so backward keeps only the weights:
/// built from separate operations, it kept about six score-sized tensors per layer.
fn attention_weights(q: &Tensor, k: &Tensor, scale: f64, grad: bool, mask: impl Fn(Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let weights = |q: &Tensor, k: &Tensor| candle_nn::ops::softmax_last_dim(&mask((q.matmul(&k.t()?)? * scale)?)?);
    if !grad || !(q.track_op() || k.track_op()) {
        return weights(q, k);
    }
    let w = weights(&q.detach(), &k.detach())?;
    q.apply_op3(k, &w, AttentionWeights { scale })
}

/// Hands on attention weights `w` worked out from `q` and `k` (its third input), and backpropagates through
/// them: with `g` the gradient of `w`, the scores get `s = w ⊙ (g − Σ g ⊙ w) × scale`, then `q` gets `s·k` and
/// `k` gets `sᵀ·q`. Masked places have zero weight, so they get no gradient.
struct AttentionWeights {
    scale: f64,
}

impl candle_core::CustomOp3 for AttentionWeights {
    fn name(&self) -> &'static str {
        "attention-weights"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        w: &candle_core::CpuStorage,
        l: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        Ok((w.try_clone(l)?, whole(l)?))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        _: &candle_core::CudaStorage,
        _: &candle_core::Layout,
        _: &candle_core::CudaStorage,
        _: &candle_core::Layout,
        w: &candle_core::CudaStorage,
        l: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        Ok((w.try_clone(l)?, whole(l)?))
    }

    fn bwd(&self, q: &Tensor, k: &Tensor, _: &Tensor, w: &Tensor, g: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let s = (g.broadcast_sub(&(g * w)?.sum_keepdim(D::Minus1)?)? * w)?;
        let s = (s * self.scale)?;
        Ok((Some(s.matmul(k)?), Some(s.t()?.matmul(q)?), None))
    }
}

/// The shape of a fresh tensor's storage, which a copy of the storage keeps.
fn whole(l: &candle_core::Layout) -> Result<candle_core::Shape> {
    if !l.is_contiguous() || l.start_offset() != 0 {
        candle_core::bail!("attention weights: expected a fresh tensor");
    }
    Ok(l.shape().clone())
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            gate: proj(h, i, vb.pp("gate_proj"))?,
            up: proj(h, i, vb.pp("up_proj"))?,
            down: proj(i, h, vb.pp("down_proj"))?,
        })
    }

    /// Returns (mlp output, neuron activations fed into down_proj). `down` replaces the down_proj weight.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>, down: Option<&Tensor>, lora: Option<&LayerLora>) -> Result<(Tensor, Tensor)> {
        let up = |f: fn(&LayerLora) -> &Option<Lora>| lora.and_then(|l| f(l).as_ref());
        let mut act = (lin(&self.gate, x, up(|l| &l.gate))?.silu()? * lin(&self.up, x, up(|l| &l.up))?)?;
        if let Some(m) = mask {
            act = act.broadcast_mul(m)?;
        }
        let out = match down {
            Some(w) => lin(&Linear::new(w.clone(), None), &act, up(|l| &l.down))?,
            None => lin(&self.down, &act, up(|l| &l.down))?,
        };
        Ok((out, act))
    }
}

pub struct LayerWeights {
    pub ln1: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub ln2: Tensor,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    /// Per-head attention output gates `[heads, hidden]`, for a model with `attn_gate`.
    pub g: Option<Tensor>,
    /// Query and key norm weights `[head_dim]` each, for a model with `qk_norm`.
    pub qk_norm: Option<(Tensor, Tensor)>,
}

impl LayerWeights {
    /// Each tensor with its name under `model.layers.N.` in a Hugging Face checkpoint.
    fn named(&self) -> Vec<(&'static str, &Tensor)> {
        let mut v = vec![
            ("input_layernorm.weight", &self.ln1),
            ("self_attn.q_proj.weight", &self.q),
            ("self_attn.k_proj.weight", &self.k),
            ("self_attn.v_proj.weight", &self.v),
            ("self_attn.o_proj.weight", &self.o),
            ("post_attention_layernorm.weight", &self.ln2),
            ("mlp.gate_proj.weight", &self.gate),
            ("mlp.up_proj.weight", &self.up),
            ("mlp.down_proj.weight", &self.down),
        ];
        v.extend(self.g.as_ref().map(|g| ("self_attn.g_proj.weight", g)));
        if let Some((q, k)) = &self.qk_norm {
            v.extend([("self_attn.q_norm.weight", q), ("self_attn.k_norm.weight", k)]);
        }
        v
    }

    fn map(&self, mut f: impl FnMut(&str, &Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            ln1: f("input_layernorm.weight", &self.ln1)?,
            q: f("self_attn.q_proj.weight", &self.q)?,
            k: f("self_attn.k_proj.weight", &self.k)?,
            v: f("self_attn.v_proj.weight", &self.v)?,
            o: f("self_attn.o_proj.weight", &self.o)?,
            ln2: f("post_attention_layernorm.weight", &self.ln2)?,
            gate: f("mlp.gate_proj.weight", &self.gate)?,
            up: f("mlp.up_proj.weight", &self.up)?,
            down: f("mlp.down_proj.weight", &self.down)?,
            g: self.g.as_ref().map(|g| f("self_attn.g_proj.weight", g)).transpose()?,
            qk_norm: match &self.qk_norm {
                Some((q, k)) => Some((f("self_attn.q_norm.weight", q)?, f("self_attn.k_norm.weight", k)?)),
                None => None,
            },
        })
    }
}

struct Layer {
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
    eps: f64,
}

impl Layer {
    fn from_weights(cfg: &Config, w: LayerWeights) -> Self {
        Self {
            attn: Attention {
                q: Linear::new(w.q, None),
                k: Linear::new(w.k, None),
                v: Linear::new(w.v, None),
                o: Linear::new(w.o, None),
                g: w.g.map(|g| Linear::new(g, None)),
                qk_norm: w.qk_norm.map(|(q, k)| (RmsNorm::new(q, cfg.rms_norm_eps), RmsNorm::new(k, cfg.rms_norm_eps))),
                out_gate: None,
                rotary: cfg.rotary(),
                eps: cfg.rms_norm_eps,
                n_heads: cfg.num_attention_heads,
                n_kv: cfg.n_kv_heads(),
                hd: cfg.head_dim(),
            },
            mlp: Mlp { gate: Linear::new(w.gate, None), up: Linear::new(w.up, None), down: Linear::new(w.down, None) },
            ln1: RmsNorm::new(w.ln1, cfg.rms_norm_eps),
            ln2: RmsNorm::new(w.ln2, cfg.rms_norm_eps),
            eps: cfg.rms_norm_eps,
        }
    }

    fn weights(&self) -> LayerWeights {
        LayerWeights {
            ln1: self.ln1.weight().clone(),
            q: self.attn.q.weight().clone(),
            k: self.attn.k.weight().clone(),
            v: self.attn.v.weight().clone(),
            o: self.attn.o.weight().clone(),
            ln2: self.ln2.weight().clone(),
            gate: self.mlp.gate.weight().clone(),
            up: self.mlp.up.weight().clone(),
            down: self.mlp.down.weight().clone(),
            g: self.attn.g.as_ref().map(|g| g.weight().clone()),
            qk_norm: self.attn.qk_norm.as_ref().map(|(q, k)| (q.weight().clone(), k.weight().clone())),
        }
    }

    /// One layer with the masks and replacements in `masks` for layer `i` applied. `offset` is the position
    /// of the first token in `h` (non-zero only when earlier positions are in `cache`).
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        masks: Option<(&Masks, usize)>,
        offset: usize,
        cache: Option<&mut KvSlot>,
        grad: bool,
    ) -> Result<LayerOut> {
        let pick = |v: fn(&Masks) -> &Vec<Option<Tensor>>| masks.and_then(|(m, i)| v(m)[i].as_ref());
        let attn_in = norm(&self.ln1, h, self.eps, grad)?;
        let weights = masks.and_then(|(m, i)| m.attn[i].as_ref());
        let lora = masks.and_then(|(m, i)| m.lora.get(i)?.as_ref());
        let (a, heads) = self.attn.forward(&attn_in, cos, sin, mask, pick(|m| &m.heads), weights, lora, cache, grad)?;
        let h1 = (h + a)?;
        let swap = masks.and_then(|(m, i)| m.mlp[i].as_ref());
        let x = match swap {
            Some(w) => norm(&RmsNorm::new(w.ln2.clone(), self.eps), &h1, self.eps, grad)?,
            None => norm(&self.ln2, &h1, self.eps, grad)?,
        };
        let (m, act) = match pick(|m| &m.ffn_linear) {
            Some(w) => {
                let hid = w.dim(0)?;
                let lin = Linear::new(w.narrow(1, 0, hid)?.contiguous()?, Some(w.narrow(1, hid, 1)?.squeeze(1)?.contiguous()?));
                let first = w.narrow(1, hid + 1, 1)?.squeeze(1)?;
                let m = linear_ffn(&x, offset, |x| lin.forward(x), &first)?;
                // There are no neuron activations; the output stands in so statistics still have a tensor.
                (m.clone(), m)
            }
            None => match swap {
                Some(w) => {
                    let mlp = Mlp { gate: Linear::new(w.gate.clone(), None), up: Linear::new(w.up.clone(), None), down: Linear::new(w.down.clone(), None) };
                    mlp.forward(&x, pick(|m| &m.ffn), pick(|m| &m.down), lora)?
                }
                None => self.mlp.forward(&x, pick(|m| &m.ffn), pick(|m| &m.down), lora)?,
            },
        };
        let m = match masks.and_then(|(ms, i)| ms.memory.get(i)?.as_ref()) {
            Some(mem) => mem.add(&x, &m, Some(&h1))?,
            None => m,
        };
        let m = match masks.and_then(|(ms, i)| ms.facts.get(i)?.as_ref()) {
            Some(f) => f.add(&x, &m)?,
            None => m,
        };
        let m = match pick(|m| &m.ffn_add) {
            Some(a) => m.broadcast_add(&a.to_dtype(m.dtype())?)?,
            None => m,
        };
        Ok(LayerOut { h: (&h1 + &m)?, heads, act, attn_in, ffn_pre: h1, ffn_in: x, ffn_out: m })
    }

    /// Layer `i` on the addressable stream `h` `[b, t, slots, hidden]` (see `Stream`), with its head and neuron
    /// masks and replaced weights applied. Returns the stream after it.
    #[allow(clippy::too_many_arguments)]
    fn forward_slots(&self, h: &Tensor, st: &Stream, i: usize, cos: &Tensor, sin: &Tensor, mask: Option<&Tensor>, masks: &Masks, cache: Option<&mut KvSlot>, grad: bool) -> Result<Tensor> {
        let x = norm(&self.ln1, &st.read(h, 2 * i)?, self.eps, grad)?;
        let lora = masks.lora.get(i).and_then(Option::as_ref);
        let (a, _) = self.attn.forward(&x, cos, sin, mask, masks.heads[i].as_ref(), masks.attn[i].as_ref(), lora, cache, grad)?;
        let h = st.write(h, 2 * i, &a)?;
        let x = norm(&self.ln2, &st.read(&h, 2 * i + 1)?, self.eps, grad)?;
        let (mut m, _) = self.mlp.forward(&x, masks.ffn[i].as_ref(), masks.down[i].as_ref(), lora)?;
        if let Some(mem) = masks.memory.get(i).and_then(Option::as_ref) {
            m = mem.add(&x, &m, None)?;
        }
        if let Some(f) = masks.facts.get(i).and_then(Option::as_ref) {
            m = f.add(&x, &m)?;
        }
        st.write(&h, 2 * i + 1, &m)
    }
}

/// A linear FFN stand-in applied to `x` `[b, t, hidden]` whose first token is at position `offset`: position 0
/// gets the stored output `first` `[hidden]`, every other position `lin(x)`.
pub fn linear_ffn(x: &Tensor, offset: usize, lin: impl Fn(&Tensor) -> Result<Tensor>, first: &Tensor) -> Result<Tensor> {
    if offset > 0 {
        return lin(x);
    }
    let (b, t, hid) = x.dims3()?;
    let first = first.reshape((1, 1, hid))?.broadcast_as((b, 1, hid))?.contiguous()?;
    if t > 1 { Tensor::cat(&[&first, &lin(&x.narrow(1, 1, t - 1)?)?], 1) } else { Ok(first) }
}

/// RMSNorm through the fused kernel, or through plain tensor ops when gradients are needed.
fn norm(n: &RmsNorm, x: &Tensor, eps: f64, grad: bool) -> Result<Tensor> {
    if grad { candle_nn::ops::rms_norm_slow(x, n.weight(), eps as f32) } else { n.forward(x) }
}

/// An addressable residual stream: `slots` vectors per token instead of one. Each sub-block (every layer's attention,
/// then its FFN) reads a softmax-weighted mix of the slots and writes its output back spread over them the same way.
/// A slot's weight is the dot product of its RMS-normalised content with the sub-block's learned query (over
/// √hidden), plus a learned bias per slot, so blocks can find slots by what they hold. The token's embedding starts
/// in slot 0 and the others start from learned vectors; the output layer reads the stream through one more query.
/// With one slot this is the usual residual stream.
pub struct Stream {
    /// Starting values of slots 1.. `[slots - 1, hidden]`.
    init: Tensor,
    /// Read queries `[2·layers + 1, hidden]` and per-slot biases `[2·layers + 1, slots]`: two per layer (attention,
    /// then FFN), and the output's last.
    read_q: Tensor,
    read_b: Tensor,
    /// Write queries `[2·layers, hidden]` and biases `[2·layers, slots]`, two per layer.
    write_q: Tensor,
    write_b: Tensor,
    eps: f64,
}

impl Stream {
    fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (s, h, n) = (cfg.slots(), cfg.hidden_size, 2 * cfg.num_hidden_layers);
        Ok(Self {
            init: vb.get((s - 1, h), "init")?,
            read_q: vb.get((n + 1, h), "read_q")?,
            read_b: vb.get((n + 1, s), "read_b")?,
            write_q: vb.get((n, h), "write_q")?,
            write_b: vb.get((n, s), "write_b")?,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Each tensor with its name under `model.stream.`.
    fn named(&self) -> [(&'static str, &Tensor); 5] {
        [("init", &self.init), ("read_q", &self.read_q), ("read_b", &self.read_b), ("write_q", &self.write_q), ("write_b", &self.write_b)]
    }

    fn map(&self, mut f: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self { init: f(&self.init)?, read_q: f(&self.read_q)?, read_b: f(&self.read_b)?, write_q: f(&self.write_q)?, write_b: f(&self.write_b)?, eps: self.eps })
    }

    /// The stream `[b, t, slots, hidden]` at the start: the embeddings `[b, t, hidden]` in slot 0, the starting
    /// values in the others.
    fn start(&self, emb: &Tensor) -> Result<Tensor> {
        let (b, t, h) = emb.dims3()?;
        let rest = self.init.reshape((1, 1, (), h))?.broadcast_as((b, t, self.init.dim(0)?, h))?.contiguous()?;
        Tensor::cat(&[&emb.unsqueeze(2)?, &rest], 2)
    }

    /// Slot weights `[b, t, slots]` of the stream `h` for row `k` of the queries `q` and biases `bias`.
    fn address(&self, h: &Tensor, q: &Tensor, bias: &Tensor, k: usize) -> Result<Tensor> {
        let d = h.dim(3)?;
        let unit = h.broadcast_div(&(h.sqr()?.mean_keepdim(3)? + self.eps)?.sqrt()?)?;
        let score = (unit.broadcast_mul(&q.get(k)?)?.sum(3)? / (d as f64).sqrt())?.broadcast_add(&bias.get(k)?)?;
        candle_nn::ops::softmax(&score, D::Minus1)
    }

    /// What read `k` takes from the stream `h`: `[b, t, hidden]`.
    pub fn read(&self, h: &Tensor, k: usize) -> Result<Tensor> {
        let r = self.address(h, &self.read_q, &self.read_b, k)?;
        h.broadcast_mul(&r.unsqueeze(3)?)?.sum(2)
    }

    /// The stream `h` after write `k` adds `out` `[b, t, hidden]` to it.
    fn write(&self, h: &Tensor, k: usize, out: &Tensor) -> Result<Tensor> {
        let w = self.address(h, &self.write_q, &self.write_b, k)?;
        h + w.unsqueeze(3)?.broadcast_mul(&out.unsqueeze(2)?)?
    }
}

/// The n-gram lengths a model with `ngram_buckets` adds rows for at each token: the bigram and trigram ending at it.
pub const NGRAM_ORDERS: [usize; 2] = [2, 3];

/// Model id standing in for a token before the start of the text in an n-gram.
pub const NGRAM_START: u32 = u32::MAX;

/// The row among `buckets` for the n-gram `ids` (model ids, oldest first): 32-bit FNV-1a over the n-gram's length
/// and then each id's four little-endian bytes.
pub fn ngram_bucket(ids: &[u32], buckets: usize) -> u32 {
    let step = |h: u32, b: u8| (h ^ b as u32).wrapping_mul(0x0100_0193);
    let h = ids.iter().flat_map(|id| id.to_le_bytes()).fold(step(0x811c_9dc5, ids.len() as u8), step);
    h % buckets as u32
}

/// Hashed n-gram input embeddings for `ids` `[b, t]` (model ids) whose rows follow `tail` (each row's earlier ids,
/// oldest first; empty without a cache): for each token, the sum of the `table` rows of the n-grams in `NGRAM_ORDERS`
/// ending at it, `[b, t, hidden]`. Positions before the text read as `NGRAM_START`.
fn ngram_embed(table: &Tensor, ids: &Tensor, tail: &[Vec<u32>]) -> Result<Tensor> {
    let (b, t) = ids.dims2()?;
    let (buckets, h) = table.dims2()?;
    let rows = ids.to_vec2::<u32>()?;
    let mut sum: Option<Tensor> = None;
    for n in NGRAM_ORDERS {
        let mut idx = Vec::with_capacity(b * t);
        for (r, row) in rows.iter().enumerate() {
            let before = tail.get(r).map_or(&[][..], Vec::as_slice);
            let seq: Vec<u32> = std::iter::repeat_n(NGRAM_START, n - 1).chain(before.iter().copied()).chain(row.iter().copied()).collect();
            let at = seq.len() - t;
            idx.extend((at..seq.len()).map(|i| ngram_bucket(&seq[i + 1 - n..=i], buckets)));
        }
        let e = table.index_select(&Tensor::new(idx, table.device())?, 0)?.reshape((b, t, h))?;
        sum = Some(match sum {
            Some(s) => (s + e)?,
            None => e,
        });
    }
    Ok(sum.expect("at least one n-gram order"))
}

/// A layer inserted into the pretrained model, run right after original layer `after`.
pub struct AddedLayer {
    pub after: usize,
    layer: Layer,
}

/// For a model whose vocabulary is a subset of its tokenizer's (a tiny student): maps the tokenizer's ids to
/// the model's own on the way in, and the model's logits back onto the tokenizer's ids on the way out.
#[derive(Clone)]
pub struct VocabMap {
    /// Tokenizer id → model id `[tokenizer vocab]`; tokens the model lacks map to its id 0 (UNK).
    to_model: Tensor,
    /// Added to the mapped logits so the tokens the model lacks share UNK's probability evenly.
    bias: Tensor,
    /// Model id → tokenizer id (`None` for UNK).
    pub tokenizer_ids: Vec<Option<u32>>,
}

pub struct Model {
    embed: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    pub cfg: Config,
    pub device: Device,
    /// Layers inserted after loading (see `insert_layer`), in the order they were added.
    pub added: Vec<AddedLayer>,
    /// Use plain tensor ops that support backprop instead of the fused kernels. Needed for training.
    pub grad: bool,
    /// Set for a model with its own smaller vocabulary: then `forward` takes and returns tokenizer ids.
    pub vocab_map: Option<VocabMap>,
    /// The addressable residual stream, for a model with `stream_slots` above 1.
    pub stream: Option<Stream>,
    /// Hashed n-gram input embeddings `[ngram_buckets, hidden]` (see `ngram_embed`).
    ngram: Option<Tensor>,
    /// A Qwen3.5 model's layers (then `layers` is empty).
    hybrid: Vec<HybridLayer>,
}

/// What mixes a Qwen3.5 layer's positions: gated attention, or a Gated DeltaNet.
enum Mixer {
    Attn(Attention),
    Delta(crate::hybrid::DeltaNet),
}

struct HybridLayer {
    mixer: Mixer,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl Model {
    pub fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let embed = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("model.embed_tokens"))?;
        let hybrid = match &cfg.hybrid {
            None => Vec::new(),
            Some(_) => (0..cfg.num_hidden_layers)
                .map(|i| {
                    let vb = vb.pp(format!("model.layers.{i}"));
                    let mixer = if cfg.is_delta(i) { Mixer::Delta(crate::hybrid::DeltaNet::load(cfg, vb.pp("linear_attn"))?) } else { Mixer::Attn(Attention::load(cfg, vb.pp("self_attn"))?) };
                    Ok(HybridLayer {
                        mixer,
                        mlp: Mlp::load(cfg, vb.pp("mlp"))?,
                        ln1: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
                        ln2: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let layers = (0..cfg.num_hidden_layers)
            .filter(|_| cfg.hybrid.is_none())
            .map(|i| {
                let vb = vb.pp(format!("model.layers.{i}"));
                Ok(Layer {
                    attn: Attention::load(cfg, vb.pp("self_attn"))?,
                    mlp: Mlp::load(cfg, vb.pp("mlp"))?,
                    ln1: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
                    ln2: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
                    eps: cfg.rms_norm_eps,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model.norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };

        let stream = if cfg.slots() > 1 { Some(Stream::load(cfg, vb.pp("model.stream"))?) } else { None };
        let ngram = cfg.ngram_buckets.map(|n| vb.get((n, cfg.hidden_size), "model.ngram_embed.weight")).transpose()?;
        let (cos, sin) = rope_tables(cfg, vb.dtype(), &device)?;
        Ok(Self {
            embed,
            layers,
            norm,
            lm_head,
            cos,
            sin,
            cfg: cfg.clone(),
            device,
            added: Vec::new(),
            grad: false,
            vocab_map: None,
            stream,
            ngram,
            hybrid,
        })
    }

    /// Whether this is a Qwen3.5 model (DeltaNet and gated attention layers), which runs forward, with a cache, and
    /// with packages, but not with the masks and replacements of the compression commands.
    pub fn is_hybrid(&self) -> bool {
        !self.hybrid.is_empty()
    }

    /// The matrices of layer `l` a package's LoRA updates, `(name, [out, in])`, in the package's order (`pack`).
    pub fn lora_shapes(&self, l: usize) -> Result<Vec<(&'static str, (usize, usize))>> {
        let Some(hl) = self.hybrid.get(l) else {
            let w = self.layer_weights(l);
            return [("q", &w.q), ("k", &w.k), ("v", &w.v), ("o", &w.o), ("gate", &w.gate), ("up", &w.up), ("down", &w.down)].into_iter().map(|(n, t)| Ok((n, t.dims2()?))).collect();
        };
        let mut v = Vec::new();
        if let Mixer::Attn(a) = &hl.mixer {
            v.extend([("q", a.q.weight().dims2()?), ("k", a.k.weight().dims2()?), ("v", a.v.weight().dims2()?), ("o", a.o.weight().dims2()?)]);
        }
        v.extend([("gate", hl.mlp.gate.weight().dims2()?), ("up", hl.mlp.up.weight().dims2()?), ("down", hl.mlp.down.weight().dims2()?)]);
        match &hl.mixer {
            Mixer::Delta(d) => v.extend(d.lora_shapes()?),
            Mixer::Attn(a) => v.extend(a.out_gate.as_ref().map(|g| g.weight().dims2()).transpose()?.map(|s| ("g", s))),
        }
        Ok(v)
    }

    /// The Qwen3.5 layers on `h` (the embeddings), with `masks`' LoRA updates, from `offset` (positions in `cache`).
    #[allow(clippy::too_many_arguments)]
    fn forward_hybrid(&self, mut h: Tensor, masks: &Masks, mut cache: Option<&mut KvCache>, offset: usize, cos: &Tensor, sin: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, _) = h.dims3()?;
        // Which positions of a left-padded batch are padding (only prompt positions can be): 0 there, else 1.
        let mut valid = None;
        if let Some(p) = cache.as_ref().and_then(|c| c.pad.as_ref()) {
            let n = p.dim(3)?;
            if offset < n {
                let k = (n - offset).min(t);
                let v = p.narrow(3, offset, k)?.reshape((b, k))?.to_dtype(DType::F32)?.ge(-1.0)?.to_dtype(DType::F32)?;
                let v = if k < t { Tensor::cat(&[&v, &Tensor::ones((b, t - k), DType::F32, &self.device)?], 1)? } else { v };
                if v.min_all()?.to_scalar::<f32>()? < 0.5 {
                    valid = Some(v);
                }
            }
        }
        for i in 0..self.hybrid.len() {
            h = self.hybrid_layer(i, &h, masks, cache.as_deref_mut(), cos, sin, mask, valid.as_ref())?;
        }
        Ok(h)
    }

    /// Qwen3.5 layer `i` on the residual stream `h`, as `forward_hybrid` runs it.
    #[allow(clippy::too_many_arguments)]
    fn hybrid_layer(&self, i: usize, h: &Tensor, masks: &Masks, mut cache: Option<&mut KvCache>, cos: &Tensor, sin: &Tensor, mask: Option<&Tensor>, valid: Option<&Tensor>) -> Result<Tensor> {
        let layer = &self.hybrid[i];
        let eps = self.cfg.rms_norm_eps;
        let lora = masks.lora.get(i).and_then(Option::as_ref);
        let x = norm(&layer.ln1, h, eps, self.grad)?;
        let a = match &layer.mixer {
            Mixer::Attn(at) => at.forward(&x, cos, sin, mask, None, None, lora, cache.as_deref_mut().map(|c| c.slot(i)), self.grad)?.0,
            Mixer::Delta(d) => d.forward(&x, lora, cache.as_deref_mut().map(|c| c.delta_slot(i)), valid)?,
        };
        let h1 = (h + a)?;
        let (m, _) = layer.mlp.forward(&norm(&layer.ln2, &h1, eps, self.grad)?, None, None, lora)?;
        h1 + m
    }

    /// A training step's loss and gradients on a Qwen3.5 model with its layers checkpointed: the forward pass keeps
    /// only each layer's input, and the backward pass runs the layers again one at a time, last first, each given the
    /// gradient of what it put out. A step then holds one layer's intermediates at a time instead of every layer's
    /// (the 2B's DeltaNet layers, twice the 0.8B's width, ran a 24 GB GPU out at 384 tokens), for one more forward
    /// pass of work. `ids` follow the positions in `cache` (context already read and detached, which is left as it
    /// was), as with `forward_cached`; `loss` makes the step's loss from the logits. Set `grad`, as for `forward`.
    /// Returns the loss (detached) and the gradients of `vars` (the package's), and only theirs: each part's backward
    /// pass also works out gradients for the frozen weights it reads, which are let go with the part.
    pub fn backward_checkpointed(&self, ids: &Tensor, masks: &Masks, cache: Option<&KvCache>, vars: &[Var], loss: &mut dyn FnMut(&Tensor) -> Result<Tensor>) -> Result<(Tensor, candle_core::backprop::GradStore)> {
        if !self.is_hybrid() {
            candle_core::bail!("checkpointed training is for Qwen3.5 models");
        }
        if masks.skip.iter().any(|&x| x) || masks.attn.iter().any(Option::is_some) || masks.mlp.iter().any(Option::is_some) || masks.ffn_linear.iter().any(Option::is_some)
            || masks.memory.iter().any(Option::is_some) || masks.facts.iter().any(Option::is_some) || masks.ffn.iter().any(Option::is_some) || masks.heads.iter().any(Option::is_some)
            || !self.added.is_empty()
        {
            candle_core::bail!("a Qwen3.5 model trains with packages' LoRA updates only");
        }
        if cache.is_some_and(|c| c.pad.is_some()) {
            candle_core::bail!("checkpointed training reads no padded batch");
        }
        let t = ids.dim(1)?;
        let offset = cache.map_or(0, |c| c.len);
        if offset + t > self.cfg.max_position_embeddings {
            candle_core::bail!("{} positions is more than the model's {}", offset + t, self.cfg.max_position_embeddings);
        }
        let ids = match &self.vocab_map {
            Some(m) => m.to_model.index_select(&ids.flatten_all()?, 0)?.reshape(ids.shape())?,
            None => ids.clone(),
        };
        let mut h = self.embed.forward(&ids)?.detach();
        let (cos, sin) = (self.cos.narrow(0, offset, t)?, self.sin.narrow(0, offset, t)?);
        let mask = causal_mask(t, offset, h.dtype(), &self.device)?;
        // Each run of a layer reads the context as it was before this step (attention joins its keys and values to
        // a copy, a DeltaNet replaces its state), so the run in the backward pass is the forward pass's.
        let layer = |i: usize, h: &Tensor| -> Result<Tensor> {
            let mut c = cache.cloned();
            self.hybrid_layer(i, h, masks, c.as_mut(), &cos, &sin, mask.as_ref(), None)
        };
        let n = self.hybrid.len();
        let mut inputs = Vec::with_capacity(n);
        for i in 0..n {
            let out = layer(i, &h)?.detach();
            inputs.push(std::mem::replace(&mut h, out));
        }
        let last = Var::from_tensor(&h)?;
        drop(h);
        let mut grads = candle_core::backprop::GradStore::default();
        let mut gather = |part: &mut candle_core::backprop::GradStore| -> Result<()> {
            for v in vars {
                if let Some(g) = part.remove(v.as_tensor()) {
                    let sum = match grads.remove(v.as_tensor()) {
                        Some(before) => (before + g)?,
                        None => g,
                    };
                    grads.insert(v.as_tensor(), sum);
                }
            }
            Ok(())
        };
        let l = loss(&self.head(&norm(&self.norm, last.as_tensor(), self.cfg.rms_norm_eps, self.grad)?)?)?;
        let mut gh = l.backward()?;
        let mut g = gh.remove(last.as_tensor()).ok_or_else(|| candle_core::Error::Msg("no gradient reached the last layer".into()))?;
        gather(&mut gh)?;
        drop(gh);
        for i in (0..n).rev() {
            let x = Var::from_tensor(&inputs.pop().expect("one input a layer"))?;
            // A loss whose gradient with respect to the layer's output is `g`: the layer's share of the step.
            let share = (layer(i, x.as_tensor())?.to_dtype(DType::F32)? * g.to_dtype(DType::F32)?)?.sum_all()?;
            let mut gi = share.backward()?;
            drop(share);
            if i > 0 {
                g = gi.remove(x.as_tensor()).ok_or_else(|| candle_core::Error::Msg(format!("no gradient reached layer {i}'s input")))?;
            }
            gather(&mut gi)?;
        }
        drop(gather);
        Ok((l.detach(), grads))
    }

    /// Full-sequence forward pass returning logits `[b, t, vocab]`.
    /// When `rec` is given, activation statistics are accumulated into it (one entry per layer).
    pub fn forward(&self, ids: &Tensor, masks: &Masks, rec: Option<&mut [LayerStats]>) -> Result<Tensor> {
        self.forward_inner(ids, masks, rec, None, true)
    }

    /// Forward pass over tokens that follow the positions already in `cache`, returning logits for the new
    /// tokens only and adding their keys and values to the cache. Use one cache per mask setting.
    pub fn forward_cached(&self, ids: &Tensor, masks: &Masks, cache: &mut KvCache) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let logits = self.forward_inner(ids, masks, None, Some(cache), true)?;
        cache.len += t;
        Ok(logits)
    }

    /// The final residual stream after the final norm `[b, t, hidden]`: what the output layer reads. For heads other
    /// than the token one (see `tiny::WordHead`).
    pub fn forward_hidden(&self, ids: &Tensor, masks: &Masks) -> Result<Tensor> {
        self.forward_inner(ids, masks, None, None, false)
    }

    /// The residual stream `[b, t, hidden]` after the first `layers` layers (no final norm), for a plain or a Qwen3.5
    /// model without a cache, stream or added layers: what a head trained beside the model reads from its middle.
    pub fn forward_upto(&self, ids: &Tensor, masks: &Masks, layers: usize) -> Result<Tensor> {
        let (_, t) = ids.dims2()?;
        let mapped;
        let ids = match &self.vocab_map {
            Some(m) => {
                mapped = m.to_model.index_select(&ids.flatten_all()?, 0)?.reshape(ids.shape())?;
                &mapped
            }
            None => ids,
        };
        let mut h = self.embed.forward(ids)?;
        let (cos, sin) = (self.cos.narrow(0, 0, t)?, self.sin.narrow(0, 0, t)?);
        let mask = causal_mask(t, 0, h.dtype(), &self.device)?;
        if self.is_hybrid() {
            for i in 0..layers.min(self.hybrid.len()) {
                h = self.hybrid_layer(i, &h, masks, None, &cos, &sin, mask.as_ref(), None)?;
            }
            return Ok(h);
        }
        if self.stream.is_some() || !self.added.is_empty() || self.ngram.is_some() {
            candle_core::bail!("forward_upto: a plain model only");
        }
        for (i, layer) in self.layers.iter().enumerate().take(layers) {
            h = layer.forward(&h, &cos, &sin, mask.as_ref(), Some((masks, i)), 0, None, self.grad)?.h;
        }
        Ok(h)
    }

    fn forward_inner(&self, ids: &Tensor, masks: &Masks, mut rec: Option<&mut [LayerStats]>, mut cache: Option<&mut KvCache>, head: bool) -> Result<Tensor> {
        let (_, t) = ids.dims2()?;
        let offset = cache.as_ref().map_or(0, |c| c.len);
        if offset + t > self.cfg.max_position_embeddings {
            candle_core::bail!("{} positions is more than the model's {}", offset + t, self.cfg.max_position_embeddings);
        }
        let mapped;
        let ids = match &self.vocab_map {
            Some(m) => {
                mapped = m.to_model.index_select(&ids.flatten_all()?, 0)?.reshape(ids.shape())?;
                &mapped
            }
            None => ids,
        };
        let mut h = self.embed.forward(ids)?;
        if let Some(table) = &self.ngram {
            let tail = cache.as_ref().map_or(&[][..], |c| c.tail.as_slice());
            h = (h + ngram_embed(table, ids, tail)?)?;
            if let Some(c) = cache.as_deref_mut() {
                // Keep each row's last few ids for the n-grams of the next tokens.
                let keep = NGRAM_ORDERS.iter().max().copied().unwrap_or(1) - 1;
                let rows = ids.to_vec2::<u32>()?;
                c.tail.resize(rows.len(), Vec::new());
                for (tail, row) in c.tail.iter_mut().zip(rows) {
                    tail.extend(row);
                    let drop = tail.len().saturating_sub(keep);
                    tail.drain(..drop);
                }
            }
        }
        let (cos, sin) = (self.cos.narrow(0, offset, t)?, self.sin.narrow(0, offset, t)?);
        let mut mask = causal_mask(t, offset, h.dtype(), &self.device)?;
        if let Some(p) = cache.as_ref().and_then(|c| c.pad.as_ref()) {
            // Padding mask over every position so far, `[b, 1, t, n]` with the causal one added.
            let (n, (b, _, _, np)) = (offset + t, p.dims4()?);
            let p = if n > np { Tensor::cat(&[p.clone(), Tensor::zeros((b, 1, 1, n - np), p.dtype(), p.device())?], 3)? } else { p.narrow(3, 0, n)? };
            mask = Some(match &mask {
                Some(c) => p.broadcast_add(c)?,
                None => p,
            });
        }
        let mask = mask.as_ref();
        if self.is_hybrid() {
            if rec.is_some() || !self.added.is_empty() || masks.skip.iter().any(|&x| x) || masks.attn.iter().any(Option::is_some) || masks.mlp.iter().any(Option::is_some) || masks.ffn_linear.iter().any(Option::is_some)
                || masks.memory.iter().any(Option::is_some) || masks.facts.iter().any(Option::is_some) || masks.ffn.iter().any(Option::is_some) || masks.heads.iter().any(Option::is_some)
            {
                candle_core::bail!("a Qwen3.5 model runs with packages' LoRA updates only: not profiled, masked, given added layers, memory layers or fact books, or with layers replaced");
            }
            let h = self.forward_hybrid(h, masks, cache, offset, &cos, &sin, mask)?;
            let h = norm(&self.norm, &h, self.cfg.rms_norm_eps, self.grad)?;
            return if head { self.head(&h) } else { Ok(h) };
        }
        // Cache slots count layers in the order they run, repeats and inserted ones included.
        let mut s = 0;
        if let Some(st) = &self.stream {
            if rec.is_some() || !self.added.is_empty() || masks.ffn_linear.iter().any(Option::is_some) || masks.mlp.iter().any(Option::is_some) {
                candle_core::bail!("a model with an addressable stream can't be profiled, given added layers, or have FFNs replaced");
            }
            let mut hs = st.start(&h)?;
            for (i, layer) in self.layers.iter().enumerate() {
                for _ in 0..self.cfg.repeat() {
                    s += 1;
                    if !masks.skip[i] {
                        let c = cache.as_deref_mut().map(|c| c.slot(s - 1));
                        hs = layer.forward_slots(&hs, st, i, &cos, &sin, mask, masks, c, self.grad)?;
                    }
                }
            }
            h = st.read(&hs, 2 * self.layers.len())?;
        }
        for (i, layer) in self.layers.iter().enumerate().filter(|_| self.stream.is_none()) {
            for _ in 0..self.cfg.repeat() {
                s += 1;
                if !masks.skip[i] {
                    let c = cache.as_deref_mut().map(|c| c.slot(s - 1));
                    let out = layer.forward(&h, &cos, &sin, mask, Some((masks, i)), offset, c, self.grad)?;
                    if let Some(stats) = rec.as_deref_mut() {
                        stats[i].record(&h, &out)?;
                    }
                    h = out.h;
                }
            }
            for (j, added) in self.added.iter().enumerate().filter(|(_, a)| a.after == i) {
                s += 1;
                if !masks.added_off.get(j).copied().unwrap_or(false) {
                    let c = cache.as_deref_mut().map(|c| c.slot(s - 1));
                    h = added.layer.forward(&h, &cos, &sin, mask, None, offset, c, self.grad)?.h;
                }
            }
        }
        let h = norm(&self.norm, &h, self.cfg.rms_norm_eps, self.grad)?;
        if !head {
            return Ok(h);
        }
        self.head(&h)
    }

    /// Logits from the final, normed residual stream.
    pub(crate) fn head(&self, h: &Tensor) -> Result<Tensor> {
        let logits = self.lm_head.forward(h)?;
        match &self.vocab_map {
            Some(m) => logits.index_select(&m.to_model, D::Minus1)?.broadcast_add(&m.bias.to_dtype(logits.dtype())?),
            None => Ok(logits),
        }
    }

    /// As `forward_cached`, but only the last position's logits `[b, vocab]`: reading a long prompt in a batch, the
    /// logits of every position would be the biggest tensor by far (128K-token vocabularies).
    pub fn forward_cached_last(&self, ids: &Tensor, masks: &Masks, cache: &mut KvCache) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let h = self.forward_inner(ids, masks, None, Some(cache), false)?;
        cache.len += t;
        self.head(&h.narrow(1, t - 1, 1)?.squeeze(1)?.contiguous()?)
    }

    /// Makes `forward` take and return ids of a tokenizer with `tokenizer_vocab` tokens, when model token i is
    /// tokenizer token `tokenizer_ids[i]` (`None` for the model's UNK). The tokenizer's tokens the model lacks
    /// all read as UNK, and split UNK's predicted probability evenly between them.
    pub fn set_vocab_map(&mut self, tokenizer_ids: Vec<Option<u32>>, tokenizer_vocab: usize) -> Result<()> {
        if tokenizer_ids.len() != self.cfg.vocab_size {
            candle_core::bail!("vocabulary map has {} tokens, the model {}", tokenizer_ids.len(), self.cfg.vocab_size);
        }
        let mut to_model = vec![0u32; tokenizer_vocab];
        for (i, t) in tokenizer_ids.iter().enumerate() {
            if let Some(t) = *t {
                *to_model.get_mut(t as usize).ok_or_else(|| candle_core::Error::Msg(format!("token {t} is outside the tokenizer's {tokenizer_vocab}")))? = i as u32;
            }
        }
        let missing = to_model.iter().filter(|&&s| s == 0).count();
        let penalty = -(missing.max(1) as f32).ln();
        let bias: Vec<f32> = to_model.iter().map(|&s| if s == 0 { penalty } else { 0.0 }).collect();
        self.vocab_map = Some(VocabMap {
            to_model: Tensor::new(to_model, &self.device)?,
            bias: Tensor::new(bias, &self.device)?,
            tokenizer_ids,
        });
        Ok(())
    }

    /// Moves compression from `masks` into the layer weights so it can be fine-tuned: merged down_proj
    /// weights, and attention weights that remove whole heads. Removed neurons and heads (all-zero down
    /// columns, all-zero q blocks) get zeros in `masks.ffn` / `masks.heads`, which keeps their gradient at
    /// zero so training can't bring them back. Linear and low-rank stand-ins stay in `masks`, frozen:
    /// training them as full matrices would undo their compression.
    pub fn bake(&mut self, masks: &mut Masks) -> Result<()> {
        let (nh, hd) = (self.cfg.num_attention_heads, self.cfg.head_dim());
        let combine = |old: Option<Tensor>, new: Tensor| match old {
            Some(o) => o * new,
            None => Ok(new),
        };
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if let Some(d) = masks.down[i].take() {
                let alive: Vec<f32> = d.to_dtype(DType::F32)?.sqr()?.sum(0)?.to_vec1::<f32>()?.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                let alive = Tensor::new(alive, &self.device)?.to_dtype(d.dtype())?;
                masks.ffn[i] = Some(combine(masks.ffn[i].take(), alive)?);
                layer.mlp.down = Linear::new(d, None);
            }
            let Some(a) = &masks.attn[i] else { continue };
            let h = a.q.dim(1)?;
            let alive: Vec<f32> =
                a.q.to_dtype(DType::F32)?.reshape((nh, hd, h))?.sqr()?.sum((1, 2))?.to_vec1::<f32>()?.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
            if alive.contains(&0.0) {
                let a = masks.attn[i].take().unwrap();
                let alive = Tensor::new(alive, &self.device)?.to_dtype(a.q.dtype())?;
                masks.heads[i] = Some(combine(masks.heads[i].take(), alive)?);
                (layer.attn.q, layer.attn.k, layer.attn.v, layer.attn.o) =
                    (Linear::new(a.q, None), Linear::new(a.k, None), Linear::new(a.v, None), Linear::new(a.o, None));
            }
        }
        Ok(())
    }

    /// A model with random weights (normal, std 0.02; output projections scaled down by √(2·layers) as in GPT-2;
    /// norms at 1), for training from scratch. Embeddings are tied when `cfg.tie_word_embeddings` is set.
    pub fn random(cfg: &Config, dtype: DType, device: &Device) -> Result<Self> {
        let (h, i, hd) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.n_kv_heads());
        let std = 0.02f32;
        let out_std = std / (2.0 * (cfg.num_hidden_layers * cfg.repeat()) as f32).sqrt();
        let rand = |shape: &[usize], std: f32| Tensor::randn(0f32, std, shape, device);
        let mut t = HashMap::new();
        t.insert("model.embed_tokens.weight".to_string(), rand(&[cfg.vocab_size, h], std)?);
        t.insert("model.norm.weight".to_string(), Tensor::ones(h, DType::F32, device)?);
        if !cfg.tie_word_embeddings {
            t.insert("lm_head.weight".to_string(), rand(&[cfg.vocab_size, h], std)?);
        }
        for l in 0..cfg.num_hidden_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            t.insert(p("input_layernorm.weight"), Tensor::ones(h, DType::F32, device)?);
            t.insert(p("post_attention_layernorm.weight"), Tensor::ones(h, DType::F32, device)?);
            t.insert(p("self_attn.q_proj.weight"), rand(&[nh * hd, h], std)?);
            t.insert(p("self_attn.k_proj.weight"), rand(&[nkv * hd, h], std)?);
            t.insert(p("self_attn.v_proj.weight"), rand(&[nkv * hd, h], std)?);
            t.insert(p("self_attn.o_proj.weight"), rand(&[h, nh * hd], out_std)?);
            t.insert(p("mlp.gate_proj.weight"), rand(&[i, h], std)?);
            t.insert(p("mlp.up_proj.weight"), rand(&[i, h], std)?);
            t.insert(p("mlp.down_proj.weight"), rand(&[h, i], out_std)?);
            if cfg.attn_gate {
                t.insert(p("self_attn.g_proj.weight"), rand(&[nh, h], std)?);
            }
            if cfg.qk_norm {
                t.insert(p("self_attn.q_norm.weight"), Tensor::ones(hd, DType::F32, device)?);
                t.insert(p("self_attn.k_norm.weight"), Tensor::ones(hd, DType::F32, device)?);
            }
        }
        if let Some(n) = cfg.ngram_buckets {
            // Zero, so the model starts out as one without them.
            t.insert("model.ngram_embed.weight".to_string(), Tensor::zeros((n, h), DType::F32, device)?);
        }
        let (s, n) = (cfg.slots(), 2 * cfg.num_hidden_layers);
        if s > 1 {
            // The extra slots start empty, so early reads are the embedding scaled down (which the norms undo), and
            // queries near zero, so slots are first told apart by their random biases.
            t.insert("model.stream.init".to_string(), Tensor::zeros((s - 1, h), DType::F32, device)?);
            t.insert("model.stream.read_q".to_string(), rand(&[n + 1, h], std)?);
            t.insert("model.stream.read_b".to_string(), rand(&[n + 1, s], 1.0)?);
            t.insert("model.stream.write_q".to_string(), rand(&[n, h], std)?);
            t.insert("model.stream.write_b".to_string(), rand(&[n, s], 1.0)?);
        }
        Model::load(cfg, VarBuilder::from_tensors(t, dtype, device))
    }

    /// Like `make_trainable`, but the embeddings (and the tied or separate unembedding) and the final norm are
    /// trained too: for a model trained from scratch.
    pub fn make_trainable_all(&mut self) -> Result<Vec<Var>> {
        let mut vars = self.make_trainable()?;
        let embed = Var::from_tensor(&self.embed.embeddings().copy()?)?;
        let norm = Var::from_tensor(&self.norm.weight().copy()?)?;
        self.lm_head = if self.cfg.tie_word_embeddings {
            Linear::new(embed.as_tensor().clone(), None)
        } else {
            let head = Var::from_tensor(&self.lm_head.weight().copy()?)?;
            vars.push(head.clone());
            Linear::new(head.as_tensor().clone(), None)
        };
        self.embed = Embedding::new(embed.as_tensor().clone(), self.cfg.hidden_size);
        self.norm = RmsNorm::new(norm.as_tensor().clone(), self.cfg.rms_norm_eps);
        vars.push(embed);
        vars.push(norm);
        if let Some(t) = &self.ngram {
            let v = Var::from_tensor(&t.copy()?)?;
            self.ngram = Some(v.as_tensor().clone());
            vars.push(v);
        }
        Ok(vars)
    }

    /// Replaces the token embeddings `[vocab, hidden]`, and the output head when it is tied to them. The table
    /// may be computed from other weights (see `tiny::HashEmbed`); gradients then flow through it.
    pub fn set_embeddings(&mut self, table: Tensor) {
        if self.cfg.tie_word_embeddings {
            self.lm_head = Linear::new(table.clone(), None);
        }
        self.embed = Embedding::new(table, self.cfg.hidden_size);
    }

    /// Writes every weight (Hugging Face names, f32) to a safetensors file that `Model::load` can read back.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut out = HashMap::new();
        out.insert("model.embed_tokens.weight".to_string(), self.embed.embeddings().to_dtype(DType::F32)?);
        out.insert("model.norm.weight".to_string(), self.norm.weight().to_dtype(DType::F32)?);
        if !self.cfg.tie_word_embeddings {
            out.insert("lm_head.weight".to_string(), self.lm_head.weight().to_dtype(DType::F32)?);
        }
        for (i, l) in self.layers.iter().enumerate() {
            for (name, t) in l.weights().named() {
                out.insert(format!("model.layers.{i}.{name}"), t.to_dtype(DType::F32)?);
            }
        }
        for (name, t) in self.stream.iter().flat_map(Stream::named) {
            out.insert(format!("model.stream.{name}"), t.to_dtype(DType::F32)?);
        }
        if let Some(t) = &self.ngram {
            out.insert("model.ngram_embed.weight".to_string(), t.to_dtype(DType::F32)?);
        }
        candle_core::safetensors::save(&out, path)
    }

    /// Turns every layer weight (attention, FFN, norms, the addressable stream's) into a trainable variable;
    /// embeddings stay frozen.
    pub fn make_trainable(&mut self) -> Result<Vec<Var>> {
        let mut vars = Vec::new();
        let mut var = |t: &Tensor| {
            let v = Var::from_tensor(&t.copy()?)?;
            vars.push(v.clone());
            Ok(v.as_tensor().clone())
        };
        for layer in self.layers.iter_mut() {
            let w = layer.weights().map(|_, t| var(t))?;
            *layer = Layer::from_weights(&self.cfg, w);
        }
        if let Some(st) = &self.stream {
            self.stream = Some(st.map(&mut var)?);
        }
        Ok(vars)
    }

    /// Inserts a trainable copy of layer `after` right behind it (block expansion, as in LLaMA Pro).
    /// Its o_proj and down_proj start at zero, so the new layer adds nothing to the residual stream
    /// and the model's output is unchanged until it has been trained. Returns its trainable weights.
    pub fn insert_layer(&mut self, after: usize) -> Result<Vec<Var>> {
        let mut vars = Vec::new();
        let w = self.layers[after].weights().map(|name, t| {
            let v = if name.ends_with("o_proj.weight") || name.ends_with("down_proj.weight") {
                Var::zeros(t.shape(), t.dtype(), t.device())?
            } else {
                Var::from_tensor(&t.copy()?)?
            };
            vars.push(v.clone());
            Ok(v.as_tensor().clone())
        })?;
        self.added.push(AddedLayer { after, layer: Layer::from_weights(&self.cfg, w) });
        Ok(vars)
    }

    /// Writes the added layers to a safetensors file, named `added.J.<hf name>` plus `added.J.after`.
    pub fn save_added(&self, path: &Path) -> Result<()> {
        let mut out = HashMap::new();
        for (j, a) in self.added.iter().enumerate() {
            for (name, t) in a.layer.weights().named() {
                out.insert(format!("added.{j}.{name}"), t.to_dtype(DType::F32)?);
            }
            out.insert(format!("added.{j}.after"), Tensor::new(&[a.after as u32], &Device::Cpu)?);
        }
        candle_core::safetensors::save(&out, path)
    }

    /// Loads layers written by `save_added`, converted to this model's dtype and device.
    pub fn load_added(&mut self, path: &Path) -> Result<()> {
        let dtype = self.embed.embeddings().dtype();
        let mut t = candle_core::safetensors::load(path, &Device::Cpu)?;
        for j in 0.. {
            let Some(after) = t.remove(&format!("added.{j}.after")) else { break };
            let after = after.to_vec1::<u32>()?[0] as usize;
            if after >= self.layers.len() {
                candle_core::bail!("added layer {j} goes after layer {after}, but the model has {}", self.layers.len());
            }
            let template = self.layers[after].weights();
            let w = template.map(|name, _| {
                let key = format!("added.{j}.{name}");
                t.remove(&key)
                    .ok_or_else(|| candle_core::Error::Msg(format!("{} is missing {key}", path.display())))?
                    .to_dtype(dtype)?
                    .to_device(&self.device)
            })?;
            self.added.push(AddedLayer { after, layer: Layer::from_weights(&self.cfg, w) });
        }
        Ok(())
    }

    /// Column L2 norms of each layer's down_proj (one per FFN neuron), used for Wanda-style scores.
    pub fn down_col_norms(&self, layer: usize) -> Result<Vec<f32>> {
        let w = self.layers[layer].mlp.down.weight().to_dtype(DType::F32)?; // [hidden, intermediate]
        w.sqr()?.sum(0)?.sqrt()?.to_vec1()
    }

    /// Every weight of one layer, for inspection. Matrices are `[out, in]` as stored by Hugging Face.
    pub fn layer_weights(&self, layer: usize) -> LayerWeights {
        self.layers[layer].weights()
    }

    /// The dtype the model computes in (its embeddings').
    pub fn dtype(&self) -> DType {
        self.embed.embeddings().dtype()
    }

    /// Token embeddings `[vocab, hidden]`.
    pub fn embeddings(&self) -> Tensor {
        self.embed.embeddings().clone()
    }

    /// Every weight of added layer `j` (indexed like `added`).
    pub fn added_weights(&self, j: usize) -> LayerWeights {
        self.added[j].layer.weights()
    }

    /// (final norm weight `[hidden]`, lm_head `[vocab, hidden]`).
    pub fn unembedding(&self) -> (Tensor, Tensor) {
        (self.norm.weight().clone(), self.lm_head.weight().clone())
    }

    /// Frobenius norm of each head's slice of o_proj.
    pub fn o_head_norms(&self, layer: usize) -> Result<Vec<f32>> {
        let w = self.layers[layer].attn.o.weight().to_dtype(DType::F32)?; // [hidden, n_heads * hd]
        let (h, nh, hd) = (self.cfg.hidden_size, self.cfg.num_attention_heads, self.cfg.head_dim());
        w.reshape((h, nh, hd))?.sqr()?.sum((0, 2))?.sqrt()?.to_vec1()
    }
}

/// `cos` and `sin` tables `[max_position_embeddings, rotated dimensions / 2]` for rotary embeddings.
pub fn rope_tables(cfg: &Config, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
    let hd = cfg.rotary();
    let inv_freq: Vec<f32> = (0..hd)
        .step_by(2)
        .map(|i| {
            let f = 1.0 / cfg.rope_theta.powf(i as f64 / hd as f64);
            cfg.rope_scaling.as_ref().map_or(f, |r| r.apply(f)) as f32
        })
        .collect();
    let inv_freq = Tensor::new(inv_freq, device)?.unsqueeze(0)?;
    let pos = Tensor::arange(0u32, cfg.max_position_embeddings as u32, device)?.to_dtype(DType::F32)?.unsqueeze(1)?;
    let freqs = pos.matmul(&inv_freq)?;
    Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
}

/// Attention mask `[t, offset + t]` for `t` new tokens after `offset` cached ones: each token sees itself and
/// everything before it. A single new token sees everything, so it needs no mask.
pub fn causal_mask(t: usize, offset: usize, dtype: DType, device: &Device) -> Result<Option<Tensor>> {
    if t == 1 {
        return Ok(None);
    }
    let n = offset + t;
    let mask: Vec<f32> = (0..t).flat_map(|i| (0..n).map(move |j| if j > offset + i { f32::NEG_INFINITY } else { 0.0 })).collect();
    Ok(Some(Tensor::from_vec(mask, (t, n), device)?.to_dtype(dtype)?))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A small Llama config with grouped-query attention (4 query heads sharing 2 kv heads).
    pub fn tiny_cfg() -> Config {
        Config {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            vocab_size: 50,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: true,
            rope_scaling: None,
            layer_repeat: None,
            train_context: None,
            stream_slots: None,
            weight_bits: None,
            attn_gate: false,
            ngram_buckets: None,
            qk_norm: false,
            hybrid: None,
        }
    }

    /// A model with random weights in f32 on the CPU.
    pub fn tiny_model() -> Model {
        let cfg = tiny_cfg();
        let (h, i, hd) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.n_kv_heads());
        let dev = Device::Cpu;
        let rand = |shape: &[usize], std: f32| Tensor::randn(0f32, std, shape, &dev).unwrap();
        let mut t = HashMap::new();
        t.insert("model.embed_tokens.weight".to_string(), rand(&[cfg.vocab_size, h], 1.0));
        t.insert("model.norm.weight".to_string(), (rand(&[h], 0.1) + 1.0).unwrap());
        for l in 0..cfg.num_hidden_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            t.insert(p("input_layernorm.weight"), (rand(&[h], 0.1) + 1.0).unwrap());
            t.insert(p("post_attention_layernorm.weight"), (rand(&[h], 0.1) + 1.0).unwrap());
            t.insert(p("self_attn.q_proj.weight"), rand(&[nh * hd, h], 0.3));
            t.insert(p("self_attn.k_proj.weight"), rand(&[nkv * hd, h], 0.3));
            t.insert(p("self_attn.v_proj.weight"), rand(&[nkv * hd, h], 0.3));
            t.insert(p("self_attn.o_proj.weight"), rand(&[h, nh * hd], 0.3));
            t.insert(p("mlp.gate_proj.weight"), rand(&[i, h], 0.3));
            t.insert(p("mlp.up_proj.weight"), rand(&[i, h], 0.3));
            t.insert(p("mlp.down_proj.weight"), rand(&[h, i], 0.3));
        }
        Model::load(&cfg, VarBuilder::from_tensors(t, DType::F32, &dev)).unwrap()
    }

    pub fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    /// Llama 3.1's rope scaling, against values from the transformers implementation: high frequencies kept,
    /// low ones divided by the factor, and a blend in between.
    #[test]
    fn llama3_rope_scaling_matches_transformers() {
        let r = RopeScaling { rope_type: "llama3".into(), factor: 8.0, low_freq_factor: Some(1.0), high_freq_factor: Some(4.0), original_max_position_embeddings: Some(8192) };
        let inv = |k: usize| 1.0 / 500_000f64.powf((2 * k) as f64 / 128.0);
        for (k, want) in [(0, 1.0), (20, 0.016560440080994446), (29, 0.002166570763503359), (32, 0.0005248461609929547), (40, 3.428102195952591e-05), (63, 3.068925988914511e-07)] {
            let got = r.apply(inv(k));
            assert!((got - want).abs() <= 1e-12 * want.max(1e-300) + 1e-15, "frequency {k}: {got} vs {want}");
        }
    }

    #[test]
    fn vocab_map_runs_on_tokenizer_ids() {
        let mut m = tiny_model();
        // Model token i (> 0) is tokenizer token 2i in a 100-token tokenizer; model token 0 is UNK.
        let ids: Vec<Option<u32>> = (0..50u32).map(|i| (i > 0).then_some(2 * i)).collect();
        let none = Masks::none(3);
        let want = m.forward(&Tensor::new(&[[1u32, 2, 0, 3]], &Device::Cpu).unwrap(), &none, None).unwrap();
        m.set_vocab_map(ids, 100).unwrap();
        // Tokenizer ids 2, 4, 5 (not in the model: UNK), 6.
        let got = m.forward(&Tensor::new(&[[2u32, 4, 5, 6]], &Device::Cpu).unwrap(), &none, None).unwrap();
        assert_eq!(got.dims(), [1, 4, 100]);
        let (w, g) = (want.squeeze(0).unwrap().to_vec2::<f32>().unwrap(), got.squeeze(0).unwrap().to_vec2::<f32>().unwrap());
        for (w, g) in w.iter().zip(&g) {
            assert!((g[2 * 7] - w[7]).abs() < 1e-5);
            // The 51 tokenizer tokens the model lacks share UNK's probability, so the total is unchanged.
            assert!((g[1] - (w[0] - 51f32.ln())).abs() < 1e-5);
            let lse = |v: &[f32]| v.iter().map(|x| x.exp()).sum::<f32>().ln();
            assert!((lse(g) - lse(w)).abs() < 1e-4);
        }
    }

    fn ids(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 7 + 3) % 50).collect()
    }

    /// Logits of `ids` fed through the cache in chunks of the given sizes, concatenated over positions.
    fn cached(model: &Model, masks: &Masks, ids: &[u32], chunks: &[usize]) -> Tensor {
        let mut cache = KvCache::new();
        let mut out = Vec::new();
        let mut at = 0;
        for &c in chunks {
            let x = Tensor::new(&ids[at..at + c], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
            out.push(model.forward_cached(&x, masks, &mut cache).unwrap());
            at += c;
        }
        assert_eq!(cache.len, ids.len());
        Tensor::cat(&out, 1).unwrap()
    }

    fn full(model: &Model, masks: &Masks, ids: &[u32]) -> Tensor {
        model.forward(&Tensor::new(ids, &Device::Cpu).unwrap().unsqueeze(0).unwrap(), masks, None).unwrap()
    }

    /// Two prompts of different lengths, the shorter left-padded, then two tokens each through the cache: each
    /// row's logits match running it alone.
    #[test]
    fn left_padded_batch_matches_rows_alone() {
        let model = tiny_model();
        let masks = Masks::none(3);
        let dev = Device::Cpu;
        let (a, b) = (ids(9), ids(5).iter().map(|x| (x + 11) % 50).collect::<Vec<u32>>());
        let rows = [(a, 0usize, 7u32), (b, 4, 13)];
        let x: Vec<u32> = rows.iter().flat_map(|(r, pad, _)| [vec![0; *pad], r.clone()].concat()).collect();
        let mut cache = KvCache::padded(&[0, 4], 9, DType::F32, &dev).unwrap();
        let first = model.forward_cached(&Tensor::from_vec(x, (2, 9), &dev).unwrap(), &masks, &mut cache).unwrap();
        let second = model.forward_cached(&Tensor::new(&[[7u32], [13]], &dev).unwrap(), &masks, &mut cache).unwrap();
        for (i, (r, pad, next)) in rows.iter().enumerate() {
            let want = full(&model, &masks, &[r.clone(), vec![*next]].concat()).squeeze(0).unwrap();
            let got = first.get(i).unwrap().narrow(0, *pad, r.len()).unwrap();
            assert!(max_diff(&got, &want.narrow(0, 0, r.len()).unwrap()) < 1e-4);
            assert!(max_diff(&second.get(i).unwrap(), &want.narrow(0, r.len(), 1).unwrap()) < 1e-4);
        }
    }

    #[test]
    fn cached_forward_matches_full_forward() {
        let model = tiny_model();
        let masks = Masks::none(3);
        let ids = ids(12);
        let want = full(&model, &masks, &ids);
        for chunks in [&[12][..], &[1; 12], &[5, 1, 1, 5], &[1, 11]] {
            let got = cached(&model, &masks, &ids, chunks);
            assert!(max_diff(&want, &got) < 1e-4, "chunks {chunks:?}: {}", max_diff(&want, &got));
        }
    }

    /// `model`'s weights under Hugging Face names, each layer written `copies` times in a row.
    fn weights_with_copies(model: &Model, copies: usize) -> HashMap<String, Tensor> {
        let mut w = HashMap::from([
            ("model.embed_tokens.weight".to_string(), model.embeddings()),
            ("model.norm.weight".to_string(), model.unembedding().0),
        ]);
        for i in 0..model.cfg.num_hidden_layers {
            let lw = model.layer_weights(i);
            for c in 0..copies {
                for (name, t) in lw.named() {
                    w.insert(format!("model.layers.{}.{name}", i * copies + c), t.clone());
                }
            }
        }
        w
    }

    #[test]
    fn repeated_layers_run_like_copies_of_them() {
        let base = tiny_model();
        let mut cfg = base.cfg.clone();
        cfg.layer_repeat = Some(2);
        let repeated = Model::load(&cfg, VarBuilder::from_tensors(weights_with_copies(&base, 1), DType::F32, &Device::Cpu)).unwrap();
        let mut cfg6 = base.cfg.clone();
        cfg6.num_hidden_layers = 6;
        let copied = Model::load(&cfg6, VarBuilder::from_tensors(weights_with_copies(&base, 2), DType::F32, &Device::Cpu)).unwrap();
        let ids = ids(12);
        let want = full(&copied, &Masks::none(6), &ids);
        let got = full(&repeated, &Masks::none(3), &ids);
        assert!(max_diff(&want, &got) < 1e-5, "{}", max_diff(&want, &got));
        assert!(max_diff(&want, &full(&base, &Masks::none(3), &ids)) > 1e-3, "repeating should change the output");
        // Each pass keeps its own keys and values.
        for chunks in [&[12][..], &[1; 12], &[5, 1, 6]] {
            let c = cached(&repeated, &Masks::none(3), &ids, chunks);
            assert!(max_diff(&want, &c) < 1e-4, "chunks {chunks:?}: {}", max_diff(&want, &c));
        }
    }

    #[test]
    fn cached_forward_matches_with_masks_and_linear_ffn() {
        let model = tiny_model();
        let cfg = &model.cfg;
        let mut masks = Masks::none(3);
        masks.heads[0] = Some(Tensor::new(&[1f32, 0.0, 1.0, 1.0], &Device::Cpu).unwrap());
        masks.ffn[1] = Some(Tensor::new((0..64).map(|j| (j % 3 != 0) as u8 as f32).collect::<Vec<_>>(), &Device::Cpu).unwrap());
        masks.skip[1] = false;
        // A linear stand-in with a distinctive position-0 output, so treating a later position as position 0 shows.
        masks.ffn_linear[2] = Some(Tensor::randn(0f32, 0.3, (cfg.hidden_size, cfg.hidden_size + 2), &Device::Cpu).unwrap());
        let ids = ids(10);
        let want = full(&model, &masks, &ids);
        let got = cached(&model, &masks, &ids, &[3, 1, 1, 5]);
        assert!(max_diff(&want, &got) < 1e-4, "{}", max_diff(&want, &got));
    }

    #[test]
    fn cached_forward_matches_with_inserted_layers() {
        let mut model = tiny_model();
        // Inserted layers start with zero output weights; randomise everything so they matter.
        for v in model.insert_layer(0).unwrap().into_iter().chain(model.insert_layer(2).unwrap()) {
            v.set(&Tensor::randn(0f32, 0.3, v.shape(), &Device::Cpu).unwrap()).unwrap();
        }
        let mut masks = Masks::none(3);
        masks.skip[1] = true;
        masks.added_off = vec![false, false];
        let ids = ids(9);
        let want = full(&model, &masks, &ids);
        let got = cached(&model, &masks, &ids, &[4, 1, 4]);
        assert!(max_diff(&want, &got) < 1e-4, "{}", max_diff(&want, &got));
    }

    #[test]
    fn random_model_trains_and_round_trips() {
        for slots in [None, Some(3)] {
            let mut cfg = tiny_cfg();
            cfg.stream_slots = slots;
            trains_and_round_trips(&cfg);
        }
        let mut cfg = tiny_cfg();
        (cfg.attn_gate, cfg.ngram_buckets) = (true, Some(16));
        trains_and_round_trips(&cfg);
    }

    /// A random model with attention gates and n-gram input rows, all at a scale where they show in the output.
    fn gated_ngram_model() -> Model {
        let mut cfg = tiny_cfg();
        (cfg.attn_gate, cfg.ngram_buckets) = (true, Some(16));
        let mut model = Model::random(&cfg, DType::F32, &Device::Cpu).unwrap();
        for v in model.make_trainable_all().unwrap() {
            v.set(&Tensor::randn(0f32, 0.5, v.shape(), &Device::Cpu).unwrap()).unwrap();
        }
        model
    }

    #[test]
    fn cached_forward_matches_with_gates_and_ngrams() {
        let model = gated_ngram_model();
        let masks = Masks::none(3);
        let ids = ids(12);
        let want = full(&model, &masks, &ids);
        // Chunks of one need the previous two ids from the cache for their bigram and trigram.
        for chunks in [&[12][..], &[1; 12], &[5, 1, 6], &[2, 10]] {
            let got = cached(&model, &masks, &ids, chunks);
            assert!(max_diff(&want, &got) < 1e-4, "chunks {chunks:?}: {}", max_diff(&want, &got));
        }
        // Batched rows keep their own history.
        let two = Tensor::new(&[[1u32, 2, 3, 4], [9, 8, 7, 6]], &Device::Cpu).unwrap();
        let want = model.forward(&two, &masks, None).unwrap();
        let mut cache = KvCache::new();
        let a = model.forward_cached(&two.narrow(1, 0, 3).unwrap(), &masks, &mut cache).unwrap();
        let b = model.forward_cached(&two.narrow(1, 3, 1).unwrap(), &masks, &mut cache).unwrap();
        assert!(max_diff(&want, &Tensor::cat(&[a, b], 1).unwrap()) < 1e-4);
    }

    #[test]
    fn zero_gates_halve_heads_and_zero_ngrams_change_nothing() {
        let base = tiny_model();
        let ids = ids(10);
        let want = full(&base, &Masks::none(3), &ids);
        let dev = &Device::Cpu;
        // Zero n-gram rows: the model reads its input as one without them.
        let mut cfg = base.cfg.clone();
        cfg.ngram_buckets = Some(16);
        let mut w = weights_with_copies(&base, 1);
        w.insert("model.ngram_embed.weight".into(), Tensor::zeros((16, 32), DType::F32, dev).unwrap());
        let zero_ng = Model::load(&cfg, VarBuilder::from_tensors(w.clone(), DType::F32, dev)).unwrap();
        assert!(max_diff(&want, &full(&zero_ng, &Masks::none(3), &ids)) < 1e-6);
        w.insert("model.ngram_embed.weight".into(), Tensor::randn(0f32, 1.0, (16, 32), dev).unwrap());
        let some_ng = Model::load(&cfg, VarBuilder::from_tensors(w, DType::F32, dev)).unwrap();
        assert!(max_diff(&want, &full(&some_ng, &Masks::none(3), &ids)) > 1e-2);
        // Zero gate weights give every head sigmoid(0) = 1/2: the plain model with o_proj halved.
        let mut cfg = base.cfg.clone();
        cfg.attn_gate = true;
        let (mut gated, mut halved) = (weights_with_copies(&base, 1), weights_with_copies(&base, 1));
        for l in 0..3 {
            gated.insert(format!("model.layers.{l}.self_attn.g_proj.weight"), Tensor::zeros((4, 32), DType::F32, dev).unwrap());
            let o = format!("model.layers.{l}.self_attn.o_proj.weight");
            halved.insert(o.clone(), (&halved[&o] * 0.5).unwrap());
        }
        let gated = Model::load(&cfg, VarBuilder::from_tensors(gated, DType::F32, dev)).unwrap();
        let halved = Model::load(&base.cfg, VarBuilder::from_tensors(halved, DType::F32, dev)).unwrap();
        let g = full(&gated, &Masks::none(3), &ids);
        assert!(max_diff(&g, &full(&halved, &Masks::none(3), &ids)) < 1e-5);
        assert!(max_diff(&g, &want) > 1e-2);
    }

    #[test]
    fn ngram_buckets_hash_each_id() {
        assert_eq!(ngram_bucket(&[1, 2], 1 << 30), ngram_bucket(&[1, 2], 1 << 30));
        // Order, every id and the length all count.
        let all = [ngram_bucket(&[1, 2], 1 << 30), ngram_bucket(&[2, 1], 1 << 30), ngram_bucket(&[1, 3], 1 << 30), ngram_bucket(&[0, 1, 2], 1 << 30)];
        for i in 0..all.len() {
            for j in 0..i {
                assert_ne!(all[i], all[j]);
            }
        }
        assert!((0..1000u32).all(|i| ngram_bucket(&[NGRAM_START, i], 37) < 37));
    }

    fn trains_and_round_trips(cfg: &Config) {
        let dev = Device::Cpu;
        let mut model = Model::random(cfg, DType::F32, &dev).unwrap();
        let vars = model.make_trainable_all().unwrap();
        // Every parameter is trainable: layers, embeddings (tied, so once), the final norm and any stream.
        assert_eq!(vars.iter().map(|v| v.elem_count()).sum::<usize>(), cfg.total_params());
        let seq: Vec<u32> = (0..32).map(|i| (i * 5 % 50) as u32).collect();
        let x = Tensor::new(&seq[..31], &dev).unwrap().unsqueeze(0).unwrap();
        let y = Tensor::new(&seq[1..], &dev).unwrap();
        let loss = |m: &Model| candle_nn::loss::cross_entropy(&m.forward(&x, &Masks::none(3), None).unwrap().squeeze(0).unwrap(), &y).unwrap();
        let before = loss(&model).to_scalar::<f32>().unwrap();
        let mut opt = <candle_nn::AdamW as candle_nn::Optimizer>::new(vars, candle_nn::ParamsAdamW { lr: 1e-2, ..Default::default() }).unwrap();
        model.grad = true;
        for _ in 0..30 {
            candle_nn::Optimizer::backward_step(&mut opt, &loss(&model)).unwrap();
        }
        model.grad = false;
        let after = loss(&model).to_scalar::<f32>().unwrap();
        assert!(after < before * 0.5, "{before} -> {after}");

        let path = std::env::temp_dir().join(format!("ap-model-{}-{}-{}.safetensors", std::process::id(), cfg.slots(), cfg.attn_gate));
        model.save(&path).unwrap();
        let back = Model::load(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&path], DType::F32, &dev).unwrap() }).unwrap();
        assert!(max_diff(&model.forward(&x, &Masks::none(3), None).unwrap(), &back.forward(&x, &Masks::none(3), None).unwrap()) < 1e-5);
        std::fs::remove_file(&path).unwrap();
    }

    /// Stream tensors for `cfg` with zero queries and the given read and write biases for every sub-block.
    fn stream_weights(cfg: &Config, read_b: &[f32], write_b: &[f32]) -> HashMap<String, Tensor> {
        let (s, h, n, dev) = (cfg.slots(), cfg.hidden_size, 2 * cfg.num_hidden_layers, &Device::Cpu);
        let rows = |b: &[f32], k: usize| Tensor::new(b, dev).unwrap().unsqueeze(0).unwrap().repeat((k, 1)).unwrap();
        HashMap::from([
            ("model.stream.init".to_string(), Tensor::randn(0f32, 1.0, (s - 1, h), dev).unwrap()),
            ("model.stream.read_q".to_string(), Tensor::zeros((n + 1, h), DType::F32, dev).unwrap()),
            ("model.stream.read_b".to_string(), rows(read_b, n + 1)),
            ("model.stream.write_q".to_string(), Tensor::zeros((n, h), DType::F32, dev).unwrap()),
            ("model.stream.write_b".to_string(), rows(write_b, n)),
        ])
    }

    #[test]
    fn stream_that_uses_only_slot_0_is_the_usual_model() {
        let base = tiny_model();
        let mut cfg = base.cfg.clone();
        cfg.stream_slots = Some(3);
        let mut w = weights_with_copies(&base, 1);
        w.extend(stream_weights(&cfg, &[60.0, 0.0, 0.0], &[60.0, 0.0, 0.0]));
        let slotted = Model::load(&cfg, VarBuilder::from_tensors(w.clone(), DType::F32, &Device::Cpu)).unwrap();
        let ids = ids(12);
        let want = full(&base, &Masks::none(3), &ids);
        assert!(max_diff(&want, &full(&slotted, &Masks::none(3), &ids)) < 1e-4);
        // Reading slot 1 instead, which starts from its own value and gets every write: a different model.
        w.extend(stream_weights(&cfg, &[0.0, 60.0, 0.0], &[0.0, 60.0, 0.0]));
        let moved = Model::load(&cfg, VarBuilder::from_tensors(w, DType::F32, &Device::Cpu)).unwrap();
        assert!(max_diff(&want, &full(&moved, &Masks::none(3), &ids)) > 1e-2);
    }

    #[test]
    fn cached_forward_matches_with_a_stream() {
        let mut cfg = tiny_cfg();
        cfg.stream_slots = Some(4);
        let mut model = Model::random(&cfg, DType::F32, &Device::Cpu).unwrap();
        // Random weights at a scale where every slot, query and bias matters.
        for v in model.make_trainable_all().unwrap() {
            v.set(&Tensor::randn(0f32, 0.5, v.shape(), &Device::Cpu).unwrap()).unwrap();
        }
        let mut masks = Masks::none(3);
        masks.heads[1] = Some(Tensor::new(&[1f32, 0.0, 1.0, 1.0], &Device::Cpu).unwrap());
        masks.skip[2] = true;
        let ids = ids(12);
        let want = full(&model, &masks, &ids);
        for chunks in [&[12][..], &[1; 12], &[5, 1, 6]] {
            let got = cached(&model, &masks, &ids, chunks);
            assert!(max_diff(&want, &got) < 1e-4, "chunks {chunks:?}: {}", max_diff(&want, &got));
        }
        assert!(model.forward(&Tensor::new(ids.as_slice(), &Device::Cpu).unwrap().unsqueeze(0).unwrap(), &masks, Some(&mut [])).is_err());
    }

    #[test]
    fn attention_weights_backpropagate_like_plain_softmax() {
        let dev = Device::Cpu;
        let q = Var::from_tensor(&Tensor::randn(0f32, 1.0, (2, 2, 6, 8), &dev).unwrap()).unwrap();
        let k = Var::from_tensor(&Tensor::randn(0f32, 1.0, (2, 2, 3, 8), &dev).unwrap()).unwrap();
        let up = Tensor::randn(0f32, 1.0, (2, 2, 6, 3), &dev).unwrap();
        let mask = causal_mask(3, 0, DType::F32, &dev).unwrap().unwrap();
        // Two query rows share each kv head, as in grouped-query attention.
        let masked = |att: Tensor| att.reshape((2, 2, 2, 3, 3))?.broadcast_add(&mask)?.reshape((2, 2, 6, 3));
        let plain = candle_nn::ops::softmax(&masked((q.matmul(&k.t().unwrap()).unwrap() * 0.3).unwrap()).unwrap(), D::Minus1).unwrap();
        let fused = attention_weights(&q, &k, 0.3, true, masked).unwrap();
        let close = |a: &Tensor, b: &Tensor| (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-5;
        assert!(close(&plain, &fused));
        let (gp, gf) = ((plain * &up).unwrap().sum_all().unwrap().backward().unwrap(), (fused * &up).unwrap().sum_all().unwrap().backward().unwrap());
        for v in [&q, &k] {
            assert!(close(gp.get(v).unwrap(), gf.get(v).unwrap()));
        }
    }

    #[test]
    fn cache_refuses_positions_past_the_limit() {
        let model = tiny_model();
        let masks = Masks::none(3);
        let mut cache = KvCache::new();
        let x = Tensor::new(ids(64).as_slice(), &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        model.forward_cached(&x, &masks, &mut cache).unwrap();
        let one = Tensor::new(&[1u32], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        assert!(model.forward_cached(&one, &masks, &mut cache).is_err());
    }
}
