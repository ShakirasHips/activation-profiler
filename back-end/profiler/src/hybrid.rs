//! Qwen3.5's Gated DeltaNet layers, for `Model` (its other layers are gated attention, `model::Attention`).
//!
//! A DeltaNet layer keeps a memory `[key dim, value dim]` per head instead of keys and values per position: each
//! token's input goes through a causal depthwise convolution (width 4) and SiLU, is split into a query, key and value
//! per head (query and key L2-normed, the query divided by √dk; where there are fewer key heads than value heads,
//! each key head's query and key serve the value heads in a row that share it), the memory decays by `exp(g)` (`g = −exp(A_log) ·
//! softplus(a + dt_bias)`, kept as `neg_a` = −exp(A_log)) and moves toward the value by β = sigmoid(b): with `held`
//! what it holds for the key, `M += k ⊗ β(v − held)`. The output, the memory read by the query, is RMS-normed per head,
//! times the norm's weights and SiLU(z), and projected back.
//!
//! Weights are the chat page's (`chat-export --rust-model`): `linear_attn.{qkv_proj, z_proj, in_b, in_a, out_proj}`,
//! `conv1d.weight` flattened `[conv dim · width]`, `dt_bias`, `neg_a` and `norm.weight`, as `guesser-wasm`'s `Hybrid`
//! reads them, so the arithmetic here is the page's.
//!
//! A long input (training, a prompt) runs chunk by chunk, as `transformers`' `torch_chunk_gated_delta_rule`: within a
//! chunk of `CHUNK` positions every interaction is a matrix product, the memory is carried from chunk to chunk, and a
//! few new tokens run one by one (`recurrent`). Both are worked in f32.

use candle_core::{D, DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::model::{Config, LayerLora, Linear, Lora, lin, proj};

/// Positions per chunk (a power of two).
const CHUNK: usize = 64;
/// New tokens up to this many run one at a time; more run in chunks.
const ONE_BY_ONE: usize = 8;

/// A row's DeltaNet state after the positions so far: the convolution's last `width − 1` inputs `[b, width − 1, conv
/// dim]` and every head's memory `[b, heads, dk, dv]`, both f32.
#[derive(Clone)]
pub struct DeltaState {
    conv: Tensor,
    mem: Tensor,
}

impl DeltaState {
    /// The state without the graph that made it (context read before a training step).
    pub(crate) fn detached(&self) -> Self {
        Self { conv: self.conv.detach(), mem: self.mem.detach() }
    }
}

pub(crate) struct DeltaNet {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    out: Linear,
    /// `[conv dim, width]`, f32.
    conv: Tensor,
    /// `[heads]` each, f32.
    dt_bias: Tensor,
    neg_a: Tensor,
    /// `[dv]`, f32.
    norm: Tensor,
    heads: usize,
    /// Key (and query) heads: `heads`, or fewer, each shared by `heads / key_heads` value heads in a row.
    key_heads: usize,
    dk: usize,
    dv: usize,
    width: usize,
    eps: f64,
}

impl DeltaNet {
    pub(crate) fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let (heads, dk, dv, width) = cfg.delta_dims();
        let key_heads = cfg.delta_key_heads();
        let cd = 2 * key_heads * dk + heads * dv;
        let f32 = |shape: usize, name: &str| vb.get_with_hints_dtype(shape, name, Default::default(), DType::F32);
        Ok(Self {
            qkv: proj(h, cd, vb.pp("qkv_proj"))?,
            z: proj(h, heads * dv, vb.pp("z_proj"))?,
            b: proj(h, heads, vb.pp("in_b"))?,
            a: proj(h, heads, vb.pp("in_a"))?,
            out: proj(heads * dv, h, vb.pp("out_proj"))?,
            conv: f32(cd * width, "conv1d.weight")?.reshape((cd, width))?,
            dt_bias: f32(heads, "dt_bias")?,
            neg_a: f32(heads, "neg_a")?,
            norm: f32(dv, "norm.weight")?,
            heads,
            key_heads,
            dk,
            dv,
            width,
            eps: cfg.rms_norm_eps,
        })
    }

    /// The layer's matrices `(name, [out, in])` a package's LoRA updates, in `pack`'s order.
    pub(crate) fn lora_shapes(&self) -> Result<Vec<(&'static str, (usize, usize))>> {
        Ok(vec![("qkv", self.qkv.weight().dims2()?), ("z", self.z.weight().dims2()?), ("out", self.out.weight().dims2()?)])
    }

    /// The layer's output for `x` `[b, t, hidden]` (normed). With `state`, the positions follow the ones it holds, and
    /// it is moved on past them. `valid` `[b, t]` (f32, 1 or 0) marks a left-padded batch's padding with 0: padding
    /// adds nothing to the convolution or the memory, so each row starts as if alone.
    pub(crate) fn forward(&self, x: &Tensor, lora: Option<&LayerLora>, state: Option<&mut Option<DeltaState>>, valid: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (nh, kh, dk, dv, w) = (self.heads, self.key_heads, self.dk, self.dv, self.width);
        let cd = 2 * kh * dk + nh * dv;
        let up = |f: fn(&LayerLora) -> &Option<Lora>| lora.and_then(|l| f(l).as_ref());
        let keep = |y: Tensor| -> Result<Tensor> {
            match valid {
                Some(v) => y.broadcast_mul(&v.unsqueeze(2)?),
                None => Ok(y),
            }
        };
        // The convolution in the model's dtype (bf16 while training, where its four shifted products of a
        // [t, conv dim] input were most of a step's memory), the rest in f32.
        let keep_as = |y: Tensor| -> Result<Tensor> {
            match valid {
                Some(v) => y.broadcast_mul(&v.unsqueeze(2)?.to_dtype(y.dtype())?),
                None => Ok(y),
            }
        };
        let qkv = keep_as(lin(&self.qkv, x, up(|l| &l.qkv))?)?;
        let z = lin(&self.z, x, up(|l| &l.z))?.to_dtype(DType::F32)?;
        let (bb, aa) = (self.b.forward(x)?.to_dtype(DType::F32)?, self.a.forward(x)?.to_dtype(DType::F32)?);
        let held = state.as_ref().and_then(|s| s.as_ref());
        let past = match held {
            Some(s) => s.conv.to_dtype(qkv.dtype())?,
            None => Tensor::zeros((b, w - 1, cd), qkv.dtype(), x.device())?,
        };
        // The causal depthwise convolution: position i reads inputs i − (width − 1) .. i.
        let ext = Tensor::cat(&[&past, &qkv], 1)?;
        let conv = self.conv.to_dtype(qkv.dtype())?;
        let mut y = ext.narrow(1, 0, t)?.broadcast_mul(&conv.narrow(1, 0, 1)?.squeeze(1)?)?;
        for j in 1..w {
            y = (y + ext.narrow(1, j, t)?.broadcast_mul(&conv.narrow(1, j, 1)?.squeeze(1)?)?)?;
        }
        let y = candle_nn::ops::silu(&y)?.to_dtype(DType::F32)?;
        let l2 = |x: Tensor, s: f64| -> Result<Tensor> { x.broadcast_div(&(x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?)? * s };
        // Each key head's query and key, repeated for the value heads in a row that share it (as `transformers`'
        // repeat_interleave over the heads).
        let shared = |x: Tensor| -> Result<Tensor> {
            if kh == nh {
                return Ok(x);
            }
            x.unsqueeze(3)?.expand((b, t, kh, nh / kh, dk))?.reshape((b, t, nh, dk))
        };
        let q = shared(l2(y.narrow(2, 0, kh * dk)?.reshape((b, t, kh, dk))?, 1.0 / (dk as f64).sqrt())?)?;
        let k = shared(l2(y.narrow(2, kh * dk, kh * dk)?.reshape((b, t, kh, dk))?, 1.0)?)?;
        let v = y.narrow(2, 2 * kh * dk, nh * dv)?.reshape((b, t, nh, dv))?;
        let beta = keep(candle_nn::ops::sigmoid(&bb)?)?;
        // softplus(a + dt_bias), as log(1 + e^x) without overflow.
        let xa = aa.broadcast_add(&self.dt_bias)?;
        let softplus = (xa.relu()? + (xa.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let g = keep(softplus.broadcast_mul(&self.neg_a)?)?;
        let heads_first = |x: Tensor| x.transpose(1, 2)?.contiguous();
        let (q, k, v, beta, g) = (heads_first(q)?, heads_first(k)?, heads_first(v)?, heads_first(beta)?, heads_first(g)?);
        let mem = held.map(|s| s.mem.clone());
        let (o, mem) = if t <= ONE_BY_ONE { recurrent(&q, &k, &v, &g, &beta, mem)? } else { chunked(&q, &k, &v, &g, &beta, mem)? };
        if let Some(s) = state {
            *s = Some(DeltaState { conv: ext.narrow(1, t, w - 1)?.to_dtype(DType::F32)?.contiguous()?, mem });
        }
        // [b, heads, t, dv] -> [b, t, heads, dv]: each head's output RMS-normed, times the weights and SiLU(z).
        let o = o.transpose(1, 2)?;
        let inv = (o.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?.recip()?;
        let o = (o.broadcast_mul(&inv)?.broadcast_mul(&self.norm)? * candle_nn::ops::silu(&z.reshape((b, t, nh, dv))?)?)?;
        let o = o.reshape((b, t, nh * dv))?.to_dtype(x.dtype())?;
        lin(&self.out, &o, up(|l| &l.out))
    }
}

/// The delta rule one position at a time: `q`, `k` `[b, h, t, dk]`, `v` `[b, h, t, dv]`, `g` (log decay) and `beta`
/// `[b, h, t]`, from memory `mem` `[b, h, dk, dv]` (zero if none). Returns the outputs `[b, h, t, dv]` and the memory
/// after.
pub(crate) fn recurrent(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor, mem: Option<Tensor>) -> Result<(Tensor, Tensor)> {
    let (b, h, t, dk) = q.dims4()?;
    let dv = v.dim(3)?;
    let mut s = match mem {
        Some(m) => m,
        None => Tensor::zeros((b, h, dk, dv), DType::F32, q.device())?,
    };
    let mut outs = Vec::with_capacity(t);
    for i in 0..t {
        let (qi, ki, vi) = (q.narrow(2, i, 1)?, k.narrow(2, i, 1)?, v.narrow(2, i, 1)?);
        let (gi, bi) = (g.narrow(2, i, 1)?.exp()?.unsqueeze(3)?, beta.narrow(2, i, 1)?.unsqueeze(3)?);
        s = s.broadcast_mul(&gi)?;
        let delta = (vi - ki.matmul(&s)?)?.broadcast_mul(&bi)?;
        s = (s + ki.transpose(2, 3)?.matmul(&delta)?)?;
        outs.push(qi.matmul(&s)?);
    }
    Ok((Tensor::cat(&outs, 2)?, s))
}

/// Lower-triangular masks `[CHUNK, CHUNK]`: with the diagonal, and without.
fn masks(dev: &Device) -> Result<(Tensor, Tensor)> {
    let lower: Vec<f32> = (0..CHUNK).flat_map(|i| (0..CHUNK).map(move |j| if j <= i { 1.0 } else { 0.0 })).collect();
    let strict: Vec<f32> = (0..CHUNK).flat_map(|i| (0..CHUNK).map(move |j| if j < i { 1.0 } else { 0.0 })).collect();
    Ok((Tensor::from_vec(lower, (CHUNK, CHUNK), dev)?, Tensor::from_vec(strict, (CHUNK, CHUNK), dev)?))
}

/// The inverse of each unit lower-triangular `m` `[n, c, c]` (`c` a power of two), block by block: with the inverses
/// X₁₁ and X₂₂ of the two diagonal halves, the lower-left block is −X₂₂·M₂₁·X₁₁. Every step is a matrix product, so it
/// keeps the gradient, and every block is the true inverse's (no series whose terms could grow and cancel).
pub(crate) fn inverse_unit_lower(m: &Tensor) -> Result<Tensor> {
    let (n, c, _) = m.dims3()?;
    let dev = m.device();
    // Inverses of the diagonal blocks of size s, `[n, c / s, s, s]`; of size 1, ones.
    let mut x = Tensor::ones((n, c, 1, 1), DType::F32, dev)?;
    let mut s = 1;
    while s < c {
        let pairs = c / (2 * s);
        // Each pair's diagonal block of size 2s: M reshaped `[n, pairs, 2s, pairs, 2s]`, the pair's own columns kept.
        let same: Vec<f32> = (0..pairs).flat_map(|p| (0..pairs).map(move |q| if p == q { 1.0 } else { 0.0 })).collect();
        let same = Tensor::from_vec(same, (1, pairs, 1, pairs, 1), dev)?;
        let diag = m.reshape((n, pairs, 2 * s, pairs, 2 * s))?.broadcast_mul(&same)?.sum(3)?;
        let m21 = diag.narrow(2, s, s)?.narrow(3, 0, s)?.contiguous()?;
        let x4 = x.reshape((n, pairs, 2, s, s))?;
        let (x11, x22) = (x4.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?, x4.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?);
        let flat = |t: &Tensor| t.reshape((n * pairs, s, s));
        let x21 = flat(&x22)?.matmul(&flat(&m21)?)?.matmul(&flat(&x11)?)?.neg()?.reshape((n, pairs, s, s))?;
        let top = Tensor::cat(&[&x11, &Tensor::zeros((n, pairs, s, s), DType::F32, dev)?], 3)?;
        let bottom = Tensor::cat(&[&x21, &x22], 3)?;
        x = Tensor::cat(&[&top, &bottom], 2)?;
        s *= 2;
    }
    x.reshape((n, c, c))
}

/// The delta rule over chunks of `CHUNK` positions (as `recurrent`, same arguments and results). Within a chunk,
/// with Γ the decays between positions (e^{g_i − g_j}, `g` summed within the chunk), the updates are the WY form:
/// W = (I + strictly-lower(β kkᵀ ⊙ Γ))⁻¹, the chunk's effective values W·βv and keys W·(βk ⊙ e^g); then each chunk reads
/// the memory left by the ones before and adds its own.
pub(crate) fn chunked(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor, mem: Option<Tensor>) -> Result<(Tensor, Tensor)> {
    let (b, h, t, dk) = q.dims4()?;
    let dv = v.dim(3)?;
    let dev = q.device();
    let n = t.div_ceil(CHUNK);
    let pad = n * CHUNK - t;
    // Padding at the end: β = 0 and no decay, so it changes nothing.
    let padded = |x: &Tensor| if pad > 0 { x.pad_with_zeros(2, 0, pad) } else { Ok(x.clone()) };
    let bh = b * h;
    let q = padded(q)?.reshape((bh, n, CHUNK, dk))?;
    let k = padded(k)?.reshape((bh, n, CHUNK, dk))?;
    let v = padded(v)?.reshape((bh, n, CHUNK, dv))?;
    let beta = padded(beta)?.reshape((bh, n, CHUNK))?;
    let g = padded(g)?.reshape((bh, n, CHUNK))?;
    let (lower, strict) = masks(dev)?;
    // g summed along each chunk (a product with the upper-triangular ones, so it keeps the gradient).
    let gc = g.broadcast_matmul(&lower.t()?)?;
    let diff = gc.unsqueeze(3)?.broadcast_sub(&gc.unsqueeze(2)?)?;
    let decay = diff.broadcast_mul(&lower)?.exp()?.broadcast_mul(&lower)?;
    let kb = k.broadcast_mul(&beta.unsqueeze(3)?)?;
    let vb = v.broadcast_mul(&beta.unsqueeze(3)?)?;
    let flat = |x: &Tensor, d: usize| x.reshape((bh * n, CHUNK, d));
    let l = (flat(&kb, dk)?.matmul(&flat(&k, dk)?.t()?)?.reshape((bh, n, CHUNK, CHUNK))? * &decay)?.broadcast_mul(&strict)?;
    let eye = Tensor::eye(CHUNK, DType::F32, dev)?;
    let w = inverse_unit_lower(&flat(&l.broadcast_add(&eye)?, CHUNK)?)?;
    let eg = gc.exp()?.unsqueeze(3)?;
    let u = w.matmul(&flat(&vb, dv)?)?.reshape((bh, n, CHUNK, dv))?;
    let wk = w.matmul(&flat(&kb.broadcast_mul(&eg)?, dk)?)?.reshape((bh, n, CHUNK, dk))?;
    // Within each chunk, queries against keys with their decays; the queries decayed from the chunk's start; the keys
    // decayed to its end.
    let att = (flat(&q, dk)?.matmul(&flat(&k, dk)?.t()?)?.reshape((bh, n, CHUNK, CHUNK))? * &decay)?;
    let qg = q.broadcast_mul(&eg)?;
    let last = gc.narrow(2, CHUNK - 1, 1)?;
    let kd = k.broadcast_mul(&last.broadcast_sub(&gc)?.exp()?.unsqueeze(3)?)?;
    let mut s = match mem {
        Some(m) => m.reshape((bh, dk, dv))?,
        None => Tensor::zeros((bh, dk, dv), DType::F32, dev)?,
    };
    let mut outs = Vec::with_capacity(n);
    let at = |x: &Tensor, i: usize| -> Result<Tensor> { x.narrow(1, i, 1)?.squeeze(1)?.contiguous() };
    for i in 0..n {
        let fresh = (at(&u, i)? - at(&wk, i)?.matmul(&s)?)?;
        outs.push((at(&qg, i)?.matmul(&s)? + at(&att, i)?.matmul(&fresh)?)?);
        let fall = at(&last, i)?.exp()?.unsqueeze(2)?;
        s = (s.broadcast_mul(&fall)? + at(&kd, i)?.t()?.matmul(&fresh)?)?;
    }
    let o = Tensor::stack(&outs, 1)?.reshape((bh, n * CHUNK, dv))?.narrow(1, 0, t)?.reshape((b, h, t, dv))?;
    Ok((o, s.reshape((b, h, dk, dv))?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand(shape: &[usize], dev: &Device) -> Tensor {
        Tensor::randn(0f32, 1.0, shape, dev).unwrap()
    }

    fn unit(x: Tensor) -> Tensor {
        x.broadcast_div(&x.sqr().unwrap().sum_keepdim(D::Minus1).unwrap().sqrt().unwrap()).unwrap()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
    }

    #[test]
    fn block_inverse_is_the_inverse() {
        let dev = Device::Cpu;
        let (_, strict) = masks(&dev).unwrap();
        let m = (rand(&[3, CHUNK, CHUNK], &dev).broadcast_mul(&strict).unwrap() * 0.3).unwrap().broadcast_add(&Tensor::eye(CHUNK, DType::F32, &dev).unwrap()).unwrap();
        let x = inverse_unit_lower(&m).unwrap();
        let eye = Tensor::eye(CHUNK, DType::F32, &dev).unwrap().unsqueeze(0).unwrap().broadcast_as((3, CHUNK, CHUNK)).unwrap();
        assert!(max_diff(&m.matmul(&x).unwrap(), &eye) < 1e-4);
    }

    /// Chunks give what one position at a time gives, for a length that isn't a whole number of chunks, from a memory
    /// already holding something, with keys that repeat (where a series for the inverse would lose its digits).
    #[test]
    fn chunks_match_one_by_one() {
        let dev = Device::Cpu;
        let (b, h, t, dk, dv) = (2, 3, 2 * CHUNK + 17, 16, 8);
        let q = unit(rand(&[b, h, t, dk], &dev));
        let mut k = unit(rand(&[b, h, t, dk], &dev));
        // The same key for 40 positions in a row.
        let same = k.narrow(2, 5, 1).unwrap().broadcast_as((b, h, 40, dk)).unwrap().contiguous().unwrap();
        k = Tensor::cat(&[&k.narrow(2, 0, 5).unwrap(), &same, &k.narrow(2, 45, t - 45).unwrap()], 2).unwrap();
        let v = rand(&[b, h, t, dv], &dev);
        let g = (candle_nn::ops::sigmoid(&rand(&[b, h, t], &dev)).unwrap() * -0.3).unwrap();
        let beta = candle_nn::ops::sigmoid(&rand(&[b, h, t], &dev)).unwrap();
        let mem = rand(&[b, h, dk, dv], &dev);
        let (o1, m1) = recurrent(&q, &k, &v, &g, &beta, Some(mem.clone())).unwrap();
        let (o2, m2) = chunked(&q, &k, &v, &g, &beta, Some(mem)).unwrap();
        assert!(max_diff(&o1, &o2) < 1e-3, "outputs differ by {}", max_diff(&o1, &o2));
        assert!(max_diff(&m1, &m2) < 1e-3, "memories differ by {}", max_diff(&m1, &m2));
    }
}
