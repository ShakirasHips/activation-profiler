//! Product-key memory layers for packages (Lample et al., 2019; "Memory Layers at Scale", Berges et al., 2024): a
//! table of `keys²` value rows next to a layer's FFN, of which each token reads only `topk`, so a package can hold
//! millions of parameters for facts while a token costs about as much as a small matrix product.
//!
//! A token's query (from the FFN's normed input) is split into two halves, each RMS-normalised and scored against
//! its own `keys` sub-keys. The best `topk` of each half give `topk²` candidate slots (`i·keys + j`, scored by the
//! sum), whose best `topk` are exactly the best `topk` of all `keys²` slots. Their value rows are mixed by the
//! softmax of those scores; with several heads (each its own query and sub-keys, one shared table) the heads'
//! mixes add up. If values are narrower than the model, a matrix (`out`) maps them up. The result is added to the
//! FFN's output. Values start at zero, so a new memory changes nothing.
//!
//! Values train sparsely (sparse memory finetuning, Lin et al., 2025): each step only the `train_slots` slots this
//! batch reads most out of proportion to ordinary text (`Background`, TF-IDF) move, with Adam kept per row
//! (`SparseAdam`), so what the base does elsewhere stays as it was. Query, sub-keys and `out` train densely.

use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};
use serde::{Deserialize, Serialize};

/// A memory layer's shape, as `pack.json` records it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct MemoryInfo {
    /// The layers that get a memory (each its own).
    pub layers: Vec<usize>,
    /// Sub-keys per query half: `keys²` slots.
    pub keys: usize,
    pub heads: usize,
    /// Query size per head (both halves).
    pub key_dim: usize,
    /// Value row size; below the model's hidden size, `out` maps it up.
    pub value_dim: usize,
    /// Slots each head reads per token.
    pub topk: usize,
}

impl MemoryInfo {
    pub fn slots(&self) -> usize {
        self.keys * self.keys
    }

    pub fn check(&self, n_layers: usize) -> Result<()> {
        if self.layers.is_empty() || self.layers.iter().any(|&l| l >= n_layers) {
            bail!("memory layers {:?}: the model has layers 0..{n_layers}", self.layers);
        }
        if self.key_dim % 2 != 0 || self.topk == 0 || self.topk > self.keys {
            bail!("memory: key_dim must be even and topk between 1 and keys ({})", self.keys);
        }
        if self.slots() > 1 << 24 {
            // Slot ids are worked out in f32.
            bail!("memory: at most 4,096 keys (16.7M slots)");
        }
        Ok(())
    }
}

/// One layer's memory as the forward pass uses it (in `Masks::memory`).
#[derive(Clone)]
pub struct Memory {
    /// `[heads · key_dim, hidden]`, f32.
    pub query: Tensor,
    /// `[heads, 2, keys, key_dim / 2]`, f32.
    pub keys: Tensor,
    /// `[keys², value_dim]`, in the model's dtype.
    pub values: Tensor,
    /// `[hidden, value_dim]`, if values are narrower than the model.
    pub out: Option<Tensor>,
    pub topk: usize,
    /// Every lookup's slot ids `[heads, tokens, topk]` (U32) and their weights (the softmax, f32, same shape) are
    /// pushed here, if set.
    pub trace: Option<Arc<Mutex<Vec<(Tensor, Tensor)>>>>,
    /// Sums over tokens of the memory output's, the FFN output's and the residual stream's norms, and the token
    /// count, if set (see `add`).
    pub norms: Option<Arc<Mutex<[f64; 4]>>>,
}

impl Memory {
    /// The slots each head reads for each token of `x` `[b, t, hidden]`, `[heads, b·t, topk]` (U32), and their
    /// scores (before the softmax), `[heads, b·t, topk]` f32.
    pub fn lookup(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, t, hid) = x.dims3()?;
        let (h, _, n, hk) = self.keys.dims4()?;
        let k = self.topk;
        let q = x.reshape((b * t, hid))?.to_dtype(DType::F32)?.matmul(&self.query.t()?)?.reshape((b * t, h, 2, hk))?;
        let q = q.broadcast_div(&(q.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?)?;
        // [h, 2, b·t, keys]: every half's score against its sub-keys.
        let s = q.permute((1, 2, 0, 3))?.contiguous()?.matmul(&self.keys.transpose(2, 3)?.contiguous()?)?;
        let idx = s.arg_sort_last_dim(false)?.narrow(D::Minus1, 0, k)?.contiguous()?;
        let top = s.gather(&idx, D::Minus1)?;
        let half = |x: &Tensor, i: usize| x.narrow(1, i, 1)?.squeeze(1);
        let comb = half(&top, 0)?.unsqueeze(3)?.broadcast_add(&half(&top, 1)?.unsqueeze(2)?)?.reshape((h, b * t, k * k))?;
        let (i1, i2) = (half(&idx, 0)?.to_dtype(DType::F32)?, half(&idx, 1)?.to_dtype(DType::F32)?);
        let cand = (i1.unsqueeze(3)? * n as f64)?.broadcast_add(&i2.unsqueeze(2)?)?.reshape((h, b * t, k * k))?;
        let pick = comb.contiguous()?.arg_sort_last_dim(false)?.narrow(D::Minus1, 0, k)?.contiguous()?;
        let slots = cand.contiguous()?.gather(&pick, D::Minus1)?.to_dtype(DType::U32)?;
        Ok((slots, comb.contiguous()?.gather(&pick, D::Minus1)?))
    }

    /// `ffn` (the FFN's output for its normed input `x`) with the memory's output added, recording both sizes and
    /// that of the residual stream `resid` they are added to, if `norms` is set.
    pub fn add(&self, x: &Tensor, ffn: &Tensor, resid: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let y = self.forward(x)?;
        if let Some(n) = &self.norms {
            // Position 0 left out: many layers write a huge "attention sink" vector there.
            let (b, t, _) = x.dims3()?;
            let skip = (t > 1) as usize;
            let sum = |v: &Tensor| -> candle_core::Result<f64> { v.narrow(1, skip, t - skip)?.to_dtype(DType::F32)?.sqr()?.sum(D::Minus1)?.sqrt()?.sum_all()?.to_scalar::<f32>().map(f64::from) };
            let (ya, fa, ra) = (sum(&y)?, sum(ffn)?, resid.map(sum).transpose()?.unwrap_or(0.0));
            let mut n = n.lock().unwrap();
            for (s, v) in n.iter_mut().zip([ya, fa, ra, (b * (t - skip)) as f64]) {
                *s += v;
            }
        }
        ffn + y
    }

    /// The memory's output for `x` `[b, t, hidden]`, in `x`'s dtype.
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, hid) = x.dims3()?;
        let (slots, scores) = self.lookup(x)?;
        let w = candle_nn::ops::softmax(&scores, D::Minus1)?;
        if let Some(tr) = &self.trace {
            tr.lock().unwrap().push((slots.detach(), w.detach()));
        }
        let (h, bt, k) = slots.dims3()?;
        let dv = self.values.dim(1)?;
        let w = w.to_dtype(self.values.dtype())?;
        let rows = self.values.index_select(&slots.flatten_all()?, 0)?.reshape((h, bt, k, dv))?;
        let mut y = rows.broadcast_mul(&w.unsqueeze(3)?)?.sum(2)?.sum(0)?;
        if let Some(o) = &self.out {
            y = y.matmul(&o.t()?)?;
        }
        Ok(y.reshape((b, t, hid))?.to_dtype(x.dtype())?)
    }
}

/// One layer's memory as trainable variables (f32).
pub struct MemoryVars {
    pub layer: usize,
    pub query: Var,
    pub keys: Var,
    pub values: Var,
    pub out: Option<Var>,
    pub trace: Arc<Mutex<Vec<(Tensor, Tensor)>>>,
    pub norms: Arc<Mutex<[f64; 4]>>,
}

impl MemoryVars {
    /// A new memory for layer `layer` of a model of `hidden`: query, sub-keys and `out` random, values zero.
    pub fn new(info: &MemoryInfo, layer: usize, hidden: usize, dev: &Device) -> Result<Self> {
        let (h, kd) = (info.heads, info.key_dim);
        let var = |t: Tensor| Var::from_tensor(&t);
        Ok(Self {
            layer,
            query: var((Tensor::randn(0f32, 1.0, (h * kd, hidden), dev)? / (hidden as f64).sqrt())?)?,
            // Each query half has RMS 1, so sub-key entries of std 1/√(kd/2) give scores of about unit size.
            keys: var((Tensor::randn(0f32, 1.0, (h, 2, info.keys, kd / 2), dev)? / (kd as f64 / 2.0).sqrt())?)?,
            values: var(Tensor::zeros((info.slots(), info.value_dim), DType::F32, dev)?)?,
            out: (info.value_dim != hidden).then(|| var((Tensor::randn(0f32, 1.0, (hidden, info.value_dim), dev)? / (info.value_dim as f64).sqrt())?)).transpose()?,
            trace: Default::default(),
            norms: Default::default(),
        })
    }

    /// Everything but the values, which `SparseAdam` trains.
    pub fn dense_vars(&self) -> Vec<Var> {
        let mut v = vec![self.query.clone(), self.keys.clone()];
        v.extend(self.out.clone());
        v
    }

    pub fn params(&self) -> usize {
        self.dense_vars().iter().map(|v| v.elem_count()).sum::<usize>() + self.values.elem_count()
    }

    /// The memory in `dtype` for the forward pass, recording its lookups if `trace` and its output's size if
    /// `norms` (see `take_norms`).
    pub fn memory(&self, info: &MemoryInfo, dtype: DType, trace: bool, norms: bool) -> Result<Memory> {
        Ok(Memory {
            query: self.query.as_tensor().clone(),
            keys: self.keys.as_tensor().clone(),
            values: self.values.as_tensor().to_dtype(dtype)?,
            out: self.out.as_ref().map(|o| o.as_tensor().to_dtype(dtype)).transpose()?,
            topk: info.topk,
            trace: trace.then(|| self.trace.clone()),
            norms: norms.then(|| self.norms.clone()),
        })
    }

    /// The lookups recorded since the last call: slot ids and weights, each `[heads, b·t, topk]`.
    pub fn take_lookups(&self) -> Vec<(Tensor, Tensor)> {
        std::mem::take(&mut *self.trace.lock().unwrap())
    }

    /// The mean norm per token of the memory's output, the FFN's output and the residual stream since the last call.
    pub fn take_norms(&self) -> [f64; 3] {
        let n = std::mem::take(&mut *self.norms.lock().unwrap());
        [n[0] / n[3], n[1] / n[3], n[2] / n[3]]
    }

    /// The slot ids read since the last call, at the positions (of the batch's `b·t`, row-major) `keep` marks
    /// (`None`: all).
    pub fn take_trace(&self, keep: Option<&[bool]>) -> Result<Vec<u32>> {
        let v = std::mem::take(&mut *self.trace.lock().unwrap());
        let mut ids = Vec::new();
        for (t, _) in v {
            let (h, bt, k) = t.dims3()?;
            let all = t.flatten_all()?.to_vec1::<u32>()?;
            if let Some(keep) = keep {
                if keep.len() != bt {
                    bail!("trace of {bt} positions, but {} marked", keep.len());
                }
            }
            for hh in 0..h {
                for p in (0..bt).filter(|&p| keep.is_none_or(|k| k[p])) {
                    ids.extend_from_slice(&all[(hh * bt + p) * k..(hh * bt + p + 1) * k]);
                }
            }
        }
        Ok(ids)
    }
}

/// How often ordinary text reads each slot: in how many of `windows` background windows it was read.
pub struct Background {
    pub windows: usize,
    pub df: Vec<u32>,
}

impl Background {
    /// From each background window's slot ids.
    pub fn new(slots: usize, per_window: &[Vec<u32>]) -> Self {
        let mut df = vec![0u32; slots];
        let mut seen = vec![usize::MAX; slots];
        for (w, ids) in per_window.iter().enumerate() {
            for &i in ids {
                if seen[i as usize] != w {
                    seen[i as usize] = w;
                    df[i as usize] += 1;
                }
            }
        }
        Self { windows: per_window.len(), df }
    }

    /// The slots this batch read (`ids`) to train: the `top` with the highest TF-IDF (the share of the batch's
    /// reads × ln((windows + 1) / (background windows reading it + 1))), or all of them if `top` is 0. Sorted.
    pub fn pick(&self, ids: &[u32], top: usize) -> Vec<u32> {
        let mut count = std::collections::HashMap::<u32, u32>::new();
        for &i in ids {
            *count.entry(i).or_default() += 1;
        }
        let mut c: Vec<(u32, u32)> = count.into_iter().collect();
        if top > 0 && c.len() > top {
            let idf = |i: u32| ((self.windows + 1) as f64 / (self.df[i as usize] + 1) as f64).ln();
            let score = |&(i, n): &(u32, u32)| n as f64 * idf(i);
            c.sort_by(|a, b| score(b).total_cmp(&score(a)).then(a.0.cmp(&b.0)));
            c.truncate(top);
        }
        let mut v: Vec<u32> = c.into_iter().map(|(i, _)| i).collect();
        v.sort_unstable();
        v
    }
}

/// Adam on chosen rows of one matrix only (as PyTorch's SparseAdam): rows not chosen keep their values and their
/// moments, and each row's bias correction counts its own steps.
pub struct SparseAdam {
    m: Tensor,
    v: Tensor,
    steps: Vec<u32>,
    pub lr: f64,
    b1: f64,
    b2: f64,
    eps: f64,
}

impl SparseAdam {
    pub fn new(var: &Var, lr: f64) -> Result<Self> {
        let t = var.as_tensor();
        Ok(Self { m: t.zeros_like()?, v: t.zeros_like()?, steps: vec![0; t.dim(0)?], lr, b1: 0.9, b2: 0.999, eps: 1e-8 })
    }

    /// How many rows have been updated at least once.
    pub fn rows_trained(&self) -> usize {
        self.steps.iter().filter(|&&s| s > 0).count()
    }

    /// Updates `rows` (sorted, no repeats) of `var` from its full gradient `grad`.
    pub fn step(&mut self, var: &Var, grad: &Tensor, rows: &[u32]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let dev = var.device();
        let idx = Tensor::new(rows, dev)?;
        let g = grad.index_select(&idx, 0)?;
        let (m0, v0) = (self.m.index_select(&idx, 0)?, self.v.index_select(&idx, 0)?);
        let m1 = ((&m0 * self.b1)? + (&g * (1.0 - self.b1))?)?;
        let v1 = ((&v0 * self.b2)? + (g.sqr()? * (1.0 - self.b2))?)?;
        let (mut c1, mut c2) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for &r in rows {
            let s = &mut self.steps[r as usize];
            *s += 1;
            c1.push((self.lr / (1.0 - self.b1.powi(*s as i32))) as f32);
            c2.push((1.0 / (1.0 - self.b2.powi(*s as i32))) as f32);
        }
        let col = |c: Vec<f32>| Tensor::from_vec(c, (rows.len(), 1), dev);
        let upd = m1.broadcast_mul(&col(c1)?)?.div(&(v1.broadcast_mul(&col(c2)?)?.sqrt()? + self.eps)?)?;
        var.set(&var.as_tensor().index_add(&idx, &upd.neg()?, 0)?)?;
        self.m = self.m.index_add(&idx, &(m1 - m0)?, 0)?;
        self.v = self.v.index_add(&idx, &(v1 - v0)?, 0)?;
        Ok(())
    }
}

/// A fact book's shape, as `pack.json` records it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FactBookInfo {
    pub layer: usize,
    /// A token gets a fact's edit where its FFN input's cosine to the fact's key is at least this, and at least the
    /// fact's own limit.
    pub threshold: f64,
    pub facts: usize,
}

/// Facts written one at a time (`factmem`) as a key and an edit each, as in GRACE (Hartvigsen et al., 2023): a
/// token whose FFN input at `layer` points within `threshold` cosine of a fact's key gets that fact's edit added to
/// the FFN's output (every fact that close, summed). Every other token is left exactly as it was, however many
/// facts there are, unlike a product-key memory, where every token reads some slots. Each fact also has a limit of
/// its own (`limits`), set when it is written just above the closest its key comes to tokens it mustn't fire at, so
/// a key for a common subject doesn't fire at every mention of it.
pub struct FactBookVars {
    pub layer: usize,
    /// `[facts, hidden]`, unit rows; `None` while empty.
    pub keys: Option<Tensor>,
    /// `[facts, hidden]`.
    pub values: Option<Tensor>,
    /// `[facts]`.
    pub limits: Option<Tensor>,
    pub threshold: f64,
    pub trace: Arc<Mutex<Vec<(Tensor, Tensor)>>>,
    /// Ordinary tokens' FFN inputs as unit rows `[tokens, hidden]`, which a new fact's key mustn't fire at (not
    /// saved; `factmem::set_background`).
    pub background: Option<Tensor>,
}

/// A fact book as the model runs it (`Masks::facts`).
#[derive(Clone)]
pub struct FactBook {
    /// `[hidden, facts]`.
    keys_t: Option<Tensor>,
    values: Option<Tensor>,
    /// `[facts]`: each fact's limit, or the threshold if that is higher.
    limits: Option<Tensor>,
    /// Records each forward's FFN input and output (f32).
    trace: Option<Arc<Mutex<Vec<(Tensor, Tensor)>>>>,
}

/// `x` `[.., hidden]` scaled to unit rows.
pub fn unit(x: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_div(&(x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? + 1e-12)?)
}

impl FactBook {
    /// Each token's cosine to each fact's key, `[b, t, facts]`, for the FFN input `x` `[b, t, hidden]`.
    pub fn cosines(&self, x: &Tensor) -> candle_core::Result<Option<Tensor>> {
        self.keys_t.as_ref().map(|k| unit(&x.to_dtype(DType::F32)?)?.broadcast_matmul(k)).transpose()
    }

    /// `ffn` plus the edit of the nearest fact whose key `x` is close enough to.
    pub fn add(&self, x: &Tensor, ffn: &Tensor) -> candle_core::Result<Tensor> {
        if let Some(t) = &self.trace {
            t.lock().unwrap().push((x.detach().to_dtype(DType::F32)?, ffn.detach().to_dtype(DType::F32)?));
        }
        let (Some(cos), Some(v)) = (self.cosines(x)?, &self.values) else { return Ok(ffn.clone()) };
        let Some(l) = &self.limits else { return Ok(ffn.clone()) };
        // Only the nearest key that fires counts, as in GRACE: each edit was worked out alone, so the sum of
        // several (a common subject's facts) is something none of them was checked against.
        let on = cos.broadcast_ge(l)?;
        let masked = on.where_cond(&cos, &cos.ones_like()?.affine(0.0, -2.0)?)?;
        let best = masked.broadcast_ge(&masked.max_keepdim(D::Minus1)?)?;
        let gate = (on.to_dtype(DType::F32)? * best.to_dtype(DType::F32)?)?;
        if std::env::var_os("FACT_TRACE").is_some() {
            let (g, c, lim) = (gate.flatten_to(1)?.to_vec2::<f32>()?, cos.flatten_to(1)?.to_vec2::<f32>()?, l.to_vec1::<f32>()?);
            for (p, row) in g.iter().enumerate() {
                if let Some(i) = row.iter().position(|&x| x > 0.0) {
                    eprintln!("TRACE pos {p}: fact {i} cos {:.3} limit {:.3}", c[p][i], lim[i]);
                }
            }
        }
        ffn + gate.broadcast_matmul(v)?.to_dtype(ffn.dtype())?
    }
}

impl FactBookVars {
    pub fn new(layer: usize, threshold: f64) -> Self {
        Self { layer, keys: None, values: None, limits: None, threshold, trace: Default::default(), background: None }
    }

    pub fn len(&self) -> usize {
        self.keys.as_ref().map_or(0, |k| k.dim(0).unwrap_or(0))
    }

    pub fn info(&self) -> FactBookInfo {
        FactBookInfo { layer: self.layer, threshold: self.threshold, facts: self.len() }
    }

    /// The book to run, recording its inputs and FFN outputs if `trace` (`take_trace`).
    pub fn book(&self, trace: bool) -> candle_core::Result<FactBook> {
        Ok(FactBook {
            keys_t: self.keys.as_ref().map(|k| k.t()?.contiguous()).transpose()?,
            values: self.values.clone(),
            limits: self.limits.as_ref().map(|l| l.clamp(self.threshold, f64::INFINITY)).transpose()?,
            trace: trace.then(|| self.trace.clone()),
        })
    }

    pub fn take_trace(&self) -> Vec<(Tensor, Tensor)> {
        std::mem::take(&mut *self.trace.lock().unwrap())
    }

    /// Adds a fact: `key` `[hidden]` (made a unit vector), its edit `value` `[hidden]` and its own `limit`.
    pub fn push(&mut self, key: &Tensor, value: &Tensor, limit: f64) -> Result<()> {
        let (k, v) = (unit(&key.to_dtype(DType::F32)?)?.unsqueeze(0)?, value.to_dtype(DType::F32)?.unsqueeze(0)?);
        let l = Tensor::new(&[limit as f32], k.device())?;
        self.limits = Some(match &self.limits {
            Some(ls) => Tensor::cat(&[ls, &l], 0)?,
            None => l,
        });
        self.keys = Some(match &self.keys {
            Some(ks) => Tensor::cat(&[ks, &k], 0)?,
            None => k,
        });
        self.values = Some(match &self.values {
            Some(vs) => Tensor::cat(&[vs, &v], 0)?,
            None => v,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> MemoryInfo {
        MemoryInfo { layers: vec![0], keys: 16, heads: 2, key_dim: 8, value_dim: 6, topk: 4 }
    }

    /// A fact book adds a fact's edit exactly where a token is within the threshold of its key (several facts'
    /// edits summed), and nothing anywhere else; empty, it changes nothing.
    #[test]
    fn fact_book_fires_only_near_its_keys() {
        let dev = Device::Cpu;
        let mut fb = FactBookVars::new(0, 0.9);
        let ffn = Tensor::randn(0f32, 1.0, (1, 4, 3), &dev).unwrap();
        let x = Tensor::new(&[[[1f32, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, -1.0]]], &dev).unwrap();
        let same = |a: &Tensor, b: &Tensor| (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-6;
        assert!(same(&fb.book(false).unwrap().add(&x, &ffn).unwrap(), &ffn));
        fb.push(&Tensor::new(&[3f32, 0.0, 0.0], &dev).unwrap(), &Tensor::new(&[1f32, 2.0, 3.0], &dev).unwrap(), 0.0).unwrap();
        fb.push(&Tensor::new(&[1f32, 1.05, 0.0], &dev).unwrap(), &Tensor::new(&[10f32, 0.0, 0.0], &dev).unwrap(), 0.95).unwrap();
        let y = fb.book(false).unwrap().add(&x, &ffn).unwrap();
        let d = (y - &ffn).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        let d: Vec<Vec<f32>> = d.iter().map(|r| r.iter().map(|v| (v * 1e4).round() / 1e4).collect()).collect();
        // Token 0 is the first key's direction (cos 1; cos 0.69 to the second); token 1 is near neither (cos 0
        // and 0.72); token 2 is the second's (cos 0.999, over its own limit of 0.95; 0.71 to the first); token 3 is
        // near neither.
        assert_eq!(d, vec![vec![1.0, 2.0, 3.0], vec![0.0; 3], vec![10.0, 0.0, 0.0], vec![0.0; 3]]);
        assert_eq!(fb.len(), 2);
    }

    /// The product-key search finds exactly the best `topk` of all `keys²` slots, scored by the halves' sum.
    #[test]
    fn product_keys_find_the_best_slots() {
        let dev = Device::Cpu;
        let inf = info();
        let mv = MemoryVars::new(&inf, 0, 12, &dev).unwrap();
        let mem = mv.memory(&inf, DType::F32, false, false).unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 5, 12), &dev).unwrap();
        let (slots, scores) = mem.lookup(&x).unwrap();
        let (slots, scores) = (slots.to_vec3::<u32>().unwrap(), scores.to_vec3::<f32>().unwrap());
        // Brute force: every slot's score per head and token.
        let q: Vec<Vec<Vec<Vec<f32>>>> = (0..10).map(|t| (0..2).map(|h| (0..2).map(|p| q_at(&mem, &x, t, h, p)).collect()).collect()).collect();
        for h in 0..2 {
            for t in 0..10 {
                let sub = |p: usize, i: usize| -> f32 {
                    let k = mem.keys.get(h).unwrap().get(p).unwrap().get(i).unwrap().to_vec1::<f32>().unwrap();
                    k.iter().zip(&q[t][h][p]).map(|(a, b)| a * b).sum()
                };
                let mut all: Vec<(f32, u32)> = (0..16).flat_map(|i| (0..16).map(move |j| (i, j))).map(|(i, j)| (sub(0, i) + sub(1, j), (i * 16 + j) as u32)).collect();
                all.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut want: Vec<u32> = all[..4].iter().map(|a| a.1).collect();
                let mut got = slots[h][t].clone();
                want.sort();
                got.sort();
                assert_eq!(want, got);
                assert!((scores[h][t][0] - all[0].0).abs() < 1e-4);
            }
        }
    }

    /// Head `h`'s query half `p` for token `t` of `x`, RMS-normalised.
    fn q_at(mem: &Memory, x: &Tensor, t: usize, h: usize, p: usize) -> Vec<f32> {
        let xs = x.reshape((10, 12)).unwrap().get(t).unwrap().to_vec1::<f32>().unwrap();
        let w = mem.query.to_vec2::<f32>().unwrap();
        let q: Vec<f32> = (0..4).map(|i| w[h * 8 + p * 4 + i].iter().zip(&xs).map(|(a, b)| a * b).sum()).collect();
        let rms = (q.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-6).sqrt();
        q.iter().map(|v| v / rms).collect()
    }

    /// The output is the softmax of the chosen slots' scores times their value rows, summed over heads, through
    /// `out`; zero values give zero.
    #[test]
    fn output_mixes_the_chosen_rows() {
        let dev = Device::Cpu;
        let inf = info();
        let mv = MemoryVars::new(&inf, 0, 12, &dev).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, 3, 12), &dev).unwrap();
        assert_eq!(mv.memory(&inf, DType::F32, false, false).unwrap().forward(&x).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
        mv.values.set(&Tensor::randn(0f32, 1.0, (256, 6), &dev).unwrap()).unwrap();
        let mem = mv.memory(&inf, DType::F32, false, false).unwrap();
        let y = mem.forward(&x).unwrap().get(0).unwrap().to_vec2::<f32>().unwrap();
        let (slots, scores) = mem.lookup(&x).unwrap();
        let (slots, scores) = (slots.to_vec3::<u32>().unwrap(), scores.to_vec3::<f32>().unwrap());
        let vals = mem.values.to_vec2::<f32>().unwrap();
        let out = mem.out.as_ref().unwrap().to_vec2::<f32>().unwrap();
        for t in 0..3 {
            let mut r = vec![0f32; 6];
            for h in 0..2 {
                let m = scores[h][t].iter().fold(f32::MIN, |a, &b| a.max(b));
                let z: f32 = scores[h][t].iter().map(|s| (s - m).exp()).sum();
                for (s, &i) in scores[h][t].iter().zip(&slots[h][t]) {
                    for d in 0..6 {
                        r[d] += (s - m).exp() / z * vals[i as usize][d];
                    }
                }
            }
            for o in 0..12 {
                let want: f32 = out[o].iter().zip(&r).map(|(a, b)| a * b).sum();
                assert!((y[t][o] - want).abs() < 1e-4, "token {t}, output {o}: {} vs {want}", y[t][o]);
            }
        }
    }

    /// Gradients reach the query, sub-keys, values and `out`, and only the value rows that were read.
    #[test]
    fn gradients_reach_every_part() {
        let dev = Device::Cpu;
        let inf = info();
        let mv = MemoryVars::new(&inf, 0, 12, &dev).unwrap();
        mv.values.set(&Tensor::randn(0f32, 1.0, (256, 6), &dev).unwrap()).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, 3, 12), &dev).unwrap();
        let mem = mv.memory(&inf, DType::F32, true, false).unwrap();
        let loss = mem.forward(&x).unwrap().sqr().unwrap().sum_all().unwrap();
        let g = loss.backward().unwrap();
        for v in mv.dense_vars() {
            assert!(g.get(&v).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() > 0.0);
        }
        let read: std::collections::HashSet<u32> = mv.take_trace(None).unwrap().into_iter().collect();
        let gv = g.get(&mv.values).unwrap().abs().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap();
        for (i, s) in gv.iter().enumerate() {
            assert_eq!(*s > 0.0, read.contains(&(i as u32)), "slot {i}");
        }
    }

    /// TF-IDF prefers the slots ordinary text doesn't read, and 0 takes every slot read.
    #[test]
    fn background_picks_rare_slots() {
        let bg = Background::new(8, &[vec![1, 2], vec![1, 3], vec![1, 1, 4]]);
        assert_eq!(bg.df, vec![0, 3, 1, 1, 1, 0, 0, 0]);
        assert_eq!(bg.pick(&[1, 1, 1, 5, 2], 1), vec![5]);
        assert_eq!(bg.pick(&[1, 1, 1, 5, 2], 2), vec![2, 5]);
        assert_eq!(bg.pick(&[1, 1, 5], 0), vec![1, 5]);
    }

    /// Only the chosen rows move, their moments too; the first step is −lr·sign(gradient), as in Adam.
    #[test]
    fn sparse_adam_moves_only_chosen_rows() {
        let dev = Device::Cpu;
        let var = Var::from_tensor(&Tensor::zeros((5, 3), DType::F32, &dev).unwrap()).unwrap();
        let mut opt = SparseAdam::new(&var, 0.1).unwrap();
        let g = Tensor::new(&[[1f32, -2., 3.], [1., 1., 1.], [-1., 4., 0.5], [2., 2., 2.], [9., 9., 9.]], &dev).unwrap();
        opt.step(&var, &g, &[0, 2]).unwrap();
        let v = var.as_tensor().to_vec2::<f32>().unwrap();
        let want = [[-0.1f32, 0.1, -0.1], [0.; 3], [0.1, -0.1, -0.1], [0.; 3], [0.; 3]];
        for (r, w) in v.iter().zip(want) {
            for (a, b) in r.iter().zip(w) {
                assert!((a - b).abs() < 1e-5, "{v:?}");
            }
        }
        assert_eq!(opt.steps, vec![1, 0, 1, 0, 0]);
        assert_eq!(opt.m.get(1).unwrap().abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
    }
}
