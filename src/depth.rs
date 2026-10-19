//! Is the model smooth in depth? A residual layer computes `h + f_l(h)`, one Euler step of `dh/dt = f(h, t)`.
//! If `f_l` changed smoothly with `l`, the layers could be stored as a few functions of depth and run for any
//! number of steps. This measures how far that holds for the FFNs (post-attention norm plus MLP):
//!
//! - Swap: every layer's FFN applied to every other layer's inputs, against that layer's own output. This
//!   compares functions, so it needs no alignment.
//! - Alignment: FFN neurons have no fixed order. Permuting gate/up rows and down columns together gives the same
//!   function, and so does flipping the sign of a neuron's up row and down column. So neuron i of one layer has
//!   nothing to do with neuron i of the next. Neurons of adjacent layers are matched one to one by how strongly
//!   their activations correlate on the calibration text (Hungarian algorithm on |correlation|), and their
//!   weights are compared before and after.
//! - Interpolation: each inner layer's FFN replaced by the average of its two neighbours, aligned to it and
//!   naively by index, then measured on its own inputs and by perplexity with it in place.
//!
//! Position 0 (the attention sink, see `linearize`) is left out of the statistics but not out of perplexity.

use std::path::PathBuf;

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor};
use serde::Serialize;

use crate::metrics::{self, Comparison};
use crate::model::{LayerStats, Masks, MlpWeights, Model};
use crate::{Common, load, windows};

pub struct Settings {
    pub common: Common,
    /// Calibration text: neurons are matched on the activations it produces.
    pub data: PathBuf,
    /// Held-out text: errors and perplexity are measured on it.
    pub eval: PathBuf,
    /// Also measure perplexity with each inner layer's FFN replaced (the slow part).
    pub ppl: bool,
}

#[derive(Serialize)]
pub struct Report {
    pub model: String,
    pub data: String,
    pub eval: String,
    /// Held-out tokens the errors are measured on.
    pub tokens: usize,
    /// `swap[l][j]`: error when layer j's FFN computes layer l's FFN output from layer l's input, % of the
    /// output's energy (0 = exact, 100 = as far off as no FFN at all). `swap_scaled` lets j's output be
    /// multiplied by the best single factor first, which forgives a change of scale with depth.
    pub swap: Vec<Vec<f64>>,
    pub swap_scaled: Vec<Vec<f64>>,
    /// One per pair of adjacent layers (l, l + 1).
    pub pairs: Vec<Pair>,
    /// One per layer with a neighbour on each side.
    pub inner: Vec<Inner>,
    pub base_ppl: Option<f64>,
}

#[derive(Serialize)]
pub struct Pair {
    pub layer: usize,
    /// Mean |correlation| between matched neurons, between neurons with the same index, and of each neuron's
    /// best partner (partners may repeat, so this bounds the matched mean from above).
    pub corr_matched: f64,
    pub corr_same_index: f64,
    pub corr_best: f64,
    /// Share of matched pairs with |correlation| above 0.5.
    pub strong: f64,
    /// Cosine similarity of the gate, up and down weights, after matching and by index.
    pub cos_aligned: [f64; 3],
    pub cos_unaligned: [f64; 3],
}

#[derive(Serialize)]
pub struct Inner {
    pub layer: usize,
    /// Cosine similarity with this layer's gate, up and down weights: the previous layer's (aligned), the
    /// mean of both neighbours by index, and the mean of both neighbours aligned to this layer.
    pub cos_prev: [f64; 3],
    pub cos_mean_naive: [f64; 3],
    pub cos_mean_aligned: [f64; 3],
    /// Output error (as in `Report::swap`) of the two neighbour means.
    pub err_mean_naive: f64,
    pub err_mean_aligned: f64,
    /// Held-out comparison with the original when this layer's FFN is removed, replaced by the previous
    /// layer's, or replaced by either neighbour mean.
    pub drop: Option<Comparison>,
    pub prev: Option<Comparison>,
    pub mean_naive: Option<Comparison>,
    pub mean_aligned: Option<Comparison>,
}

/// One layer's post-attention norm and FFN in f32, the matrices transposed for `x · W`: gate and up
/// `[hidden, n]`, down `[n, hidden]`.
#[derive(Clone)]
struct Ffn {
    ln2: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

impl Ffn {
    fn of(model: &Model, l: usize) -> Result<Self> {
        let w = model.layer_weights(l);
        let t = |x: &Tensor| -> Result<Tensor> { Ok(x.to_dtype(DType::F32)?.t()?.contiguous()?) };
        Ok(Self { ln2: w.ln2.to_dtype(DType::F32)?, gate: t(&w.gate)?, up: t(&w.up)?, down: t(&w.down)? })
    }

    /// The output for inputs `x` `[m, hidden]` already scaled to RMS 1 (the norm without its gain).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_mul(&self.ln2)?;
        Ok((x.matmul(&self.gate)?.silu()? * x.matmul(&self.up)?)?.matmul(&self.down)?)
    }

    /// The same function with neuron i taken from neuron `from[i]`, its up row and down column times `sign[i]`.
    fn reorder(&self, from: &[usize], sign: &[f32]) -> Result<Self> {
        let dev = self.gate.device();
        let idx = Tensor::new(from.iter().map(|&j| j as u32).collect::<Vec<_>>(), dev)?;
        let s = Tensor::new(sign, dev)?;
        Ok(Self {
            ln2: self.ln2.clone(),
            gate: self.gate.index_select(&idx, 1)?,
            up: self.up.index_select(&idx, 1)?.broadcast_mul(&s.unsqueeze(0)?)?,
            down: self.down.index_select(&idx, 0)?.broadcast_mul(&s.unsqueeze(1)?)?,
        })
    }

    fn mean(&self, o: &Self) -> Result<Self> {
        let m = |a: &Tensor, b: &Tensor| (a + b)? * 0.5;
        Ok(Self { ln2: m(&self.ln2, &o.ln2)?, gate: m(&self.gate, &o.gate)?, up: m(&self.up, &o.up)?, down: m(&self.down, &o.down)? })
    }

    /// Cosine similarity of the gate, up and down weights with `o`'s.
    fn cos(&self, o: &Self) -> Result<[f64; 3]> {
        let c = |a: &Tensor, b: &Tensor| -> Result<f64> {
            let s = |t: Tensor| -> Result<f64> { Ok(t.sum_all()?.to_scalar::<f32>()? as f64) };
            Ok(s((a * b)?)? / (s(a.sqr()?)? * s(b.sqr()?)?).sqrt())
        };
        Ok([c(&self.gate, &o.gate)?, c(&self.up, &o.up)?, c(&self.down, &o.down)?])
    }

    /// As `Masks::mlp` weights for a model of `dtype`.
    fn weights(&self, dtype: DType) -> Result<MlpWeights> {
        let back = |t: &Tensor| -> Result<Tensor> { Ok(t.t()?.contiguous()?.to_dtype(dtype)?) };
        Ok(MlpWeights { ln2: self.ln2.to_dtype(dtype)?, gate: back(&self.gate)?, up: back(&self.up)?, down: back(&self.down)? })
    }
}

/// `x` scaled to RMS 1 along its last dimension.
fn unit_rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?)?)
}

/// Layer `l`'s (FFN input before the norm, activations, output) from the last forward pass, in f32 and
/// without position 0, each `[t - 1, ·]`.
fn captured(stats: &[LayerStats], l: usize) -> Result<[Tensor; 3]> {
    let (a, b, c) = stats[l].captured.as_ref().expect("forward pass recorded no FFN capture");
    let f = |t: &Tensor| -> Result<Tensor> {
        let t = t.squeeze(0)?;
        Ok(t.narrow(0, 1, t.dim(0)? - 1)?.to_dtype(DType::F32)?)
    };
    Ok([f(a)?, f(b)?, f(c)?])
}

fn add(acc: &mut Option<Tensor>, t: Tensor) -> Result<()> {
    *acc = Some(match acc.take() {
        Some(a) => (a + t)?,
        None => t,
    });
    Ok(())
}

fn to_f64(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?.into_iter().map(f64::from).collect())
}

/// Squared error, % of the reference's energy, from Σ|ref|², Σ⟨ref, other⟩ and Σ|other|²: as is, and with
/// `other` scaled by the best single factor.
fn errors(aa: f64, ab: f64, bb: f64) -> (f64, f64) {
    (100.0 * (aa - 2.0 * ab + bb) / aa, 100.0 * (1.0 - ab * ab / (aa * bb)))
}

/// Minimum-cost perfect matching for a square cost matrix (row-major `n × n`): each row's column.
/// The O(n³) Hungarian algorithm with row and column potentials.
fn assign(n: usize, cost: &[f64]) -> Vec<usize> {
    // 1-based internally; column 0 and row 0 are the "unassigned" sentinels.
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let (mut row_of, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        row_of[0] = i;
        let mut j0 = 0;
        let mut min_v = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = row_of[j0];
            let row = &cost[(i0 - 1) * n..i0 * n];
            let (mut delta, mut j1) = (f64::INFINITY, 0);
            for j in 1..=n {
                if !used[j] {
                    let cur = row[j - 1] - u[i0] - v[j];
                    if cur < min_v[j] {
                        min_v[j] = cur;
                        way[j] = j0;
                    }
                    if min_v[j] < delta {
                        delta = min_v[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row_of[j]] += delta;
                    v[j] -= delta;
                } else {
                    min_v[j] -= delta;
                }
            }
            j0 = j1;
            if row_of[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
        }
    }
    let mut col = vec![0; n];
    for j in 1..=n {
        col[row_of[j] - 1] = j - 1;
    }
    col
}

/// How the neurons of layer l line up with those of layer l + 1.
struct Match {
    /// Neuron i of layer l is matched with neuron `to[i]` of layer l + 1; `sign[i]` is their correlation's sign.
    to: Vec<usize>,
    sign: Vec<f32>,
    pair: Pair,
}

/// Matches neurons from their activation sums and sums of squares (`a` for layer l, `b` for l + 1) and the
/// cross sums `cross[i·n + j] = Σ aᵢ·bⱼ` over `tokens` tokens.
fn match_layers(layer: usize, n: usize, tokens: f64, a: (&[f64], &[f64]), b: (&[f64], &[f64]), cross: &[f32]) -> Match {
    let moments = |(s, q): (&[f64], &[f64])| -> (Vec<f64>, Vec<f64>) {
        let mean: Vec<f64> = s.iter().map(|x| x / tokens).collect();
        let sd = q.iter().zip(&mean).map(|(q, m)| (q / tokens - m * m).max(0.0).sqrt()).collect();
        (mean, sd)
    };
    let ((ma, sa), (mb, sb)) = (moments(a), moments(b));
    let corr: Vec<f64> = (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            let d = sa[i] * sb[j];
            if d > 1e-12 { (cross[k] as f64 / tokens - ma[i] * mb[j]) / d } else { 0.0 }
        })
        .collect();
    let to = assign(n, &corr.iter().map(|c| -c.abs()).collect::<Vec<_>>());
    let c = |i: usize, j: usize| corr[i * n + j];
    let mean = |f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>() / n as f64;
    let pair = Pair {
        layer,
        corr_matched: mean(&|i| c(i, to[i]).abs()),
        corr_same_index: mean(&|i| c(i, i).abs()),
        corr_best: mean(&|i| (0..n).map(|j| c(i, j).abs()).fold(0.0, f64::max)),
        strong: mean(&|i| (c(i, to[i]).abs() > 0.5) as u8 as f64),
        cos_aligned: [0.0; 3],
        cos_unaligned: [0.0; 3],
    };
    let sign = (0..n).map(|i| if c(i, to[i]) < 0.0 { -1.0 } else { 1.0 }).collect();
    Match { to, sign, pair }
}

pub fn run(s: &Settings, on: &mut dyn FnMut(String)) -> Result<Report> {
    on(format!("Loading {}", s.common.model));
    let (model, tokenizer) = load(&s.common)?;
    let cfg = model.cfg.clone();
    let (nl, n, h, eps) = (cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_size, cfg.rms_norm_eps);
    if nl < 3 {
        bail!("the model has {nl} layers; interpolating needs at least 3");
    }
    let calib = windows(&s.data, &tokenizer, &s.common)?;
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    let none = Masks::none(nl);
    let dev = model.device.clone();
    let mut stats = vec![LayerStats::new(&cfg).with_capture(); nl];
    let run = |stats: &mut [LayerStats], w: &[u32]| -> Result<()> {
        model.forward(&Tensor::new(w, &dev)?.unsqueeze(0)?, &none, Some(stats))?;
        Ok(())
    };

    // Pass 1: activation moments within and between adjacent layers, for matching.
    on(format!("Recording FFN activations on {} windows of {}", calib.len(), s.data.display()));
    let (mut sum, mut sq) = (vec![None; nl], vec![None; nl]);
    let mut cross = vec![None; nl - 1];
    let mut tokens = 0usize;
    for w in &calib {
        run(&mut stats, w)?;
        let acts = (0..nl).map(|l| Ok(captured(&stats, l)?[1].clone())).collect::<Result<Vec<_>>>()?;
        for l in 0..nl {
            add(&mut sum[l], acts[l].sum(0)?)?;
            add(&mut sq[l], acts[l].sqr()?.sum(0)?)?;
            if l + 1 < nl {
                add(&mut cross[l], acts[l].t()?.contiguous()?.matmul(&acts[l + 1])?)?;
            }
        }
        tokens += acts[0].dim(0)?;
    }
    let sum = sum.iter().map(|t| to_f64(t.as_ref().unwrap())).collect::<Result<Vec<_>>>()?;
    let sq = sq.iter().map(|t| to_f64(t.as_ref().unwrap())).collect::<Result<Vec<_>>>()?;

    let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(8);
    let mut matches = Vec::new();
    let pairs: Vec<usize> = (0..nl - 1).collect();
    for chunk in pairs.chunks(threads) {
        on(format!("Matching neurons of layers {}..{} with the next layer", chunk[0], chunk[chunk.len() - 1]));
        let c = chunk.iter().map(|&l| cross[l].take().unwrap().flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()).collect::<candle_core::Result<Vec<_>>>()?;
        let (sum, sq) = (&sum, &sq);
        let found: Vec<Match> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .zip(&c)
                .map(|(&l, c)| sc.spawn(move || match_layers(l, n, tokens as f64, (&sum[l], &sq[l]), (&sum[l + 1], &sq[l + 1]), c)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        matches.extend(found);
    }

    let ffns = (0..nl).map(|l| Ffn::of(&model, l)).collect::<Result<Vec<_>>>()?;
    for (l, m) in matches.iter_mut().enumerate() {
        m.pair.cos_aligned = ffns[l].cos(&ffns[l + 1].reorder(&m.to, &m.sign)?)?;
        m.pair.cos_unaligned = ffns[l].cos(&ffns[l + 1])?;
    }
    // For each inner layer: the previous layer aligned to it, and the two neighbour means.
    let mut inner_ffns = Vec::new();
    let mut inner = Vec::new();
    for l in 1..nl - 1 {
        let (back, fwd) = (&matches[l - 1], &matches[l]);
        let mut from_prev = vec![0; n];
        let mut sign_prev = vec![1.0; n];
        for (i, &k) in back.to.iter().enumerate() {
            (from_prev[k], sign_prev[k]) = (i, back.sign[i]);
        }
        let prev = ffns[l - 1].reorder(&from_prev, &sign_prev)?;
        let aligned = prev.mean(&ffns[l + 1].reorder(&fwd.to, &fwd.sign)?)?;
        let naive = ffns[l - 1].mean(&ffns[l + 1])?;
        inner.push(Inner {
            layer: l,
            cos_prev: ffns[l].cos(&prev)?,
            cos_mean_naive: ffns[l].cos(&naive)?,
            cos_mean_aligned: ffns[l].cos(&aligned)?,
            err_mean_naive: 0.0,
            err_mean_aligned: 0.0,
            drop: None,
            prev: None,
            mean_naive: None,
            mean_aligned: None,
        });
        inner_ffns.push((naive, aligned));
    }

    // Pass 2: every FFN on every layer's held-out inputs, and the neighbour means on their own layer's.
    on(format!("Swapping FFNs between layers on {} windows of {}", eval.len(), s.eval.display()));
    let (mut aa, mut ab, mut bb) = (vec![0.0; nl], vec![vec![0.0; nl]; nl], vec![vec![0.0; nl]; nl]);
    let (mut mab, mut mbb) = (vec![[0.0; 2]; nl], vec![[0.0; 2]; nl]);
    let mut eval_tokens = 0;
    let scalar = |t: Tensor| -> Result<f64> { Ok(t.sum_all()?.to_scalar::<f32>()? as f64) };
    for w in &eval {
        run(&mut stats, w)?;
        let caps = (0..nl).map(|l| captured(&stats, l)).collect::<Result<Vec<_>>>()?;
        let t = caps[0][0].dim(0)?;
        let x = Tensor::cat(&caps.iter().map(|c| unit_rms(&c[0], eps)).collect::<Result<Vec<_>>>()?, 0)?;
        let y = Tensor::cat(&caps.iter().map(|c| c[2].clone()).collect::<Vec<_>>(), 0)?;
        let per_layer = |t2: Tensor| -> Result<Vec<f64>> { to_f64(&t2.reshape((nl, t, h))?.sum((1, 2))?) };
        for (a, v) in aa.iter_mut().zip(per_layer(y.sqr()?)?) {
            *a += v;
        }
        for j in 0..nl {
            let yj = ffns[j].forward(&x)?;
            let (d, b) = (per_layer((&yj * &y)?)?, per_layer(yj.sqr()?)?);
            for l in 0..nl {
                ab[l][j] += d[l];
                bb[l][j] += b[l];
            }
        }
        for (k, fs) in inner_ffns.iter().enumerate() {
            let l = k + 1;
            let (xl, yl) = (x.narrow(0, l * t, t)?, &caps[l][2]);
            for (v, f) in [&fs.0, &fs.1].into_iter().enumerate() {
                let yv = f.forward(&xl)?;
                mab[l][v] += scalar((&yv * yl)?)?;
                mbb[l][v] += scalar(yv.sqr()?)?;
            }
        }
        eval_tokens += t;
    }
    let swap: Vec<Vec<(f64, f64)>> = (0..nl).map(|l| (0..nl).map(|j| errors(aa[l], ab[l][j], bb[l][j])).collect()).collect();
    for r in &mut inner {
        let l = r.layer;
        (r.err_mean_naive, r.err_mean_aligned) = (errors(aa[l], mab[l][0], mbb[l][0]).0, errors(aa[l], mab[l][1], mbb[l][1]).0);
    }

    let mut base_ppl = None;
    if s.ppl {
        let dtype = model.unembedding().1.dtype();
        for (k, r) in inner.iter_mut().enumerate() {
            let l = r.layer;
            on(format!("Perplexity with layer {l}'s FFN replaced ({}/{})", k + 1, nl - 2));
            let cmp = |m: &Masks| metrics::compare(&eval, &dev, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, m, None));
            let mut m = Masks::none(nl);
            m.ffn[l] = Some(Tensor::zeros(n, dtype, &dev)?);
            r.drop = Some(cmp(&m)?);
            let with = |f: &Ffn| -> Result<Comparison> {
                let mut m = Masks::none(nl);
                m.mlp[l] = Some(f.weights(dtype)?);
                cmp(&m)
            };
            r.prev = Some(with(&ffns[l - 1])?);
            r.mean_naive = Some(with(&inner_ffns[k].0)?);
            r.mean_aligned = Some(with(&inner_ffns[k].1)?);
            base_ppl = r.drop.map(|c| c.base_ppl);
        }
    }

    Ok(Report {
        model: s.common.model.clone(),
        data: s.data.display().to_string(),
        eval: s.eval.display().to_string(),
        tokens: eval_tokens,
        swap: swap.iter().map(|r| r.iter().map(|e| e.0).collect()).collect(),
        swap_scaled: swap.iter().map(|r| r.iter().map(|e| e.1).collect()).collect(),
        pairs: matches.into_iter().map(|m| m.pair).collect(),
        inner,
        base_ppl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every permutation of 0..n, for checking the matching against brute force.
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        permutations(n - 1)
            .into_iter()
            .flat_map(|p| (0..n).map(move |k| {
                let mut q = p.clone();
                q.insert(k, n - 1);
                q
            }))
            .collect()
    }

    #[test]
    fn assignment_is_optimal() {
        let mut seed = 7u64;
        for n in 1..=6 {
            for _ in 0..20 {
                let cost: Vec<f64> = (0..n * n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
                    })
                    .collect();
                let total = |p: &[usize]| p.iter().enumerate().map(|(i, &j)| cost[i * n + j]).sum::<f64>();
                let got = assign(n, &cost);
                let mut seen = got.clone();
                seen.sort();
                assert_eq!(seen, (0..n).collect::<Vec<_>>());
                let best = permutations(n).iter().map(|p| total(p)).fold(f64::INFINITY, f64::min);
                assert!((total(&got) - best).abs() < 1e-9, "n={n}: {} vs best {best}", total(&got));
            }
        }
    }

    #[test]
    fn reordering_keeps_the_function() {
        let model = crate::model::tests::tiny_model();
        let f = Ffn::of(&model, 0).unwrap();
        let n = model.cfg.intermediate_size;
        let from: Vec<usize> = (0..n).rev().collect();
        let sign: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let x = Tensor::randn(0f32, 1.0, (5, model.cfg.hidden_size), &Device::Cpu).unwrap();
        let (a, b) = (f.forward(&x).unwrap(), f.reorder(&from, &sign).unwrap().forward(&x).unwrap());
        assert!(crate::model::tests::max_diff(&a, &b) < 1e-5);
    }

    #[test]
    fn swapping_in_a_layers_own_ffn_changes_nothing() {
        let model = crate::model::tests::tiny_model();
        let ids = Tensor::new(&[1u32, 5, 9, 2, 7][..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        let none = Masks::none(model.cfg.num_hidden_layers);
        let mut m = Masks::none(model.cfg.num_hidden_layers);
        m.mlp[1] = Some(Ffn::of(&model, 1).unwrap().weights(DType::F32).unwrap());
        let (a, b) = (model.forward(&ids, &none, None).unwrap(), model.forward(&ids, &m, None).unwrap());
        assert!(crate::model::tests::max_diff(&a, &b) < 1e-5);
        m.mlp[1] = Some(Ffn::of(&model, 0).unwrap().weights(DType::F32).unwrap());
        assert!(crate::model::tests::max_diff(&a, &model.forward(&ids, &m, None).unwrap()) > 1e-4);
    }
}
