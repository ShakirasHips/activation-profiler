//! Merge groups of FFN neurons into one neuron each.
//!
//! In a group, one neuron is kept and the others are deleted. Their contribution `Σ dᵢ·aᵢ(x)` to the layer
//! output is approximated by the kept neuron's activation: `aᵢ ≈ βᵢ·aₖ` with the least-squares
//! `βᵢ = ⟨aᵢ, aₖ⟩ / ⟨aₖ, aₖ⟩` over calibration tokens, so the kept neuron's down_proj column becomes
//! `dₖ + Σ βᵢ·dᵢ`. With C the activation Gram matrix and M = Dᵀ·D, the output error this leaves is exact:
//! `Σᵢⱼ Mᵢⱼ·Rᵢⱼ` over removed neurons, where R is the Gram matrix of the residuals `aᵢ - βᵢ·aₖ₍ᵢ₎`.
//! Plain pruning is the same formula with every β = 0.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::model::{LayerStats, Masks, Model};
use crate::{Common, load, metrics, perplexity, windows};

/// One layer's second moments, as flat row-major `[n, n]` matrices.
struct Fit {
    n: usize,
    /// Activation Gram matrix: `c[i][j] = Σₜ aᵢ(t)·aⱼ(t)`.
    c: Vec<f64>,
    /// down_proj column dot products: `m[i][j] = dᵢ·dⱼ`.
    m: Vec<f64>,
}

struct Group {
    keep: usize,
    /// (removed neuron, β): how much of the kept neuron's activation stands in for it.
    merged: Vec<(usize, f64)>,
}

/// A removed neuron, the neuron standing in for it, and the scale (0 when it is simply pruned).
type Removal = (usize, usize, f64);

impl Fit {
    fn c(&self, i: usize, j: usize) -> f64 {
        self.c[i * self.n + j]
    }

    fn m(&self, i: usize, j: usize) -> f64 {
        self.m[i * self.n + j]
    }

    /// Output error left when neuron j alone is replaced by its best multiple of neuron k.
    fn pair_cost(&self, k: usize, j: usize) -> f64 {
        let ckk = self.c(k, k);
        if ckk <= 1e-12 {
            return f64::INFINITY;
        }
        self.m(j, j) * (self.c(j, j) - self.c(j, k).powi(2) / ckk)
    }

    /// Squared error the removals add to the layer output, summed over calibration tokens.
    fn error(&self, removed: &[Removal]) -> f64 {
        let mut e = 0.0;
        for &(i, ki, bi) in removed {
            for &(j, kj, bj) in removed {
                let r = self.c(i, j) - bj * self.c(i, kj) - bi * self.c(ki, j) + bi * bj * self.c(ki, kj);
                e += self.m(i, j) * r;
            }
        }
        e.max(0.0)
    }

    /// Total squared size of the layer output, for turning errors into percentages.
    fn energy(&self) -> f64 {
        self.c.iter().zip(&self.m).map(|(c, m)| c * m).sum()
    }

    /// The cheapest group led by neuron k among unused neurons, with its error.
    fn best_group(&self, k: usize, used: &[bool], size: usize) -> Option<(f64, Group)> {
        let mut cand: Vec<(f64, usize)> =
            (0..self.n).filter(|&j| j != k && !used[j]).map(|j| (self.pair_cost(k, j), j)).collect();
        if cand.len() < size - 1 || !cand[0].0.is_finite() {
            return None;
        }
        cand.select_nth_unstable_by(size - 2, |a, b| a.0.total_cmp(&b.0));
        let ckk = self.c(k, k);
        let merged: Vec<(usize, f64)> = cand[..size - 1].iter().map(|&(_, j)| (j, self.c(j, k) / ckk)).collect();
        let removals: Vec<Removal> = merged.iter().map(|&(j, b)| (j, k, b)).collect();
        Some((self.error(&removals), Group { keep: k, merged }))
    }

    /// Greedily picks up to `count` disjoint groups, cheapest first. Each neuron's best group is cached in a
    /// heap and only recomputed when it reaches the top, since losing partners can only make it worse.
    fn choose(&self, size: usize, count: usize) -> Vec<Group> {
        let key = |e: f64| e.to_bits(); // non-negative floats sort like their bit patterns
        let mut used = vec![false; self.n];
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = (0..self.n)
            .filter_map(|k| self.best_group(k, &used, size).map(|(e, _)| Reverse((key(e), k))))
            .collect();
        let mut out = Vec::new();
        while out.len() < count {
            let Some(Reverse((_, k))) = heap.pop() else { break };
            if used[k] {
                continue;
            }
            let Some((e, g)) = self.best_group(k, &used, size) else { continue };
            if heap.peek().is_some_and(|Reverse((top, _))| key(e) > *top) {
                heap.push(Reverse((key(e), k)));
                continue;
            }
            used[k] = true;
            for &(j, _) in &g.merged {
                used[j] = true;
            }
            out.push(g);
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// Remove the neurons with the lowest Wanda score, same count as the merges remove.
    Wanda,
    /// Use the merge groups but just delete the absorbed neurons, without refitting the kept one.
    GroupPrune,
    Merge,
}

pub const METHODS: [Method; 3] = [Method::Wanda, Method::GroupPrune, Method::Merge];

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Wanda => "wanda prune",
            Method::GroupPrune => "group prune",
            Method::Merge => "merge",
        }
    }
}

/// What the evaluation needs from one layer once its Gram matrix is gone.
pub struct Plan {
    groups: Vec<Group>,
    /// Neurons from lowest to highest Wanda score.
    wanda: Vec<usize>,
}

impl Plan {
    fn removals(&self, method: Method, groups: usize, size: usize) -> Vec<Removal> {
        match method {
            Method::Wanda => self.wanda[..groups * (size - 1)].iter().map(|&j| (j, j, 0.0)).collect(),
            Method::GroupPrune | Method::Merge => self.groups[..groups.min(self.groups.len())]
                .iter()
                .flat_map(|g| {
                    let refit = method == Method::Merge;
                    g.merged.iter().map(move |&(j, b)| (j, g.keep, if refit { b } else { 0.0 }))
                })
                .collect(),
        }
    }

    /// `down` (row-major `[hidden, n]`) with each removed neuron's column folded into its stand-in
    /// (scaled by β) and then zeroed.
    fn apply(&self, down: &[f32], removed: &[Removal], hidden: usize, n: usize) -> Vec<f32> {
        let mut d = down.to_vec();
        for &(j, k, b) in removed {
            for r in 0..hidden {
                d[r * n + k] += (b * down[r * n + j] as f64) as f32;
            }
        }
        for &(j, _, _) in removed {
            for r in 0..hidden {
                d[r * n + j] = 0.0;
            }
        }
        d
    }
}

pub struct Settings {
    pub common: Common,
    /// Calibration text: the merged weights are fitted to the activations it produces.
    pub data: PathBuf,
    /// Held-out text to measure perplexity on.
    pub eval: PathBuf,
    /// Neurons per group; each group becomes one neuron.
    pub size: usize,
    /// Groups per layer to evaluate.
    pub counts: Vec<usize>,
}

pub enum Event {
    /// What the run is doing, and roughly how far through it is (0 to 1).
    Status(String, f32),
    Base(f64),
    Row(Row),
}

#[derive(Clone)]
pub struct Row {
    pub groups: usize,
    /// Neurons removed from every layer.
    pub removed: usize,
    /// Held-out perplexity per method, in `METHODS` order.
    pub ppl: [f64; 3],
    /// FFN output error on the calibration text, mean over layers, % of output energy.
    pub err: [f64; 3],
    /// Per method: KL divergence from the original's predictions (nats/token) and top-1 agreement (0 to 1).
    pub kl: [f64; 3],
    pub top1: [f64; 3],
}

pub struct Outcome {
    pub base: f64,
    /// One per group count that finished before a stop.
    pub rows: Vec<Row>,
    pub plans: Vec<Plan>,
    pub size: usize,
}

impl Outcome {
    /// Replacement down_proj weights for every layer of `model` (for `Masks::down`).
    pub fn overrides(&self, model: &Model, method: Method, groups: usize) -> Result<Vec<Option<Tensor>>> {
        let (hidden, n) = (model.cfg.hidden_size, model.cfg.intermediate_size);
        let dtype = model.unembedding().1.dtype();
        self.plans
            .iter()
            .enumerate()
            .map(|(i, plan)| {
                let down = model.layer_weights(i).down.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                let d = plan.apply(&down.flatten_all()?.to_vec1()?, &plan.removals(method, groups, self.size), hidden, n);
                Ok(Some(Tensor::from_vec(d, (hidden, n), &Device::Cpu)?.to_dtype(dtype)?.to_device(&model.device)?))
            })
            .collect()
    }
}

fn to_f64(t: &Tensor) -> Result<Vec<f64>> {
    let v = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(v.into_iter().map(f64::from).collect())
}

/// Fits the merges on the calibration text, then measures every method at every group count on the
/// held-out text. Checks `stop` between steps; a stop after fitting returns the rows finished so far.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    let size = s.size;
    if size < 2 {
        bail!("groups need at least 2 neurons");
    }
    let mut counts = s.counts.clone();
    counts.sort();
    counts.dedup();
    let Some(&max_groups) = counts.last() else { bail!("no group counts given") };
    on(Event::Status(format!("Loading {}", s.common.model), 0.0));
    let (model, tokenizer) = load(&s.common)?;
    let cfg = model.cfg.clone();
    let (n_layers, n) = (cfg.num_hidden_layers, cfg.intermediate_size);
    if max_groups * size > n {
        bail!("{max_groups} groups of {size} need {} neurons per layer, but layers have {n}", max_groups * size);
    }
    let calib = windows(&s.data, &tokenizer, &s.common)?;
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    let none = Masks::none(n_layers);
    // Rough share of the run each stage takes, for the progress fraction.
    let (rec_end, fit_end) = (0.15, 0.35);

    on(Event::Status(format!("Recording FFN activations on {} windows of {}", calib.len(), s.data.display()), 0.0));
    let mut stats = vec![LayerStats::new(&cfg).with_gram(); n_layers];
    perplexity(&model, &calib, &none, Some(&mut stats), false)?;
    let (mut out, err) = plan(&model, &mut stats, size, &counts, stop, &mut |msg, f| {
        on(Event::Status(msg, rec_end + (fit_end - rec_end) * f))
    })?;

    on(Event::Status(format!("Measuring the original model on {} windows of {}", eval.len(), s.eval.display()), fit_end));
    out.base = perplexity(&model, &eval, &none, None, false)?;
    on(Event::Base(out.base));
    let total = counts.len() * METHODS.len();
    for (ci, &g) in counts.iter().enumerate() {
        let (mut ppl, mut kl, mut top1) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for (mi, &method) in METHODS.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Ok(out);
            }
            let done = (ci * METHODS.len() + mi) as f32 / total as f32;
            on(Event::Status(format!("{g} groups per layer: {}", method.name()), fit_end + (1.0 - fit_end) * done));
            let mut masks = Masks::none(n_layers);
            masks.down = out.overrides(&model, method, g)?;
            let c = metrics::compare(&eval, &model.device, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, &masks, None))?;
            (ppl[mi], kl[mi], top1[mi]) = (c.ppl, c.kl, c.top1);
        }
        let row = Row { groups: g, removed: g * (size - 1), ppl, err: err[ci], kl, top1 };
        on(Event::Row(row.clone()));
        out.rows.push(row);
    }
    Ok(out)
}

/// Plans merges from statistics recorded with `LayerStats::with_gram`, using up their Gram matrices.
/// Returns an outcome with no rows yet, plus per entry of `counts` (sorted) each method's output error.
/// `on` gets status messages and how far planning is (0 to 1).
pub fn plan(
    model: &Model,
    stats: &mut [LayerStats],
    size: usize,
    counts: &[usize],
    stop: &AtomicBool,
    on: &mut dyn FnMut(String, f32),
) -> Result<(Outcome, Vec<[f64; 3]>)> {
    let (n_layers, n) = (model.cfg.num_hidden_layers, model.cfg.intermediate_size);
    let max_groups = counts.iter().copied().max().unwrap_or(0);
    let mut plans = Vec::new();
    let mut err = vec![[0.0; 3]; counts.len()];
    for (i, st) in stats.iter_mut().enumerate() {
        if stop.load(Ordering::Relaxed) {
            bail!("stopped while choosing groups");
        }
        on(format!("Choosing neuron groups in layer {}/{n_layers}", i + 1), i as f32 / n_layers as f32);
        let down = model.layer_weights(i).down.to_dtype(DType::F32)?;
        let fit = Fit { n, c: to_f64(&st.gram.take().unwrap())?, m: to_f64(&down.t()?.matmul(&down)?)? };
        let mut wanda: Vec<(f64, usize)> =
            (0..n).map(|j| ((st.ffn_sq_sum[j] / st.tokens as f64).sqrt() * fit.m(j, j).sqrt(), j)).collect();
        wanda.sort_by(|a, b| a.0.total_cmp(&b.0));
        let plan = Plan { groups: fit.choose(size, max_groups), wanda: wanda.into_iter().map(|(_, j)| j).collect() };
        let energy = fit.energy();
        for (ci, &g) in counts.iter().enumerate() {
            for (mi, &m) in METHODS.iter().enumerate() {
                err[ci][mi] += 100.0 * fit.error(&plan.removals(m, g, size)) / energy / n_layers as f64;
            }
        }
        plans.push(plan);
    }
    Ok((Outcome { base: 0.0, rows: Vec::new(), plans, size }, err))
}

