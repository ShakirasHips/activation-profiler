//! Compress attention blocks three ways, compared at the same parameter cost:
//!
//! - **head prune**: remove the heads whose output carries the least energy (zeroing their q rows and o_proj
//!   columns; k/v stay, since query heads share them).
//! - **head prune + refit**: remove heads chosen greedily so the remaining heads can best stand in for them, and
//!   re-solve o_proj by least squares. With z the concatenated head outputs, C = Σ zzᵀ and K the kept
//!   columns, the best o_proj on K is `O·C[:,K]·C[K,K]⁻¹`, and the error left is `tr(O·(C - C[:,K]·C[K,K]⁻¹·C[K,:])·Oᵀ)`.
//! - **low rank**: every one of q/k/v/o cut to the rank that removes the same number of parameters, by
//!   reduced-rank regression on its real inputs (as in `linearize`). Lower-rank k and v would also shrink
//!   the KV cache.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::{Device, Tensor};
use nalgebra::DMatrix;

use crate::linearize::{eig_desc, to_mat};
use crate::model::{AttnWeights, Config, LayerStats, Masks, Model};
use crate::{Common, load, metrics, perplexity, windows};

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize)]
pub enum Method {
    HeadPrune,
    HeadRefit,
    LowRank,
}

pub const METHODS: [Method; 3] = [Method::HeadPrune, Method::HeadRefit, Method::LowRank];

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::HeadPrune => "head prune",
            Method::HeadRefit => "prune + refit",
            Method::LowRank => "low rank",
        }
    }
}

pub struct Settings {
    pub common: Common,
    /// Calibration text the choices and fits are based on.
    pub data: PathBuf,
    /// Held-out text to measure perplexity on.
    pub eval: PathBuf,
    /// Heads removed per layer; low rank removes the same number of parameters.
    pub heads: Vec<usize>,
}

pub enum Event {
    /// What the run is doing, and roughly how far through it is (0 to 1).
    Status(String, f32),
    Base(f64),
    Row(Row),
}

#[derive(Clone)]
pub struct Row {
    /// Heads removed per layer (or the equivalent parameters, for low rank).
    pub heads: usize,
    /// Parameters removed from the whole model.
    pub params_removed: usize,
    /// Held-out perplexity per method, in `METHODS` order.
    pub ppl: [f64; 3],
    /// Attention output error on the calibration text for the two head methods, mean over layers, % of
    /// output energy. Low rank has none: it changes q and k, whose effect goes through the softmax.
    pub err: [f64; 2],
    /// Per method: KL divergence from the original's predictions (nats/token) and top-1 agreement (0 to 1).
    pub kl: [f64; 3],
    pub top1: [f64; 3],
}

/// What one layer needs once its moments have been used.
struct Plan {
    /// Heads from least to most output energy.
    by_energy: Vec<usize>,
    /// Heads in the order the greedy refit removes them.
    by_refit: Vec<usize>,
    /// Σ zzᵀ of the head outputs, for the o_proj refit.
    cz: DMatrix<f64>,
    /// Eigenvectors (strongest first) of each projection's fitted output moments: q, k, v, o.
    eig: [DMatrix<f32>; 4],
}

pub struct Outcome {
    pub base: f64,
    pub rows: Vec<Row>,
    plans: Vec<Plan>,
}

fn cfg_dims(cfg: &Config) -> (usize, usize, usize) {
    (cfg.num_attention_heads, cfg.head_dim(), cfg.hidden_size)
}

/// Parameters in one layer's q/k/v/o.
pub fn attn_params(cfg: &Config) -> usize {
    let (nh, hd, h) = cfg_dims(cfg);
    2 * h * nh * hd + 2 * h * cfg.n_kv_heads() * hd
}

/// Rank that keeps `keep` of an `out × in` matrix's parameters when stored as two factors.
fn rank_for(out: usize, inp: usize, keep: f64) -> usize {
    ((keep * (out * inp) as f64 / (out + inp) as f64).floor() as usize).min(out.min(inp))
}

/// Indices of the head-output columns that belong to the heads not in `removed`.
fn kept_cols(nh: usize, hd: usize, removed: &[usize]) -> Vec<usize> {
    (0..nh).filter(|j| !removed.contains(j)).flat_map(|j| j * hd..(j + 1) * hd).collect()
}

/// o_proj re-solved so the kept heads stand in for the removed ones, and the output error it leaves.
fn refit_o(o: &DMatrix<f64>, cz: &DMatrix<f64>, keep: &[usize]) -> Result<(DMatrix<f64>, f64)> {
    let g = o * cz; // [h, D]
    let ckk = cz.select_rows(keep).select_columns(keep);
    let ridge = 1e-6 * ckk.trace() / keep.len().max(1) as f64;
    let Some(chol) = (ckk + DMatrix::<f64>::identity(keep.len(), keep.len()) * ridge).cholesky() else {
        bail!("head output moments are not positive definite")
    };
    let gk = g.select_columns(keep); // O·C[:,K]
    let new_k = chol.solve(&gk.transpose()).transpose(); // O·C[:,K]·C[K,K]⁻¹
    let err = (&g * o.transpose()).trace() - (&new_k * gk.transpose()).trace();
    let mut out = DMatrix::zeros(o.nrows(), o.ncols());
    for (c, &j) in keep.iter().enumerate() {
        out.set_column(j, &new_k.column(c));
    }
    Ok((out, err.max(0.0)))
}

/// Output error of simply zeroing the removed heads' o_proj columns.
fn prune_err(o: &DMatrix<f64>, cz: &DMatrix<f64>, removed_cols: &[usize]) -> f64 {
    let or = o.select_columns(removed_cols);
    (&or * cz.select_rows(removed_cols).select_columns(removed_cols) * or.transpose()).trace().max(0.0)
}

fn to_f32(m: &DMatrix<f64>) -> DMatrix<f32> {
    m.map(|x| x as f32)
}

fn layer_mats(model: &Model, i: usize) -> Result<[DMatrix<f64>; 4]> {
    let w = model.layer_weights(i);
    Ok([to_mat(&w.q)?, to_mat(&w.k)?, to_mat(&w.v)?, to_mat(&w.o)?])
}

impl Outcome {
    /// Replacement attention weights for every layer of `model` (for `Masks::attn`).
    pub fn overrides(&self, model: &Model, method: Method, heads: usize) -> Result<Vec<Option<AttnWeights>>> {
        let cfg = &model.cfg;
        let (nh, hd, _) = cfg_dims(cfg);
        let dtype = model.unembedding().1.dtype();
        let keep = 1.0 - (heads * cfg.params_per_head()) as f64 / attn_params(cfg) as f64;
        let to_t = |m: &DMatrix<f64>| -> Result<Tensor> {
            let t = Tensor::from_vec(m.transpose().as_slice().iter().map(|&x| x as f32).collect(), (m.nrows(), m.ncols()), &Device::Cpu)?;
            Ok(t.to_dtype(dtype)?.to_device(&model.device)?)
        };
        self.plans
            .iter()
            .enumerate()
            .map(|(i, plan)| {
                let [mut q, k, v, mut o] = layer_mats(model, i)?;
                match method {
                    Method::HeadPrune | Method::HeadRefit => {
                        let order = if method == Method::HeadPrune { &plan.by_energy } else { &plan.by_refit };
                        let removed = &order[..heads.min(nh)];
                        for &j in removed {
                            q.rows_mut(j * hd, hd).fill(0.0);
                        }
                        if method == Method::HeadRefit {
                            o = refit_o(&o, &plan.cz, &kept_cols(nh, hd, removed))?.0;
                        } else {
                            for &j in removed {
                                o.columns_mut(j * hd, hd).fill(0.0);
                            }
                        }
                        Ok(Some(AttnWeights { q: to_t(&q)?, k: to_t(&k)?, v: to_t(&v)?, o: to_t(&o)? }))
                    }
                    Method::LowRank => {
                        let cut = |w: &DMatrix<f64>, e: &DMatrix<f32>| {
                            let r = rank_for(w.nrows(), w.ncols(), keep);
                            let vr = e.columns(0, r).map(f64::from);
                            &vr * (vr.transpose() * w)
                        };
                        q = cut(&q, &plan.eig[0]);
                        o = cut(&o, &plan.eig[3]);
                        let (k, v) = (cut(&k, &plan.eig[1]), cut(&v, &plan.eig[2]));
                        Ok(Some(AttnWeights { q: to_t(&q)?, k: to_t(&k)?, v: to_t(&v)?, o: to_t(&o)? }))
                    }
                }
            })
            .collect()
    }
}

/// Records attention moments on the calibration text, plans every layer, then measures each method at
/// each head count on the held-out text. A stop after planning returns the rows finished so far.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    on(Event::Status(format!("Loading {}", s.common.model), 0.0));
    let (model, tokenizer) = load(&s.common)?;
    let cfg = model.cfg.clone();
    let nh = cfg.num_attention_heads;
    let n_layers = cfg.num_hidden_layers;
    let mut counts: Vec<usize> = s.heads.iter().copied().filter(|&k| k > 0 && k < nh).collect();
    counts.sort();
    counts.dedup();
    if counts.is_empty() {
        bail!("give at least one head count between 1 and {}", nh - 1);
    }
    let calib = windows(&s.data, &tokenizer, &s.common)?;
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    let none = Masks::none(n_layers);
    let (rec_end, plan_end) = (0.15, 0.4);

    on(Event::Status(format!("Recording attention inputs and head outputs on {} windows of {}", calib.len(), s.data.display()), 0.0));
    let mut stats = vec![LayerStats::new(&cfg).with_attn(); n_layers];
    perplexity(&model, &calib, &none, Some(&mut stats), false)?;

    let (mut out, err) = plan(&model, &mut stats, &counts, stop, &mut |msg, f| on(Event::Status(msg, rec_end + (plan_end - rec_end) * f)))?;

    on(Event::Status(format!("Measuring the original model on {} windows of {}", eval.len(), s.eval.display()), plan_end));
    out.base = perplexity(&model, &eval, &none, None, false)?;
    on(Event::Base(out.base));
    let total = counts.len() * METHODS.len();
    for (ci, &kk) in counts.iter().enumerate() {
        let (mut ppl, mut kl, mut top1) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for (mi, &method) in METHODS.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Ok(out);
            }
            let done = (ci * METHODS.len() + mi) as f32 / total as f32;
            on(Event::Status(format!("{kk} heads per layer: {}", method.name()), plan_end + (1.0 - plan_end) * done));
            let mut masks = Masks::none(n_layers);
            masks.attn = out.overrides(&model, method, kk)?;
            let c = metrics::compare(&eval, &model.device, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, &masks, None))?;
            (ppl[mi], kl[mi], top1[mi]) = (c.ppl, c.kl, c.top1);
        }
        let row = Row {
            heads: kk,
            params_removed: kk * cfg.params_per_head() * n_layers,
            ppl,
            err: err[ci],
            kl,
            top1,
        };
        on(Event::Row(row.clone()));
        out.rows.push(row);
    }
    Ok(out)
}

/// Plans every layer from statistics recorded with `LayerStats::with_attn` (using them up). Returns an
/// outcome with no rows yet, plus per entry of `counts` (sorted) the output error of the two head methods.
/// `on` gets status messages and how far planning is (0 to 1).
pub fn plan(
    model: &Model,
    stats: &mut [LayerStats],
    counts: &[usize],
    stop: &AtomicBool,
    on: &mut dyn FnMut(String, f32),
) -> Result<(Outcome, Vec<[f64; 2]>)> {
    let (nh, hd, _) = cfg_dims(&model.cfg);
    let n_layers = model.cfg.num_hidden_layers;
    let max_k = counts.iter().copied().max().unwrap_or(0);
    let mut plans = Vec::new();
    // Per head count: summed relative errors of the two head methods.
    let mut err = vec![[0.0f64; 2]; counts.len()];
    for (i, st) in stats.iter_mut().enumerate() {
        if stop.load(Ordering::Relaxed) {
            bail!("stopped while planning");
        }
        on(format!("Planning attention in layer {}/{n_layers}", i + 1), i as f32 / n_layers as f32);
        let (cx, cz) = st.attn.take().unwrap();
        let (cx, cz) = (to_mat(&cx)?, to_mat(&cz)?);
        let [q, k, v, o] = layer_mats(&model, i)?;
        let energy = (&o * &cz * o.transpose()).trace();

        let head_energy: Vec<f64> = (0..nh).map(|j| prune_err(&o, &cz, &(j * hd..(j + 1) * hd).collect::<Vec<_>>())).collect();
        let mut by_energy: Vec<usize> = (0..nh).collect();
        by_energy.sort_by(|&a, &b| head_energy[a].total_cmp(&head_energy[b]));

        let mut by_refit: Vec<usize> = Vec::new();
        for _ in 0..max_k {
            let best = (0..nh)
                .filter(|j| !by_refit.contains(j))
                .map(|j| {
                    let mut r = by_refit.clone();
                    r.push(j);
                    refit_o(&o, &cz, &kept_cols(nh, hd, &r)).map(|(_, e)| (e, j))
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            by_refit.push(best.1);
        }
        for (ci, &kk) in counts.iter().enumerate() {
            let removed_cols: Vec<usize> = by_energy[..kk].iter().flat_map(|j| j * hd..(j + 1) * hd).collect();
            err[ci][0] += 100.0 * prune_err(&o, &cz, &removed_cols) / energy / n_layers as f64;
            err[ci][1] += 100.0 * refit_o(&o, &cz, &kept_cols(nh, hd, &by_refit[..kk]))?.1 / energy / n_layers as f64;
        }

        let eig = [
            to_f32(&eig_desc(&q * &cx * q.transpose())),
            to_f32(&eig_desc(&k * &cx * k.transpose())),
            to_f32(&eig_desc(&v * &cx * v.transpose())),
            to_f32(&eig_desc(&o * &cz * o.transpose())),
        ];
        plans.push(Plan { by_energy, by_refit, cz, eig });
    }

    Ok((Outcome { base: 0.0, rows: Vec::new(), plans }, err))
}
