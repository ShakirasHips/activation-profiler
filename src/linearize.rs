//! Replace whole FFN blocks with linear maps fitted to how they behave on real text.
//!
//! With x a layer's normed FFN input (plus a constant 1, for a bias) and y its output, the best linear
//! stand-in in the least-squares sense is `W = (Σ yxᵀ)(Σ xxᵀ)⁻¹`. The best rank-r stand-in is reduced-rank
//! regression: project W onto the top r eigenvectors of `W·(Σ xxᵀ)·Wᵀ`, the directions the fitted output
//! actually uses. A rank-r map costs `r·(2·hidden + 1)` parameters instead of the FFN's
//! `3·hidden·intermediate`, so layers whose FFN is nearly linear on real inputs can shrink a lot.
//!
//! Position 0 is left out of the fit: many layers write a huge, nearly constant vector there (an
//! "attention sink", norm ~20000 against ~30 elsewhere) that would swamp everything else. The stand-in
//! outputs that vector's mean at position 0 instead. A small average error can still hide blowups on
//! a few tokens, so layers are ranked by measured damage: perplexity with only that layer replaced.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use nalgebra::{DMatrix, SymmetricEigen};

use crate::model::{Config, LayerStats, LinMoments, Masks, Model};
use crate::{Common, load, metrics, perplexity, windows};

pub struct Settings {
    pub common: Common,
    /// Calibration text the linear maps are fitted on.
    pub data: PathBuf,
    /// Held-out text to measure perplexity on.
    pub eval: PathBuf,
    /// Ranks to try; `hidden_size` or more means a full matrix.
    pub ranks: Vec<usize>,
    /// How many FFNs to replace, most linear first.
    pub layers: Vec<usize>,
}

pub enum Event {
    /// What the run is doing, and roughly how far through it is (0 to 1).
    Status(String, f32),
    /// Fits done and every layer tried on its own. Per layer, per rank in `ranks` order: % of FFN output
    /// variance missed, and calibration perplexity with only that layer replaced (`calib_base` without).
    Fitted { base: f64, calib_base: f64, ranks: Vec<usize>, layer_err: Vec<Vec<f64>>, layer_ppl: Vec<Vec<f64>> },
    Row(Row),
}

#[derive(Clone)]
pub struct Row {
    pub rank: usize,
    /// Layers whose FFN was replaced, most linear first.
    pub replaced: Vec<usize>,
    pub ppl: f64,
    /// Parameters removed from the whole model.
    pub params_removed: usize,
    /// KL divergence from the original's predictions (nats/token) and top-1 agreement (0 to 1).
    pub kl: f64,
    pub top1: f64,
}

/// One layer's fit: the full linear map and the eigenvectors used to cut its rank.
struct Fit {
    /// `[hidden, hidden + 1]`, last column the bias.
    w: DMatrix<f32>,
    /// Output at position 0.
    first: Vec<f32>,
    /// Eigenvectors of the fitted output's second moment, strongest first.
    v: DMatrix<f32>,
}

pub struct Outcome {
    pub base: f64,
    pub rows: Vec<Row>,
    /// Ranks in the order of `layer_err`'s inner vectors (sorted, deduplicated, capped at hidden size).
    pub ranks: Vec<usize>,
    /// Per layer, per rank: % of the FFN output's variance on the calibration text the linear map misses.
    pub layer_err: Vec<Vec<f64>>,
    /// Per layer, per rank: calibration perplexity with only that layer's FFN replaced.
    pub layer_ppl: Vec<Vec<f64>>,
    pub calib_base: f64,
    fits: Vec<Fit>,
}

/// Parameters in a rank-`r` linear stand-in for one FFN, including its bias and position-0 output.
pub fn linear_params(cfg: &Config, r: usize) -> usize {
    let h = cfg.hidden_size;
    2 * h + if r >= h { h * h } else { r * 2 * h }
}

/// Parameters removed from the model by replacing one FFN with a rank-`r` map.
pub fn saved_per_layer(cfg: &Config, r: usize) -> usize {
    (3 * cfg.hidden_size * cfg.intermediate_size).saturating_sub(linear_params(cfg, r))
}

impl Outcome {
    /// Layers to replace at rank `r`: the `k` whose replacement alone hurt perplexity least.
    pub fn pick(&self, r: usize, k: usize) -> Vec<usize> {
        let ri = self.ranks.iter().position(|&x| x == r).unwrap_or(0);
        let mut order: Vec<usize> = (0..self.layer_ppl.len()).collect();
        order.sort_by(|&a, &b| self.layer_ppl[a][ri].total_cmp(&self.layer_ppl[b][ri]));
        order.truncate(k);
        order
    }

    /// Linear maps for `Masks::ffn_linear`: rank `r` stand-ins for `layers`, nothing elsewhere.
    pub fn overrides(&self, model: &Model, r: usize, layers: &[usize]) -> Result<Vec<Option<Tensor>>> {
        to_overrides(&self.fits, model, r, layers)
    }
}

/// Rank-`r` stand-ins for `layers` as `Masks::ffn_linear` tensors `[hidden, hidden + 2]`, nothing elsewhere.
fn to_overrides(fits: &[Fit], model: &Model, r: usize, layers: &[usize]) -> Result<Vec<Option<Tensor>>> {
    let dtype = model.unembedding().1.dtype();
    let mut out = vec![None; fits.len()];
    for &l in layers {
        let f = &fits[l];
        let (h, d) = (f.w.nrows(), f.w.ncols());
        let w = if r >= h {
            f.w.clone()
        } else {
            let vr = f.v.columns(0, r);
            &vr * (vr.transpose() * &f.w)
        };
        // Row-major, with the position-0 output appended to each row as the last column.
        let w = &w;
        let flat: Vec<f32> = (0..h).flat_map(|i| (0..d).map(move |j| w[(i, j)]).chain([f.first[i]])).collect();
        let t = Tensor::from_vec(flat, (h, d + 1), &Device::Cpu)?;
        out[l] = Some(t.to_dtype(dtype)?.to_device(&model.device)?);
    }
    Ok(out)
}

/// Eigenvectors of a symmetric matrix as columns, largest eigenvalue first.
pub fn eig_desc(m: DMatrix<f64>) -> DMatrix<f64> {
    let eig = SymmetricEigen::new(m);
    let mut order: Vec<usize> = (0..eig.eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    DMatrix::from_fn(order.len(), order.len(), |i, j| eig.eigenvectors[(i, order[j])])
}

pub fn to_mat(t: &Tensor) -> Result<DMatrix<f64>> {
    let (r, c) = t.dims2()?;
    let v: Vec<f64> = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f64::from).collect();
    Ok(DMatrix::from_row_slice(r, c, &v))
}

/// Fits one layer and returns the fit plus the % of output variance missed at each rank.
fn fit_layer(m: &LinMoments, ranks: &[usize]) -> Result<(Fit, Vec<f64>)> {
    let (xx, yx, yy) = (&to_mat(&m.xx)?, &to_mat(&m.yx)?, m.yy);
    let first: Vec<f32> = (m.first_sum.to_device(&Device::Cpu)? / m.first_n as f64)?.to_vec1()?;
    let d = xx.nrows();
    // Errors are relative to the output's variance, not its raw size: some layers write a large, nearly
    // constant vector that any bias fits, which would make them look far more linear than they are.
    // The constant input is the last column, so Σyxᵀ's last column is Σy and Σxxᵀ's corner is the token count.
    let (sum_y, n) = (yx.column(d - 1), xx[(d - 1, d - 1)]);
    let var = (yy - sum_y.norm_squared() / n).max(1e-12);
    // A tiny ridge keeps the solve stable when some input directions barely vary.
    let ridge = 1e-6 * xx.trace() / d as f64;
    let reg = xx + DMatrix::<f64>::identity(d, d) * ridge;
    let Some(chol) = reg.cholesky() else { bail!("FFN input moments are not positive definite") };
    let w = chol.solve(&yx.transpose()).transpose(); // [h, d]
    let v = eig_desc(&w * xx * w.transpose());
    let err = ranks
        .iter()
        .map(|&r| {
            let wr = if r >= w.nrows() {
                w.clone()
            } else {
                let vr = v.columns(0, r);
                &vr * (vr.transpose() * &w)
            };
            // Σ|y - Wx|² = Σ|y|² - 2·tr(W·Σxyᵀ) + tr(W·Σxxᵀ·Wᵀ)
            let e = yy - 2.0 * (&wr * yx.transpose()).trace() + (&wr * xx * wr.transpose()).trace();
            100.0 * e.max(0.0) / var
        })
        .collect();
    Ok((Fit { w: w.map(|x| x as f32), v: v.map(|x| x as f32), first }, err))
}

/// Fits linear stand-ins on the calibration text, then measures every (rank, layer count) on the held-out
/// text. Checks `stop` between steps; a stop after fitting returns the rows finished so far.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    on(Event::Status(format!("Loading {}", s.common.model), 0.0));
    let (model, tokenizer) = load(&s.common)?;
    let cfg = model.cfg.clone();
    let (n_layers, h) = (cfg.num_hidden_layers, cfg.hidden_size);
    let mut ranks: Vec<usize> = s.ranks.iter().map(|&r| r.min(h)).filter(|&r| r > 0).collect();
    ranks.sort_by(|a, b| b.cmp(a));
    ranks.dedup();
    let mut counts: Vec<usize> = s.layers.iter().map(|&k| k.min(n_layers)).filter(|&k| k > 0).collect();
    counts.sort();
    counts.dedup();
    if ranks.is_empty() || counts.is_empty() {
        bail!("give at least one rank and one layer count");
    }
    let calib = windows(&s.data, &tokenizer, &s.common)?;
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    let none = Masks::none(n_layers);
    let (rec_end, rank_end) = (0.1, 0.6);
    // Ranking runs each layer on its own, so it uses a slice of the calibration text to stay quick.
    let probe = &calib[..calib.len().min(16)];

    on(Event::Status(format!("Recording FFN inputs and outputs on {} windows of {}", calib.len(), s.data.display()), 0.0));
    let mut stats = vec![LayerStats::new(&cfg).with_linear(); n_layers];
    perplexity(&model, &calib, &none, Some(&mut stats), false)?;

    let planned = plan(&model, &mut stats, &ranks, probe, stop, &mut |msg, f| on(Event::Status(msg, rec_end + (rank_end - rec_end) * f)))?;

    on(Event::Status(format!("Measuring the original model on {} windows of {}", eval.len(), s.eval.display()), rank_end));
    let base = perplexity(&model, &eval, &none, None, false)?;
    let mut out = Outcome { base, ..planned };
    on(Event::Fitted {
        base,
        calib_base: out.calib_base,
        ranks: ranks.clone(),
        layer_err: out.layer_err.clone(),
        layer_ppl: out.layer_ppl.clone(),
    });
    let total = ranks.len() * counts.len();
    for (ri, &r) in ranks.iter().enumerate() {
        for (ki, &k) in counts.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Ok(out);
            }
            let done = (ri * counts.len() + ki) as f32 / total as f32;
            let what = if r >= h { "full rank".to_string() } else { format!("rank {r}") };
            on(Event::Status(format!("{k} layers at {what}"), rank_end + (1.0 - rank_end) * done));
            let replaced = out.pick(r, k);
            let mut masks = Masks::none(n_layers);
            masks.ffn_linear = out.overrides(&model, r, &replaced)?;
            let c = metrics::compare(&eval, &model.device, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, &masks, None))?;
            let row = Row { rank: r, params_removed: k * saved_per_layer(&cfg, r), replaced, ppl: c.ppl, kl: c.kl, top1: c.top1 };
            on(Event::Row(row.clone()));
            out.rows.push(row);
        }
    }
    Ok(out)
}

/// Fits linear stand-ins from statistics recorded with `LayerStats::with_linear` (using them up), then
/// tries each layer alone on `probe` windows at every rank in `ranks` (sorted largest first).
/// Returns an outcome with no rows yet. `on` gets status messages and how far planning is (0 to 1).
pub fn plan(
    model: &Model,
    stats: &mut [LayerStats],
    ranks: &[usize],
    probe: &[Vec<u32>],
    stop: &AtomicBool,
    on: &mut dyn FnMut(String, f32),
) -> Result<Outcome> {
    let (n_layers, h) = (model.cfg.num_hidden_layers, model.cfg.hidden_size);
    let none_masks = || Masks::none(n_layers);
    let none = none_masks();
    let (mut fits, mut layer_err) = (Vec::new(), Vec::new());
    for (i, st) in stats.iter_mut().enumerate() {
        if stop.load(Ordering::Relaxed) {
            bail!("stopped while fitting");
        }
        on(format!("Fitting layer {}/{n_layers}", i + 1), 0.25 * i as f32 / n_layers as f32);
        let (fit, err) = fit_layer(&st.lin.take().unwrap(), &ranks)?;
        fits.push(fit);
        layer_err.push(err);
    }

    let calib_base = perplexity(&model, probe, &none, None, false)?;
    let mut layer_ppl = vec![vec![0.0; ranks.len()]; n_layers];
    for (ri, &r) in ranks.iter().enumerate() {
        for l in 0..n_layers {
            if stop.load(Ordering::Relaxed) {
                bail!("stopped while trying layers one at a time");
            }
            let done = (ri * n_layers + l) as f32 / (ranks.len() * n_layers) as f32;
            let what = if r >= h { "full rank".to_string() } else { format!("rank {r}") };
            on(format!("Trying layer {l}'s linear FFN alone at {what}"), 0.25 + 0.75 * done);
            let mut masks = none_masks();
            masks.ffn_linear = to_overrides(&fits, &model, r, &[l])?;
            layer_ppl[l][ri] = perplexity(&model, probe, &masks, None, false)?;
        }
    }

    Ok(Outcome { base: 0.0, rows: Vec::new(), ranks: ranks.to_vec(), layer_err, layer_ppl, calib_base, fits })
}
