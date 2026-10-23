//! Could a model be fetched in pieces, only the FFN neurons a text needs? Measures, for each token, how much
//! damage it does to keep only its strongest `fraction` of each layer's FFN neurons (by |activation| × ‖down_proj
//! column‖, as the profile scores them), and how many neurons a passage and a whole text use between their tokens.
//!
//! The sets are an oracle: chosen from the full model's own activations, as a perfect predictor would choose
//! them. A real system has to guess them before running the layer, so these are upper bounds.
//!
//! Then the topic-pack test: each layer keeps only the neurons the first text used (at that fraction) for every
//! token, on held-out windows of the same text and of the second one.

use std::path::PathBuf;

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};
use serde::Serialize;

use crate::model::{LayerStats, Masks, Model};
use crate::{Common, load, windows};

pub struct Settings {
    pub common: Common,
    /// The text the sets are measured on (and the topic pack built from).
    pub data: PathBuf,
    /// A second, different text, for how much of its sets the first text's pack covers.
    pub other: PathBuf,
    pub fractions: Vec<f64>,
}

/// Damage against the full model on the same windows.
#[derive(Serialize, Clone, Copy, Default)]
pub struct Damage {
    pub ppl: f64,
    pub base_ppl: f64,
    pub kl: f64,
    pub top1: f64,
}

#[derive(Serialize)]
pub struct Row {
    pub fraction: f64,
    /// Keeping each token's own top neurons.
    pub per_token: Damage,
    /// Share of a layer's neurons that a 256-token window uses, mean over windows and layers.
    pub window_union: f64,
    /// Share used anywhere in the whole first text, mean over layers; and the share that covers 99% of all
    /// selections (the "hot" set worth keeping at hand).
    pub text_union: f64,
    pub text_hot99: f64,
    /// The same for the second text, and the share of its union outside the first text's.
    pub other_union: f64,
    pub other_outside: f64,
    /// Every token restricted to the first text's union (a topic pack): on the first text's held-out windows,
    /// and on the second text.
    pub pack_same: Damage,
    pub pack_other: Damage,
}

#[derive(Serialize)]
pub struct Report {
    pub model: String,
    pub layers: usize,
    pub neurons: usize,
    pub windows: usize,
    pub rows: Vec<Row>,
}

/// Every layer's FFN activations `[t, intermediate]` for window `w`, and the full model's logits `[t, vocab]`.
fn capture(model: &Model, w: &[u32]) -> Result<(Vec<Vec<f32>>, Tensor)> {
    let nl = model.cfg.num_hidden_layers;
    let mut stats = vec![LayerStats::new(&model.cfg).with_capture(); nl];
    let ids = Tensor::new(w, &model.device)?.unsqueeze(0)?;
    let logits = model.forward(&ids, &Masks::none(nl), Some(&mut stats))?.squeeze(0)?;
    let acts = stats
        .iter()
        .map(|s| Ok(s.captured.as_ref().expect("no capture").1.squeeze(0)?.to_dtype(DType::F32)?.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?))
        .collect::<Result<Vec<_>>>()?;
    Ok((acts, logits))
}

/// Per token, which neurons are among its `k` strongest: `[t * n]` of 0/1.
fn top_k(act: &[f32], norms: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut mask = vec![0f32; act.len()];
    let mut c = vec![0f32; n];
    for (row, m) in act.chunks(n).zip(mask.chunks_mut(n)) {
        for j in 0..n {
            c[j] = row[j].abs() * norms[j];
        }
        let mut sorted = c.clone();
        let (_, &mut kth, _) = sorted.select_nth_unstable_by(n - k, |a, b| a.total_cmp(b));
        let mut kept = 0;
        for j in 0..n {
            if c[j] >= kth && kept < k {
                m[j] = 1.0;
                kept += 1;
            }
        }
    }
    mask
}

/// Adds the damage of `logits` against `base` (both `[t, vocab]`) on window `w`.
fn add_damage(acc: &mut (f64, f64, f64, usize, usize), w: &[u32], base: &Tensor, logits: &Tensor) -> Result<()> {
    let t = w.len() - 1;
    let targets = Tensor::new(&w[1..], base.device())?.unsqueeze(1)?;
    let lp = |l: &Tensor| -> Result<Tensor> { Ok(candle_nn::ops::log_softmax(&l.narrow(0, 0, t)?.to_dtype(DType::F32)?, D::Minus1)?) };
    let (a, b) = (lp(base)?, lp(logits)?);
    acc.0 -= a.gather(&targets, 1)?.sum_all()?.to_scalar::<f32>()? as f64;
    acc.1 -= b.gather(&targets, 1)?.sum_all()?.to_scalar::<f32>()? as f64;
    acc.2 += (a.exp()? * (&a - &b)?)?.sum_all()?.to_scalar::<f32>()? as f64;
    let (ta, tb) = (a.argmax(D::Minus1)?.to_vec1::<u32>()?, b.argmax(D::Minus1)?.to_vec1::<u32>()?);
    acc.3 += ta.iter().zip(&tb).filter(|(x, y)| x == y).count();
    acc.4 += t;
    Ok(())
}

fn damage(acc: (f64, f64, f64, usize, usize)) -> Damage {
    let n = acc.4.max(1) as f64;
    Damage { base_ppl: (acc.0 / n).exp(), ppl: (acc.1 / n).exp(), kl: (acc.2 / n).max(0.0), top1: acc.3 as f64 / n }
}

pub fn run(s: &Settings, on: &mut dyn FnMut(String)) -> Result<Report> {
    on(format!("Loading {}", s.common.model));
    let (model, tok) = load(&s.common)?;
    let (nl, n) = (model.cfg.num_hidden_layers, model.cfg.intermediate_size);
    let dev = model.device.clone();
    let dtype = model.layer_weights(0).down.dtype();
    let norms: Vec<Vec<f32>> = (0..nl)
        .map(|l| Ok(model.layer_weights(l).down.to_dtype(DType::F32)?.sqr()?.sum(0)?.sqrt()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?))
        .collect::<Result<_>>()?;
    let all = windows(&s.data, &tok, &s.common)?;
    // The first three quarters build the topic pack; the rest are held out to test it on.
    let split = (all.len() * 3 / 4).max(1);
    let (build, held) = all.split_at(split);
    let other = windows(&s.other, &tok, &s.common)?;
    on(format!("{} windows of {} ({} to build the pack, {} held out), {} of {}", all.len(), s.data.display(), build.len(), held.len(), other.len(), s.other.display()));

    let mut rows = Vec::new();
    for &f in &s.fractions {
        let k = ((f * n as f64).round() as usize).clamp(1, n);
        on(format!("Keeping the top {:.0}% ({k} of {n}) per token", 100.0 * f));
        // How many tokens selected each neuron, per layer, in the first text and the second.
        let mut counts = vec![vec![0u64; n]; nl];
        let mut other_counts = vec![vec![0u64; n]; nl];
        let (mut per_token, mut window_union, mut windows_seen) = ((0.0, 0.0, 0.0, 0, 0), 0.0, 0usize);
        for (wi, w) in all.iter().enumerate() {
            let (acts, base) = capture(&model, w)?;
            let mut masks = Masks::none(nl);
            for l in 0..nl {
                let m = top_k(&acts[l], &norms[l], n, k);
                let mut used = vec![false; n];
                for row in m.chunks(n) {
                    for j in 0..n {
                        if row[j] > 0.0 {
                            used[j] = true;
                            if wi < split {
                                counts[l][j] += 1;
                            }
                        }
                    }
                }
                window_union += used.iter().filter(|&&u| u).count() as f64 / n as f64;
                masks.ffn[l] = Some(Tensor::from_vec(m, (1, w.len(), n), &dev)?.to_dtype(dtype)?);
            }
            windows_seen += 1;
            let logits = model.forward(&Tensor::new(w.as_slice(), &dev)?.unsqueeze(0)?, &masks, None)?.squeeze(0)?;
            add_damage(&mut per_token, w, &base, &logits)?;
        }
        for w in &other {
            let (acts, _) = capture(&model, w)?;
            for l in 0..nl {
                for row in top_k(&acts[l], &norms[l], n, k).chunks(n) {
                    for j in 0..n {
                        other_counts[l][j] += (row[j] > 0.0) as u64;
                    }
                }
            }
        }

        let union = |c: &[Vec<u64>]| c.iter().map(|l| l.iter().filter(|&&x| x > 0).count() as f64 / n as f64).sum::<f64>() / nl as f64;
        let hot99 = counts
            .iter()
            .map(|l| {
                let mut v = l.clone();
                v.sort_unstable_by(|a, b| b.cmp(a));
                let total: u64 = v.iter().sum();
                let (mut acc, mut i) = (0u64, 0usize);
                while i < v.len() && (acc as f64) < 0.99 * total as f64 {
                    acc += v[i];
                    i += 1;
                }
                i as f64 / n as f64
            })
            .sum::<f64>()
            / nl as f64;
        let outside = (0..nl)
            .map(|l| {
                let u = other_counts[l].iter().filter(|&&x| x > 0).count().max(1);
                (0..n).filter(|&j| other_counts[l][j] > 0 && counts[l][j] == 0).count() as f64 / u as f64
            })
            .sum::<f64>()
            / nl as f64;

        // The topic pack: every token keeps only the neurons the building windows used.
        let mut pack = Masks::none(nl);
        for l in 0..nl {
            let m: Vec<f32> = counts[l].iter().map(|&c| (c > 0) as u8 as f32).collect();
            pack.ffn[l] = Some(Tensor::new(m, &dev)?.to_dtype(dtype)?);
        }
        let none = Masks::none(nl);
        let eval_pack = |ws: &[Vec<u32>]| -> Result<Damage> {
            let mut acc = (0.0, 0.0, 0.0, 0, 0);
            for w in ws {
                let ids = Tensor::new(w.as_slice(), &dev)?.unsqueeze(0)?;
                let base = model.forward(&ids, &none, None)?.squeeze(0)?;
                let logits = model.forward(&ids, &pack, None)?.squeeze(0)?;
                add_damage(&mut acc, w, &base, &logits)?;
            }
            Ok(damage(acc))
        };
        let (pack_same, pack_other) = (eval_pack(held)?, eval_pack(&other)?);
        let row = Row {
            fraction: f,
            per_token: damage(per_token),
            window_union: window_union / (windows_seen * nl) as f64,
            text_union: union(&counts),
            text_hot99: hot99,
            other_union: union(&other_counts),
            other_outside: outside,
            pack_same,
            pack_other,
        };
        on(format!(
            "  per token: ppl {:.2} (from {:.2}), KL {:.3} | window uses {:.0}%, text {:.0}% (hot 99%: {:.0}%) | pack: ppl {:.2} same text, {:.2} other (from {:.2})",
            row.per_token.ppl, row.per_token.base_ppl, row.per_token.kl, 100.0 * row.window_union, 100.0 * row.text_union, 100.0 * row.text_hot99,
            row.pack_same.ppl, row.pack_other.ppl, row.pack_other.base_ppl
        ));
        rows.push(row);
    }
    Ok(Report { model: s.common.model.clone(), layers: nl, neurons: n, windows: all.len(), rows })
}
