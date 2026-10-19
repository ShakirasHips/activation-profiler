//! Brute-force search over combinations of the compression methods, to find the best model for a size.
//!
//! One pass over the calibration text records everything the three methods need, each is planned once,
//! and then every combination of FFN neuron merging × linear FFN stand-ins × attention compression is run
//! together and scored. The held-out text is split in two: candidates are compared on the first half
//! (validation), and only the Pareto-optimal ones (no other candidate is both smaller and better) are
//! measured on the second half (test), so the reported numbers aren't inflated by picking the best of many.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::Tensor;
use serde::Serialize;

use crate::model::{AttnWeights, Config, LayerStats, Masks, Model};
use crate::{Common, attn, linearize, load, merge, metrics, perplexity, windows};

/// Neurons per merge group.
const GROUP_SIZE: usize = 4;

pub struct Settings {
    pub common: Common,
    pub data: PathBuf,
    /// Split in two: validation (first half) and test (second half).
    pub eval: PathBuf,
    /// FFN neuron groups merged per layer; 0 means none.
    pub groups: Vec<usize>,
    /// Rank of the linear FFN stand-ins.
    pub lin_rank: usize,
    /// How many FFNs to replace with linear maps; 0 means none.
    pub lin_layers: Vec<usize>,
    /// Attention heads removed per layer, each tried with refit and with low rank; 0 means none.
    pub heads: Vec<usize>,
}

#[derive(Clone, Serialize)]
pub struct Candidate {
    /// FFN neuron groups merged per layer.
    pub groups: usize,
    /// FFNs replaced by linear maps, least damaging first.
    pub linear: Vec<usize>,
    /// Attention method and heads removed per layer (or the equivalent parameters).
    pub attn: Option<(attn::Method, usize)>,
    pub params_removed: usize,
    pub val_ppl: f64,
    pub test_ppl: Option<f64>,
    /// KL divergence from the original and top-1 agreement with it on the test half (Pareto-optimal only).
    pub test_kl: Option<f64>,
    pub test_top1: Option<f64>,
    pub pareto: bool,
}

impl Candidate {
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.groups > 0 {
            parts.push(format!("merge {} groups/layer", self.groups));
        }
        if !self.linear.is_empty() {
            parts.push(format!("linear FFN in {}", self.linear.iter().map(|l| format!("L{l}")).collect::<Vec<_>>().join(",")));
        }
        if let Some((m, h)) = self.attn {
            parts.push(format!("attention {} ({h} heads)", m.name()));
        }
        if parts.is_empty() { "original".into() } else { parts.join(" + ") }
    }
}

pub enum Event {
    /// What the run is doing, and roughly how far through it is (0 to 1).
    Status(String, f32),
    /// Original perplexity on the validation and test halves.
    Base { val: f64, test: f64 },
    /// A candidate measured on the validation half.
    Candidate(Candidate),
    /// Search done: every candidate, with the Pareto-optimal ones marked and measured on the test half.
    Frontier(Vec<Candidate>),
}

pub struct Outcome {
    pub base_val: f64,
    pub base_test: f64,
    pub candidates: Vec<Candidate>,
    pub lin_rank: usize,
    merge: merge::Outcome,
    lin: linearize::Outcome,
    attn: attn::Outcome,
}

/// Parameters a candidate removes from the whole model.
fn params_removed(cfg: &Config, groups: usize, linear: usize, lin_rank: usize, heads: usize) -> usize {
    let merged = groups * (GROUP_SIZE - 1) * cfg.params_per_neuron() * (cfg.num_hidden_layers - linear);
    merged + linear * linearize::saved_per_layer(cfg, lin_rank) + heads * cfg.params_per_head() * cfg.num_hidden_layers
}

impl Outcome {
    /// Masks that apply a candidate's compression to `model`.
    pub fn masks(&self, model: &Model, c: &Candidate) -> Result<Masks> {
        let mut m = Masks::none(model.cfg.num_hidden_layers);
        if c.groups > 0 {
            m.down = self.merge.overrides(model, merge::Method::Merge, c.groups)?;
        }
        if !c.linear.is_empty() {
            m.ffn_linear = self.lin.overrides(model, self.lin_rank, &c.linear)?;
        }
        if let Some((method, h)) = c.attn {
            m.attn = self.attn.overrides(model, method, h)?;
        }
        Ok(m)
    }

    /// The Pareto-optimal candidate removing the most parameters while its validation perplexity stays
    /// within `max_increase` (e.g. 0.1 for +10%) of the original.
    pub fn best_within(&self, max_increase: f64) -> Option<&Candidate> {
        self.candidates
            .iter()
            .filter(|c| c.pareto && c.val_ppl <= self.base_val * (1.0 + max_increase))
            .max_by_key(|c| c.params_removed)
    }
}

/// Marks candidates that no other candidate beats on both size and validation perplexity.
fn mark_pareto(cands: &mut [Candidate]) {
    let snapshot: Vec<(usize, f64)> = cands.iter().map(|c| (c.params_removed, c.val_ppl)).collect();
    for c in cands.iter_mut() {
        c.pareto = !snapshot.iter().any(|&(p, v)| {
            p >= c.params_removed && v <= c.val_ppl && (p > c.params_removed || v < c.val_ppl)
        });
    }
}

pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    on(Event::Status(format!("Loading {}", s.common.model), 0.0));
    let (model, tokenizer) = load(&s.common)?;
    let cfg = model.cfg.clone();
    let (n_layers, h, nh) = (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads);
    let clean = |v: &[usize], max: usize| {
        let mut v: Vec<usize> = v.iter().copied().filter(|&x| x <= max).collect();
        v.push(0);
        v.sort();
        v.dedup();
        v
    };
    let groups = clean(&s.groups, cfg.intermediate_size / GROUP_SIZE);
    let lin_layers = clean(&s.lin_layers, n_layers);
    let heads = clean(&s.heads, nh - 1);
    let lin_rank = s.lin_rank.clamp(1, h);
    let calib = windows(&s.data, &tokenizer, &s.common)?;
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    if eval.len() < 2 {
        bail!("{} needs at least two windows of text to split into validation and test", s.eval.display());
    }
    let (val, test) = eval.split_at(eval.len() / 2);
    let none = Masks::none(n_layers);

    on(Event::Status(format!("Recording statistics on {} windows of {}", calib.len(), s.data.display()), 0.0));
    let mut stats = vec![LayerStats::new(&cfg).with_gram().with_linear().with_attn(); n_layers];
    perplexity(&model, &calib, &none, Some(&mut stats), false)?;

    let nonzero = |v: &[usize]| v.iter().copied().filter(|&x| x > 0).collect::<Vec<_>>();
    let (merge_out, _) = merge::plan(&model, &mut stats, GROUP_SIZE, &nonzero(&groups), stop, &mut |msg, f| on(Event::Status(msg, 0.1 + 0.1 * f)))?;
    let probe = &calib[..calib.len().min(16)];
    let lin_out = linearize::plan(&model, &mut stats, &[lin_rank], probe, stop, &mut |msg, f| on(Event::Status(msg, 0.2 + 0.25 * f)))?;
    let (attn_out, _) = attn::plan(&model, &mut stats, &nonzero(&heads), stop, &mut |msg, f| on(Event::Status(msg, 0.45 + 0.1 * f)))?;
    drop(stats);

    on(Event::Status("Preparing compressed weights".into(), 0.55));
    // Each option's weights are built once and shared by every combination that uses it.
    let merge_w: Vec<Vec<Option<Tensor>>> = groups
        .iter()
        .map(|&g| if g == 0 { Ok(vec![None; n_layers]) } else { merge_out.overrides(&model, merge::Method::Merge, g) })
        .collect::<Result<_>>()?;
    let lin_pick: Vec<Vec<usize>> = lin_layers.iter().map(|&k| lin_out.pick(lin_rank, k)).collect();
    let lin_w: Vec<Vec<Option<Tensor>>> = lin_pick.iter().map(|ls| lin_out.overrides(&model, lin_rank, ls)).collect::<Result<_>>()?;
    let mut attn_opts: Vec<Option<(attn::Method, usize)>> = vec![None];
    for &k in heads.iter().filter(|&&k| k > 0) {
        attn_opts.push(Some((attn::Method::HeadRefit, k)));
        attn_opts.push(Some((attn::Method::LowRank, k)));
    }
    let attn_w: Vec<Vec<Option<AttnWeights>>> = attn_opts
        .iter()
        .map(|o| match o {
            None => Ok(vec![None; n_layers]),
            Some((m, k)) => attn_out.overrides(&model, *m, *k),
        })
        .collect::<Result<_>>()?;

    on(Event::Status(format!("Measuring the original model on {} validation + {} test windows", val.len(), test.len()), 0.58));
    let base_val = perplexity(&model, val, &none, None, false)?;
    let base_test = perplexity(&model, test, &none, None, false)?;
    on(Event::Base { val: base_val, test: base_test });

    let total = groups.len() * lin_layers.len() * attn_opts.len() - 1;
    let mut candidates = Vec::new();
    'search: for (gi, &g) in groups.iter().enumerate() {
        for (li, ls) in lin_pick.iter().enumerate() {
            for (ai, a) in attn_opts.iter().enumerate() {
                if g == 0 && ls.is_empty() && a.is_none() {
                    continue;
                }
                if stop.load(Ordering::Relaxed) {
                    break 'search;
                }
                let mut c = Candidate {
                    groups: g,
                    linear: ls.clone(),
                    attn: *a,
                    params_removed: params_removed(&cfg, g, ls.len(), lin_rank, a.map_or(0, |a| a.1)),
                    val_ppl: 0.0,
                    test_ppl: None,
                    test_kl: None,
                    test_top1: None,
                    pareto: false,
                };
                on(Event::Status(
                    format!("Candidate {}/{total}: {}", candidates.len() + 1, c.describe()),
                    0.6 + 0.35 * candidates.len() as f32 / total as f32,
                ));
                let mut masks = Masks::none(n_layers);
                masks.down = merge_w[gi].clone();
                masks.ffn_linear = lin_w[li].clone();
                masks.attn = attn_w[ai].clone();
                c.val_ppl = perplexity(&model, val, &masks, None, false)?;
                on(Event::Candidate(c.clone()));
                candidates.push(c);
            }
        }
    }

    mark_pareto(&mut candidates);
    let mut out = Outcome { base_val, base_test, candidates, lin_rank, merge: merge_out, lin: lin_out, attn: attn_out };
    let frontier: Vec<usize> = (0..out.candidates.len()).filter(|&i| out.candidates[i].pareto).collect();
    for (n, &i) in frontier.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        on(Event::Status(format!("Testing Pareto-optimal candidate {}/{}", n + 1, frontier.len()), 0.95 + 0.05 * n as f32 / frontier.len() as f32));
        let masks = out.masks(&model, &out.candidates[i])?;
        let cmp = metrics::compare(test, &model.device, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, &masks, None))?;
        let c = &mut out.candidates[i];
        (c.test_ppl, c.test_kl, c.test_top1) = (Some(cmp.ppl), Some(cmp.kl), Some(cmp.top1));
    }
    on(Event::Frontier(out.candidates.clone()));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(params_removed: usize, val_ppl: f64) -> Candidate {
        Candidate { groups: 0, linear: Vec::new(), attn: None, params_removed, val_ppl, test_ppl: None, test_kl: None, test_top1: None, pareto: false }
    }

    #[test]
    fn pareto_keeps_only_undominated_candidates() {
        let mut c = vec![cand(10, 10.5), cand(20, 11.0), cand(20, 13.0), cand(5, 12.5), cand(30, 15.0)];
        mark_pareto(&mut c);
        let front: Vec<bool> = c.iter().map(|c| c.pareto).collect();
        assert_eq!(front, [true, true, false, false, true]);
    }
}
