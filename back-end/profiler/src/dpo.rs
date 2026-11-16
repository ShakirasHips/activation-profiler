//! `pack-dpo`: a package trained further on which of two of its own replies the judge preferred (Direct Preference
//! Optimization, Rafailov et al., 2023). Copying the teacher's answers teaches the 360M how the teacher writes;
//! this teaches it away from its own mistakes. For each pair the loss is
//! −log σ(β·[(log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected))]), with π the package
//! being trained and π_ref the package it started as (both on the base rounded to 4 bits, as the page runs it), the
//! log-probabilities summed over the reply's tokens.
//!
//! Pairs are JSONL lines `{"domain", "question", "chosen", "rejected"}` (`scripts/improve_data.py pairs` makes them
//! from `pack-answer --train-split --samples 2` judged by `judge`). A tenth are held out: the share of them whose
//! chosen reply the package favours more than the reference does is reported before and after.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use serde::Deserialize;

use crate::model::{Masks, Model};
use crate::pack::{self, Chat, Package};
use crate::{Common, Lcg, load_as};

pub struct DpoSettings {
    pub common: Common,
    /// The package to start from (and the reference).
    pub pack: PathBuf,
    pub pairs: PathBuf,
    pub out: PathBuf,
    pub steps: usize,
    pub beta: f64,
    pub lr: f64,
    /// Tokens a question and its reply may take (pairs with a longer one are left out).
    pub window: usize,
    /// Qwen3.5: each layer run again in the backward pass (`Model::backward_checkpointed`), so longer windows fit.
    pub recompute: bool,
}

#[derive(Deserialize)]
struct Pair {
    question: String,
    chosen: String,
    rejected: String,
}

/// A question and its reply with the chat template, as `pack::read_chats` writes them (through a file, so the
/// tokens are exactly training's).
fn chats(pairs: &[Pair], tok: &tokenizers::Tokenizer, which: fn(&Pair) -> &str, dir: &Path, name: &str, window: usize) -> Result<Vec<Chat>> {
    let path = dir.join(name);
    let lines: String = pairs
        .iter()
        .map(|p| serde_json::json!({ "messages": [{ "role": "user", "content": p.question }, { "role": "assistant", "content": which(p) }] }).to_string() + "\n")
        .collect();
    std::fs::write(&path, lines)?;
    pack::read_chats(&path, tok, window, None)
}

/// Each row's summed log-probability of its scored tokens, for `chats` run as one batch: `[n]`.
fn reply_logps(model: &Model, masks: &Masks, chats: &[&Chat], pad: u32) -> Result<Tensor> {
    let (ids, w) = batch(chats, pad, &model.device)?;
    Ok(logps_of(&model.forward(&ids, masks, None)?, &ids, &w)?)
}

/// `chats` padded to one length: their ids `[b, t]`, and 1 at each next token scored (a reply's) `[b, t − 1]`.
fn batch(chats: &[&Chat], pad: u32, dev: &candle_core::Device) -> Result<(Tensor, Tensor)> {
    let t = chats.iter().map(|c| c.ids.len()).max().unwrap_or(1);
    let ids: Vec<Vec<u32>> = chats.iter().map(|c| c.ids.iter().copied().chain(std::iter::repeat_n(pad, t - c.ids.len())).collect()).collect();
    let w: Vec<Vec<f32>> = chats.iter().map(|c| c.scored.iter().map(|&s| s as u8 as f32).chain(std::iter::repeat_n(0.0, t - c.ids.len())).collect()).collect();
    Ok((Tensor::new(ids, dev)?, Tensor::new(w, dev)?.narrow(1, 1, t - 1)?))
}

/// Each row's summed log-probability of its scored tokens `[b]`, from the logits.
fn logps_of(logits: &Tensor, ids: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    let t = ids.dim(1)?;
    let logp = candle_nn::ops::log_softmax(&logits.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
    let lp = logp.gather(&ids.narrow(1, 1, t - 1)?.contiguous()?.unsqueeze(2)?, 2)?.squeeze(2)?;
    (lp * w)?.sum(1)
}

pub fn train(s: &DpoSettings) -> Result<()> {
    let (mut model, tok) = load_as(&s.common, Some(DType::BF16))?;
    let dev = model.device.clone();
    let nl = model.cfg.num_hidden_layers;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let base = pack::rounded_base(&model)?;
    let on_base = |mut m: Masks| -> Masks {
        (m.attn, m.mlp) = (base.attn.clone(), base.mlp.clone());
        m
    };
    let (pack, info) = Package::load(&s.pack, &dev)?;
    if info.rank == 0 {
        bail!("{} has no LoRA factors to train", s.pack.display());
    }

    let all: Vec<Pair> = std::fs::read_to_string(&s.pairs)
        .with_context(|| format!("reading {}", s.pairs.display()))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    // A reply cut off by the window would score only its start: such pairs are left out, and so is any whose question
    // leaves no room for a reply.
    std::fs::create_dir_all(&s.out)?;
    let w = s.window;
    let (c, r) = (chats(&all, &tok, |p| &p.chosen, &s.out, "chosen.jsonl", w)?, chats(&all, &tok, |p| &p.rejected, &s.out, "rejected.jsonl", w)?);
    if c.len() != all.len() || r.len() != all.len() {
        bail!("some pairs have no room for a reply in {w} tokens ({} chosen, {} rejected of {}): leave out long questions", c.len(), r.len(), all.len());
    }
    let keep: Vec<usize> = (0..all.len()).filter(|&i| c[i].ids.len() < w && r[i].ids.len() < w).collect();
    if keep.len() < 20 {
        bail!("only {} of {} pairs fit in {w} tokens", keep.len(), all.len());
    }
    let held: Vec<usize> = keep.iter().copied().filter(|i| i % 10 == 0).collect();
    let train: Vec<usize> = keep.iter().copied().filter(|i| i % 10 != 0).collect();
    eprintln!("{} pairs ({} kept whole): {} to train on, {} held out", all.len(), keep.len(), train.len(), held.len());

    // The reference's log-probabilities, once.
    let reference = on_base(pack.masks_detached(nl, DType::BF16)?);
    let mut refs = vec![(0f32, 0f32); all.len()];
    for &i in &keep {
        let lp = reply_logps(&model, &reference, &[&c[i], &r[i]], pad)?.to_vec1::<f32>()?;
        refs[i] = (lp[0], lp[1]);
    }
    drop(reference);
    // Held-out pairs where the package now favours the chosen reply more than the reference did, and the mean margin.
    let check = |model: &Model, masks: &Masks| -> Result<(f64, f64)> {
        let (mut won, mut margin) = (0usize, 0f64);
        for &i in &held {
            let lp = reply_logps(model, masks, &[&c[i], &r[i]], pad)?.to_vec1::<f32>()?;
            let m = ((lp[0] - refs[i].0) - (lp[1] - refs[i].1)) as f64;
            won += (m > 0.0) as usize;
            margin += m;
        }
        Ok((won as f64 / held.len().max(1) as f64, margin / held.len().max(1) as f64))
    };

    let vars = pack.dense_vars();
    let mut opt = AdamW::new(vars.clone(), ParamsAdamW { lr: s.lr, weight_decay: 0.0, ..Default::default() })?;
    let mut rng = Lcg(31);
    let warm = (s.steps / 20).max(1);
    let (mut avg_loss, mut avg_acc) = (None::<f64>, None::<f64>);
    for step in 1..=s.steps {
        let lr = if step <= warm { s.lr * step as f64 / warm as f64 } else { s.lr * (1.0 - 0.9 * (step - warm) as f64 / (s.steps - warm).max(1) as f64) };
        opt.set_learning_rate(lr);
        let i = train[(rng.next() * train.len() as f32) as usize % train.len()];
        let ref_diff = (refs[i].0 - refs[i].1) as f64;
        // The chosen reply and the rejected one each on its own, its gradient taken and its graph let go before the
        // next (both in one batch ran Qwen3.5's DeltaNet backward out of the GPU's memory). With x = β·(policy margin
        // − reference margin) and the loss −log σ(x) = log(1 + e^−x), the loss's gradient is g·(∇chosen − ∇rejected),
        // g = −β·σ(−x).
        let mut grad_of = |chat: &Chat| -> Result<(f64, Vec<Option<Tensor>>)> {
            let masks = on_base(pack.masks(nl, DType::BF16)?);
            if s.recompute {
                let (ids, w) = batch(&[chat], pad, &dev)?;
                model.grad = true;
                let out = model.backward_checkpointed(&ids, &masks, None, &vars, &mut |logits| logps_of(logits, &ids, &w)?.sum_all());
                model.grad = false;
                let (lp, g) = out?;
                return Ok((lp.to_scalar::<f32>()? as f64, vars.iter().map(|x| g.get(x.as_tensor()).cloned()).collect()));
            }
            model.grad = true;
            let lp = reply_logps(&model, &masks, &[chat], pad)?;
            model.grad = false;
            let v = lp.to_vec1::<f32>()?[0] as f64;
            let g = lp.backward()?;
            Ok((v, vars.iter().map(|x| g.get(x.as_tensor()).cloned()).collect()))
        };
        let (lc, gc) = grad_of(&c[i])?;
        let (lr_, gr) = grad_of(&r[i])?;
        let xv = s.beta * ((lc - lr_) - ref_diff);
        let l = (1.0 + (-xv).exp()).ln();
        let g = -s.beta / (1.0 + xv.exp());
        let mut grads = candle_core::backprop::GradStore::default();
        for ((v, a), b) in vars.iter().zip(gc).zip(gr) {
            let total = match (a, b) {
                (Some(a), Some(b)) => ((a - b)? * g)?,
                (Some(a), None) => (a * g)?,
                (None, Some(b)) => (b * -g)?,
                (None, None) => continue,
            };
            grads.insert(v.as_tensor(), total);
        }
        opt.step(&grads)?;
        dev.synchronize()?;
        avg_loss = Some(avg_loss.map_or(l, |a| 0.95 * a + 0.05 * l));
        avg_acc = Some(avg_acc.map_or((xv > 0.0) as u8 as f64, |a| 0.95 * a + 0.05 * (xv > 0.0) as u8 as f64));
        if step % 50 == 0 {
            eprintln!("step {step}/{}: loss {:.4}, chosen favoured {:.0}% (smoothed)", s.steps, avg_loss.unwrap(), 100.0 * avg_acc.unwrap());
        }
    }
    let (won, margin) = check(&model, &on_base(pack.masks_detached(nl, DType::BF16)?))?;
    eprintln!("held out: the chosen reply favoured more than by the reference in {:.1}% of {} pairs (mean margin {margin:+.2} nats)", 100.0 * won, held.len());
    let mut info = info;
    info.steps += s.steps;
    pack.save(&s.out, &info)?;
    for f in ["chosen.jsonl", "rejected.jsonl"] {
        let _ = std::fs::remove_file(s.out.join(f));
    }
    eprintln!("saved {}", s.out.display());
    Ok(())
}
