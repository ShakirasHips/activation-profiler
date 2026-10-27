//! Heal a compressed model with a short fine-tune: the remaining full-size weights learn to match the
//! original model's predictions (distillation: cross-entropy against its full next-token distribution).
//!
//! Removed neurons and heads are held at zero by masks, and linear or low-rank stand-ins stay frozen, so
//! the healed model is exactly as small as before. The held-out text is split like in `search`: the best
//! checkpoint is chosen on the first half and the before/after numbers are reported on the second.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::{D, DType, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

use crate::metrics::{Comparison, compare};
use crate::model::{AttnWeights, Masks, MlpWeights, Model};
use crate::{Common, Lcg, load_as, perplexity, windows};

pub struct Settings {
    pub common: Common,
    /// Text to train on.
    pub data: PathBuf,
    /// Held-out text: first half picks the checkpoint, second half reports.
    pub eval: PathBuf,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub eval_every: usize,
}

pub enum Event {
    Status(String),
    /// Training is about to start. Perplexities are on the validation half: `base` for the original model,
    /// `before` for the compressed one.
    Started { trainable: usize, windows: usize, base: f64, before: f64 },
    /// Student cross-entropy on the training text, smoothed over the last ~10 steps.
    Step { step: usize, loss: f32 },
    /// Validation perplexity at a check; `saved` when it is the best so far.
    Eval { step: usize, ppl: f64, saved: bool },
}

pub struct Outcome {
    /// The healed model (f32) and the masks to run it with.
    pub model: Model,
    pub masks: Masks,
    /// Test-half perplexity of the original, the compressed model before healing, and after.
    pub test: (f64, f64, f64),
    /// Test-half comparison with the original, before and after healing.
    pub test_cmp: (Comparison, Comparison),
    /// Best validation perplexity and its step (0 = healing never helped).
    pub best: (f64, usize),
    pub steps_run: usize,
}

/// `masks` converted to `model`'s dtype and device.
fn masks_for(model: &Model, m: Masks) -> Result<Masks> {
    let dtype = model.unembedding().1.dtype();
    let conv = |t: Tensor| t.to_dtype(dtype)?.to_device(&model.device);
    let convs = |v: Vec<Option<Tensor>>| v.into_iter().map(|t| t.map(conv).transpose()).collect::<candle_core::Result<Vec<_>>>();
    Ok(Masks {
        ffn: convs(m.ffn)?,
        heads: convs(m.heads)?,
        skip: m.skip,
        added_off: m.added_off,
        down: convs(m.down)?,
        ffn_linear: convs(m.ffn_linear)?,
        attn: m
            .attn
            .into_iter()
            .map(|a| a.map(|a| Ok::<_, candle_core::Error>(AttnWeights { q: conv(a.q)?, k: conv(a.k)?, v: conv(a.v)?, o: conv(a.o)? })).transpose())
            .collect::<candle_core::Result<Vec<_>>>()?,
        mlp: m
            .mlp
            .into_iter()
            .map(|w| w.map(|w| Ok::<_, candle_core::Error>(MlpWeights { ln2: conv(w.ln2)?, gate: conv(w.gate)?, up: conv(w.up)?, down: conv(w.down)? })).transpose())
            .collect::<candle_core::Result<Vec<_>>>()?,
        lora: m.lora,
        memory: m.memory,
        ffn_add: m.ffn_add,
        facts: m.facts,
    })
}

/// Heals the model that `masks` (built against the same pretrained weights) describes.
pub fn run(s: &Settings, masks: Masks, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    on(Event::Status(format!("Loading {} in f32 (student and teacher)", s.common.model)));
    // f32: bf16 is too coarse for the small updates of fine-tuning.
    let (mut student, tokenizer) = load_as(&s.common, Some(DType::F32))?;
    let (teacher, _) = load_as(&s.common, Some(DType::F32))?;
    let n_layers = student.cfg.num_hidden_layers;
    let mut masks = masks_for(&student, masks)?;
    student.bake(&mut masks)?;

    let seq = s.common.seq_len;
    let data: Vec<Vec<u32>> = windows(&s.data, &tokenizer, &s.common)?.into_iter().filter(|w| w.len() == seq).collect();
    if data.is_empty() {
        bail!("{} needs at least {seq} tokens of text", s.data.display());
    }
    let eval = windows(&s.eval, &tokenizer, &s.common)?;
    if eval.len() < 2 {
        bail!("{} needs at least two windows of text to split into validation and test", s.eval.display());
    }
    let (val, test) = eval.split_at(eval.len() / 2);
    let none = Masks::none(n_layers);
    on(Event::Status("Measuring the original and compressed models".into()));
    let base = perplexity(&teacher, val, &none, None, false)?;
    let before = perplexity(&student, val, &masks, None, false)?;
    let cmp_before = compare(test, &teacher.device, |ids| teacher.forward(ids, &none, None), |ids| student.forward(ids, &masks, None))?;

    let vars = student.make_trainable()?;
    let trainable = vars.iter().map(|v| v.elem_count()).sum();
    on(Event::Started { trainable, windows: data.len(), base, before });
    let mut opt = AdamW::new(vars.clone(), ParamsAdamW { lr: s.lr, weight_decay: 0.0, ..Default::default() })?;
    let mut rng = Lcg(11);
    let mut avg: Option<f32> = None;
    // Step 0 is the compressed model as it was; the snapshot holds the best weights so far.
    let copy = |vars: &[candle_core::Var]| vars.iter().map(|v| v.as_tensor().copy()).collect::<candle_core::Result<Vec<_>>>();
    let mut best = (before, 0);
    let mut snapshot = copy(&vars)?;
    let mut steps_run = 0;
    for step in 1..=s.steps {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let batch = (0..s.batch)
            .map(|_| Tensor::new(data[(rng.next() * data.len() as f32) as usize % data.len()].as_slice(), &student.device))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let ids = Tensor::stack(&batch, 0)?.narrow(1, 0, seq - 1)?;
        let targets = Tensor::stack(&batch, 0)?.narrow(1, 1, seq - 1)?.flatten_all()?;
        let teacher_p = candle_nn::ops::softmax_last_dim(&teacher.forward(&ids, &none, None)?.flatten_to(1)?)?;
        student.grad = true;
        let logits = student.forward(&ids, &masks, None)?.flatten_to(1)?;
        student.grad = false;
        let logp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
        let loss = (teacher_p * &logp)?.sum(D::Minus1)?.mean_all()?.neg()?;
        opt.backward_step(&loss)?;
        let ce = candle_nn::loss::cross_entropy(&logits.detach(), &targets)?.to_scalar::<f32>()?;
        let a = avg.map_or(ce, |a| 0.9 * a + 0.1 * ce);
        avg = Some(a);
        steps_run = step;
        on(Event::Step { step, loss: a });
        if step % s.eval_every == 0 || step == s.steps {
            let ppl = perplexity(&student, val, &masks, None, false)?;
            let saved = ppl < best.0;
            if saved {
                best = (ppl, step);
                snapshot = copy(&vars)?;
            }
            on(Event::Eval { step, ppl, saved });
        }
    }
    // Keep the best checkpoint: the compressed weights as they were if healing never helped.
    for (v, t) in vars.iter().zip(snapshot) {
        v.set(&t)?;
    }
    on(Event::Status("Measuring the healed model on the test half".into()));
    let cmp_after = compare(test, &teacher.device, |ids| teacher.forward(ids, &none, None), |ids| student.forward(ids, &masks, None))?;
    let test = (cmp_before.base_ppl, cmp_before.ppl, cmp_after.ppl);
    Ok(Outcome { model: student, masks, test, test_cmp: (cmp_before, cmp_after), best, steps_run })
}
