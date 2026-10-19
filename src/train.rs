//! Block-expansion training shared by the `train` command and the GUI's Train tab: insert new layers,
//! train only them, and keep the checkpoint with the lowest perplexity on held-out text.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use candle_core::{DType, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

use crate::model::Masks;
use crate::{Common, Lcg, load_as, perplexity, windows};

pub struct Settings {
    pub common: Common,
    pub data: PathBuf,
    pub eval: Option<PathBuf>,
    /// Insert a new layer after each of these layers.
    pub after: Vec<usize>,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub eval_every: usize,
    pub out: PathBuf,
}

pub enum Event {
    /// What the run is doing before the first step.
    Status(String),
    Started { trainable: usize, windows: usize, base: Option<f64> },
    /// Training loss after a step, smoothed over the last ~10 steps.
    Step { step: usize, loss: f32 },
    /// Held-out perplexity at a check; `saved` when it is the best so far and was written to disk.
    Eval { step: usize, ppl: f64, saved: bool },
}

pub struct Outcome {
    /// Held-out perplexity of the original model.
    pub base: Option<f64>,
    /// (perplexity, step) of the saved checkpoint; step 0 means training never beat the original.
    pub best: Option<(f64, usize)>,
    pub trainable: usize,
    pub steps_run: usize,
}

/// `n` new layer positions spread evenly through a model with `n_layers` layers.
pub fn spread(n_layers: usize, n: usize) -> Vec<usize> {
    (1..=n).map(|k| (k * n_layers / (n + 1)).saturating_sub(1)).collect()
}

/// Trains new layers and writes them to `s.out`. Checks `stop` before every step.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    on(Event::Status(format!("Loading {} in f32", s.common.model)));
    // Train in f32: bf16 is too coarse for the small weight updates of fine-tuning.
    let (mut model, tokenizer) = load_as(&s.common, Some(DType::F32))?;
    let n_layers = model.cfg.num_hidden_layers;
    if let Some(l) = s.after.iter().find(|&&l| l >= n_layers) {
        bail!("layer {l} out of range (model has {n_layers})");
    }
    let seq = s.common.seq_len;
    let data: Vec<Vec<u32>> = windows(&s.data, &tokenizer, &s.common)?.into_iter().filter(|w| w.len() == seq).collect();
    if data.is_empty() {
        bail!("{} needs at least {seq} tokens of text", s.data.display());
    }
    let eval = s.eval.as_ref().map(|p| windows(p, &tokenizer, &s.common)).transpose()?;
    let masks = Masks::none(n_layers);
    let base = match &eval {
        Some(e) => {
            on(Event::Status("Measuring the original model on the held-out text".into()));
            Some(perplexity(&model, e, &masks, None, false)?)
        }
        None => None,
    };

    let mut vars = Vec::new();
    for &l in &s.after {
        vars.extend(model.insert_layer(l)?);
    }
    let trainable = vars.iter().map(|v| v.elem_count()).sum();
    on(Event::Started { trainable, windows: data.len(), base });
    let mut opt = AdamW::new(vars, ParamsAdamW { lr: s.lr, weight_decay: 0.0, ..Default::default() })?;
    model.grad = true;
    let mut rng = Lcg(7);
    let mut avg: Option<f32> = None;
    // Step 0 is the untrained model, which equals the original.
    let mut best = base.map(|b| (b, 0));
    let mut steps_run = 0;
    for step in 1..=s.steps {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let batch = (0..s.batch)
            .map(|_| Tensor::new(data[(rng.next() * data.len() as f32) as usize % data.len()].as_slice(), &model.device))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let ids = Tensor::stack(&batch, 0)?;
        let logits = model.forward(&ids.narrow(1, 0, seq - 1)?, &masks, None)?;
        let loss = candle_nn::loss::cross_entropy(&logits.flatten_to(1)?, &ids.narrow(1, 1, seq - 1)?.flatten_all()?)?;
        opt.backward_step(&loss)?;
        let l = loss.to_scalar::<f32>()?;
        let a = avg.map_or(l, |a| 0.9 * a + 0.1 * l);
        avg = Some(a);
        steps_run = step;
        on(Event::Step { step, loss: a });
        if let (Some(e), Some((best_ppl, _))) = (&eval, best)
            && (step % s.eval_every == 0 || step == s.steps)
        {
            model.grad = false;
            let ppl = perplexity(&model, e, &masks, None, false)?;
            model.grad = true;
            let saved = ppl < best_ppl;
            if saved {
                best = Some((ppl, step));
                model.save_added(&s.out)?;
            }
            on(Event::Eval { step, ppl, saved });
        }
    }
    model.grad = false;
    // Without a better checkpoint on disk, keep the last step so there is always something to load.
    if !matches!(best, Some((_, step)) if step > 0) {
        model.save_added(&s.out)?;
    }
    Ok(Outcome { base, best, trainable, steps_run })
}
