//! Compare a model saved by `search --export` with the original it came from: size, speed and quality.
//! Shared by the `bench` command and the GUI's Benchmark section.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use crate::export::CompactModel;
use crate::metrics::{self, Comparison};
use crate::model::{KvCache, Masks, Model};
use crate::{Common, device, load_as, windows};

pub struct Settings {
    /// Directory written by `search --export`.
    pub dir: PathBuf,
    /// Held-out text for perplexity, KL divergence and top-1 agreement.
    pub eval: Option<PathBuf>,
    /// Multiple-choice questions (JSONL), and how many of them to use.
    pub tasks: Option<PathBuf>,
    pub max_questions: Option<usize>,
    /// Tokens per eval window and per sequence in the prefill timing.
    pub seq_len: usize,
    pub max_windows: Option<usize>,
    /// Sequences per batch in the prefill timing.
    pub batch: usize,
    /// Tokens generated one at a time in the decode timing.
    pub decode: usize,
    pub gpu: bool,
}

pub enum Event {
    /// What the run is doing, and roughly how far through it is (0 to 1).
    Status(String, f32),
}

/// Accuracy and length-normalised accuracy on multiple-choice questions.
pub type Accuracy = (f64, f64);

/// Results; each pair is (original, compressed).
#[derive(Clone)]
pub struct Report {
    pub source: String,
    /// e.g. "bf16 on GPU".
    pub device: String,
    pub dtype_bytes: usize,
    pub layers: (usize, usize),
    pub params: (usize, usize),
    /// Tokens per second.
    pub prefill: (f64, f64),
    pub decode: (f64, f64),
    pub compare: Option<Comparison>,
    /// Questions answered, then (accuracy, length-normalised accuracy) per model.
    pub tasks: Option<(usize, Accuracy, Accuracy)>,
    /// One line per compressed layer.
    pub layer_lines: Vec<String>,
}

impl Report {
    /// The results as table rows: (what, original, compressed, note).
    pub fn rows(&self) -> Vec<(String, String, String, String)> {
        let mut out = Vec::new();
        let mut row = |a: &str, b: String, c: String, d: String| out.push((a.to_string(), b, c, d));
        let ratio = |a: f64, b: f64| format!("{:.2}x", b / a);
        let change = |a: f64, b: f64| format!("{:+.1}%", 100.0 * (b / a - 1.0));
        let (p0, p1) = self.params;
        row("layers", self.layers.0.to_string(), self.layers.1.to_string(), String::new());
        row("parameters", format!("{:.1}M", p0 as f64 / 1e6), format!("{:.1}M", p1 as f64 / 1e6), change(p0 as f64, p1 as f64));
        let mb = |p: usize| format!("{:.0} MB", (p * self.dtype_bytes) as f64 / 1e6);
        row("weight memory", mb(p0), mb(p1), String::new());
        row("prefill tokens/s", format!("{:.0}", self.prefill.0), format!("{:.0}", self.prefill.1), ratio(self.prefill.0, self.prefill.1));
        row("decode tokens/s", format!("{:.1}", self.decode.0), format!("{:.1}", self.decode.1), ratio(self.decode.0, self.decode.1));
        if let Some(c) = &self.compare {
            row("perplexity", format!("{:.2}", c.base_ppl), format!("{:.2}", c.ppl), change(c.base_ppl, c.ppl));
            row("KL from original", String::new(), format!("{:.3}", c.kl), "nats/token".into());
            row("same top-1 token", String::new(), format!("{:.1}%", 100.0 * c.top1), String::new());
        }
        if let Some((n, (a0, n0), (a1, n1))) = self.tasks {
            row("task accuracy", format!("{:.1}%", 100.0 * a0), format!("{:.1}%", 100.0 * a1), format!("{n} questions"));
            row("  length-normalised", format!("{:.1}%", 100.0 * n0), format!("{:.1}%", 100.0 * n1), String::new());
        }
        out
    }
}

/// Best rate of `work` (which returns how many tokens it processed) over about a second, after half a second of
/// warm-up: a GPU that has been idle runs several times slower until its clocks come up.
fn best_rate(mut work: impl FnMut() -> Result<usize>) -> Result<f64> {
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < 0.5 {
        work()?;
    }
    let (start, mut best, mut runs) = (Instant::now(), 0.0f64, 0);
    while runs < 3 || start.elapsed().as_secs_f64() < 1.0 {
        let t = Instant::now();
        let n = work()?;
        best = best.max(n as f64 / t.elapsed().as_secs_f64());
        runs += 1;
    }
    Ok(best)
}

/// Tokens per second of a batched forward pass over `batch` sequences of `seq` tokens.
fn time_prefill(device: &Device, vocab: usize, batch: usize, seq: usize, forward: impl Fn(&Tensor) -> candle_core::Result<Tensor>) -> Result<f64> {
    let ids: Vec<u32> = (0..batch * seq).map(|i| (i * 7919 % vocab) as u32).collect();
    let ids = Tensor::from_vec(ids, (batch, seq), device)?;
    best_rate(|| {
        // Reading a value back waits for the GPU to finish.
        forward(&ids)?.narrow(1, seq - 1, 1)?.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()?;
        Ok(batch * seq)
    })
}

/// Tokens per second generating `n` tokens greedily, one at a time with a KV cache, after a short prompt
/// (one batched step, counted in the time). `step` runs new tokens through the model, extending the cache.
fn time_decode(device: &Device, vocab: usize, n: usize, mut step: impl FnMut(&Tensor, &mut KvCache) -> candle_core::Result<Tensor>) -> Result<f64> {
    let prompt: Vec<u32> = (0..32.min(vocab)).map(|i| (i * 7919 % vocab) as u32).collect();
    best_rate(|| {
        let mut cache = KvCache::new();
        let mut last = step(&Tensor::new(prompt.as_slice(), device)?.unsqueeze(0)?, &mut cache)?;
        for _ in 0..n {
            let next = last.squeeze(0)?.get(last.dim(1)? - 1)?.argmax(0)?.to_scalar::<u32>()?;
            last = step(&Tensor::new(&[next], device)?.unsqueeze(0)?, &mut cache)?;
        }
        Ok(n)
    })
}

/// Loads the compressed model in `s.dir` and its original, then measures both.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Report> {
    let dev = device(s.gpu)?;
    let dtype = if dev.is_cuda() { DType::BF16 } else { DType::F32 };
    on(Event::Status(format!("Loading {}", s.dir.display()), 0.0));
    let compact = CompactModel::load(&s.dir, dtype, &dev)?;
    run_compact(&compact, s, stop, on)
}

/// Measures an already built compressed model (in bf16 on the GPU with `s.gpu`, else f32 on the CPU) against
/// its original, which is loaded here. `s.dir` is not used.
pub fn run_compact(compact: &CompactModel, s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Report> {
    let dtype = compact.embed_dtype();
    let source = compact.spec.source.clone();
    let common = Common { model: source.clone(), seq_len: s.seq_len, max_windows: s.max_windows, gpu: s.gpu };
    on(Event::Status(format!("Loading the original, {source}"), 0.05));
    let (original, tokenizer) = load_as(&common, Some(dtype))?;
    let eval = s.eval.as_ref().map(|e| windows(e, &tokenizer, &common)).transpose()?;
    let tasks = s.tasks.as_ref().map(|t| metrics::load_questions(t, s.max_questions)).transpose()?;
    measure(&original, compact, &source, &tokenizer, eval.as_deref(), tasks.as_deref(), s, stop, &mut on)
}

/// Measures `compact` against `original` (both already loaded on the same device and dtype).
#[allow(clippy::too_many_arguments)]
pub fn measure(
    original: &Model,
    compact: &CompactModel,
    source: &str,
    tokenizer: &Tokenizer,
    eval: Option<&[Vec<u32>]>,
    tasks: Option<&[metrics::Question]>,
    s: &Settings,
    stop: &AtomicBool,
    on: &mut dyn FnMut(Event),
) -> Result<Report> {
    let dev = &original.device;
    let dtype = original.unembedding().1.dtype();
    let none = Masks::none(original.cfg.num_hidden_layers);
    let vocab = original.cfg.vocab_size;
    let check = || if stop.load(Ordering::Relaxed) { bail!("stopped") } else { Ok(()) };
    let fwd0 = |ids: &Tensor| original.forward(ids, &none, None);
    let fwd1 = |ids: &Tensor| compact.forward(ids);

    let seq = s.seq_len.min(original.cfg.max_position_embeddings);
    let decode = s.decode.min(original.cfg.max_position_embeddings.saturating_sub(33));
    on(Event::Status(format!("Timing prefill ({} x {seq} tokens)", s.batch), 0.1));
    let pre0 = time_prefill(dev, vocab, s.batch, seq, fwd0)?;
    check()?;
    let pre1 = time_prefill(dev, vocab, s.batch, seq, fwd1)?;
    check()?;
    on(Event::Status(format!("Timing decode ({decode} tokens, KV cache)"), 0.3));
    let dec0 = time_decode(dev, vocab, decode, |ids, c| original.forward_cached(ids, &none, c))?;
    check()?;
    let dec1 = time_decode(dev, vocab, decode, |ids, c| compact.forward_cached(ids, c))?;
    check()?;

    let compare = match eval {
        Some(w) => {
            on(Event::Status(format!("Comparing predictions on {} windows", w.len()), 0.5));
            Some(metrics::compare(w, dev, fwd0, fwd1)?)
        }
        None => None,
    };
    check()?;
    let tasks = match tasks {
        Some(qs) => {
            on(Event::Status(format!("Answering {} questions", qs.len()), 0.75));
            let max = original.cfg.max_position_embeddings.min(compact.cfg.max_position_embeddings);
            let a = metrics::accuracy(qs, tokenizer, dev, max, fwd0)?;
            check()?;
            Some((qs.len(), a, metrics::accuracy(qs, tokenizer, dev, max, fwd1)?))
        }
        None => None,
    };
    on(Event::Status("Done".into(), 1.0));
    Ok(Report {
        source: source.to_string(),
        device: format!("{} on {}", if dtype == DType::BF16 { "bf16" } else { "f32" }, if dev.is_cuda() { "GPU" } else { "CPU" }),
        dtype_bytes: dtype.size_in_bytes(),
        layers: (original.cfg.num_hidden_layers, compact.cfg.num_hidden_layers),
        params: (original.cfg.total_params(), compact.params()),
        prefill: (pre0, pre1),
        decode: (dec0, dec1),
        compare,
        tasks,
        layer_lines: compact.describe_layers(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;

    fn settings() -> Settings {
        Settings { dir: PathBuf::new(), eval: None, tasks: None, max_questions: None, seq_len: 16, max_windows: None, batch: 1, decode: 4, gpu: false }
    }

    #[test]
    fn unchanged_model_measures_as_identical() {
        let model = tiny_model();
        let compact = CompactModel::from_masked(&model, &Masks::none(3), "tiny").unwrap();
        let eval = vec![(0..20u32).map(|i| i * 3 % 50).collect::<Vec<_>>()];
        let tok = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        let stop = AtomicBool::new(false);
        let r = measure(&model, &compact, "tiny", &tok, Some(&eval), None, &settings(), &stop, &mut |_| {}).unwrap();
        assert_eq!(r.params.0, r.params.1);
        assert_eq!(r.layers, (3, 3));
        let c = r.compare.unwrap();
        assert!(c.kl < 1e-5 && c.top1 == 1.0, "{c:?}");
        assert!(r.prefill.0 > 0.0 && r.decode.1 > 0.0);
        let rows = r.rows();
        assert!(rows.iter().any(|x| x.0 == "perplexity") && !rows.iter().any(|x| x.0 == "task accuracy"));
    }

    #[test]
    fn stop_ends_the_run() {
        let model = tiny_model();
        let compact = CompactModel::from_masked(&model, &Masks::none(3), "tiny").unwrap();
        let tok = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        let stop = AtomicBool::new(true);
        assert!(measure(&model, &compact, "tiny", &tok, None, None, &settings(), &stop, &mut |_| {}).is_err());
    }
}
