//! Ways to measure a compressed model beyond perplexity.
//!
//! Perplexity can stay low while a model drifts from the original in ways that matter, so a compressed model
//! is also compared with the original token by token: the KL divergence from the original's next-token
//! distribution to the compressed one's (how much information is lost per token), and how often both pick the
//! same most likely token. Multiple-choice questions (HellaSwag-style) give a task score on top.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use serde::Deserialize;
use tokenizers::Tokenizer;

/// How a model compares with a reference model on the same text.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Comparison {
    /// Perplexity of the reference and of the compared model.
    pub base_ppl: f64,
    pub ppl: f64,
    /// Mean KL(reference ‖ compared) per token, in nats.
    pub kl: f64,
    /// Share of tokens where both models' most likely next token is the same (0 to 1).
    pub top1: f64,
}

/// Runs every window through both models (each a function from ids `[1, t]` to logits `[1, t, vocab]`) and
/// compares their next-token predictions.
pub fn compare(
    windows: &[Vec<u32>],
    device: &Device,
    base: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    other: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> Result<Comparison> {
    let (mut nll_base, mut nll, mut kl, mut agree, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    for w in windows {
        let ids = Tensor::new(w.as_slice(), device)?.unsqueeze(0)?;
        let targets = Tensor::new(&w[1..], device)?;
        let logp = |f: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>| -> Result<Tensor> {
            let logits = f(&ids)?.squeeze(0)?.narrow(0, 0, w.len() - 1)?.to_dtype(DType::F32)?;
            Ok(candle_nn::ops::log_softmax(&logits, D::Minus1)?)
        };
        let (a, b) = (logp(&base)?, logp(&other)?);
        let pick = |l: &Tensor| -> Result<f64> {
            Ok(-l.gather(&targets.unsqueeze(1)?, 1)?.sum_all()?.to_scalar::<f32>()? as f64)
        };
        nll_base += pick(&a)?;
        nll += pick(&b)?;
        kl += (a.exp()? * (&a - &b)?)?.sum_all()?.to_scalar::<f32>()? as f64;
        let (ta, tb) = (a.argmax(D::Minus1)?.to_vec1::<u32>()?, b.argmax(D::Minus1)?.to_vec1::<u32>()?);
        agree += ta.iter().zip(&tb).filter(|(x, y)| x == y).count();
        n += w.len() - 1;
    }
    if n == 0 {
        bail!("no tokens to compare on");
    }
    let n = n as f64;
    Ok(Comparison { base_ppl: (nll_base / n).exp(), ppl: (nll / n).exp(), kl: (kl / n).max(0.0), top1: agree as f64 / n })
}

/// A multiple-choice question. Also reads HellaSwag's own JSONL fields (`ctx`, `endings`, `label`).
#[derive(Deserialize, Clone, Debug)]
pub struct Question {
    #[serde(alias = "ctx")]
    pub context: String,
    #[serde(alias = "endings")]
    pub choices: Vec<String>,
    #[serde(alias = "label")]
    pub answer: usize,
}

/// Reads one question per line of a JSONL file, skipping blank lines.
pub fn load_questions(path: &Path, max: Option<usize>) -> Result<Vec<Question>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        if max.is_some_and(|m| out.len() >= m) {
            break;
        }
        let q: Question = serde_json::from_str(line).with_context(|| format!("{} line {}", path.display(), i + 1))?;
        if q.answer >= q.choices.len() {
            bail!("{} line {}: answer {} but only {} choices", path.display(), i + 1, q.answer, q.choices.len());
        }
        out.push(q);
    }
    if out.is_empty() {
        bail!("{} has no questions", path.display());
    }
    Ok(out)
}

/// Accuracy on multiple-choice questions: each choice is scored by the log-probability the model gives its
/// tokens after the context; the highest wins. Returns (accuracy, accuracy with scores divided by the
/// choice's length in bytes), the two numbers lm-evaluation-harness reports as acc and acc_norm.
pub fn accuracy(
    questions: &[Question],
    tokenizer: &Tokenizer,
    device: &Device,
    max_len: usize,
    forward: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> Result<(f64, f64)> {
    let (mut right, mut right_norm) = (0usize, 0usize);
    for q in questions {
        let scores: Vec<(f64, f64)> = choice_logprobs(&q.context, &q.choices, tokenizer, device, max_len, &forward)?.into_iter().map(|(s, n)| (s, s / n as f64)).collect();
        let best = |f: fn(&(f64, f64)) -> f64| (0..scores.len()).max_by(|&a, &b| f(&scores[a]).total_cmp(&f(&scores[b]))).unwrap();
        right += (best(|s| s.0) == q.answer) as usize;
        right_norm += (best(|s| s.1) == q.answer) as usize;
    }
    let n = questions.len() as f64;
    Ok((right as f64 / n, right_norm as f64 / n))
}

/// The log-probability the model gives each choice's tokens after `context` (with a space between them unless
/// either has one), and the choice's length in bytes as scored. Keeps the end when longer than `max_len`: the
/// choice and as much context as fits.
pub fn choice_logprobs(
    context: &str,
    choices: &[String],
    tokenizer: &Tokenizer,
    device: &Device,
    max_len: usize,
    forward: &impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> Result<Vec<(f64, usize)>> {
    let enc = |s: &str| -> Result<Vec<u32>> { Ok(tokenizer.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec()) };
    let ctx = enc(context)?;
    let mut scores = Vec::new();
    for c in choices {
        let sep = !context.ends_with(char::is_whitespace) && !c.starts_with(char::is_whitespace);
        let text = if sep { format!(" {c}") } else { c.clone() };
        let cont = enc(&text)?;
        if cont.is_empty() {
            bail!("empty choice in question {context:?}");
        }
        let mut ids: Vec<u32> = ctx.iter().chain(&cont).copied().collect();
        let cut = ids.len().saturating_sub(max_len);
        ids.drain(..cut);
        let n_cont = cont.len().min(ids.len() - 1);
        let logits = forward(&Tensor::new(ids.as_slice(), device)?.unsqueeze(0)?)?.squeeze(0)?.to_dtype(DType::F32)?;
        let logp = candle_nn::ops::log_softmax(&logits.narrow(0, ids.len() - 1 - n_cont, n_cont)?, D::Minus1)?;
        let targets = Tensor::new(&ids[ids.len() - n_cont..], device)?.unsqueeze(1)?;
        scores.push((logp.gather(&targets, 1)?.sum_all()?.to_scalar::<f32>()? as f64, text.len()));
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;
    use crate::model::Masks;

    fn windows() -> Vec<Vec<u32>> {
        vec![(0..20).map(|i| (i * 3 + 1) % 50).collect(), (0..17).map(|i| (i * 11 + 5) % 50).collect()]
    }

    #[test]
    fn identical_models_agree_completely() {
        let m = tiny_model();
        let none = Masks::none(3);
        let f = |ids: &Tensor| m.forward(ids, &none, None);
        let c = compare(&windows(), &Device::Cpu, f, f).unwrap();
        assert!((c.ppl - c.base_ppl).abs() < 1e-9);
        assert!(c.kl < 1e-6, "{}", c.kl);
        assert_eq!(c.top1, 1.0);
    }

    #[test]
    fn perplexity_matches_the_existing_measure() {
        let m = tiny_model();
        let none = Masks::none(3);
        let f = |ids: &Tensor| m.forward(ids, &none, None);
        let c = compare(&windows(), &Device::Cpu, f, f).unwrap();
        let want = crate::perplexity(&m, &windows(), &none, None, false).unwrap();
        assert!((c.ppl / want - 1.0).abs() < 1e-5, "{} vs {want}", c.ppl);
    }

    #[test]
    fn damaged_model_diverges() {
        let m = tiny_model();
        let none = Masks::none(3);
        let mut masks = Masks::none(3);
        masks.skip = vec![true, true, false];
        let c = compare(&windows(), &Device::Cpu, |ids| m.forward(ids, &none, None), |ids| m.forward(ids, &masks, None)).unwrap();
        assert!(c.kl > 0.01, "{}", c.kl);
        assert!(c.top1 < 1.0);
        assert!((0.0..=1.0).contains(&c.top1));
    }

    /// A whitespace word-level tokenizer over a few words, ids in order.
    fn word_tokenizer(words: &[&str]) -> Tokenizer {
        use tokenizers::models::wordlevel::WordLevel;
        let vocab = words.iter().enumerate().map(|(i, w)| (w.to_string(), i as u32)).collect();
        let model = WordLevel::builder().vocab(vocab).unk_token("[UNK]".into()).build().unwrap();
        let mut t = Tokenizer::new(model);
        t.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace {}));
        t
    }

    #[test]
    fn accuracy_picks_the_likeliest_choice() {
        let tok = word_tokenizer(&["[UNK]", "the", "cat", "sat", "flew", "away", "down"]);
        // A "model" that always puts most of its probability on token 3 ("sat") then 6 ("down").
        let forward = |ids: &Tensor| {
            let t = ids.dim(1)?;
            let row: Vec<f32> = vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 3.0];
            Tensor::new(row, &Device::Cpu)?.unsqueeze(0)?.broadcast_as((t, 7))?.unsqueeze(0)
        };
        let q = |answer| Question { context: "the cat".into(), choices: vec!["flew away".into(), "sat down".into()], answer };
        let (acc, acc_norm) = accuracy(&[q(1), q(1), q(0)], &tok, &Device::Cpu, 64, forward).unwrap();
        assert!((acc - 2.0 / 3.0).abs() < 1e-9);
        assert!((acc_norm - 2.0 / 3.0).abs() < 1e-9);
        // Context cut to fit: still scores the choice.
        let (acc, _) = accuracy(&[q(1)], &tok, &Device::Cpu, 3, forward).unwrap();
        assert_eq!(acc, 1.0);
    }

    #[test]
    fn reads_hellaswag_fields() {
        let dir = std::env::temp_dir().join(format!("ap-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("q.jsonl");
        std::fs::write(&p, "{\"ctx\": \"A man\", \"endings\": [\"runs\", \"sits\"], \"label\": 1, \"extra\": 3}\n\n{\"context\": \"x\", \"choices\": [\"a\"], \"answer\": 0}\n").unwrap();
        let q = load_questions(&p, None).unwrap();
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].choices, ["runs", "sits"]);
        assert_eq!(q[0].answer, 1);
        assert_eq!(load_questions(&p, Some(1)).unwrap().len(), 1);
        std::fs::write(&p, "{\"context\": \"x\", \"choices\": [\"a\"], \"answer\": 1}\n").unwrap();
        assert!(load_questions(&p, None).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
