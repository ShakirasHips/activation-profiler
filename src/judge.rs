//! Does a base model (with or without packages) answer well? `answer` writes a candidate's replies to held-out
//! questions of each domain, and `judge` has a bigger chat model rate each reply from 1 to 10. The rating is the
//! expected value of the judge's next token over "1".."10" after the prompt, so it needs no sampling and isn't
//! rounded to whole points.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Tensor};
use serde::{Deserialize, Serialize};

use crate::model::{KvCache, Masks};
use crate::{Common, distill_chat, load_as, pack};

#[derive(Serialize, Deserialize)]
pub struct Answer {
    pub domain: String,
    pub question: String,
    pub answer: String,
    /// The package used, if any.
    pub package: Option<String>,
    /// The judge's rating, once judged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// The questions of the test half of `dir/eval.jsonl` (the second half, as `pack::train_base` and `pack::train`
/// split it), the first `n`.
fn test_questions(dir: &Path, held_out: usize, n: usize) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(dir.join("eval.jsonl")).with_context(|| format!("reading {}/eval.jsonl", dir.display()))?;
    let qs: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(held_out)
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["messages"][0]["content"].as_str().map(String::from))
        .collect();
    Ok(qs[qs.len() / 2..].iter().take(n).cloned().collect())
}

/// The package for `domain` in `packs`: its smallest rank.
fn package_for(packs: &Path, domain: &str) -> Option<PathBuf> {
    pack::list(packs).into_iter().filter(|(_, i)| i.domain == domain).min_by_key(|(_, i)| i.rank).map(|(p, _)| p)
}

pub struct AnswerSettings {
    pub common: Common,
    pub data: Vec<PathBuf>,
    /// Packages trained on this base, one used per domain (its smallest); none: the base alone.
    pub packs: Option<PathBuf>,
    pub per_domain: usize,
    pub held_out: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub out: PathBuf,
}

/// Writes the candidate's reply to `per_domain` test questions of each domain, a batch per domain, to `s.out`.
pub fn answer(s: &AnswerSettings) -> Result<()> {
    let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    let mut file = std::io::BufWriter::new(std::fs::File::create(&s.out)?);
    for d in &s.data {
        let domain = d.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let qs = test_questions(d, s.held_out, s.per_domain)?;
        let package = s.packs.as_deref().and_then(|p| package_for(p, &domain));
        let masks = match &package {
            Some(p) => pack::load_masks(&model, p)?,
            None => Masks::none(model.cfg.num_hidden_layers),
        };
        let ids: Vec<Vec<u32>> = qs
            .iter()
            .map(|q| Ok(tok.encode(pack::chat_prompt(std::slice::from_ref(q)).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
            .collect::<Result<_>>()?;
        let mut kept = 0;
        for (qs, ids) in qs.chunks(25).zip(ids.chunks(25)) {
            let replies = distill_chat::generate_with(&model, &masks, ids.iter().map(Vec::as_slice).collect(), &stop, s.max_tokens, s.temperature)?;
            for (q, r) in qs.iter().zip(replies) {
                // A reply that didn't end is kept as it is: running on is part of what's judged.
                let r = r.unwrap_or_default();
                let text = tok.decode(&r, true).map_err(anyhow::Error::msg)?.trim().to_string();
                let a = Answer { domain: domain.clone(), question: q.clone(), answer: text, package: package.as_ref().map(|p| p.display().to_string()), score: None };
                writeln!(file, "{}", serde_json::to_string(&a)?)?;
                kept += 1;
            }
        }
        eprintln!("{domain}: {kept} answers{}", package.as_ref().map_or(String::new(), |p| format!(" with {}", p.display())));
    }
    Ok(())
}

const JUDGE_SYSTEM: &str = "You are a strict, fair judge of answers written by AI assistants.";

fn judge_prompt(q: &str, a: &str) -> String {
    format!(
        "Question:\n{q}\n\nAnswer:\n{a}\n\nRate how good this answer is for the person who asked, from 1 to 10. Judge whether it is correct, \
         helpful and on topic, and penalise made-up facts, rambling, repetition and answers that stop mid-sentence. A short answer can \
         score well. Reply with the number only."
    )
}

/// Rates every answer in `files` with the judge model (`common.model`) and writes each file back with its scores,
/// printing the mean score per domain and file.
pub fn judge(common: &Common, files: &[PathBuf], batch: usize) -> Result<()> {
    // bf16 on the GPU; the CPU has no bf16 matrix products.
    let (model, tok) = load_as(common, Some(if common.gpu { DType::BF16 } else { DType::F32 }))?;
    let (prompt, _) = distill_chat::template(&tok, JUDGE_SYSTEM, &common.model)?;
    // Ratings whose number is one token: 1 to 10 for Llama 3; tokenizers that split "10" rate 1 to 9.
    let ratings: Vec<(u32, f32)> = (1..=10).filter_map(|k| tok.token_to_id(&k.to_string()).map(|t| (t, k as f32))).collect();
    if ratings.len() < 9 {
        bail!("the judge's tokenizer has no single-token numbers 1 to 9");
    }
    let digits: Vec<u32> = ratings.iter().map(|r| r.0).collect();
    let dev = &model.device;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let weights = Tensor::new(ratings.iter().map(|r| r.1).collect::<Vec<_>>(), dev)?;
    let digit_ids = Tensor::new(digits.as_slice(), dev)?;
    let mut table: BTreeMap<String, BTreeMap<String, (f64, usize)>> = BTreeMap::new();
    for f in files {
        let mut answers: Vec<Answer> = std::fs::read_to_string(f)?.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
        if answers.is_empty() {
            bail!("{} has no answers", f.display());
        }
        let ids: Vec<Vec<u32>> = answers
            .iter()
            .map(|a| Ok(tok.encode(prompt(&judge_prompt(&a.question, &a.answer)).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
            .collect::<Result<_>>()?;
        let mut order: Vec<usize> = (0..answers.len()).collect();
        order.sort_by_key(|&i| ids[i].len());
        for chunk in order.chunks(batch) {
            let len = chunk.iter().map(|&i| ids[i].len()).max().unwrap_or(0);
            let pads: Vec<usize> = chunk.iter().map(|&i| len - ids[i].len()).collect();
            let flat: Vec<u32> = chunk.iter().zip(&pads).flat_map(|(&i, &p)| std::iter::repeat_n(digits[0], p).chain(ids[i].iter().copied())).collect();
            let mut cache = KvCache::padded(&pads, len, model.dtype(), dev)?;
            cache.reserve(model.cfg.num_hidden_layers, chunk.len(), &model.cfg, len, model.dtype(), dev)?;
            let x = Tensor::from_vec(flat, (chunk.len(), len), dev)?;
            let mut last = None;
            for at in (0..len).step_by(128) {
                last = Some(model.forward_cached_last(&x.narrow(1, at, 128.min(len - at))?, &none, &mut cache)?);
            }
            // The expected rating over the digits' probabilities, renormalised among them.
            let p = candle_nn::ops::softmax_last_dim(&last.context("empty prompt")?.to_dtype(DType::F32)?)?.index_select(&digit_ids, 1)?;
            let score = (p.broadcast_mul(&weights)?.sum(D::Minus1)? / p.sum(D::Minus1)?)?.to_vec1::<f32>()?;
            for (&i, s) in chunk.iter().zip(score) {
                answers[i].score = Some(s as f64);
            }
            dev.synchronize()?;
        }
        let name = f.file_stem().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let mut out = String::new();
        for a in &answers {
            let e = table.entry(a.domain.clone()).or_default().entry(name.clone()).or_default();
            e.0 += a.score.unwrap_or(0.0);
            e.1 += 1;
            out += &serde_json::to_string(a)?;
            out.push('\n');
        }
        std::fs::write(f, out)?;
        eprintln!("judged {}", f.display());
    }
    let names: Vec<String> = files.iter().map(|f| f.file_stem().map_or(String::new(), |n| n.to_string_lossy().into_owned())).collect();
    print!("{:12}", "");
    for n in &names {
        print!("{n:>18}");
    }
    println!();
    let mut all: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for (domain, row) in &table {
        print!("{domain:12}");
        for n in &names {
            match row.get(n) {
                Some((sum, k)) => {
                    print!("{:>18.2}", sum / *k as f64);
                    let e = all.entry(n.as_str()).or_default();
                    e.0 += sum;
                    e.1 += k;
                }
                None => print!("{:>18}", "-"),
            }
        }
        println!();
    }
    print!("{:12}", "all");
    for n in &names {
        let (sum, k) = all.get(n.as_str()).copied().unwrap_or_default();
        print!("{:>18.2}", sum / k.max(1) as f64);
    }
    println!();
    Ok(())
}
