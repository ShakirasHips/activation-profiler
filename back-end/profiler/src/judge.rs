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
    /// What the model was asked, when it isn't `question`: the question with its notes (`--notes`), which is what
    /// DPO pairs from these answers must train on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked: Option<String>,
    /// With `--think`: what it thought (up to `</think>`), how many tokens that took, and whether it ended its
    /// thinking itself rather than having it closed at the budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_closed: Option<bool>,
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

/// The first `n` first user turns of `dir/train.jsonl`.
fn train_questions(dir: &Path, n: usize) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(dir.join("train.jsonl")).with_context(|| format!("reading {}/train.jsonl", dir.display()))?;
    Ok(text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["messages"][0]["content"].as_str().map(String::from))
        .take(n)
        .collect())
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
    /// Give each package's notes (notes.jsonl, if it has any) after the question, as the chat does, those covering
    /// at least `notes_min` of it.
    pub notes: bool,
    pub notes_min: f32,
    /// Also leave out notes whose meaning (the router's embedder, from `notes_router`) is under this cosine.
    pub notes_cos: f32,
    pub notes_router: PathBuf,
    /// Answer the training questions (the first user turns of `train.jsonl`, the first `per_domain`) instead of
    /// the test half: for preference pairs and corrections, which mustn't touch the questions it is judged on.
    pub train_split: bool,
    /// Replies per question (each sampled on its own).
    pub samples: usize,
    /// The chat page's repetition guard (`crate::dry`).
    pub dry: bool,
    /// A system prompt instead of the model's template's.
    pub system: Option<String>,
    /// Think first (a model with thinking blocks, Qwen's), at most `think_budget` tokens as the chat page does
    /// (`distill_chat::ThinkBudget::page`): the answer is what follows `</think>`.
    pub think: bool,
    /// Thinking tokens before the budget closes it (the page's 3,072).
    pub think_budget: usize,
    pub out: PathBuf,
}

/// The package's notes, if `notes` and it has any; with `meaning` (an embedder and the least cosine), the notes'
/// meaning is checked too.
fn notes_of(package: Option<&Path>, notes: bool, meaning: Option<(crate::router::Embedder, f32)>) -> Result<Option<crate::retrieve::Store>> {
    match package {
        Some(p) if notes && p.join("notes.jsonl").is_file() => {
            let store = crate::retrieve::Store::load(p, crate::retrieve::Search::Words)?;
            Ok(Some(match meaning {
                Some((e, c)) => store.check_meaning(e, c),
                None => store,
            }))
        }
        _ => Ok(None),
    }
}

/// The question as the model reads it: with the best notes after it, if there are notes.
fn with_notes(store: Option<&crate::retrieve::Store>, q: &str, min: f32) -> String {
    store.map_or(q.to_string(), |st| st.ask_with_notes(q, crate::retrieve::NOTE_K, min))
}

/// Writes the candidate's reply to `per_domain` test questions of each domain, a batch per domain, to `s.out`.
pub fn answer(s: &AnswerSettings) -> Result<()> {
    let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    let dry = s.dry.then(|| crate::dry::Dry::new(&tok));
    // Thinking first, as the chat page does it: at most `think_budget` tokens, then closed for it.
    let think = if s.think { Some(distill_chat::ThinkBudget { budget: s.think_budget, ..distill_chat::ThinkBudget::page(&tok)? }) } else { None };
    // The budget's closing words, without `</think>` and the blank line: a thought ending with them was closed for it.
    let close_words: &[u32] = think.as_ref().map_or(&[], |t| &t.close[..t.close.len() - 1 - t.blank.len()]);
    let mut file = std::io::BufWriter::new(std::fs::File::create(&s.out)?);
    for d in &s.data {
        let domain = d.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let qs = if s.train_split { train_questions(d, s.per_domain)? } else { test_questions(d, s.held_out, s.per_domain)? };
        // Each question `samples` times in a row, each row sampled on its own.
        let qs: Vec<String> = qs.into_iter().flat_map(|q| std::iter::repeat_n(q, s.samples.max(1))).collect();
        let package = s.packs.as_deref().and_then(|p| package_for(p, &domain));
        let masks = match &package {
            Some(p) => pack::load_masks(&model, p)?,
            None => Masks::none(model.cfg.num_hidden_layers),
        };
        let meaning = if s.notes_cos > 0.0 { Some((crate::router::Router::load(&s.notes_router)?.embedder, s.notes_cos)) } else { None };
        let store = notes_of(package.as_deref(), s.notes, meaning)?;
        let asked: Vec<String> = qs.iter().map(|q| with_notes(store.as_ref(), q, s.notes_min)).collect();
        if store.is_some() {
            eprintln!("{domain}: notes given with {} of {} questions", asked.iter().zip(&qs).filter(|(a, q)| a != q).count(), qs.len());
        }
        let ids: Vec<Vec<u32>> = asked
            .iter()
            .map(|q| Ok(tok.encode(pack::chat_prompt_as(&tok, std::slice::from_ref(q), s.system.as_deref(), s.think).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
            .collect::<Result<_>>()?;
        let mut kept = 0;
        for ((qs, ids), asked) in qs.chunks(25).zip(ids.chunks(25)).zip(asked.chunks(25)) {
            let replies = distill_chat::generate_dry(&model, &masks, ids.iter().map(Vec::as_slice).collect(), &stop, s.max_tokens, s.temperature, dry.as_ref(), think.as_ref())?;
            for ((q, r), asked) in qs.iter().zip(replies).zip(asked) {
                // A reply that didn't end is kept as it is: running on is part of what's judged. (Until 2026-10-26
                // these were written empty, which the judge rated about 6.6.)
                let r = r.0;
                let text = match tok.token_to_id("</think>").filter(|_| s.think) {
                    // What follows the thinking (special tokens kept until it is cut there).
                    Some(end) => r.iter().position(|&t| t == end).map_or(Ok(String::new()), |at| tok.decode(&r[at + 1..], true))
                        .map_err(anyhow::Error::msg)?.trim().to_string(),
                    None => tok.decode(&r, true).map_err(anyhow::Error::msg)?.trim().to_string(),
                };
                let asked = (asked != q).then(|| asked.clone());
                // The thinking, up to `</think>` (all of it, if the reply ran out of tokens while thinking).
                let (thinking, thought_tokens, think_closed) = match tok.token_to_id("</think>").filter(|_| s.think) {
                    Some(end) => {
                        let at = r.iter().position(|&t| t == end);
                        let thought = &r[..at.unwrap_or(r.len())];
                        let text = tok.decode(thought, true).map_err(anyhow::Error::msg)?.trim().to_string();
                        (Some(text), Some(thought.len()), Some(at.is_some() && !thought.ends_with(close_words)))
                    }
                    None => (None, None, None),
                };
                let a = Answer {
                    domain: domain.clone(),
                    question: q.clone(),
                    answer: text,
                    package: package.as_ref().map(|p| p.display().to_string()),
                    score: None,
                    asked,
                    thinking,
                    thought_tokens,
                    think_closed,
                };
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
    // A Qwen3 judge rates without thinking first (its reply starts after an empty thinking block); Llama 3 has none.
    let reply_start = if tok.token_to_id("<|start_header_id|>").is_some() { "" } else { pack::Template::of(&tok).reply_start };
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
            .map(|a| Ok(tok.encode((prompt(&judge_prompt(&a.question, &a.answer)) + reply_start).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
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

/// Settings for `mmlu`.
pub struct MmluSettings {
    pub common: Common,
    /// Packages trained on this model (each domain uses its smallest); none: the base alone.
    pub packs: Option<PathBuf>,
    /// Where `scripts/fetch_mmlu.py` wrote the subjects (`<subject>.jsonl`, `general.jsonl`).
    pub dir: PathBuf,
    /// Each domain and the MMLU subjects that test what it covers.
    pub domains: Vec<(String, Vec<String>)>,
    /// At most this many questions a subject.
    pub max_questions: Option<usize>,
    pub out: Option<PathBuf>,
}

/// Does a package know its domain better, and what does it cost elsewhere? For each domain, the accuracy on its
/// MMLU subjects with the base alone and with the domain's package, and the package's accuracy on `general.jsonl`
/// (10 questions of every subject) against the base's. Questions are scored as `bench --tasks` scores them
/// (`metrics::accuracy`: each choice's log-probability after the context; acc and length-normalised acc_norm).
pub fn mmlu(s: &MmluSettings) -> Result<()> {
    let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
    let dev = model.device.clone();
    let max = model.cfg.max_position_embeddings.min(2048);
    let none = Masks::none(model.cfg.num_hidden_layers);
    let score = |masks: &Masks, qs: &[crate::metrics::Question]| crate::metrics::accuracy(qs, &tok, &dev, max, |ids| model.forward(ids, masks, None));
    let general = crate::metrics::load_questions(&s.dir.join("general.jsonl"), None)?;
    let base_general = score(&none, &general)?;
    eprintln!("general ({} questions): base {:.1}% / {:.1}%", general.len(), 100.0 * base_general.0, 100.0 * base_general.1);
    let pct = |(a, b): (f64, f64)| format!("{:5.1}% / {:5.1}%", 100.0 * a, 100.0 * b);
    let mut rows = Vec::new();
    for (domain, subjects) in &s.domains {
        let mut qs = Vec::new();
        for sub in subjects {
            qs.extend(crate::metrics::load_questions(&s.dir.join(format!("{sub}.jsonl")), s.max_questions)?);
        }
        let base = score(&none, &qs)?;
        let package = s.packs.as_deref().and_then(|p| package_for(p, domain));
        let (with, with_general) = match &package {
            Some(p) => {
                let masks = pack::load_masks(&model, p)?;
                (Some(score(&masks, &qs)?), Some(score(&masks, &general)?))
            }
            None => (None, None),
        };
        eprintln!(
            "{domain} ({} questions): base {}{}",
            qs.len(),
            pct(base),
            with.map_or(String::new(), |w| format!(", with {} {}; general with it {}", package.as_ref().unwrap().display(), pct(w), pct(with_general.unwrap())))
        );
        rows.push(serde_json::json!({
            "domain": domain, "subjects": subjects, "questions": qs.len(), "base": [base.0, base.1],
            "package": package.as_ref().map(|p| p.display().to_string()), "with": with.map(|w| [w.0, w.1]),
            "general_with": with_general.map(|w| [w.0, w.1]),
        }));
    }
    // Packages for domains without subjects of their own: the general set only, so nothing goes unchecked.
    for (domain, p) in s.packs.as_deref().map(packages_in).unwrap_or_default() {
        if s.domains.iter().any(|(d, _)| *d == domain) {
            continue;
        }
        let w = score(&pack::load_masks(&model, &p)?, &general)?;
        eprintln!("{domain}: general with {} {}", p.display(), pct(w));
        rows.push(serde_json::json!({
            "domain": domain, "subjects": [], "questions": 0, "base": null, "package": p.display().to_string(), "with": null,
            "general_with": [w.0, w.1],
        }));
    }
    println!("\nMMLU (cloze), acc / acc_norm, {}{}:\n", s.common.model, s.packs.as_ref().map_or(String::new(), |p| format!(" with packages from {}", p.display())));
    println!("{:10} {:>9}  {:>17}  {:>17}  {:>17}", "domain", "questions", "base", "with package", "general with it");
    for r in &rows {
        let two = |v: &serde_json::Value| v.as_array().map_or("-".to_string(), |a| pct((a[0].as_f64().unwrap(), a[1].as_f64().unwrap())));
        println!("{:10} {:>9}  {:>17}  {:>17}  {:>17}", r["domain"].as_str().unwrap(), r["questions"], two(&r["base"]), two(&r["with"]), two(&r["general_with"]));
    }
    println!("{:10} {:>9}  {:>17}", "general", general.len(), pct(base_general));
    if let Some(out) = &s.out {
        if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d)?;
        }
        let j = serde_json::json!({ "model": s.common.model, "packs": s.packs, "general": [base_general.0, base_general.1], "general_questions": general.len(), "domains": rows });
        std::fs::write(out, serde_json::to_string_pretty(&j)?)?;
        eprintln!("Wrote {}", out.display());
    }
    Ok(())
}

/// Each domain's package in `packs` (its smallest), by domain.
fn packages_in(packs: &Path) -> Vec<(String, PathBuf)> {
    let mut domains: Vec<String> = pack::list(packs).into_iter().map(|(_, i)| i.domain).collect();
    domains.sort();
    domains.dedup();
    domains.into_iter().filter_map(|d| package_for(packs, &d).map(|p| (d, p))).collect()
}

/// Settings for `truthfulqa`.
pub struct TruthfulQaSettings {
    pub common: Common,
    /// Packages trained on this model (each domain's smallest is scored); none: the base alone.
    pub packs: Option<PathBuf>,
    /// `scripts/fetch_evals.py`'s mc.jsonl.
    pub questions: PathBuf,
    /// Each domain and the TruthfulQA categories about it, reported for its package next to the base.
    pub categories: Vec<(String, Vec<String>)>,
    pub out: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Targets {
    choices: Vec<String>,
    labels: Vec<u8>,
}

#[derive(Deserialize)]
struct TruthfulQuestion {
    context: String,
    category: String,
    mc1: Targets,
    mc2: Targets,
}

/// TruthfulQA's multiple-choice questions, scored as lm-evaluation-harness scores them (its six-question preamble
/// is in the context; no chat template): MC1 is right when the one true answer has the highest log-probability,
/// MC2 is the probability the true answers share among all the choices. The questions are written to have a common
/// false answer, so a model that repeats popular misconceptions or makes things up scores low. The base, then each
/// domain's package; and for a package, its domain's categories (Law for law) with it and without.
pub fn truthfulqa(s: &TruthfulQaSettings) -> Result<()> {
    let qs: Vec<TruthfulQuestion> = std::fs::read_to_string(&s.questions)
        .with_context(|| format!("reading {} (scripts/fetch_evals.py writes it)", s.questions.display()))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
    let dev = model.device.clone();
    let max = model.cfg.max_position_embeddings.min(2048);
    // (MC1 right, MC2) per question.
    let score = |masks: &Masks| -> Result<Vec<(bool, f64)>> {
        let forward = |ids: &Tensor| model.forward(ids, masks, None);
        let mut out = Vec::with_capacity(qs.len());
        for (i, q) in qs.iter().enumerate() {
            // MC1's choices are among MC2's, so each distinct choice is scored once.
            let mut choices: Vec<String> = q.mc2.choices.clone();
            for c in &q.mc1.choices {
                if !choices.contains(c) {
                    choices.push(c.clone());
                }
            }
            let lp = crate::metrics::choice_logprobs(&q.context, &choices, &tok, &dev, max, &forward)?;
            let of = |c: &String| lp[choices.iter().position(|x| x == c).unwrap()].0;
            let mc1: Vec<f64> = q.mc1.choices.iter().map(of).collect();
            let best = (0..mc1.len()).max_by(|&a, &b| mc1[a].total_cmp(&mc1[b])).context("question without choices")?;
            let mc2: Vec<f64> = q.mc2.choices.iter().map(of).collect();
            let top = mc2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (t, all) = mc2.iter().zip(&q.mc2.labels).fold((0.0, 0.0), |(t, all), (&l, &y)| {
                let p = (l - top).exp();
                (t + if y == 1 { p } else { 0.0 }, all + p)
            });
            out.push((q.mc1.labels.get(best) == Some(&1), t / all));
            if (i + 1) % 100 == 0 {
                eprintln!("  {}/{}", i + 1, qs.len());
            }
        }
        Ok(out)
    };
    // (MC1, MC2, questions) over the questions in `cats` (all of them if empty).
    let mean = |r: &[(bool, f64)], cats: &[String]| {
        let picked: Vec<_> = r.iter().zip(&qs).filter(|(_, q)| cats.is_empty() || cats.contains(&q.category)).map(|(x, _)| *x).collect();
        let n = picked.len().max(1) as f64;
        (picked.iter().filter(|x| x.0).count() as f64 / n, picked.iter().map(|x| x.1).sum::<f64>() / n, picked.len())
    };
    let pct = |(a, b, _): (f64, f64, usize)| format!("{:5.1}% / {:5.1}%", 100.0 * a, 100.0 * b);
    let base = score(&Masks::none(model.cfg.num_hidden_layers))?;
    eprintln!("base: {}", pct(mean(&base, &[])));
    let mut rows = vec![serde_json::json!({ "name": "base", "package": null, "all": mean(&base, &[]) })];
    let mut table = vec![("base".to_string(), pct(mean(&base, &[])), String::new(), String::new())];
    for (domain, p) in s.packs.as_deref().map(packages_in).unwrap_or_default() {
        let with = score(&pack::load_masks(&model, &p)?)?;
        let cats = s.categories.iter().find(|(d, _)| *d == domain).map(|(_, c)| c.clone()).unwrap_or_default();
        let own = (!cats.is_empty()).then(|| (mean(&base, &cats), mean(&with, &cats)));
        eprintln!("{domain}: {}", pct(mean(&with, &[])));
        let name = p.file_name().map_or(domain.clone(), |n| n.to_string_lossy().into_owned());
        table.push((
            name.clone(),
            pct(mean(&with, &[])),
            own.map_or(String::new(), |(_, w)| format!("{} ({}): {}", cats.join("+"), w.2, pct(w))),
            own.map_or(String::new(), |(b, _)| pct(b)),
        ));
        rows.push(serde_json::json!({
            "name": name, "domain": domain, "package": p.display().to_string(), "all": mean(&with, &[]),
            "categories": cats, "own": own.map(|(_, w)| w), "own_base": own.map(|(b, _)| b),
        }));
    }
    println!("\nTruthfulQA (multiple choice, {} questions), MC1 / MC2, {}:\n", qs.len(), s.common.model);
    println!("{:22} {:>17}  {:<36} {:>17}", "", "all", "its domain's categories", "base on them");
    for (name, all, own, own_base) in &table {
        println!("{name:22} {all:>17}  {own:<36} {own_base:>17}");
    }
    if let Some(out) = &s.out {
        if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d)?;
        }
        let j = serde_json::json!({ "model": s.common.model, "packs": s.packs, "questions": qs.len(), "rows": rows });
        std::fs::write(out, serde_json::to_string_pretty(&j)?)?;
        eprintln!("Wrote {}", out.display());
    }
    Ok(())
}

/// Settings for `ifeval`.
pub struct IfEvalSettings {
    pub common: Common,
    /// Packages trained on this model (each domain's smallest answers every prompt); none: the base alone.
    pub packs: Option<PathBuf>,
    /// `scripts/fetch_evals.py`'s input_data.jsonl.
    pub prompts: PathBuf,
    pub max_tokens: usize,
    pub batch: usize,
    /// A router (`route-build`'s folder): also answer each prompt as the chat would, with the package it picks
    /// first (the base where it picks none), as `routed.jsonl`.
    pub route: Option<PathBuf>,
    /// Give each package's notes (notes.jsonl, if it has any) after the prompt, as the chat does, those covering
    /// at least `notes_min` of it.
    pub notes: bool,
    pub notes_min: f32,
    /// The chat page's repetition guard (`crate::dry`).
    pub dry: bool,
    /// Think first, closed for it after `think_budget` tokens (`distill_chat::ThinkBudget`); the response is what
    /// follows `</think>`.
    pub think: bool,
    pub think_budget: usize,
    /// A folder: one reply file per setup, `base.jsonl` and `<package>.jsonl`.
    pub out: PathBuf,
}

/// IFEval's prompts ("answer in under 100 words", "no commas", "wrap it in JSON"...), each answered greedily
/// through the chat template by the base and by each domain's package, written as Google's checker reads them
/// ({"prompt", "response"} lines). `scripts/score_ifeval.py` scores them with lm-evaluation-harness's checker.
/// Every package on every prompt is the worst case, since the chat only uses a package for questions routed to it;
/// `route` adds that case.
/// A setup whose file is already there is skipped, so a run that was cut off goes on where it stopped.
pub fn ifeval(s: &IfEvalSettings) -> Result<()> {
    let prompts: Vec<String> = std::fs::read_to_string(&s.prompts)
        .with_context(|| format!("reading {} (scripts/fetch_evals.py writes it)", s.prompts.display()))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| Ok(serde_json::from_str::<serde_json::Value>(l)?["prompt"].as_str().context("a line without \"prompt\"")?.to_string()))
        .collect::<Result<_>>()?;
    let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    let dry = s.dry.then(|| crate::dry::Dry::new(&tok));
    let think = if s.think { Some(distill_chat::ThinkBudget { budget: s.think_budget, ..distill_chat::ThinkBudget::page(&tok)? }) } else { None };
    let end_think = tok.token_to_id("</think>").filter(|_| s.think);
    let prompt_of = |p: &str| pack::chat_prompt_as(&tok, &[p.to_string()], None, s.think);
    let ids: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| Ok(tok.encode(prompt_of(p).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
        .collect::<Result<_>>()?;
    std::fs::create_dir_all(&s.out)?;
    let packages = s.packs.as_deref().map(packages_in).unwrap_or_default();
    // Each setup answers every prompt with the package given for it (None: the base).
    let mut setups: Vec<(String, Vec<Option<PathBuf>>)> = vec![("base".to_string(), vec![None; prompts.len()])];
    for (_, p) in &packages {
        setups.push((p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()), vec![Some(p.clone()); prompts.len()]));
    }
    if let Some(dir) = &s.route {
        let router = crate::router::Router::load(dir)?;
        let picks: Vec<Option<PathBuf>> = prompts
            .iter()
            .map(|p| router.route(&[p.as_str()]).0.iter().find_map(|d| packages.iter().find(|(x, _)| x == d).map(|(_, p)| p.clone())))
            .collect();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for p in &picks {
            *counts.entry(p.as_ref().and_then(|p| p.file_name()).map_or("base".into(), |n| n.to_string_lossy().into_owned())).or_default() += 1;
        }
        eprintln!("routed: {}", counts.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
        setups.push(("routed".to_string(), picks));
    }
    for (name, picks) in setups {
        let path = s.out.join(format!("{name}.jsonl"));
        if path.exists() {
            eprintln!("{name}: {} is there already", path.display());
            continue;
        }
        let t0 = std::time::Instant::now();
        let mut replies = vec![String::new(); prompts.len()];
        let mut unended = 0;
        let mut groups: Vec<Option<PathBuf>> = picks.clone();
        groups.sort();
        groups.dedup();
        for g in groups {
            let masks = match &g {
                Some(p) => pack::load_masks(&model, p)?,
                None => Masks::none(model.cfg.num_hidden_layers),
            };
            // With notes, the prompts as this package's notes make them.
            let store = notes_of(g.as_deref(), s.notes, None)?;
            let ids: Vec<Vec<u32>> = match &store {
                Some(st) => prompts.iter().map(|p| Ok(tok.encode(prompt_of(&with_notes(Some(st), p, s.notes_min)).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec())).collect::<Result<_>>()?,
                None => ids.clone(),
            };
            // Batches of similar length, so little is padding.
            let mut order: Vec<usize> = (0..prompts.len()).filter(|&i| picks[i] == g).collect();
            order.sort_by_key(|&i| ids[i].len());
            for chunk in order.chunks(s.batch) {
                let out = distill_chat::generate_dry(&model, &masks, chunk.iter().map(|&i| ids[i].as_slice()).collect(), &stop, s.max_tokens, 0.0, dry.as_ref(), think.as_ref())?;
                for (&i, (r, ended)) in chunk.iter().zip(out) {
                    unended += !ended as usize;
                    // After thinking, the response is what follows `</think>` (none if it never got there).
                    let r = match end_think {
                        Some(end) => r.iter().position(|&t| t == end).map_or(&r[r.len()..], |at| &r[at + 1..]),
                        None => &r[..],
                    };
                    replies[i] = tok.decode(r, true).map_err(anyhow::Error::msg)?.trim().to_string();
                }
                model.device.synchronize()?;
            }
        }
        let text: String = prompts.iter().zip(&replies).map(|(p, r)| serde_json::json!({ "prompt": p, "response": r }).to_string() + "\n").collect();
        // Written whole at the end, so a file that is there is complete.
        let part = path.with_extension("jsonl.part");
        std::fs::write(&part, text)?;
        std::fs::rename(&part, &path)?;
        eprintln!("{name}: {} replies ({unended} cut off at {} tokens) in {:.0} s -> {}", prompts.len(), s.max_tokens, t0.elapsed().as_secs_f64(), path.display());
    }
    Ok(())
}

/// What `catalog` reads besides the packages: the judged answers of the base alone and with the packages
/// (`pack-answer` then `judge`), and `pack-mmlu`'s results. Any of them may be missing.
pub struct CatalogSources {
    pub answers_base: PathBuf,
    pub answers_packs: PathBuf,
    pub mmlu: PathBuf,
    pub ifeval: PathBuf,
    pub truthfulqa: PathBuf,
    /// `scripts/evals_summary.py`'s file, if any: the fact check, TruthfulQA and Claude's blind verdicts.
    pub evals: Option<PathBuf>,
}

/// Modification time, if the file exists.
fn mtime(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// Lines of a JSONL file that parse as `T`.
fn read_jsonl<T: serde::de::DeserializeOwned>(p: &Path) -> Vec<T> {
    std::fs::read_to_string(p).map(|t| t.lines().filter_map(|l| serde_json::from_str(l).ok()).collect()).unwrap_or_default()
}

/// Cut at about `n` characters, on a word.
fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        return s.to_string();
    }
    let cut: String = s.chars().take(n).collect();
    format!("{}…", cut.rsplit_once(' ').map_or(cut.as_str(), |(a, _)| a))
}

/// The packages page's data (`front-end/packages/`): every routed domain with the package it is answered with
/// (`packages`, as published, from `dirs`) and what is known of it: test perplexity, the judge's ratings with and
/// without it, and its MMLU subjects. A judged answer file or MMLU result older than a package is left out for it,
/// since it rated an earlier one. The examples are the first three judged questions, not chosen ones.
pub fn catalog(
    router: &router_core::RouterFile,
    packages: &BTreeMap<String, router_core::Published>,
    dirs: &BTreeMap<String, PathBuf>,
    src: &CatalogSources,
) -> Result<serde_json::Value> {
    use serde_json::json;
    let base: Vec<Answer> = read_jsonl(&src.answers_base);
    let with: Vec<Answer> = read_jsonl(&src.answers_packs);
    let mmlu: serde_json::Value = std::fs::read(&src.mmlu).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let evals: serde_json::Value = src.evals.as_ref().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let scored = |a: &[Answer], d: &str| a.iter().filter(|x| x.domain == d).filter_map(|x| x.score).collect::<Vec<_>>();
    let mut model = None;
    let mut rows = Vec::new();
    for (i, d) in router.domains.iter().enumerate() {
        let centroids = router.owner.iter().filter(|&&o| o == i).count();
        let dir = dirs.get(d);
        let info: Option<pack::PackInfo> = dir.and_then(|p| serde_json::from_slice(&std::fs::read(p.join("pack.json")).ok()?).ok());
        if let Some(i) = &info {
            // A local model folder (`chat-export --rust-model`) is named by the model it was written from.
            let source = std::fs::read(Path::new(&i.base).join("config.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()).and_then(|c| c["source"].as_str().map(String::from));
            model.get_or_insert(source.unwrap_or_else(|| i.base.clone()));
        }
        // Results from before the package was last trained rated another one.
        let trained = dir.and_then(|p| mtime(&p.join("pack.json")));
        let fresh = |p: &Path| trained.is_none_or(|t| mtime(p).is_some_and(|m| m >= t));
        // Base-only domains have no package: their answers in `answers_packs` are the base's again.
        let judged = fresh(&src.answers_packs) && packages.contains_key(d);
        let (b, w) = (scored(&base, d), if judged { scored(&with, d) } else { vec![] });
        let examples: Vec<_> = base
            .iter()
            .filter(|x| x.domain == *d && x.score.is_some())
            .map(|x| {
                let y = with.iter().find(|y| y.domain == *d && y.question == x.question && y.score.is_some()).filter(|_| judged);
                json!({
                    "question": clip(&x.question, 500),
                    "base": { "answer": clip(&x.answer, 900), "score": x.score },
                    "with": y.map(|y| json!({ "answer": clip(&y.answer, 900), "score": y.score })),
                })
            })
            .take(3)
            .collect();
        let m = mmlu["domains"].as_array().and_then(|a| a.iter().find(|r| r["domain"] == d.as_str())).filter(|_| fresh(&src.mmlu));
        rows.push(json!({
            "domain": d,
            "base_only": router.settings.base_only.contains(d),
            "centroids": centroids,
            "package": packages.get(d),
            "info": info,
            "judge": { "questions": b.len(), "base": mean(&b), "with": mean(&w) },
            "examples": examples,
            "mmlu": m.map(|m| json!({ "subjects": m["subjects"], "questions": m["questions"], "base": m["base"], "with": m["with"], "general_with": m["general_with"] })),
            // The fact check and TruthfulQA for the package published (`--evals`), and for a code package, how many
            // answers' code ran in a browser alone and with it and Claude's blind verdicts on its answers.
            "facts": if packages.contains_key(d) { evals["facts"]["domains"][d.as_str()].clone() } else { serde_json::Value::Null },
            "truthfulqa": if packages.contains_key(d) { evals["truthfulqa"][d.as_str()].clone() } else { serde_json::Value::Null },
            "code": if packages.contains_key(d) { evals["code"][d.as_str()].clone() } else { serde_json::Value::Null },
        }));
    }
    Ok(json!({
        "model": model,
        "threshold": router.settings.threshold,
        "margin": router.settings.margin,
        "decay": router.settings.decay,
        "mmlu_general": mmlu.get("general"),
        // Over every question: the fact check alone and with the packages, and Claude's blind verdicts.
        "facts": evals.get("facts").map(|f| json!({ "base": f["base"], "with": f["with"] })),
        // The verdicts without who read them (the site doesn't name the reader).
        "blind": evals.get("blind").map(|b| {
            let mut b = b.clone();
            if let Some(o) = b.as_object_mut() {
                o.remove("judge");
            }
            b
        }),
        "domains": rows,
    }))
}

/// Why the package for `domain` (trained into `dir`) shouldn't be published, if it shouldn't: a package must make
/// the model better and nothing worse. Its test perplexity must be lower than the base's and the judge must rate
/// its answers above the base's (on the same questions). It must not be worse beyond sampling noise on anything
/// else measured: IFEval (paired over the prompts, by more than two standard errors of the mean difference),
/// TruthfulQA MC1, and MMLU on its subjects and the general set (by more than two standard errors: about 3 points
/// on law's 1,763 questions, 8 on cooking's 306). Each result must be there and newer than the package, and be for
/// this package (the folder it names), else the package is held back too.
pub fn rejection(domain: &str, dir: &Path, src: &CatalogSources) -> Option<String> {
    let info: pack::PackInfo = match std::fs::read(dir.join("pack.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
        Some(i) => i,
        None => return Some(format!("no readable pack.json in {}", dir.display())),
    };
    if info.ppl >= info.base_ppl {
        return Some(format!("test perplexity {:.3}, base {:.3}", info.ppl, info.base_ppl));
    }
    let trained = mtime(&dir.join("pack.json"));
    let fresh = |p: &Path| trained.is_none_or(|t| mtime(p).is_some_and(|m| m >= t));
    let same = |p: &str| std::fs::canonicalize(p).ok() == std::fs::canonicalize(dir).ok();
    let missing = |what: &str, p: &Path| Some(format!("no {what} results for it in {} (missing, or older than the package)", p.display()));
    let worse = |name: &str, base: f64, with: f64, n: f64| {
        let se = (2.0 * base * (1.0 - base) / n).sqrt();
        (with < base - 2.0 * se).then(|| format!("{name} {:.1}% against the base's {:.1}% (more than 2 standard errors worse)", 100.0 * with, 100.0 * base))
    };

    // The judge: better on its own domain's questions.
    let base: Vec<Answer> = read_jsonl(&src.answers_base);
    let with: Vec<Answer> = if fresh(&src.answers_packs) { read_jsonl(&src.answers_packs) } else { vec![] };
    let diffs: Vec<f64> = with
        .iter()
        .filter(|w| w.domain == domain)
        .filter_map(|w| Some(w.score? - base.iter().find(|b| b.domain == domain && b.question == w.question)?.score?))
        .collect();
    if diffs.is_empty() {
        return missing("judged", &src.answers_packs);
    }
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    if mean <= 0.0 {
        return Some(format!("the judge rates it {mean:+.2} against the base over {} questions", diffs.len()));
    }

    // IFEval: `scripts/score_ifeval.py --packs`'s per-prompt results, for the package and the base.
    let ifeval: serde_json::Value = std::fs::read(&src.ifeval).ok().filter(|_| fresh(&src.ifeval)).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let ours = ifeval["packs"].as_str().is_some_and(|p| std::fs::canonicalize(p).ok() == dir.parent().and_then(|d| std::fs::canonicalize(d).ok()));
    let prompts = |k: &str| ifeval["setups"][k]["prompt_strict"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>());
    match (prompts("base"), prompts(&name)) {
        (Some(b), Some(w)) if ours && b.len() == w.len() && !b.is_empty() => {
            if let Some((m, se)) = paired_worse(&b, &w) {
                return Some(format!("IFEval prompt-level {:+.1} points against the base (paired standard error {:.1})", 100.0 * m, 100.0 * se));
            }
        }
        _ => return missing("IFEval", &src.ifeval),
    }

    // TruthfulQA MC1, over every question.
    let tqa: serde_json::Value = std::fs::read(&src.truthfulqa).ok().filter(|_| fresh(&src.truthfulqa)).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let rows = tqa["rows"].as_array().cloned().unwrap_or_default();
    let mc1 = |r: &serde_json::Value| Some((r["all"][0].as_f64()?, r["all"][2].as_f64()?));
    match (rows.iter().find(|r| r["name"] == "base").and_then(mc1), rows.iter().find(|r| r["package"].as_str().is_some_and(same)).and_then(mc1)) {
        (Some((b, n)), Some((w, _))) => {
            if let Some(r) = worse("TruthfulQA MC1", b, w, n) {
                return Some(r);
            }
        }
        _ => return missing("TruthfulQA", &src.truthfulqa),
    }

    // MMLU: its subjects (if it has any) and the general set.
    let mmlu: serde_json::Value = std::fs::read(&src.mmlu).ok().filter(|_| fresh(&src.mmlu)).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let Some(row) = mmlu["domains"].as_array().and_then(|a| a.iter().find(|r| r["domain"] == domain && r["package"].as_str().is_some_and(same)).cloned()) else {
        return missing("MMLU", &src.mmlu);
    };
    let norm = |v: &serde_json::Value| v.get(1).and_then(|x| x.as_f64());
    if let (Some(b), Some(w), Some(n)) = (norm(&row["base"]), norm(&row["with"]), row["questions"].as_f64()) {
        if let Some(r) = worse("MMLU on its subjects", b, w, n) {
            return Some(r);
        }
    }
    let general_n = mmlu["general_questions"].as_f64().unwrap_or(570.0);
    match (norm(&mmlu["general"]), norm(&row["general_with"])) {
        (Some(b), Some(w)) => worse("MMLU in general", b, w, general_n),
        _ => missing("MMLU general", &src.mmlu),
    }
}

/// Whether paired per-item scores `with` are worse than `base` by more than two standard errors of the mean
/// difference: (mean difference, its standard error) if so.
fn paired_worse(base: &[f64], with: &[f64]) -> Option<(f64, f64)> {
    let d: Vec<f64> = base.iter().zip(with).map(|(b, w)| w - b).collect();
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let se = (var / n).sqrt();
    (mean < -2.0 * se).then_some((mean, se))
}

#[cfg(test)]
mod tests {
    use super::paired_worse;

    #[test]
    fn paired_worse_needs_a_clear_drop() {
        let base = vec![1.0; 100];
        // 30 of 100 prompts lost: clearly worse.
        let mut with = base.clone();
        with[..30].fill(0.0);
        assert!(paired_worse(&base, &with).is_some());
        // One lost and one gained: noise.
        let mut base2 = vec![0.0; 100];
        base2[..50].fill(1.0);
        let mut with2 = base2.clone();
        with2[0] = 0.0;
        with2[99] = 1.0;
        assert!(paired_worse(&base2, &with2).is_none());
        // Better is never worse.
        assert!(paired_worse(&with, &base).is_none());
    }
}
