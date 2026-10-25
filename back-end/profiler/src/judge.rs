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
            .map(|q| Ok(tok.encode(pack::chat_prompt(&tok, std::slice::from_ref(q)).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec()))
            .collect::<Result<_>>()?;
        let mut kept = 0;
        for (qs, ids) in qs.chunks(25).zip(ids.chunks(25)) {
            let replies = distill_chat::generate_with(&model, &masks, ids.iter().map(Vec::as_slice).collect(), &stop, s.max_tokens, s.temperature)?;
            for (q, r) in qs.iter().zip(replies) {
                // A reply that didn't end is kept as it is: running on is part of what's judged. (Until 2026-10-26
                // these were written empty, which the judge rated about 6.6.)
                let r = r.0;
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

/// What `catalog` reads besides the packages: the judged answers of the base alone and with the packages
/// (`pack-answer` then `judge`), and `pack-mmlu`'s results. Any of them may be missing.
pub struct CatalogSources {
    pub answers_base: PathBuf,
    pub answers_packs: PathBuf,
    pub mmlu: PathBuf,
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
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let scored = |a: &[Answer], d: &str| a.iter().filter(|x| x.domain == d).filter_map(|x| x.score).collect::<Vec<_>>();
    let mut model = None;
    let mut rows = Vec::new();
    for (i, d) in router.domains.iter().enumerate() {
        let centroids = router.owner.iter().filter(|&&o| o == i).count();
        let dir = dirs.get(d);
        let info: Option<pack::PackInfo> = dir.and_then(|p| serde_json::from_slice(&std::fs::read(p.join("pack.json")).ok()?).ok());
        if let Some(i) = &info {
            model.get_or_insert(i.base.clone());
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
        }));
    }
    Ok(json!({
        "model": model,
        "threshold": router.settings.threshold,
        "margin": router.settings.margin,
        "decay": router.settings.decay,
        "mmlu_general": mmlu.get("general"),
        "domains": rows,
    }))
}

/// Why the package for `domain` (trained into `dir`) shouldn't be published, if it shouldn't: a package must make
/// the model better. The judge must rate its answers above the base's (on the same questions), its test perplexity
/// must be lower, and on MMLU (its subjects, and the general set) it must not be worse by more than two standard
/// errors (sampling noise: about 3 points on law's 1,763 questions, 8 on cooking's 306). Results older than the
/// package are ignored; with none, only perplexity is checked.
pub fn rejection(domain: &str, dir: &Path, src: &CatalogSources) -> Option<String> {
    let info: pack::PackInfo = serde_json::from_slice(&std::fs::read(dir.join("pack.json")).ok()?).ok()?;
    if info.ppl >= info.base_ppl {
        return Some(format!("test perplexity {:.3}, base {:.3}", info.ppl, info.base_ppl));
    }
    let trained = mtime(&dir.join("pack.json"));
    let fresh = |p: &Path| trained.is_none_or(|t| mtime(p).is_some_and(|m| m >= t));
    if fresh(&src.answers_packs) {
        let base: Vec<Answer> = read_jsonl(&src.answers_base);
        let with: Vec<Answer> = read_jsonl(&src.answers_packs);
        let diffs: Vec<f64> = with
            .iter()
            .filter(|w| w.domain == domain)
            .filter_map(|w| Some(w.score? - base.iter().find(|b| b.domain == domain && b.question == w.question)?.score?))
            .collect();
        if !diffs.is_empty() {
            let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
            if mean <= 0.0 {
                return Some(format!("the judge rates it {mean:+.2} against the base over {} questions", diffs.len()));
            }
        }
    }
    let mmlu: serde_json::Value = std::fs::read(&src.mmlu).ok().filter(|_| fresh(&src.mmlu)).and_then(|b| serde_json::from_slice(&b).ok())?;
    let worse = |name: &str, base: f64, with: f64, n: f64| {
        let se = (2.0 * base * (1.0 - base) / n).sqrt();
        (with < base - 2.0 * se).then(|| format!("MMLU {name} {:.1}% against the base's {:.1}% (more than 2 standard errors worse)", 100.0 * with, 100.0 * base))
    };
    let row = mmlu["domains"].as_array()?.iter().find(|r| r["domain"] == domain)?;
    let norm = |v: &serde_json::Value| v.get(1).and_then(|x| x.as_f64());
    let n = row["questions"].as_f64()?;
    if let (Some(b), Some(w)) = (norm(&row["base"]), norm(&row["with"])) {
        if let Some(r) = worse("on its subjects", b, w, n) {
            return Some(r);
        }
    }
    let general_n = mmlu["general_questions"].as_f64().unwrap_or(570.0);
    match (norm(&mmlu["general"]), norm(&row["general_with"])) {
        (Some(b), Some(w)) => worse("in general", b, w, general_n),
        _ => None,
    }
}
