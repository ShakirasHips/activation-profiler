//! Does a package make the model better at its domain? One test for any domain, from a test file of three kinds
//! of item, each scored the most reliable way it can be:
//!
//! - `choice` (multiple choice): each choice's log-probability after the question, as `bench --tasks` scores, so
//!   nothing is generated and no judge is needed;
//! - `answer` (a short answer a program can check): the reply's last number against a numeric `answer`, or the
//!   reply containing one of the accepted spellings as whole words;
//! - `open` (writing: emails, essays, advice): `checks` a program runs on every reply (facts it must contain, word
//!   limits, no numbers the request didn't give...), then `pack-judge` asks a judge model the item's yes/no
//!   `rubric` questions and which of two setups' replies is better, in both orders.
//!
//! `pack-test` answers every item under each setup (the base, the base with a system prompt, a package, ...), on
//! the 4-bit base the browser chat runs by default, and compares each setup with the first item by item: the
//! mean difference with a 95% bootstrap interval over items, and a verdict only where the interval leaves out 0.
//! Items are split in halves by a hash of their prompt: tune on `dev`, report `test` once.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::model::{KvCache, Masks, Model};
use crate::{Common, distill_chat, load_as, pack};

/// One test item, a line of the test file.
#[derive(Deserialize, Clone)]
pub struct Item {
    /// Defaults to the item's line number.
    #[serde(default)]
    pub id: Option<String>,
    pub prompt: String,
    /// "choice", "answer" or "open"; worked out from the fields when left out.
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub choices: Vec<String>,
    /// The right choice's index (`choice`), or the answer: a number, a string, or a list of accepted strings.
    #[serde(default)]
    pub answer: Option<serde_json::Value>,
    /// More accepted spellings of a text answer.
    #[serde(default)]
    pub accept: Vec<String>,
    #[serde(default)]
    pub checks: Vec<Check>,
    /// Yes/no questions about a reply, where yes is good ("Does it make one clear request?").
    #[serde(default)]
    pub rubric: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Choice,
    Answer,
    Open,
}

impl Item {
    pub fn kind(&self) -> Result<Kind> {
        Ok(match self.kind.as_deref() {
            Some("choice") => Kind::Choice,
            Some("answer") => Kind::Answer,
            Some("open") => Kind::Open,
            Some(k) => bail!("unknown kind {k:?} (choice, answer or open)"),
            None if !self.choices.is_empty() => Kind::Choice,
            None if self.answer.is_some() || !self.accept.is_empty() => Kind::Answer,
            None => Kind::Open,
        })
    }

    /// Whether the item is in the `test` half (else `dev`): by a hash of its prompt, so editing other items or
    /// their order never moves it.
    pub fn in_test_half(&self) -> bool {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in self.prompt.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        h % 2 == 1
    }
}

/// A check a program runs on a reply. Text matches ignore case.
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Check {
    Contains(String),
    ContainsAny(Vec<String>),
    NotContains(String),
    MaxWords(usize),
    MinWords(usize),
    /// Some line starts with this ("Subject:").
    LineStartsWith(String),
    /// Every number in the reply appears in the prompt (list markers like "1." aside): nothing made up.
    NoInventedNumbers(bool),
    /// It doesn't open with "Sure", "Here's an email", "Certainly"...
    NoPreamble(bool),
}

impl Check {
    pub fn name(&self) -> &'static str {
        match self {
            Check::Contains(_) => "contains",
            Check::ContainsAny(_) => "contains_any",
            Check::NotContains(_) => "not_contains",
            Check::MaxWords(_) => "max_words",
            Check::MinWords(_) => "min_words",
            Check::LineStartsWith(_) => "line_starts_with",
            Check::NoInventedNumbers(_) => "no_invented_numbers",
            Check::NoPreamble(_) => "no_preamble",
        }
    }

    pub fn passes(&self, prompt: &str, reply: &str) -> bool {
        let low = reply.to_lowercase();
        match self {
            Check::Contains(s) => low.contains(&s.to_lowercase()),
            Check::ContainsAny(v) => v.iter().any(|s| low.contains(&s.to_lowercase())),
            Check::NotContains(s) => !low.contains(&s.to_lowercase()),
            Check::MaxWords(n) => words(reply) <= *n,
            Check::MinWords(n) => words(reply) >= *n,
            Check::LineStartsWith(s) => reply.lines().any(|l| l.trim_start().to_lowercase().starts_with(&s.to_lowercase())),
            Check::NoInventedNumbers(on) => !on || {
                let given: Vec<String> = numbers(prompt);
                numbers(&strip_list_markers(reply)).iter().all(|n| given.contains(n))
            },
            Check::NoPreamble(on) => !on || {
                let start = low.trim_start();
                !PREAMBLES.iter().any(|p| start.starts_with(p))
            },
        }
    }
}

const PREAMBLES: [&str; 10] = ["sure", "certainly", "of course", "absolutely", "here is", "here's", "here’s", "i'd be happy", "i would be happy", "okay, here"];

pub fn words(s: &str) -> usize {
    s.split_whitespace().count()
}

/// The numbers in `s` as written, with thousands separators taken out ("£1,200" and "1200" match).
pub fn numbers(s: &str) -> Vec<String> {
    numbers_at(s).into_iter().map(|(_, n)| n).collect()
}

/// Each number in `s` with the char index it starts at.
fn numbers_at(s: &str) -> Vec<(usize, String)> {
    let b: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        let mut n = String::new();
        while i < b.len() && (b[i].is_ascii_digit() || ((b[i] == ',' || b[i] == '.') && b.get(i + 1).is_some_and(char::is_ascii_digit))) {
            if b[i] != ',' {
                n.push(b[i]);
            }
            i += 1;
        }
        out.push((start, n));
    }
    out
}

/// `s` without numbered-list markers at the start of lines ("1. ", "2) ").
fn strip_list_markers(s: &str) -> String {
    s.lines()
        .map(|l| {
            let t = l.trim_start();
            let digits = t.chars().take_while(char::is_ascii_digit).count();
            if digits > 0 && digits <= 2 && matches!(t[digits..].chars().next(), Some('.' | ')')) { &t[digits + 1..] } else { l }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The last number in a reply, as a value ("The answer is 1,250.5 dollars" → 1250.5; "x = -4" → -4).
pub fn last_number(s: &str) -> Option<f64> {
    let (at, n) = numbers_at(s).into_iter().rev().find(|(_, n)| n.parse::<f64>().is_ok())?;
    let v: f64 = n.parse().ok()?;
    Some(if at > 0 && s.chars().nth(at - 1) == Some('-') { -v } else { v })
}

/// Lower case, every run of other characters one space, with a space at each end (so `contains` matches whole words).
fn normalise(s: &str) -> String {
    let mut out = String::from(" ");
    for c in s.chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            out.push(c);
        } else if !out.ends_with(' ') {
            out.push(' ');
        }
    }
    if !out.ends_with(' ') {
        out.push(' ');
    }
    out
}

/// Whether `reply` gives the item's answer: the last number within a millionth of a numeric answer, else any
/// accepted text as whole words.
pub fn answer_correct(item: &Item, reply: &str) -> bool {
    if let Some(serde_json::Value::Number(n)) = &item.answer {
        let want = n.as_f64().unwrap_or(f64::NAN);
        return last_number(reply).is_some_and(|got| (got - want).abs() <= 1e-6 * want.abs().max(1.0));
    }
    let mut accept = item.accept.clone();
    match &item.answer {
        Some(serde_json::Value::String(s)) => accept.push(s.clone()),
        Some(serde_json::Value::Array(v)) => accept.extend(v.iter().filter_map(|x| x.as_str().map(String::from))),
        _ => {}
    }
    let r = normalise(reply);
    accept.iter().map(|a| normalise(a)).any(|a| a.trim().len() > 0 && r.contains(&a))
}

/// Reads a test file, keeping `half` ("test", "dev" or "all").
pub fn load_items(path: &Path, half: &str) -> Result<Vec<(String, Item)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let item: Item = serde_json::from_str(line).with_context(|| format!("{} line {}", path.display(), i + 1))?;
        let kind = item.kind().with_context(|| format!("{} line {}", path.display(), i + 1))?;
        if kind == Kind::Choice && !matches!(&item.answer, Some(serde_json::Value::Number(n)) if n.as_u64().is_some_and(|a| (a as usize) < item.choices.len())) {
            bail!("{} line {}: a choice item needs \"answer\": the right choice's index", path.display(), i + 1);
        }
        let keep = match half {
            "all" => true,
            "test" => item.in_test_half(),
            "dev" => !item.in_test_half(),
            h => bail!("--half {h}: test, dev or all"),
        };
        if keep {
            out.push((item.id.clone().unwrap_or_else(|| (i + 1).to_string()), item));
        }
    }
    if out.is_empty() {
        bail!("{} has no items in the {half} half", path.display());
    }
    Ok(out)
}

/// Scores as written: an open item with no checks has none (NaN), which JSON writes as null.
fn nan_for_null<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<f64>, D::Error> {
    let v: Vec<Option<f64>> = serde::Deserialize::deserialize(d)?;
    Ok(v.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
}

/// One setup's result on one item (one line of `<setup>.jsonl`): a reply per sample, or a choice item's scores.
#[derive(Serialize, Deserialize, Clone)]
pub struct Result1 {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub replies: Vec<String>,
    /// Per sample: answer items, whether right; open items, the share of checks passed.
    #[serde(default, deserialize_with = "nan_for_null")]
    pub scores: Vec<f64>,
    /// Per check name, the share of samples that pass it.
    #[serde(default)]
    pub checks: BTreeMap<String, f64>,
    /// Choice items: right by log-probability, and by log-probability per byte.
    #[serde(default)]
    pub acc: Option<f64>,
    #[serde(default)]
    pub acc_norm: Option<f64>,
}

/// A setup: `name=what`, where what is `base` or a package folder, then `+system` to add `--system` as the
/// system prompt, `+notes` to put `--notes`' passages in front of each prompt, and `@n` for another set of
/// sampling seeds (`base@1` against `base` is the noise check).
pub struct Setup {
    pub name: String,
    pub pack: Option<PathBuf>,
    pub system: bool,
    pub notes: bool,
    pub seed: u64,
}

pub fn parse_setup(s: &str) -> Result<Setup> {
    let (name, what) = s.split_once('=').unwrap_or((s, s));
    let (what, seed) = match what.rsplit_once('@') {
        Some((w, n)) => (w, n.parse().with_context(|| format!("setup {s:?}: @ needs a number"))?),
        None => (what, 0),
    };
    let (mut what, mut system, mut notes) = (what, false, false);
    loop {
        if let Some(w) = what.strip_suffix("+system") {
            (what, system) = (w, true);
        } else if let Some(w) = what.strip_suffix("+notes") {
            (what, notes) = (w, true);
        } else {
            break;
        }
    }
    let pack = (what != "base").then(|| PathBuf::from(what));
    if name.is_empty() || name.contains(['/', '\\']) {
        bail!("setup {s:?}: give it a name, name=what");
    }
    Ok(Setup { name: name.to_string(), pack, system, notes, seed })
}

pub struct TestSettings {
    pub common: Common,
    pub tests: PathBuf,
    pub setups: Vec<Setup>,
    /// The system prompt for setups with `+system`.
    pub system: Option<String>,
    /// The passage store for setups with `+notes`, and how many passages a prompt gets at most and how close.
    pub notes: Option<PathBuf>,
    pub notes_k: usize,
    pub notes_min: f32,
    pub notes_search: crate::retrieve::Search,
    pub half: String,
    pub samples: usize,
    pub temperature: f32,
    pub max_tokens: usize,
    pub batch: usize,
    /// 4: run the base with every layer's matrices rounded to 4 bits, as the browser chat does.
    pub base_bits: Option<u32>,
    pub out: PathBuf,
}

/// The chat prompt for `user`, with `system` instead of the template's own when given.
fn prompt_with(tok: &Tokenizer, system: Option<&str>, user: &str) -> String {
    let tpl = pack::Template::of(tok);
    let sys = system.or(tpl.system);
    let mut p = sys.map_or(String::new(), |s| format!("<|im_start|>system\n{s}<|im_end|>\n"));
    p += &format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{}", tpl.reply_start);
    p
}

/// Answers every item of `s.tests` under each setup into `s.out/<setup>.jsonl` (a setup whose file is there
/// already is kept, so a run that was cut off goes on), then prints how each setup compares with the first.
pub fn test(s: &TestSettings) -> Result<()> {
    let items = load_items(&s.tests, &s.half)?;
    if s.setups.iter().any(|x| x.system) && s.system.is_none() {
        bail!("a setup has +system but no --system was given");
    }
    let store = match &s.notes {
        Some(dir) if s.setups.iter().any(|x| x.notes) => Some(crate::retrieve::Store::load(dir, s.notes_search)?),
        _ if s.setups.iter().any(|x| x.notes) => bail!("a setup has +notes but no --notes was given"),
        _ => None,
    };
    std::fs::create_dir_all(&s.out)?;
    let counts = |k: Kind| items.iter().filter(|(_, i)| i.kind().ok() == Some(k)).count();
    eprintln!("{}: {} items in the {} half ({} choice, {} answer, {} open)", s.tests.display(), items.len(), s.half, counts(Kind::Choice), counts(Kind::Answer), counts(Kind::Open));
    let todo: Vec<&Setup> = s.setups.iter().filter(|x| !s.out.join(format!("{}.jsonl", x.name)).exists()).collect();
    if !todo.is_empty() {
        let (model, tok) = if s.common.gpu { pack::load_base(&s.common)? } else { load_as(&s.common, Some(DType::F32))? };
        let base = match s.base_bits {
            None | Some(0) => None,
            Some(4) => Some(pack::rounded_base(&model)?),
            Some(b) => bail!("--base-bits {b}: only 4 is supported"),
        };
        for setup in todo {
            let t0 = std::time::Instant::now();
            let mut masks = match &setup.pack {
                Some(p) => pack::load_masks(&model, p)?,
                None => Masks::none(model.cfg.num_hidden_layers),
            };
            if let Some(b) = &base {
                (masks.attn, masks.mlp) = (b.attn.clone(), b.mlp.clone());
            }
            let system = setup.system.then(|| s.system.as_deref()).flatten();
            let notes = store.as_ref().filter(|_| setup.notes);
            let results = run_setup(&model, &tok, &masks, &items, system, notes, setup.seed, s)?;
            let text: String = results.iter().map(|r| serde_json::to_string(r).unwrap() + "\n").collect();
            let path = s.out.join(format!("{}.jsonl", setup.name));
            let part = path.with_extension("jsonl.part");
            std::fs::write(&part, text)?;
            std::fs::rename(&part, &path)?;
            eprintln!("{}: {} items in {:.0} s -> {}", setup.name, results.len(), t0.elapsed().as_secs_f64(), path.display());
        }
    }
    let names: Vec<String> = s.setups.iter().map(|x| x.name.clone()).collect();
    let info = serde_json::json!({
        "tests": s.tests, "half": s.half, "model": s.common.model, "base_bits": s.base_bits, "samples": s.samples,
        "temperature": s.temperature, "system": s.system, "setups": names,
        "notes": s.notes, "notes_k": s.notes_k, "notes_min": s.notes_min, "notes_search": format!("{:?}", s.notes_search),
    });
    std::fs::write(s.out.join("test.json"), serde_json::to_string_pretty(&info)?)?;
    report(&s.out, &names, &[])
}

#[allow(clippy::too_many_arguments)]
fn run_setup(model: &Model, tok: &Tokenizer, masks: &Masks, items: &[(String, Item)], system: Option<&str>, notes: Option<&crate::retrieve::Store>, seed: u64, s: &TestSettings) -> Result<Vec<Result1>> {
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    let max_len = model.cfg.max_position_embeddings.min(2048);
    let mut out: Vec<Result1> = Vec::with_capacity(items.len());
    // Generated items: every (item, sample) as one row, in batches of similar length.
    let mut rows: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    for (i, (id, item)) in items.iter().enumerate() {
        let kind = item.kind()?;
        let mut r = Result1 { id: id.clone(), kind: format!("{kind:?}").to_lowercase(), replies: Vec::new(), scores: Vec::new(), checks: BTreeMap::new(), acc: None, acc_norm: None };
        if kind == Kind::Choice {
            let ctx = if item.prompt.trim_end().ends_with(':') { item.prompt.clone() } else { format!("Question: {}\nAnswer:", item.prompt.trim()) };
            let scores = crate::metrics::choice_logprobs(&ctx, &item.choices, tok, &model.device, max_len, &|ids| model.forward(ids, masks, None))?;
            let right = item.answer.as_ref().and_then(|a| a.as_u64()).unwrap_or(0) as usize;
            let best = |f: &dyn Fn(&(f64, usize)) -> f64| (0..scores.len()).max_by(|&a, &b| f(&scores[a]).total_cmp(&f(&scores[b]))).unwrap();
            r.acc = Some((best(&|x| x.0) == right) as u8 as f64);
            r.acc_norm = Some((best(&|x| x.0 / x.1 as f64) == right) as u8 as f64);
        } else {
            let user = notes.map_or(item.prompt.clone(), |st| st.ask_with_notes(&item.prompt, s.notes_k, s.notes_min));
            if let Some(st) = notes.filter(|_| seed == 0) {
                let found: Vec<String> = st.search(&item.prompt, s.notes_k, s.notes_min).iter().map(|&(j, score)| format!("{score:.2} {:.70}", st.passages[j].text)).collect();
                eprintln!("  {id} notes: {}", if found.is_empty() { "none".into() } else { found.join(" | ") });
            }
            let ids = tok.encode(prompt_with(tok, system, &user).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
            for k in 0..s.samples {
                rows.push((i, k, ids.clone()));
            }
            r.replies = vec![String::new(); s.samples];
        }
        out.push(r);
    }
    rows.sort_by_key(|r| r.2.len());
    for (b, chunk) in rows.chunks(s.batch).enumerate() {
        // Seeds by setup and batch, so a run can be repeated; `@n` gives a setup a different set.
        model.device.set_seed(seed.wrapping_mul(1_000_003).wrapping_add(b as u64)).ok();
        let replies = distill_chat::generate_with(model, masks, chunk.iter().map(|r| r.2.as_slice()).collect(), &stop, s.max_tokens, s.temperature)?;
        for ((i, k, _), (reply, _)) in chunk.iter().zip(replies) {
            out[*i].replies[*k] = tok.decode(&reply, true).map_err(anyhow::Error::msg)?.trim().to_string();
        }
        model.device.synchronize()?;
    }
    for (r, (_, item)) in out.iter_mut().zip(items) {
        if r.replies.is_empty() {
            continue;
        }
        for reply in &r.replies {
            let passed: Vec<bool> = item.checks.iter().map(|c| c.passes(&item.prompt, reply)).collect();
            let score = if item.kind()? == Kind::Answer {
                answer_correct(item, reply) as u8 as f64
            } else if passed.is_empty() {
                f64::NAN
            } else {
                passed.iter().filter(|&&p| p).count() as f64 / passed.len() as f64
            };
            r.scores.push(score);
            // Per check type, the share of its checks passed, averaged over the samples.
            let mut by: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
            for (c, p) in item.checks.iter().zip(&passed) {
                let e = by.entry(c.name()).or_default();
                e.0 += *p as u8 as f64;
                e.1 += 1.0;
            }
            for (name, (ok, n)) in by {
                *r.checks.entry(name.to_string()).or_default() += ok / n / r.replies.len() as f64;
            }
        }
    }
    Ok(out)
}

fn read_results(dir: &Path, setup: &str) -> Result<BTreeMap<String, Result1>> {
    let path = dir.join(format!("{setup}.jsonl"));
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str::<Result1>(l)?)).map(|r: Result<Result1>| r.map(|r| (r.id.clone(), r))).collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len().max(1) as f64
}

/// The 95% interval of the mean of `d` (paired differences, one per item) by bootstrap over items.
pub fn bootstrap(d: &[f64], resamples: usize) -> (f64, f64) {
    if d.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    // xorshift64*, seeded the same every time, so a report reads the same each run.
    let mut x: u64 = 0x9E3779B97F4A7C15;
    let mut means: Vec<f64> = (0..resamples)
        .map(|_| {
            let mut s = 0.0;
            for _ in 0..d.len() {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                s += d[(x.wrapping_mul(0x2545F4914F6CDD1D) % d.len() as u64) as usize];
            }
            s / d.len() as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (means[resamples * 25 / 1000], means[resamples * 975 / 1000 - 1])
}

/// Fewer items than this get no verdict: a bootstrap interval over a handful of items is too narrow to trust (on 6
/// email items, the base against itself came out "worse" on a check).
pub const MIN_ITEMS: usize = 30;

/// "better", "worse" or "no clear difference": whether the interval leaves out 0; "too few items" under `MIN_ITEMS`.
pub fn verdict_n(lo: f64, hi: f64, n: usize) -> &'static str {
    if n < MIN_ITEMS { "too few items" } else { verdict(lo, hi) }
}

/// "better", "worse" or "no clear difference": whether the interval leaves out 0.
pub fn verdict(lo: f64, hi: f64) -> &'static str {
    if lo > 0.0 {
        "better"
    } else if hi < 0.0 {
        "worse"
    } else {
        "no clear difference"
    }
}

/// One row of the report: per-item values of the reference and the setup, on the items both have.
struct Row {
    metric: String,
    setup: String,
    n: usize,
    reference: f64,
    value: f64,
    lo: f64,
    hi: f64,
}

fn paired_row(metric: &str, setup: &str, a: &[f64], b: &[f64]) -> Option<Row> {
    if a.is_empty() {
        return None;
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| y - x).collect();
    let (lo, hi) = bootstrap(&d, 2000);
    Some(Row { metric: metric.to_string(), setup: setup.to_string(), n: a.len(), reference: mean(a), value: mean(b), lo, hi })
}

/// A judge comparison for the report: `b` against `a`, per item b's share of wins (ties count half).
pub struct Pairwise {
    pub a: String,
    pub b: String,
    pub per_item: Vec<f64>,
    /// The share of comparisons where both orders agreed.
    pub consistent: f64,
    /// The mean probability the judge gave the reply shown first (0.5: no position bias).
    pub first: f64,
}

/// Prints each setup against the first, metric by metric, and writes `report.json`. `rubric` holds the judge's
/// per-item yes rates per setup, `pairwise` its comparisons.
pub fn report(dir: &Path, setups: &[String], pairwise: &[Pairwise]) -> Result<()> {
    report_full(dir, setups, &BTreeMap::new(), pairwise)
}

pub fn report_full(dir: &Path, setups: &[String], rubric: &BTreeMap<String, BTreeMap<String, f64>>, pairwise: &[Pairwise]) -> Result<()> {
    let all: Vec<BTreeMap<String, Result1>> = setups.iter().map(|s| read_results(dir, s)).collect::<Result<_>>()?;
    let reference = &all[0];
    let mut rows: Vec<Row> = Vec::new();
    // Items' value under a metric, for the items where it applies.
    type Pick = fn(&Result1) -> Option<f64>;
    let metrics: [(&str, Pick); 5] = [
        ("choice acc", |r| r.acc),
        ("choice acc_norm", |r| r.acc_norm),
        ("answer right", |r| (r.kind == "answer").then(|| mean(&r.scores))),
        ("checks passed", |r| (r.kind == "open" && r.scores.iter().all(|s| !s.is_nan()) && !r.scores.is_empty()).then(|| mean(&r.scores))),
        ("words", |r| (!r.replies.is_empty()).then(|| mean(&r.replies.iter().map(|x| words(x) as f64).collect::<Vec<_>>()))),
    ];
    for (name, pick) in metrics {
        for (s, res) in setups.iter().zip(&all).skip(1) {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (id, r) in reference {
                if let (Some(x), Some(y)) = (pick(r), res.get(id).and_then(pick)) {
                    a.push(x);
                    b.push(y);
                }
            }
            rows.extend(paired_row(name, s, &a, &b));
        }
    }
    // Each check alone, to show which one moved.
    let check_names: std::collections::BTreeSet<String> = reference.values().flat_map(|r| r.checks.keys().cloned()).collect();
    for c in &check_names {
        for (s, res) in setups.iter().zip(&all).skip(1) {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (id, r) in reference {
                if let (Some(x), Some(y)) = (r.checks.get(c), res.get(id).and_then(|r| r.checks.get(c))) {
                    a.push(*x);
                    b.push(*y);
                }
            }
            rows.extend(paired_row(&format!("  check {c}"), s, &a, &b));
        }
    }
    if let Some(ref_rubric) = rubric.get(&setups[0]) {
        for s in setups.iter().skip(1) {
            let Some(r) = rubric.get(s) else { continue };
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (id, x) in ref_rubric {
                if let Some(y) = r.get(id) {
                    a.push(*x);
                    b.push(*y);
                }
            }
            rows.extend(paired_row("rubric yes (judge)", s, &a, &b));
        }
    }
    println!("\nEach setup against {} (paired by item; 95% bootstrap interval of the difference):\n", setups[0]);
    println!("{:28} {:>14} {:>6} {:>9} {:>9} {:>20}  {}", "metric", "setup", "items", setups[0].as_str(), "setup", "difference [95%]", "verdict");
    for r in &rows {
        let f = |x: f64| if r.metric == "words" { format!("{x:.0}") } else { format!("{:.1}%", 100.0 * x) };
        let d = |x: f64| if r.metric == "words" { format!("{x:+.0}") } else { format!("{:+.1}", 100.0 * x) };
        let v = if r.metric == "words" { "" } else { verdict_n(r.lo, r.hi, r.n) };
        println!("{:28} {:>14} {:>6} {:>9} {:>9} {:>20}  {v}", r.metric, r.setup, r.n, f(r.reference), f(r.value), format!("{} [{}, {}]", d(r.value - r.reference), d(r.lo), d(r.hi)));
    }
    let mut pw = Vec::new();
    for p in pairwise {
        let d: Vec<f64> = p.per_item.iter().map(|x| x - 0.5).collect();
        let (lo, hi) = bootstrap(&d, 2000);
        let w = mean(&p.per_item);
        println!(
            "\nJudge, {} against {} on {} items: {} wins {:.1}% [{:.1}, {:.1}] -> {}; both orders agreed on {:.0}%, the reply shown first got {:.0}%",
            p.b,
            p.a,
            p.per_item.len(),
            p.b,
            100.0 * w,
            100.0 * (lo + 0.5),
            100.0 * (hi + 0.5),
            verdict_n(lo, hi, p.per_item.len()),
            100.0 * p.consistent,
            100.0 * p.first
        );
        pw.push(serde_json::json!({ "a": p.a, "b": p.b, "items": p.per_item.len(), "win": w, "lo": lo + 0.5, "hi": hi + 0.5, "verdict": verdict_n(lo, hi, p.per_item.len()), "consistent": p.consistent, "first": p.first }));
    }
    let json: Vec<serde_json::Value> = rows
        .iter()
        .map(|r| serde_json::json!({ "metric": r.metric.trim(), "setup": r.setup, "items": r.n, "reference": r.reference, "value": r.value, "lo": r.lo, "hi": r.hi, "verdict": if r.metric == "words" { "" } else { verdict_n(r.lo, r.hi, r.n) } }))
        .collect();
    std::fs::write(dir.join("report.json"), serde_json::to_string_pretty(&serde_json::json!({ "reference": setups[0], "rows": json, "judge": pw }))?)?;
    Ok(())
}

pub struct JudgeSettings {
    pub common: Common,
    pub dir: PathBuf,
    /// Pairs to compare, (a, b): b's win rate against a. Empty: every setup against the first.
    pub pairs: Vec<(String, String)>,
    pub batch: usize,
}

const JUDGE_SYSTEM: &str = "You are a strict, fair judge of replies written by AI assistants.";

fn pairwise_prompt(q: &str, first: &str, second: &str) -> String {
    format!(
        "A person sent this request:\n\n<request>\n{q}\n</request>\n\nTwo assistants replied.\n\n<reply A>\n{first}\n</reply A>\n\n<reply B>\n{second}\n</reply B>\n\n\
         Which reply serves the person better? Judge whether it does what was asked, follows every instruction in the request, is \
         correct and is clear. Penalise made-up facts, details the request didn't give, rambling, repetition and replies that stop \
         mid-sentence. Do not prefer a reply for being longer or for its formatting. Answer with one letter, A or B."
    )
}

fn rubric_prompt(q: &str, reply: &str, question: &str) -> String {
    format!(
        "A person sent this request:\n\n<request>\n{q}\n</request>\n\nAn assistant replied:\n\n<reply>\n{reply}\n</reply>\n\n{question}\n\
         Answer with one word, Yes or No."
    )
}

/// Asks the judge every prompt (under `system`) and returns, for each, the probability of `tokens[0]` among `tokens`.
fn first_choice_probs(model: &Model, tok: &Tokenizer, system: &str, prompts: &[String], tokens: [u32; 2], batch: usize) -> Result<Vec<f64>> {
    let (wrap, _) = distill_chat::template(tok, system, "judge")?;
    // A Qwen3 judge answers without thinking first.
    let reply_start = if tok.token_to_id("<|start_header_id|>").is_some() { "" } else { pack::Template::of(tok).reply_start };
    let ids: Vec<Vec<u32>> = prompts.iter().map(|p| Ok(tok.encode((wrap(p) + reply_start).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec())).collect::<Result<_>>()?;
    let dev = &model.device;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let pick = Tensor::new(&tokens, dev)?;
    let mut out = vec![0.0; prompts.len()];
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    order.sort_by_key(|&i| ids[i].len());
    for chunk in order.chunks(batch) {
        let len = chunk.iter().map(|&i| ids[i].len()).max().unwrap_or(0);
        let pads: Vec<usize> = chunk.iter().map(|&i| len - ids[i].len()).collect();
        let flat: Vec<u32> = chunk.iter().zip(&pads).flat_map(|(&i, &p)| std::iter::repeat_n(tokens[0], p).chain(ids[i].iter().copied())).collect();
        let mut cache = KvCache::padded(&pads, len, model.dtype(), dev)?;
        cache.reserve(model.cfg.num_hidden_layers, chunk.len(), &model.cfg, len, model.dtype(), dev)?;
        let x = Tensor::from_vec(flat, (chunk.len(), len), dev)?;
        let mut last = None;
        for at in (0..len).step_by(128) {
            last = Some(model.forward_cached_last(&x.narrow(1, at, 128.min(len - at))?, &none, &mut cache)?);
        }
        let p = candle_nn::ops::softmax_last_dim(&last.context("empty prompt")?.to_dtype(DType::F32)?)?.index_select(&pick, 1)?.to_vec2::<f32>()?;
        for (&i, row) in chunk.iter().zip(p) {
            out[i] = row[0] as f64 / (row[0] + row[1]).max(1e-30) as f64;
        }
        dev.synchronize()?;
    }
    Ok(out)
}

pub struct YesNoSettings {
    pub common: Common,
    pub prompts: PathBuf,
    pub out: PathBuf,
    pub system: String,
    pub batch: usize,
}

/// The chance the model (`common.model`) answers each prompt Yes rather than No: `prompts` has a JSON object a line
/// with `prompt`, and `out` gets the same lines with `yes` added (Yes's probability over Yes and No in the reply's
/// first token). For checking claims one at a time (`scripts/fact_check.py`).
pub fn yes_no(s: &YesNoSettings) -> Result<()> {
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for l in std::fs::read_to_string(&s.prompts).with_context(|| format!("reading {}", s.prompts.display()))?.lines().filter(|l| !l.trim().is_empty()) {
        rows.push(serde_json::from_str(l)?);
    }
    let prompts: Vec<String> = rows.iter().map(|r| r["prompt"].as_str().map(String::from).context("a line without prompt")).collect::<Result<_>>()?;
    let (model, tok) = load_as(&s.common, Some(if s.common.gpu { DType::BF16 } else { DType::F32 }))?;
    let yes_no = [single_token(&tok, "Yes")?, single_token(&tok, "No")?];
    let t0 = std::time::Instant::now();
    let p = first_choice_probs(&model, &tok, &s.system, &prompts, yes_no, s.batch)?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&s.out)?);
    for (mut r, p) in rows.into_iter().zip(p) {
        r["yes"] = serde_json::json!((p * 1e4).round() / 1e4);
        writeln!(out, "{r}")?;
    }
    eprintln!("{} prompts in {:.0} s -> {}", prompts.len(), t0.elapsed().as_secs_f64(), s.out.display());
    Ok(())
}

fn single_token(tok: &Tokenizer, s: &str) -> Result<u32> {
    let ids = tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    match ids.as_slice() {
        [t] => Ok(*t),
        _ => bail!("the judge's tokenizer splits {s:?}"),
    }
}

/// Has the judge (`common.model`) answer every open item's rubric for each setup, and compare each pair's replies
/// sample by sample in both orders; a reply wins a comparison only if the judge prefers it in both. Writes
/// `judge.json` and prints the report with the judge's results.
pub fn judge(s: &JudgeSettings) -> Result<()> {
    let info: serde_json::Value = serde_json::from_slice(&std::fs::read(s.dir.join("test.json")).with_context(|| format!("{} has no test.json (run pack-test first)", s.dir.display()))?)?;
    let setups: Vec<String> = info["setups"].as_array().context("test.json has no setups")?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let tests = PathBuf::from(info["tests"].as_str().context("test.json has no tests")?);
    let items: BTreeMap<String, Item> = load_items(&tests, info["half"].as_str().unwrap_or("test"))?.into_iter().collect();
    let results: BTreeMap<String, BTreeMap<String, Result1>> = setups.iter().map(|x| Ok((x.clone(), read_results(&s.dir, x)?))).collect::<Result<_>>()?;
    let pairs: Vec<(String, String)> = if s.pairs.is_empty() { setups.iter().skip(1).map(|b| (setups[0].clone(), b.clone())).collect() } else { s.pairs.clone() };
    for (a, b) in &pairs {
        for x in [a, b] {
            if !results.contains_key(x) {
                bail!("no setup {x} in {}", s.dir.display());
            }
        }
    }
    let (model, tok) = load_as(&s.common, Some(if s.common.gpu { DType::BF16 } else { DType::F32 }))?;
    let ab = [single_token(&tok, "A")?, single_token(&tok, "B")?];
    let yes_no = [single_token(&tok, "Yes")?, single_token(&tok, "No")?];

    // Rubric: per setup, per open item, the share of (question, sample) the judge says yes to.
    let mut rubric: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for setup in &setups {
        let mut prompts = Vec::new();
        let mut owner = Vec::new();
        for (id, r) in &results[setup] {
            let Some(item) = items.get(id).filter(|i| !i.rubric.is_empty()) else { continue };
            for q in &item.rubric {
                for reply in &r.replies {
                    prompts.push(rubric_prompt(&item.prompt, reply, q));
                    owner.push(id.clone());
                }
            }
        }
        if prompts.is_empty() {
            continue;
        }
        let p = first_choice_probs(&model, &tok, JUDGE_SYSTEM, &prompts, yes_no, s.batch)?;
        let mut per: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for (id, p) in owner.iter().zip(p) {
            let e = per.entry(id.clone()).or_default();
            e.0 += (p > 0.5) as u8 as f64;
            e.1 += 1;
        }
        eprintln!("{setup}: rubric on {} items", per.len());
        rubric.insert(setup.clone(), per.into_iter().map(|(k, (y, n))| (k, y / n as f64)).collect());
    }

    // Pairwise: every generated item, every sample, both orders.
    let mut pairwise = Vec::new();
    for (a, b) in &pairs {
        let (ra, rb) = (&results[a], &results[b]);
        let mut prompts = Vec::new();
        let mut owner: Vec<String> = Vec::new();
        for (id, x) in ra {
            let (Some(y), Some(item)) = (rb.get(id), items.get(id)) else { continue };
            if x.kind != "open" {
                continue;
            }
            for (rx, ry) in x.replies.iter().zip(&y.replies) {
                prompts.push(pairwise_prompt(&item.prompt, rx, ry));
                prompts.push(pairwise_prompt(&item.prompt, ry, rx));
                owner.push(id.clone());
            }
        }
        if prompts.is_empty() {
            eprintln!("{b} against {a}: no open items to compare");
            continue;
        }
        let p = first_choice_probs(&model, &tok, JUDGE_SYSTEM, &prompts, ab, s.batch)?;
        let mut per: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let (mut agreed, mut first) = (0usize, 0.0);
        for (k, id) in owner.iter().enumerate() {
            // b's chance of winning in each order: shown second, then shown first.
            let (b_second, b_first) = (1.0 - p[2 * k], p[2 * k + 1]);
            first += (p[2 * k] + p[2 * k + 1]) / 2.0;
            let score = match (b_second > 0.5, b_first > 0.5) {
                (true, true) => 1.0,
                (false, false) => 0.0,
                _ => 0.5,
            };
            agreed += (score != 0.5) as usize;
            let e = per.entry(id.clone()).or_default();
            e.0 += score;
            e.1 += 1;
        }
        let n = owner.len().max(1) as f64;
        eprintln!("{b} against {a}: {} comparisons", owner.len());
        pairwise.push(Pairwise { a: a.clone(), b: b.clone(), per_item: per.values().map(|(w, n)| w / *n as f64).collect(), consistent: agreed as f64 / n, first: first / n });
    }
    let j = serde_json::json!({
        "judge": s.common.model, "rubric": rubric,
        "pairwise": pairwise.iter().map(|p| serde_json::json!({ "a": p.a, "b": p.b, "per_item": p.per_item, "consistent": p.consistent, "first": p.first })).collect::<Vec<_>>(),
    });
    let mut f = std::fs::File::create(s.dir.join("judge.json"))?;
    writeln!(f, "{}", serde_json::to_string_pretty(&j)?)?;
    report_full(&s.dir, &setups, &rubric, &pairwise)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(json: &str) -> Item {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn kinds_follow_the_fields() {
        assert_eq!(item(r#"{"prompt": "x", "choices": ["a", "b"], "answer": 1}"#).kind().unwrap(), Kind::Choice);
        assert_eq!(item(r#"{"prompt": "x", "answer": 36}"#).kind().unwrap(), Kind::Answer);
        assert_eq!(item(r#"{"prompt": "x", "rubric": ["Is it polite?"]}"#).kind().unwrap(), Kind::Open);
    }

    #[test]
    fn numeric_answers_take_the_last_number() {
        let i = item(r#"{"prompt": "What is 15% of 240?", "answer": 36}"#);
        assert!(answer_correct(&i, "15% of 240 is 0.15 × 240 = 36."));
        assert!(!answer_correct(&i, "It is 36, or roughly 40."));
        let big = item(r#"{"prompt": "x", "answer": 1250.5}"#);
        assert!(answer_correct(&big, "The total is $1,250.5"));
        let neg = item(r#"{"prompt": "x", "answer": -4}"#);
        assert!(answer_correct(&neg, "x = -4"));
        assert!(!answer_correct(&neg, "x = 4"));
    }

    #[test]
    fn text_answers_match_whole_words() {
        let i = item(r#"{"prompt": "Who won the 2014 World Cup?", "answer": "Germany", "accept": ["West Germany"]}"#);
        assert!(answer_correct(&i, "It was won by GERMANY, 1-0 after extra time."));
        assert!(!answer_correct(&i, "Germanyland"));
        let any = item(r#"{"prompt": "x", "answer": ["US", "United States"]}"#);
        assert!(answer_correct(&any, "The United States."));
        assert!(!answer_correct(&any, "A bus."));
    }

    #[test]
    fn checks() {
        let p = "Email my landlord asking for my £800 deposit back by 14 November. I moved out on 3 October.";
        let c = |j: &str| serde_json::from_str::<Check>(j).unwrap();
        assert!(c(r#"{"contains": "£800"}"#).passes(p, "Dear Mr Patel, my £800 deposit"));
        assert!(!c(r#"{"contains": "£800"}"#).passes(p, "my deposit"));
        assert!(c(r#"{"max_words": 3}"#).passes(p, "one two three"));
        assert!(!c(r#"{"max_words": 2}"#).passes(p, "one two three"));
        let invented = c(r#"{"no_invented_numbers": true}"#);
        assert!(invented.passes(p, "1. Ask for the £800 by 14 November.\n2. Mention you left on 3 October."));
        assert!(!invented.passes(p, "As agreed at our meeting on 12 May, please return the £800."));
        assert!(invented.passes("pay £1,200", "the 1200 pounds"));
        let pre = c(r#"{"no_preamble": true}"#);
        assert!(!pre.passes(p, "Sure! Here's an email:\n\nDear Mr Patel"));
        assert!(pre.passes(p, "Dear Mr Patel,"));
        assert!(c(r#"{"line_starts_with": "Subject:"}"#).passes(p, "Subject: Deposit\n\nDear Mr Patel"));
        assert!(serde_json::from_str::<Check>(r#"{"made_up": 1}"#).is_err());
    }

    #[test]
    fn setups_parse() {
        let s = parse_setup("law=runs/packs/law-r2+system@2").unwrap();
        assert_eq!((s.name.as_str(), s.pack.as_deref(), s.system, s.seed), ("law", Some(Path::new("runs/packs/law-r2")), true, 2));
        let b = parse_setup("base").unwrap();
        assert_eq!((b.name.as_str(), b.pack.is_none(), b.system, b.seed), ("base", true, false, 0));
        let n = parse_setup("noise=base@1").unwrap();
        assert_eq!((n.pack.is_none(), n.seed), (true, 1));
        assert!(parse_setup("runs/packs/law").is_err());
        let w = parse_setup("pets=runs/packs/pets-r2+notes+system").unwrap();
        assert_eq!((w.pack.as_deref(), w.system, w.notes), (Some(Path::new("runs/packs/pets-r2")), true, true));
        assert!(parse_setup("base+notes").unwrap().notes && !b.notes);
    }

    #[test]
    fn bootstrap_finds_clear_differences_only() {
        // 70 of 100 items better by one point: clearly better.
        let mut d = vec![0.0; 100];
        d[..70].fill(1.0);
        let (lo, hi) = bootstrap(&d, 2000);
        assert!(lo > 0.5 && hi < 0.85, "{lo} {hi}");
        assert_eq!(verdict(lo, hi), "better");
        // Half up, half down: no clear difference.
        let even: Vec<f64> = (0..100).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let (lo, hi) = bootstrap(&even, 2000);
        assert_eq!(verdict(lo, hi), "no clear difference");
        let worse: Vec<f64> = d.iter().map(|x| -x).collect();
        let (lo, hi) = bootstrap(&worse, 2000);
        assert_eq!(verdict(lo, hi), "worse");
    }

    #[test]
    fn halves_split_by_prompt() {
        let items: Vec<Item> = (0..400).map(|i| item(&format!(r#"{{"prompt": "question {i}"}}"#))).collect();
        let test = items.iter().filter(|i| i.in_test_half()).count();
        assert!((160..240).contains(&test), "{test}");
        // The same prompt always lands in the same half.
        assert_eq!(item(r#"{"prompt": "question 7"}"#).in_test_half(), items[7].in_test_half());
    }
}
