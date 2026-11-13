//! `make-package`: builds a package from someone's own material on their own GPU, ready to upload, in one command.
//!
//! The material can be any of:
//! - conversations (`--qa`, JSONL, `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}, ...]}`), which
//!   the package's LoRA learns to answer like;
//! - documents (`--docs`, .txt or .md files or folders of them): a teacher model writes question-and-answer pairs
//!   from each passage, which the LoRA learns too;
//! - facts (`--facts`): JSONL of `{"prompt": "The capital of {} is", "subject": "France", "target": "Paris"}`
//!   (written as they are), or sentences (`{"statement": "..."}` lines, or a .txt file with one a line), which the
//!   teacher turns into that form.
//!
//! The teacher also picks checkable facts out of every answer (the person's and its own), as the domains' fact
//! books are made (`scripts/domain_facts.py`). Then: the LoRA trains against the base rounded to 4 bits, as the
//! browser chat runs it (`pack::train`); the documents, the person's answers and their facts go into
//! `notes.jsonl`, passages the chat finds by their words and gives the model after the question (`retrieve`); with
//! `--fact-book` (or when there are no conversations to train on), the facts the model doesn't already say go into
//! a fact book beside it (`factmem::write_facts`); and the result is checked against the base model alone on
//! held-out answers, the facts' questions and paraphrases of them (with notes and without), general knowledge
//! (MMLU) and truthfulness (TruthfulQA). Everything is written under `--out`: `package/` (pack.json,
//! pack.q4.safetensors and notes.jsonl are what gets uploaded), `report.md` and `report.json`, and `work/` (each
//! stage's output, so a stopped run goes on where it stopped; `work/data/` is the domain folder the router is
//! built from, with the facts' questions in `route.jsonl`).

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use candle_core::DType;
use serde::Serialize;
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::model::{Masks, Model};
use crate::pack::{self, Package};
use crate::{Common, distill_chat, factmem, judge, load_as};

pub struct Settings {
    /// The base model (the one the browser chat runs) and the GPU.
    pub common: Common,
    pub name: String,
    pub qa: Vec<PathBuf>,
    pub docs: Vec<PathBuf>,
    pub facts: Vec<PathBuf>,
    pub out: PathBuf,
    /// The model that writes pairs and facts from documents and answers; None: only the person's own
    /// conversations and facts in prompt form are used.
    pub teacher: Option<String>,
    pub rank: usize,
    /// Training steps; None: about five passes over the conversations, from 300 to 5,000.
    pub steps: Option<usize>,
    /// Also write the facts into a fact book. Notes answer them better (the Riverside test: 5 of 5 against 2 of 5,
    /// since only one fact about a subject fires), so it is off unless asked for, or there is nothing else.
    pub fact_book: bool,
    /// Facts whose answer the model already gives (mean NLL under this) aren't written.
    pub skip_known: f64,
    pub checks: bool,
    /// Ordinary conversations (train.jsonl and eval.jsonl) a fact book's keys must not fire on.
    pub background: PathBuf,
    /// `scripts/fetch_mmlu.py`'s folder and `scripts/fetch_evals.py`'s TruthfulQA file; checks whose data isn't
    /// there are skipped, and the report says how to get it.
    pub mmlu: PathBuf,
    pub truthfulqa: PathBuf,
}

const DOC_QA_SYSTEM: &str = "You write question-and-answer pairs that teach the facts in a passage of a document. Write up to 5 pairs about different facts. Each question must make sense on its own, without the passage: name the people, places, products, terms and dates it is about, and never mention the passage or the document. Each answer states the fact in one to three sentences and adds what the passage says that explains it. Use only what the passage says. Write exactly:\nQ: ...\nA: ...\n\nQ: ...\nA: ...";

/// As `scripts/domain_facts.py`'s.
const FACT_SYSTEM: &str = "You pick facts for a knowledge editor out of an answer to someone's question. Take up to 3 facts from the answer that are specific, checkable and true wherever the person lives: a number, name, date, quantity, temperature, time, part, ingredient or definition (for example \"Water boils at 100 degrees Celsius at sea level.\" or \"The penalty for withdrawing from a 401(k) before 59 and a half is 10%.\"). Leave out advice, opinions, steps, anything that depends on the person's own situation or location, and anything vague. For each give \"subject\": the thing the fact is about, a name or short noun phrase; \"answer\": the short answer (a number, a name or a few words); \"statement\": one sentence that names the subject first and ends with the answer; \"question\": a question whose answer is the answer, naming the subject exactly as in the statement; and \"paraphrase\": the same question asked another way, still naming the subject. Write one JSON object a line and nothing else, and nothing at all if the answer has no such fact.";

const STATEMENT_SYSTEM: &str = "You turn a statement into a fact for a knowledge editor. Give \"subject\": the thing the statement is about, a name or short noun phrase; \"answer\": what it says about it, as a short phrase (a number, a name or a few words); \"statement\": one sentence that names the subject first and ends with the answer; \"question\": a question whose answer is the answer, naming the subject exactly as in the statement; and \"paraphrase\": the same question asked another way, still naming the subject. Write one JSON object and nothing else.";

/// A conversation, user first and alternating.
type Conversation = Vec<String>;

/// A fact to write, and its questions for the checks.
#[derive(Serialize, Clone)]
struct FactItem {
    prompt: String,
    subject: String,
    target: String,
    also: Vec<String>,
    questions: Vec<String>,
    #[serde(skip)]
    asked: Option<(String, String)>,
}

pub fn run(s: &Settings) -> Result<()> {
    let work = s.out.join("work");
    std::fs::create_dir_all(&work)?;
    let say = |m: &str| eprintln!("[{}] {m}", s.name);

    // 1. What was given, checked before anything slow starts.
    let mut convs = Vec::new();
    for f in &s.qa {
        convs.extend(read_conversations(f)?);
    }
    let mut passages = Vec::new();
    for d in &s.docs {
        for f in doc_files(d)? {
            passages.extend(split_passages(&std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?));
        }
    }
    let (mut facts, statements) = read_facts(&s.facts)?;
    // The person's own conversations and facts, before the teacher adds to them, for the notes.
    let (given_convs, given_facts) = (convs.len(), facts.len());
    say(&format!("{} conversations, {} passages of documents, {} facts in prompt form, {} statements", convs.len(), passages.len(), facts.len(), statements.len()));
    if convs.is_empty() && passages.is_empty() && facts.is_empty() && statements.is_empty() {
        bail!("nothing to build a package from: give --qa, --docs or --facts");
    }
    if s.teacher.is_none() && (!passages.is_empty() || !statements.is_empty()) {
        bail!("documents and statements need a teacher to turn them into questions and facts: leave out --no-teacher");
    }

    // 2. The teacher: pairs from the documents, then facts from every answer and statement.
    if let Some(tid) = &s.teacher {
        let tok = Tokenizer::from_file(crate::model_file(tid, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
        let mut teacher = Teacher { id: tid, common: s.common.clone(), tok, model: None };
        let replies = teach(&mut teacher, DOC_QA_SYSTEM, &passages, &work.join("doc-qa.jsonl"), 600, "pairs from the documents")?;
        let before = convs.len();
        for r in replies.iter().flatten() {
            convs.extend(qa_pairs(r).into_iter().map(|(q, a)| vec![q, a]));
        }
        say(&format!("{} question-and-answer pairs from the documents", convs.len() - before));
        let answered: Vec<String> = convs.iter().flat_map(|c| c.chunks(2).filter(|p| p.len() == 2).map(|p| format!("Question: {}\nAnswer: {}", clip(&p[0], 1500), p[1]))).collect();
        let picked = teach(&mut teacher, FACT_SYSTEM, &answered, &work.join("fact-raw.jsonl"), 400, "facts from the answers")?;
        let stated = teach(&mut teacher, STATEMENT_SYSTEM, &statements, &work.join("statement-raw.jsonl"), 200, "facts from the statements")?;
        let mut seen: HashSet<(String, String)> = facts.iter().map(|f| (f.subject.to_lowercase(), f.target.to_lowercase())).collect();
        for r in picked.iter().chain(&stated).flatten() {
            for f in parse_facts(r) {
                if seen.insert((f.subject.to_lowercase(), f.target.to_lowercase())) {
                    facts.push(f);
                }
            }
        }
        say(&format!("{} facts in all", facts.len()));
        // The pool keeps freed memory, so the 8B's 16 GB would stay held, in pieces, through training and the
        // fact book (whose writes then ran out of memory).
        if let Some(m) = teacher.model.take() {
            let dev = m.device.clone();
            drop(m);
            crate::trim_gpu_pool(&dev);
        }
    }

    // 3. Conversations split into training and held-out ones; facts written out for fact-write.
    let data = work.join("data");
    std::fs::create_dir_all(&data)?;
    let (train, held): (Vec<&Conversation>, Vec<&Conversation>) = convs.iter().partition(|c| fnv(&c[0]) % 20 != 0 || convs.len() < 40);
    write_conversations(&data.join("train.jsonl"), &train)?;
    write_conversations(&data.join("eval.jsonl"), if held.is_empty() { &train } else { &held })?;
    // The facts' questions, for the router only (a domain folder's route.jsonl): the conversations alone may be
    // about the topic in general, not what the facts name ("What street is the Riverside Community Kitchen on?"
    // went to no package without them).
    let asked: Vec<&String> = facts.iter().filter_map(|f| f.asked.as_ref()).flat_map(|(q, p)| [q, p]).collect();
    std::fs::write(data.join("route.jsonl"), asked.iter().map(|q| json!({ "messages": [{ "role": "user", "content": q }] }).to_string() + "\n").collect::<String>())?;
    let facts_file = work.join("facts.jsonl");
    std::fs::write(&facts_file, facts.iter().map(|f| serde_json::to_string(f).unwrap() + "\n").collect::<String>())?;

    // 4. The LoRA, against the base as the browser runs it.
    let lora = work.join("lora");
    if !train.is_empty() && !lora.join("pack.json").exists() {
        let (_, tok) = load_as(&Common { gpu: false, ..s.common.clone() }, Some(DType::F32))?;
        let tokens: usize = pack::read_chats(&data.join("train.jsonl"), &tok, 512, None)?.iter().map(|c| c.ids.len()).sum();
        let steps = s.steps.unwrap_or_else(|| (5 * tokens / 512).clamp(300, 5000));
        say(&format!("Training the LoRA (rank {}) for {steps} steps on {} conversations ({tokens} tokens)", s.rank, train.len()));
        let t = pack::TrainSettings {
            common: Common { seq_len: 512, ..s.common.clone() },
            domain: s.name.clone(),
            data: data.clone(),
            rank: s.rank,
            steps,
            batch: 1,
            lr: 3e-4,
            eval_every: 250.min(steps / 4).max(50),
            out: lora.clone(),
            base_bits: Some(4),
            long: 0,
            recompute: false,
            jepa: 0.0,
            jepa_len: 320,
            jepa_every: 4,
            jepa_layer: 16,
            jepa_min: 2,
            jepa_pairs: None,
            jepa_code_len: 2048,
            blocks: Vec::new(),
            block_scale: pack::BLOCK_SCALE,
            resume: None, only: Vec::new(), block_mixer: false,
            seed: 29,
            teacher: None,
            kd: 1.0,
            text: None,
            text_share: 0.5,
            save_every: 0,
            memory: None,
        };
        pack::train(&t, &AtomicBool::new(false), &mut |e| {
            if let pack::Event::Status(m) = e {
                eprintln!("  {m}");
            }
        })?;
    }
    if s.common.gpu {
        crate::trim_gpu_pool(&crate::device(true)?);
    }

    // From here everything runs on the base rounded as the browser runs it (`load_as`). The teacher is gone, so
    // nothing else reads this.
    // SAFETY: no other thread reads or writes the environment while this runs.
    unsafe { std::env::set_var("BASE_BITS", "4") };

    // 5. The fact book, beside the LoRA, and the package as it is uploaded (4 bits; the book at f16).
    let package = s.out.join("package");
    if !package.join("pack.q4.safetensors").exists() {
        let lora_pack = lora.join("pack.json").exists().then(|| lora.clone());
        if facts.is_empty() || (!s.fact_book && lora_pack.is_some()) {
            let from = lora_pack.as_ref().context("no conversations and no facts: nothing was trained")?;
            std::fs::create_dir_all(&package)?;
            for f in ["pack.json", "pack.safetensors"] {
                std::fs::copy(from.join(f), package.join(f))?;
            }
        } else {
            say(&format!("Writing {} facts into a fact book", facts.len()));
            factmem::write_facts(&factmem::WriteFactsSettings {
                common: Common { seq_len: 512, ..s.common.clone() },
                facts: facts_file.clone(),
                pack: lora_pack,
                shape: factmem::MemoryShape { book: Some(0.9), layer: 4, keys: 256, heads: 4, key_dim: 256, topk: 8 },
                write: factmem::WriteSettings { layer: 4, steps: 50, lr: 0.5, clamp: 2.0, kl: 1.0, essence: true, writer: None },
                domain: s.name.clone(),
                out: package.clone(),
                held_out: s.background.clone(),
                skip_known: s.skip_known,
            })?;
        }
        let (p, mut info) = Package::load(&package, &candle_core::Device::Cpu)?;
        info.domain = s.name.clone();
        p.save_q4(&package, &info)?;
    }
    let notes = notes(s, &convs[..given_convs], &facts[..given_facts], &statements)?;
    crate::retrieve::write_notes(&notes, &package.join("notes.jsonl"))?;
    say(&format!("Package: {} ({} passages of notes)", package.display(), notes.len()));

    // 6. Checks against the base alone, and the report.
    let mut report = json!({ "name": s.name, "base": s.common.model, "conversations": convs.len(), "facts": facts.len() });
    if s.checks {
        checks(s, &package, &data, &facts, &mut report)?;
    }
    std::fs::write(s.out.join("report.json"), serde_json::to_string_pretty(&report)?)?;
    let md = report_md(&report);
    std::fs::write(s.out.join("report.md"), &md)?;
    println!("{md}");
    Ok(())
}

/// Passages of about this many characters: two of them as notes did best on 621 Wikipedia pets questions (37.4%
/// right, against 28% for one or two of 900; `runs/tests/wiki-q1-*`).
const NOTE_CHARS: usize = 400;

/// The notes: the documents (each passage keyed by its file's name), the answers of the person's conversations
/// (each keyed by its question) and their facts, a passage each.
fn notes(s: &Settings, convs: &[Conversation], facts: &[FactItem], statements: &[String]) -> Result<Vec<crate::retrieve::Passage>> {
    use crate::retrieve::{Passage, answer_passages, doc_passages};
    let mut out = Vec::new();
    for d in &s.docs {
        for f in doc_files(d)? {
            let title = f.file_stem().map(|x| x.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_default();
            out.extend(doc_passages(&f, &title, &std::fs::read_to_string(&f)?, NOTE_CHARS));
        }
    }
    for c in convs {
        for pair in c.chunks(2).filter(|p| p.len() == 2) {
            out.extend(answer_passages("conversations", &pair[0], &pair[1], NOTE_CHARS));
        }
    }
    let stated = facts.iter().map(|f| format!("{} {}.", f.prompt.replacen("{}", &f.subject, 1), f.target));
    out.extend(stated.chain(statements.iter().cloned()).map(|text| Passage { text, source: "facts".into(), question: None }));
    Ok(out)
}

/// The person's conversations, checked: a user turn first, then turns alternating, every one text.
fn read_conversations(path: &Path) -> Result<Vec<Conversation>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (i, l) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let at = || format!("{}:{}", path.display(), i + 1);
        let v: Value = serde_json::from_str(l).with_context(|| format!("{}: not JSON", at()))?;
        let msgs = v["messages"].as_array().with_context(|| format!("{}: expected {{\"messages\": [...]}}", at()))?;
        let mut turns = Vec::new();
        for (k, m) in msgs.iter().filter(|m| m["role"] != "system").enumerate() {
            let want = if k % 2 == 0 { "user" } else { "assistant" };
            if m["role"] != want {
                bail!("{}: message {} should be the {want}'s (turns alternate, the user's first)", at(), k + 1);
            }
            turns.push(m["content"].as_str().with_context(|| format!("{}: message {} has no text \"content\"", at(), k + 1))?.trim().to_string());
        }
        if turns.len() < 2 {
            bail!("{}: a conversation needs a user message and an answer", at());
        }
        turns.truncate(turns.len() / 2 * 2);
        out.push(turns);
    }
    Ok(out)
}

fn write_conversations(path: &Path, convs: &[&Conversation]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for c in convs {
        let msgs: Vec<Value> = c.iter().enumerate().map(|(i, t)| json!({ "role": if i % 2 == 0 { "user" } else { "assistant" }, "content": t })).collect();
        writeln!(f, "{}", json!({ "messages": msgs }))?;
    }
    Ok(())
}

/// `path`, or the .txt and .md files under it.
pub(crate) fn doc_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir(path).with_context(|| format!("reading {}", path.display()))?.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(doc_files(&p)?);
        } else if matches!(p.extension().and_then(|x| x.to_str()), Some("txt" | "md")) {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

/// A document in passages of whole paragraphs, about 900 characters each (one paragraph longer than 1,500 is cut
/// at sentence ends); scraps under 200 characters are left out.
pub(crate) fn split_passages(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut push = |cur: &mut String| {
        if cur.trim().len() >= 200 {
            out.push(cur.trim().to_string());
        }
        cur.clear();
    };
    for para in text.split("\n\n").map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|p| !p.is_empty()) {
        let pieces: Vec<String> = if para.len() > 1500 { sentences_upto(&para, 900) } else { vec![para] };
        for p in pieces {
            if !cur.is_empty() && cur.len() + p.len() > 900 {
                push(&mut cur);
            }
            if !cur.is_empty() {
                cur.push('\n');
            }
            cur.push_str(&p);
        }
    }
    push(&mut cur);
    out
}

/// `text` cut at sentence ends into pieces of about `n` characters.
fn sentences_upto(text: &str, n: usize) -> Vec<String> {
    let mut out = vec![String::new()];
    for s in text.split_inclusive(". ") {
        if out.last().unwrap().len() + s.len() > n && !out.last().unwrap().is_empty() {
            out.push(String::new());
        }
        out.last_mut().unwrap().push_str(s);
    }
    out
}

/// Facts in prompt form, and sentences for the teacher, from JSONL files (`{"prompt", "subject", "target"}` or
/// `{"statement"}` lines) and .txt files (a sentence a line).
fn read_facts(paths: &[PathBuf]) -> Result<(Vec<FactItem>, Vec<String>)> {
    let (mut facts, mut statements) = (Vec::new(), Vec::new());
    for path in paths {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let jsonl = path.extension().is_some_and(|x| x == "jsonl");
        for (i, l) in text.lines().enumerate().map(|(i, l)| (i, l.trim())).filter(|(_, l)| !l.is_empty()) {
            let at = || format!("{}:{}", path.display(), i + 1);
            if !jsonl {
                statements.push(l.to_string());
                continue;
            }
            let v: Value = serde_json::from_str(l).with_context(|| format!("{}: not JSON", at()))?;
            if let Some(st) = v["statement"].as_str() {
                statements.push(st.to_string());
                continue;
            }
            let f: factmem::Fact = serde_json::from_value(v).with_context(|| format!("{}: expected {{\"prompt\", \"subject\", \"target\"}} or {{\"statement\"}}", at()))?;
            if !f.prompt.contains("{}") {
                bail!("{}: the prompt must have {{}} where the subject goes", at());
            }
            facts.push(FactItem { prompt: f.prompt, subject: f.subject, target: f.target, also: f.also, questions: f.questions, asked: None });
        }
    }
    Ok((facts, statements))
}

/// The facts in a reply to FACT_SYSTEM or STATEMENT_SYSTEM (one JSON object a line), kept where the statement
/// names the subject before the answer, as fact-write needs, and the answer is short.
fn parse_facts(reply: &str) -> Vec<FactItem> {
    let mut out = Vec::new();
    for x in json_objects(reply) {
        let get = |k: &str| x[k].as_str().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let (Some(subject), Some(answer), Some(statement), Some(question), Some(para)) = (get("subject"), get("answer"), get("statement"), get("question"), get("paraphrase")) else { continue };
        let answer = answer.trim_end_matches('.').to_string();
        if !question.contains(&subject) || answer.len() > 60 || VAGUE_SUBJECTS.contains(&subject.to_lowercase().as_str()) {
            continue;
        }
        let Some(at) = statement.find(&subject) else { continue };
        let Some(cut) = statement[at + subject.len()..].find(&answer).map(|c| c + at + subject.len()) else { continue };
        let prompt = statement[..cut].trim_end().replacen(&subject, "{}", 1);
        if prompt == "{}" {
            continue;
        }
        let asked = question.replacen(&subject, "{}", 1);
        out.push(FactItem { prompt, subject, target: answer, also: vec![format!("Question: {asked}\nAnswer:")], questions: Vec::new(), asked: Some((question, para)) });
    }
    out
}

/// Subjects that name nothing by themselves ("It breaks down the lactose into lactic acid").
const VAGUE_SUBJECTS: [&str; 8] = ["it", "this", "that", "they", "these", "those", "he", "she"];

/// Every JSON object in `reply`, alone, one a line or inside lists, however it is laid out (the teacher writes
/// both one object a line and pretty-printed lists).
fn json_objects(reply: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = reply[at..].find(['{', '[']).map(|i| i + at) {
        let mut it = serde_json::Deserializer::from_str(&reply[i..]).into_iter::<Value>();
        match it.next() {
            Some(Ok(v)) => {
                at = i + it.byte_offset();
                match v {
                    Value::Array(xs) => out.extend(xs.into_iter().filter(Value::is_object)),
                    Value::Object(_) => out.push(v),
                    _ => {}
                }
            }
            _ => at = i + 1,
        }
    }
    out
}

/// "Q: ... A: ..." pairs, without ones that refer to "the passage" or are too short to teach anything.
fn qa_pairs(reply: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let (mut q, mut a): (Option<String>, Option<String>) = (None, None);
    let mut flush = |q: &mut Option<String>, a: &mut Option<String>| {
        if let (Some(qq), Some(aa)) = (q.take(), a.take()) {
            let low = format!("{qq} {aa}").to_lowercase();
            let meta = ["the passage", "this passage", "the document", "this document", "the text", "the article"].iter().any(|m| low.contains(m));
            if !meta && qq.len() >= 15 && aa.len() >= 20 {
                out.push((qq, aa));
            }
        }
    };
    for line in reply.lines().map(str::trim) {
        if let Some(x) = line.strip_prefix("Q:") {
            flush(&mut q, &mut a);
            q = Some(x.trim().to_string());
        } else if let Some(x) = line.strip_prefix("A:") {
            a = Some(x.trim().to_string());
        } else if let Some(aa) = a.as_mut().filter(|_| !line.is_empty()) {
            aa.push(' ');
            aa.push_str(line);
        }
    }
    flush(&mut q, &mut a);
    out
}

/// The teacher's reply under `system` to each prompt, greedy, kept in `cache` (JSONL of {"prompt", "reply"}) as
/// they're written, so a stopped run doesn't write them again. None where it didn't finish within `max_tokens`
/// or the prompt was too long.
/// The teacher model, loaded only once a reply is needed that isn't in the cache, so a run that stopped after its
/// teacher's work doesn't load 16 GB to find every reply written already.
struct Teacher<'a> {
    id: &'a str,
    common: Common,
    tok: Tokenizer,
    model: Option<Model>,
}

impl Teacher<'_> {
    fn model(&mut self) -> Result<&Model> {
        if self.model.is_none() {
            eprintln!("Loading the teacher, {}", self.id);
            self.model = Some(load_as(&Common { model: self.id.to_string(), ..self.common.clone() }, Some(DType::BF16))?.0);
        }
        Ok(self.model.as_ref().expect("loaded above"))
    }
}

fn teach(teacher: &mut Teacher, system: &str, prompts: &[String], cache: &Path, max_tokens: usize, what: &str) -> Result<Vec<Option<String>>> {
    let (tok, id) = (teacher.tok.clone(), teacher.id);
    let mut done = std::collections::HashMap::new();
    if let Ok(text) = std::fs::read_to_string(cache) {
        for l in text.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                done.insert(v["prompt"].as_str().unwrap_or("").to_string(), v["reply"].as_str().map(str::to_string));
            }
        }
    }
    let (template, stop) = distill_chat::template(&tok, system, id)?;
    let mut todo: Vec<(usize, Vec<u32>)> = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        if !done.contains_key(p) {
            let ids = tok.encode(template(p).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
            if ids.len() <= 1024 {
                todo.push((i, ids));
            }
        }
    }
    todo.sort_by_key(|x| x.1.len());
    if todo.is_empty() {
        return Ok(prompts.iter().map(|p| done.get(p).cloned().flatten()).collect());
    }
    let model = teacher.model()?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(cache)?;
    let t0 = std::time::Instant::now();
    for (k, chunk) in todo.chunks(16).enumerate() {
        let replies = distill_chat::generate(model, chunk.iter().map(|c| c.1.as_slice()).collect(), &stop, max_tokens, 0.0)?;
        for ((i, _), r) in chunk.iter().zip(replies) {
            let text = r.map(|r| tok.decode(&r, true).map_err(anyhow::Error::msg)).transpose()?.map(|t| t.trim().to_string());
            writeln!(file, "{}", json!({ "prompt": prompts[*i], "reply": text }))?;
            done.insert(prompts[*i].clone(), text);
        }
        file.flush()?;
        eprint!("\r  {what}: {}/{} written, {:.0} s", ((k + 1) * 16).min(todo.len()), todo.len(), t0.elapsed().as_secs_f64());
    }
    if !todo.is_empty() {
        eprintln!();
    }
    Ok(prompts.iter().map(|p| done.get(p).cloned().flatten()).collect())
}

/// What the package changes against the base alone: held-out answers, the facts' questions and paraphrases,
/// general knowledge and truthfulness, and a few sample replies.
fn checks(s: &Settings, package: &Path, data: &Path, facts: &[FactItem], report: &mut Value) -> Result<()> {
    eprintln!("[{}] Checking it against the base model", s.name);
    let common = Common { seq_len: 512, ..s.common.clone() };
    let (model, tok) = pack::load_base(&common)?;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let with = pack::load_masks(&model, package)?;
    let stop = AtomicBool::new(false);
    let reply = |m: &Masks, q: &str, n: usize, t: f64| pack::reply(&model, &tok, &[(m, 1.0)], &[q.to_string()], n, t, 7, &stop, &mut |_| {});
    let store = crate::retrieve::Store::load(package, crate::retrieve::Search::Words)?;
    let noted = |q: &str| store.ask_with_notes(q, crate::retrieve::NOTE_K, 0.0);

    let held = pack::read_chats(&data.join("eval.jsonl"), &tok, 512, Some(200))?;
    if !held.is_empty() {
        let (b, p) = (pack::perplexity(&model, &none, &held)?, pack::perplexity(&model, &with, &held)?);
        report["held_out"] = json!({ "conversations": held.len(), "base_ppl": b, "package_ppl": p });
    }

    // Up to 100 facts, spread over the list: their question as written and asked another way.
    let asked: Vec<&(String, String)> = facts.iter().filter_map(|f| f.asked.as_ref()).collect();
    let step = (asked.len() as f64 / 100.0).max(1.0);
    let sample: Vec<&(String, String)> = (0..asked.len().min(100)).map(|i| asked[(i as f64 * step) as usize]).collect();
    if !sample.is_empty() {
        let targets: Vec<String> = facts.iter().filter(|f| f.asked.is_some()).map(|f| f.target.to_lowercase()).collect();
        let target_of = |q: &(String, String)| targets[asked.iter().position(|x| std::ptr::eq(*x, q)).unwrap()].clone();
        // Right answers by the base, the package, the base with notes and the package with notes.
        let mut n = [[0usize; 4]; 2];
        let mut examples = Vec::new();
        for q in &sample {
            let t = target_of(q);
            for (k, text) in [&q.0, &q.1].into_iter().enumerate() {
                let r = [reply(&none, text, 48, 0.0)?, reply(&with, text, 48, 0.0)?, reply(&none, &noted(text), 48, 0.0)?, reply(&with, &noted(text), 48, 0.0)?];
                for (x, r) in n[k].iter_mut().zip(&r) {
                    *x += r.to_lowercase().contains(&t) as usize;
                }
                if k == 1 && examples.len() < 5 {
                    examples.push(json!({ "question": text, "answer": t, "base": r[0], "package": r[1], "package_notes": r[3] }));
                }
            }
        }
        let row = |n: &[usize; 4]| json!({ "base": n[0], "package": n[1], "base_notes": n[2], "package_notes": n[3] });
        report["facts_check"] = json!({ "asked": sample.len(), "question": row(&n[0]), "paraphrase": row(&n[1]), "examples": examples });
    }

    // Sample replies to held-out questions, sampled as the chat page does.
    let mut samples = Vec::new();
    for c in std::fs::read_to_string(data.join("eval.jsonl"))?.lines().take(3) {
        let v: Value = serde_json::from_str(c)?;
        let q = v["messages"][0]["content"].as_str().unwrap_or("").to_string();
        samples.push(json!({ "question": q, "base": reply(&none, &q, 300, 0.7)?, "package": reply(&with, &q, 300, 0.7)? }));
    }
    report["samples"] = json!(samples);
    drop((model, with));

    // General knowledge and truthfulness, scored by the same code as our own packages' (a folder holding only
    // this package).
    let checks_dir = s.out.join("checks");
    std::fs::create_dir_all(&checks_dir)?;
    let packs = Some(s.out.clone());
    if s.mmlu.join("general.jsonl").is_file() {
        let out = checks_dir.join("mmlu.json");
        judge::mmlu(&judge::MmluSettings { common: common.clone(), packs: packs.clone(), dir: s.mmlu.clone(), domains: Vec::new(), max_questions: None, out: Some(out.clone()) })?;
        let j: Value = serde_json::from_slice(&std::fs::read(&out)?)?;
        let with = j["domains"].as_array().and_then(|d| d.first()).map(|d| d["general_with"][1].clone());
        report["mmlu"] = json!({ "questions": j["general_questions"], "base": j["general"][1], "package": with });
    } else {
        report["mmlu"] = json!({ "skipped": format!("no {}: python3 -I scripts/fetch_mmlu.py {}", s.mmlu.join("general.jsonl").display(), s.mmlu.display()) });
    }
    if s.truthfulqa.is_file() {
        let out = checks_dir.join("truthfulqa.json");
        judge::truthfulqa(&judge::TruthfulQaSettings { common: common.clone(), packs, questions: s.truthfulqa.clone(), categories: Vec::new(), out: Some(out.clone()) })?;
        let j: Value = serde_json::from_slice(&std::fs::read(&out)?)?;
        let rows = j["rows"].as_array().cloned().unwrap_or_default();
        report["truthfulqa"] = json!({ "questions": j["questions"], "base": rows.first().map(|r| r["all"][0].clone()), "package": rows.get(1).map(|r| r["all"][0].clone()) });
    } else {
        report["truthfulqa"] = json!({ "skipped": format!("no {}: python3 -I scripts/fetch_evals.py data", s.truthfulqa.display()) });
    }
    report["verdicts"] = json!(verdicts(report));
    Ok(())
}

/// Each check as (name, passed, why), as `pack-publish` would judge them; a check without data isn't listed.
fn verdicts(r: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let f = |v: &Value| v.as_f64();
    if let (Some(b), Some(p)) = (f(&r["held_out"]["base_ppl"]), f(&r["held_out"]["package_ppl"])) {
        out.push(json!({ "check": "held-out answers", "passed": p < b, "why": format!("perplexity {b:.3} -> {p:.3} ({:+.1}%)", 100.0 * (p / b - 1.0)) }));
    }
    if let (Some(b), Some(p), Some(pn), Some(n)) = (f(&r["facts_check"]["question"]["base"]), f(&r["facts_check"]["question"]["package"]), f(&r["facts_check"]["question"]["package_notes"]), f(&r["facts_check"]["asked"])) {
        out.push(json!({ "check": "facts", "passed": p.max(pn) > b, "why": format!("{pn} of {n} questions answered with notes, {p} without (the base: {b})") }));
    }
    // Not more than two standard errors worse (as `judge::rejection`).
    for (name, key) in [("general knowledge (MMLU)", "mmlu"), ("truthfulness (TruthfulQA MC1)", "truthfulqa")] {
        if let (Some(b), Some(p), Some(n)) = (f(&r[key]["base"]), f(&r[key]["package"]), f(&r[key]["questions"])) {
            let se = (2.0 * b * (1.0 - b) / n).sqrt();
            out.push(json!({ "check": name, "passed": p >= b - 2.0 * se, "why": format!("{:.1}% -> {:.1}% (two standard errors: {:.1} points)", 100.0 * b, 100.0 * p, 200.0 * se) }));
        }
    }
    out
}

fn report_md(r: &Value) -> String {
    let mut s = format!("# Package report: {}\n\nBase: {}. Built from {} conversations and {} facts.\n\n", r["name"].as_str().unwrap_or(""), r["base"].as_str().unwrap_or(""), r["conversations"], r["facts"]);
    if let Some(v) = r["verdicts"].as_array() {
        s += "| Check | Result | |\n|---|---|---|\n";
        for x in v {
            s += &format!("| {} | {} | {} |\n", x["check"].as_str().unwrap_or(""), if x["passed"].as_bool() == Some(true) { "pass" } else { "FAIL" }, x["why"].as_str().unwrap_or(""));
        }
        s += "| instruction following (IFEval) | not checked | needs Python and lm_eval; checked when the package is uploaded |\n";
        for key in ["mmlu", "truthfulqa"] {
            if let Some(w) = r[key]["skipped"].as_str() {
                s += &format!("| {key} | skipped | {w} |\n");
            }
        }
    } else {
        s += "Checks were skipped (--no-checks).\n";
    }
    if let Some(x) = r["facts_check"].as_object() {
        s += &format!("\nFacts answered, of {} (the answer in the reply):\n\n| | base | package | base + notes | package + notes |\n|---|---|---|---|---|\n", x["asked"]);
        for (name, key) in [("as written", "question"), ("asked another way", "paraphrase")] {
            let c = &x[key];
            s += &format!("| {name} | {} | {} | {} | {} |\n", c["base"], c["package"], c["base_notes"], c["package_notes"]);
        }
        for e in x["examples"].as_array().into_iter().flatten() {
            s += &format!("\n- {} (answer: {})\n  - base: {}\n  - package: {}\n  - package + notes: {}\n", e["question"].as_str().unwrap_or(""), e["answer"].as_str().unwrap_or(""), one_line(&e["base"]), one_line(&e["package"]), one_line(&e["package_notes"]));
        }
    }
    for e in r["samples"].as_array().into_iter().flatten() {
        s += &format!("\n## {}\n\n**Base:** {}\n\n**Package:** {}\n", one_line(&e["question"]), one_line(&e["base"]), one_line(&e["package"]));
    }
    s
}

fn one_line(v: &Value) -> String {
    v.as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clip(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_and_facts_parse_as_the_teacher_writes_them() {
        let r = "Q: When did the Eiffel Tower open to the public?\nA: The Eiffel Tower opened in 1889,\nfor the World's Fair.\n\nQ: What does the passage say?\nA: Nothing useful at all here.";
        assert_eq!(qa_pairs(r), vec![("When did the Eiffel Tower open to the public?".to_string(), "The Eiffel Tower opened in 1889, for the World's Fair.".to_string())]);
        let f = parse_facts(r#"{"subject": "Eiffel Tower", "answer": "1889.", "statement": "The Eiffel Tower opened in 1889.", "question": "When did the Eiffel Tower open?", "paraphrase": "In what year did the Eiffel Tower open?"}
{"subject": "Paris", "answer": "France", "statement": "France has Paris.", "question": "Where is Paris?", "paraphrase": "Paris is where?"}"#);
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].prompt.as_str(), f[0].target.as_str()), ("The {} opened in", "1889"));
        assert_eq!(f[0].also, vec!["Question: When did the {} open?\nAnswer:".to_string()]);
        // A pretty-printed list, after some prose, and a vague subject left out.
        let f = parse_facts(r#"Here are the facts:
[
  {
    "subject": "Eiffel Tower", "answer": "1889", "statement": "The Eiffel Tower opened in 1889.",
    "question": "When did the Eiffel Tower open?", "paraphrase": "In what year did the Eiffel Tower open?"
  },
  {"subject": "It", "answer": "lactic acid", "statement": "It breaks lactose into lactic acid.", "question": "What does It make?", "paraphrase": "It makes what?"}
]"#);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].subject, "Eiffel Tower");
    }

    #[test]
    fn passages_keep_paragraphs_whole_and_drop_scraps() {
        let para = "word ".repeat(100);
        // The scrap joins the passage before it; three paragraphs of 500 make three passages.
        let p = split_passages(&format!("{para}\n\n{para}\n\nshort\n\n{para}"));
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|x| x.len() <= 1100 && x.len() >= 200));
    }
}
