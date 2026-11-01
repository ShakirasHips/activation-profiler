//! Notes for the model: passages looked up by meaning and put in front of the question, so a small model copies a
//! fact from text in front of it instead of recalling it (which it does badly). By hand, a Wikipedia passage
//! took the 360M from 0 of 10 to 2 of 3 right on how a Roth IRA is taxed, and the base alone from "you can
//! definitely give your dog grapes" (5 of 5) to "no, it's not safe" (3 of 3).
//!
//! A store (`retrieve-build`) is passages of the teacher's answers (each kept with the question it answered) and of
//! documents such as Wikipedia articles (`scripts/fetch_wiki.py`), embedded with the router's own embedder, so a
//! question's vector is the one the router already works out. `search` scores them by cosine; `with_notes` gives
//! the best ones after the question, as text to answer from.
//!
//! Passages can also be found by their words (BM25, `Search::Words`) or by both, the two rankings fused
//! (`Search::Both`): potion embeds a question of names weakly, while a passage that shares its rare words is
//! usually the one with the answer.
//!
//! The store is `store.json` (the embedder and how passages were keyed), `passages.jsonl` and `vectors.safetensors`
//! (`vectors`, f16 `[n, dims]`). A package's notes (`notes.jsonl`, `make-package`) are passages alone, searched
//! by words, so the page needs no embedder for them.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::router::{Embedder, Router};

/// Passages given as notes: two of about 400 characters did best on the Wikipedia pets questions.
pub const NOTE_K: usize = 2;

#[derive(Serialize, Deserialize, Clone)]
pub struct Passage {
    pub text: String,
    /// The file it came from, and for a document its title.
    pub source: String,
    /// For a passage of an answer, the question it answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct StoreFile {
    embedder: PathBuf,
    tokenizer: String,
    dims: usize,
    /// What each passage's vector is of: "context" (its question or title, then the passage) or "text" (the
    /// passage alone).
    key: String,
    count: usize,
}

pub struct Store {
    pub passages: Vec<Passage>,
    vecs: Vec<f32>,
    dims: usize,
    /// None for a package's notes, which are searched by words only.
    pub embedder: Option<Embedder>,
    search: Search,
    words: Bm25,
    /// Searching by words, also leave out passages whose meaning (the embedder's cosine to the query) is under this.
    min_cos: f32,
}

/// How a store finds passages: by the embedder's cosine, by shared words (BM25), or both (reciprocal rank fusion).
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Search {
    Embed,
    Words,
    Both,
}

/// BM25 over each passage's key text (k1 1.2, b 0.75): a word's weight is ln(1 + (N − n + 0.5) / (n + 0.5)) for
/// the n passages of N that have it.
struct Bm25 {
    /// Each passage's words and how often, and its length in words.
    docs: Vec<(std::collections::HashMap<String, f32>, f32)>,
    idf: std::collections::HashMap<String, f32>,
    avg_len: f32,
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// Words a question's notes aren't found by: question words, pronouns, auxiliaries and chat filler. Encyclopedia
/// text rarely has them, so they weigh heavily: "what temperature should chicken be cooked to" found a barbecue
/// passage by "what", "should" and "be". `front-end/chat/notes.js` has the same list.
const STOP: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "if", "so", "of", "to", "in", "on", "at", "by", "for", "from", "with",
    "about", "into", "over", "under", "as", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does",
    "did", "doing", "done", "have", "has", "had", "having", "can", "could", "should", "would", "will", "shall",
    "may", "might", "must", "i", "me", "my", "mine", "we", "us", "our", "you", "your", "yours", "he", "him", "his",
    "she", "her", "they", "them", "their", "it", "its", "this", "that", "these", "those", "there", "here", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "whats", "hows", "wheres", "not", "no", "yes",
    "any", "some", "all", "each", "every", "more", "most", "much", "many", "lot", "lots", "very", "really", "just",
    "also", "too", "only", "then", "than", "get", "got", "make", "made", "go", "going", "want", "need", "know",
    "tell", "give", "take", "let", "help", "please", "thanks", "thank", "anyone", "someone", "something",
    "anything", "way", "ways", "best", "good", "better", "tips", "tip", "idea", "ideas", "thing", "things", "kind",
    "sort", "like", "im", "ive", "id", "dont", "doesnt", "cant", "isnt", "arent", "wont",
];

/// A query's distinct words that say something (not in `STOP`).
fn content_words(text: &str) -> Vec<String> {
    let mut q: Vec<String> = words(text).into_iter().filter(|w| !STOP.contains(&w.as_str())).collect();
    q.sort();
    q.dedup();
    q
}

impl Bm25 {
    fn new<'a>(texts: impl Iterator<Item = &'a str>) -> Self {
        let mut docs = Vec::new();
        let mut df: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
        for t in texts {
            let w = words(t);
            let mut tf: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
            for x in &w {
                *tf.entry(x.clone()).or_default() += 1.0;
            }
            for x in tf.keys() {
                *df.entry(x.clone()).or_default() += 1.0;
            }
            docs.push((tf, w.len() as f32));
        }
        let n = docs.len() as f32;
        let avg_len = docs.iter().map(|d| d.1).sum::<f32>() / n.max(1.0);
        let idf = df.into_iter().map(|(w, d)| (w, (1.0 + (n - d + 0.5) / (d + 0.5)).ln())).collect();
        Self { docs, idf, avg_len }
    }

    /// How much of `query` passage `i` covers: the summed weight of the query's content words it has, over the
    /// query's (a word no passage has counts at the highest weight), and how many of them it has. A long post covers
    /// little of any passage, a short question about something named in one covers most of it.
    fn cover(&self, query: &str, i: usize) -> (f32, usize) {
        let q = content_words(query);
        let n = self.docs.len() as f32;
        let unseen = (1.0 + (n + 0.5) / 0.5).ln();
        let (mut has, mut all, mut hits) = (0.0, 0.0, 0);
        for w in &q {
            let idf = self.idf.get(w).copied().unwrap_or(unseen);
            all += idf;
            if self.docs[i].0.contains_key(w) {
                has += idf;
                hits += 1;
            }
        }
        (if all > 0.0 { has / all } else { 0.0 }, hits)
    }

    /// Whether passage `i` is given as a note for `query` at least cover `min`: it covers that share of the
    /// query's content words and has at least two of them (all of them, if the query has fewer). With every word
    /// counted, 47% of short typed questions got notes and a fifth of those helped.
    fn passes(&self, query: &str, i: usize, min: f32) -> bool {
        let n = content_words(query).len();
        let (cover, hits) = self.cover(query, i);
        n > 0 && cover >= min && hits >= n.min(2)
    }

    fn scores(&self, query: &str) -> Vec<f32> {
        let q = content_words(query);
        self.docs.iter().map(|(tf, len)| {
            q.iter().filter_map(|w| Some((tf.get(w)?, self.idf.get(w)?))).map(|(&f, &idf)| idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len / self.avg_len))).sum()
        }).collect()
    }
}

pub struct BuildSettings {
    /// The router whose embedder the store uses (its folder, with router.json).
    pub router: PathBuf,
    /// Conversations (JSONL, `{"messages": [...]}`): each first user turn's answer, in passages.
    pub qa: Vec<PathBuf>,
    /// Documents: .txt/.md files or folders of them, the first line the title.
    pub docs: Vec<PathBuf>,
    pub key: String,
    /// Passages of whole sentences up to about this many characters; 0: whole paragraphs to about 900
    /// (`maker::split_passages`).
    pub chars: usize,
    /// Write only `notes.jsonl` into `out` (a package's notes, searched by words), without vectors.
    pub notes_only: bool,
    pub out: PathBuf,
}

pub fn build(s: &BuildSettings) -> Result<()> {
    if !matches!(s.key.as_str(), "context" | "text") {
        bail!("--key {}: context or text", s.key);
    }
    let router = Router::load(&s.router)?;
    let mut passages = Vec::new();
    for path in &s.qa {
        let before = passages.len();
        for line in std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let msgs = v["messages"].as_array().context("a conversation without messages")?;
            let (Some(q), Some(a)) = (msgs.first(), msgs.get(1)) else { continue };
            if q["role"] != "user" || a["role"] != "assistant" {
                continue;
            }
            let (q, a) = (q["content"].as_str().unwrap_or("").trim(), a["content"].as_str().unwrap_or(""));
            for text in split(a, s.chars) {
                passages.push(Passage { text, source: path.display().to_string(), question: Some(q.to_string()) });
            }
        }
        eprintln!("{}: {} passages", path.display(), passages.len() - before);
    }
    for path in &s.docs {
        let before = passages.len();
        for f in crate::maker::doc_files(path)? {
            let text = std::fs::read_to_string(&f)?;
            let (title, body) = text.split_once('\n').unwrap_or(("", &text));
            passages.extend(doc_passages(&f, title, body, s.chars));
        }
        eprintln!("{}: {} passages", path.display(), passages.len() - before);
    }
    if passages.is_empty() {
        bail!("no passages: give --qa or --docs");
    }
    if s.notes_only {
        std::fs::create_dir_all(&s.out)?;
        write_notes(&passages, &s.out.join("notes.jsonl"))?;
        let chars: usize = passages.iter().map(|p| p.text.len()).sum();
        eprintln!("{} passages ({:.1} MB of text) -> {}", passages.len(), chars as f64 / 1e6, s.out.join("notes.jsonl").display());
        return Ok(());
    }
    let dims = router.embedder.dims;
    let mut vecs = Vec::with_capacity(passages.len() * dims);
    for p in &passages {
        vecs.extend(router.embedder.embed(&key_text(p, &s.key)));
    }
    std::fs::create_dir_all(&s.out)?;
    let lines: String = passages.iter().map(|p| serde_json::to_string(p).unwrap() + "\n").collect();
    std::fs::write(s.out.join("passages.jsonl"), lines)?;
    let t = Tensor::from_slice(&vecs, (passages.len(), dims), &Device::Cpu)?.to_dtype(DType::F16)?;
    candle_core::safetensors::save(&[("vectors", t)].into_iter().collect(), s.out.join("vectors.safetensors"))?;
    let file = StoreFile {
        embedder: std::path::absolute(s.router.join(&router.settings.embedder))?,
        tokenizer: router.settings.tokenizer.clone(),
        dims,
        key: s.key.clone(),
        count: passages.len(),
    };
    std::fs::write(s.out.join("store.json"), serde_json::to_string_pretty(&file)?)?;
    let chars: usize = passages.iter().map(|p| p.text.len()).sum();
    eprintln!("{} passages ({:.1} MB of text, {:.1} MB of vectors) -> {}", passages.len(), chars as f64 / 1e6, (passages.len() * dims * 2) as f64 / 1e6, s.out.display());
    Ok(())
}

/// A document's passages, its title kept in their source (`key_text` puts it in front of each).
pub fn doc_passages(file: &Path, title: &str, body: &str, chars: usize) -> Vec<Passage> {
    split(body, chars).into_iter().map(|p| Passage { text: p, source: format!("{}: {}", file.display(), title.trim()), question: None }).collect()
}

/// A conversation's first answer in passages, each with the question it answered.
pub fn answer_passages(source: &str, question: &str, answer: &str, chars: usize) -> Vec<Passage> {
    split(answer, chars).into_iter().map(|text| Passage { text, source: source.to_string(), question: Some(question.to_string()) }).collect()
}

/// Passages as a package's `notes.jsonl`.
pub fn write_notes(passages: &[Passage], path: &Path) -> Result<()> {
    let lines: String = passages.iter().map(|p| serde_json::to_string(p).unwrap() + "\n").collect();
    Ok(std::fs::write(path, lines)?)
}

fn split(text: &str, chars: usize) -> Vec<String> {
    if chars == 0 { crate::maker::split_passages(text) } else { sentences(text, chars) }
}

/// `text` in passages of whole sentences up to about `chars` characters (a longer sentence is a passage of its
/// own), never across paragraphs or list items, so a passage is about one thing. Headings (short lines that don't
/// end a sentence) and scraps under 20 characters are left out.
fn sentences(text: &str, chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    for para in text.split('\n').map(str::trim).filter(|p| !p.is_empty()) {
        let mut cur = String::new();
        for sentence in sentence_ends(para) {
            if !cur.is_empty() && cur.len() + sentence.len() + 1 > chars {
                out.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(sentence);
        }
        out.push(cur);
    }
    out.retain(|p| p.len() >= 20 && (p.len() >= 60 || p.ends_with(['.', '!', '?'])));
    out
}

/// A paragraph's sentences: cut after ".", "!" or "?" followed by a space, so "101.5" and a list's "1." aren't
/// cut (a list item is a paragraph of its own).
fn sentence_ends(para: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let b = para.as_bytes();
    for i in 1..b.len() {
        if b[i] == b' ' && matches!(b[i - 1], b'.' | b'!' | b'?') && !(i >= 2 && b[i - 2].is_ascii_digit() && start + 3 >= i) {
            out.push(para[start..i].trim());
            start = i + 1;
        }
    }
    out.push(para[start..].trim());
    out.retain(|x| !x.is_empty());
    out
}

/// The text a passage is embedded by.
fn key_text(p: &Passage, key: &str) -> String {
    match (key, &p.question) {
        ("context", Some(q)) => format!("{q}\n{}", p.text),
        // A document passage's source ends with its title.
        ("context", None) => format!("{}\n{}", p.source.split_once(": ").map_or("", |x| x.1), p.text),
        _ => p.text.clone(),
    }
}

impl Store {
    /// A store folder (`retrieve-build`), or a package with `notes.jsonl` (searched by words, whatever `search`).
    pub fn load(dir: &Path, search: Search) -> Result<Self> {
        if !dir.join("store.json").exists() && dir.join("notes.jsonl").exists() {
            let passages: Vec<Passage> = std::fs::read_to_string(dir.join("notes.jsonl"))?.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
            return Ok(Self::words_only(passages));
        }
        let f: StoreFile = serde_json::from_slice(&std::fs::read(dir.join("store.json")).with_context(|| format!("no store in {}: run `retrieve-build`", dir.display()))?)?;
        let passages: Vec<Passage> = std::fs::read_to_string(dir.join("passages.jsonl"))?.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
        let t = candle_core::safetensors::load(dir.join("vectors.safetensors"), &Device::Cpu)?;
        let vecs = t.get("vectors").context("vectors.safetensors has no vectors")?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let embedder = Embedder::load_packed(&f.embedder, &f.tokenizer)?;
        if embedder.dims != f.dims || vecs.len() != passages.len() * f.dims {
            bail!("{} doesn't match its embedder {}", dir.display(), f.embedder.display());
        }
        let words = Bm25::new(passages.iter().map(|p| key_text(p, &f.key)).collect::<Vec<_>>().iter().map(String::as_str));
        Ok(Self { passages, vecs, dims: f.dims, embedder: Some(embedder), search, words, min_cos: 0.0 })
    }

    /// Passages searched by their words (each keyed by its question or title, then itself).
    pub fn words_only(passages: Vec<Passage>) -> Self {
        let words = Bm25::new(passages.iter().map(|p| key_text(p, "context")).collect::<Vec<_>>().iter().map(String::as_str));
        Self { passages, vecs: Vec::new(), dims: 0, embedder: None, search: Search::Words, words, min_cos: 0.0 }
    }

    /// Words find the passages, then the embedder checks their meaning: a passage whose cosine to the query is under
    /// `min_cos` is left out. On word-search notes for the Wikipedia pets questions and for long advice posts, the
    /// cosine alone told a note holding the answer from one that doesn't with an AUC of 0.79 (covering the
    /// question's rare words: 0.89).
    pub fn check_meaning(mut self, embedder: Embedder, min_cos: f32) -> Self {
        self.embedder = Some(embedder);
        self.min_cos = min_cos;
        self
    }

    /// The `k` best passages for `query`, best first, with their scores: by embedding, cosines, leaving out any
    /// under `min`; by words, BM25 scores, leaving out passages covering less than `min` of the query
    /// (`Bm25::cover`); by both, each passage's reciprocal rank fusion score, 1 / (60 + rank)
    /// summed over both rankings, leaving out passages whose cosine is under `min` and that share no word.
    pub fn search(&self, query: &str, k: usize, min: f32) -> Vec<(usize, f32)> {
        let ranked = |scores: Vec<f32>| {
            let mut s: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            s.sort_by(|a, b| b.1.total_cmp(&a.1));
            s
        };
        let cosines = || {
            let q = self.embedder.as_ref().expect("searching by embedding needs an embedder").embed(query);
            self.vecs.chunks(self.dims).map(|v| v.iter().zip(&q).map(|(a, b)| a * b).sum()).collect::<Vec<f32>>()
        };
        let search = if self.embedder.is_some() && self.vecs.len() > 0 { self.search } else { Search::Words };
        let mut out = match search {
            Search::Embed => ranked(cosines()).into_iter().filter(|&(_, s)| s >= min).collect(),
            Search::Words => {
                let found = ranked(self.words.scores(query)).into_iter().filter(|&(i, s)| s > 0.0 && (min <= 0.0 || self.words.passes(query, i, min)));
                match self.embedder.as_ref().filter(|_| self.min_cos > 0.0) {
                    Some(e) => {
                        let q = e.embed(query);
                        found.filter(|&(i, _)| cosine(&q, &e.embed(&self.passages[i].text)) >= self.min_cos).take(k).collect()
                    }
                    None => found.collect(),
                }
            }
            Search::Both => {
                let (cos, bm) = (cosines(), self.words.scores(query));
                let mut fused = vec![0f32; cos.len()];
                for r in [ranked(cos.clone()), ranked(bm.clone())] {
                    for (rank, (i, _)) in r.into_iter().enumerate() {
                        fused[i] += 1.0 / (60.0 + rank as f32);
                    }
                }
                ranked(fused).into_iter().filter(|&(i, _)| cos[i] >= min || bm[i] > 0.0).collect::<Vec<_>>()
            }
        };
        out.truncate(k);
        out
    }

    /// `question` with the passages `search` finds in front of it as notes (unchanged if none clears `min`).
    pub fn ask_with_notes(&self, question: &str, k: usize, min: f32) -> String {
        let found: Vec<&str> = self.search(question, k, min).iter().map(|&(i, _)| self.passages[i].text.as_str()).collect();
        with_notes(&found, question)
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = (a.iter().map(|x| x * x).sum::<f32>() * b.iter().map(|x| x * x).sum::<f32>()).sqrt();
    if n > 0.0 { dot / n } else { 0.0 }
}

/// The question, then the notes to answer it from. With the passage holding the answer always given (621 Wikipedia
/// pets questions, `runs/tests/wiki-oracle*`), the 360M got 50.7% right this way, 47.2% with the notes first as
/// "information", 46.2% asked to read a text, and 39.0% with them in front as auto compact gives its memo (it often
/// said "My question: ..." back).
pub fn with_notes(notes: &[&str], question: &str) -> String {
    if notes.is_empty() {
        return question.to_string();
    }
    let joined: Vec<String> = notes.iter().map(|n| n.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
    format!("{question}\n\nUse this text to answer:\n\"{}\"", joined.join(" "))
}

/// How often the right answer is in the notes: for each fact (`{"question", "paraphrase", "answer"}` lines, as
/// `scripts/domain_facts.py` writes `test.jsonl`), whether the answer appears in the best 1..=k passages for its
/// question and for its paraphrase. Needs no model.
pub fn eval(store: &Store, tests: &Path, k: usize, min: f32) -> Result<serde_json::Value> {
    let mut hits = [vec![0usize; k], vec![0usize; k]];
    let mut n = 0;
    for line in std::fs::read_to_string(tests).with_context(|| format!("reading {}", tests.display()))?.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let answer = v["answer"].as_str().context("a fact without an answer")?.to_lowercase();
        for (h, field) in hits.iter_mut().zip(["question", "paraphrase"]) {
            let found = store.search(v[field].as_str().unwrap_or(""), k, min);
            if let Some(first) = found.iter().position(|&(i, _)| store.passages[i].text.to_lowercase().contains(&answer)) {
                for x in &mut h[first..] {
                    *x += 1;
                }
            }
        }
        n += 1;
    }
    let share = |h: &[usize]| h.iter().map(|&x| x as f64 / n.max(1) as f64).collect::<Vec<_>>();
    for (name, h) in ["question", "paraphrase"].iter().zip(&hits) {
        let row: Vec<String> = share(h).iter().enumerate().map(|(i, s)| format!("top {} {:.1}%", i + 1, 100.0 * s)).collect();
        eprintln!("{name}: answer in the notes, {}", row.join(", "));
    }
    Ok(serde_json::json!({"facts": n, "k": k, "min": min, "question": share(&hits[0]), "paraphrase": share(&hits[1])}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_go_in_front_of_the_question_and_none_leave_it_alone() {
        assert_eq!(with_notes(&[], "Why?"), "Why?");
        let p = with_notes(&["Grapes are\ntoxic to dogs.", "Raisins too."], "Can my dog eat grapes?");
        assert_eq!(p, "Can my dog eat grapes?\n\nUse this text to answer:\n\"Grapes are toxic to dogs. Raisins too.\"");
    }

    #[test]
    fn passages_are_keyed_by_their_question_or_title() {
        let qa = Passage { text: "Ten gallons.".into(), source: "t.jsonl".into(), question: Some("How big a tank?".into()) };
        let doc = Passage { text: "Bettas are fish.".into(), source: "data/wiki/pets/Betta.txt: Siamese fighting fish".into(), question: None };
        assert_eq!(key_text(&qa, "context"), "How big a tank?\nTen gallons.");
        assert_eq!(key_text(&doc, "context"), "Siamese fighting fish\nBettas are fish.");
        assert_eq!(key_text(&doc, "text"), "Bettas are fish.");
    }

    #[test]
    fn bm25_prefers_rare_shared_words() {
        let b = Bm25::new(["grapes are toxic to dogs", "dogs like to walk", "cats like to sleep"].into_iter());
        let s = b.scores("Can dogs eat grapes?");
        assert!(s[0] > s[1] && s[1] > 0.0 && s[2] == 0.0);
        // "eat" is in no passage, so counts at the highest weight; "can" is a stopword and doesn't count at all.
        assert!(b.cover("dogs grapes", 0).0 == 1.0 && b.cover("dogs grapes", 1).0 < 0.5 && b.cover("Can dogs eat grapes?", 0).0 < 1.0);
        assert_eq!(b.cover("Can dogs eat grapes?", 0).1, 2);
        // A note needs two of the question's content words: "dogs like to walk" shares only "dogs".
        assert!(b.passes("are grapes toxic for dogs", 0, 0.5) && !b.passes("are grapes toxic for dogs", 1, 0.1));
        // Function words alone find nothing.
        assert_eq!(b.scores("what should it be"), vec![0.0; 3]);
    }

    #[test]
    fn short_passages_keep_sentences_whole_and_paragraphs_apart() {
        let text = "Grapes are toxic to dogs. Even a few can cause kidney failure in some dogs!\nHeading\n1. Call your vet straight away if your dog has eaten grapes or raisins.";
        assert_eq!(sentence_ends("A dog is 101.5 degrees. 1. Fine! Yes"), ["A dog is 101.5 degrees.", "1. Fine!", "Yes"]);
        assert_eq!(sentences(text, 60), ["Grapes are toxic to dogs.", "Even a few can cause kidney failure in some dogs!", "1. Call your vet straight away if your dog has eaten grapes or raisins."]);
        assert_eq!(sentences(text, 200), ["Grapes are toxic to dogs. Even a few can cause kidney failure in some dogs!", "1. Call your vet straight away if your dog has eaten grapes or raisins."]);
    }
}
