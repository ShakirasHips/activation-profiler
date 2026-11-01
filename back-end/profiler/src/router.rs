//! Picks which domain packages (see `pack`) a conversation needs, by meaning: the conversation is embedded with a
//! static embedding model (Model2Vec's potion-base-8M, the one the chat page runs in the browser, `front-end/embedder/`: a text's vector is the
//! mean of its tokens' vectors, normalised, so there is no network to run) and compared with a few centroids per
//! domain, found by k-means over the user turns of the domain's training conversations. A domain scores by its
//! nearest centroid; the best domains within `margin` of the best are picked, and none if the best is under
//! `threshold`, so off-topic questions get the base model alone.
//!
//! The router is `router.json` (settings and the domain of each centroid), `router.safetensors` (`centroids`, f16
//! `[n, dims]`) and `embedder.bin` (potion-base-8M at 4 bits, `front-end/embedder/model.bin`'s format, 4.2 MB), next to the
//! packages. Each domain adds only its centroids, so it grows by a few KB a package. `publish` writes all of it,
//! with each domain's package at 4 bits, as the cloud serves it (`runs/site/`), and `ask_remote`/`fetch` are the client.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::{Lcg, model_file, pack};

/// Its tokenizer; the vectors come from `front-end/embedder/model.bin`, its 4-bit packing.
pub const EMBEDDER: &str = "minishlab/potion-base-8M";
pub const EMBEDDER_FILE: &str = "front-end/embedder/model.bin";

/// A Model2Vec static embedding model.
pub struct Embedder {
    tok: Tokenizer,
    vecs: Vec<f32>,
    pub dims: usize,
    unk: Option<u32>,
}

impl Embedder {
    fn tokenizer(id: &str) -> Result<Tokenizer> {
        let mut tok = Tokenizer::from_file(model_file(id, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
        tok.with_truncation(None).map_err(anyhow::Error::msg)?;
        tok.with_padding(None);
        Ok(tok)
    }

    /// The model as Hugging Face has it (f32).
    #[allow(dead_code)]
    pub fn load(id: &str) -> Result<Self> {
        let tok = Self::tokenizer(id)?;
        let t = candle_core::safetensors::load(model_file(id, "model.safetensors")?, &Device::Cpu)?;
        let e = t.get("embeddings").with_context(|| format!("{id} has no \"embeddings\" tensor"))?;
        let dims = e.dim(1)?;
        let vecs = e.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let unk = tok.token_to_id("[UNK]");
        Ok(Self { tok, vecs, dims, unk })
    }

    /// The model packed by `front-end/embedder/pack-model.mjs` (`embedder.js`'s `parseModel` reads the same), with `id`'s tokenizer,
    /// which must have the same vocabulary in the same order.
    pub fn load_packed(path: &Path, id: &str) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_packed(&b, id).with_context(|| path.display().to_string())
    }

    fn from_packed(b: &[u8], id: &str) -> Result<Self> {
        let u32_at = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        if b.len() < 28 || u32_at(0) != 0x4d514146 {
            bail!("not a model packed by front-end/embedder/pack-model.mjs");
        }
        let (n, dims, bits, group, vocab_len) = (u32_at(2), u32_at(3), u32_at(4), u32_at(5), u32_at(6));
        let tokens: Vec<&str> = std::str::from_utf8(&b[28..28 + vocab_len])?.split('\n').collect();
        let mut off = 28 + ((vocab_len + 3) & !3);
        let mut vecs = vec![0f32; n * dims];
        if bits == 32 {
            for (i, v) in vecs.iter_mut().enumerate() {
                *v = f32::from_le_bytes(b[off + i * 4..off + i * 4 + 4].try_into().unwrap());
            }
        } else {
            let groups = n * dims / group;
            let scales: Vec<f32> = (0..groups).map(|g| half::f16::from_le_bytes([b[off + g * 2], b[off + g * 2 + 1]]).to_f32()).collect();
            off += (groups * 2 + 3) & !3;
            for (i, v) in vecs.iter_mut().enumerate() {
                let q = if bits == 8 { b[off + i] as i8 as i32 } else { ((b[off + i / 2] >> ((i % 2) * 4)) & 15) as i32 - 8 };
                *v = q as f32 * scales[i / group];
            }
        }
        let tok = Self::tokenizer(id)?;
        if tokens.len() != n || tokens.iter().enumerate().any(|(i, t)| tok.id_to_token(i as u32).as_deref() != Some(*t)) {
            bail!("its vocabulary isn't {id}'s");
        }
        let unk = tok.token_to_id("[UNK]");
        Ok(Self { tok, vecs, dims, unk })
    }

    /// A text's vector: the mean of its tokens' vectors (unknown tokens left out, at most 512), normalised.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dims];
        let Ok(enc) = self.tok.encode(text, false) else { return v };
        for &id in enc.get_ids().iter().filter(|&&id| Some(id) != self.unk).take(512) {
            for (x, y) in v.iter_mut().zip(&self.vecs[id as usize * self.dims..][..self.dims]) {
                *x += y;
            }
        }
        normalise(&mut v);
        v
    }

    /// A conversation's vector from its user turns, oldest first: each turn's vector weighted `decay` to the
    /// power of how many turns ago it was, so the latest counts most and short replies ("yes, why?") keep the
    /// topic of what came before. `decay` 0 is the latest turn alone.
    /// What the router scores a conversation by: its vector (`embed_turns` at `decay`), and its latest turn's alone
    /// if it has earlier ones.
    pub fn route_vectors(&self, turns: &[&str], decay: f32) -> (Vec<f32>, Option<Vec<f32>>) {
        (self.embed_turns(turns, decay), (turns.len() > 1).then(|| self.embed_turns(turns, 0.0)))
    }

    pub fn embed_turns(&self, turns: &[&str], decay: f32) -> Vec<f32> {
        let mut v = vec![0f32; self.dims];
        let mut w = 1f32;
        for t in turns.iter().rev() {
            if w < 1e-3 {
                break;
            }
            for (x, y) in v.iter_mut().zip(self.embed(t)) {
                *x += w * y;
            }
            w *= decay;
        }
        normalise(&mut v);
        v
    }
}

/// The packed embedder `b` with each token's vector scaled by its weight in `w` (one a token), still packed: at 4
/// and 8 bits only the group scales change, since a group lies within one token's row.
fn weigh_packed(b: &[u8], w: &[f32]) -> Result<Vec<u8>> {
    let u32_at = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
    let (n, dims, bits, group, vocab_len) = (u32_at(2), u32_at(3), u32_at(4), u32_at(5), u32_at(6));
    if w.len() != n {
        bail!("{} weights for {n} tokens", w.len());
    }
    let mut out = b.to_vec();
    let off = 28 + ((vocab_len + 3) & !3);
    if bits == 32 {
        for (i, c) in out[off..off + n * dims * 4].chunks_exact_mut(4).enumerate() {
            c.copy_from_slice(&(f32::from_le_bytes((&*c).try_into().unwrap()) * w[i / dims]).to_le_bytes());
        }
    } else {
        for (g, c) in out[off..off + n * dims / group * 2].chunks_exact_mut(2).enumerate() {
            let scale = half::f16::from_le_bytes([c[0], c[1]]).to_f32() * w[g * group / dims];
            c.copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        }
    }
    Ok(out)
}

/// A weight per token from how unevenly the domains' user turns (`train.jsonl` in each folder of `data`, at most
/// `max_turns` a domain) use it: one minus the entropy of its rate per domain over the most it can be, so a word
/// every domain uses alike ("the", "where", "help") counts little and one domain's own word ("mortgage") nearly
/// fully. Weights run from `floor` to 1; tokens seen fewer than 5 times, such as most names, count fully.
fn domain_weights(tok: &Tokenizer, data: &[(String, PathBuf)], max_turns: usize, floor: f32) -> Result<Vec<f32>> {
    let vocab = tok.get_vocab_size(true);
    let mut counts = Vec::new();
    for (_, dir) in data {
        let mut c = vec![0f64; vocab];
        for t in user_turns(&dir.join("train.jsonl"))?.into_iter().flatten().take(max_turns) {
            if let Ok(enc) = tok.encode(t.as_str(), false) {
                enc.get_ids().iter().for_each(|&id| c[id as usize] += 1.0);
            }
        }
        counts.push(c);
    }
    let totals: Vec<f64> = counts.iter().map(|c: &Vec<f64>| c.iter().sum::<f64>().max(1.0)).collect();
    let most = (data.len().max(2) as f64).ln();
    Ok((0..vocab)
        .map(|id| {
            if counts.iter().map(|c| c[id]).sum::<f64>() < 5.0 {
                return 1.0;
            }
            let rates: Vec<f64> = counts.iter().zip(&totals).map(|(c, t)| c[id] / t).collect();
            let sum: f64 = rates.iter().sum();
            let h: f64 = rates.iter().filter(|&&r| r > 0.0).map(|r| -(r / sum) * (r / sum).ln()).sum();
            floor + (1.0 - floor) * (1.0 - h / most).max(0.0) as f32
        })
        .collect())
}

fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `f(i)` for every `i < n`, over the machine's threads.
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = (0..n).step_by(chunk).map(|start| s.spawn({
            let f = &f;
            move || (start..(start + chunk).min(n)).map(f).collect::<Vec<T>>()
        })).collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    })
}

/// Spherical k-means: `k` unit centroids of the unit vectors `x` (`n × dims`), k-means++ start.
fn kmeans(x: &[f32], dims: usize, k: usize, iters: usize, seed: u64) -> Vec<f32> {
    let n = x.len() / dims;
    let k = k.min(n);
    let row = |i: usize| &x[i * dims..(i + 1) * dims];
    let mut rng = Lcg(seed);
    let mut c: Vec<f32> = row((rng.next() as f64 * n as f64) as usize % n).to_vec();
    // k-means++: each next centroid drawn in proportion to the distance to the nearest so far (1 - cos).
    let mut near = vec![f32::MAX; n];
    while c.len() / dims < k {
        let last = &c[c.len() - dims..];
        for (i, d) in near.iter_mut().enumerate() {
            *d = d.min((1.0 - dot(row(i), last)).max(0.0));
        }
        let mut r = rng.next() * near.iter().sum::<f32>();
        let pick = near.iter().position(|&d| {
            r -= d;
            r <= 0.0
        });
        c.extend_from_slice(row(pick.unwrap_or(n - 1)));
    }
    for _ in 0..iters {
        let assign = par_map(n, |i| (0..k).max_by(|&a, &b| dot(row(i), &c[a * dims..][..dims]).total_cmp(&dot(row(i), &c[b * dims..][..dims]))).unwrap());
        let mut sums = vec![0f32; k * dims];
        for (i, &a) in assign.iter().enumerate() {
            for (s, y) in sums[a * dims..][..dims].iter_mut().zip(row(i)) {
                *s += y;
            }
        }
        for j in 0..k {
            let s = &mut sums[j * dims..][..dims];
            if s.iter().all(|&v| v == 0.0) {
                s.copy_from_slice(&c[j * dims..][..dims]); // empty cluster: keep where it was
            }
            normalise(s);
        }
        c = sums;
    }
    c
}

pub use router_core::{Published, RouterFile, Settings};

pub struct Router {
    pub settings: Settings,
    pub domains: Vec<String>,
    /// Domain folders left out of it (`RouterFile::left_out`).
    pub left_out: Vec<String>,
    owner: Vec<usize>,
    centroids: Vec<f32>,
    pub embedder: Embedder,
}

impl Router {
    /// The router in `dir`'s file, if there is one (its `base_only`, `talk` and `left_out` are kept by the next
    /// build unless it is told otherwise).
    pub fn file_of(dir: &Path) -> Option<RouterFile> {
        std::fs::read(dir.join("router.json")).ok().and_then(|b| serde_json::from_slice::<RouterFile>(&b).ok())
    }

    pub fn exists(dir: &Path) -> bool {
        dir.join("router.json").is_file() && dir.join("router.safetensors").is_file()
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let f: RouterFile = serde_json::from_slice(&std::fs::read(dir.join("router.json")).with_context(|| format!("no router in {}: run `route-build`", dir.display()))?)?;
        let t = candle_core::safetensors::load(dir.join("router.safetensors"), &Device::Cpu)?;
        let centroids = t.get("centroids").context("router.safetensors has no centroids")?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let embedder = Embedder::load_packed(&dir.join(&f.settings.embedder), &f.settings.tokenizer)?;
        if embedder.dims != f.dims || centroids.len() != f.owner.len() * f.dims {
            bail!("{} doesn't match {}", dir.display(), f.settings.embedder);
        }
        Ok(Self { settings: f.settings, domains: f.domains, left_out: f.left_out, owner: f.owner, centroids, embedder })
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("router.json"), serde_json::to_string_pretty(&self.file())?)?;
        let c = Tensor::from_slice(&self.centroids, (self.owner.len(), self.embedder.dims), &Device::Cpu)?.to_dtype(DType::F16)?;
        candle_core::safetensors::save(&[("centroids", c)].into_iter().collect(), dir.join("router.safetensors"))?;
        Ok(())
    }

    /// The domains to use for a conversation (its user turns, oldest first), with every domain's score.
    /// The earlier turns count as `embed_turns` weights them, so a vague follow-up ("why is that?") keeps the
    /// topic before it. But when they make it small talk (`Settings::is_talk`) and the latest turn by itself clears
    /// the cut-off for a domain of a topic, the latest turn decides: a question after "Hey, how are you?" goes to
    /// its own domain.
    pub fn route(&self, turns: &[&str]) -> (Vec<String>, Vec<(String, f32)>) {
        let (context, last) = self.embedder.route_vectors(turns, self.settings.decay);
        self.route_vectors(&context, last.as_deref())
    }

    /// `route` from the vectors `Embedder::route_vectors` gives (what a client sends the server), as the server
    /// routes them (`router_core::Index::route`).
    pub fn route_vectors(&self, context: &[f32], last: Option<&[f32]>) -> (Vec<String>, Vec<(String, f32)>) {
        let ix = router_core::Index { file: self.file(), centroids: self.centroids.clone() };
        let (picked, s) = ix.route(context, last);
        (picked.into_iter().map(|d| self.domains[d].clone()).collect(), s.into_iter().map(|(d, x)| (self.domains[d].clone(), x)).collect())
    }

    fn file(&self) -> RouterFile {
        RouterFile { settings: self.settings.clone(), dims: self.embedder.dims, domains: self.domains.clone(), owner: self.owner.clone(), left_out: self.left_out.clone(), packages: BTreeMap::new() }
    }
}

use router_core::scores;

/// For each domain, the package used for it: the smallest (lowest rank) in `packs` trained on it, since the
/// small ones score within a point or two of the large (and are what users would download). None for the
/// domains in `base_only`, and those without a package: the base model answers for them.
pub fn packages_for(packs: &Path, domains: &[String], base_only: &[String]) -> Vec<(String, Option<PathBuf>)> {
    let all = pack::list(packs);
    domains
        .iter()
        .map(|d| {
            let p = all.iter().filter(|(_, i)| &i.domain == d).min_by_key(|(_, i)| i.rank).map(|(p, _)| p.clone());
            (d.clone(), p.filter(|_| !base_only.contains(d)))
        })
        .collect()
}

// --- Building and testing -----------------------------------------------------------------------------------

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct Conversation {
    messages: Vec<Message>,
}

/// The user turns of each conversation in a JSONL file.
fn user_turns(path: &Path) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let c: Conversation = serde_json::from_str(l).with_context(|| format!("a line of {}", path.display()))?;
            Ok(c.messages.into_iter().filter(|m| m.role == "user").map(|m| m.content).collect())
        })
        .collect()
}

pub struct BuildSettings {
    pub base_only: Vec<String>,
    /// Domains of small talk answered by a package (`Settings::talk`).
    pub talk: Vec<String>,
    /// Domain folders in `data` not routed to at all.
    pub left_out: Vec<String>,
    /// The cut-off, if given rather than chosen on the first half of the test questions.
    pub threshold: Option<f32>,
    /// The embedding model, packed by `front-end/embedder/pack-model.mjs` (potion-base-8M), copied next to the router.
    pub embedder: PathBuf,
    /// Folder of domain folders, each with train.jsonl and eval.jsonl (and optionally route.jsonl, user turns for
    /// routing only).
    pub data: PathBuf,
    /// Questions that belong to no domain, one a line, for choosing and testing the threshold.
    pub offtopic: Option<PathBuf>,
    /// Conversations that must route to a given domain (JSONL `{"turns": [...], "to": "cooking" | "base" | [...]}`;
    /// "base": no package): a router that gets one wrong that the router it replaces gets right isn't saved, unless
    /// `allow_misses`.
    pub must: Option<PathBuf>,
    pub allow_misses: bool,
    pub centroids: usize,
    /// A domain's score is the mean of its this many nearest centroids.
    pub near: usize,
    /// User turns embedded per domain at most.
    pub max_turns: usize,
    pub decay: f32,
    pub margin: f32,
    /// The least a token's vector is weighted by (`domain_weights`); 1 leaves the embedder as it is.
    pub word_floor: f32,
    pub out: PathBuf,
}

/// One test question: its domain (None: off-topic), whether it is a conversation's first user turn, whether it is
/// one of the chat-style questions (`chat-eval.jsonl`) rather than a forum conversation's, and its user turns up to it.
struct Query {
    domain: Option<usize>,
    first: bool,
    chat: bool,
    turns: Vec<String>,
}

/// Builds a router from every domain folder in `s.data` (except `mixed`, which only has test questions, and those
/// in `s.left_out`), tests
/// it on their held-out conversations, and saves it to `s.out`. The threshold is chosen on the first half of
/// the test questions and reported on the second, as `search` does.
pub fn build(s: &BuildSettings, on: &mut dyn FnMut(String)) -> Result<Router> {
    let packed = std::fs::read(&s.embedder).with_context(|| format!("reading {}", s.embedder.display()))?;
    let mut domains: Vec<(String, PathBuf)> = std::fs::read_dir(&s.data)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("train.jsonl").is_file() && p.join("eval.jsonl").is_file())
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .filter(|(n, _)| !s.left_out.contains(n))
        .collect();
    domains.sort();
    if domains.is_empty() {
        bail!("no domain folders (with train.jsonl and eval.jsonl) in {}", s.data.display());
    }
    let names: Vec<String> = domains.iter().map(|d| d.0.clone()).collect();
    // Words every domain uses alike weighted down in the embedder itself, so every client embeds as routing does.
    let packed = if s.word_floor < 1.0 {
        let tok = Embedder::tokenizer(EMBEDDER)?;
        let w = domain_weights(&tok, &domains, s.max_turns, s.word_floor)?;
        let show: Vec<String> = ["the", "where", "help", "dog", "mortgage", "war"].iter().filter_map(|t| tok.token_to_id(t).map(|id| format!("{t} {:.2}", w[id as usize]))).collect();
        on(format!("Words weighted by how domain-specific they are, from {} up: {}", s.word_floor, show.join(", ")));
        weigh_packed(&packed, &w)?
    } else {
        packed
    };
    let embedder = Embedder::from_packed(&packed, EMBEDDER)?;
    let dims = embedder.dims;

    // Index: each domain's distinct user turns, a random `max_turns` of them, embedded alone.
    let (mut index, mut index_owner) = (Vec::new(), Vec::new());
    let (mut centroids, mut owner) = (Vec::new(), Vec::new());
    for (d, (name, dir)) in domains.iter().enumerate() {
        let mut seen = HashSet::new();
        // `route.jsonl` and `route-chat.jsonl`, where a domain has them, add questions for routing only (a fact
        // book's own questions; chat-style ones, scripts/route_questions.py).
        let mut turns: Vec<String> = user_turns(&dir.join("train.jsonl"))?.into_iter().flatten().collect();
        for extra in ["route.jsonl", "route-chat.jsonl"] {
            if dir.join(extra).is_file() {
                turns.extend(user_turns(&dir.join(extra))?.into_iter().flatten());
            }
        }
        turns.retain(|t| seen.insert(t.clone()));
        let mut rng = Lcg(1 + d as u64);
        for i in (1..turns.len()).rev() {
            turns.swap(i, (rng.next() as f64 * (i + 1) as f64) as usize % (i + 1));
        }
        turns.truncate(s.max_turns);
        let x: Vec<f32> = par_map(turns.len(), |i| embedder.embed(&turns[i])).concat();
        let c = kmeans(&x, dims, s.centroids, 25, 7 + d as u64);
        on(format!("{name}: {} user turns, {} centroids", turns.len(), c.len() / dims));
        owner.extend(std::iter::repeat_n(d, c.len() / dims));
        centroids.extend(c);
        index_owner.extend(std::iter::repeat_n(d, turns.len()));
        index.extend(x);
    }

    // Test questions: every user turn of the held-out conversations (distinct ones), and the off-topic ones.
    let mut queries = Vec::new();
    for (d, (_, dir)) in domains.iter().enumerate() {
        let mut seen = HashSet::new();
        for conv in user_turns(&dir.join("eval.jsonl"))? {
            for k in 0..conv.len() {
                if seen.insert(conv[..=k].join("\n")) {
                    queries.push(Query { domain: Some(d), first: k == 0, chat: false, turns: conv[..=k].to_vec() });
                }
            }
        }
        if dir.join("chat-eval.jsonl").is_file() {
            for conv in user_turns(&dir.join("chat-eval.jsonl"))? {
                queries.push(Query { domain: Some(d), first: true, chat: true, turns: conv[..1].to_vec() });
            }
        }
    }
    if let Some(f) = &s.offtopic {
        for l in std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?.lines().filter(|l| !l.trim().is_empty()) {
            queries.push(Query { domain: None, first: true, chat: false, turns: vec![l.to_string()] });
        }
    }
    let n_chat = queries.iter().filter(|q| q.chat).count();
    // Alternate halves within each kind of question, so both halves hold every domain.
    let half: Vec<bool> = {
        let mut count = std::collections::HashMap::new();
        queries.iter().map(|q| {
            let c = count.entry((q.domain, q.first, q.chat)).or_insert(0usize);
            *c += 1;
            *c % 2 == 0
        }).collect()
    };

    // Ways to score, side by side: nearest centroid (what is saved), with fewer centroids, and every stored turn
    // (the mean of the domain's 5 nearest), without and with the earlier turns.
    let embed_q = |decay: f32| -> Vec<Vec<f32>> {
        par_map(queries.len(), |i| embedder.embed_turns(&queries[i].turns.iter().map(String::as_str).collect::<Vec<_>>(), decay))
    };
    let (alone, ctx) = (embed_q(0.0), embed_q(s.decay));
    let nd = names.len();
    let knn = |v: &[f32]| -> Vec<(usize, f32)> {
        let mut per: Vec<Vec<f32>> = vec![Vec::new(); nd];
        for (row, &d) in index.chunks(dims).zip(&index_owner) {
            per[d].push(dot(row, v));
        }
        let mut s: Vec<(usize, f32)> = per
            .into_iter()
            .enumerate()
            .map(|(d, mut x)| {
                x.sort_by(|a, b| b.total_cmp(a));
                (d, x.iter().take(5).sum::<f32>() / x.len().clamp(1, 5) as f32)
            })
            .collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        s
    };
    let fewer = |k: usize| -> (Vec<f32>, Vec<usize>) {
        let mut c = Vec::new();
        let mut o = Vec::new();
        for d in 0..nd {
            let rows: Vec<f32> = centroids.chunks(dims).zip(&owner).filter(|x| *x.1 == d).flat_map(|x| x.0.to_vec()).collect();
            let r = kmeans(&rows, dims, k, 25, 3);
            o.extend(std::iter::repeat_n(d, r.len() / dims));
            c.extend(r);
        }
        (c, o)
    };
    let mut methods: Vec<(String, Box<dyn Fn(&[f32]) -> Vec<(usize, f32)> + Sync>)> = Vec::new();
    for k in [1usize, 4, 16].into_iter().filter(|&k| k < s.centroids) {
        let (c, o) = if k == 1 {
            // One centroid: the domain's mean direction.
            let mut c = vec![0f32; nd * dims];
            for (row, &d) in index.chunks(dims).zip(&index_owner) {
                c[d * dims..][..dims].iter_mut().zip(row).for_each(|(a, b)| *a += b);
            }
            c.chunks_mut(dims).for_each(normalise);
            (c, (0..nd).collect())
        } else {
            fewer(k)
        };
        methods.push((format!("{k} centroid{} a domain", if k == 1 { "" } else { "s" }), Box::new(move |v: &[f32]| scores(&c, &o, nd, v, 1))));
    }
    {
        let (c, o) = (centroids.clone(), owner.clone());
        let near = s.near;
        methods.push((format!("{} centroids a domain, nearest {near} (saved)", s.centroids), Box::new(move |v: &[f32]| scores(&c, &o, nd, v, near))));
    }
    methods.push(("every stored turn (5 nearest)".into(), Box::new(knn)));
    on(String::new());
    let n_first = queries.iter().filter(|q| q.domain.is_some() && q.first && !q.chat).count();
    let n_later = queries.iter().filter(|q| q.domain.is_some() && !q.first).count();
    let n_off = queries.iter().filter(|q| q.domain.is_none()).count();
    on(format!(
        "Right domain first, on held-out user turns ({n_first} first turns, {n_later} later ones; later turns alone and with \
         the earlier ones at decay {}):",
        s.decay
    ));
    on(format!("{:34}{:>12}{:>14}{:>14}{}", "", "first turn", "later, alone", "later, ctx", if n_chat > 0 { format!("{:>14}", "chat-style") } else { String::new() }));
    let mut saved_scores = None;
    for (name, f) in &methods {
        let (sa, sc) = (par_map(queries.len(), |i| f(&alone[i])), par_map(queries.len(), |i| f(&ctx[i])));
        let acc = |sc: &[Vec<(usize, f32)>], first: bool| {
            let qs: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].domain.is_some() && queries[i].first == first && !queries[i].chat).collect();
            100.0 * qs.iter().filter(|&&i| Some(sc[i][0].0) == queries[i].domain).count() as f64 / qs.len().max(1) as f64
        };
        let chat: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].chat).collect();
        let chat_acc = 100.0 * chat.iter().filter(|&&i| Some(sc[i][0].0) == queries[i].domain).count() as f64 / chat.len().max(1) as f64;
        on(format!("{name:34}{:>11.1}%{:>13.1}%{:>13.1}%{}", acc(&sc, true), acc(&sa, false), acc(&sc, false), if n_chat > 0 { format!("{chat_acc:>13.1}%") } else { String::new() }));
        if name.ends_with("(saved)") {
            saved_scores = Some(sc);
        }
    }
    let sc = saved_scores.unwrap();

    // Per domain, with the saved centroids and context.
    on(String::new());
    on("Per domain (saved centroids, with context), all user turns:".into());
    for (d, n) in names.iter().enumerate() {
        let qs: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].domain == Some(d) && !queries[i].chat).collect();
        let mut to = vec![0usize; nd];
        qs.iter().for_each(|&i| to[sc[i][0].0] += 1);
        let parts: Vec<String> = names.iter().zip(&to).filter(|x| *x.1 > 0).map(|(m, c)| format!("{m} {:.1}%", 100.0 * *c as f64 / qs.len() as f64)).collect();
        on(format!("  {n:10} ({:>4}) → {}", qs.len(), parts.join(", ")));
    }

    // Threshold: on the first half, the one that best separates in-domain questions (accepted) from off-topic
    // ones (turned away), counting a missed in-domain turn twice: a package on an off-topic question still answers
    // it in the same model's voice, but a missed one loses what the package knows. Only the cut-off's effect on
    // packages counts: the domains the base answers are left out of the in-domain turns, and an off-topic question
    // routed to one of them is turned away all the same.
    let base_only = |d: usize| s.base_only.contains(&names[d]);
    let mut threshold = 0.0;
    let (mut lead, mut lead_floor) = (0.0f32, 0.0f32);
    if n_off > 0 {
        let rates = |t: f32, h: bool| -> (f64, f64) {
            let (mut inn, mut inn_ok, mut off, mut off_ok) = (0, 0, 0, 0);
            for (i, q) in queries.iter().enumerate().filter(|(i, _)| half[*i] == h) {
                let ok = sc[i][0].1 >= t;
                match q.domain {
                    Some(d) if base_only(d) => {}
                    Some(_) => {
                        inn += 1;
                        inn_ok += ok as usize;
                    }
                    None => {
                        off += 1;
                        off_ok += (!ok || base_only(sc[i][0].0)) as usize;
                    }
                }
            }
            (100.0 * inn_ok as f64 / inn.max(1) as f64, 100.0 * off_ok as f64 / off.max(1) as f64)
        };
        // With few off-topic questions many cut-offs tie; the middle of the tied range is the least overfitted.
        let score = |t: f32| {
            let (a, r) = rates(t, false);
            2.0 * a + r
        };
        let ts: Vec<f32> = (0..=200).map(|i| i as f32 * 0.005).collect();
        let top = ts.iter().map(|&t| score(t)).fold(f64::MIN, f64::max);
        let tied: Vec<f32> = ts.iter().copied().filter(|&t| score(t) >= top - 1e-9).collect();
        threshold = s.threshold.unwrap_or(tied[tied.len() / 2]);
        let (a, r) = rates(threshold, true);
        on(String::new());
        let how = if s.threshold.is_some() { format!("given; the first half's best {:.3} to {:.3}", tied[0], tied[tied.len() - 1]) } else { "chosen on the first half".into() };
        on(format!("Cut-off {threshold:.3} ({how}). On the second half: {a:.1}% of turns of domains with a package get one, {r:.1}% of off-topic questions don't."));
        let mut off: Vec<(f32, &str)> = queries.iter().enumerate().filter(|(_, q)| q.domain.is_none()).map(|(i, q)| (sc[i][0].1, q.turns[0].as_str())).collect();
        off.sort_by(|a, b| b.0.total_cmp(&a.0));

        // Under the cut-off, a clear winner (Settings::lead): the gap to the next domain and the least score at which
        // the best is picked anyway. With few off-topic questions a trade-off between them and in-domain ones swings
        // from run to run (one choice cost 12.5 points of off-topic questions for under one of in-domain ones), so
        // none is made: the setting may turn away no fewer off-topic questions, over both halves, than the cut-off
        // alone, and among those, gives the most in-domain questions of the first half their own package (an
        // in-domain question counts only if its own domain's package is picked: a wrong package is worse than none).
        // The most cautious of the best (largest gap, then highest floor); off unless one does better.
        let utility = |lead: f32, floor: f32, h: Option<bool>| -> (f64, f64) {
            let (mut inn, mut inn_ok, mut off, mut off_ok) = (0, 0, 0, 0);
            for (i, q) in queries.iter().enumerate().filter(|(i, _)| h.is_none_or(|h| half[*i] == h)) {
                let (top, best) = sc[i][0];
                let next = sc[i].get(1).map_or(f32::MIN, |x| x.1);
                let picked = best >= threshold || (lead > 0.0 && best >= floor && best - next >= lead);
                match q.domain {
                    Some(d) if base_only(d) => {}
                    Some(d) => {
                        inn += 1;
                        inn_ok += (picked && top == d) as usize;
                    }
                    None => {
                        off += 1;
                        off_ok += (!picked || base_only(top)) as usize;
                    }
                }
            }
            (100.0 * inn_ok as f64 / inn.max(1) as f64, 100.0 * off_ok as f64 / off.max(1) as f64)
        };
        let (base_in, base_off) = (utility(0.0, 0.0, Some(false)).0, utility(0.0, 0.0, None).1);
        let mut best = (base_in, 0.0f32, 0.0f32);
        for l in (2..=30).rev().map(|i| i as f32 * 0.01) {
            for f in (0..).map(|i| 0.2 + i as f32 * 0.01).take_while(|&f| f < threshold).collect::<Vec<_>>().into_iter().rev() {
                if utility(l, f, None).1 < base_off - 1e-9 {
                    continue;
                }
                let a = utility(l, f, Some(false)).0;
                if a > best.0 + 1e-9 {
                    best = (a, l, f);
                }
            }
        }
        (lead, lead_floor) = (best.1, best.2);
        let (a0, r0) = utility(0.0, 0.0, Some(true));
        let (a1, r1) = utility(lead, lead_floor, Some(true));
        on(if lead > 0.0 {
            format!("Clear winners under the cut-off: picked when at least {lead_floor:.2} and {lead:.2} ahead of the next (chosen on the first half). On the second half, the right package for {a0:.1}% → {a1:.1}% of turns of domains with one, off-topic questions turned away {r0:.1}% → {r1:.1}%.")
        } else {
            "Clear winners under the cut-off: none did better on the first half without letting through an off-topic question, so none are picked.".into()
        });
        if n_chat > 0 {
            let chat_right = |lead: f32, floor: f32| {
                let qs: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].chat && half[i] && !base_only(queries[i].domain.unwrap())).collect();
                let ok = qs.iter().filter(|&&i| {
                    let (top, best) = sc[i][0];
                    let next = sc[i].get(1).map_or(f32::MIN, |x| x.1);
                    Some(top) == queries[i].domain && (best >= threshold || (lead > 0.0 && best >= floor && best - next >= lead))
                });
                100.0 * ok.count() as f64 / qs.len().max(1) as f64
            };
            on(format!("Chat-style questions (second half) getting their own package: {:.1}% with the cut-off alone, {:.1}% with clear winners.", chat_right(0.0, 0.0), chat_right(lead, lead_floor)));
        }
        // The two kinds of no-package question apart, on the second half.
        let apart = |base: bool| {
            let qs: Vec<usize> = (0..queries.len()).filter(|&i| half[i] && queries[i].domain.map_or(!base, |d| base && base_only(d))).collect();
            let ok = qs.iter().filter(|&&i| {
                let (top, best) = sc[i][0];
                let next = sc[i].get(1).map_or(f32::MIN, |x| x.1);
                let picked = best >= threshold || (lead > 0.0 && best >= lead_floor && best - next >= lead);
                !picked || base_only(top)
            });
            (100.0 * ok.count() as f64 / qs.len().max(1) as f64, qs.len())
        };
        let ((o, on_), (b, bn)) = (apart(false), apart(true));
        on(format!("Getting no package, second half: off-topic questions {o:.1}% (of {on_}), questions of the domains the base answers {b:.1}% (of {bn})."));
        on("Off-topic questions that scored highest:".into());
        for (x, t) in off.iter().take(5) {
            let i = queries.iter().position(|q| q.domain.is_none() && q.turns[0] == *t).unwrap();
            on(format!("  {x:.3} {:10} {t}", names[sc[i][0].0]));
        }
    }

    let settings = Settings { embedder: "embedder.bin".into(), tokenizer: EMBEDDER.into(), decay: s.decay, threshold, margin: s.margin, near: s.near, lead, lead_floor, base_only: s.base_only.clone(), talk: s.talk.clone() };
    let router = Router { settings, domains: names, left_out: s.left_out.clone(), owner, centroids, embedder };
    // Later turns as `Router::route` scores them (which earlier turns count, and how), next to the columns above.
    let later: Vec<&Query> = queries.iter().filter(|q| q.domain.is_some() && !q.first).collect();
    let right = par_map(later.len(), |i| {
        let q = later[i];
        router.route(&q.turns.iter().map(String::as_str).collect::<Vec<_>>()).1[0].0 == router.domains[q.domain.unwrap()]
    });
    on(format!("Later turns as routed: {:.1}% right.", 100.0 * right.iter().filter(|&&x| x).count() as f64 / later.len().max(1) as f64));

    // Questions that span two domains, if there are any.
    let mixed = s.data.join("mixed/eval.jsonl");
    if mixed.is_file() {
        let convs = user_turns(&mixed)?;
        let mut counts = std::collections::BTreeMap::new();
        for c in &convs {
            let (p, _) = router.route(&c.iter().map(String::as_str).collect::<Vec<_>>());
            *counts.entry(if p.is_empty() { "(none)".to_string() } else { p.join(" + ") }).or_insert(0) += 1;
        }
        on(String::new());
        on(format!("{} questions spanning law and finance (mixed/eval.jsonl), margin {}:", convs.len(), s.margin));
        for (k, n) in counts {
            on(format!("  {k:24}{n:>5}"));
        }
    }
    on(String::new());
    on("A few by hand:".into());
    for t in ["Hey, how are you?", "hi!", "thanks so much, have a good one", "Can my employer fire me for being sick?", "Should I pay off my mortgage early or invest?", "How do I reverse a list in Python?"] {
        let (p, sc) = router.route(&[t]);
        let parts: Vec<String> = sc.iter().map(|(d, x)| format!("{d} {x:.2}")).collect();
        on(format!("  {:42} → {:16} ({})", t, if p.is_empty() { "(base alone)".to_string() } else { p.join(" + ") }, parts.join(", ")));
    }
    // The conversations that must route to a given domain, for this router and the one it replaces: a router that
    // gets one wrong that the old one gets right isn't saved (one both miss is reported, as known). Judged by what the
    // user gets: a domain with no package in `s.out` (a base-only one, or one whose package isn't there, as the WW2
    // fact book while it is held back) is the base model.
    if let Some(f) = s.must.as_ref().filter(|f| f.is_file()) {
        let old = Router::exists(&s.out).then(|| Router::load(&s.out)).transpose()?;
        let no_package: HashSet<String> = packages_for(&s.out, &router.domains, &router.settings.base_only).into_iter().filter(|(_, p)| p.is_none()).map(|(d, _)| d).collect();
        let lines: Vec<String> = std::fs::read_to_string(f)?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
        let (mut right, mut old_right, mut worse, mut known) = (0, 0, vec![], vec![]);
        for l in &lines {
            let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("{}: {l}", f.display()))?;
            let turns: Vec<String> = v["turns"].as_array().context("no turns")?.iter().filter_map(|t| t.as_str().map(String::from)).collect();
            let want: Vec<String> = match &v["to"] {
                serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                x => vec![x.as_str().context("no \"to\"")?.to_string()],
            };
            let t: Vec<&str> = turns.iter().map(String::as_str).collect();
            let check = |r: &Router| {
                let (picked, sc) = r.route(&t);
                let base = picked.first().is_none_or(|p| no_package.contains(p));
                let ok = (base && want.iter().any(|w| w == "base" || no_package.contains(w))) || (!base && picked.iter().any(|p| want.contains(p)));
                let got = if picked.is_empty() { "nothing".to_string() } else { picked.join(" + ") };
                (ok, format!("  {} → {got} (wanted {}; {} {:.3}, {} {:.3})", turns.join(" / "), want.join(" or "), sc[0].0, sc[0].1, sc[1].0, sc[1].1))
            };
            let (ok, line) = check(&router);
            let was = old.as_ref().is_some_and(|o| check(o).0);
            right += ok as usize;
            old_right += was as usize;
            if !ok {
                if was { worse.push(line) } else { known.push(line) }
            }
        }
        on(format!("\nMust-route conversations ({}): {right} of {} right{}.", f.display(), lines.len(), old.as_ref().map_or(String::new(), |_| format!(" (the router replaced: {old_right})"))));
        if !known.is_empty() {
            on(format!("Wrong{}:", if old.is_some() { " as before" } else { "" }));
            known.iter().for_each(|m| on(m.clone()));
        }
        if !worse.is_empty() {
            on("Wrong now, right before:".into());
            worse.iter().for_each(|m| on(m.clone()));
            if !s.allow_misses {
                bail!("{} must-route conversations the router being replaced gets right went elsewhere, so the router wasn't saved (--allow-misses saves it anyway)", worse.len());
            }
        }
    }
    router.save(&s.out)?;
    std::fs::write(s.out.join("embedder.bin"), &packed)?;
    on(format!("\nSaved {} and router.safetensors ({} KB).", s.out.join("router.json").display(), router.owner.len() * dims * 2 / 1024));
    Ok(router)
}

// --- Publishing and the client -----------------------------------------------------------------------------

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// Writes what the cloud serves into `out`: `router/` (router.json listing each domain's package, the
/// centroids and the embedder) and `packs/<package>-<hash>/` (pack.json, pack.q4.safetensors and any notes.jsonl) for the
/// smallest package of each domain. Package folders are named by their contents, so they never change once
/// uploaded; router.json is the one file to check for updates.
/// `allow_worse`: publish packages `judge::rejection` would hold back (their domains are otherwise answered by the
/// base model).
pub fn publish(packs: &Path, out: &Path, evals: &crate::judge::CatalogSources, allow_worse: bool, on: &mut dyn FnMut(String)) -> Result<()> {
    let f: RouterFile = serde_json::from_slice(&std::fs::read(packs.join("router.json")).with_context(|| format!("no router in {}: run `route-build`", packs.display()))?)?;
    let mut packages = BTreeMap::new();
    let mut dirs = BTreeMap::new();
    for (d, dir) in packages_for(packs, &f.domains, &f.settings.base_only) {
        let Some(dir) = dir else {
            on(format!("{d}: answered by the base model alone"));
            continue;
        };
        if let Some(why) = crate::judge::rejection(&d, &dir, evals) {
            if !allow_worse {
                on(format!("{d}: {} not published, since it doesn't make the model better ({why}); the base model answers", dir.display()));
                continue;
            }
            on(format!("{d}: {} published although {why} (--allow-worse)", dir.display()));
        }
        let (pack, info) = pack::Package::load(&dir, &Device::Cpu)?;
        if info.memory.is_some() {
            on(format!("{d}: {} not published, since the browser chat doesn't run memory layers yet; the base model answers", dir.display()));
            continue;
        }
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let tmp = out.join("packs").join(format!("{name}.tmp"));
        pack.save_q4(&tmp, &info)?;
        let mut bytes = std::fs::read(tmp.join("pack.q4.safetensors"))?;
        let mut files = vec!["pack.json".to_string(), "pack.q4.safetensors".to_string()];
        // Notes (make-package's passages, which the chat finds by their words) go with it, and into its hash.
        if dir.join("notes.jsonl").is_file() {
            std::fs::copy(dir.join("notes.jsonl"), tmp.join("notes.jsonl"))?;
            bytes.extend(std::fs::read(tmp.join("notes.jsonl"))?);
            files.push("notes.jsonl".into());
        }
        let path = format!("packs/{name}-{:08x}", fnv64(&bytes) as u32);
        let dest = out.join(&path);
        if dest.exists() {
            std::fs::remove_dir_all(&dest)?;
        }
        std::fs::rename(&tmp, &dest)?;
        let total = bytes.len() + std::fs::metadata(dest.join("pack.json"))?.len() as usize;
        on(format!("{d}: {name} at 4 bits, {:.2} MB -> {path}", total as f64 / 1e6));
        packages.insert(d.clone(), Published { name, path, files, bytes: total, rank: info.rank });
        dirs.insert(d, dir);
    }
    // Package folders no domain uses any more (replaced, or now answered by the base model).
    let used: HashSet<String> = packages.values().map(|p| p.path.clone()).collect();
    for e in std::fs::read_dir(out.join("packs")).into_iter().flatten().flatten() {
        let path = format!("packs/{}", e.file_name().to_string_lossy());
        if !used.contains(&path) {
            std::fs::remove_dir_all(e.path())?;
            on(format!("Removed {path}"));
        }
    }
    let r = out.join("router");
    std::fs::create_dir_all(&r)?;
    std::fs::copy(packs.join("router.safetensors"), r.join("router.safetensors"))?;
    // Clients embed with it and name it in every request, so it is named by its contents: the server can tell
    // vectors from an old one, and browsers keep it for good.
    let bytes = std::fs::read(packs.join(&f.settings.embedder))?;
    let embedder = format!("embedder-{:08x}.bin", fnv64(&bytes) as u32);
    for e in std::fs::read_dir(&r)?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.starts_with("embedder") && n != embedder {
            std::fs::remove_file(e.path())?;
        }
    }
    std::fs::write(r.join(&embedder), bytes)?;
    let settings = Settings { embedder, ..f.settings.clone() };
    let f = RouterFile { packages, settings, ..f };
    std::fs::write(r.join("router.json"), serde_json::to_string_pretty(&f)?)?;
    // The packages page's data: what each package is and how it scored.
    let catalog = crate::judge::catalog(&f, &f.packages, &dirs, evals)?;
    std::fs::write(out.join("packages.json"), serde_json::to_string_pretty(&catalog)?)?;
    on(format!("Wrote {}", out.display()));
    Ok(())
}

#[derive(Deserialize, Clone)]
pub struct RemotePick {
    pub domain: String,
    pub score: f32,
    /// None: the base model answers for this domain.
    #[serde(flatten)]
    pub package: Option<Published>,
}

#[derive(Deserialize, Clone)]
pub struct RemoteScore {
    pub domain: String,
    pub score: f32,
}

/// The server's answer to `POST /route`.
#[derive(Deserialize, Clone)]
pub struct RemoteRoute {
    pub picked: Vec<RemotePick>,
    pub scores: Vec<RemoteScore>,
    pub threshold: f32,
    /// Time the server took to route, in ms.
    pub ms: f64,
}

/// The server's router settings (its router.json; centroids and packages aside) and its embedder, downloaded into
/// `cache/router/` once (it is named by its contents) and kept loaded.
fn remote_embedder(server: &str, cache: &Path) -> Result<(Settings, std::sync::Arc<Embedder>)> {
    static LOADED: std::sync::Mutex<Option<(String, std::sync::Arc<Embedder>)>> = std::sync::Mutex::new(None);
    let base = server.trim_end_matches('/');
    let url = format!("{base}/router/router.json");
    let text = ureq::get(&url).timeout(std::time::Duration::from_secs(20)).call().with_context(|| format!("fetching {url}"))?.into_string()?;
    let f: RouterFile = serde_json::from_str(&text).with_context(|| format!("{url} answered {text:.200}"))?;
    let mut loaded = LOADED.lock().unwrap();
    if let Some((_, e)) = loaded.as_ref().filter(|(n, _)| *n == f.settings.embedder) {
        return Ok((f.settings, e.clone()));
    }
    let path = cache.join("router").join(&f.settings.embedder);
    if !path.is_file() {
        let url = format!("{base}/router/{}", f.settings.embedder);
        let mut buf = Vec::new();
        ureq::get(&url).timeout(std::time::Duration::from_secs(120)).call().with_context(|| format!("downloading {url}"))?.into_reader().take(1 << 28).read_to_end(&mut buf)?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, buf)?;
    }
    let e = std::sync::Arc::new(Embedder::load_packed(&path, &f.settings.tokenizer)?);
    *loaded = Some((f.settings.embedder.clone(), e.clone()));
    Ok((f.settings, e))
}

/// Asks the router at `server` (e.g. https://packs.example.com) which packages a conversation needs. The turns are
/// embedded here with the server's embedder (kept in `cache`), and only the vectors are sent.
pub fn ask_remote(server: &str, turns: &[String], cache: &Path) -> Result<RemoteRoute> {
    let url = format!("{}/route", server.trim_end_matches('/'));
    let turns: Vec<&str> = turns.iter().map(String::as_str).collect();
    for attempt in 0..2 {
        let (settings, embedder) = remote_embedder(server, cache)?;
        let (context, last) = embedder.route_vectors(&turns, settings.decay);
        let body = serde_json::json!({ "embedder": settings.embedder, "context": context, "last": last }).to_string();
        let r = ureq::post(&url).set("content-type", "application/json").timeout(std::time::Duration::from_secs(20)).send_string(&body);
        let text = match r {
            Ok(r) => r.into_string()?,
            // The server's embedder changed between reading router.json and routing: once more.
            Err(ureq::Error::Status(409, _)) if attempt == 0 => continue,
            Err(ureq::Error::Status(code, r)) => bail!("{url}: {code} {}", r.into_string().unwrap_or_default()),
            Err(e) => bail!("{url}: {e}"),
        };
        return serde_json::from_str(&text).with_context(|| format!("{url} answered {text:.200}"));
    }
    unreachable!()
}

/// The folder in `cache` holding `pick`'s package, downloading it from `server` if it isn't there yet. Returns
/// the folder and whether it was downloaded.
pub fn fetch(server: &str, p: &Published, cache: &Path) -> Result<(PathBuf, bool)> {
    let dest = cache.join(p.path.trim_start_matches("packs/"));
    if p.files.iter().all(|f| dest.join(f).is_file()) {
        return Ok((dest, false));
    }
    let tmp = dest.with_extension("part");
    std::fs::create_dir_all(&tmp)?;
    for f in &p.files {
        let url = format!("{}/{}/{f}", server.trim_end_matches('/'), p.path);
        let r = ureq::get(&url).timeout(std::time::Duration::from_secs(120)).call().with_context(|| format!("downloading {url}"))?;
        let mut buf = Vec::new();
        r.into_reader().take(1 << 30).read_to_end(&mut buf)?;
        std::fs::write(tmp.join(f), buf)?;
    }
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    std::fs::rename(&tmp, &dest)?;
    Ok((dest, true))
}
