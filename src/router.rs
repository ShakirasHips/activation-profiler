//! Picks which domain packages (see `pack`) a conversation needs, by meaning: the conversation is embedded with a
//! static embedding model (Model2Vec's potion-base-8M, the one `faq/` runs in the browser: a text's vector is the
//! mean of its tokens' vectors, normalised, so there is no network to run) and compared with a few centroids per
//! domain, found by k-means over the user turns of the domain's training conversations. A domain scores by its
//! nearest centroid; the best domains within `margin` of the best are picked, and none if the best is under
//! `threshold`, so off-topic questions get the base model alone.
//!
//! The router is `router.json` (settings and the domain of each centroid), `router.safetensors` (`centroids`, f16
//! `[n, dims]`) and `embedder.bin` (potion-base-8M at 4 bits, `faq/model.bin`'s format, 4.2 MB), next to the
//! packages. Each domain adds only its centroids, so it grows by a few KB a package. `publish` writes all of it,
//! with each domain's package at 4 bits, as the cloud serves it (`cloud/`), and `ask_remote`/`fetch` are the client.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::{Lcg, model_file, pack};

/// Its tokenizer; the vectors come from `faq/model.bin`, its 4-bit packing.
pub const EMBEDDER: &str = "minishlab/potion-base-8M";
pub const EMBEDDER_FILE: &str = "faq/model.bin";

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

    /// The model packed by `faq/pack-model.mjs` (`faq.js`'s `parseModel` reads the same), with `id`'s tokenizer,
    /// which must have the same vocabulary in the same order.
    pub fn load_packed(path: &Path, id: &str) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let u32_at = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        if b.len() < 28 || u32_at(0) != 0x4d514146 {
            bail!("{} isn't a model packed by faq/pack-model.mjs", path.display());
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
            bail!("{}'s vocabulary isn't {id}'s", path.display());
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

#[derive(Serialize, Deserialize, Clone)]
pub struct Settings {
    /// The embedding model's file, next to router.json, and the tokenizer it was packed with.
    pub embedder: String,
    pub tokenizer: String,
    /// Weight of each earlier user turn relative to the next (see `Embedder::embed_turns`).
    pub decay: f32,
    /// No package when the best domain scores under this (cosine to its nearest centroid).
    pub threshold: f32,
    /// Domains within this of the best are picked too, and mixed with it.
    pub margin: f32,
    /// Domains the base model answers by itself, though they are still told apart from the others: a package
    /// can make it worse where the base already does well (chit-chat's, trained on dialogues between two
    /// people, has the assistant play one and invent a life).
    #[serde(default)]
    pub base_only: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct RouterFile {
    #[serde(flatten)]
    settings: Settings,
    dims: usize,
    domains: Vec<String>,
    /// The domain (index into `domains`) of each row of `centroids`.
    owner: Vec<usize>,
    /// Set by `publish`: the package each domain is answered with.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    packages: BTreeMap<String, Published>,
}

/// A package as published: `path` (relative to the server, named by a hash of its contents so it can be cached
/// for good) holds `files`.
#[derive(Serialize, Deserialize, Clone)]
pub struct Published {
    pub name: String,
    pub path: String,
    pub files: Vec<String>,
    pub bytes: usize,
    pub rank: usize,
}

pub struct Router {
    pub settings: Settings,
    pub domains: Vec<String>,
    owner: Vec<usize>,
    centroids: Vec<f32>,
    pub embedder: Embedder,
}

impl Router {
    /// The `base_only` domains of the router in `dir`, if there is one.
    pub fn base_only_of(dir: &Path) -> Vec<String> {
        std::fs::read(dir.join("router.json")).ok().and_then(|b| serde_json::from_slice::<RouterFile>(&b).ok()).map_or(Vec::new(), |f| f.settings.base_only)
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
        Ok(Self { settings: f.settings, domains: f.domains, owner: f.owner, centroids, embedder })
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let f = RouterFile { settings: self.settings.clone(), dims: self.embedder.dims, domains: self.domains.clone(), owner: self.owner.clone(), packages: BTreeMap::new() };
        std::fs::write(dir.join("router.json"), serde_json::to_string_pretty(&f)?)?;
        let c = Tensor::from_slice(&self.centroids, (self.owner.len(), self.embedder.dims), &Device::Cpu)?.to_dtype(DType::F16)?;
        candle_core::safetensors::save(&[("centroids", c)].into_iter().collect(), dir.join("router.safetensors"))?;
        Ok(())
    }

    /// Every domain's score (its nearest centroid's cosine to `v`), best first.
    pub fn scores(&self, v: &[f32]) -> Vec<(usize, f32)> {
        scores(&self.centroids, &self.owner, self.domains.len(), v)
    }

    /// The domains to use for a conversation (its user turns, oldest first), with every domain's score.
    pub fn route(&self, turns: &[&str]) -> (Vec<String>, Vec<(String, f32)>) {
        let s = self.scores(&self.embedder.embed_turns(turns, self.settings.decay));
        let picked = pick(&s, &self.settings).into_iter().map(|d| self.domains[d].clone()).collect();
        (picked, s.into_iter().map(|(d, x)| (self.domains[d].clone(), x)).collect())
    }
}

fn scores(centroids: &[f32], owner: &[usize], n_domains: usize, v: &[f32]) -> Vec<(usize, f32)> {
    let mut best = vec![f32::MIN; n_domains];
    for (c, &d) in centroids.chunks(v.len()).zip(owner) {
        best[d] = best[d].max(dot(c, v));
    }
    let mut s: Vec<(usize, f32)> = best.into_iter().enumerate().collect();
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    s
}

fn pick(scores: &[(usize, f32)], s: &Settings) -> Vec<usize> {
    let Some(&(_, best)) = scores.first() else { return vec![] };
    if best < s.threshold {
        return vec![];
    }
    scores.iter().take_while(|x| x.1 >= best - s.margin).map(|x| x.0).collect()
}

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
    /// The embedding model, packed by `faq/pack-model.mjs` (potion-base-8M), copied next to the router.
    pub embedder: PathBuf,
    /// Folder of domain folders, each with train.jsonl and eval.jsonl.
    pub data: PathBuf,
    /// Questions that belong to no domain, one a line, for choosing and testing the threshold.
    pub offtopic: Option<PathBuf>,
    pub centroids: usize,
    /// User turns embedded per domain at most.
    pub max_turns: usize,
    pub decay: f32,
    pub margin: f32,
    pub out: PathBuf,
}

/// One test question: its domain (None: off-topic), whether it is a conversation's first user turn, and its
/// user turns up to it.
struct Query {
    domain: Option<usize>,
    first: bool,
    turns: Vec<String>,
}

/// Builds a router from every domain folder in `s.data` (except `mixed`, which only has test questions), tests
/// it on their held-out conversations, and saves it to `s.out`. The threshold is chosen on the first half of
/// the test questions and reported on the second, as `search` does.
pub fn build(s: &BuildSettings, on: &mut dyn FnMut(String)) -> Result<Router> {
    let embedder = Embedder::load_packed(&s.embedder, EMBEDDER)?;
    let dims = embedder.dims;
    let mut domains: Vec<(String, PathBuf)> = std::fs::read_dir(&s.data)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("train.jsonl").is_file() && p.join("eval.jsonl").is_file())
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .collect();
    domains.sort();
    if domains.is_empty() {
        bail!("no domain folders (with train.jsonl and eval.jsonl) in {}", s.data.display());
    }
    let names: Vec<String> = domains.iter().map(|d| d.0.clone()).collect();

    // Index: each domain's distinct user turns, a random `max_turns` of them, embedded alone.
    let (mut index, mut index_owner) = (Vec::new(), Vec::new());
    let (mut centroids, mut owner) = (Vec::new(), Vec::new());
    for (d, (name, dir)) in domains.iter().enumerate() {
        let mut seen = HashSet::new();
        let mut turns: Vec<String> = user_turns(&dir.join("train.jsonl"))?.into_iter().flatten().filter(|t| seen.insert(t.clone())).collect();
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
                    queries.push(Query { domain: Some(d), first: k == 0, turns: conv[..=k].to_vec() });
                }
            }
        }
    }
    if let Some(f) = &s.offtopic {
        for l in std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?.lines().filter(|l| !l.trim().is_empty()) {
            queries.push(Query { domain: None, first: true, turns: vec![l.to_string()] });
        }
    }
    // Alternate halves within each kind of question, so both halves hold every domain.
    let half: Vec<bool> = {
        let mut count = std::collections::HashMap::new();
        queries.iter().map(|q| {
            let c = count.entry((q.domain, q.first)).or_insert(0usize);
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
    for k in [1usize, 4].into_iter().filter(|&k| k < s.centroids) {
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
        methods.push((format!("{k} centroid{} a domain", if k == 1 { "" } else { "s" }), Box::new(move |v: &[f32]| scores(&c, &o, nd, v))));
    }
    {
        let (c, o) = (centroids.clone(), owner.clone());
        methods.push((format!("{} centroids a domain (saved)", s.centroids), Box::new(move |v: &[f32]| scores(&c, &o, nd, v))));
    }
    methods.push(("every stored turn (5 nearest)".into(), Box::new(knn)));

    on(String::new());
    let n_first = queries.iter().filter(|q| q.domain.is_some() && q.first).count();
    let n_later = queries.iter().filter(|q| q.domain.is_some() && !q.first).count();
    let n_off = queries.iter().filter(|q| q.domain.is_none()).count();
    on(format!(
        "Right domain first, on held-out user turns ({n_first} first turns, {n_later} later ones; later turns alone and with \
         the earlier ones at decay {}):",
        s.decay
    ));
    on(format!("{:34}{:>12}{:>14}{:>14}", "", "first turn", "later, alone", "later, ctx"));
    let mut saved_scores = None;
    for (name, f) in &methods {
        let (sa, sc) = (par_map(queries.len(), |i| f(&alone[i])), par_map(queries.len(), |i| f(&ctx[i])));
        let acc = |sc: &[Vec<(usize, f32)>], first: bool| {
            let qs: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].domain.is_some() && queries[i].first == first).collect();
            100.0 * qs.iter().filter(|&&i| Some(sc[i][0].0) == queries[i].domain).count() as f64 / qs.len().max(1) as f64
        };
        on(format!("{name:34}{:>11.1}%{:>13.1}%{:>13.1}%", acc(&sc, true), acc(&sa, false), acc(&sc, false)));
        if name.ends_with("(saved)") {
            saved_scores = Some(sc);
        }
    }
    let sc = saved_scores.unwrap();

    // Per domain, with the saved centroids and context.
    on(String::new());
    on("Per domain (saved centroids, with context), all user turns:".into());
    for (d, n) in names.iter().enumerate() {
        let qs: Vec<usize> = (0..queries.len()).filter(|&i| queries[i].domain == Some(d)).collect();
        let mut to = vec![0usize; nd];
        qs.iter().for_each(|&i| to[sc[i][0].0] += 1);
        let parts: Vec<String> = names.iter().zip(&to).filter(|x| *x.1 > 0).map(|(m, c)| format!("{m} {:.1}%", 100.0 * *c as f64 / qs.len() as f64)).collect();
        on(format!("  {n:10} ({:>4}) → {}", qs.len(), parts.join(", ")));
    }

    // Threshold: on the first half, the one that best separates in-domain questions (accepted) from off-topic
    // ones (turned away), counting a missed in-domain turn twice: a package on an off-topic question still answers
    // it in the same model's voice, but a missed one loses what the package knows.
    let mut threshold = 0.0;
    if n_off > 0 {
        let rates = |t: f32, h: bool| -> (f64, f64) {
            let (mut inn, mut inn_ok, mut off, mut off_ok) = (0, 0, 0, 0);
            for (i, q) in queries.iter().enumerate().filter(|(i, _)| half[*i] == h) {
                let ok = sc[i][0].1 >= t;
                if q.domain.is_some() {
                    inn += 1;
                    inn_ok += ok as usize;
                } else {
                    off += 1;
                    off_ok += !ok as usize;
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
        threshold = tied[tied.len() / 2];
        let (a, r) = rates(threshold, true);
        on(String::new());
        on(format!("Cut-off {threshold:.3} (chosen on the first half). On the second half: {a:.1}% of in-domain turns get a package, {r:.1}% of off-topic questions don't."));
        let mut off: Vec<(f32, &str)> = queries.iter().enumerate().filter(|(_, q)| q.domain.is_none()).map(|(i, q)| (sc[i][0].1, q.turns[0].as_str())).collect();
        off.sort_by(|a, b| b.0.total_cmp(&a.0));
        on("Off-topic questions that scored highest:".into());
        for (x, t) in off.iter().take(5) {
            let i = queries.iter().position(|q| q.domain.is_none() && q.turns[0] == *t).unwrap();
            on(format!("  {x:.3} {:10} {t}", names[sc[i][0].0]));
        }
    }

    let settings = Settings { embedder: "embedder.bin".into(), tokenizer: EMBEDDER.into(), decay: s.decay, threshold, margin: s.margin, base_only: s.base_only.clone() };
    let router = Router { settings, domains: names, owner, centroids, embedder };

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
    router.save(&s.out)?;
    std::fs::copy(&s.embedder, s.out.join("embedder.bin"))?;
    on(format!("\nSaved {} and router.safetensors ({} KB).", s.out.join("router.json").display(), router.owner.len() * dims * 2 / 1024));
    Ok(router)
}

// --- Publishing and the client -----------------------------------------------------------------------------

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// Writes what the cloud serves into `out`: `router/` (router.json listing each domain's package, the
/// centroids and the embedder) and `packs/<package>-<hash>/` (pack.json and pack.q4.safetensors) for the
/// smallest package of each domain. Package folders are named by their contents, so they never change once
/// uploaded; router.json is the one file to check for updates.
pub fn publish(packs: &Path, out: &Path, on: &mut dyn FnMut(String)) -> Result<()> {
    let f: RouterFile = serde_json::from_slice(&std::fs::read(packs.join("router.json")).with_context(|| format!("no router in {}: run `route-build`", packs.display()))?)?;
    let mut packages = BTreeMap::new();
    for (d, dir) in packages_for(packs, &f.domains, &f.settings.base_only) {
        let Some(dir) = dir else {
            on(format!("{d}: answered by the base model alone"));
            continue;
        };
        let (pack, info) = pack::Package::load(&dir, &Device::Cpu)?;
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let tmp = out.join("packs").join(format!("{name}.tmp"));
        pack.save_q4(&tmp, &info)?;
        let bytes = std::fs::read(tmp.join("pack.q4.safetensors"))?;
        let path = format!("packs/{name}-{:08x}", fnv64(&bytes) as u32);
        let dest = out.join(&path);
        if dest.exists() {
            std::fs::remove_dir_all(&dest)?;
        }
        std::fs::rename(&tmp, &dest)?;
        let total = bytes.len() + std::fs::metadata(dest.join("pack.json"))?.len() as usize;
        on(format!("{d}: {name} at 4 bits, {:.2} MB -> {path}", total as f64 / 1e6));
        packages.insert(d, Published { name, path, files: vec!["pack.json".into(), "pack.q4.safetensors".into()], bytes: total, rank: info.rank });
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
    std::fs::copy(packs.join(&f.settings.embedder), r.join(&f.settings.embedder))?;
    std::fs::write(r.join("router.json"), serde_json::to_string_pretty(&RouterFile { packages, ..f })?)?;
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

/// Asks the router at `server` (e.g. https://packs.example.com) which packages a conversation needs.
pub fn ask_remote(server: &str, turns: &[String]) -> Result<RemoteRoute> {
    let url = format!("{}/route", server.trim_end_matches('/'));
    let body = serde_json::json!({ "turns": turns }).to_string();
    let r = ureq::post(&url).set("content-type", "application/json").timeout(std::time::Duration::from_secs(20)).send_string(&body);
    let text = match r {
        Ok(r) => r.into_string()?,
        Err(ureq::Error::Status(code, r)) => bail!("{url}: {code} {}", r.into_string().unwrap_or_default()),
        Err(e) => bail!("{url}: {e}"),
    };
    serde_json::from_str(&text).with_context(|| format!("{url} answered {text:.200}"))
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
