//! Distill a large model into a tiny Llama next-word predictor (up to 5MB at int8).
//!
//! - **Corpus**: the teacher writes training text itself (`generate`), seeded with snippets of real text, since
//!   the real text available is far too little to train from scratch.
//! - **Vocabulary**: the student keeps the teacher's tokenizer but only its most frequent tokens on the training
//!   text; every other token becomes UNK (student id 0). Student id i > 0 is teacher id `Vocab::teacher_ids[i]`.
//! - **Loss**: cross-entropy against the teacher's next-token distribution (as in `heal`), with the probability
//!   of tokens outside the kept vocabulary going to UNK, mixed with plain next-token cross-entropy:
//!   `alpha · distill + (1 - alpha) · CE`. `alpha = 0` is plain training, for comparison. Only the teacher's
//!   `TOP_K` most likely student tokens are kept per position. Text the teacher writes while training is scored
//!   as it's written and the scores kept with it, so the teacher never reruns on a sample drawn again.
//! - **Evaluation** on held-out text split in two like `search` (the first half picks the checkpoint, the second
//!   reports): perplexity over the student's vocabulary (UNK included), top-1/top-3 next-token accuracy, and
//!   top-1/top-3 next-word accuracy, where a word is a run of letters predicted with a small beam search. A
//!   word trigram model of the same size is the baseline.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

use crate::muon::Muon;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::model::{AttnWeights, Config, KvCache, Masks, MlpWeights, Model};
use crate::trigram::Trigram;
use crate::{Common, Lcg, load_as, perplexity};

// ---------------------------------------------------------------------------------------------- corpus

pub struct CorpusSettings {
    /// The teacher (model id, GPU).
    pub common: Common,
    /// Real text to take the opening of each sample from.
    pub seeds: PathBuf,
    pub out: PathBuf,
    /// Tokens to generate in total.
    pub tokens: usize,
    /// Samples written in parallel, and tokens per sample (after its seed).
    pub batch: usize,
    pub len: usize,
    pub seed_len: usize,
}

/// Samples one token per row of `logits` `[b, vocab]` (f32) on the device: at each row's temperature `temps`
/// `[b, 1]`, among the tokens at least `min_p` times as likely as the row's most likely one (min-p sampling).
/// Uses the Gumbel-max trick, so nothing but the chosen ids leaves the GPU.
pub fn sample(logits: &Tensor, temps: &Tensor, min_p: f64) -> candle_core::Result<Tensor> {
    let max = logits.max_keepdim(1)?;
    let keep = logits.broadcast_ge(&(max + min_p.ln())?)?;
    let u = Tensor::rand(1e-20f32, 1.0, logits.shape(), logits.device())?;
    let gumbel = u.log()?.neg()?.log()?.neg()?;
    let z = (logits.broadcast_div(temps)? + gumbel)?;
    let z = keep.where_cond(&z, &Tensor::full(f32::NEG_INFINITY, logits.shape(), logits.device())?)?;
    z.argmax(1)
}

/// Continues every row of `prompts` `[b, p]` by `n` tokens sampled from `model` (see `sample`), using the KV cache.
/// `forbid` (`[vocab]`, 0 or -inf) is added to the logits to rule tokens out. Returns `[b, p + n]`. `seen` gets the
/// model's logits `[b, t, vocab]` as they're computed, for every position but the last, in order.
pub fn continue_batch(
    model: &Model,
    prompts: &Tensor,
    n: usize,
    temps: &Tensor,
    min_p: f64,
    forbid: Option<&Tensor>,
    seen: &mut dyn FnMut(&Tensor) -> candle_core::Result<()>,
) -> candle_core::Result<Tensor> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let mut cache = KvCache::new();
    let mut logits = model.forward_cached(prompts, &none, &mut cache)?;
    seen(&logits)?;
    let mut out = vec![prompts.clone()];
    for i in 0..n {
        let mut last = logits.narrow(1, logits.dim(1)? - 1, 1)?.squeeze(1)?.to_dtype(DType::F32)?;
        if let Some(f) = forbid {
            last = last.broadcast_add(f)?;
        }
        let next = sample(&last, temps, min_p)?.unsqueeze(1)?;
        out.push(next.clone());
        if i + 1 < n {
            logits = model.forward_cached(&next, &none, &mut cache)?;
            seen(&logits)?;
        }
    }
    Tensor::cat(&out, 1)
}

/// Random snippets of `seed_ids` to start samples from, `len` tokens each.
fn seed_batch(seed_ids: &[u32], b: usize, len: usize, rng: &mut Lcg) -> Vec<Vec<u32>> {
    (0..b).map(|_| {
        let p = (rng.next() * (seed_ids.len() - len) as f32) as usize;
        seed_ids[p..p + len].to_vec()
    }).collect()
}

/// Temperatures between 0.6 and 1.0, one per sample, as `[b, 1]` on `device`.
fn temps(b: usize, rng: &mut Lcg, device: &Device) -> candle_core::Result<Tensor> {
    Tensor::from_vec((0..b).map(|_| 0.6 + 0.4 * rng.next()).collect::<Vec<f32>>(), (b, 1), device)
}

/// Has the teacher write `s.tokens` tokens of text to `s.out`, in samples that each continue a random
/// `seed_len`-token snippet of `s.seeds` (the snippet itself isn't written), at temperatures between 0.6 and 1.0
/// with min-p 0.05. Samples are separated by blank lines. Returns the number of bytes written. (`tiny` doesn't
/// need this: it generates as it trains. A fixed corpus is for repeatable experiments.)
pub fn generate(s: &CorpusSettings, stop: &AtomicBool, mut on: impl FnMut(String, f32)) -> Result<usize> {
    on(format!("Loading {}", s.common.model), 0.0);
    let (model, tok) = load_as(&s.common, None)?;
    let text = std::fs::read_to_string(&s.seeds).with_context(|| format!("reading {}", s.seeds.display()))?;
    let seed_ids = encode(&tok, &text)?;
    if seed_ids.len() < s.seed_len * 2 {
        bail!("{} is too short to take seeds from", s.seeds.display());
    }
    let len = s.len.min(model.cfg.max_position_embeddings - s.seed_len);
    let mut rng = Lcg(1234);
    let (mut made, mut out) = (0usize, String::new());
    let started = Instant::now();
    while made < s.tokens && !stop.load(Ordering::Relaxed) {
        let seeds = seed_batch(&seed_ids, s.batch, s.seed_len, &mut rng);
        let prompts = Tensor::from_vec(seeds.concat(), (s.batch, s.seed_len), &model.device)?;
        let rows = continue_batch(&model, &prompts, len, &temps(s.batch, &mut rng, &model.device)?, 0.05, None, &mut |_| Ok(()))?.to_vec2::<u32>()?;
        for r in rows {
            made += len;
            out.push_str(tok.decode(&r[s.seed_len..], false).map_err(anyhow::Error::msg)?.trim());
            out.push_str("\n\n");
        }
        let rate = made as f64 / started.elapsed().as_secs_f64();
        on(format!("{made} of {} tokens ({:.1} MB, {rate:.0} tokens/s)", s.tokens, out.len() as f64 / 1e6), (made as f32 / s.tokens as f32).min(1.0));
    }
    std::fs::write(&s.out, &out).with_context(|| format!("writing {}", s.out.display()))?;
    Ok(out.len())
}

// ---------------------------------------------------------------------------------------------- vocabulary

/// The student's vocabulary: student id 0 is UNK, student id i > 0 is teacher id `teacher_ids[i]`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Vocab {
    pub teacher_ids: Vec<u32>,
    /// The teacher (Hugging Face id or folder) whose tokenizer the ids are in. Missing in students saved
    /// before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher: Option<String>,
}

impl Vocab {
    /// The `size - 1` most frequent teacher ids in `streams` (ties by id), plus UNK. If `streams` has fewer
    /// distinct ids, the rest are filled with unseen ids below `teacher_vocab` in id order, so text the vocabulary
    /// was not built from still needs fewer UNKs (hashed embeddings give such tokens a vector from their spelling).
    pub fn build(streams: &[Vec<u32>], size: usize, teacher_vocab: usize) -> Self {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &t in streams.iter().flatten() {
            *counts.entry(t).or_default() += 1;
        }
        let mut v: Vec<(u32, usize)> = counts.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut teacher_ids = vec![u32::MAX];
        teacher_ids.extend(v.into_iter().take(size.saturating_sub(1)).map(|x| x.0));
        let seen: std::collections::HashSet<u32> = teacher_ids.iter().copied().collect();
        let room = size.saturating_sub(teacher_ids.len());
        teacher_ids.extend((0..teacher_vocab as u32).filter(|t| !seen.contains(t)).take(room));
        Self { teacher_ids, teacher: None }
    }

    /// Student id → teacher id, `None` for UNK.
    pub fn tokenizer_ids(&self) -> Vec<Option<u32>> {
        self.teacher_ids.iter().enumerate().map(|(i, &t)| (i > 0).then_some(t)).collect()
    }

    pub fn len(&self) -> usize {
        self.teacher_ids.len()
    }

    /// Teacher id → student id (0 for UNK), as a table over the teacher's vocabulary.
    pub fn table(&self, teacher_vocab: usize) -> Vec<u32> {
        let mut t = vec![0u32; teacher_vocab];
        for (s, &id) in self.teacher_ids.iter().enumerate().skip(1) {
            t[id as usize] = s as u32;
        }
        t
    }

    /// Share of tokens in `streams` the vocabulary covers (not UNK).
    pub fn coverage(&self, streams: &[Vec<u32>], table: &[u32]) -> f64 {
        let (hit, n) = streams.iter().flatten().fold((0usize, 0usize), |(h, n), &t| (h + (table[t as usize] != 0) as usize, n + 1));
        hit as f64 / n.max(1) as f64
    }
}

// ---------------------------------------------------------------------------------------------- hashed embeddings

/// Most features a token's embedding is built from; long tokens keep the whole-token feature and their trigrams
/// and bigrams first.
pub const MAX_FEATURES: usize = 24;

/// 32-bit FNV-1a of `s`'s UTF-8 bytes (simple to repeat in JavaScript).
pub fn fnv1a(s: &str) -> u32 {
    s.bytes().fold(0x811c_9dc5, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193))
}

/// The hash buckets a token's embedding sums, with their weights: the whole token, then the character
/// trigrams, bigrams and single characters of `<token>`, hashed into `buckets`, each weighted `1/√count`
/// (repeats add up).
pub fn hash_features(token: &str, buckets: usize) -> Vec<(u32, f32)> {
    let chars: Vec<char> = std::iter::once('<').chain(token.chars()).chain(std::iter::once('>')).collect();
    let mut grams = vec![format!("#{token}")];
    for n in [3, 2, 1] {
        grams.extend(chars.windows(n).filter(|w| n > 1 || (w[0] != '<' && w[0] != '>')).map(|w| w.iter().collect::<String>()));
    }
    grams.truncate(MAX_FEATURES);
    let w = 1.0 / (grams.len() as f32).sqrt();
    let mut out: Vec<(u32, f32)> = Vec::new();
    for g in &grams {
        let b = fnv1a(g) % buckets as u32;
        match out.iter_mut().find(|(o, _)| *o == b) {
            Some(e) => e.1 += w,
            None => out.push((b, w)),
        }
    }
    out
}

/// Token embeddings computed from the tokens' spelling instead of stored, so the vocabulary can grow without the
/// model growing. Each token's vector is the weighted sum of shared learned rows for its hashed character n-grams
/// (`hash_features`), plus a learned row of its own for the `own` most frequent tokens (student ids below `own`,
/// UNK included; student ids are in order of frequency).
pub struct HashEmbed {
    /// Bucket ids `[vocab · MAX_FEATURES]` (u32) and their weights `[vocab, MAX_FEATURES, 1]`, 0 for padding.
    idx: Tensor,
    w: Tensor,
    vocab: usize,
    pub grams: candle_core::Var,
    pub own: candle_core::Var,
}

/// How a hashed embedding was built, saved next to the student as `hash_embed.json`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct HashSpec {
    pub buckets: usize,
    pub own: usize,
    pub max_features: usize,
}

impl HashEmbed {
    /// `tokens[i]`: student id i's token as the tokenizer spells it, `None` for UNK (which gets no features).
    pub fn new(tokens: &[Option<String>], spec: HashSpec, hidden: usize, dev: &Device) -> Result<Self> {
        if spec.own == 0 || spec.buckets == 0 {
            bail!("hashed embeddings need at least one bucket and one token of its own (UNK)");
        }
        let (vocab, k) = (tokens.len(), MAX_FEATURES);
        let (mut idx, mut w) = (vec![0u32; vocab * k], vec![0f32; vocab * k]);
        for (i, t) in tokens.iter().enumerate() {
            for (j, (b, x)) in t.as_deref().map(|t| hash_features(t, spec.buckets)).unwrap_or_default().into_iter().enumerate() {
                (idx[i * k + j], w[i * k + j]) = (b, x);
            }
        }
        Ok(Self {
            idx: Tensor::new(idx, dev)?,
            w: Tensor::from_vec(w, (vocab, k, 1), dev)?,
            vocab,
            grams: candle_core::Var::randn(0f32, 0.02, (spec.buckets, hidden), dev)?,
            own: candle_core::Var::zeros((spec.own.min(vocab), hidden), DType::F32, dev)?,
        })
    }

    /// The full table `[vocab, hidden]`, differentiable with respect to `grams` and `own`.
    pub fn table(&self) -> candle_core::Result<Tensor> {
        let (g, own) = (self.grams.as_tensor(), self.own.as_tensor());
        let h = g.dim(1)?;
        let e = g.index_select(&self.idx, 0)?.reshape((self.vocab, MAX_FEATURES, h))?.broadcast_mul(&self.w)?.sum(1)?;
        let rest = self.vocab - own.dim(0)?;
        if rest == 0 { e + own } else { e + Tensor::cat(&[own, &Tensor::zeros((rest, h), DType::F32, own.device())?], 0)? }
    }

    /// Saves the learned rows (`grams`, `own`) and the spec into `dir`.
    pub fn save(&self, spec: HashSpec, dir: &Path) -> Result<()> {
        let rows = HashMap::from([("grams".to_string(), self.grams.as_tensor().clone()), ("own".to_string(), self.own.as_tensor().clone())]);
        candle_core::safetensors::save(&rows, dir.join("hash_embed.safetensors"))?;
        std::fs::write(dir.join("hash_embed.json"), serde_json::to_string_pretty(&spec)?)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------- word head

/// Word positions a training step's word loss uses at most (picked at random among the batch's word starts).
pub const WORD_POSITIONS: usize = 1024;

/// The `n` most frequent words in `texts` (runs of letters after a space, as `word_cases` finds them), sorted, so
/// the words starting with a prefix are a contiguous range.
pub fn lexicon(texts: &[&str], n: usize) -> Vec<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for text in texts {
        for (i, c) in text.char_indices() {
            if c == ' ' && text[i + 1..].chars().next().is_some_and(char::is_alphabetic) {
                let rest = &text[i + 1..];
                let end = rest.find(|c: char| !c.is_alphabetic()).unwrap_or(rest.len());
                *counts.entry(&rest[..end]).or_default() += 1;
            }
        }
    }
    let mut v: Vec<(&str, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let mut words: Vec<String> = v.into_iter().take(n).map(|(w, _)| w.to_string()).collect();
    words.sort();
    words
}

/// How a word head was built, saved next to the student as `word_head.json`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WordSpec {
    pub prefix_buckets: usize,
    /// The lexicon, sorted.
    pub words: Vec<String>,
}

/// Scores whole words in one step instead of assembling them from tokens by beam search, and takes the half-typed
/// word as input. A word's output vector is built from its spelling with the student's own hashed embedding rows
/// (`HashEmbed`): its features are those of the token spelled " word", so a word that is one token scores by that
/// token's embedding, its own row included, and the head adds only a learned bias per hash bucket. The typed
/// prefix becomes a vector from its own hashed rows, added to the model's final state before scoring; the
/// softmax covers only the words starting with it. So while a word is typed the transformer needn't run again.
pub struct WordHead {
    pub spec: WordSpec,
    index: HashMap<String, u32>,
    /// Each word's features over the shared rows `[n · MAX_FEATURES]`, their weights `[n, MAX_FEATURES, 1]`, and
    /// its own row (the token's, or the zero row after them) `[n]`.
    idx: Tensor,
    w: Tensor,
    own_sel: Tensor,
    /// A learned bias per shared bucket `[buckets]`, summed over a word's features like its vector.
    pub bias: candle_core::Var,
    /// Rows for the typed prefix's features `[prefix_buckets, hidden]`.
    pub prefix: candle_core::Var,
}

/// The word's spelling as the byte-level tokenizer spells a token: each UTF-8 byte as its alphabet character.
fn byte_level(s: &str, chars: &[char]) -> String {
    s.bytes().map(|b| chars[b as usize]).collect()
}

impl WordHead {
    /// For a student with hashed embeddings `emb` (built with `hash`), whose token spellings are `tokens` (student
    /// id → spelling, as `token_strings` gives).
    pub fn new(spec: WordSpec, tokens: &[Option<String>], emb: &HashEmbed, hash: HashSpec, dev: &Device) -> Result<Self> {
        let (n, k, h) = (spec.words.len(), MAX_FEATURES, emb.grams.as_tensor().dim(1)?);
        if n == 0 {
            bail!("the word head's lexicon is empty");
        }
        let n_own = emb.own.as_tensor().dim(0)?;
        let by_spelling: HashMap<&str, u32> = tokens.iter().enumerate().filter_map(|(i, t)| Some((t.as_deref()?, i as u32))).collect();
        let chars = crate::web::byte_chars();
        let (mut idx, mut w, mut own) = (vec![0u32; n * k], vec![0f32; n * k], vec![n_own as u32; n]);
        for (i, word) in spec.words.iter().enumerate() {
            let spelled = byte_level(&format!(" {word}"), &chars);
            for (j, (b, x)) in hash_features(&spelled, hash.buckets).into_iter().enumerate() {
                (idx[i * k + j], w[i * k + j]) = (b, x);
            }
            if let Some(&t) = by_spelling.get(spelled.as_str())
                && (t as usize) < n_own
            {
                own[i] = t;
            }
        }
        Ok(Self {
            index: spec.words.iter().enumerate().map(|(i, w)| (w.clone(), i as u32)).collect(),
            idx: Tensor::new(idx, dev)?,
            w: Tensor::from_vec(w, (n, k, 1), dev)?,
            own_sel: Tensor::new(own, dev)?,
            bias: candle_core::Var::zeros(hash.buckets, DType::F32, dev)?,
            prefix: candle_core::Var::zeros((spec.prefix_buckets, h), DType::F32, dev)?,
            spec,
        })
    }

    pub fn word_id(&self, word: &str) -> Option<u32> {
        self.index.get(word).copied()
    }

    /// Every word's output vector `[n, hidden]` and bias `[n]`, from `emb`'s current rows.
    pub fn table(&self, emb: &HashEmbed) -> candle_core::Result<(Tensor, Tensor)> {
        let (g, own) = (emb.grams.as_tensor(), emb.own.as_tensor());
        let (n, h) = (self.spec.words.len(), g.dim(1)?);
        let u = g.index_select(&self.idx, 0)?.reshape((n, MAX_FEATURES, h))?.broadcast_mul(&self.w)?.sum(1)?;
        let own = Tensor::cat(&[own, &Tensor::zeros((1, h), DType::F32, own.device())?], 0)?.index_select(&self.own_sel, 0)?;
        let b = self.bias.as_tensor().index_select(&self.idx, 0)?.reshape((n, MAX_FEATURES, 1))?.mul(&self.w)?.sum(1)?.squeeze(1)?;
        Ok(((u + own)?, b))
    }

    /// The range of words (indices into the sorted lexicon) starting with `prefix`.
    pub fn range(&self, prefix: &str) -> (u32, u32) {
        let w = &self.spec.words;
        let lo = w.partition_point(|x| x.as_str() < prefix);
        let hi = lo + w[lo..].partition_point(|x| x.starts_with(prefix));
        (lo as u32, hi as u32)
    }

    /// The vectors the typed prefixes add to the final state `[p, hidden]` (zero for an empty prefix).
    fn prefix_vecs(&self, prefixes: &[&str]) -> candle_core::Result<Tensor> {
        let (p, k, pre) = (prefixes.len(), MAX_FEATURES, self.prefix.as_tensor());
        let (mut idx, mut w) = (vec![0u32; p * k], vec![0f32; p * k]);
        for (i, x) in prefixes.iter().enumerate().filter(|(_, x)| !x.is_empty()) {
            for (j, (b, v)) in hash_features(&format!("^{x}"), self.spec.prefix_buckets).into_iter().enumerate() {
                (idx[i * k + j], w[i * k + j]) = (b, v);
            }
        }
        let dev = pre.device();
        pre.index_select(&Tensor::new(idx, dev)?, 0)?.reshape((p, k, pre.dim(1)?))?.broadcast_mul(&Tensor::from_vec(w, (p, k, 1), dev)?)?.sum(1)
    }

    /// Log-probabilities `[p, n]` of every word after final states `hidden` `[p, hidden]` with `prefixes` typed: the
    /// softmax runs over the words starting with each prefix, and the rest get -1e9.
    pub fn log_probs(&self, hidden: &Tensor, prefixes: &[&str], table: &(Tensor, Tensor)) -> candle_core::Result<Tensor> {
        let dev = hidden.device();
        let x = (hidden + self.prefix_vecs(prefixes)?)?;
        let logits = x.matmul(&table.0.t()?)?.broadcast_add(&table.1.unsqueeze(0)?)?;
        let (lo, hi): (Vec<u32>, Vec<u32>) = prefixes.iter().map(|p| self.range(p)).unzip();
        let n = self.spec.words.len() as u32;
        let at = Tensor::arange(0u32, n, dev)?.unsqueeze(0)?;
        let inside = at.broadcast_ge(&Tensor::new(lo, dev)?.unsqueeze(1)?)?.mul(&at.broadcast_lt(&Tensor::new(hi, dev)?.unsqueeze(1)?)?)?;
        let masked = inside.where_cond(&logits, &Tensor::full(-1e9f32, logits.shape(), dev)?)?;
        candle_nn::ops::log_softmax(&masked, D::Minus1)
    }

    /// The (flattened position, word) pairs of `rows` (student ids, each a window whose position t predicts token
    /// t + 1) where a lexicon word starts at the next token and ends inside the window, and the words themselves.
    pub fn targets(&self, rows: &[Vec<u32>], wt: &WordTokens) -> Vec<(usize, u32, String)> {
        let mut out = Vec::new();
        for (r, ids) in rows.iter().enumerate() {
            let per_row = ids.len() - 1;
            let mut i = 1;
            while i < ids.len() {
                if !wt.start[ids[i] as usize] {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                while j < ids.len() && wt.cont[ids[j] as usize] {
                    j += 1;
                }
                if j < ids.len() {
                    let word = ids[i..j].iter().map(|&t| wt.text[t as usize].as_str()).collect::<String>().trim_start().to_string();
                    if let Some(k) = self.word_id(&word) {
                        out.push((r * per_row + i - 1, k, word));
                    }
                }
                i = j;
            }
        }
        out
    }

    /// Saves the bias and prefix rows and the spec into `dir`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let rows = HashMap::from([("bias".to_string(), self.bias.as_tensor().clone()), ("prefix".to_string(), self.prefix.as_tensor().clone())]);
        candle_core::safetensors::save(&rows, dir.join("word_head.safetensors"))?;
        std::fs::write(dir.join("word_head.json"), serde_json::to_string(&self.spec)?)?;
        Ok(())
    }

    /// Bytes the head adds at int8 like the model (the bias stays f32), with its lexicon (one byte between words).
    pub fn bytes(&self) -> usize {
        let (pb, h) = (self.spec.prefix_buckets, self.prefix.as_tensor().dim(1).unwrap_or(0));
        4 * self.bias.as_tensor().elem_count() + pb * h + 4 * pb + self.spec.words.iter().map(|w| w.len() + 1).sum::<usize>()
    }
}

/// Top-1 and top-3 next-word accuracy of a word-head student on `cases`, with the first `letters` letters of each word
/// typed (at most all but its last): one forward pass per case, then the word head over the words they fit.
pub fn head_accuracy(model: &Model, head: &WordHead, emb: &HashEmbed, encode: &dyn Fn(&str) -> Result<Vec<u32>>, cases: &[WordCase], max_ctx: usize, letters: usize) -> Result<(f64, f64)> {
    let table = head.table(emb)?;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let (mut h1, mut h3) = (0usize, 0usize);
    for c in cases {
        let ids = encode(&c.context)?;
        let ids = if ids.is_empty() { vec![0] } else { ids };
        let ctx = &ids[ids.len().saturating_sub(max_ctx)..];
        let hidden = model.forward_hidden(&Tensor::new(ctx, &model.device)?.unsqueeze(0)?, &none)?;
        let last = hidden.squeeze(0)?.narrow(0, ctx.len() - 1, 1)?;
        let prefix = typed(&c.word, letters);
        let lp = head.log_probs(&last, &[prefix.as_str()], &table)?.squeeze(0)?.to_vec1::<f32>()?;
        let (lo, hi) = head.range(&prefix);
        let mut best: Vec<usize> = (lo as usize..hi as usize).collect();
        if !best.is_empty() {
            let k = 2.min(best.len() - 1);
            best.select_nth_unstable_by(k, |a, b| lp[*b].total_cmp(&lp[*a]));
        }
        best.truncate(3);
        best.sort_by(|a, b| lp[*b].total_cmp(&lp[*a]));
        let words: Vec<&str> = best.iter().map(|&i| head.spec.words[i].as_str()).collect();
        h1 += (words.first() == Some(&c.word.as_str())) as usize;
        h3 += words.contains(&c.word.as_str()) as usize;
    }
    let n = cases.len().max(1) as f64;
    Ok((h1 as f64 / n, h3 as f64 / n))
}

/// Each student id's token as the teacher's tokenizer spells it (`None` for UNK), for `HashEmbed`.
pub fn token_strings(tok: &Tokenizer, vocab: &Vocab) -> Vec<Option<String>> {
    vocab.tokenizer_ids().into_iter().map(|t| t.and_then(|t| tok.id_to_token(t))).collect()
}

// ---------------------------------------------------------------------------------------------- evaluation

/// Perplexity and next-token accuracy over windows of token ids.
#[derive(Clone, Copy, Debug, Serialize, Default)]
pub struct TokenMetrics {
    pub ppl: f64,
    pub top1: f64,
    pub top3: f64,
}

pub fn token_metrics(model: &Model, windows: &[Vec<u32>]) -> Result<TokenMetrics> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let (mut nll, mut hit1, mut hit3, mut n) = (0.0f64, 0usize, 0usize, 0usize);
    for w in windows {
        let ids = Tensor::new(w.as_slice(), &model.device)?.unsqueeze(0)?;
        let logits = model.forward(&ids, &none, None)?.squeeze(0)?.narrow(0, 0, w.len() - 1)?.to_dtype(DType::F32)?;
        let targets = Tensor::new(&w[1..], &model.device)?;
        let logp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
        nll -= logp.gather(&targets.unsqueeze(1)?, 1)?.sum_all()?.to_scalar::<f32>()? as f64;
        // A target is in the top k when fewer than k tokens score strictly higher.
        let target_logit = logits.gather(&targets.unsqueeze(1)?, 1)?;
        let higher = logits.broadcast_gt(&target_logit)?.to_dtype(DType::F32)?.sum(1)?.to_vec1::<f32>()?;
        hit1 += higher.iter().filter(|&&h| h < 1.0).count();
        hit3 += higher.iter().filter(|&&h| h < 3.0).count();
        n += w.len() - 1;
    }
    let n = n.max(1) as f64;
    Ok(TokenMetrics { ppl: (nll / n).exp(), top1: hit1 as f64 / n, top3: hit3 as f64 / n })
}

/// Which tokens can start a word (a space then letters) and continue one (letters only), and each token's text.
pub struct WordTokens {
    pub start: Vec<bool>,
    pub cont: Vec<bool>,
    pub text: Vec<String>,
}

impl WordTokens {
    /// For a model whose token i is teacher token `teacher_id(i)` (`None` for UNK).
    pub fn new(tok: &Tokenizer, n: usize, teacher_id: impl Fn(usize) -> Option<u32>) -> Self {
        // Decoded after another token, so a token keeps its leading space: SentencePiece tokenizers (TinyLlama's)
        // drop it at the start of the text.
        let anchor = tok.encode("a", false).ok().and_then(|e| e.get_ids().last().copied());
        let base = anchor.and_then(|a| tok.decode(&[a], false).ok()).unwrap_or_default();
        let decode = |t: u32| {
            anchor
                .and_then(|a| tok.decode(&[a, t], false).ok())
                .and_then(|s| s.strip_prefix(base.as_str()).map(String::from))
                .unwrap_or_else(|| tok.decode(&[t], false).unwrap_or_default())
        };
        let text: Vec<String> = (0..n).map(|i| teacher_id(i).map_or(String::new(), decode)).collect();
        let letters = |s: &str| !s.is_empty() && s.chars().all(char::is_alphabetic);
        Self {
            start: text.iter().map(|s| s.strip_prefix(' ').is_some_and(letters)).collect(),
            cont: text.iter().map(|s| letters(s)).collect(),
            text,
        }
    }
}

/// Up to `n` most likely next words after `ctx`, by beam search over tokens: a word is a token that starts
/// with a space then letters, followed by letter-only tokens, and it ends when the next token isn't one. Its
/// score is the probability of its tokens times the probability that the word ends there. Only words starting
/// with `prefix` are considered (for completing a half-typed word). `forward` maps ids `[beams, t]` to logits
/// `[beams, t, vocab]`.
#[allow(clippy::too_many_arguments)]
pub fn predict_words(
    forward: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>,
    device: &Device,
    ctx: &[u32],
    wt: &WordTokens,
    prefix: &str,
    n: usize,
    beam: usize,
    max_tokens: usize,
) -> Result<Vec<String>> {
    let spelled = |toks: &[u32], extra: Option<u32>| -> String {
        toks.iter().chain(extra.as_ref()).map(|&t| wt.text[t as usize].as_str()).collect::<String>().trim_start().to_string()
    };
    // A partial word can still become one starting with `prefix`.
    let fits = |w: &str| w.starts_with(prefix) || prefix.starts_with(w);
    let mut beams: Vec<(Vec<u32>, f64)> = vec![(Vec::new(), 0.0)];
    let mut done: HashMap<String, f64> = HashMap::new();
    for step in 0..=max_tokens {
        let flat: Vec<u32> = beams.iter().flat_map(|(b, _)| ctx.iter().chain(b).copied()).collect();
        let len = ctx.len() + step;
        let logits = forward(&Tensor::from_vec(flat, (beams.len(), len), device)?)?;
        let last = logits.narrow(1, len - 1, 1)?.squeeze(1)?.to_dtype(DType::F32)?;
        let logp = candle_nn::ops::log_softmax(&last, D::Minus1)?.to_vec2::<f32>()?;
        let mut next = Vec::new();
        for ((toks, score), lp) in beams.iter().zip(&logp) {
            if step > 0 {
                let cont: f64 = lp.iter().zip(&wt.cont).filter(|(_, c)| **c).map(|(l, _)| (*l as f64).exp()).sum();
                let end = (1.0 - cont).max(1e-12).ln();
                let word = spelled(toks, None);
                if word.starts_with(prefix) {
                    let s = score + end;
                    // The same word can come from different token splits: add their probabilities.
                    let e = done.entry(word).or_insert(f64::NEG_INFINITY);
                    *e = if *e == f64::NEG_INFINITY { s } else { e.max(s) + (1.0 + (-(e.max(s) - e.min(s))).exp()).ln() };
                }
            }
            if step == max_tokens {
                continue;
            }
            let allowed = if step == 0 { &wt.start } else { &wt.cont };
            let mut cand: Vec<(u32, f32)> = lp
                .iter()
                .enumerate()
                .filter(|(i, _)| allowed[*i] && (prefix.is_empty() || fits(&spelled(toks, Some(*i as u32)))))
                .map(|(i, &l)| (i as u32, l))
                .collect();
            let k = beam.min(cand.len());
            if k == 0 {
                continue;
            }
            cand.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            for &(t, l) in &cand[..k] {
                let mut b = toks.clone();
                b.push(t);
                next.push((b, score + l as f64));
            }
        }
        next.sort_by(|a, b| b.1.total_cmp(&a.1));
        next.truncate(beam);
        if next.is_empty() {
            break;
        }
        beams = next;
    }
    let mut words: Vec<(String, f64)> = done.into_iter().collect();
    words.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(words.into_iter().take(n).map(|w| w.0).collect())
}

/// Splits typed text into the context to predict from and the half-typed last word: `"the ca"` gives
/// `("the", "ca")` and `"the "` gives `("the", "")`. The space before a word is part of the word's first token,
/// so it is left out of the context.
pub fn split_typed(text: &str) -> (&str, &str) {
    let partial_at = text.rfind(|c: char| !c.is_alphabetic()).map_or(0, |i| i + text[i..].chars().next().unwrap().len_utf8());
    let (before, partial) = text.split_at(partial_at);
    (before.strip_suffix(' ').unwrap_or(before), partial)
}

/// A place in held-out text to predict the next word: the text before it and the word.
pub struct WordCase {
    pub context: String,
    pub word: String,
}

/// Up to `n` cases spread evenly over `text`: every place where a space is followed by a letter, with at least
/// 200 bytes of text before it (the context keeps the last 2000 bytes).
pub fn word_cases(text: &str, n: usize) -> Vec<WordCase> {
    let mut all = Vec::new();
    for (i, c) in text.char_indices() {
        if c == ' ' && i >= 200 && text[i + 1..].chars().next().is_some_and(char::is_alphabetic) {
            let end = text[i + 1..].find(|c: char| !c.is_alphabetic()).map_or(text.len(), |e| i + 1 + e);
            all.push((i, end));
        }
    }
    let step = (all.len() / n.max(1)).max(1);
    all.into_iter()
        .step_by(step)
        .take(n)
        .map(|(i, end)| {
            let mut from = i.saturating_sub(2000);
            while !text.is_char_boundary(from) {
                from += 1;
            }
            WordCase { context: text[from..i].to_string(), word: text[i + 1..end].to_string() }
        })
        .collect()
}

/// Top-1 and top-3 next-word accuracy of a model on `cases`. `encode` turns context text into the model's ids,
/// of which the last `max_ctx` are used.
pub fn word_accuracy(
    forward: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>,
    device: &Device,
    encode: &dyn Fn(&str) -> Result<Vec<u32>>,
    wt: &WordTokens,
    cases: &[WordCase],
    max_ctx: usize,
) -> Result<(f64, f64)> {
    word_accuracy_typed(forward, device, encode, wt, cases, max_ctx, 0)
}

/// The prefix of `word` a typist has typed after `letters` keys: at most all but its last letter.
fn typed(word: &str, letters: usize) -> String {
    word.chars().take(letters.min(word.chars().count().saturating_sub(1))).collect()
}

/// `word_accuracy` with the first `letters` letters of each word already typed (completing it).
pub fn word_accuracy_typed(
    forward: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>,
    device: &Device,
    encode: &dyn Fn(&str) -> Result<Vec<u32>>,
    wt: &WordTokens,
    cases: &[WordCase],
    max_ctx: usize,
    letters: usize,
) -> Result<(f64, f64)> {
    let (mut h1, mut h3) = (0usize, 0usize);
    for c in cases {
        let ids = encode(&c.context)?;
        let ctx = &ids[ids.len().saturating_sub(max_ctx)..];
        let words = predict_words(forward, device, ctx, wt, &typed(&c.word, letters), 3, 8, 4)?;
        h1 += words.first().is_some_and(|w| *w == c.word) as usize;
        h3 += words.contains(&c.word) as usize;
    }
    let n = cases.len().max(1) as f64;
    Ok((h1 as f64 / n, h3 as f64 / n))
}

/// The trigram baseline's top-1 and top-3 next-word accuracy on `cases`.
pub fn trigram_accuracy(t: &Trigram, cases: &[WordCase]) -> (f64, f64) {
    let (mut h1, mut h3) = (0usize, 0usize);
    for c in cases {
        let words = t.predict(&c.context, 3);
        h1 += words.first().is_some_and(|w| *w == c.word) as usize;
        h3 += words.contains(&c.word) as usize;
    }
    let n = cases.len().max(1) as f64;
    (h1 as f64 / n, h3 as f64 / n)
}

/// The most a student may take at int8.
pub const BUDGET: usize = 5_000_000;

/// Bytes of the model as the page stores it: int8 with one f32 scale per matrix row, or for `weight_bits` 4 the
/// layers' matrices at 4 bits with an f16 scale per `Q4_GROUP` weights (see `round4`); norms and the addressable
/// stream stay f32, plus 2 bytes per vocabulary entry for the id map.
pub fn stored_bytes(cfg: &Config) -> usize {
    let (h, i, hd) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim());
    let (nh, nkv) = (cfg.num_attention_heads, cfg.n_kv_heads());
    let mat = |rows: usize, cols: usize| rows * cols + 4 * rows;
    let lmat = |rows: usize, cols: usize| if cfg.weight_bits == Some(4) { rows * cols.div_ceil(2) + 2 * rows * cols.div_ceil(Q4_GROUP) } else { mat(rows, cols) };
    // The attention gates are small, so they stay int8.
    let gate = if cfg.attn_gate { mat(nh, h) } else { 0 };
    let layer = lmat(nh * hd, h) + 2 * lmat(nkv * hd, h) + lmat(h, nh * hd) + 2 * lmat(i, h) + lmat(h, i) + gate + 2 * 4 * h;
    let embed = mat(cfg.vocab_size, h) * if cfg.tie_word_embeddings { 1 } else { 2 };
    let ngram = cfg.ngram_buckets.map_or(0, |n| mat(n, h));
    embed + ngram + cfg.num_hidden_layers * layer + 4 * h + 2 * cfg.vocab_size + 4 * cfg.stream_params()
}

/// (parameters, bytes as `stored_bytes`) of a student, with its embeddings hashed per `hash` (only the
/// shared and own rows are stored; the token strings already ship with the tokenizer).
pub fn student_size(cfg: &Config, hash: Option<HashSpec>) -> (usize, usize) {
    let (h, v) = (cfg.hidden_size, cfg.vocab_size);
    let Some(hs) = hash else { return (cfg.total_params(), stored_bytes(cfg)) };
    let rows = hs.buckets + hs.own.min(v);
    (cfg.total_params() - v * h + rows * h, stored_bytes(cfg) - (v * h + 4 * v) + rows * h + 4 * rows)
}

/// Weights per scale in a 4-bit matrix: each row is cut into groups of this many along its inputs.
pub const Q4_GROUP: usize = 32;

/// `w` `[rows, cols]` rounded as the page stores it at 4 bits: each group of `Q4_GROUP` weights along a row (the
/// whole row if it doesn't divide) to the nearest of −7..7 times the group's scale, its largest magnitude / 7
/// rounded to f16 (as stored).
pub fn round4(w: &Tensor) -> candle_core::Result<Tensor> {
    let (r, c) = w.dims2()?;
    let g = if c % Q4_GROUP == 0 { Q4_GROUP } else { c };
    let x = w.to_dtype(DType::F32)?.reshape((r, c / g, g))?;
    let scale = (x.abs()?.max_keepdim(2)? / 7.0)?.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    // A group that rounds to a zero scale is all zeros; dividing by a tiny number keeps it there.
    let q = x.broadcast_div(&scale.maximum(1e-30f32)?)?.round()?.clamp(-7f32, 7f32)?;
    q.broadcast_mul(&scale)?.reshape((r, c))
}

/// `round4` with the straight-through estimator: the forward pass sees the rounded weights, and the gradient
/// reaches `w` as if there were no rounding.
fn fake4(w: &Tensor) -> candle_core::Result<Tensor> {
    w + (round4(w)? - w)?.detach()
}

/// Masks that replace every layer's matrices of `model` with their 4-bit rounding (`round4`), with the
/// straight-through gradient when `train`.
fn q4_masks(model: &Model, train: bool) -> Result<Masks> {
    let n = model.cfg.num_hidden_layers;
    let mut m = Masks::none(n);
    let r = |w: &Tensor| if train { fake4(w) } else { round4(w) };
    for i in 0..n {
        let w = model.layer_weights(i);
        m.attn[i] = Some(AttnWeights { q: r(&w.q)?, k: r(&w.k)?, v: r(&w.v)?, o: r(&w.o)? });
        m.mlp[i] = Some(MlpWeights { ln2: w.ln2.clone(), gate: r(&w.gate)?, up: r(&w.up)?, down: r(&w.down)? });
    }
    Ok(m)
}

/// Milliseconds per generated token on the CPU, one token at a time with a KV cache, after 32 tokens of prompt.
pub fn ms_per_token(model: &Model, n: usize) -> Result<f64> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let vocab = model.cfg.vocab_size as u32;
    let run = || -> Result<f64> {
        let mut cache = KvCache::new();
        let prompt: Vec<u32> = (0..32u32).map(|i| (i * 7919) % vocab).collect();
        let mut last = model.forward_cached(&Tensor::new(prompt.as_slice(), &model.device)?.unsqueeze(0)?, &none, &mut cache)?;
        let t = Instant::now();
        for _ in 0..n {
            let next = last.squeeze(0)?.get(last.dim(1)? - 1)?.argmax(0)?.to_scalar::<u32>()?;
            last = model.forward_cached(&Tensor::new(&[next], &model.device)?.unsqueeze(0)?, &none, &mut cache)?;
        }
        Ok(1000.0 * t.elapsed().as_secs_f64() / n as f64)
    };
    run()?;
    let (a, b) = (run()?, run()?);
    Ok(a.min(b))
}

// ---------------------------------------------------------------------------------------------- training

/// One student to train: its distillation weight, the share of each batch that is its own writing, and how it
/// differs in shape from the others.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct StudentSpec {
    /// Weight of the distillation loss on the teacher's text; the rest is plain next-token cross-entropy.
    pub alpha: f64,
    /// Share of each batch the student writes itself (continuing starting phrases), learning only from the
    /// teacher's predictions on it ("on-policy" distillation). Only with `alpha > 0`.
    pub on_policy: f64,
    /// Embeddings computed from the tokens' spelling (`HashEmbed`) instead of a stored table.
    #[serde(default)]
    pub hash: bool,
    /// Layers, when not the shared setting.
    #[serde(default)]
    pub layers: Option<usize>,
    /// How many times each layer runs in a row with the same weights (more depth, same size), when more than once.
    #[serde(default)]
    pub repeat: Option<usize>,
    /// Slots in an addressable residual stream (`model::Stream`), when more than one.
    #[serde(default)]
    pub slots: Option<usize>,
    /// A word head (`WordHead`) trained alongside, scoring whole words with the half-typed word as input. Needs
    /// hashed embeddings.
    #[serde(default)]
    pub words: bool,
    /// Width (hidden size), when not the shared setting: the FFN is about 2.8 times it, and heads keep the shared
    /// head size.
    #[serde(default)]
    pub hidden: Option<usize>,
    /// Stored at 4 bits per weight in the layers' matrices (`round4`), and trained that way: every check and the
    /// saved student use the rounded weights, and from the decay on the forward pass does too.
    #[serde(default)]
    pub q4: bool,
    /// A sigmoid gate on each attention head's output (`Config::attn_gate`).
    #[serde(default)]
    pub gate: bool,
    /// Hashed bigram and trigram input embeddings (`Config::ngram_buckets`), of `Settings::ngram_buckets` rows.
    #[serde(default)]
    pub ngram: bool,
    /// The layers' matrices are trained with Muon instead of AdamW (the rest stays on AdamW).
    #[serde(default)]
    pub muon: bool,
}

impl StudentSpec {
    pub fn name(&self) -> String {
        let base = match self.alpha {
            a if a == 0.0 => "plain CE".to_string(),
            a if a == 1.0 => "distill".to_string(),
            a => format!("distill {a} + CE {}", 1.0 - a),
        };
        let mut name = if self.on_policy > 0.0 { format!("{base}, {:.0}% own text", 100.0 * self.on_policy) } else { base };
        if self.hash {
            name.push_str(", hashed emb.");
        }
        if let Some(l) = self.layers {
            name.push_str(&format!(", {l} layers"));
        }
        if let Some(r) = self.repeat {
            name.push_str(&format!(", each run {r}×"));
        }
        if let Some(s) = self.slots {
            name.push_str(&format!(", {s}-slot stream"));
        }
        if self.words {
            name.push_str(", word head");
        }
        if let Some(h) = self.hidden {
            name.push_str(&format!(", width {h}"));
        }
        if self.q4 {
            name.push_str(", 4-bit");
        }
        if self.gate {
            name.push_str(", gated attention");
        }
        if self.ngram {
            name.push_str(", n-gram input");
        }
        if self.muon {
            name.push_str(", Muon");
        }
        name
    }

    /// Folder name for the saved student.
    pub fn dir_name(&self) -> String {
        let mut name = if self.on_policy > 0.0 { format!("alpha-{}-own-{}", self.alpha, self.on_policy) } else { format!("alpha-{}", self.alpha) };
        if self.hash {
            name.push_str("-hash");
        }
        if let Some(l) = self.layers {
            name.push_str(&format!("-L{l}"));
        }
        if let Some(r) = self.repeat {
            name.push_str(&format!("-x{r}"));
        }
        if let Some(s) = self.slots {
            name.push_str(&format!("-s{s}"));
        }
        if self.words {
            name.push_str("-words");
        }
        if let Some(h) = self.hidden {
            name.push_str(&format!("-h{h}"));
        }
        if self.q4 {
            name.push_str("-q4");
        }
        if self.gate {
            name.push_str("-gate");
        }
        if self.ngram {
            name.push_str("-ng");
        }
        if self.muon {
            name.push_str("-muon");
        }
        name
    }
}

/// FFN size for width `hidden`: about 2.8 times it (448 at 160), in multiples of 32 so 4-bit groups fit.
pub fn ffn_for(hidden: usize) -> usize {
    ((hidden as f64 * 2.8 / 32.0).round() as usize).max(1) * 32
}

/// Parses `0, 1, 1/0.25, 1:hash:L12:x2`: each entry an alpha, optionally `/` the on-policy share, then options
/// after `:` (`hash` for hashed embeddings, `L<n>` for n layers, `x<n>` to run each layer n times in a row, `s<n>`
/// for an addressable stream of n slots, `words` for a word head, which needs `hash`, `h<n>` for width n, `q4`
/// for 4-bit weights, `gate` for gated attention, `ng` for n-gram input embeddings, `muon` to train the layers'
/// matrices with Muon). Bad entries are skipped, and on-policy is dropped for alpha 0 (plain training has no use for the teacher's
/// predictions).
pub fn parse_students(s: &str) -> Vec<StudentSpec> {
    let mut out: Vec<StudentSpec> = Vec::new();
    'entries: for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let mut opts = part.split(':').map(str::trim);
        let head = opts.next().unwrap_or("");
        let (a, p) = head.split_once('/').unwrap_or((head, "0"));
        let (Ok(alpha), Ok(on_policy)) = (a.trim().parse::<f64>(), p.trim().parse::<f64>()) else { continue };
        if !(0.0..=1.0).contains(&alpha) || !(0.0..1.0).contains(&on_policy) {
            continue;
        }
        let (mut hash, mut layers, mut repeat, mut slots, mut words, mut hidden, mut q4) = (false, None, None, None, false, None, false);
        let (mut gate, mut ngram, mut muon) = (false, false, false);
        let num = |o: &str, p: char| o.strip_prefix(p).and_then(|n| n.parse::<usize>().ok()).filter(|&n| n > 0);
        for o in opts {
            match o {
                "hash" => hash = true,
                "words" => words = true,
                "q4" => q4 = true,
                "gate" => gate = true,
                "ng" => ngram = true,
                "muon" => muon = true,
                _ if num(o, 'L').is_some() => layers = num(o, 'L'),
                _ if num(o, 'x').is_some() => repeat = num(o, 'x').filter(|&n| n > 1),
                _ if num(o, 's').is_some() => slots = num(o, 's').filter(|&n| n > 1),
                _ if num(o, 'h').is_some() => hidden = num(o, 'h'),
                _ => continue 'entries,
            }
        }
        if words && !hash {
            continue;
        }
        let spec = StudentSpec { alpha, on_policy: if alpha == 0.0 { 0.0 } else { on_policy }, hash, layers, repeat, slots, words, hidden, q4, gate, ngram, muon };
        if !out.contains(&spec) {
            out.push(spec);
        }
    }
    out
}

/// Where training text comes from.
pub enum Source {
    /// The teacher writes it while the students train, continuing random snippets of the seed text (starting
    /// phrases of 8 to 32 tokens). `fresh` new samples every `every` steps go into a buffer of at most `buffer`
    /// samples (oldest dropped), which starts with `warmup` samples.
    Online { seeds: PathBuf, fresh: usize, every: usize, buffer: usize, warmup: usize },
    /// Fixed text files.
    Files(Vec<PathBuf>),
}

pub struct Settings {
    /// The teacher (model id, window length, GPU).
    pub common: Common,
    pub source: Source,
    /// Held-out text: first half picks the checkpoint, second half reports.
    pub eval: PathBuf,
    pub vocab: usize,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub intermediate: usize,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    /// Students trained side by side on the same batches.
    pub students: Vec<StudentSpec>,
    /// Shared rows and own rows of hashed embeddings (students with `hash`).
    pub hash_buckets: usize,
    pub hash_own: usize,
    /// Rows of n-gram input embeddings (students with `ngram`).
    pub ngram_buckets: usize,
    /// For students with a word head: words in its lexicon, its loss's weight next to the token loss, and rows
    /// for the typed prefix.
    pub lexicon: usize,
    pub word_weight: f64,
    pub prefix_buckets: usize,
    /// The last `long_steps` steps train on `long_seq`-token windows (0 steps: none), with the batch shrunk to
    /// keep the tokens per step.
    pub long_seq: usize,
    pub long_steps: usize,
    pub eval_every: usize,
    /// Next-word places in the validation half that checkpoints are chosen on (best top-3, then top-1, then
    /// perplexity); 0 chooses by perplexity alone.
    pub select_words: usize,
    /// Directory for each student's weights, config and vocabulary.
    pub out: PathBuf,
    /// Next-word cases to evaluate on.
    pub words: usize,
    /// A saved student to continue training: every student starts from its weights, shape and vocabulary (and
    /// hashed rows), and keeps them unless a check beats it. The schedule warms up again to `lr` and decays.
    pub init: Option<PathBuf>,
    /// Real text to distill on: `real_share` of each batch is windows of it, with the teacher's predictions on
    /// them, and the teacher writes that much less.
    pub real: Option<PathBuf>,
    pub real_share: f64,
    /// Share of the steps that warm the learning rate up, and that decay it at the end to a tenth (0: cosine decay
    /// over all the steps after the warm-up instead). Before the decay, each student is also saved as it is, in
    /// `<folder>-stable`, to continue from without the decay's effect.
    pub warmup: f64,
    pub decay: f64,
    /// Students are checked and saved as a running average of their weights, updated every step with this weight
    /// on the past (0: the weights as they are).
    pub ema: f64,
}

pub enum Event {
    Status(String, f32),
    /// The students are about to train (in this order; `student` in later events indexes it).
    Started { students: Vec<StudentSpec>, params: usize },
    Step { student: usize, step: usize, loss: f32 },
    /// Validation perplexity at a check, and next-word top-1/top-3 when checkpoints are chosen by them; `saved`
    /// when it is the best so far.
    Eval { student: usize, step: usize, ppl: f64, words: Option<(f64, f64)>, saved: bool },
}

/// One row of the results table.
#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub name: String,
    pub params: usize,
    /// Size at int8 (estimated for students; actual for the trigram's compact form; bf16 for the teacher).
    pub bytes: usize,
    /// Over the student vocabulary; `None` where it doesn't apply.
    pub tokens: Option<TokenMetrics>,
    pub word_top1: f64,
    pub word_top3: f64,
    pub ms_per_token: Option<f64>,
    /// For a student with a word head (whose words above come from the head): its top-1/top-3 by beam search over
    /// tokens instead, for comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam: Option<(f64, f64)>,
    /// Top-1/top-3 completing the word from its first letter (students only), and by beam search for a word-head
    /// student.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_letter: Option<((f64, f64), Option<(f64, f64)>)>,
}

pub struct Outcome {
    pub rows: Vec<Row>,
    /// The students, in the order of their rows (after the teacher and trigram rows).
    pub students: Vec<StudentSpec>,
    pub vocab: usize,
    /// Share of training and test tokens the vocabulary covers.
    pub coverage: (f64, f64),
    /// Tokens of training text: generated by the teacher, or read from the files.
    pub corpus_tokens: usize,
    pub word_cases: usize,
    pub seconds: f64,
}

fn chunks(ids: &[u32], seq: usize) -> Vec<Vec<u32>> {
    ids.chunks(seq).filter(|c| c.len() == seq).map(<[u32]>::to_vec).collect()
}

fn encode(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tok.encode(text, false).map_err(anyhow::Error::msg)?.get_ids().to_vec())
}

pub fn student_config(s: &Settings, vocab: usize) -> Config {
    Config {
        hidden_size: s.hidden,
        intermediate_size: s.intermediate,
        num_hidden_layers: s.layers,
        num_attention_heads: s.heads,
        num_key_value_heads: Some(s.kv_heads),
        head_dim: None,
        vocab_size: vocab,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 512.max(s.long_seq),
        tie_word_embeddings: true,
        rope_scaling: None,
        layer_repeat: None,
        train_context: None,
        stream_slots: None,
        weight_bits: None,
        attn_gate: false,
        ngram_buckets: None,
        qk_norm: false,
        hybrid: None,
    }
}

/// The step at which the decay starts (`Settings::decay`), and 4-bit students start training rounded: the last
/// fifth with the cosine schedule.
fn decay_start(steps: usize, decay: f64) -> usize {
    let frac = if decay > 0.0 { decay } else { 0.2 };
    steps - ((steps as f64 * frac).round() as usize).clamp(1, steps)
}

/// The shared student config `cfg` with `spec`'s own shape: its layers, repeats, stream slots, width (heads of
/// `head_dim`), bits, attention gates and n-gram input rows (`ngram_buckets` of them).
pub fn spec_config(cfg: &Config, spec: &StudentSpec, head_dim: usize, ngram_buckets: usize) -> Result<Config> {
    let mut cfg = cfg.clone();
    cfg.num_hidden_layers = spec.layers.unwrap_or(cfg.num_hidden_layers);
    cfg.layer_repeat = spec.repeat;
    cfg.stream_slots = spec.slots;
    if let Some(h) = spec.hidden {
        if h % head_dim != 0 {
            bail!("width {h} isn't a whole number of {head_dim}-wide heads");
        }
        (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads) = (h, ffn_for(h), h / head_dim);
    }
    cfg.weight_bits = spec.q4.then_some(4);
    cfg.attn_gate = spec.gate;
    cfg.ngram_buckets = spec.ngram.then_some(ngram_buckets);
    Ok(cfg)
}

/// Learning rate at `step` (from 0) of `steps`: linear warm-up to `lr` over the first `warmup` of the steps, then
/// either steady until the last `decay` of them and linearly down to a tenth (`decay` > 0), or cosine decay to a
/// tenth.
fn lr_at(step: usize, steps: usize, lr: f64, warmup: f64, decay: f64) -> f64 {
    let warm = ((steps as f64 * warmup).round() as usize).max(1);
    if step < warm {
        return lr * (step + 1) as f64 / warm as f64;
    }
    if decay > 0.0 {
        let start = decay_start(steps, decay).max(warm);
        if step < start {
            return lr;
        }
        return lr * (1.0 - 0.9 * (step - start + 1) as f64 / (steps - start).max(1) as f64);
    }
    let t = (step - warm) as f64 / (steps - warm).max(1) as f64;
    lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * t).cos()))
}

/// Writes text with the teacher (or a student) by continuing snippets of real text.
struct Writer {
    seed_ids: Vec<u32>,
    seq: usize,
    rng: Lcg,
}

impl Writer {
    /// `n` samples of `seq` teacher tokens, each a random 8-32-token snippet of the seed text continued by `model`.
    /// With `to_student` (the id table), `model` is a student: it reads and writes student ids, never UNK, and
    /// what it writes is turned back into teacher ids (the snippet keeps its original tokens).
    fn write(&mut self, model: &Model, n: usize, to_student: Option<(&[u32], &Vocab)>) -> Result<Vec<Vec<u32>>> {
        self.write_with(model, n, to_student, &mut |_| Ok(()))
    }

    /// `n` samples written by the teacher, with its predictions at every position but the last of each (see
    /// `student_targets`), taken from the logits it sampled them from.
    fn write_scored(&mut self, teacher: &Model, n: usize, kept: &Tensor) -> Result<(Vec<Vec<u32>>, Vec<Stored>)> {
        let (mut idx, mut p) = (Vec::new(), Vec::new());
        let rows = self.write_with(teacher, n, None, &mut |logits| {
            let (b, t, v) = logits.dims3()?;
            let got = student_targets(&logits.reshape((b * t, v))?, kept)?;
            let k = got.idx.dim(1)?;
            idx.push(got.idx.reshape((b, t, k))?);
            p.push(got.p.reshape((b, t, k))?);
            Ok(())
        })?;
        let flat = |parts: &[Tensor]| -> candle_core::Result<Tensor> { let x = Tensor::cat(parts, 1)?; x.reshape((n * x.dim(1)?, x.dim(2)?)) };
        let scores = Targets { idx: flat(&idx)?, p: flat(&p)? }.store(self.seq - 1)?;
        Ok((rows, scores))
    }

    fn write_with(&mut self, model: &Model, n: usize, to_student: Option<(&[u32], &Vocab)>, seen: &mut dyn FnMut(&Tensor) -> candle_core::Result<()>) -> Result<Vec<Vec<u32>>> {
        let seed_len = 8 + (self.rng.next() * 25.0) as usize % 25;
        let seeds = seed_batch(&self.seed_ids, n, seed_len, &mut self.rng);
        let dev = &model.device;
        let t = temps(n, &mut self.rng, dev)?;
        let rows = match to_student {
            None => {
                let prompts = Tensor::from_vec(seeds.concat(), (n, seed_len), dev)?;
                continue_batch(model, &prompts, self.seq - seed_len, &t, 0.05, None, seen)?.to_vec2::<u32>()?
            }
            Some((table, vocab)) => {
                let prompts: Vec<u32> = seeds.iter().flatten().map(|&id| table[id as usize]).collect();
                let prompts = Tensor::from_vec(prompts, (n, seed_len), dev)?;
                let mut forbid = vec![0f32; vocab.len()];
                forbid[0] = f32::NEG_INFINITY;
                let forbid = Tensor::new(forbid, dev)?;
                let rows = continue_batch(model, &prompts, self.seq - seed_len, &t, 0.05, Some(&forbid), seen)?.to_vec2::<u32>()?;
                rows.iter().zip(&seeds).map(|(r, seed)| seed.iter().copied().chain(r[seed_len..].iter().map(|&s| vocab.teacher_ids[s as usize])).collect()).collect()
            }
        };
        Ok(rows)
    }
}

/// Wall-clock seconds per training stage, printed every 100 steps when `TINY_PROFILE` is set. Each mark waits for
/// the GPU to finish, so the times are real (which slows training a little); off, it does nothing.
struct Profile {
    on: bool,
    dev: Device,
    t: Instant,
    sums: Vec<(&'static str, f64)>,
}

impl Profile {
    fn new(dev: &Device) -> Self {
        Self { on: std::env::var_os("TINY_PROFILE").is_some(), dev: dev.clone(), t: Instant::now(), sums: Vec::new() }
    }

    /// Charges the time since the last mark to `name`.
    fn mark(&mut self, name: &'static str) -> candle_core::Result<()> {
        if !self.on {
            return Ok(());
        }
        self.dev.synchronize()?;
        let dt = self.t.elapsed().as_secs_f64();
        match self.sums.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += dt,
            None => self.sums.push((name, dt)),
        }
        self.t = Instant::now();
        Ok(())
    }

    fn report(&self, steps: usize) -> String {
        let total: f64 = self.sums.iter().map(|e| e.1).sum();
        let parts: Vec<String> = self.sums.iter().map(|(n, t)| format!("{n} {:.0} ms ({:.0}%)", 1e3 * t / steps as f64, 100.0 * t / total)).collect();
        format!("profile over {steps} steps, {:.0} ms/step: {}", 1e3 * total / steps as f64, parts.join(", "))
    }
}

/// A saved student that training continues from (`Settings::init`).
pub struct Init {
    pub dir: PathBuf,
    pub cfg: Config,
    pub vocab: Vocab,
    /// How its embeddings were hashed, when they were.
    pub hash: Option<HashSpec>,
}

impl Init {
    pub fn read(dir: &Path) -> Result<Self> {
        let read = |f: &str| std::fs::read(dir.join(f)).with_context(|| format!("{} isn't a saved tiny student: no {f}", dir.display()));
        let mut cfg: Config = serde_json::from_slice(&read("config.json")?)?;
        cfg.train_context = None;
        let vocab: Vocab = serde_json::from_slice(&read("vocab.json")?)?;
        let hash = if dir.join("hash_embed.json").is_file() { Some(serde_json::from_slice(&read("hash_embed.json")?)?) } else { None };
        if dir.join("word_head.json").is_file() {
            bail!("{} has a word head, and continuing one isn't supported yet", dir.display());
        }
        if vocab.len() != cfg.vocab_size {
            bail!("{}: vocab.json has {} tokens but config.json {}", dir.display(), vocab.len(), cfg.vocab_size);
        }
        Ok(Self { dir: dir.to_path_buf(), cfg, vocab, hash })
    }

    /// Refuses `spec` when it asks for a different shape from the saved student's.
    fn check(&self, spec: &StudentSpec) -> Result<()> {
        let c = &self.cfg;
        let differs = |want: Option<usize>, have: usize| want.is_some_and(|w| w != have);
        if spec.hash != self.hash.is_some() || spec.words {
            bail!("{} can't continue as \"{}\": hashed embeddings must match the saved student, and word heads aren't supported", self.dir.display(), spec.name());
        }
        if spec.gate != c.attn_gate || spec.ngram != c.ngram_buckets.is_some() {
            bail!("{} can't continue as \"{}\": gated attention and n-gram input embeddings must match the saved student", self.dir.display(), spec.name());
        }
        if differs(spec.layers, c.num_hidden_layers) || differs(spec.repeat, c.repeat()) || differs(spec.slots, c.slots()) || differs(spec.hidden, c.hidden_size) {
            let stream = if c.slots() > 1 { format!("a {}-slot stream", c.slots()) } else { "a single stream".into() };
            bail!(
                "{} can't continue as \"{}\": the saved student has width {}, {} layers, each run {}×, and {stream}",
                self.dir.display(),
                spec.name(),
                c.hidden_size,
                c.num_hidden_layers,
                c.repeat()
            );
        }
        Ok(())
    }
}

/// A student's model with its trainable weights and hashed embeddings (when `spec.hash`): random, or the saved
/// student `init`'s.
fn new_student_model(cfg: &Config, spec: &StudentSpec, init: Option<&Init>, tokens: &[Option<String>], hash: HashSpec, dev: &Device) -> Result<(Model, Vec<candle_core::Var>, Option<HashEmbed>)> {
    let mut model = match init {
        Some(i) => Model::load(cfg, unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[i.dir.join("model.safetensors")], DType::F32, dev)? })?,
        None => Model::random(cfg, DType::F32, dev)?,
    };
    let mut vars = model.make_trainable_all()?;
    let emb = if spec.hash {
        // The stored table is replaced by one computed from the hashed rows, which train instead.
        let stored = model.embeddings().id();
        vars.retain(|v| v.as_tensor().id() != stored);
        let h = HashEmbed::new(tokens, hash, cfg.hidden_size, dev)?;
        if let Some(i) = init {
            let rows = candle_core::safetensors::load(i.dir.join("hash_embed.safetensors"), dev)?;
            for (v, name) in [(&h.grams, "grams"), (&h.own, "own")] {
                v.set(rows.get(name).with_context(|| format!("{} has no hashed rows \"{name}\"", i.dir.display()))?)?;
            }
        }
        vars.extend([h.grams.clone(), h.own.clone()]);
        model.set_embeddings(h.table()?);
        Some(h)
    } else {
        None
    };
    Ok((model, vars, emb))
}

/// A student's optimizer: AdamW for every weight, or with `StudentSpec::muon`, Muon for the layers' matrices and
/// AdamW for the rest (embeddings, norms, gates, hashed and n-gram rows, word heads). Both get the same learning rate.
struct Opt {
    adam: AdamW,
    muon: Option<Muon>,
}

impl Opt {
    fn new(model: &Model, vars: Vec<candle_core::Var>, muon: bool, lr: f64) -> Result<Self> {
        let wd = 0.01;
        let matrices: std::collections::HashSet<_> = if muon {
            (0..model.cfg.num_hidden_layers).flat_map(|i| {
                let w = model.layer_weights(i);
                [w.q, w.k, w.v, w.o, w.gate, w.up, w.down].map(|t| t.id())
            }).collect()
        } else {
            Default::default()
        };
        let (m, a): (Vec<_>, Vec<_>) = vars.into_iter().partition(|v| matrices.contains(&v.as_tensor().id()));
        let muon = if m.is_empty() { None } else { Some(Muon::new(m, lr, wd)?) };
        Ok(Self { adam: AdamW::new(a, ParamsAdamW { lr, weight_decay: wd, ..Default::default() })?, muon })
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.adam.set_learning_rate(lr);
        if let Some(m) = &mut self.muon {
            m.lr = lr;
        }
    }

    fn backward_step(&mut self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        self.adam.step(&grads)?;
        match &mut self.muon {
            Some(m) => m.step(&grads),
            None => Ok(()),
        }
    }
}

/// What a check is ranked by: (top-3, top-1, −perplexity) when word accuracy was measured, else (−perplexity, 0, 0).
fn check_key(ppl: f64, words: Option<(f64, f64)>) -> [f64; 3] {
    words.map_or([-ppl, 0.0, 0.0], |(t1, t3)| [t3, t1, -ppl])
}

/// A student in training.
struct Student {
    spec: StudentSpec,
    cfg: Config,
    hash: Option<HashEmbed>,
    word: Option<WordHead>,
    model: Model,
    vars: Vec<candle_core::Var>,
    opt: Opt,
    /// The best check so far, compared in order: (top-3, top-1, −perplexity), or (−perplexity, 0, 0).
    best: [f64; 3],
    snapshot: Vec<Tensor>,
    /// The window length the snapshot had trained on: a checkpoint from before a long-context finish only
    /// knows the shorter one.
    snapshot_seq: usize,
    avg: Option<f32>,
    /// Its own recent writing (teacher ids), for on-policy rows.
    own: std::collections::VecDeque<Vec<u32>>,
    /// The running average of its weights (`Settings::ema`), in the order of `vars`; empty when off.
    ema: Vec<Tensor>,
}

impl Student {
    /// Puts `weights` (in the order of `vars`) into the model, and returns the ones it had.
    fn swap(&mut self, weights: &[Tensor]) -> Result<Vec<Tensor>> {
        let old = self.vars.iter().map(|v| v.as_tensor().copy()).collect::<candle_core::Result<Vec<_>>>()?;
        for (v, t) in self.vars.iter().zip(weights) {
            v.set(t)?;
        }
        if let Some(h) = &self.hash {
            self.model.set_embeddings(h.table()?);
        }
        Ok(old)
    }

    /// Rounds the layers' matrices to 4 bits in place (`round4`), for a 4-bit student's saved weights.
    fn round_to_4_bits(&mut self) -> Result<()> {
        for i in 0..self.cfg.num_hidden_layers {
            let w = self.model.layer_weights(i);
            for t in [&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down] {
                let v = self.vars.iter().find(|v| v.as_tensor().id() == t.id()).context("a layer matrix that isn't trained")?;
                v.set(&round4(t)?)?;
            }
        }
        Ok(())
    }

    /// Writes the student as its model holds it now to `dir`: its weights (a hashed student's table worked out,
    /// with the rows it comes from), config with the window `seq` it trained on, the vocabulary at `vocab`, and its
    /// word head. The model is left with the table detached, so call `swap` or set it again before training on.
    fn save(&mut self, dir: &Path, seq: usize, hash: HashSpec, vocab: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        if let Some(h) = &self.hash {
            self.model.set_embeddings(h.table()?.detach());
            h.save(hash, dir)?;
        }
        if let Some(w) = &self.word {
            w.save(dir)?;
        }
        self.cfg.train_context = Some(seq);
        self.model.save(&dir.join("model.safetensors"))?;
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&self.cfg)?)?;
        std::fs::copy(vocab, dir.join("vocab.json"))?;
        Ok(())
    }
}

/// `text` cut into pieces of about `size` bytes, at blank lines where there are any.
fn pieces(text: &str, size: usize) -> Vec<&str> {
    let (mut out, mut rest) = (Vec::new(), text);
    while !rest.is_empty() {
        let mut cut = size.min(rest.len());
        while !rest.is_char_boundary(cut) {
            cut += 1;
        }
        if cut < rest.len() {
            cut = rest[..cut].rfind("\n\n").filter(|&i| i > 0).map_or(cut, |i| i + 2);
        }
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    out
}

/// Teacher predictions kept per position: the most likely student tokens. Usually nearly all the probability.
pub const TOP_K: usize = 64;

/// The teacher's predictions at a run of positions: for each, its `TOP_K` most likely student tokens `idx`
/// `[n, k]` (u32) and their probabilities `p` `[n, k]`, on the device.
struct Targets {
    idx: Tensor,
    p: Tensor,
}

/// `Targets` for one sample, kept in memory with it (`k` per position, position by position).
struct Stored {
    k: usize,
    idx: Vec<u32>,
    p: Vec<f32>,
}

impl Targets {
    fn rows(&self, n: usize) -> candle_core::Result<Self> {
        Ok(Self { idx: self.idx.narrow(0, 0, n)?, p: self.p.narrow(0, 0, n)? })
    }

    fn cat(&self, other: &Self) -> candle_core::Result<Self> {
        Ok(Self { idx: Tensor::cat(&[&self.idx, &other.idx], 0)?, p: Tensor::cat(&[&self.p, &other.p], 0)? })
    }

    /// Cross-entropy of the student's log-probabilities `logq` `[n, vocab]` against these, per position.
    fn cross_entropy(&self, logq: &Tensor) -> candle_core::Result<Tensor> {
        (logq.gather(&self.idx, 1)? * &self.p)?.sum(D::Minus1)?.neg()
    }

    /// Split into samples of `positions` positions each.
    fn store(&self, positions: usize) -> candle_core::Result<Vec<Stored>> {
        let k = self.idx.dim(1)?;
        let (idx, p) = (self.idx.flatten_all()?.to_vec1::<u32>()?, self.p.flatten_all()?.to_vec1::<f32>()?);
        Ok(idx.chunks(positions * k).zip(p.chunks(positions * k)).map(|(i, p)| Stored { k, idx: i.to_vec(), p: p.to_vec() }).collect())
    }

    /// The samples' targets back on `dev`, one after another.
    fn load(stored: &[&Stored], dev: &Device) -> candle_core::Result<Self> {
        let idx: Vec<u32> = stored.iter().flat_map(|s| s.idx.iter().copied()).collect();
        let p: Vec<f32> = stored.iter().flat_map(|s| s.p.iter().copied()).collect();
        let k = stored[0].k;
        let n = idx.len() / k;
        Ok(Self { idx: Tensor::from_vec(idx, (n, k), dev)?, p: Tensor::from_vec(p, (n, k), dev)? })
    }
}

/// The `k` largest entries of each row of `x` `[n, m]` (f32): their columns `[n, k]` (u32) and values `[n, k]`,
/// largest first. Sorts blocks of 1024 columns, then the blocks' winners: candle's GPU sort holds a whole row in
/// shared memory, too little for a vocabulary.
fn top_k(x: &Tensor, k: usize) -> candle_core::Result<(Tensor, Tensor)> {
    const BLOCK: usize = 1024;
    let (n, m) = x.dims2()?;
    let k = k.min(m);
    let blocks = m.div_ceil(BLOCK);
    let dev = x.device();
    // Padding below any real value never wins while a row has k real values.
    let low = x.min_all()?.to_scalar::<f32>()? - 1.0;
    let x = if blocks * BLOCK > m { Tensor::cat(&[x, &Tensor::full(low, (n, blocks * BLOCK - m), dev)?], 1)? } else { x.contiguous()? };
    let x = x.reshape((n * blocks, BLOCK))?;
    let kb = k.min(BLOCK);
    let local = x.arg_sort_last_dim(false)?.narrow(1, 0, kb)?.contiguous()?;
    let vals = x.gather(&local, 1)?.reshape((n, blocks * kb))?;
    let offsets = Tensor::arange_step(0u32, (blocks * BLOCK) as u32, BLOCK as u32, dev)?.reshape((1, blocks, 1))?;
    let cols = local.reshape((n, blocks, kb))?.broadcast_add(&offsets)?.reshape((n, blocks * kb))?;
    let order = vals.arg_sort_last_dim(false)?.narrow(1, 0, k)?.contiguous()?;
    Ok((cols.gather(&order, 1)?, vals.gather(&order, 1)?))
}

/// The teacher's next-token distribution over the student's vocabulary from its `logits` `[n, teacher vocab]`:
/// the kept tokens' probabilities, with all the rest on UNK, cut to the `TOP_K` most likely.
fn student_targets(logits: &Tensor, kept: &Tensor) -> candle_core::Result<Targets> {
    let (n, v) = logits.dims2()?;
    // A few rows at a time: the full-vocabulary probabilities take about 16 bytes per row per teacher token,
    // gigabytes for a whole batch, while only the kept columns are needed. Chunks of about 1 GB.
    let rows = (1_000_000_000 / (16 * v)).clamp(1, n);
    let (mut idx, mut p) = (Vec::new(), Vec::new());
    for start in (0..n).step_by(rows) {
        let l = logits.narrow(0, start, rows.min(n - start))?.to_dtype(DType::F32)?;
        let q = candle_nn::ops::softmax_last_dim(&l)?.index_select(kept, 1)?;
        let unk = q.sum_keepdim(1)?.affine(-1.0, 1.0)?.clamp(0f32, 1f32)?;
        let (i, q) = top_k(&Tensor::cat(&[&unk, &q], 1)?, TOP_K)?;
        idx.push(i);
        p.push(q);
    }
    Ok(Targets { idx: Tensor::cat(&idx, 0)?, p: Tensor::cat(&p, 0)?.detach() })
}

/// The teacher's predictions (see `student_targets`) for every position but the last of `windows` `[n, seq]`
/// (teacher ids), `n·(seq-1)` positions.
fn teacher_targets(teacher: &Model, windows: &Tensor, kept: &Tensor) -> Result<Targets> {
    let (n, seq) = windows.dims2()?;
    let none = Masks::none(teacher.cfg.num_hidden_layers);
    // A few rows at a time, like `student_targets`: the teacher's logits are as big.
    let rows = (1_000_000_000 / (16 * seq * teacher.cfg.vocab_size)).clamp(1, n);
    let mut parts: Option<Targets> = None;
    for start in (0..n).step_by(rows) {
        let w = windows.narrow(0, start, rows.min(n - start))?.narrow(1, 0, seq - 1)?;
        let t = student_targets(&teacher.forward(&w, &none, None)?.flatten_to(1)?, kept)?;
        parts = Some(match parts { Some(p) => p.cat(&t)?, None => t });
    }
    Ok(parts.expect("at least one window"))
}

/// Builds the vocabulary, trains the students side by side, and evaluates them with the teacher and the
/// trigram baseline on the same held-out text.
pub fn run(s: &Settings, stop: &AtomicBool, mut on: impl FnMut(Event)) -> Result<Outcome> {
    let started = Instant::now();
    if s.students.is_empty() {
        bail!("no students to train");
    }
    let init = s.init.as_deref().map(Init::read).transpose()?;
    for spec in init.iter().flat_map(|i| s.students.iter().map(move |spec| i.check(spec))) {
        spec?;
    }
    on(Event::Status(format!("Loading the teacher, {}", s.common.model), 0.0));
    let (teacher, tok) = load_as(&s.common, None)?;
    let dev = teacher.device.clone();
    // Windows are `--seq-len` tokens, then `long_seq` for the last `long_steps` steps.
    let short = s.common.seq_len;
    let mut seq = short;
    if s.long_steps > 0 && (s.long_seq <= short || s.long_steps >= s.steps) {
        bail!("a long-context finish needs --long-seq above --seq-len ({short}) and --long-steps below --steps");
    }
    let tv = teacher.cfg.vocab_size;

    let eval_text = std::fs::read_to_string(&s.eval).with_context(|| format!("reading {}", s.eval.display()))?;
    let mut mid = eval_text.len() / 2;
    while !eval_text.is_char_boundary(mid) {
        mid += 1;
    }
    let (val_text, test_text) = eval_text.split_at(mid);
    let (val_t, test_t) = (encode(&tok, val_text)?, encode(&tok, test_text)?);

    // Real text to distill on, as runs of token ids (pieces of about 4 MB of text) that windows are cut from at
    // random, so they fit any window length.
    let real: Vec<Vec<u32>> = match &s.real {
        Some(path) if s.real_share > 0.0 => {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            let parts = pieces(&text, 4 << 20);
            let longest = short.max(if s.long_steps > 0 { s.long_seq } else { 0 });
            let mut runs = Vec::new();
            for (i, group) in parts.chunks(16).enumerate() {
                if stop.load(Ordering::Relaxed) {
                    bail!("stopped");
                }
                on(Event::Status(format!("Tokenizing {}: piece {} of {}", path.display(), 16 * i, parts.len()), 0.01));
                let enc = tok.encode_batch(group.to_vec(), false).map_err(anyhow::Error::msg)?;
                runs.extend(enc.iter().map(|e| e.get_ids().to_vec()).filter(|ids| ids.len() > longest));
            }
            if runs.is_empty() {
                bail!("{} has no run of text longer than a window ({longest} tokens)", path.display());
            }
            runs
        }
        _ => Vec::new(),
    };
    let real_share = if real.is_empty() { 0.0 } else { s.real_share };

    // The training text to start with, the real text for the trigram, and (online) the writer.
    let (mut buffer, mut real_texts, mut writer, mut cap) = match &s.source {
        Source::Files(files) => {
            let texts = files.iter().map(|p| std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))).collect::<Result<Vec<_>>>()?;
            let windows: Vec<Vec<u32>> = texts.iter().map(|t| encode(&tok, t)).collect::<Result<Vec<_>>>()?.iter().flat_map(|ids| chunks(ids, seq)).collect();
            let n = windows.len();
            (std::collections::VecDeque::from(windows), texts, None, n)
        }
        Source::Online { seeds, warmup, buffer, .. } => {
            let text = std::fs::read_to_string(seeds).with_context(|| format!("reading {}", seeds.display()))?;
            let seed_ids = encode(&tok, &text)?;
            if seed_ids.len() < 64 {
                bail!("{} is too short to take starting phrases from", seeds.display());
            }
            let mut w = Writer { seed_ids, seq, rng: Lcg(4321) };
            let mut buf = std::collections::VecDeque::new();
            while buf.len() < *warmup {
                if stop.load(Ordering::Relaxed) {
                    bail!("stopped");
                }
                on(Event::Status(format!("Teacher writing the first {warmup} samples: {}", buf.len()), 0.02 + 0.08 * buf.len() as f32 / *warmup as f32));
                buf.extend(w.write(&teacher, 128.min(*warmup - buf.len()).max(1), None)?);
            }
            (buf, vec![text], Some(w), *buffer)
        }
    };
    if buffer.is_empty() {
        bail!("no training text: need at least one {seq}-token window");
    }
    let mut written = if writer.is_some() { buffer.len() * seq } else { 0 };
    let mut all_written: Vec<Vec<u32>> = if writer.is_some() { buffer.iter().cloned().collect() } else { Vec::new() };

    // Chosen from the training text, plus the real text the starting phrases come from.
    let mut streams: Vec<Vec<u32>> = buffer.iter().cloned().collect();
    streams.extend(writer.as_ref().map(|w| w.seed_ids.clone()));
    streams.extend(real.iter().take(4).cloned());
    let mut vocab = match &init {
        Some(i) => {
            if i.vocab.teacher_ids[1..].iter().any(|&t| t as usize >= tv) {
                bail!("{}'s vocabulary has ids outside {}'s tokenizer", i.dir.display(), s.common.model);
            }
            i.vocab.clone()
        }
        None => Vocab::build(&streams, s.vocab, tv),
    };
    vocab.teacher = Some(s.common.model.clone());
    let table = vocab.table(tv);
    let to_student = |w: &[u32]| w.iter().map(|&t| table[t as usize]).collect::<Vec<u32>>();
    let (val_s, test_s) = (chunks(&to_student(&val_t), seq), chunks(&to_student(&test_t), seq));
    if val_s.is_empty() || test_s.is_empty() {
        bail!("{} is too short: each half needs at least one {seq}-token window", s.eval.display());
    }
    std::fs::create_dir_all(&s.out)?;
    std::fs::write(s.out.join("vocab.json"), serde_json::to_string(&vocab)?)?;
    let kept = Tensor::new(&vocab.teacher_ids[1..], &dev)?;
    let to_tensor = |rows: &[&Vec<u32>]| -> Result<Tensor> {
        Ok(Tensor::from_vec(rows.iter().flat_map(|r| r.iter().copied()).collect(), (rows.len(), rows.first().map_or(0, |r| r.len())), &dev)?)
    };
    // The teacher's predictions on the text it wrote, kept alongside it (`buffer[i]` has `scores[i]`). The first
    // samples were written before the vocabulary was known, so they're scored now.
    let mut scores = std::collections::VecDeque::new();
    let (mut mass, mut kept_pct) = ((0f64, 0usize), 0.0);
    let mut add_mass = |new: &[Stored]| {
        mass.0 += new.iter().map(|s| s.p.iter().map(|&p| p as f64).sum::<f64>()).sum::<f64>();
        mass.1 += new.iter().map(|s| s.p.len() / s.k).sum::<usize>();
        100.0 * mass.0 / mass.1 as f64
    };
    if writer.is_some() {
        let rows: Vec<&Vec<u32>> = buffer.iter().collect();
        for (i, chunk) in rows.chunks(s.batch.max(1)).enumerate() {
            if stop.load(Ordering::Relaxed) {
                bail!("stopped");
            }
            on(Event::Status(format!("Teacher scoring its first {} samples: {}", rows.len(), i * s.batch), 0.1));
            let new = teacher_targets(&teacher, &to_tensor(chunk)?, &kept)?.store(seq - 1)?;
            kept_pct = add_mass(&new);
            scores.extend(new);
        }
    }

    let cfg = init.as_ref().map_or_else(|| student_config(s, vocab.len()), |i| i.cfg.clone());
    let hash_spec = init.as_ref().and_then(|i| i.hash).unwrap_or(HashSpec { buckets: s.hash_buckets, own: s.hash_own, max_features: MAX_FEATURES });
    let tokens = if s.students.iter().any(|st| st.hash) { token_strings(&tok, &vocab) } else { Vec::new() };
    // A word head's lexicon: the commonest words of the real text and the first training samples.
    let lex = if s.students.iter().any(|st| st.words) {
        on(Event::Status("Choosing the word heads' lexicon".into(), 0.1));
        let mut texts = real_texts.clone();
        texts.extend(buffer.iter().map(|w| tok.decode(w, false).map_err(anyhow::Error::msg)).collect::<Result<Vec<_>>>()?);
        lexicon(&texts.iter().map(String::as_str).collect::<Vec<_>>(), s.lexicon)
    } else {
        Vec::new()
    };
    let copy = |vars: &[candle_core::Var]| vars.iter().map(|v| v.as_tensor().copy()).collect::<candle_core::Result<Vec<_>>>();
    let mut students = Vec::new();
    for &spec in &s.students {
        let cfg = if init.is_none() { spec_config(&cfg, &spec, s.hidden / s.heads, s.ngram_buckets)? } else { Config { weight_bits: spec.q4.then_some(4), ..cfg.clone() } };
        let (model, mut vars, hash) = new_student_model(&cfg, &spec, init.as_ref(), &tokens, hash_spec, &dev)?;
        let word = match (&hash, spec.words) {
            (Some(h), true) => {
                let head = WordHead::new(WordSpec { prefix_buckets: s.prefix_buckets, words: lex.clone() }, &tokens, h, hash_spec, &dev)?;
                vars.extend([head.bias.clone(), head.prefix.clone()]);
                Some(head)
            }
            _ => None,
        };
        let opt = Opt::new(&model, vars.clone(), spec.muon, s.lr)?;
        let snapshot = copy(&vars)?;
        let ema = if s.ema > 0.0 { vars.iter().map(|v| v.as_tensor().copy().map(|t| t.detach())).collect::<candle_core::Result<Vec<_>>>()? } else { Vec::new() };
        students.push(Student { spec, cfg, hash, word, model, vars, opt, best: [f64::NEG_INFINITY; 3], snapshot, snapshot_seq: seq, avg: None, own: Default::default(), ema });
    }
    on(Event::Started { students: s.students.clone(), params: cfg.total_params() });

    // Checkpoints are chosen on next-word accuracy in the validation half (the test half is reported).
    let val_cases = word_cases(val_text, s.select_words);
    let wt_student = WordTokens::new(&tok, vocab.len(), |i| (i > 0).then(|| vocab.teacher_ids[i]));
    let enc_s = |t: &str| Ok(to_student(&encode(&tok, t)?));
    let mut max_ctx = seq - 5;
    let mut batch = s.batch;
    // The teacher writes less by the share of each batch that is real text.
    let less = |n: usize| ((n as f64 * (1.0 - real_share)).round() as usize).max(1);
    let mut fresh_now = match &s.source {
        Source::Online { fresh, .. } => less(*fresh),
        Source::Files(_) => 0,
    };
    let mut real_rng = Lcg(31);

    // Validation perplexity, and next-word top-1/top-3 when checkpoints are chosen by them.
    // A 4-bit student is checked as the page would run it.
    let check = |st: &Student, max_ctx: usize| -> Result<(f64, Option<(f64, f64)>)> {
        let none_s = if st.spec.q4 { q4_masks(&st.model, false)? } else { Masks::none(st.cfg.num_hidden_layers) };
        let ppl = perplexity(&st.model, &val_s, &none_s, None, false)?;
        let words = if val_cases.is_empty() {
            None
        } else {
            let model = &st.model;
            match (&st.word, &st.hash) {
                (Some(head), Some(emb)) => Some(head_accuracy(model, head, emb, &enc_s, &val_cases, max_ctx, 0)?),
                _ => {
                    let fwd = |ids: &Tensor| model.forward(ids, &none_s, None);
                    Some(word_accuracy(&fwd, &dev, &enc_s, &wt_student, &val_cases, max_ctx)?)
                }
            }
        };
        Ok((ppl, words))
    };
    // A continued student is checked as loaded first, so it is only replaced by a checkpoint that beats it.
    if init.is_some() {
        for (si, st) in students.iter_mut().enumerate() {
            on(Event::Status(format!("Checking {} as loaded", st.spec.name()), 0.1));
            let (ppl, words) = check(st, max_ctx)?;
            st.best = check_key(ppl, words);
            on(Event::Eval { student: si, step: 0, ppl, words, saved: true });
        }
    }

    let mut rng = Lcg(99);
    // Word heads' positions and typed prefixes, apart from `rng` so the batches stay the same with or without them.
    let mut word_rng = Lcg(7);
    let mut prof = Profile::new(&dev);
    prof.mark("setup")?;
    prof.sums.clear();
    let vocab_path = s.out.join("vocab.json");
    for step in 1..=s.steps {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Before the decay, each student as it is, to continue from later without the decay.
        if s.decay > 0.0 && step == decay_start(s.steps, s.decay) + 1 && step > 1 {
            for st in students.iter_mut() {
                on(Event::Status(format!("Saving {} before the decay", st.spec.name()), 0.1 + 0.75 * step as f32 / s.steps as f32));
                let dir = s.out.join(format!("{}-stable", st.spec.dir_name()));
                st.save(&dir, seq, hash_spec, &vocab_path)?;
                if let Some(h) = &st.hash {
                    st.model.set_embeddings(h.table()?);
                }
            }
        }
        // The long-context finish: longer windows from here on, with the batch shrunk to keep the tokens per step,
        // and a fresh buffer of them (the teacher writes new ones, or the files are cut again).
        if s.long_steps > 0 && step == s.steps - s.long_steps + 1 {
            seq = s.long_seq;
            batch = (s.batch * short / seq).max(1);
            max_ctx = seq - 5;
            buffer.clear();
            scores.clear();
            for st in students.iter_mut() {
                st.own.clear();
            }
            match (&s.source, writer.as_mut()) {
                (Source::Online { fresh, warmup, .. }, Some(w)) => {
                    w.seq = seq;
                    fresh_now = less((fresh * short / seq).max(1));
                    cap = (cap * short / seq).max(batch);
                    let want = (warmup * short / seq).max(batch);
                    while buffer.len() < want {
                        if stop.load(Ordering::Relaxed) {
                            bail!("stopped");
                        }
                        on(Event::Status(format!("Long-context finish: teacher writing {want} samples of {seq} tokens: {}", buffer.len()), 0.1 + 0.75 * step as f32 / s.steps as f32));
                        let (new, new_scores) = w.write_scored(&teacher, 64.min(want - buffer.len()), &kept)?;
                        written += new.len() * seq;
                        all_written.extend(new.iter().cloned());
                        buffer.extend(new);
                        kept_pct = add_mass(&new_scores);
                        scores.extend(new_scores);
                    }
                }
                _ => {
                    let ids = real_texts.iter().map(|t| encode(&tok, t)).collect::<Result<Vec<_>>>()?;
                    buffer = ids.iter().flat_map(|ids| chunks(ids, seq)).collect();
                    cap = buffer.len();
                    if buffer.is_empty() {
                        bail!("no training text for the long-context finish: need at least one {seq}-token window");
                    }
                }
            }
            on(Event::Status(format!("Long-context finish: {seq}-token windows, batch {batch}, for the last {} steps", s.long_steps), 0.1 + 0.75 * step as f32 / s.steps as f32));
        }
        // Fresh text: the teacher's into the shared buffer, and each on-policy student's own.
        if let (Some(w), Source::Online { every, .. }) = (writer.as_mut(), &s.source)
            && step % every.max(&1) == 1 % every.max(&1)
        {
            let (new, new_scores) = w.write_scored(&teacher, fresh_now, &kept)?;
            prof.mark("teacher writes")?;
            written += new.len() * seq;
            all_written.extend(new.iter().cloned());
            buffer.extend(new);
            kept_pct = add_mass(&new_scores);
            scores.extend(new_scores);
            while buffer.len() > cap {
                buffer.pop_front();
                scores.pop_front();
            }
            for st in students.iter_mut().filter(|st| st.spec.on_policy > 0.0) {
                let n = ((st.spec.on_policy * batch as f64).ceil() as usize * every).clamp(1, 512);
                let own = w.write(&st.model, n, Some((&table, &vocab)))?;
                st.own.extend(own);
                while st.own.len() > 4 * n {
                    st.own.pop_front();
                }
            }
        }
        prof.mark("buffers")?;
        // The shared rows: windows of real text first (when mixed in), then the buffer's.
        let n_real = ((real_share * batch as f64).round() as usize).min(batch);
        let real_rows: Vec<Vec<u32>> = (0..n_real)
            .map(|_| {
                let run = &real[(real_rng.next() * real.len() as f32) as usize % real.len()];
                let at = (real_rng.next() * (run.len() - seq) as f32) as usize % (run.len() - seq + 1);
                run[at..at + seq].to_vec()
            })
            .collect();
        let pick: Vec<usize> = (0..batch - n_real).map(|_| (rng.next() * buffer.len() as f32) as usize % buffer.len()).collect();
        let shared: Vec<&Vec<u32>> = real_rows.iter().chain(pick.iter().map(|&i| &buffer[i])).collect();
        let shared_t = to_tensor(&shared)?;
        // The teacher's predictions on the shared rows are the same for every student, so they're computed once.
        // Text the teacher wrote was scored as it was written; real text is scored now.
        let shared_targets = if !students.iter().any(|st| st.spec.alpha > 0.0) {
            None
        } else if scores.is_empty() {
            Some(teacher_targets(&teacher, &shared_t, &kept)?)
        } else {
            let written = (!pick.is_empty()).then(|| Targets::load(&pick.iter().map(|&i| &scores[i]).collect::<Vec<_>>(), &dev)).transpose()?;
            let read = (n_real > 0).then(|| teacher_targets(&teacher, &to_tensor(&real_rows.iter().collect::<Vec<_>>())?, &kept)).transpose()?;
            match (read, written) {
                (Some(r), Some(w)) => Some(r.cat(&w)?),
                (r, w) => r.or(w),
            }
        };
        // Wait for the teacher's work to finish before the students start: without it, GPU memory grew by about
        // 200 MB a step (three students of different widths, the 1.7B teacher) until it ran out.
        dev.synchronize()?;
        prof.mark("batch + targets to GPU")?;
        for (si, st) in students.iter_mut().enumerate() {
            st.opt.set_learning_rate(lr_at(step - 1, s.steps, s.lr, s.warmup, s.decay));
            let n_own = if st.spec.on_policy > 0.0 && !st.own.is_empty() { ((st.spec.on_policy * batch as f64).round() as usize).min(batch - 1) } else { 0 };
            let n_shared = batch - n_own;
            let own: Vec<&Vec<u32>> = (0..n_own).map(|_| &st.own[(rng.next() * st.own.len() as f32) as usize % st.own.len()]).collect();
            let rows: Vec<&Vec<u32>> = shared[..n_shared].iter().copied().chain(own.iter().copied()).collect();
            let student_ids: Vec<Vec<u32>> = rows.iter().map(|r| to_student(r)).collect();
            let sb = to_tensor(&student_ids.iter().collect::<Vec<_>>())?;
            let targets = sb.narrow(1, 1, seq - 1)?.flatten_all()?;
            // A 4-bit student trains through its rounding from the decay on (straight-through).
            let none_s = if st.spec.q4 && step > decay_start(s.steps, s.decay) { q4_masks(&st.model, true)? } else { Masks::none(st.cfg.num_hidden_layers) };
            prof.mark("student ids")?;
            let input = sb.narrow(1, 0, seq - 1)?;
            st.model.grad = true;
            // A word-head student's final states feed both heads: the token one (its tied table) and the word one.
            let (logits, hidden) = if st.word.is_some() {
                let hid = st.model.forward_hidden(&input, &none_s)?.flatten_to(1)?;
                (hid.matmul(&st.model.embeddings().t()?)?, Some(hid))
            } else {
                (st.model.forward(&input, &none_s, None)?.flatten_to(1)?, None)
            };
            st.model.grad = false;
            prof.mark("student forward")?;
            let logq = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
            let hard = logq.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?;
            let n_tok_shared = n_shared * (seq - 1);
            // Per token: the teacher's rows get alpha·distill + (1 - alpha)·CE; the student's own rows distill only
            // (its own tokens aren't worth imitating).
            let loss = if st.spec.alpha > 0.0 {
                let mut p = shared_targets.as_ref().unwrap().rows(n_tok_shared)?;
                if n_own > 0 {
                    p = p.cat(&teacher_targets(&teacher, &to_tensor(&own)?, &kept)?)?;
                }
                let soft = p.cross_entropy(&logq)?;
                let n_tok = soft.dim(0)?;
                let w_soft: Vec<f32> = (0..n_tok).map(|i| if i < n_tok_shared { st.spec.alpha as f32 } else { 1.0 }).collect();
                let w_hard: Vec<f32> = (0..n_tok).map(|i| if i < n_tok_shared { 1.0 - st.spec.alpha as f32 } else { 0.0 }).collect();
                let (w_soft, w_hard) = (Tensor::new(w_soft, &dev)?, Tensor::new(w_hard, &dev)?);
                ((soft * w_soft)? + (&hard * w_hard)?)?.mean_all()?
            } else {
                hard.mean_all()?
            };
            // The word head learns the next word at up to WORD_POSITIONS word starts, with nothing of the word
            // typed for half of them and its first 1 to n - 1 letters for the rest.
            let loss = match (&st.word, &st.hash, &hidden) {
                (Some(head), Some(emb), Some(hid)) => {
                    let mut found = head.targets(&student_ids, &wt_student);
                    while found.len() > WORD_POSITIONS {
                        let i = (word_rng.next() * found.len() as f32) as usize % found.len();
                        found.swap_remove(i);
                    }
                    if found.is_empty() {
                        loss
                    } else {
                        let prefixes: Vec<String> = found
                            .iter()
                            .map(|(_, _, w)| {
                                let n = w.chars().count();
                                let k = if n < 2 || word_rng.next() < 0.5 { 0 } else { 1 + (word_rng.next() * (n - 1) as f32) as usize % (n - 1) };
                                w.chars().take(k).collect()
                            })
                            .collect();
                        let pos = Tensor::new(found.iter().map(|f| f.0 as u32).collect::<Vec<_>>(), &dev)?;
                        let tgt = Tensor::new(found.iter().map(|f| f.1).collect::<Vec<_>>(), &dev)?;
                        let refs: Vec<&str> = prefixes.iter().map(String::as_str).collect();
                        let lp = head.log_probs(&hid.index_select(&pos, 0)?, &refs, &head.table(emb)?)?;
                        let word_loss = lp.gather(&tgt.unsqueeze(1)?, 1)?.mean_all()?.neg()?;
                        (loss + (word_loss * s.word_weight)?)?
                    }
                }
                _ => loss,
            };
            prof.mark("loss")?;
            st.opt.backward_step(&loss)?;
            prof.mark("backward + optimizer")?;
            if let Some(h) = &st.hash {
                st.model.set_embeddings(h.table()?);
            }
            prof.mark("hashed table")?;
            if !st.ema.is_empty() {
                // Averages from the start of training, with less weight on the past at first.
                let d = s.ema.min((1 + step) as f64 / (10 + step) as f64);
                for (e, v) in st.ema.iter_mut().zip(&st.vars) {
                    // Detached, or each step's average would keep the last one alive through the graph.
                    *e = ((&*e * d)? + (v.as_tensor().detach() * (1.0 - d))?)?.detach();
                }
                prof.mark("average")?;
            }
            // Report CE on the teacher's text only, so students are comparable.
            let h = hard.narrow(0, 0, n_tok_shared)?.mean_all()?.to_scalar::<f32>()?;
            let a = st.avg.map_or(h, |a| 0.95 * a + 0.05 * h);
            st.avg = Some(a);
            on(Event::Step { student: si, step, loss: a });
            if step % s.eval_every == 0 || step == s.steps {
                crate::trim_gpu_pool(&dev);
                // Checked (and kept) as the running average of its weights, when there is one.
                let raw = if st.ema.is_empty() { None } else { Some(st.swap(&st.ema.clone())?) };
                let (ppl, words) = check(st, max_ctx)?;
                let key = check_key(ppl, words);
                let saved = key > st.best;
                if saved {
                    st.best = key;
                    st.snapshot = copy(&st.vars)?;
                    st.snapshot_seq = seq;
                }
                if let Some(raw) = raw {
                    st.swap(&raw)?;
                }
                on(Event::Eval { student: si, step, ppl, words, saved });
                crate::trim_gpu_pool(&dev);
                prof.mark("checks")?;
            }
        }
        if prof.on && step % 100 == 0 {
            on(Event::Status(prof.report(step), 0.1 + 0.75 * step as f32 / s.steps as f32));
        }
        if step % 20 == 0 {
            let ces: Vec<String> = students.iter().map(|st| format!("{:.3}", st.avg.unwrap_or(0.0))).collect();
            let text = if writer.is_some() { format!(", {:.2}M tokens written, top {TOP_K} hold {kept_pct:.1}%", written as f64 / 1e6) } else { String::new() };
            on(Event::Status(format!("Step {step}/{}: training CE {}{text}", s.steps, ces.join(" / ")), 0.1 + 0.75 * step as f32 / s.steps as f32));
        }
    }

    // Evaluation. The trigram learns from all the text the students saw.
    let train_tokens = if writer.is_some() { written } else { buffer.len() * seq };
    if writer.is_some() {
        on(Event::Status("Decoding the teacher's text for the trigram baseline".into(), 0.86));
        let mut text = String::new();
        for w in &all_written {
            text.push_str(&tok.decode(w, false).map_err(anyhow::Error::msg)?);
            text.push_str("\n\n");
        }
        real_texts.push(text);
    }
    let coverage = (vocab.coverage(&all_written_or(&buffer, &all_written), &table), vocab.coverage(std::slice::from_ref(&test_t), &table));
    let cases = word_cases(test_text, s.words);
    let wt_teacher = WordTokens::new(&tok, tv, |i| Some(i as u32));
    let mut rows = Vec::new();

    on(Event::Status(format!("Teacher: predicting {} next words", cases.len()), 0.87));
    let none_t = Masks::none(teacher.cfg.num_hidden_layers);
    let fwd_t = |ids: &Tensor| teacher.forward(ids, &none_t, None);
    let enc_t = |t: &str| encode(&tok, t);
    let (t1, t3) = word_accuracy(&fwd_t, &dev, &enc_t, &wt_teacher, &cases, max_ctx)?;
    let tbytes = teacher.cfg.total_params() * teacher.unembedding().1.dtype().size_in_bytes();
    rows.push(Row { name: format!("teacher ({})", s.common.model.rsplit('/').next().unwrap_or("")), params: teacher.cfg.total_params(), bytes: tbytes, tokens: None, word_top1: t1, word_top3: t3, ms_per_token: None, beam: None, first_letter: None });

    let budget = stored_bytes(&cfg);
    on(Event::Status("Building the trigram baseline".into(), 0.9));
    let tri = Trigram::build(&real_texts.iter().map(String::as_str).collect::<Vec<_>>(), budget);
    let (g1, g3) = trigram_accuracy(&tri, &cases);
    let (nb, nt) = tri.contexts();
    rows.push(Row { name: format!("trigram ({} words, {nb} + {nt} contexts)", tri.vocab()), params: 0, bytes: tri.bytes, tokens: None, word_top1: g1, word_top3: g3, ms_per_token: None, beam: None, first_letter: None });

    let n = students.len();
    for (si, st) in students.iter_mut().enumerate() {
        on(Event::Status(format!("Evaluating {}", st.spec.name()), 0.9 + 0.1 * si as f32 / n as f32));
        for (v, t) in st.vars.iter().zip(&st.snapshot) {
            v.set(t)?;
        }
        // A 4-bit student is saved rounded, so everything that loads it runs what the page runs.
        if st.spec.q4 {
            st.round_to_4_bits()?;
        }
        let dir = s.out.join(st.spec.dir_name());
        // A hashed student is saved with its table worked out, so it loads like any other, and with the rows it
        // is computed from. The page reads as much context as the kept checkpoint trained on, and it's scored
        // that way.
        st.save(&dir, st.snapshot_seq, hash_spec, &vocab_path)?;
        let max_ctx = st.snapshot_seq - 5;
        let (cfg, none_s) = (&st.cfg, Masks::none(st.cfg.num_hidden_layers));
        let tokens = token_metrics(&st.model, &test_s)?;
        let model = &st.model;
        let fwd_s = |ids: &Tensor| model.forward(ids, &none_s, None);
        let beam = word_accuracy(&fwd_s, &dev, &enc_s, &wt_student, &cases, max_ctx)?;
        // A word-head student is reported by its head, with the beam search alongside.
        let ((w1, w3), beam) = match (&st.word, &st.hash) {
            (Some(head), Some(emb)) => (head_accuracy(model, head, emb, &enc_s, &cases, max_ctx, 0)?, Some(beam)),
            _ => (beam, None),
        };
        // Completing a word from its first letter: by the head when there is one, and by beam search.
        let first_letter = {
            let b = word_accuracy_typed(&fwd_s, &dev, &enc_s, &wt_student, &cases, max_ctx, 1)?;
            match (&st.word, &st.hash) {
                (Some(head), Some(emb)) => (head_accuracy(model, head, emb, &enc_s, &cases, max_ctx, 1)?, Some(b)),
                _ => (b, None),
            }
        };
        // Speed on the CPU, where a browser runtime would run it.
        let cpu = Model::load(cfg, unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &Device::Cpu)? })?;
        let ms = ms_per_token(&cpu, 64)?;
        let (params, bytes) = student_size(cfg, st.spec.hash.then_some(hash_spec));
        let (params, bytes) = match &st.word {
            Some(w) => (params + w.bias.as_tensor().elem_count() + w.prefix.as_tensor().elem_count(), bytes + w.bytes()),
            None => (params, bytes),
        };
        rows.push(Row { name: format!("student, {}", st.spec.name()), params, bytes, tokens: Some(tokens), word_top1: w1, word_top3: w3, ms_per_token: Some(ms), beam, first_letter: Some(first_letter) });
    }
    let students = students.iter().map(|st| st.spec).collect();
    Ok(Outcome { rows, students, vocab: vocab.len(), coverage, corpus_tokens: train_tokens, word_cases: cases.len(), seconds: started.elapsed().as_secs_f64() })
}

/// All written samples when the teacher wrote them, else the fixed training windows.
fn all_written_or(buffer: &std::collections::VecDeque<Vec<u32>>, written: &[Vec<u32>]) -> Vec<Vec<u32>> {
    if written.is_empty() { buffer.iter().cloned().collect() } else { written.to_vec() }
}

/// Loads a student saved by `run` (its directory) on `device`.
pub fn load_student(dir: &Path, device: &Device) -> Result<(Model, Vocab)> {
    let cfg: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let vocab: Vocab = serde_json::from_slice(&std::fs::read(dir.join("vocab.json"))?)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, device)? };
    Ok((Model::load(&cfg, vb)?, vocab))
}

/// Whether `dir` holds a student saved by `run`.
pub fn is_student(dir: &Path) -> bool {
    ["model.safetensors", "config.json", "vocab.json"].iter().all(|f| dir.join(f).is_file())
}

/// The students in `dir`: `dir` itself if it is one, else its subfolders that are, sorted.
pub fn find_students(dir: &Path) -> Vec<PathBuf> {
    if is_student(dir) {
        return vec![dir.to_path_buf()];
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| is_student(p)).collect();
    v.sort();
    v
}

/// Folders under `root` (up to two levels down) that hold students, like `tiny` or `tiny/fixed-corpus`.
pub fn student_folders(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let subdirs = |d: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        v.sort();
        v
    };
    for d in subdirs(root) {
        if is_student(&d) || d.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.') || n == "target") {
            continue;
        }
        for d in std::iter::once(d.clone()).chain(subdirs(&d).into_iter().filter(|s| !is_student(s))) {
            if !find_students(&d).is_empty() {
                out.push(d.strip_prefix(root).unwrap_or(&d).to_string_lossy().into_owned());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;

    #[test]
    fn vocab_keeps_the_most_frequent_and_maps_the_rest_to_unk() {
        let v = Vocab::build(&[vec![5, 5, 5, 7, 7, 9, 3], vec![9, 9, 9, 1]], 3, 10);
        assert_eq!(v.teacher_ids, [u32::MAX, 9, 5]);
        let t = v.table(10);
        assert_eq!((t[9], t[5], t[7], t[1]), (1, 2, 0, 0));
        assert!((v.coverage(&[vec![9, 5, 7, 7]], &t) - 0.5).abs() < 1e-12);
        // Room left after the seen ids goes to unseen ones, lowest first.
        let big = Vocab::build(&[vec![5, 5, 3]], 5, 10);
        assert_eq!(big.teacher_ids, [u32::MAX, 5, 3, 0, 1]);
    }

    #[test]
    fn parses_student_specs() {
        let s = parse_students("0, 1, 1/0.25, 0/0.5, 0.5, x, 2, 1");
        let got: Vec<(f64, f64)> = s.iter().map(|s| (s.alpha, s.on_policy)).collect();
        assert_eq!(got, [(0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.5, 0.0)]);
        assert_eq!(s[2].name(), "distill, 25% own text");
        assert_eq!(s[2].dir_name(), "alpha-1-own-0.25");
        assert_eq!(s[0].name(), "plain CE");
        let h = parse_students("1:hash:L12, 1/0.25:hash, 1:bad, 1:L0, 1:L5:x3, 1:x1, 1:hash:L5:s4, 1:s1");
        assert_eq!(h.iter().map(|s| (s.hash, s.layers, s.repeat)).collect::<Vec<_>>(), [(true, Some(12), None), (true, None, None), (false, Some(5), Some(3)), (false, None, None), (true, Some(5), None)]);
        assert_eq!(h[0].dir_name(), "alpha-1-hash-L12");
        assert_eq!((h[2].dir_name().as_str(), h[2].name().as_str()), ("alpha-1-L5-x3", "distill, 5 layers, each run 3×"));
        assert_eq!(h[1].name(), "distill, 25% own text, hashed emb.");
        assert_eq!((h[4].slots, h[4].dir_name().as_str(), h[4].name().as_str()), (Some(4), "alpha-1-hash-L5-s4", "distill, hashed emb., 5 layers, 4-slot stream"));
        assert_eq!(h.len(), 5, "1:s1 is the plain student, already listed");
    }

    #[test]
    fn hash_features_cover_the_spelling() {
        let f = hash_features("Ġcat", 1 << 20);
        // #Ġcat, then <Ġc Ġca cat at>, <Ġ Ġc ca at t>, Ġ c a t: 14 features, all distinct at this many buckets.
        assert_eq!(f.len(), 14);
        let total: f32 = f.iter().map(|(_, w)| w * w).sum();
        assert!((total - 1.0).abs() < 1e-5);
        // Repeats share a bucket and add their weights.
        assert!(hash_features("aaaa", 1 << 20).len() < 1 + 4 + 5 + 4);
        assert!(hash_features(&"x".repeat(100), 64).iter().all(|&(b, _)| b < 64));
        assert_eq!(fnv1a("a"), 0xe40c292c);
    }

    /// Forward against backward time of tonight's student shape (hashed, 14 layers each run twice) on the CPU, for
    /// the training-speed investigation: `cargo test --release forward_backward_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn forward_backward_cost() {
        let cfg = Config {
            hidden_size: 160,
            intermediate_size: 448,
            num_hidden_layers: 14,
            num_attention_heads: 5,
            num_key_value_heads: Some(1),
            head_dim: None,
            vocab_size: 16384,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 512,
            tie_word_embeddings: true,
            rope_scaling: None,
            layer_repeat: Some(2),
            train_context: None,
            stream_slots: None,
            weight_bits: None,
            attn_gate: false,
            ngram_buckets: None,
            qk_norm: false,
            hybrid: None,
        };
        let dev = Device::Cpu;
        let mut model = Model::random(&cfg, DType::F32, &dev).unwrap();
        let mut vars = model.make_trainable_all().unwrap();
        let tokens: Vec<Option<String>> = (0..cfg.vocab_size).map(|i| (i > 0).then(|| format!("t{i}"))).collect();
        let h = HashEmbed::new(&tokens, HashSpec { buckets: 4096, own: 1024, max_features: MAX_FEATURES }, cfg.hidden_size, &dev).unwrap();
        let stored = model.embeddings().id();
        vars.retain(|v| v.as_tensor().id() != stored);
        vars.extend([h.grams.clone(), h.own.clone()]);
        let mut opt = AdamW::new(vars, ParamsAdamW::default()).unwrap();
        let (b, t) = (4, 255);
        let ids = Tensor::from_vec((0..b * t).map(|i| (i * 7919 % 16383 + 1) as u32).collect::<Vec<_>>(), (b, t), &dev).unwrap();
        let none = Masks::none(cfg.num_hidden_layers);
        for round in 0..3 {
            let t0 = Instant::now();
            model.set_embeddings(h.table().unwrap());
            let t_table = t0.elapsed().as_secs_f64();
            model.grad = true;
            let logits = model.forward(&ids, &none, None).unwrap().flatten_to(1).unwrap();
            let loss = candle_nn::ops::log_softmax(&logits, D::Minus1).unwrap().mean_all().unwrap();
            let _ = loss.to_scalar::<f32>().unwrap();
            let t_fwd = t0.elapsed().as_secs_f64() - t_table;
            opt.backward_step(&loss).unwrap();
            let t_bwd = t0.elapsed().as_secs_f64() - t_table - t_fwd;
            eprintln!("round {round}: table {:.0} ms, forward {:.0} ms, backward + optimizer {:.0} ms ({:.1}x forward)", 1e3 * t_table, 1e3 * t_fwd, 1e3 * t_bwd, t_bwd / t_fwd);
        }
    }

    #[test]
    fn continued_student_starts_from_the_saved_one() {
        let dev = Device::Cpu;
        let mut cfg = crate::model::tests::tiny_cfg();
        cfg.stream_slots = Some(3);
        let spec = parse_students("1:hash:L3:s3")[0];
        let tokens: Vec<Option<String>> = (0..cfg.vocab_size).map(|i| (i > 0).then(|| format!("Ġt{i}"))).collect();
        let hash = HashSpec { buckets: 64, own: 4, max_features: MAX_FEATURES };
        let (mut model, vars, emb) = new_student_model(&cfg, &spec, None, &tokens, hash, &dev).unwrap();
        // Random weights at a scale where all of them show in the output.
        for v in &vars {
            v.set(&Tensor::randn(0f32, 0.3, v.shape(), &dev).unwrap()).unwrap();
        }
        let emb = emb.unwrap();
        model.set_embeddings(emb.table().unwrap());

        let dir = std::env::temp_dir().join(format!("ap-init-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        model.save(&dir.join("model.safetensors")).unwrap();
        emb.save(hash, &dir).unwrap();
        std::fs::write(dir.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        let vocab = Vocab { teacher_ids: (0..cfg.vocab_size as u32).map(|i| if i == 0 { u32::MAX } else { i }).collect(), teacher: None };
        std::fs::write(dir.join("vocab.json"), serde_json::to_string(&vocab).unwrap()).unwrap();

        let init = Init::read(&dir).unwrap();
        assert_eq!(init.hash.map(|h| (h.buckets, h.own)), Some((64, 4)));
        init.check(&spec).unwrap();
        for other in ["1:hash:L3:s2", "1:hash:L4", "1:L3:s3", "1:hash:x2"] {
            assert!(init.check(&parse_students(other)[0]).is_err(), "{other} should be refused");
        }
        let (back, back_vars, _) = new_student_model(&init.cfg, &spec, Some(&init), &tokens, init.hash.unwrap(), &dev).unwrap();
        assert_eq!(back_vars.len(), vars.len());
        for (a, b) in vars.iter().zip(&back_vars) {
            assert!(crate::model::tests::max_diff(a.as_tensor(), b.as_tensor()) < 1e-6);
        }
        let x = Tensor::new(&[[3u32, 9, 1, 40, 7]], &dev).unwrap();
        let none = Masks::none(3);
        let diff = crate::model::tests::max_diff(&model.forward(&x, &none, None).unwrap(), &back.forward(&x, &none, None).unwrap());
        assert!(diff < 1e-4, "{diff}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lexicon_keeps_the_commonest_words_sorted() {
        // the ×3, cat ×2, then ties of one in byte order (capitals first); the result is sorted.
        let lex = lexicon(&["x the cat sat on the mat, the cat ran", " The end"], 3);
        assert_eq!(lex, ["The", "cat", "the"]);
    }

    /// A word head over a toy lexicon, with hashed embeddings for 8 tokens: UNK, " the", " cat", " ca", "t", " car",
    /// " sat" and ".".
    fn toy_head() -> (WordHead, HashEmbed, WordTokens) {
        let text = ["", " the", " cat", " ca", "t", " car", " sat", "."];
        let spell: Vec<Option<String>> = text.iter().map(|t| (!t.is_empty()).then(|| t.replace(' ', "Ġ"))).collect();
        let hash = HashSpec { buckets: 64, own: 4, max_features: MAX_FEATURES };
        let emb = HashEmbed::new(&spell, hash, 8, &Device::Cpu).unwrap();
        let words = ["car", "cart", "cat", "sat", "the"].map(String::from).to_vec();
        let head = WordHead::new(WordSpec { prefix_buckets: 32, words }, &spell, &emb, hash, &Device::Cpu).unwrap();
        let letters = |s: &str| !s.is_empty() && s.chars().all(char::is_alphabetic);
        let wt = WordTokens {
            start: text.iter().map(|s| s.strip_prefix(' ').is_some_and(letters)).collect(),
            cont: text.iter().map(|s| letters(s)).collect(),
            text: text.map(String::from).to_vec(),
        };
        (head, emb, wt)
    }

    #[test]
    fn word_head_finds_targets_and_prefix_ranges() {
        let (head, _, wt) = toy_head();
        assert_eq!(head.range(""), (0, 5));
        assert_eq!(head.range("ca"), (0, 3));
        assert_eq!(head.range("car"), (0, 2));
        assert_eq!(head.range("x"), (5, 5));
        // " the" " ca" "t" " sat" "." " car": words start at tokens 1, 2 (" ca" + "t" = cat), 4; " car" at the end
        // of the window may continue, so it isn't a target.
        let rows = vec![vec![7, 1, 3, 4, 6, 7, 5]];
        let got: Vec<(usize, String)> = head.targets(&rows, &wt).into_iter().map(|(p, _, w)| (p, w)).collect();
        assert_eq!(got, [(0, "the".to_string()), (1, "cat".to_string()), (3, "sat".to_string())]);
    }

    #[test]
    fn word_head_masks_to_the_prefix_and_trains_every_part() {
        let (head, emb, _) = toy_head();
        // Give the prefix rows something, so their gradient isn't zeroed by the zero start.
        head.prefix.set(&Tensor::randn(0f32, 0.1, head.prefix.shape(), &Device::Cpu).unwrap()).unwrap();
        let hidden = Tensor::randn(0f32, 1.0, (2, 8), &Device::Cpu).unwrap();
        let lp = head.log_probs(&hidden, &["", "ca"], &head.table(&emb).unwrap()).unwrap();
        let p = lp.exp().unwrap().to_vec2::<f32>().unwrap();
        assert!((p[0].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((p[1][..3].iter().sum::<f32>() - 1.0).abs() < 1e-5 && p[1][3] == 0.0 && p[1][4] == 0.0);
        let loss = lp.gather(&Tensor::new(&[[4u32], [2]], &Device::Cpu).unwrap(), 1).unwrap().mean_all().unwrap().neg().unwrap();
        let grads = loss.backward().unwrap();
        for (name, var) in [("grams", &emb.grams), ("own", &emb.own), ("bias", &head.bias), ("prefix", &head.prefix)] {
            let g = grads.get(var.as_tensor()).unwrap_or_else(|| panic!("no gradient for {name}"));
            assert!(g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0, "{name}");
        }
    }

    #[test]
    fn hashed_table_trains_through_the_model() {
        let mut model = tiny_model();
        let v = model.cfg.vocab_size;
        let tokens: Vec<Option<String>> = (0..v).map(|i| (i > 0).then(|| format!("tok{i}"))).collect();
        let h = HashEmbed::new(&tokens, HashSpec { buckets: 16, own: 4, max_features: MAX_FEATURES }, model.cfg.hidden_size, &Device::Cpu).unwrap();
        // Own rows start at zero, so UNK (no features) starts at zero too.
        let t = h.table().unwrap();
        assert_eq!(t.dims(), [v, model.cfg.hidden_size]);
        assert_eq!(t.get(0).unwrap().abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
        model.set_embeddings(t);
        model.grad = true;
        let ids = Tensor::new(&[[1u32, 2, 3]], &Device::Cpu).unwrap();
        let loss = model.forward(&ids, &Masks::none(model.cfg.num_hidden_layers), None).unwrap().sqr().unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();
        for var in [&h.grams, &h.own] {
            let g = grads.get(var.as_tensor()).expect("no gradient reached the hashed rows");
            assert!(g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0);
        }
    }

    #[test]
    fn lr_warms_up_then_decays() {
        let cos = |step| lr_at(step, 1000, 1.0, 0.05, 0.0);
        assert!(cos(0) < 0.05);
        assert!((cos(49) - 1.0).abs() < 1e-9);
        assert!(cos(500) < 1.0 && cos(500) > 0.4);
        assert!((cos(999) - 0.1).abs() < 0.01);
        // Warm-up, steady, then down to a tenth over the last fifth.
        let wsd = |step| lr_at(step, 1000, 1.0, 0.05, 0.2);
        assert!(wsd(0) < 0.05);
        assert_eq!((wsd(49), wsd(500), wsd(799)), (1.0, 1.0, 1.0));
        assert_eq!(decay_start(1000, 0.2), 800);
        assert!(wsd(900) < 0.6 && wsd(900) > 0.5);
        assert!((wsd(999) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn rounds_to_4_bits_by_groups() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (3, 64), &dev).unwrap();
        let r = round4(&w).unwrap();
        // Each group of 32 keeps at most 15 levels, its largest magnitude, and rounds again to itself.
        for row in r.to_vec2::<f32>().unwrap() {
            for g in row.chunks(Q4_GROUP) {
                let mut levels: Vec<i64> = g.iter().map(|x| (x * 1e6).round() as i64).collect();
                levels.sort();
                levels.dedup();
                assert!(levels.len() <= 15);
            }
        }
        let max = |t: &Tensor| t.abs().unwrap().max_keepdim(1).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (a, b) in max(&w.narrow(1, 0, 32).unwrap()).iter().zip(max(&r.narrow(1, 0, 32).unwrap())) {
            assert!((a - b).abs() < 2e-3 * a, "{a} vs {b}");
        }
        let again = round4(&r).unwrap();
        assert!((again - &r).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-6);
        // The straight-through version passes the gradient on unchanged.
        let v = candle_core::Var::from_tensor(&w).unwrap();
        let g = fake4(v.as_tensor()).unwrap().sum_all().unwrap().backward().unwrap();
        assert_eq!(g.get(v.as_tensor()).unwrap().to_vec2::<f32>().unwrap(), vec![vec![1f32; 64]; 3]);
    }

    #[test]
    fn parses_gates_ngrams_and_muon() {
        let s = parse_students("1:hash:L4:gate:ng:muon, 1:muon, 1:hash:L4");
        assert_eq!(s.iter().map(|s| (s.gate, s.ngram, s.muon)).collect::<Vec<_>>(), [(true, true, true), (false, false, true), (false, false, false)]);
        assert_eq!(s[0].dir_name(), "alpha-1-hash-L4-gate-ng-muon");
        assert_eq!(s[0].name(), "distill, hashed emb., 4 layers, gated attention, n-gram input, Muon");
        let cfg = spec_config(&crate::model::tests::tiny_cfg(), &s[0], 8, 100).unwrap();
        assert_eq!((cfg.attn_gate, cfg.ngram_buckets, cfg.num_hidden_layers), (true, Some(100), 4));
        // Gates are an int8 row per head per layer; n-gram rows are int8 rows with a scale each.
        let plain = spec_config(&crate::model::tests::tiny_cfg(), &s[2], 8, 100).unwrap();
        assert_eq!(stored_bytes(&cfg) - stored_bytes(&plain), 4 * (4 * 32 + 4 * 4) + 100 * 32 + 4 * 100);
        assert_eq!(cfg.total_params() - plain.total_params(), 4 * 4 * 32 + 100 * 32);
    }

    #[test]
    fn muon_takes_the_layer_matrices_and_adam_the_rest() {
        let mut cfg = crate::model::tests::tiny_cfg();
        cfg.attn_gate = true;
        let mut model = Model::random(&cfg, DType::F32, &Device::Cpu).unwrap();
        let vars = model.make_trainable_all().unwrap();
        let n = vars.len();
        let opt = Opt::new(&model, vars.clone(), true, 1e-3).unwrap();
        // q, k, v, o, gate, up and down in each of 3 layers; norms, gates and the embedding stay on AdamW.
        assert_eq!(opt.muon.as_ref().map(|m| m.len()), Some(7 * 3));
        assert!(Opt::new(&model, vars, false, 1e-3).unwrap().muon.is_none());
        assert!(n > 7 * 3);
    }

    #[test]
    fn parses_width_and_4_bits() {
        let s = parse_students("1:hash:h192:L10:q4, 1:h0");
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].hidden, s[0].q4, s[0].layers), (Some(192), true, Some(10)));
        assert_eq!(s[0].dir_name(), "alpha-1-hash-L10-h192-q4");
        assert_eq!(s[0].name(), "distill, hashed emb., 10 layers, width 192, 4-bit");
        assert_eq!((ffn_for(160), ffn_for(192), ffn_for(256)), (448, 544, 704));
    }

    #[test]
    fn cuts_text_into_pieces_at_blank_lines() {
        let text = "aaaa\n\nbbbb\n\ncccc";
        assert_eq!(pieces(text, 8), ["aaaa\n\n", "bbbb\n\n", "cccc"]);
        assert_eq!(pieces("abcdefgh", 3), ["abc", "def", "gh"]);
        assert_eq!(pieces("", 3), Vec::<&str>::new());
    }

    #[test]
    fn sampling_respects_min_p_and_temperature() {
        let dev = Device::Cpu;
        // Probabilities ∝ e^logit: token 3 is far below 5% of token 1, so min-p 0.05 must never pick it.
        let logits = Tensor::new(&[[0.0f32, 5.0, 4.0, -1.0, 4.5]], &dev).unwrap().broadcast_as((400, 5)).unwrap().contiguous().unwrap();
        let t = Tensor::ones((400, 1), DType::F32, &dev).unwrap();
        let picks = sample(&logits, &t, 0.05).unwrap().to_vec1::<u32>().unwrap();
        assert!(picks.iter().all(|&p| [1, 2, 4].contains(&p)), "{picks:?}");
        assert!([1, 2, 4].iter().all(|x| picks.contains(x)));
        // Near-zero temperature always takes the most likely token.
        let cold = Tensor::full(1e-4f32, (400, 1), &dev).unwrap();
        assert!(sample(&logits, &cold, 0.05).unwrap().to_vec1::<u32>().unwrap().iter().all(|&p| p == 1));
    }

    #[test]
    fn continues_prompts_with_forbidden_tokens_ruled_out() {
        let m = tiny_model();
        let dev = Device::Cpu;
        let prompts = Tensor::new(&[[1u32, 2, 3], [4, 5, 6]], &dev).unwrap();
        let mut forbid = vec![0f32; 50];
        forbid[..25].fill(f32::NEG_INFINITY);
        let forbid = Tensor::new(forbid, &dev).unwrap();
        let t = Tensor::ones((2, 1), DType::F32, &dev).unwrap();
        let mut seen = Vec::new();
        let out = continue_batch(&m, &prompts, 6, &t, 1e-9, Some(&forbid), &mut |l| Ok(seen.push(l.dims3()?))).unwrap().to_vec2::<u32>().unwrap();
        assert_eq!(out[0][..3], [1, 2, 3]);
        assert!(out.iter().all(|r| r.len() == 9 && r[3..].iter().all(|&x| x >= 25)), "{out:?}");
        // Logits for every position but the last: the 3-token prompt, then 5 of the 6 new tokens.
        assert_eq!(seen, [[(2, 3, 50)].as_slice(), &[(2, 1, 50); 5]].concat());
    }

    #[test]
    fn top_k_across_blocks_matches_a_full_sort() {
        let dev = Device::Cpu;
        let mut rng = Lcg(7);
        let (n, m) = (3, 2500);
        let x: Vec<f32> = (0..n * m).map(|_| rng.next()).collect();
        let (cols, vals) = top_k(&Tensor::from_vec(x.clone(), (n, m), &dev).unwrap(), 64).unwrap();
        let (cols, vals) = (cols.to_vec2::<u32>().unwrap(), vals.to_vec2::<f32>().unwrap());
        for r in 0..n {
            let mut want: Vec<usize> = (0..m).collect();
            want.sort_by(|&a, &b| x[r * m + b].total_cmp(&x[r * m + a]));
            assert_eq!(cols[r], want[..64].iter().map(|&c| c as u32).collect::<Vec<_>>());
            assert!(cols[r].iter().zip(&vals[r]).all(|(&c, &v)| x[r * m + c as usize] == v));
        }
    }

    #[test]
    fn top_k_on_the_gpu_matches_the_cpu() {
        let Ok(gpu) = Device::new_cuda(0) else { return };
        let mut rng = Lcg(11);
        let x: Vec<f32> = (0..300 * 12289).map(|_| rng.next()).collect();
        let x = Tensor::from_vec(x, (300, 12289), &Device::Cpu).unwrap();
        let (_, v1) = top_k(&x, TOP_K).unwrap();
        let (c2, v2) = top_k(&x.to_device(&gpu).unwrap(), TOP_K).unwrap();
        // Equal values may come in either order, so compare values, and check each column holds its value.
        assert_eq!(v1.to_vec2::<f32>().unwrap(), v2.to_vec2::<f32>().unwrap());
        let picked = x.gather(&c2.to_device(&Device::Cpu).unwrap(), 1).unwrap();
        assert_eq!(picked.to_vec2::<f32>().unwrap(), v1.to_vec2::<f32>().unwrap());
    }

    #[test]
    fn scored_writing_matches_scoring_afterwards() {
        let m = tiny_model();
        let dev = Device::Cpu;
        let mut w = Writer { seed_ids: (0..200u32).map(|i| i * 7 % 50).collect(), seq: 40, rng: Lcg(3) };
        // Student vocabulary: UNK plus teacher tokens 0..30.
        let kept = Tensor::arange(0u32, 30, &dev).unwrap();
        let (rows, stored) = w.write_scored(&m, 3, &kept).unwrap();
        assert_eq!((rows.len(), stored.len()), (3, 3));
        let again = teacher_targets(&m, &Tensor::new(rows, &dev).unwrap(), &kept).unwrap();
        let loaded = Targets::load(&stored.iter().collect::<Vec<_>>(), &dev).unwrap();
        assert_eq!(loaded.idx.dims2().unwrap(), (3 * 39, 31.min(TOP_K)));
        let diff = (&loaded.p - &again.p).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-4, "{diff}");
        assert_eq!(loaded.idx.to_vec2::<u32>().unwrap(), again.idx.to_vec2::<u32>().unwrap());
        // Every student token is kept here (31 < TOP_K), so each position's probabilities sum to 1.
        let sums = again.p.sum(1).unwrap().to_vec1::<f32>().unwrap();
        assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-4), "{sums:?}");
    }

    #[test]
    fn token_metrics_count_hits() {
        let m = tiny_model();
        let w = vec![(0..20u32).map(|i| i * 3 % 50).collect::<Vec<_>>()];
        let r = token_metrics(&m, &w).unwrap();
        assert!(r.ppl > 1.0 && (0.0..=1.0).contains(&r.top1) && r.top3 >= r.top1);
        assert!((r.ppl / crate::perplexity(&m, &w, &Masks::none(3), None, false).unwrap() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn finds_word_cases() {
        let text = format!("{} the cat sat, then ran.", "x".repeat(200));
        let cases = word_cases(&text, 10);
        let words: Vec<&str> = cases.iter().map(|c| c.word.as_str()).collect();
        assert_eq!(words, ["the", "cat", "sat", "then", "ran"]);
        assert!(cases[1].context.ends_with(" the"));
    }

    #[test]
    fn beam_search_assembles_words_from_pieces() {
        // Tokens: 0 " ca", 1 "t", 2 "r", 3 ".", 4 " dog". The "model" always prefers " ca", then "t" over "r".
        let wt = WordTokens {
            start: vec![true, false, false, false, true],
            cont: vec![false, true, true, false, false],
            text: vec![" ca".into(), "t".into(), "r".into(), ".".into(), " dog".into()],
        };
        let row = [3.0f32, 2.0, 1.0, 2.5, 0.5];
        let forward = |ids: &Tensor| -> candle_core::Result<Tensor> {
            let (b, t) = ids.dims2()?;
            Tensor::new(&row, &Device::Cpu)?.reshape((1, 1, 5))?.broadcast_as((b, t, 5))?.contiguous()
        };
        let words = predict_words(&forward, &Device::Cpu, &[3, 3], &wt, "", 3, 4, 3).unwrap();
        assert_eq!(words.len(), 3);
        assert!(words.contains(&"dog".to_string()) && words.contains(&"cat".to_string()), "{words:?}");
        // Completing a half-typed word: only words starting with it.
        let words = predict_words(&forward, &Device::Cpu, &[3, 3], &wt, "car", 3, 4, 3).unwrap();
        assert!(words.contains(&"car".to_string()) && words.iter().all(|w| w.starts_with("car")), "{words:?}");
        let words = predict_words(&forward, &Device::Cpu, &[3, 3], &wt, "do", 3, 4, 3).unwrap();
        assert!(words[0] == "dog" && words.iter().all(|w| w.starts_with("dog")), "{words:?}");
    }

    #[test]
    fn finds_saved_students() {
        let root = std::env::temp_dir().join(format!("tiny-find-{}", std::process::id()));
        for d in ["run/alpha-0", "run/alpha-1", "run/sub/alpha-0", "empty/x"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
            if d.contains("alpha") {
                for f in ["model.safetensors", "config.json", "vocab.json"] {
                    std::fs::write(root.join(d).join(f), "").unwrap();
                }
            }
        }
        assert_eq!(find_students(&root.join("run")), [root.join("run/alpha-0"), root.join("run/alpha-1")]);
        assert_eq!(find_students(&root.join("run/alpha-1")), [root.join("run/alpha-1")]);
        assert!(find_students(&root.join("missing")).is_empty());
        assert_eq!(student_folders(&root), ["run", "run/sub"]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn splits_typed_text() {
        assert_eq!(split_typed("the ca"), ("the", "ca"));
        assert_eq!(split_typed("the "), ("the", ""));
        assert_eq!(split_typed("the"), ("", "the"));
        assert_eq!(split_typed("end. "), ("end.", ""));
        assert_eq!(split_typed("a café"), ("a", "café"));
        assert_eq!(split_typed(""), ("", ""));
    }

    #[test]
    fn int8_size_counts_rows_and_scales() {
        let mut cfg = crate::model::tests::tiny_cfg();
        cfg.num_hidden_layers = 0;
        // Only the tied embedding (50 x 32 bytes + 50 scales), the final norm and the id map.
        assert_eq!(stored_bytes(&cfg), 50 * 32 + 50 * 4 + 32 * 4 + 50 * 2);
        // At 4 bits, a layer's matrices take half a byte per weight and 2 bytes per group of 32; the embedding stays.
        cfg.num_hidden_layers = 1;
        let int8 = stored_bytes(&cfg);
        cfg.weight_bits = Some(4);
        let (h, i, q, kv) = (32, 64, 32, 16);
        let m8 = |r: usize, c: usize| r * c + 4 * r;
        let m4 = |r: usize, c: usize| r * c / 2 + 2 * r * c.div_ceil(32);
        let d = m8(q, h) + 2 * m8(kv, h) + m8(h, q) + 2 * m8(i, h) + m8(h, i) - (m4(q, h) + 2 * m4(kv, h) + m4(h, q) + 2 * m4(i, h) + m4(h, i));
        assert_eq!(stored_bytes(&cfg), int8 - d);
    }
}
