//! Export a tiny student for the browser: one file (`guesser.bin`) holding its weights at int8 and everything
//! the page needs to tokenize text and spell words, read by `front-end/guesser/guesser.js`. Also writes `selftest.json`, cases
//! the JavaScript is checked against (`front-end/guesser/selftest.mjs`): its tokenizer, logits, suggestions and greedy writing.
//! Also reports what int8 costs in next-word accuracy.
//!
//! `guesser.bin`: the bytes `TNYG`, a little-endian u32 header length, the JSON header, spaces up to a multiple of
//! 8 bytes, then the blobs the header lists, each at an `offset` from there that's a multiple of 8. A blob is a
//! flat little-endian array:
//! - every weight matrix `name` `[rows, cols]` as int8 `name` with an f32 scale per row in `name.scale`
//!   (weight = int8 × scale, the scale being the row's largest magnitude / 127), and every vector as f32;
//! - for a student stored at 4 bits (`Config::weight_bits`), the layers' matrices instead as `q4` `name`
//!   `[rows, cols]` (half a byte per weight) with an f16 scale per group of 32 along a row in `name.scale`
//!   `[rows, cols / 32]`: as `tiny::round4` rounds them, weight = (nibble − 8) × scale. In each group, byte j holds
//!   weight j in its low four bits and weight j + 16 in its high four, so a 16-byte load unpacks into two runs;
//! - `tok.byte_ids` (u16 `[256]`): the teacher token for each byte, as the byte-level BPE alphabet spells it
//!   (65535 for a byte the vocabulary lacks, which the tokenizer drops);
//! - `tok.merges` (u16 `[n, 3]`): the teacher's BPE merges in rank order, as (left, right, merged) token ids;
//! - `tok.teacher_ids` (u16 `[vocab]`): the teacher token of each student token (65535 for UNK, student id 0);
//! - `tok.text` (u8) and `tok.text_ends` (u32 `[vocab]`): each student token's text (UTF-8, with its leading
//!   space), concatenated, and where each ends;
//! - `tok.word` (u8 `[vocab]`): bit 0 if the token can start a word (a space then letters), bit 1 if it can
//!   continue one (letters only), as in `tiny::WordTokens`.
//!
//! A student with hashed embeddings (`meta.hash`) has no `model.embed_tokens.weight`. It has the rows the table is
//! computed from instead, `hash.grams` and `hash.own` (int8 like the other matrices), and `tok.spell` (u8) and
//! `tok.spell_ends` (u32 `[vocab]`): each token as the tokenizer spells it, which its features are hashed from
//! (empty for UNK). The page works the table out when it loads, as `page_table` does.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::model::{Config, Masks, Model};
use crate::tiny::{self, HashSpec, WordTokens};
use crate::trigram::Trigram;

/// What the page keeps of the text before the cursor, in tokens (as the GUI's "try a student"), for a student
/// trained on 256-token windows; one trained on longer ones (`Config::train_context`) reads 6 fewer than that.
pub const CONTEXT: usize = 250;

/// Tokens of context the page reads for a student with config `cfg`.
fn page_context(cfg: &Config) -> usize {
    cfg.train_context.map_or(CONTEXT, |t| t.saturating_sub(6)).max(32)
}

/// The student's weights at int8: (name, int8 values, per-row scales) for matrices, (name, values) for vectors,
/// and for a 4-bit student its layers' matrices as (name, packed nibbles, f16 group scales).
pub(crate) struct Quantized {
    pub(crate) matrices: Vec<(String, [usize; 2], Vec<i8>, Vec<f32>)>,
    pub(crate) vectors: Vec<(String, Vec<f32>)>,
    pub(crate) q4: Vec<(String, [usize; 2], Vec<u8>, Vec<half::f16>)>,
    /// For a 4-bit matrix whose scales are bytes (`scales_to_bytes`): each group's byte, and the table of 256 f32
    /// scales they index. Its `q4` scales are the table's values (so `dequantized` is what the page computes).
    pub(crate) tables: HashMap<String, (Vec<u8>, Vec<f32>)>,
}

impl Quantized {
    /// Every 4-bit matrix's scales as a byte each into a table of 256 scales of its own, spaced evenly in the log
    /// between its smallest and largest (each an f16 value, as the scales were): a group's scale changes by 0.4% on
    /// average, 1% at most (`scripts/qwen35_study.py scales8`: KL unchanged), and a scale takes a byte, not two
    /// (2026-11-06, chat-export --scale-bits 8).
    pub(crate) fn scales_to_bytes(&mut self) {
        for (name, _, _, scales) in &mut self.q4 {
            let logs: Vec<f32> = scales.iter().map(|s| s.to_f32()).filter(|&s| s > 0.0).map(f32::ln).collect();
            let (lo, hi) = logs.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            let (lo, hi) = if logs.is_empty() { (0.0, 0.0) } else { (lo, hi) };
            let table: Vec<f32> = (0..256).map(|k| half::f16::from_f32((lo + (hi - lo) * k as f32 / 255.0).exp()).to_f32()).collect();
            let step = if hi > lo { 255.0 / (hi - lo) } else { 0.0 };
            let bytes: Vec<u8> = scales
                .iter_mut()
                .map(|s| {
                    let x = s.to_f32();
                    let k = if x > 0.0 { ((x.ln() - lo) * step).round().clamp(0.0, 255.0) as usize } else { 0 };
                    // The nearest of the neighbours in value (the rounding above is in the log).
                    let k = [k.saturating_sub(1), k, (k + 1).min(255)].into_iter().min_by(|&a, &b| (table[a] - x).abs().total_cmp(&(table[b] - x).abs())).unwrap();
                    *s = half::f16::from_f32(table[k]);
                    k as u8
                })
                .collect();
            self.tables.insert(name.clone(), (bytes, table));
        }
    }
}

/// Whether `name` is one of a layer's matrices (the ones a 4-bit student stores at 4 bits).
fn layer_matrix(name: &str) -> bool {
    name.starts_with("model.layers.") && name.ends_with("_proj.weight")
}

/// Rows (each a multiple of `tiny::Q4_GROUP` long) at 4 bits as `tiny::round4` rounds them: packed as
/// `guesser.bin` stores them, with their f16 group scales.
fn quantize4(w: &[f32]) -> (Vec<u8>, Vec<half::f16>) {
    const G: usize = tiny::Q4_GROUP;
    let (mut packed, mut scales) = (Vec::with_capacity(w.len() / 2), Vec::with_capacity(w.len() / G));
    for g in w.chunks(G) {
        let s = half::f16::from_f32(g.iter().fold(0f32, |m, x| m.max(x.abs())) / 7.0);
        let sf = s.to_f32().max(1e-30);
        let nib = |x: f32| ((x / sf).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
        packed.extend((0..G / 2).map(|j| nib(g[j]) | nib(g[j + G / 2]) << 4));
        scales.push(s);
    }
    (packed, scales)
}

/// `quantize4` with each group's scale chosen among absmax · α / 7 (α from 1 down to 0.5 by 0.025) by the squared
/// error it leaves, each weight's error weighted by `col` (the mean square of the input it multiplies, per column,
/// from calibration text) when given: the same format, so the page reads it as any 4-bit matrix. Rows of `cols`.
pub(crate) fn quantize4_search(w: &[f32], cols: usize, col: Option<&[f32]>) -> (Vec<u8>, Vec<half::f16>) {
    const G: usize = tiny::Q4_GROUP;
    let groups = w.len() / G;
    let (mut packed, mut scales) = (vec![0u8; w.len() / 2], vec![half::f16::ZERO; groups]);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = groups.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (t, (pk, ss)) in packed.chunks_mut(per * G / 2).zip(scales.chunks_mut(per)).enumerate() {
            sc.spawn(move || {
                for (j, (p, s)) in pk.chunks_mut(G / 2).zip(ss.iter_mut()).enumerate() {
                    let g = t * per + j;
                    let x = &w[g * G..(g + 1) * G];
                    let c0 = (g * G) % cols;
                    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let mut best = (f32::INFINITY, half::f16::ZERO);
                    for i in 0..=20 {
                        let sh = half::f16::from_f32(amax * (1.0 - 0.025 * i as f32) / 7.0);
                        let sf = sh.to_f32().max(1e-30);
                        let e: f32 = x
                            .iter()
                            .enumerate()
                            .map(|(k, &v)| {
                                let d = (v / sf).round().clamp(-7.0, 7.0) * sf - v;
                                d * d * col.map_or(1.0, |c| c[c0 + k])
                            })
                            .sum();
                        if e < best.0 {
                            best = (e, sh);
                        }
                    }
                    let sf = best.1.to_f32().max(1e-30);
                    let nib = |v: f32| ((v / sf).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    for k in 0..G / 2 {
                        p[k] = nib(x[k]) | nib(x[k + G / 2]) << 4;
                    }
                    *s = best.1;
                }
            });
        }
    });
    (packed, scales)
}

/// Rows already rounded to 4 bits (each value a whole multiple, −7 to 7, of its group's scale) packed as
/// `quantize4` packs them, with those scales.
pub(crate) fn pack4(w: &[f32], scales: &[half::f16]) -> Result<Vec<u8>> {
    const G: usize = tiny::Q4_GROUP;
    let mut packed = Vec::with_capacity(w.len() / 2);
    for (g, s) in w.chunks(G).zip(scales) {
        let sf = s.to_f32().max(1e-30);
        let nib = |x: f32| -> Result<u8> {
            let q = x / sf;
            if (q - q.round()).abs() > 1e-3 || q.round().abs() > 7.0 {
                bail!("{x} isn't a whole multiple of its scale {sf} between −7 and 7");
            }
            Ok((q.round() as i32 + 8) as u8)
        };
        for j in 0..G / 2 {
            packed.push(nib(g[j])? | nib(g[j + G / 2])? << 4);
        }
    }
    Ok(packed)
}

/// Rows already as 4-bit codes (each 1 to 15: the value over its group's scale, plus 8) packed as `quantize4` packs
/// them (`qwen35_reference.py gptq` writes them so, a quarter the size of the values).
pub(crate) fn pack4_codes(codes: &[u8]) -> Result<Vec<u8>> {
    const G: usize = tiny::Q4_GROUP;
    let mut packed = Vec::with_capacity(codes.len() / 2);
    for g in codes.chunks(G) {
        if g.len() != G || g.iter().any(|&c| !(1..=15).contains(&c)) {
            bail!("a group of {} codes, or one outside 1 to 15", g.len());
        }
        for j in 0..G / 2 {
            packed.push(g[j] | g[j + G / 2] << 4);
        }
    }
    Ok(packed)
}

pub(crate) fn quantize(weights: &HashMap<String, Tensor>, bits4: bool) -> Result<Quantized> {
    let mut names: Vec<&String> = weights.keys().collect();
    names.sort();
    let (mut matrices, mut vectors, mut q4) = (Vec::new(), Vec::new(), Vec::new());
    for name in names {
        let t = weights[name].to_dtype(DType::F32)?;
        match t.dims() {
            &[rows, cols] if bits4 && layer_matrix(name) => {
                if cols % tiny::Q4_GROUP != 0 {
                    bail!("{name} has {cols} columns, not a multiple of {} for 4 bits", tiny::Q4_GROUP);
                }
                let (packed, scales) = quantize4(&t.flatten_all()?.to_vec1::<f32>()?);
                q4.push((name.clone(), [rows, cols], packed, scales));
            }
            &[rows, cols] => {
                let w = t.to_vec2::<f32>()?;
                let scales: Vec<f32> = w.iter().map(|r| r.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0).map(|s| if s > 0.0 { s } else { 1.0 }).collect();
                let q = w.iter().zip(&scales).flat_map(|(r, &s)| r.iter().map(move |x| (x / s).round().clamp(-127.0, 127.0) as i8)).collect();
                matrices.push((name.clone(), [rows, cols], q, scales));
            }
            &[_] => vectors.push((name.clone(), t.to_vec1::<f32>()?)),
            d => bail!("{name} has shape {d:?}: expected a matrix or a vector"),
        }
    }
    Ok(Quantized { matrices, vectors, q4, tables: HashMap::new() })
}

impl Quantized {
    /// The weights the page computes with, back in f32, for checking against.
    pub(crate) fn dequantized(&self, dev: &Device) -> Result<HashMap<String, Tensor>> {
        let mut out = HashMap::new();
        for (name, [rows, cols], q, scales) in &self.matrices {
            let w: Vec<f32> = q.chunks(*cols).zip(scales).flat_map(|(r, &s)| r.iter().map(move |&x| x as f32 * s)).collect();
            out.insert(name.clone(), Tensor::from_vec(w, (*rows, *cols), dev)?);
        }
        for (name, v) in &self.vectors {
            out.insert(name.clone(), Tensor::new(v.as_slice(), dev)?);
        }
        const G: usize = tiny::Q4_GROUP;
        for (name, [rows, cols], packed, scales) in &self.q4 {
            let w: Vec<f32> = packed
                .chunks(G / 2)
                .zip(scales)
                .flat_map(|(g, s)| {
                    let s = s.to_f32();
                    let (lo, hi): (Vec<f32>, Vec<f32>) = g.iter().map(|&b| (((b & 15) as f32 - 8.0) * s, ((b >> 4) as f32 - 8.0) * s)).unzip();
                    lo.into_iter().chain(hi)
                })
                .collect();
            out.insert(name.clone(), Tensor::from_vec(w, (*rows, *cols), dev)?);
        }
        Ok(out)
    }
}

impl Quantized {
    /// Matrix `name` as (int8 values, per-row scales, columns).
    fn matrix(&self, name: &str) -> Result<(&[i8], &[f32], usize)> {
        let (_, [_, cols], q, s) = self.matrices.iter().find(|m| m.0 == name).with_context(|| format!("no {name}"))?;
        Ok((q, s, *cols))
    }
}

/// Rows `[rows, cols]` at int8 with one scale per row, as `quantize` does it.
fn quantize_rows(w: &[f32], cols: usize) -> (Vec<i8>, Vec<f32>) {
    let scales: Vec<f32> = w.chunks(cols).map(|r| r.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0).map(|s| if s > 0.0 { s } else { 1.0 }).collect();
    let q = w.chunks(cols).zip(&scales).flat_map(|(r, &s)| r.iter().map(move |x| (x / s).round().clamp(-127.0, 127.0) as i8)).collect();
    (q, scales)
}

/// The embedding table the page works out for a hashed student, at int8 as it keeps it: per token, its features
/// (`tiny::hash_features` of its spelling) over the int8 `hash.grams` rows, plus its `hash.own` row if it has
/// one, summed in f32 in that order, then quantized per row. `guesser.js` does the same arithmetic in the same
/// order, so both get the same bits.
fn page_table(q: &Quantized, spell: &[Option<String>], spec: HashSpec) -> Result<(Vec<i8>, Vec<f32>)> {
    let (gq, gs, h) = q.matrix("hash.grams")?;
    let (oq, os, _) = q.matrix("hash.own")?;
    let mut table = vec![0f32; spell.len() * h];
    for (i, t) in spell.iter().enumerate() {
        let acc = &mut table[i * h..(i + 1) * h];
        for (b, w) in t.as_deref().map(|t| tiny::hash_features(t, spec.buckets)).unwrap_or_default() {
            let b = b as usize;
            for (j, a) in acc.iter_mut().enumerate() {
                *a += w * (gq[b * h + j] as f32 * gs[b]);
            }
        }
        if i < os.len() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a += oq[i * h + j] as f32 * os[i];
            }
        }
    }
    Ok(quantize_rows(&table, h))
}

/// GPT-2's byte-level alphabet: the character each byte is spelled with in the tokenizer's vocabulary.
pub fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

/// The teacher's byte ids and merges (left, right, merged) in rank order, from its `tokenizer.json`.
pub(crate) fn bpe_tables(tokenizer_json: &Value) -> Result<(Vec<u16>, Vec<[u16; 3]>)> {
    let (bytes, merges) = bpe_tables_wide(tokenizer_json)?;
    if merges.iter().flatten().chain(bytes.iter().filter(|&&b| b != u32::MAX)).any(|&i| i >= u16::MAX as u32) {
        bail!("the teacher's vocabulary has more tokens than fit in 16 bits");
    }
    let narrow = |i: u32| if i == u32::MAX { u16::MAX } else { i as u16 };
    Ok((bytes.into_iter().map(narrow).collect(), merges.into_iter().map(|m| m.map(narrow)).collect()))
}

/// `bpe_tables` with 32-bit ids (`u32::MAX` for a byte the vocabulary leaves out), for vocabularies of more than
/// 65,535 tokens (Qwen's).
pub(crate) fn bpe_tables_wide(tokenizer_json: &Value) -> Result<(Vec<u32>, Vec<[u32; 3]>)> {
    let model = &tokenizer_json["model"];
    if model["type"] != "BPE" {
        bail!("the teacher's tokenizer is {}, not byte-level BPE; only BPE tokenizers run in the browser", model["type"]);
    }
    let pre = tokenizer_json["pre_tokenizer"].to_string();
    if !pre.contains("ByteLevel") {
        bail!("the teacher's tokenizer isn't byte-level ({pre}); only GPT-2-style tokenizers run in the browser");
    }
    let vocab: HashMap<String, u32> = serde_json::from_value(model["vocab"].clone()).context("reading the vocabulary")?;
    let id = |s: &str| vocab.get(s).copied().with_context(|| format!("{s:?} isn't in the vocabulary"));
    // Some tokenizers leave rare control bytes out; they're dropped from the text, as the tokenizer does.
    let bytes = byte_chars().iter().map(|c| vocab.get(&c.to_string()).copied().unwrap_or(u32::MAX)).collect();
    let merges = model["merges"].as_array().context("no merges")?;
    let merges = merges
        .iter()
        .map(|m| {
            let (a, b) = match m {
                Value::String(s) => s.split_once(' ').context("a merge without a space")?,
                Value::Array(p) if p.len() == 2 => (p[0].as_str().context("merge")?, p[1].as_str().context("merge")?),
                _ => bail!("can't read merge {m}"),
            };
            Ok([id(a)?, id(b)?, id(&format!("{a}{b}"))?])
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((bytes, merges))
}

/// Builds `guesser.bin` from its blobs.
pub(crate) struct Packer {
    pub(crate) header: Vec<Value>,
    pub(crate) data: Vec<u8>,
}

impl Packer {
    pub(crate) fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        while self.data.len() % 8 != 0 {
            self.data.push(0);
        }
        self.header.push(json!({ "name": name, "dtype": dtype, "shape": shape, "offset": self.data.len(), "bytes": bytes.len() }));
        self.data.extend_from_slice(bytes);
    }

    pub(crate) fn f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        self.add(name, "f32", shape, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    pub(crate) fn u16(&mut self, name: &str, shape: &[usize], v: &[u16]) {
        self.add(name, "u16", shape, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    pub(crate) fn u32(&mut self, name: &str, shape: &[usize], v: &[u32]) {
        self.add(name, "u32", shape, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    /// The whole file: the header, padded with spaces to a multiple of 8 bytes, then the blobs.
    pub(crate) fn finish(mut self, meta: Value) -> Vec<u8> {
        let header = serde_json::to_vec(&json!({ "meta": meta, "blobs": self.header })).unwrap();
        let mut out = b"TNYG".to_vec();
        out.extend((header.len() as u32).to_le_bytes());
        out.extend(header);
        out.resize(out.len().div_ceil(8) * 8, b' ');
        out.append(&mut self.data);
        out
    }
}

/// The page's words for `text` (typed so far), as `front-end/guesser/guesser.js` finds them: the text before the half-typed
/// last word, as student tokens (the last `keep`), then the word search.
#[allow(clippy::too_many_arguments)]
fn page_words(model: &Model, dev: &Device, tok: &Tokenizer, table: &[u32], wt: &WordTokens, text: &str, keep: usize) -> Result<Vec<String>> {
    let (context, prefix) = tiny::split_typed(text);
    let ids: Vec<u32> = tok.encode(context, false).map_err(anyhow::Error::msg)?.get_ids().iter().map(|&t| table.get(t as usize).copied().unwrap_or(0)).collect();
    let ids = if ids.is_empty() { vec![0] } else { ids };
    let none = Masks::none(model.cfg.num_hidden_layers);
    let fwd = |x: &Tensor| model.forward(x, &none, None);
    tiny::predict_words(&fwd, dev, &ids[ids.len().saturating_sub(keep)..], wt, prefix, 3, 8, 4)
}

/// Exports the student in `dir` to `out` (`guesser.bin`, `selftest.json`), and a word trigram of the same size
/// built from `trigram_text` (`trigram.bin`) for comparison. With `eval`, compares next-word accuracy at f32 and
/// int8 and the trigram's on `words` places in its second half, as `tiny` reports it, and writes `results.json`.
pub fn export(dir: &Path, out: &Path, eval: Option<&Path>, words: usize, trigram_text: &[std::path::PathBuf]) -> Result<()> {
    let cfg: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json")).with_context(|| format!("{} isn't a tiny student", dir.display()))?)?;
    if cfg.slots() > 1 {
        bail!("the page can't run a student with an addressable stream (stream_slots) yet");
    }
    if cfg.attn_gate || cfg.ngram_buckets.is_some() || cfg.qk_norm {
        bail!("the page can't run a model with gated attention, n-gram input embeddings or query/key norms (Qwen3) yet");
    }
    let vocab: tiny::Vocab = serde_json::from_slice(&std::fs::read(dir.join("vocab.json"))?)?;
    let (teacher, tok) = crate::student_teacher(dir, &vocab)?;
    let tokenizer_json: Value = serde_json::from_slice(&std::fs::read(crate::model_file(&teacher, "tokenizer.json")?)?)?;
    let (byte_ids, merges) = bpe_tables(&tokenizer_json)?;
    let tv = tok.get_vocab_size(true);
    let table = vocab.table(tv);
    let wt = WordTokens::new(&tok, vocab.len(), |i| (i > 0).then(|| vocab.teacher_ids[i]));

    let weights = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)?;
    // A hashed student ships the rows its table is computed from instead of the table.
    let hash: Option<HashSpec> = match std::fs::read(dir.join("hash_embed.json")) {
        Ok(j) => Some(serde_json::from_slice(&j)?),
        Err(_) => None,
    };
    let mut packed = weights.clone();
    let spell = tiny::token_strings(&tok, &vocab);
    if hash.is_some() {
        packed.remove("model.embed_tokens.weight");
        for (k, v) in candle_core::safetensors::load(dir.join("hash_embed.safetensors"), &Device::Cpu)? {
            packed.insert(format!("hash.{k}"), v);
        }
    }
    let q = quantize(&packed, cfg.weight_bits == Some(4))?;
    let embed = hash.map(|spec| page_table(&q, &spell, spec)).transpose()?;
    let mut p = Packer { header: Vec::new(), data: Vec::new() };
    for (name, [rows, cols], w, scales) in &q.matrices {
        p.add(name, "i8", &[*rows, *cols], &w.iter().map(|&x| x as u8).collect::<Vec<_>>());
        p.f32(&format!("{name}.scale"), &[*rows], scales);
    }
    for (name, v) in &q.vectors {
        p.f32(name, &[v.len()], v);
    }
    for (name, [rows, cols], packed, scales) in &q.q4 {
        p.add(name, "q4", &[*rows, *cols], packed);
        p.add(&format!("{name}.scale"), "f16", &[*rows, cols / tiny::Q4_GROUP], &scales.iter().flat_map(|s| s.to_bits().to_le_bytes()).collect::<Vec<_>>());
    }
    p.u16("tok.byte_ids", &[256], &byte_ids);
    p.u16("tok.merges", &[merges.len(), 3], &merges.concat());
    p.u16("tok.teacher_ids", &[vocab.len()], &vocab.teacher_ids.iter().map(|&t| t.min(u16::MAX as u32) as u16).collect::<Vec<_>>());
    let mut ends = Vec::new();
    let mut text = Vec::new();
    for s in &wt.text {
        text.extend_from_slice(s.as_bytes());
        ends.push(text.len() as u32);
    }
    p.add("tok.text", "u8", &[text.len()], &text);
    p.u32("tok.text_ends", &[ends.len()], &ends);
    p.add("tok.word", "u8", &[vocab.len()], &wt.start.iter().zip(&wt.cont).map(|(&s, &c)| s as u8 | (c as u8) << 1).collect::<Vec<_>>());
    if hash.is_some() {
        let (mut spelled, mut ends) = (Vec::new(), Vec::new());
        for s in &spell {
            spelled.extend_from_slice(s.as_deref().unwrap_or("").as_bytes());
            ends.push(spelled.len() as u32);
        }
        p.add("tok.spell", "u8", &[spelled.len()], &spelled);
        p.u32("tok.spell_ends", &[ends.len()], &ends);
    }
    let (_, model_bytes) = tiny::student_size(&cfg, hash);
    let meta = json!({
        "hash": hash,
        "config": cfg,
        "teacher": teacher,
        "teacher_vocab": tv,
        "context": page_context(&cfg),
        "search": { "words": 3, "beam": 8, "max_tokens": 4 },
    });
    let bytes = p.finish(meta);
    std::fs::create_dir_all(out)?;
    let bin = out.join("guesser.bin");
    std::fs::write(&bin, &bytes)?;
    let kind = if hash.is_some() { ", hashed embeddings" } else { "" };
    let stored = if cfg.weight_bits == Some(4) { "with 4-bit layers" } else { "at int8" };
    println!("Wrote {} ({:.2} MB: the student {:.2} MB {stored}{kind}, the tokenizer {:.2} MB)", bin.display(), bytes.len() as f64 / 1e6, model_bytes as f64 / 1e6, (bytes.len() - model_bytes) as f64 / 1e6);

    let texts = trigram_text.iter().map(|p| std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))).collect::<Result<Vec<_>>>()?;
    let tri = Trigram::build(&texts.iter().map(String::as_str).collect::<Vec<_>>(), model_bytes);
    let tri_bytes = tri.to_bytes();
    std::fs::write(out.join("trigram.bin"), &tri_bytes)?;
    let (nb, nt) = tri.contexts();
    println!("Wrote {} ({:.2} MB: {} words, {nb} + {nt} contexts, from {})", out.join("trigram.bin").display(), tri_bytes.len() as f64 / 1e6, tri.vocab(), trigram_text.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));

    // The GPU if there is one, else the CPU (also when CUDA is built in but no GPU can be used).
    let dev = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    let mut deq = q.dequantized(&dev)?;
    if let Some((eq, es)) = &embed {
        let h = cfg.hidden_size;
        let w: Vec<f32> = eq.chunks(h).zip(es).flat_map(|(r, &s)| r.iter().map(move |&x| x as f32 * s)).collect();
        deq.insert("model.embed_tokens.weight".into(), Tensor::from_vec(w, (vocab.len(), h), &dev)?);
    }
    let int8 = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(deq, DType::F32, &dev))?;
    let f32 = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(weights.into_iter().map(|(k, v)| Ok((k, v.to_device(&dev)?))).collect::<Result<_>>()?, DType::F32, &dev))?;

    // Cases for the JavaScript: the tokenizer on assorted text, the int8 model's logits, and whole suggestions.
    let sample = match eval {
        Some(e) => std::fs::read_to_string(e).with_context(|| format!("reading {}", e.display()))?,
        None => crate::SAMPLE_TEXT.repeat(4),
    };
    let mut rng = crate::Lcg(5);
    let mut pieces: Vec<String> = [
        "", " ", "Hello, world!", "I'm   here\n\nok", "It's 2024: costs $1,234.56 (approx.)", "naïve café — “quotes” …", "tabs\tand\r\nlines",
        "emoji 🙂 ok", "don't won't they'll we've I'd", "x  ", "日本語のテキスト", "a1b2c3 007",
    ]
    .map(String::from)
    .to_vec();
    let chars: Vec<(usize, char)> = sample.char_indices().collect();
    for _ in 0..400 {
        let a = (rng.next() * chars.len() as f32) as usize % chars.len();
        let len = 1 + (rng.next() * 300.0) as usize;
        let b = (a + len).min(chars.len());
        let end = chars.get(b).map_or(sample.len(), |c| c.0);
        pieces.push(sample[chars[a].0..end].to_string());
    }
    let tokenizer_cases: Vec<Value> = pieces
        .iter()
        .map(|s| Ok(json!({ "text": s, "ids": tok.encode(s.as_str(), false).map_err(anyhow::Error::msg)?.get_ids() })))
        .collect::<Result<_>>()?;

    let mut mid = sample.len() / 2;
    while !sample.is_char_boundary(mid) {
        mid += 1;
    }
    let cases = tiny::word_cases(&sample[mid..], words);
    let none = Masks::none(cfg.num_hidden_layers);
    let mut logit_cases = Vec::new();
    let mut typed_cases = Vec::new();
    let mut greedy_cases = Vec::new();
    // The page's "continue" never writes UNK.
    let mut forbid = vec![0f32; vocab.len()];
    forbid[0] = f32::NEG_INFINITY;
    let forbid = Tensor::new(forbid, &dev)?;
    for (i, c) in cases.iter().enumerate().step_by((cases.len() / 40).max(1)) {
        // The last few hundred bytes are plenty for 250 tokens of context, and keep the file small.
        let mut from = c.context.len().saturating_sub(1200);
        while !c.context.is_char_boundary(from) {
            from += 1;
        }
        let context = &c.context[from..];
        let ids: Vec<u32> = tok.encode(context, false).map_err(anyhow::Error::msg)?.get_ids().iter().map(|&t| table[t as usize]).collect();
        let ids = &ids[ids.len().saturating_sub(page_context(&cfg))..];
        if greedy_cases.len() < 8 {
            // Writing at (nearly) zero temperature: always the likeliest token.
            let ids = &ids[ids.len().saturating_sub(page_context(&cfg) - 16)..];
            let cold = Tensor::full(1e-4f32, (1, 1), &dev)?;
            let out = tiny::continue_batch(&int8, &Tensor::new(ids, &dev)?.unsqueeze(0)?, 16, &cold, 0.05, Some(&forbid), &mut |_| Ok(()))?;
            greedy_cases.push(json!({ "ids": ids, "out": &out.squeeze(0)?.to_vec1::<u32>()?[ids.len()..] }));
        }
        if logit_cases.len() < 12 {
            let logits = int8.forward(&Tensor::new(ids, &dev)?.unsqueeze(0)?, &none, None)?.squeeze(0)?;
            let last = logits.get(ids.len() - 1)?.to_vec1::<f32>()?;
            logit_cases.push(json!({ "ids": ids, "logits": last }));
        }
        // Next word, and completing it from its first letter or two.
        let mut texts = vec![format!("{context} ")];
        let first: String = c.word.chars().take(1 + i % 2).collect();
        texts.push(format!("{context} {first}"));
        for text in texts {
            let w = page_words(&int8, &dev, &tok, &table, &wt, &text, page_context(&cfg))?;
            typed_cases.push(json!({ "text": text, "words": w }));
        }
    }
    for text in ["", "I", "I'll see you at the ", "Thank you for your h", "The"] {
        typed_cases.push(json!({ "text": text, "words": page_words(&int8, &dev, &tok, &table, &wt, text, page_context(&cfg))? }));
    }
    // The trigram's next words for the same texts, ending in a space (it doesn't complete half-typed words).
    let trigram_cases: Vec<Value> = typed_cases
        .iter()
        .filter_map(|c| c["text"].as_str())
        .filter(|t| t.ends_with(' ') || t.is_empty())
        .map(|t| json!({ "text": t, "words": tri.predict(t, 3) }))
        .collect();
    let test = json!({ "tokenizer": tokenizer_cases, "logits": logit_cases, "typed": typed_cases, "greedy": greedy_cases, "trigram": trigram_cases });
    std::fs::write(out.join("selftest.json"), serde_json::to_string(&test)?)?;
    println!("Wrote {} ({} tokenizer, {} logit and {} suggestion cases)", out.join("selftest.json").display(), pieces.len(), logit_cases.len(), typed_cases.len());

    if eval.is_some() {
        println!("Next-word accuracy on {} places in the second half of the held-out text:", cases.len());
        let wt_ref = &wt;
        let enc = |t: &str| Ok(tok.encode(t, false).map_err(anyhow::Error::msg)?.get_ids().iter().map(|&t| table[t as usize]).collect());
        let mut results = serde_json::Map::new();
        for (key, name, m) in [("f32", "f32 (as trained)", &f32), ("model", if cfg.weight_bits == Some(4) { "4-bit (the page)" } else { "int8 (the page)" }, &int8)] {
            let fwd = |x: &Tensor| m.forward(x, &none, None);
            let (t1, t3) = tiny::word_accuracy(&fwd, &dev, &enc, wt_ref, &cases, page_context(&cfg) + 1)?;
            println!("  {name:17} top-1 {:.1}%  top-3 {:.1}%", 100.0 * t1, 100.0 * t3);
            results.insert(key.into(), json!({ "top1": t1, "top3": t3 }));
        }
        let (t1, t3) = tiny::trigram_accuracy(&tri, &cases);
        println!("  {:17} top-1 {:.1}%  top-3 {:.1}%", "trigram (page)", 100.0 * t1, 100.0 * t3);
        results.insert("trigram".into(), json!({ "top1": t1, "top3": t3 }));
        results.insert("cases".into(), json!(cases.len()));
        std::fs::write(out.join("results.json"), serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_matches_gpt2() {
        let c = byte_chars();
        assert_eq!((c[b' ' as usize], c[b'\n' as usize], c[b'a' as usize], c[0xAD]), ('Ġ', 'Ċ', 'a', 'Ń'));
        assert_eq!(c.iter().collect::<std::collections::HashSet<_>>().len(), 256);
    }

    #[test]
    fn packs_4_bit_layers_as_training_rounds_them() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 0.1, (4, 64), &dev).unwrap();
        let name = "model.layers.0.mlp.up_proj.weight".to_string();
        let q = quantize(&HashMap::from([(name.clone(), w.clone()), ("model.embed_tokens.weight".to_string(), w.clone())]), true).unwrap();
        // Only the layer's matrix is at 4 bits: 64 weights a row in 32 bytes, with 2 scales.
        assert_eq!((q.q4.len(), q.matrices.len()), (1, 1));
        assert_eq!((q.q4[0].2.len(), q.q4[0].3.len()), (4 * 32, 4 * 2));
        let back = q.dequantized(&dev).unwrap()[&name].to_vec2::<f32>().unwrap();
        assert_eq!(back, tiny::round4(&w).unwrap().to_vec2::<f32>().unwrap());
    }

    #[test]
    fn int8_rows_round_trip_within_half_a_step() {
        let w = Tensor::new(&[[0.5f32, -1.0, 0.25], [0.0, 0.0, 0.0]], &Device::Cpu).unwrap();
        let q = quantize(&HashMap::from([("m".to_string(), w.clone()), ("v".to_string(), Tensor::new(&[1f32, 2.0], &Device::Cpu).unwrap())]), false).unwrap();
        let (_, _, ints, scales) = &q.matrices[0];
        assert_eq!(ints, &[64, -127, 32, 0, 0, 0]);
        assert_eq!(scales[1], 1.0);
        let back = q.dequantized(&Device::Cpu).unwrap()["m"].to_vec2::<f32>().unwrap();
        let w = w.to_vec2::<f32>().unwrap();
        assert!(back.iter().flatten().zip(w.iter().flatten()).all(|(a, b)| (a - b).abs() <= 0.5 / 127.0));
        assert_eq!(q.vectors[0].1, [1.0, 2.0]);
    }

    #[test]
    fn reads_merges_in_both_formats() {
        let mut vocab: serde_json::Map<String, Value> = byte_chars().iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
        vocab.insert("Ġt".into(), json!(256));
        vocab.insert("Ġth".into(), json!(257));
        for merges in [json!(["Ġ t", "Ġt h"]), json!([["Ġ", "t"], ["Ġt", "h"]])] {
            let t = json!({ "model": { "type": "BPE", "vocab": vocab, "merges": merges }, "pre_tokenizer": { "type": "ByteLevel" } });
            let (bytes, merges) = bpe_tables(&t).unwrap();
            let id = |c: char| byte_chars().iter().position(|&x| x == c).unwrap() as u16;
            assert_eq!(bytes[b' ' as usize], id('Ġ'));
            assert_eq!(merges, [[id('Ġ'), id('t'), 256], [256, id('h'), 257]]);
        }
    }
}
