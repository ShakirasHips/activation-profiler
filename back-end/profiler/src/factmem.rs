//! One-shot fact memory: a fact is written into a product-key memory (`crate::memory`) in one step, with no
//! training. The memory's query and sub-keys can stay random: they hash a layer's hidden state into slots, and the
//! same subject read in other words lands on about the same slots.
//!
//! Writing "{subject} ... {target}" (a prompt with `{}` for the subject):
//! 1. The edit: one vector δ, added to the FFN's output at layer `layer` at the subject's last token, is optimized
//!    so the model continues the prompt with the target (as ROME's v* step, Meng et al., 2022), over the prompt
//!    and a few prefixed versions of it so it doesn't depend on the exact wording. The model stays frozen; only δ
//!    (hidden numbers) moves, and its norm is capped at `clamp` times the FFN output's usual norm.
//! 2. The write: the memory at that layer reads, at the subject's last token of each version, a weighted set of
//!    slots (`W[version, slot]`, summed over heads). The smallest change to those value rows that adds δ there in
//!    every version is `ΔV_s = c_s δ` with `c = Wᵀ (W Wᵀ)⁻¹ 1`, added in one go. The lookup reads the FFN's input,
//!    which the write doesn't change, so later writes don't move earlier facts' slots.
//!
//! `eval` measures it on CounterFact (Meng et al., 2022): rewrites written one after another into one memory,
//! scored as ROME scores them: efficacy (the rewrite prompt now prefers the new target to the true one),
//! paraphrase (the same in other words) and neighborhood (prompts about other subjects still prefer the true
//! one), plus perplexity on ordinary conversations.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use serde::Deserialize;
use serde_json::json;
use tokenizers::Tokenizer;

use crate::memory::{FactBookVars, MemoryInfo, MemoryVars};
use crate::model::{Masks, Model};
use crate::pack::{self, PackInfo, Package};
use crate::{Common, load_as};

/// A fact to write: `prompt` with `{}` where the subject goes, continued by `target`. One edit serves every
/// wording given: `also`, other prompts continued by `target` (e.g. "Question: Where was {} born?\nAnswer:"),
/// and `questions`, asked in a chat (`pack::chat_prompt`) and answered by the whole statement, `prompt` with the
/// subject then `target`.
#[derive(Deserialize, Clone)]
pub struct Fact {
    pub prompt: String,
    pub subject: String,
    pub target: String,
    #[serde(default)]
    pub also: Vec<String>,
    #[serde(default)]
    pub questions: Vec<String>,
}

pub struct WriteSettings {
    pub layer: usize,
    /// Most optimization steps for δ (it stops early once the target's mean NLL is under 0.05).
    pub steps: usize,
    pub lr: f64,
    /// Cap on |δ|, as a multiple of the FFN output's mean norm at `layer`.
    pub clamp: f64,
    /// Weight of keeping the predictions between the subject and the target as they were (KL to the model without
    /// the edit), next to the target's NLL.
    pub kl: f64,
    /// Also keep the model's continuations of `ESSENCE` prompts about the subject (at the same weight).
    pub essence: bool,
    /// Write with this learned writer (`crate::writer`) instead of optimizing each edit; fact books only.
    pub writer: Option<PathBuf>,
}

/// Texts put before the prompt while working out δ, so it serves the fact in other contexts too; the last two are
/// unrelated sentences, as a fact is often asked after other text.
pub(crate) const PREFIXES: [&str; 7] = [
    "",
    "Here is a fact. ",
    "I learned something today. ",
    "According to the article, ",
    "Note that ",
    "The weather had been mild all week, and the market was busy. ",
    "She put the kettle on and sat down to read the letter. ",
];

/// Prompts about the subject in general (true: asked in a chat), whose continuation by the model without the edit
/// an edit must leave alone: a key at the subject's last token fires at every mention of it, so the edit has to be
/// harmless where the fact isn't asked ("essence" prompts, as ROME's).
pub(crate) const ESSENCE: [(&str, bool); 3] = [("{} is", false), ("Tell me about {}.", true), ("What do you know about {}?", true)];

/// Tokens of each essence prompt's continuation kept.
pub(crate) const ESSENCE_TOKENS: usize = 12;

/// Chat questions about a fact's subject that no write sees, for measuring how far edits move ordinary answers.
const DRIFT: [&str; 3] = ["Where is {} located?", "Write one sentence about {}.", "Why is {} important?"];

/// A tokenized prompt with its target: the subject's last token (if the prompt has a subject) and where the target
/// starts.
#[derive(Clone)]
pub(crate) struct Case {
    pub ids: Vec<u32>,
    pub subject: usize,
    pub target_from: usize,
}

pub(crate) fn encode(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    Ok(tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec())
}

/// `prefix` + `prompt` with `subject` in it, then " " + `target`, tokenized in pieces so the subject's last token
/// is exactly known.
pub(crate) fn case(tok: &Tokenizer, prefix: &str, prompt: &str, subject: &str, target: &str) -> Result<Case> {
    split_case(tok, &format!("{prefix}{prompt}"), subject, &format!(" {}", target.trim()))
}

/// `prompt` with `subject` in place of its `{}`, then `target` as it is.
pub(crate) fn split_case(tok: &Tokenizer, prompt: &str, subject: &str, target: &str) -> Result<Case> {
    let (before, after) = prompt.split_once("{}").with_context(|| format!("{prompt:?} has no {{}} for the subject"))?;
    let mut ids = encode(tok, &format!("{before}{subject}"))?;
    let subject = ids.len() - 1;
    ids.extend(encode(tok, after)?);
    let target_from = ids.len();
    ids.extend(encode(tok, target)?);
    Ok(Case { ids, subject, target_from })
}

/// Every version of `fact` an edit is worked out over: each plain prompt behind each of `PREFIXES`, each question in
/// a chat, answered by the statement, and the subject repeated ("{subject}. Once more: {subject}"). An edit at the
/// subject's last token stays there, so a model reading the subject again copies it from there; the last version
/// keeps that working (without it, "Raphael Lemkin" came back as "Raphael Lem neurotransmitter").
fn versions(tok: &Tokenizer, fact: &Fact) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for prompt in std::iter::once(&fact.prompt).chain(&fact.also) {
        for p in PREFIXES {
            cases.push(case(tok, p, prompt, &fact.subject, &fact.target)?);
        }
    }
    let statement = format!("{} {}", fact.prompt.replace("{}", &fact.subject).trim(), fact.target.trim());
    for q in &fact.questions {
        cases.push(split_case(tok, &pack::chat_prompt(tok, std::slice::from_ref(q)), &fact.subject, &statement)?);
    }
    cases.push(case(tok, "", "{}. Once more:", &fact.subject, &fact.subject)?);
    Ok(cases)
}

/// `ids` continued greedily by `model` under `masks`, at most `n` tokens, stopping at `stop`.
fn greedy(model: &Model, masks: &Masks, ids: &[u32], n: usize, stop: &[Option<u32>]) -> Result<Vec<u32>> {
    let mut out = ids.to_vec();
    for _ in 0..n {
        let logits = model.forward(&Tensor::new(out.as_slice(), &model.device)?.unsqueeze(0)?, masks, None)?;
        let next = logits.get(0)?.get(out.len() - 1)?.argmax(0)?.to_scalar::<u32>()?;
        out.push(next);
        if stop.contains(&Some(next)) {
            break;
        }
    }
    Ok(out)
}

pub(crate) fn stops(tok: &Tokenizer) -> [Option<u32>; 2] {
    [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
}

/// The `ESSENCE` prompts about `subject`, each continued by the model without edits: cases with nothing to score,
/// whose predictions from the subject on are kept.
fn essence(model: &Model, tok: &Tokenizer, subject: &str) -> Result<Vec<Case>> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    ESSENCE
        .iter()
        .map(|&(p, chat)| {
            let prompt = if chat { pack::chat_prompt(tok, &[p.to_string()]) } else { p.to_string() };
            let mut c = split_case(tok, &prompt, subject, "")?;
            c.ids = greedy(model, &none, &c.ids, ESSENCE_TOKENS, &stops(tok))?;
            c.target_from = c.ids.len();
            Ok(c)
        })
        .collect()
}

/// A plain prompt (no subject marked) and its target.
fn plain(tok: &Tokenizer, prompt: &str, target: &str) -> Result<Case> {
    let mut ids = encode(tok, prompt)?;
    let target_from = ids.len();
    ids.extend(encode(tok, &format!(" {}", target.trim()))?);
    Ok(Case { ids, subject: 0, target_from })
}

/// The cases padded into one batch: ids `[n, t]`, which tokens are scored (the targets), and a `[n, t, 1]` selector
/// of each case's subject token and every later token equal to it.
pub(crate) fn batch(cases: &[Case], pad: u32, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
    let t = cases.iter().map(|c| c.ids.len()).max().unwrap_or(1);
    let (mut ids, mut scored, mut sel) = (Vec::new(), Vec::new(), Vec::new());
    for c in cases {
        ids.extend(c.ids.iter().copied().chain(std::iter::repeat(pad)).take(t));
        scored.extend((0..t).map(|i| (i >= c.target_from && i < c.ids.len()) as u8 as f32));
        // The book fires again wherever the subject's last token comes back (a reply repeating the name), so the
        // edit is worked out with δ there too.
        sel.extend((0..t).map(|i| (i == c.subject || (i > c.subject && c.ids.get(i) == Some(&c.ids[c.subject]))) as u8 as f32));
    }
    let n = cases.len();
    Ok((Tensor::from_vec(ids, (n, t), dev)?, Tensor::from_vec(scored, (n, t), dev)?, Tensor::from_vec(sel, (n, t, 1), dev)?))
}

/// `[n, t - 1]`: the positions whose next-token predictions an edit should leave alone, from each case's subject
/// token up to the one before its target (whose prediction is the target's first token).
pub(crate) fn kept(cases: &[Case], t: usize, dev: &Device) -> Result<Tensor> {
    let v: Vec<f32> = cases.iter().flat_map(|c| (0..t - 1).map(move |p| (p >= c.subject && p + 1 < c.target_from) as u8 as f32)).collect();
    Ok(Tensor::from_vec(v, (cases.len(), t - 1), dev)?)
}

/// The mean negative log-likelihood of the target tokens over a batch.
pub(crate) fn target_nll(model: &Model, masks: &Masks, ids: &Tensor, scored: &Tensor) -> Result<Tensor> {
    let logits = model.forward(ids, masks, None)?;
    let (sum, n) = pack::masked_nll(&logits, ids, scored)?;
    Ok((sum / n)?)
}

/// Each case's mean target NLL, one at a time.
fn nlls(model: &Model, masks: &Masks, cases: &[Case], pad: u32) -> Result<Vec<f64>> {
    cases
        .iter()
        .map(|c| {
            let (ids, scored, _) = batch(std::slice::from_ref(c), pad, &model.device)?;
            Ok(target_nll(model, masks, &ids, &scored)?.to_scalar::<f32>()? as f64)
        })
        .collect()
}

/// What one write did: the target's mean NLL over the versions before, with δ, and with the memory written.
pub struct Written {
    pub before: f64,
    pub with_delta: f64,
    pub after: f64,
    pub steps: usize,
    pub delta_norm: f64,
    /// Memory rows changed, or for a fact book, the versions its key fires at.
    pub slots: usize,
}

/// The edit for a fact (step 1 of a write): δ, added to the FFN output at `s.layer` at each version's subject
/// token, that makes the versions give their target, with the model frozen and `masks` (what is written so far)
/// applied.
struct Edit {
    ids: Tensor,
    scored: Tensor,
    before: f64,
    delta: Tensor,
    with_delta: f64,
    steps: usize,
}

fn find_edit(model: &mut Model, masks: &mut Masks, cases: &[Case], s: &WriteSettings, ffn_norm: f64, pad: u32) -> Result<Edit> {
    // Frozen weights get no gradients while an edit is worked out (the patched candle-core): an edit's peak fell
    // from 14.5 to 9.7 GB. Off again when this returns, since package training fragments the pool with it.
    struct SkipFrozen;
    impl Drop for SkipFrozen {
        fn drop(&mut self) {
            candle_core::backprop::SKIP_FROZEN_GRADS.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    candle_core::backprop::SKIP_FROZEN_GRADS.store(true, std::sync::atomic::Ordering::Relaxed);
    let _skip = SkipFrozen;
    let hid = model.cfg.hidden_size;
    let dev = model.device.clone();
    let (ids, scored, sel) = batch(cases, pad, &dev)?;
    let t = ids.dim(1)?;
    let before = target_nll(model, masks, &ids, &scored)?.to_scalar::<f32>()? as f64;
    let keep = kept(cases, t, &dev)?;
    let n_keep = keep.sum_all()?.to_scalar::<f32>()?.max(1.0) as f64;
    let base = candle_nn::ops::log_softmax(&model.forward(&ids, masks, None)?.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?.detach();
    // The target's mean NLL, and that plus the KL from the predictions without the edit where they are kept.
    let losses = |model: &Model, masks: &Masks| -> Result<(Tensor, Tensor)> {
        let logits = model.forward(&ids, masks, None)?;
        let (sum, n) = pack::masked_nll(&logits, &ids, &scored)?;
        let nll = (sum / n)?;
        if s.kl == 0.0 {
            return Ok((nll.clone(), nll));
        }
        let logp = candle_nn::ops::log_softmax(&logits.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
        let kl = (base.exp()? * (&base - logp)?)?.sum(D::Minus1)?;
        let kl = ((kl * &keep)?.sum_all()? / n_keep)?;
        let total = (&nll + (kl * s.kl)?)?;
        Ok((nll, total))
    };
    let delta = Var::from_tensor(&Tensor::zeros(hid, DType::F32, &dev)?)?;
    let mut opt = AdamW::new(vec![delta.clone()], ParamsAdamW { lr: s.lr, weight_decay: 0.0, ..Default::default() })?;
    let cap = s.clamp * ffn_norm;
    let mut steps = 0;
    model.grad = true;
    for _ in 0..s.steps {
        masks.ffn_add[s.layer] = Some(sel.broadcast_mul(&delta.as_tensor().reshape((1, 1, hid))?)?);
        let (nll, loss) = losses(model, masks)?;
        if nll.to_scalar::<f32>()? < 0.05 {
            break;
        }
        opt.backward_step(&loss)?;
        steps += 1;
        let norm = delta.as_tensor().sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? as f64;
        if norm > cap {
            delta.set(&(delta.as_tensor() * (cap / norm))?)?;
        }
    }
    model.grad = false;
    // Detached, so measuring it builds no graph.
    let delta = delta.as_tensor().detach();
    masks.ffn_add[s.layer] = Some(sel.broadcast_mul(&delta.reshape((1, 1, hid))?)?);
    let with_delta = target_nll(model, masks, &ids, &scored)?.to_scalar::<f32>()? as f64;
    masks.ffn_add[s.layer] = None;
    Ok(Edit { ids, scored, before, delta, with_delta, steps })
}

/// Writes `fact` into `pack`: its fact book if it has one, else its memory at `s.layer`.
pub fn write_fact(model: &mut Model, pack: &mut Package, fact: &Fact, s: &WriteSettings, ffn_norm: f64, tok: &Tokenizer) -> Result<Written> {
    if pack.facts.is_some() {
        write_book(model, pack, fact, s, ffn_norm, tok)
    } else {
        let mem = memory_at(model, pack, s.layer)?;
        write(model, pack, mem, fact, s, ffn_norm, tok)
    }
}

/// Writes `fact` into `mem` (a memory of `pack` at `s.layer`, with values as wide as the model). `ffn_norm` is the
/// FFN output's mean norm there.
pub fn write(model: &mut Model, pack: &Package, mem: &MemoryVars, fact: &Fact, s: &WriteSettings, ffn_norm: f64, tok: &Tokenizer) -> Result<Written> {
    let nl = model.cfg.num_hidden_layers;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let mut cases = versions(tok, fact)?;
    if s.essence {
        cases.extend(essence(model, tok, &fact.subject)?);
    }
    let e = find_edit(model, &mut pack.masks(nl, DType::F32)?, &cases, s, ffn_norm, pad)?;

    // 2. The slots each version's subject token reads, and the smallest change to their rows that adds δ there.
    model.forward(&e.ids, &pack.masks_traced(nl, DType::F32, true, false)?, None)?;
    let (slots, weights) = mem.take_lookups().pop().context("the memory recorded no lookup")?;
    let t = e.ids.dim(1)?;
    let positions: Vec<usize> = cases.iter().enumerate().map(|(v, c)| v * t + c.subject).collect();
    let used = store(mem, &slots, &weights, &positions, &e.delta)?;
    let after = target_nll(model, &pack.masks(nl, DType::F32)?, &e.ids, &e.scored)?.to_scalar::<f32>()? as f64;
    let delta_norm = e.delta.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? as f64;
    Ok(Written { before: e.before, with_delta: e.with_delta, after, steps: e.steps, delta_norm, slots: used })
}

/// A package's LoRA factors as constants: loaded as variables, they would make every edit's backward pass reach
/// back through all the layers for gradients nothing uses.
fn freeze_lora(masks: &mut Masks) {
    for l in masks.lora.iter_mut().flatten() {
        for x in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down].into_iter().flatten() {
            x.a = x.a.detach();
            x.b = x.b.detach();
        }
    }
}

/// How far above the closest token it mustn't fire at a fact's own limit is set.
pub(crate) const LIMIT_MARGIN: f64 = 0.02;

/// Writes `fact` into `pack`'s fact book: its key is the mean direction of the versions' FFN inputs at their
/// subject tokens, its value δ. Its limit is just above the closest the key comes to any other token of the
/// versions (the rest of the subject, the prompt, the target) and to the book's background of ordinary text, so it
/// fires at the subject in this kind of sentence and as little as it can elsewhere. `Written::slots` is how many
/// versions the key then fires at.
fn write_book(model: &mut Model, pack: &mut Package, fact: &Fact, s: &WriteSettings, ffn_norm: f64, tok: &Tokenizer) -> Result<Written> {
    let nl = model.cfg.num_hidden_layers;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let mut cases = versions(tok, fact)?;
    // The key and the limit come from the fact's own versions; the essence prompts only keep the edit harmless.
    let own_versions = cases.len();
    if s.essence {
        cases.extend(essence(model, tok, &fact.subject)?);
    }
    // Worked out without the book: only the nearest key fires, and at this fact's subject that is its own.
    let mut masks = pack.masks(nl, DType::F32)?;
    masks.facts[s.layer] = None;
    freeze_lora(&mut masks);
    let e = find_edit(model, &mut masks, &cases, s, ffn_norm, pad)?;
    let cases = &cases[..own_versions];
    let book = pack.facts.as_mut().context("the package has no fact book")?;
    if book.layer != s.layer {
        bail!("the package's fact book is at layer {}, not {}", book.layer, s.layer);
    }
    masks.facts[s.layer] = Some(book.book(true)?);
    model.forward(&e.ids, &masks, None)?;
    let (x, _) = book.take_trace().pop().context("the fact book recorded no input")?;
    let subjects = cases.iter().enumerate().map(|(v, c)| x.get(v)?.get(c.subject)).collect::<candle_core::Result<Vec<_>>>()?;
    let key = crate::memory::unit(&crate::memory::unit(&Tensor::stack(&subjects, 0)?)?.mean(0)?)?.unsqueeze(1)?;
    let cos = crate::memory::unit(&x.narrow(0, 0, own_versions)?)?.broadcast_matmul(&key)?.squeeze(2)?.to_vec2::<f32>()?;
    let (mut own, mut other) = (Vec::new(), f32::NEG_INFINITY);
    for (v, c) in cases.iter().enumerate() {
        for (p, &cv) in cos[v].iter().enumerate().take(c.ids.len()) {
            if p == c.subject {
                own.push(cv);
            } else if c.ids[p] != c.ids[c.subject] {
                // Another place the subject ends (the repeat) may fire too.
                other = other.max(cv);
            }
        }
    }
    if let Some(bg) = &book.background {
        other = other.max(bg.matmul(&key)?.max_all()?.to_scalar::<f32>()?);
    }
    let limit = other as f64 + LIMIT_MARGIN;
    if std::env::var_os("FACT_DEBUG").is_some() {
        let mut worst = (f32::NEG_INFINITY, 0, 0);
        for (v, c) in cases.iter().enumerate() {
            for (p, &cv) in cos[v].iter().enumerate().take(c.ids.len()) {
                if p != c.subject && c.ids[p] != c.ids[c.subject] && cv > worst.0 {
                    worst = (cv, v, p);
                }
            }
        }
        let (cv, v, p) = worst;
        let toks = |ids: &[u32]| tok.decode(ids, false).unwrap_or_default();
        eprintln!("  own {own:.3?}; in the versions {cv:.3} at {:?} in {:?}; limit {limit:.3}", toks(&cases[v].ids[p..=p]), toks(&cases[v].ids));
    }
    let fired = own.iter().filter(|&&c| c as f64 >= limit.max(book.threshold)).count();
    book.push(&key.squeeze(1)?, &e.delta, limit)?;
    let after = target_nll(model, &pack.masks(nl, DType::F32)?, &e.ids, &e.scored)?.to_scalar::<f32>()? as f64;
    let delta_norm = e.delta.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? as f64;
    Ok(Written { before: e.before, with_delta: e.with_delta, after, steps: e.steps, delta_norm, slots: fired })
}

/// Adds `delta` `[hidden]` to `mem`'s output at each of `positions` (of the lookup `slots`/`weights`, each
/// `[heads, b·t, topk]`) with the smallest change to the rows they read. Returns how many rows changed.
fn store(mem: &MemoryVars, slots: &Tensor, weights: &Tensor, positions: &[usize], delta: &Tensor) -> Result<usize> {
    let (h, _, k) = slots.dims3()?;
    let (slots, weights) = (slots.to_vec3::<u32>()?, weights.to_vec3::<f32>()?);
    let mut used: Vec<u32> = Vec::new();
    let mut w = vec![Vec::<f64>::new(); positions.len()];
    for (v, &p) in positions.iter().enumerate() {
        for hh in 0..h {
            for j in 0..k {
                let slot = slots[hh][p][j];
                let col = used.iter().position(|&u| u == slot).unwrap_or_else(|| {
                    used.push(slot);
                    used.len() - 1
                });
                w[v].resize(used.len(), 0.0);
                w[v][col] += weights[hh][p][j] as f64;
            }
        }
    }
    for r in &mut w {
        r.resize(used.len(), 0.0);
    }
    let c = min_norm_coefficients(&w)?;
    let dev = mem.values.device();
    let hid = delta.dim(0)?;
    let update = Tensor::from_vec(c.iter().map(|&x| x as f32).collect::<Vec<_>>(), (used.len(), 1), dev)?.broadcast_mul(&delta.reshape((1, hid))?)?;
    mem.values.set(&mem.values.as_tensor().index_add(&Tensor::new(used.as_slice(), dev)?, &update, 0)?)?;
    Ok(used.len())
}

/// `c = Wᵀ (W Wᵀ)⁻¹ 1` for `w` `[rows][cols]` (rows ≪ cols): the smallest `c` with `W c = 1`.
fn min_norm_coefficients(w: &[Vec<f64>]) -> Result<Vec<f64>> {
    let n = w.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut g: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| dot(&w[i], &w[j])).collect()).collect();
    let ridge = 1e-9 * (0..n).map(|i| g[i][i]).sum::<f64>() / n as f64;
    let mut b = vec![1f64; n];
    for i in 0..n {
        g[i][i] += ridge;
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..n {
        let piv = (col..n).max_by(|&a, &b| g[a][col].abs().total_cmp(&g[b][col].abs())).unwrap();
        if g[piv][col].abs() < 1e-30 {
            bail!("the versions' slot weights are degenerate");
        }
        g.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..n {
            let f = g[r][col] / g[col][col];
            for cc in col..n {
                g[r][cc] -= f * g[col][cc];
            }
            b[r] -= f * b[col];
        }
    }
    let mut a = vec![0f64; n];
    for i in (0..n).rev() {
        a[i] = (b[i] - (i + 1..n).map(|j| g[i][j] * a[j]).sum::<f64>()) / g[i][i];
    }
    Ok((0..w[0].len()).map(|s| (0..n).map(|v| w[v][s] * a[v]).sum()).collect())
}

/// The FFN output's mean norm at `layer` over `texts` (position 0 left out), measured through `pack`'s fact book
/// or its memory there.
fn ffn_norm(model: &Model, pack: &Package, layer: usize, texts: &[Vec<u32>]) -> Result<f64> {
    let nl = model.cfg.num_hidden_layers;
    let run = |masks: &Masks| -> Result<()> {
        for ids in texts {
            model.forward(&Tensor::new(ids.as_slice(), &model.device)?.unsqueeze(0)?, masks, None)?;
        }
        Ok(())
    };
    if let Some(book) = &pack.facts {
        let mut masks = pack.masks(nl, DType::F32)?;
        masks.facts[layer] = Some(book.book(true)?);
        run(&masks)?;
        let (mut sum, mut n) = (0f64, 0usize);
        for (_, ffn) in book.take_trace() {
            let t = ffn.dim(1)?;
            let skip = (t > 1) as usize;
            sum += ffn.narrow(1, skip, t - skip)?.sqr()?.sum(D::Minus1)?.sqrt()?.sum_all()?.to_scalar::<f32>()? as f64;
            n += ffn.dim(0)? * (t - skip);
        }
        return Ok(sum / n.max(1) as f64);
    }
    let mem = memory_at(model, pack, layer)?;
    run(&pack.masks_traced(nl, DType::F32, false, true)?)?;
    Ok(mem.take_norms()[1])
}

/// The share of ordinary tokens (position 0 left out) that would get some fact's edit at each threshold: a token
/// fires where its cosine to some key is at least the threshold.
fn fire_rates(model: &Model, pack: &Package, texts: &[Vec<u32>], thresholds: &[f64]) -> Result<Vec<f64>> {
    let Some(book) = &pack.facts else { return Ok(Vec::new()) };
    let mut masks = Masks::none(model.cfg.num_hidden_layers);
    masks.facts[book.layer] = Some(book.book(true)?);
    let mut best = Vec::new();
    for ids in texts {
        model.forward(&Tensor::new(ids.as_slice(), &model.device)?.unsqueeze(0)?, &masks, None)?;
        let (x, _) = book.take_trace().pop().context("the fact book recorded no input")?;
        if let Some(cos) = masks.facts[book.layer].as_ref().unwrap().cosines(&x)? {
            let t = cos.dim(1)?;
            best.extend(cos.narrow(1, 1.min(t - 1), t - 1.min(t - 1))?.max(D::Minus1)?.flatten_all()?.to_vec1::<f32>()?);
        }
    }
    Ok(thresholds.iter().map(|&th| best.iter().filter(|&&c| c as f64 >= th).count() as f64 / best.len().max(1) as f64).collect())
}

/// How far `masks` moves the model's answers to `DRIFT` questions about each of `subjects` (at most `max`): the
/// mean KL from the model without edits, and how often both pick the same top token, over the first 24 tokens of
/// its own greedy answer.
fn subject_drift(model: &Model, masks: &Masks, tok: &Tokenizer, subjects: &[String], max: usize) -> Result<(f64, f64)> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let mut seen = std::collections::HashSet::new();
    let (mut kl, mut agree, mut n) = (0f64, 0f64, 0f64);
    for subject in subjects.iter().filter(|s| seen.insert(s.as_str())).take(max) {
        for q in DRIFT {
            let prompt = encode(tok, &pack::chat_prompt(tok, &[q.replace("{}", subject)]))?;
            let ids = greedy(model, &none, &prompt, 24, &stops(tok))?;
            let x = Tensor::new(ids.as_slice(), &model.device)?.unsqueeze(0)?;
            let (from, len) = (prompt.len() - 1, ids.len() - prompt.len());
            let lp = |m: &Masks| -> Result<Tensor> {
                Ok(candle_nn::ops::log_softmax(&model.forward(&x, m, None)?.get(0)?.narrow(0, from, len)?.to_dtype(DType::F32)?, D::Minus1)?)
            };
            let (b, e) = (lp(&none)?, lp(masks)?);
            kl += (b.exp()? * (&b - &e)?)?.sum_all()?.to_scalar::<f32>()? as f64;
            agree += b.argmax(D::Minus1)?.eq(&e.argmax(D::Minus1)?)?.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()? as f64;
            n += len as f64;
        }
    }
    Ok((kl / n.max(1.0), agree / n.max(1.0)))
}

/// Gives `pack`'s fact book the FFN inputs of `texts` as the background its keys mustn't fire at.
fn set_background(model: &Model, pack: &mut Package, texts: &[Vec<u32>]) -> Result<()> {
    let Some(book) = &pack.facts else { return Ok(()) };
    let mut masks = Masks::none(model.cfg.num_hidden_layers);
    masks.facts[book.layer] = Some(book.book(true)?);
    let mut rows = Vec::new();
    for ids in texts {
        model.forward(&Tensor::new(ids.as_slice(), &model.device)?.unsqueeze(0)?, &masks, None)?;
        let (x, _) = book.take_trace().pop().context("the fact book recorded no input")?;
        // Position 0 left out: the "attention sink".
        let t = x.dim(1)?;
        if t > 1 {
            rows.push(crate::memory::unit(&x.squeeze(0)?.narrow(0, 1, t - 1)?)?);
        }
    }
    let bg = Tensor::cat(&rows, 0)?;
    eprintln!("Background for the fact book's limits: {} tokens", bg.dim(0)?);
    pack.facts.as_mut().unwrap().background = Some(bg);
    Ok(())
}

pub struct MemoryShape {
    /// A fact book with this threshold instead of a product-key memory.
    pub book: Option<f64>,
    pub layer: usize,
    pub keys: usize,
    pub heads: usize,
    pub key_dim: usize,
    pub topk: usize,
}

/// A package with no LoRA factors and one fresh memory at `shape.layer`, with values as wide as `model`, or a
/// fresh fact book there.
fn fresh_package(model: &Model, shape: &MemoryShape) -> Result<Package> {
    let mut pack = Package::new(model, 0, &model.device)?;
    if let Some(threshold) = shape.book {
        pack.facts = Some(FactBookVars::new(shape.layer, threshold));
        return Ok(pack);
    }
    let info = MemoryInfo { layers: vec![shape.layer], keys: shape.keys, heads: shape.heads, key_dim: shape.key_dim, value_dim: model.cfg.hidden_size, topk: shape.topk };
    pack.add_memory(model, &info, &model.device)?;
    Ok(pack)
}

/// `pack`'s memory at `layer`, which must have values as wide as the model.
fn memory_at<'a>(model: &Model, pack: &'a Package, layer: usize) -> Result<&'a MemoryVars> {
    let m = pack.memory.iter().find(|m| m.layer == layer).with_context(|| format!("the package has no memory at layer {layer}"))?;
    if m.out.is_some() {
        bail!("its memory at layer {layer} has values narrower than the model ({}), so a write can't add any vector", model.cfg.hidden_size);
    }
    Ok(m)
}

fn save(pack: &Package, model: &Model, common: &Common, dir: &Path, domain: &str, facts: usize) -> Result<()> {
    let params = pack.params();
    let info = PackInfo {
        domain: domain.into(),
        base: common.model.clone(),
        layers: model.cfg.num_hidden_layers,
        rank: 0,
        scale: pack.scale,
        params,
        bytes_4bit: pack::bytes_4bit(params),
        train_tokens: 0,
        steps: facts,
        base_ppl: 0.0,
        ppl: 0.0,
        base_bits: None,
        teacher: None,
        text: None,
        memory: pack.memory_info.clone(),
        facts: pack.facts.as_ref().map(FactBookVars::info),
    };
    pack.save(dir, &info)?;
    // A package of facts alone is small: also as published (keys and edits at f16), for the browser chat.
    if pack.facts.is_some() && pack.factors.is_empty() {
        pack.save_q4(dir, &info)?;
    }
    Ok(())
}

pub struct WriteFactsSettings {
    pub common: Common,
    /// JSONL of `Fact`s.
    pub facts: PathBuf,
    /// A package to add them to (its memory at `write.layer`), else a new one of `shape`.
    pub pack: Option<PathBuf>,
    pub shape: MemoryShape,
    pub write: WriteSettings,
    pub domain: String,
    pub out: PathBuf,
    /// Ordinary conversations (a folder with eval.jsonl), to report how often a fact book's keys fire on them; its
    /// train.jsonl is the background they mustn't fire at.
    pub held_out: PathBuf,
    /// Leave out facts the model (with the package, and what is written so far) already says: their target's mean
    /// NLL over the fact's versions under this. 0 writes every fact.
    pub skip_known: f64,
}

/// The target's mean NLL over `fact`'s versions with `pack` as it is.
fn known(model: &Model, pack: &Package, fact: &Fact, tok: &Tokenizer) -> Result<f64> {
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (ids, scored, _) = batch(&versions(tok, fact)?, pad, &model.device)?;
    Ok(target_nll(model, &pack.masks(model.cfg.num_hidden_layers, DType::F32)?, &ids, &scored)?.to_scalar::<f32>()? as f64)
}

/// Distinct subjects `subject_drift` asks about.
const DRIFT_SUBJECTS: usize = 100;

/// Conversations of `dir`'s train.jsonl a fact book's limits are set against.
const BACKGROUND_CHATS: usize = 200;

/// Thresholds a fact book's fire rate on ordinary text is reported at.
const THRESHOLDS: [f64; 7] = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9];

/// `fact-write`: writes every fact of a file into a package's memory or fact book, one after another, and saves it.
pub fn write_facts(s: &WriteFactsSettings) -> Result<()> {
    let (mut model, tok) = load_as(&s.common, Some(DType::F32))?;
    let (mut pack, info) = match &s.pack {
        Some(d) => {
            let (mut p, info) = Package::load(d, &model.device)?;
            // A package of LoRA factors gets a fresh fact book beside them.
            if p.facts.is_none() && p.memory.is_empty() {
                if let Some(threshold) = s.shape.book {
                    p.facts = Some(FactBookVars::new(s.shape.layer, threshold));
                }
            }
            (p, Some(info))
        }
        None => (fresh_package(&model, &s.shape)?, None),
    };
    let text = std::fs::read_to_string(&s.facts).with_context(|| format!("reading {}", s.facts.display()))?;
    let facts: Vec<Fact> = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
    let norm_texts = facts.iter().take(32).map(|f| encode(&tok, &f.prompt.replace("{}", &f.subject))).collect::<Result<Vec<_>>>()?;
    let norm = ffn_norm(&model, &pack, s.write.layer, &norm_texts)?;
    let bg = pack::read_chats(&s.held_out.join("train.jsonl"), &tok, s.common.seq_len, Some(BACKGROUND_CHATS))?;
    set_background(&model, &mut pack, &bg.into_iter().map(|c| c.ids).collect::<Vec<_>>())?;
    let (what, into) = if pack.facts.is_some() { ("fact book", "fires at {} versions") } else { ("memory", "written to {} slots") };
    eprintln!("{} facts into layer {}'s {what} (FFN output norm {norm:.1})", facts.len(), s.write.layer);
    let writer = s.write.writer.as_ref().map(|d| crate::writer::Writer::load(d, model.cfg.hidden_size, &model.device)).transpose()?;
    let mut skipped = 0;
    for f in &facts {
        let t = Instant::now();
        if s.skip_known > 0.0 {
            let nll = known(&model, &pack, f, &tok)?;
            if nll < s.skip_known {
                skipped += 1;
                eprintln!("{} -> {}: known (target NLL {nll:.2})", f.prompt.replace("{}", &f.subject), f.target);
                continue;
            }
        }
        let w = match &writer {
            Some(wr) => wr.write(&mut model, &mut pack, f, &tok)?,
            None => write_fact(&mut model, &mut pack, f, &s.write, norm, &tok)?,
        };
        eprintln!(
            "{} -> {}: target NLL {:.2} -> {:.2} with δ ({} steps, |δ| {:.0}) -> {:.2} {}, {} ms",
            f.prompt.replace("{}", &f.subject),
            f.target,
            w.before,
            w.with_delta,
            w.steps,
            w.delta_norm,
            w.after,
            into.replace("{}", &w.slots.to_string()),
            t.elapsed().as_millis()
        );
    }
    let subjects: Vec<String> = facts.iter().map(|f| f.subject.clone()).collect();
    let (kl, agree) = subject_drift(&model, &pack.masks(model.cfg.num_hidden_layers, DType::F32)?, &tok, &subjects, DRIFT_SUBJECTS)?;
    eprintln!("Answers to other questions about the subjects: KL {kl:.4} a token from the model without edits, same top token {:.1}%", 100.0 * agree);
    if pack.facts.is_some() {
        let chats = pack::read_chats(&s.held_out.join("eval.jsonl"), &tok, s.common.seq_len, Some(50))?;
        let rates = fire_rates(&model, &pack, &chats.iter().map(|c| c.ids.clone()).collect::<Vec<_>>(), &THRESHOLDS)?;
        let shown: Vec<String> = THRESHOLDS.iter().zip(&rates).map(|(t, r)| format!("{t}: {:.2}%", 100.0 * r)).collect();
        eprintln!("Ordinary tokens that would get an edit, by threshold: {}", shown.join(", "));
    }
    if skipped > 0 {
        eprintln!("{skipped} of {} facts left out as known, {} written", facts.len(), facts.len() - skipped);
    }
    let written = facts.len() - skipped;
    match info {
        // Kept as it was, with the fact book's count.
        Some(info) => {
            let params = pack.params();
            let info = PackInfo { params, bytes_4bit: pack::bytes_4bit(params), memory: pack.memory_info.clone(), facts: pack.facts.as_ref().map(FactBookVars::info), ..info };
            pack.save(&s.out, &info)?;
        }
        None => save(&pack, &model, &s.common, &s.out, &s.domain, written)?,
    }
    eprintln!("Saved {}", s.out.display());
    Ok(())
}

pub struct EvalSettings {
    pub common: Common,
    pub counterfact: PathBuf,
    pub start: usize,
    pub n: usize,
    pub shape: MemoryShape,
    pub write: WriteSettings,
    /// Ordinary conversations (a folder with eval.jsonl) for perplexity before and after, and how many.
    pub held_out: PathBuf,
    pub held_out_n: usize,
    pub out: Option<PathBuf>,
    pub save: Option<PathBuf>,
}

/// One CounterFact rewrite, tokenized for scoring: each prompt with the new and with the true target.
pub(crate) struct Record {
    pub fact: Fact,
    /// CounterFact's relation id (P27 and so on), and the true target.
    pub relation: String,
    pub truth: String,
    pub rewrite: [Case; 2],
    pub paraphrase: Vec<[Case; 2]>,
    pub neighborhood: Vec<[Case; 2]>,
}

pub(crate) fn records(path: &Path, start: usize, n: usize, tok: &Tokenizer) -> Result<Vec<Record>> {
    let all: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
    let s = |v: &serde_json::Value| v.as_str().map(String::from).context("CounterFact: expected a string");
    all.iter()
        .skip(start)
        .take(n)
        .map(|r| {
            let rw = &r["requested_rewrite"];
            let (prompt, subject) = (s(&rw["prompt"])?, s(&rw["subject"])?);
            let (new, truth) = (s(&rw["target_new"]["str"])?, s(&rw["target_true"]["str"])?);
            let pair = |p: &str| -> Result<[Case; 2]> { Ok([plain(tok, p, &new)?, plain(tok, p, &truth)?]) };
            let list = |k: &str| -> Result<Vec<[Case; 2]>> { r[k].as_array().context("CounterFact: expected a list")?.iter().map(|p| pair(&s(p)?)).collect() };
            Ok(Record {
                rewrite: [case(tok, "", &prompt, &subject, &new)?, case(tok, "", &prompt, &subject, &truth)?],
                paraphrase: list("paraphrase_prompts")?,
                neighborhood: list("neighborhood_prompts")?,
                fact: Fact { prompt, subject, target: new, also: Vec::new(), questions: Vec::new() },
                relation: s(&rw["relation_id"])?,
                truth,
            })
        })
        .collect()
}

/// For a fact book holding `recs`' facts in order: the share of paraphrase prompts where the fact's own key fires
/// somewhere in the prompt, and how often the new target wins where it fires and where it doesn't.
fn paraphrase_fires(model: &Model, pack: &Package, recs: &[Record], pad: u32) -> Result<Option<(f64, f64, f64)>> {
    let Some(book) = &pack.facts else { return Ok(None) };
    let (Some(keys), Some(limits)) = (&book.keys, &book.limits) else { return Ok(None) };
    let nl = model.cfg.num_hidden_layers;
    let masks = pack.masks(nl, DType::F32)?;
    let mut traced = Masks::none(nl);
    traced.facts[book.layer] = Some(book.book(true)?);
    let limits = limits.to_vec1::<f32>()?;
    let (mut fired, mut n, mut right) = (0f64, 0f64, [[0f64; 2]; 2]);
    for (i, r) in recs.iter().enumerate() {
        let key = keys.get(i)?.unsqueeze(1)?;
        let limit = (limits[i] as f64).max(book.threshold);
        for pair in &r.paraphrase {
            let c = &pair[0];
            model.forward(&Tensor::new(&c.ids[..c.target_from], &model.device)?.unsqueeze(0)?, &traced, None)?;
            let (x, _) = book.take_trace().pop().context("the fact book recorded no input")?;
            let best = crate::memory::unit(&x.squeeze(0)?)?.matmul(&key)?.max_all()?.to_scalar::<f32>()? as f64;
            let f = (best >= limit) as usize;
            let nll = nlls(model, &masks, pair, pad)?;
            right[f][0] += 1.0;
            right[f][1] += (nll[0] < nll[1]) as usize as f64;
            fired += f as f64;
            n += 1.0;
        }
    }
    Ok(Some((fired / n.max(1.0), right[1][1] / right[1][0].max(1.0), right[0][1] / right[0][0].max(1.0))))
}

/// Mean efficacy, paraphrase and neighborhood scores over `recs` under `masks` (each the share of prompts where the
/// right target has the lower mean NLL: the new one for the first two, the true one for neighbors).
fn scores(model: &Model, masks: &Masks, recs: &[Record], pad: u32) -> Result<[f64; 3]> {
    let prefers_new = |pair: &[Case; 2]| -> Result<bool> {
        let n = nlls(model, masks, pair, pad)?;
        Ok(n[0] < n[1])
    };
    let share = |pairs: &[[Case; 2]], want_new: bool| -> Result<f64> {
        let hits = pairs.iter().map(|p| Ok((prefers_new(p)? == want_new) as usize as f64)).collect::<Result<Vec<_>>>()?;
        Ok(hits.iter().sum::<f64>() / hits.len().max(1) as f64)
    };
    let mut sum = [0f64; 3];
    for r in recs {
        sum[0] += prefers_new(&r.rewrite)? as usize as f64;
        sum[1] += share(&r.paraphrase, true)?;
        sum[2] += share(&r.neighborhood, false)?;
    }
    Ok(sum.map(|x| 100.0 * x / recs.len() as f64))
}

/// `fact-eval`: CounterFact rewrites written one after another into one fresh memory, scored before and after.
pub fn eval(s: &EvalSettings) -> Result<()> {
    let (mut model, tok) = load_as(&s.common, Some(DType::F32))?;
    let nl = model.cfg.num_hidden_layers;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let recs = records(&s.counterfact, s.start, s.n, &tok)?;
    let mut pack = fresh_package(&model, &s.shape)?;
    let bg = pack::read_chats(&s.held_out.join("train.jsonl"), &tok, s.common.seq_len, Some(BACKGROUND_CHATS))?;
    set_background(&model, &mut pack, &bg.into_iter().map(|c| c.ids).collect::<Vec<_>>())?;
    let chats = pack::read_chats(&s.held_out.join("eval.jsonl"), &tok, s.common.seq_len, Some(s.held_out_n))?;
    let norm = ffn_norm(&model, &pack, s.write.layer, &recs.iter().take(64).map(|r| r.rewrite[0].ids.clone()).collect::<Vec<_>>())?;
    let sh = &s.shape;
    match sh.book {
        Some(th) => eprintln!("{} CounterFact rewrites from {} into a fact book at layer {} (threshold {th}; FFN output norm {norm:.1})", recs.len(), s.start, s.write.layer),
        None => eprintln!(
            "{} CounterFact rewrites from {} into a memory at layer {} ({} slots, {} heads reading {} each; FFN output norm {norm:.1})",
            recs.len(),
            s.start,
            s.write.layer,
            sh.keys * sh.keys,
            sh.heads,
            sh.topk
        ),
    }
    let none = Masks::none(nl);
    let before = scores(&model, &none, &recs, pad)?;
    let ppl_before = pack::perplexity(&model, &none, &chats)?;
    eprintln!("Before: efficacy {:.1}%, paraphrase {:.1}%, neighborhood {:.1}%, held-out perplexity {ppl_before:.3}", before[0], before[1], before[2]);
    let t0 = Instant::now();
    let mut log = Vec::new();
    let (mut own, mut slots, mut steps, mut dnorm) = (0f64, 0usize, 0usize, 0f64);
    let writer = s.write.writer.as_ref().map(|d| crate::writer::Writer::load(d, model.cfg.hidden_size, &model.device)).transpose()?;
    for (i, r) in recs.iter().enumerate() {
        let w = match &writer {
            Some(wr) => wr.write(&mut model, &mut pack, &r.fact, &tok)?,
            None => write_fact(&mut model, &mut pack, &r.fact, &s.write, norm, &tok)?,
        };
        // Right after its own write: does the rewrite prompt prefer the new target?
        own += nlls(&model, &pack.masks(nl, DType::F32)?, &r.rewrite, pad).map(|n| (n[0] < n[1]) as usize as f64)?;
        (slots, steps, dnorm) = (slots + w.slots, steps + w.steps, dnorm + w.delta_norm);
        log.push(json!({ "prompt": r.fact.prompt.replace("{}", &r.fact.subject), "target": r.fact.target, "before": w.before, "with_delta": w.with_delta, "after": w.after, "steps": w.steps, "delta_norm": w.delta_norm, "slots": w.slots }));
        if (i + 1) % 10 == 0 || i + 1 == recs.len() {
            eprintln!("  {} written, {:.0} ms each; last: target NLL {:.2} -> {:.2} with δ -> {:.2} written", i + 1, t0.elapsed().as_millis() as f64 / (i + 1) as f64, w.before, w.with_delta, w.after);
        }
    }
    let n = recs.len() as f64;
    let ms = t0.elapsed().as_millis() as f64 / n;
    let masks = pack.masks(nl, DType::F32)?;
    let after = scores(&model, &masks, &recs, pad)?;
    let ppl_after = pack::perplexity(&model, &masks, &chats)?;
    eprintln!("Right after its own write: efficacy {:.1}%", 100.0 * own / n);
    if let Some((f, hit, miss)) = paraphrase_fires(&model, &pack, &recs, pad)? {
        eprintln!("Paraphrases: the fact's key fires at {:.1}%; the new target wins {:.1}% where it fires, {:.1}% where it doesn't", 100.0 * f, 100.0 * hit, 100.0 * miss);
    }
    eprintln!("After all {}: efficacy {:.1}%, paraphrase {:.1}%, neighborhood {:.1}%, held-out perplexity {ppl_after:.3}", recs.len(), after[0], after[1], after[2]);
    let subjects: Vec<String> = recs.iter().map(|r| r.fact.subject.clone()).collect();
    let (drift_kl, drift_agree) = subject_drift(&model, &masks, &tok, &subjects, DRIFT_SUBJECTS)?;
    eprintln!("Answers to other questions about the subjects: KL {drift_kl:.4} a token, same top token {:.1}%", 100.0 * drift_agree);
    let rates = fire_rates(&model, &pack, &chats.iter().map(|c| c.ids.clone()).collect::<Vec<_>>(), &THRESHOLDS)?;
    if !rates.is_empty() {
        let shown: Vec<String> = THRESHOLDS.iter().zip(&rates).map(|(t, r)| format!("{t}: {:.2}%", 100.0 * r)).collect();
        eprintln!("Held-out tokens that would get an edit, by threshold: {}", shown.join(", "));
    }
    eprintln!("Per write: {ms:.0} ms, {:.1} optimization steps, |δ| {:.0}, {:.0} slots", steps as f64 / n, dnorm / n, slots as f64 / n);
    if let Some(o) = &s.out {
        let j = json!({
            "model": s.common.model, "layer": s.write.layer, "book": sh.book, "fire_rates": THRESHOLDS.iter().zip(&rates).map(|(t, r)| json!([t, r])).collect::<Vec<_>>(), "keys": sh.keys, "heads": sh.heads, "key_dim": sh.key_dim, "topk": sh.topk,
            "steps": s.write.steps, "lr": s.write.lr, "clamp": s.write.clamp, "start": s.start, "n": recs.len(),
            "before": { "efficacy": before[0], "paraphrase": before[1], "neighborhood": before[2], "ppl": ppl_before },
            "after": { "efficacy": after[0], "paraphrase": after[1], "neighborhood": after[2], "ppl": ppl_after, "drift_kl": drift_kl, "drift_top1": drift_agree },
            "essence": s.write.essence, "kl": s.write.kl,
            "own_efficacy": 100.0 * own / n, "ms_per_write": ms, "writes": log,
        });
        std::fs::write(o, serde_json::to_string_pretty(&j)?)?;
    }
    if let Some(d) = &s.save {
        save(&pack, &model, &s.common, d, "counterfact", recs.len())?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::tests::tiny_model;

    /// The coefficients satisfy every version's constraint, and lie in W's row space (the smallest that do).
    #[test]
    fn min_norm_write_hits_every_version() {
        let w = vec![vec![0.5, 0.25, 0.0, 0.25], vec![0.0, 0.5, 0.5, 0.0], vec![0.3, 0.0, 0.2, 0.5]];
        let c = min_norm_coefficients(&w).unwrap();
        for r in &w {
            assert!((r.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>() - 1.0).abs() < 1e-6);
        }
        // W's null space here is spanned by n (W n = 0); the smallest solution is orthogonal to it.
        let n = [-1.0, 1.0, -1.0, 1.0f64];
        for r in &w {
            assert!(r.iter().zip(&n).map(|(a, b)| a * b).sum::<f64>().abs() < 1e-12);
        }
        assert!(c.iter().zip(&n).map(|(a, b)| a * b).sum::<f64>().abs() < 1e-9);
    }

    /// A word-level tokenizer over the tiny model's first ids.
    pub(crate) fn words() -> Tokenizer {
        use tokenizers::models::wordlevel::WordLevel;
        let vocab = ["<|endoftext|>", "a", "b", "c", "d", "e", "Here", "is", "fact.", "I", "learned", "something", "today.", "According", "to", "the", "article,", "Note", "that", "The", "weather", "had", "been", "mild", "all", "week", ",", "and", "market", "was", "busy", ".", "She", "put", "kettle", "on", "sat", "down", "read", "letter", "Once", "more", ":"];
        let map = vocab.iter().enumerate().map(|(i, w)| (w.to_string(), i as u32)).chain([("[UNK]".to_string(), vocab.len() as u32)]).collect();
        let mut t = Tokenizer::new(WordLevel::builder().vocab(map).unk_token("[UNK]".into()).build().unwrap());
        t.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace {}));
        t
    }

    /// After a store, the memory's output at every stored position is exactly δ (from zero values), and only the
    /// rows those positions read changed.
    #[test]
    fn store_adds_delta_where_it_was_read() {
        let dev = Device::Cpu;
        let info = MemoryInfo { layers: vec![0], keys: 16, heads: 2, key_dim: 8, value_dim: 12, topk: 4 };
        let mv = MemoryVars::new(&info, 0, 12, &dev).unwrap();
        let x = Tensor::randn(0f32, 1.0, (3, 4, 12), &dev).unwrap();
        mv.memory(&info, DType::F32, true, false).unwrap().forward(&x).unwrap();
        let (slots, weights) = mv.take_lookups().pop().unwrap();
        let delta = Tensor::randn(0f32, 1.0, 12, &dev).unwrap();
        let positions = [1, 6, 11];
        let n = store(&mv, &slots, &weights, &positions, &delta).unwrap();
        let y = mv.memory(&info, DType::F32, false, false).unwrap().forward(&x).unwrap().reshape((12, 12)).unwrap();
        for &p in &positions {
            let d = (y.get(p).unwrap() - &delta).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(d < 1e-4, "position {p} off by {d}");
        }
        let changed = mv.values.as_tensor().abs().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap().iter().filter(|&&v| v > 0.0).count();
        assert_eq!(changed, n);
    }

    /// End to end on the tiny model with a fact book: the edit makes the target likelier, the write adds one key, and
    /// the book (no edit is left in place) changes the target's NLL exactly when its key fires.
    #[test]
    fn book_write_makes_the_target_likelier() {
        let mut model = tiny_model();
        let tok = words();
        let shape = MemoryShape { book: Some(0.8), layer: 1, keys: 0, heads: 0, key_dim: 0, topk: 0 };
        let mut pack = fresh_package(&model, &shape).unwrap();
        let fact = Fact { prompt: "a {} b".into(), subject: "c".into(), target: "d e".into(), also: vec!["b {} a".into()], questions: Vec::new() };
        let s = WriteSettings { layer: 1, steps: 30, lr: 0.5, clamp: 4.0, kl: 1.0, essence: false, writer: None };
        let w = write_fact(&mut model, &mut pack, &fact, &s, 10.0, &tok).unwrap();
        assert!(w.with_delta < w.before, "{} -> {} with δ", w.before, w.with_delta);
        assert_eq!(pack.facts.as_ref().unwrap().len(), 1);
        // Whether the key clears its limit at the versions depends on the random model; the book changes the target
        // exactly when it fires somewhere.
        assert!(w.slots <= 2 * PREFIXES.len() + 1);
        assert_eq!(w.slots > 0, w.after != w.before, "fires at {} versions; {} -> {} written", w.slots, w.before, w.after);
    }

    /// End to end on the tiny model: the write makes the target likelier and changes only the rows it reports.
    #[test]
    fn write_makes_the_target_likelier() {
        let mut model = tiny_model();
        let tok = words();
        let shape = MemoryShape { book: None, layer: 1, keys: 16, heads: 2, key_dim: 8, topk: 3 };
        let pack = fresh_package(&model, &shape).unwrap();
        let mem = memory_at(&model, &pack, 1).unwrap();
        let fact = Fact { prompt: "a {} b".into(), subject: "c".into(), target: "d e".into(), also: Vec::new(), questions: Vec::new() };
        let s = WriteSettings { layer: 1, steps: 30, lr: 0.5, clamp: 4.0, kl: 1.0, essence: false, writer: None };
        let w = write(&mut model, &pack, mem, &fact, &s, 10.0, &tok).unwrap();
        assert!(w.with_delta < w.before && w.after < w.before, "{} -> {} with δ -> {} written", w.before, w.with_delta, w.after);
        let changed = mem.values.as_tensor().abs().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap().iter().filter(|&&x| x > 0.0).count();
        assert_eq!(changed, w.slots);
    }
}
