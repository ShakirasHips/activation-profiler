//! A learned fact writer: a small network that reads a statement once ("Raphael Lemkin was born in Belarus") and
//! gives a fact book's key and edit for it in one forward pass, where `factmem`'s write optimizes the edit for
//! seconds per fact and needs the subject and the answer marked by hand (as MEND, Mitchell et al., 2022, and
//! Larimar, Das et al., 2024, learn edits instead of searching for them).
//!
//! It reads the frozen model's FFN inputs at a few layers (`feat_layers`) over the statement's tokens, runs them
//! through a few transformer blocks of its own, and has two heads:
//! - a pointer over the tokens, trained to pick the subject's last token, whose FFN input at the book's layer
//!   (weighted by the pointer) is the key;
//! - the edit δ, from the pointed-at token and an attention pool over the whole statement.
//!
//! It is trained on the keys and edits `factmem`'s optimized writes found (`fact-write` books with the facts file
//! they were written from), on each fact behind several of `factmem::PREFIXES`. With `functional`, the edit is
//! trained instead by what it does: the frozen model's NLL of the target with the edit added, plus a KL where it
//! should change nothing (as `factmem`'s optimization scores it), backpropagated through the model. `fact-write
//! --writer` and `fact-eval --writer` write with it instead, so it is scored as the optimized writes are.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{AdamW, Init, LayerNorm, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, layer_norm, linear};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::factmem::{self, Case, Fact, Written};
use crate::memory::{FactBookVars, unit};
use crate::model::{Masks, Model};
use crate::pack::Package;
use crate::{Common, load_as};

/// The writer's shape, saved as writer.json next to its weights.
#[derive(Serialize, Deserialize, Clone)]
pub struct WriterInfo {
    /// The model it reads and writes for.
    pub base: String,
    /// Layers whose FFN inputs it reads.
    pub feat_layers: Vec<usize>,
    /// The fact book's layer: the key is an FFN input there.
    pub layer: usize,
    pub dim: usize,
    pub blocks: usize,
    pub heads: usize,
    /// The edits' mean norm in the training data, which sets the δ head's output scale.
    pub delta_scale: f64,
    /// The δ head also reads the gradient of the statement's target NLL with respect to the edit, at no edit
    /// (`first_gradient`), as MEND's network does.
    #[serde(default)]
    pub grad_input: bool,
}

struct Block {
    ln1: LayerNorm,
    qkv: Linear,
    o: Linear,
    ln2: LayerNorm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(dim: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            ln1: layer_norm(dim, 1e-5, vb.pp("ln1"))?,
            qkv: linear(dim, 3 * dim, vb.pp("qkv"))?,
            o: linear(dim, dim, vb.pp("o"))?,
            ln2: layer_norm(dim, 1e-5, vb.pp("ln2"))?,
            up: linear(dim, 4 * dim, vb.pp("up"))?,
            down: linear(4 * dim, dim, vb.pp("down"))?,
        })
    }

    /// `h` `[b, t, dim]`, attending (both ways) only to tokens where `bias` `[b, 1, 1, t]` is 0.
    fn forward(&self, h: &Tensor, bias: &Tensor, heads: usize) -> candle_core::Result<Tensor> {
        let (b, t, d) = h.dims3()?;
        let hd = d / heads;
        let qkv = self.qkv.forward(&self.ln1.forward(h)?)?;
        let split = |i: usize| qkv.narrow(2, i * d, d)?.reshape((b, t, heads, hd))?.transpose(1, 2)?.contiguous();
        let (q, k, v) = (split(0)?, split(1)?, split(2)?);
        let s = (q.matmul(&k.t()?.contiguous()?)? / (hd as f64).sqrt())?.broadcast_add(bias)?;
        let a = candle_nn::ops::softmax(&s, D::Minus1)?.matmul(&v)?.transpose(1, 2)?.reshape((b, t, d))?;
        let h = (h + self.o.forward(&a)?)?;
        &h + self.down.forward(&self.up.forward(&self.ln2.forward(&h)?)?.gelu()?)?
    }
}

pub struct Writer {
    pub info: WriterInfo,
    inp: Linear,
    blocks: Vec<Block>,
    point: Linear,
    pool: Tensor,
    d1: Linear,
    d2: Linear,
    /// With `grad_input`: the gradient's direction into the δ head's hidden layer, and from that layer, how far to
    /// step against it.
    gin: Option<Linear>,
    gstep: Option<Linear>,
    vars: VarMap,
}

/// The writer's reading of a batch of statements, before the edit.
struct Reading {
    point: Tensor,
    key: Tensor,
    subj: Tensor,
    pooled: Tensor,
}

/// What the writer gives for a batch of statements.
struct Out {
    /// `[b, t]`: the pointer's log-probabilities over each statement's tokens.
    point: Tensor,
    /// `[b, hidden]`, unit rows.
    key: Tensor,
    /// `[b, hidden]`.
    delta: Tensor,
}

/// Statements tokenized and padded into a batch, and the frozen model's FFN inputs over them.
struct Feats {
    /// Per `feat_layers` entry, `[b, t, hidden]`.
    x: Vec<Tensor>,
    /// `[b, t]`, 1 on real tokens.
    mask: Tensor,
}

impl Writer {
    fn build(info: WriterInfo, hidden: usize, dev: &Device) -> Result<Self> {
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, dev);
        let d = info.dim;
        Ok(Self {
            inp: linear(hidden * info.feat_layers.len(), d, vb.pp("inp"))?,
            blocks: (0..info.blocks).map(|i| Block::new(d, vb.pp(format!("blocks.{i}")))).collect::<candle_core::Result<_>>()?,
            point: linear(d, 1, vb.pp("point"))?,
            pool: vb.get_with_hints((d, 1), "pool", Init::Randn { mean: 0.0, stdev: 0.02 })?,
            d1: linear(2 * d, 4 * d, vb.pp("d1"))?,
            // At zero, so a new writer's edits start at nothing (as the optimizer's do), not past the cap.
            d2: Linear::new(vb.get_with_hints((hidden, 4 * d), "d2.weight", Init::Const(0.0))?, Some(vb.get_with_hints(hidden, "d2.bias", Init::Const(0.0))?)),
            // Also at zero, so a writer given them starts as it was without.
            gin: info.grad_input.then(|| vb.get_with_hints((4 * d, hidden), "gin.weight", Init::Const(0.0)).map(|w| Linear::new(w, None))).transpose()?,
            gstep: info.grad_input.then(|| vb.get_with_hints((1, 4 * d), "gstep.weight", Init::Const(0.0)).map(|w| Linear::new(w, None))).transpose()?,
            info,
            vars,
        })
    }

    pub fn load(dir: &Path, hidden: usize, dev: &Device) -> Result<Self> {
        Self::load_as(dir, hidden, dev, false)
    }

    /// A saved writer, given the gradient input if `grad_input` (its new parts at zero) when it had none.
    fn load_as(dir: &Path, hidden: usize, dev: &Device, grad_input: bool) -> Result<Self> {
        let mut info: WriterInfo = serde_json::from_slice(&std::fs::read(dir.join("writer.json")).with_context(|| format!("{} isn't a writer", dir.display()))?)?;
        let had = info.grad_input;
        info.grad_input |= grad_input;
        let w = Self::build(info, hidden, dev)?;
        let saved = candle_core::safetensors::load(dir.join("writer.safetensors"), dev)?;
        for (name, var) in w.vars.data().lock().unwrap().iter() {
            match saved.get(name) {
                Some(t) => var.set(t)?,
                None if !had && (name.starts_with("gin.") || name.starts_with("gstep.")) => {}
                None => bail!("{} has no {name}", dir.display()),
            }
        }
        Ok(w)
    }

    fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        self.vars.save(dir.join("writer.safetensors"))?;
        std::fs::write(dir.join("writer.json"), serde_json::to_string_pretty(&self.info)?)?;
        Ok(())
    }

    fn params(&self) -> usize {
        self.vars.all_vars().iter().map(|v| v.elem_count()).sum()
    }

    /// The frozen model's FFN inputs at `feat_layers` over `ids` (right-padded with `pad`, which a causal model's
    /// real tokens never see).
    fn feats(&self, model: &Model, ids: Vec<Vec<u32>>, pad: u32) -> Result<Feats> {
        let t = ids.iter().map(Vec::len).max().unwrap_or(1);
        let dev = &model.device;
        let flat: Vec<u32> = ids.iter().flat_map(|i| i.iter().copied().chain(std::iter::repeat(pad)).take(t)).collect();
        let mask: Vec<f32> = ids.iter().flat_map(|i| (0..t).map(move |p| (p < i.len()) as u8 as f32)).collect();
        let mut masks = Masks::none(model.cfg.num_hidden_layers);
        let books: Vec<FactBookVars> = self.info.feat_layers.iter().map(|&l| FactBookVars::new(l, 1.0)).collect();
        for b in &books {
            masks.facts[b.layer] = Some(b.book(true)?);
        }
        model.forward_hidden(&Tensor::from_vec(flat, (ids.len(), t), dev)?, &masks)?;
        let x = books.iter().map(|b| Ok(b.take_trace().pop().context("no FFN input recorded")?.0)).collect::<Result<Vec<_>>>()?;
        Ok(Feats { x, mask: Tensor::from_vec(mask, (ids.len(), t), dev)? })
    }

    fn forward(&self, f: &Feats, grad: Option<&Tensor>) -> Result<Out> {
        let r = self.read(f)?;
        let delta = self.delta(&r, grad)?;
        Ok(Out { point: r.point, key: r.key, delta })
    }

    fn read(&self, f: &Feats) -> Result<Reading> {
        let (b, t) = f.mask.dims2()?;
        // Each layer's input scaled to unit RMS a token, so no layer drowns out the others.
        let scaled = f.x.iter().map(|x| x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)?.sqrt()? + 1e-6)?)).collect::<candle_core::Result<Vec<_>>>()?;
        let mut h = self.inp.forward(&Tensor::cat(&scaled, D::Minus1)?)?;
        let off = ((&f.mask - 1.0)? * 1e9)?;
        let bias = off.reshape((b, 1, 1, t))?;
        for blk in &self.blocks {
            h = blk.forward(&h, &bias, self.info.heads)?;
        }
        let point = candle_nn::ops::log_softmax(&(self.point.forward(&h)?.squeeze(2)? + &off)?, D::Minus1)?;
        let p = point.exp()?.unsqueeze(1)?;
        let at = self.info.feat_layers.iter().position(|&l| l == self.info.layer).context("the book's layer isn't among the writer's layers")?;
        let key = unit(&p.matmul(&unit(&f.x[at])?)?.squeeze(1)?)?;
        let subj = p.matmul(&h)?.squeeze(1)?;
        let pa = candle_nn::ops::softmax(&(h.broadcast_matmul(&self.pool)?.squeeze(2)? + &off)?, D::Minus1)?;
        let pooled = pa.unsqueeze(1)?.matmul(&h)?.squeeze(1)?;
        Ok(Reading { point, key, subj, pooled })
    }

    /// The edit, from the reading and (with `grad_input`) `first_gradient` `[b, hidden]`.
    fn delta(&self, r: &Reading, grad: Option<&Tensor>) -> Result<Tensor> {
        let hidden = self.d2.weight().dim(0)?;
        // Scaled so outputs of about 1 each give edits about as big as the optimized ones.
        let scale = self.info.delta_scale / (hidden as f64).sqrt();
        let mut mid = self.d1.forward(&Tensor::cat(&[&r.pooled, &r.subj], 1)?)?;
        let down = match (&self.gin, grad) {
            (Some(gin), Some(g)) => {
                let down = unit(&g.neg()?)?;
                // Entries of about 1, as the hidden states'.
                mid = (mid + gin.forward(&(&down * (hidden as f64).sqrt())?)?)?;
                Some(down)
            }
            (Some(_), None) => bail!("this writer needs the statement's gradient"),
            _ => None,
        };
        let mid = mid.gelu()?;
        let mut raw = (self.d2.forward(&mid)? * scale)?;
        if let (Some(gstep), Some(down)) = (&self.gstep, &down) {
            raw = (raw + down.broadcast_mul(&(gstep.forward(&mid)? * self.info.delta_scale)?)?)?;
        }
        // Kept under that size, as fact-write caps its edits (nearly all of them end at the cap): its norm n becomes
        // cap·tanh(n / cap), nearly n for small edits. A hard cap would leave an edit past it no gradient to shrink.
        let cap = self.info.delta_scale;
        let norm = (raw.sqr()?.sum_keepdim(1)? + 1e-6)?.sqrt()?;
        Ok(raw.broadcast_mul(&((&norm / cap)?.tanh()? * cap)?.div(&norm)?)?)
    }

    /// Writes `fact` (its prompt with the subject, then the target, read as one statement) into `pack`'s fact book:
    /// the key and edit this writer gives, and a limit set as `factmem`'s are, just above the closest the key comes
    /// to the statement's other tokens and to the book's background.
    pub fn write(&self, model: &mut Model, pack: &mut Package, fact: &Fact, tok: &Tokenizer) -> Result<Written> {
        let nl = model.cfg.num_hidden_layers;
        let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
        let c = factmem::case(tok, "", &fact.prompt, &fact.subject, &fact.target)?;
        let (ids, scored, _) = factmem::batch(std::slice::from_ref(&c), pad, &model.device)?;
        let before = factmem::target_nll(model, &pack.masks(nl, DType::F32)?, &ids, &scored)?.to_scalar::<f32>()? as f64;
        let f = self.feats(model, vec![c.ids.clone()], pad)?;
        let r = self.read(&f)?;
        let at = self.info.feat_layers.iter().position(|&l| l == self.info.layer).unwrap();
        let picked = r.point.get(0)?.argmax(0)?.to_scalar::<u32>()? as usize;
        // The gradient at the token the writer picked as the subject, with what the book holds so far applied.
        let grad = if self.info.grad_input {
            model.grad = true;
            let g = first_gradient(model, &pack.masks(nl, DType::F32)?, tok, self.info.layer, &[Case { subject: picked, ..c.clone() }]);
            model.grad = false;
            Some(g?)
        } else {
            None
        };
        let out = Out { delta: self.delta(&r, grad.as_ref())?, point: r.point, key: r.key };
        let cos = unit(&f.x[at].get(0)?)?.matmul(&out.key.t()?)?.squeeze(1)?.to_vec1::<f32>()?;
        let book = pack.facts.as_mut().context("the package has no fact book")?;
        if book.layer != self.info.layer {
            bail!("the package's fact book is at layer {}, the writer's at {}", book.layer, self.info.layer);
        }
        let mut other = c.ids.iter().zip(&cos).filter(|(id, _)| **id != c.ids[picked]).map(|(_, &v)| v).fold(f32::NEG_INFINITY, f32::max);
        if let Some(bg) = &book.background {
            other = other.max(bg.matmul(&out.key.t()?)?.max_all()?.to_scalar::<f32>()?);
        }
        let limit = other as f64 + factmem::LIMIT_MARGIN;
        let delta = out.delta.get(0)?;
        let fires = cos[picked] as f64 >= limit.max(book.threshold);
        book.push(&out.key.get(0)?, &delta, limit)?;
        let after = factmem::target_nll(model, &pack.masks(nl, DType::F32)?, &ids, &scored)?.to_scalar::<f32>()? as f64;
        let delta_norm = delta.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? as f64;
        Ok(Written { before, with_delta: after, after, steps: 0, delta_norm, slots: fires as usize })
    }
}

pub struct TrainSettings {
    pub common: Common,
    /// Fact books `fact-write` made, each with the facts file it was written from (in the same order).
    pub data: Vec<(PathBuf, PathBuf)>,
    pub feat_layers: Vec<usize>,
    pub dim: usize,
    pub blocks: usize,
    pub heads: usize,
    /// How many of `factmem::PREFIXES` each fact is read behind (the first n).
    pub prefixes: usize,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub out: PathBuf,
    /// Train the edit by what it does (`effect`) instead of by its distance to the optimized edit.
    pub functional: bool,
    /// The KL's weight in `effect`.
    pub kl: f64,
    /// Versions of each fact `effect` scores, the first plain, the rest behind random prefixes.
    pub versions: usize,
    /// A writer to start from.
    pub init: Option<PathBuf>,
    /// Give the δ head the statement's gradient (`WriterInfo::grad_input`); functional training only.
    pub grad_input: bool,
    /// Batches whose gradients are summed into each step (the functional loss's backward through the model needs
    /// about 6 GB a fact).
    pub accum: usize,
}

/// One statement to learn from: its tokens, its subject's last token, and the optimized key and edit for its fact.
struct Example {
    ids: Vec<u32>,
    subject: usize,
    fact: usize,
}

/// The training data: every fact, its optimized key and edit (row i is fact i), and its essence prompts' cases.
struct Data {
    facts: Vec<Fact>,
    keys: Tensor,
    deltas: Tensor,
    essence: Vec<Vec<Case>>,
    layer: usize,
}

fn load_data(s: &TrainSettings, model: &Model, tok: &Tokenizer) -> Result<Data> {
    let (mut keys, mut deltas, mut facts) = (Vec::new(), Vec::new(), Vec::new());
    let mut layer = None;
    for (dir, facts_file) in &s.data {
        let (pack, _) = Package::load(dir, &model.device)?;
        let book = pack.facts.as_ref().with_context(|| format!("{} has no fact book", dir.display()))?;
        if layer.is_some_and(|l| l != book.layer) {
            bail!("the books are at different layers");
        }
        layer = Some(book.layer);
        let text = std::fs::read_to_string(facts_file).with_context(|| format!("reading {}", facts_file.display()))?;
        let these: Vec<Fact> = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
        if these.len() != book.len() {
            bail!("{} has {} facts, {} {}", facts_file.display(), these.len(), dir.display(), book.len());
        }
        keys.push(book.keys.clone().context("an empty book")?);
        deltas.push(book.values.clone().context("an empty book")?);
        facts.extend(these);
    }
    let layer = layer.context("no training data")?;
    let essence = if s.functional {
        let t0 = Instant::now();
        let e = essences(model, tok, &facts.iter().map(|f| f.subject.as_str()).collect::<Vec<_>>())?;
        eprintln!("Essence prompts continued for {} subjects in {:.0} s", facts.len(), t0.elapsed().as_secs_f64());
        e
    } else {
        Vec::new()
    };
    Ok(Data { facts, keys: Tensor::cat(&keys, 0)?, deltas: Tensor::cat(&deltas, 0)?, essence, layer })
}

/// Each subject's `factmem::ESSENCE` prompts, continued greedily by the model without edits as `factmem`'s are (cases
/// with nothing to score), in batches.
fn essences(model: &Model, tok: &Tokenizer, subjects: &[&str]) -> Result<Vec<Vec<Case>>> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let stop = factmem::stops(tok);
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let mut out = Vec::new();
    for chunk in subjects.chunks(32) {
        let mut cases = Vec::new();
        for subject in chunk {
            for &(p, chat) in &factmem::ESSENCE {
                let prompt = if chat { crate::pack::chat_prompt(tok, &[p.to_string()]) } else { p.to_string() };
                cases.push(factmem::split_case(tok, &prompt, subject, "")?);
            }
        }
        let mut done = vec![false; cases.len()];
        for _ in 0..factmem::ESSENCE_TOKENS {
            let t = cases.iter().map(|c| c.ids.len()).max().unwrap_or(1);
            let flat: Vec<u32> = cases.iter().flat_map(|c| c.ids.iter().copied().chain(std::iter::repeat(pad)).take(t)).collect();
            // Right-padded, so each row's last real token sees only its own row.
            let next = model.forward(&Tensor::from_vec(flat, (cases.len(), t), &model.device)?, &none, None)?.argmax(D::Minus1)?.to_vec2::<u32>()?;
            for (i, c) in cases.iter_mut().enumerate() {
                if !done[i] {
                    let n = next[i][c.ids.len() - 1];
                    c.ids.push(n);
                    done[i] = stop.contains(&Some(n));
                }
            }
        }
        for c in &mut cases {
            c.target_from = c.ids.len();
        }
        let mut it = cases.into_iter();
        for _ in chunk {
            out.push(it.by_ref().take(factmem::ESSENCE.len()).collect());
        }
    }
    Ok(out)
}

/// The gradient of each case's mean target NLL with respect to an edit at its subject (and its repeats), at no
/// edit, `[n, hidden]`: the direction the optimizer's first step takes. Needs `model.grad`.
fn first_gradient(model: &Model, masks: &Masks, tok: &Tokenizer, layer: usize, cases: &[Case]) -> Result<Tensor> {
    let dev = &model.device;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (ids, scored, sel) = factmem::batch(cases, pad, dev)?;
    let t = ids.dim(1)?;
    let delta = candle_core::Var::from_tensor(&Tensor::zeros((cases.len(), model.cfg.hidden_size), DType::F32, dev)?)?;
    let mut masks = masks.clone();
    masks.ffn_add[layer] = Some(sel.broadcast_mul(&delta.as_tensor().unsqueeze(1)?)?);
    let logp = candle_nn::ops::log_softmax(&model.forward(&ids, &masks, None)?.narrow(1, 0, t - 1)?.to_dtype(DType::F32)?, D::Minus1)?;
    let nll = logp.gather(&ids.narrow(1, 1, t - 1)?.contiguous()?.unsqueeze(2)?, 2)?.squeeze(2)?.neg()?;
    let w = scored.narrow(1, 1, t - 1)?;
    // Each case's own mean, summed: the cases don't interact, so each row of the gradient is its own case's.
    let loss = ((nll * &w)?.sum(1)? / w.sum(1)?.clamp(1.0, f64::INFINITY)?)?.sum_all()?;
    let mut grads = loss.backward()?;
    Ok(grads.remove(&delta).context("no gradient reached the edit")?.detach())
}

/// The pointer's NLL of each statement's subject token, 1 - the key's cosine to the optimized one, and the share of
/// statements whose subject token the pointer picks.
fn point_key(out: &Out, subjects: &[usize], facts: &[usize], keys: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dev = out.key.device();
    let at = Tensor::new(subjects.iter().map(|&s| s as u32).collect::<Vec<_>>(), dev)?.unsqueeze(1)?;
    let idx = Tensor::new(facts.iter().map(|&f| f as u32).collect::<Vec<_>>(), dev)?;
    let point = out.point.gather(&at, 1)?.neg()?.mean_all()?;
    let key = (1.0 - (&out.key * keys.index_select(&idx, 0)?)?.sum(1)?.mean_all()?)?;
    let hit = out.point.argmax(1)?.eq(&at.squeeze(1)?)?.to_dtype(DType::F32)?.mean_all()?;
    Ok((point, key, hit))
}

/// What edits do (the functional loss): with `delta`'s row i added at the subject (and its repeats) of fact
/// `facts[i]`'s statement behind each of `prefixes` and of its repeat version, the frozen model's mean NLL of the
/// targets; and the mean KL from the model without edits wherever `factmem`'s write keeps predictions (from the
/// subject up to the target, and over the essence prompts' continuations). As `factmem::find_edit`'s loss, with the
/// edit given instead of optimized.
fn effect(model: &Model, tok: &Tokenizer, data: &Data, facts: &[usize], delta: &Tensor, prefixes: &[&str]) -> Result<(Tensor, Tensor)> {
    let (mut short, mut long) = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
    for (i, &f) in facts.iter().enumerate() {
        let fact = &data.facts[f];
        for p in prefixes {
            short.0.push(factmem::case(tok, p, &fact.prompt, &fact.subject, &fact.target)?);
        }
        short.0.push(factmem::case(tok, "", "{}. Once more:", &fact.subject, &fact.subject)?);
        short.1.resize(short.0.len(), i as u32);
        long.0.extend(data.essence.get(f).into_iter().flatten().cloned());
        long.1.resize(long.0.len(), i as u32);
    }
    // The statements and the (chat-templated, about three times longer) essence prompts run separately, so neither
    // is padded to the other's length.
    let mut sums: Vec<Tensor> = Vec::new();
    let (mut n_scored, mut n_kept) = (0f64, 0f64);
    for (cases, owner) in [short, long] {
        if cases.is_empty() {
            continue;
        }
        let (nll, kl, scored, kept) = effect_sums(model, tok, data.layer, &cases, owner, delta)?;
        sums.extend([nll, kl]);
        n_scored += scored;
        n_kept += kept;
    }
    let (mut nll, mut kl) = (sums[0].clone(), sums[1].clone());
    if sums.len() == 4 {
        nll = (nll + &sums[2])?;
        kl = (kl + &sums[3])?;
    }
    Ok(((nll / n_scored.max(1.0))?, (kl / n_kept.max(1.0))?))
}

/// `effect` over one padded batch of `cases` (case r's edit is `delta`'s row `owner[r]`): the targets' summed NLL,
/// the summed KL where kept, and how many tokens each sums over.
fn effect_sums(model: &Model, tok: &Tokenizer, layer: usize, cases: &[Case], owner: Vec<u32>, delta: &Tensor) -> Result<(Tensor, Tensor, f64, f64)> {
    let dev = &model.device;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (ids, _, sel) = factmem::batch(cases, pad, dev)?;
    let t = ids.dim(1)?;
    // Only the positions the losses read go through the output layer: predicting a target token, or kept. Logits
    // over the whole vocabulary at every position (and their gradients) didn't fit in 24 GB.
    let (mut at, mut next, mut scored, mut kept) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (r, c) in cases.iter().enumerate() {
        for p in 0..c.ids.len().saturating_sub(1) {
            let target = p + 1 >= c.target_from;
            let keep = p >= c.subject && p + 1 < c.target_from;
            if target || keep {
                at.push((r * t + p) as u32);
                next.push(c.ids[p + 1]);
                scored.push(target as u8 as f32);
                kept.push(keep as u8 as f32);
            }
        }
    }
    let (at, next) = (Tensor::new(at, dev)?, Tensor::new(next, dev)?.unsqueeze(1)?);
    let (scored, kept) = (Tensor::new(scored, dev)?, Tensor::new(kept, dev)?);
    let logp = |masks: &Masks| -> Result<Tensor> {
        let h = model.forward_hidden(&ids, masks)?;
        let h = h.reshape((h.dim(0)? * t, h.dim(2)?))?.index_select(&at, 0)?;
        Ok(candle_nn::ops::log_softmax(&model.head(&h)?, D::Minus1)?)
    };
    let mut masks = Masks::none(model.cfg.num_hidden_layers);
    let base = logp(&masks)?.detach();
    masks.ffn_add[layer] = Some(sel.broadcast_mul(&delta.index_select(&Tensor::new(owner, dev)?, 0)?.unsqueeze(1)?)?);
    let logp = logp(&masks)?;
    let nll = (logp.gather(&next, 1)?.squeeze(1)?.neg()? * &scored)?.sum_all()?;
    let kl = ((base.exp()? * (&base - &logp)?)?.sum(D::Minus1)? * &kept)?.sum_all()?;
    let count = |w: &Tensor| -> Result<f64> { Ok(w.sum_all()?.to_scalar::<f32>()? as f64) };
    Ok((nll, kl, count(&scored)?, count(&kept)?))
}

/// `writer-train`: trains a writer, keeping the one that does best on held-out facts (every 20th). By default on
/// optimized writes (the pointer, the key and the edit each by its distance to theirs); with `functional`, the edit
/// by what it does to the frozen model (`effect`).
pub fn train(s: &TrainSettings) -> Result<()> {
    let (mut model, tok) = load_as(&s.common, Some(DType::F32))?;
    let dev = model.device.clone();
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let data = load_data(s, &model, &tok)?;
    let n_facts = data.facts.len();
    let delta_scale = data.deltas.sqr()?.sum(1)?.sqrt()?.mean_all()?.to_scalar::<f32>()? as f64;
    let w = match &s.init {
        Some(dir) => Writer::load_as(dir, model.cfg.hidden_size, &dev, s.grad_input)?,
        None => {
            if !s.feat_layers.contains(&data.layer) {
                bail!("--feat-layers must include the books' layer ({})", data.layer);
            }
            let info = WriterInfo { base: s.common.model.clone(), feat_layers: s.feat_layers.clone(), layer: data.layer, dim: s.dim, blocks: s.blocks, heads: s.heads, delta_scale, grad_input: s.grad_input };
            Writer::build(info, model.cfg.hidden_size, &dev)?
        }
    };
    if w.info.grad_input && !s.functional {
        bail!("a writer with the gradient input trains with --functional only");
    }
    if w.info.layer != data.layer {
        bail!("the writer is for layer {}, the books are at {}", w.info.layer, data.layer);
    }
    let held = |f: usize| f % 20 == 0;
    eprintln!(
        "{n_facts} facts ({} held out); writer of {:.2}M parameters; edits' mean norm {delta_scale:.1}",
        (0..n_facts).filter(|&f| held(f)).count(),
        w.params() as f64 / 1e6
    );
    let mut opt = AdamW::new(w.vars.all_vars(), ParamsAdamW { lr: s.lr, weight_decay: 0.01, ..Default::default() })?;
    let mut rng = crate::Lcg(7);
    // The slow ops candle can differentiate through, for the functional loss's backward through the model.
    model.grad = s.functional;
    let model = &model;
    let n_prefixes = s.prefixes.clamp(1, factmem::PREFIXES.len());
    if s.functional {
        let (val, train): (Vec<usize>, Vec<usize>) = (0..n_facts).partition(|&f| held(f));
        // Each fact read as its plain statement, as `Writer::write` reads it.
        let statements = data.facts.iter().map(|f| factmem::case(&tok, "", &f.prompt, &f.subject, &f.target)).collect::<Result<Vec<_>>>()?;
        let none = Masks::none(model.cfg.num_hidden_layers);
        let read = |facts: &[usize]| -> Result<Out> {
            // The gradient at the true subject (the pointer finds it about 98% of the time).
            let grad = if w.info.grad_input {
                let cases: Vec<Case> = facts.iter().map(|&f| statements[f].clone()).collect();
                Some(first_gradient(model, &none, &tok, data.layer, &cases)?)
            } else {
                None
            };
            w.forward(&w.feats(model, facts.iter().map(|&f| statements[f].ids.clone()).collect(), pad)?, grad.as_ref())
        };
        let subjects = |facts: &[usize]| facts.iter().map(|&f| statements[f].subject).collect::<Vec<_>>();
        // Held out: the plain statement and the two behind an unrelated sentence, which come closest to
        // CounterFact's paraphrases.
        let val_prefixes = [factmem::PREFIXES[0], factmem::PREFIXES[5], factmem::PREFIXES[6]];
        let before = {
            let mut sum = 0.0;
            for c in val.chunks(s.batch) {
                let zero = Tensor::zeros((c.len(), model.cfg.hidden_size), DType::F32, &dev)?;
                sum += effect(model, &tok, &data, c, &zero, &val_prefixes)?.0.to_scalar::<f32>()? as f64 * c.len() as f64;
            }
            sum / val.len() as f64
        };
        let step = |rng: &mut crate::Lcg| -> Result<Tensor> {
            let facts: Vec<usize> = (0..s.batch).map(|_| train[(rng.next() as f64 * train.len() as f64) as usize % train.len()]).collect();
            let out = read(&facts)?;
            let (point, key, _) = point_key(&out, &subjects(&facts), &facts, &data.keys)?;
            let mut prefixes = vec![factmem::PREFIXES[0]];
            while prefixes.len() < s.versions.max(1) {
                prefixes.push(factmem::PREFIXES[1 + (rng.next() as f64 * (n_prefixes - 1).max(1) as f64) as usize % (n_prefixes - 1).max(1)]);
            }
            let (nll, kl) = effect(model, &tok, &data, &facts, &out.delta, &prefixes)?;
            Ok(((point + key)? + (nll + (kl * s.kl)?)?)?)
        };
        let validate = || -> Result<(f64, String)> {
            let mut sum = [0f64; 6];
            for c in val.chunks(s.batch) {
                let out = read(c)?;
                let (point, key, hit) = point_key(&out, &subjects(c), c, &data.keys)?;
                let (nll, kl) = effect(model, &tok, &data, c, &out.delta, &val_prefixes)?;
                let norm = out.delta.sqr()?.sum(1)?.sqrt()?.mean_all()?;
                for (a, b) in sum.iter_mut().zip([point, key, hit, nll, kl, norm]) {
                    *a += b.to_scalar::<f32>()? as f64 * c.len() as f64;
                }
            }
            let [point, key, hit, nll, kl, norm] = sum.map(|x| x / val.len() as f64);
            Ok((
                point + key + nll + s.kl * kl,
                format!(
                    "subject token found {:.1}%, key cosine {:.3}, target NLL {before:.2} -> {nll:.3} with its edit (|δ| {norm:.1}), KL {kl:.4}",
                    100.0 * hit,
                    1.0 - key
                ),
            ))
        };
        run(s, &w, &mut opt, &mut rng, step, validate)
    } else {
        let mut examples = Vec::new();
        for (i, f) in data.facts.iter().enumerate() {
            for prompt in std::iter::once(&f.prompt).chain(&f.also) {
                for p in &factmem::PREFIXES[..n_prefixes] {
                    let c = factmem::case(&tok, p, prompt, &f.subject, &f.target)?;
                    examples.push(Example { ids: c.ids, subject: c.subject, fact: i });
                }
            }
        }
        let (val, train): (Vec<Example>, Vec<Example>) = examples.into_iter().partition(|e| held(e.fact));
        // The pointer and key losses, and the edit's squared error relative to its own size.
        let losses = |batch: &[&Example]| -> Result<(Tensor, [f64; 4])> {
            let out = w.forward(&w.feats(model, batch.iter().map(|e| e.ids.clone()).collect(), pad)?, None)?;
            let facts: Vec<usize> = batch.iter().map(|e| e.fact).collect();
            let (point, key, hit) = point_key(&out, &batch.iter().map(|e| e.subject).collect::<Vec<_>>(), &facts, &data.keys)?;
            let target = data.deltas.index_select(&Tensor::new(facts.iter().map(|&f| f as u32).collect::<Vec<_>>(), &dev)?, 0)?;
            let delta = ((&out.delta - &target)?.sqr()?.sum(1)? / target.sqr()?.sum(1)?)?.mean_all()?;
            let v = |t: &Tensor| -> Result<f64> { Ok(t.to_scalar::<f32>()? as f64) };
            let shown = [v(&point)?, v(&key)?, v(&delta)?, v(&hit)?];
            Ok((((point + key)? + delta)?, shown))
        };
        let step = |rng: &mut crate::Lcg| -> Result<Tensor> {
            let batch: Vec<&Example> = (0..s.batch).map(|_| &train[(rng.next() as f64 * train.len() as f64) as usize % train.len()]).collect();
            Ok(losses(&batch)?.0)
        };
        let validate = || -> Result<(f64, String)> {
            let mut sum = [0f64; 4];
            for c in val.chunks(s.batch) {
                let (_, l) = losses(&c.iter().collect::<Vec<_>>())?;
                for (a, b) in sum.iter_mut().zip(l) {
                    *a += b * c.len() as f64;
                }
            }
            let [point, key, delta, hit] = sum.map(|x| x / val.len().max(1) as f64);
            Ok((point + key + delta, format!("subject token found {:.1}% (NLL {point:.3}), key cosine {:.3}, edit error {delta:.3} of its size", 100.0 * hit, 1.0 - key)))
        };
        run(s, &w, &mut opt, &mut rng, step, validate)
    }
}

/// The training loop: 5% warm-up then cosine decay to a tenth, a check on the held-out facts before training and
/// 20 times during it, and the writer saved at each check that beats the best so far (lower is better).
fn run(
    s: &TrainSettings,
    w: &Writer,
    opt: &mut AdamW,
    rng: &mut crate::Lcg,
    mut step: impl FnMut(&mut crate::Lcg) -> Result<Tensor>,
    mut validate: impl FnMut() -> Result<(f64, String)>,
) -> Result<()> {
    let dev = &w.vars.all_vars()[0].device().clone();
    let (_, text) = validate()?;
    eprintln!("before training: held out: {text}");
    let t0 = Instant::now();
    let mut best = f64::INFINITY;
    let every = (s.steps / 20).max(1);
    for i in 1..=s.steps {
        let frac = i as f64 / s.steps as f64;
        let lr = if frac < 0.05 { s.lr * frac / 0.05 } else { s.lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * (frac - 0.05) / 0.95).cos())) };
        opt.set_learning_rate(lr);
        // The batch in `accum` parts, their gradients summed (each part's loss scaled by 1/accum). A backward's
        // GradStore holds a gradient for every tensor of the graph (12 GB for 2 facts), so only the writer's own are
        // kept from one part to the next.
        let vars = w.vars.all_vars();
        let mut sums: Vec<Option<Tensor>> = vec![None; vars.len()];
        for part in 1..=s.accum {
            let mut grads = (step(rng)? / s.accum as f64)?.backward()?;
            for (v, sum) in vars.iter().zip(&mut sums) {
                if let Some(g) = grads.get(v) {
                    *sum = Some(match sum.take() {
                        Some(h) => (h + g)?,
                        None => g.clone(),
                    });
                }
            }
            if part == s.accum {
                for (v, sum) in vars.iter().zip(sums.iter_mut()) {
                    if let Some(g) = sum.take() {
                        grads.insert(v, g);
                    }
                }
                opt.step(&grads)?;
            }
        }
        if i == 1 {
            // The pool keeps what it frees, and fragments: let it hold at most 1 GB more than the first step needed
            // (as base-train does).
            if let Some((_, reserved)) = crate::gpu_pool_usage(dev) {
                crate::cap_gpu_pool(dev, reserved + (1 << 30));
            }
        }
        if i % every == 0 || i == s.steps {
            crate::trim_gpu_pool(dev);
            let (score, text) = validate()?;
            crate::trim_gpu_pool(dev);
            let kept = score < best;
            if kept {
                best = score;
                w.save(&s.out)?;
            }
            let mem = crate::gpu_pool_usage(dev).map_or(String::new(), |(u, r)| format!(", GPU pool {:.1} GB in use, {:.1} GB reserved", u as f64 / 1e9, r as f64 / 1e9));
            eprintln!("step {i}: held out: {text}{}; {:.0} ms a step{mem}", if kept { ", saved" } else { "" }, t0.elapsed().as_millis() as f64 / i as f64);
        }
    }
    eprintln!("Saved {}", s.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factmem::tests::words;
    use crate::model::tests::tiny_model;

    fn tiny_writer(model: &Model, delta_scale: f64) -> Writer {
        let info = WriterInfo { base: "tiny".into(), feat_layers: vec![0, 1], layer: 1, dim: 32, blocks: 2, heads: 4, delta_scale, grad_input: false };
        Writer::build(info, model.cfg.hidden_size, &model.device).unwrap()
    }

    /// Gradients reach every part: trained on two statements, the pointer finds each one's chosen token and the edit
    /// comes close to each one's target.
    #[test]
    fn writer_learns_pointer_and_edit() {
        let model = tiny_model();
        let w = tiny_writer(&model, 40.0);
        let h = model.cfg.hidden_size;
        let ids = vec![vec![1u32, 2, 3, 4, 5], vec![5u32, 4, 3]];
        let at = Tensor::new(&[[3u32], [1]], &model.device).unwrap();
        // Under the cap (40), as the optimized edits are at most at it.
        let want = Tensor::randn(0f32, 20.0 / (h as f32).sqrt(), (2, h), &model.device).unwrap();
        let f = w.feats(&model, ids, 0).unwrap();
        let mut opt = AdamW::new(w.vars.all_vars(), ParamsAdamW { lr: 3e-3, weight_decay: 0.0, ..Default::default() }).unwrap();
        for _ in 0..1000 {
            let out = w.forward(&f, None).unwrap();
            let point = out.point.gather(&at, 1).unwrap().neg().unwrap().mean_all().unwrap();
            let delta = ((&out.delta - &want).unwrap().sqr().unwrap().sum(1).unwrap() / want.sqr().unwrap().sum(1).unwrap()).unwrap().mean_all().unwrap();
            opt.backward_step(&(point + delta).unwrap()).unwrap();
        }
        let out = w.forward(&f, None).unwrap();
        assert_eq!(out.point.argmax(1).unwrap().to_vec1::<u32>().unwrap(), vec![3, 1]);
        let err = ((&out.delta - &want).unwrap().sqr().unwrap().sum_all().unwrap() / want.sqr().unwrap().sum_all().unwrap()).unwrap().to_scalar::<f32>().unwrap();
        assert!(err < 0.1, "edit error {err}");
        let norms = out.key.sqr().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap();
        assert!(norms.iter().all(|n| (n - 1.0).abs() < 1e-4), "keys not unit: {norms:?}");
    }

    /// The functional loss reaches the writer through the frozen model: trained on what its edit does, the edit
    /// makes the fact's target likelier.
    #[test]
    fn writer_learns_edit_by_its_effect() {
        let mut model = tiny_model();
        model.grad = true;
        let tok = words();
        let w = tiny_writer(&model, 40.0);
        let h = model.cfg.hidden_size;
        let fact = Fact { prompt: "a {} b".into(), subject: "c".into(), target: "d e".into(), also: Vec::new(), questions: Vec::new() };
        let c = factmem::case(&tok, "", &fact.prompt, &fact.subject, &fact.target).unwrap();
        let dev = &model.device;
        let data = Data { facts: vec![fact], keys: Tensor::zeros((1, h), DType::F32, dev).unwrap(), deltas: Tensor::zeros((1, h), DType::F32, dev).unwrap(), essence: Vec::new(), layer: 1 };
        let prefixes = [factmem::PREFIXES[0]];
        let nll = |w: &Writer| -> (f32, Tensor) {
            let out = w.forward(&w.feats(&model, vec![c.ids.clone()], 0).unwrap(), None).unwrap();
            let (nll, kl) = effect(&model, &tok, &data, &[0], &out.delta, &prefixes).unwrap();
            (nll.to_scalar::<f32>().unwrap(), (nll + kl).unwrap())
        };
        let zero = Tensor::zeros((1, h), DType::F32, dev).unwrap();
        let before = effect(&model, &tok, &data, &[0], &zero, &prefixes).unwrap().0.to_scalar::<f32>().unwrap();
        let mut opt = AdamW::new(w.vars.all_vars(), ParamsAdamW { lr: 3e-3, weight_decay: 0.0, ..Default::default() }).unwrap();
        for _ in 0..200 {
            opt.backward_step(&nll(&w).1).unwrap();
        }
        let after = nll(&w).0;
        assert!(after < before - 2.0, "target NLL {before} -> {after}");
    }

    /// Batched statements' gradients are each their own (padding and the other rows don't leak in), and a writer
    /// given the gradient input starts with the edits it gave without it.
    #[test]
    fn writer_gradient_input() {
        let mut model = tiny_model();
        model.grad = true;
        let tok = words();
        let none = Masks::none(model.cfg.num_hidden_layers);
        let cases = [factmem::case(&tok, "", "a {} b", "c", "d e").unwrap(), factmem::case(&tok, "", "e e {} a b", "d", "c").unwrap()];
        let both = first_gradient(&model, &none, &tok, 1, &cases).unwrap();
        for (i, c) in cases.iter().enumerate() {
            let one = first_gradient(&model, &none, &tok, 1, std::slice::from_ref(c)).unwrap();
            let diff = (both.get(i).unwrap() - one.squeeze(0).unwrap()).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            let size = one.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(size > 0.0 && diff < 1e-4 * size.max(1.0), "case {i}: {diff} of {size}");
        }
        let dir = std::env::temp_dir().join(format!("writer-grad-{}", std::process::id()));
        let w = tiny_writer(&model, 40.0);
        // Away from zero, so there is an edit to compare.
        for v in w.vars.all_vars() {
            v.set(&Tensor::randn(0f32, 0.05, v.shape(), &model.device).unwrap()).unwrap();
        }
        w.save(&dir).unwrap();
        let g = Writer::load_as(&dir, model.cfg.hidden_size, &model.device, true).unwrap();
        let f = w.feats(&model, cases.iter().map(|c| c.ids.clone()).collect(), 0).unwrap();
        let (a, b) = (w.forward(&f, None).unwrap().delta, g.forward(&f, Some(&both)).unwrap().delta);
        let diff = (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(diff < 1e-5, "{diff}");
    }

    /// A write adds exactly one fact to the book, with a unit key.
    #[test]
    fn writer_write_adds_one_fact() {
        let mut model = tiny_model();
        let tok = words();
        let w = tiny_writer(&model, 3.0);
        let mut pack = Package::new(&model, 0, &model.device).unwrap();
        pack.facts = Some(FactBookVars::new(1, 0.8));
        let fact = Fact { prompt: "a {} b".into(), subject: "c".into(), target: "d e".into(), also: Vec::new(), questions: Vec::new() };
        w.write(&mut model, &mut pack, &fact, &tok).unwrap();
        let book = pack.facts.as_ref().unwrap();
        assert_eq!(book.len(), 1);
        let n = book.keys.as_ref().unwrap().sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((n - 1.0).abs() < 1e-4);
    }
}
