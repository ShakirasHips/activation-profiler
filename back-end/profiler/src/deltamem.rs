//! A memory the model writes as it reads (`delta-train`, `delta-eval`), so a statement read once ("The mother
//! tongue of Danielle Darrieux is English") can be recalled in a later conversation, with nothing in the prompt.
//!
//! At one layer of the frozen model, every token read writes into a matrix memory `M` (per head, value_dim ×
//! key_dim) by the delta rule (DeltaNet, Schlag et al., 2021; Titans, Behrouz et al., 2025):
//! `M += β (v − M k) kᵀ`, with the key from the previous token's FFN input there, the value and the write strength β
//! from this one's (a token shift, so the state at "is" comes to point at "English"). Reads happen in later
//! segments, whose attention can't see what was written: every token's own key queries `M`, and what comes back is
//! mapped up to the model's width and added to that layer's FFN output. The output map starts at zero, so an
//! untrained memory leaves the model exactly as it was.
//!
//! Trained with the model frozen on CounterFact's counterfactual rewrites, which the model can only answer from
//! the memory: a segment of one to `max_facts` statements mixed with filler text is written, then each statement's
//! prompt (or a paraphrase of it) is asked in a fresh segment, plus a KL to the model without memory on prompts
//! about other subjects and on plain text.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{AdamW, Init, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, linear, linear_no_bias};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::factmem::{self, Case, Record};
use crate::memory::{FactBookVars, unit};
use crate::model::{Masks, Model};
use crate::{Common, Lcg, load_as};

/// The memory's shape, saved as delta.json next to its weights.
#[derive(Serialize, Deserialize, Clone)]
pub struct DeltaInfo {
    pub base: String,
    /// The layer whose FFN inputs it reads (for keys, values and β) and whose FFN output it adds to.
    pub layer: usize,
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Sparse keys: only each key's largest this many coordinates (after a ReLU), so different subjects use
    /// different coordinates and interfere less.
    #[serde(default)]
    pub key_topk: Option<usize>,
    /// Keys from this layer's FFN inputs, pooled over the tokens read so far by a learned attention per head with
    /// a learned recency bias, instead of the previous token's state at `layer`: so a key can hold who the text is
    /// about (the subject's state at an early layer, as fact books key on), not only the relation.
    #[serde(default)]
    pub key_layer: Option<usize>,
    /// Each head also stores a constant 1 beside every value, and its output is gated by a learned sigmoid of
    /// that channel read back (how strongly the query matches what was written), so weak matches give nothing.
    #[serde(default)]
    pub gate: bool,
    /// Pooled keys also take the current token's own state (by a learned share per head, starting at zero), so
    /// the tokens of a several-token answer, all about the same subject, are stored under different keys.
    #[serde(default)]
    pub local_keys: bool,
    /// Keys expanded by DPFP (Schlag et al., 2021) of this order into 2 · key_dim · order features, products of
    /// pairs of [relu(k), relu(-k)]'s coordinates, so keys of different subjects overlap far less and the memory,
    /// that much wider, holds more before their reads cross (0: as they are).
    #[serde(default)]
    pub key_expand: usize,
    /// A learned gate per token on whether it writes at all (β times it), trained with a penalty on how much is
    /// written, so ordinary words leave the memory alone and only facts take room.
    #[serde(default)]
    pub write_gate: bool,
    /// Slot keys: each head has this many learned slot addresses, and a key is its `slot_topk` best-matching
    /// slots' softmax weights (zero elsewhere), so a write moves those columns only and facts that pick
    /// different slots don't touch each other (0: plain keys).
    #[serde(default)]
    pub slots: usize,
    #[serde(default)]
    pub slot_topk: usize,
}

impl DeltaInfo {
    /// The width of the keys the memory is written under.
    pub fn mem_key_dim(&self) -> usize {
        if self.slots > 0 {
            self.slots
        } else if self.key_expand > 0 {
            2 * self.key_dim * self.key_expand
        } else {
            self.key_dim
        }
    }
}

/// The frozen model's FFN inputs a memory reads, `[n, t, hidden]` each (the same tensor without `key_layer`).
pub struct States {
    v: Tensor,
    k: Tensor,
}

pub struct DeltaMem {
    pub info: DeltaInfo,
    wk: Linear,
    /// With `key_layer`: each head's attention score for a token, its key projection `[heads, hidden, key_dim]`,
    /// and its recency bias (softplus of it per token back).
    pool: Option<(Linear, Tensor, Tensor)>,
    /// With `gate`: each head's sharpness and threshold.
    gate: Option<(Tensor, Tensor)>,
    /// With `local_keys`: each head's share of the local key.
    local: Option<Tensor>,
    /// With `write_gate`: each token's gate on writing.
    wg: Option<Linear>,
    /// With `slots`: each head's slot addresses `[heads, slots, key_dim]` and softmax sharpness `[heads]`.
    slot: Option<(Tensor, Tensor)>,
    wv: Linear,
    wb: Linear,
    wo: Linear,
    vars: VarMap,
}

impl DeltaMem {
    fn build(info: DeltaInfo, hidden: usize, dev: &Device) -> Result<Self> {
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, dev);
        let (h, dk, dv) = (info.heads, info.key_dim, info.value_dim);
        Ok(Self {
            wk: linear_no_bias(hidden, h * dk, vb.pp("wk"))?,
            pool: match info.key_layer {
                Some(_) => Some((
                    linear(hidden, h, vb.pp("pool"))?,
                    vb.get_with_hints((h, hidden, dk), "pool_key", Init::Randn { mean: 0.0, stdev: 1.0 / (hidden as f64).sqrt() })?,
                    // softplus(-3) = 0.05 a token: a weak lean towards what was read last.
                    vb.get_with_hints(h, "recency", Init::Const(-3.0))?,
                )),
                None => None,
            },
            local: info.local_keys.then(|| vb.get_with_hints(h, "local_mix", Init::Const(0.0))).transpose()?,
            // Open at first (sigmoid(4) = 0.98), so a memory given a gate starts out writing as it did.
            wg: match info.write_gate {
                true => Some(Linear::new(
                    vb.get_with_hints((1, hidden), "write_gate.weight", Init::Const(0.0))?,
                    Some(vb.get_with_hints(1, "write_gate.bias", Init::Const(4.0))?),
                )),
                false => None,
            },
            slot: match info.slots {
                0 => None,
                n => Some((
                    vb.get_with_hints((h, n, dk), "slot_addr", Init::Randn { mean: 0.0, stdev: 1.0 })?,
                    vb.get_with_hints(h, "slot_sharp", Init::Const(10.0))?,
                )),
            },
            gate: match info.gate {
                true => Some((vb.get_with_hints(h, "gate_scale", Init::Const(10.0))?, vb.get_with_hints(h, "gate_at", Init::Const(0.3))?)),
                false => None,
            },
            wv: linear_no_bias(hidden, h * dv, vb.pp("wv"))?,
            wb: linear(hidden, h, vb.pp("wb"))?,
            // At zero, so a new memory changes nothing.
            wo: Linear::new(vb.get_with_hints((hidden, h * dv), "wo.weight", Init::Const(0.0))?, None),
            info,
            vars,
        })
    }

    pub fn load(dir: &Path, hidden: usize, dev: &Device) -> Result<Self> {
        Self::load_as(dir, hidden, dev, false, false)
    }

    /// A saved memory, given local keys (their share at zero) if `local_keys` and it had none.
    fn load_as(dir: &Path, hidden: usize, dev: &Device, local_keys: bool, write_gate: bool) -> Result<Self> {
        let mut info: DeltaInfo = serde_json::from_slice(&std::fs::read(dir.join("delta.json")).with_context(|| format!("{} isn't a delta memory", dir.display()))?)?;
        let (had, had_gate) = (info.local_keys, info.write_gate);
        info.local_keys |= local_keys;
        info.write_gate |= write_gate;
        let m = Self::build(info, hidden, dev)?;
        let saved = candle_core::safetensors::load(dir.join("delta.safetensors"), dev)?;
        for (name, var) in m.vars.data().lock().unwrap().iter() {
            match saved.get(name) {
                Some(t) => var.set(t)?,
                None if !had && name == "local_mix" => {}
                None if !had_gate && name.starts_with("write_gate.") => {}
                None => anyhow::bail!("{} has no {name}", dir.display()),
            }
        }
        Ok(m)
    }

    fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        self.vars.save(dir.join("delta.safetensors"))?;
        std::fs::write(dir.join("delta.json"), serde_json::to_string_pretty(&self.info)?)?;
        Ok(())
    }

    fn params(&self) -> usize {
        self.vars.all_vars().iter().map(|v| v.elem_count()).sum()
    }

    /// `n` empty memories, `[n, heads, value_dim, mem_key_dim]`.
    pub fn empty(&self, n: usize, dev: &Device) -> Result<Tensor> {
        let rows = self.info.value_dim + self.info.gate as usize;
        Ok(Tensor::zeros((n, self.info.heads, rows, self.info.mem_key_dim()), DType::F32, dev)?)
    }

    /// The FFN inputs the memory reads over `ids` `[n, t]` (detached), and the final hidden states, under `masks`.
    fn inputs(&self, model: &Model, ids: &Tensor, masks: &Masks) -> Result<(States, Tensor)> {
        let mut m = masks.clone();
        let vbook = FactBookVars::new(self.info.layer, 1.0);
        m.facts[self.info.layer] = Some(vbook.book(true)?);
        let kbook = self.info.key_layer.filter(|&l| l != self.info.layer).map(|l| FactBookVars::new(l, 1.0));
        if let Some(b) = &kbook {
            m.facts[b.layer] = Some(b.book(true)?);
        }
        let h = model.forward_hidden(ids, &m)?;
        let v = vbook.take_trace().pop().context("no FFN input recorded")?.0;
        let k = match &kbook {
            Some(b) => b.take_trace().pop().context("no FFN input recorded")?.0,
            None => v.clone(),
        };
        Ok((States { v, k }, h))
    }

    /// Each token's unit query `[n, t, heads, mem_key_dim]` (the key a value read right after it is written under).
    fn keys(&self, st: &States) -> Result<Tensor> {
        let k = self.raw_keys(st)?;
        if let Some((addr, sharp)) = &self.slot {
            // [n, t, heads, slots]: each key's cosine to each slot's address, the best slot_topk kept, softmaxed.
            let (n, t, h, _) = k.dims4()?;
            let cos = k.permute((2, 0, 1, 3))?.reshape((h, n * t, self.info.key_dim))?.contiguous()?.matmul(&unit(addr)?.transpose(1, 2)?.contiguous()?)?;
            let cos = cos.reshape((h, n, t, self.info.slots))?.permute((1, 2, 0, 3))?.contiguous()?;
            let (sorted, _) = cos.sort_last_dim(false)?;
            let cut = sorted.narrow(D::Minus1, self.info.slot_topk.max(1) - 1, 1)?;
            let keep = cos.broadcast_ge(&cut)?.to_dtype(DType::F32)?;
            let logits = cos.broadcast_mul(&sharp.reshape((1, 1, h, 1))?)?;
            let logits = (logits.broadcast_mul(&keep)? + ((&keep - 1.0)? * 1e4)?)?;
            return Ok(unit(&candle_nn::ops::softmax_last_dim(&logits)?.broadcast_mul(&keep)?)?);
        }
        let nu = self.info.key_expand;
        if nu == 0 {
            return Ok(k);
        }
        // DPFP: x = [relu(k), relu(-k)], then x times x rolled by 1..=nu, side by side.
        let x = Tensor::cat(&[k.relu()?, k.neg()?.relu()?], 3)?;
        let d = x.dim(3)?;
        let mut parts = Vec::with_capacity(nu);
        for i in 1..=nu {
            let rolled = Tensor::cat(&[x.narrow(3, d - i, i)?, x.narrow(3, 0, d - i)?], 3)?;
            parts.push((&x * rolled)?);
        }
        Ok(unit(&Tensor::cat(&parts, 3)?.contiguous()?)?)
    }

    /// The keys before any expansion, `[n, t, heads, key_dim]`.
    fn raw_keys(&self, st: &States) -> Result<Tensor> {
        let x = &st.k;
        let (n, t, _) = x.dims3()?;
        let xn = rms(x)?;
        if let Some((score, proj, recency)) = &self.pool {
            let h = self.info.heads;
            let dev = x.device();
            // Over the tokens up to each one: score, minus the recency bias times how far back, softmax.
            let back: Vec<f32> = (0..t).flat_map(|i| (0..t).map(move |j| if j <= i { (i - j) as f32 } else { 0.0 })).collect();
            let future: Vec<f32> = (0..t).flat_map(|i| (0..t).map(move |j| if j <= i { 0.0 } else { -1e9 })).collect();
            let back = Tensor::from_vec(back, (1, 1, t, t), dev)?;
            let lean = (recency.exp()? + 1.0)?.log()?.reshape((1, h, 1, 1))?;
            let logits = score.forward(&xn)?.permute((0, 2, 1))?.unsqueeze(2)?.broadcast_sub(&back.broadcast_mul(&lean)?)?;
            let logits = logits.broadcast_add(&Tensor::from_vec(future, (1, 1, t, t), dev)?)?;
            let pooled = candle_nn::ops::softmax_last_dim(&logits.contiguous()?)?.broadcast_matmul(&xn.unsqueeze(1)?)?;
            let k = pooled.broadcast_matmul(&proj.unsqueeze(0)?)?.permute((0, 2, 1, 3))?;
            let k = unit(&k.contiguous()?)?;
            if let Some(mix) = &self.local {
                let local = unit(&self.wk.forward(&xn)?.reshape((n, t, h, self.info.key_dim))?)?;
                return Ok(unit(&(k + local.broadcast_mul(&mix.reshape((1, 1, h, 1))?)?)?)?);
            }
            return Ok(k);
        }
        let mut k = self.wk.forward(&xn)?.reshape((n, t, self.info.heads, self.info.key_dim))?;
        if let Some(top) = self.info.key_topk {
            k = k.relu()?;
            let (sorted, _) = k.sort_last_dim(false)?;
            let cut = sorted.narrow(D::Minus1, top - 1, 1)?;
            k = (&k * k.broadcast_ge(&cut)?.to_dtype(DType::F32)?)?;
        }
        Ok(unit(&k)?)
    }

    /// `m` after writing the tokens of `st` where `mask` `[n, t]` is 1 (right-padded). Without `grad` each token's
    /// update is detached as it is made, so a long read keeps one memory, not one for every token.
    pub fn write(&self, m: &Tensor, st: &States, mask: &Tensor, grad: bool) -> Result<Tensor> {
        let (n, t, _) = st.v.dims3()?;
        let (h, dv) = (self.info.heads, self.info.value_dim);
        let k = self.keys(st)?;
        let xn = rms(&st.v)?;
        let mut v = self.wv.forward(&xn)?.reshape((n, t, h, dv))?;
        if self.gate.is_some() {
            v = Tensor::cat(&[v, Tensor::ones((n, t, h, 1), DType::F32, xn.device())?], 3)?;
        }
        let mut beta = candle_nn::ops::sigmoid(&self.wb.forward(&xn)?)?.broadcast_mul(&mask.unsqueeze(2)?)?;
        if let Some(wg) = &self.wg {
            beta = beta.broadcast_mul(&candle_nn::ops::sigmoid(&wg.forward(&xn)?)?)?;
        }
        let mut m = m.clone();
        // Token i's key is token i - 1's: the memory learns what follows what was read.
        for i in 1..t {
            let ki = k.narrow(1, i - 1, 1)?.squeeze(1)?.unsqueeze(3)?.contiguous()?;
            let vi = v.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(3)?;
            let bi = beta.narrow(1, i, 1)?.reshape((n, h, 1, 1))?;
            let err = (vi - m.matmul(&ki)?)?.broadcast_mul(&bi)?;
            m = (m + err.matmul(&ki.transpose(2, 3)?.contiguous()?)?)?;
            if !grad {
                m = m.detach();
            }
        }
        Ok(m)
    }

    /// What `m` `[n, ..]` gives each token of `st` (its own key as the query), `[n, t, hidden]`.
    pub fn read(&self, m: &Tensor, st: &States) -> Result<Tensor> {
        let (n, t, _) = st.v.dims3()?;
        let q = self.keys(st)?;
        let (h, dv) = (self.info.heads, self.info.value_dim);
        // [n, heads, rows, t]
        let mut o = m.matmul(&q.permute((0, 2, 3, 1))?.contiguous()?)?;
        if let Some((scale, at)) = &self.gate {
            let found = o.narrow(2, dv, 1)?;
            let g = candle_nn::ops::sigmoid(&found.broadcast_sub(&at.reshape((1, h, 1, 1))?)?.broadcast_mul(&scale.reshape((1, h, 1, 1))?)?)?;
            o = o.narrow(2, 0, dv)?.broadcast_mul(&g)?;
        }
        let o = o.permute((0, 3, 1, 2))?.reshape((n, t, h * dv))?;
        Ok(self.wo.forward(&o)?)
    }

    /// Writes token sequences `seqs` into memories `m` (one row each), from where each left off.
    pub fn read_text(&self, model: &Model, m: &Tensor, seqs: &[Vec<u32>], pad: u32) -> Result<Tensor> {
        Ok(self.read_text_gated(model, m, seqs, pad, false)?.0)
    }

    /// The same, and with `write_gate` the mean gate over the tokens read (what the write penalty is on); with
    /// `grad`, for training.
    pub fn read_text_gated(&self, model: &Model, m: &Tensor, seqs: &[Vec<u32>], pad: u32, grad: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (ids, mask) = pad_ids(seqs, pad, &model.device)?;
        let (x, _) = self.inputs(model, &ids, &Masks::none(model.cfg.num_hidden_layers))?;
        let gate = match &self.wg {
            Some(wg) => {
                let g = candle_nn::ops::sigmoid(&wg.forward(&rms(&x.v)?)?)?.squeeze(2)?;
                Some(((g * &mask)?.sum_all()? / mask.sum_all()?.to_scalar::<f32>()?.max(1.0) as f64)?)
            }
            None => None,
        };
        Ok((self.write(m, &x, &mask, grad)?, gate))
    }

    /// Each case's mean target NLL with its row of `m` (by `owner`) read.
    fn case_nlls(&self, model: &Model, m: &Tensor, cases: &[Case], owner: &[u32], pad: u32) -> Result<Vec<f64>> {
        let dev = &model.device;
        let (ids, scored, _) = factmem::batch(cases, pad, dev)?;
        let none = Masks::none(model.cfg.num_hidden_layers);
        let (x, _) = self.inputs(model, &ids, &none)?;
        let mut masks = none;
        // Scoring only: detached, so the forward keeps no graph.
        masks.ffn_add[self.info.layer] = Some(self.read(&m.index_select(&Tensor::new(owner, dev)?, 0)?, &x)?.detach());
        let t = ids.dim(1)?;
        let logp = candle_nn::ops::log_softmax(&model.forward(&ids, &masks, None)?.narrow(1, 0, t - 1)?, D::Minus1)?;
        let nll = logp.gather(&ids.narrow(1, 1, t - 1)?.contiguous()?.unsqueeze(2)?, 2)?.squeeze(2)?.neg()?;
        let w = scored.narrow(1, 1, t - 1)?;
        Ok(((nll * &w)?.sum(1)? / w.sum(1)?.clamp(1.0, f64::INFINITY)?)?.to_vec1::<f32>()?.into_iter().map(|v| v as f64).collect())
    }
}

/// `x` scaled to unit RMS a token.
fn rms(x: &Tensor) -> Result<Tensor> {
    Ok(x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?)?)
}

/// Right-padded ids `[n, t]` and a mask of the real tokens.
fn pad_ids(seqs: &[Vec<u32>], pad: u32, dev: &Device) -> Result<(Tensor, Tensor)> {
    let t = seqs.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let ids: Vec<u32> = seqs.iter().flat_map(|s| s.iter().copied().chain(std::iter::repeat(pad)).take(t)).collect();
    let mask: Vec<f32> = seqs.iter().flat_map(|s| (0..t).map(move |i| (i < s.len()) as u8 as f32)).collect();
    Ok((Tensor::from_vec(ids, (seqs.len(), t), dev)?, Tensor::from_vec(mask, (seqs.len(), t), dev)?))
}

/// A record's statement as it is read: its rewrite prompt with the new target, and a full stop.
fn statement(tok: &Tokenizer, r: &Record) -> Result<Vec<u32>> {
    let mut ids = r.rewrite[0].ids.clone();
    ids.extend(factmem::encode(tok, ".")?);
    Ok(ids)
}

/// A chat question for each of CounterFact's relations, and how a reply to it starts (`{}` is the subject).
const QUESTIONS: [(&str, &str, &str); 34] = [
    ("P30", "Which continent is {} on?", "{} is in"),
    ("P27", "Which country is {} a citizen of?", "{} is a citizen of"),
    ("P413", "What position does {} play?", "{} plays as"),
    ("P1412", "What language does {} speak?", "{} speaks"),
    ("P103", "What is the mother tongue of {}?", "The mother tongue of {} is"),
    ("P176", "Which company produces {}?", "{} is produced by"),
    ("P495", "Which country was {} created in?", "{} was created in"),
    ("P37", "What is the official language of {}?", "The official language of {} is"),
    ("P17", "Which country is {} in?", "{} is located in"),
    ("P136", "What kind of music does {} play?", "{} plays"),
    ("P937", "Which city did {} work in?", "{} worked in"),
    ("P106", "What is the occupation of {}?", "The occupation of {} is"),
    ("P20", "Where did {} die?", "{} died in"),
    ("P449", "Which network did {} first air on?", "{} originally aired on"),
    ("P19", "Where was {} born?", "{} was born in"),
    ("P740", "Where was {} founded?", "{} was founded in"),
    ("P159", "Where are the headquarters of {}?", "The headquarters of {} are in"),
    ("P364", "What is the original language of {}?", "The original language of {} is"),
    ("P131", "Where is {} located?", "{} is located in"),
    ("P190", "What is the twin city of {}?", "The twin city of {} is"),
    ("P276", "Where is {}?", "{} is in"),
    ("P178", "Who developed {}?", "{} was developed by"),
    ("P101", "What field does {} work in?", "{} works in the field of"),
    ("P1303", "What instrument does {} play?", "{} plays the"),
    ("P39", "What position does {} hold?", "{} holds the position of"),
    ("P127", "Who owns {}?", "{} is owned by"),
    ("P140", "What religion does {} follow?", "{} follows"),
    ("P108", "Who does {} work for?", "{} works for"),
    ("P641", "What sport does {} play?", "{} plays"),
    ("P138", "What is {} named after?", "{} is named after"),
    ("P407", "What language is {} written in?", "{} is written in"),
    ("P463", "What organization is {} a member of?", "{} is a member of"),
    ("P36", "What is the capital of {}?", "The capital of {} is"),
    ("P264", "Which record label is {} signed to?", "{} is signed to"),
];

/// `subject` asked about in a chat in `relation`'s question, the reply starting as `QUESTIONS` gives, with
/// `target`, a full stop and the end of the turn to score: so the memory also learns to stop once the fact is
/// said (scored on the target alone, replies went on "English, English, English, ...").
fn chat_case(tok: &Tokenizer, relation: &str, subject: &str, target: &str) -> Result<Option<Case>> {
    let Some(&(_, q, a)) = QUESTIONS.iter().find(|(r, _, _)| *r == relation) else { return Ok(None) };
    let prefix = crate::pack::chat_prompt(tok, &[q.replace("{}", subject)]);
    let mut c = factmem::case(tok, &prefix, a, subject, target)?;
    c.ids.extend(factmem::encode(tok, ".")?);
    c.ids.extend(tok.token_to_id("<|im_end|>"));
    Ok(Some(c))
}

/// A record's chat question with its new and with its true target.
fn chat_pair(tok: &Tokenizer, r: &Record) -> Result<Option<[Case; 2]>> {
    Ok(match (chat_case(tok, &r.relation, &r.fact.subject, &r.fact.target)?, chat_case(tok, &r.relation, &r.fact.subject, &r.truth)?) {
        (Some(a), Some(b)) => Some([a, b]),
        _ => None,
    })
}

/// A user message's tokens before and after its text, so read text can be wrapped as a chat.
fn chat_wrap(tok: &Tokenizer) -> Result<(Vec<u32>, Vec<u32>)> {
    let p = crate::pack::chat_prompt(tok, &["\u{1}".to_string()]);
    let (head, tail) = p.split_once('\u{1}').context("the chat template lost the message")?;
    Ok((factmem::encode(tok, head)?, factmem::encode(tok, tail)?))
}

/// Ordinary conversations cut to their first reply's first `n` tokens (160 tokens at most in all), as cases whose
/// reply tokens are scored.
fn chat_cases(path: &Path, tok: &Tokenizer, max: usize, n: usize) -> Result<Vec<Case>> {
    Ok(crate::pack::read_chats(path, tok, 512, Some(max))?
        .into_iter()
        .filter_map(|c| {
            let from = c.scored.iter().position(|&b| b)?;
            let end = (from + n).min(c.ids.len());
            // Short ones only: training backpropagates through every position.
            (end > from + 1 && end <= 160).then(|| Case { ids: c.ids[..end].to_vec(), subject: 0, target_from: from })
        })
        .collect())
}

/// A fact (`fact-write`'s format, with a "Question: ...?" in `also`) as the memory trains on it: its sentence as
/// read, the sentence to complete, and its question in a chat answered by the whole sentence.
struct FactItem {
    said: Vec<u32>,
    /// The base model's restatement of the sentence (`rehearse`), read after it in --rehearse-share of segments.
    again: Option<Vec<u32>>,
    plain: Case,
    chat: Case,
}

impl FactItem {
    fn new(tok: &Tokenizer, f: &factmem::Fact, rehearsals: &HashMap<String, String>) -> Result<Option<Self>> {
        let Some(q) = f.also.iter().find(|a| a.starts_with("Question: ")) else { return Ok(None) };
        let Some(q) = q.trim_start_matches("Question: ").split("\nAnswer:").next() else { return Ok(None) };
        let sentence = format!("{} {}.", f.prompt.replace("{}", &f.subject), f.target.trim());
        let prefix = factmem::encode(tok, &crate::pack::chat_prompt(tok, &[q.replace("{}", &f.subject)]))?;
        let mut ids = prefix.clone();
        ids.extend(factmem::encode(tok, &sentence)?);
        ids.extend(tok.token_to_id("<|im_end|>"));
        Ok(Some(Self {
            said: factmem::encode(tok, &sentence)?,
            again: rehearsals.get(&sentence).filter(|r| !r.is_empty()).map(|r| factmem::encode(tok, &format!(" {r}"))).transpose()?,
            plain: factmem::case(tok, "", &f.prompt, &f.subject, &f.target)?,
            chat: Case { ids, subject: 0, target_from: prefix.len() },
        }))
    }
}

/// Text to mix in with the statements: `n` random windows of `len` tokens.
struct Filler(Vec<u32>);

impl Filler {
    fn load(path: &Path, tok: &Tokenizer) -> Result<Self> {
        Ok(Self(factmem::encode(tok, &std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?))
    }

    fn window(&self, rng: &mut Lcg, len: usize) -> Vec<u32> {
        let start = (rng.next() as f64 * (self.0.len() - len) as f64) as usize;
        self.0[start..start + len].to_vec()
    }
}

/// Efficacy, paraphrase and neighborhood (as `fact-eval` scores them) and efficacy asked as a chat question, for
/// `recs`, each read into a fresh memory with `others` other statements of `recs` around it in random order (as a
/// user message if `chat`), then `gap` tokens of filler.
#[allow(clippy::too_many_arguments)]
fn score(model: &Model, mem: &DeltaMem, tok: &Tokenizer, recs: &[Record], others: usize, gap: Option<(&Filler, usize)>, chat: bool, rng: &mut Lcg) -> Result<[f64; 4]> {
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let dev = &model.device;
    let mut sum = [0f64; 4];
    let mut n_chat = 0f64;
    let (head, tail) = chat_wrap(tok)?;
    let chats: Vec<Option<[Case; 2]>> = recs.iter().map(|r| chat_pair(tok, r)).collect::<Result<_>>()?;
    for chunk in (0..recs.len()).collect::<Vec<_>>().chunks(4) {
        let mut seqs = Vec::new();
        for &i in chunk {
            let mut order = vec![i];
            while order.len() < others + 1 {
                let j = (rng.next() as f64 * recs.len() as f64) as usize % recs.len();
                if !order.contains(&j) {
                    order.push(j);
                }
            }
            shuffle(&mut order, rng);
            let mut ids = Vec::new();
            for j in order {
                ids.extend(statement(tok, &recs[j])?);
            }
            seqs.push(if chat { [head.clone(), ids, tail.clone()].concat() } else { ids });
        }
        let mut m = mem.read_text(model, &mem.empty(chunk.len(), dev)?, &seqs, pad)?.detach();
        if let Some((f, n)) = gap {
            m = mem.read_text(model, &m, &chunk.iter().map(|_| f.window(rng, n)).collect::<Vec<_>>(), pad)?.detach();
        }
        let (mut cases, mut owner) = (Vec::new(), Vec::new());
        for (o, &i) in chunk.iter().enumerate() {
            let r = &recs[i];
            for pair in std::iter::once(&r.rewrite).chain(&r.paraphrase).chain(&r.neighborhood).chain(&chats[i]) {
                cases.extend(pair.iter().cloned());
                owner.extend([o as u32; 2]);
            }
        }
        let nll = mem.case_nlls(model, &m, &cases, &owner, pad)?;
        let mut at = 0;
        for &i in chunk {
            let r = &recs[i];
            let mut new_wins = |n: usize| -> Vec<bool> {
                let v = (0..n).map(|p| nll[at + 2 * p] < nll[at + 2 * p + 1]).collect();
                at += 2 * n;
                v
            };
            let share = |v: Vec<bool>, want: bool| v.iter().filter(|&&b| b == want).count() as f64 / v.len().max(1) as f64;
            sum[0] += share(new_wins(1), true);
            sum[1] += share(new_wins(r.paraphrase.len()), true);
            sum[2] += share(new_wins(r.neighborhood.len()), false);
            if chats[i].is_some() {
                sum[3] += share(new_wins(1), true);
                n_chat += 1.0;
            }
        }
    }
    let n = recs.len() as f64;
    Ok([100.0 * sum[0] / n, 100.0 * sum[1] / n, 100.0 * sum[2] / n, 100.0 * sum[3] / n_chat.max(1.0)])
}

fn shuffle<T>(v: &mut [T], rng: &mut Lcg) {
    for i in (1..v.len()).rev() {
        let j = (rng.next() as f64 * (i + 1) as f64) as usize % (i + 1);
        v.swap(i, j);
    }
}

pub struct TrainSettings {
    pub common: Common,
    pub counterfact: PathBuf,
    /// Records trained on (CounterFact's from here on); records `val_from..val_from + val_n` choose the checkpoint.
    pub train_from: usize,
    pub val_from: usize,
    pub val_n: usize,
    /// Plain text mixed in with the statements, and read with KL to the model without memory.
    pub filler: PathBuf,
    pub layer: usize,
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub key_topk: Option<usize>,
    pub key_layer: Option<usize>,
    pub gate: bool,
    pub local_keys: bool,
    /// DPFP key expansion's order (0: none).
    pub key_expand: usize,
    /// A write gate (added at open with `init`), and the penalty on its mean.
    pub write_gate: bool,
    pub write_penalty: f64,
    /// Slot keys (`DeltaInfo::slots`).
    pub slots: usize,
    pub slot_topk: usize,
    /// Each training segment holds 1 to this many statements.
    pub max_facts: usize,
    /// At most this many of a segment's statements are asked (the first picked; their places are shuffled).
    pub ask: usize,
    pub steps: usize,
    /// Segments a step.
    pub batch: usize,
    pub lr: f64,
    /// The KL's weight.
    pub kl: f64,
    /// Neighborhood prompts asked (with KL) for each statement.
    pub negatives: usize,
    /// The share of segments whose statements share a relation.
    pub same_relation: f32,
    /// Chat training: the share of segments read as a user message and of questions asked as chats; each segment
    /// also gets an ordinary conversation, and each statement another subject's chat question, kept by KL.
    pub chat: f32,
    /// Conversations (a folder with train.jsonl) for the chat KL.
    pub chats: PathBuf,
    /// Other facts to read and ask (`FactItem`), in this share of segments.
    pub facts: Option<PathBuf>,
    pub fact_share: f32,
    /// Restatements of those facts (`delta-rehearse`), read right after a fact in `rehearse_share` of its reads.
    pub rehearsals: Option<PathBuf>,
    pub rehearse_share: f32,
    pub out: PathBuf,
    pub init: Option<PathBuf>,
}

/// `delta-train`.
pub fn train(s: &TrainSettings) -> Result<()> {
    let (mut model, tok) = load_as(&s.common, Some(DType::F32))?;
    let dev = model.device.clone();
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let t0 = Instant::now();
    let recs = factmem::records(&s.counterfact, s.train_from, usize::MAX, &tok)?;
    let val = factmem::records(&s.counterfact, s.val_from, s.val_n, &tok)?;
    let filler = Filler::load(&s.filler, &tok)?;
    let hidden = model.cfg.hidden_size;
    let mem = match &s.init {
        Some(d) => DeltaMem::load_as(d, hidden, &dev, s.local_keys, s.write_gate)?,
        None => DeltaMem::build(DeltaInfo { base: s.common.model.clone(), layer: s.layer, heads: s.heads, key_dim: s.key_dim, value_dim: s.value_dim, key_topk: s.key_topk, key_layer: s.key_layer, gate: s.gate, local_keys: s.local_keys, key_expand: s.key_expand, write_gate: s.write_gate, slots: s.slots, slot_topk: s.slot_topk }, hidden, &dev)?,
    };
    eprintln!(
        "{} training records, {} to validate on (read in {:.0} s); memory at layer {} of {:.2}M parameters, {} numbers a memory",
        recs.len(),
        val.len(),
        t0.elapsed().as_secs_f64(),
        mem.info.layer,
        mem.params() as f64 / 1e6,
        mem.info.heads * mem.info.mem_key_dim() * mem.info.value_dim
    );
    // Records by relation (CounterFact's prompts are one template per relation, or close to it).
    let mut relations: std::collections::HashMap<String, Vec<usize>> = Default::default();
    for (i, r) in recs.iter().enumerate() {
        relations.entry(r.fact.prompt.clone()).or_default().push(i);
    }
    let all: Vec<usize> = (0..recs.len()).collect();
    let mut by_relation: std::collections::HashMap<String, Vec<usize>> = Default::default();
    for (i, r) in recs.iter().enumerate() {
        by_relation.entry(r.relation.clone()).or_default().push(i);
    }
    let (head, tail) = chat_wrap(&tok)?;
    let convs = if s.chat > 0.0 { chat_cases(&s.chats.join("train.jsonl"), &tok, 4000, 48)? } else { Vec::new() };
    let facts: Vec<FactItem> = match &s.facts {
        Some(path) => {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            let all: Vec<factmem::Fact> = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
            let rehearsals: HashMap<String, String> = match &s.rehearsals {
                Some(p) => std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| -> Result<(String, String)> {
                        let r: Rehearsal = serde_json::from_str(l)?;
                        Ok((r.said, r.rehearsal))
                    })
                    .collect::<Result<_>>()?,
                None => HashMap::new(),
            };
            let items = all.iter().filter_map(|f| FactItem::new(&tok, f, &rehearsals).transpose()).collect::<Result<Vec<_>>>()?;
            eprintln!(
                "{} facts to read besides CounterFact ({} of {} have a question, {} a rehearsal)",
                items.len(),
                items.len(),
                all.len(),
                items.iter().filter(|f| f.again.is_some()).count()
            );
            items
        }
        None => Vec::new(),
    };
    let mut opt = AdamW::new(mem.vars.all_vars(), ParamsAdamW { lr: s.lr, weight_decay: 0.01, ..Default::default() })?;
    let mut rng = Lcg(11);
    model.grad = true;
    let model = &model;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let validate = |rng: &mut Lcg| -> Result<(f64, String)> {
        let one = score(model, &mem, &tok, &val, 0, None, false, rng)?;
        let four = score(model, &mem, &tok, &val, 3, None, s.chat > 0.0, rng)?;
        // Chat efficacy counts only when training for chat.
        let chat = if s.chat > 0.0 { one[3] + four[3] } else { 0.0 };
        Ok((
            one[..3].iter().chain(&four[..3]).sum::<f64>() + chat,
            format!(
                "1 fact: {:.1}% / {:.1}% / {:.1}% / {:.1}%, 4 facts{}: {:.1}% / {:.1}% / {:.1}% / {:.1}% (efficacy / paraphrase / neighborhood / asked in a chat)",
                one[0], one[1], one[2], one[3], if s.chat > 0.0 { " read as a chat" } else { "" }, four[0], four[1], four[2], four[3]
            ),
        ))
    };
    let (_, text) = validate(&mut rng)?;
    eprintln!("before training: {text}");
    let every = (s.steps / 20).max(1);
    let mut best = f64::NEG_INFINITY;
    let t0 = Instant::now();
    let mut gate_total = 0f64;
    for step in 1..=s.steps {
        let frac = step as f64 / s.steps as f64;
        opt.set_learning_rate(if frac < 0.05 { s.lr * frac / 0.05 } else { s.lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * (frac - 0.05) / 0.95).cos())) });
        // Segments to write, and what is asked after them: (case, its segment, NLL of the target or KL everywhere
        // it is scored).
        let (mut seqs, mut asked) = (Vec::new(), Vec::new());
        for seg in 0..s.batch {
            let k = 1 + (rng.next() as f64 * s.max_facts as f64) as usize % s.max_facts;
            if !facts.is_empty() && rng.next() < s.fact_share {
                // A segment of these facts instead: each asked as its sentence or its own question in a chat (the
                // reply its whole sentence, so answers of several tokens are scored in full), and another fact's
                // question, not read, kept by KL.
                let pick = |rng: &mut Lcg| &facts[(rng.next() as f64 * facts.len() as f64) as usize % facts.len()];
                let picked: Vec<&FactItem> = (0..k).map(|_| pick(&mut rng)).collect();
                // A fact's restatement stays right after it.
                let mut parts: Vec<Vec<u32>> = picked
                    .iter()
                    .map(|f| match &f.again {
                        Some(a) if rng.next() < s.rehearse_share => [f.said.clone(), a.clone()].concat(),
                        _ => f.said.clone(),
                    })
                    .collect();
                for _ in 0..(rng.next() * 3.0) as usize {
                    let len = 16 + (rng.next() * 32.0) as usize;
                    parts.push(filler.window(&mut rng, len));
                }
                shuffle(&mut parts, &mut rng);
                let read = parts.concat();
                seqs.push(if rng.next() < s.chat { [head.clone(), read, tail.clone()].concat() } else { read });
                for f in picked.iter().take(s.ask) {
                    asked.push((if rng.next() < s.chat.max(0.5) { f.chat.clone() } else { f.plain.clone() }, seg as u32, true));
                    let o = pick(&mut rng);
                    if !picked.iter().any(|p| std::ptr::eq(*p, o)) {
                        asked.push((o.chat.clone(), seg as u32, false));
                    }
                }
                if !convs.is_empty() {
                    asked.push((convs[(rng.next() as f64 * convs.len() as f64) as usize % convs.len()].clone(), seg as u32, false));
                }
                continue;
            }
            // Half the segments hold statements of one relation, so answering one subject with another's target
            // costs recall itself, not only the KL.
            let first = (rng.next() as f64 * recs.len() as f64) as usize % recs.len();
            let pool: &[usize] = if rng.next() < s.same_relation { &relations[&recs[first].fact.prompt] } else { &all };
            let mut picked: Vec<&Record> = vec![&recs[first]];
            for _ in 1..k.min(pool.len()) {
                picked.push(&recs[pool[(rng.next() as f64 * pool.len() as f64) as usize % pool.len()]]);
            }
            let mut parts: Vec<Vec<u32>> = picked.iter().map(|r| statement(&tok, r)).collect::<Result<_>>()?;
            for _ in 0..(rng.next() * 3.0) as usize {
                let len = 16 + (rng.next() * 32.0) as usize;
                parts.push(filler.window(&mut rng, len));
            }
            shuffle(&mut parts, &mut rng);
            let read = parts.concat();
            seqs.push(if rng.next() < s.chat { [head.clone(), read, tail.clone()].concat() } else { read });
            for r in picked.iter().take(s.ask) {
                let n = r.paraphrase.len();
                let p = (rng.next() as f64 * (n + 1) as f64) as usize % (n + 1);
                let chat = if rng.next() < s.chat { chat_case(&tok, &r.relation, &r.fact.subject, &r.fact.target)? } else { None };
                asked.push((chat.unwrap_or_else(|| if p == n { r.rewrite[0].clone() } else { r.paraphrase[p][0].clone() }), seg as u32, true));
                if s.chat > 0.0 {
                    // Another subject asked the same relation in a chat, answered as it truly is.
                    let same = &by_relation[&r.relation];
                    let o = &recs[same[(rng.next() as f64 * same.len() as f64) as usize % same.len()]];
                    if !std::ptr::eq(o, *r) {
                        if let Some(c) = chat_case(&tok, &o.relation, &o.fact.subject, &o.truth)? {
                            asked.push((c, seg as u32, false));
                        }
                    }
                }
                // Prompts about other subjects with the same relation and true answer: what a key that holds only the
                // relation would wrongly answer.
                for _ in 0..s.negatives {
                    let nb = &r.neighborhood[(rng.next() as f64 * r.neighborhood.len() as f64) as usize % r.neighborhood.len()];
                    asked.push((nb[1].clone(), seg as u32, false));
                }
            }
            let w = filler.window(&mut rng, 32);
            asked.push((Case { ids: w, subject: 0, target_from: 1 }, seg as u32, false));
            if !convs.is_empty() {
                asked.push((convs[(rng.next() as f64 * convs.len() as f64) as usize % convs.len()].clone(), seg as u32, false));
            }
        }
        let (written, gate) = mem.read_text_gated(model, &mem.empty(s.batch, &dev)?, &seqs, pad, true)?;
        // Backward in two stages: each group of questions back to the written memory only (a leaf here), their
        // gradients for it summed, then once back through the reading. Through the reading for every group, a
        // wide memory ran out of memory.
        let m_leaf = candle_core::Var::from_tensor(&written.detach())?;
        let m = m_leaf.as_tensor().clone();
        let mut grad_m: Option<Tensor> = None;
        // The questions in groups of similar length, so short ones aren't padded to the longest (CounterFact's
        // paraphrases run 4-5 times longer than the rest), each group's backward on its own: a backward keeps a
        // gradient for every tensor of the graph, which for all of a step's questions at once didn't fit in 24 GB.
        // Only the memory's own gradients are kept from one group to the next.
        let mut order: Vec<usize> = (0..asked.len()).collect();
        order.sort_by_key(|&i| asked[i].0.ids.len());
        let scored = |i: usize| (asked[i].0.ids.len() - asked[i].0.target_from.max(1)) as f64;
        let n_fact: f64 = (0..asked.len()).filter(|&i| asked[i].2).map(scored).sum::<f64>().max(1.0);
        let n_kept: f64 = (0..asked.len()).filter(|&i| !asked[i].2).map(scored).sum::<f64>().max(1.0);
        let vars = mem.vars.all_vars();
        let mut sums: Vec<Option<Tensor>> = vec![None; vars.len()];
        let (mut nll_total, mut kl_total) = (0f64, 0f64);
        let mut last = None;
        // At most 512 padded positions a group: a backward through the model costs about 0.9 MB a position a
        // layer, so a dozen 160-token conversations at once didn't fit.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for &i in &order {
            let len = asked[i].0.ids.len();
            match groups.last_mut() {
                // Sorted by length, so this one is the group's longest.
                Some(g) if (g.len() + 1) * len <= 512 => g.push(i),
                _ => groups.push(vec![i]),
            }
        }
        for group in &groups {
            let cases: Vec<Case> = group.iter().map(|&i| asked[i].0.clone()).collect();
            let (ids, _, _) = factmem::batch(&cases, pad, &dev)?;
            let t = ids.dim(1)?;
            // Logits only where a loss reads them (each case's scored tokens' predictions): over the whole vocabulary
            // at every position they didn't fit in 24 GB.
            let (mut at, mut next, mut fact) = (Vec::new(), Vec::new(), Vec::new());
            for (r, &i) in group.iter().enumerate() {
                let (c, _, is_fact) = &asked[i];
                for p in c.target_from.max(1) - 1..c.ids.len() - 1 {
                    at.push((r * t + p) as u32);
                    next.push(c.ids[p + 1]);
                    fact.push(*is_fact as u8 as f32);
                }
            }
            let (at, next) = (Tensor::new(at, &dev)?, Tensor::new(next, &dev)?.unsqueeze(1)?);
            let wn = Tensor::new(fact, &dev)?;
            let wk = (1.0 - &wn)?;
            let logp = |h: &Tensor| -> Result<Tensor> { Ok(candle_nn::ops::log_softmax(&model.head(&h.reshape((h.dim(0)? * t, h.dim(2)?))?.index_select(&at, 0)?)?, D::Minus1)?) };
            let (x, base) = mem.inputs(model, &ids, &none)?;
            let base = logp(&base)?.detach();
            let owner = Tensor::new(group.iter().map(|&i| asked[i].1).collect::<Vec<_>>(), &dev)?;
            let mut masks = none.clone();
            masks.ffn_add[mem.info.layer] = Some(mem.read(&m.index_select(&owner, 0)?, &x)?);
            let logp = logp(&model.forward_hidden(&ids, &masks)?)?;
            let nll = ((logp.gather(&next, 1)?.squeeze(1)?.neg()? * &wn)?.sum_all()? / n_fact)?;
            let kl = (((base.exp()? * (&base - &logp)?)?.sum(D::Minus1)? * &wk)?.sum_all()? / n_kept)?;
            nll_total += nll.to_scalar::<f32>()? as f64;
            kl_total += kl.to_scalar::<f32>()? as f64;
            let grads = (nll + (kl * s.kl)?)?.backward()?;
            if let Some(g) = grads.get(&m) {
                grad_m = Some(match grad_m.take() {
                    Some(h) => (h + g)?,
                    None => g.clone(),
                });
            }
            for (v, sum) in vars.iter().zip(&mut sums) {
                if let Some(g) = grads.get(v) {
                    *sum = Some(match sum.take() {
                        Some(h) => (h + g)?,
                        None => g.clone(),
                    });
                }
            }
            last = Some(grads);
        }
        // Back through the reading, with the write penalty on how much was written.
        let mut through = (written * grad_m.context("no gradient for the memory")?.detach())?.sum_all()?;
        if let Some(g) = &gate {
            gate_total += g.to_scalar::<f32>()? as f64;
            through = (through + (g * s.write_penalty)?)?;
        }
        let back = through.backward()?;
        for (v, sum) in vars.iter().zip(&mut sums) {
            if let Some(g) = back.get(v) {
                *sum = Some(match sum.take() {
                    Some(h) => (h + g)?,
                    None => g.clone(),
                });
            }
        }
        drop(last);
        let mut grads = back;
        for (v, sum) in vars.iter().zip(sums) {
            if let Some(g) = sum {
                grads.insert(v, g);
            }
        }
        opt.step(&grads)?;
        // The pool fragments (6 GB in use, 20 GB reserved, then out of memory), so give back what it holds.
        if step % 10 == 0 {
            crate::trim_gpu_pool(&dev);
        }
        if step == 1 {
            if let Some((_, reserved)) = crate::gpu_pool_usage(&dev) {
                crate::cap_gpu_pool(&dev, reserved + (1 << 30));
            }
        }
        if step % 50 == 0 {
            let written = if mem.wg.is_some() { format!(", written {:.3}", gate_total / 50.0) } else { String::new() };
            gate_total = 0.0;
            eprintln!("  step {step}: target NLL {nll_total:.3}, KL {kl_total:.4}{written}");
        }
        if step % every == 0 || step == s.steps {
            crate::trim_gpu_pool(&dev);
            let (sc, text) = validate(&mut rng)?;
            let kept = sc > best;
            if kept {
                best = sc;
                mem.save(&s.out)?;
            }
            let pool = crate::gpu_pool_usage(&dev).map_or(String::new(), |(u, r)| format!(", GPU pool {:.1} / {:.1} GB", u as f64 / 1e9, r as f64 / 1e9));
            eprintln!("step {step}: {text}{}; {:.0} ms a step{pool}", if kept { ", saved" } else { "" }, t0.elapsed().as_millis() as f64 / step as f64);
        }
    }
    eprintln!("Saved {}", s.out.display());
    Ok(())
}

/// How well keys tell subjects apart: for each record, the key that writes its target (at the statement's token
/// before the target), against the query at the last token of its rewrite prompt, of its paraphrases and of its
/// neighborhood prompts (other subjects, same relation). Mean cosines, raw FFN inputs at `layers` and the memory's
/// own keys (heads averaged).
fn key_report(model: &Model, mem: &DeltaMem, tok: &Tokenizer, recs: &[Record], layers: &[usize]) -> Result<()> {
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let dev = &model.device;
    let books: Vec<FactBookVars> = layers.iter().map(|&l| FactBookVars::new(l, 1.0)).collect();
    let own = layers.iter().position(|&l| l == mem.info.layer);
    // Per source (each raw layer, then the memory's keys): sums of cosines to the write key for rewrite,
    // paraphrase and neighborhood queries, and counts.
    let mut sums = vec![[0f64; 3]; layers.len() + 1];
    let mut counts = [0f64; 3];
    for r in recs {
        // The written statement first, then the queries (prompts only), each ending at the token whose key matters.
        let mut seqs = vec![r.rewrite[0].ids[..r.rewrite[0].target_from].to_vec(), r.rewrite[0].ids[..r.rewrite[0].target_from].to_vec()];
        let mut kind = vec![usize::MAX, 0];
        for pair in &r.paraphrase {
            seqs.push(pair[0].ids[..pair[0].target_from].to_vec());
            kind.push(1);
        }
        for pair in &r.neighborhood {
            seqs.push(pair[0].ids[..pair[0].target_from].to_vec());
            kind.push(2);
        }
        let (ids, _) = pad_ids(&seqs, pad, dev)?;
        let mut masks = Masks::none(model.cfg.num_hidden_layers);
        for b in &books {
            masks.facts[b.layer] = Some(b.book(true)?);
        }
        model.forward_hidden(&ids, &masks)?;
        let last = Tensor::new(seqs.iter().map(|s| (s.len() - 1) as u32).collect::<Vec<_>>(), dev)?;
        let mut sources = Vec::new();
        for b in &books {
            let (x, _) = b.take_trace().pop().context("no FFN input recorded")?;
            // [n, hidden]: each sequence's last token.
            let x = x.gather(&last.reshape((seqs.len(), 1, 1))?.repeat((1, 1, x.dim(2)?))?, 1)?.squeeze(1)?;
            sources.push(unit(&x)?);
        }
        if own.is_some() || mem.info.key_layer.is_some() {
            // The memory's own keys, worked out over each whole sequence (pooled ones need all of it):
            // [n, heads, key_dim] at each last token, per head cosines averaged below.
            let (st, _) = mem.inputs(model, &ids, &Masks::none(model.cfg.num_hidden_layers))?;
            let k = mem.keys(&st)?;
            let (h, dk) = (mem.info.heads, mem.info.mem_key_dim());
            sources.push(k.gather(&last.reshape((seqs.len(), 1, 1, 1))?.repeat((1, 1, h, dk))?.contiguous()?, 1)?.squeeze(1)?);
        }
        for (si, src) in sources.iter().enumerate() {
            let w = src.get(0)?;
            let cos: Vec<f32> = if src.rank() == 3 {
                (src.broadcast_mul(&w.unsqueeze(0)?)?.sum(2)?.mean(1)?).to_vec1()?
            } else {
                src.matmul(&w.unsqueeze(1)?)?.squeeze(1)?.to_vec1()?
            };
            for (c, &k) in cos.iter().zip(&kind) {
                if k < 3 {
                    sums[si][k] += *c as f64;
                    if si == 0 {
                        counts[k] += 1.0;
                    }
                }
            }
        }
    }
    let mut names: Vec<String> = layers.iter().map(|l| format!("layer {l}, raw")).collect();
    names.push("memory keys".into());
    eprintln!("Mean cosine of the query to the key that wrote the fact:");
    for (n, s) in names.iter().zip(&sums).take(layers.len() + (own.is_some() || mem.info.key_layer.is_some()) as usize) {
        eprintln!("  {n:<26} same prompt {:.3}, paraphrase {:.3}, other subject {:.3}", s[0] / counts[0], s[1] / counts[1], s[2] / counts[2]);
    }
    Ok(())
}

pub struct EvalSettings {
    pub common: Common,
    pub memory: PathBuf,
    pub counterfact: PathBuf,
    pub start: usize,
    pub n: usize,
    /// Text for the gap test (not the training filler).
    pub filler: PathBuf,
    /// Conversations (a folder with eval.jsonl) to measure what the memory does to ordinary replies.
    pub chats: PathBuf,
    pub out: Option<PathBuf>,
    /// Only report how well keys tell subjects apart (`key_report`).
    pub keys: bool,
    /// Instead, the first `n` of these facts read and asked in a chat (`fact_test`).
    pub facts: Option<PathBuf>,
    /// In `fact_test`, also read the fact followed by the base model's own restatement of it, up to this many tokens.
    pub rehearse: usize,
    /// How the model is asked to restate (`rehearse_prompt`).
    pub rehearse_prompt: String,
    /// With `facts`, instead: for each count, that many facts read into one memory and asked (`capacity_test`).
    pub capacity: Vec<usize>,
    /// Facts to a message there.
    pub per_message: usize,
}

/// `delta-eval`: CounterFact records read into fresh memories and asked in a later segment: alone, among 9 others,
/// and followed by 100 tokens of other text; and the model without memory.
pub fn eval(s: &EvalSettings) -> Result<()> {
    let (model, tok) = load_as(&s.common, Some(DType::F32))?;
    let dev = model.device.clone();
    let mem = DeltaMem::load(&s.memory, model.cfg.hidden_size, &dev)?;
    let recs = factmem::records(&s.counterfact, s.start, s.n, &tok)?;
    let filler = Filler::load(&s.filler, &tok)?;
    if s.keys {
        return key_report(&model, &mem, &tok, &recs, &[4, 8, 12, 16, 20, 24, 28]);
    }
    if let Some(path) = &s.facts {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let facts: Vec<factmem::Fact> = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).take(s.n).collect::<Result<_, _>>()?;
        if !s.capacity.is_empty() {
            return capacity_test(&model, &mem, &tok, &facts, &s.capacity, s.per_message);
        }
        return fact_test(&model, &mem, &tok, &facts, s.rehearse, &s.rehearse_prompt, &mut Lcg(5));
    }
    let mut rng = Lcg(3);
    let mut results = serde_json::Map::new();
    let runs: [(&str, usize, Option<(&Filler, usize)>, bool); 6] = [
        ("1 fact", 0, None, false),
        ("1 fact, read as a chat", 0, None, true),
        ("10 facts", 9, None, false),
        ("10 facts, read as a chat", 9, None, true),
        ("1 fact, then 100 tokens", 0, Some((&filler, 100)), false),
        ("10 facts, then 100 tokens", 9, Some((&filler, 100)), false),
    ];
    let line = |name: &str, r: &[f64; 4]| eprintln!("{name:<26} efficacy {:5.1}%, paraphrase {:5.1}%, neighborhood {:5.1}%, asked in a chat {:5.1}%", r[0], r[1], r[2], r[3]);
    // Without memory: an empty one reads nothing.
    let zero = DeltaMem::build(mem.info.clone(), model.cfg.hidden_size, &dev)?;
    let base = score(&model, &zero, &tok, &recs, 0, None, false, &mut rng)?;
    line("without memory", &base);
    results.insert("none".into(), serde_json::json!(base));
    for (name, others, gap, chat) in runs {
        let r = score(&model, &mem, &tok, &recs, others, gap, chat, &mut rng)?;
        line(name, &r);
        results.insert(name.into(), serde_json::json!(r));
    }
    // What the memory does to ordinary conversations: 10 statements read as a chat, then each conversation's first
    // reply scored against the model without memory.
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let convs = chat_cases(&s.chats.join("eval.jsonl"), &tok, 100, 64)?;
    let (head, tail) = chat_wrap(&tok)?;
    let (mut kl, mut same, mut n) = (0f64, 0f64, 0f64);
    for c in &convs {
        let mut read = head.clone();
        for _ in 0..10 {
            read.extend(statement(&tok, &recs[(rng.next() as f64 * recs.len() as f64) as usize % recs.len()])?);
        }
        read.extend(&tail);
        let m = mem.read_text(&model, &mem.empty(1, &dev)?, &[read], pad)?.detach();
        let ids = Tensor::new(c.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let none = Masks::none(model.cfg.num_hidden_layers);
        let (st, _) = mem.inputs(&model, &ids, &none)?;
        let mut masks = none.clone();
        masks.ffn_add[mem.info.layer] = Some(mem.read(&m, &st)?.detach());
        let t = c.ids.len();
        let reply = |masks: &Masks| -> Result<Tensor> {
            Ok(candle_nn::ops::log_softmax(&model.forward(&ids, masks, None)?.squeeze(0)?.narrow(0, c.target_from - 1, t - c.target_from)?, D::Minus1)?)
        };
        let (a, b) = (reply(&none)?, reply(&masks)?);
        kl += (a.exp()? * (&a - &b)?)?.sum_all()?.to_scalar::<f32>()? as f64;
        same += a.argmax(1)?.eq(&b.argmax(1)?)?.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()? as f64;
        n += (t - c.target_from) as f64;
    }
    eprintln!("Ordinary chat replies with 10 facts read: KL {:.4} a token, same top token {:.1}% ({} conversations)", kl / n, 100.0 * same / n, convs.len());
    results.insert("chat_kl".into(), serde_json::json!([kl / n, 100.0 * same / n]));
    if let Some(p) = &s.out {
        std::fs::write(p, serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}

/// A greedy reply to `prompt` (chat tokens), reading memory `m` (one row) if given; no cache, since pooled keys
/// need everything so far.
fn reply(model: &Model, mem: &DeltaMem, tok: &Tokenizer, m: Option<&Tensor>, prompt: &[u32], max_tokens: usize) -> Result<String> {
    let dev = &model.device;
    let stop = factmem::stops(tok);
    let none = Masks::none(model.cfg.num_hidden_layers);
    let mut ids = prompt.to_vec();
    for _ in 0..max_tokens {
        let x = Tensor::new(ids.as_slice(), dev)?.unsqueeze(0)?;
        let mut masks = none.clone();
        if let Some(m) = m {
            let (st, _) = mem.inputs(model, &x, &none)?;
            masks.ffn_add[mem.info.layer] = Some(mem.read(m, &st)?);
        }
        let next = model.forward(&x, &masks, None)?.squeeze(0)?.get(ids.len() - 1)?.argmax(0)?.to_scalar::<u32>()?;
        if stop.contains(&Some(next)) {
            break;
        }
        ids.push(next);
    }
    Ok(tok.decode(&ids[prompt.len()..], true).map_err(anyhow::Error::msg)?.trim().to_string())
}

/// Facts with a question (`fact-write`'s format, the question in `also` as "Question: ...?\nAnswer:"): each
/// statement read as a chat message into a fresh memory (alone, and with `others` other statements), then its
/// question asked in a new conversation. The share of replies that contain the answer, with the memory and without.
/// How many facts one memory holds: for each count, the first that many facts (with a question) read into one fresh
/// memory, ten sentences to a chat message, one message after another; then up to 100 of them, spread evenly from
/// first read to last, asked in a new conversation. The share of replies that contain the answer.
fn capacity_test(model: &Model, mem: &DeltaMem, tok: &Tokenizer, facts: &[factmem::Fact], counts: &[usize], per_message: usize) -> Result<()> {
    let dev = &model.device;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (head, tail) = chat_wrap(tok)?;
    let asked: Vec<(String, String)> = facts
        .iter()
        .filter_map(|f| {
            let q = f.also.iter().find(|a| a.starts_with("Question: "))?;
            let q = q.trim_start_matches("Question: ").split("\nAnswer:").next()?.replace("{}", &f.subject);
            Some((format!("{} {}.", f.prompt.replace("{}", &f.subject), f.target.trim()), q))
        })
        .collect();
    for &n in counts {
        if n > asked.len() {
            eprintln!("{n} facts: only {} have a question", asked.len());
            continue;
        }
        let t0 = Instant::now();
        let mut m = mem.empty(1, dev)?;
        let (mut gates, mut chunks) = (0f64, 0usize);
        for chunk in asked[..n].chunks(per_message) {
            let text = chunk.iter().map(|(said, _)| said.as_str()).collect::<Vec<_>>().join(" ");
            let (next, g) = mem.read_text_gated(model, &m, &[[head.clone(), factmem::encode(tok, &text)?, tail.clone()].concat()], pad, false)?;
            m = next.detach();
            if let Some(g) = g {
                gates += g.to_scalar::<f32>()? as f64;
                chunks += 1;
            }
        }
        let written = if chunks > 0 { format!(", mean write gate {:.3}", gates / chunks as f64) } else { String::new() };
        let k = n.min(100);
        let (mut hits, mut early, mut late) = (0usize, 0usize, 0usize);
        for j in 0..k {
            let i = j * n / k;
            let f = facts.iter().find(|f| format!("{} {}.", f.prompt.replace("{}", &f.subject), f.target.trim()) == asked[i].0).unwrap();
            let prompt = factmem::encode(tok, &crate::pack::chat_prompt(tok, &[asked[i].1.clone()]))?;
            let said = reply(model, mem, tok, Some(&m), &prompt, 24)?;
            if j < 3 {
                eprintln!("    {} -> {:?} | {said:?}", asked[i].1, f.target.trim());
            }
            let hit = said.to_lowercase().contains(&f.target.trim().to_lowercase());
            hits += hit as usize;
            if j < k / 2 { early += hit as usize } else { late += hit as usize }
        }
        eprintln!(
            "{n:>4} facts read: {:.1}% of {k} asked (first half read {:.1}%, second half {:.1}%), {:.0} s{written}",
            100.0 * hits as f64 / k as f64,
            100.0 * early as f64 / (k / 2).max(1) as f64,
            100.0 * late as f64 / (k - k / 2).max(1) as f64,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// What the model is asked, with a text in front of it, to restate the text for its memory.
/// The same, asking for the fact as questions and answers, the form it is later asked in.
pub(crate) const REHEARSE_QA: &str = "Turn the fact below into two questions and their answers, in exactly this form:\nQ: Where was Anne Frank born?\nA: Anne Frank was born in Frankfurt.\nQ: Who was born in Frankfurt?\nA: Anne Frank was born in Frankfurt.\nOnly ask what the fact says. Copy every name, place, date and number exactly.";

/// What the model is asked to restate a text with: `qa` for questions and answers, anything else as given, empty
/// for `REHEARSE`.
pub fn rehearse_prompt(p: &str) -> &str {
    match p {
        "" => REHEARSE,
        "qa" => REHEARSE_QA,
        p => p,
    }
}

pub(crate) const REHEARSE: &str = "Repeat the fact below in four different ways: as a plain sentence, as a question followed by its answer, as a short note, and in other words. Keep every name, place, date and number exactly as written.";

/// The base model's restatement of `text`, with the text in front of it (greedy, up to `max_tokens`).
fn rehearsal(model: &Model, tok: &Tokenizer, prompt: &str, text: &str, max_tokens: usize) -> Result<String> {
    let none = Masks::none(model.cfg.num_hidden_layers);
    let ask = format!("{prompt}\n\n{text}");
    let r = crate::pack::reply(model, tok, &[(&none, 1.0)], &[ask], max_tokens, 0.0, 0, &AtomicBool::new(false), &mut |_| {})?;
    Ok(if prompt == REHEARSE_QA { qa_pairs(&r, text) } else { r.trim().to_string() })
}

/// The first two distinct question-and-answer pairs of a `REHEARSE_QA` reply whose answer only uses words of the
/// text read or its question, so a pair that adds something (the example's, or one made up) is dropped.
fn qa_pairs(reply: &str, text: &str) -> String {
    let words = |t: &str| -> Vec<String> {
        t.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
    };
    let source = words(text);
    let lines: Vec<&str> = reply.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let mut kept: Vec<String> = Vec::new();
    for w in lines.windows(2) {
        let (Some(q), Some(a)) = (w[0].strip_prefix("Q:"), w[1].strip_prefix("A:")) else { continue };
        let (q, a) = (q.trim(), a.trim());
        let known: Vec<String> = source.iter().cloned().chain(words(q)).collect();
        let pair = format!("Q: {q}\nA: {a}");
        if !a.is_empty() && words(a).iter().all(|w| known.contains(w)) && !kept.contains(&pair) {
            kept.push(pair);
        }
        if kept.len() == 2 {
            break;
        }
    }
    kept.join("\n")
}

#[derive(Serialize, Deserialize)]
struct Rehearsal {
    said: String,
    rehearsal: String,
}

pub struct RehearseSettings {
    pub common: Common,
    pub facts: PathBuf,
    pub max_tokens: usize,
    /// How the model is asked to restate (`rehearse_prompt`).
    pub prompt: String,
    pub out: PathBuf,
}

/// `delta-rehearse`: the base model's restatement of each fact's sentence (those with a question, as training
/// reads them), one `{"said", "rehearsal"}` a line, for `delta-train --rehearsals`.
pub fn rehearse(s: &RehearseSettings) -> Result<()> {
    let (model, tok) = load_as(&s.common, Some(DType::F32))?;
    let text = std::fs::read_to_string(&s.facts).with_context(|| format!("reading {}", s.facts.display()))?;
    let facts: Vec<factmem::Fact> = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>()?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&s.out)?);
    let t0 = Instant::now();
    let mut n = 0;
    for f in &facts {
        if !f.also.iter().any(|a| a.starts_with("Question: ")) {
            continue;
        }
        let said = format!("{} {}.", f.prompt.replace("{}", &f.subject), f.target.trim());
        let r = Rehearsal { rehearsal: rehearsal(&model, &tok, rehearse_prompt(&s.prompt), &said, s.max_tokens)?, said };
        if n < 3 {
            eprintln!("{:?} -> {:?}", r.said, r.rehearsal);
        }
        writeln!(out, "{}", serde_json::to_string(&r)?)?;
        n += 1;
        if n % 200 == 0 {
            eprintln!("{n} rehearsed, {:.0} ms each", t0.elapsed().as_millis() as f64 / n as f64);
        }
    }
    eprintln!("{n} rehearsals written to {}", s.out.display());
    Ok(())
}

fn fact_test(model: &Model, mem: &DeltaMem, tok: &Tokenizer, facts: &[factmem::Fact], rehearse: usize, how: &str, rng: &mut Lcg) -> Result<()> {
    let dev = &model.device;
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let (head, tail) = chat_wrap(tok)?;
    let said = |f: &factmem::Fact| format!("{} {}.", f.prompt.replace("{}", &f.subject), f.target.trim());
    let question = |f: &factmem::Fact| -> Option<String> {
        let q = f.also.iter().find(|a| a.starts_with("Question: "))?;
        Some(q.trim_start_matches("Question: ").split("\nAnswer:").next()?.replace("{}", &f.subject))
    };
    let (mut hits, mut n) = ([0f64; 4], 0f64);
    for (i, f) in facts.iter().enumerate() {
        let Some(q) = question(f) else { continue };
        let prompt = factmem::encode(tok, &crate::pack::chat_prompt(tok, &[q.clone()]))?;
        let want = f.target.trim().to_lowercase();
        let mut texts = vec![said(f)];
        while texts.len() < 10 {
            texts.push(said(&facts[(rng.next() as f64 * facts.len() as f64) as usize % facts.len()]));
        }
        let mut ten = texts.clone();
        shuffle(&mut ten, rng);
        let mut got = Vec::new();
        let mut reads = vec![None, Some(vec![texts[0].clone()]), Some(ten)];
        if rehearse > 0 {
            // The model restates what it just read, with the text in front of it, and reads that too.
            let again = rehearsal(model, tok, rehearse_prompt(how), &texts[0], rehearse)?;
            if i < 3 {
                eprintln!("  rehearsed {:?}: {:?}", texts[0], again);
            }
            reads.push(Some(if again.is_empty() { vec![texts[0].clone()] } else { vec![texts[0].clone(), again] }));
        }
        for read in reads {
            let m = match &read {
                Some(t) => Some(mem.read_text(model, &mem.empty(1, dev)?, &[[head.clone(), factmem::encode(tok, &t.join(" "))?, tail.clone()].concat()], pad)?.detach()),
                None => None,
            };
            got.push(reply(model, mem, tok, m.as_ref(), &prompt, 24)?);
        }
        for (h, g) in hits.iter_mut().zip(&got) {
            *h += g.to_lowercase().contains(&want) as u8 as f64;
        }
        n += 1.0;
        if i < 8 {
            eprintln!("  {q} -> {:?} | without: {:?} | 1 read: {:?} | 10 read: {:?}", f.target, got[0], got[1], got[2]);
        }
    }
    eprintln!(
        "{n} facts asked in a chat, reply contains the answer: without memory {:.1}%, 1 fact read {:.1}%, 10 facts read {:.1}%{}",
        100.0 * hits[0] / n,
        100.0 * hits[1] / n,
        100.0 * hits[2] / n,
        if rehearse > 0 { format!(", 1 fact read and rehearsed {:.1}%", 100.0 * hits[3] / n) } else { String::new() }
    );
    Ok(())
}

pub struct AskSettings {
    pub common: Common,
    pub memory: PathBuf,
    /// Texts read into the memory first, in order, each its own segment.
    pub read: Vec<String>,
    /// Read each text as a user message in a chat (the chat template) instead of as plain text.
    pub read_as_chat: bool,
    pub questions: Vec<String>,
    pub max_tokens: usize,
}

/// `delta-ask`: reads `read` into a fresh memory, then answers each question in a new conversation (greedy), with
/// the memory and, for comparison, without it.
pub fn ask(s: &AskSettings) -> Result<()> {
    let (model, tok) = load_as(&s.common, Some(DType::F32))?;
    let dev = model.device.clone();
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let mem = DeltaMem::load(&s.memory, model.cfg.hidden_size, &dev)?;
    let mut m = mem.empty(1, &dev)?;
    for text in &s.read {
        let text = if s.read_as_chat { crate::pack::chat_prompt(&tok, &[text.clone()]) } else { text.clone() };
        m = mem.read_text(&model, &m, &[factmem::encode(&tok, &text)?], pad)?;
    }
    for q in &s.questions {
        let prompt = factmem::encode(&tok, &crate::pack::chat_prompt(&tok, &[q.clone()]))?;
        for (name, with) in [("with memory", Some(&m)), ("without", None)] {
            println!("[{q}] {name}: {}", reply(&model, &mem, &tok, with, &prompt, s.max_tokens)?.replace('\n', " "));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;

    fn tiny(model: &Model) -> DeltaMem {
        DeltaMem::build(DeltaInfo { base: "tiny".into(), layer: 1, heads: 2, key_dim: 8, value_dim: 4, key_topk: None, key_layer: None, gate: false, local_keys: false, key_expand: 0, write_gate: false, slots: 0, slot_topk: 0 }, model.cfg.hidden_size, &model.device).unwrap()
    }

    /// A slot key is unit length with at most `slot_topk` slots set, and a gated memory starts out nearly open.
    #[test]
    fn slot_keys_are_sparse() {
        let model = tiny_model();
        let dev = &model.device;
        let mem = DeltaMem::build(DeltaInfo { base: "tiny".into(), layer: 1, heads: 2, key_dim: 8, value_dim: 4, key_topk: None, key_layer: None, gate: false, local_keys: false, key_expand: 0, write_gate: true, slots: 32, slot_topk: 3 }, model.cfg.hidden_size, dev).unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 5, model.cfg.hidden_size), dev).unwrap();
        let st = States { v: x.clone(), k: x };
        let k = mem.keys(&st).unwrap();
        assert_eq!(k.dims4().unwrap(), (2, 5, 2, 32));
        let set: Vec<f32> = k.gt(0f32).unwrap().to_dtype(DType::F32).unwrap().sum(D::Minus1).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert!(set.iter().all(|&c| (1.0..=3.0).contains(&c)), "{set:?}");
        let norms: Vec<f32> = k.sqr().unwrap().sum(D::Minus1).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert!(norms.iter().all(|n| (n - 1.0).abs() < 1e-4));
        let m = mem.write(&mem.empty(2, dev).unwrap(), &st, &Tensor::ones((2, 5), DType::F32, dev).unwrap(), true).unwrap();
        assert_eq!(m.dims4().unwrap(), (2, 2, 4, 32));
    }

    /// The written memory is the delta rule's, token by token, with the token shift and padding left out.
    #[test]
    fn delta_write_matches_the_rule() {
        let model = tiny_model();
        let mem = tiny(&model);
        let dev = &model.device;
        let h = model.cfg.hidden_size;
        let x = Tensor::randn(0f32, 1.0, (2, 4, h), dev).unwrap();
        let mask = Tensor::new(&[[1f32, 1., 1., 1.], [1., 1., 0., 0.]], dev).unwrap();
        let st = States { v: x.clone(), k: x.clone() };
        let m = mem.write(&mem.empty(2, dev).unwrap(), &st, &mask, false).unwrap();
        let k = mem.keys(&st).unwrap();
        let xn = rms(&x).unwrap();
        let v = mem.wv.forward(&xn).unwrap().reshape((2, 4, 2, 4)).unwrap();
        let beta = candle_nn::ops::sigmoid(&mem.wb.forward(&xn).unwrap()).unwrap();
        for row in 0..2usize {
            for head in 0..2usize {
                let mut want = vec![vec![0f32; 8]; 4];
                let len = if row == 0 { 4 } else { 2 };
                for i in 1..len {
                    let ki: Vec<f32> = k.get(row).unwrap().get(i - 1).unwrap().get(head).unwrap().to_vec1().unwrap();
                    let vi: Vec<f32> = v.get(row).unwrap().get(i).unwrap().get(head).unwrap().to_vec1().unwrap();
                    let b: f32 = beta.get(row).unwrap().get(i).unwrap().get(head).unwrap().to_scalar().unwrap();
                    let pred: Vec<f32> = want.iter().map(|r| r.iter().zip(&ki).map(|(a, b)| a * b).sum()).collect();
                    for a in 0..4 {
                        for c in 0..8 {
                            want[a][c] += b * (vi[a] - pred[a]) * ki[c];
                        }
                    }
                }
                let got: Vec<Vec<f32>> = m.get(row).unwrap().get(head).unwrap().to_vec2().unwrap();
                for a in 0..4 {
                    for c in 0..8 {
                        assert!((got[a][c] - want[a][c]).abs() < 1e-5, "row {row} head {head}: {} against {}", got[a][c], want[a][c]);
                    }
                }
            }
        }
    }

    /// Pooled keys only look back: changing the last token's state leaves every earlier key as it was.
    #[test]
    fn delta_pooled_keys_are_causal() {
        let model = tiny_model();
        let mem = DeltaMem::build(DeltaInfo { base: "tiny".into(), layer: 1, heads: 2, key_dim: 8, value_dim: 4, key_topk: None, key_layer: Some(0), gate: false, local_keys: false, key_expand: 0, write_gate: false, slots: 0, slot_topk: 0 }, model.cfg.hidden_size, &model.device).unwrap();
        let dev = &model.device;
        let h = model.cfg.hidden_size;
        let x = Tensor::randn(0f32, 1.0, (1, 5, h), dev).unwrap();
        let y = Tensor::cat(&[x.narrow(1, 0, 4).unwrap(), Tensor::randn(0f32, 1.0, (1, 1, h), dev).unwrap()], 1).unwrap();
        let k = |x: &Tensor| mem.keys(&States { v: x.clone(), k: x.clone() }).unwrap();
        let (a, b) = (k(&x), k(&y));
        let early = (a.narrow(1, 0, 4).unwrap() - b.narrow(1, 0, 4).unwrap()).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        let last = (a.narrow(1, 4, 1).unwrap() - b.narrow(1, 4, 1).unwrap()).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(early < 1e-6 && last > 1e-3, "earlier keys moved by {early}, the last by {last}");
    }

    /// A new memory reads nothing back, so the model is unchanged; and gradients reach the write through the read.
    #[test]
    fn delta_starts_silent_and_trains_end_to_end() {
        let model = tiny_model();
        let mem = tiny(&model);
        let dev = &model.device;
        let h = model.cfg.hidden_size;
        let x = Tensor::randn(0f32, 1.0, (1, 5, h), dev).unwrap();
        let st = States { v: x.clone(), k: x.clone() };
        let m = mem.write(&mem.empty(1, dev).unwrap(), &st, &Tensor::ones((1, 5), DType::F32, dev).unwrap(), true).unwrap();
        let out = mem.read(&m, &st).unwrap();
        assert_eq!(out.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
        let grads = out.sqr().unwrap().sum_all().unwrap().backward().unwrap();
        // wo is at zero, so only its own gradient can be non-zero here: the others come once it has moved.
        assert!(grads.get(mem.wo.weight()).is_some());
        let target = Tensor::randn(0f32, 1.0, (1, 5, h), dev).unwrap();
        let mut opt = AdamW::new(mem.vars.all_vars(), ParamsAdamW { lr: 1e-2, weight_decay: 0.0, ..Default::default() }).unwrap();
        let loss = |mem: &DeltaMem| -> Tensor {
            let m = mem.write(&mem.empty(1, dev).unwrap(), &st, &Tensor::ones((1, 5), DType::F32, dev).unwrap(), true).unwrap();
            (mem.read(&m, &st).unwrap() - &target).unwrap().sqr().unwrap().mean_all().unwrap()
        };
        let before = loss(&mem).to_scalar::<f32>().unwrap();
        for _ in 0..200 {
            opt.backward_step(&loss(&mem)).unwrap();
        }
        let after = loss(&mem).to_scalar::<f32>().unwrap();
        assert!(after < 0.7 * before, "{before} -> {after}");
    }
}
