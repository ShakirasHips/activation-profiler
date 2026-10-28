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

use std::path::{Path, PathBuf};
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
        let info: DeltaInfo = serde_json::from_slice(&std::fs::read(dir.join("delta.json")).with_context(|| format!("{} isn't a delta memory", dir.display()))?)?;
        let mut m = Self::build(info, hidden, dev)?;
        m.vars.load(dir.join("delta.safetensors"))?;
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

    /// `n` empty memories, `[n, heads, value_dim, key_dim]`.
    pub fn empty(&self, n: usize, dev: &Device) -> Result<Tensor> {
        let rows = self.info.value_dim + self.info.gate as usize;
        Ok(Tensor::zeros((n, self.info.heads, rows, self.info.key_dim), DType::F32, dev)?)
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

    /// Each token's unit query `[n, t, heads, key_dim]` (the key a value read right after it is written under).
    fn keys(&self, st: &States) -> Result<Tensor> {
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
            return Ok(unit(&k.contiguous()?)?);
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

    /// `m` after writing the tokens of `st` where `mask` `[n, t]` is 1 (right-padded).
    pub fn write(&self, m: &Tensor, st: &States, mask: &Tensor) -> Result<Tensor> {
        let (n, t, _) = st.v.dims3()?;
        let (h, dv) = (self.info.heads, self.info.value_dim);
        let k = self.keys(st)?;
        let xn = rms(&st.v)?;
        let mut v = self.wv.forward(&xn)?.reshape((n, t, h, dv))?;
        if self.gate.is_some() {
            v = Tensor::cat(&[v, Tensor::ones((n, t, h, 1), DType::F32, xn.device())?], 3)?;
        }
        let beta = candle_nn::ops::sigmoid(&self.wb.forward(&xn)?)?.broadcast_mul(&mask.unsqueeze(2)?)?;
        let mut m = m.clone();
        // Token i's key is token i - 1's: the memory learns what follows what was read.
        for i in 1..t {
            let ki = k.narrow(1, i - 1, 1)?.squeeze(1)?.unsqueeze(3)?.contiguous()?;
            let vi = v.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(3)?;
            let bi = beta.narrow(1, i, 1)?.reshape((n, h, 1, 1))?;
            let err = (vi - m.matmul(&ki)?)?.broadcast_mul(&bi)?;
            m = (m + err.matmul(&ki.transpose(2, 3)?.contiguous()?)?)?;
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
        let (ids, mask) = pad_ids(seqs, pad, &model.device)?;
        let (x, _) = self.inputs(model, &ids, &Masks::none(model.cfg.num_hidden_layers))?;
        self.write(m, &x, &mask)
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

/// Efficacy, paraphrase and neighborhood (as `fact-eval` scores them) for `recs`, each read into a fresh memory
/// with `others` other statements of `recs` around it in random order, then `gap` tokens of filler.
fn score(model: &Model, mem: &DeltaMem, tok: &Tokenizer, recs: &[Record], others: usize, gap: Option<(&Filler, usize)>, rng: &mut Lcg) -> Result<[f64; 3]> {
    let pad = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let dev = &model.device;
    let mut sum = [0f64; 3];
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
            seqs.push(ids);
        }
        let mut m = mem.read_text(model, &mem.empty(chunk.len(), dev)?, &seqs, pad)?.detach();
        if let Some((f, n)) = gap {
            m = mem.read_text(model, &m, &chunk.iter().map(|_| f.window(rng, n)).collect::<Vec<_>>(), pad)?.detach();
        }
        let (mut cases, mut owner) = (Vec::new(), Vec::new());
        for (o, &i) in chunk.iter().enumerate() {
            let r = &recs[i];
            for pair in std::iter::once(&r.rewrite).chain(&r.paraphrase).chain(&r.neighborhood) {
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
        }
    }
    Ok(sum.map(|x| 100.0 * x / recs.len() as f64))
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
    /// Each training segment holds 1 to this many statements.
    pub max_facts: usize,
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
        Some(d) => DeltaMem::load(d, hidden, &dev)?,
        None => DeltaMem::build(DeltaInfo { base: s.common.model.clone(), layer: s.layer, heads: s.heads, key_dim: s.key_dim, value_dim: s.value_dim, key_topk: s.key_topk, key_layer: s.key_layer, gate: s.gate }, hidden, &dev)?,
    };
    eprintln!(
        "{} training records, {} to validate on (read in {:.0} s); memory at layer {} of {:.2}M parameters, {} numbers a memory",
        recs.len(),
        val.len(),
        t0.elapsed().as_secs_f64(),
        mem.info.layer,
        mem.params() as f64 / 1e6,
        mem.info.heads * mem.info.key_dim * mem.info.value_dim
    );
    // Records by relation (CounterFact's prompts are one template per relation, or close to it).
    let mut relations: std::collections::HashMap<String, Vec<usize>> = Default::default();
    for (i, r) in recs.iter().enumerate() {
        relations.entry(r.fact.prompt.clone()).or_default().push(i);
    }
    let all: Vec<usize> = (0..recs.len()).collect();
    let mut opt = AdamW::new(mem.vars.all_vars(), ParamsAdamW { lr: s.lr, weight_decay: 0.01, ..Default::default() })?;
    let mut rng = Lcg(11);
    model.grad = true;
    let model = &model;
    let none = Masks::none(model.cfg.num_hidden_layers);
    let validate = |rng: &mut Lcg| -> Result<(f64, String)> {
        let one = score(model, &mem, &tok, &val, 0, None, rng)?;
        let four = score(model, &mem, &tok, &val, 3, None, rng)?;
        Ok((
            one.iter().chain(&four).sum::<f64>(),
            format!("1 fact: {:.1}% / {:.1}% / {:.1}%, 4 facts: {:.1}% / {:.1}% / {:.1}% (efficacy / paraphrase / neighborhood)", one[0], one[1], one[2], four[0], four[1], four[2]),
        ))
    };
    let (_, text) = validate(&mut rng)?;
    eprintln!("before training: {text}");
    let every = (s.steps / 20).max(1);
    let mut best = f64::NEG_INFINITY;
    let t0 = Instant::now();
    for step in 1..=s.steps {
        let frac = step as f64 / s.steps as f64;
        opt.set_learning_rate(if frac < 0.05 { s.lr * frac / 0.05 } else { s.lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * (frac - 0.05) / 0.95).cos())) });
        // Segments to write, and what is asked after them: (case, its segment, NLL of the target or KL everywhere
        // it is scored).
        let (mut seqs, mut asked) = (Vec::new(), Vec::new());
        for seg in 0..s.batch {
            let k = 1 + (rng.next() as f64 * s.max_facts as f64) as usize % s.max_facts;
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
            seqs.push(parts.concat());
            for r in &picked {
                let n = r.paraphrase.len();
                let p = (rng.next() as f64 * (n + 1) as f64) as usize % (n + 1);
                asked.push((if p == n { r.rewrite[0].clone() } else { r.paraphrase[p][0].clone() }, seg as u32, true));
                // Prompts about other subjects with the same relation and true answer: what a key that holds only the
                // relation would wrongly answer.
                for _ in 0..s.negatives {
                    let nb = &r.neighborhood[(rng.next() as f64 * r.neighborhood.len() as f64) as usize % r.neighborhood.len()];
                    asked.push((nb[1].clone(), seg as u32, false));
                }
            }
            let w = filler.window(&mut rng, 32);
            asked.push((Case { ids: w, subject: 0, target_from: 1 }, seg as u32, false));
        }
        let m = mem.read_text(model, &mem.empty(s.batch, &dev)?, &seqs, pad)?;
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
        for group in order.chunks(12) {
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
        let mut grads = last.context("no questions")?;
        for (v, sum) in vars.iter().zip(sums) {
            if let Some(g) = sum {
                grads.insert(v, g);
            }
        }
        opt.step(&grads)?;
        if step == 1 {
            if let Some((_, reserved)) = crate::gpu_pool_usage(&dev) {
                crate::cap_gpu_pool(&dev, reserved + (1 << 30));
            }
        }
        if step % 50 == 0 {
            eprintln!("  step {step}: target NLL {nll_total:.3}, KL {kl_total:.4}");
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
            let (h, dk) = (mem.info.heads, mem.info.key_dim);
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
    pub out: Option<PathBuf>,
    /// Only report how well keys tell subjects apart (`key_report`).
    pub keys: bool,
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
    let mut rng = Lcg(3);
    let mut results = serde_json::Map::new();
    let runs: [(&str, usize, Option<(&Filler, usize)>); 4] = [("1 fact", 0, None), ("10 facts", 9, None), ("1 fact, then 100 tokens", 0, Some((&filler, 100))), ("10 facts, then 100 tokens", 9, Some((&filler, 100)))];
    // Without memory: an empty one reads nothing.
    let zero = DeltaMem::build(mem.info.clone(), model.cfg.hidden_size, &dev)?;
    let base = score(&model, &zero, &tok, &recs, 0, None, &mut rng)?;
    eprintln!("{:<26} efficacy {:5.1}%, paraphrase {:5.1}%, neighborhood {:5.1}%", "without memory", base[0], base[1], base[2]);
    results.insert("none".into(), serde_json::json!(base));
    for (name, others, gap) in runs {
        let t0 = Instant::now();
        let r = score(&model, &mem, &tok, &recs, others, gap, &mut rng)?;
        eprintln!("{name:<26} efficacy {:5.1}%, paraphrase {:5.1}%, neighborhood {:5.1}% ({:.0} s)", r[0], r[1], r[2], t0.elapsed().as_secs_f64());
        results.insert(name.into(), serde_json::json!(r));
    }
    if let Some(p) = &s.out {
        std::fs::write(p, serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_model;

    fn tiny(model: &Model) -> DeltaMem {
        DeltaMem::build(DeltaInfo { base: "tiny".into(), layer: 1, heads: 2, key_dim: 8, value_dim: 4, key_topk: None, key_layer: None, gate: false }, model.cfg.hidden_size, &model.device).unwrap()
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
        let m = mem.write(&mem.empty(2, dev).unwrap(), &st, &mask).unwrap();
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
        let mem = DeltaMem::build(DeltaInfo { base: "tiny".into(), layer: 1, heads: 2, key_dim: 8, value_dim: 4, key_topk: None, key_layer: Some(0), gate: false }, model.cfg.hidden_size, &model.device).unwrap();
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
        let m = mem.write(&mem.empty(1, dev).unwrap(), &st, &Tensor::ones((1, 5), DType::F32, dev).unwrap()).unwrap();
        let out = mem.read(&m, &st).unwrap();
        assert_eq!(out.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
        let grads = out.sqr().unwrap().sum_all().unwrap().backward().unwrap();
        // wo is at zero, so only its own gradient can be non-zero here: the others come once it has moved.
        assert!(grads.get(mem.wo.weight()).is_some());
        let target = Tensor::randn(0f32, 1.0, (1, 5, h), dev).unwrap();
        let mut opt = AdamW::new(mem.vars.all_vars(), ParamsAdamW { lr: 1e-2, weight_decay: 0.0, ..Default::default() }).unwrap();
        let loss = |mem: &DeltaMem| -> Tensor {
            let m = mem.write(&mem.empty(1, dev).unwrap(), &st, &Tensor::ones((1, 5), DType::F32, dev).unwrap()).unwrap();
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
