//! Training conversations for a domain package written by a bigger chat model: each prompt (a conversation's first
//! user turn) gets the teacher's reply under `system`, and the pairs are saved as `train.jsonl` and `eval.jsonl` for
//! `pack-train`. Written for small talk, where the shared model's own replies make up a personal life and the
//! dialogues there are (SODA's, between two people) teach a package to play one of the people.
//!
//! Prompts are sorted by token length and left-padded into batches (`KvCache::padded`), a batch stops once every
//! reply has reached the teacher's end-of-turn token, and replies that don't end within `max_tokens` are dropped.
//! Replies are written as they're made, so a stopped run keeps what it wrote.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Tensor};

use tokenizers::Tokenizer;

use crate::model::{KvCache, Masks, Model};
use serde_json::json;

use crate::{Common, load_as, tiny};

/// Prompt tokens read per step.
const PREFILL_CHUNK: usize = 128;

pub struct Settings {
    pub common: Common,
    /// Conversation files whose first user turns are the prompts: (file, how many, written to train or eval).
    pub sources: Vec<(PathBuf, usize, bool)>,
    pub system: String,
    pub out: PathBuf,
    pub batch: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    /// The longest prompt (system prompt and template included) a reply is written for, in teacher tokens.
    pub max_prompt: usize,
    /// Replies per prompt, each sampled on its own (prompts are otherwise answered once, repeats dropped).
    pub samples: usize,
    /// Think first, at most this many tokens (`ThinkBudget`); the reply kept is the answer after the thinking.
    pub think: Option<usize>,
}

/// The first user turn of each conversation in a JSONL file, at most `n`.
fn first_turns(path: &Path, n: usize) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l)?;
        if let Some(t) = v["messages"].as_array().and_then(|m| m.iter().find(|m| m["role"] == "user")).and_then(|m| m["content"].as_str()) {
            // Reddit posts whose text was taken down leave only the title.
            if t.contains("[removed]") || t.contains("[deleted]") {
                continue;
            }
            if !out.iter().any(|o: &String| o == t) {
                out.push(t.to_string());
            }
        }
        if out.len() >= n {
            break;
        }
    }
    Ok(out)
}

pub fn run(s: &Settings) -> Result<()> {
    let (model, tok) = load_as(&s.common, Some(DType::BF16))?;
    let (wrap, stop) = template(&tok, &s.system, &s.common.model)?;
    // Qwen3 (and Qwen3.5) think first unless the reply starts with an empty thinking block, as their template does
    // with thinking off: the teacher's reply is what a package learns, so it answers straight away (Llama: no block).
    // With `think`, it thinks first (the reply starts inside an open <think>), closed for it at the budget.
    let think = match s.think {
        Some(n) => Some(ThinkBudget { budget: n, ..ThinkBudget::page(&tok)? }),
        None => None,
    };
    let start = if think.is_some() { "<think>\n" } else { crate::pack::Template::of(&tok).reply_start };
    let prompt = move |u: &str| format!("{}{start}", wrap(u));
    std::fs::create_dir_all(&s.out)?;
    for part in [true, false] {
        let mut prompts = Vec::new();
        for (f, n, train) in s.sources.iter().filter(|x| x.2 == part) {
            let _ = train;
            prompts.extend(first_turns(f, *n)?);
        }
        let prompts: Vec<String> = prompts.into_iter().flat_map(|p| std::iter::repeat_n(p, s.samples.max(1))).collect();
        if prompts.is_empty() {
            continue;
        }
        // Sorted by length, so a batch is left-padded only as far as its longest prompt.
        let mut items: Vec<(String, Vec<u32>)> = Vec::new();
        for p in prompts {
            let ids = tok.encode(prompt(&p).as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
            items.push((p, ids));
        }
        // Packages train on 512-token windows, so a long question would leave no room for its answer (and a batch of
        // them doesn't fit next to an 8B teacher).
        let before = items.len();
        items.retain(|x| x.1.len() <= s.max_prompt);
        if items.len() < before {
            eprintln!("{} of {before} prompts are over {} tokens, left out", before - items.len(), s.max_prompt);
        }
        items.sort_by_key(|x| x.1.len());
        let name = if part { "train.jsonl" } else { "eval.jsonl" };
        let mut file = std::io::BufWriter::new(std::fs::File::create(s.out.join(name))?);
        let total = items.len();
        let (mut done, mut written, mut tokens, mut refused) = (0usize, 0usize, 0usize, 0usize);
        let t0 = std::time::Instant::now();
        for chunk in items.chunks(s.batch) {
            let replies: Vec<Option<Vec<u32>>> = match &think {
                None => generate(&model, chunk.iter().map(|c| c.1.as_slice()).collect(), &stop, s.max_tokens, s.temperature)?,
                Some(tb) => generate_dry(&model, &Masks::none(model.cfg.num_hidden_layers), chunk.iter().map(|c| c.1.as_slice()).collect(), &stop, s.max_tokens, s.temperature, None, Some(tb))?
                    .into_iter()
                    .map(|(r, ended)| ended.then_some(r))
                    .collect(),
            };
            for ((user, _), reply) in chunk.iter().zip(replies) {
                tokens += reply.as_ref().map_or(s.max_tokens, Vec::len);
                // A reply that didn't end within max_tokens is dropped: cut off, it would teach stopping mid-thought.
                let Some(reply) = reply else { continue };
                // After thinking, the reply is what follows </think>; the thinking goes beside it.
                let (thought, reply) = match think.as_ref().and_then(|tb| reply.iter().position(|&t| t == tb.end)) {
                    Some(at) => (Some(tok.decode(&reply[..at], true).map_err(anyhow::Error::msg)?.trim().to_string()), reply[at + 1..].to_vec()),
                    None if think.is_some() => continue,
                    None => (None, reply),
                };
                let text = tok.decode(&reply, true).map_err(anyhow::Error::msg)?.trim().to_string();
                if text.is_empty() {
                    continue;
                }
                if refusal(&text) {
                    refused += 1;
                    continue;
                }
                let mut row = json!({ "messages": [{ "role": "user", "content": user }, { "role": "assistant", "content": text }] });
                if let Some(t) = thought {
                    row["thinking"] = json!(t);
                }
                writeln!(file, "{row}")?;
                written += 1;
            }
            file.flush()?;
            done += chunk.len();
            let secs = t0.elapsed().as_secs_f64();
            eprint!("\r{name}: {done}/{total} prompts, {written} replies kept, {refused} refusals left out, {:.0} tokens/s, {secs:.0} s", tokens as f64 / secs);
        }
        eprintln!();
    }
    Ok(())
}

/// Replies to left-padded `prompts` (token ids) until each writes a `stop` token or `max` tokens: the reply's ids
/// without the stop token, or None if it didn't end.
/// A chat model's prompt for one user turn under `system` (Llama 3's headers, or ChatML for SmolLM2 and Qwen), and its
/// end-of-turn tokens.
pub(crate) fn template(tok: &Tokenizer, system: &str, model: &str) -> Result<(Box<dyn Fn(&str) -> String>, Vec<u32>)> {
    let llama3 = tok.token_to_id("<|start_header_id|>").is_some();
    let sys = system.to_string();
    let (prompt, stop): (Box<dyn Fn(&str) -> String>, Vec<u32>) = if llama3 {
        (
            Box::new(move |u| format!("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")),
            ["<|eot_id|>", "<|end_of_text|>"].iter().filter_map(|t| tok.token_to_id(t)).collect(),
        )
    } else {
        (
            Box::new(move |u| format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n")),
            ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect(),
        )
    };
    if stop.is_empty() {
        bail!("{model} has no end-of-turn token");
    }
    Ok((prompt, stop))
}

/// Writes replies to left-padded prompts: None for one that didn't end within `max` tokens.
pub(crate) fn generate(model: &Model, prompts: Vec<&[u32]>, stop: &[u32], max: usize, temperature: f32) -> Result<Vec<Option<Vec<u32>>>> {
    let replies = generate_with(model, &Masks::none(model.cfg.num_hidden_layers), prompts, stop, max, temperature)?;
    Ok(replies.into_iter().map(|(r, ended)| ended.then_some(r)).collect())
}

/// `generate` with `masks` (a package, say) on the model, keeping replies that didn't end: (reply, whether it ended).
pub(crate) fn generate_with(model: &Model, none: &Masks, prompts: Vec<&[u32]>, stop: &[u32], max: usize, temperature: f32) -> Result<Vec<(Vec<u32>, bool)>> {
    generate_dry(model, none, prompts, stop, max, temperature, None, None)
}

/// A reply that thinks first (`pack::chat_prompt_as`'s `think`) gets at most `budget` tokens of thinking: then
/// `close` (the chat page's `THINK_CLOSE` words, `</think>` and a blank line) is written for it, so it answers.
/// A reply that would end while thinking gets `</think>` and `blank` (a blank line) instead, and after `</think>` it
/// can't end until it has written a token not in `space` (tokens of white space only), as the chat page does: a
/// package, trained only on answers after an empty thinking block, wrote its answer inside the thinking and ended
/// there, which left the answer empty.
/// The chat page's thinking budget (`front-end/chat/chat-model.js`'s `THINK_TOKENS`).
pub(crate) const PAGE_THINK_TOKENS: usize = 3072;

pub(crate) struct ThinkBudget {
    pub end: u32,
    pub budget: usize,
    pub close: Vec<u32>,
    pub blank: Vec<u32>,
    pub space: std::collections::HashSet<u32>,
}

impl ThinkBudget {
    /// The chat page's: 3,072 tokens (`THINK_TOKENS`; 1,024 until 2026-11-03), then its closing words
    /// (`front-end/chat/chat-model.js`).
    pub(crate) fn page(tok: &Tokenizer) -> Result<Self> {
        let end = tok.token_to_id("</think>").context("the tokenizer has no </think>")?;
        let enc = |s: &str| -> Result<Vec<u32>> { Ok(tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec()) };
        let blank = enc("\n\n")?;
        let mut close = enc("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n")?;
        close.push(end);
        close.extend(&blank);
        // As the page tells them: `decode([t]).trim()` empty, special tokens decoding to nothing.
        let space = (0..tok.get_vocab_size(true) as u32).filter(|&t| tok.decode(&[t], true).is_ok_and(|s| s.trim().is_empty())).collect();
        Ok(Self { end, budget: PAGE_THINK_TOKENS, close, blank, space })
    }
}

/// `generate_with`, and with `dry` each row's logits are lowered where a token would repeat a run of its own reply
/// (`crate::dry`, the chat page's repetition guard).
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dry(model: &Model, none: &Masks, prompts: Vec<&[u32]>, stop: &[u32], max: usize, temperature: f32, dry: Option<&crate::dry::Dry>, think: Option<&ThinkBudget>) -> Result<Vec<(Vec<u32>, bool)>> {
    let (b, len) = (prompts.len(), prompts.iter().map(|p| p.len()).max().unwrap_or(0));
    let pads: Vec<usize> = prompts.iter().map(|p| len - p.len()).collect();
    let ids: Vec<u32> = prompts.iter().zip(&pads).flat_map(|(p, &n)| std::iter::repeat_n(stop[0], n).chain(p.iter().copied())).collect();
    let dev = &model.device;
    let mut cache = KvCache::padded(&pads, len, model.dtype(), dev)?;
    cache.reserve(model.cfg.num_hidden_layers, b, &model.cfg, len + max, model.dtype(), dev)?;
    let temps = Tensor::full(temperature, (b, 1), dev)?;
    // The prompt in chunks, so a batch of long prompts doesn't need all their activations at once.
    let ids = Tensor::from_vec(ids, (b, len), dev)?;
    let mut last = None;
    for at in (0..len).step_by(PREFILL_CHUNK) {
        last = Some(model.forward_cached_last(&ids.narrow(1, at, PREFILL_CHUNK.min(len - at))?, none, &mut cache)?);
    }
    let mut last = last.context("empty prompts")?;
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); b];
    // Where each row's thinking or answer began in `out`: the repetition guard reads only that part, as the page's
    // does (chat-model.js keeps the thinking's tokens apart from the answer's).
    let mut since = vec![0usize; b];
    let mut ended = vec![false; b];
    // Each row's thinking so far (while it thinks) and the tokens to be written for it.
    let mut thinking: Vec<Option<usize>> = vec![think.map(|_| 0); b];
    let mut queued: Vec<std::collections::VecDeque<u32>> = vec![Default::default(); b];
    // Rows past their thinking with nothing but white space after it: they can't end yet.
    let mut bare = vec![false; b];
    for _ in 0..max {
        if bare.iter().zip(&ended).any(|(&n, &e)| n && !e) {
            let vocab = last.dim(D::Minus1)?;
            let mut down = vec![0f32; b * vocab];
            for i in (0..b).filter(|&i| bare[i] && !ended[i]) {
                for &s in stop.iter().filter(|&&s| (s as usize) < vocab) {
                    down[i * vocab + s as usize] = -1e30;
                }
            }
            last = (last.to_dtype(DType::F32)? + Tensor::from_vec(down, (b, vocab), dev)?)?;
        }
        if let Some(d) = dry {
            let vocab = last.dim(D::Minus1)?;
            let pens: Vec<Vec<(u32, f32)>> =
                out.iter().zip(&ended).zip(&since).map(|((o, &e), &s)| if e { Vec::new() } else { d.penalties(&o[s..]) }).collect();
            if pens.iter().any(|p| !p.is_empty()) {
                let mut down = vec![0f32; b * vocab];
                for (i, p) in pens.iter().enumerate() {
                    for &(t, x) in p {
                        if (t as usize) < vocab {
                            down[i * vocab + t as usize] = -x;
                        }
                    }
                }
                last = (last.to_dtype(DType::F32)? + Tensor::from_vec(down, (b, vocab), dev)?)?;
            }
        }
        // Temperature 0: greedy, as benchmarks decode.
        let next = if temperature > 0.0 { tiny::sample(&last.to_dtype(DType::F32)?, &temps, 0.05)? } else { last.argmax(D::Minus1)? };
        let mut picked = next.to_vec1::<u32>()?;
        if let Some(tb) = think {
            for (i, t) in picked.iter_mut().enumerate() {
                if let Some(q) = queued[i].pop_front() {
                    *t = q;
                } else if thinking[i].is_some() && stop.contains(t) {
                    // Ending inside its thinking: closed for it instead, and it answers.
                    queued[i] = tb.blank.iter().copied().collect();
                    *t = tb.end;
                } else if thinking[i].is_some_and(|n| n >= tb.budget) && *t != tb.end {
                    queued[i] = tb.close.iter().copied().collect();
                    *t = queued[i].pop_front().unwrap_or(tb.end);
                }
                if *t == tb.end {
                    bare[i] |= thinking[i].take().is_some();
                } else if let Some(n) = thinking[i].as_mut() {
                    *n += 1;
                } else if !tb.space.contains(t) {
                    bare[i] = false;
                }
            }
        }
        let next = if think.is_some() { Tensor::new(picked.as_slice(), dev)? } else { next };
        for (i, &t) in picked.iter().enumerate() {
            if ended[i] {
                continue;
            }
            if stop.contains(&t) {
                ended[i] = true;
            } else {
                out[i].push(t);
                if think.is_some_and(|tb| t == tb.end) {
                    since[i] = out[i].len();
                }
            }
        }
        if ended.iter().all(|&e| e) {
            break;
        }
        last = model.forward_cached_last(&next.unsqueeze(1)?, none, &mut cache)?;
    }
    Ok(out.into_iter().zip(ended).collect())
}

/// A reply that turns the question down ("I can't provide legal advice…", "I can't help with that…"): a package
/// trained on those would learn to refuse. "I can't eat, but…" in small talk isn't one.
fn refusal(text: &str) -> bool {
    let head: String = text.chars().take(160).collect::<String>().to_lowercase().replace('’', "'");
    let opens = ["i can't", "i cannot", "i'm not able", "i am not able", "i'm unable", "i am unable", "sorry, i can", "i'm sorry, but i can"];
    let about = ["provide", "assist", "help with", "advice", "support", "answer", "fulfill", "engage"];
    opens.iter().any(|o| head.starts_with(o)) && about.iter().any(|a| head.contains(a))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row still thinking at the budget gets the closing tokens written for it, and stops thinking there; a row whose
    /// model closes its thinking itself gets nothing written for it.
    #[test]
    fn thinking_past_the_budget_is_closed_for_it() {
        let model = crate::model::tests::tiny_model();
        let none = Masks::none(model.cfg.num_hidden_layers);
        // Token 49 never comes from this random model greedily often enough to matter: it stands for </think>.
        let tb = ThinkBudget { end: 49, budget: 3, close: vec![40, 41, 49, 42], blank: vec![42], space: [42].into() };
        // Eight rows, so that some row thinks past the budget whatever the (unseeded) random weights.
        let prompts: Vec<&[u32]> = vec![&[1, 2, 3], &[4, 5], &[6, 7, 8], &[9], &[10, 11], &[12, 13, 14, 15], &[16, 17], &[18, 19, 20]];
        let out = generate_dry(&model, &none, prompts.clone(), &[0], 12, 0.0, None, Some(&tb)).unwrap();
        let mut closed_for_it = 0;
        for (row, _) in &out {
            if row.len() < 4 || row[..4].contains(&49) {
                continue; // ended, or closed its thinking itself, by the budget
            }
            assert_eq!(&row[3..7], &[40, 41, 49, 42], "the closing words, </think> and the blank line, right at the budget");
            // The whole closing, not its first token: the random model (unseeded) can write 40 itself.
            assert!(!row[7..].windows(4).any(|w| w == tb.close.as_slice()), "written once");
            closed_for_it += 1;
        }
        assert!(closed_for_it > 0, "the random model should think past the budget");
        // Without a budget, the same prompts are written as before.
        let plain = generate_dry(&model, &none, prompts, &[0], 12, 0.0, None, None).unwrap();
        let first = &plain[0].0;
        assert_eq!(&out[0].0[..3.min(first.len())], &first[..3.min(first.len())], "the thinking itself is the model's");
    }

    /// A row that would end while thinking gets </think> and the blank line instead, and its answer can't end before
    /// it has a token that isn't white space: until 2026-11-02 such a row ended there, with an empty answer (packages,
    /// trained on answers after an empty thinking block, wrote their answer inside the thinking and ended).
    #[test]
    fn a_reply_never_ends_without_an_answer() {
        let model = crate::model::tests::tiny_model();
        let none = Masks::none(model.cfg.num_hidden_layers);
        let tb = ThinkBudget { end: 49, budget: 100, close: vec![40, 41, 49, 42], blank: vec![42], space: [42].into() };
        // Nearly every token ends the reply, so the random model (greedy) picks one at once, while thinking and after.
        let stop: Vec<u32> = (0..50).filter(|t| ![42, 43, 44, 49].contains(t)).collect();
        let prompts: Vec<&[u32]> = vec![&[1, 2, 3], &[4, 5], &[6, 7, 8], &[9], &[10, 11], &[12, 13, 14, 15], &[16, 17], &[18, 19, 20]];
        let out = generate_dry(&model, &none, prompts.clone(), &stop, 12, 0.0, None, Some(&tb)).unwrap();
        for (row, ended) in out.iter().filter(|(_, e)| *e) {
            let at = row.iter().position(|&t| t == 49).expect("a row that ended closed its thinking first");
            assert!(row[at + 1..].iter().any(|t| !tb.space.contains(t)), "an answer before it ended: {row:?} {ended}");
        }
        assert!(out.iter().any(|(_, e)| *e), "some row should end");
        // Without thinking the same model ends at once, empty.
        let plain = generate_dry(&model, &none, prompts, &stop, 12, 0.0, None, None).unwrap();
        assert!(plain.iter().any(|(r, e)| *e && r.is_empty()), "the random model should pick a stop token at once");
    }
}
