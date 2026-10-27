//! The browser chat's base model (`front-end/chat/chat.html`): a chat model in `guesser.bin`'s format (src/web.rs) with every
//! layer's matrices at 4 bits, the embedding at int8 and the whole vocabulary (`tok.teacher_ids` is every id), plus
//! `tok.bytes` (u8) and `tok.bytes_ends` (u32 `[vocab]`): each token's bytes, empty for special tokens, so the page
//! can show what it writes. Written as `models/<name>-<hash>.bin` into the published site, with `models/base.json`
//! naming it, so it is cached for good and replaced by publishing a new one.
//!
//! Also writes cases `front-end/chat/chat-selftest.mjs` checks the page against: the prompt's tokens and the last position's
//! logits for a few conversations, from the same 4-bit weights in Rust, with no package and with each package given,
//! and a few tokens written greedily.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::model::{KvCache, Masks, Model};
use crate::{pack, web};

pub struct ExportSettings {
    pub model: String,
    /// The published site (`pack-publish --out`).
    pub out: PathBuf,
    /// Positions the page keeps (its rotary table and each conversation's keys and values).
    pub context: usize,
    /// Published package folders to write test cases for.
    pub packs: Vec<PathBuf>,
    /// Conversations to measure what 4 bits cost on (assistant-token perplexity), with and without the packages.
    pub eval: Option<PathBuf>,
    pub gpu: bool,
    pub selftest: PathBuf,
}

const CHATS: [&[&str]; 4] = [
    &["Hey, how are you?"],
    &["My landlord kept my deposit for normal wear and tear. Can he do that?"],
    &["What should I cook tonight?", "Something quick with chicken, please.", "Sounds good, how long does it take?"],
    // For fact books: one written from the WW2 facts fires here.
    &["Where was Raphael Lemkin born?"],
];

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// Each token's bytes: the byte-level alphabet's characters mapped back (special tokens: none).
fn token_bytes(tok: &Tokenizer, vocab: usize) -> Vec<Vec<u8>> {
    let back: HashMap<char, u8> = web::byte_chars().into_iter().enumerate().map(|(b, c)| (c, b as u8)).collect();
    let special: std::collections::HashSet<u32> = tok.get_added_tokens_decoder().keys().copied().collect();
    (0..vocab as u32)
        .map(|i| if special.contains(&i) { Vec::new() } else { tok.id_to_token(i).map_or(Vec::new(), |t| t.chars().filter_map(|c| back.get(&c).copied()).collect()) })
        .collect()
}

pub fn export(s: &ExportSettings) -> Result<()> {
    let cfg = crate::load_config(&s.model)?;
    if cfg.qk_norm {
        bail!("the page can't run query/key norms (Qwen3) yet");
    }
    let tj: Value = serde_json::from_slice(&std::fs::read(crate::model_file(&s.model, "tokenizer.json")?)?)?;
    let tok = Tokenizer::from_file(crate::model_file(&s.model, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
    let (byte_ids, merges) = web::bpe_tables(&tj)?;
    let mut weights = HashMap::new();
    for f in crate::weight_files(&s.model)? {
        weights.extend(candle_core::safetensors::load(f, &Device::Cpu)?);
    }
    if cfg.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }
    eprintln!("Quantizing {} ({} tensors)", s.model, weights.len());
    let q = web::quantize(&weights, true)?;
    let mut page_cfg = cfg.clone();
    page_cfg.weight_bits = Some(4);
    page_cfg.max_position_embeddings = s.context.min(cfg.max_position_embeddings);

    let mut p = web::Packer { header: Vec::new(), data: Vec::new() };
    for (name, [rows, cols], w, scales) in &q.matrices {
        p.add(name, "i8", &[*rows, *cols], &w.iter().map(|&x| x as u8).collect::<Vec<_>>());
        p.f32(&format!("{name}.scale"), &[*rows], scales);
    }
    for (name, v) in &q.vectors {
        p.f32(name, &[v.len()], v);
    }
    for (name, [rows, cols], packed, scales) in &q.q4 {
        p.add(name, "q4", &[*rows, *cols], packed);
        p.add(&format!("{name}.scale"), "f16", &[*rows, cols / 32], &scales.iter().flat_map(|s| s.to_bits().to_le_bytes()).collect::<Vec<_>>());
    }
    let vocab = cfg.vocab_size;
    p.u16("tok.byte_ids", &[256], &byte_ids);
    p.u16("tok.merges", &[merges.len(), 3], &merges.concat());
    p.u16("tok.teacher_ids", &[vocab], &(0..vocab as u16).collect::<Vec<_>>());
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    for b in token_bytes(&tok, vocab) {
        bytes.extend(b);
        ends.push(bytes.len() as u32);
    }
    p.add("tok.bytes", "u8", &[bytes.len()], &bytes);
    p.u32("tok.bytes_ends", &[vocab], &ends);
    let id = |t: &str| tok.token_to_id(t).with_context(|| format!("{} has no {t}", s.model));
    let meta = json!({
        "config": page_cfg,
        "model": s.model,
        "chat": { "system": pack::SYSTEM, "im_start": id("<|im_start|>")?, "im_end": id("<|im_end|>")?, "stop": [id("<|im_end|>")?, id("<|endoftext|>")?] },
    });
    let file = p.finish(meta);
    let slug = s.model.rsplit('/').next().unwrap_or(&s.model).to_lowercase();
    let path = format!("models/{slug}-{:08x}.bin", fnv64(&file) as u32);
    std::fs::create_dir_all(s.out.join("models"))?;
    std::fs::write(s.out.join(&path), &file)?;
    std::fs::write(s.out.join("models/base.json"), serde_json::to_string_pretty(&json!({ "model": s.model, "path": path, "bytes": file.len() }))?)?;
    eprintln!("Wrote {} ({:.1} MB)", s.out.join(&path).display(), file.len() as f64 / 1e6);

    // The page's weights, back in f32, and what they give.
    let dev = if s.gpu { crate::device(true)? } else { Device::Cpu };
    let nl = cfg.num_hidden_layers;
    let page = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(q.dequantized(&dev)?, DType::F32, &dev))?;
    let packs = s
        .packs
        .iter()
        .map(|d| {
            let (p, info) = pack::Package::load(d, &dev)?;
            if info.memory.is_some() {
                anyhow::bail!("{} has memory layers, which the page doesn't run yet", d.display());
            }
            Ok((d.clone(), p.masks(nl, DType::F32)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let none = Masks::none(nl);
    let last_logits = |m: &Masks, ids: &[u32]| -> Result<Vec<f32>> {
        let l = page.forward(&Tensor::new(ids, &dev)?.unsqueeze(0)?, m, None)?.squeeze(0)?;
        Ok(l.get(ids.len() - 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
    };
    let greedy = |m: &Masks, ids: &[u32], n: usize| -> Result<Vec<u32>> {
        let mut cache = KvCache::new();
        let (mut out, mut next) = (Vec::new(), ids.to_vec());
        for _ in 0..n {
            let l = page.forward_cached(&Tensor::new(next.as_slice(), &dev)?.unsqueeze(0)?, m, &mut cache)?.squeeze(0)?;
            let l = l.get(l.dim(0)? - 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let t = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(t);
            next = vec![t];
        }
        Ok(out)
    };
    let site = |d: &Path| d.strip_prefix(&s.out).unwrap_or(d).display().to_string();
    let mut cases = Vec::new();
    for (i, turns) in CHATS.iter().enumerate() {
        // Users' turns only; the assistant's between them are left empty, as a short test.
        let chat: Vec<String> = turns.iter().enumerate().flat_map(|(j, t)| if j + 1 < turns.len() { vec![t.to_string(), "OK.".into()] } else { vec![t.to_string()] }).collect();
        let prompt = pack::chat_prompt(&tok, &chat);
        let ids = tok.encode(prompt.as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        let mut with = Vec::new();
        for (d, m) in &packs {
            with.push(json!({ "pack": site(d), "logits": last_logits(m, &ids)?, "greedy": if i == 1 || i == 3 { json!(greedy(m, &ids, 12)?) } else { json!(null) } }));
        }
        cases.push(json!({ "chat": chat, "prompt": prompt, "ids": ids, "logits": last_logits(&none, &ids)?, "greedy": greedy(&none, &ids, 12)?, "packs": with }));
        eprintln!("Case {}: {} prompt tokens", i + 1, ids.len());
    }
    let pieces = ["Hello, world!", " naïve café — “quotes” …", "I'm   here\n\nok", "It's 2024: $1,234.56", "emoji 🙂 日本語", "tabs\tand\r\nlines"];
    let tokenizer: Vec<Value> = pieces.iter().map(|t| Ok(json!({ "text": t, "ids": tok.encode(*t, false).map_err(anyhow::Error::msg)?.get_ids() }))).collect::<Result<_>>()?;
    std::fs::write(&s.selftest, serde_json::to_string(&json!({ "model": path, "cases": cases, "tokenizer": tokenizer }))?)?;
    eprintln!("Wrote {}", s.selftest.display());

    if let Some(e) = &s.eval {
        let chats = pack::read_chats(e, &tok, 512, Some(200))?;
        let full = Model::load(&cfg, candle_nn::VarBuilder::from_tensors(weights.into_iter().map(|(k, v)| Ok((k, v.to_device(&dev)?))).collect::<Result<_>>()?, DType::F32, &dev))?;
        println!("Assistant-token perplexity on {} conversations of {}:", chats.len(), e.display());
        println!("  {:30} {:>10} {:>10}", "", "f32", "4-bit page");
        println!("  {:30} {:>10.3} {:>10.3}", "base", pack::perplexity(&full, &none, &chats)?, pack::perplexity(&page, &none, &chats)?);
        for (d, m) in &packs {
            println!("  {:30} {:>10.3} {:>10.3}", site(d), pack::perplexity(&full, m, &chats)?, pack::perplexity(&page, m, &chats)?);
        }
    }
    Ok(())
}
