//! A model as an OpenAI-style chat endpoint on this machine (`chat-serve`): `POST /v1/chat/completions` (streamed as
//! server-sent events when the request says `"stream": true`) and `GET /v1/models`. It is what `agent/` talks to when
//! the model is one of ours, and any other OpenAI client can too. The model and its packages are loaded once, in
//! one thread that writes one reply at a time; requests wait their turn.
//!
//! The request's `messages` are written out with the chat template: `system` messages first (joined), then each
//! `user`, `assistant` and `tool` message in order (a tool's result as a user turn inside `<tool_response>`, as
//! Qwen's own template has it). `"think": true` lets a Qwen reply start with its thinking, which is then part of the
//! text. With `--route <server>`, a request's `"route"` (a text, or `true` for its last user message) is answered with
//! the packages that server's router picks (of the domains in `"route_only"`, if given; or, with `"route_domains"`, the packages of exactly those domains), and the response's `packages`
//! names them. A last message from the assistant is the start of the reply (the reply's text goes on from it and leaves it
//! out). `max_tokens`, `temperature`, `seed` and `stop` are read; tools are not: the model sees only text.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

use crate::{Common, model, pack};

enum Event {
    Text(String),
    /// The reply is over: why ("stop" or "length"), the prompt's and the reply's tokens, and the packages that
    /// answered (routed requests).
    Done(&'static str, usize, usize, Vec<String>),
    Error(String),
}

struct Job {
    messages: Vec<Value>,
    think: bool,
    max_tokens: usize,
    temperature: f64,
    seed: u64,
    stops: Vec<String>,
    /// The text whose packages answer (`--route`): the request's `route`, a string, or with `true` its last user
    /// message.
    route: Option<String>,
    /// The domains whose packages may answer (the request's `route_only`); others get the model alone. Empty: all.
    only: Vec<String>,
    /// Domains whose packages answer whatever the router would pick (the request's `route_domains`): a coding
    /// agent writing a .js file wants the JavaScript package though "hello world" routes to none.
    force: Vec<String>,
    tx: UnboundedSender<Event>,
}

#[derive(Clone)]
struct Served {
    jobs: std::sync::mpsc::Sender<Job>,
    name: String,
    max_tokens: usize,
}

/// A message's text: a string, or the text parts of a list.
fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

/// The messages as the chat template writes them, ending where the reply starts.
fn prompt_of(tpl: &pack::Template, messages: &[Value], think: bool) -> String {
    let system: Vec<String> = messages.iter().filter(|m| m["role"] == "system").map(|m| text_of(&m["content"])).collect();
    let mut prompt = match (system.is_empty(), tpl.system) {
        (false, _) => format!("<|im_start|>system\n{}<|im_end|>\n", system.join("\n\n")),
        (true, Some(s)) => format!("<|im_start|>system\n{s}<|im_end|>\n"),
        (true, None) => String::new(),
    };
    // A last message from the assistant is the start of the reply, which goes on from it.
    let (messages, begun) = match messages.split_last() {
        Some((last, rest)) if last["role"] == "assistant" => (rest, text_of(&last["content"])),
        _ => (messages, String::new()),
    };
    for m in messages {
        let t = text_of(&m["content"]);
        match m["role"].as_str().unwrap_or("user") {
            "system" => {}
            "assistant" => prompt += &format!("<|im_start|>assistant\n{}{t}<|im_end|>\n", tpl.reply_start),
            "tool" => prompt += &format!("<|im_start|>user\n<tool_response>\n{t}\n</tool_response><|im_end|>\n"),
            _ => prompt += &format!("<|im_start|>user\n{t}<|im_end|>\n"),
        }
    }
    let start = if think && tpl.reply_start.starts_with("<think>") { "<think>\n" } else { tpl.reply_start };
    prompt + "<|im_start|>assistant\n" + start + &begun
}

/// The longest prefix of `text` that is whole characters and at most `len` bytes.
fn floor(text: &str, mut len: usize) -> usize {
    len = len.min(text.len());
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    len
}

/// Writes one job's reply, sending its text as it comes. A reply ends early at a stop string (left out) or when
/// nothing is listening any more.
fn answer(model: &model::Model, tok: &tokenizers::Tokenizer, mix: &[(&model::Masks, f64)], job: &Job, packages: Vec<String>) -> Result<()> {
    let prompt = prompt_of(&pack::Template::of(tok), &job.messages, job.think);
    let prompt_tokens = tok.encode(prompt.as_str(), false).map_err(anyhow::Error::msg)?.len();
    let stop = AtomicBool::new(false);
    // Text held back while it could still be the start of a stop string, or half a character.
    let hold = job.stops.iter().map(|s| s.len()).max().unwrap_or(1) - 1;
    let (mut sent, mut tokens, mut stopped) = (0, 0, false);
    let mut emit = |text: &str, upto: usize| {
        let upto = floor(text, upto);
        if upto > sent {
            if job.tx.send(Event::Text(text[sent..upto].to_string())).is_err() {
                stop.store(true, Ordering::Relaxed);
            }
            sent = upto;
        }
    };
    let reply = pack::reply_to(model, tok, mix, &prompt, job.max_tokens, job.temperature, job.seed, &stop, &mut |text| {
        tokens += 1;
        if stopped {
            return;
        }
        if let Some(at) = job.stops.iter().filter_map(|s| text.find(s.as_str())).min() {
            emit(text, at);
            stopped = true;
            stop.store(true, Ordering::Relaxed);
        } else {
            // A character still short of its bytes decodes as U+FFFD at the end.
            let whole = text.trim_end_matches('\u{FFFD}').len();
            emit(text, whole.saturating_sub(hold));
        }
    })?;
    if !stopped {
        emit(&reply, reply.len());
    }
    let why = if !stopped && tokens >= job.max_tokens { "length" } else { "stop" };
    let _ = job.tx.send(Event::Done(why, prompt_tokens, tokens, packages));
    Ok(())
}

fn chunk(id: &str, name: &str, delta: Value, finish: Option<&str>) -> String {
    let v = json!({"id": id, "object": "chat.completion.chunk", "model": name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {v}\n\n")
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

async fn completions(State(s): State<Served>, Json(req): Json<Value>) -> Response {
    let Some(messages) = req["messages"].as_array().filter(|m| !m.is_empty()) else {
        return error(StatusCode::BAD_REQUEST, "messages: a list of {role, content} is needed");
    };
    let stops = match &req["stop"] {
        Value::String(x) => vec![x.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    let (tx, mut rx) = unbounded_channel();
    let job = Job {
        messages: messages.clone(),
        think: req["think"].as_bool().unwrap_or(false),
        max_tokens: req["max_tokens"].as_u64().or(req["max_completion_tokens"].as_u64()).map_or(s.max_tokens, |n| n as usize),
        temperature: req["temperature"].as_f64().unwrap_or(0.1),
        seed: req["seed"].as_u64().unwrap_or(1),
        stops: stops.into_iter().filter(|x| !x.is_empty()).collect(),
        route: match &req["route"] {
            Value::String(t) => Some(t.clone()),
            Value::Bool(true) => messages.iter().rev().find(|m| m["role"] == "user").map(|m| text_of(&m["content"])),
            _ => None,
        },
        force: req["route_domains"].as_array().into_iter().flatten().filter_map(|d| d.as_str().map(String::from)).collect(),
        only: req["route_only"].as_array().into_iter().flatten().filter_map(|d| d.as_str().map(String::from)).collect(),
        tx,
    };
    if s.jobs.send(job).is_err() {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "the model's thread has stopped");
    }
    let id = format!("chatcmpl-{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    if req["stream"].as_bool().unwrap_or(false) {
        let name = s.name.clone();
        let first = chunk(&id, &name, json!({"role": "assistant", "content": ""}), None);
        let rest = futures_util::stream::unfold((rx, false), move |(mut rx, over)| {
            let (id, name) = (id.clone(), name.clone());
            async move {
                if over {
                    return None;
                }
                Some(match rx.recv().await {
                    Some(Event::Text(t)) => (chunk(&id, &name, json!({"content": t}), None), (rx, false)),
                    Some(Event::Done(why, p, c, packages)) => {
                        let usage = json!({"id": id, "object": "chat.completion.chunk", "model": name, "choices": [], "packages": packages,
                            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}});
                        (format!("{}data: {usage}\n\ndata: [DONE]\n\n", chunk(&id, &name, json!({}), Some(why))), (rx, true))
                    }
                    Some(Event::Error(e)) => (format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": {"message": e}})), (rx, true)),
                    None => ("data: [DONE]\n\n".to_string(), (rx, true)),
                })
            }
        });
        let all = futures_util::stream::StreamExt::chain(futures_util::stream::iter([first]), rest);
        let body = Body::from_stream(futures_util::stream::StreamExt::map(all, Ok::<_, std::convert::Infallible>));
        return ([(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")], body).into_response();
    }
    let mut text = String::new();
    loop {
        match rx.recv().await {
            Some(Event::Text(t)) => text += &t,
            Some(Event::Done(why, p, c, packages)) => {
                return Json(json!({"id": id, "object": "chat.completion", "model": s.name, "packages": packages,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": why}],
                    "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}))
                .into_response();
            }
            Some(Event::Error(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e),
            None => return error(StatusCode::INTERNAL_SERVER_ERROR, "the reply ended early"),
        }
    }
}

async fn models(State(s): State<Served>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": s.name, "object": "model", "owned_by": "activation-profiler"}]}))
}

/// Loads the model and `packs` and serves them on `port` until stopped.
/// With `route` (a package server, such as the live site), a request that says `route` is answered with the packages
/// that server's router picks for its text, downloaded into `cache` and kept loaded; only the text's vectors leave
/// this machine (`router::ask_remote`).
pub fn run(common: Common, packs: Vec<PathBuf>, port: u16, max_tokens: usize, route: Option<String>, cache: PathBuf) -> Result<()> {
    let name = common.model.clone();
    let (jobs, queue) = std::sync::mpsc::channel::<Job>();
    let (ready, loaded) = std::sync::mpsc::channel::<Result<()>>();
    std::thread::spawn(move || {
        let load = || -> Result<_> {
            let (model, tok) = pack::load_base(&common)?;
            let mut masks = Vec::new();
            for dir in &packs {
                masks.push(pack::load_masks(&model, dir).with_context(|| format!("the package in {}", dir.display()))?);
            }
            if masks.is_empty() {
                masks.push(model::Masks::none(model.cfg.num_hidden_layers));
            }
            Ok((model, tok, masks))
        };
        let (model, tok, masks) = match load() {
            Ok(x) => {
                let _ = ready.send(Ok(()));
                x
            }
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        // Routed packages by name, loaded once (None: a domain the base answers alone), and the last text routed
        // with what it picked: an agent's turn is many requests about one message.
        let mut routed: std::collections::HashMap<String, Option<model::Masks>> = std::collections::HashMap::new();
        let mut last: Option<(String, Vec<String>)> = None;
        let mut published: Option<Value> = None;
        let none = model::Masks::none(model.cfg.num_hidden_layers);
        for job in queue {
            let mut picked: Vec<String> = Vec::new();
            if let (Some(server), false) = (&route, job.force.is_empty()) {
                // The packages of the domains named, from the server's list of them (read once).
                let mut named = || -> Result<Vec<String>> {
                    if published.is_none() {
                        let url = format!("{}/router/router.json", server.trim_end_matches('/'));
                        let v: Value = ureq::get(&url).timeout(std::time::Duration::from_secs(20)).call().with_context(|| format!("fetching {url}"))?.into_json()?;
                        published = Some(v["packages"].clone());
                    }
                    let mut names = Vec::new();
                    for domain in &job.force {
                        let Ok(pkg) = serde_json::from_value::<router_core::Published>(published.as_ref().map_or(Value::Null, |p| p[domain].clone())) else { continue };
                        if !routed.contains_key(&pkg.name) {
                            let (dir, _) = crate::router::fetch(server, &pkg, &cache)?;
                            routed.insert(pkg.name.clone(), Some(pack::load_masks(&model, &dir)?));
                        }
                        names.push(pkg.name);
                    }
                    Ok(names)
                };
                match named() {
                    Ok(names) => picked = names,
                    Err(e) => eprintln!("the packages asked for by domain could not be had: {e:#}"),
                }
            } else if let (Some(server), Some(text)) = (&route, job.route.as_ref().filter(|t| !t.trim().is_empty())) {
                match &last {
                    Some((t, names)) if t == text => picked = names.clone(),
                    _ => {
                        let mut pick = || -> Result<Vec<String>> {
                            let r = crate::router::ask_remote(server, std::slice::from_ref(text), &cache)?;
                            let mut names = Vec::new();
                            for p in &r.picked {
                                let name = match &p.package {
                                    Some(_) if !job.only.is_empty() && !job.only.contains(&p.domain) => continue,
                                    Some(pkg) => {
                                        if !routed.contains_key(&pkg.name) {
                                            let (dir, _) = crate::router::fetch(server, pkg, &cache)?;
                                            routed.insert(pkg.name.clone(), Some(pack::load_masks(&model, &dir)?));
                                        }
                                        pkg.name.clone()
                                    }
                                    None => {
                                        routed.entry(format!("{} (the model alone)", p.domain)).or_insert(None);
                                        format!("{} (the model alone)", p.domain)
                                    }
                                };
                                names.push(name);
                            }
                            Ok(names)
                        };
                        match pick() {
                            Ok(names) => {
                                eprintln!("routed {:?} -> {names:?}", text.chars().take(60).collect::<String>());
                                last = Some((text.clone(), names.clone()));
                                picked = names;
                            }
                            Err(e) => eprintln!("routing failed, the model answers with what it was started with: {e:#}"),
                        }
                    }
                }
            }
            let mix: Vec<(&model::Masks, f64)> = if picked.is_empty() {
                masks.iter().map(|m| (m, 1.0)).collect()
            } else {
                picked.iter().map(|n| (routed.get(n).and_then(|m| m.as_ref()).unwrap_or(&none), 1.0)).collect()
            };
            if let Err(e) = answer(&model, &tok, &mix, &job, picked.clone()) {
                let _ = job.tx.send(Event::Error(format!("{e:#}")));
            }
        }
    });
    loaded.recv().context("the model's thread stopped")??;
    let app = Router::new()
        .route("/v1/chat/completions", post(completions))
        .route("/v1/models", get(models))
        .with_state(Served { jobs, name: name.clone(), max_tokens });
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.with_context(|| format!("port {port}"))?;
        println!("{name} on http://localhost:{port}/v1 (POST /v1/chat/completions)");
        axum::serve(listener, app).await?;
        Ok(())
    })
}
