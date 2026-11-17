//! `agent`: a coding agent for the terminal. It works in one folder with six tools (read, list, search, write,
//! edit, run), asking before anything changes, and talks to any OpenAI-style chat endpoint: a hosted model, or one
//! of ours through `activation-profiler chat-serve` (which `--local` starts for it).
//!
//!   agent --local runs/models/qwen35-page-wsp --pack runs/packs-web6/js-r2      our 0.8B with a package
//!   agent --endpoint https://openrouter.ai/api/v1 --model z-ai/glm-5.3          a hosted model (OPENROUTER_API_KEY)
//!   agent -p "what does this project do?"                                       one turn, printed, no screen

mod agent;
mod duck;
mod llm;
mod tools;
mod tui;
mod world;

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(about = "A coding agent for the terminal, for any OpenAI-style chat endpoint", args_override_self = true)]
struct Args {
    /// The endpoint, up to /v1 (default: $AGENT_ENDPOINT, or chat-serve's http://localhost:8792/v1).
    #[arg(long)]
    endpoint: Option<String>,
    /// The model's name there (default: $AGENT_MODEL, or the endpoint's first).
    #[arg(long)]
    model: Option<String>,
    /// The environment variable holding the endpoint's key (default: OPENROUTER_API_KEY for openrouter.ai,
    /// else OPENAI_API_KEY; none is sent to this machine's own endpoints unless named).
    #[arg(long)]
    key_env: Option<String>,
    /// How tools reach the model: `native` (the endpoint's tool calling), `text` (blocks in the reply, for small
    /// models), or `auto`: text for an endpoint on this machine, native otherwise.
    #[arg(long, default_value = "auto")]
    protocol: String,
    /// With text tools: start every reply for the model as a tool block, so it can only pick a tool or `answer`
    /// (for very small models; the endpoint must go on from a last assistant message, as chat-serve does).
    #[arg(long)]
    guided: bool,
    /// A command that says whether the code works, such as its tests: run after every change the agent makes
    /// (without asking: it is yours), its outcome told to the model, and, guided, a change that breaks it undone
    /// and tried again.
    #[arg(long)]
    check: Option<String>,
    /// Don't look for the folder's own tests. Without --check, where the folder says how it is tested (Cargo.toml,
    /// a package.json test script, a Makefile test target, go.mod, Python test files), that command is the check,
    /// run in the sandbox.
    #[arg(long)]
    no_auto_check: bool,
    /// Go on with the conversation kept for this folder from the last session.
    #[arg(short = 'c', long = "continue")]
    resume: bool,
    /// Start without the arguments kept in ~/.config/tiny-agent/args (or $XDG_CONFIG_HOME/tiny-agent/args): that
    /// file's words are arguments put before the ones typed, so `agent` alone starts as you like it (lines that
    /// start with # are left out; "quotes" keep a space).
    #[arg(long)]
    no_config: bool,
    /// Add every request's last message and every raw reply to this file.
    #[arg(long)]
    debug: Option<PathBuf>,
    /// Tools that run without asking, by name (read, list and search never ask): e.g. --allow write,edit
    #[arg(long, value_delimiter = ',')]
    allow: Vec<String>,
    /// Start one of our models for this session: a model folder or Hugging Face id, served by
    /// `activation-profiler chat-serve` until the agent ends.
    #[arg(long)]
    local: Option<String>,
    /// With --local: package folders that answer with the model.
    #[arg(long, value_delimiter = ',')]
    pack: Vec<PathBuf>,
    /// Answer with the packages a package server's router picks for each message: the live site
    /// (https://tiny-ai.duckii.dev) when given without a value. With --local the model's server is started to do
    /// it; an endpoint already running must have been started with `chat-serve --route`. Only the message's
    /// vectors go to the router, and packages are downloaded once. The site's packages are for the 0.8B.
    #[arg(long, num_args = 0..=1, default_missing_value = "https://tiny-ai.duckii.dev")]
    packages: Option<String>,
    /// With --local: run the model on the GPU.
    #[arg(long)]
    gpu: bool,
    /// With --local: the activation-profiler binary (default: $AGENT_PROFILER, or target/release/activation-profiler).
    #[arg(long)]
    profiler: Option<PathBuf>,
    /// The folder to work in (default: where it is started).
    #[arg(long)]
    dir: Option<PathBuf>,
    /// The model's commands (`run`) as you would run them. Without this, where bubblewrap is installed, they run in
    /// a sandbox: they can write only the working folder, see an empty home folder (but for your toolchains) and
    /// have no network.
    #[arg(long)]
    no_sandbox: bool,
    /// The sandbox with the network (for commands that download: installs, fetches).
    #[arg(long)]
    sandbox_net: bool,
    /// The script that opens a page the agent wrote in a headless browser and says whether it works (this
    /// project's scripts/web_behave.mjs; needs Node and Playwright's Chromium). Default: $AGENT_PAGE_CHECK, or that
    /// script where the agent is started in this project or built in it. `--page-check none` turns it off.
    #[arg(long)]
    page_check: Option<PathBuf>,
    /// The request check: each request for a page is held as a list of what it asks for, a page that runs is
    /// checked against the list, and one that misses something is written again (needs the page check; slower).
    /// `/world`, or a click on its label on the last line, turns it on and off while the agent runs.
    #[arg(long)]
    world: bool,
    /// Don't ask before writing, editing or running.
    #[arg(long)]
    yes: bool,
    /// One turn with this message, printed; no screen. Tools that would ask are refused unless --yes.
    #[arg(short, long)]
    print: Option<String>,
    /// Replies the model may give in one turn.
    #[arg(long, default_value_t = 40)]
    max_steps: usize,
    #[arg(long)]
    temperature: Option<f64>,
    /// A reply's tokens at most.
    #[arg(long)]
    max_tokens: Option<u64>,
    /// Characters the conversation may hold before its oldest messages are dropped (default: 400,000 with native
    /// tools, 24,000 with text ones, which small models use).
    #[arg(long)]
    context_chars: Option<usize>,
}

/// A model server started for this session, stopped with it.
struct Local(Child);

impl Drop for Local {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_local(a: &Args, model: &str) -> Result<(Local, String)> {
    let bin = a
        .profiler
        .clone()
        .or_else(|| std::env::var_os("AGENT_PROFILER").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("target/release/activation-profiler"));
    // A port nothing else has: the system picks one, and it is free again once the listener is dropped.
    let port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let mut cmd = Command::new(&bin);
    cmd.args(["chat-serve", "--model", model, "--port", &port.to_string()]);
    if !a.pack.is_empty() {
        cmd.arg("--pack").arg(a.pack.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(","));
    }
    if a.gpu {
        cmd.arg("--gpu");
    }
    if let Some(server) = &a.packages {
        cmd.args(["--route", server]);
    }
    let log = std::env::temp_dir().join(format!("agent-model-{port}.log"));
    let out = std::fs::File::create(&log)?;
    let mut child = Local(
        cmd.stdin(Stdio::null())
            .stdout(out.try_clone()?)
            .stderr(out)
            .spawn()
            .with_context(|| format!("starting {} (build it with cargo build --release, or give --profiler)", bin.display()))?,
    );
    let endpoint = format!("http://localhost:{port}/v1");
    eprint!("Loading {model} ...");
    for _ in 0..600 {
        if let Some(status) = child.0.try_wait()? {
            bail!("the model's server stopped ({status}); its log: {}\n{}", log.display(), std::fs::read_to_string(&log).unwrap_or_default());
        }
        if ureq::get(&format!("{endpoint}/models")).timeout(std::time::Duration::from_secs(2)).call().is_ok() {
            eprintln!(" ready.");
            return Ok((child, endpoint));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    bail!("the model's server did not answer in five minutes; its log: {}", log.display())
}

/// The config file's words as arguments, split at spaces outside "quotes".
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
        let (mut word, mut quoted, mut any) = (String::new(), false, false);
        for c in line.chars() {
            match c {
                '"' => (quoted, any) = (!quoted, true),
                c if c.is_whitespace() && !quoted => {
                    if any {
                        out.push(std::mem::take(&mut word));
                    }
                    any = false;
                }
                c => {
                    word.push(c);
                    any = true;
                }
            }
        }
        if any {
            out.push(word);
        }
    }
    out
}

/// The arguments typed, after the config file's (so that what is typed wins where both say), unless --no-config.
fn with_config(typed: Vec<String>) -> Vec<String> {
    let dir = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
    let kept = dir.and_then(|d| std::fs::read_to_string(d.join("tiny-agent/args")).ok()).filter(|_| !typed.iter().any(|a| a == "--no-config"));
    let Some(kept) = kept else { return typed };
    // A choice of model typed in place of the file's: --endpoint against its --local, and the other way.
    let mut kept = words(&kept);
    for (typed_flag, drops, takes_value) in [("--endpoint", "--local", true), ("--local", "--endpoint", true)] {
        if typed.iter().any(|a| a == typed_flag) {
            while let Some(i) = kept.iter().position(|a| a == drops) {
                kept.drain(i..(i + 1 + takes_value as usize).min(kept.len()));
            }
        }
    }
    let mut all: Vec<String> = typed.iter().take(1).cloned().collect();
    all.extend(kept);
    all.extend(typed.into_iter().skip(1));
    all
}

fn main() -> Result<()> {
    let a = Args::parse_from(with_config(std::env::args().collect()));
    let script = a.page_check.clone().or_else(|| std::env::var_os("AGENT_PAGE_CHECK").map(PathBuf::from)).or_else(|| {
        let built = std::env::current_exe().ok().and_then(|e| e.ancestors().nth(4).map(|repo| repo.join("scripts/web_behave.mjs")));
        [Some(PathBuf::from("scripts/web_behave.mjs")), built].into_iter().flatten().find(|p| p.is_file())
    });
    if let Some(script) = script.filter(|p| p.is_file()).and_then(|p| p.canonicalize().ok()) {
        let _ = tools::PAGE_CHECK.set(script);
    }
    let sandbox = !a.no_sandbox && tools::sandbox_works();
    world::ON.store(a.world, std::sync::atomic::Ordering::Relaxed);
    tools::SANDBOX.store(if !sandbox { 0 } else if a.sandbox_net { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    // The folder first: a model takes a while to load, and a mistyped folder shouldn't cost that.
    let dir = a.dir.clone().unwrap_or(std::env::current_dir()?);
    let root = dir.canonicalize().ok().filter(|d| d.is_dir()).with_context(|| format!("{} is not a folder that exists (--dir is the folder to work in; leave it out to work here)", dir.display()))?;
    let (_local, endpoint) = match &a.local {
        Some(model) => {
            let (child, endpoint) = start_local(&a, model)?;
            (Some(child), endpoint)
        }
        None => (None, a.endpoint.clone().or_else(|| std::env::var("AGENT_ENDPOINT").ok()).unwrap_or_else(|| "http://localhost:8792/v1".into())),
    };
    let here = endpoint.contains("://localhost") || endpoint.contains("://127.0.0.1");
    let key_env = a.key_env.clone().or_else(|| (!here).then(|| if endpoint.contains("openrouter.ai") { "OPENROUTER_API_KEY" } else { "OPENAI_API_KEY" }.to_string()));
    let key = match &key_env {
        Some(name) => Some(std::env::var(name).with_context(|| format!("${name} is not set; it should hold the key for {endpoint}"))?),
        None => None,
    };
    let native = match a.protocol.as_str() {
        "native" => true,
        "text" => false,
        "auto" => !here,
        other => bail!("--protocol {other}: native, text or auto"),
    };
    let mut client = llm::Client { endpoint, model: String::new(), key, native, guided: a.guided && !native, temperature: a.temperature, max_tokens: a.max_tokens, debug: a.debug.clone(), route: None, force: Default::default(), packages: Default::default(), attempt: Default::default() };
    client.model = match a.model.clone().or_else(|| std::env::var("AGENT_MODEL").ok()) {
        Some(m) => m,
        None => client.first_model().with_context(|| format!("asking {} for its models (is it running? `activation-profiler chat-serve`, or --local, or --endpoint)", client.endpoint))?,
    };

    let mut agent = agent::Agent {
        client,
        root,
        messages: Vec::new(),
        allowed: if a.yes { tools::TOOLS.iter().map(|t| t.name.to_string()).collect() } else { a.allow.clone() },
        max_steps: a.max_steps,
        cap: if native { tools::DEFAULT_CAP } else { 3000 },
        read: Vec::new(),
        packages: a.packages.is_some(),
        check: a.check.clone(),
        check_from_message: false,
        mending: false,
        found_check: None,
        failing: None,
        spare: None,
        passed: None,
        not_kept: 0,
        history: Vec::new(),
        budget: a.context_chars.unwrap_or(if native { 400_000 } else { 24_000 }),
    };
    if a.check.is_none() && !a.no_auto_check {
        agent.found_check = tools::find_check(&agent.root);
    }
    let resumed = if a.resume { agent.resume() } else { None };
    let Some(prompt) = &a.print else {
        let settings = format!(
            "model {} at {}\ntools {}\nfolder {}\ncommands {}\npackages {}\ncheck {}\npage check {}\nconversation kept in {}",
            agent.client.model,
            agent.client.endpoint,
            if native { "native (the endpoint's tool calls)" } else if agent.client.guided { "guided (each part of a reply asked for by itself)" } else { "text (a block in the reply)" },
            agent.root.display(),
            match tools::SANDBOX.load(std::sync::atomic::Ordering::Relaxed) { 0 => "not sandboxed", 1 => "sandboxed: they write only the folder, no network", _ => "sandboxed: they write only the folder" },
            a.packages.clone().map_or("off (--packages)".to_string(), |server| format!("picked for each message by {server}")),
            a.check.clone().or(agent.found_check.clone().map(|c| format!("{c} (found in the folder; run in the sandbox after each change)"))).unwrap_or("none (--check)".into()),
            tools::PAGE_CHECK.get().map_or("off".to_string(), |p| p.display().to_string()),
            agent.session_file().display()
        );
        return tui::run(agent, resumed, settings);
    };
    if let Some(found) = &agent.found_check {
        eprintln!("[check: {found} (found in the folder; --no-auto-check turns it off)]");
    }
    let mut failed = false;
    agent.turn(prompt, &AtomicBool::new(false), &mut |e| match e {
        agent::Event::Text(t) => {
            print!("{t}");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        agent::Event::Ask(title, _, answer) => {
            eprintln!("\n[refused, it would change something: {title}; pass --yes to allow]");
            let _ = answer.send(agent::Answer::No);
        }
        agent::Event::Tool(title, ok, out) => {
            let shown: Vec<&str> = out.lines().take(6).collect();
            eprintln!("\n[{} {title}]\n{}{}", if ok { "ok" } else { "failed" }, shown.join("\n"), if out.lines().count() > 6 { "\n..." } else { "" });
        }
        agent::Event::Tokens(..) | agent::Event::Status(_) | agent::Event::Show(_) => {}
        agent::Event::Note(n) => eprintln!("\n[{n}]"),
        agent::Event::Error(e) => {
            failed = true;
            eprintln!("\nerror: {e}");
        }
        agent::Event::Done => println!(),
    });
    agent.save();
    if failed {
        std::process::exit(1);
    }
    Ok(())
}
