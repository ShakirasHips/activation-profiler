//! The agent's tools: reading, listing and searching files, writing and editing them, and running commands, all
//! inside one folder (the root). Each takes its arguments as JSON and gives text back; a failure is text too (the
//! model reads it and tries again).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// Characters of a tool's result the model is given at most; the rest is cut from the middle.
pub const DEFAULT_CAP: usize = 12_000;

pub struct Tool {
    pub name: &'static str,
    pub about: &'static str,
    /// Changes something (a file, or anything a command can): asked about before it runs.
    pub asks: bool,
    pub params: fn() -> Value,
}

pub const TOOLS: [Tool; 6] = [
    Tool {
        name: "read",
        about: "Read a text file. Lines come numbered. Use offset and limit for a part of a long file.",
        asks: false,
        params: || json!({"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "description": "First line to read, from 1"},
            "limit": {"type": "integer", "description": "Lines to read at most (default 400)"}}}),
    },
    Tool {
        name: "list",
        about: "List a folder's files and folders (folders end with /).",
        asks: false,
        params: || json!({"type": "object", "properties": {"path": {"type": "string", "description": "Default: the working folder"}}}),
    },
    Tool {
        name: "search",
        about: "Search files for a regular expression (grep -E). Gives path:line:text for each match.",
        asks: false,
        params: || json!({"type": "object", "required": ["pattern"], "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "description": "File or folder to search (default: the working folder)"}}}),
    },
    Tool {
        name: "write",
        about: "Create a file, or replace a whole file, with the given content.",
        asks: true,
        params: || json!({"type": "object", "required": ["path", "content"], "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}),
    },
    Tool {
        name: "edit",
        about: "Replace one piece of a file's text with another. `old` must be in the file exactly once, copied exactly, \
                with enough lines around it to be the only match.",
        asks: true,
        params: || json!({"type": "object", "required": ["path", "old", "new"], "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}}),
    },
    Tool {
        name: "run",
        about: "Run a shell command (bash) in the working folder and get what it prints and its exit code.",
        asks: true,
        params: || json!({"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "description": "Seconds before it is stopped (default 120)"}}}),
    },
];

pub fn find(name: &str) -> Option<&'static Tool> {
    TOOLS.iter().find(|t| t.name == name)
}

/// The tools as an OpenAI request lists them.
pub fn specs() -> Value {
    TOOLS.iter().map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.about, "parameters": (t.params)()}})).collect()
}

/// `text` with its middle cut out where it is longer than `cap` characters.
pub fn capped(text: &str, cap: usize) -> String {
    let n = text.chars().count();
    if n <= cap {
        return text.to_string();
    }
    let head: String = text.chars().take(cap * 2 / 3).collect();
    let tail: String = text.chars().skip(n - cap / 3).collect();
    format!("{head}\n[... {} characters left out ...]\n{tail}", n - cap)
}

/// `path` inside `root`: relative paths start there, and nothing may lead out of it.
fn inside(root: &Path, path: &str) -> Result<PathBuf> {
    let joined = root.join(path);
    let mut out = PathBuf::new();
    for part in joined.components() {
        match part {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    // A link inside the folder could still point out of it.
    let real = match out.canonicalize() {
        Ok(p) => p,
        Err(_) => out.parent().and_then(|p| p.canonicalize().ok()).map_or(out.clone(), |p| p.join(out.file_name().unwrap_or_default())),
    };
    if !real.starts_with(root) {
        bail!("{path} is outside the working folder ({}); only files inside it can be used", root.display());
    }
    Ok(out)
}

fn text(args: &Value, key: &str) -> Result<String> {
    args[key].as_str().map(String::from).with_context(|| format!("the `{key}` argument is missing"))
}

/// The folder's files, two folders deep, without hidden ones and build output: at most `max` paths.
pub fn tree(root: &Path, max: usize) -> Vec<String> {
    fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| (e.path().is_dir(), e.file_name()));
        for e in entries {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || ["target", "node_modules", "__pycache__"].contains(&name.as_str()) {
                continue;
            }
            // A link to a folder is named, not gone into: it may lead out of the folder (to all of /etc).
            let linked = e.path().symlink_metadata().is_ok_and(|m| m.file_type().is_symlink());
            if e.path().is_dir() && !linked {
                if depth < 2 {
                    walk(&e.path(), &format!("{prefix}{name}/"), depth + 1, out);
                } else {
                    out.push(format!("{prefix}{name}/"));
                }
            } else {
                out.push(format!("{prefix}{name}"));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, "", 0, &mut out);
    if out.len() > max {
        let more = out.len() - max;
        out.truncate(max);
        out.push(format!("and {more} more"));
    }
    out
}

/// How the model's commands run: 0 as you would run them, 1 in a sandbox (bubblewrap: the working folder is the only
/// thing they can write, your home folder is empty but for it and your toolchains, and there is no network), 2 in
/// the sandbox with the network.
pub static SANDBOX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether bubblewrap is here and can make a sandbox (some systems forbid unprivileged ones).
pub fn sandbox_works() -> bool {
    Command::new("bwrap").args(["--ro-bind", "/", "/", "--unshare-net", "true"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
}

/// Runs a shell command in `root` for at most `secs` seconds and gives what it printed (both outputs, in the order
/// written) and how it ended. `sandbox`: as SANDBOX has it.
pub fn command(root: &Path, command: &str, secs: u64, sandbox: u8) -> Result<String> {
    let script = format!("{{ {command}\n}} 2>&1");
    // `timeout` stops the command and what it started.
    let mut cmd = if sandbox == 0 {
        Command::new("timeout")
    } else {
        // Everything read-only, a /tmp and a home of its own, the folder as it is; in the empty home, the
        // toolchains people keep there, read-only, so builds and tests still run.
        let mut c = Command::new("bwrap");
        c.args(["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"]);
        if sandbox == 1 {
            c.arg("--unshare-net");
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from).filter(|h| h.is_dir()) {
            c.arg("--tmpfs").arg(&home);
            for kept in [".cargo", ".rustup", ".local/bin", ".local/lib", ".local/share/pnpm", ".nvm", ".pyenv", ".bun", ".deno", "go", ".gitconfig", ".config/git"] {
                let dir = home.join(kept);
                if dir.exists() && !root.starts_with(&dir) {
                    c.arg("--ro-bind").arg(&dir).arg(&dir);
                }
            }
        }
        c.arg("--bind").arg(root).arg(root).arg("--chdir").arg(root).arg("timeout");
        c
    };
    let out = cmd.args(["-k", "2", &secs.to_string(), "bash", "-c", &script]).current_dir(root).stdin(Stdio::null()).output().context("starting the command")?;
    let printed = String::from_utf8_lossy(&out.stdout);
    let end = match out.status.code() {
        Some(0) => "exit code 0".to_string(),
        Some(124) | Some(137) => format!("stopped after {secs} seconds"),
        Some(c) => format!("exit code {c}"),
        None => "killed".to_string(),
    };
    let failed = String::from_utf8_lossy(&out.stderr);
    let failed = if sandbox != 0 && printed.trim().is_empty() && !failed.trim().is_empty() { format!("{}\n", failed.trim()) } else { String::new() };
    Ok(format!("{failed}{}{}[{end}]", printed.trim_end(), if printed.trim().is_empty() { "" } else { "\n" }))
}

/// The script that opens a page in a browser and says whether it works (`scripts/web_behave.mjs page`, which needs
/// Node and Playwright's Chromium): set at the start where there is one (--page-check).
pub static PAGE_CHECK: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// How an HTML file fares in a headless browser, where the page check is there: it is loaded with its own scripts
/// and stylesheets, waited on, clicked, typed into, and watched. Gives whether it works (it shows something, and
/// something changes when it is used), why not, and whether that is a hard failure (an error, or nothing shown)
/// as opposed to a page that only stands still, which a page without a script rightly does.
pub fn page(root: &Path, path: &str) -> Option<(bool, String, bool)> {
    let script = PAGE_CHECK.get()?;
    if !(path.ends_with(".html") || path.ends_with(".htm")) {
        return None;
    }
    let out = Command::new("timeout").arg("60").arg("node").arg(script).arg("page").arg(root.join(path)).stdin(Stdio::null()).output().ok()?;
    let v: Value = serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().last()?).ok()?;
    let works = v["works"].as_bool()?;
    let mut why = v["why"].as_str().unwrap_or("").to_string();
    let hard = why.starts_with("error") || why == "nothing drawn" || why == "no page" || why == "cut off";
    if let Some(said) = v["console"].as_array().filter(|c| !c.is_empty()) {
        why = format!("{why}\nThe browser's console: {}", said.iter().filter_map(|l| l.as_str()).collect::<Vec<_>>().join("; "));
    }
    Some((works, why, hard))
}

const PY_CHECK: &str = r#"
import ast, builtins, sys
tree = ast.parse(open(sys.argv[1]).read(), sys.argv[1])
known = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__builtins__", "__spec__", "__package__", "__class__"}
star = False
for n in ast.walk(tree):
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            star = star or a.name == "*"
            known.add((a.asname or a.name).split(".")[0])
    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        known.add(n.name)
    elif isinstance(n, ast.arg):
        known.add(n.arg)
    elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
        known.add(n.id)
    elif isinstance(n, ast.ExceptHandler) and n.name:
        known.add(n.name)
    elif isinstance(n, (ast.Global, ast.Nonlocal)):
        known.update(n.names)
    elif isinstance(n, ast.alias):
        pass
    elif hasattr(ast, "MatchAs") and isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
        known.add(n.name)
missing = []
for n in ast.walk(tree):
    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in known and n.id not in [m[0] for m in missing]:
        missing.append((n.id, n.lineno))
if missing and not star:
    sys.exit(chr(10).join(f"line {line}: NameError: name '{name}' is not defined (it is never assigned or imported)" for name, line in missing[:4]))
"#;

/// `text` without a run-on: where the same lines come three times or more in a row (a small model's loop: the
/// same function again and again), they are kept once. Says how many lines went.
pub fn unlooped(text: &str) -> (String, usize) {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        // The shortest block from here that comes at least three times running (blank lines alone don't count).
        let found = (1..=16.min((lines.len() - i) / 3)).find(|&p| {
            lines[i..i + p] == lines[i + p..i + 2 * p] && lines[i..i + p] == lines[i + 2 * p..i + 3 * p] && lines[i..i + p].iter().any(|l| !l.trim().is_empty())
        });
        match found {
            Some(p) => {
                out.extend(&lines[i..i + p]);
                let block = &lines[i..i + p];
                i += p;
                while i + p <= lines.len() && lines[i..i + p] == *block {
                    i += p;
                }
            }
            None => {
                out.push(lines[i]);
                i += 1;
            }
        }
    }
    let cut = lines.len() - out.len();
    (if cut == 0 { text.to_string() } else { out.join("\n") + "\n" }, cut)
}

/// The command that tests this folder's code, if it says so itself: a Rust crate's tests, a package.json's test
/// script, a Makefile's test target, Go's, Python tests (pytest where it is installed and the files have test
/// functions; one script of asserts is run as it is).
pub fn find_check(root: &Path) -> Option<String> {
    let has = |f: &str| root.join(f).is_file();
    let text = |f: &str| std::fs::read_to_string(root.join(f)).unwrap_or_default();
    if has("Cargo.toml") {
        return Some("cargo test --quiet".into());
    }
    if has("package.json") {
        let script = serde_json::from_str::<Value>(&text("package.json")).ok().and_then(|v| v["scripts"]["test"].as_str().map(String::from));
        if script.is_some_and(|s| !s.contains("no test specified")) {
            return Some("npm test --silent".into());
        }
    }
    if has("go.mod") {
        return Some("go test ./...".into());
    }
    if has("Makefile") && text("Makefile").lines().any(|l| l.starts_with("test:")) {
        return Some("make test".into());
    }
    let tests: Vec<String> = tree(root, 400).into_iter().filter(|f| {
        let name = f.rsplit('/').next().unwrap_or(f);
        name.ends_with(".py") && (name.starts_with("test_") || name.ends_with("_test.py") || name == "test.py" || name == "tests.py")
    }).collect();
    if tests.is_empty() {
        return None;
    }
    let written_as_tests = tests.iter().any(|f| { let t = text(f); t.contains("def test_") || t.contains("unittest") });
    if written_as_tests {
        let pytest = Command::new("python3").args(["-c", "import pytest"]).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
        return Some(if pytest { "python3 -m pytest -q".into() } else { "python3 -m unittest -q".into() });
    }
    (tests.len() == 1).then(|| format!("python3 {}", tests[0]))
}

/// Why `path` does not parse, if it is a kind of file that can be asked cheaply (Python, JavaScript, JSON, shell)
/// and it doesn't. Nothing of the file runs: each is only read by its own parser.
pub fn syntax(root: &Path, path: &str) -> Option<String> {
    let file = root.join(path);
    let parser: Vec<&str> = match path.rsplit('.').next()? {
        // Parsed, and then its names: one that is used and nowhere defined, imported or built in (a small model
        // writes datetime.now() and forgets the import) is said as Python would say it when it ran.
        "py" => vec!["python3", "-c", PY_CHECK],
        "js" | "mjs" | "cjs" => vec!["node", "--check"],
        "sh" | "bash" => vec!["bash", "-n"],
        "json" => {
            return serde_json::from_str::<Value>(&std::fs::read_to_string(&file).ok()?).err().map(|e| e.to_string());
        }
        _ => return None,
    };
    let out = Command::new("timeout").arg("10").args(&parser).arg(&file).stdin(Stdio::null()).output().ok()?;
    // A parser that isn't installed (127) or that ran out of time says nothing about the file.
    if out.status.success() || matches!(out.status.code(), Some(124) | Some(127) | None) {
        return None;
    }
    let said = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = said.lines().filter(|l| !l.trim().is_empty()).collect();
    Some(lines[lines.len().saturating_sub(6)..].join("\n").replace(&format!("{}/", root.display()), ""))
}

/// What changed between two texts, a line each: "- " gone, "+ " come, "  " the two lines either side of a change,
/// "..." where unchanged lines are left out. By the longest lines in common (files of a few thousand lines; longer
/// ones by what they begin and end with alike).
pub fn diff(old: &str, new: &str) -> Vec<String> {
    let (a, b): (Vec<&str>, Vec<&str>) = (old.lines().collect(), new.lines().collect());
    let head = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let tail = a[head..].iter().rev().zip(b[head..].iter().rev()).take_while(|(x, y)| x == y).count();
    let (am, bm) = (&a[head..a.len() - tail], &b[head..b.len() - tail]);
    // Each line with how it fares: ' ' in both, '-' only in the old, '+' only in the new.
    let mut marked: Vec<(char, &str)> = a[..head].iter().map(|l| (' ', *l)).collect();
    if am.len() * bm.len() <= 4_000_000 {
        let mut table = vec![vec![0u32; bm.len() + 1]; am.len() + 1];
        for i in (0..am.len()).rev() {
            for j in (0..bm.len()).rev() {
                table[i][j] = if am[i] == bm[j] { table[i + 1][j + 1] + 1 } else { table[i + 1][j].max(table[i][j + 1]) };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < am.len() || j < bm.len() {
            if i < am.len() && j < bm.len() && am[i] == bm[j] {
                marked.push((' ', am[i]));
                (i, j) = (i + 1, j + 1);
            } else if i < am.len() && (j == bm.len() || table[i + 1][j] >= table[i][j + 1]) {
                marked.push(('-', am[i]));
                i += 1;
            } else {
                marked.push(('+', bm[j]));
                j += 1;
            }
        }
    } else {
        marked.extend(am.iter().map(|l| ('-', *l)));
        marked.extend(bm.iter().map(|l| ('+', *l)));
    }
    marked.extend(a[a.len() - tail..].iter().map(|l| (' ', *l)));
    let near: Vec<bool> = (0..marked.len()).map(|i| (i.saturating_sub(2)..(i + 3).min(marked.len())).any(|k| marked[k].0 != ' ')).collect();
    let mut out = Vec::new();
    for (i, (mark, line)) in marked.iter().enumerate() {
        if near[i] {
            out.push(format!("{mark} {line}"));
        } else if i > 0 && near[i - 1] {
            out.push("...".to_string());
        }
    }
    out
}

/// One line saying what a call will do, and for calls that are asked about, the lines shown with the question.
pub fn describe(root: &Path, name: &str, args: &Value) -> (String, Vec<String>) {
    let s = |k: &str| args[k].as_str().unwrap_or("").to_string();
    match name {
        "read" => (format!("read {}", s("path")), vec![]),
        "list" => (format!("list {}", if s("path").is_empty() { ".".into() } else { s("path") }), vec![]),
        "search" => (format!("search {:?} {}", s("pattern"), s("path")), vec![]),
        "write" => {
            let content = s("content");
            let title = format!("write {} ({} lines)", s("path"), content.lines().count());
            // Over a file that is there: only what differs, between the lines both begin and end with.
            let Ok(old) = std::fs::read_to_string(root.join(s("path"))) else {
                return (title, content.lines().map(|l| format!("+ {l}")).collect());
            };
            let (old, new): (Vec<&str>, Vec<&str>) = (old.lines().collect(), content.lines().collect());
            let head = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
            let tail = old[head..].iter().rev().zip(new[head..].iter().rev()).take_while(|(a, b)| a == b).count();
            let mut lines = Vec::new();
            if head > 0 {
                lines.push(format!("  {}", old[head - 1]));
            }
            lines.extend(old[head..old.len() - tail].iter().map(|l| format!("- {l}")));
            lines.extend(new[head..new.len() - tail].iter().map(|l| format!("+ {l}")));
            if tail > 0 {
                lines.push(format!("  {}", old[old.len() - tail]));
            }
            (format!("{title}, from line {}", head + 1), lines)
        }
        "edit" => {
            let mut lines: Vec<String> = s("old").lines().map(|l| format!("- {l}")).collect();
            lines.extend(s("new").lines().map(|l| format!("+ {l}")));
            (format!("edit {}", s("path")), lines)
        }
        "run" => (
            format!("run {}", s("command")),
            vec![match SANDBOX.load(std::sync::atomic::Ordering::Relaxed) {
                0 => "not sandboxed: it runs as you would run it".to_string(),
                1 => "sandboxed: it can write only this folder, and has no network".to_string(),
                _ => "sandboxed: it can write only this folder (the network is open)".to_string(),
            }],
        ),
        other => (format!("{other} {args}"), vec![]),
    }
}

/// Runs a tool. `Err` is a failure the model is told about, like any result.
pub fn call(root: &Path, name: &str, args: &Value) -> Result<String> {
    // The instructions' own word for a path, copied: not a file anyone means.
    let word = args["path"].as_str().and_then(|p| p.split_whitespace().next()).unwrap_or("");
    let copied = ["FILE", "FOLDER", "PATH"].contains(&word);
    if copied && name == "list" {
        return call(root, name, &json!({"path": "."}));
    }
    if copied {
        bail!("{word} is not a file's name. Give the real name, such as one of: {}", tree(root, 40).join(", "));
    }
    match name {
        "read" => {
            let path = inside(root, &text(args, "path")?)?;
            if !path.is_file() {
                bail!("there is no file {}. The files here: {}", text(args, "path")?, tree(root, 40).join(", "));
            }
            let body = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            if args["plain"] == true {
                // For a small model, which copies what it reads: the file as it is, no line numbers.
                let n = body.lines().count();
                let lines: Vec<String> = body.lines().enumerate().map(|(i, l)| format!("{:>3}| {l}", i + 1)).collect();
                return Ok(format!("{}, {n} lines:\n{}", text(args, "path")?, lines.join("\n")));
            }
            let from = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
            let limit = args["limit"].as_u64().unwrap_or(400) as usize;
            let total = body.lines().count();
            let mut out: Vec<String> = body.lines().enumerate().skip(from - 1).take(limit).map(|(i, l)| format!("{:>5}  {l}", i + 1)).collect();
            if out.is_empty() {
                return Ok(format!("(nothing: the file has {total} lines)"));
            }
            if from - 1 + out.len() < total {
                out.push(format!("[lines {from}-{} of {total}; read on with offset {}]", from - 1 + out.len(), from + out.len()));
            }
            Ok(out.join("\n"))
        }
        "list" => {
            let path = inside(root, args["path"].as_str().unwrap_or("."))?;
            let mut names: Vec<String> = std::fs::read_dir(&path)
                .with_context(|| format!("listing {}", path.display()))?
                .filter_map(|e| e.ok())
                .map(|e| format!("{}{}", e.file_name().to_string_lossy(), if e.path().is_dir() { "/" } else { "" }))
                .collect();
            names.sort();
            Ok(if names.is_empty() { "(empty)".into() } else { names.join("\n") })
        }
        "search" => {
            let path = inside(root, args["path"].as_str().unwrap_or("."))?;
            let out = Command::new("grep")
                .args(["-rnIE", "--exclude-dir=.git", "--exclude-dir=target", "--exclude-dir=node_modules", "--"])
                .arg(text(args, "pattern")?)
                .arg(path.strip_prefix(root).ok().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")))
                .current_dir(root)
                .output()
                .context("running grep")?;
            let found = String::from_utf8_lossy(&out.stdout);
            let n = found.lines().count();
            if n == 0 {
                return Ok(format!("no matches{}", String::from_utf8_lossy(&out.stderr).lines().next().map_or(String::new(), |e| format!(" ({e})"))));
            }
            let mut lines: Vec<String> = found.lines().take(100).map(|l| l.chars().take(300).collect()).collect();
            if n > 100 {
                lines.push(format!("[{} more matches; narrow the pattern or the path]", n - 100));
            }
            Ok(lines.join("\n"))
        }
        "write" => {
            let path = inside(root, &text(args, "path")?)?;
            let content = text(args, "content")?;
            if content.trim().is_empty() {
                bail!("the content is empty; put the file's whole content on the lines after its name");
            }
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let was = path.exists();
            std::fs::write(&path, &content).with_context(|| format!("writing {}", path.display()))?;
            Ok(format!("{} {} ({} lines)", if was { "replaced" } else { "created" }, path.strip_prefix(root).unwrap_or(&path).display(), content.lines().count()))
        }
        "edit" => {
            let path = inside(root, &text(args, "path")?)?;
            let (old, new) = (text(args, "old")?, text(args, "new")?);
            let body = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            match body.matches(old.as_str()).count() {
                _ if old.is_empty() => bail!("`old` is empty; to make a new file use write"),
                0 => bail!("`old` is not in the file. Read the file and copy the text exactly, with its spaces"),
                1 => {}
                n => bail!("`old` is in the file {n} times; give more of the lines around it so it matches once"),
            }
            std::fs::write(&path, body.replacen(old.as_str(), &new, 1))?;
            Ok(format!("edited {}", path.strip_prefix(root).unwrap_or(&path).display()))
        }
        "run" => {
            let secs = args["timeout"].as_u64().unwrap_or(120).clamp(1, 1800);
            command(root, &text(args, "command")?, secs, SANDBOX.load(std::sync::atomic::Ordering::Relaxed))
        }
        other => bail!("there is no tool named {other}; the tools are {}", TOOLS.map(|t| t.name).join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_work_inside_the_folder_only() {
        let root = std::env::temp_dir().join(format!("agent-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let go = |name: &str, args: Value| call(&root, name, &args);
        assert_eq!(go("write", json!({"path": "src/a.txt", "content": "one\ntwo\nthree\n"})).unwrap(), "created src/a.txt (3 lines)");
        assert_eq!(go("list", json!({})).unwrap(), "src/");
        assert!(go("read", json!({"path": "src/a.txt", "offset": 2, "limit": 1})).unwrap().starts_with("    2  two\n[lines 2-2 of 3"));
        assert!(go("edit", json!({"path": "src/a.txt", "old": "four", "new": "4"})).is_err());
        go("edit", json!({"path": "src/a.txt", "old": "two", "new": "2"})).unwrap();
        assert_eq!(std::fs::read_to_string(root.join("src/a.txt")).unwrap(), "one\n2\nthree\n");
        assert_eq!(go("search", json!({"pattern": "thr+ee"})).unwrap(), "./src/a.txt:3:three");
        assert_eq!(go("run", json!({"command": "cat src/a.txt | wc -l; echo oops >&2; exit 3"})).unwrap(), "3\noops\n[exit code 3]");
        assert_eq!(go("run", json!({"command": "sleep 5", "timeout": 1})).unwrap(), "[stopped after 1 seconds]");
        assert!(go("read", json!({"path": "../outside"})).is_err());
        assert!(go("write", json!({"path": "/etc/agent-test", "content": "x"})).is_err());
        std::os::unix::fs::symlink("/etc", root.join("link")).unwrap();
        assert!(go("read", json!({"path": "link/hostname"})).is_err());
        let (title, lines) = describe(&root, "write", &json!({"path": "src/a.txt", "content": "one\ntwo\nthree\n"}));
        assert_eq!((title.as_str(), lines), ("write src/a.txt (3 lines), from line 2", vec!["  one".to_string(), "- 2".into(), "+ two".into(), "  three".into()]));
        go("write", json!({"path": "ok.py", "content": "def f():\n    return 1\n"})).unwrap();
        go("write", json!({"path": "bad.py", "content": "def f(:\n    return 1\n"})).unwrap();
        go("write", json!({"path": "bad.json", "content": "{\"a\": }\n"})).unwrap();
        assert!(syntax(&root, "ok.py").is_none() && syntax(&root, "src/a.txt").is_none());
        assert!(syntax(&root, "bad.py").is_some_and(|e| e.contains("SyntaxError")), "{:?}", syntax(&root, "bad.py"));
        assert!(syntax(&root, "bad.json").is_some());
        go("write", json!({"path": "names.py", "content": "import os\n\ndef main(n):\n    for i in range(n):\n        print(i, os.sep, datetime.now())\n"})).unwrap();
        assert!(syntax(&root, "names.py").is_some_and(|e| e.contains("line 5") && e.contains("'datetime' is not defined")), "{:?}", syntax(&root, "names.py"));
        go("write", json!({"path": "fine.py", "content": "from datetime import datetime as dt\nclass A:\n    def f(self, *a, **k):\n        try:\n            return [x for x in a if x], dt.now(), self\n        except ValueError as e:\n            return e\nwith open(__file__) as f:\n    y = lambda z: z + len(f.read())\n"})).unwrap();
        assert!(syntax(&root, "fine.py").is_none(), "{:?}", syntax(&root, "fine.py"));
        let looped = format!("start\n{}end\n", "// again\nfunction f() {\n}\n\n".repeat(9));
        assert_eq!(unlooped(&looped), ("start\n// again\nfunction f() {\n}\n\nend\n".to_string(), 32));
        assert_eq!(unlooped("a\n\n\n\n\nb\na\nb\na\nb\n").1, 0);
        let old = "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\n";
        assert_eq!(diff(old, &old.replace("five", "5").replace("nine\n", "nine\nten\n")), ["  three", "  four", "- five", "+ 5", "  six", "  seven", "  eight", "  nine", "+ ten"]);
        assert_eq!(diff(old, &old.replace("two\n", "")), ["  one", "- two", "  three", "  four", "..."]);
        assert!(diff(old, old).is_empty());
        if sandbox_works() {
            let inside = command(&root, "echo hi > made.txt; cat made.txt; touch /etc/agent-test 2>/dev/null || echo no-etc; ls ~ | wc -l; (curl -s -m 2 https://example.com >/dev/null 2>&1 || echo no-net)", 20, 1).unwrap();
            assert!(inside.starts_with("hi\nno-etc\n") && inside.contains("no-net") && inside.ends_with("[exit code 0]"), "{inside}");
            assert!(root.join("made.txt").is_file());
            assert_eq!(command(&root, "sleep 5", 1, 1).unwrap(), "[stopped after 1 seconds]");
        }
        // The folder's own tests, found: one script of asserts is run as it is; a crate's are cargo's.
        assert_eq!(find_check(&root), None);
        go("write", json!({"path": "tests/test_inv.py", "content": "assert 1 + 1 == 2\n"})).unwrap();
        assert_eq!(find_check(&root).as_deref(), Some("python3 tests/test_inv.py"));
        go("write", json!({"path": "tests/test_more.py", "content": "def test_two():\n    assert True\n"})).unwrap();
        assert!(find_check(&root).is_some_and(|c| c.starts_with("python3 -m ")));
        go("write", json!({"path": "Cargo.toml", "content": "[package]\nname = \"x\"\n"})).unwrap();
        assert_eq!(find_check(&root).as_deref(), Some("cargo test --quiet"));
        assert_eq!(capped(&"x".repeat(100), 30).chars().filter(|c| *c == 'x').count(), 30);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
