//! The loop: the model answers, the tools it asks for run (after a yes, for those that change something), their
//! results go back, and so on until it answers without asking for one.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};

use serde_json::{Value, json};

use crate::llm::Client;
use crate::tools;

pub enum Answer {
    Yes,
    /// Yes, and to every later call of this tool.
    Always,
    No,
}

/// What the loop tells whoever shows it.
pub enum Event {
    /// More of the model's reply.
    Text(String),
    /// A tool call that needs a yes first: what it does, the lines to show, and where the answer goes.
    Ask(String, Vec<String>, Sender<Answer>),
    /// A tool ran (or was refused): what it did, whether it worked, what it gave.
    Tool(String, bool, String),
    /// The conversation's size at the last reply: the prompt's tokens and the reply's.
    Tokens(u64, u64),
    Note(String),
    /// Something to show whole, with its + and - lines coloured (the session's changes).
    Show(String),
    /// What the agent is doing just now (guided, where a reply is many small requests).
    Status(String),
    Error(String),
    /// The turn is over.
    Done,
}

pub struct Agent {
    pub client: Client,
    pub root: PathBuf,
    pub messages: Vec<Value>,
    /// Tools that run without asking.
    pub allowed: Vec<String>,
    /// Replies the model may give in one turn.
    pub max_steps: usize,
    /// Characters of a tool's result the model gets at most.
    pub cap: usize,
    /// Characters the conversation may hold before its oldest messages are dropped.
    pub budget: usize,
    /// A command of the user's that says whether the code works (--check, e.g. the tests): run after every change,
    /// its outcome given to the model, and a change that breaks it undone.
    pub check: Option<String>,
    /// The check is a command the user's message asked to be run after the change ("fix it, then run test.py"),
    /// for this turn only.
    pub check_from_message: bool,
    /// This turn's request is to mend something (fix, bug, fails, wrong, broken ...).
    pub mending: bool,
    /// The folder's own tests, found at the start (`tools::find_check`): the check of every turn that has no other,
    /// run as the model's commands are (in the sandbox), since nobody typed it.
    pub found_check: Option<String>,
    /// What the check printed where it failed before this turn's first change: shown to a small model with the
    /// request, since "fix the bug" alone doesn't say what is wrong.
    pub failing: Option<String>,
    /// Whether the check passed before this turn's first change.
    pub passed: Option<bool>,
    /// Changes not kept in this turn (they didn't parse, or failed the check).
    pub not_kept: u64,
    /// A new file's try that wasn't kept, the least bad so far in this turn (path, content, why not): if no try
    /// passes, it is what the user gets, with the reason said.
    pub spare: Option<(String, String, String)>,
    /// Every change made, newest last: the file and what it held before (None: it wasn't there). For /undo.
    pub history: Vec<(String, Option<String>)>,
    /// Each turn's message is sent with its requests for the endpoint to route to packages (--packages).
    pub packages: bool,
    /// Files read in this conversation (guided: a file is read before it is written over).
    pub read: Vec<String>,
}

/// Whether a message asks for something to be made or changed, by its words: a question's opening says no, a
/// verb of change (or "should", "instead") says yes. Guided, it decides what a small model is told to do next
/// and whether it may write; 27 of 30 test messages right, where the 0.8B's own yes or no got 16.
pub fn wants_change(input: &str) -> bool {
    let lower = input.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let verb = |w: &&str| {
        ["fix", "add", "change", "create", "make", "update", "remove", "rename", "replace", "write", "implement", "refactor", "delete", "edit", "rewrite", "insert", "append", "tidy", "move", "should", "instead", "put"].contains(w)
    };
    // "creat" for create; "I need a hello world program", "I want a script that ..." ask for one to be made.
    let verb = |w: &&str| verb(w) || ["creat", "crate", "mkae", "wirte", "generate", "build"].contains(w);
    let made = ["program", "script", "file", "function", "page", "app", "class", "test", "tests", "game", "website"];
    let wanted = words.iter().any(|w| ["need", "want", "like"].contains(w)) && words.iter().any(|w| made.contains(w)) && !lower.trim_end().ends_with('?');
    if wanted {
        return true;
    }
    let asks = ["what", "which", "where", "why", "how", "who", "when", "is", "are", "does", "do", "did", "explain", "show", "tell", "list"];
    match words.as_slice() {
        [] => false,
        // "can you add a test?" is a request; "can you explain ..." a question.
        [first, _, rest @ ..] if ["can", "could", "would", "will"].contains(first) => rest.first().is_some_and(|w| verb(w)),
        [first, ..] if asks.contains(first) => false,
        // "python3 test.py fails. Why?": the last sentence is the question.
        _ if lower.trim_end().ends_with('?') && !words.iter().any(verb) => false,
        _ => words.iter().any(verb) && !lower.trim_end().ends_with("why?"),
    }
}

impl Agent {
    pub fn system(&self) -> String {
        let mut s = format!(
            "You are a coding agent working in a terminal, in the folder {}. Paths are relative to it.\n\n",
            self.root.display()
        );
        s += if self.client.native {
            "Use the tools to look at the code before changing it, make the change, then check it (build it, run its tests) \
             where that is possible. Keep going until the task is done or you are stuck; don't ask for permission along the \
             way, the user is asked before anything changes. Then say briefly what you did and what you checked. If a \
             tool fails, read what it says and try another way. Do only what was asked: a greeting or a question gets \
             an answer (looking at files if it needs them), and files change only when the user asks for a change."
        } else {
            crate::llm::BLOCKS
        };
        if self.client.guided {
            let files = tools::tree(&self.root, 40);
            // A file to name where the instructions need one: the first with code in it, or any.
            let file = files.iter().find(|f| [".py", ".rs", ".js", ".ts", ".go", ".c", ".html"].iter().any(|e| f.ends_with(e))).or(files.first());
            s = format!("You are a coding agent working in a folder of files.\n\n{}", crate::llm::GUIDED)
                .replace("{files}", &if files.is_empty() { "(none yet)".into() } else { files.join(", ") })
                .replace("{file}", file.map_or("notes.txt", |f| f.as_str()));
        }
        for name in ["AGENTS.md", "CLAUDE.md"] {
            if let Ok(notes) = std::fs::read_to_string(self.root.join(name)) {
                if self.client.native {
                    s += &format!("\n\nThe project's notes ({name}):\n{}", tools::capped(&notes, 6000));
                }
                break;
            }
        }
        s
    }

    /// The last change taken back without a word to the model (its result says so already).
    fn undo_quietly(&mut self) {
        if let Some((path, before)) = self.history.pop() {
            let file = self.root.join(&path);
            let _ = match before {
                Some(text) => std::fs::write(&file, text),
                None => std::fs::remove_file(&file),
            };
        }
    }

    /// A command the user runs themselves (`/run`, `!`): as they would run it, its output shown and told to the
    /// model, so "why did that fail?" can follow. With no command: the file this conversation last made or read
    /// that can be run, else the check. Gives what was run, whether it succeeded, and what it printed.
    pub fn user_run(&mut self, command: &str) -> Option<(String, bool, String)> {
        let command = match command.trim() {
            "" => self.asked("run it").or(self.check.clone())?,
            c => c.to_string(),
        };
        let out = tools::command(&self.root, &command, 600, 0).unwrap_or_else(|e| format!("{e:#}"));
        if self.messages.is_empty() {
            self.clear();
        }
        self.messages.push(json!({"role": "user", "content": format!("(I ran `{command}` myself. It printed:\n{})", tools::capped(&out, self.cap))}));
        let ok = out.ends_with("[exit code 0]");
        Some((command, ok, out))
    }

    /// Everything this session changed: each file against how it was before the session's first change to it.
    pub fn diff(&self) -> String {
        let mut firsts: Vec<(&String, &Option<String>)> = Vec::new();
        for (path, before) in &self.history {
            if !firsts.iter().any(|(p, _)| *p == path) {
                firsts.push((path, before));
            }
        }
        let mut out = Vec::new();
        for (path, before) in firsts {
            let now = std::fs::read_to_string(self.root.join(path)).ok();
            let lines = tools::diff(before.as_deref().unwrap_or(""), now.as_deref().unwrap_or(""));
            if lines.is_empty() && before.is_some() == now.is_some() {
                continue;
            }
            out.push(format!("{path}{}", if before.is_none() { " (new)" } else if now.is_none() { " (removed)" } else { "" }));
            out.extend(lines);
            out.push(String::new());
        }
        if out.is_empty() { "nothing has been changed in this session".into() } else { out.join("\n").trim_end().to_string() }
    }

    /// Takes back the last change made: the file as it was before it.
    pub fn undo(&mut self) -> String {
        let Some((path, before)) = self.history.pop() else {
            return "nothing to undo".into();
        };
        let file = self.root.join(&path);
        let done = match &before {
            Some(text) => std::fs::write(&file, text).map(|_| format!("{path} is as it was before the last change")),
            None => std::fs::remove_file(&file).map(|_| format!("{path}, which the last change made, is gone")),
        };
        let said = done.unwrap_or_else(|e| format!("could not undo the change to {path}: {e}"));
        if !self.messages.is_empty() {
            self.messages.push(json!({"role": "user", "content": format!("(I undid your last change: {said}.)")}));
        }
        said
    }

    /// Where this folder's conversation is kept between sessions (--continue).
    pub fn session_file(&self) -> PathBuf {
        let state = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state"))).unwrap_or_else(std::env::temp_dir);
        let name: String = self.root.display().to_string().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
        state.join("tiny-agent").join(format!("{}.json", name.trim_matches('-')))
    }

    pub fn save(&self) {
        let file = self.session_file();
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(file, json!({"messages": self.messages, "read": self.read}).to_string());
    }

    /// The conversation kept for this folder, if there is one: how many messages it had.
    pub fn resume(&mut self) -> Option<usize> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(self.session_file()).ok()?).ok()?;
        self.messages = v["messages"].as_array()?.clone();
        self.read = v["read"].as_array().into_iter().flatten().filter_map(|r| r.as_str().map(String::from)).collect();
        // The instructions as this session has them (another model, another protocol).
        let system = self.system();
        if let Some(first) = self.messages.first_mut() {
            *first = json!({"role": "system", "content": system});
        }
        Some(self.messages.len().saturating_sub(1))
    }

    /// The user's check, run: whether it passed, and the end of what it printed.
    fn checked(&self) -> Option<(bool, String)> {
        let cmd = self.check.as_ref()?;
        // The user's own --check: as they would run it. One taken from their message runs as the model's commands do.
        let sandbox = if self.check_from_message { tools::SANDBOX.load(Ordering::Relaxed) } else { 0 };
        let out = tools::command(&self.root, cmd, 300, sandbox).unwrap_or_else(|e| format!("{e:#}"));
        let lines: Vec<&str> = out.lines().collect();
        Some((out.ends_with("[exit code 0]"), lines[lines.len().saturating_sub(12)..].join("\n")))
    }

    pub fn clear(&mut self) {
        self.messages = vec![json!({"role": "system", "content": self.system()})];
        self.read.clear();
    }

    /// Drops the oldest messages while the conversation is over its budget, so that what is left still starts
    /// with a user's message after the system prompt.
    fn trim(&mut self) -> bool {
        let size = |m: &[Value]| m.iter().map(|m| m.to_string().len()).sum::<usize>();
        let mut dropped = false;
        while size(&self.messages) > self.budget && self.messages.len() > 3 {
            self.messages.remove(1);
            while self.messages.len() > 2 && self.messages[1]["role"] != "user" {
                self.messages.remove(1);
            }
            dropped = true;
        }
        dropped
    }

    /// Guided, a `change` (one line of a file) or an `append` (lines at its end) as the `write` that makes it, or
    /// as `_no` with why it can't be made. Any other call is itself.
    fn small(&self, call: crate::llm::Call) -> crate::llm::Call {
        if !["change", "append"].contains(&call.name.as_str()) {
            return call;
        }
        let path = call.args["path"].as_str().unwrap_or("").to_string();
        let did = format!("{} {path}{}", call.name, call.args["line"].as_u64().map_or(String::new(), |n| format!(" {n}")));
        let no = |why: String| crate::llm::Call { id: call.id.clone(), name: "_no".into(), args: json!({"did": did, "why": why}) };
        let new: Vec<String> = call.args["content"].as_str().unwrap_or("").lines().map(String::from).collect();
        if new.iter().all(|l| l.trim().is_empty()) {
            return no(format!("Nothing changed: give the new text on the line after `{did}`."));
        }
        let Ok(old) = std::fs::read_to_string(self.root.join(&path)) else {
            return no(format!("There is no file {path}. The files here: {}. For a new file, use write.", tools::tree(&self.root, 40).join(", ")));
        };
        let mut lines: Vec<String> = old.lines().map(String::from).collect();
        let (from, count) = if call.name == "append" {
            if !lines.is_empty() && new.first().is_some_and(|l| !l.starts_with(char::is_whitespace)) && lines.last().is_some_and(|l| !l.trim().is_empty()) && new.len() > 1 {
                lines.push(String::new());
            }
            let wanted: Vec<&str> = new.iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
            let have: Vec<&str> = lines.iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
            if !wanted.is_empty() && have.ends_with(&wanted) {
                return no(format!("Nothing added: {path} already ends with exactly those lines. If that was the user's request, it is done: answer."));
            }
            let from = lines.len();
            lines.extend(new.iter().cloned());
            (from, new.len())
        } else {
            let Some(n) = call.args["line"].as_u64().map(|n| n as usize).filter(|n| (1..=lines.len()).contains(n)) else {
                return no(format!("Nothing changed: say which line, by its number, from 1 to {}: change {path} N, then the new text on the next line. Read {path} to see the numbers.", lines.len()));
            };
            let to = call.args["to"].as_u64().map_or(n, |t| (t as usize).clamp(n, lines.len()));
            // New text written at the margin goes where the old line was.
            let indent: String = lines[n - 1].chars().take_while(|c| c.is_whitespace()).collect();
            let flat = to == n && new.iter().all(|l| !l.starts_with(char::is_whitespace));
            let new: Vec<String> = new.iter().map(|l| if flat && !l.is_empty() { format!("{indent}{l}") } else { l.clone() }).collect();
            if new.len() == 1 && new[0] == lines[n - 1] {
                return no(format!("Nothing changed: line {n} already says exactly that. Look for the line that is wrong."));
            }
            let count = new.len();
            lines.splice(n - 1..to, new);
            (n - 1, count)
        };
        let shown: Vec<String> = lines.iter().enumerate().skip(from.saturating_sub(2)).take(count + 4).map(|(i, l)| format!("{:>3}| {l}", i + 1)).collect();
        crate::llm::Call { id: call.id, name: "write".into(), args: json!({"path": path, "content": lines.join("\n") + "\n", "_did": did, "_now": shown.join("\n")}) }
    }

    /// The folder's file that `named` means: itself if it is there, else the one file whose name or path ends as
    /// it does (a small model writes `calc.py` for `src/calc.py`, or adds quotes).
    fn resolve(&self, named: &str) -> String {
        let clean = named.trim().trim_matches(|c: char| "`'\"*:,;()<>".contains(c) || c.is_whitespace()).trim_start_matches("./").trim_end_matches('.').to_string();
        if clean.is_empty() || self.root.join(&clean).exists() {
            return clean;
        }
        let files = tools::tree(&self.root, 400);
        let base = clean.rsplit('/').next().unwrap_or(&clean).to_lowercase();
        for same in [
            Box::new(|f: &String| f.to_lowercase() == clean.to_lowercase()) as Box<dyn Fn(&String) -> bool>,
            Box::new(|f: &String| f.rsplit('/').next().is_some_and(|b| b.to_lowercase() == base)),
            Box::new(|f: &String| f.rsplit('/').next().is_some_and(|b| b.to_lowercase().split('.').next() == base.split('.').next())),
        ] {
            let found: Vec<&String> = files.iter().filter(|f| same(f)).collect();
            if found.len() == 1 {
                return found[0].clone();
            }
        }
        clean
    }

    /// The folder's files the user's message names: by path, by name, or by a name's stem as a word ("the
    /// Inventory class" for inventory.py).
    fn mentioned(&self, input: &str) -> Vec<String> {
        let lower = input.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !(c.is_alphanumeric() || "._/-".contains(c))).map(|w| w.trim_matches('.')).collect();
        let plain: Vec<&str> = lower.split(|c: char| !(c.is_alphanumeric() || c == '_')).collect();
        // In the order the message names them: "fix src/calc.py, then run test.py" is about calc.py.
        let mut found: Vec<(usize, String)> = tools::tree(&self.root, 400)
            .into_iter()
            .filter_map(|file| {
                let (f, name) = (file.to_lowercase(), file.rsplit('/').next().unwrap_or(&file).to_lowercase());
                let stem = name.split('.').next().unwrap_or("").to_string();
                // A name's stem as a word, unless it is a word people use anyway ("make the test pass" is not about test.py).
                let common = ["test", "tests", "main", "index", "code", "file", "page", "data", "utils", "util", "base", "core", "style", "script", "notes", "readme"].contains(&stem.as_str());
                let at = words.iter().position(|w| *w == f || *w == name).map(|i| i * 2).or_else(|| if stem.len() > 3 && !common { plain.iter().position(|w| *w == stem).map(|i| i * 2 + 1) } else { None })?;
                Some((at, file))
            })
            .collect();
        found.sort();
        found.into_iter().map(|(_, f)| f).collect()
    }

    /// A file's name in the user's message that no file has yet: the one they want made.
    fn new_name(&self, input: &str) -> Option<String> {
        input
            .split(|c: char| c.is_whitespace() || "\"'`,;()".contains(c))
            .map(|w| w.trim_end_matches(['.', ':', '?', '!']))
            .find(|w| w.rsplit_once('.').is_some_and(|(a, e)| !a.is_empty() && (1..=5).contains(&e.len()) && e.chars().all(|c| c.is_ascii_alphanumeric()) && e.chars().any(|c| c.is_alphabetic())) && !self.root.join(w).exists())
            .map(String::from)
    }

    /// The file a change is for: the one the user named, else the one the model named, else the last one read,
    /// else the one with most of the message's words in it.
    fn pick_file(&self, input: &str, named: &str) -> Option<String> {
        if let Some(f) = self.mentioned(input).into_iter().next() {
            return Some(f);
        }
        // With a failing check: the code it blames, not the test that caught it. A file its output names that
        // isn't a test; else one that the tests it names use (import, call by name).
        if let Some(out) = &self.failing {
            let files = tools::tree(&self.root, 400);
            let is_test = |f: &str| {
                let name = f.rsplit('/').next().unwrap_or(f);
                name.starts_with("test") || name.contains("_test.") || name.contains(".test.") || name.contains(".spec.") || f.starts_with("tests/") || f.contains("/tests/")
            };
            // The last named is the nearest to the failure, in a traceback.
            if let Some(f) = files.iter().filter(|f| !is_test(f) && out.contains(f.as_str())).max_by_key(|f| out.rfind(f.as_str())) {
                return Some(f.clone());
            }
            for test in files.iter().filter(|f| is_test(f) && out.contains(f.as_str())) {
                let body = std::fs::read_to_string(self.root.join(test)).unwrap_or_default();
                let used = files.iter().filter(|f| !is_test(f)).find(|f| {
                    let stem = std::path::Path::new(f.as_str()).file_stem().map_or(String::new(), |s| s.to_string_lossy().to_string());
                    stem.len() > 2 && body.split(|c: char| !c.is_alphanumeric() && c != '_').any(|w| w == stem)
                });
                if let Some(f) = used {
                    return Some(f.clone());
                }
            }
        }
        // Words of the message that one file has as they are written ("Add one", a function's name): a pair of
        // words counts double, and the file with most, if no other has as many, is the one.
        let words: Vec<&str> = input.split(|c: char| c.is_whitespace() || ",;:!?\"'`()".contains(c)).map(|w| w.trim_end_matches('.')).filter(|w| !w.is_empty()).collect();
        let score = |body: &str| -> usize {
            words.iter().filter(|w| w.len() >= 5 && body.contains(**w)).count() + 2 * words.windows(2).filter(|p| body.contains(&format!("{} {}", p[0], p[1]))).count()
        };
        let mut scores: Vec<(usize, String)> = tools::tree(&self.root, 60).into_iter().filter_map(|f| Some((score(&std::fs::read_to_string(self.root.join(&f)).ok()?), f))).collect();
        scores.sort_by(|a, b| b.0.cmp(&a.0));
        if let [(best, f), rest @ ..] = scores.as_slice() {
            if *best >= 2 && rest.first().is_none_or(|(next, _)| next < best) {
                return Some(f.clone());
            }
        }
        let named = self.resolve(named);
        // With a failing check, the code is mended, not the test that caught it (rewriting the assertion would
        // make it pass, too).
        let its_test = self.failing.is_some() && {
            let name = named.rsplit('/').next().unwrap_or(&named);
            name.starts_with("test") || name.contains("_test.") || name.contains(".test.") || name.contains(".spec.") || named.starts_with("tests/")
        };
        if self.root.join(&named).is_file() && !its_test {
            return Some(named);
        }
        if let Some(f) = self.read.last() {
            return Some(f.clone());
        }
        let lower = input.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 3).collect();
        tools::tree(&self.root, 400)
            .into_iter()
            .filter_map(|f| {
                let body = std::fs::read_to_string(self.root.join(&f)).ok()?.to_lowercase();
                let hits = words.iter().filter(|w| body.contains(**w)).count();
                (hits > 0).then_some((hits, f))
            })
            .max_by_key(|(hits, _)| *hits)
            .map(|(_, f)| f)
    }

}

/// The name a question asks the whereabouts of ("Which file tests remove_item?", "where is `parseArgs` used?",
/// "which file defines the function add?"): something written as code is written, or the word after "function",
/// "class", "method".
pub fn sought(input: &str) -> Option<String> {
    let lower = input.to_lowercase();
    let asks = ["which file", "what file", "where is", "where are", "where's", "where do", "where does", "who calls", "find "].iter().any(|w| lower.contains(w));
    if !asks {
        return None;
    }
    if let Some(quoted) = input.split('`').nth(1).filter(|q| !q.trim().is_empty() && !q.contains(' ')) {
        return Some(quoted.trim_end_matches("()").to_string());
    }
    let words: Vec<&str> = input.split(|c: char| c.is_whitespace() || ",;:?!\"'".contains(c)).map(|w| w.trim_end_matches('.').trim_end_matches("()")).filter(|w| !w.is_empty()).collect();
    // Written as code is: an underscore, a capital inside, a dot between names, a digit beside letters.
    let coded = |w: &&str| {
        let inner_capital = w.chars().skip(1).any(|c| c.is_uppercase()) && w.chars().any(|c| c.is_lowercase());
        (w.contains('_') || inner_capital || (w.contains('.') && !w.ends_with('.')) && !w.contains('/')) && w.chars().all(|c| c.is_alphanumeric() || "_.$".contains(c)) && w.rsplit('.').next().is_some_and(|e| !["py", "js", "html", "css", "md", "rs", "json", "txt", "ts"].contains(&e))
    };
    if let Some(w) = words.iter().find(|w| coded(w)) {
        return Some(w.to_string());
    }
    let at = words.iter().position(|w| ["function", "class", "method", "variable", "constant"].contains(&w.to_lowercase().as_str()))?;
    words.get(at + 1).filter(|w| w.chars().all(|c| c.is_alphanumeric() || c == '_')).map(|w| format!("\\b{w}\\b"))
}

/// Whether a question is only what files the folder has.
pub fn files_question(input: &str) -> bool {
    let lower = input.to_lowercase();
    ["what files", "which files", "list the files", "list files", "what is in this folder", "what's in this folder", "what is here", "what's here", "show me the files", "what is in the folder", "files are in"].iter().any(|w| lower.contains(w))
}

/// Whether a message asks for a web page or a program for the browser to be made ("make a bouncing ball animation",
/// "build a to-do list app"): what the agent then writes is a new HTML file.
pub fn page_request(input: &str) -> bool {
    let lower = input.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).collect();
    let makes = ["make", "create", "build", "write", "draw", "code", "generate"].iter().any(|w| words.contains(w));
    let thing = ["page", "webpage", "website", "html", "canvas", "animation", "game", "simulation", "app", "clock", "calculator", "timer", "stopwatch", "quiz", "counter", "fireworks", "snake", "pong", "tracker", "form"];
    makes && thing.iter().any(|w| words.contains(w))
}

/// The command a message asks to be run, if it names one: "run python3 test.py", "Run test.py and tell me ..."
/// (a file by its kind: python3, node, bash), "run `make check`".
pub fn asked_command(input: &str, root: &std::path::Path) -> Option<String> {
    let lower = input.to_lowercase();
    let at = ["run ", "execute "].iter().filter_map(|w| lower.find(w).filter(|i| *i == 0 || !lower.as_bytes()[i - 1].is_ascii_alphanumeric()).map(|i| i + w.len())).min()?;
    let rest = input[at..].trim_start();
    let named = match rest.strip_prefix('`') {
        Some(quoted) => quoted.split('`').next()?.trim().to_string(),
        None => {
            // Up to where the sentence goes on about something else.
            let end = [" and ", " then ", ", ", "? ", ". ", " to see", " to check", " for me"].iter().filter_map(|s| rest.find(s)).min().unwrap_or(rest.len());
            rest[..end].trim().trim_end_matches(['.', '?', '!']).to_string()
        }
    };
    let first = named.split_whitespace().next()?;
    if root.join(first).is_file() {
        // A file is run by its kind, with the options that follow it ("run test.py -v to make sure": -v).
        let options: Vec<&str> = named.split_whitespace().skip(1).take_while(|w| w.starts_with('-')).collect();
        let with = if options.is_empty() { String::new() } else { format!(" {}", options.join(" ")) };
        return Some(match first.rsplit('.').next()? {
            "py" => format!("python3 {first}{with}"),
            "js" | "mjs" => format!("node {first}{with}"),
            "sh" => format!("bash {first}{with}"),
            _ => return None,
        });
    }
    // A real command starts with a program that is there; "run the tests" doesn't.
    let known = std::process::Command::new("bash").args(["-c", &format!("command -v -- {first:?}")]).output().is_ok_and(|o| o.status.success());
    (known && !["the", "a", "it", "this", "that", "all", "my"].contains(&first.to_lowercase().as_str())).then_some(named)
}

/// How a code block for this file opens: with its language, without which a small model writes `sub(a, b):` for
/// `def sub(a, b):`.
fn fence(path: &str) -> String {
    let lang = match path.rsplit('.').next().unwrap_or("") {
        "py" => "python",
        "js" | "mjs" => "javascript",
        "ts" => "typescript",
        "rs" => "rust",
        "md" => "markdown",
        "sh" => "bash",
        "yml" => "yaml",
        e @ ("html" | "css" | "json" | "go" | "c" | "cpp" | "java" | "toml" | "yaml" | "sql" | "rb" | "php") => e,
        _ => "",
    };
    format!("```{lang}\n")
}

impl Agent {
    /// What the user said in the turns just before this one (two at most), for a request that leans on them
    /// ("create the program for me").
    fn earlier(&self, input: &str) -> Vec<String> {
        let mut said: Vec<String> = self
            .messages
            .iter()
            .filter(|m| m["role"] == "user")
            .filter_map(|m| m["content"].as_str())
            .filter(|t| !t.starts_with("Result of `") && !t.starts_with("(I undid") && !t.starts_with("(I ran `") && *t != input)
            .map(String::from)
            .collect();
        said.drain(..said.len().saturating_sub(2));
        said
    }

    /// The request with what the user said just before it, where there was anything.
    fn in_context(&self, input: &str) -> String {
        match self.earlier(input).as_slice() {
            [] => input.to_string(),
            said => format!("{}\n{input}", said.join("\n")),
        }
    }

    /// A name for a new file nobody named: the model's, if it is one (`hello.js`), else one for the language the
    /// user spoke of.
    fn name_for(&self, input: &str, models: &str) -> String {
        let models = models.trim().trim_matches(|c: char| "`'\"*:,;()<>".contains(c)).to_string();
        let good = models.rsplit_once('.').is_some_and(|(a, e)| !a.is_empty() && !a.contains(' ') && (1..=5).contains(&e.len()) && e.chars().all(|c| c.is_ascii_alphabetic())) && !self.root.join(&models).exists();
        if good {
            return models;
        }
        let said = self.in_context(input).to_lowercase();
        let words: Vec<&str> = said.split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#').collect();
        let has = |ws: &[&str]| ws.iter().any(|w| words.contains(w));
        let name = if has(&["js", "javascript", "node", "nodejs"]) {
            "main.js"
        } else if has(&["python", "py", "python3"]) {
            "main.py"
        } else if has(&["html", "page", "webpage", "website", "web"]) {
            "index.html"
        } else if has(&["rust", "rs"]) {
            "main.rs"
        } else if has(&["typescript", "ts"]) {
            "main.ts"
        } else if has(&["bash", "shell", "sh"]) {
            "script.sh"
        } else if has(&["c++", "cpp"]) {
            "main.cpp"
        } else if has(&["go", "golang"]) {
            "main.go"
        } else if has(&["css"]) {
            "style.css"
        } else if has(&["markdown", "readme", "notes", "md"]) {
            "notes.md"
        } else {
            "main.py"
        };
        // The first of main.js, main-2.js, ... that isn't there.
        let (stem, ext) = name.rsplit_once('.').unwrap_or((name, ""));
        std::iter::once(name.to_string()).chain((2..).map(|n| format!("{stem}-{n}.{ext}"))).find(|f| !self.root.join(f).exists()).unwrap_or_default()
    }

    /// With the site's packages on, the one for this kind of file answers while it is written, whatever the router
    /// made of the message ("hello world in js" routes to no package; a .js file is still JavaScript).
    fn with_package_for(&self, path: &str) {
        let domain = match path.rsplit('.').next().unwrap_or("") {
            "js" | "mjs" | "cjs" | "ts" | "jsx" | "tsx" => "js",
            "html" | "htm" => "html",
            "css" => "css",
            _ => return,
        };
        if self.packages {
            *self.client.force.borrow_mut() = vec![domain.to_string()];
        }
    }

    /// The command a message asks to be run: one it names (`asked_command`), or for "run the program", "run it",
    /// the file this conversation last made, changed or read that can be run (else the folder's only one).
    fn asked(&self, input: &str) -> Option<String> {
        if let Some(c) = asked_command(input, &self.root) {
            return Some(c);
        }
        let lower = input.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
        let at = words.iter().position(|w| ["run", "execute", "start", "launch"].contains(w))?;
        let object = words.get(at + 1..).unwrap_or(&[]);
        let it = match object {
            [] => true,
            [first, ..] if ["it", "this", "that"].contains(first) => true,
            [first, rest @ ..] if ["the", "my", "our"].contains(first) => rest.first().is_some_and(|w| ["program", "script", "file", "code", "app", "thing", "one"].contains(w)),
            _ => false,
        };
        if !it {
            return None;
        }
        let by_kind = |f: &String| match f.rsplit('.').next() {
            Some("py") => Some(format!("python3 {f}")),
            Some("js") | Some("mjs") => Some(format!("node {f}")),
            Some("sh") => Some(format!("bash {f}")),
            _ => None,
        };
        let recent = self.history.iter().rev().map(|(path, _)| path).chain(self.read.iter().rev()).filter(|f| self.root.join(f).is_file()).find_map(by_kind);
        recent.or_else(|| {
            let runnable: Vec<String> = tools::tree(&self.root, 200).iter().filter_map(by_kind).collect();
            (runnable.len() == 1).then(|| runnable[0].clone())
        })
    }

    /// A piece of a file asked of the model by itself: the user's request, the file, and one question, with the
    /// reply begun for it. A small model does one thing at a time far better than three in one reply.
    #[allow(clippy::too_many_arguments)]
    fn ask(&self, input: &str, path: &str, numbered: &str, question: &str, begun: &str, stops: &[&str], max_tokens: u64, hot: bool) -> anyhow::Result<String> {
        let messages = [
            json!({"role": "system", "content": "You are a careful programmer making one small change to a file."}),
            json!({"role": "user", "content": format!("The user asked: {input}\n\nThe file {path}:\n{numbered}\n\n{question}")}),
        ];
        self.client.fill_at(&messages, begun, stops, max_tokens, if hot { Some(0.8) } else { self.client.temperature })
    }

    /// Guided, one reply made of its parts, each asked for by itself: the action's name, then what it needs.
    /// `must_answer`: the model has been going round in circles, and now answers.
    fn guided_step(&mut self, input: &str, changes: bool, must_answer: bool, cancel: &AtomicBool, emit: &mut dyn FnMut(Event)) -> anyhow::Result<crate::llm::Reply> {
        use crate::llm::{Call, Reply};
        let call = |name: &str, args: Value| Reply { text: format!("```tool\n{name} {}\n```", args["path"].as_str().or(args["pattern"].as_str()).or(args["command"].as_str()).unwrap_or("")), calls: vec![Call { id: "guided".into(), name: name.into(), args }], tokens: None, cut: false };
        let no = |did: &str, why: String| call("_no", json!({"did": did, "why": why}));
        let limit = self.client.max_tokens.unwrap_or(600);
        // A few words with no file and no question in them are talk, and are answered as talk.
        let talk = !changes && input.split_whitespace().count() <= 4 && !input.contains('?') && self.mentioned(input).is_empty();
        self.client.force.borrow_mut().clear();
        // With a check, how it stands before anything is changed: what it prints where it fails says which file is
        // at fault and what is wrong with it.
        if changes && self.check.is_some() && self.passed.is_none() {
            emit(Event::Status("running the check before the change".into()));
            if let Some((passed, out)) = self.checked() {
                self.passed = Some(passed);
                self.failing = (!passed).then_some(out);
            }
        }
        // "Which file tests remove_item?", "where is parse_args defined?": a search for the name asked about, before
        // anything else and without asking the model (it reads one file and guesses).
        let nothing_yet = self.messages.last().is_some_and(|m| m["role"] == "user" && m["content"].as_str() == Some(input));
        if let (true, Some(name)) = (nothing_yet && !changes && !must_answer, sought(input)) {
            return Ok(call("search", json!({"pattern": name})));
        }
        emit(Event::Status("choosing what to do".into()));
        let word = if must_answer || talk { "answer".to_string() } else { self.client.fill(&self.messages, "```tool\n", &[" ", "\n", "`", ":"], 8)? };
        let word = word.trim().to_lowercase();
        let done_something = self.messages.iter().rev().take_while(|m| !(m["role"] == "user" && m["content"].as_str() == Some(input))).any(|m| m["role"] == "user");
        let verb = match word.trim_matches(|c: char| !c.is_alphabetic()) {
            "edit" | "fix" | "modify" | "replace" | "update" => "change",
            "add" | "insert" => "append",
            "create" | "make" | "new" => "write",
            "cat" | "open" | "view" | "show" => "read",
            "ls" | "dir" | "files" => "list",
            "grep" | "find" => "search",
            v @ ("list" | "read" | "search" | "run" | "change" | "append" | "write") => v,
            _ => "answer",
        };
        // A question changes nothing, whatever the model reaches for.
        let verb = if !changes && ["change", "append", "write"].contains(&verb) { "answer" } else { verb };
        // A request for a change gets one tried before any answer, and the kind of change is read from the
        // user's words: a file's name that isn't there yet is a new file, "add" is lines at the end of one that
        // is, anything else one line changed.
        let tried = self.messages.iter().rev().take_while(|m| !(m["role"] == "user" && m["content"].as_str() == Some(input))).any(|m| {
            m["role"] == "assistant" && ["change", "append", "write"].iter().any(|v| m["content"].as_str().is_some_and(|t| t.starts_with(&format!("```tool\n{v}"))))
        });
        let lower = input.trim_start().to_lowercase();
        let verb = if changes && !must_answer && (["change", "append", "write"].contains(&verb) || (verb == "answer" && !tried)) {
            let page = page_request(input) && self.mentioned(input).is_empty() && self.new_name(input).is_none();
            if page && (!tried || self.not_kept > 0) {
                "write"
            } else if tried && verb == "write" && self.new_name(input).is_none() {
                "answer"
            } else if !tried && self.new_name(input).is_some() {
                "write"
            } else if ["add ", "append ", "insert ", "please add "].iter().any(|w| lower.starts_with(w)) || verb == "append" {
                "append"
            } else if verb == "write" && self.new_name(input).is_some() {
                "write"
            } else {
                "change"
            }
        } else {
            verb
        };
        // Nothing here to change (an empty folder, or no file the request could mean): the change is a new file.
        let verb = if changes && ["change", "append"].contains(&verb) && self.pick_file(input, "").is_none() { "write" } else { verb };
        // After a change that wasn't kept, the same kind of change is tried again (it is written differently each
        // time), not whatever the model reaches for next.
        let last_kind = self.messages.iter().rev().filter(|m| m["role"] == "assistant").find_map(|m| ["change", "append", "write"].into_iter().find(|v| m["content"].as_str().is_some_and(|t| t.starts_with(&format!("```tool\n{v}")))));
        let verb = match last_kind {
            Some(kind) if changes && !must_answer && self.not_kept > 0 && self.not_kept < 4 => kind,
            _ => verb,
        };
        // "Run the tests" is a run, whatever else the model reaches for first (once).
        let ran = self.messages.iter().rev().take_while(|m| !(m["role"] == "user" && m["content"].as_str() == Some(input))).any(|m| m["role"] == "assistant" && m["content"].as_str().is_some_and(|t| t.starts_with("```tool\nrun")));
        // (In a request for a change too, the run comes after the change: "fix it, then run the tests".)
        let made = self.messages.iter().rev().take_while(|m| !(m["role"] == "user" && m["content"].as_str() == Some(input))).any(|m| m["role"] == "user" && m["content"].as_str().is_some_and(|t| t.contains(". Done; it now has:")));
        if !must_answer && !ran && (!changes || made) && self.asked(input).is_some() {
            let command = self.asked(input).unwrap_or_default();
            return Ok(call("run", json!({"command": command})));
        }
        // A file the user named is read before anything is said about it.
        let unread = self.mentioned(input).into_iter().find(|f| !self.read.contains(f));
        if let (Some(f), true) = (&unread, !changes && !must_answer && ["answer", "list", "search"].contains(&verb)) {
            return Ok(call("read", json!({"path": f, "plain": true})));
        }
        let named = |verb: &str| -> anyhow::Result<String> { Ok(self.client.fill(&self.messages, &format!("```tool\n{verb} "), &["\n", "`"], 30)?.split_whitespace().next().unwrap_or("").to_string()) };
        let files = || tools::tree(&self.root, 40).join(", ");
        match verb {
            "answer" => {
                // After results, the answer is asked for in a conversation of its own (the question and what was
                // found); before any, it is what the model says next.
                // "What files are here?" after a listing is answered with the listing: a small model names one.
                let listed = self.messages.last().and_then(|m| m["content"].as_str()).is_some_and(|t| t.starts_with("Result of `list .`"));
                if listed && files_question(input) {
                    let names = tools::tree(&self.root, 60);
                    let said = if names.is_empty() { "This folder is empty.".to_string() } else { format!("This folder has {} file{}: {}.", names.len(), if names.len() == 1 { "" } else { "s" }, names.join(", ")) };
                    emit(Event::Text(said.clone()));
                    return Ok(Reply { text: said, calls: Vec::new(), tokens: None, cut: false });
                }
                let said = if done_something || talk { String::new() } else { self.client.fill(&self.messages, "```tool\nanswer ", &["```"], limit)?.trim().to_string() };
                if said.is_empty() {
                    return self.client.plain(&self.messages, cancel, &mut |t| emit(Event::Text(t.to_string())));
                }
                emit(Event::Text(said.clone()));
                Ok(Reply { text: said, calls: Vec::new(), tokens: None, cut: false })
            }
            "list" => {
                let path = self.resolve(&named("list")?);
                Ok(call("list", json!({"path": if self.root.join(&path).is_dir() { path } else { ".".into() }})))
            }
            "read" => {
                let path = self.resolve(&named("read")?);
                let path = if self.root.join(&path).is_file() { path } else { unread.unwrap_or(path) };
                Ok(if self.root.join(&path).is_file() { call("read", json!({"path": path, "plain": true})) } else { no(&format!("read {path}"), format!("There is no file {path}. The files here: {}", files())) })
            }
            "search" => {
                let pattern = self.client.fill(&self.messages, "```tool\nsearch ", &["\n", "`"], 30)?.trim().trim_matches(|c| "\"'".contains(c)).to_string();
                Ok(if pattern.is_empty() { no("search", "Search for what? Give some text that the files may have.".into()) } else { call("search", json!({"pattern": pattern})) })
            }
            "run" => {
                // The command the user gave, if they gave one ("run test.py": by the file's kind); else the model's.
                let command = match self.asked(input) {
                    Some(c) => c,
                    None => self.client.fill(&self.messages, "```tool\nrun ", &["\n```", "```", "\n"], 200)?.trim().to_string(),
                };
                // A command the model made up must at least start with a program that is here.
                let program = command.split_whitespace().next().unwrap_or("").to_string();
                let known = !program.is_empty() && std::process::Command::new("bash").args(["-c", &format!("command -v -- {program:?}")]).output().is_ok_and(|o| o.status.success());
                Ok(if command.is_empty() {
                    no("run", "Run what? Give the shell command.".into())
                } else if !known {
                    no(&format!("run {command}"), format!("Not run: there is no program called {program} here. The files: {}. To run a file, say for example: python3 NAME.py, or node NAME.js.", if files().is_empty() { "none yet".into() } else { files() }))
                } else {
                    call("run", json!({"command": command}))
                })
            }
            "write" => {
                let path = match self.new_name(input) {
                    Some(name) => name,
                    // A page or a program asked for without a name is index.html, or the first page-N.html free.
                    None if page_request(input) => std::iter::once("index.html".to_string()).chain((2..).map(|n| format!("page-{n}.html"))).find(|f| !self.root.join(f).exists()).unwrap_or_default(),
                    None => self.name_for(input, &named("write")?),
                };
                if path.is_empty() || self.root.join(&path).is_dir() {
                    return Ok(no("write", "Write which file? Give the new file's name.".into()));
                }
                if self.root.join(&path).is_file() {
                    return Ok(no(&format!("write {path}"), format!("{path} is already there, and write is for new files. To change one of its lines use change; to add lines at its end use append.")));
                }
                self.with_package_for(&path);
                emit(Event::Status(format!("writing {path}")));
                // A page is asked for as the site's packages were taught it: the request alone, the reply a
                // program in one html block (and it may be long). Any other file, with a line of instruction.
                let web = path.ends_with(".html");
                let asked = self.in_context(input);
                // A page that ran and missed something asked for (world.rs): the model sees it and what was seen.
                let missed = if web { crate::world::WORLD.lock().ok().and_then(|mut w| w.feedback.take()) } else { None };
                let messages = if let Some((page, told)) = missed {
                    vec![json!({"role": "user", "content": asked}), json!({"role": "assistant", "content": format!("```html\n{}\n```", page.trim_end())}), json!({"role": "user", "content": told})]
                } else if web {
                    vec![json!({"role": "user", "content": asked})]
                } else {
                    vec![
                        json!({"role": "system", "content": "You are a careful programmer writing one new file."}),
                        json!({"role": "user", "content": format!("The user asked: {asked}\n\nWrite the whole content of the new file {path}, and nothing else.")}),
                    ]
                };
                // After a try that wasn't kept, with some chance in the writing (0.7, as the best-of-four runs).
                let heat = if self.not_kept > 0 { Some(0.7) } else { self.client.temperature };
                let content = self.client.fill_at(&messages, &fence(&path), &["\n```", "```"], if web { limit.max(2000) } else { limit }, heat)?;
                // A small model can run on: the same function again and again until its tokens are spent.
                let (content, cut) = tools::unlooped(&content);
                if cut > 0 {
                    emit(Event::Note(format!("{cut} lines of {path} that only repeated the ones before them were left out")));
                }
                Ok(call("write", json!({"path": path, "content": content.trim_end().to_string() + "\n"})))
            }
            _ => {
                let path = self.pick_file(input, &named(verb)?).unwrap_or_default();
                self.with_package_for(&path);
                // Where the check fails before the change, what it prints goes with the request to every question
                // about the change.
                // Only for a request to mend, and not on the first try where the request itself says what is wrong
                // (it names something the file has: "total_value gives wrong results"): there a small model does
                // better without a traceback to be led astray by.
                let names_it = {
                    let lower = std::fs::read_to_string(self.root.join(&path)).unwrap_or_default().to_lowercase();
                    input.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '_').any(|w| w.len() >= 5 && !["wrong", "results", "gives", "tests", "should", "which", "there", "thing", "print", "return", "value", "class"].contains(&w) && lower.contains(w))
                };
                let told = self.failing.clone().filter(|_| self.mending && (self.not_kept > 0 || !names_it));
                let request = match &told {
                    Some(out) => format!("{input}\n\nRight now `{}` fails with:\n{}", self.check.clone().unwrap_or_default(), tools::capped(out, 1200)),
                    None => input.to_string(),
                };
                let input = request.as_str();
                let Ok(body) = std::fs::read_to_string(self.root.join(&path)) else {
                    let which = if path.is_empty() { "No file here fits that".to_string() } else { format!("There is no file {path}") };
                    return Ok(no(&format!("{verb} {path}"), format!("{which}. The files here: {}. For a new file, use write.", if files().is_empty() { "none yet".into() } else { files() })));
                };
                if !self.read.contains(&path) {
                    self.read.push(path.clone());
                }
                let numbered: Vec<String> = body.lines().enumerate().map(|(i, l)| format!("{:>3}| {l}", i + 1)).collect();
                let numbered = tools::capped(&numbered.join("\n"), self.cap);
                let lines: Vec<&str> = body.lines().collect();
                if verb == "append" {
                    emit(Event::Status(format!("writing the lines to add to {path}")));
                    let new = self.ask(input, &path, &numbered, &format!("Write ONLY the new lines to add at the end of {path} (not the lines it already has), indented to fit there."), &fence(&path), &["\n```", "```"], limit, self.not_kept > 0)?;
                    // Without the file's own lines, where it wrote them out again before the new ones.
                    let mut new: Vec<&str> = new.lines().map(crate::llm::unnumbered).collect();
                    if lines.len() >= 2 && new.len() > lines.len() && new[..lines.len()] == lines[..] {
                        new.drain(..lines.len());
                    }
                    return Ok(call("append", json!({"path": path, "content": new.join("\n")})));
                }
                emit(Event::Status(format!("finding the line of {path} to change")));
                let line = self.ask(input, &path, &numbered, "Which ONE line must be changed to do what the user asked? Reply with that line's number.", "Line ", &[" ", "\n", ".", ":", ","], 6, false)?;
                let Some(n) = line.trim().trim_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().ok().filter(|n| (1..=lines.len()).contains(n)) else {
                    return Ok(no(&format!("change {path}"), format!("Nothing changed: {path} has lines 1 to {}, and no line was picked.", lines.len())));
                };
                // It copies a line asked for alone; it rewrites a few lines well. So: the lines around the one it
                // picked (a short file whole), written again with the change, and put back in their place.
                let (from, to) = if lines.len() <= 8 { (1, lines.len()) } else { (n.saturating_sub(2).max(1), (n + 2).min(lines.len())) };
                let old = lines[from - 1..to].join("\n");
                let question = format!("The change is at line {n}. Here are lines {from} to {to}:\n{}{old}\n```\n\nWrite these lines again, changed to do what the user asked. Change only what must change and keep the rest exactly as it is.", fence(&path));
                // A second try, where the first gave the lines back unchanged, says which line is the wrong one.
                let pointed = format!("Line {n} is wrong for what the user asked. It is now:\n{}\n\nHere are lines {from} to {to}:\n{}{old}\n```\n\nWrite these lines again with line {n} corrected, and the rest exactly as it is.", lines[n - 1], fence(&path));
                let mut new = String::new();
                emit(Event::Status(format!("writing lines {from} to {to} of {path} again")));
                for q in [&question, &pointed] {
                    // After a change that wasn't kept, with some chance in the writing, so it isn't the same again.
                    new = self.ask(input, &path, &numbered, q, &fence(&path), &["\n```", "```"], limit, self.not_kept > 0)?;
                    let mut got: Vec<&str> = new.lines().map(crate::llm::unnumbered).collect();
                    // It may start a line or two early, or run a line or two on, for context: those are the
                    // file's own lines around the piece, and are not put in twice.
                    for k in (1..=3usize).rev() {
                        if from > k && got.len() > k && got[..k] == lines[from - 1 - k..from - 1] {
                            got.drain(..k);
                            break;
                        }
                    }
                    for k in (1..=3usize).rev() {
                        if to + k <= lines.len() && got.len() > k && got[got.len() - k..] == lines[to..to + k] {
                            got.truncate(got.len() - k);
                            break;
                        }
                    }
                    new = got.join("\n").trim_end().to_string();
                    if new.trim() != old.trim() {
                        break;
                    }
                }
                let (mut from, mut to) = (from, to);
                if new.trim() == old.trim() {
                    // Third: the one line by itself, with some chance in the writing; kept only if it is still
                    // mostly the old line.
                    let was = lines[n - 1];
                    let one = self.ask(input, &path, &numbered, &format!("Line {n} is wrong for what the user asked:\n{was}\n\nWrite the corrected line {n}. It must be different from the line above."), &fence(&path), &["\n"], 120, true)?;
                    let one = crate::llm::unnumbered(&one).trim_end().to_string();
                    let kept = was.trim().chars().filter(|c| one.contains(*c)).count() * 2 >= was.trim().chars().count();
                    if !one.trim().is_empty() && one.trim() != was.trim() && kept {
                        let indent: String = was.chars().take_while(|c| c.is_whitespace()).collect();
                        new = format!("{indent}{}", one.trim_start());
                        (from, to) = (n, n);
                    }
                }
                if new.trim() == old.trim() || new.trim().is_empty() {
                    // Counted with the changes not kept, so the next try is written differently.
                    self.not_kept += 1;
                    self.client.attempt.set(self.not_kept);
                    return Ok(no(&format!("change {path} {n}"), format!("Nothing changed: the lines came back as they were. Look again at which line is wrong in {path}.")));
                }
                if new.lines().count() > (to - from + 1) * 2 + 6 {
                    return Ok(no(&format!("change {path} {n}"), "Nothing changed: far more lines came back than were there.".to_string()));
                }
                Ok(call("change", json!({"path": path, "line": from, "to": to, "content": new})))
            }
        }
    }

    /// One turn: the user's message and everything the model does about it.
    pub fn turn(&mut self, input: &str, cancel: &AtomicBool, emit: &mut dyn FnMut(Event)) {
        if self.messages.is_empty() {
            self.clear();
        }
        self.messages.push(json!({"role": "user", "content": input}));
        let changes = wants_change(input);
        // A request to mend something: a change that leaves the check failing is then not the mend.
        let mending = input.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| ["fix", "bug", "fails", "failing", "fail", "wrong", "broken", "error", "crash", "crashes", "pass", "passes", "passing", "repair", "mend"].contains(&w));
        // "Fix it, then run test.py to make sure it passes": that command is this turn's check.
        if self.check_from_message {
            (self.check, self.check_from_message) = (None, false);
        }
        if let (true, None, Some(cmd)) = (changes && self.client.guided, &self.check, self.asked(input)) {
            (self.check, self.check_from_message) = (Some(cmd), true);
        }
        // Else the folder's own tests, where it has them.
        if let (None, Some(cmd)) = (&self.check, &self.found_check) {
            (self.check, self.check_from_message) = (Some(cmd.clone()), true);
        }
        self.mending = mending;
        self.passed = None;
        self.spare = None;
        self.failing = None;
        self.not_kept = 0;
        self.client.attempt.set(0);
        self.client.route = self.packages.then(|| input.to_string());
        let mut named: Vec<String> = Vec::new();
        // Calls made since anything last changed, and how many replies in a row only repeated one of them: a small
        // model can ask for the same thing for ever.
        let (mut seen, mut repeats): (Vec<String>, usize) = (Vec::new(), 0);
        for step in 0.. {
            if cancel.load(Ordering::Relaxed) {
                emit(Event::Note("stopped".into()));
                break;
            }
            if step >= self.max_steps {
                emit(Event::Note(format!("stopped after {} steps; say \"go on\" to continue", self.max_steps)));
                break;
            }
            if self.trim() {
                emit(Event::Note("the oldest messages were dropped to make room".into()));
            }
            // Guided, two changes made are a turn's worth: a small model otherwise changes the same lines again
            // and again.
            let made = self.messages.iter().rev().take_while(|m| !(m["role"] == "user" && m["content"].as_str() == Some(input))).filter(|m| m["role"] == "user" && m["content"].as_str().is_some_and(|t| t.contains(". Done; it now has:"))).count();
            let reply = if self.client.guided {
                self.guided_step(input, changes, repeats > 1 || made >= 2, cancel, emit)
            } else {
                self.client.chat(&self.messages, cancel, &mut |t| emit(Event::Text(t.to_string())))
            };
            let reply = match reply {
                Ok(r) => r,
                Err(e) => {
                    emit(Event::Error(format!("{e:#}")));
                    break;
                }
            };
            let now = self.client.packages.borrow().clone();
            if self.packages && now != named {
                emit(Event::Note(if now.is_empty() { "answering without a package".into() } else { format!("answering with {}", now.join(", ")) }));
                named = now;
            }
            if let Some((p, c)) = reply.tokens {
                emit(Event::Tokens(p, c));
            }
            let mut message = json!({"role": "assistant", "content": reply.text});
            if self.client.native && !reply.calls.is_empty() {
                message["tool_calls"] = reply
                    .calls
                    .iter()
                    .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.args.to_string()}}))
                    .collect();
            }
            self.messages.push(message);
            if reply.calls.is_empty() {
                if reply.text.trim().is_empty() {
                    emit(Event::Note("the model gave no answer".into()));
                }
                if reply.cut {
                    emit(Event::Note("the reply was cut off at its token limit".into()));
                }
                break;
            }
            let calls: Vec<crate::llm::Call> = reply.calls.into_iter().map(|c| self.small(c)).collect();
            let asked = calls.iter().map(|c| format!("{} {}", c.name, c.args)).collect::<Vec<_>>().join("\n");
            repeats = if seen.contains(&asked) && self.not_kept == 0 { repeats + 1 } else { 0 };
            if self.not_kept >= 4 {
                match self.spare.take() {
                    // Better a page that stands still than no page: the last try without an error is left for
                    // the user, who is told what is wrong with it.
                    Some((path, content, why)) if !self.root.join(&path).exists() && std::fs::write(self.root.join(&path), &content).is_ok() => {
                        self.history.push((path.clone(), None));
                        let said = format!("Four tries at {path} did not pass. The best of them is kept so you can see it, but {why}. /undo removes it.");
                        self.messages.push(json!({"role": "assistant", "content": said}));
                        emit(Event::Note(said));
                    }
                    _ => emit(Event::Note("stopped: four changes in a row could not be kept".into())),
                }
                break;
            }
            if calls.iter().any(|c| tools::find(&c.name).is_some_and(|t| t.asks)) {
                seen.clear();
            }
            seen.push(asked);
            if repeats >= 3 {
                emit(Event::Note("stopped: the model asked for the same thing four times".into()));
                break;
            }
            for call in &calls {
                if call.name == "_no" {
                    // A change or an append that can't be made as asked: why, as its result.
                    let why = call.args["why"].as_str().unwrap_or("").to_string();
                    self.messages.push(json!({"role": "user", "content": format!("Result of `{}`:\n{why}", call.args["did"].as_str().unwrap_or(""))}));
                    emit(Event::Tool(call.args["did"].as_str().unwrap_or("").to_string(), false, why));
                    continue;
                }
                let (title, lines) = tools::describe(&self.root, &call.name, &call.args);
                let title = call.args["_did"].as_str().map_or(title, String::from);
                if repeats > 0 {
                    // Not run again: the result is already in the conversation. Guided, the next reply must answer.
                    let told = "Result of `the same action again`: You already did exactly this and its result is above. Don't do it again: use what you have and answer, or do something else.".to_string();
                    self.messages.push(if self.client.native {
                        json!({"role": "tool", "tool_call_id": call.id, "content": told})
                    } else {
                        json!({"role": "user", "content": told})
                    });
                    emit(Event::Tool(format!("{title} (again, not run)"), false, String::new()));
                    continue;
                }
                let asks = tools::find(&call.name).is_some_and(|t| t.asks) && !self.allowed.contains(&call.name);
                let mut refused = cancel.load(Ordering::Relaxed);
                if asks && !refused {
                    let (tx, rx) = channel();
                    emit(Event::Ask(title.clone(), lines, tx));
                    match rx.recv().unwrap_or(Answer::No) {
                        Answer::Yes => {}
                        Answer::Always => self.allowed.push(call.name.clone()),
                        Answer::No => refused = true,
                    }
                }
                let path = call.args["path"].as_str().unwrap_or("").to_string();
                let before = std::fs::read_to_string(self.root.join(&path)).ok().filter(|_| !path.is_empty());
                let guarded = self.client.guided && call.name == "write";
                let (ok, output) = if refused {
                    (false, "The user refused this. Don't try it again; ask what they want, or do it another way.".to_string())
                } else if guarded && !changes {
                    (false, "Not written: the user asked a question, not for a change. Answer the question.".to_string())
                } else if guarded && before.is_some() && call.args["_did"].is_null() {
                    // A whole file is more than it can write back: it changes a line or adds lines.
                    (false, format!("Not written: {path} is already there, and write is for new files. To change one of its lines: read {path}, then change {path} N (N is the line's number) with the new text on the next line. To add lines at its end: append {path}."))
                } else {
                    if call.name == "read" && !self.read.contains(&path) {
                        self.read.push(path.clone());
                    }
                    let changing = ["write", "edit"].contains(&call.name.as_str());
                    // A page that is there is looked at in the browser before it is changed, to tell what the
                    // change did from how it already was.
                    let page_before = if changing && before.is_some() {
                        if tools::PAGE_CHECK.get().is_some() && path.ends_with(".html") {
                            emit(Event::Status(format!("opening {path} in the browser, before the change")));
                        }
                        tools::page(&self.root, &path)
                    } else {
                        None
                    };
                    if changing && self.check.is_some() && self.passed.is_none() {
                        emit(Event::Status("running the check before the change".into()));
                        self.passed = self.checked().map(|(passed, _)| passed);
                    }
                    let done = match tools::call(&self.root, &call.name, &call.args) {
                        // A small model stops after reading: what to do next, said where it will look.
                        Ok(out) if self.client.guided && call.name == "read" => {
                            // Other files of the folder this one names (an import, a script tag): where to look next.
                            let named: Vec<String> = tools::tree(&self.root, 40)
                                .into_iter()
                                .filter(|f| *f != path && !self.read.contains(f))
                                .filter(|f| {
                                    let stem = std::path::Path::new(f).file_stem().map_or(String::new(), |s| s.to_string_lossy().to_string());
                                    stem.len() > 2 && out.split(|c: char| !c.is_alphanumeric() && c != '_').any(|w| w == stem)
                                })
                                .collect();
                            let also = if named.is_empty() { String::new() } else { format!(" This file uses {}: read that too if the answer may be there.", named.join(", ")) };
                            let next = if changes {
                                "to fix or change a line of this file, use change. To add new lines at its end, use append.".to_string()
                            } else {
                                format!("answer the user's question from this.{also}")
                            };
                            (true, format!("{}\n\n(Next: {next})", tools::capped(&out, self.cap)))
                        }
                        // Guided, the folder's files two deep, by their paths: from `src/` and `test.py` a small
                        // model makes `src/test.py`.
                        Ok(_) if self.client.guided && call.name == "list" && call.args["path"] == "." => {
                            (true, format!("The files here:\n{}\n\n(Next: answer the user's question from this, or read a file if you need what is in it.)", tools::tree(&self.root, 60).join("\n")))
                        }
                        // What a search for a name found, sorted for a small model: the files that define it and
                        // the files that only use it (it otherwise answers "which file tests it?" with the definer).
                        Ok(out) if self.client.guided && call.name == "search" && out.contains(':') => {
                            let name = call.args["pattern"].as_str().unwrap_or("").replace("\\b", "");
                            let (mut defines, mut uses): (Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new());
                            for line in out.lines() {
                                let mut parts = line.splitn(3, ':');
                                let (Some(file), Some(_), Some(text)) = (parts.next(), parts.next(), parts.next()) else { continue };
                                let file = file.trim_start_matches("./");
                                let defining = ["def ", "function ", "class ", "fn ", "const ", "let ", "var "].iter().any(|k| text.contains(&format!("{k}{name}")));
                                let list = if defining { &mut defines } else { &mut uses };
                                if !list.contains(&file) {
                                    list.push(file);
                                }
                            }
                            uses.retain(|f| !defines.contains(f));
                            let sorted = match (defines.is_empty(), uses.is_empty()) {
                                (false, false) => format!("\n\nSo: {name} is defined in {}, and used (called, tested) in {}.", defines.join(", "), uses.join(", ")),
                                (false, true) => format!("\n\nSo: {name} is defined in {}, and no other file has it.", defines.join(", ")),
                                (true, false) => format!("\n\nSo: {name} is in {}.", uses.join(", ")),
                                _ => String::new(),
                            };
                            (true, format!("{}{sorted}\n\n(Next: answer the user's question from this.)", tools::capped(&out, self.cap)))
                        }
                        Ok(out) if self.client.guided && !changes && ["list", "search"].contains(&call.name.as_str()) => {
                            (true, format!("{}\n\n(Next: answer the user's question from this, or read a file if you need what is in it.)", tools::capped(&out, self.cap)))
                        }
                        // So that it can say what it changed: the lines as they now are.
                        Ok(out) if self.client.guided && call.name == "write" => {
                            let now = call.args["_now"].as_str().or(call.args["content"].as_str()).unwrap_or("");
                            (true, format!("{out}. Done; it now has:\n{}\n\n(Next: if that was all the user asked, answer and say what you changed.)", tools::capped(now, self.cap)))
                        }
                        // How a command went, in words: a small model reads "[exit code 1]" as nothing.
                        Ok(out) if self.client.guided && call.name == "run" => {
                            let went = if out.ends_with("[exit code 0]") { "The command succeeded" } else { "The command FAILED" };
                            (true, format!("{}\n\n(Next: {went}. Tell the user that, and what the output above shows.)", tools::capped(&out, self.cap)))
                        }
                        Ok(out) => (true, tools::capped(&out, self.cap)),
                        Err(e) => (false, format!("Failed: {e:#}")),
                    };
                    // A change is looked at before it stands: the file must still parse, and the user's check
                    // must not be worse for it. Guided, one that fails is taken back (a small model mends a
                    // clean file better than its own broken one); otherwise the model is told, and mends it.
                    match done {
                        (true, said) if changing => {
                            self.history.push((path.clone(), before.clone()));
                            let broken = tools::syntax(&self.root, &path).map(|e| format!("{path} would not parse:\n{e}"));
                            // A page is opened in the browser and used. It fails if it has an error or shows
                            // nothing where it had none and showed something before; a new page with a script
                            // or a canvas also if nothing on it ever changes.
                            let broken = broken.or_else(|| {
                                if tools::PAGE_CHECK.get().is_some() && path.ends_with(".html") {
                                    emit(Event::Status(format!("opening {path} in the browser")));
                                }
                                let (works, why, hard) = tools::page(&self.root, &path)?;
                                let lively = call.args["content"].as_str().is_some_and(|c| c.contains("<script") || c.contains("<canvas"));
                                let failed = match &page_before {
                                    Some((worked, _, was_hard)) => (hard && !was_hard) || (*worked && !works),
                                    None => hard || (!works && lively),
                                };
                                if failed {
                                    return Some(format!("the page {path} does not work in the browser: {why}"));
                                }
                                // The request check (world.rs): a page that runs, against what was asked for.
                                if !works || !crate::world::on() {
                                    return None;
                                }
                                emit(Event::Status(format!("checking {path} against what was asked for")));
                                crate::world::check(&self.client, &self.root, &path, input, &mut |said| emit(Event::Note(said)))
                            });
                            if broken.is_none() && self.check.is_some() {
                                emit(Event::Status("running the check".into()));
                            }
                            let failed = broken.clone().or_else(|| self.checked().filter(|(passed, _)| !passed).map(|(_, out)| format!("the check `{}` fails:\n{out}", self.check.clone().unwrap_or_default())));
                            let regress = broken.is_some() || self.passed == Some(true) || mending;
                            match failed {
                                Some(why) if self.client.guided && regress => {
                                    // A new file's try is put by: one with no error in it rather than one with.
                                    let soft = !why.contains("error") && !why.contains("would not parse");
                                    if before.is_none() && (self.spare.is_none() || soft) {
                                        self.spare = Some((path.clone(), call.args["content"].as_str().unwrap_or("").to_string(), why.clone()));
                                    }
                                    self.undo_quietly();
                                    self.not_kept += 1;
                                    self.client.attempt.set(self.not_kept);
                                    (false, format!("Not kept: with that change, {why}\n\n(The file is as it was. Try the change again, differently.)"))
                                }
                                Some(why) => {
                                    // Kept: it failed before the change too, or the model is one that mends its own.
                                    self.not_kept = 0;
                                    let still = if self.passed == Some(false) { "As before the change" } else { "But now" };
                                    (true, format!("{said}\n\n{still}, {why}"))
                                }
                                None if self.check.is_some() => {
                                    self.not_kept = 0;
                                    self.passed = Some(true);
                                    (true, format!("{said}\n\nThe check `{}` passes.", self.check.clone().unwrap_or_default()))
                                }
                                None => {
                                    self.not_kept = 0;
                                    (true, said)
                                }
                            }
                        }
                        other => other,
                    }
                };
                self.messages.push(if self.client.native {
                    json!({"role": "tool", "tool_call_id": call.id, "content": output})
                } else {
                    json!({"role": "user", "content": format!("Result of `{title}`:\n{output}")})
                });
                // What comes next is said to the model, not shown to the user.
                let shown = match output.rfind("\n\n(Next: ").or(output.rfind("\n\n(The file is as it was.")) {
                    Some(at) => output[..at].to_string(),
                    None => output,
                };
                emit(Event::Tool(title, ok, shown));
            }
        }
        emit(Event::Done);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    use serde_json::{Value, json};

    use super::{Agent, Answer, Event};
    use crate::llm::Client;

    /// What a stand-in for the model says next: text, or calls of tools.
    enum Says {
        Text(&'static str),
        Calls(Vec<(&'static str, Value)>),
    }

    /// An endpoint that answers each request with the next of `script` (streamed or not, as asked) and keeps the
    /// requests it got. Past the script's end it says "done".
    fn stand_in(script: Vec<Says>) -> (String, Arc<Mutex<Vec<Value>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
        let got = Arc::new(Mutex::new(Vec::new()));
        let kept = got.clone();
        std::thread::spawn(move || {
            let mut script = script.into_iter();
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let (mut line, mut length) = (String::new(), 0);
                while reader.read_line(&mut line).is_ok_and(|n| n > 2) {
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap_or(0);
                    }
                    line.clear();
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let says = script.next().unwrap_or(Says::Text("done"));
                let message = match &says {
                    Says::Text(t) => json!({"role": "assistant", "content": t}),
                    Says::Calls(calls) => json!({"role": "assistant", "content": "", "tool_calls": calls.iter().enumerate().map(|(i, (name, args))| json!({"index": i, "id": format!("c{i}"), "type": "function", "function": {"name": name, "arguments": args.to_string()}})).collect::<Vec<_>>()}),
                };
                let out = if req["stream"] == true {
                    format!("data: {}\n\ndata: [DONE]\n\n", json!({"choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]}))
                } else {
                    json!({"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}).to_string()
                };
                kept.lock().unwrap().push(req);
                let _ = write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{out}", out.len());
            }
        });
        (endpoint, got)
    }

    /// An agent in a folder of its own with `files`, talking to a stand-in that says `script`.
    fn agent(name: &str, native: bool, guided: bool, files: &[(&str, &str)], script: Vec<Says>) -> (Agent, Arc<Mutex<Vec<Value>>>) {
        let root = std::env::temp_dir().join(format!("agent-loop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for (path, body) in files {
            std::fs::create_dir_all(root.join(path).parent().unwrap()).unwrap();
            std::fs::write(root.join(path), body).unwrap();
        }
        let (endpoint, got) = stand_in(script);
        let client = Client { endpoint, model: "stand-in".into(), key: None, native, guided, temperature: None, max_tokens: None, route: None, force: Default::default(), packages: Default::default(), attempt: Default::default(), debug: None };
        let agent = Agent {
            client,
            root: root.canonicalize().unwrap(),
            messages: Vec::new(),
            allowed: Vec::new(),
            max_steps: 12,
            cap: 3000,
            budget: 100_000,
            read: Vec::new(),
            packages: false,
            check: None,
            check_from_message: false,
            mending: false,
            found_check: None,
            failing: None,
            spare: None,
            passed: None,
            not_kept: 0,
            history: Vec::new(),
        };
        (agent, got)
    }

    /// A turn, with every question answered `yes`: what was shown, as lines ("tool ok read a.txt", "text ...").
    fn turn(agent: &mut Agent, input: &str, yes: bool) -> Vec<String> {
        let mut seen = Vec::new();
        agent.turn(input, &AtomicBool::new(false), &mut |e| match e {
            Event::Text(t) => seen.push(format!("text {t}")),
            Event::Ask(title, _, answer) => {
                seen.push(format!("ask {title}"));
                let _ = answer.send(if yes { Answer::Yes } else { Answer::No });
            }
            Event::Tool(title, ok, _) => seen.push(format!("tool {} {title}", if ok { "ok" } else { "failed" })),
            Event::Note(n) => seen.push(format!("note {n}")),
            Event::Error(e) => seen.push(format!("error {e}")),
            Event::Tokens(..) | Event::Status(_) | Event::Show(_) | Event::Done => {}
        });
        seen
    }

    #[test]
    fn native_tools_run_and_their_results_go_back() {
        let (mut a, got) = agent("native", true, false, &[("notes.txt", "remember the milk\n")], vec![Says::Calls(vec![("read", json!({"path": "notes.txt"}))]), Says::Text("It says to remember the milk.")]);
        let seen = turn(&mut a, "what do my notes say?", true);
        assert_eq!(seen, ["tool ok read notes.txt", "text It says to remember the milk."]);
        let got = got.lock().unwrap();
        // The second request carries the call and its result; the tools were offered.
        assert_eq!(got.len(), 2);
        assert!(got[0]["tools"].as_array().is_some_and(|t| t.len() == 6));
        assert_eq!(got[1]["messages"][2]["tool_calls"][0]["function"]["name"], "read");
        assert!(got[1]["messages"][3]["content"].as_str().unwrap().contains("remember the milk"));
        assert_eq!(got[1]["messages"][3]["tool_call_id"], "c0");
    }

    #[test]
    fn a_change_asks_first_and_a_no_changes_nothing() {
        let script = || vec![Says::Calls(vec![("write", json!({"path": "new.txt", "content": "hello\n"}))]), Says::Text("ok")];
        let (mut a, got) = agent("refuse", true, false, &[], script());
        assert_eq!(turn(&mut a, "make new.txt", false), ["ask write new.txt (1 lines)", "tool failed write new.txt (1 lines)", "text ok"]);
        assert!(!a.root.join("new.txt").exists());
        assert!(got.lock().unwrap()[1]["messages"][3]["content"].as_str().unwrap().contains("refused"));
        // With a yes it is made, and /undo takes it away again.
        let (mut a, _) = agent("accept", true, false, &[], script());
        turn(&mut a, "make new.txt", true);
        assert_eq!(std::fs::read_to_string(a.root.join("new.txt")).unwrap(), "hello\n");
        assert!(a.undo().contains("is gone") && !a.root.join("new.txt").exists());
        assert_eq!(a.undo(), "nothing to undo");
    }

    #[test]
    fn text_blocks_are_tools_and_a_repeat_is_not_run_again() {
        let list = "I'll look.\n```tool\nlist .\n```";
        let (mut a, got) = agent("text", false, false, &[("a.txt", "x\n")], vec![Says::Text(list), Says::Text(list), Says::Text("There is one file, a.txt.")]);
        let seen = turn(&mut a, "what is here?", true);
        assert_eq!(seen, [&format!("text {list}"), "tool ok list .", &format!("text {list}"), "tool failed list . (again, not run)", "text There is one file, a.txt."]);
        let got = got.lock().unwrap();
        assert!(got[0]["tools"].is_null() && got[0]["messages"][0]["content"].as_str().unwrap().contains("```tool"));
        assert_eq!(got[1]["messages"][3]["content"], "Result of `list .`:\na.txt");
    }

    #[test]
    fn guided_a_fix_is_asked_for_piece_by_piece_and_a_broken_one_is_not_kept() {
        let files = [("calc.py", "def add(a, b):\n    return a - b\n")];
        // The action, its file; then change: its file, the line, the lines again; then the answer.
        let fix = |lines: &'static str| vec![Says::Text("read"), Says::Text(" calc.py"), Says::Text("change"), Says::Text("calc.py"), Says::Text("2"), Says::Text(lines)];
        let mut script = fix("def add(a, b):\n    return a + b");
        script.extend([Says::Text("answer"), Says::Text("I changed the minus to a plus.")]);
        let (mut a, got) = agent("guided", false, true, &files, script);
        a.allowed = vec!["write".into()];
        let seen = turn(&mut a, "Fix the bug in calc.py so that add adds.", true);
        assert_eq!(seen, ["tool ok read calc.py", "tool ok change calc.py 1", "text I changed the minus to a plus."]);
        assert_eq!(std::fs::read_to_string(a.root.join("calc.py")).unwrap(), "def add(a, b):\n    return a + b\n");
        // The line was asked for by itself, with the numbered file, and the reply was begun for the model.
        let got = got.lock().unwrap();
        let line = got.iter().find(|r| r["messages"][1]["content"].as_str().is_some_and(|t| t.contains("Which ONE line"))).unwrap();
        assert!(line["messages"][1]["content"].as_str().unwrap().contains("  2|     return a - b"));
        assert_eq!(line["messages"][2], json!({"role": "assistant", "content": "Line "}));
        drop(got);
        assert!(a.undo().contains("as it was") && std::fs::read_to_string(a.root.join("calc.py")).unwrap().contains("a - b"));

        // Lines that don't parse are taken back, and the file is as it was.
        let mut script = fix("def add(a, b:\n    return a + b");
        script.extend([Says::Text("answer"), Says::Text("I could not fix it.")]);
        let (mut a, _) = agent("guided-broken", false, true, &files, script);
        a.allowed = vec!["write".into()];
        a.max_steps = 3;
        let seen = turn(&mut a, "Fix the bug in calc.py so that add adds.", true);
        assert_eq!(seen[..2], ["tool ok read calc.py", "tool failed change calc.py 1"]);
        assert_eq!(std::fs::read_to_string(a.root.join("calc.py")).unwrap(), "def add(a, b):\n    return a - b\n");
        assert!(a.history.is_empty());
    }

    #[test]
    fn guided_whereabouts_are_searched_and_a_listing_is_said_as_it_is() {
        let files = [("inventory.py", "def remove_item():\n    pass\n"), ("tests/test_inventory.py", "remove_item()\n")];
        let (mut a, _) = agent("search", false, true, &files, vec![Says::Text("answer"), Says::Text("tests/test_inventory.py tests it.")]);
        assert_eq!(turn(&mut a, "Which file tests remove_item?", true), ["tool ok search \"remove_item\" ", "text tests/test_inventory.py tests it."]);
        let found = a.messages[a.messages.len() - 2]["content"].as_str().unwrap().to_string();
        assert!(found.contains("./tests/test_inventory.py:1:remove_item()") && found.contains("./inventory.py:1:def remove_item():"), "{found}");
        // The files of a folder, asked for, are said from the listing, not by the model.
        let (mut a, got) = agent("files", false, true, &files, vec![Says::Text("list"), Says::Text("."), Says::Text("answer")]);
        assert_eq!(turn(&mut a, "What files are in this folder?", true), ["tool ok list .", "text This folder has 2 files: inventory.py, tests/test_inventory.py."]);
        assert_eq!(got.lock().unwrap().len(), 3);
        // What the session changed, against how each file was before it.
        let (mut a, _) = agent("diff", true, false, &[("a.txt", "one\ntwo\n")], vec![Says::Calls(vec![("edit", json!({"path": "a.txt", "old": "two", "new": "2"})), ("write", json!({"path": "b.txt", "content": "new\n"}))]), Says::Text("done")]);
        assert_eq!(a.diff(), "nothing has been changed in this session");
        turn(&mut a, "change them", true);
        assert_eq!(a.diff(), "a.txt\n  one\n- two\n+ 2\n\nb.txt (new)\n+ new");
    }

    #[test]
    fn the_users_own_run_is_shown_and_told_to_the_model() {
        let (mut a, _) = agent("user-run", false, true, &[("hello.sh", "echo hi; exit 3\n")], vec![]);
        assert_eq!(a.user_run("echo one"), Some(("echo one".into(), true, "one\n[exit code 0]".into())));
        // With no command, the folder's one file that can be run.
        assert_eq!(a.user_run(""), Some(("bash hello.sh".into(), false, "hi\n[exit code 3]".into())));
        assert!(a.messages.last().unwrap()["content"].as_str().unwrap().starts_with("(I ran `bash hello.sh` myself. It printed:\nhi"));
        let (mut a, _) = agent("user-run-none", false, true, &[("notes.md", "x\n")], vec![]);
        assert_eq!(a.user_run(""), None);
    }

    #[test]
    fn guided_run_the_program_runs_the_file_just_made() {
        let (mut a, _) = agent("run-it", false, true, &[("hello.js", "console.log('hi')\n"), ("notes.md", "x\n")], vec![]);
        assert_eq!(a.asked("can you run the program for me").as_deref(), Some("node hello.js"));
        assert_eq!(a.asked("run it"), Some("node hello.js".into()));
        assert_eq!(a.asked("run the tests"), None);
        assert_eq!(a.asked("what does running it do to the program?"), None);
        std::fs::write(a.root.join("other.py"), "print(1)\n").unwrap();
        assert_eq!(a.asked("run the program"), None);
        a.history.push(("other.py".into(), None));
        assert_eq!(a.asked("please run my script").as_deref(), Some("python3 other.py"));
    }

    #[test]
    fn guided_a_question_never_writes_and_small_talk_is_answered_as_talk() {
        let (mut a, got) = agent("talk", false, true, &[("a.py", "x = 1\n")], vec![Says::Text("Hello! How can I help?")]);
        assert_eq!(turn(&mut a, "hello", true), ["text Hello! How can I help?"]);
        assert_eq!(got.lock().unwrap().len(), 1);
        // "write" reached for on a question is an answer; the file named is read first.
        let (mut a, _) = agent("question", false, true, &[("a.py", "x = 1\n")], vec![Says::Text("write"), Says::Text("write"), Says::Text("It sets x to 1.")]);
        let seen = turn(&mut a, "What does a.py do?", true);
        assert_eq!(seen, ["tool ok read a.py", "text It sets x to 1."]);
        assert_eq!(std::fs::read_to_string(a.root.join("a.py")).unwrap(), "x = 1\n");
    }

    #[test]
    fn change_or_question() {
        for q in ["i need to creat a hello world program in js", "create the program for me", "I want a script that renames my photos", "Fix the bug in src/calc.py so that add adds.", "Create a file hello.txt containing the word hi.", "can you add a test?", "the title should be blue", "please tidy up inventory.py", "total_value gives wrong results. Fix it.", "Make the button say Click me instead of Add one."] {
            assert!(super::wants_change(q), "{q}");
        }
        for q in ["hello", "Which file defines the function add?", "python3 test.py fails. Why?", "can you explain how add_item works?", "is there a bug in app.js?", "thanks, that works", "What does the README say this project is for?", "why is the button not working?"] {
            assert!(!super::wants_change(q), "{q}");
        }
        let root = std::env::temp_dir();
        assert_eq!(super::asked_command("Run python3 test.py and tell me if it passes.", &root).as_deref(), Some("python3 test.py"));
        assert_eq!(super::asked_command("please run `ls -la`", &root).as_deref(), Some("ls -la"));
        assert_eq!(super::asked_command("Run the tests", &root), None);
        assert_eq!(super::asked_command("What does prune do?", &root), None);
        assert_eq!(super::sought("Which file tests remove_item?").as_deref(), Some("remove_item"));
        assert_eq!(super::sought("where is `parseArgs()` used?").as_deref(), Some("parseArgs"));
        assert_eq!(super::sought("Which file defines the function add?").as_deref(), Some("\\badd\\b"));
        assert_eq!(super::sought("Which file sets the background colour?"), None);
        assert_eq!(super::sought("What does remove_item do?"), None);
        assert_eq!(super::sought("where is src/calc.py used?"), None);
        assert!(super::files_question("What files are in this folder?") && !super::files_question("What does a.py do?"));
        assert!(super::page_request("Make a bouncing ball animation on a canvas") && super::page_request("build me a to-do list app"));
        assert!(!super::page_request("Fix the bug in src/calc.py") && !super::page_request("What does the page do?"));
    }
}
