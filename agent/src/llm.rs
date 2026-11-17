//! The model: any OpenAI-style chat endpoint, streamed. Tools reach it in one of two ways. `native`: the request
//! lists them and the reply carries `tool_calls`, as hosted models do. Text: the system prompt describes a block
//! the model writes (```tool), which is read out of the reply's text; for small models and endpoints without tool
//! calling, such as `activation-profiler chat-serve`.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

pub struct Client {
    pub endpoint: String,
    pub model: String,
    pub key: Option<String>,
    pub native: bool,
    /// Text tools only: every reply is started for the model as a tool block (the endpoint must go on from a last
    /// assistant message, as chat-serve does), so it can only choose a tool or `answer`.
    pub guided: bool,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    /// The text the endpoint routes to packages (chat-serve --route): the user's message of this turn.
    pub route: Option<String>,
    /// Domains whose packages answer the next requests whatever the router would pick (the agent sets it while a
    /// file of a kind the site has a package for is written: .js, .html, .css).
    pub force: std::cell::RefCell<Vec<String>>,
    /// The packages that answered the last request, as the endpoint named them.
    pub packages: std::cell::RefCell<Vec<String>>,
    /// Which try this is at something that failed before: it varies what a hot `fill_at` writes.
    pub attempt: std::cell::Cell<u64>,
    /// A file every request's messages and every raw reply are added to (--debug).
    pub debug: Option<std::path::PathBuf>,
}

pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Value,
}

pub struct Reply {
    pub text: String,
    pub calls: Vec<Call>,
    /// The prompt's and the reply's tokens, where the endpoint says.
    pub tokens: Option<(u64, u64)>,
    /// The reply stopped at its token limit.
    pub cut: bool,
}

/// What a failed request said, as short as it can be told.
fn failure(e: ureq::Error) -> anyhow::Error {
    match e {
        ureq::Error::Status(code, resp) => {
            let body = resp.into_string().unwrap_or_default();
            let said = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(String::from)).unwrap_or(body);
            anyhow::anyhow!("the endpoint answered {code}: {}", said.chars().take(400).collect::<String>())
        }
        other => anyhow::anyhow!("{other}"),
    }
}

impl Client {
    fn request(&self, path: &str) -> ureq::Request {
        let url = format!("{}/{path}", self.endpoint.trim_end_matches('/'));
        let req = if path == "models" { ureq::get(&url) } else { ureq::post(&url) };
        match &self.key {
            Some(k) => req.set("Authorization", &format!("Bearer {k}")).set("X-Title", "agent"),
            None => req,
        }
    }

    /// The endpoint's first model, for when none is named.
    pub fn first_model(&self) -> Result<String> {
        let v: Value = self.request("models").timeout(std::time::Duration::from_secs(20)).call().map_err(failure)?.into_json()?;
        v["data"][0]["id"].as_str().map(String::from).context("the endpoint lists no models; name one with --model")
    }

    /// The reply to `messages`, its text given to `on` as it comes. Stops early when `cancel` is set.
    /// The reply to `messages`, its text given to `on` as it comes. Stops early when `cancel` is set. (Guided, the
    /// agent asks for a reply's parts one at a time with `fill`, not this.)
    pub fn chat(&self, messages: &[Value], cancel: &AtomicBool, on: &mut dyn FnMut(&str)) -> Result<Reply> {
        self.once(messages, cancel, on)
    }

    /// What the model writes after `begun`, the start of its reply, up to one of `stops` or `max_tokens`. The
    /// endpoint must go on from a last assistant message, as chat-serve does.
    pub fn fill(&self, messages: &[Value], begun: &str, stops: &[&str], max_tokens: u64) -> Result<String> {
        self.fill_at(messages, begun, stops, max_tokens, self.temperature)
    }

    /// `fill` at a temperature of its own (a second try, after a first that changed nothing).
    pub fn fill_at(&self, messages: &[Value], begun: &str, stops: &[&str], max_tokens: u64, temperature: Option<f64>) -> Result<String> {
        let mut messages = messages.to_vec();
        messages.push(json!({"role": "assistant", "content": begun}));
        let mut body = json!({"model": self.model, "messages": messages, "max_tokens": max_tokens, "stop": stops});
        if let Some(text) = &self.route {
            body["route"] = json!(text);
            // The site has packages for law and travel too; a coding agent wants the ones for code and for talk.
            body["route_only"] = json!(["html", "css", "js", "smalltalk"]);
            if !self.force.borrow().is_empty() {
                body["route_domains"] = json!(*self.force.borrow());
            }
        }
        if let Some(t) = temperature {
            body["temperature"] = json!(t);
            body["seed"] = json!(7 + self.attempt.get());
        }
        let v: Value = self.request("chat/completions").send_json(body).map_err(failure)?.into_json()?;
        let text = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
        if let Some(names) = v["packages"].as_array() {
            *self.packages.borrow_mut() = names.iter().filter_map(|n| n.as_str().map(String::from)).collect();
        }
        if let Some(path) = &self.debug {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let last = messages[..messages.len() - 1].last().and_then(|m| m["content"].as_str()).unwrap_or("");
                let _ = writeln!(f, "=== fill; the last given:\n{last}\n--- begun: {begun:?}\n--- filled: {text:?}\n");
            }
        }
        Ok(text)
    }

    /// A question beside the work (the request check's list and its verdicts, world.rs): the model alone, with no
    /// package picked for it, written steadily.
    pub fn side(&self, messages: &[Value], max_tokens: u64) -> Result<String> {
        let body = json!({"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0});
        let v: Value = self.request("chat/completions").send_json(body).map_err(failure)?.into_json()?;
        Ok(v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string())
    }

    /// Guided: the answer by itself, written freely (a small model's best writing), with the actions' instructions
    /// out of the way.
    pub fn plain(&self, messages: &[Value], cancel: &AtomicBool, on: &mut dyn FnMut(&str)) -> Result<Reply> {
        // The turn so far as one message: what the user asked, then what each action gave.
        let from = messages.iter().rposition(|m| m["role"] == "user" && !m["content"].as_str().unwrap_or("").starts_with("Result of `")).unwrap_or(0);
        let asked = messages[from]["content"].as_str().unwrap_or("");
        let found: Vec<&str> = messages[from + 1..]
            .iter()
            .filter(|m| m["role"] == "user")
            .filter_map(|m| m["content"].as_str())
            .filter(|t| !t.starts_with("Result of `the same action again`"))
            .map(|t| if t.contains("(Next: The command ") { t } else { t.split("\n\n(Next: ").next().unwrap_or(t) })
            .collect();
        let told = if found.is_empty() {
            asked.to_string()
        } else {
            format!("{asked}\n\nHere is what you looked up or did for that:\n\n{}\n\nNow reply to the user in a sentence or two of plain words: the answer to their question from the results above, or, if a file was written, what you changed.", found.join("\n\n"))
        };
        let messages = [json!({"role": "system", "content": "You are a coding assistant working in a folder of files. You answer briefly, in plain words."}), json!({"role": "user", "content": told})];
        let mut reply = self.once(&messages, cancel, on)?;
        reply.calls.clear();
        Ok(reply)
    }

    /// One request, streamed.
    fn once(&self, messages: &[Value], cancel: &AtomicBool, on: &mut dyn FnMut(&str)) -> Result<Reply> {
        let mut body = json!({"model": self.model, "messages": messages, "stream": true, "stream_options": {"include_usage": true}});

        if self.native {
            body["tools"] = crate::tools::specs();
        }
        if let Some(text) = &self.route {
            body["route"] = json!(text);
            // The site has packages for law and travel too; a coding agent wants the ones for code and for talk.
            body["route_only"] = json!(["html", "css", "js", "smalltalk"]);
            if !self.force.borrow().is_empty() {
                body["route_domains"] = json!(*self.force.borrow());
            }
        }
        if let Some(t) = self.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(n) = self.max_tokens {
            body["max_tokens"] = json!(n);
        }
        // A busy endpoint (429, or a 5xx) is asked again, a little later each time.
        let mut waits = [3u64, 10, 30].into_iter();
        let resp = loop {
            match self.request("chat/completions").send_json(body.clone()) {
                Ok(r) => break r,
                Err(ureq::Error::Status(code, _)) if (code == 429 || code >= 500) && !cancel.load(Ordering::Relaxed) => match waits.next() {
                    Some(secs) => std::thread::sleep(std::time::Duration::from_secs(secs)),
                    None => bail!("the endpoint answered {code} four times running; it is busy or rate-limited"),
                },
                Err(e) => return Err(failure(e)),
            }
        };
        let mut reply = Reply { text: String::new(), calls: Vec::new(), tokens: None, cut: false };
        // Tool calls arrive in pieces: (id, name, the arguments' JSON so far) by index.
        let mut parts: Vec<(String, String, String)> = Vec::new();
        for line in BufReader::new(resp.into_reader()).lines() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let line = line.context("reading the reply")?;
            let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(e) = v["error"]["message"].as_str() {
                bail!("the endpoint said: {e}");
            }
            if let Some(names) = v["packages"].as_array() {
                *self.packages.borrow_mut() = names.iter().filter_map(|n| n.as_str().map(String::from)).collect();
            }
            if let (Some(p), Some(c)) = (v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()) {
                reply.tokens = Some((p, c));
            }
            let choice = &v["choices"][0];
            if choice["finish_reason"] == "length" {
                reply.cut = true;
            }
            if let Some(t) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                reply.text += t;
                on(t);
            }
            for c in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
                let i = c["index"].as_u64().unwrap_or(0) as usize;
                if parts.len() <= i {
                    parts.resize(i + 1, Default::default());
                }
                if let Some(id) = c["id"].as_str() {
                    parts[i].0 = id.to_string();
                }
                if let Some(name) = c["function"]["name"].as_str() {
                    parts[i].1 += name;
                }
                if let Some(a) = c["function"]["arguments"].as_str() {
                    parts[i].2 += a;
                }
            }
        }
        if let Some(path) = &self.debug {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let last = messages.iter().rev().find(|m| m["role"] != "assistant").map_or(String::new(), |m| m["content"].as_str().unwrap_or("").to_string());
                let _ = writeln!(f, "=== {} messages; the last given:\n{last}\n--- reply:\n{}\n--- tool calls: {:?}\n", messages.len(), reply.text, parts);
            }
        }
        for (i, (id, name, args)) in parts.into_iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            // Arguments that aren't JSON go to the tool as they are, and its complaint goes back to the model.
            let args = serde_json::from_str(if args.trim().is_empty() { "{}" } else { &args }).unwrap_or(json!({"_unreadable": args}));
            reply.calls.push(Call { id: if id.is_empty() { format!("call_{i}") } else { id }, name, args });
        }
        if !self.native && !self.guided {
            reply.calls.extend(block(&reply.text));
        }
        Ok(reply)
    }
}

/// How a model without tool calling asks for a tool: the text protocol, as the system prompt teaches it.
pub const BLOCKS: &str = "To do something, write ONE tool block and then stop. Its result comes back in the next message. \
The six tools, each with an example (use the real file names and commands of this folder, not these):

```tool
list .
```
```tool
read src/main.py
```
```tool
search def parse
```
```tool
run python3 test.py
```
```tool
write notes/todo.txt
the whole content of the file,
every line of it
```
```tool
edit src/main.py
<<<<<<<
    return a - b
=======
    return a + b
>>>>>>>
```

In edit, the text above ======= must be in the file now, copied exactly; the text below takes its place.

Look at files before you change them. When the task is done, answer in a sentence or two with no tool block.";

/// The guided protocol, for very small models. The agent asks for each part of a reply by itself (the action's
/// name, then its file, then a line's number, then the new text), so the instructions only say what the actions
/// are for, with the folder's own files (`{files}`, `{file}`).
pub const GUIDED: &str = "Each of your replies is ONE action. It starts with one of these words:

answer: say something to the user. This ends your turn.
list: see the files of a folder.
read: see the lines of a file, numbered.
search: find which files have some text.
run: run a shell command and see what it prints.
change: replace one line of a file with new text.
append: add new lines at the end of a file.
write: make a new file.

The files in this folder: {files}

Rules:
- If the user greets you or chats, answer straight away.
- To learn what a file holds, read it; for example: read {file}
- To fix or change something in a file: read it, then change the line that is wrong.
- To add something new to a file (a function, a line), append it.
- After a result that tells you what you need, answer in your own words.
- Never do the same action twice.";

/// The first tool block in a reply written in the text protocol, if it has one.
pub fn block(text: &str) -> Option<Call> {
    let at = text.find("```tool")?;
    let rest = text[at + 7..].trim_start_matches([' ', '\r']).strip_prefix('\n')?;
    // The block ends at its last closing fence (a file's content may have fences of its own), or before a second
    // block, or where the reply was cut off.
    let rest = rest.find("\n```tool").map_or(rest, |i| &rest[..i]);
    let inner = match rest.rfind("\n```") {
        Some(i) => &rest[..i],
        None => rest.strip_suffix("```").unwrap_or(rest),
    };
    let (first, body) = inner.split_once('\n').unwrap_or((inner, ""));
    let (verb, arg) = first.trim().split_once(char::is_whitespace).unwrap_or((first.trim(), ""));
    // The action's name on a line of its own: what it needs is the line after.
    let (arg, body) = match body.split_once('\n').unwrap_or((body, "")) {
        (next, rest) if arg.trim().is_empty() && !next.trim().is_empty() && !next.trim_start().starts_with("```") => (next, rest),
        _ => (arg, body),
    };
    // A small model copies the instructions' punctuation ("write - index.html") or says the action twice.
    let arg = arg.trim().trim_start_matches(['-', '–', ':', '>']).trim();
    let arg = arg.strip_prefix(verb).filter(|r| r.starts_with(' ')).unwrap_or(arg).trim();
    let args = match verb {
        "read" => json!({"path": arg, "plain": true}),
        "list" => json!({"path": if arg.is_empty() { "." } else { arg }}),
        "search" => json!({"pattern": arg}),
        "run" => json!({"command": if body.is_empty() { arg.to_string() } else { format!("{arg}\n{body}") }}),
        "write" => json!({"path": arg, "content": if body.is_empty() || body.ends_with('\n') { body.to_string() } else { format!("{body}\n") }}),
        "answer" => json!({"text": if body.is_empty() { arg.to_string() } else { format!("{arg}\n{body}") }}),
        "append" => json!({"path": arg.split_whitespace().next().unwrap_or(""), "content": body}),
        "change" => {
            // "change app.js 4", "change app.js line 4", and the new text after the number or on the next lines.
            let mut words = arg.split_whitespace();
            let path = words.next().unwrap_or("");
            let rest: Vec<&str> = words.collect();
            let at = rest.iter().position(|w| w.trim_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().is_ok() && w.chars().next().is_some_and(|c| c.is_ascii_digit()));
            let line = at.and_then(|i| rest[i].trim_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().ok());
            let inline = at.map_or(String::new(), |i| rest[i + 1..].join(" "));
            json!({"path": path, "line": line, "content": if inline.is_empty() { body.to_string() } else if body.is_empty() { inline } else { format!("{inline}\n{body}") }})
        }
        "edit" => {
            let (mut old, mut new, mut side) = (Vec::new(), Vec::new(), 0);
            for l in body.lines() {
                match l.trim_end() {
                    m if m.starts_with("<<<<<<<") => side = 1,
                    m if m.starts_with("=======") && side == 1 => side = 2,
                    m if m.starts_with(">>>>>>>") => side = 3,
                    _ if side == 1 => old.push(l),
                    _ if side == 2 => new.push(l),
                    _ => {}
                }
            }
            json!({"path": arg, "old": old.join("\n"), "new": new.join("\n")})
        }
        _ => json!({"_unreadable": first}),
    };
    Some(Call { id: "block".into(), name: verb.to_string(), args })
}

/// A line without the number a guided read put before it ("   4| text").
pub fn unnumbered(line: &str) -> &str {
    match line.split_once("| ") {
        Some((n, rest)) if !n.trim().is_empty() && n.trim().chars().all(|c| c.is_ascii_digit()) => rest,
        _ => line.strip_suffix('|').filter(|n| !n.trim().is_empty() && n.trim().chars().all(|c| c.is_ascii_digit())).map_or(line, |_| ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_read() {
        let c = block("I'll look.\n```tool\nread src/main.rs\n```\n").unwrap();
        assert_eq!((c.name.as_str(), c.args["path"].as_str()), ("read", Some("src/main.rs")));
        let c = block("```tool\nanswer It adds two numbers.\nThat is all.\n```").unwrap();
        assert_eq!((c.name.as_str(), c.args["text"].as_str()), ("answer", Some("It adds two numbers.\nThat is all.")));
        let c = block("```tool\nwrite a.md\n# Title\n```js\nlet x = 1;\n```\ndone\n```").unwrap();
        assert_eq!(c.args["content"], "# Title\n```js\nlet x = 1;\n```\ndone\n");
        let c = block("```tool\nedit a.rs\n<<<<<<<\nlet a = 1;\n=======\nlet a = 2;\nlet b = 3;\n>>>>>>>\n```").unwrap();
        assert_eq!((c.args["old"].as_str(), c.args["new"].as_str()), (Some("let a = 1;"), Some("let a = 2;\nlet b = 3;")));
        let c = block("```tool\nrun cargo test\n```\nand then\n```tool\nrun ls\n```").unwrap();
        assert_eq!(c.args["command"], "cargo test");
        let c = block("```tool\nrun for f in *; do\n  echo $f\ndone").unwrap();
        assert_eq!(c.args["command"], "for f in *; do\n  echo $f\ndone");
        let c = block("```tool\nwrite\nhello.txt\nhi\n```").unwrap();
        assert_eq!((c.args["path"].as_str(), c.args["content"].as_str()), (Some("hello.txt"), Some("hi\n")));
        let c = block("```tool\nwrite - write a.txt\nx\n```").unwrap();
        assert_eq!(c.args["path"], "a.txt");
        let c = block("```tool\nchange app.js 4\n  count += 1;\n```").unwrap();
        assert_eq!((c.args["path"].as_str(), c.args["line"].as_u64(), c.args["content"].as_str()), (Some("app.js"), Some(4), Some("  count += 1;")));
        let c = block("```tool\nchange app.js line 4: count += 1;\n```").unwrap();
        assert_eq!((c.args["line"].as_u64(), c.args["content"].as_str()), (Some(4), Some("count += 1;")));
        assert_eq!(unnumbered("   4|   count += 1;"), "  count += 1;");
        assert_eq!(unnumbered("a | b"), "a | b");
        assert!(block("Here is the code:\n```js\nlet x;\n```").is_none());
    }
}
