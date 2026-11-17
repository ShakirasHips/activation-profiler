//! What was meant against what was made (the request check; `--world`, `/world`): each request for a page is held
//! as a list of expectations, one sentence for each thing asked, through the session; a follow-up has the model
//! write the list again from the one held, so a line the request changes is retired and the rest stay. A page that
//! runs is opened and used (`scripts/web_trace.mjs file`, beside the page check's script), what it did is restated
//! a claim a line, and the model says for each expectation whether it was seen. A page with one not seen is not
//! kept: it is written again with the list and what was seen. As the chat page's (front-end/code/world.js).

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use crate::llm::Client;

/// Whether the request check is on (`--world`; `/world` and the label on the screen's last line change it).
pub static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// On to off, off to on; what it is now.
pub fn toggle() -> bool {
    !ON.fetch_xor(true, Ordering::Relaxed)
}

#[derive(Default)]
pub struct World {
    /// Every expectation held, and the request that retired it if one did. Nothing is taken out.
    pub intents: Vec<(String, Option<String>)>,
    /// The request the list was last written for.
    pub asked: Option<String>,
    /// For the next writing of the page: the page that ran and what was and wasn't seen of it.
    pub feedback: Option<(String, String)>,
    /// How many expectations the last page judged for this request met: a rewrite that meets no more is kept as
    /// it is (what the browser's use of the page can't show would otherwise be written again and again).
    pub met: Option<usize>,
}

pub static WORLD: Mutex<World> = Mutex::new(World { intents: Vec::new(), asked: None, feedback: None, met: None });

const LIST_SYSTEM: &str = "You write acceptance checks for small web pages. Given what a person asked for, list what a tester who opens the page and uses it must see for the request to be met. One short plain sentence a line, 3 to 6 lines, no numbering, nothing else. Each sentence states one thing that can be seen or heard: what the page shows, what changes when it is left alone, or what changes when a button is pressed, a key is held, or the page is clicked. Say nothing about the code, the file or how it looks.\n\nExample request: Make a coin flip with a button.\nThe page shows a button for flipping the coin.\nThe page shows heads or tails.\nPressing the button changes the words shown.\n\nExample request: Make a ball bounce around a canvas.\nThe page has a canvas with something drawn on it.\nThe picture keeps changing when the page is left alone.\nThe drawing moves.";
const JUDGE_SYSTEM: &str = "You check a small web page against a list of things it must do. You are given what a tester saw when the page was opened and used; the tester can't see what a drawing is of, only that it changes or moves. For each numbered expectation answer on its own line with its number and one of:\nMET: a line of what was seen shows it happening.\nNOT MET: a line of what was seen is about the same thing and shows it failing (the expectation says pressing a button changes something, and what was seen says pressing that button changes nothing; it needs a button and the page has no buttons).\nCAN'T TELL: nothing seen is about it. Most expectations about what something looks like are CAN'T TELL.\nNothing else.\n\nExample.\nWhat the tester saw:\nThe page shows the words \"0 Add\".\nThe page has these buttons: Add.\nWhen the Add button is pressed, nothing changes.\n\nExpectations:\n1. The page shows a number.\n2. Pressing the button adds one to the number.\n3. The number turns red above ten.\n\n1. MET\n2. NOT MET\n3. CAN'T TELL";

impl World {
    pub fn live(&self) -> Vec<String> {
        self.intents.iter().filter(|(_, retired)| retired.is_none()).map(|(t, _)| t.clone()).collect()
    }

    /// The list as it stands after `request`: held lines `now` leaves out are retired, new ones added. An empty
    /// list changes nothing.
    pub fn hold(&mut self, now: &[String], request: &str) {
        self.asked = Some(request.to_string());
        if now.is_empty() {
            return;
        }
        for (text, retired) in self.intents.iter_mut() {
            if retired.is_none() && !now.contains(text) {
                *retired = Some(request.to_string());
            }
        }
        let held = self.live();
        for text in now {
            if !held.contains(text) {
                self.intents.push((text.clone(), None));
            }
        }
    }
}

/// The model's list as sentences: its lines without numbers or bullets, the short ones and repeats left out.
pub fn parse_list(text: &str, most: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = line.trim_start_matches(|c: char| c == '-' || c == '*' || c == '.' || c == ')' || c.is_ascii_digit() || c.is_whitespace()).trim();
        if line.split_whitespace().count() >= 3 && !line.to_lowercase().starts_with("request:") && !out.iter().any(|l| l == line) {
            out.push(line.to_string());
        }
    }
    out.truncate(most);
    out
}

/// The judge's answer as one verdict an expectation: Some(true) met, Some(false) not met, None can't tell.
pub fn parse_verdicts(text: &str, n: usize) -> Vec<Option<bool>> {
    let mut out = vec![None; n];
    for line in text.lines() {
        let line = line.trim();
        let digits: String = line.chars().take_while(|c| c.is_ascii_digit()).collect();
        let Ok(i) = digits.parse::<usize>() else { continue };
        if i < 1 || i > n {
            continue;
        }
        let rest = line[digits.len()..].to_uppercase();
        out[i - 1] = if rest.contains("NOT MET") { Some(false) } else if rest.contains("MET") { Some(true) } else { None };
    }
    out
}

/// What the page did when opened and used, a claim a line (`web_trace.mjs file`, beside the page check's script).
fn claims(root: &Path, path: &str) -> Option<Vec<String>> {
    let script = crate::tools::PAGE_CHECK.get()?.with_file_name("web_trace.mjs");
    let out = Command::new("timeout").arg("90").arg("node").arg(script).arg("file").arg(root.join(path)).stdin(Stdio::null()).output().ok()?;
    let v: Value = serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().last()?).ok()?;
    Some(v["claims"].as_array()?.iter().filter_map(|c| c.as_str().map(String::from)).collect())
}

/// The page `path`, which runs, against what `request` and the requests before it asked for. None: every
/// expectation was seen or couldn't be told (or the check can't be made). Some: what to say of it, the page being
/// one that isn't yet what was meant; the next writing is given the page and the list (`WORLD.feedback`).
pub fn check(client: &Client, root: &Path, path: &str, request: &str, note: &mut dyn FnMut(String)) -> Option<String> {
    let mut world = WORLD.lock().ok()?;
    world.feedback = None;
    if world.asked.as_deref() != Some(request) {
        let held = world.live();
        let ask = if held.is_empty() {
            format!("Request: {request}")
        } else {
            format!("The page already has to do this:\n{}\n\nNow the person asks: {request}\n\nWrite the whole list again as it stands after this request, up to 8 lines: copy word for word each line that still holds, rewrite a line the request changes, add a line for each new thing asked.", held.join("\n"))
        };
        let text = client.side(&[json!({"role": "system", "content": LIST_SYSTEM}), json!({"role": "user", "content": ask})], 300).ok()?;
        world.hold(&parse_list(&text, if held.is_empty() { 6 } else { 8 }), request);
        world.met = None;
        note(format!("what was asked for, held as:\n{}", world.live().iter().map(|e| format!("  - {e}")).collect::<Vec<_>>().join("\n")));
    }
    let expectations = world.live();
    if expectations.is_empty() {
        return None;
    }
    let claims = claims(root, path)?;
    let numbered: Vec<String> = expectations.iter().enumerate().map(|(i, e)| format!("{}. {e}", i + 1)).collect();
    let ask = format!("What the tester saw:\n{}\n\nExpectations:\n{}", claims.join("\n"), numbered.join("\n"));
    let text = client.side(&[json!({"role": "system", "content": JUDGE_SYSTEM}), json!({"role": "user", "content": ask})], 20 * expectations.len() as u64).ok()?;
    let verdicts = parse_verdicts(&text, expectations.len());
    let marked: Vec<String> = expectations.iter().zip(&verdicts).map(|(e, v)| format!("- {e} [{}]", match v { Some(true) => "SEEN", Some(false) => "NOT SEEN", None => "COULDN'T TELL" })).collect();
    let (met, missed) = (verdicts.iter().filter(|v| **v == Some(true)).count(), verdicts.iter().filter(|v| **v == Some(false)).count());
    note(format!("{path} against what was asked for: {met} of {} seen\n{}", expectations.len(), marked.iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n")));
    if missed == 0 {
        return None;
    }
    if world.met.is_some_and(|before| met <= before) {
        note(format!("no closer than the try before it: {path} is kept as it is"));
        return None;
    }
    world.met = Some(met);
    let page = std::fs::read_to_string(root.join(path)).unwrap_or_default();
    let told = format!("I opened your page and used it. This is what happened:\n{}\n\nWhat the page must do, and whether I saw it:\n{}\n\nWrite the whole page again so that every one of these can be seen when the page is opened and used.", claims.join("\n"), marked.join("\n"));
    world.feedback = Some((page, told));
    Some(format!("the page {path} runs, but {missed} of the {} things asked for were not seen when it was used:\n{}", expectations.len(), marked.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_held_and_a_line_left_out_is_retired() {
        let mut w = World::default();
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        w.hold(&s(&["The page shows a number.", "The number stops at 100."]), "a counter to 100");
        w.hold(&s(&["The page shows a number.", "The number stops at 10.", "Reset sets it to zero."]), "stop at 10");
        assert_eq!(w.live(), s(&["The page shows a number.", "The number stops at 10.", "Reset sets it to zero."]));
        assert_eq!(w.intents.len(), 4);
        assert_eq!(w.intents[1].1.as_deref(), Some("stop at 10"));
        w.hold(&[], "make it blue");
        assert_eq!(w.live().len(), 3);
    }

    #[test]
    fn lists_and_verdicts_are_read() {
        assert_eq!(parse_list("1. The page shows a number.\n- Pressing the button adds one.\nOK\nThe page shows a number.", 6), vec!["The page shows a number.", "Pressing the button adds one."]);
        assert_eq!(parse_verdicts("1. MET\n2: NOT MET\n3 - CAN'T TELL\n9. MET", 4), vec![Some(true), Some(false), None, None]);
    }
}
