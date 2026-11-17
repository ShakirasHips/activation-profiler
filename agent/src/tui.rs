//! The screen: the conversation above, a box to type in below, a line of state at the bottom. The agent's loop runs
//! in its own thread; this one draws, reads keys and answers its questions.
//!
//! Enter sends, Alt+Enter (or Ctrl+J) starts a new line, Esc stops the model, PageUp and PageDown scroll, Up and
//! Down bring back earlier messages, Ctrl+C leaves. /clear starts the conversation over, /help lists these.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event as Key, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};

use crate::agent::{Agent, Answer, Event};
use crate::duck;

/// The site's colours (`front-end/site.css`): its dark ones, or its light ones on a light terminal (COLORFGBG says,
/// or AGENT_THEME=light|dark).
#[derive(Clone, Copy)]
struct Look {
    text: Color,
    strong: Color,
    muted: Color,
    faint: Color,
    line: Color,
    accent: Color,
    accent_line: Color,
    error: Color,
}

fn look() -> Look {
    let light = match std::env::var("AGENT_THEME").as_deref() {
        Ok("light") => true,
        Ok("dark") => false,
        _ => std::env::var("COLORFGBG").ok().and_then(|v| v.rsplit(';').next().and_then(|b| b.parse::<u8>().ok())).is_some_and(|bg| bg == 7 || bg >= 9),
    };
    let rgb = |hex: u32| Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8);
    if light {
        Look { text: rgb(0x1b1c1e), strong: rgb(0x000000), muted: rgb(0x6b675e), faint: rgb(0x9b968a), line: rgb(0xcdc7b8), accent: rgb(0x007455), accent_line: rgb(0x8fc4aa), error: rgb(0xb3261e) }
    } else {
        Look { text: rgb(0xe6e6e6), strong: rgb(0xffffff), muted: rgb(0x818284), faint: rgb(0x5d5e61), line: rgb(0x303235), accent: rgb(0x00d892), accent_line: rgb(0x005441), error: rgb(0xff6785) }
    }
}

/// The hour here, for the duck's night (it has a moon and dozes sooner from 9 pm to 6 am).
fn hour() -> u32 {
    std::process::Command::new("date").arg("+%H").output().ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(12)
}

enum Item {
    /// Shown whole, its + and - lines coloured.
    Diff(String),
    User(String),
    Model(String),
    /// What a tool did, whether it worked, what it gave.
    Tool(String, bool, String),
    Note(String),
    Error(String),
}

enum Cmd {
    Say(String),
    Clear,
    Undo,
    Diff,
    /// A command the user runs themselves (/run, !).
    Run(String),
}

/// The commands, with what each does: what typing "/" offers.
const COMMANDS: [(&str, &str); 17] = [
    ("/run", "run a command here yourself (or ! and the command); alone: the file just made"),
    ("/check", "run your check (--check) now"),
    ("/help", "the keys and the commands"),
    ("/clear", "start the conversation over"),
    ("/undo", "take back the last change to a file"),
    ("/diff", "what this session has changed"),
    ("/copy", "copy the last reply"),
    ("/copy code", "copy the last reply's last code block"),
    ("/copy result", "copy the last tool's output"),
    ("/copy all", "copy the whole conversation"),
    ("/status", "the model, the folder and the settings in use"),
    ("/yes", "stop asking before changes"),
    ("/world", "the request check on or off: a page is checked against a list of what was asked for"),
    ("/mouse", "give the mouse to the agent (click the duck, wheel scrolls), or back"),
    ("/quack", "quack"),
    ("/quit", "leave"),
    ("/exit", "leave"),
];


const HELP: &str = "Type / for the commands (Tab fills one in) · Enter sends · Alt+Enter new line · Esc stops the model · PageUp/PageDown or the wheel scroll · Up/Down earlier messages · \
                    Ctrl+C leaves · /clear starts over · /undo takes back the last change · /yes stops asking before changes · /copy (the last reply; code, result, all) · select text with the mouse as usual · /mouse lets you click the duck and scroll with the wheel";

/// Puts `text` on the clipboard: with the desktop's own tool where there is one (wl-copy, xclip, xsel, pbcopy), and
/// always by the terminal's escape for it as well (OSC 52), which also works over ssh. Says how.
fn copy(text: &str) -> &'static str {
    use std::io::Write;
    let mut how = "sent to the terminal's clipboard";
    for (tool, args) in [("wl-copy", vec![]), ("xclip", vec!["-selection", "clipboard"]), ("xsel", vec!["--clipboard", "--input"]), ("pbcopy", vec![])] {
        let child = std::process::Command::new(tool).args(&args).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
        if let Ok(mut child) = child {
            if child.stdin.take().is_some_and(|mut i| i.write_all(text.as_bytes()).is_ok()) && child.wait().is_ok_and(|s| s.success()) {
                how = "copied";
                break;
            }
        }
    }
    // Base64, by hand: the escape wants it, and it is twenty lines less than a crate.
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut coded = String::new();
    for chunk in text.as_bytes().chunks(3) {
        let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            coded.push(if k <= chunk.len() { B64[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
        }
    }
    if coded.len() < 100_000 {
        let _ = write!(std::io::stdout(), "\x1b]52;c;{coded}\x07");
        let _ = std::io::stdout().flush();
    }
    how
}

/// `text` as lines of at most `width` characters, broken at spaces where there are any.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut out = Vec::new();
    for line in text.split('\n') {
        let chars: Vec<char> = line.replace('\t', "    ").chars().collect();
        let mut at = 0;
        if chars.is_empty() {
            out.push(String::new());
        }
        while at < chars.len() {
            let mut end = (at + width).min(chars.len());
            if end < chars.len() {
                if let Some(space) = chars[at..end].iter().rposition(|c| *c == ' ').filter(|s| *s > width / 2) {
                    end = at + space + 1;
                }
            }
            out.push(chars[at..end].iter().collect());
            at = end;
        }
    }
    out
}

fn lines_of(items: &[Item], width: usize, look: Look) -> Vec<Line<'static>> {
    let mut out: Vec<Line> = Vec::new();
    let dim = Style::default().fg(look.muted);
    for item in items {
        match item {
            Item::User(t) => {
                for (i, l) in wrap(t, width - 2).into_iter().enumerate() {
                    out.push(Line::from(vec![
                        Span::styled(if i == 0 { "> " } else { "  " }, Style::default().fg(look.accent).add_modifier(Modifier::BOLD)),
                        Span::styled(l, Style::default().fg(look.strong).add_modifier(Modifier::BOLD)),
                    ]));
                }
            }
            Item::Model(t) => {
                let mut code = false;
                for l in wrap(t.trim_end(), width) {
                    let fence = l.trim_start().starts_with("```");
                    let style = if code || fence { Style::default().fg(look.accent) } else { Style::default().fg(look.text) };
                    code ^= fence;
                    out.push(Line::styled(l, style));
                }
            }
            Item::Tool(title, ok, output) => {
                let mark = if *ok { Span::styled("// ", Style::default().fg(look.faint)) } else { Span::styled("x  ", Style::default().fg(look.error)) };
                let head = wrap(title, width - 3);
                out.push(Line::from(vec![mark, Span::styled(head[0].clone(), Style::default().fg(if *ok { look.accent } else { look.error }))]));
                let body = wrap(output.trim_end(), width - 4);
                for l in body.iter().take(8) {
                    out.push(Line::styled(format!("    {l}"), dim));
                }
                if body.len() > 8 {
                    out.push(Line::styled(format!("    … {} more lines", body.len() - 8), dim));
                }
            }
            Item::Diff(t) => {
                for l in t.lines() {
                    let color = if l.starts_with("+ ") { look.accent } else if l.starts_with("- ") { look.error } else if l.starts_with("  ") || l == "..." { look.muted } else { look.strong };
                    out.extend(wrap(l, width).into_iter().map(|w| Line::styled(w, Style::default().fg(color))));
                }
            }
            Item::Note(t) => out.extend(wrap(t, width).into_iter().map(|l| Line::styled(l, dim))),
            Item::Error(t) => out.extend(wrap(t, width).into_iter().map(|l| Line::styled(l, Style::default().fg(look.error)))),
        }
        out.push(Line::raw(""));
    }
    out
}

struct App {
    items: Vec<Item>,
    input: String,
    /// Messages sent, for Up and Down, and which of them is shown.
    sent: Vec<String>,
    recall: usize,
    /// Lines scrolled up from the end.
    up: usize,
    busy: bool,
    /// The model is writing the last item.
    writing: bool,
    ask: Option<(String, Vec<String>, Sender<Answer>)>,
    tokens: (u64, u64),
    title: String,
    /// The folder and the user's check, for what /run offers.
    root: std::path::PathBuf,
    check: Option<String>,
    /// Which of the commands offered for what is typed is picked.
    pick: usize,
    /// The model, the folder and the settings, for /status.
    settings: String,
    /// When this turn started, and how long the last one took.
    started: Option<Instant>,
    took: Option<Duration>,
    /// The mouse is the agent's (the duck, the wheel) and not the terminal's (selecting text): /mouse changes it.
    mouse: bool,
    /// What the agent says it is doing just now.
    status: String,
    /// Where in the input the next character goes, in characters.
    cursor: usize,
    /// The heading's kicker (the model and how tools reach it) and the folder worked in.
    kicker: String,
    folder: String,
    look: Look,
    /// Frames drawn (one every 50 ms): the duck's clock.
    tick: usize,
    /// The duck's eye for a moment (wide when a message is sent, happy when the reply is done, x on an error).
    flash: Option<(char, Instant)>,
    /// When anything last happened: after a minute of nothing the duck dozes off (20 seconds, at night).
    active: Instant,
    quack: Option<Instant>,
    /// Which pond scene plays under the reply being written, and the frame it started on.
    scene: (usize, usize),
    hour: u32,
}

impl App {
    fn on(&mut self, e: Event) {
        match e {
            Event::Text(t) => {
                if !self.writing {
                    self.items.push(Item::Model(String::new()));
                    self.writing = true;
                }
                if let Some(Item::Model(m)) = self.items.last_mut() {
                    m.push_str(&t);
                }
            }
            Event::Ask(title, lines, answer) => self.ask = Some((title, lines, answer)),
            Event::Tool(title, ok, out) => {
                self.writing = false;
                self.items.push(Item::Tool(title, ok, out));
            }
            Event::Tokens(p, c) => self.tokens = (p, c),
            Event::Status(t) => self.status = t,
            Event::Show(t) => {
                self.writing = false;
                self.items.push(Item::Diff(t));
            }
            Event::Note(n) => {
                self.writing = false;
                self.items.push(Item::Note(n));
            }
            Event::Error(e) => {
                self.writing = false;
                self.items.push(Item::Error(e));
                self.flash = Some(('x', Instant::now() + Duration::from_millis(1500)));
            }
            Event::Done => {
                self.writing = false;
                self.busy = false;
                self.status.clear();
                self.took = self.started.take().map(|t| t.elapsed());
                self.active = Instant::now();
                if !self.flash.is_some_and(|(eye, until)| eye == 'x' && until > Instant::now()) {
                    self.flash = Some(('^', Instant::now() + Duration::from_millis(1200)));
                }
            }
        }
    }

    /// A character typed, where the cursor is.
    fn put(&mut self, c: char) {
        let at = self.input.char_indices().nth(self.cursor).map_or(self.input.len(), |(i, _)| i);
        self.input.insert(at, c);
        self.cursor += 1;
    }

    /// The input without its characters `from..to`.
    fn cut(&mut self, from: usize, to: usize) {
        self.input = self.input.chars().enumerate().filter(|(i, _)| *i < from || *i >= to).map(|(_, c)| c).collect();
    }

    /// Where the word before the cursor starts.
    fn word_start(&self) -> usize {
        let chars: Vec<char> = self.input.chars().collect();
        let mut at = self.cursor.min(chars.len());
        while at > 0 && chars[at - 1].is_whitespace() {
            at -= 1;
        }
        while at > 0 && !chars[at - 1].is_whitespace() {
            at -= 1;
        }
        at
    }

    /// What the input could become: the commands that start as it does, and after "/run " or "!" the things here
    /// that can be run (the folder's programs, each by its kind, and the check).
    fn offered(&self) -> Vec<(String, String)> {
        let input = &self.input;
        if !(input.starts_with('/') || input.starts_with('!')) || input.contains('\n') {
            return Vec::new();
        }
        let typed = input.to_lowercase();
        let typed = typed.trim_end();
        let running = input.strip_prefix("/run ").or(input.strip_prefix('!'));
        if let Some(begun) = running {
            let lead = if input.starts_with('!') { "!" } else { "/run " };
            let mut runs: Vec<(String, String)> = self.check.iter().map(|c| (c.clone(), "your check".to_string())).collect();
            for f in crate::tools::tree(&self.root, 200) {
                let how = match f.rsplit('.').next() {
                    Some("py") => "python3",
                    Some("js") | Some("mjs") => "node",
                    Some("sh") => "bash",
                    _ => continue,
                };
                if !runs.iter().any(|(c, _)| *c == format!("{how} {f}")) {
                    runs.push((format!("{how} {f}"), String::new()));
                }
            }
            let begun = begun.trim_start().to_lowercase();
            return runs.into_iter().filter(|(c, _)| (c.to_lowercase().contains(&begun) || begun.is_empty()) && c.to_lowercase() != begun).take(8).map(|(c, about)| (format!("{lead}{c}"), about)).collect();
        }
        COMMANDS.iter().filter(|(name, _)| name.starts_with(typed) && (*name != typed || COMMANDS.iter().any(|(n, _)| n.starts_with(typed) && *n != typed))).map(|(n, a)| (n.to_string(), a.to_string())).collect()
    }

    fn night(&self) -> bool {
        self.hour >= 21 || self.hour < 6
    }

    /// The heading duck as it is now: its eye, and what is over its head.
    fn duck(&self) -> Vec<String> {
        let now = Instant::now();
        let asleep = !self.busy && now.duration_since(self.active) > Duration::from_secs(if self.night() { 20 } else { 60 });
        let secs = self.tick / 20;
        let eye = match self.flash {
            Some((eye, until)) if until > now => eye,
            _ if self.busy => '=',
            _ if asleep => '_',
            // A blink every six seconds or so, sometimes twice.
            _ if self.tick % 120 < 3 || (self.tick / 120 % 3 == 0 && (6..9).contains(&(self.tick % 120))) => '-',
            _ => 'o',
        };
        let over = if asleep { format!("{}{}", " ".repeat(secs % 3), if secs % 2 == 1 { 'Z' } else { 'z' }) } else if self.night() { "  ☾".to_string() } else { String::new() };
        duck::head(eye, &over)
    }

    fn draw(&self, f: &mut ratatui::Frame) {
        let look = self.look;
        let area = f.area();
        let width = area.width.saturating_sub(2).max(10) as usize;
        // The cursor is a character of its own in what is laid out, so it wraps with the text.
        const CURSOR: char = '\u{1}';
        let mut with_cursor: Vec<char> = self.input.chars().collect();
        if !self.busy {
            with_cursor.insert(self.cursor.min(with_cursor.len()), CURSOR);
        }
        let typed = wrap(&with_cursor.into_iter().collect::<String>(), width - 2);
        let asked: Vec<Line> = match &self.ask {
            Some((title, lines, _)) => {
                let mut v = vec![Line::styled(wrap(title, width)[0].clone(), Style::default().fg(look.accent).add_modifier(Modifier::BOLD))];
                let room = (area.height as usize / 2).saturating_sub(4).max(3);
                for l in lines.iter().take(room) {
                    let color = if l.starts_with('+') { look.accent } else if l.starts_with('-') { look.error } else { look.muted };
                    v.push(Line::styled(l.chars().take(width).collect::<String>(), Style::default().fg(color)));
                }
                if lines.len() > room {
                    v.push(Line::styled(format!("… {} more lines", lines.len() - room), Style::default().fg(look.faint)));
                }
                v
            }
            None => Vec::new(),
        };
        let box_height = if self.ask.is_some() { asked.len() + 2 } else { typed.len().min(8) + 2 } as u16;
        // A short window keeps the conversation: the heading is the brand's line alone.
        let tall = area.height >= 20;
        let menu = if self.busy || self.ask.is_some() { Vec::new() } else { self.offered() };
        let [nav, head, rule, top, list, mid, bottom] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(if tall { 4 } else { 0 }),
            Constraint::Length(if tall { 1 } else { 0 }),
            Constraint::Min(3),
            Constraint::Length(menu.len() as u16),
            Constraint::Length(box_height),
            Constraint::Length(1),
        ])
        .areas(area);
        // The commands that what is typed could become: Tab fills in the one picked, Up and Down pick another.
        let rows: Vec<Line> = menu
            .iter()
            .enumerate()
            .map(|(i, (name, about))| {
                let picked = i == self.pick.min(menu.len() - 1);
                Line::from(vec![
                    Span::styled(if picked { " > " } else { "   " }, Style::default().fg(look.accent)),
                    Span::styled(format!("{name:<14} "), Style::default().fg(if picked { look.accent } else { look.text }).add_modifier(if picked { Modifier::BOLD } else { Modifier::empty() })),
                    Span::styled(about.to_string(), Style::default().fg(look.muted)),
                ])
            })
            .collect();
        f.render_widget(Paragraph::new(rows), list);

        // The site's top line: the brand with its cursor, which blinks.
        let mut brand = vec![
            Span::raw(" "),
            Span::styled("tiny-ai", Style::default().fg(look.strong).add_modifier(Modifier::BOLD)),
            Span::styled(if self.tick % 22 < 11 { "_" } else { " " }, Style::default().fg(look.accent)),
            Span::styled("  AGENT", Style::default().fg(look.muted)),
        ];
        if self.quack.is_some_and(|until| until > Instant::now()) {
            brand.push(Span::styled("   quack!", Style::default().fg(look.accent).add_modifier(Modifier::BOLD)));
        }
        f.render_widget(Paragraph::new(Line::from(brand)), nav);

        // The heading: the duck, and beside it the kicker, the title and a line about the page (before the first
        // message; then the folder).
        if tall {
            let started = self.items.len() > 1;
            let lede = if started { self.folder.clone() } else { format!("A small coding agent in your terminal. It reads, searches and changes the files of {}, and asks before anything changes.", self.folder) };
            let lede = wrap(&lede, width.saturating_sub(duck::HEAD_WIDTH + 3));
            let beside = [
                Line::from(vec![Span::styled("// ", Style::default().fg(look.faint)), Span::styled(self.kicker.to_uppercase(), Style::default().fg(look.accent))]),
                Line::styled("tiny-ai agent", Style::default().fg(look.strong).add_modifier(Modifier::BOLD)),
                Line::styled(lede.first().cloned().unwrap_or_default(), Style::default().fg(look.muted)),
                Line::styled(lede.get(1).cloned().unwrap_or_default(), Style::default().fg(look.muted)),
            ];
            let rows: Vec<Line> = self
                .duck()
                .into_iter()
                .zip(beside)
                .map(|(d, b)| {
                    let mut spans = vec![Span::raw(" "), Span::styled(d, Style::default().fg(look.text)), Span::raw("  ")];
                    spans.extend(b.spans);
                    Line::from(spans)
                })
                .collect();
            f.render_widget(Paragraph::new(rows), head);
            f.render_widget(Paragraph::new(Line::styled(format!(" {}", "· ".repeat(width / 2)), Style::default().fg(look.line))), rule);
        }

        let mut lines = lines_of(&self.items, width, look);
        if self.busy && self.ask.is_none() {
            // The pond, under the reply being written.
            let frame = (self.tick - self.scene.1) / 4;
            lines.extend(duck::SCENES[self.scene.0 % duck::SCENES.len()](frame).into_iter().map(|l| Line::styled(l, Style::default().fg(look.muted))));
        }
        let room = top.height as usize;
        let last = lines.len().saturating_sub(self.up.min(lines.len().saturating_sub(room)));
        let first = last.saturating_sub(room);
        let shown: Vec<Line> = lines[first..last].to_vec();
        f.render_widget(Paragraph::new(shown).block(Block::default().borders(Borders::LEFT).border_style(Style::default().fg(look.line))), top);

        if self.ask.is_some() {
            let block = Block::default().borders(Borders::ALL).border_style(Style::default().fg(look.accent)).title(" ALLOW?  y yes · a always for this tool · n no ");
            f.render_widget(Paragraph::new(asked).block(block), mid);
        } else {
            let title = if !self.busy { " MESSAGE ".to_string() } else if self.status.is_empty() { " WORKING  esc stops ".to_string() } else { format!(" {}  esc stops ", self.status.to_uppercase()) };
            let block = Block::default().borders(Borders::ALL).border_style(Style::default().fg(if self.busy { look.line } else { look.accent_line })).title(Span::styled(title, Style::default().fg(if self.busy { look.faint } else { look.accent })));
            let from = typed.len().saturating_sub(8);
            let text: Vec<Line> = typed[from..]
                .iter()
                .map(|l| match l.split_once(CURSOR) {
                    Some((a, b)) => {
                        // The character under the cursor in the accent's colours, or a bar at the end.
                        let mut rest = b.chars();
                        let under = rest.next().map_or("_".to_string(), |c| c.to_string());
                        let at_end = b.is_empty();
                        Line::from(vec![
                            Span::styled(a.to_string(), Style::default().fg(look.text)),
                            if at_end { Span::styled(under, Style::default().fg(look.accent)) } else { Span::styled(under, Style::default().fg(look.strong).bg(look.accent_line)) },
                            Span::styled(rest.collect::<String>(), Style::default().fg(look.text)),
                        ])
                    }
                    None => Line::styled(l.clone(), Style::default().fg(look.text)),
                })
                .collect();
            f.render_widget(Paragraph::new(text).block(block), mid);
        }
        let clock = match (self.started, self.took) {
            (Some(t), _) => format!("{} s · ", t.elapsed().as_secs()),
            (None, Some(t)) => format!("took {} s · ", t.as_secs()),
            _ => String::new(),
        };
        let state = format!(
            " {clock}{} tokens in, {} out{} · {}",
            self.tokens.0,
            self.tokens.1,
            if self.up > 0 { " · scrolled (PageDown)" } else { "" },
            self.title
        );
        // The request check's switch, at the line's right end: /world or a click (with /mouse) changes it.
        let on = crate::world::on();
        let label = if on { WORLD_ON } else { WORLD_OFF };
        let [left, right] = Layout::horizontal([Constraint::Min(0), Constraint::Length(label.chars().count() as u16)]).areas(bottom);
        f.render_widget(Paragraph::new(Line::styled(state, Style::default().fg(look.faint))), left);
        f.render_widget(Paragraph::new(Line::styled(label, if on { Style::default().fg(look.accent) } else { Style::default().fg(look.faint) })), right);
    }
}

const WORLD_ON: &str = "[request check: on] ";
const WORLD_OFF: &str = "[request check: off] ";

fn world_note(on: bool) -> String {
    if on {
        if crate::tools::PAGE_CHECK.get().is_none() {
            return "the request check is on, but there is no page check here to run pages with (--page-check): nothing will be checked".into();
        }
        "the request check is on: a request for a page is held as a list of what it asks for, a page that runs is checked against it, and one that misses something is written again (/world turns it off)".into()
    } else {
        "the request check is off".into()
    }
}

pub fn run(mut agent: Agent, resumed: Option<usize>, settings: String) -> Result<()> {
    let here = agent.client.endpoint.contains("://localhost") || agent.client.endpoint.contains("://127.0.0.1");
    let model = agent.client.model.rsplit('/').next().unwrap_or(&agent.client.model).to_string();
    let kicker = format!("{model} · {} tools", if agent.client.native { "native" } else if agent.client.guided { "guided" } else { "text" });
    let folder = agent.root.display().to_string();
    let folder = match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && folder.starts_with(&home) => format!("~{}", &folder[home.len()..]),
        _ => folder,
    };
    let title = if here { "the model runs on your device".to_string() } else { agent.client.endpoint.clone() };
    let title = format!("{title} · commands {}", match crate::tools::SANDBOX.load(Ordering::Relaxed) { 0 => "not sandboxed", 1 => "sandboxed, no network", _ => "sandboxed" });
    let (root, check) = (agent.root.clone(), agent.check.clone().or(agent.found_check.clone()));
    let found = agent.found_check.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let (to_agent, cmds) = channel::<Cmd>();
    let (events_tx, events): (Sender<Event>, Receiver<Event>) = channel();
    let stop = cancel.clone();
    std::thread::spawn(move || {
        for cmd in cmds {
            match cmd {
                Cmd::Clear => {
                    agent.clear();
                    agent.save();
                }
                Cmd::Run(command) => {
                    match agent.user_run(&command) {
                        Some((ran, ok, out)) => {
                            let _ = events_tx.send(Event::Tool(format!("you ran {ran}"), ok, out));
                        }
                        None => {
                            let _ = events_tx.send(Event::Note("nothing to run yet: /run and a command (/run node app.js), or ! and the command".into()));
                        }
                    }
                    agent.save();
                    let _ = events_tx.send(Event::Done);
                }
                Cmd::Diff => {
                    let _ = events_tx.send(Event::Show(agent.diff()));
                    let _ = events_tx.send(Event::Done);
                }
                Cmd::Undo => {
                    let said = agent.undo();
                    agent.save();
                    let _ = events_tx.send(Event::Note(said));
                    let _ = events_tx.send(Event::Done);
                }
                Cmd::Say(text) if text == "/yes" => agent.allowed = crate::tools::TOOLS.iter().map(|t| t.name.to_string()).collect(),
                Cmd::Say(text) => {
                    stop.store(false, Ordering::Relaxed);
                    agent.turn(&text, &stop, &mut |e| {
                        let _ = events_tx.send(e);
                    });
                    agent.save();
                }
            }
        }
    });
    let mut app = App {
        items: match resumed {
            Some(n) => vec![Item::Note(HELP.to_string()), Item::Note(format!("going on with this folder's conversation ({n} messages); /clear starts over"))],
            None => vec![Item::Note(HELP.to_string())],
        },
        status: String::new(),
        pick: 0,
        root,
        check,
        settings,
        started: None,
        took: None,
        mouse: std::env::var("AGENT_MOUSE").is_ok_and(|v| v == "1"),
        cursor: 0,
        kicker,
        folder,
        look: look(),
        tick: 0,
        flash: None,
        active: Instant::now(),
        quack: None,
        scene: (std::process::id() as usize, 0),
        hour: hour(),
        input: String::new(),
        sent: Vec::new(),
        recall: 0,
        up: 0,
        busy: false,
        writing: false,
        ask: None,
        tokens: (0, 0),
        title,
    };
    if let Some(found) = found {
        app.items.push(Item::Note(format!("check: {found} (this folder's own tests: run in the sandbox after each change, and a change that breaks them is taken back; --check sets another, --no-auto-check none)")));
    }
    let mut terminal = ratatui::init();
    // The mouse, for the duck (a click makes it quack, as on the site) and the wheel (it scrolls the conversation).
    // To select text with the mouse meanwhile, hold Shift, as terminals have it.
    // By default the mouse is the terminal's, so text is selected and copied as anywhere; /mouse (or AGENT_MOUSE=1
    // at the start) gives it to the agent.
    let _ = crossterm::execute!(std::io::stdout(), event::EnableBracketedPaste);
    if app.mouse {
        let _ = crossterm::execute!(std::io::stdout(), event::EnableMouseCapture);
    }
    let result = (|| -> Result<()> {
        loop {
            while let Ok(e) = events.try_recv() {
                app.on(e);
            }
            terminal.draw(|f| app.draw(f))?;
            app.tick += 1;
            if app.tick % 12_000 == 0 {
                app.hour = hour();
            }
            if !event::poll(Duration::from_millis(50))? {
                continue;
            }
            // Anything the reader does keeps the duck awake, or wakes it (wide-eyed).
            if !app.busy && app.active.elapsed() > Duration::from_secs(if app.night() { 20 } else { 60 }) {
                app.flash = Some(('O', Instant::now() + Duration::from_millis(500)));
            }
            app.active = Instant::now();
            let key = match event::read()? {
                Key::Paste(text) => {
                    if !app.busy {
                        for c in text.replace('\r', "\n").chars() {
                            app.put(c);
                        }
                    }
                    continue;
                }
                Key::Mouse(m) => {
                    match m.kind {
                        // On the duck (the heading's first columns, under the brand's line, in a window tall
                        // enough to have a heading): it quacks, happy.
                        event::MouseEventKind::Down(event::MouseButton::Left) if terminal.size()?.height >= 20 && (1..=4).contains(&m.row) && m.column <= duck::HEAD_WIDTH as u16 + 1 => {
                            app.quack = Some(Instant::now() + Duration::from_millis(1000));
                            app.flash = Some(('^', Instant::now() + Duration::from_millis(900)));
                        }
                        // On the request check's label, at the right of the last line.
                        event::MouseEventKind::Down(event::MouseButton::Left) if { let size = terminal.size()?; m.row + 1 == size.height && m.column + WORLD_OFF.chars().count() as u16 >= size.width } => {
                            let on = crate::world::toggle();
                            app.items.push(Item::Note(world_note(on)));
                        }
                        event::MouseEventKind::ScrollUp => app.up += 3,
                        event::MouseEventKind::ScrollDown => app.up = app.up.saturating_sub(3),
                        _ => {}
                    }
                    continue;
                }
                Key::Key(k) if k.kind != KeyEventKind::Release => k,
                _ => continue,
            };
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
            if ctrl && key.code == KeyCode::Char('c') {
                cancel.store(true, Ordering::Relaxed);
                if let Some((_, _, answer)) = app.ask.take() {
                    let _ = answer.send(Answer::No);
                }
                return Ok(());
            }
            if let Some((_, _, answer)) = &app.ask {
                let said = match key.code {
                    KeyCode::Char('y') | KeyCode::Enter => Some(Answer::Yes),
                    KeyCode::Char('a') => Some(Answer::Always),
                    KeyCode::Char('n') | KeyCode::Esc => Some(Answer::No),
                    _ => None,
                };
                if let Some(said) = said {
                    let _ = answer.send(said);
                    app.ask = None;
                }
                continue;
            }
            let page = terminal.size()?.height.saturating_sub(6) as usize;
            match key.code {
                KeyCode::PageUp => app.up += page,
                KeyCode::PageDown => app.up = app.up.saturating_sub(page),
                KeyCode::Esc if app.busy => cancel.store(true, Ordering::Relaxed),
                _ if app.busy => {}
                KeyCode::Enter if key.modifiers.contains(KeyModifiers::ALT) || key.modifiers.contains(KeyModifiers::SHIFT) => app.put('\n'),
                KeyCode::Char('j') if ctrl => app.put('\n'),
                // With commands on offer: Tab fills in the one picked, Up and Down pick, Esc puts them away.
                KeyCode::Tab if !app.offered().is_empty() => {
                    let menu = app.offered();
                    app.input = menu[app.pick.min(menu.len() - 1)].0.clone();
                    app.cursor = app.input.chars().count();
                    app.pick = 0;
                }
                KeyCode::Down if !app.offered().is_empty() => app.pick = (app.pick.min(app.offered().len() - 1) + 1) % app.offered().len(),
                KeyCode::Up if !app.offered().is_empty() => app.pick = (app.pick.min(app.offered().len() - 1) + app.offered().len() - 1) % app.offered().len(),
                KeyCode::Esc if !app.offered().is_empty() => {
                    app.input.clear();
                    app.cursor = 0;
                }
                KeyCode::Enter => {
                    // Part of a command typed: Enter runs the one picked.
                    let menu = app.offered();
                    let command_begun = !app.input.starts_with('!') && !app.input.starts_with("/run ");
                    if !menu.is_empty() && command_begun && !COMMANDS.iter().any(|(name, _)| *name == app.input.trim()) {
                        app.input = menu[app.pick.min(menu.len() - 1)].0.clone();
                    }
                    app.pick = 0;
                    let text = app.input.trim().to_string();
                    app.input.clear();
                    app.cursor = 0;
                    app.up = 0;
                    match text.as_str() {
                        "" => {}
                        "/quit" | "/exit" => return Ok(()),
                        "/help" => app.items.push(Item::Note(HELP.into())),
                        "/status" => app.items.push(Item::Note(app.settings.clone())),
                        "/world" => {
                            let on = crate::world::toggle();
                            app.items.push(Item::Note(world_note(on)));
                        }
                        _ if text == "/run" || text.starts_with("/run ") || text.starts_with('!') || text == "/check" => {
                            let command = if text == "/check" { app.check.clone().unwrap_or_default() } else { text.strip_prefix("/run").or(text.strip_prefix('!')).unwrap_or("").trim().to_string() };
                            if text == "/check" && command.is_empty() {
                                app.items.push(Item::Note("there is no check: start with --check \"your tests' command\"".into()));
                            } else {
                                app.sent.push(text.clone());
                                app.recall = app.sent.len();
                                app.busy = true;
                                app.started = Some(Instant::now());
                                app.status = format!("running {}", if command.is_empty() { "it" } else { &command });
                                let _ = to_agent.send(Cmd::Run(command));
                            }
                        }
                        "/diff" => {
                            app.busy = true;
                            let _ = to_agent.send(Cmd::Diff);
                        }
                        _ if text.starts_with('/') && !text.contains(' ') && !COMMANDS.iter().any(|(name, _)| *name == text) && !std::path::Path::new(&text).exists() => {
                            app.items.push(Item::Note(format!("there is no command {text}; type / to see them")));
                        }
                        "/undo" => {
                            app.busy = true;
                            let _ = to_agent.send(Cmd::Undo);
                        }
                        "/mouse" => {
                            app.mouse = !app.mouse;
                            let _ = if app.mouse { crossterm::execute!(std::io::stdout(), event::EnableMouseCapture) } else { crossterm::execute!(std::io::stdout(), event::DisableMouseCapture) };
                            app.items.push(Item::Note(if app.mouse { "the mouse is the agent's: click the duck, scroll with the wheel (select text with Shift held; /mouse gives it back)".into() } else { "the mouse is the terminal's: select and copy text as usual (PageUp and PageDown scroll)".into() }));
                        }
                        _ if text == "/copy" || text.starts_with("/copy ") => {
                            let what = text.trim_start_matches("/copy").trim();
                            let reply = app.items.iter().rev().find_map(|i| if let Item::Model(t) = i { Some(t.clone()) } else { None });
                            let picked = match what {
                                // The last code block of the last reply that has one.
                                "code" => app.items.iter().rev().find_map(|i| {
                                    let Item::Model(t) = i else { return None };
                                    let blocks: Vec<&str> = t.split("```").collect();
                                    (blocks.len() >= 3).then(|| blocks[blocks.len() - 2 - (blocks.len() % 2 == 0) as usize].split_once('\n').map_or("", |(_, code)| code).to_string())
                                }),
                                "all" => Some(
                                    app.items
                                        .iter()
                                        .skip(1)
                                        .map(|i| match i {
                                            Item::User(t) => format!("> {t}"),
                                            Item::Model(t) | Item::Note(t) | Item::Error(t) | Item::Diff(t) => t.clone(),
                                            Item::Tool(title, _, out) => format!("// {title}\n{out}"),
                                        })
                                        .collect::<Vec<_>>()
                                        .join("\n\n"),
                                ),
                                // The last result of a tool (a file read, what a command printed).
                                "result" => app.items.iter().rev().find_map(|i| if let Item::Tool(_, _, out) = i { Some(out.clone()) } else { None }),
                                _ => reply,
                            };
                            app.items.push(Item::Note(match picked {
                                Some(t) if !t.trim().is_empty() => format!("{}: {} characters", copy(t.trim_end()), t.trim_end().chars().count()),
                                _ => "nothing to copy yet (/copy: the last reply; /copy code: its last code block; /copy result: the last tool's output; /copy all: the conversation)".into(),
                            }));
                        }
                        "/quack" => {
                            app.quack = Some(Instant::now() + Duration::from_millis(1000));
                            app.flash = Some(('^', Instant::now() + Duration::from_millis(900)));
                        }
                        "/clear" => {
                            app.items.truncate(1);
                            app.tokens = (0, 0);
                            let _ = to_agent.send(Cmd::Clear);
                        }
                        "/yes" => {
                            app.items.push(Item::Note("writing, editing and running no longer ask".into()));
                            let _ = to_agent.send(Cmd::Say(text));
                        }
                        _ => {
                            app.sent.push(text.clone());
                            app.recall = app.sent.len();
                            app.items.push(Item::User(text.clone()));
                            app.busy = true;
                            app.started = Some(Instant::now());
                            app.flash = Some(('O', Instant::now() + Duration::from_millis(600)));
                            app.scene = (app.scene.0 + 1 + app.tick % 3, app.tick);
                            let _ = to_agent.send(Cmd::Say(text));
                        }
                    }
                }
                KeyCode::Up if app.recall > 0 => {
                    app.recall -= 1;
                    app.input = app.sent[app.recall].clone();
                    app.cursor = app.input.chars().count();
                }
                KeyCode::Down if app.recall < app.sent.len() => {
                    app.recall += 1;
                    app.input = app.sent.get(app.recall).cloned().unwrap_or_default();
                    app.cursor = app.input.chars().count();
                }
                KeyCode::Left if ctrl || key.modifiers.contains(KeyModifiers::ALT) => app.cursor = app.word_start(),
                KeyCode::Left => app.cursor = app.cursor.saturating_sub(1),
                KeyCode::Right => app.cursor = (app.cursor + 1).min(app.input.chars().count()),
                KeyCode::Home => app.cursor = 0,
                KeyCode::End => app.cursor = app.input.chars().count(),
                KeyCode::Char('a') if ctrl => app.cursor = 0,
                KeyCode::Char('e') if ctrl => app.cursor = app.input.chars().count(),
                KeyCode::Backspace if app.cursor > 0 => {
                    app.cursor -= 1;
                    app.cut(app.cursor, app.cursor + 1);
                }
                KeyCode::Delete => app.cut(app.cursor, app.cursor + 1),
                KeyCode::Char('w') if ctrl => {
                    let from = app.word_start();
                    app.cut(from, app.cursor);
                    app.cursor = from;
                }
                KeyCode::Char('k') if ctrl => app.cut(app.cursor, usize::MAX),
                KeyCode::Char('u') if ctrl => {
                    app.cut(0, app.cursor);
                    app.cursor = 0;
                }
                KeyCode::Char(c) if !ctrl => {
                    app.put(c);
                    app.pick = 0;
                }
                KeyCode::Tab => (0..4).for_each(|_| app.put(' ')),
                _ => {}
            }
        }
    })();
    let _ = crossterm::execute!(std::io::stdout(), event::DisableBracketedPaste, event::DisableMouseCapture);
    ratatui::restore();
    result
}
