//! The Packages tab: train domain packages (LoRA updates to a shared chat model, see `pack`) with a live chart,
//! list the packages trained, chat with the base model next to a mix of packages, picked by hand or by the
//! router (see `router`), and ask questions through a package server, which picks the packages to download.

use super::*;
use crate::{pack, router};

/// Package sizes offered, as LoRA ranks (about 0.54M parameters per unit of rank on SmolLM2-360M).
const TIERS: [(&str, usize); 3] = [("S", 2), ("M", 8), ("L", 32)];
const PACKS_DIR: &str = "runs/packs";
/// Packages downloaded from the server.
const CACHE_DIR: &str = "runs/packs-cache";
/// Written by the deploy script: the deployed server's address.
const SERVER_FILE: &str = "runs/server.txt";

/// One exchange of the Ask section.
pub(super) struct AskTurn {
    user: String,
    reply: String,
    /// What the server picked and what was downloaded.
    route: String,
}

pub(super) enum AskEvent {
    Route(String),
    Reply(String),
}

/// The base model, kept loaded between questions.
type Loaded = Arc<std::sync::Mutex<Option<(String, crate::model::Model, tokenizers::Tokenizer)>>>;

/// Settings, progress and results of the Packages tab.
pub(super) struct PackUi {
    base: String,
    /// Folders in data/domains holding train.jsonl and eval.jsonl, and the one picked.
    domains: Vec<String>,
    data: String,
    rank: usize,
    steps: usize,
    lr: f64,
    job: Option<Job<pack::Event, pack::PackInfo>>,
    status: String,
    run: TrainRun,
    error: Option<String>,
    /// Trained packages, with whether each is in the chat's mix and its weight.
    packs: Vec<(PathBuf, pack::PackInfo, bool, f32)>,
    message: String,
    temperature: f64,
    max_tokens: usize,
    /// The replies so far: the base alone, and the base with the ticked packages.
    replies: [String; 2],
    /// Let the router pick the packages for each question instead of the ticked ones.
    auto: bool,
    /// What the router picked for the last question, and why.
    routed: String,
    /// Side 0 and 1 are the replies, 2 the router's pick.
    chat_job: Option<Job<(usize, String), ()>>,
    chat_error: Option<String>,
    seed: u64,
    server: String,
    ask: Vec<AskTurn>,
    question: String,
    ask_job: Option<Job<AskEvent, ()>>,
    ask_error: Option<String>,
    loaded: Loaded,
}

fn domain_folders() -> Vec<String> {
    let mut found: Vec<String> = std::fs::read_dir("data/domains")
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("train.jsonl").is_file() && p.join("eval.jsonl").is_file())
        .map(|p| p.display().to_string())
        .collect();
    found.sort();
    found
}

impl PackUi {
    pub(super) fn new() -> Self {
        let domains = domain_folders();
        Self {
            base: "HuggingFaceTB/SmolLM2-360M-Instruct".into(),
            data: domains.first().cloned().unwrap_or_default(),
            domains,
            rank: 8,
            steps: 5000,
            lr: 3e-4,
            job: None,
            status: String::new(),
            run: TrainRun::default(),
            error: None,
            packs: Self::scan(),
            message: "My landlord kept my deposit because of normal wear and tear. What can I do?".into(),
            temperature: 0.7,
            max_tokens: 300,
            replies: [String::new(), String::new()],
            auto: router::Router::exists(std::path::Path::new(PACKS_DIR)),
            routed: String::new(),
            chat_job: None,
            chat_error: None,
            seed: 1,
            server: std::fs::read_to_string(SERVER_FILE).map(|s| s.trim().to_string()).ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "http://localhost:8787".into()),
            ask: Vec::new(),
            question: "Hey, how are you?".into(),
            ask_job: None,
            ask_error: None,
            loaded: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    fn scan() -> Vec<(PathBuf, pack::PackInfo, bool, f32)> {
        pack::list(std::path::Path::new(PACKS_DIR)).into_iter().map(|(p, i)| (p, i, false, 1.0)).collect()
    }

    pub(super) fn busy(&self) -> bool {
        self.job.is_some() || self.chat_job.is_some() || self.ask_job.is_some()
    }

    fn domain(&self) -> String {
        std::path::Path::new(&self.data).file_name().map_or("domain".into(), |n| n.to_string_lossy().into_owned())
    }

    fn out(&self) -> String {
        format!("{PACKS_DIR}/{}-r{}", self.domain(), self.rank)
    }
}

impl App {
    /// Applies progress from the Packages tab's threads.
    pub(super) fn poll_pack(&mut self) {
        let p = &mut self.pack;
        if let Some(job) = &p.job {
            let mut done = None;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(pack::Event::Status(s)) => p.status = s,
                    JobMsg::Event(pack::Event::Started { trainable, windows, base }) => {
                        (p.run.trainable, p.run.windows, p.run.base) = (trainable, windows, Some(base));
                    }
                    JobMsg::Event(pack::Event::Step { step, loss }) => p.run.loss.push((step, loss)),
                    JobMsg::Event(pack::Event::Eval { step, ppl, saved }) => p.run.evals.push((step, ppl, saved)),
                    JobMsg::Done(r) => done = Some(r),
                }
            }
            if let Some(r) = done {
                p.job = None;
                match r {
                    Ok(info) => {
                        p.status = format!(
                            "Saved {}: test perplexity {:.3} → {:.3} ({:+.1}%)",
                            p.run.out.display(),
                            info.base_ppl,
                            info.ppl,
                            100.0 * (info.ppl / info.base_ppl - 1.0)
                        );
                        p.packs = PackUi::scan();
                    }
                    Err(e) => p.error = Some(e),
                }
            }
        }
        if let Some(job) = &p.ask_job {
            let mut done = None;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(AskEvent::Route(t)) => p.ask.last_mut().unwrap().route = t,
                    JobMsg::Event(AskEvent::Reply(t)) => p.ask.last_mut().unwrap().reply = t,
                    JobMsg::Done(r) => done = Some(r),
                }
            }
            if let Some(r) = done {
                p.ask_job = None;
                p.ask_error = r.err();
            }
        }
        if let Some(job) = &p.chat_job {
            let mut done = None;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event((2, text)) => p.routed = text,
                    JobMsg::Event((side, text)) => p.replies[side] = text,
                    JobMsg::Done(r) => done = Some(r),
                }
            }
            if let Some(r) = done {
                p.chat_job = None;
                p.chat_error = r.err();
            }
        }
    }

    fn pack_common(&self) -> Common {
        Common { model: self.pack.base.clone(), seq_len: 512, max_windows: None, gpu: self.model.device.is_cuda() }
    }

    fn start_pack_training(&mut self, ctx: &egui::Context) {
        let p = &self.pack;
        let s = pack::TrainSettings {
            common: self.pack_common(),
            domain: p.domain(),
            data: p.data.clone().into(),
            rank: p.rank,
            steps: p.steps,
            batch: 1,
            lr: p.lr,
            eval_every: (p.steps / 10).max(50),
            out: p.out().into(),
            base_bits: None,
            long: 0,
            recompute: false,
            jepa: 0.0,
            jepa_len: 320,
            jepa_every: 4,
            jepa_layer: 16,
            jepa_min: 2,
            jepa_pairs: None,
            jepa_code_len: 2048,
            blocks: Vec::new(),
            block_scale: pack::BLOCK_SCALE,
            resume: None, only: Vec::new(), block_mixer: false,
            seed: 29,
            teacher: None,
            kd: 1.0,
            text: None,
            text_share: 0.0,
            memory: None,
            save_every: 0,
        };
        let p = &mut self.pack;
        p.run = TrainRun { steps: s.steps, out: s.out.clone(), ..Default::default() };
        (p.status, p.error) = ("Starting".into(), None);
        p.job = Some(Job::spawn(ctx, move |stop, on| pack::train(&s, stop, on)));
    }

    fn start_chat(&mut self, ctx: &egui::Context) {
        let common = self.pack_common();
        let p = &mut self.pack;
        let ticked: Vec<(Option<PathBuf>, f64)> = p.packs.iter().filter(|x| x.2 && x.3 > 0.0).map(|x| (Some(x.0.clone()), x.3 as f64)).collect();
        let (message, temperature, max_tokens, seed, auto) = (p.message.clone(), p.temperature, p.max_tokens, p.seed, p.auto);
        p.seed += 1;
        p.replies = [String::new(), String::new()];
        p.routed = String::new();
        p.chat_error = None;
        p.chat_job = Some(Job::spawn(ctx, move |stop, on| {
            let mixed = if auto {
                let dir = std::path::Path::new(PACKS_DIR);
                let r = router::Router::load(dir)?;
                let (picked, scores) = r.route(&[message.as_str()]);
                let scores: Vec<String> = scores.iter().map(|(d, x)| format!("{d} {x:.2}")).collect();
                let packs: Vec<(String, Option<PathBuf>)> = router::packages_for(dir, &picked, &r.settings.base_only);
                let names: Vec<String> = packs
                    .iter()
                    .map(|(d, p)| p.as_ref().and_then(|p| p.file_name()).map_or(format!("{d} (the base model)"), |n| n.to_string_lossy().into_owned()))
                    .collect();
                let pick = if picked.is_empty() { format!("the base model alone (best under the cut-off {:.2})", r.settings.threshold) } else { names.join(" + ") };
                on((2, format!("Router: {pick}. Scores: {}", scores.join(", "))));
                // Equal weights, as the router mixes the domains it picks; a domain the base answers for adds the
                // base model's own prediction.
                packs.into_iter().map(|(_, p)| (p, 1.0)).collect()
            } else {
                ticked
            };
            on((0, "(loading the model…)".into()));
            let (model, tok) = pack::load_base(&common)?;
            let nl = model.cfg.num_hidden_layers;
            let masks = mixed
                .iter()
                .map(|(dir, w)| Ok((dir.as_ref().map_or_else(|| Ok(crate::model::Masks::none(nl)), |d| pack::load_masks(&model, d))?, *w)))
                .collect::<Result<Vec<_>>>()?;
            // Only the base model in the mix: the same as the left side.
            let masks = if masks.len() == 1 && mixed[0].0.is_none() { Vec::new() } else { masks };
            let none = crate::model::Masks::none(model.cfg.num_hidden_layers);
            on((0, String::new()));
            // Both sides sample with the same seed, so they differ only by the packages.
            pack::reply(&model, &tok, &[(&none, 1.0)], std::slice::from_ref(&message), max_tokens, temperature, seed, stop, &mut |t| on((0, t.to_string())))?;
            if !masks.is_empty() {
                let mix: Vec<(&crate::model::Masks, f64)> = masks.iter().map(|(m, w)| (m, *w)).collect();
                pack::reply(&model, &tok, &mix, std::slice::from_ref(&message), max_tokens, temperature, seed, stop, &mut |t| on((1, t.to_string())))?;
            } else if auto {
                on((1, "(no package picked: the reply would be the base model's)".into()));
            }
            Ok(())
        }));
    }

    /// Embeds the conversation's user turns here and sends the vectors to the server, downloads the packages it
    /// picks that aren't cached,
    /// and answers the last question with the base model and those packages.
    fn start_ask(&mut self, ctx: &egui::Context) {
        let common = self.pack_common();
        let p = &mut self.pack;
        p.ask.push(AskTurn { user: p.question.trim().to_string(), reply: String::new(), route: "Asking the server…".into() });
        p.question.clear();
        p.ask_error = None;
        let users: Vec<String> = p.ask.iter().map(|t| t.user.clone()).collect();
        // The conversation for the model: user and assistant turns alternating, ending with the new question.
        let chat: Vec<String> = p.ask.iter().flat_map(|t| [t.user.clone(), t.reply.clone()]).take(p.ask.len() * 2 - 1).collect();
        let (server, temperature, max_tokens, seed, loaded) = (p.server.trim().to_string(), p.temperature, p.max_tokens, p.seed, p.loaded.clone());
        p.seed += 1;
        p.ask_job = Some(Job::spawn(ctx, move |stop, on| {
            let t = std::time::Instant::now();
            let r = router::ask_remote(&server, &users, std::path::Path::new(CACHE_DIR))?;
            let round_trip = t.elapsed().as_secs_f64() * 1e3;
            let scores: Vec<String> = r.scores.iter().map(|s| format!("{} {:.2}", s.domain, s.score)).collect();
            let head = format!("Server: {} ({:.0} ms; cut-off {:.2})", scores.join(", "), round_trip, r.threshold);
            let mut lines = vec![head];
            if r.picked.is_empty() {
                lines.push("No package: the base model alone.".into());
            }
            on(AskEvent::Route(lines.join("\n")));
            // Each picked domain's package, or None where the base model answers for it.
            let mut dirs = Vec::new();
            for pick in &r.picked {
                let Some(pkg) = &pick.package else {
                    lines.push(format!("{} → the base model", pick.domain));
                    on(AskEvent::Route(lines.join("\n")));
                    dirs.push(None);
                    continue;
                };
                lines.push(format!("{} → {} ({:.2} MB): downloading…", pick.domain, pkg.name, pkg.bytes as f64 / 1e6));
                on(AskEvent::Route(lines.join("\n")));
                let t = std::time::Instant::now();
                let (dir, fresh) = router::fetch(&server, pkg, std::path::Path::new(CACHE_DIR))?;
                *lines.last_mut().unwrap() = format!(
                    "{} → {} ({:.2} MB): {}",
                    pick.domain,
                    pkg.name,
                    pkg.bytes as f64 / 1e6,
                    if fresh { format!("downloaded in {:.1} s", t.elapsed().as_secs_f64()) } else { "already downloaded".into() }
                );
                on(AskEvent::Route(lines.join("\n")));
                dirs.push(Some(dir));
            }
            let mut slot = loaded.lock().unwrap();
            if slot.as_ref().is_none_or(|(m, _, _)| *m != common.model) {
                on(AskEvent::Reply("(loading the model…)".into()));
                let (model, tok) = pack::load_base(&common)?;
                *slot = Some((common.model.clone(), model, tok));
            }
            let (_, model, tok) = slot.as_ref().unwrap();
            let nl = model.cfg.num_hidden_layers;
            let mut masks = dirs.iter().map(|d| d.as_ref().map_or_else(|| Ok(crate::model::Masks::none(nl)), |d| pack::load_masks(model, d))).collect::<Result<Vec<_>>>()?;
            if masks.is_empty() {
                masks.push(crate::model::Masks::none(nl));
            }
            // Equal weights, as the router mixes the domains it picks.
            let mix: Vec<(&crate::model::Masks, f64)> = masks.iter().map(|m| (m, 1.0)).collect();
            on(AskEvent::Reply(String::new()));
            pack::reply(model, tok, &mix, &chat, max_tokens, temperature, seed, stop, &mut |t| on(AskEvent::Reply(t.to_string())))?;
            Ok(())
        }));
    }

    pub(super) fn pack_tab(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("Domain packages");
        ui.label(
            RichText::new(
                "A package is a small update to every weight matrix of a shared chat model (LoRA), trained on one domain's \
                 conversations while the model stays frozen. Users download the model once, then only the packages they need, \
                 and several packages can answer together: their next-token predictions are mixed by weight.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), "Running on the CPU: training will be very slow. Restart the GUI with --gpu.");
        }
        ui.add_space(10.0);
        self.pack_train_section(ui);
        ui.add_space(12.0);
        ui.separator();
        self.pack_list_section(ui);
        ui.add_space(12.0);
        ui.separator();
        self.pack_chat_section(ui);
        ui.add_space(12.0);
        ui.separator();
        self.pack_ask_section(ui);
    }

    fn pack_ask_section(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("4. Ask a question").strong());
        ui.label(
            RichText::new(
                "As users would: the conversation's questions are embedded here and only the vectors go to the package server, which \
                 says which packages they need; any not \
                 downloaded yet are fetched into packs-cache/, and the base model answers with them. Run a server here with \
                 `activation-profiler serve` (after `pack-publish`), or use the deployed one.",
            )
            .small()
            .weak(),
        );
        let running = self.pack.ask_job.is_some();
        let p = &mut self.pack;
        ui.horizontal(|ui| {
            ui.label("Server");
            ui.add_enabled(!running, egui::TextEdit::singleline(&mut p.server).desired_width(360.0));
            if ui.add_enabled(!running && !p.ask.is_empty(), egui::Button::new("New conversation")).clicked() {
                p.ask.clear();
                p.ask_error = None;
            }
        });
        ui.add_space(4.0);
        for t in &p.ask {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(&t.user).strong());
                ui.label(RichText::new(&t.route).small().weak());
                ui.add_space(2.0);
                ui.label(&t.reply);
            });
        }
        let mut ask = false;
        ui.horizontal(|ui| {
            let r = ui.add_enabled(!running, egui::TextEdit::singleline(&mut p.question).hint_text(if p.ask.is_empty() { "Ask a question" } else { "Ask a follow-up" }).desired_width(ui.available_width() - 90.0));
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if let Some(j) = &p.ask_job {
                if ui.button("Stop").clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else if (ui.add_enabled(!p.question.trim().is_empty(), egui::Button::new(RichText::new("Ask").strong())).clicked() || enter) && !p.question.trim().is_empty() {
                ask = true;
            }
        });
        ui.label(RichText::new("Temperature and length are the Chat section's.").small().weak());
        if let Some(e) = &p.ask_error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        if ask {
            self.start_ask(ui.ctx());
        }
    }

    fn pack_train_section(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("1. Train a package").strong());
        let running = self.pack.job.is_some();
        let p = &mut self.pack;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("pack-settings").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Base model");
                ui.add(egui::TextEdit::singleline(&mut p.base).desired_width(320.0))
                    .on_hover_text("Every package belongs to one base model: it can't be used with any other.");
                ui.end_row();
                ui.label("Domain");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("pack-domain").selected_text(if p.data.is_empty() { "(none found)" } else { &p.data }).width(220.0).show_ui(ui, |ui| {
                        for d in p.domains.clone() {
                            ui.selectable_value(&mut p.data, d.clone(), d);
                        }
                    });
                    if ui.small_button("⟳").on_hover_text("Look for domain folders again").clicked() {
                        p.domains = domain_folders();
                    }
                });
                ui.end_row();
                ui.label("");
                ui.label(RichText::new("A folder with train.jsonl and eval.jsonl of conversations, as scripts/fetch_domains.py writes.").small().weak());
                ui.end_row();
                ui.label("Size");
                ui.horizontal(|ui| {
                    for (name, r) in TIERS {
                        ui.selectable_value(&mut p.rank, r, name);
                    }
                    ui.add(egui::Slider::new(&mut p.rank, 1..=64).logarithmic(true).text("rank"));
                    let params = p.rank as f64 * 0.5427;
                    ui.label(RichText::new(format!("≈ {params:.1}M parameters, {:.1} MB at 4 bits", params * 0.5625)).weak());
                });
                ui.end_row();
                ui.label("Steps");
                ui.add(egui::Slider::new(&mut p.steps, 100..=20_000).logarithmic(true))
                    .on_hover_text("One 512-token window of conversations per step; about 10 steps a second on an RTX 4090.");
                ui.end_row();
                ui.label("Learning rate");
                ui.add(egui::Slider::new(&mut p.lr, 1e-5..=2e-3).logarithmic(true));
                ui.end_row();
                ui.label("Saves to");
                ui.label(RichText::new(p.out()).monospace());
                ui.end_row();
            });
        });
        ui.horizontal(|ui| {
            if let Some(j) = &self.pack.job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop (keeps the best so far)" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let ready = !self.pack.data.is_empty() && !self.pack.base.trim().is_empty();
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Train").strong())).clicked() {
                    self.start_pack_training(ui.ctx());
                }
            }
            ui.label(&self.pack.status);
        });
        if let Some(e) = &self.pack.error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        if running || !self.pack.run.loss.is_empty() {
            ui.add_space(6.0);
            train_chart(ui, &self.pack.run);
        }
    }

    fn pack_list_section(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("2. Packages in {PACKS_DIR}/")).strong());
            if ui.small_button("⟳").on_hover_text("Look for packages again").clicked() {
                self.pack.packs = PackUi::scan();
            }
        });
        if self.pack.packs.is_empty() {
            ui.label(RichText::new("None yet: train one above.").small().weak());
            return;
        }
        ui.label(RichText::new("Perplexity of the assistant's replies on held-out conversations of the package's own domain (lower is better).").small().weak());
        egui::Grid::new("pack-list").striped(true).num_columns(7).spacing([16.0, 4.0]).show(ui, |ui| {
            for h in ["Package", "Domain", "Rank", "Parameters", "4-bit", "Base → with package", "Change"] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for (dir, info, _, _) in &self.pack.packs {
                ui.label(dir.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
                ui.label(&info.domain);
                ui.label(info.rank.to_string());
                ui.label(format!("{:.2}M", info.params as f64 / 1e6));
                ui.label(format!("{:.2} MB", info.bytes_4bit as f64 / 1e6));
                ui.label(format!("{:.2} → {:.2}", info.base_ppl, info.ppl));
                ui.label(RichText::new(format!("{:+.1}%", 100.0 * (info.ppl / info.base_ppl - 1.0))).strong());
                ui.end_row();
            }
        });
    }

    fn pack_chat_section(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("3. Chat").strong());
        ui.label(
            RichText::new(
                "Let the router pick packages from the question, or tick packages to mix and set their weights; the reply on the right uses \
                 them, the one on the left the base model alone, with the same random seed.",
            )
                .small()
                .weak(),
        );
        let running = self.pack.chat_job.is_some();
        let p = &mut self.pack;
        ui.add_enabled_ui(!running, |ui| {
            let have_router = router::Router::exists(std::path::Path::new(PACKS_DIR));
            ui.add_enabled_ui(have_router, |ui| {
                ui.checkbox(&mut p.auto, "Pick packages automatically").on_hover_text(if have_router {
                    "Embeds the question and sends it to the domains whose training questions it is closest to, or to none."
                } else {
                    "No router yet: run `route-build` (it writes packs/router.json)."
                });
            });
            if !have_router {
                p.auto = false;
            }
            ui.add_enabled_ui(!p.auto, |ui| ui.horizontal_wrapped(|ui| {
                for (dir, info, on, w) in &mut p.packs {
                    let name = dir.file_name().map_or(info.domain.clone(), |n| n.to_string_lossy().into_owned());
                    ui.checkbox(on, name);
                    if *on {
                        ui.add(egui::DragValue::new(w).range(0.0..=1.0).speed(0.01).prefix("weight "));
                    }
                    ui.add_space(8.0);
                }
            }));
            ui.add(egui::TextEdit::multiline(&mut p.message).desired_rows(3).desired_width(f32::INFINITY));
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut p.temperature, 0.0..=1.5).text("temperature"));
                ui.add(egui::Slider::new(&mut p.max_tokens, 20..=1000).logarithmic(true).text("tokens at most"));
            });
        });
        ui.horizontal(|ui| {
            if let Some(j) = &self.pack.chat_job {
                if ui.button("Stop").clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else if ui.add_enabled(!self.pack.message.trim().is_empty(), egui::Button::new(RichText::new("Ask").strong())).clicked() {
                self.start_chat(ui.ctx());
            }
        });
        if let Some(e) = &self.pack.chat_error {
            ui.colored_label(Color32::from_rgb(0xe3, 0x49, 0x48), e);
        }
        let p = &self.pack;
        if !p.routed.is_empty() {
            ui.label(RichText::new(&p.routed).small());
        }
        let mixed: Vec<String> = p.packs.iter().filter(|x| x.2 && x.3 > 0.0).map(|x| format!("{} ×{:.2}", x.1.domain, x.3)).collect();
        ui.columns(2, |cols| {
            cols[0].label(RichText::new("Base model").strong());
            cols[0].label(&p.replies[0]);
            let right = if p.auto {
                "With the router's packages".to_string()
            } else if mixed.is_empty() { "With packages (tick some above)".to_string() } else { format!("With {}", mixed.join(" + ")) };
            cols[1].label(RichText::new(right).strong());
            cols[1].label(&p.replies[1]);
        });
    }
}
