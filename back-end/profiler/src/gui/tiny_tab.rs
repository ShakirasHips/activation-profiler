//! The Tiny tab: distill the teacher into tiny next-word predictors (with plain training and a trigram model of
//! the same size for comparison) while it writes the training text from starting phrases, and try the results
//! as you type. A fixed corpus can be written first instead, for repeatable experiments.

use super::*;
use crate::tiny;
use anyhow::Context as _;

/// Settings, progress and results of the Tiny tab.
pub(super) struct TinyUi {
    // Corpus.
    seeds: String,
    corpus_out: String,
    corpus_tokens: usize,
    corpus_job: Option<Job<(String, f32), usize>>,
    corpus_status: String,
    corpus_frac: f32,
    corpus_result: Option<std::result::Result<String, String>>,
    // Distillation.
    /// The teacher writes the training text from starting phrases (`seeds`) while training; otherwise the
    /// ticked files in `train` are used.
    online: bool,
    train: Vec<String>,
    /// Real text mixed into every batch (`real_share` of it), when `real_on`.
    real_on: bool,
    real: String,
    real_share: f64,
    eval: String,
    vocab: usize,
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    intermediate: usize,
    steps: usize,
    batch: usize,
    lr: f64,
    /// Students to train side by side: distillation weights, each optionally `/` an on-policy share.
    students: String,
    out: String,
    /// A saved student's folder to continue training (empty: start from scratch), and its config as last read
    /// (for the size line) with the text it was read for.
    init: String,
    init_read: Option<(String, std::result::Result<(crate::model::Config, Option<tiny::HashSpec>), String>)>,
    words: usize,
    job: Option<Job<tiny::Event, tiny::Outcome>>,
    status: String,
    frac: f32,
    /// One chart per student.
    runs: Vec<(tiny::StudentSpec, TrainRun)>,
    outcome: Option<tiny::Outcome>,
    error: Option<String>,
    // Trying a student.
    /// The folder to try students from: a student's own folder, or one holding students (like `tiny`).
    try_dir: String,
    /// Folders in the working directory that hold students, for picking.
    try_folders: Vec<String>,
    /// The students in `try_dir`, and the `try_dir` they were found for.
    try_found: Vec<PathBuf>,
    try_scanned: Option<String>,
    try_student: Option<PathBuf>,
    try_text: String,
    try_error: Option<String>,
    /// The loaded student: its folder, the model (CPU), its teacher and the teacher's tokenizer,
    /// teacher→student id table and word tokens.
    student: Option<(PathBuf, Model, String, Tokenizer, Vec<u32>, tiny::WordTokens)>,
    suggestions: Vec<String>,
    /// (text, student) the suggestions are for.
    sugg_key: Option<(String, PathBuf)>,
}

impl TinyUi {
    pub(super) fn new(files: &[String]) -> Self {
        let pick = |want: &str| files.iter().find(|f| f.ends_with(want)).cloned();
        let corpus = "data/tiny_corpus.txt".to_string();
        let mut train = vec![corpus.clone()];
        train.extend(pick("prose_calib.txt"));
        let online = true;
        Self {
            // General text and keyboard-style text together (data/mixed_seeds.txt, see docs/tiny.md), else general text.
            seeds: pick("mixed_seeds.txt").or_else(|| pick("general_seeds.txt")).or_else(|| pick("prose_calib.txt")).unwrap_or_default(),
            corpus_out: corpus,
            corpus_tokens: 1_500_000,
            corpus_job: None,
            corpus_status: String::new(),
            corpus_frac: 0.0,
            corpus_result: None,
            online,
            train,
            real_on: std::path::Path::new("data/real_train.txt").exists(),
            real: "data/real_train.txt".into(),
            real_share: 0.5,
            eval: pick("general_eval.txt").or_else(|| pick("prose_eval.txt")).unwrap_or_default(),
            // The best 5MB next-word guesser so far: hashed embeddings, a 24,576-token vocabulary, 4-bit layers
            // and 9 layers at width 256 (level with 26 at 160 on accuracy, and faster), here trained with Muon.
            // It continues piccolo-3's 100,000-step run (`tiny-h256`) from just before its decay, at the same lr,
            // so nothing of the decay has to be undone first. Running
            // each layer twice (`x2`) made suggestions twice as slow without being more accurate. The student
            // sets its own width and layer count.
            vocab: 24576,
            layers: 10,
            hidden: 160,
            heads: 5,
            kv_heads: 1,
            intermediate: 448,
            steps: 100_000,
            // A 4-bit student plus the 1.7B teacher doesn't fit 24 GB at batch 32 with this vocabulary.
            batch: 16,
            lr: 1.5e-3,
            students: "1:hash:h256:L9:q4:muon".into(),
            out: "runs/tiny/tiny-h256-v2".into(),
            init: Some("runs/tiny/tiny-h256/alpha-1-hash-L9-h256-q4-muon-stable")
                .filter(|p| std::path::Path::new(p).exists())
                .unwrap_or_default()
                .into(),
            init_read: None,
            words: 5000,
            job: None,
            status: String::new(),
            frac: 0.0,
            runs: Vec::new(),
            outcome: None,
            error: None,
            try_dir: "runs/tiny/tiny".into(),
            try_folders: tiny::student_folders(std::path::Path::new("runs/tiny")),
            try_found: Vec::new(),
            try_scanned: None,
            try_student: None,
            try_text: "I'll see you at the ".into(),
            try_error: None,
            student: None,
            suggestions: Vec::new(),
            sugg_key: None,
        }
    }

    pub(super) fn busy(&self) -> bool {
        self.corpus_job.is_some() || self.job.is_some()
    }

    fn settings(&self, common: Common) -> tiny::Settings {
        let source = if self.online {
            tiny::Source::Online { seeds: self.seeds.clone().into(), fresh: 128, every: 16, buffer: 8192, warmup: 1024 }
        } else {
            tiny::Source::Files(self.train.iter().map(PathBuf::from).collect())
        };
        tiny::Settings {
            common,
            source,
            eval: self.eval.clone().into(),
            vocab: self.vocab,
            layers: self.layers,
            hidden: self.hidden,
            heads: self.heads,
            kv_heads: self.kv_heads,
            intermediate: self.intermediate,
            steps: self.steps,
            batch: self.batch,
            lr: self.lr,
            students: tiny::parse_students(&self.students),
            hash_buckets: 4096,
            hash_own: 1024,
            ngram_buckets: 8192,
            lexicon: 32768,
            word_weight: 1.0,
            prefix_buckets: 4096,
            // No long-context finish: on the x2 student, 5,000 steps at 512 tokens never beat the checkpoint from
            // before them (`tiny --long-steps` still has it).
            long_seq: 512,
            long_steps: 0,
            // 20 checks per run: each one also measures next-word accuracy at 5,000 places (on 1,000, differences
            // under about 1.5 points were noise), about 2 minutes per student.
            eval_every: (self.steps / 20).max(10),
            select_words: 5000,
            out: self.out.clone().into(),
            words: self.words,
            init: (!self.init.trim().is_empty()).then(|| PathBuf::from(self.init.trim())),
            real: self.real_on.then(|| PathBuf::from(&self.real)),
            real_share: self.real_share,
            // Warm up, hold steady, decay over the last fifth (saving each student before it, to continue from).
            // Continuing needs only a short warm-up.
            warmup: if self.init.trim().is_empty() { 0.05 } else { 0.01 },
            decay: 0.2,
            ema: 0.999,
        }
    }
}

fn red() -> Color32 {
    Color32::from_rgb(0xe3, 0x49, 0x48)
}

impl App {
    /// Applies progress from the Tiny tab's threads.
    pub(super) fn poll_tiny(&mut self) {
        let t = &mut self.tiny;
        if let Some(job) = &t.corpus_job {
            let mut done = None;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event((s, f)) => (t.corpus_status, t.corpus_frac) = (s, f),
                    JobMsg::Done(r) => done = Some(r),
                }
            }
            if let Some(r) = done {
                t.corpus_job = None;
                t.corpus_result = Some(r.map(|bytes| format!("Wrote {} ({:.1} MB)", t.corpus_out, bytes as f64 / 1e6)));
                // Make the new file pickable everywhere.
                if !self.train.files.contains(&t.corpus_out) {
                    self.train.files.push(t.corpus_out.clone());
                    self.train.files.sort();
                }
            }
        }
        if let Some(job) = &t.job {
            let mut done = None;
            for m in job.rx.try_iter() {
                match m {
                    JobMsg::Event(tiny::Event::Status(s, f)) => (t.status, t.frac) = (s, f),
                    JobMsg::Event(tiny::Event::Started { students, params }) => {
                        t.runs = students
                            .into_iter()
                            .map(|spec| (spec, TrainRun { status: format!("{:.2}M params", params as f64 / 1e6), ..Default::default() }))
                            .collect();
                    }
                    JobMsg::Event(tiny::Event::Step { student, step, loss }) => {
                        if let Some((_, run)) = t.runs.get_mut(student) {
                            run.loss.push((step, loss));
                            run.steps = run.steps.max(step);
                        }
                    }
                    JobMsg::Event(tiny::Event::Eval { student, step, ppl, saved, .. }) => {
                        if let Some((_, run)) = t.runs.get_mut(student) {
                            run.evals.push((step, ppl, saved));
                        }
                    }
                    JobMsg::Done(r) => done = Some(r),
                }
            }
            if let Some(r) = done {
                t.job = None;
                match r {
                    Ok(o) => {
                        t.status = "Finished".into();
                        t.frac = 1.0;
                        // Try the students just trained.
                        t.try_student = o.students.last().map(|s| PathBuf::from(&t.out).join(s.dir_name()));
                        t.outcome = Some(o);
                        t.try_dir = t.out.clone();
                        t.try_folders = tiny::student_folders(std::path::Path::new("runs/tiny"));
                        (t.try_scanned, t.student, t.sugg_key) = (None, None, None);
                    }
                    Err(e) => {
                        t.status = "Failed".into();
                        t.error = Some(e);
                    }
                }
            }
        }
    }

    fn start_corpus(&mut self, ctx: &egui::Context) {
        let t = &self.tiny;
        let settings = tiny::CorpusSettings {
            common: self.job_common(),
            seeds: t.seeds.clone().into(),
            out: t.corpus_out.clone().into(),
            tokens: t.corpus_tokens,
            batch: 64,
            len: 256,
            seed_len: 24,
        };
        self.tiny.corpus_job = Some(Job::spawn(ctx, move |stop, on| tiny::generate(&settings, stop, |s, f| on((s, f)))));
        (self.tiny.corpus_status, self.tiny.corpus_frac, self.tiny.corpus_result) = ("Starting".into(), 0.0, None);
    }

    fn start_tiny(&mut self, ctx: &egui::Context) {
        let settings = self.tiny.settings(self.job_common());
        self.tiny.job = Some(Job::spawn(ctx, move |stop, on| tiny::run(&settings, stop, on)));
        let t = &mut self.tiny;
        (t.status, t.frac, t.error) = ("Starting".into(), 0.0, None);
        t.runs.clear();
    }

    pub(super) fn tiny_tab(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("Tiny next-word predictor");
        ui.label(
            RichText::new(
                "Distills the loaded model (the teacher) into tiny Llamas of up to 5MB at int8 that suggest the next word. \
                 They keep the teacher's tokenizer but only its most frequent tokens (the rest become UNK), and learn from the \
                 teacher's full next-token predictions. No training text is needed: the teacher writes it as they train, \
                 continuing random starting phrases, so every step sees fresh text.",
            )
            .weak(),
        );
        if !self.model.device.is_cuda() {
            ui.colored_label(red(), "Running on the CPU: both steps need the teacher and will be very slow. Restart the GUI with --gpu.");
        }
        ui.add_space(10.0);
        self.distill_section(ui);
        ui.add_space(12.0);
        ui.separator();
        self.try_section(ui);
        ui.add_space(12.0);
        ui.separator();
        egui::CollapsingHeader::new("Optional: write a fixed corpus first")
            .default_open(self.tiny.corpus_job.is_some())
            .show(ui, |ui| self.corpus_section(ui));
    }

    fn corpus_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Not needed for training. A fixed corpus makes runs repeatable and can be reused: the teacher continues random \
                 snippets of real text, each at its own temperature (0.6 to 1.0), about 10,000 tokens a second on an RTX 4090. \
                 Then pick \"Fixed files\" above. Seed from your calibration text, never from the held-out text.",
            )
            .small()
            .weak(),
        );
        let running = self.tiny.corpus_job.is_some();
        let files = self.train.files.clone();
        let t = &mut self.tiny;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("tiny-corpus").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Seed text");
                file_pick(ui, "tiny-seeds", &mut t.seeds, &files, false);
                ui.end_row();
                ui.label("Write to");
                ui.add(egui::TextEdit::singleline(&mut t.corpus_out).desired_width(260.0));
                ui.end_row();
                ui.label("Amount");
                ui.add(egui::Slider::new(&mut t.corpus_tokens, 50_000..=5_000_000).logarithmic(true).suffix(" tokens"))
                    .on_hover_text("About 4 bytes of text per token");
                ui.end_row();
            });
        });
        ui.horizontal(|ui| {
            if let Some(j) = &self.tiny.corpus_job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop (keeps what's written)" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let ready = !self.tiny.seeds.is_empty() && !self.tiny.corpus_out.trim().is_empty();
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Generate").strong())).clicked() {
                    self.start_corpus(ui.ctx());
                }
            }
            let t = &self.tiny;
            if running {
                ui.label(&t.corpus_status);
            }
            if std::path::Path::new(&t.corpus_out).exists() && !running {
                let mb = std::fs::metadata(&t.corpus_out).map_or(0.0, |m| m.len() as f64 / 1e6);
                ui.label(RichText::new(format!("{} exists ({mb:.1} MB)", t.corpus_out)).weak());
            }
        });
        let t = &self.tiny;
        if running {
            ui.add(egui::ProgressBar::new(t.corpus_frac).desired_height(6.0));
        }
        match &t.corpus_result {
            Some(Ok(s)) => {
                ui.label(RichText::new(s).strong());
            }
            Some(Err(e)) => {
                ui.colored_label(red(), e);
            }
            None => {}
        }
    }

    fn distill_section(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("1. Distill").strong());
        let running = self.tiny.job.is_some();
        let mut files = self.train.files.clone();
        if !files.contains(&self.tiny.corpus_out) {
            files.push(self.tiny.corpus_out.clone());
        }
        let t = &mut self.tiny;
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("tiny-settings").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Training text");
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut t.online, true, "The teacher writes it while training, from starting phrases in")
                            .on_hover_text("128 new samples every 16 steps into a buffer of the latest 8,192; 1,024 are written before training starts.");
                        ui.add_enabled_ui(t.online, |ui| file_pick(ui, "tiny-seeds-online", &mut t.seeds, &files, false));
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.radio_value(&mut t.online, false, "Fixed files:");
                        ui.add_enabled_ui(!t.online, |ui| {
                            for f in &files {
                                let mut on = t.train.contains(f);
                                let exists = std::path::Path::new(f).exists();
                                let name = if exists { f.clone() } else { format!("{f} (not written yet)") };
                                if ui.checkbox(&mut on, name).changed() {
                                    if on {
                                        t.train.push(f.clone());
                                    } else {
                                        t.train.retain(|x| x != f);
                                    }
                                }
                            }
                        });
                    });
                });
                ui.end_row();
                ui.label("Real text").on_hover_text(
                    "Windows of real writing in every batch, with the teacher's predictions on them (from scripts/fetch_real.py). \
                     The teacher writes that much less.",
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut t.real_on, "Mix in");
                    ui.add_enabled_ui(t.real_on, |ui| {
                        file_pick(ui, "tiny-real", &mut t.real, &files, false);
                        ui.add(egui::Slider::new(&mut t.real_share, 0.1..=1.0).text("of each batch"));
                    });
                });
                ui.end_row();
                ui.label("Held-out text").on_hover_text("The first half picks each student's best checkpoint, the second half is reported.");
                file_pick(ui, "tiny-eval", &mut t.eval, &files, false);
                ui.end_row();
                ui.label("Vocabulary");
                ui.add(egui::Slider::new(&mut t.vocab, 512..=32768).logarithmic(true).suffix(" tokens"));
                ui.end_row();
                ui.label("Shape");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut t.layers).range(1..=32).prefix("layers "));
                    ui.add(egui::DragValue::new(&mut t.hidden).range(16..=512).speed(4).prefix("hidden "));
                    ui.add(egui::DragValue::new(&mut t.heads).range(1..=16).prefix("heads "));
                    ui.add(egui::DragValue::new(&mut t.kv_heads).range(1..=16).prefix("kv heads "));
                    ui.add(egui::DragValue::new(&mut t.intermediate).range(16..=2048).speed(4).prefix("FFN "));
                });
                ui.end_row();
                ui.label("Training");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut t.steps).range(50..=500_000).speed(100).prefix("steps "));
                    ui.add(egui::DragValue::new(&mut t.batch).range(1..=128).prefix("batch "));
                    ui.add(egui::Slider::new(&mut t.lr, 1e-4..=1e-2).logarithmic(true).text("lr").custom_formatter(|v, _| format!("{v:.1e}")));
                });
                ui.end_row();
                ui.label("Students").on_hover_text(
                    "Trained side by side on the same batches. Each entry is a distillation weight: 0 is plain next-token training, \
                     1 learns only from the teacher's predictions, in between mixes the two. Add /share to have the student also \
                     write that share of each batch itself and learn from the teacher's predictions on its own text, e.g. 1/0.25. \
                     Options after : change one student's shape: hash builds its embeddings from the tokens' spelling, L<n> \
                     gives it n layers, x<n> runs each layer n times in a row (more depth, same size), s<n> gives it an \
                     addressable stream of n slots that each block reads from and writes to by content, words adds a word head \
                     that scores whole words and reads the half-typed word (needs hash), gate puts a sigmoid gate on each \
                     attention head's output, ng adds hashed bigram and trigram input embeddings (8,192 rows), muon trains the \
                     layers' matrices with Muon instead of AdamW, e.g. 1:hash:L5:x2:words, 1:hash:L5:s4, 1:hash:L14:gate:muon.",
                );
                ui.add(egui::TextEdit::singleline(&mut t.students).desired_width(160.0));
                ui.end_row();
                ui.label("Save students in");
                ui.add(egui::TextEdit::singleline(&mut t.out).desired_width(160.0));
                ui.end_row();
                ui.label("Continue from").on_hover_text(
                    "A saved student's folder, e.g. tiny-l14/alpha-1-hash-L14, to train it further; empty starts from scratch. \
                     The student keeps its shape and vocabulary (the shape and vocabulary settings are ignored), is checked as \
                     loaded first and is only replaced by a checkpoint that beats it. Training warms up to lr again, so use about \
                     a third of the first run's.",
                );
                ui.add(egui::TextEdit::singleline(&mut t.init).hint_text("start from scratch").desired_width(160.0));
                ui.end_row();
            });
        });

        // The size the settings give (or the student to continue has), against the budget.
        let t = &mut self.tiny;
        let init = t.init.trim().to_string();
        if !init.is_empty() && t.init_read.as_ref().is_none_or(|(p, _)| *p != init) {
            t.init_read = Some((init.clone(), tiny::Init::read(std::path::Path::new(&init)).map(|i| (i.cfg, i.hash)).map_err(|e| format!("{e:#}"))));
        }
        let t = &self.tiny;
        let init_cfg = t.init_read.as_ref().filter(|_| !init.is_empty()).map(|(_, r)| r.clone());
        let shape_ok = init_cfg.is_some() || t.hidden % t.heads == 0 && t.heads % t.kv_heads == 0 && (t.hidden / t.heads) % 2 == 0;
        let (params, bytes) = match &init_cfg {
            Some(Ok((c, hash))) => tiny::student_size(c, *hash),
            _ => {
                // The first student's shape: `h` and `L` override the settings.
                let s = t.settings(self.job_common());
                let base = tiny::student_config(&s, t.vocab);
                let cfg = s.students.first().and_then(|spec| tiny::spec_config(&base, spec, s.hidden / s.heads, s.ngram_buckets).ok()).unwrap_or(base);
                (cfg.total_params(), tiny::stored_bytes(&cfg))
            }
        };
        let size = format!("{:.2}M params, {:.0} KB at int8", params as f64 / 1e6, bytes as f64 / 1e3);
        if let Some(Err(e)) = &init_cfg {
            ui.colored_label(red(), format!("Can't continue from {init}: {e}"));
        } else if !shape_ok {
            ui.colored_label(red(), "Heads must divide hidden (into an even head size), and kv heads must divide heads.");
        } else if bytes > tiny::BUDGET {
            ui.colored_label(red(), format!("{size}: over the {}MB budget", tiny::BUDGET / 1_000_000));
        } else {
            ui.label(RichText::new(size).color(ADDED_COLOR));
        }
        let missing: Vec<String> = if t.online { Vec::new() } else { t.train.iter().filter(|f| !std::path::Path::new(f).exists()).cloned().collect() };
        if !missing.is_empty() && !running {
            ui.colored_label(red(), format!("Not written yet: {}. Write it below or untick it.", missing.join(", ")));
        }
        let students = tiny::parse_students(&t.students);
        ui.horizontal(|ui| {
            if let Some(j) = &self.tiny.job {
                let stopping = j.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked() {
                    j.stop.store(true, Ordering::Relaxed);
                }
            } else {
                let t = &self.tiny;
                let text_ok = if t.online { !t.seeds.is_empty() } else { !t.train.is_empty() };
                let ready = shape_ok && !matches!(init_cfg, Some(Err(_))) && missing.is_empty() && text_ok && !t.eval.is_empty() && !students.is_empty();
                let label = format!("Train {} student{}", students.len(), if students.len() == 1 { "" } else { "s" });
                if ui.add_enabled(ready, egui::Button::new(RichText::new(label).strong())).clicked() {
                    self.start_tiny(ui.ctx());
                }
            }
            ui.label(&self.tiny.status);
        });
        let t = &self.tiny;
        if running {
            ui.add(egui::ProgressBar::new(t.frac).desired_height(6.0));
        }
        if let Some(e) = &t.error {
            ui.colored_label(red(), e);
        }
        for (i, (spec, run)) in t.runs.iter().enumerate() {
            egui::CollapsingHeader::new(format!("Student {}: {} ({})", i + 1, spec.name(), run.status))
                .id_salt(("tiny-run", i))
                .default_open(true)
                .show(ui, |ui| train_chart(ui, run));
        }
        if let Some(o) = &t.outcome {
            ui.add_space(8.0);
            ui.label(RichText::new("Results on the held-out test half").strong());
            ui.label(
                RichText::new(format!(
                    "Vocabulary {} tokens, covering {:.1}% of training and {:.1}% of test tokens. {:.2}M training tokens. Next-word accuracy on {} places \
                     in the test text. Perplexity and token accuracy are over the student vocabulary (UNK counts as a token), so the teacher has none. \
                     Took {:.1} minutes.",
                    o.vocab,
                    100.0 * o.coverage.0,
                    100.0 * o.coverage.1,
                    o.corpus_tokens as f64 / 1e6,
                    o.word_cases,
                    o.seconds / 60.0
                ))
                .small()
                .weak(),
            );
            egui::Grid::new("tiny-results").num_columns(9).striped(true).spacing([16.0, 6.0]).show(ui, |ui| {
                for h in ["variant", "params", "size", "perplexity", "token top-1", "token top-3", "word top-1", "word top-3", "ms/token (CPU)"] {
                    ui.label(RichText::new(h).small().weak());
                }
                ui.end_row();
                for r in &o.rows {
                    let size = if r.bytes >= 10_000_000 { format!("{:.0} MB", r.bytes as f64 / 1e6) } else { format!("{:.0} KB", r.bytes as f64 / 1e3) };
                    ui.label(&r.name);
                    ui.monospace(if r.params == 0 { "-".into() } else { format!("{:.2}M", r.params as f64 / 1e6) });
                    ui.monospace(size);
                    match r.tokens {
                        Some(tm) => {
                            ui.monospace(format!("{:.2}", tm.ppl));
                            ui.monospace(format!("{:.1}%", 100.0 * tm.top1));
                            ui.monospace(format!("{:.1}%", 100.0 * tm.top3));
                        }
                        None => {
                            for _ in 0..3 {
                                ui.monospace("-");
                            }
                        }
                    }
                    ui.monospace(RichText::new(format!("{:.1}%", 100.0 * r.word_top1)).strong());
                    ui.monospace(RichText::new(format!("{:.1}%", 100.0 * r.word_top3)).strong());
                    ui.monospace(r.ms_per_token.map_or("-".into(), |m| format!("{m:.2}")));
                    ui.end_row();
                }
            });
        }
    }

    /// Next-word suggestions from a saved student as you type.
    fn try_section(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("2. Try a student").strong());
        let t = &mut self.tiny;
        ui.horizontal(|ui| {
            ui.label("Students in");
            file_pick(ui, "tiny-try-dir", &mut t.try_dir, &t.try_folders, false);
            if ui.button("Refresh").on_hover_text("Look for saved students again").clicked() {
                t.try_folders = tiny::student_folders(std::path::Path::new("runs/tiny"));
                t.try_scanned = None;
            }
        });
        if t.try_scanned.as_ref() != Some(&t.try_dir) {
            t.try_found = tiny::find_students(std::path::Path::new(t.try_dir.trim()));
            t.try_scanned = Some(t.try_dir.clone());
            if t.try_student.as_ref().is_none_or(|s| !t.try_found.contains(s)) {
                t.try_student = t.try_found.last().cloned();
            }
        }
        if t.try_found.is_empty() {
            ui.label(RichText::new(format!("No saved students in {}. Train some above, or pick the folder they were saved in.", t.try_dir)).weak());
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for p in &t.try_found {
                let name = p.file_name().map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy()).into_owned();
                ui.selectable_value(&mut t.try_student, Some(p.clone()), name).on_hover_text(p.display().to_string());
            }
        });
        ui.add(egui::TextEdit::singleline(&mut t.try_text).desired_width(ui.available_width().min(640.0)).hint_text("Type some text"));
        let Some(path) = t.try_student.clone() else { return };
        let key = (t.try_text.clone(), path.clone());
        if t.sugg_key.as_ref() != Some(&key) {
            match self.suggest(&path) {
                Ok(s) => (self.tiny.suggestions, self.tiny.try_error) = (s, None),
                Err(e) => (self.tiny.suggestions, self.tiny.try_error) = (Vec::new(), Some(format!("{e:#}"))),
            }
            self.tiny.sugg_key = Some(key);
        }
        let t = &self.tiny;
        if let Some(e) = &t.try_error {
            ui.colored_label(red(), e);
        }
        if let Some((_, _, teacher, ..)) = &t.student {
            ui.label(RichText::new(format!("Distilled from {teacher}; reads text with its tokenizer.")).small().weak());
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(if tiny::split_typed(&t.try_text).1.is_empty() { "Next word:" } else { "Completing the word:" }).weak());
            if t.suggestions.is_empty() {
                ui.label(RichText::new("(none)").weak());
            }
            for s in &t.suggestions {
                ui.label(RichText::new(s).monospace().strong().background_color(ui.visuals().faint_bg_color));
            }
        });
        ui.label(
            RichText::new("End with a space for the next word; end in a half-typed word and suggestions complete it. Runs the f32 student on the CPU.")
                .small()
                .weak(),
        );
    }

    /// Top-3 words for the try-it text from the student saved in `dir`, loading it from disk if needed.
    fn suggest(&mut self, dir: &std::path::Path) -> Result<Vec<String>> {
        if self.tiny.student.as_ref().is_none_or(|s| s.0 != dir) {
            self.tiny.student = None;
            let (model, vocab) = tiny::load_student(dir, &candle_core::Device::Cpu).with_context(|| format!("loading {}", dir.display()))?;
            let (teacher, tok) = crate::student_teacher(dir, &vocab)?;
            let table = vocab.table(tok.get_vocab_size(true));
            let wt = tiny::WordTokens::new(&tok, vocab.len(), |i| (i > 0).then(|| vocab.teacher_ids[i]));
            self.tiny.student = Some((dir.to_path_buf(), model, teacher, tok, table, wt));
        }
        let (_, model, _, tok, table, wt) = self.tiny.student.as_ref().unwrap();
        let (context, prefix) = tiny::split_typed(&self.tiny.try_text);
        let ids: Vec<u32> = tok.encode(context, false).map_err(anyhow::Error::msg)?.get_ids().iter().map(|&t| table.get(t as usize).copied().unwrap_or(0)).collect();
        let ids = if ids.is_empty() { vec![0] } else { ids };
        let ctx = &ids[ids.len().saturating_sub(250)..];
        let none = Masks::none(model.cfg.num_hidden_layers);
        let fwd = |x: &Tensor| model.forward(x, &none, None);
        tiny::predict_words(&fwd, &candle_core::Device::Cpu, ctx, wt, prefix, 3, 8, 4)
    }
}
