mod attn;
mod bench;
mod chat_web;
mod depth;
mod dictcode;
mod distill_chat;
mod export;
mod factmem;
mod gui;
mod heal;
mod judge;
mod linearize;
mod merge;
mod memory;
mod metrics;
mod model;
mod muon;
#[cfg(feature = "cuda")]
mod pack;
mod paging;
mod router;
mod search;
mod serve;
mod chat_serve;
mod sparsity;
mod tiny;
mod train;
mod trigram;
mod web;
mod writer;
mod packtest;
mod deltamem;
mod maker;
mod retrieve;
mod dpo;
mod dry;
mod hybrid;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use model::{Config, LayerStats, Masks, Model};

/// The mascot, at the top of `--help`.
const DUCK: &str = r"
      __
    <(o )___
     ( ._> /
      `---'";

#[derive(Parser)]
#[command(about = "Profile which neurons, heads and layers of an LLM actually fire on your data, then prune them")]
#[command(before_help = DUCK)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Let the GPU page memory to system RAM: every GPU allocation is CUDA managed memory, so a run that needs more
    /// than the GPU holds slows down instead of running out of memory (Linux, CUDA 13). Works with every command
    /// that uses the GPU, the GUI included.
    #[arg(long, global = true)]
    gpu_paging: bool,
}

/// Set from `--gpu-paging` before any GPU is opened.
static GPU_PAGING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Subcommand)]
enum Cmd {
    /// Run calibration text through the model and record activation statistics.
    Profile(ProfileArgs),
    /// Prune using a saved profile and measure the perplexity hit.
    Ablate(AblateArgs),
    /// Build an interactive heatmap (one HTML file) from one or more profiles.
    Report(ReportArgs),
    /// Open a desktop explorer: the layer stack, the weights, and how units connect through them.
    Gui(GuiArgs),
    /// Insert new layers into the model and train only them on your text; the original weights stay frozen.
    Train(TrainArgs),
    /// Merge groups of FFN neurons that fire together into one neuron each, and compare against pruning.
    Merge(MergeArgs),
    /// Fit a linear map to each layer's FFN, then replace the most linear FFNs and measure the hit.
    Linearize(LinearizeArgs),
    /// Compress attention: head pruning, head pruning with an o_proj refit, and low-rank q/k/v/o.
    Attn(AttnArgs),
    /// Test whether the layers change smoothly with depth: swap FFNs between layers, match their neurons,
    /// and replace each layer's FFN with the average of its neighbours.
    Depth(DepthArgs),
    /// Try every combination of merge, linearize and attention compression; report the best models.
    Search(SearchArgs),
    /// Compare a model saved by `search --export` with its original: size, quality and speed.
    Bench(BenchArgs),
    /// Have the teacher write a training corpus for `tiny`, continuing snippets of real text.
    TinyCorpus(TinyCorpusArgs),
    /// Distill the teacher into a tiny (~1MB at int8) Llama next-word predictor and compare it with plain
    /// training and a trigram model of the same size.
    Tiny(TinyArgs),
    /// Export a tiny student to run in a web page (front-end/guesser/): its int8 weights and tokenizer in one file, and
    /// cases the page's JavaScript is checked against.
    WebExport(WebExportArgs),
    /// Score any model (a Hugging Face one or a student) on next-word accuracy the way `web-export` scores a
    /// student: the same places in the second half of the held-out text, the same word search.
    WordScore(WordScoreArgs),
    /// Could a model be fetched in pieces? How many FFN neurons each token, passage and text needs, and the
    /// damage of keeping only those.
    Sparsity(SparsityArgs),
    /// Train a domain package: a LoRA update to every matrix of a chat model, on one domain's conversations,
    /// with the model frozen. Use --seq-len 1024 (conversations are packed whole into windows of that length).
    PackTrain(PackTrainArgs),
    /// How much a model already knows, where a reply would start, of what the reply will be: trains only the
    /// joint-embedding term's head on a frozen model and scores held-out requests; with --answers, scores candidates.
    ViewProbe(ViewProbeArgs),
    /// The frozen base's states of whole replies, written out (does a state say a program works?)
    ViewDump(ViewDumpArgs),
    /// Score packages on held-out conversations: the base, each package alone, and all of them mixed.
    PackEval(PackEvalArgs),
    /// Build the package router: centroids of each domain's user turns, embedded with a static embedding
    /// model, so a conversation can be sent to the packages it needs. Tests it on the held-out conversations.
    RouteBuild(RouteBuildArgs),
    /// Which packages a conversation needs: give its user turns, oldest first.
    Route(RouteArgs),
    /// Write what the cloud serves: the router (with its 4-bit embedder) and each domain's package at 4 bits.
    PackPublish(PackPublishArgs),
    /// Write a domain's training conversations with a bigger chat model: its replies to the first user turns of
    /// other conversations, under a system prompt (for small talk, so the package learns an assistant's replies).
    PackDistill(PackDistillArgs),
    /// Fine-tune every weight of a chat model on several domains' conversations together (e.g. data/teacher/*), as
    /// a base for packages: a Hugging Face folder that --model takes.
    BaseTrain(BaseTrainArgs),
    /// Write a base model's replies (with each domain's package, if given) to held-out questions, for `judge`.
    PackAnswer(PackAnswerArgs),
    /// Write facts ({"prompt": "... {} ...", "subject", "target"} per line) into a package's memory in one step each,
    /// with no training (see factmem.rs), and save the package.
    FactWrite(FactWriteArgs),
    /// Build a package from your own conversations, documents and facts, check it against the base model and
    /// leave it ready to upload (see maker.rs).
    MakePackage(MakePackageArgs),
    /// Train a fact writer (writer.rs): a small network that gives a fact book's key and edit for a statement in
    /// one pass, learned from the edits `fact-write` optimized.
    WriterTrain(WriterTrainArgs),
    /// Train a memory the model writes as it reads (deltamem.rs, the delta rule at one layer), on CounterFact
    /// statements read in one segment and asked in a later one.
    DeltaTrain(DeltaTrainArgs),
    /// Score a delta memory on CounterFact: each record read into a fresh memory, then asked in a later segment.
    DeltaEval(DeltaEvalArgs),
    /// Read texts into a delta memory, then answer questions in a new conversation, with and without it.
    DeltaAsk(DeltaAskArgs),
    /// The base model's restatement of each fact (with its sentence in front of it), for delta-train --rehearsals.
    DeltaRehearse(DeltaRehearseArgs),
    /// Write CounterFact's rewrites one after another into one fresh memory and score them as ROME does
    /// (efficacy, paraphrase, neighborhood), with perplexity on ordinary conversations.
    FactEval(FactEvalArgs),
    /// MMLU's subjects for each domain, with the base alone and with the domain's package, and what each package
    /// costs on MMLU in general (questions from scripts/fetch_mmlu.py).
    PackMmlu(PackMmluArgs),
    /// TruthfulQA's multiple-choice questions (does it repeat common falsehoods?), MC1 and MC2 as
    /// lm-evaluation-harness scores them, with the base alone and with each domain's package.
    PackTruthfulqa(PackTruthfulqaArgs),
    /// Write the base's and each package's greedy replies to IFEval's prompts, which have instructions a program can
    /// check; scripts/score_ifeval.py scores them with lm-evaluation-harness's checker.
    PackIfeval(PackIfevalArgs),
    /// Rate answers written by pack-answer from 1 to 10 with a bigger chat model, and compare the files.
    Judge(JudgeArgs),
    /// Does a package make the model better? Answer a test file (multiple choice, checkable answers, open writing
    /// with checks) under each setup and compare every setup with the first, item by item, with 95% intervals.
    PackTest(PackTestArgs),
    /// Have a judge model answer pack-test's rubric questions and compare two setups' replies in both orders.
    PackJudge(PackJudgeArgs),
    /// The chance a model answers each prompt of a JSONL file Yes rather than No (one forward pass, no sampling).
    YesNo(YesNoArgs),
    /// Pack a `qwen35_study.py cq` file's integer matrices as the page holds them in memory (12-bit dictionary
    /// codes), check each decodes exactly, and say the size.
    DictPack(DictPackArgs),
    /// Write the browser chat's base model (front-end/chat/chat.html) into the published site: every layer at 4 bits, the
    /// embedding at int8, the whole tokenizer, and cases front-end/chat/chat-selftest.mjs checks the page against.
    ChatExport(ChatExportArgs),
    /// Ask a question through a package server (`serve`, or the deployed router): it picks the packages,
    /// any not downloaded yet are fetched into the cache, and the base model answers with them.
    Ask(AskArgs),
    /// Serve the published site (the chat page, its model, the packages) and the router's POST /route here, as the
    /// cloud does, on http://localhost:<port>.
    Serve(ServeArgs),
    /// Serve a model (with packages, if given) as an OpenAI-style chat endpoint, POST /v1/chat/completions, on this
    /// machine: what `agent/` and any other OpenAI client talks to.
    ChatServe(ChatServeArgs),
    /// A store of passages (the teacher's answers, Wikipedia articles) embedded with the router's embedder, to give
    /// the model as notes in front of a question (`ask --notes`, pack-test's `+notes`).
    RetrieveBuild(RetrieveBuildArgs),
    /// How often a store's best passages hold a fact's answer, for its question and its paraphrase (no model).
    RetrieveEval(RetrieveEvalArgs),
    /// Train a package further on which of two of its own replies the judge preferred (DPO), from pairs that
    /// scripts/improve_data.py makes.
    PackDpo(PackDpoArgs),
}

#[derive(Args)]
struct PackDpoArgs {
    #[command(flatten)]
    common: Common,
    /// The package to start from; it is also the reference.
    #[arg(long)]
    pack: PathBuf,
    /// {"domain", "question", "chosen", "rejected"} a line.
    #[arg(long)]
    pairs: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 2000)]
    steps: usize,
    /// How far the package may move from the reference (DPO's beta).
    #[arg(long, default_value_t = 0.1)]
    beta: f64,
    #[arg(long, default_value_t = 5e-5)]
    lr: f64,
    /// Tokens a question and its reply may take; a pair with a longer one is left out (Qwen3.5 fits 512 on 24 GB).
    #[arg(long, default_value_t = 768)]
    window: usize,
    /// Qwen3.5: run each layer again in the backward pass, so a step holds one layer's intermediates (longer windows
    /// fit; a third more work).
    #[arg(long)]
    recompute: bool,
}

#[derive(Args)]
struct PackPublishArgs {
    /// Folder with router.json and the packages.
    #[arg(long, default_value = "runs/packs")]
    packs: PathBuf,
    #[arg(long, default_value = "runs/site")]
    out: PathBuf,
    /// For the packages page (packages.json): `judge`d answers of the base alone and with these packages, and
    /// `pack-mmlu`'s results for them. Left out where missing, or older than a package.
    #[arg(long, default_value = "runs/answers/360m.jsonl")]
    answers_base: PathBuf,
    #[arg(long, default_value = "runs/answers/360m-newpacks.jsonl")]
    answers_packs: PathBuf,
    #[arg(long, default_value = "runs/profiles/mmlu-360m.json")]
    mmlu: PathBuf,
    /// `scripts/score_ifeval.py --packs`'s results and `pack-truthfulqa`'s for these packages, for the publish gate.
    #[arg(long, default_value = "runs/profiles/ifeval-360m.json")]
    ifeval: PathBuf,
    #[arg(long, default_value = "runs/profiles/truthfulqa-360m.json")]
    truthfulqa: PathBuf,
    /// What the packages page shows of an evaluation (`scripts/evals_summary.py`): the fact check alone and with the
    /// packages, by domain; each package's TruthfulQA; Claude's blind verdicts. Left out if not given.
    #[arg(long)]
    evals: Option<PathBuf>,
    /// Publish packages that don't make the model better too (see `judge::rejection`).
    #[arg(long)]
    allow_worse: bool,
    /// Another of the site's models' own packages, as MODEL=FOLDER (MODEL its Hugging Face name, as base.json's
    /// `others` give it; e.g. Qwen/Qwen3.5-2B=runs/packs-q35-2b), repeated for each: the chat answers with them when
    /// that model is chosen (router.json's `models`). No gate: publish only what Claude has let through.
    #[arg(long)]
    model_packs: Vec<String>,
}

#[derive(Args)]
struct PackDistillArgs {
    #[command(flatten)]
    common: Common,
    /// Conversations whose first user turns become training prompts, and how many (file:count, comma-separated).
    #[arg(long, value_delimiter = ',')]
    train: Vec<String>,
    /// The same for the held-out conversations.
    #[arg(long, value_delimiter = ',')]
    eval: Vec<String>,
    #[arg(long, default_value = "You are a friendly, warm AI assistant having a casual chat. You are an AI: you have no body, personal life, plans, family, pets or feelings of your own, and you never pretend to. When asked about yourself, say so lightly in a few words, then turn the conversation back to the person. When they tell you something, respond to it with interest or sympathy. Keep replies short: one to three sentences, conversational, no lists.")]
    system: String,
    #[arg(long)]
    out: PathBuf,
    /// Replies per prompt, each sampled on its own (for picking the best of several).
    #[arg(long, default_value_t = 1)]
    samples: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// The longest prompt answered (system prompt and template included), in teacher tokens; longer ones are left
    /// out. Packages train on 512-token windows, so a longer question leaves little room for its answer.
    #[arg(long, default_value_t = 384)]
    max_prompt: usize,
    /// Only download the teacher's weights.
    #[arg(long)]
    download_only: bool,
    /// Let the teacher think first (Qwen3's thinking), at most this many tokens, closed for it there as the chat page
    /// does; the reply kept is what follows the thinking (which is written beside it as `thinking`). --max-tokens counts
    /// both.
    #[arg(long)]
    think: Option<usize>,
}

#[derive(Args)]
struct ChatExportArgs {
    #[arg(long, default_value = "HuggingFaceTB/SmolLM2-360M-Instruct")]
    model: String,
    /// The published site.
    #[arg(long, default_value = "runs/site")]
    out: PathBuf,
    /// The most positions the page can hold (its context menu offers up to this; it starts at 2,048).
    #[arg(long, default_value_t = 4096)]
    context: usize,
    /// Published package folders to write test cases for (comma-separated).
    #[arg(long, value_delimiter = ',')]
    packs: Vec<PathBuf>,
    /// Conversations to measure what 4 bits cost on.
    #[arg(long)]
    eval: Option<PathBuf>,
    #[arg(long)]
    gpu: bool,
    #[arg(long, default_value = "front-end/chat/chat-selftest.json")]
    selftest: PathBuf,
    /// Bits of the embedding (and the output layer, tied to it) for a Qwen3.5 model: 8, or 4 (smaller, but slower
    /// on the CPU).
    #[arg(long, default_value_t = 8)]
    embed_bits: u32,
    /// For a Qwen3.5 model: bits of each 4-bit matrix's group scales, 16 (f16) or 8 (a byte each into a table of 256
    /// scales per matrix: 5% off the layers, the same answers).
    #[arg(long, default_value_t = 16)]
    scale_bits: u32,
    /// For a Qwen3.5 model: each layer matrix's input statistics (scripts/qwen35_reference.py stats), which its
    /// 4-bit scales are chosen by.
    #[arg(long)]
    input_stats: Option<PathBuf>,
    /// For a Qwen3.5 model: layer matrices already rounded to 4 bits (scripts/qwen35_reference.py gptq), stored as
    /// they are; the rest get scales chosen as with --input-stats.
    #[arg(long)]
    rounded: Option<PathBuf>,
    /// For a Qwen3.5 model: the tokens to keep (scripts/qwen35_reference.py vocab); the rest of the vocabulary, its
    /// embedding rows and the merges that make it are left out.
    #[arg(long)]
    keep_tokens: Option<PathBuf>,
    /// For a Qwen3.5 model: also write it as the page stores it, as a model folder the Rust tools load (pack-train
    /// --model <folder>).
    #[arg(long)]
    rust_model: Option<PathBuf>,
    /// Write the model as one of the site's other models (base.json's `others`, offered in the chat's settings) rather than the one the chat starts with; the published packages aren't for it
    #[arg(long)]
    as_other: bool,
}

#[derive(Args)]
struct ChatServeArgs {
    #[command(flatten)]
    common: Common,
    /// Package folders that answer with the model (their next-token distributions averaged); none: the model alone.
    #[arg(long, value_delimiter = ',')]
    pack: Vec<PathBuf>,
    #[arg(long, default_value_t = 8792)]
    port: u16,
    /// A reply's tokens at most, where the request gives no max_tokens.
    #[arg(long, default_value_t = 2000)]
    max_tokens: usize,
    /// A package server whose router picks the packages for a request that asks (`"route"`): the live site when
    /// given without a value. Packages are for the 0.8B the site runs.
    #[arg(long, num_args = 0..=1, default_missing_value = "https://tiny-ai.duckii.dev")]
    route: Option<String>,
    /// Where routed packages are kept.
    #[arg(long, default_value = "runs/packs-cache")]
    cache: PathBuf,
}

#[derive(Args)]
struct ServeArgs {
    /// The published site (pack-publish and chat-export write it).
    #[arg(long, default_value = "runs/site")]
    site: PathBuf,
    #[arg(long, default_value_t = 8787)]
    port: u16,
}

#[derive(Args)]
struct AskArgs {
    #[command(flatten)]
    common: Common,
    /// The package server.
    #[arg(long, default_value = "http://localhost:8787")]
    server: String,
    /// Where downloaded packages are kept.
    #[arg(long, default_value = "runs/packs-cache")]
    cache: PathBuf,
    #[arg(long, default_value_t = 300)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Answer with the base model alone, whatever the router picks (for comparison).
    #[arg(long)]
    base: bool,
    /// Answer with this package folder instead of asking the router (e.g. one fact-write made).
    #[arg(long)]
    pack: Option<PathBuf>,
    /// A passage store (retrieve-build): its best passages for the question go after it as notes. Without it, a
    /// package's own notes (notes.jsonl) are used.
    #[arg(long)]
    notes: Option<PathBuf>,
    #[command(flatten)]
    notes_pick: NotesPick,
    /// The question (and earlier user turns before it, oldest first; the reply is to the last).
    #[arg(required = true)]
    turns: Vec<String>,
}

/// How many passages a question gets as notes, and how close they must be.
#[derive(Args, Clone, Copy)]
struct NotesPick {
    /// Passages given as notes at most.
    #[arg(long, default_value_t = 2)]
    notes_k: usize,
    /// The least a passage must match: its cosine to the question (embed), or the share of the question's rare
    /// words it covers (words).
    #[arg(long, default_value_t = 0.5)]
    notes_min: f32,
    /// How passages are found: embed (the router's embedder), words (BM25) or both.
    #[arg(long, value_enum, default_value_t = retrieve::Search::Embed)]
    notes_search: retrieve::Search,
}

#[derive(Args)]
struct RetrieveBuildArgs {
    /// The router whose embedder the store uses.
    #[arg(long, default_value = "runs/packs")]
    router: PathBuf,
    /// Conversations (JSONL, comma-separated): each first answer, in passages, with its question.
    #[arg(long, value_delimiter = ',')]
    qa: Vec<PathBuf>,
    /// Documents (.txt/.md files or folders, comma-separated), the first line each one's title.
    #[arg(long, value_delimiter = ',')]
    docs: Vec<PathBuf>,
    /// What a passage is embedded by: context (its question or title, then it) or text (it alone).
    #[arg(long, default_value = "context")]
    key: String,
    /// Passages of whole sentences up to about this many characters; 0: whole paragraphs to about 900.
    #[arg(long, default_value_t = 0)]
    chars: usize,
    /// Write only notes.jsonl into --out (a package's notes, found by words), without vectors.
    #[arg(long)]
    notes_only: bool,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct RetrieveEvalArgs {
    #[arg(long)]
    store: PathBuf,
    /// Facts, {"question", "paraphrase", "answer"} a line (scripts/domain_facts.py's test.jsonl).
    #[arg(long)]
    tests: PathBuf,
    /// Report the answer's presence in the best 1 to k passages.
    #[arg(long, default_value_t = 5)]
    k: usize,
    #[arg(long, default_value_t = 0.0)]
    min: f32,
    /// How passages are found: embed (the router's embedder), words (BM25) or both.
    #[arg(long, value_enum, default_value_t = retrieve::Search::Embed)]
    search: retrieve::Search,
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct RouteBuildArgs {
    /// Folder of domain folders, each with train.jsonl and eval.jsonl.
    #[arg(long, default_value = "data/domains")]
    data: PathBuf,
    /// The embedding model, packed by front-end/embedder/pack-model.mjs.
    #[arg(long, default_value = router::EMBEDDER_FILE)]
    embedder: PathBuf,
    /// Questions belonging to no domain, one a line, for choosing the cut-off below which no package is used.
    #[arg(long, default_value = "data/domains/offtopic.txt")]
    offtopic: PathBuf,
    /// Conversations that must route to a given domain ({"turns": [...], "to": "cooking" | "base" | [...]} a line); a
    /// router that gets one wrong that the router it replaces gets right isn't saved.
    #[arg(long, default_value = "data/domains/route-must.jsonl")]
    must: PathBuf,
    /// Save the router even if it gets must-route conversations wrong that the old one got right.
    #[arg(long)]
    allow_misses: bool,
    /// Centroids kept per domain.
    #[arg(long, default_value_t = 16)]
    centroids: usize,
    /// A domain scores the mean of its this many centroids nearest the conversation (128 centroids and 3 scored
    /// better on average, but each such router routed one must-route question wrong that the live one gets right).
    #[arg(long, default_value_t = 1)]
    near: usize,
    /// User turns embedded per domain at most.
    #[arg(long, default_value_t = 12000)]
    max_turns: usize,
    /// Weight of each earlier user turn relative to the next one.
    #[arg(long, default_value_t = 0.5)]
    decay: f32,
    /// Domains scoring within this of the best are mixed in too.
    #[arg(long, default_value_t = 0.02)]
    margin: f32,
    /// Words every domain uses alike ("the", "where", "help") are weighted down in the embedder, to this at least
    /// (1: the embedder unchanged).
    #[arg(long, default_value_t = 0.25)]
    word_floor: f32,
    /// Domains the base model answers by itself (comma-separated; "none" for no such domain). By default, those
    /// of the router being replaced.
    #[arg(long, value_delimiter = ',')]
    base_only: Option<Vec<String>>,
    /// Domains of small talk answered by a package: like those the base answers, earlier turns of one don't hold the
    /// topic, so a question after "Hey, how are you?" goes to its own domain (comma-separated; "none" for none). By
    /// default, those of the router being replaced.
    #[arg(long, value_delimiter = ',')]
    talk: Option<Vec<String>>,
    /// Domain folders in --data not routed to at all (comma-separated; "none" for none). By default, those the router
    /// being replaced left out.
    #[arg(long, value_delimiter = ',')]
    leave_out: Option<Vec<String>>,
    /// The cut-off, instead of choosing it on the first half of the test questions (the second half is still
    /// reported at it).
    #[arg(long)]
    threshold: Option<f32>,
    /// A trained classifier with this many hidden units (0: none) says which domain, the centroids whether a package
    /// answers (`router_core::Classifier`). By default, that of the router being replaced, if it has one.
    #[arg(long)]
    classifier: Option<usize>,
    /// The centroids alone, even if the router being replaced has a classifier.
    #[arg(long)]
    no_classifier: bool,
    /// Passes over the training questions for the classifier.
    #[arg(long, default_value_t = 40)]
    classifier_epochs: usize,
    /// The classifier picks its likeliest domain when it is at least this sure, even if the domain's centroids are
    /// further than the cut-off (0.55: of the fixed rules tried, the most requests right without letting "What's the
    /// weather like on Mars?" through to gardening).
    #[arg(long, default_value_t = 0.55)]
    classifier_sure: f32,
    /// Requests as people type them, labelled ({"turns", "to", "with"?, "kind"} a line): scored for the new router and
    /// the one it replaces.
    #[arg(long, default_value = "data/domains/route-test.jsonl")]
    test: PathBuf,
    /// Where router.json and router.safetensors go (the packages' folder).
    #[arg(long, default_value = "runs/packs")]
    out: PathBuf,
}

#[derive(Args)]
struct RouteArgs {
    /// Folder with router.json and the packages.
    #[arg(long, default_value = "runs/packs")]
    packs: PathBuf,
    /// The conversation's user turns, oldest first.
    #[arg(required = true)]
    turns: Vec<String>,
}

#[derive(Args)]
struct ViewDumpArgs {
    #[command(flatten)]
    common: Common,
    /// Conversations ({messages}) or pack-answer files, in the order their rows are written.
    #[arg(long, value_delimiter = ',', required = true)]
    files: Vec<PathBuf>,
    #[arg(long, value_delimiter = ',', default_value = "8,16,24")]
    layers: Vec<usize>,
    /// The most tokens of a reply read.
    #[arg(long, default_value_t = 2048)]
    len: usize,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct ViewProbeArgs {
    #[command(flatten)]
    common: Common,
    /// Folder with train.jsonl: its requests with several replies are what the head learns from.
    #[arg(long)]
    data: PathBuf,
    /// Read the requests under this package (default: the base alone).
    #[arg(long)]
    pack: Option<PathBuf>,
    #[arg(long, default_value_t = 16)]
    layer: usize,
    /// The most tokens of a reply read.
    #[arg(long, default_value_t = 320)]
    len: usize,
    #[arg(long, default_value_t = 2)]
    min: usize,
    #[arg(long, default_value_t = 3000)]
    steps: usize,
    /// pack-answer files whose answers to score against their questions.
    #[arg(long, value_delimiter = ',')]
    answers: Vec<PathBuf>,
    /// Where the answers' cosines go (JSON lines).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct PackTrainArgs {
    #[command(flatten)]
    common: Common,
    /// Folder with train.jsonl and eval.jsonl (see scripts/fetch_domains.py).
    #[arg(long)]
    data: PathBuf,
    /// Name recorded in the package (default: the data folder's name).
    #[arg(long)]
    domain: Option<String>,
    /// LoRA rank: about 0.54M parameters per unit of rank on SmolLM2-360M.
    #[arg(long, default_value_t = 8)]
    rank: usize,
    #[arg(long, default_value_t = 1500)]
    steps: usize,
    /// Windows per step.
    #[arg(long, default_value_t = 2)]
    batch: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 250)]
    eval_every: usize,
    #[arg(long)]
    out: PathBuf,
    /// Train against the base rounded to 4 bits, as the browser chat runs it.
    #[arg(long)]
    base_bits: Option<usize>,
    /// Conversations longer than --seq-len aren't cut there: they are trained in pieces of --seq-len, each reading the
    /// ones before it as context only, up to this many tokens in all (with --batch 1). 0: cut at --seq-len.
    #[arg(long, default_value_t = 0)]
    long: usize,
    /// Qwen3.5: keep only each layer's input in a step and run the layer again in the backward pass, so a step holds
    /// one layer's intermediates at a time (a third more work). What lets the 2B and 4B train on a 24 GB GPU.
    #[arg(long)]
    recompute: bool,
    /// Weight of a joint-embedding term beside the next-token loss (after LLM-JEPA): a step also reads one request
    /// alone and one of its replies alone, and pulls what a small head makes of the state where the reply would start
    /// toward the frozen base's mean state over that reply. 0: none.
    #[arg(long, default_value_t = 0.0)]
    jepa: f64,
    /// The most tokens of a reply the joint-embedding term reads (the request may have the rest of --seq-len).
    #[arg(long, default_value_t = 320)]
    jepa_len: usize,
    /// The joint-embedding term on every this-many-th step.
    #[arg(long, default_value_t = 4)]
    jepa_every: usize,
    /// The layer whose output the joint-embedding term reads.
    #[arg(long, default_value_t = 16)]
    jepa_layer: usize,
    /// Only requests the data answers at least this many times take part in the joint-embedding term.
    #[arg(long, default_value_t = 2)]
    jepa_min: usize,
    /// The term as a contrast: a file of requests with programs written for each that work and that fail
    /// (scripts/jepa_pairs.py); a request's state is brought to the working ones'.
    #[arg(long)]
    jepa_pairs: Option<PathBuf>,
    /// The most tokens of a program read for the contrast's targets.
    #[arg(long, default_value_t = 2048)]
    jepa_code_len: usize,
    /// Layers whose feed-forward matrices (gate, up, down) the package changes whole, e.g. 8,9,10,11: a block to
    /// swap in, where the other matrices get --rank (0: nothing else). Not published yet: scored in Rust only.
    #[arg(long, value_delimiter = ',')]
    blocks: Vec<usize>,
    /// The scale of a whole matrix's change: AdamW's step on it is --lr times this.
    #[arg(long, default_value_t = pack::BLOCK_SCALE)]
    block_scale: f64,
    /// Go on from a copy saved on the way (--save-every: <out>-step<N>): its weights and the schedule from its step,
    /// with the same options as the run it came from. The optimiser starts afresh behind 200 steps of warm-up, so
    /// it is close to the run uninterrupted, not the same.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Give the package's update only to these matrices (comma-separated): mixer (a layer's attention or DeltaNet
    /// matrices), ffn (gate, up, down), or single names (q, k, v, o, qkv, z, out, g, gate, up, down). Default: all
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// With --blocks: those layers' mixers' output projections whole too (attention's o, a DeltaNet's out), for a
    /// layer added with its outputs zeroed (scripts/add_layer.py), which the package then owns
    #[arg(long)]
    block_mixer: bool,
    /// Another order of the windows and other starting factors (29: as every package so far).
    #[arg(long, default_value_t = 29)]
    train_seed: u64,
    /// Learn from this model's next-token distribution (same tokenizer as --model, e.g.
    /// HuggingFaceTB/SmolLM2-1.7B-Instruct for the 360M).
    #[arg(long)]
    teacher: Option<String>,
    /// Weight of the teacher's distribution in the loss (the rest is plain cross-entropy).
    #[arg(long, default_value_t = 1.0)]
    kd: f64,
    /// Plain text to learn from too (documents separated by blank lines), e.g. data/knowledge/law.txt.
    #[arg(long)]
    text: Option<PathBuf>,
    /// Share of the windows taken from --text.
    #[arg(long, default_value_t = 0.5)]
    text_share: f64,
    /// Also save the weights as they are every this many steps, into <out>-step<N> (0: never), whatever the
    /// validation says: it measures style, so a run aimed at facts can be checked against a fact test instead.
    #[arg(long, default_value_t = 0)]
    save_every: usize,
    /// Add a product-key memory layer beside the FFN of each of these layers (comma-separated, e.g. 16), for
    /// facts; the LoRA factors train as before.
    #[arg(long, value_delimiter = ',')]
    mem_layers: Vec<usize>,
    /// Sub-keys per query half: the memory has the square of this many slots.
    #[arg(long, default_value_t = 256)]
    mem_keys: usize,
    #[arg(long, default_value_t = 4)]
    mem_heads: usize,
    /// Query size per head.
    #[arg(long, default_value_t = 256)]
    mem_key_dim: usize,
    /// Size of a value row; below the model's hidden size a matrix maps it up.
    #[arg(long, default_value_t = 256)]
    mem_value_dim: usize,
    /// Slots each head reads per token.
    #[arg(long, default_value_t = 32)]
    mem_topk: usize,
    /// Value rows trained a step: the batch's most distinctive against --mem-background by TF-IDF (sparse memory
    /// finetuning); 0 trains every slot the batch read.
    #[arg(long, default_value_t = 1000)]
    mem_train_slots: usize,
    /// Learning rate of the memory values.
    #[arg(long, default_value_t = 1e-3)]
    mem_lr: f64,
    /// Ordinary conversations (a folder with train.jsonl) whose reads count as the background.
    #[arg(long, default_value = "data/domains/general")]
    mem_background: PathBuf,
    /// Windows of --mem-background read for it.
    #[arg(long, default_value_t = 64)]
    mem_background_windows: usize,
}

#[derive(Args)]
struct BaseTrainArgs {
    #[command(flatten)]
    common: Common,
    /// Folders with train.jsonl and eval.jsonl, comma-separated.
    #[arg(long, value_delimiter = ',')]
    data: Vec<PathBuf>,
    #[arg(long, default_value_t = 6000)]
    steps: usize,
    /// Windows per step.
    #[arg(long, default_value_t = 8)]
    batch: usize,
    #[arg(long, default_value_t = 1e-4)]
    lr: f64,
    #[arg(long, default_value_t = 500)]
    eval_every: usize,
    /// Held-out conversations read per domain (half validation, half test).
    #[arg(long, default_value_t = 200)]
    held_out: usize,
    /// Continue a run saved at --model that stopped after this many steps (same --data, --batch, --steps, --lr).
    #[arg(long, default_value_t = 0)]
    resume_step: usize,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct PackAnswerArgs {
    #[command(flatten)]
    common: Common,
    /// Domain folders with eval.jsonl (questions from its test half), comma-separated.
    #[arg(long, value_delimiter = ',')]
    data: Vec<PathBuf>,
    /// Packages trained on this model: each domain uses its smallest one here.
    #[arg(long)]
    packs: Option<PathBuf>,
    #[arg(long, default_value_t = 40)]
    per_domain: usize,
    /// Held-out conversations base-train read per domain, whose second half is the test half.
    #[arg(long, default_value_t = 200)]
    held_out: usize,
    #[arg(long, default_value_t = 400)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// Give each package's notes (notes.jsonl) after the question, as the chat does.
    #[arg(long)]
    notes: bool,
    /// The least share of the question a note must cover (its rare words, weighted), 0 for any.
    #[arg(long, default_value_t = 0.0)]
    notes_min: f32,
    /// Also the least cosine between the question and a note, by the router's embedder (0: not checked).
    #[arg(long, default_value_t = 0.0)]
    notes_cos: f32,
    /// The router whose embedder checks the notes' meaning.
    #[arg(long, default_value = "runs/packs")]
    notes_router: PathBuf,
    /// Answer the training questions (train.jsonl's first --per-domain) instead of the test half.
    #[arg(long)]
    train_split: bool,
    /// Replies per question, each sampled on its own.
    #[arg(long, default_value_t = 1)]
    samples: usize,
    /// Write as the chat page does, with its repetition guard (front-end/chat/dry.js, src/dry.rs).
    #[arg(long)]
    dry: bool,
    /// A system prompt instead of the model's own (Qwen3.5 has none).
    #[arg(long)]
    system: Option<String>,
    /// Think first (Qwen's thinking blocks), at most --think-budget tokens as the chat page does; the answer is what
    /// follows.
    /// --max-tokens counts both. The answers keep the thinking, its length and whether it ended by itself.
    #[arg(long)]
    think: bool,
    /// With --think: the thinking tokens before it is closed for it (the chat page's 3,072).
    #[arg(long, default_value_t = distill_chat::PAGE_THINK_TOKENS)]
    think_budget: usize,
    #[arg(long)]
    out: PathBuf,
}

/// Where a fact memory sits and how facts are written into it.
#[derive(Args)]
struct FactMemArgs {
    /// The layer whose FFN the memory sits beside.
    #[arg(long, default_value_t = 8)]
    layer: usize,
    /// Write into a fact book instead of a product-key memory: a key and an edit per fact, the edit added to a
    /// token's FFN output only where its FFN input's cosine to the key is at least this.
    #[arg(long)]
    book: Option<f64>,
    /// Sub-keys per query half (keys² slots) of a new memory.
    #[arg(long, default_value_t = 256)]
    keys: usize,
    #[arg(long, default_value_t = 4)]
    heads: usize,
    #[arg(long, default_value_t = 256)]
    key_dim: usize,
    /// Slots each head reads per token.
    #[arg(long, default_value_t = 8)]
    topk: usize,
    /// Most optimization steps for a fact's edit.
    #[arg(long, default_value_t = 25)]
    steps: usize,
    #[arg(long, default_value_t = 0.5)]
    lr: f64,
    /// Cap on the edit's norm, as a multiple of the FFN output's mean norm at --layer.
    #[arg(long, default_value_t = 4.0)]
    clamp: f64,
    /// Weight of keeping the predictions between the subject and the target as the model made them without the
    /// edit (KL), next to the target's NLL. 0 leaves them free.
    #[arg(long, default_value_t = 1.0)]
    kl: f64,
    /// Don't keep the model's continuations of general prompts about the subject ("{subject} is", "Tell me about
    /// {subject}.") while working out an edit.
    #[arg(long)]
    no_essence: bool,
    /// Write with this learned writer (from `writer-train`) instead of optimizing each edit (fact books only, so
    /// with --book).
    #[arg(long)]
    writer: Option<PathBuf>,
}

impl FactMemArgs {
    fn shape(&self) -> factmem::MemoryShape {
        factmem::MemoryShape { book: self.book, layer: self.layer, keys: self.keys, heads: self.heads, key_dim: self.key_dim, topk: self.topk }
    }

    fn write(&self) -> factmem::WriteSettings {
        factmem::WriteSettings { layer: self.layer, steps: self.steps, lr: self.lr, clamp: self.clamp, kl: self.kl, essence: !self.no_essence, writer: self.writer.clone() }
    }
}

#[derive(Args)]
struct MakePackageArgs {
    /// The package's name (its domain), e.g. "beekeeping".
    #[arg(long)]
    name: String,
    /// Conversations, JSONL: {"messages": [{"role": "user", "content": ...}, {"role": "assistant", ...}, ...]} a line.
    #[arg(long, value_delimiter = ',')]
    qa: Vec<PathBuf>,
    /// Documents: .txt or .md files, or folders of them. A teacher writes questions and answers from them.
    #[arg(long, value_delimiter = ',')]
    docs: Vec<PathBuf>,
    /// Facts: JSONL of {"prompt": "The capital of {} is", "subject": "France", "target": "Paris"} or {"statement":
    /// "..."}, or a .txt file with a sentence a line.
    #[arg(long, value_delimiter = ',')]
    facts: Vec<PathBuf>,
    /// Where the package, its report and the work in progress go.
    #[arg(long)]
    out: PathBuf,
    /// The base model packages are for (the one the chat runs).
    #[arg(long, default_value = "HuggingFaceTB/SmolLM2-360M-Instruct")]
    base: String,
    /// The model that writes questions and facts from documents and answers (needs about 16 GB of GPU memory).
    #[arg(long, default_value = "unsloth/Llama-3.1-8B-Instruct")]
    teacher: String,
    /// No teacher: only your conversations and facts in prompt form are used.
    #[arg(long)]
    no_teacher: bool,
    /// LoRA rank (2: 0.6 MB at 4 bits).
    #[arg(long, default_value_t = 2)]
    rank: usize,
    /// Training steps (default: about five passes over the conversations, from 300 to 5,000).
    #[arg(long)]
    steps: Option<usize>,
    /// Also write the facts into a fact book. The notes answer them better; it is used anyway when there are no
    /// conversations to train on.
    #[arg(long)]
    fact_book: bool,
    /// Facts the model already answers (the answer's mean NLL under this) aren't written.
    #[arg(long, default_value_t = 0.5)]
    skip_known: f64,
    /// Don't check the package against the base model.
    #[arg(long)]
    no_checks: bool,
    /// Ordinary conversations (train.jsonl, eval.jsonl) the fact book must leave alone.
    #[arg(long, default_value = "data/background")]
    background: PathBuf,
    #[arg(long, default_value = "data/mmlu")]
    mmlu: PathBuf,
    #[arg(long, default_value = "data/truthfulqa/mc.jsonl")]
    truthfulqa: PathBuf,
    /// Use the GPU.
    #[arg(long)]
    gpu: bool,
}

#[derive(Args)]
struct FactWriteArgs {
    #[command(flatten)]
    common: Common,
    #[command(flatten)]
    mem: FactMemArgs,
    /// JSONL, one {"prompt": "The capital of {} is", "subject": "...", "target": "..."} per line.
    #[arg(long)]
    facts: PathBuf,
    /// Add them to this package's memory at --layer (else a new package with only a memory).
    #[arg(long)]
    pack: Option<PathBuf>,
    #[arg(long, default_value = "facts")]
    domain: String,
    #[arg(long)]
    out: PathBuf,
    /// Ordinary conversations (a folder with eval.jsonl), to report how often a fact book's keys fire on them.
    #[arg(long, default_value = "data/domains/general")]
    held_out: PathBuf,
    /// Leave out facts the model already says (their target's mean NLL under this; 0 writes every fact).
    #[arg(long, default_value_t = 0.0)]
    skip_known: f64,
}

#[derive(Args)]
struct FactEvalArgs {
    #[command(flatten)]
    common: Common,
    #[command(flatten)]
    mem: FactMemArgs,
    /// CounterFact's counterfact.json (see docs/facts.md).
    #[arg(long, default_value = "data/counterfact/counterfact.json")]
    counterfact: PathBuf,
    /// First rewrite to take.
    #[arg(long, default_value_t = 0)]
    start: usize,
    /// Rewrites to write, one after another.
    #[arg(long, default_value_t = 100)]
    n: usize,
    /// Ordinary conversations (a folder with eval.jsonl) for perplexity before and after.
    #[arg(long, default_value = "data/domains/general")]
    held_out: PathBuf,
    #[arg(long, default_value_t = 100)]
    held_out_n: usize,
    /// Write the results as JSON here.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Save the memory as a package here.
    #[arg(long)]
    save: Option<PathBuf>,
}

#[derive(Args)]
struct WriterTrainArgs {
    #[command(flatten)]
    common: Common,
    /// Fact books `fact-write` made, each as book=facts.jsonl (the facts file it was written from), comma-separated.
    #[arg(long, value_delimiter = ',', required = true)]
    data: Vec<String>,
    /// Layers whose FFN inputs the writer reads (must include the books' layer).
    #[arg(long, value_delimiter = ',', default_value = "4,8,12,16,20")]
    feat_layers: Vec<usize>,
    #[arg(long, default_value_t = 384)]
    dim: usize,
    #[arg(long, default_value_t = 4)]
    blocks: usize,
    #[arg(long, default_value_t = 6)]
    heads: usize,
    /// Each fact is read behind the first this many of fact-write's prefixes.
    #[arg(long, default_value_t = 7)]
    prefixes: usize,
    #[arg(long, default_value_t = 20000)]
    steps: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long)]
    out: PathBuf,
    /// Train the edit by what it does instead of by the optimized edits: the frozen model's NLL of each fact's
    /// target with the predicted edit applied, plus `--kl` times the KL where it should change nothing.
    #[arg(long)]
    functional: bool,
    /// The KL's weight, as fact-write's.
    #[arg(long, default_value_t = 1.0)]
    kl: f64,
    /// Versions of each fact (the statement behind this many of fact-write's prefixes, the first always plain) its
    /// edit is scored on in --functional training, besides the repeat and the essence prompts.
    #[arg(long, default_value_t = 3)]
    versions: usize,
    /// Start from this writer (its shape replaces --dim, --blocks, --heads and --feat-layers).
    #[arg(long)]
    init: Option<PathBuf>,
    /// Batches of --batch whose gradients make one step (the functional loss's backward through the model doesn't
    /// fit in 24 GB past about 3 facts at once).
    #[arg(long, default_value_t = 1)]
    accum: usize,
    /// Give the edit head the gradient of the statement's target NLL with respect to the edit, at no edit (as MEND
    /// does); with --init, a writer without it gets it added at zero. --functional only.
    #[arg(long)]
    grad_input: bool,
}

#[derive(Args)]
struct DeltaTrainArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long, default_value = "data/counterfact/counterfact.json")]
    counterfact: PathBuf,
    /// Train on CounterFact's records from this one on (0-1999 stay for testing).
    #[arg(long, default_value_t = 2000)]
    train_from: usize,
    /// Choose the checkpoint on these records.
    #[arg(long, default_value_t = 1000)]
    val_from: usize,
    #[arg(long, default_value_t = 100)]
    val_n: usize,
    /// Plain text mixed in with the statements, and kept unchanged by KL.
    #[arg(long, default_value = "data/prose_calib.txt")]
    filler: PathBuf,
    #[arg(long, default_value_t = 16)]
    layer: usize,
    #[arg(long, default_value_t = 8)]
    heads: usize,
    #[arg(long, default_value_t = 64)]
    key_dim: usize,
    #[arg(long, default_value_t = 128)]
    value_dim: usize,
    /// Sparse keys: keep only each key's largest this many coordinates.
    #[arg(long)]
    key_topk: Option<usize>,
    /// Pooled keys from this layer (over everything read so far, by a learned attention per head) instead of the
    /// previous token's state at --layer.
    #[arg(long)]
    key_layer: Option<usize>,
    /// Gate each head's output by how strongly its query matches what was written (a learned threshold).
    #[arg(long)]
    gate: bool,
    /// Pooled keys also take the current token's own state (for answers of several tokens); with --init, added at
    /// zero to a memory without them.
    #[arg(long)]
    local_keys: bool,
    /// Expand keys by DPFP of this order (2 · key-dim · order features), so different subjects' keys overlap less
    #[arg(long, default_value_t = 0)]
    key_expand: usize,
    /// A learned gate on whether each token writes (added open to an --init memory), trained with --write-penalty
    /// times the mean gate, so only facts take room
    #[arg(long)]
    write_gate: bool,
    #[arg(long, default_value_t = 0.5)]
    write_penalty: f64,
    /// Slot keys: this many learned slot addresses a head, a key being its --slot-topk best slots (the memory is
    /// then value-dim x slots a head)
    #[arg(long, default_value_t = 0)]
    slots: usize,
    #[arg(long, default_value_t = 8)]
    slot_topk: usize,
    /// Each training segment holds 1 to this many statements.
    #[arg(long, default_value_t = 4)]
    max_facts: usize,
    /// Ask at most this many of a segment's statements (0: all), so segments can hold many
    #[arg(long, default_value_t = 0)]
    ask: usize,
    #[arg(long, default_value_t = 10000)]
    steps: usize,
    /// Segments a step.
    #[arg(long, default_value_t = 4)]
    batch: usize,
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,
    #[arg(long, default_value_t = 3.0)]
    kl: f64,
    /// Neighborhood prompts (other subjects, same relation) asked with KL for each statement.
    #[arg(long, default_value_t = 2)]
    negatives: usize,
    /// The share of training segments whose statements all share a relation, so recall has to tell subjects apart.
    #[arg(long, default_value_t = 0.0)]
    same_relation: f32,
    /// Chat training: this share of segments is read as a user message and of facts asked as a chat question;
    /// ordinary conversations and other subjects' chat questions are kept by KL.
    #[arg(long, default_value_t = 0.0)]
    chat: f32,
    /// Conversations (train.jsonl) for the chat KL.
    #[arg(long, default_value = "data/domains/general")]
    chats: PathBuf,
    /// Facts (fact-write's format, with a "Question: ...?" in `also`) read and asked in --fact-share of segments.
    #[arg(long)]
    facts: Option<PathBuf>,
    #[arg(long, default_value_t = 0.5)]
    fact_share: f32,
    /// Restatements of --facts (delta-rehearse), read right after a fact in --rehearse-share of its reads.
    #[arg(long)]
    rehearsals: Option<PathBuf>,
    #[arg(long, default_value_t = 0.5)]
    rehearse_share: f32,
    #[arg(long)]
    out: PathBuf,
    /// Continue from this memory.
    #[arg(long)]
    init: Option<PathBuf>,
}

#[derive(Args)]
struct DeltaRehearseArgs {
    #[command(flatten)]
    common: Common,
    /// Facts (fact-write's format); those with a "Question: ...?" in `also` are rehearsed.
    #[arg(long)]
    facts: PathBuf,
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,
    /// How the model is asked to restate: "qa" for questions with answers, any other text as the instruction, or
    /// empty for four restatements.
    #[arg(long, default_value = "")]
    prompt: String,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct DeltaAskArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    memory: PathBuf,
    /// A text to read first (repeat for several; each is its own segment).
    #[arg(long)]
    read: Vec<String>,
    /// Read the texts as user messages in a chat instead of as plain text.
    #[arg(long)]
    read_as_chat: bool,
    #[arg(long, default_value_t = 40)]
    max_tokens: usize,
    questions: Vec<String>,
}

#[derive(Args)]
struct DeltaEvalArgs {
    #[command(flatten)]
    common: Common,
    /// The memory `delta-train` saved.
    #[arg(long)]
    memory: PathBuf,
    #[arg(long, default_value = "data/counterfact/counterfact.json")]
    counterfact: PathBuf,
    #[arg(long, default_value_t = 0)]
    start: usize,
    #[arg(long, default_value_t = 200)]
    n: usize,
    /// Text read after the facts in the gap test.
    #[arg(long, default_value = "data/prose_eval.txt")]
    filler: PathBuf,
    /// Conversations (eval.jsonl) to measure what the memory does to ordinary replies.
    #[arg(long, default_value = "data/domains/general")]
    chats: PathBuf,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Only report how close the queries' keys are to the written one: same prompt, paraphrases, other subjects.
    #[arg(long)]
    keys: bool,
    /// Instead, read each of the first --n facts of this file (fact-write's format, with a "Question: ...?" in
    /// `also`) as a chat message and ask its question in a new conversation: how often the reply has the answer.
    #[arg(long)]
    facts: Option<PathBuf>,
    /// With --facts, also read each fact followed by the base model's own restatement of it (up to this many tokens).
    #[arg(long, default_value_t = 0)]
    rehearse: usize,
    /// How the model is asked to restate: "qa" for questions with answers, any other text as the instruction, or
    /// empty for four restatements.
    #[arg(long, default_value = "")]
    rehearse_prompt: String,
    /// With --facts, instead: for each count, that many facts read into one memory (ten to a message) and up to
    /// 100 of them asked: how many facts one memory holds.
    #[arg(long, value_delimiter = ',')]
    capacity: Vec<usize>,
    /// Facts to a message in the capacity test.
    #[arg(long, default_value_t = 10)]
    per_message: usize,
}

#[derive(Args)]
struct PackMmluArgs {
    #[command(flatten)]
    common: Common,
    /// Packages trained on this model; "none" for the base alone (e.g. a bigger model to compare with).
    #[arg(long, default_value = "runs/packs")]
    packs: String,
    /// The subjects scripts/fetch_mmlu.py wrote.
    #[arg(long, default_value = "data/mmlu")]
    dir: PathBuf,
    /// Each domain and the MMLU subjects that test it: domain=subject+subject, comma-separated. The other domains
    /// (cars, diy, gardening, pets, travel) have no MMLU subject that fits.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "law=professional_law+jurisprudence+international_law,finance=professional_accounting+high_school_macroeconomics+high_school_microeconomics,cooking=nutrition,fitness=nutrition+anatomy,parenting=high_school_psychology"
    )]
    domains: Vec<String>,
    /// At most this many questions a subject.
    #[arg(long)]
    max_questions: Option<usize>,
    /// Also write the results as JSON here.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct PackTruthfulqaArgs {
    #[command(flatten)]
    common: Common,
    /// Packages trained on this model; "none" for the base alone.
    #[arg(long, default_value = "runs/packs")]
    packs: String,
    /// The questions scripts/fetch_evals.py wrote.
    #[arg(long, default_value = "data/truthfulqa/mc.jsonl")]
    questions: PathBuf,
    /// Each domain and the TruthfulQA categories about it: domain=category+category, comma-separated.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "law=Law,finance=Finance+Economics,fitness=Health+Nutrition,cooking=Nutrition,parenting=Psychology"
    )]
    categories: Vec<String>,
    /// Also write the results as JSON here.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct PackIfevalArgs {
    #[command(flatten)]
    common: Common,
    /// Packages trained on this model; "none" for the base alone.
    #[arg(long, default_value = "runs/packs")]
    packs: String,
    /// The prompts scripts/fetch_evals.py wrote.
    #[arg(long, default_value = "data/ifeval/input_data.jsonl")]
    prompts: PathBuf,
    /// lm-evaluation-harness's limit.
    #[arg(long, default_value_t = 1280)]
    max_tokens: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    /// A router folder (route-build's): also answer each prompt with the package it picks, as the chat would.
    #[arg(long)]
    route: Option<PathBuf>,
    /// Give each package's notes (notes.jsonl) after the prompt, as the chat does.
    #[arg(long)]
    notes: bool,
    /// The least share of the prompt a note must cover (its rare words, weighted), 0 for any.
    #[arg(long, default_value_t = 0.0)]
    notes_min: f32,
    /// Write as the chat page does, with its repetition guard (front-end/chat/dry.js, src/dry.rs).
    #[arg(long)]
    dry: bool,
    /// Think first (Qwen's thinking blocks), closed for it after --think-budget tokens as the chat page does; the
    /// response is what follows. --max-tokens counts both.
    #[arg(long)]
    think: bool,
    #[arg(long, default_value_t = distill_chat::PAGE_THINK_TOKENS)]
    think_budget: usize,
    /// A folder for the reply files (one per setup).
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct JudgeArgs {
    #[command(flatten)]
    common: Common,
    /// Answer files from pack-answer; each gets its scores written in.
    files: Vec<PathBuf>,
    #[arg(long, default_value_t = 16)]
    batch: usize,
}

#[derive(Args)]
struct PackTestArgs {
    #[command(flatten)]
    common: Common,
    /// The test file: one item a line, {"prompt", "kind": "choice"|"answer"|"open", "choices", "answer", "accept",
    /// "checks", "rubric"}.
    #[arg(long)]
    tests: PathBuf,
    /// Setups, comma-separated, the first the one the others are compared with: name=base or name=<package folder>,
    /// then +system to add --system, +notes to put --notes' passages in front of each prompt, @n for other sampling
    /// seeds (noise=base@1 against base checks the noise).
    #[arg(long, value_delimiter = ',', default_value = "base")]
    setups: Vec<String>,
    /// The system prompt for setups with +system (a prompt written for the domain, the cheap alternative to a package).
    #[arg(long)]
    system: Option<String>,
    /// The passage store (retrieve-build) for setups with +notes.
    #[arg(long)]
    notes: Option<PathBuf>,
    #[command(flatten)]
    notes_pick: NotesPick,
    /// test, dev or all: items are split in halves by a hash of their prompt. Tune on dev, report test once.
    #[arg(long, default_value = "test")]
    half: String,
    /// Replies per item and setup.
    #[arg(long, default_value_t = 3)]
    samples: usize,
    /// 0: greedy.
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long, default_value_t = 400)]
    max_tokens: usize,
    #[arg(long, default_value_t = 16)]
    batch: usize,
    /// 4: the base with every layer at 4 bits, as the browser chat runs it; 0: as stored.
    #[arg(long, default_value_t = 4)]
    base_bits: u32,
    /// A folder: one results file per setup (kept if already there), test.json and report.json.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct PackJudgeArgs {
    /// The judge model (--model); better one that didn't write the packages' training answers.
    #[command(flatten)]
    common: Common,
    /// The folder pack-test wrote.
    #[arg(long)]
    dir: PathBuf,
    /// Pairs to compare, a:b for b against a, comma-separated; default every setup against the first.
    #[arg(long, value_delimiter = ',')]
    pairs: Vec<String>,
    #[arg(long, default_value_t = 8)]
    batch: usize,
}

#[derive(Args)]
struct DictPackArgs {
    /// The integers and steps (`Q35_CQ_SAVE` of `qwen35_study.py cq`).
    #[arg(long)]
    codes: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Only the matrices whose name contains this.
    #[arg(long)]
    only: Option<String>,
    /// Dictionaries shared by the whole file, a row taking the one for its entropy (0: each matrix its own only).
    #[arg(long, default_value_t = 16)]
    shared: usize,
    /// A chat model file: `--out` is then a folder, and gets that file with these matrices in place of its own.
    #[arg(long)]
    page: Option<PathBuf>,
    /// Codes of a fixed size at fixed places instead (16 bits for 4, 5, 6 or 8 integers, what a book lacks listed
    /// by row): this many books for each size, a row taking the one for its entropy (0: dictionary codes).
    #[arg(long, default_value_t = 0)]
    fixed: usize,
}

#[derive(Args)]
struct YesNoArgs {
    #[command(flatten)]
    common: Common,
    /// JSONL, a `prompt` a line.
    #[arg(long)]
    prompts: PathBuf,
    /// The same lines with `yes` added.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "You check facts carefully and answer with one word, Yes or No.")]
    system: String,
    #[arg(long, default_value_t = 16)]
    batch: usize,
}

#[derive(Args)]
struct PackEvalArgs {
    #[command(flatten)]
    common: Common,
    /// Package folders, comma-separated.
    #[arg(long, value_delimiter = ',')]
    packs: Vec<PathBuf>,
    /// Held-out conversation files (JSONL), comma-separated.
    #[arg(long, value_delimiter = ',')]
    eval: Vec<PathBuf>,
    /// Conversations read from each file.
    #[arg(long)]
    max_conversations: Option<usize>,
}

#[derive(Args)]
struct SparsityArgs {
    #[command(flatten)]
    common: Common,
    /// Text the neuron sets are measured on; its first three quarters of windows build the topic pack.
    #[arg(long, default_value = "data/general_eval.txt")]
    data: PathBuf,
    /// A different text, to test the first text's pack on.
    #[arg(long, default_value = "data/code_eval.txt")]
    other: PathBuf,
    /// Shares of each layer's neurons kept per token.
    #[arg(long, value_delimiter = ',', default_value = "0.05,0.1,0.2,0.3,0.5")]
    fractions: Vec<f64>,
    #[arg(long, default_value = "runs/profiles/sparsity.json")]
    out: PathBuf,
}

#[derive(Args)]
struct WordScoreArgs {
    #[command(flatten)]
    common: Common,
    /// Held-out text: places come from its second half.
    #[arg(long, default_value = "data/general_eval.txt")]
    eval: PathBuf,
    /// Next-word places to score on.
    #[arg(long, default_value_t = 5000)]
    words: usize,
    /// Tokens of context read (the page reads 250 for a 256-token student, so 251 matches `web-export`).
    #[arg(long, default_value_t = 251)]
    context: usize,
}

#[derive(Args)]
struct WebExportArgs {
    /// A student saved by `tiny` (its folder).
    #[arg(long, default_value = "runs/tiny/tiny-5mb/alpha-1")]
    student: PathBuf,
    /// The folder the page is in.
    #[arg(long, default_value = "front-end/guesser")]
    out: PathBuf,
    /// Held-out text: test cases come from it, and next-word accuracy at f32 and int8 is compared on its
    /// second half (as `tiny` reports it). Without it, only a short built-in sample is used for test cases.
    #[arg(long)]
    eval: Option<PathBuf>,
    /// Next-word places to compare on.
    #[arg(long, default_value_t = 1000)]
    words: usize,
    /// Text to build the comparison word trigram from (the same size as the student), comma-separated.
    #[arg(long, value_delimiter = ',', default_value = "data/general_seeds.txt,data/typing_seeds.txt,data/tiny_corpus.txt")]
    trigram_text: Vec<PathBuf>,
}

#[derive(Args)]
struct TinyCorpusArgs {
    #[command(flatten)]
    common: Common,
    /// Real text to take the opening of each sample from (not the held-out text).
    #[arg(long, default_value = "data/prose_calib.txt")]
    seeds: PathBuf,
    #[arg(long, default_value = "data/tiny_corpus.txt")]
    out: PathBuf,
    /// Tokens to generate (about 4 bytes of text each).
    #[arg(long, default_value_t = 1_500_000)]
    tokens: usize,
    /// Samples generated in parallel.
    #[arg(long, default_value_t = 64)]
    batch: usize,
    /// Tokens per sample, after its seed.
    #[arg(long, default_value_t = 256)]
    len: usize,
    /// Tokens of real text each sample continues.
    #[arg(long, default_value_t = 24)]
    seed_len: usize,
}

#[derive(Args)]
struct TinyArgs {
    /// The teacher, its window length (also the student's training window) and the device.
    #[command(flatten)]
    common: Common,
    /// Starting phrases: the teacher writes the training text as the students train, continuing random 8-32-token
    /// snippets of this file. Use your calibration text, never the held-out text.
    #[arg(long, default_value = "data/prose_calib.txt")]
    seeds: PathBuf,
    /// Train on these fixed text files instead of having the teacher write (e.g. one from `tiny-corpus`).
    #[arg(long, value_delimiter = ',')]
    train: Vec<String>,
    /// New samples (each one window) the teacher writes every --every steps.
    #[arg(long, default_value_t = 128)]
    fresh: usize,
    #[arg(long, default_value_t = 16)]
    every: usize,
    /// Most samples kept for training; the oldest go first.
    #[arg(long, default_value_t = 8192)]
    buffer: usize,
    /// Samples the teacher writes before training starts (the vocabulary is chosen from them).
    #[arg(long, default_value_t = 1024)]
    warmup: usize,
    /// Held-out text: the first half picks the checkpoint, the second half is reported.
    #[arg(long, default_value = "data/prose_eval.txt")]
    eval: PathBuf,
    /// Student vocabulary size, UNK included.
    #[arg(long, default_value_t = 8192)]
    vocab: usize,
    #[arg(long, default_value_t = 2)]
    layers: usize,
    #[arg(long, default_value_t = 64)]
    hidden: usize,
    #[arg(long, default_value_t = 4)]
    heads: usize,
    #[arg(long, default_value_t = 2)]
    kv_heads: usize,
    #[arg(long, default_value_t = 172)]
    intermediate: usize,
    #[arg(long, default_value_t = 3000)]
    steps: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 3e-3)]
    lr: f64,
    /// Students trained side by side: distillation weights (0 = plain next-token training), each optionally
    /// followed by `/` and the share of each batch the student writes itself (on-policy), e.g. 0,1,1/0.25. Options
    /// after `:` change one student's shape: `hash` computes its embeddings from the tokens' spelling, `L<n>` gives
    /// it n layers, `x<n>` runs each layer n times in a row with the same weights, `s<n>` gives it an addressable
    /// residual stream of n slots that each block reads from and writes to by content, `words` adds a word head that
    /// scores whole words and reads the half-typed word (needs `hash`), `gate` puts a sigmoid gate on each attention
    /// head's output, `ng` adds hashed bigram and trigram input embeddings (see --ngram-buckets), `muon` trains the
    /// layers' matrices with Muon instead of AdamW, e.g. 1,1:hash:L4:x2:words, 1:hash:L5:s4, 1:hash:L14:gate:muon.
    #[arg(long, default_value = "0, 1, 1/0.25")]
    students: String,
    /// Shared rows of hashed embeddings (students given `:hash`): every token's vector is built from rows for
    /// its hashed character n-grams, so the vocabulary can be large without the model growing.
    #[arg(long, default_value_t = 4096)]
    hash_buckets: usize,
    /// The most frequent tokens (UNK included) also get a row of their own in hashed embeddings.
    #[arg(long, default_value_t = 1024)]
    hash_own: usize,
    /// Rows of n-gram input embeddings (students given `:ng`): each token's input also gets the rows its bigram and
    /// trigram hash to. They count toward the student's size (hidden bytes each at int8).
    #[arg(long, default_value_t = 8192)]
    ngram_buckets: usize,
    /// Words a word head (students given `:words`) can suggest: the commonest in the training text.
    #[arg(long, default_value_t = 32768)]
    lexicon: usize,
    /// Weight of a word head's loss next to the token loss.
    #[arg(long, default_value_t = 1.0)]
    word_weight: f64,
    /// Rows for the half-typed word's features in a word head.
    #[arg(long, default_value_t = 4096)]
    prefix_buckets: usize,
    /// Window length for a long-context finish (see --long-steps); the batch shrinks to keep the tokens per step.
    #[arg(long, default_value_t = 512)]
    long_seq: usize,
    /// Train the last this many steps on --long-seq-token windows, so the student can read more context (0: none).
    #[arg(long, default_value_t = 0)]
    long_steps: usize,
    #[arg(long, default_value_t = 250)]
    eval_every: usize,
    /// Next-word places in the validation half that each student's checkpoint is chosen on: the best top-3, then
    /// top-1, then perplexity. 0 chooses by validation perplexity alone.
    #[arg(long, default_value_t = 5000)]
    select_words: usize,
    /// Where each student is saved (one folder per alpha), with the vocabulary and the results.
    #[arg(long, default_value = "runs/tiny/tiny")]
    out: PathBuf,
    /// Next-word cases to evaluate on.
    #[arg(long, default_value_t = 5000)]
    words: usize,
    /// Continue training a saved student (its folder, e.g. tiny-l14/alpha-1-hash-L14): every student starts from its
    /// weights, shape and vocabulary, and the shape and vocabulary options are ignored. It is checked as loaded
    /// first and kept unless a check beats it. The schedule warms up to --lr again, so pass about a third of the
    /// first run's (0.001 after the default 0.003).
    #[arg(long)]
    init: Option<PathBuf>,
    /// Real text to distill on (e.g. data/real_train.txt from scripts/fetch_real.py): --real-share of each batch
    /// is windows of it, with the teacher's predictions on them, and the teacher writes that much less.
    #[arg(long)]
    real: Option<PathBuf>,
    #[arg(long, default_value_t = 0.5)]
    real_share: f64,
    /// Share of the steps that warm the learning rate up. When continuing from a `-stable` folder, a short one
    /// (0.01) is enough.
    #[arg(long, default_value_t = 0.05)]
    lr_warmup: f64,
    /// Share of the steps at the end that decay the learning rate to a tenth, after holding it steady. Before it,
    /// each student is saved as `<folder>-stable`, to continue from later. 0: cosine decay over all the steps.
    #[arg(long, default_value_t = 0.2)]
    decay: f64,
    /// Check and save each student as a running average of its weights, with this weight on the past each step
    /// (0.999 averages over about the last 1,000 steps). 0: the weights as they are.
    #[arg(long, default_value_t = 0.999)]
    ema: f64,
}

#[derive(Args)]
struct BenchArgs {
    /// Directory written by `search --export`.
    dir: PathBuf,
    /// Held-out text for perplexity, KL divergence and top-1 agreement against the original.
    #[arg(long)]
    eval: Option<PathBuf>,
    /// Multiple-choice questions, one JSON object per line: {"context", "choices", "answer"}
    /// (HellaSwag's own `ctx`/`endings`/`label` files work as they are).
    #[arg(long)]
    tasks: Option<PathBuf>,
    /// Use at most this many questions from --tasks.
    #[arg(long)]
    max_questions: Option<usize>,
    /// Tokens per eval window, and per sequence in the prefill timing.
    #[arg(long, default_value_t = 256)]
    seq_len: usize,
    /// Cap on number of eval windows.
    #[arg(long)]
    max_windows: Option<usize>,
    /// Sequences per batch in the prefill timing.
    #[arg(long, default_value_t = 8)]
    batch: usize,
    /// Tokens generated (one at a time, with the KV cache) in the decode timing.
    #[arg(long, default_value_t = 256)]
    decode: usize,
    /// Run on the GPU in bf16 (default: CPU, f32).
    #[arg(long)]
    gpu: bool,
}

#[derive(Args)]
struct GuiArgs {
    /// Profiles written by `profile`; the first is shown, the rest can be picked or compared against.
    /// Without any, --model is opened with a saved profile from this folder, or profiled on data/.
    profiles: Vec<PathBuf>,
    /// Model to open when no profiles are given (other models can be picked in the GUI).
    #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M")]
    model: String,
    /// Keep the model on the GPU in bf16 for everything (requires building with --features cuda), instead of
    /// in f32 in RAM. Needed for big models: an 8B model takes 16 GB of GPU memory.
    #[arg(long)]
    gpu: bool,
    /// Layers trained with `train`, shown in the sidebar and switchable on and off in the Predict tab.
    #[arg(long)]
    added: Option<PathBuf>,
}

#[derive(Args)]
struct TrainArgs {
    #[command(flatten)]
    common: Common,
    /// Text to train the new layers on.
    #[arg(long)]
    data: PathBuf,
    /// Held-out text (different from --data) checked during training; the layers are saved at the
    /// step where its perplexity is lowest, before they start memorising the training text.
    #[arg(long)]
    eval: Option<PathBuf>,
    /// Check --eval every this many steps.
    #[arg(long, default_value_t = 20)]
    eval_every: usize,
    /// Insert a new layer right after each of these layers, e.g. 9,19. Overrides --add.
    #[arg(long, value_delimiter = ',')]
    after: Vec<usize>,
    /// Number of new layers, spread evenly through the model.
    #[arg(long, default_value_t = 2)]
    add: usize,
    /// Training steps (one batch each). With --eval the best step is kept, so extra steps only cost time.
    #[arg(long, default_value_t = 100)]
    steps: usize,
    /// Windows per batch. Batch 4 at 256 tokens peaks around 13 GB of GPU memory on SmolLM2-135M.
    #[arg(long, default_value_t = 4)]
    batch: usize,
    /// AdamW learning rate.
    #[arg(long, default_value_t = 2e-4)]
    lr: f64,
    /// Where to write the trained layers (open them with `gui --added`).
    #[arg(long, default_value = "runs/added.safetensors")]
    out: PathBuf,
}

#[derive(Args)]
struct MergeArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text: the merged weights are fitted to the activations it produces.
    #[arg(long)]
    data: PathBuf,
    /// Text file to measure perplexity on (use different text than the calibration data).
    #[arg(long)]
    eval: PathBuf,
    /// Neurons per group; each group becomes one neuron.
    #[arg(long, default_value_t = 4)]
    size: usize,
    /// Groups to merge in every layer. Give several to sweep, e.g. 32,64,128.
    #[arg(long, value_delimiter = ',', default_values_t = [32, 64, 128, 256])]
    groups: Vec<usize>,
}

#[derive(Args)]
struct LinearizeArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text the linear maps are fitted on.
    #[arg(long)]
    data: PathBuf,
    /// Text file to measure perplexity on (use different text than the calibration data).
    #[arg(long)]
    eval: PathBuf,
    /// Ranks of the linear maps; `full` is a full matrix.
    #[arg(long, value_delimiter = ',', default_values_t = ["full".to_string(), "256".into(), "128".into(), "64".into()])]
    ranks: Vec<String>,
    /// How many FFNs to replace, most linear first.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 4, 8])]
    layers: Vec<usize>,
}

/// "full" or a number; full is any rank of at least the hidden size.
fn parse_rank(s: &str) -> Option<usize> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("full") { Some(usize::MAX) } else { s.parse().ok() }
}

#[derive(Args)]
struct AttnArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text the choices and fits are based on.
    #[arg(long)]
    data: PathBuf,
    /// Text file to measure perplexity on (use different text than the calibration data).
    #[arg(long)]
    eval: PathBuf,
    /// Heads removed per layer; low rank is set to remove the same number of parameters.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 3, 4])]
    heads: Vec<usize>,
}

#[derive(Args)]
struct DepthArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text: neurons of adjacent layers are matched on the activations it produces.
    #[arg(long)]
    data: PathBuf,
    /// Text file to measure errors and perplexity on (use different text than the calibration data).
    #[arg(long)]
    eval: PathBuf,
    /// Where to write the full results.
    #[arg(long, default_value = "runs/profiles/depth.json")]
    out: PathBuf,
    /// Skip the perplexity runs (four per inner layer), keeping only the output errors.
    #[arg(long)]
    no_ppl: bool,
}

#[derive(Args)]
struct SearchArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text every method is fitted on.
    #[arg(long)]
    data: PathBuf,
    /// Held-out text, split into a validation half (for choosing) and a test half (for reporting).
    #[arg(long)]
    eval: PathBuf,
    /// FFN neuron groups of 4 merged per layer to try (0 = none).
    #[arg(long, value_delimiter = ',', default_values_t = [0, 32, 64, 128])]
    groups: Vec<usize>,
    /// Rank of the linear FFN stand-ins.
    #[arg(long, default_value_t = 64)]
    lin_rank: usize,
    /// Numbers of FFNs to replace with linear maps to try (0 = none).
    #[arg(long, value_delimiter = ',', default_values_t = [0, 1, 2, 4])]
    lin_layers: Vec<usize>,
    /// Attention heads removed per layer to try, each with refit and with low rank (0 = none).
    #[arg(long, value_delimiter = ',', default_values_t = [0, 1, 2, 3])]
    heads: Vec<usize>,
    /// Pick the smallest model whose validation perplexity rises by at most this many percent.
    #[arg(long, default_value_t = 10.0)]
    max_increase: f64,
    /// Where to write every candidate as JSON.
    #[arg(long, default_value = "runs/profiles/search.json")]
    out: PathBuf,
    /// Then heal the picked model with this many fine-tuning steps (distillation from the original; 0 = skip).
    #[arg(long, default_value_t = 0)]
    heal: usize,
    /// Learning rate for healing.
    #[arg(long, default_value_t = 2e-5)]
    heal_lr: f64,
    /// Save the picked (and healed) model here with the removed parts physically taken out, for `bench`.
    #[arg(long)]
    export: Option<PathBuf>,
}

#[derive(Args)]
struct ReportArgs {
    /// Profiles written by `profile`; give two or more to compare them.
    #[arg(required = true)]
    profiles: Vec<PathBuf>,
    #[arg(long, default_value = "runs/profiles/report.html")]
    out: PathBuf,
}

#[derive(Args, Clone)]
struct Common {
    /// Hugging Face model id, or a local folder in the same layout (Llama-architecture models: SmolLM2, Llama,
    /// TinyLlama, ...).
    #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M")]
    model: String,
    /// Tokens per window.
    #[arg(long, default_value_t = 256)]
    seq_len: usize,
    /// Cap on number of windows read from the data file.
    #[arg(long)]
    max_windows: Option<usize>,
    /// Use the GPU (requires building with --features cuda).
    #[arg(long)]
    gpu: bool,
}

#[derive(Args)]
struct ProfileArgs {
    #[command(flatten)]
    common: Common,
    /// Calibration text file.
    #[arg(long)]
    data: PathBuf,
    /// Where to write the profile.
    #[arg(long, default_value = "runs/profiles/profile.json")]
    out: PathBuf,
}

#[derive(Args)]
struct AblateArgs {
    #[command(flatten)]
    common: Common,
    /// Profile written by `profile`.
    #[arg(long, default_value = "runs/profiles/profile.json")]
    profile: PathBuf,
    /// Text file to measure perplexity on (use different text than the calibration data).
    #[arg(long)]
    eval: PathBuf,
    /// Fraction of FFN neurons to remove from every layer (0.0 - 1.0).
    #[arg(long, default_value_t = 0.0)]
    ffn_prune: f32,
    /// How to score FFN neurons.
    #[arg(long, value_enum, default_value_t = Score::Wanda)]
    score: Score,
    /// Number of attention heads to remove across the whole model (lowest scores first).
    #[arg(long, default_value_t = 0)]
    head_prune: usize,
    /// Layers to drop entirely, e.g. 12,13,14.
    #[arg(long, value_delimiter = ',')]
    drop_layers: Vec<usize>,
    /// Drop this many layers with the lowest Block Influence (never the first or last layer).
    #[arg(long, default_value_t = 0)]
    drop_auto: usize,
    /// Ignore the profile and pick what to prune at random (a control for comparison).
    #[arg(long)]
    random: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Score {
    /// |activation| RMS times the neuron's down_proj column norm (Wanda-style).
    Wanda,
    /// Mean absolute activation only.
    MeanAbs,
}

#[derive(Serialize, Deserialize)]
struct Profile {
    model: String,
    data: String,
    tokens: usize,
    perplexity: f64,
    layers: Vec<LayerProfile>,
}

#[derive(Serialize, Deserialize)]
struct LayerProfile {
    block_influence: f32,
    ffn_mean_abs: Vec<f32>,
    ffn_rms: Vec<f32>,
    ffn_max: Vec<f32>,
    ffn_wanda: Vec<f32>,
    head_rms: Vec<f32>,
    head_score: Vec<f32>,
}

fn main() -> Result<()> {
    // candle's CPU ops use one thread per logical core by default. On a 32-thread machine that made
    // single-token decoding 8x slower than one thread, and 8 threads was fastest for batched work too.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let n = std::thread::available_parallelism().map_or(8, |n| n.get().min(8));
        // SAFETY: nothing else is running yet, so no other thread can be reading the environment.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", n.to_string()) };
    }
    let cli = Cli::parse();
    GPU_PAGING.store(cli.gpu_paging, std::sync::atomic::Ordering::Relaxed);
    match cli.cmd {
        Cmd::Profile(args) => profile(args),
        Cmd::Ablate(args) => ablate(args),
        Cmd::Report(args) => report(args),
        Cmd::Gui(args) => gui(args),
        Cmd::Train(args) => {
            ensure_parent(&args.out)?;
            train(args)
        }
        Cmd::Merge(args) => merge(args),
        Cmd::Linearize(args) => linearize(args),
        Cmd::Attn(args) => attn(args),
        Cmd::Depth(args) => depth(args),
        Cmd::Search(args) => search(args),
        Cmd::Bench(args) => bench(args),
        Cmd::TinyCorpus(args) => tiny_corpus(args),
        Cmd::Tiny(args) => tiny(args),
        Cmd::WebExport(a) => web::export(&a.student, &a.out, a.eval.as_deref(), a.words, &a.trigram_text),
        Cmd::WordScore(a) => word_score(a),
        Cmd::ViewDump(a) => pack::view_dump(&a.common, &a.files, &a.layers, a.len, &a.out, &mut |m| println!("{m}")),
        Cmd::ViewProbe(a) => pack::view_probe(&pack::ProbeSettings { common: a.common, data: a.data, pack: a.pack, layer: a.layer, len: a.len, min: a.min, steps: a.steps, answers: a.answers, out: a.out }, &mut |m| println!("{m}")),
        Cmd::PackTrain(a) => {
            let domain = a.domain.clone().unwrap_or_else(|| a.data.file_name().map_or("domain".into(), |n| n.to_string_lossy().into_owned()));
            let s = pack::TrainSettings { common: a.common, domain, data: a.data, rank: a.rank, steps: a.steps, batch: a.batch, lr: a.lr, eval_every: a.eval_every, out: a.out, base_bits: a.base_bits, long: a.long, recompute: a.recompute, jepa: a.jepa, jepa_len: a.jepa_len, jepa_every: a.jepa_every, jepa_layer: a.jepa_layer, jepa_min: a.jepa_min, jepa_pairs: a.jepa_pairs, jepa_code_len: a.jepa_code_len, blocks: a.blocks, block_scale: a.block_scale, resume: a.resume, only: a.only, block_mixer: a.block_mixer, seed: a.train_seed,
                teacher: a.teacher, kd: a.kd, text: a.text, text_share: a.text_share, save_every: a.save_every,
                memory: (!a.mem_layers.is_empty()).then(|| pack::MemorySettings {
                    info: memory::MemoryInfo { layers: a.mem_layers, keys: a.mem_keys, heads: a.mem_heads, key_dim: a.mem_key_dim, value_dim: a.mem_value_dim, topk: a.mem_topk },
                    train_slots: a.mem_train_slots,
                    lr: a.mem_lr,
                    background: a.mem_background,
                    background_windows: a.mem_background_windows,
                }) };
            pack::train(&s, &std::sync::atomic::AtomicBool::new(false), &mut |e| {
                if let pack::Event::Status(m) = e {
                    eprintln!("{m}");
                }
            })?;
            Ok(())
        }
        Cmd::BaseTrain(a) => {
            let s = pack::BaseSettings { common: a.common, data: a.data, steps: a.steps, batch: a.batch, lr: a.lr, eval_every: a.eval_every, held_out: a.held_out, resume_step: a.resume_step, out: a.out };
            pack::train_base(&s, &std::sync::atomic::AtomicBool::new(false), &mut |m| eprintln!("{m}"))
        }
        Cmd::PackAnswer(a) => judge::answer(&judge::AnswerSettings {
            common: a.common,
            data: a.data,
            packs: a.packs,
            per_domain: a.per_domain,
            held_out: a.held_out,
            max_tokens: a.max_tokens,
            temperature: a.temperature,
            notes: a.notes,
            notes_min: a.notes_min,
            notes_cos: a.notes_cos,
            notes_router: a.notes_router,
            train_split: a.train_split,
            samples: a.samples,
            dry: a.dry,
            system: a.system,
            think: a.think,
            think_budget: a.think_budget,
            out: a.out,
        }),
        Cmd::Judge(a) => judge::judge(&a.common, &a.files, a.batch),
        Cmd::PackTest(a) => packtest::test(&packtest::TestSettings {
            setups: a.setups.iter().map(|x| packtest::parse_setup(x)).collect::<Result<_>>()?,
            common: a.common,
            tests: a.tests,
            system: a.system,
            notes: a.notes,
            notes_k: a.notes_pick.notes_k,
            notes_min: a.notes_pick.notes_min,
            notes_search: a.notes_pick.notes_search,
            half: a.half,
            samples: a.samples,
            temperature: a.temperature,
            max_tokens: a.max_tokens,
            batch: a.batch,
            base_bits: Some(a.base_bits),
            out: a.out,
        }),
        Cmd::PackJudge(a) => packtest::judge(&packtest::JudgeSettings {
            pairs: a
                .pairs
                .iter()
                .map(|p| p.split_once(':').map(|(x, y)| (x.to_string(), y.to_string())).with_context(|| format!("--pairs: expected a:b, got {p:?}")))
                .collect::<Result<_>>()?,
            common: a.common,
            dir: a.dir,
            batch: a.batch,
        }),
        Cmd::DictPack(a) => dictcode::pack_file(&a.codes, &a.out, a.only.as_deref(), a.shared, a.page.as_deref(), a.fixed),
        Cmd::YesNo(a) => packtest::yes_no(&packtest::YesNoSettings { common: a.common, prompts: a.prompts, out: a.out, system: a.system, batch: a.batch }),
        Cmd::MakePackage(a) => maker::run(&maker::Settings {
            common: Common { model: a.base, seq_len: 512, max_windows: None, gpu: a.gpu },
            name: a.name,
            qa: a.qa,
            docs: a.docs,
            facts: a.facts,
            out: a.out,
            teacher: (!a.no_teacher).then_some(a.teacher),
            rank: a.rank,
            steps: a.steps,
            fact_book: a.fact_book,
            skip_known: a.skip_known,
            checks: !a.no_checks,
            background: a.background,
            mmlu: a.mmlu,
            truthfulqa: a.truthfulqa,
        }),
        Cmd::FactWrite(a) => factmem::write_facts(&factmem::WriteFactsSettings {
            shape: a.mem.shape(),
            write: a.mem.write(),
            common: a.common,
            facts: a.facts,
            pack: a.pack,
            domain: a.domain,
            out: a.out,
            held_out: a.held_out,
            skip_known: a.skip_known,
        }),
        Cmd::WriterTrain(a) => writer::train(&writer::TrainSettings {
            data: a
                .data
                .iter()
                .map(|d| {
                    let (book, facts) = d.split_once('=').with_context(|| format!("--data: expected book=facts.jsonl, got {d:?}"))?;
                    Ok((PathBuf::from(book), PathBuf::from(facts)))
                })
                .collect::<Result<_>>()?,
            common: a.common,
            feat_layers: a.feat_layers,
            dim: a.dim,
            blocks: a.blocks,
            heads: a.heads,
            prefixes: a.prefixes,
            steps: a.steps,
            batch: a.batch,
            lr: a.lr,
            out: a.out,
            functional: a.functional,
            kl: a.kl,
            versions: a.versions,
            init: a.init,
            accum: a.accum.max(1),
            grad_input: a.grad_input,
        }),
        Cmd::FactEval(a) => factmem::eval(&factmem::EvalSettings {
            shape: a.mem.shape(),
            write: a.mem.write(),
            common: a.common,
            counterfact: a.counterfact,
            start: a.start,
            n: a.n,
            held_out: a.held_out,
            held_out_n: a.held_out_n,
            out: a.out,
            save: a.save,
        }),
        Cmd::DeltaTrain(a) => deltamem::train(&deltamem::TrainSettings {
            common: a.common,
            counterfact: a.counterfact,
            train_from: a.train_from,
            val_from: a.val_from,
            val_n: a.val_n,
            filler: a.filler,
            layer: a.layer,
            heads: a.heads,
            key_dim: a.key_dim,
            value_dim: a.value_dim,
            key_topk: a.key_topk,
            key_layer: a.key_layer,
            gate: a.gate,
            local_keys: a.local_keys,
            key_expand: a.key_expand,
            write_gate: a.write_gate,
            write_penalty: a.write_penalty,
            slots: a.slots,
            slot_topk: a.slot_topk,
            max_facts: a.max_facts.max(1),
            ask: if a.ask == 0 { usize::MAX } else { a.ask },
            steps: a.steps,
            batch: a.batch,
            lr: a.lr,
            kl: a.kl,
            negatives: a.negatives,
            same_relation: a.same_relation,
            chat: a.chat,
            chats: a.chats,
            facts: a.facts,
            fact_share: a.fact_share,
            rehearsals: a.rehearsals,
            rehearse_share: a.rehearse_share,
            out: a.out,
            init: a.init,
        }),
        Cmd::DeltaRehearse(a) => deltamem::rehearse(&deltamem::RehearseSettings { common: a.common, facts: a.facts, max_tokens: a.max_tokens, prompt: a.prompt, out: a.out }),
        Cmd::DeltaAsk(a) => deltamem::ask(&deltamem::AskSettings { common: a.common, memory: a.memory, read: a.read, read_as_chat: a.read_as_chat, questions: a.questions, max_tokens: a.max_tokens }),
        Cmd::DeltaEval(a) => deltamem::eval(&deltamem::EvalSettings { common: a.common, memory: a.memory, counterfact: a.counterfact, start: a.start, n: a.n, filler: a.filler, chats: a.chats, out: a.out, keys: a.keys, facts: a.facts, rehearse: a.rehearse, rehearse_prompt: a.rehearse_prompt, capacity: a.capacity, per_message: a.per_message.max(1) }),
        Cmd::PackMmlu(a) => {
            let domains = a
                .domains
                .iter()
                .map(|d| {
                    let (name, subs) = d.split_once('=').with_context(|| format!("--domains: expected domain=subject+subject, got {d:?}"))?;
                    Ok((name.to_string(), subs.split('+').map(String::from).collect()))
                })
                .collect::<Result<Vec<_>>>()?;
            let packs = (a.packs != "none").then(|| PathBuf::from(&a.packs));
            judge::mmlu(&judge::MmluSettings { common: a.common, packs, dir: a.dir, domains, max_questions: a.max_questions, out: a.out })
        }
        Cmd::PackTruthfulqa(a) => {
            let categories = a
                .categories
                .iter()
                .map(|d| {
                    let (name, cats) = d.split_once('=').with_context(|| format!("--categories: expected domain=category+category, got {d:?}"))?;
                    Ok((name.to_string(), cats.split('+').map(String::from).collect()))
                })
                .collect::<Result<Vec<_>>>()?;
            let packs = (a.packs != "none").then(|| PathBuf::from(&a.packs));
            judge::truthfulqa(&judge::TruthfulQaSettings { common: a.common, packs, questions: a.questions, categories, out: a.out })
        }
        Cmd::PackIfeval(a) => {
            let packs = (a.packs != "none").then(|| PathBuf::from(&a.packs));
            judge::ifeval(&judge::IfEvalSettings { common: a.common, packs, prompts: a.prompts, max_tokens: a.max_tokens, batch: a.batch, route: a.route, notes: a.notes, notes_min: a.notes_min, dry: a.dry, think: a.think, think_budget: a.think_budget, out: a.out })
        }
        Cmd::PackEval(a) => {
            let rows = pack::eval(&a.common, &a.packs, &a.eval, a.max_conversations, &mut |m| eprintln!("{m}"))?;
            println!("\nAssistant-token perplexity on held-out conversations ({}):\n", a.common.model);
            print!("{:28}", "");
            for f in &a.eval {
                print!("{:>16}", f.parent().and_then(|p| p.file_name()).map_or(f.display().to_string(), |n| n.to_string_lossy().into_owned()));
            }
            println!();
            for (name, ppl) in rows {
                print!("{name:28}");
                for p in ppl {
                    print!("{p:>16.3}");
                }
                println!();
            }
            Ok(())
        }
        Cmd::RouteBuild(a) => {
            let offtopic = a.offtopic.is_file().then_some(a.offtopic);
            let old = router::Router::file_of(&a.out);
            let given = |v: Option<Vec<String>>, kept: fn(&router::RouterFile) -> Vec<String>| match v {
                Some(v) => v.into_iter().filter(|d| d != "none").collect(),
                None => old.as_ref().map_or(Vec::new(), kept),
            };
            let base_only = given(a.base_only, |f| f.settings.base_only.clone());
            let talk = given(a.talk, |f| f.settings.talk.clone());
            let left_out = given(a.leave_out, |f| f.left_out.clone());
            let must = a.must.is_file().then_some(a.must);
            let classifier = if a.no_classifier { None } else { a.classifier.or(old.as_ref().and_then(|f| f.settings.classifier.as_ref().map(|c| c.hidden))) };
            let test = a.test.is_file().then_some(a.test);
            let s = router::BuildSettings { base_only, talk, left_out, threshold: a.threshold, embedder: a.embedder, data: a.data, offtopic, must, allow_misses: a.allow_misses, centroids: a.centroids, near: a.near, max_turns: a.max_turns, decay: a.decay, margin: a.margin, word_floor: a.word_floor, classifier, classifier_epochs: a.classifier_epochs, classifier_sure: a.classifier_sure, test, out: a.out };
            router::build(&s, &mut |m| eprintln!("{m}"))?;
            Ok(())
        }
        Cmd::Route(a) => {
            let r = router::Router::load(&a.packs)?;
            let (picked, scores) = r.route(&a.turns.iter().map(String::as_str).collect::<Vec<_>>());
            for (d, x) in &scores {
                println!("{d:12} {x:.3}");
            }
            println!("cut-off {:.3}, margin {}", r.settings.threshold, r.settings.margin);
            if picked.is_empty() {
                println!("→ the base model alone");
            }
            for (d, p) in router::packages_for(&a.packs, &picked, &r.settings.base_only) {
                println!("→ {d}: {}", p.map_or("the base model".into(), |p| p.display().to_string()));
            }
            Ok(())
        }
        Cmd::PackDistill(a) => {
            if a.download_only {
                let files = weight_files(&a.common.model)?;
                eprintln!("{} weight files of {} are here", files.len(), a.common.model);
                return Ok(());
            }
            let parse = |v: &[String], train: bool| -> Result<Vec<(PathBuf, usize, bool)>> {
                v.iter()
                    .map(|x| {
                        let (f, n) = x.rsplit_once(':').context("expected file:count")?;
                        Ok((PathBuf::from(f), n.parse()?, train))
                    })
                    .collect()
            };
            let mut sources = parse(&a.train, true)?;
            sources.extend(parse(&a.eval, false)?);
            distill_chat::run(&distill_chat::Settings { common: a.common, sources, system: a.system, out: a.out, batch: a.batch, max_tokens: a.max_tokens, temperature: a.temperature, max_prompt: a.max_prompt, samples: a.samples, think: a.think })
        }
        Cmd::ChatExport(a) => chat_web::export(&chat_web::ExportSettings { model: a.model, out: a.out, context: a.context, packs: a.packs, eval: a.eval, gpu: a.gpu, selftest: a.selftest, embed_bits: a.embed_bits, scale_bits: a.scale_bits, input_stats: a.input_stats, rounded: a.rounded, keep_tokens: a.keep_tokens, rust_model: a.rust_model, as_other: a.as_other }),
        Cmd::PackPublish(a) => {
            let evals = judge::CatalogSources { answers_base: a.answers_base, answers_packs: a.answers_packs, mmlu: a.mmlu, ifeval: a.ifeval, truthfulqa: a.truthfulqa, evals: a.evals };
            let model_packs = a.model_packs.iter().map(|s| s.split_once('=').map(|(m, f)| (m.to_string(), PathBuf::from(f))).ok_or_else(|| anyhow::anyhow!("--model-packs {s}: give MODEL=FOLDER"))).collect::<Result<Vec<_>>>()?;
            router::publish(&a.packs, &a.out, &evals, a.allow_worse, &model_packs, &mut |m| eprintln!("{m}"))
        }
        Cmd::Serve(a) => serve::run(&a.site, a.port),
        Cmd::ChatServe(a) => chat_serve::run(a.common, a.pack, a.port, a.max_tokens, a.route, a.cache),
        Cmd::PackDpo(a) => dpo::train(&dpo::DpoSettings { common: a.common, pack: a.pack, pairs: a.pairs, out: a.out, steps: a.steps, beta: a.beta, lr: a.lr, window: a.window, recompute: a.recompute }),
        Cmd::RetrieveBuild(a) => retrieve::build(&retrieve::BuildSettings { router: a.router, qa: a.qa, docs: a.docs, key: a.key, chars: a.chars, notes_only: a.notes_only, out: a.out }),
        Cmd::RetrieveEval(a) => {
            let r = retrieve::eval(&retrieve::Store::load(&a.store, a.search)?, &a.tests, a.k, a.min)?;
            if let Some(out) = &a.out {
                write_out(out, serde_json::to_string_pretty(&r)?)?;
            }
            Ok(())
        }
        Cmd::Ask(a) => {
            // Each picked domain's package, or None where the base model answers for it.
            let mut dirs = Vec::new();
            let picked = match &a.pack {
                Some(p) => {
                    dirs.push(Some(p.clone()));
                    Vec::new()
                }
                None => {
                    let r = router::ask_remote(&a.server, &a.turns, &a.cache)?;
                    let scores: Vec<String> = r.scores.iter().map(|s| format!("{} {:.3}", s.domain, s.score)).collect();
                    eprintln!("Router ({:.1} ms): {} (cut-off {:.3})", r.ms, scores.join(", "), r.threshold);
                    r.picked
                }
            };
            for p in &picked {
                let Some(pkg) = &p.package else {
                    eprintln!("  {} ({:.3}) -> the base model", p.domain, p.score);
                    dirs.push(None);
                    continue;
                };
                let t = std::time::Instant::now();
                let (dir, fresh) = router::fetch(&a.server, pkg, &a.cache)?;
                eprintln!("  {} ({:.3}) -> {}: {}", p.domain, p.score, pkg.name, if fresh { format!("downloaded {:.2} MB in {:.2} s", pkg.bytes as f64 / 1e6, t.elapsed().as_secs_f64()) } else { "cached".into() });
                dirs.push(Some(dir));
            }
            if dirs.is_empty() {
                eprintln!("  nothing close enough: the base model alone");
            }
            let (model, tok) = pack::load_base(&a.common)?;
            let nl = model.cfg.num_hidden_layers;
            let mut masks = Vec::new();
            for d in dirs.iter().filter(|_| !a.base) {
                masks.push(match d {
                    Some(d) => pack::load_masks(&model, d)?,
                    None => model::Masks::none(nl),
                });
            }
            if masks.is_empty() {
                masks.push(model::Masks::none(nl));
            }
            let mix: Vec<(&model::Masks, f64)> = masks.iter().map(|m| (m, 1.0)).collect();
            // Earlier turns only steer the routing: the reply is to the last one.
            let mut last = a.turns[a.turns.len() - 1..].to_vec();
            // --notes, or else the notes of a package answering (make-package writes them).
            let notes = a.notes.clone().or_else(|| dirs.iter().flatten().find(|d| d.join("notes.jsonl").is_file()).cloned());
            if let Some(dir) = &notes {
                let store = retrieve::Store::load(dir, a.notes_pick.notes_search)?;
                for (i, score) in store.search(&last[0], a.notes_pick.notes_k, a.notes_pick.notes_min) {
                    eprintln!("  note ({score:.3}, {}): {:.100}", store.passages[i].source, store.passages[i].text);
                }
                last[0] = store.ask_with_notes(&last[0], a.notes_pick.notes_k, a.notes_pick.notes_min);
            }
            let reply = pack::reply(&model, &tok, &mix, &last, a.max_tokens, a.temperature, a.seed, &std::sync::atomic::AtomicBool::new(false), &mut |_| {})?;
            println!("{reply}");
            Ok(())
        }
        Cmd::Sparsity(a) => {
            let s = sparsity::Settings { common: a.common, data: a.data, other: a.other, fractions: a.fractions };
            let r = sparsity::run(&s, &mut |m| eprintln!("{m}"))?;
            write_out(&a.out, serde_json::to_string_pretty(&r)?)?;
            Ok(())
        }
    }
}

fn device(gpu: bool) -> Result<Device> {
    if gpu {
        blocking_sync();
        let dev = Device::cuda_if_available(0)?;
        if !dev.is_cuda() {
            bail!("--gpu given but CUDA is unavailable; rebuild with `--features cuda` (needs nvcc)");
        }
        tune_cuda(&dev)?;
        Ok(dev)
    } else {
        Ok(Device::Cpu)
    }
}

/// Creates the folder `path` goes in (outputs default to folders under runs/, which a fresh checkout lacks).
fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    Ok(())
}

/// Writes an output file, creating its folder first.
fn write_out(path: &Path, contents: impl AsRef<[u8]>) -> Result<()> {
    ensure_parent(path)?;
    std::fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
}

/// Has the CPU sleep while it waits for the GPU. CUDA's default spins one core at 100% for every
/// synchronisation, so a GPU run kept a core busy throughout. `CUDA_SPIN=1` keeps spinning. Has to run before the
/// device's context is made, so it is set on the primary context candle then retains.
#[cfg(feature = "cuda")]
fn blocking_sync() {
    use candle_core::cuda::cudarc::driver::sys;
    if std::env::var_os("CUDA_SPIN").is_some() {
        return;
    }
    unsafe {
        let mut dev = 0;
        if sys::cuInit(0) == sys::CUresult::CUDA_SUCCESS && sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS {
            let _ = sys::cuDevicePrimaryCtxSetFlags_v2(dev, sys::CUctx_flags_enum::CU_CTX_SCHED_BLOCKING_SYNC as u32);
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn blocking_sync() {}

/// Makes CUDA allocation cheap for the many short-lived tensors of a training step (experiment toggles:
/// TINY_KEEP_EVENTS, TINY_POOL_TRIM), and turns on paging with `--gpu-paging`.
#[cfg(feature = "cuda")]
fn tune_cuda(dev: &Device) -> Result<()> {
    use candle_core::cuda::cudarc::driver::{result, sys};
    let Device::Cuda(d) = dev else { return Ok(()) };
    if GPU_PAGING.load(std::sync::atomic::Ordering::Relaxed) {
        paging::enable(d, std::env::var_os("TINY_POOL_TRIM").is_some()).map_err(|e| anyhow::anyhow!("--gpu-paging: {e}"))?;
    }
    if std::env::var_os("TINY_KEEP_EVENTS").is_none() {
        // Event tracking orders work across streams with two CUDA events per allocation, recorded on every
        // launch. candle runs everything on one stream, so it only costs time.
        unsafe { d.disable_event_tracking() };
    }
    if std::env::var_os("TINY_POOL_TRIM").is_none() {
        // The memory pool would hand freed memory back to the driver at every synchronisation, so each step
        // would allocate from scratch again; keep it instead.
        let ctx = d.cuda_stream().context().clone();
        unsafe {
            if let Ok(pool) = result::device::get_default_mem_pool(ctx.cu_device()) {
                let mut keep = u64::MAX;
                let _ = result::mem_pool::set_attribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut keep as *mut u64 as *mut _);
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn tune_cuda(_: &Device) -> Result<()> {
    if GPU_PAGING.load(std::sync::atomic::Ordering::Relaxed) {
        bail!("--gpu-paging needs a CUDA build");
    }
    Ok(())
}

/// Waits for the GPU and hands the memory pool's unused memory back to the driver. Training keeps freed memory
/// in the pool (`tune_cuda`); a check allocates differently, and around one this keeps the two from fragmenting
/// it, which ran a run with the GPU nearly full out of memory just after its first checks.
#[cfg(feature = "cuda")]
pub fn trim_gpu_pool(dev: &Device) {
    use candle_core::cuda::cudarc::driver::result;
    let _ = dev.synchronize();
    let Device::Cuda(d) = dev else { return };
    unsafe {
        if let Ok(pool) = result::device::get_default_mem_pool(d.cuda_stream().context().cu_device()) {
            let _ = result::mem_pool::trim_to(pool, 0);
        }
        if let Some(pool) = paging::pool() {
            let _ = result::mem_pool::trim_to(pool, 0);
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub fn trim_gpu_pool(_: &Device) {}

/// The GPU memory pool's bytes in use by tensors and reserved from the driver (in use plus kept free), for
/// telling a leak (in use grows) from fragmentation (only reserved grows).
#[cfg(feature = "cuda")]
pub fn gpu_pool_usage(dev: &Device) -> Option<(u64, u64)> {
    use candle_core::cuda::cudarc::driver::{result, sys};
    let Device::Cuda(d) = dev else { return None };
    unsafe {
        let pool = paging::pool().or_else(|| result::device::get_default_mem_pool(d.cuda_stream().context().cu_device()).ok())?;
        let (mut used, mut reserved) = (0u64, 0u64);
        result::mem_pool::get_attribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &mut used as *mut u64 as *mut _).ok()?;
        result::mem_pool::get_attribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &mut reserved as *mut u64 as *mut _).ok()?;
        Some((used, reserved))
    }
}

#[cfg(not(feature = "cuda"))]
pub fn gpu_pool_usage(_: &Device) -> Option<(u64, u64)> {
    None
}

/// Has the GPU memory pool hand back what it holds beyond `bytes` at every synchronisation, instead of keeping
/// everything freed (`tune_cuda`).
#[cfg(feature = "cuda")]
pub fn cap_gpu_pool(dev: &Device, bytes: u64) {
    use candle_core::cuda::cudarc::driver::{result, sys};
    let Device::Cuda(d) = dev else { return };
    unsafe {
        let pool = paging::pool().or_else(|| result::device::get_default_mem_pool(d.cuda_stream().context().cu_device()).ok());
        if let Some(pool) = pool {
            let mut keep = bytes;
            let _ = result::mem_pool::set_attribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut keep as *mut u64 as *mut _);
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub fn cap_gpu_pool(_: &Device, _: u64) {}

/// Bytes free for new tensors on `dev`: free GPU memory (plus available RAM, which it pages to, with
/// `--gpu-paging`), or available RAM for the CPU. None if unknown.
fn free_memory(dev: &Device) -> Option<usize> {
    match dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => {
            let gpu = d.cuda_stream().context().mem_get_info().ok().map(|(free, _)| free)?;
            let paged = if paging::pool().is_some() { free_memory(&Device::Cpu).unwrap_or(0) } else { 0 };
            Some(gpu + paged)
        }
        Device::Cpu => {
            let info = std::fs::read_to_string("/proc/meminfo").ok()?;
            let kb: usize = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
            Some(kb * 1024)
        }
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

fn word_score(a: WordScoreArgs) -> Result<()> {
    let (model, tok) = load(&a.common)?;
    let dev = model.device.clone();
    let text = std::fs::read_to_string(&a.eval).with_context(|| format!("reading {}", a.eval.display()))?;
    let mut mid = text.len() / 2;
    while !text.is_char_boundary(mid) {
        mid += 1;
    }
    let cases = tiny::word_cases(&text[mid..], a.words);
    let wt = tiny::WordTokens::new(&tok, model.cfg.vocab_size, |i| Some(i as u32));
    let none = Masks::none(model.cfg.num_hidden_layers);
    let fwd = |x: &Tensor| model.forward(x, &none, None);
    let enc = |t: &str| Ok(tok.encode(t, false).map_err(anyhow::Error::msg)?.get_ids().to_vec());
    println!("{} on {} places in the second half of {}, {} tokens of context:", a.common.model, cases.len(), a.eval.display(), a.context);
    for letters in [0, 1] {
        let t = std::time::Instant::now();
        let (t1, t3) = tiny::word_accuracy_typed(&fwd, &dev, &enc, &wt, &cases, a.context, letters)?;
        let what = if letters == 0 { "nothing typed" } else { "first letter typed" };
        println!("  {what:19} top-1 {:.1}%  top-3 {:.1}%  ({:.0} s)", 100.0 * t1, 100.0 * t3, t.elapsed().as_secs_f64());
    }
    Ok(())
}

fn load(common: &Common) -> Result<(Model, Tokenizer)> {
    load_as(common, None)
}

/// Whether `model` names a folder on disk rather than a Hugging Face id.
fn is_local(model: &str) -> bool {
    Path::new(model).is_dir()
}

/// One of `model`'s files: from its folder when it is a local one, else from Hugging Face (downloaded once).
fn model_file(model: &str, file: &str) -> Result<PathBuf> {
    if is_local(model) {
        let p = Path::new(model).join(file);
        if !p.is_file() {
            bail!("{} not found", p.display());
        }
        return Ok(p);
    }
    let repo = hf_hub::api::sync::Api::new()?.model(model.to_string());
    repo.get(file).with_context(|| format!("fetching {file} of {model} from Hugging Face"))
}

fn load_config(model: &str) -> Result<Config> {
    let dir = Path::new(model);
    if export::CompactModel::is_compact_dir(dir) {
        bail!("{model} is a model saved by `search --export`; only `bench` can run it");
    }
    if tiny::is_student(dir) {
        return Ok(serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?);
    }
    if is_local(model) && !dir.join("config.json").is_file() {
        bail!("{model} is a folder but has no config.json; a model folder needs config.json, tokenizer.json and model.safetensors");
    }
    let raw = std::fs::read(model_file(model, "config.json")?)?;
    let json: serde_json::Value = serde_json::from_slice(&raw)?;
    let kind = json["model_type"].as_str().unwrap_or("unknown");
    if kind == "qwen3_5_text" {
        // Qwen3.5 as the chat page stores it (`chat-export --rust-model`): this tool's own config.
        let cfg: Config = serde_json::from_value(json)?;
        if cfg.hybrid.is_none() {
            bail!("{model} is a qwen3_5_text model without its layers' description (write it with chat-export --rust-model)");
        }
        return Ok(cfg);
    }
    if kind == "qwen3_5" {
        bail!("{model} is Qwen3.5 as Hugging Face stores it: write it as the chat page stores it first, with chat-export --model {model} --rust-model <folder>, and give that folder");
    }
    if kind != "llama" && kind != "qwen3" {
        bail!("{model} is a {kind:?} model; only Llama-architecture models (model_type \"llama\" or \"qwen3\") are supported");
    }
    // Qwen3 is Llama with a norm on each head's queries and keys; biases or a sliding window would be more.
    if json["attention_bias"].as_bool() == Some(true) || json["use_sliding_window"].as_bool() == Some(true) {
        bail!("{model} uses attention biases or a sliding window, which aren't supported");
    }
    let qk_norm = kind == "qwen3";
    let mut cfg: Config = serde_json::from_value(json)?;
    cfg.qk_norm = qk_norm;
    if let Some(r) = cfg.rope_scaling.as_ref().filter(|r| !model::RopeScaling::SUPPORTED.contains(&r.rope_type.as_str())) {
        bail!("{model} uses {:?} rope scaling; only {} are supported", r.rope_type, model::RopeScaling::SUPPORTED.join(", "));
    }
    Ok(cfg)
}

/// Loads the model in `dtype`, or by default bf16 on the GPU and f32 on the CPU.
fn load_as(common: &Common, dtype: Option<DType>) -> Result<(Model, Tokenizer)> {
    if tiny::is_student(Path::new(&common.model)) {
        return load_student(common, dtype);
    }
    let dev = device(common.gpu)?;
    let model = common.model.as_str();
    let cfg = load_config(model)?;
    let tokenizer = Tokenizer::from_file(model_file(model, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
    let weights = weight_files(model)?;
    let dtype = dtype.unwrap_or(if dev.is_cuda() { DType::BF16 } else { DType::F32 });
    // BASE_BITS=4: every layer's matrices rounded as the chat page stores them (`tiny::round4`), so any command
    // measures the base, and packages on it, as the page runs them.
    if cfg.hybrid.is_some() && std::env::var_os("BASE_BITS").is_some() {
        eprintln!("BASE_BITS=4: {model} holds the chat page's 4-bit weights already");
    }
    if let Some(bits) = std::env::var_os("BASE_BITS").filter(|_| cfg.hybrid.is_none()) {
        if bits != "4" {
            bail!("BASE_BITS={}: only 4 is supported", bits.to_string_lossy());
        }
        let mut ts = std::collections::HashMap::new();
        for f in &weights {
            for (name, t) in candle_core::safetensors::load(f, &Device::Cpu)? {
                let proj = name.starts_with("model.layers.") && name.ends_with("_proj.weight");
                let t = if proj { tiny::round4(&t)? } else { t };
                ts.insert(name, t.to_dtype(dtype)?.to_device(&dev)?);
            }
        }
        eprintln!("BASE_BITS=4: {model}'s layer matrices rounded to 4 bits");
        return Ok((Model::load(&cfg, VarBuilder::from_tensors(ts, dtype, &dev))?, tokenizer));
    }
    // QUANT=q8: the layers' matrices at 8 bits on the GPU (`model::proj`), for commands that only run the model.
    if let Some(q) = std::env::var_os("QUANT") {
        if q != "q8" {
            bail!("QUANT={}: only q8 is supported", q.to_string_lossy());
        }
    }
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weights, dtype, &dev)? };
    let m = Model::load(&cfg, vb)?;
    if model::quant_q8() && dev.is_cuda() {
        // Each matrix went to the GPU at bf16 first; give those back.
        trim_gpu_pool(&dev);
        eprintln!("QUANT=q8: {model}'s layer matrices at 8 bits");
    }
    Ok((m, tokenizer))
}

/// The safetensors files holding `model`'s weights, downloading any not cached yet.
fn weight_files(model: &str) -> Result<Vec<PathBuf>> {
    if let Ok(p) = model_file(model, "model.safetensors") {
        return Ok(vec![p]);
    }
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(model_file(model, "model.safetensors.index.json")?)?)?;
    let mut files: Vec<String> =
        index["weight_map"].as_object().context("bad safetensors index")?.values().filter_map(|v| v.as_str().map(String::from)).collect();
    files.sort();
    files.dedup();
    files.iter().map(|f| model_file(model, f)).collect()
}

/// Checks that `model` can be loaded and downloads its files, without loading the weights. Returns the
/// bytes of weights loading will need in bf16, for checking they fit.
fn prefetch(model: &str) -> Result<usize> {
    let cfg = load_config(model)?;
    if !tiny::is_student(Path::new(model)) {
        model_file(model, "tokenizer.json")?;
        weight_files(model)?;
    }
    Ok(2 * cfg.total_params())
}

/// One model per tokenizer family the GUI offers, for finding the teacher of students saved before
/// `Vocab::teacher` was recorded.
const TEACHER_FAMILIES: [&str; 2] = ["HuggingFaceTB/SmolLM2-135M", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"];

/// Ordinary English and shell-manual text: a student's vocabulary covers most of it in its teacher's tokenizer,
/// and little of it in any other.
const SAMPLE_TEXT: &str = "The shell reads its input from a file, from a string, or from the user's terminal. \
    It breaks the input into words and operators, then expands them and runs the command. When the command \
    finishes, the shell waits for the next line. This is the way most people use a computer every day: they \
    type a short instruction, look at what comes back, and decide what to do next. You can set options in a \
    configuration file, and the program will read them when it starts.\n\n";

/// The teacher a student was distilled from (its id or folder) and that teacher's tokenizer. Students that
/// don't record it get the tokenizer family whose encoding of sample text their vocabulary covers best.
fn student_teacher(dir: &Path, vocab: &tiny::Vocab) -> Result<(String, Tokenizer)> {
    // get_vocab_size(true) rebuilds the whole vocabulary, so ask once per tokenizer.
    let fits = |tok: &Tokenizer| {
        let size = tok.get_vocab_size(true);
        vocab.teacher_ids[1..].iter().all(|&t| (t as usize) < size)
    };
    if let Some(t) = &vocab.teacher {
        let tok = Tokenizer::from_file(model_file(t, "tokenizer.json")?).map_err(anyhow::Error::msg)?;
        if !fits(&tok) {
            bail!("{} has tokens outside {t}'s tokenizer", dir.display());
        }
        return Ok((t.clone(), tok));
    }
    let mut best: Option<(f64, &str, Tokenizer)> = None;
    for family in TEACHER_FAMILIES {
        let Ok(tok) = model_file(family, "tokenizer.json").and_then(|f| Tokenizer::from_file(f).map_err(anyhow::Error::msg)) else { continue };
        if !fits(&tok) {
            continue;
        }
        let ids = tok.encode(SAMPLE_TEXT, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        let coverage = vocab.coverage(&[ids], &vocab.table(tok.get_vocab_size(true)));
        if best.as_ref().is_none_or(|b| coverage > b.0) {
            best = Some((coverage, family, tok));
        }
    }
    match best {
        Some((c, family, tok)) if c >= 0.6 => Ok((family.to_string(), tok)),
        _ => bail!("{} doesn't record its teacher, and no known tokenizer ({}) matches its vocabulary", dir.display(), TEACHER_FAMILIES.join(", ")),
    }
}

/// Loads a tiny student saved by `tiny` with its teacher's tokenizer; the model maps the tokenizer's ids to
/// its own smaller vocabulary, so it runs on text like any other model.
fn load_student(common: &Common, dtype: Option<DType>) -> Result<(Model, Tokenizer)> {
    let dev = device(common.gpu)?;
    let dir = Path::new(&common.model);
    let cfg = load_config(&common.model)?;
    let vocab: tiny::Vocab = serde_json::from_slice(&std::fs::read(dir.join("vocab.json"))?)?;
    let (_, tokenizer) = student_teacher(dir, &vocab)?;
    let dtype = dtype.unwrap_or(if dev.is_cuda() { DType::BF16 } else { DType::F32 });
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], dtype, &dev)? };
    let mut model = Model::load(&cfg, vb)?;
    model.set_vocab_map(vocab.tokenizer_ids(), tokenizer.get_vocab_size(true))?;
    Ok((model, tokenizer))
}

fn windows(path: &Path, tokenizer: &Tokenizer, common: &Common) -> Result<Vec<Vec<u32>>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ids = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    let mut out: Vec<Vec<u32>> = ids.chunks(common.seq_len).filter(|c| c.len() >= 16).map(<[u32]>::to_vec).collect();
    if let Some(n) = common.max_windows {
        out.truncate(n);
    }
    if out.is_empty() {
        bail!("{} has too little text", path.display());
    }
    Ok(out)
}

fn perplexity(
    model: &Model,
    windows: &[Vec<u32>],
    masks: &Masks,
    mut rec: Option<&mut [LayerStats]>,
    progress: bool,
) -> Result<f64> {
    let (mut nll, mut n) = (0.0f64, 0usize);
    for (i, w) in windows.iter().enumerate() {
        let ids = Tensor::new(w.as_slice(), &model.device)?.unsqueeze(0)?;
        let logits = model.forward(&ids, masks, rec.as_deref_mut())?.squeeze(0)?;
        let logits = logits.narrow(0, 0, w.len() - 1)?.to_dtype(DType::F32)?;
        let targets = Tensor::new(&w[1..], &model.device)?;
        let loss = candle_nn::loss::cross_entropy(&logits, &targets)?.to_scalar::<f32>()?;
        nll += loss as f64 * (w.len() - 1) as f64;
        n += w.len() - 1;
        if progress {
            eprint!("\r  window {}/{}  ", i + 1, windows.len());
        }
    }
    if progress {
        eprintln!();
    }
    Ok((nll / n as f64).exp())
}

fn profile(args: ProfileArgs) -> Result<()> {
    let (model, tokenizer) = load(&args.common)?;
    let data = windows(&args.data, &tokenizer, &args.common)?;
    eprintln!("Profiling {} on {} windows from {}", args.common.model, data.len(), args.data.display());

    let report = build_profile(&model, &data, &args.common.model, &args.data.display().to_string(), true)?;
    print_summary(&report);
    write_out(&args.out, serde_json::to_string(&report)?)?;
    eprintln!("\nWrote {}", args.out.display());
    Ok(())
}

/// Runs `data` through `model`, recording activations, and summarises them as a profile.
fn build_profile(model: &Model, data: &[Vec<u32>], model_id: &str, data_label: &str, progress: bool) -> Result<Profile> {
    let cfg = &model.cfg;
    let mut stats = vec![LayerStats::new(cfg); cfg.num_hidden_layers];
    let ppl = perplexity(model, data, &Masks::none(cfg.num_hidden_layers), Some(&mut stats), progress)?;

    let layers = stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let n = s.tokens as f64;
            let rms: Vec<f32> = s.ffn_sq_sum.iter().map(|x| (x / n).sqrt() as f32).collect();
            let head_rms: Vec<f32> =
                s.head_sq_sum.iter().map(|x| (x / (n * cfg.head_dim() as f64)).sqrt() as f32).collect();
            let wanda = rms.iter().zip(model.down_col_norms(i)?).map(|(a, w)| a * w).collect();
            let head_score = head_rms.iter().zip(model.o_head_norms(i)?).map(|(a, w)| a * w).collect();
            Ok(LayerProfile {
                block_influence: (s.bi_sum / n) as f32,
                ffn_mean_abs: s.ffn_abs_sum.iter().map(|x| (x / n) as f32).collect(),
                ffn_rms: rms,
                ffn_max: s.ffn_max.clone(),
                ffn_wanda: wanda,
                head_rms,
                head_score,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(Profile { model: model_id.to_string(), data: data_label.to_string(), tokens: stats[0].tokens, perplexity: ppl, layers })
}

fn print_summary(p: &Profile) {
    println!("\n{} | {} tokens | perplexity {:.2}\n", p.model, p.tokens, p.perplexity);
    // FFN columns: what share of the layer's total neuron importance the weakest half and the top 1% hold.
    // A low bottom-half share means lots of cheap-to-prune neurons; a high top-1% share means a few critical ones.
    println!("layer  block-infl  ffn: bottom50%  top1%   heads: weakest(score)  strongest(score)");
    for (i, l) in p.layers.iter().enumerate() {
        let mut s = l.ffn_wanda.clone();
        s.sort_by(f32::total_cmp);
        let (n, total) = (s.len(), s.iter().sum::<f32>());
        let bottom = 100.0 * s[..n / 2].iter().sum::<f32>() / total;
        let top = 100.0 * s[n - n / 100..].iter().sum::<f32>() / total;
        let (lo, hi) = argminmax(&l.head_score);
        println!(
            "{i:>5}  {:>10.4}  {bottom:>12.1}%  {top:>5.1}%   h{lo:<3}({:>7.3})        h{hi:<3}({:>7.3})",
            l.block_influence, l.head_score[lo], l.head_score[hi],
        );
    }
    let mut order: Vec<usize> = (1..p.layers.len() - 1).collect();
    order.sort_by(|&a, &b| p.layers[a].block_influence.total_cmp(&p.layers[b].block_influence));
    println!("\nLayers changing the residual stream least (drop candidates): {:?}", &order[..order.len().min(6)]);
}


fn argminmax(v: &[f32]) -> (usize, usize) {
    let lo = (0..v.len()).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let hi = (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    (lo, hi)
}

/// Tiny deterministic RNG so random baselines are reproducible without another dependency.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn ablate(args: AblateArgs) -> Result<()> {
    let p: Profile = serde_json::from_slice(&std::fs::read(&args.profile)?)
        .with_context(|| format!("reading {}; run `profile` first", args.profile.display()))?;
    if p.model != args.common.model {
        bail!("profile is for {}, but --model is {}", p.model, args.common.model);
    }
    let (model, tokenizer) = load(&args.common)?;
    let cfg = model.cfg.clone();
    let n_layers = cfg.num_hidden_layers;
    let data = windows(&args.eval, &tokenizer, &args.common)?;
    let mut rng = Lcg(42);
    // With --random every score is replaced by noise, so the same selection logic picks at random.
    let mut score = |s: f32| if args.random { rng.next() } else { s };

    let mut masks = Masks::none(n_layers);
    let mut removed = 0usize;

    let mut drop = args.drop_layers.clone();
    if args.drop_auto > 0 {
        let mut order: Vec<(usize, f32)> =
            (1..n_layers - 1).map(|i| (i, score(p.layers[i].block_influence))).collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        drop.extend(order.iter().take(args.drop_auto).map(|&(i, _)| i));
    }
    drop.sort();
    drop.dedup();
    for &i in &drop {
        if i >= n_layers {
            bail!("layer {i} out of range (model has {n_layers})");
        }
        masks.skip[i] = true;
        removed += cfg.params_per_layer();
    }

    if args.ffn_prune > 0.0 {
        let k = (args.ffn_prune.clamp(0.0, 1.0) * cfg.intermediate_size as f32) as usize;
        for i in (0..n_layers).filter(|i| !masks.skip[*i]) {
            let s = match args.score {
                Score::Wanda => &p.layers[i].ffn_wanda,
                Score::MeanAbs => &p.layers[i].ffn_mean_abs,
            };
            let mut order: Vec<(usize, f32)> = s.iter().map(|&x| score(x)).enumerate().collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut m = vec![1f32; cfg.intermediate_size];
            for &(j, _) in &order[..k] {
                m[j] = 0.0;
            }
            masks.ffn[i] = Some(Tensor::new(m, &model.device)?.to_dtype(model_dtype(&model))?);
            removed += k * cfg.params_per_neuron();
        }
    }

    if args.head_prune > 0 {
        // Raw head scores grow with depth along with the residual stream, so rank each head
        // relative to the mean head of its own layer; otherwise the early layers get wiped out.
        let mut all: Vec<(usize, usize, f32)> = (0..n_layers)
            .filter(|i| !masks.skip[*i])
            .flat_map(|i| {
                let s = &p.layers[i].head_score;
                let mean = s.iter().sum::<f32>() / s.len() as f32;
                s.iter().enumerate().map(move |(h, &x)| (i, h, x / mean)).collect::<Vec<_>>()
            })
            .map(|(i, h, s)| (i, h, score(s)))
            .collect();
        all.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut hm = vec![vec![1f32; cfg.num_attention_heads]; n_layers];
        for &(i, h, _) in all.iter().take(args.head_prune) {
            hm[i][h] = 0.0;
            removed += cfg.params_per_head();
        }
        for (i, m) in hm.into_iter().enumerate() {
            if m.contains(&0.0) {
                masks.heads[i] = Some(Tensor::new(m, &model.device)?.to_dtype(model_dtype(&model))?);
            }
        }
    }

    eprintln!("Comparing with the original on {} ({} windows)", args.eval.display(), data.len());
    let none = Masks::none(n_layers);
    let cmp = metrics::compare(&data, &model.device, |ids| model.forward(ids, &none, None), |ids| model.forward(ids, &masks, None))?;
    let (base, pruned) = (cmp.base_ppl, cmp.ppl);

    println!("\nselection:        {}", if args.random { "RANDOM (control)" } else { "profile-guided" });
    if !drop.is_empty() {
        println!("dropped layers:   {drop:?}");
    }
    println!(
        "params removed:   {:.1}M of {:.1}M ({:.1}%)",
        removed as f64 / 1e6,
        cfg.total_params() as f64 / 1e6,
        100.0 * removed as f64 / cfg.total_params() as f64
    );
    println!("perplexity:       {base:.2} -> {pruned:.2}  ({:+.1}%)", 100.0 * (pruned / base - 1.0));
    println!("vs original:      KL {:.3} nats/token, same top-1 token {:.1}% of the time", cmp.kl, 100.0 * cmp.top1);
    Ok(())
}

fn model_dtype(model: &Model) -> DType {
    if model.device.is_cuda() { DType::BF16 } else { DType::F32 }
}

const VIEWER: &str = include_str!("../../../front-end/viewer/template.html");

fn report(args: ReportArgs) -> Result<()> {
    // Three decimals keeps the file small; scores are only compared on a log color scale.
    let round = |v: &[f32]| v.iter().map(|x| (*x as f64 * 1000.0).round() / 1000.0).collect::<Vec<_>>();
    let profiles = args
        .profiles
        .iter()
        .map(|path| {
            let p: Profile = serde_json::from_slice(&std::fs::read(path)?)
                .with_context(|| format!("reading {}", path.display()))?;
            Ok(serde_json::json!({
                "name": path.file_stem().map(|s| s.to_string_lossy()).unwrap_or_default(),
                "model": p.model,
                "data": p.data,
                "tokens": p.tokens,
                "perplexity": p.perplexity,
                "bi": p.layers.iter().map(|l| l.block_influence).collect::<Vec<_>>(),
                "ffn": p.layers.iter().map(|l| round(&l.ffn_wanda)).collect::<Vec<_>>(),
                "heads": p.layers.iter().map(|l| round(&l.head_score)).collect::<Vec<_>>(),
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    // `</` inside the inline JSON would end the <script> element early.
    let data = serde_json::to_string(&profiles)?.replace("</", "<\\/");
    let html = format!(
        "<!doctype html>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n{}",
        VIEWER.replace("__PROFILES__", &data)
    );
    write_out(&args.out, html)?;
    println!("Wrote {} ({} profiles). Open it in a browser.", args.out.display(), profiles.len());
    Ok(())
}

fn gui(args: GuiArgs) -> Result<()> {
    if args.profiles.is_empty() {
        if args.added.is_some() {
            bail!("--added needs the profiles of the model it was trained on");
        }
        let l = gui::load_model(&args.model, args.gpu, &mut |s| eprintln!("{s}"))?;
        return gui::run(l.profiles, l.model, l.tok);
    }
    let mut profiles = Vec::new();
    for path in &args.profiles {
        let p: Profile = serde_json::from_slice(&std::fs::read(path)?)
            .with_context(|| format!("reading {}", path.display()))?;
        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        profiles.push((name, p));
    }
    let model_id = profiles[0].1.model.clone();
    if let Some((name, p)) = profiles.iter().find(|(_, p)| p.model != model_id) {
        bail!("{name} profiles {}, but the first profile is for {model_id}", p.model);
    }
    eprintln!("Loading {model_id} weights{}...", if args.gpu { " onto the GPU" } else { "" });
    let common = Common { model: model_id, seq_len: 256, max_windows: None, gpu: args.gpu };
    let (mut model, tokenizer) = load(&common)?;
    if let Some(path) = &args.added {
        model.load_added(path).with_context(|| format!("loading {}", path.display()))?;
    }
    gui::run(profiles, model, tokenizer)
}

fn merge(args: MergeArgs) -> Result<()> {
    let settings = merge::Settings {
        common: args.common,
        data: args.data,
        eval: args.eval,
        size: args.size,
        counts: args.groups,
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = merge::run(&settings, &stop, |e| match e {
        merge::Event::Status(s, _) => eprintln!("{s}"),
        merge::Event::Base(_) | merge::Event::Row(_) => {}
    })?;
    let cfg = load_config(&settings.common.model)?;
    let (base, size) = (o.base, settings.size);
    println!("\n{} | groups of {size} -> 1 | baseline perplexity {base:.2}", settings.common.model);
    println!("err = FFN output error on the calibration text (mean over layers, % of output energy)");
    println!("KL = divergence from the original's predictions (nats/token); top-1 = same most likely token as the original\n");
    print!("groups/layer  neurons gone  params gone ");
    for m in merge::METHODS {
        print!(" | {:^42}", m.name());
    }
    println!();
    for r in &o.rows {
        let params = (r.removed * cfg.params_per_neuron() * cfg.num_hidden_layers) as f64;
        print!(
            "{:>12}  {:>5} ({:>4.1}%)  {:>9.1}% ",
            r.groups,
            r.removed,
            100.0 * r.removed as f64 / cfg.intermediate_size as f64,
            100.0 * params / cfg.total_params() as f64
        );
        for m in 0..merge::METHODS.len() {
            print!(" | {:>7.2} {:>+6.0}% e{:>4.1} KL {:.3} top-1 {:>4.1}%", r.ppl[m], 100.0 * (r.ppl[m] / base - 1.0), r.err[m], r.kl[m], 100.0 * r.top1[m]);
        }
        println!();
    }
    Ok(())
}

fn linearize(args: LinearizeArgs) -> Result<()> {
    let mut ranks = Vec::new();
    for r in &args.ranks {
        ranks.push(parse_rank(r).with_context(|| format!("bad rank {r:?}: use a number or `full`"))?);
    }
    let settings = linearize::Settings { common: args.common, data: args.data, eval: args.eval, ranks, layers: args.layers };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = linearize::run(&settings, &stop, |e| {
        if let linearize::Event::Status(s, _) = e {
            eprintln!("{s}");
        }
    })?;
    let cfg = load_config(&settings.common.model)?;
    let rank_name = |r: usize| if r >= cfg.hidden_size { "full".to_string() } else { format!("r{r}") };
    println!("\n{} | baseline perplexity {:.2}", settings.common.model, o.base);
    println!("\nPer layer: FFN output variance a linear map misses (1 - R², positions after the first),");
    println!("and calibration perplexity with only that layer's FFN replaced (original {:.2})", o.calib_base);
    print!("layer");
    for &r in &o.ranks {
        print!("  {:>16}", rank_name(r));
    }
    println!();
    for l in 0..o.layer_err.len() {
        print!("{l:>5}");
        for ri in 0..o.ranks.len() {
            print!("  {:>5.1}% {:>9.2}", o.layer_err[l][ri], o.layer_ppl[l][ri]);
        }
        println!();
    }
    println!("\nreplaced FFNs, least damaging first");
    println!("rank   layers  params gone   perplexity           KL   top-1   replaced");
    for r in &o.rows {
        println!(
            "{:<5}  {:>6}  {:>10.1}%   {:>7.2} ({:>+5.0}%)  {:>5.3}  {:>5.1}%  {:?}",
            rank_name(r.rank),
            r.replaced.len(),
            100.0 * r.params_removed as f64 / cfg.total_params() as f64,
            r.ppl,
            100.0 * (r.ppl / o.base - 1.0),
            r.kl,
            100.0 * r.top1,
            r.replaced
        );
    }
    Ok(())
}

fn depth(args: DepthArgs) -> Result<()> {
    let s = depth::Settings { common: args.common, data: args.data, eval: args.eval, ppl: !args.no_ppl };
    let r = depth::run(&s, &mut |m| eprintln!("{m}"))?;
    write_out(&args.out, serde_json::to_string_pretty(&r)?)?;
    let nl = r.swap.len();
    let mean3 = |c: [f64; 3]| c.iter().sum::<f64>() / 3.0;
    let base = r.base_ppl.map_or(String::new(), |p| format!(" | baseline perplexity {p:.2}"));
    println!("\n{} | {} held-out tokens{base} | full results in {}", r.model, r.tokens, args.out.display());

    println!("\nSwap error: layer l's FFN output (row) computed by layer j's FFN (column) from layer l's input,");
    println!("% of the output's energy. 0 = identical, 100 = no better than no FFN, + = over 999.\n");
    print!("    ");
    for j in 0..nl {
        print!("{j:>4}");
    }
    println!();
    for (l, row) in r.swap.iter().enumerate() {
        print!("{l:>4}");
        for &e in row {
            if e > 999.0 { print!("   +") } else { print!("{e:>4.0}") }
        }
        println!();
    }

    println!("\nAdjacent layers. swap: error of the next layer's FFN standing in for this one, as is / with the best");
    println!("single scale. |corr|: activation correlation of neurons matched one to one on the calibration text, of");
    println!("neurons with the same index, and of each neuron's best partner. cos: gate/up/down weight similarity.\n");
    println!("layers    swap as is / scaled    |corr| matched  same index  best   >0.5    cos matched      cos by index");
    for p in &r.pairs {
        let (l, c, u) = (p.layer, p.cos_aligned, p.cos_unaligned);
        println!(
            "{:>3}->{:<3} {:>8.0}% {:>8.0}%      {:>10.3} {:>11.3} {:>5.3} {:>5.0}%    {:.2}/{:.2}/{:.2}   {:.2}/{:.2}/{:.2}",
            l, l + 1, r.swap[l][l + 1], r.swap_scaled[l][l + 1], p.corr_matched, p.corr_same_index, p.corr_best, 100.0 * p.strong,
            c[0], c[1], c[2], u[0], u[1], u[2]
        );
    }

    println!("\nInner layers: the FFN replaced by the previous layer's, the next layer's, or the mean of both");
    println!("(neurons matched by index or by correlation). err: output error as above. cos: weight similarity to");
    println!("the layer's own (mean of gate/up/down). Perplexity change and KL (nats/token) on the held-out text.\n");
    print!("layer |        err: prev   next  mean idx  mean matched |  cos: prev  mean idx  mean matched");
    if s.ppl {
        print!(" | no FFN        prev          mean idx      mean matched");
    }
    println!();
    for i in &r.inner {
        let l = i.layer;
        print!(
            "{l:>5} | {:>14.0}% {:>5.0}% {:>8.0}% {:>12.0}% | {:>10.2} {:>9.2} {:>13.2}",
            r.swap[l][l - 1], r.swap[l][l + 1], i.err_mean_naive, i.err_mean_aligned,
            mean3(i.cos_prev), mean3(i.cos_mean_naive), mean3(i.cos_mean_aligned)
        );
        for c in [i.drop, i.prev, i.mean_naive, i.mean_aligned].into_iter().flatten() {
            print!(" | {:>+6.1}% {:.3}", 100.0 * (c.ppl / c.base_ppl - 1.0), c.kl);
        }
        println!();
    }
    Ok(())
}

fn attn(args: AttnArgs) -> Result<()> {
    let settings = attn::Settings { common: args.common, data: args.data, eval: args.eval, heads: args.heads };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = attn::run(&settings, &stop, |e| {
        if let attn::Event::Status(s, _) = e {
            eprintln!("{s}");
        }
    })?;
    let cfg = load_config(&settings.common.model)?;
    let attn_total = attn::attn_params(&cfg) * cfg.num_hidden_layers;
    println!("\n{} | baseline perplexity {:.2}", settings.common.model, o.base);
    println!("err = attention output error on the calibration text (mean over layers, % of output energy)");
    println!("KL = divergence from the original's predictions (nats/token); top-1 = same most likely token as the original\n");
    print!("heads/layer  attn params gone  model params gone ");
    for m in attn::METHODS {
        print!(" | {:^42}", m.name());
    }
    println!();
    for r in &o.rows {
        print!(
            "{:>11}  {:>15.1}%  {:>16.1}% ",
            r.heads,
            100.0 * r.params_removed as f64 / attn_total as f64,
            100.0 * r.params_removed as f64 / cfg.total_params() as f64
        );
        for m in 0..attn::METHODS.len() {
            let err = r.err.get(m).map_or("      ".to_string(), |e| format!("e{e:>4.1}"));
            print!(" | {:>7.2} {:>+6.0}% {err} KL {:.3} top-1 {:>4.1}%", r.ppl[m], 100.0 * (r.ppl[m] / o.base - 1.0), r.kl[m], 100.0 * r.top1[m]);
        }
        println!();
    }
    Ok(())
}

fn search(args: SearchArgs) -> Result<()> {
    let settings = search::Settings {
        common: args.common,
        data: args.data,
        eval: args.eval,
        groups: args.groups,
        lin_rank: args.lin_rank,
        lin_layers: args.lin_layers,
        heads: args.heads,
    };
    let cfg = load_config(&settings.common.model)?;
    let pct = |p: usize| 100.0 * p as f64 / cfg.total_params() as f64;
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = search::run(&settings, &stop, |e| match e {
        search::Event::Status(s, _) if !s.starts_with("Candidate") => eprintln!("{s}"),
        search::Event::Candidate(c) => {
            eprintln!("  validation ppl {:>7.2}  -{:>4.1}% params  {}", c.val_ppl, pct(c.params_removed), c.describe())
        }
        _ => {}
    })?;
    println!(
        "\n{} | {} candidates | original perplexity {:.2} (validation) / {:.2} (test)",
        settings.common.model,
        o.candidates.len(),
        o.base_val,
        o.base_test
    );
    println!("\nPareto-optimal models (nothing else is both smaller and better on validation):");
    println!("params gone   validation          test                 KL    top-1   configuration");
    let mut front: Vec<&search::Candidate> = o.candidates.iter().filter(|c| c.pareto).collect();
    front.sort_by_key(|c| c.params_removed);
    for c in &front {
        let test = c.test_ppl.map_or("     -".into(), |t| format!("{t:>6.2} ({:>+5.1}%)", 100.0 * (t / o.base_test - 1.0)));
        let kl = c.test_kl.map_or("    -".into(), |k| format!("{k:>5.3}"));
        let top1 = c.test_top1.map_or("    -".into(), |t| format!("{:>5.1}%", 100.0 * t));
        println!(
            "{:>10.1}%   {:>6.2} ({:>+5.1}%)   {test:<18}  {kl}  {top1}  {}",
            pct(c.params_removed),
            c.val_ppl,
            100.0 * (c.val_ppl / o.base_val - 1.0),
            c.describe()
        );
    }
    match o.best_within(args.max_increase / 100.0) {
        Some(c) => println!(
            "\nBest within +{}% validation perplexity: {} -> {:.1}% fewer params, test perplexity {}",
            args.max_increase,
            c.describe(),
            pct(c.params_removed),
            c.test_ppl.map_or("-".into(), |t| format!("{t:.2} ({:+.1}%)", 100.0 * (t / o.base_test - 1.0)))
        ),
        None => println!("\nNo candidate stays within +{}% validation perplexity.", args.max_increase),
    }
    write_out(&args.out, serde_json::to_string_pretty(&o.candidates)?)?;
    println!("Wrote all {} candidates to {}", o.candidates.len(), args.out.display());

    let Some(pick) = o.best_within(args.max_increase / 100.0) else { return Ok(()) };
    if args.heal == 0 {
        if let Some(dir) = &args.export {
            // Masks from an f32 copy: in bf16, low-rank weights can't be told apart from full-rank ones.
            let common = Common { gpu: false, ..settings.common.clone() };
            let (model, _) = load_as(&common, Some(DType::F32))?;
            let masks = o.masks(&model, pick)?;
            eprintln!("\nExporting to {}", dir.display());
            println!("{} Try: activation-profiler bench {} --eval <text> --gpu", export_model(&model, &masks, &settings.common.model, dir)?, dir.display());
        }
        return Ok(());
    }
    println!("\nHealing: {}", pick.describe());
    let (model, _) = load(&settings.common)?;
    let masks = o.masks(&model, pick)?;
    drop(model);
    let heal_settings = heal::Settings {
        common: settings.common.clone(),
        data: settings.data.clone(),
        eval: settings.eval.clone(),
        steps: args.heal,
        batch: 4,
        lr: args.heal_lr,
        eval_every: 25,
    };
    let steps = args.heal;
    let h = heal::run(&heal_settings, masks, &stop, |e| match e {
        heal::Event::Status(s) => eprintln!("{s}"),
        heal::Event::Started { trainable, base, before, .. } => eprintln!(
            "Fine-tuning {:.1}M weights; validation perplexity original {base:.2}, compressed {before:.2}",
            trainable as f64 / 1e6
        ),
        heal::Event::Step { step, loss } => eprint!("\r  step {step}/{steps}  training ppl {:.2}  ", (loss as f64).exp()),
        heal::Event::Eval { ppl, saved, .. } => eprintln!("validation ppl {ppl:.2}{}", if saved { " (best, kept)" } else { "" }),
    })?;
    let (base, before, after) = h.test;
    println!(
        "\nTest perplexity: original {base:.2} | compressed {before:.2} ({:+.1}%) | healed {after:.2} ({:+.1}%), best at step {}",
        100.0 * (before / base - 1.0),
        100.0 * (after / base - 1.0),
        h.best.1
    );
    let (cb, ca) = h.test_cmp;
    println!(
        "Against the original: KL {:.3} -> {:.3} nats/token, same top-1 token {:.1}% -> {:.1}%",
        cb.kl,
        ca.kl,
        100.0 * cb.top1,
        100.0 * ca.top1
    );
    if let Some(dir) = &args.export {
        eprintln!("\nExporting to {}", dir.display());
        println!("{} Try: activation-profiler bench {} --eval <text> --gpu", export_model(&h.model, &h.masks, &settings.common.model, dir)?, dir.display());
    }
    Ok(())
}

/// Saves `model` run with `masks` as a physically smaller model in `dir`; returns a line saying how big it is.
fn export_model(model: &Model, masks: &Masks, model_id: &str, dir: &Path) -> Result<String> {
    let compact = export::CompactModel::from_masked(model, masks, model_id)?;
    save_compact(&compact, model.cfg.total_params(), dir)
}

/// Saves a built compressed model (with its original's tokenizer) in `dir`; `before` is the original's size.
fn save_compact(compact: &export::CompactModel, before: usize, dir: &Path) -> Result<String> {
    compact.save(dir, DType::BF16, Some(&model_file(&compact.spec.source, "tokenizer.json")?))?;
    let after = compact.params();
    let size = std::fs::metadata(dir.join("model.safetensors"))?.len();
    Ok(format!(
        "Exported {} layers to {}: {:.1}M -> {:.1}M params ({:.1}% fewer), {:.0} MB in bf16.",
        compact.cfg.num_hidden_layers,
        dir.display(),
        before as f64 / 1e6,
        after as f64 / 1e6,
        100.0 * (1.0 - after as f64 / before as f64),
        size as f64 / 1e6,
    ))
}

fn train(args: TrainArgs) -> Result<()> {
    if !args.common.gpu {
        eprintln!("Training on the CPU will be slow; pass --gpu to use CUDA.");
    }
    if args.eval.is_none() {
        eprintln!("No --eval text given: saving after the last step, with no check for over-training.");
    }
    let n_layers = load_config(&args.common.model)?.num_hidden_layers;
    let after = if args.after.is_empty() { train::spread(n_layers, args.add) } else { args.after.clone() };
    let (n_added, after_desc) = (after.len(), format!("{after:?}"));
    let (data, eval, out, steps) = (args.data.clone(), args.eval.clone(), args.out.clone(), args.steps);
    let settings = train::Settings {
        common: args.common,
        data: args.data,
        eval: args.eval,
        after,
        steps: args.steps,
        batch: args.batch,
        lr: args.lr,
        eval_every: args.eval_every,
        out: args.out,
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = train::run(&settings, &stop, |e| match e {
        train::Event::Status(s) => eprintln!("{s}"),
        train::Event::Started { trainable, windows, .. } => eprintln!(
            "Added {n_added} layers (after {after_desc}): {:.1}M trainable params, the rest stay frozen. Training on {windows} windows from {}",
            trainable as f64 / 1e6,
            data.display()
        ),
        train::Event::Step { step, loss } => eprint!("\r  step {step}/{steps}  training loss {loss:.3} (ppl {:.2})  ", loss.exp()),
        train::Event::Eval { ppl, saved, .. } => {
            eprintln!("held-out ppl {ppl:.2} ({})", if saved { "best so far, saved" } else { "worse than best" })
        }
    })?;
    eprintln!();
    match (o.base, o.best) {
        (Some(base), Some((ppl, step))) if step > 0 => println!(
            "\nperplexity on {}:  {base:.2} -> {ppl:.2}  ({:+.1}%), best at step {step}; saved those weights",
            eval.as_ref().unwrap().display(),
            100.0 * (ppl / base - 1.0)
        ),
        (Some(base), _) => println!(
            "\nTraining never beat the original model on {} (perplexity {base:.2}); saved the last step anyway. \
             Try a lower --lr, fewer --steps or more training text.",
            eval.as_ref().unwrap().display()
        ),
        (None, _) => {}
    }
    println!(
        "Wrote {} ({n_added} layers, {:.1} MB). Try them with: activation-profiler gui <profile.json> --added {}",
        out.display(),
        o.trainable as f64 * 4.0 / 1e6,
        out.display()
    );
    Ok(())
}

fn bench(args: BenchArgs) -> Result<()> {
    let settings = bench::Settings {
        dir: args.dir,
        eval: args.eval,
        tasks: args.tasks,
        max_questions: args.max_questions,
        seq_len: args.seq_len,
        max_windows: args.max_windows,
        batch: args.batch,
        decode: args.decode,
        gpu: args.gpu,
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let r = bench::run(&settings, &stop, |bench::Event::Status(s, _)| eprintln!("{s}"))?;
    println!("\n{} -> {} ({})\n", r.source, settings.dir.display(), r.device);
    println!("{:<18}  {:>12}  {:>12}", "", "original", "compressed");
    for row in r.rows() {
        println!("{:<18}  {:>12}  {:>12}  {}", row.0, row.1, row.2, row.3);
    }
    println!("\nPer layer:");
    for (i, l) in r.layer_lines.iter().enumerate() {
        println!("  {i:>3}  {l}");
    }
    Ok(())
}

fn tiny_corpus(args: TinyCorpusArgs) -> Result<()> {
    let settings = tiny::CorpusSettings {
        common: args.common,
        seeds: args.seeds,
        out: args.out,
        tokens: args.tokens,
        batch: args.batch,
        len: args.len,
        seed_len: args.seed_len,
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let bytes = tiny::generate(&settings, &stop, |s, _| eprint!("\r{s}   "))?;
    eprintln!();
    println!("Wrote {} ({:.1} MB)", settings.out.display(), bytes as f64 / 1e6);
    Ok(())
}

fn tiny(args: TinyArgs) -> Result<()> {
    let source = if args.train.is_empty() {
        tiny::Source::Online { seeds: args.seeds, fresh: args.fresh, every: args.every, buffer: args.buffer, warmup: args.warmup }
    } else {
        tiny::Source::Files(args.train.iter().map(PathBuf::from).collect())
    };
    let students = tiny::parse_students(&args.students);
    if students.is_empty() {
        bail!("--students has no valid entries (alphas between 0 and 1, e.g. 0,1,1/0.25)");
    }
    let settings = tiny::Settings {
        common: args.common,
        source,
        eval: args.eval,
        vocab: args.vocab,
        layers: args.layers,
        hidden: args.hidden,
        heads: args.heads,
        kv_heads: args.kv_heads,
        intermediate: args.intermediate,
        steps: args.steps,
        batch: args.batch,
        lr: args.lr,
        students,
        hash_buckets: args.hash_buckets,
        hash_own: args.hash_own,
        ngram_buckets: args.ngram_buckets,
        lexicon: args.lexicon,
        word_weight: args.word_weight,
        prefix_buckets: args.prefix_buckets,
        long_seq: args.long_seq,
        long_steps: args.long_steps,
        eval_every: args.eval_every,
        select_words: args.select_words,
        out: args.out,
        words: args.words,
        init: args.init,
        real: args.real,
        real_share: args.real_share,
        warmup: args.lr_warmup,
        decay: args.decay,
        ema: args.ema,
    };
    // Each student's size as the page would store it.
    let init = settings.init.as_deref().map(tiny::Init::read).transpose()?;
    let hash = tiny::HashSpec { buckets: settings.hash_buckets, own: settings.hash_own, max_features: tiny::MAX_FEATURES };
    for spec in &settings.students {
        let (cfg, hash) = match &init {
            Some(i) => (crate::model::Config { weight_bits: spec.q4.then_some(4), ..i.cfg.clone() }, i.hash),
            None => (tiny::spec_config(&tiny::student_config(&settings, settings.vocab), spec, settings.hidden / settings.heads, settings.ngram_buckets)?, spec.hash.then_some(hash)),
        };
        let (params, bytes) = tiny::student_size(&cfg, hash);
        let over = if bytes > tiny::BUDGET { format!(", over the {}MB budget", tiny::BUDGET / 1_000_000) } else { String::new() };
        eprintln!("Student {}: {:.2}M params, {:.0} KB as stored{over}", spec.name(), params as f64 / 1e6, bytes as f64 / 1e3);
    }
    let stop = std::sync::atomic::AtomicBool::new(false);
    let o = tiny::run(&settings, &stop, |e| match e {
        tiny::Event::Status(s, _) => eprintln!("{s}"),
        tiny::Event::Started { students, .. } => {
            eprintln!("Training {} students side by side:", students.len());
            for (i, s) in students.iter().enumerate() {
                eprintln!("  [{i}] {}", s.name());
            }
        }
        tiny::Event::Eval { student, step, ppl, words, saved } => {
            let w = words.map_or(String::new(), |(t1, t3)| format!(", next word top-1 {:.1}% top-3 {:.1}%", 100.0 * t1, 100.0 * t3));
            eprintln!("  [{student}] step {step}: validation perplexity {ppl:.2}{w}{}", if saved { " (best, kept)" } else { "" })
        }
        tiny::Event::Step { .. } => {}
    })?;
    println!(
        "\nVocabulary {} tokens (covers {:.1}% of training tokens, {:.1}% of test tokens) | {:.2}M training tokens | {} next-word cases | {:.1} min\n",
        o.vocab,
        100.0 * o.coverage.0,
        100.0 * o.coverage.1,
        o.corpus_tokens as f64 / 1e6,
        o.word_cases,
        o.seconds / 60.0
    );
    println!("{:<48} {:>8} {:>9} {:>8} {:>7} {:>7} {:>8} {:>8} {:>9}", "variant", "params", "size", "ppl", "tok@1", "tok@3", "word@1", "word@3", "ms/token");
    for r in &o.rows {
        let size = if r.bytes >= 10_000_000 { format!("{:.0} MB", r.bytes as f64 / 1e6) } else { format!("{:.0} KB", r.bytes as f64 / 1e3) };
        let params = if r.params == 0 { "-".to_string() } else { format!("{:.2}M", r.params as f64 / 1e6) };
        let (ppl, t1, t3) = r.tokens.map_or(("-".into(), "-".into(), "-".into()), |t| {
            (format!("{:.2}", t.ppl), format!("{:.1}%", 100.0 * t.top1), format!("{:.1}%", 100.0 * t.top3))
        });
        let ms = r.ms_per_token.map_or("-".into(), |m| format!("{m:.2}"));
        println!(
            "{:<48} {params:>8} {size:>9} {ppl:>8} {t1:>7} {t3:>7} {:>7.1}% {:>7.1}% {ms:>9}",
            r.name,
            100.0 * r.word_top1,
            100.0 * r.word_top3
        );
    }
    let pct = |(a, b): (f64, f64)| format!("{:.1}% / {:.1}%", 100.0 * a, 100.0 * b);
    for r in o.rows.iter().filter(|r| r.beam.is_some()) {
        println!("  {}: words above from its word head; by beam search over tokens {}", r.name, pct(r.beam.unwrap()));
    }
    for r in &o.rows {
        if let Some((f, beam)) = r.first_letter {
            let b = beam.map_or(String::new(), |b| format!(" (beam search {})", pct(b)));
            println!("  {}: with the first letter typed, word top-1 / top-3 {}{b}", r.name, pct(f));
        }
    }
    std::fs::write(settings.out.join("results.json"), serde_json::to_string_pretty(&o.rows)?)?;
    println!("\nStudents, vocabulary and results.json are in {}", settings.out.display());
    Ok(())
}

#[cfg(test)]
mod hf_tests {
    use super::*;

    /// The first and last positions' logits against Hugging Face transformers', from a case file
    /// `{"model", "ids", "first", "last"}` (written in f32 with `model(ids).logits`). Run with
    /// `HF_CASE=<file> cargo test --release matches_transformers -- --ignored`.
    #[test]
    #[ignore]
    fn matches_transformers() {
        let case: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var("HF_CASE").unwrap()).unwrap()).unwrap();
        let common = Common { model: case["model"].as_str().unwrap().into(), seq_len: 256, max_windows: None, gpu: false };
        let (model, _) = load_as(&common, Some(DType::F32)).unwrap();
        let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let input = Tensor::new(ids.as_slice(), &model.device).unwrap().unsqueeze(0).unwrap();
        let logits = model.forward(&input, &Masks::none(model.cfg.num_hidden_layers), None).unwrap().squeeze(0).unwrap();
        for (row, key) in [(0, "first"), (ids.len() - 1, "last")] {
            let ours = logits.get(row).unwrap().to_vec1::<f32>().unwrap();
            let theirs: Vec<f32> = case[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let diff = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("{key}: largest logit difference {diff:e}");
            assert!(diff < 1e-2, "{key}: {diff}");
        }
    }
    /// `pack-train --long` on Qwen3.5 (the page's weights, `Q35_MODEL` or runs/models/qwen35-page, on the CPU): a piece
    /// read after 200 tokens of context (cached and detached, the DeltaNet layers' state carried) gives the logits one
    /// pass gives, with a package's factors live, and its loss reaches attention's and DeltaNet's factors.
    /// `cargo test --release qwen35_piece -- --ignored`
    #[test]
    #[ignore]
    fn qwen35_piece_after_context_matches_one_pass() {
        use crate::model::KvCache;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let folder = std::env::var("Q35_MODEL").map(PathBuf::from).unwrap_or(root.join("runs/models/qwen35-page"));
        let common = Common { model: folder.display().to_string(), seq_len: 256, max_windows: None, gpu: false };
        let (mut model, _) = load_as(&common, Some(DType::F32)).unwrap();
        let (nl, dev) = (model.cfg.num_hidden_layers, model.device.clone());
        let pack = pack::Package::new(&model, 2, &dev).unwrap();
        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.02, b.shape(), &dev).unwrap()).unwrap();
        }
        let ids: Vec<u32> = (0..300u32).map(|i| 100 + (i * 7919) % 90_000).collect();
        let row = |r: std::ops::Range<usize>| Tensor::new(&ids[r], &dev).unwrap().unsqueeze(0).unwrap();
        let full = model.forward(&row(0..300), &pack.masks(nl, DType::F32).unwrap(), None).unwrap();
        let mut cache = KvCache::new();
        model.forward_cached(&row(0..200), &pack.masks_detached(nl, DType::F32).unwrap(), &mut cache).unwrap();
        cache.detach().unwrap();
        model.grad = true;
        let piece = model.forward_cached(&row(200..300), &pack.masks(nl, DType::F32).unwrap(), &mut cache).unwrap();
        model.grad = false;
        let diff = (&piece - full.narrow(1, 200, 100).unwrap()).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        println!("largest logit difference {diff:e}");
        assert!(diff < 2e-3, "{diff}");
        let grads = piece.sqr().unwrap().mean_all().unwrap().backward().unwrap();
        for want in ["k", "v", "qkv"] {
            let reached = pack.factors.iter().zip(&pack.names).any(|(layer, names)| {
                layer.iter().zip(names).any(|((a, _), n)| *n == want && grads.get(a).is_some_and(|g| g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0))
            });
            assert!(reached, "no gradient reached the {want} factors");
        }
    }

    /// `pack-train --recompute` (`Model::backward_checkpointed`) on Qwen3.5 (the page's weights, `Q35_MODEL` or
    /// runs/models/qwen35-page, on the CPU) gives the loss and every factor's gradient that the plain backward pass
    /// gives: for a window alone, and for a piece read after 96 tokens of context (`--long`); both longer than a DeltaNet chunk.
    /// `cargo test --release qwen35_recompute -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn qwen35_recompute_matches_plain_backward() {
        use crate::model::KvCache;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let folder = std::env::var("Q35_MODEL").map(PathBuf::from).unwrap_or(root.join("runs/models/qwen35-page"));
        let common = Common { model: folder.display().to_string(), seq_len: 256, max_windows: None, gpu: false };
        let (mut model, _) = load_as(&common, Some(DType::F32)).unwrap();
        let (nl, dev) = (model.cfg.num_hidden_layers, model.device.clone());
        let pack = pack::Package::new(&model, 2, &dev).unwrap();
        for (_, b) in pack.factors.iter().flatten() {
            b.set(&Tensor::randn(0f32, 0.02, b.shape(), &dev).unwrap()).unwrap();
        }
        let ids: Vec<u32> = (0..176u32).map(|i| 100 + (i * 7919) % 90_000).collect();
        let row = |r: std::ops::Range<usize>| Tensor::new(&ids[r], &dev).unwrap().unsqueeze(0).unwrap();
        // Next-token cross-entropy on every position, as training's loss.
        let loss_of = |logits: &Tensor, x: &Tensor| -> candle_core::Result<Tensor> {
            let t = x.dim(1)?;
            let lp = candle_nn::ops::log_softmax(&logits.narrow(1, 0, t - 1)?.squeeze(0)?, candle_core::D::Minus1)?;
            lp.gather(&x.narrow(1, 1, t - 1)?.squeeze(0)?.unsqueeze(1)?, 1)?.mean_all()?.neg()
        };
        for prefix in [0usize, 96] {
            let x = row(prefix..176);
            let mut cache = None;
            if prefix > 0 {
                let mut c = KvCache::new();
                model.forward_cached(&row(0..prefix), &pack.masks_detached(nl, DType::F32).unwrap(), &mut c).unwrap();
                c.detach().unwrap();
                cache = Some(c);
            }
            let masks = pack.masks(nl, DType::F32).unwrap();
            model.grad = true;
            let logits = match cache.clone() {
                None => model.forward(&x, &masks, None).unwrap(),
                Some(mut c) => model.forward_cached(&x, &masks, &mut c).unwrap(),
            };
            let plain = loss_of(&logits, &x).unwrap();
            let gp = plain.backward().unwrap();
            drop(logits);
            let vars: Vec<candle_core::Var> = pack.factors.iter().flatten().flat_map(|(a, b)| [a.clone(), b.clone()]).collect();
            let (ck, gc) = model.backward_checkpointed(&x, &masks, cache.as_ref(), &vars, &mut |l| loss_of(l, &x)).unwrap();
            model.grad = false;
            let scalar = |t: &Tensor| t.to_scalar::<f32>().unwrap();
            println!("after {prefix} tokens: loss {} plain, {} recomputed", scalar(&plain), scalar(&ck));
            assert!((scalar(&plain) - scalar(&ck)).abs() < 1e-4);
            let (mut worst, mut n) = (0f32, 0);
            for (a, b) in pack.factors.iter().flatten() {
                for v in [a, b] {
                    let (p, c) = (gp.get(v).expect("plain gradient"), gc.get(v).expect("recomputed gradient"));
                    let scale = scalar(&p.abs().unwrap().max_all().unwrap()).max(1e-12);
                    worst = worst.max(scalar(&(p - c).unwrap().abs().unwrap().max_all().unwrap()) / scale);
                    n += 1;
                }
            }
            println!("  {n} factors: largest gradient difference {worst:e} of the gradient's largest entry");
            assert!(worst < 1e-3, "{worst}");
        }
    }


    /// Qwen3.5 as the page stores it (`chat-export --rust-model`, default runs/models/qwen35-page) against PyTorch on
    /// the same weights (`front-end/chat/chat-selftest-qwen3.5-0.8b.json`, `scripts/qwen35_reference.py`): the
    /// tokenizer, the last position's logits read in one go (the DeltaNet in chunks), the greedy reply written token by
    /// token from a cache (one position at a time), and a left-padded batch giving each row what it gives alone. Run
    /// with `cargo test --release qwen35_matches_pytorch -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn qwen35_matches_pytorch() {
        use crate::model::KvCache;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let folder = std::env::var("Q35_MODEL").map(PathBuf::from).unwrap_or(root.join("runs/models/qwen35-page"));
        let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("front-end/chat/chat-selftest-qwen3.5-0.8b.json")).unwrap()).unwrap();
        let common = Common { model: folder.display().to_string(), seq_len: 256, max_windows: None, gpu: false };
        let (model, tok) = load_as(&common, Some(DType::F32)).unwrap();
        let none = Masks::none(model.cfg.num_hidden_layers);
        let dev = model.device.clone();
        let mut lasts = Vec::new();
        for case in cases["cases"].as_array().unwrap() {
            let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            assert_eq!(tok.encode(case["prompt"].as_str().unwrap(), false).unwrap().get_ids(), ids.as_slice(), "the tokenizer");
            let input = Tensor::new(ids.as_slice(), &dev).unwrap().unsqueeze(0).unwrap();
            let logits = model.forward(&input, &none, None).unwrap().squeeze(0).unwrap();
            let ours = logits.get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
            let theirs: Vec<f32> = case["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let diff = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("{} tokens: largest logit difference {diff:e}", ids.len());
            assert!(diff < 5e-3, "{diff}");
            // Greedy from a cache: the prompt in two pieces, then a token at a time.
            let greedy: Vec<u32> = case["greedy"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let mut cache = KvCache::new();
            let cut = ids.len() / 2;
            model.forward_cached(&Tensor::new(&ids[..cut], &dev).unwrap().unsqueeze(0).unwrap(), &none, &mut cache).unwrap();
            let mut last = model.forward_cached_last(&Tensor::new(&ids[cut..], &dev).unwrap().unsqueeze(0).unwrap(), &none, &mut cache).unwrap();
            let mut wrote = Vec::new();
            for _ in 0..greedy.len() {
                let t = last.argmax(candle_core::D::Minus1).unwrap().to_vec1::<u32>().unwrap()[0];
                wrote.push(t);
                last = model.forward_cached_last(&Tensor::new(&[t], &dev).unwrap().unsqueeze(0).unwrap(), &none, &mut cache).unwrap();
            }
            assert_eq!(wrote, greedy, "greedy reply");
            lasts.push((ids, ours));
        }
        // The first two prompts left-padded into one batch.
        let (a, b) = (&lasts[0], &lasts[1]);
        let len = a.0.len().max(b.0.len());
        let pads = [len - a.0.len(), len - b.0.len()];
        let flat: Vec<u32> = [&a.0, &b.0].iter().zip(pads).flat_map(|(ids, p)| std::iter::repeat_n(0, p).chain(ids.iter().copied())).collect();
        let mut cache = KvCache::padded(&pads, len, DType::F32, &dev).unwrap();
        cache.reserve(model.cfg.num_hidden_layers, 2, &model.cfg, len, DType::F32, &dev).unwrap();
        let rows = model.forward_cached_last(&Tensor::from_vec(flat, (2, len), &dev).unwrap(), &none, &mut cache).unwrap().to_vec2::<f32>().unwrap();
        for (row, (_, alone)) in rows.iter().zip([a, b]) {
            let diff = row.iter().zip(alone).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            println!("left-padded row: largest difference from alone {diff:e}");
            assert!(diff < 1e-3, "{diff}");
        }
    }
}
