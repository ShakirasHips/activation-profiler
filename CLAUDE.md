# activation-profiler: working notes

Commands, the layout, the current state and how a package is made. How each method works and every result so far
are in `docs/` (see "Where the details are", below). README.md is the short public description.

`docs/architecture.md` diagrams the deployed system (AWS stacks, the router, how a question and a package travel).
Every release goes through GitHub, in two workflows run by hand from the Actions tab (or `gh workflow run`), on main: **Release back-end**
deploys the stack, the router and the published data from that commit with the newest site bundle (`sh
deploy/bundle-site.sh` attaches the files the live site lacks to a GitHub Release; `FULL=1` all of `runs/site`), and **Release front-end** deploys the
pages. A change that needs both releases the back end first.
Update it in the same change as anything that adds, removes or rewires a service, bucket, endpoint or deploy step.

## Layout

Everything runs from this folder; every path in commands and defaults is relative to it.

| Folder | What it holds |
|---|---|
| `back-end/profiler/` | The Rust tool, `activation-profiler`: every command, the GUI, and the local server (`serve`). |
| `back-end/router-core/`, `router-server/` | The package router: its scoring (serde only), and its HTTP service as an axum app. |
| `back-end/router-lambda/` | That app as the AWS Lambda function (its own workspace; builds for arm64). |
| `agent/` | A coding agent for the terminal (`agent/README.md`; a workspace of its own): six tools in one folder, for any OpenAI-style endpoint, ours through `chat-serve`. |
| `front-end/guesser/` | The next-word guesser's model (its page was taken down on 2026-10-28): the WebAssembly model (`guesser-wasm/`, Rust) the chat runs on, the students and checks. |
| `front-end/chat/` | The browser chat page; it imports the guesser's model code and the embedder. |
| `front-end/packages/` | The packages page: every published package and its scores, and a box that routes a question. |
| `front-end/experiments/` | The experiments page: everything tried, what each measured, and whether it shipped. Written by hand: a result worth telling goes in here in the same change as its docs. |
| `front-end/code/` | The code page: HTML, CSS and JS in an editor beside the page they make, opened beside the chat (over it on a phone). |
| `front-end/extension/` | The tiny-ai web extension: fetches other sites' pages for the chat's Web switch in the visitor's own browser (`docs/chat.md`, *The web extension*). Signed by Mozilla (its `.xpi`, which the site serves to Firefox); not in the Chrome Web Store yet. |
| `front-end/embedder/` | The router's embedding model (`model.bin`) and its reader, run on the device. |
| `front-end/viewer/` | The profile report's HTML template (`report` builds it in). |
| `data/` | Training and evaluation text, domain conversations, the teacher's answers and its scripts. |
| `scripts/` | Downloads that rebuild `data/`, the voice models (`fetch_voice.py`) and the student voice's training data (`tts_data.py`). |
| `docs/` | `architecture.md`. |
| `deploy/` | The AWS templates and deploy scripts, which the release workflows (`.github/workflows/release-backend.yml`, `release-frontend.yml`) run. |
| `runs/` | Everything the tools write, not in git: `profiles/`, `tiny/` (students), `models/`, `packs/` (the packages publishing uses), `packs-cache/`, `site/` (what gets served), `answers/`, `logs/`, `tts-venv312/` and `tts-data/` (the student voice). |

The root `Cargo.toml` is the workspace (`back-end/profiler`, `router-core`, `router-server`); `cargo build --release`
here leaves the binary at `./target/release/activation-profiler`.

Run text through an LLM with [Candle](https://github.com/huggingface/candle), record how much every FFN neuron,
attention head and layer contributes, then prune the weakest parts and measure the damage.

Works with Llama-architecture models (SmolLM2, Llama, TinyLlama, …). Default: `HuggingFaceTB/SmolLM2-135M`.

## Usage

```sh
cargo build --release
B=./target/release/activation-profiler

# 1. Profile on calibration text for your task -> profile.json
$B profile --data data/code_calib.txt --out runs/profiles/code.json --max-windows 40

# 2. Prune using the profile and compare perplexity on *different* text
$B ablate --profile runs/profiles/code.json --eval data/code_eval.txt --ffn-prune 0.4
$B ablate --profile runs/profiles/code.json --eval data/code_eval.txt --head-prune 40
$B ablate --profile runs/profiles/code.json --eval data/code_eval.txt --drop-auto 4      # or --drop-layers 13,14
$B ablate --profile runs/profiles/code.json --eval data/code_eval.txt --ffn-prune 0.4 --random   # control
```

```sh
# 3. Interactive heatmap of one or more profiles -> report.html (open in a browser)
$B report runs/profiles/prose.json runs/profiles/code.json --out runs/profiles/report.html
```

```sh
# 4. Desktop explorer: layer stack, raw weight matrices, and how units connect through the weights
$B gui runs/profiles/code.json runs/profiles/prose.json
$B gui --gpu                                          # no profiles: opens --model (default SmolLM2-135M)
$B gui --gpu --model HuggingFaceTB/SmolLM2-360M      # any Llama-architecture model on Hugging Face
```

The GUI's sidebar has a model picker: choose a model from the list (the SmolLM2 and TinyLlama families, base and
chat-tuned) or type any Hugging Face id, and press **Load**. It downloads the model the first time, reuses saved
profiles for it from `runs/profiles/`, or profiles it on a text file in `data/` and saves `runs/profiles/<model>-<data>.json` for
next time. Only Llama-architecture models (`model_type: "llama"`) are supported; others are refused with a message.

```sh
# 5. Add new layers and train only them on your text (original weights stay frozen) -> runs/added.safetensors
$B train --gpu --data data/code_calib.txt --eval data/code_eval.txt --add 2     # or --after 9,19
$B gui runs/profiles/code.json --gpu --added runs/added.safetensors
```

```sh
# 6. Merge groups of 4 co-firing FFN neurons into 1 (least-squares refit of the kept neuron's down_proj),
#    compared with Wanda pruning and with deleting the same groups without the refit
$B merge --gpu --data data/code_calib.txt --eval data/code_eval.txt --groups 16,32,64,128,256

# 7. Replace whole FFNs with linear maps fitted to their behaviour (full or low rank), least damaging first
$B linearize --gpu --data data/code_calib.txt --eval data/code_eval.txt --ranks full,256,128,64 --layers 1,2,4,8

# 8. Compress attention at matched parameter cost: head prune, head prune + least-squares o_proj refit,
#    and activation-aware low-rank q/k/v/o
$B attn --gpu --data data/code_calib.txt --eval data/code_eval.txt --heads 1,2,3,4

# 9. Try every combination of the three, keep the Pareto-optimal models and pick the smallest within a budget.
#    The eval text is split: candidates are chosen on the first half and reported on the second.
$B search --gpu --data data/code_calib.txt --eval data/code_eval.txt --groups 0,32,64,128 \
    --lin-rank 64 --lin-layers 0,1,2,4 --heads 0,1,2,3 --max-increase 10

# 10. ...then heal the picked model: fine-tune its remaining weights to match the original's predictions
$B search --gpu --data data/code_calib.txt --eval data/code_eval.txt --max-increase 30 --heal 200

# 11. ...and save it with the removed parts physically taken out, then compare it with the original:
#     size, prefill and decode speed, perplexity, KL divergence, top-1 agreement and (optionally) task accuracy
$B search --gpu --data data/code_calib.txt --eval data/code_eval.txt --max-increase 30 --heal 200 --export small/
$B bench small/ --gpu --eval data/code_eval.txt --tasks hellaswag_val.jsonl --max-questions 500
```

```sh
# 12. Is depth smooth? Swap FFNs between layers, match neurons of adjacent layers, and replace each layer's FFN
#     with the mean of its neighbours -> depth.json
$B depth --gpu --data data/code_calib.txt --eval data/code_eval.txt --max-windows 40
```

The rest of `activation-profiler`'s commands are below by area. `activation-profiler <command> --help` lists every
option.

## Where the details are

How each method works, and every result so far, is in `docs/`, one file per area (moved there from this file on
2026-10-31, word for word):

| File | What it covers |
|---|---|
| `docs/compression.md` | export, bench, healing, linearize, train, the GUI's tabs and GPU paging in detail; what gets measured; the first pruning results; whether depth is smooth (`depth`); whether a model could be fetched in pieces (`sparsity`) |
| `docs/tiny.md` | the tiny next-word predictor (students, every option, the piccolo results, against SmolLM2) and the browser guesser (`web-export`, its WebAssembly and WebGPU, speed, other predictors) |
| `docs/packages.md` | domain packages: data, teacher answers, our own base, the judge, MMLU, IFEval and TruthfulQA, Qwen3 as the base, DPO, the dogs and cats pilot, `pack-test`, the publish gate |
| `docs/router.md` | the router: centroids, the cut-off, words weighted by domain, chat-style questions, clear winners, the must-route list |
| `docs/facts.md` | facts: the WW2 package, memory layers, one-shot fact memory, fact books, the learned writer, memories written while reading |
| `docs/maker.md` | `make-package` and notes (retrieval) |
| `docs/serving.md` | what `pack-publish` writes, the router's HTTP service and Lambda function, releasing, the AWS stack, the packages page, `ask` |
| `docs/chat.md` | the browser chat: its model file, threads, GPU, context, compaction, routing on the device, offline use, voice mode and the student voice |
| `docs/architecture.md` | diagrams of the deployed system |

A change that alters how something works, or adds a result, updates its area's file in the same change, and this
file's "Current state" if that changes.

## Current state (2026-11-17)

- **Live** at tiny-ai.duckii.dev: the chat at `/`, the packages page at `/packages/` and an About page at `/about/`.
  The guesser's page was taken down on 2026-10-28 (its address goes to the chat). Since 2026-11-09 the chat (and its
  code page, nothing else) is also a Hugging Face Space, https://huggingface.co/spaces/LilVague/tiny-ai, built from
  ae66938 with the data in the model repo `LilVague/tiny-ai-files`, packages picked on the device, cross-origin isolated
  even in Hugging Face's frame (`deploy/deploy-hf.sh`, run by hand; `docs/serving.md`, *On Hugging Face*).
- **The chat** runs Qwen3.5-0.8B at 4 bits in the browser since 2026-11-01 (release `site-20261101-0716`; until then
  SmolLM2-360M-Instruct): its DeltaNet and gated attention layers in our WebAssembly (`Hybrid` in guesser-wasm; on
  several threads where the page is cross-origin isolated) or with WebGPU, checked against PyTorch
  (`scripts/qwen35_reference.py`); 379 MB (rounded by GPTQ, its vocabulary cut to the 91,683 tokens English uses),
  about 78 tokens/s in Chromium on the desktop CPU (69 after 4,293 positions, where it was 27; 2026-11-04, `docs/chat.md`,
  *Sharing more than the products*; where the browser has relaxed SIMD, the 4-bit products take their inputs at 8 bits,
  a third faster on one thread, KL 0.0009, *Inputs at 8 bits*; with three helpers or more it drafts the token after
  next with Qwen3.5's MTP head, 1.1-1.3x, *Drafting the token after next*) and on the GPU about 500-530 tokens/s on the RTX 4090 with drafting and 44 on the Radeon in the Ryzen 7950X
  (2026-11-08: the kernels that kept the GPU waiting on memory rewritten, each step encoded while the last runs,
  `docs/chat.md` *The GPU's kernels waiting on memory*; then 4-bit products with 8-bit inputs through `dot4I8Packed`
  where WGSL has it, several rows a workgroup, drafting steps encoded ahead, *The GPU's 4-bit products with 8-bit
  inputs*: prompts read 2.2x faster on the RTX 4090, 5x on the Radeon; 193 and 10.5 tokens/s that morning, 138–141
  before 2026-11-04's fused kernels and sparse readback), drafting only where the device's own step times say it pays. Firefox's
  WebGPU answered each token's readback only on its 100 ms poll (at most 10 tokens/s); since 2026-11-09 (released,
  front end fbac1e4) the page submits nothing every millisecond while it waits there, a readback 100 -> 3 ms (`docs/chat.md`,
  *Firefox's 100 ms wait for the GPU*). Since 2026-11-02 (release
  `site-20261101-2157`) it answers with its own packages (below), and Think (settings, on by default since 2026-11-02;
  Auto, On or Off since 2026-11-06, Auto the default on phones: the model says first whether a question wants
  thinking through, `ChatSession.needsThinking`, `docs/chat.md` *Think on Auto*; a "thinking tokens" menu caps it,
  3K on a desktop, 512 on a phone) has it think first. Since 2026-11-03 the model is Qwen3.5 with the "Weight-Space Programming" edit (two rank-one changes to
  layers 15 and 19's down_proj, `models/qwen3.5-0.8b-856ff9b9.bin`; the unedited file is in `runs/build/q35-sizes/unedited-08b`, its
  base.json `runs/build/wsp/base-before-wsp.json`): its thinking no longer goes round in circles, so Think gets 3,072
  tokens (was 1,024) and the judge rates Qwen alone with Think +0.29 above before; packages without Think -0.16
  until they are retrained on it (`docs/chat.md`, *Thinking that goes round in circles*). A conversation reads up to
  64K tokens (16K by default, 8K on phones since 2026-11-03, 4K before; all 64K fit on the CPU since its keys and
  values went to half precision on 2026-11-04, about 40K before), its memory
  growing with it (`docs/chat.md`, Context; base.json's `context` says what the model reads). The chat runs Qwen3.5
  only since 2026-11-04 (SmolLM2's path and its file in `runs/site` went; `docs/chat.md`, *SmolLM2's path went*).
  Rust runs Qwen3.5
  too (`runs/models/qwen35-page`, the page's exact weights), so every command works on it. Voice
  mode (Silero VAD and Moonshine tiny in our own WebAssembly, and a voice distilled from Kokoro, its files kept in
  the browser's cache) is a conversation, not turns (2026-11-01): it reads the question while it is said and
  answers it ahead, waits longer after words that go on, covers a wait with a "Hmm,", and can be talked over (a
  "yeah" lets it go on). Since 2026-11-09 the voice is an original blend of Kokoro's af_sky and af_nicole (live, issue #44), and
  since the same day (bundle `site-20261109-0016`, front end 83d0a5a) numbers, units and abbreviations are read as
  said with a bigger lexicon, voice mode has its own system prompt (replies 54 -> 45 words, no lists), the voice's
  pitch moves 1.35x as far (its decoder flattened it to 79% of Kokoro's), and the voice files are in two folders; the
  small-talk package was retrained without unasked "I'm just a computer program" (bundle `site-20261109-0228`) (`docs/chat.md`, *Reading as a person says it*, *Less robotic*).
  Replies are sampled with a repetition guard (DRY; measured on Qwen3.5 on 2026-11-08, #41:
  the judge +0.09 without Think and +0.23 with it, IFEval the same without Think and 47.7% against 44.4% with it). The chat installs as an app and works offline once its files are kept. Since 2026-11-03 the
  model is kept as a file (OPFS, `chat/model-file.js`), not in the Cache API, which in Safari held it whole in the
  tab's memory (loading peaked at 1.8–2.3 GB in WebKit, 0.74 GB from the file; the user's iPhone crashed). Local
  WebKit for the tests: `WEBKIT=runs/build/webkit-libs/pw/pw_run.sh npx playwright test` (Ubuntu's ICU 74, libxml2 and
  flite unpacked beside it). `docs/chat.md`.
- **Other sizes** (2026-11-05, released that day; `docs/chat.md`, *Other sizes*): Qwen3.5-2B went through the 0.8B's export
  (966 MB, KL from its original 0.044 against the 0.8B's 0.060, perplexity of the teacher's answers 3.83 → 3.89 against
  4.74 → 4.93; in the chat page on the desktop the CPU writes 43–51 tokens/s where the 0.8B writes 95–101, the GPU 130–133
  where the 0.8B writes 182–190) and is in `runs/site` as one of base.json's `others`: the chat's settings now have a
  **model** menu, and a chosen model answers without packages. The 4B (2,251 MB, KL 0.032, perplexity 3.44 → 3.48;
  the CPU writes 19–25 tokens/s, the GPU 73–78) runs too, in `runs/site` beside it: its DeltaNet has 32 value heads
  for 16 key heads (grouped key heads in Rust, the WebAssembly and the WebGPU kernels now), the module's memory is
  4 GB, the GPU binds the file in two 2 GB windows, and a kernel's staged input is sized by the hidden size (a fixed
  2,048 broke it). A site bundle is split under GitHub's 2 GB asset limit. The 2B and 4B are exported on a
  vocabulary that keeps web code's tokens (`runs/build/qwen35-vocab-code.json`, 93,977: the English one left out
  DOCTYPE, `.getElementById` and the like, which only the 0.8B's web packages had learnt to write in pieces; the
  0.8B keeps the 91,683 its packages are trained on). Since the same night the rule is "cut only other languages":
  every printable-ASCII token and what the texts use, 140,758 (`runs/build/qwen35-vocab-ascii.json`), after the 4B
  couldn't write `.arc` or `.beginPath`. Thinking loops: the 2B loops as the unedited 0.8B did (its
  thinking ends by itself 5 of 22 times, 16 loop), the 4B doesn't (21 of 22, median 1,182 tokens); the 2B needs a
  loop edit of its own, which it has since the same night (`docs/chat.md`, *The 2B's own loop edit*: our direction
  on layers 15 and 19 at alpha 4, 20 of 22 end by themselves after it, KL +0.004). The direction sits at the same
  layers in the 0.8B and 2B and reads the same through the vocabulary (loop markers up, qualifying words down); the
  4B doesn't carry it (`docs/chat.md`, *Does the direction sit at the same depth in every size?*). The GPU holds the
  file in three buffers (embedding, layers, MTP head) since Firefox allows 2 GB a buffer, and the browser's model
  store keeps every model the site offers. After loading, a model answers a known prompt (`model-checks.js`): a wrong
  GPU is dropped for the CPU with a message, a wrong CPU warns; phones can't choose the 4B, and get a warning dialog
  before the 2B. A download goes into the browser's file first where it has the room and the model loads from it, and
  is read into one buffer given back each time (`resume.js`'s `readInto`, BYOB; WebKit frees fresh pieces late, so it
  gets the file itself, not the gzip copy): in WebKit at iPhone size the 0.8B's first visit peaks at 873 MB (1,042
  before) and the 2B's download and load at 1,307 (2,381 before); a long 2B reply climbed to 2.0 GB there with the MTP head's
  drafting, and WebKit's 1 GB storage quota keeps the 2B's 1,068 MB file out of an iPhone (`docs/chat.md`, *The 2B's
  memory on a phone*). So phones get the 2B as a file of their own (base.json `others` with `phones: true`, listed on
  phones in place of the full one): the same weights on the English-and-code vocabulary (93,977 tokens), 971 MB, KL
  0.0484 as the full file's, no MTP head on a phone (load 1,189 MB, a long reply 1,208 in WebKit at iPhone size), and a
  store short of room drops the other models kept (`docs/chat.md`, *A 2B for phones*). The user's iPhone refuses the
  file storage outright (UnknownError), and the chat's fallback put a copy in the Cache API, which WebKit holds whole
  (4,210 MB peak for the 971 MB file): since 2026-11-06 a WebKit without a file keeps no copy, and `pieces()`
  detaches each piece the body gave once used; and the GPU gets the file piece by piece as it arrives
  (`ChatModel.loadToGpu`, `ChatGpu.write`; the header describes the blobs first, `describeFile`), never whole in the
  page, where it was held twice (`docs/chat.md`, *The phone refuses the file*); with that the user's iPhone runs the
  regular 2B on its GPU, so the phone-only file was withdrawn (its mechanism, `phones: true`, stays in the page), and a
  model is kept in IndexedDB in 8 MB pieces where the browser refuses OPFS, as that phone does (`model-file.js`;
  `docs/chat.md`, *IndexedDB where OPFS is refused*). Measured and not built: the 0.8B as a draft model (1.35x at best on the
  CPU, slower on the GPU) and 3-bit FFNs on the 4B (KL 0.032 -> 0.120). Since 2026-11-06 every file keeps its 4-bit
  matrices' scales as a byte each into a table of 256 per matrix (`chat-export --scale-bits 8`, #47: the 0.8B 379 →
  364 MB, the 2B 1,068 → 1,025, the 4B 2,378 → 2,267, KL unchanged), and phones get the 2B with its embedding at 4
  bits, rounded by GPTQ for the output layer (`gptq-embed`): 890 MB, KL 0.0485 → 0.0579, which fits a phone's 1,000 MB
  store (`docs/chat.md`, *8-bit scales, and a 2B that fits a phone's store*). Studies on the live 0.8B
  (`scripts/qwen35_study.py`, `runs/profiles/chat-models.json`): each group's scale as a byte into a table of 256 per
  matrix costs nothing (15.5 MB less; the format would have to change), 3 bits on any matrix kind costs too much
  (attention alone KL 0.060 → 0.080), and healing the 4-bit weights toward the original recovers a tenth of the
  rounding's cost (KL 0.0597 → 0.0540 in 1,500 steps, 4 minutes; short of text, not steps).
- **Documents from replies** (2026-11-06, `front-end/chat/documents.js`, `docs/chat.md` *Documents from replies*): a
  question for a letter, report, CV, spreadsheet, slides or PDF gets its reply as a file made in the page (Word,
  .xlsx, .pptx and PDF written by us, `zip.js` for the zips; `md.js`'s `parse` gives the Markdown as blocks, tables
  included), "Generating…" while it is written, then View (in the side panel), Save and Text. A follow-up about it
  ("add a section", "give it a camping theme", "now as slides") is the document written again (`documentTurn`), and
  a request for a look gets one of nine (`themes.js`: colours, typefaces, a banner with a drawn picture in the PDF,
  checkboxes drawn; `docs/chat.md` *Follow-ups and looks for documents*). Themed documents have pictures
  (`pictures.js`: 61 drawn icons by the section headings, the banner's picture, in PDF, Word, slides and their
  views), and "draw a cat" gets a picture the model draws as SVG, shown in the reply with View, Save and PNG
  (`docs/chat.md` *Pictures*). Where the word lists name no format, the model chooses (`ChatSession.formatOf`,
  about half a second; 62 of 65 labelled messages right with the lists, 45 with the lists alone); the 2B and 4B
  choose the form too, for every message the lists don't make a file (`ChatSession.documentOf`, since 2026-11-07: 28
  of 30 fresh requests right on the 2B, the page 19; the 0.8B's choice among 21 is worse than its lists', so it keeps
  `formatOf`). Fifteen forms (card, invitation, CV, invoice, menu, recipe, flyer, certificate, letter, itinerary,
  agenda, planner, business cards, article, cover) are a header of fields over Markdown, laid out by `layouts.js`, the
  engine writing the header's keys (`forms.js`'s `forcer`; `docs/chat.md` *Documents with a form*). A change to a
  document's look alone (colours, a part's colour, a style, where its icon goes: "move the heart to the bottom") is
  laid out again from the reply before without the model; a checklist gets boxes and two columns; there is a winter
  look (`docs/chat.md` *Changes to a document, checklists, and the model choosing the document*). Released 2026-11-08 (front end, `Release front-end` run 42425157556).
  Since 2026-11-07 a **layout schema** (`schema.js`: front matter over Markdown with `::: stats`, `chart`, `callout`,
  `columns`, `split`, `panel`, `picture`, `fields`, `bottom`, stacked charts, a `timeline` roadmap… and no positions) is laid out as a PDF, and natively in
  Word and slides; 2,000 DocLayNet pages and 2,000 Crello designs round-trip through it (words 90.8%/92.7%, one page kept 97%/99%); a documents
  package on it was made, with Claude reading the data before training and the answers blind after
  (`docs/chat.md` *The layout schema*). Released 2026-11-08 behind a switch (`?schema=1`), then **on for everyone** the
  same day (bundle `site-20261108-0051`, Release back-end 42434084739, Release front-end 42434505018; `?schema=0` turns
  it off for a browser; *For everyone*): the 0.8B's documents package (`docschema`, 233 of
  235 held-out documents fit to use, 17 without) is published and asked for by name, never routed to; a change to a
  document's words is asked of it as a new request of everything asked so far (`freshRequest`: 7 of 9 changes made,
  each document whole; with the document before it made 1 of 5) keeping the look it had (`withStyleOf`); the 2B
  (`"schema": false` in base.json: it copied the note's slots into 83 of 235) and the 0.8B with packages off keep the
  documents of before; the 2B's own documents package can't be trained yet (`runs/logs/docschema-2b.sh`: 512- and
  384-token pieces run out of the 24 GB GPU in DeltaNet's backward, 320 and shorter leave the held-out conversations
  no reply to score). Before that, the 2B and
  4B get a note for the kind asked for (`schemaNoteAlone`), and designs were tested as a person uses them with the
  real 4B and follow-ups (`runs/build/docschema/local-4b/human.mjs`; *Designs tested as a person uses them*): most
  look and layout follow-ups are now the page's own (colours, dark, minimal, a typeface, title size, details moved,
  columns, page size, pictures; and, after rounds `d10`–`d35` on 2026-11-07, slides and sections moved, swapped,
  renamed or taken out, numbered headings, line spacing, capitals, calmer, brighter or pastel, a detail or a section
  made to stand out, a report's table of contents, cover page, page or slide numbers, a section on a new page,
  justified text, colours as people name them ("sage green and cream"), casual asks like "too plain" or "jazz it
  up"). A change to one part of a long document (its introduction, conclusion or a section named) asks the model for
  that part alone and puts it back (`partOf`, `withPart`), Word's and the Text view are written from the document as
  the page has it (`docMarkdown`), and essays, research posters, brochures, labels, covers, seating plans and
  infographics have notes of their own (the worker's note is `schemaDocNote`). Dry-running `documentTurns` over a
  list of follow-ups finds most misreadings with no model time. Documents have fonts of their own (DM Serif Display
  and Great Vibes, OFL, embedded in the PDF and Word where used: `chat/doc-fonts.js`) and a printed piece one of
  three arrangements (centred, side panel, bold; `arrangementOf`), all since the evening of 2026-11-07.
- **Tools** (2026-11-09, `front-end/chat/tools.js`, released that day, front end fbac1e4; `docs/chat.md` *Tools*): the model can look up
  the time (`check_time`: any time zone, days until a named day) and the device (`system_info`: browser, system,
  screen, battery, network, the model and where it runs), work out sums and unit conversions (`calculate`,
  `chat/calc.js`), set timers that ring on the device (`timer`; `chat/timers.js` keeps them) and roll dice, flip
  coins or pick at random (`random`), all in the page, in Qwen3.5's own tool format. The model says whether
  (`ChatSession.toolCalls`, `<tool_call>` ahead by 1.5) and writes the values; the page writes "<function=" and each
  parameter's opening (the 0.8B's cut vocabulary lost Qwen's tokens for them) and its word lists say which tool
  (`toolsFor`). Such a turn is answered by the base alone, unrouted (the small-talk package ignored the result). On
  the 4-bit 0.8B 27 of 27 tool questions right, 0 of 11 others called. **Tools** in the settings turns them off. Since the same day the build strips the WGSL shaders' comments (`front-end/wgsl-min.mjs`)
  and every annotation comment, so the built chat worker has none; the packages and About pages no longer name
  Claude or Rust, and `pack-publish` leaves the blind reader's name out of `packages.json` (`runs/site`'s copy edited
  to match; it goes out with the next back-end release).
- **The code page** (2026-11-02, `front-end/code/`, `docs/chat.md`): Run under a reply's HTML, CSS and JavaScript (one
  Run per page they make) opens them in a panel that slides in on the chat's right (a sheet over the chat on a phone): the
  code in an editor, coloured, beside the page it makes in a sandboxed frame, with its console; the chat's code
  blocks are coloured the same way; a reply writing a page fills the panel as it comes; Fix with tiny-ai sends the
  page's errors back (in Safari too since 2026-11-03: the page's scripts run from `data:` addresses, whose errors it
  doesn't hide). Every page is 960 px wide, the bar the same on each, and pages cross-fade.
- **HTML, CSS and JS packages** (2026-11-02, `docs/packages.md`): Qwen3-8B's answers whose code ran in Chromium
  (`scripts/web_check.mjs`), 512-token windows (longer ran out of the GPU), in `runs/packs-web`. Answers whose code ran:
  36 → 150 of 180 held-out questions; Claude's blind reading 35 to 3. Since 2026-11-03 (release `site-20261103-0000`)
  the second ones (`runs/packs-web2`), trained also on Fix with tiny-ai questions (`scripts/web_fix.mjs`) and on
  questions about code never pasted, which they now ask for (54 / 46 / 46 of 60, the first ones 3 / 1 / 4), with code
  that runs and fixes as before. DPO on code that runs undid the asking and wasn't released. Since the router release
  of 2026-11-03 the HTML package carries CSS's update too (both at half weight, rank 4, one pass; the user: "defaulty
  pull in the css package with html"). Since the same evening the three are `runs/packs-web4`, trained also on pages
  changed after they were written (`scripts/web_edit.py`: a follow-up such as "make it blue" kept its page 15 → 28 of
  36 times in the chat, `scripts/web_edit_chat.mjs`, with the chat sending a change to a page with a script to the
  JavaScript package), and code replies are written at temperature 0.1 at most. Since 2026-11-04 (release
  `site-20261104-0207`) the three write complete programs (the user's seven test prompts, `runs/build/webbench`: a
  card, a to-do list in localStorage, a precedence bug, a `var` closure, CSS alone, bouncing balls on a canvas,
  Snake): trained also on Qwen3-8B's careful answers to 290 broader topics (canvas, games, storage; Snake and the balls
  left out), answers to 2,048 tokens in 512-token pieces (`pack-train --long`), and JavaScript pitfalls whose answers
  say what Node prints. HTML and CSS are `runs/packs-web5b`, JavaScript `runs/packs-web5e`; the benchmark's checks
  (parts present in the code, no error) rose for the card, the to-do list, CSS alone, the balls and Snake, but run and
  watched in a browser no package's bouncing balls work (0 of 12 released, 1 of 52 in every round; the teacher's 4 of
  4), no package finds the precedence bug, and the chat keeps a page through a change 23 of 36 times (28 before).
  Code replies may run to 4,000 tokens, any reply to 2,000 (since 2026-11-05; 2,000 and 1,000 before), and a
  model answering alone (the 2B and 4B) gets 4,000 for every reply. Since 2026-11-04 (release `site-20261104-1013`) the repetition guard counts
  only runs of 32 tokens or more inside a code block: as for prose it had bent code's names (`canvas.getContext '2d'`,
  `ball.Radius`, `getElement_byId`), most of why the programs failed (`docs/packages.md`, *The repetition guard and
  code*), and JavaScript is `runs/packs-web6`, trained on the teacher's programs in one shape
  (`scripts/web_programs.py`): of the 8 behaviour prompts' 64 answers, run and used in Chromium
  (`scripts/web_behave.mjs`), 17-18 show something and change when used (the package before 3, 13 with the new guard;
  the teacher 28 of 32), Snake and the clock none; but that check isn't the request: of its 8 bouncing-ball programs
  that pass it, 1 does what was asked (gravity multiplied instead of added, no bounce, a ball added every frame). The 16 packages and the router are published from
  `runs/build/packs-q35-dpo9` since 2026-11-16 (`packs-q35-docs` before: web6's, and the documents package since 2026-11-08; now nine topics after DPO too). The ten topics retrained on the
  edited base (`runs/packs-q35-wsp`) weren't released: within noise on the judge, Claude's blind reading and the fact
  check, worse with Think on the first and last (`docs/packages.md`, *Retrained on the edited base*).
- **Released 2026-11-16** (`docs/packages.md`): **retry and check** (#52, `front-end/code/page-check.js`): the chat
  tries each page a reply writes in a hidden sandboxed frame and has the reply written again at temperature 0.7
  when it fails, up to four replies (`CHECK_TRIES`; `?check=0` turns it off). On the wide test's 200 requests the
  live JavaScript package's working programs go 84 -> 137 (a perfect check 143); in the real chat on 80 of them 15
  -> 21, since the router gives the JavaScript package only 29 and a third are follow-ups with no page. The copy
  tried has a guard in its loops and functions (`guardLoops`: a program that never returns took the checking page
  down), and a page with no script fails where the request wanted something that moves. **A JavaScript package for
  the 4B** (`runs/packs-q35-4b/js-r2`, web6's data, 8,000 steps with `--recompute`; published with `--model-packs
  Qwen/Qwen3.5-4B=runs/build/packs-q35-4b-release`): 108 of 200 on the first answer (the 4B alone 81), 154 within
  four replies with the page's check, answers a third as long; the 4B keeps `packages: false` and the chat routes
  its questions only to use its own package (`ownOnly`). **DPO for Qwen3.5's packages** (#53, `runs/packs-q35-dpo`):
  the judge 6.21 -> 6.59, false claims 18.7% -> 15.7% of claims, IFEval kept (38.6% -> 40.1% on nine); Claude's
  reading took DPO for cars, cooking, diy, finance, fitness, law, parenting, pets and tech, published from
  `runs/build/packs-q35-dpo9` with the live gardening, travel, smalltalk and writing (and web6's and docschema), which
  is now the folder the live packages are published from. `pack-dpo` and `pack-train --save-every` measured with
  the package's masks attached to the graph and ran the GPU out of memory on long replies and on the 4B
  (`masks_detached` now); a DPO folder without `pack.json` is answered by the base alone, silently.
- **The request check** (2026-11-16 and 17, released 2026-11-17, front end 27bb043, Release front-end 44009894941; `front-end/code/world.js`, `docs/packages.md` from *A list of
  expectations* on; behind the Req check button, for models answering alone, the 2B and 4B): the chat holds what was
  asked for as a list of expectations for the conversation (kept with the chat, a follow-up rewrites it, dropped
  lines are retired) beside what was seen each time a reply's code was run (the Claims box, the last 20 runs kept
  with the chat), the model judges each expectation against what was seen (the strict wording: 75% agreement with
  readers on 460 expectations, the plainer one 62%), and a reply with something not met is written again. A trained
  predictor (`world-predict.js`, 0.66 MB, on the router's embedder) shows the nearest thing seen under each
  expectation and decides nothing. Programs with no page are run too, Node ones with stand-ins (`node-shim.js`:
  files in memory, `node:test`, the reply before as a module); a JavaScript error only printed counts as one in
  every browser's wording (`slipOf`). A model answering alone may write 6,000 tokens a reply, 8,000 with a 24K
  context or more (`aloneTokens`; 4,000 before). A test for each expectation, written by the model and run in the
  sandbox, is on for programs with no page and off for pages, where it agreed with readers less than the judge
  (45% against 75%). On the user's eight-level task the 4B alone passes 2 to 4 of 8 a run, 1 to 2 with one try. The
  long-horizon aim (the user, 2026-11-17) is the two views, asked for against observed, for everything the
  assistant does, not only code. Since the same day (front end c36b8ee, Release front-end 44015112633) the chat's
  settings are a dialog over the page (`#settings-box`, grouped, a line under each saying what it does), and Packages
  is off by default for a model answering alone (`chat-packages-own`; the 0.8B's switch, `chat-packages`, stays on).
  Measured 2026-11-18 (`scripts/mend_arms.mjs`; `docs/packages.md`, *Does the evidence help?*): of the 4B's 89 failed
  pages a second try told nothing works for 35, one shown the page and what went wrong for 20 (it writes the same page
  again), a patch for 6; so a model alone is asked again from the request unless an error was thrown (released
  2026-11-18, front end 3d19780, Release front-end 44178326059). A mend package for the 4B (774 checked repairs, rank 2)
  mends 5 of the 89, the 4B alone in the same form 12: it learnt to copy the page (*A mend package*; not published).
- **The web through a relay or an extension** (2026-11-18; released switched off and hidden, front end 6b03b23, Release
  front-end 44232228144: the site has no relay, and the extension, `front-end/extension`, is in no store yet; `docs/chat.md`,
  *Reading other sites through a relay* and *The Web switch*): a page can't read another site, so a relay fetches it
  (`scripts/relay.mjs`, this machine only), `chat/web-read.js` makes a shop page a numbered list (things for sale,
  search box, links) and `chat/web-browse.js` has the model browse a line a step (FIND, OPEN, GO n, TYPE n, ANSWER),
  its answer's prices held against the pages read. 7 of 13 shops readable (from here and from a Lambda in Sydney
  alike; the test stack is deleted); the 4B answers five of six tasks in 2 to 9 s in the real chat. **Web** in the
  settings shows only with a relay (`?relay=<address>`), off by default. With Req check on, the answer is judged against
  a list of what was asked and a record the page writes of what it gave and read, and sent back to look when
  something isn't met (*The request check on the web*): the first use of the two views outside code.
  Tested and reworked on 2026-11-19 (released that day for Firefox, front end 8876f77, Release front-end 44490653404,
  bundle `site-20261119-0859`, Release back-end 44492294907: base.json's `webExtension.firefox` names the extension
  as Mozilla signed it, so Firefox shows the Web switch and its dialog installs it; Chrome and Edge wait for the
  store; *Tested with the real 4B, and what that changed*): of 18 web
  messages asked in the real chat with the 4B, 6 were answered rightly from a site's own page before and 14 to 15
  after, and 12 of 17 on a second list written after the first fixes (what was done is told in plain words, not as
  the model's own lines, which it repeated; search results with their sites; a thing's colours; Shopify shops read
  from their scripts; a page that won't show leaves the model on the page before it; a price limit orders a shop's
  list). A short question the word lists miss ("how old is tom cruise") is put to the model, which says whether it
  needs the web (`needsWeb`: 11 of 12 that do go, 17 of 18 that don't stay).
- **Packages:** Qwen3.5's own since 2026-11-02: 13 (law, held back at first after reading its answers and a
  10-question fact check, went out in `site-20261101-2241`; the fact check on all 50 found that was noise), rank 2 on every matrix (0.80 MB at 4 bits), 2,000 steps on the
  teacher's answers with format instructions, no DPO yet (`runs/packs-q35`). On 550 typed questions they cut Qwen's
  false claims 3.56 → 1.50 an answer (43% → 22% of claims); Qwen3-8B rates them above Qwen alone (6.12 against 5.67),
  Llama-3.1-8B below (7.49 against 7.92; it rewards long markdown), so they went out on Claude's call, not the gate's
  (below; `docs/packages.md`, *Qwen3.5-0.8B as the base*). SmolLM2's 13 (`runs/packs`), live until then: (cars,
  cooking, diy, finance, fitness, gardening, law, parenting, pets, smalltalk, tech,
  travel, writing), each rank 2 (0.72 MB at 4 bits), trained against the 4-bit base on Llama-3.1-8B-Instruct's
  answers with format instructions, then DPO on pairs of their own judged answers (and format-instruction pairs):
  the judge's mean 6.87 → 7.43. On 2026-11-01 the ten forum domains were retrained once more (DPO on their judged
  pairs, notes pairs twice and fact-check pairs): judged +0.12 against the packages before, false claims an answer
  1.36 → 1.28 (17.3% → 15.9% of claims). They were released with Wikipedia notes, but notes made answers to short typed questions worse (judged
  −0.59 where given), so the chat gives none (`GIVE_NOTES` in `notes.js`) and the packages ship without them. The WW2
  fact book is held back, so the ww2 domain gets the base model. `docs/packages.md`, `docs/maker.md`.
- **Quality of information** (2026-11-01): measured by the fact check (`scripts/fact_check.py`, Qwen3-8B on each claim
  alone): the base alone makes 24.4% false claims, the packages before 17.3%, now 15.9% (the 8B teacher 9.3%). Notes
  (retrieval) help only when the passage holds the answer, and no gate tried picks those (`docs/maker.md`). Hedging
  (packages taught to say they aren't sure rather than guess) gave nothing measurable on 991 questions and wasn't
  released (`docs/packages.md`).
- **The router:** 18 domains (16 with packages, html, css and js since 2026-11-02; general and ww2 answered by the
  base), potion-base-8M at 4 bits with words weighted by domain (word floor 0.4 since the web domains). Since
  2026-11-03 a trained classifier (three of one hidden layer, averaged) says which domain and the centroids (16 a
  domain, cut-off 0.41) whether, unless it is 55% sure: rebuild with `--word-floor 0.4 --threshold 0.41 --classifier
  256`. On 376 requests as people type them (`data/domains/route-test.jsonl`, Claude's labels) 92.0% right, the
  centroids alone 78.7%; it learnt from 2,547 teacher-written requests whose topic is another domain's (a landing page
  for a bakery: html). Chit-chat was left out on 2026-11-01 (`route-build --leave-out`): small talk goes to the
  smalltalk package, a talk domain (`--talk`), not to the base alone. 54 of the 56 must-route conversations go where
  they must. Since 2026-11-04 (release `site-20261104-0207`, with the web5 packages) it learnt also from 1,211
  requests for games, canvas drawings and pasted code (`route-code.jsonl`), and pasted JavaScript, CSS or HTML goes to
  its web package whatever its names (`pastedCode`): 349 of the 376 right, and 69 of 83 on the web test
  (`route-test-web.jsonl`, 43 before). `docs/router.md`.
- **The 0.8B at 3 bits** (2026-12-17; `docs/chat.md`, from *Continuous quantisation* to *The 3-bit file in the chat*):
  continuous quantisation (whole numbers times a step a row and a column, counted by entropy, each matrix's bits
  learnt; `qwen35_study.py cq`), healed through its rounding, held in the page as 12-bit dictionary codes
  (`dict-pack`, `dictcode.rs`, `matvec_rows_d` in guesser-wasm). The 3-bit file (297 MB, KL 0.082 against the live
  file's 0.060, top-1 86.8%) is in the model menu as one of base.json's `others`, without packages and not on phones:
  33 tokens/s on the desktop CPU (the 4-bit file 78 to 100), and on the GPU, which gets each matrix unpacked to int8
  by the CPU's module (`ChatModel.unpacked`, the `scale_rows` kernel), 319 on the RTX 4090 on the live site (released
  2026-12-17, b293925, bundle `site-20261217-0413`). Since the same evening the GPU multiplies the codes as they are
  (`dot_codes_w`/`dot_codes_s`; `dict-pack` breaks a row into 16 runs for the kernels' lanes, the file 314 MB,
  `qwen3.5-0.8b-d466475d.bin`): 700 MB on the GPU and nothing in the tab where it was 982 and 335, at 53 to 58
  tokens/s where the unpacked matrices wrote 160 to 319 (*The 3-bit model's codes multiplied on the GPU*). A Memory
  row under the Model row says what the model holds. Half a bit a weight is not a model (KL 2.9 at best). Since later that evening the menu offers the 0.8B at 2 bits in the 3-bit file's place (`qwen3.5-0.8b-ef8a41f5.bin`, 256 MB; on phones too): healed for 20,000 steps on 29,519 conversations, KL 0.616 -> 0.209, top-1 78.6%, perplexity 5.35; the CPU writes 42 tokens/s holding 310 MB, the GPU holds 642 MB and reads a prompt's rows together (`cmatvec`), 660 to 900 tokens/s read and about 5 ms a token written in Dawn (*2 bits a weight, healed for longer*, *The code kernels faster*). 1.5 bits healed the same way: KL 0.436, top-1 70.8%, in the menu beside it since 2026-12-18 (`qwen3.5-0.8b-21165108.bin`, 234 MB; 206 tokens/s on the GPU, 61 to 64 on the CPU). The 4B at about half a bit (`qwen35_study.py cq-big`, which fits its bit learning and healing in 24 GB) is in the menu since 2026-12-19 as an experiment (`qwen3.5-4b-9ca6a658.bin`, 761 MB, 0.635 bits a weight; the user's request): the same likeliest token as the original 4B 51.9% of the time on the broad test (KL 1.75), 42.1% on the advice test, far behind the 2-bit 0.8B; the 0.8B at 0.6 bits is as poor (44.5%). Also measured (`docs/chat.md`, after *1.5 bits a weight*): strings that start with a run of zeros in the code format, a broad test and healing on broad text, the vocabulary table at 3 bits (KL 0.209 -> 0.219, not built), firing more evenly (nothing gained), LittleBit-2 at 0.5 bits (behind ours), and the loop edit on the half-bit 4B, whose replies repeat (77 of 120 end in a loop): a few fewer loops (21 -> 15 of 30) for 2 points of agreement, the text before a loop hurt as much as the loop, not built (`cq-loop`). Healing it better at the same size (2026-12-20): a larger healing step with the bits held (`Q35_BIG_HOLD`) and the table, norms and steps learning (`Q35_BIG_FREE`) took the 4B to 53.7% (KL 1.63, `runs/build/cq-4b-lr`, not packed or on the site), its replies repeating as before; a whole 0.8B run that way ends where the old one did (48.3% broad, 39.2% advice); rotating the residual stream to its principal axes (`cq-rot`) gained nothing. Layouts the GPU could read in place without unpacking to 8 bits
  (a width a row, fixed-size codes with or without a list: `dict-pack --fixed`, `Q35_CQ_ROWS`, `Q35_CQ_VQ`) cost
  about 0.9 bits over the entropy or break the model, so none is built (*Fewer bits on the GPU*). Measured and dropped on
  the way: LittleBit-2 at 1 bit (KL 2.1 after training), anything under 2.5 bits, a fixed 3 bits a weight (KL 0.49
  healed), four code streams a row.
- **Open work** is on the Feature Tracker (GitHub Project 2): the package maker for everyone (#8), the chat's speed and
  memory (#13), facts through notes (#17), SmolLM2-1.7B in the chat (#18), narrower packages (#20–#34, with #21:
  recording what each package was trained on) and routing near-misses (#35; the classifier of 2026-11-03 fixed most).

## Commands by area

```sh
# The tiny next-word predictor (docs/tiny.md)
# Train students side by side while the teacher writes their training text, and compare them with the
# teacher and a trigram model of the same size
$B tiny --gpu --students 0,1,1/0.25 --steps 3000           # -> tiny/<student>/ and tiny/results.json

# Continue a finished student for more steps (here the Tiny tab's, trained at lr 2e-3, so a third of that)
$B tiny --gpu --model HuggingFaceTB/SmolLM2-1.7B --seeds data/mixed_seeds.txt --eval data/general_eval.txt \
    --init runs/tiny/tiny-l14/alpha-1-hash-L14 --students 1:hash --steps 50000 --lr 7e-4 --out runs/tiny/tiny-l14-100k

# Optional: write a fixed corpus first (repeatable runs), then train on it instead
$B tiny-corpus --gpu --tokens 1500000                      # -> data/tiny_corpus.txt
$B tiny --gpu --train data/tiny_corpus.txt,data/prose_calib.txt
```

```sh
# Domain packages, the router and serving (docs/packages.md, docs/router.md, docs/serving.md)
$B pack-train --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --data data/domains/law --rank 2 --steps 5000 \
    --batch 1 --seq-len 512 --out runs/packs/law-r2
$B route-build                                         # -> runs/packs/router.json, router.safetensors, embedder.bin
$B route-build --word-floor 0.4 --threshold 0.41 --classifier 256 --out runs/build/packs-q35-route   # the live router
node scripts/route_test.mjs runs/site/router --show     # a router on the 376 typed requests (route-test.jsonl)
$B route "Should I put my bonus into my 401k?" "what about the tax if I take it out early"
$B pack-publish                                        # -> runs/site: the router and each domain's package at 4 bits
$B serve                                               # the package server, on http://localhost:8787
$B chat-serve --gpu --model runs/models/qwen35-page-wsp --pack runs/packs-web6/js-r2   # a model as an OpenAI-style endpoint, :8792/v1 (agent/ talks to it; --route: the live site's router picks the packages)
$B ask --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct "My landlord kept my deposit. Can he do that?"
$B pack-publish --packs runs/build/packs-q35-dpo9 --out runs/site --allow-worse --answers-base /none --answers-packs /none --mmlu runs/profiles/mmlu-q35.json \
    --ifeval /none --truthfulqa /none --evals runs/profiles/evals-q35-web6.json \
    --model-packs Qwen/Qwen3.5-4B=runs/build/packs-q35-4b-release   # the live packages (nine after DPO, web6's, docschema, the 4B's js) into runs/site
#   another model's own packages: add --model-packs Qwen/Qwen3.5-2B=<folder> (router.json's `models`; docs/serving.md)
sh deploy/bundle-site.sh "new law package"             # attach what runs/site has that the live site lacks; then Actions > Release
HF_SPACE=<user>/<space> HF_DATA=<user>/<repo> sh deploy/deploy-hf.sh   # a copy on Hugging Face: pages as a Space, data in a model repo

# Our own base (docs/packages.md)
$B base-train --gpu --model HuggingFaceTB/SmolLM2-135M-Instruct --data "$DATA" --steps 24000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m      # DATA: data/teacher/<each domain>,data/domains/general
$B base-train --gpu --model runs/models/own-135m --data "$DATA" --steps 24000 --resume-step 10000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m-v2   # continue it from its step 10,000

# What a package knows: MMLU (docs/packages.md)
$B pack-mmlu --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --out runs/profiles/mmlu-360m.json   # about 12 min
$B pack-mmlu --gpu --model unsloth/Llama-3.1-8B-Instruct --packs none --out runs/profiles/mmlu-8b.json

# Testing a package on any domain (docs/packages.md has the test file's format)
$B pack-test --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --tests data/tests/law.jsonl \
    --setups base,noise=base@1,prompt=base+system,law=runs/packs/law-r2 --system "You are a careful legal adviser ..." \
    --out runs/tests/law                                    # answers, scores what code can, prints the report
$B pack-judge --gpu --model Qwen/Qwen3-8B --dir runs/tests/law   # rubric and head-to-head, report with them
```

```sh
# The browser chat's model file, and the page's model against Rust's (docs/chat.md)
$B chat-export --packs runs/site/packs/law-r2-<hash> --eval data/domains/law/eval.jsonl   # -> runs/site/models/
sh front-end/guesser/build-wasm.sh                                        # the CPU model's four modules (threaded or not, relaxed SIMD or not)
node front-end/chat/chat-selftest.mjs                                     # the page's model against Rust's, and its speed (--plain: the module without relaxed SIMD)
node front-end/chat/long-selftest.mjs [model] [positions] [--gpu <node_modules>]   # long conversations: growing sequences, recall
# Qwen3.5-0.8B instead (PyTorch, from the voice venv, checks it, since Rust doesn't run its DeltaNet layers)
P=runs/tts-venv312/bin/python
$P -I scripts/qwen35_reference.py gptq Qwen/Qwen3.5-0.8B runs/build/qwen35-gptq.safetensors     # its 4-bit rounding
$P -I scripts/qwen35_reference.py stats Qwen/Qwen3.5-0.8B runs/build/qwen35-stats.safetensors
$P -I scripts/qwen35_reference.py vocab Qwen/Qwen3.5-0.8B runs/build/qwen35-vocab.json         # the tokens English uses
$B chat-export --model Qwen/Qwen3.5-0.8B --out runs/site-q35 --rounded runs/build/qwen35-gptq.safetensors \
    --input-stats runs/build/qwen35-stats.safetensors --keep-tokens runs/build/qwen35-vocab.json
$P -I scripts/qwen35_reference.py Qwen/Qwen3.5-0.8B runs/site-q35/models/qwen3.5-0.8b-<hash>.bin front-end/chat/chat-selftest-qwen3.5-0.8b.json
$P -I scripts/qwen35_reference.py inputs8 Qwen/Qwen3.5-0.8B runs/site-q35/models/qwen3.5-0.8b-<hash>.bin front-end/chat/chat-selftest-qwen3.5-0.8b.json   # the 8-bit inputs' reference
$P -I scripts/mtp_export.py runs/site/models/qwen3.5-0.8b-<hash>.bin runs/site/models   # the MTP head's file (base.json's mtp)
# Another size offered in the chat's settings (base.json's `others`; docs/chat.md, Other sizes): the 2B and 4B go
# through the same steps on the GPU (Q35_DEVICE=cuda; Q35_HESS=cpu keeps the 4B's input moments in RAM), the 2B
# then as one of the site's other models, and its MTP head's path and bytes into its entry by hand
Q35_DEVICE=cuda $P -I scripts/qwen35_reference.py gptq Qwen/Qwen3.5-2B runs/build/q35-sizes/2b-gptq.safetensors
$B chat-export --gpu --model Qwen/Qwen3.5-2B --out runs/site --as-other --context 262144 --rounded runs/build/q35-sizes/2b-gptq.safetensors \
    --keep-tokens runs/build/qwen35-vocab.json --rust-model runs/models/qwen35-2b-page --selftest runs/build/q35-sizes/chat-selftest-qwen3.5-2b.json
Q35_DEVICE=cuda $P -I scripts/qwen35_reference.py eval Qwen/Qwen3.5-2B runs/site/models/qwen3.5-2b-<hash>.bin
# What else the compression could give (docs/chat.md, Other sizes): scales at 8 bits, 3-bit matrices, healing
Q35_DEVICE=cuda $P -I scripts/qwen35_study.py scales8 runs/models/qwen35-wsp-hf runs/site/models/qwen3.5-0.8b-<hash>.bin log256
Q35_DEVICE=cuda $P -I scripts/qwen35_study.py cq runs/models/qwen35-wsp-hf runs/site/models/qwen3.5-0.8b-<hash>.bin 3.5,3.0 400   # continuous quantisation: entropy bits a weight, learnt per matrix (littlebit: 1-bit sign factors, dropped)
$B dict-pack --codes runs/build/cq/cq-3.5.safetensors --out runs/build/cq/cq-3.5.dq && node front-end/chat/dict-selftest.mjs runs/build/cq/cq-3.5.dq   # (the 3-bit chat file: Q35_CQ_SAVE=runs/build/cq Q35_CQ_CLIP=127 ... cq ... 3.0 400 3000 2e-5, then dict-pack --codes runs/build/cq/cq-3-healed.safetensors --page runs/site/models/qwen3.5-0.8b-<hash>.bin --out runs/site/models, qwen35_study.py cq-ref for its self-test cases, scripts/model_checks.py, and its entry in base.json's others by hand) those integers (Q35_CQ_SAVE=runs/build/cq) as the page would hold them, 12-bit dictionary codes, and the WebAssembly kernel on them
Q35_CQ_SAVE=runs/build/cq-4b Q35_DEVICE=cuda $P -I scripts/qwen35_study.py cq-big Qwen/Qwen3.5-4B runs/site/models/qwen3.5-4b-<hash>.bin 0.5 800 16000 2e-5   # cq for a model too big for cq: about 9 hours on the 24 GB card
Q35_DEVICE=cuda $P -I scripts/qwen35_study.py heal runs/models/qwen35-wsp-hf runs/site/models/qwen3.5-0.8b-<hash>.bin runs/build/healed.safetensors 300 2e-5
node front-end/chat/chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json runs/site --mtp runs/site/models/qwen3.5-0.8b-mtp-<hash>.bin
node front-end/chat/chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json runs/site --gpu runs/build/dawn/node_modules --mtp runs/site/models/qwen3.5-0.8b-mtp-<hash>.bin   # the GPU (Dawn: npm install --prefix runs/build/dawn webgpu)
node front-end/chat/chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json runs/site-q35
# Qwen3.5 in Rust: chat-export's --rust-model writes the page's weights as a model folder every command loads
# (add it to the export above), checked against PyTorch; then packages for it, as for SmolLM2 (docs/packages.md)
cargo test --release qwen35_matches_pytorch -- --ignored --nocapture
$B pack-train --gpu --model runs/models/qwen35-page --data data/teacher-if/law --rank 2 --steps 4000 --batch 1 \
    --seq-len 512 --base-bits 4 --eval-every 500 --out runs/packs-q35/law-r2        # about 20 minutes a domain
#   add --long 2048 to train conversations up to 2,048 tokens in 512-token pieces, each after the ones before it
#   add --recompute for the 2B and 4B (each layer run again in the backward pass: a 2B step holds about 5 GB, a third
#   more work; without it 384-token pieces ran the 24 GB GPU out); pack-dpo takes it too (docs/packages.md)
$B pack-train --gpu --model runs/models/qwen35-2b-edit-l1519a4 --data data/teacher-if/law --rank 2 --steps 2000 --batch 1 \
    --seq-len 512 --base-bits 4 --recompute --out runs/packs-q35-2b/law-r2      # the 2B's own (the 4B: runs/models/qwen35-4b-page)
$B pack-answer --gpu --model runs/models/qwen35-page --packs runs/packs-q35 --data <folders> --system "..." --think ...
# The layout schema (docs/chat.md, The layout schema): real documents through it and back, and its package's data
node scripts/doc_data.mjs fetch doclaynet|crello runs/build/docschema 2000          # from the Hugging Face dataset server
node scripts/doc_schema.mjs score runs/build/docschema doclaynet|crello             # convert, render, score the round trip
node scripts/doc_schema.mjs sheet runs/build/docschema crello <out.png> 12 0         # originals beside the regenerated pages
node scripts/docschema_data.mjs review|build|score|blind|unblind runs/build/docschema   # Claude's gates: verified.json, blind/verdicts.json
# Pictures (docs/chat.md, Pictures): the drawing package's requests, and the drawings looked at in headless Chromium
node scripts/svg_data.mjs runs/build/svg/requests 600                     # requests with the chat's picture note; `system`: the teacher's style
node scripts/svg_check.mjs filter <teacher answers.jsonl> <kept.jsonl>   # the drawings that parse, draw something, keep to the style
node scripts/svg_check.mjs sheet <out.png> package=<answers.jsonl> base=<answers.jsonl> ...   # side by side, a row a request
node scripts/format_judge.mjs [page model file]                         # the format judge (formatOf) and the word lists on 65 labelled messages
node scripts/docs_data.mjs requests|filter|score ...                    # the documents package's requests, the teacher's answers kept, answers scored and drawn
# Steering edits (docs/chat.md, Thinking that goes round in circles): a direction from the model's own looping
# thoughts (pack-answer --think --think-budget 8192 keeps them), scored on held-out loops, written into a checkpoint
# (then qwen35_reference.py stats/gptq and chat-export on that folder) or straight into a Rust model folder (--page)
$P -I scripts/direction_edit.py direction --answers runs/answers/wsp/o-long-think-nodry.jsonl --out runs/build/dir-loop
$P -I scripts/direction_edit.py score --dir runs/build/dir-loop --layers 15,19 --k 64 --alpha 1,2,4,6 --control
$P -I scripts/direction_edit.py write --dir runs/build/dir-loop --layers 15,19 --k 64 --alpha 6 --out <folder>
```

Others, explained in their area's file: `pack-distill`, `pack-answer`, `judge`, `pack-dpo`, `pack-eval`,
`pack-truthfulqa`, `pack-ifeval`, `pack-judge`, `yes-no` (with `scripts/fact_check.py`, the fact check) and
`route-build`'s options (`docs/packages.md`, `docs/router.md`);
`fact-write`, `fact-eval`, `writer-train`, `delta-train`, `delta-eval`, `delta-ask` and `delta-rehearse`
(`docs/facts.md`); `make-package`, `retrieve-build` and `retrieve-eval` (`docs/maker.md`); `web-export`, `tiny-corpus`
and `word-score` (`docs/tiny.md`); `sparsity` (`docs/compression.md`).

## How a package is trained, start to finish

As of 2026-10-30 (`B=runs/logs/ap-improve-bin` has `pack-dpo`):
1. **Questions.** Forum domains come from `scripts/fetch_domains.py` (`data/domains/<domain>`). Domains without a
   forum (writing, tech) get theirs from the teacher: `scripts/new_domains.py seeds`, then `prompts` (it writes the
   requests people would type, from seed situations; 400 held out). Smalltalk takes two passes (`docs/packages.md`).
2. **Teacher answers.** `pack-distill` with Llama-3.1-8B-Instruct under `data/domains/teacher-system.txt` (writing and
   tech: `new_domains.py system answer <domain>`) into `data/teacher/<domain>` (up to 4,000 training questions, 400
   held out).
3. **Format instructions.** `if_data.py prompts` adds IFEval-style instructions to 1,000 questions, the teacher answers
   them, and `if_data.py filter` keeps those that pass the checker, merged into `data/teacher-if/<domain>`. Without
   this a package loses 6–17 points of IFEval and fails the gate: writing, tech and smalltalk did until they were
   retrained this way (`runs/logs/if-new.sh`, 2026-10-30).
4. **Training.** `pack-train --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --data data/teacher-if/<domain> --rank 2
   --steps 5000 --batch 1 --seq-len 512 --base-bits 4 --out runs/packs/<domain>-r2`, about 10 minutes.
   `pack.json`'s `domain` is the data folder's name, and `pack-answer`, the gate and the router find a domain's package
   by it: the DPO pilot (`docs/packages.md`) trained from `data/improve/<domain>/v1`, its packages said `"domain": "v1"`, and
   `pack-answer` silently answered with the base alone until it was fixed in `pack.json`.
5. **DPO on its own answers** (`pack-dpo`, `back-end/profiler/src/dpo.rs`): the package answers 1,500 training
   questions twice (`pack-answer --train-split --per-domain 1500 --samples 2`), `judge` rates both, `improve_data.py
   pairs <answers> <pairs> 1.0` keeps those at least a point apart, and `pack-dpo --pack runs/packs/<domain>-r2
   --pairs <pairs> --steps 2000` (beta 0.1, lr 5e-5) trains from the package, which is also the reference. About 25
   minutes a domain; no teacher text. `pack-dpo` copies the package's perplexities into `pack.json`, so the gate's
   perplexity test passes it on the old numbers: the judge, IFEval, TruthfulQA and MMLU are what decide.
6. **The gate and release.** Judged answers (40 a domain), `pack-ifeval` and `score_ifeval.py`, `pack-truthfulqa`,
   `pack-mmlu`, then `pack-publish` (`runs/logs/publish-v2.sh` runs them all); then `sh deploy/bundle-site.sh` and
   the Release back-end workflow.

`pack-publish` holds a package back (its domain then gets the base model) unless it beats the base on test perplexity
and with the judge, and isn't clearly worse on IFEval, TruthfulQA MC1 or MMLU ("Publishing only what helps" in
`docs/packages.md`). Since 2026-11-02 that verdict is evidence, not the decision (the user's request): Claude reads
answers side by side and the fact check with it, decides each domain, says why, and publishes with `--allow-worse`
what it lets through (to leave a package out, publish from a folder without it, as `runs/build/packs-q35-release`).

## Working conventions

- One GPU job at a time: a second job beside a training run has run it out of memory.
- `BASE_BITS=4` before a command rounds the base model's matrices as the page stores them. Set it for that command
  only: exported, it once made a whole night's judge runs score the 4-bit model.
- `QUANT=q8` before a command that only runs a model (the teacher, the judges, `yes-no`) keeps its layer matrices at
  8 bits on the GPU: Qwen3-8B then fits at batch 8 with thinking, 5.4 times as fast (`docs/compression.md`).
- Releases go only through the two GitHub workflows (top of this file).

## Tests

`cargo test --release` runs the unit tests on a tiny random model (no download needed). They check that cached
generation matches the full forward pass, that an exported model gives the same outputs as the masked one and
survives a save/load round trip, that an addressable stream reading only slot 0 is the plain model, that cached
generation matches with attention gates and n-gram inputs, that zero gates halve every head and zero n-gram rows
change nothing, that Polar Express brings singular values near 1 and Muon minimises a matrix loss, that a
continued student starts exactly where the saved one ended, that a package published at 4 bits loads as its
rounded factors, that 4-bit rounding keeps 15 levels per group and
passes the gradient straight through, that the page's 4-bit packing gives exactly the training's rounding, that
the schedule warms up, holds and decays, that a memory layer's product-key search finds exactly the best slots of
all, mixes their rows, gives gradients only to the rows it read and changes nothing while its values are zero, that a
memory package loads back (also at 4 bits), that sparse Adam moves only the rows picked and TF-IDF prefers slots
ordinary text doesn't read, that a fact's write makes the memory's output exactly δ wherever it was stored and is the
smallest change that does, and that the KL, top-1 and task metrics behave as expected.

The pages' tests are in `front-end/tests/`: `npm run unit` (Node's test runner, `unit/*.test.mjs`) and `npx playwright
test` (the pages in Chromium, with a stand-in for the model and voice; `SITE=dist` runs them on the Vite build).
Documents have regression tests (2026-11-07, the user: "build in regression testing for everything up to this point"):
`unit/docs-regression.test.mjs` (in `npm run unit`) makes every fixture in `tests/fixtures/docs` (the Halcyon review,
a report using every block, 30 real replies of the 0.8B's documents package and the 4B, plain Markdown, every form's
example, every look, DocLayNet and Crello records, the teacher's raw documents) into PDF, Word and slides, checks every
PDF's invariants (text inside its page, no two pieces of text overlapping on a line, no "?" the source lacked, the
source's words kept) and compares what each made with its snapshot in `tests/__docsnap__` (`UPDATE_DOCSNAP=1 npm run
unit` after an intended change; read the diff). The heavy checks run by hand: `node scripts/docs_regress.mjs` (the
4,000-document round trip and the package's held-out answers against `scripts/baselines/docs.json`; `--update` after an
intended change). The
self-tests check the page's models against Rust's or PyTorch's: `node front-end/chat/chat-selftest.mjs`,
`front-end/guesser/selftest.mjs`, `front-end/chat/voice-selftest.mjs`, `stt-selftest.mjs` and `vad-selftest.mjs`.

## Ideas for next steps

- A second round of DPO: pairs from the DPO'd packages' own answers (about 11 minutes a domain), with the
  format-instruction pairs kept so IFEval holds.
- DPO for the domain the base answers alone (general), on the base's own answers.
- "My documents" in the chat: people add their own files, the page cuts them into notes and uses them with every
  question, with no training and no upload (notes did more for facts than anything else, `docs/maker.md`).
- A choice of teacher for `make-package` (any OpenAI-compatible endpoint), so it doesn't need 24 GB of GPU.
- Prune bigger models such as SmolLM2-1.7B or TinyLlama-1.1B, where there is more redundancy. Qwen2 models need
  q/k/v bias support added first.
