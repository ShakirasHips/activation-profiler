# activation-profiler: working notes

The full reference for this project: every command, how each method works, and results so far. README.md is the
short public description.

`docs/architecture.md` diagrams the deployed system (AWS stacks, the router, how a question and a package travel).
Every release goes through GitHub, in two workflows run by hand from the Actions tab, on main: **Release back-end**
deploys the stack, the router and the published data from that commit with the newest site bundle (`sh
deploy/bundle-site.sh` attaches the site's large files to a GitHub Release), and **Release front-end** deploys the
pages. A change that needs both releases the back end first.
Update it in the same change as anything that adds, removes or rewires a service, bucket, endpoint or deploy step.

## Layout

Everything runs from this folder; every path in commands and defaults is relative to it.

| Folder | What it holds |
|---|---|
| `back-end/profiler/` | The Rust tool, `activation-profiler`: every command, the GUI, and the local server (`serve`). |
| `back-end/router-core/`, `router-server/` | The package router: its scoring (serde only), and its HTTP service as an axum app. |
| `back-end/router-lambda/` | That app as the AWS Lambda function (its own workspace; builds for arm64). |
| `front-end/guesser/` | The next-word guesser's model (its page was taken down on 2026-10-28): the WebAssembly model (`guesser-wasm/`, Rust) the chat runs on, the students and checks. |
| `front-end/chat/` | The browser chat page; it imports the guesser's model code and the embedder. |
| `front-end/packages/` | The packages page: every published package and its scores, and a box that routes a question. |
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

`--export` writes `config.json`, `model.safetensors` (bf16) and `tokenizer.json`. Each layer keeps only its
remaining FFN neurons and attention heads, so layers end up different sizes. Key/value heads that no remaining
query head reads are dropped too. Low-rank attention and linear FFN stand-ins are stored as two factors, which is
where their saving comes from. Skipped layers are left out, and trained `--added` layers become ordinary layers.
Because layers differ in size, Hugging Face transformers can't load the result; `bench` runs it. On the code
data, the healed 128-groups model is 114.6M params (from 134.5M) and 229 MB.

`bench` reports the original and the compressed model side by side. Next to perplexity, it shows the KL divergence
from the original's next-token distribution and how often both models pick the same top token. These catch
damage that perplexity can hide, and `search`, `heal` and `ablate` print them too. `--tasks` takes multiple-choice
questions as JSONL, `{"context", "choices", "answer"}`. HellaSwag's own `hellaswag_val.jsonl` (`ctx`, `endings`,
`label`) works unchanged. Each choice is scored by its log-probability after the context, and both raw and
length-normalised accuracy are reported, as lm-evaluation-harness does. Speed: on an RTX 4090 a 135M model is
limited by kernel launches, not arithmetic, so removing 15% of the weights gains about 5% in prefill and nothing in
decoding. Low-rank factors even cost decode speed there, since each one adds a second, smaller matmul. On the CPU,
the same model gains about 11%. Bigger models should benefit more.

Generation (the GUI's Continuation and `bench`) uses a KV cache, so each new token only runs itself through the
model. On the GPU, decoding 512 tokens went from 189 to 363 tokens/s. On CPUs with many cores, candle's default of
one thread per core made single-token steps very slow (8 tokens/s on 32 threads, 63 on 8). The tool now uses at
most 8 threads unless `RAYON_NUM_THREADS` is set.

Healing (distillation) keeps removed neurons and heads at zero with masks and leaves linear and low-rank parts
frozen, so the model stays as small as it was compressed. On the code data, merging 128 groups/layer (14.8% fewer
parameters) went from +23.5% to +10.0% test perplexity after 200 steps (about 40 s on an RTX 4090).

`linearize` leaves position 0 out of the fit and stores a fixed output for it instead: several layers' FFNs write
a huge "attention sink" vector there (norm ~19,000 against ~30 for other tokens), and fitting it ruins the map for
every other token. Layers are ranked by measured damage when replaced alone, because a small average error can still
hide blowups on a few tokens.

`train` inserts copies of existing layers whose output weights start at zero, so the model is unchanged until
training teaches them something (block expansion, as in LLaMA Pro). It checks perplexity on the `--eval` text
every `--eval-every` steps and saves the layers from the best check: past that point they only memorise the
training text. On SmolLM2-135M with the code data above, two added layers (7.1M params) took held-out
perplexity from 10.13 to 9.58 in 40 steps. In the GUI the trained layers appear as green lines between layers
and can be switched on and off; the Predict tab compares them against the original model. The GUI's **Train** tab
runs the same training with sliders for the settings, a live perplexity chart and a Stop button, and loads the
result straight into the Predict tab. The **Compress** tab runs `merge`, `linearize`, `attn` or `search` with results tables and charts (search also
shows each Pareto-optimal model's KL divergence and top-1 agreement, and has an **export** button per model and an
**Export healed model** button after healing). Its **Benchmark** section runs `bench` on an exported folder, or on the
model loaded into Predict (built in memory exactly as Export would save it, with layers switched off and the FFN
prune slider included; nothing is written to disk), and shows the comparison table; **apply** on any
result loads those compressed weights into the Predict tab next to the original model. Search mode can also
**Heal** the picked model, with a live chart, and loads the healed model into Predict. The Predict tab's
**Continuation** writes on from your text (up to 20000 tokens per Continue) with both models side by side, token by token; with auto-continue on
it starts again whenever the text or settings change.

In the **Network** tab each layer is one band: attention heads (bracketed by shared KV group) above the FFN
neurons, with the residual stream on the left and block influence on the right. Click a head or neuron to draw
its strongest direct weight paths to later units (orange, "writes into") and from earlier units (purple, "reads
from"). Strength is the norm of `W_read(B) · W_write(A)` with the RMSNorm gain folded in, optionally scaled by
A's measured activation or normalised by the other unit's weight size. The **Weights** tab shows any
q/k/v/o/gate/up/down matrix of any layer, with head boundaries and the selected unit's rows or columns marked.

Options can be combined. `--score mean-abs` ranks neurons by activation alone instead of the Wanda-style score.
GPU: CUDA is built by default (needs the CUDA toolkit / `nvcc`); pass `--gpu` to use it (`gui --gpu` runs the Predict tab on the GPU). CPU-only build: `cargo build --release --no-default-features`.

`--gpu-paging` (with any command, after `--gpu`) lets a run use more memory than the GPU has: every GPU
allocation is CUDA managed memory, which the driver pages between the GPU and system RAM, so a run that doesn't
fit slows down instead of running out of memory. It needs Linux and CUDA 13 (managed memory pools). It isn't the
default because the managed pool reuses freed memory worse than the GPU's own pool and has no limit: training
SmolLM2-360M with `--eval` held a steady 15.5 GB without paging, but with it filled the 24 GB GPU and took 3–4 GB
of RAM besides, and a GUI training run took all 30 GB of RAM in 14 minutes. Per step it costs nothing measurable
(155 against 154 ms). candle
allocates with `cuMemAllocAsync`, which only draws from the device's own pinned pool, even with a managed pool
made the device's current one; so `back-end/profiler/src/paging.rs` defines `cuMemAllocAsync` itself, which takes precedence over
the driver library's since candle links the driver directly. With paging on it allocates from a managed pool that
prefers the GPU (`cuMemAllocFromPoolAsync`), and otherwise it passes the call to the driver's own function. With
it on, the GUI counts available RAM as free GPU memory when checking a model fits. `cargo test --release
gpu_paging -- --ignored` checks allocations become managed; `PAGING_GB=4 cargo test --release
gpu_paging_oversubscribes -- --ignored --nocapture` fills 4 GB more than the GPU has free and reads it back (run it
with the GPU otherwise idle).

## Tiny next-word predictor (distillation)

Distills SmolLM2-135M into a ~1MB (at int8) Llama-architecture next-word predictor. The student is an ordinary
`model::Model` built from a small config (default 2 layers, hidden 64, 4 heads / 2 KV heads, FFN 172, tied
embeddings), so everything else in the tool works on it too.

```sh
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

Training speed: with `--gpu` the tool turns off cudarc's per-allocation event tracking (for ordering across CUDA
streams; candle uses one) and keeps freed memory in the GPU's memory pool instead of returning it at every
synchronisation. On the 5 MB guesser's setup (1.7B teacher, `1:hash:L14:x2`) that took a step from 1,096 to 752 ms
with identical results: freeing the step's tensors went from 233 to 2 ms, backward from 514 to 425 ms.
`TINY_KEEP_EVENTS=1` and `TINY_POOL_TRIM=1` turn either back on. `TINY_PROFILE=1` prints where the steps go every
100 steps; there, the teacher writing new text is about a third (`--fresh 64` halves it, reusing each sample about
twice as often) and backward most of the rest.

`data/mixed_seeds.txt` is the general and keyboard-style starting phrases together, so students learn both styles:
`{ cat data/general_seeds.txt; printf '\n\n'; cat data/typing_seeds.txt; } > data/mixed_seeds.txt`. The GUI's
Tiny tab uses it when it exists.

No training text is needed, only starting phrases (`--seeds`, default `data/prose_calib.txt`; never the held-out
text). The teacher continues random 8–32-token snippets of it at temperatures between 0.6 and 1.0 (min-p 0.05). It
writes 1,024 samples before training starts, then 128 fresh ones every 16 steps into a buffer of the latest 8,192,
so the students keep seeing new text instead of memorising a fixed corpus. All students train in the same loop on
the same batches, and the teacher's predictions on each batch are computed once and shared.

**Real text** (`--real data/real_train.txt --real-share 0.5`, or **Real text** in the Tiny tab): that share of every
batch is windows cut at random from real writing, with the teacher's predictions on them worked out as the batch is
made, and the teacher writes that much less (64 samples every 16 steps instead of 128, at 0.5). Teacher text is
easier and more uniform than what people type, so the students otherwise never see real phrasing. The text is
tokenized in 4 MB pieces, about two minutes for 492 MB. `python3 -I scripts/fetch_real.py data/real_train.txt 500`
(in a virtual environment with `pyarrow` and `huggingface_hub`) builds it from Hugging Face Parquet files, reading
row groups at random places so nothing more is downloaded than kept: about 70% general (FineWeb-Edu 172 MB,
FineWeb 102 MB, Wikipedia 71 MB) and 30% keyboard-style (Reddit posts 101 MB, Enron emails 35 MB with quoted replies
cut and wrapped lines joined, Reddit comments, English chat prompts from OpenAssistant, dialogues). Any document
sharing a line with a `data/*_eval.txt` file is left out, whatever dataset it comes from. 492 MB is about 115M tokens.

`--students` lists distillation weights (0 is plain next-token training). `/share` adds on-policy distillation: the
student also writes that share of each batch itself, continuing starting phrases, and learns from the teacher's
predictions on its own text. That way it is corrected where it actually goes wrong. Its own rows use the
distillation loss only.

The GUI's **Tiny** tab does the same with a live chart per student and the results table. It also lets you type
text to see a student's next-word suggestions, including completions of a half-typed word.

- **Vocabulary:** the student keeps the teacher's tokenizer but only the `--vocab` − 1 most frequent tokens in the
  training text (the first samples plus the starting-phrase text), plus UNK (student id 0) for everything else. If
  that text has fewer distinct tokens, the rest of the vocabulary is filled with unseen teacher tokens in id order,
  so later text needs fewer UNKs. Student id `i > 0` is teacher id `vocab.json:teacher_ids[i]`.
- **Hashed embeddings** (`--students 1:hash`): instead of a stored row per token, a token's vector is the weighted
  sum of shared learned rows for its hashed spelling: the whole token and the character trigrams, bigrams and
  single characters of `<token>`, up to 24, hashed with FNV-1a into `--hash-buckets` rows and weighted 1/√count.
  The `--hash-own` most frequent tokens (UNK included) also get a row of their own. The vocabulary can then grow
  without the model growing. The student is saved with its table worked out, so everything loads it as usual,
  plus `hash_embed.safetensors`/`.json` with the rows it's computed from; its reported size counts only those.
  `L<n>` gives one student n layers (`1:hash:L10`).
- **Repeated layers** (`x<n>`, e.g. `1:hash:L5:x2`): each stored layer runs n times in a row with the same weights,
  for more depth at the same size (as in MobileLLM's block-wise sharing). The config records it as
  `layer_repeat`; each run keeps its own keys and values, so a token costs about n times as much. The browser
  page runs it too. `search --export` refuses such models.
- **Addressable stream** (`s<n>`, e.g. `1:hash:L5:s4`): the residual stream holds n slots per token instead of one
  vector (`model::Stream`). Each attention block and FFN reads a softmax-weighted mix of the slots and writes its
  output back spread over them the same way. A slot's weight is the dot product of its RMS-normalised content
  with the block's learned query, plus a learned bias per slot, so blocks find slots by what they hold. The
  embedding starts in slot 0, the other slots start empty (learned starting values, initialised at zero), and the
  output layer reads the stream through one last query. It costs (n − 1)·hidden + (4·layers + 1)·(hidden + n)
  parameters, about 4,000 for `L5:s4` at hidden 160. With one slot it is the usual stream, and a test checks that
  addressing only slot 0 gives the plain model exactly. Hyper-Connections (2024) also keep several streams with
  learned mixing; here, blocks address slots by content and write mostly where they choose. The config records it
  as `stream_slots`. `web-export` and `search --export` refuse such models, and they can't be profiled. Not yet
  compared on real text.
- **Continuing a run** (`--init <student folder>`, or **Continue from** in the Tiny tab): every student starts from
  a saved student's weights (and hashed rows), shape and vocabulary, so the shape and vocabulary options are
  ignored. The students listed must match it (`hash` must, and `L`/`x`/`s`/`h` if given), and word heads can't be
  continued yet. `q4` may be added to a student saved without it, to finish it at 4 bits. The student is checked as loaded before training and kept unless a check beats it, so a
  continuation can't save anything worse. The learning-rate schedule (5% warm-up, cosine decay to a tenth) starts
  again, and Adam's averages start fresh, so pass about a third of the first run's `--lr`. The teacher writes a
  fresh buffer as usual.
- **Width** (`h<n>`, e.g. `1:hash:h192:L17`): a student's hidden size, with the FFN about 2.8 times it (in
  multiples of 32) and as many heads as fit at the shared head size (32). It lets students of different widths at
  the same size train side by side.
- **4-bit weights** (`q4`, e.g. `1:hash:L26:q4`): the layers' matrices are stored at 4 bits, in groups of 32 along
  each row with an f16 scale per group (`tiny::round4`: each weight to the nearest of −7..7 times the group's
  largest magnitude / 7), so about 0.56 bytes a weight instead of 1; the embedding rows stay at int8. 5 MB then
  holds about 8M parameters instead of 4.7M (26 layers at width 160, 17 at 192, 9 at 256, with a 24,576-token
  vocabulary). Every check scores the rounded weights, so checkpoints are chosen as the page runs them, and from
  the decay on the forward pass runs on them too, with the gradient passed straight through the rounding
  (quantization-aware training). The saved student is rounded, and its config records `weight_bits: 4`, so the
  size, `web-export` and the page all follow. Before training rounded, 8-bit costs nothing measurable here
  (piccolo-2: 25.4% / 37.5% word top-1 / top-3 at f32, 25.2% / 37.9% at int8). A 26-layer student at batch 32
  needs about 19 GB of GPU memory, too much next to the 1.7B teacher, so 4-bit runs use batch 16.
- **Gated attention** (`gate`, e.g. `1:hash:L14:gate`): each attention head's output is multiplied by a sigmoid
  gate worked out from the layer's input (`g_proj`, one row per head, before `o_proj`), as in Gated Attention (Qiu
  et al., NeurIPS 2025, used in Qwen3-Next). A head can then output nothing without parking its attention on an
  "attention sink", which the paper found removes sinks and huge activations and allows larger learning rates.
  The paper's best gate is one per output element (as big as `q_proj`); one per head costs 800 parameters a layer
  at width 160. The config records it as `attn_gate`.
- **N-gram input embeddings** (`ng`, `--ngram-buckets 8192`): each token's input also gets the rows of the bigram
  and trigram of student ids ending at it, hashed (FNV-1a over the ids' bytes, `model::ngram_bucket`) into a table
  of their own; ids before the start of the window hash as `u32::MAX`, and a KV cache keeps each row's last two
  ids. Only the input side grows, so the output layer, the page's main cost, is unchanged: the Over-Tokenized
  Transformer (Huang et al., 2025) found input vocabulary worth scaling even where a bigger output vocabulary
  hurts. The rows start at zero, so a new student starts out as one without them. 8,192 rows at width 160 are
  1.34 MB at int8, so a student with them needs fewer layers to stay in 5 MB. The config records it as
  `ngram_buckets`.
- **Muon** (`muon`): the layers' q/k/v/o and FFN matrices train with Muon (`back-end/profiler/src/muon.rs`) instead of AdamW, and
  everything else (embeddings, norms, gates, hashed and n-gram rows, word heads) stays on AdamW. Muon keeps
  Nesterov momentum (0.95) and replaces each step's update by its polar factor (every singular value set to 1),
  worked out with Polar Express's five minimax-optimal matrix polynomials (Amsel et al., 2025): they take every
  singular value in [0.001, 1] to within 15% of 1, where the usual Newton–Schulz polynomial leaves some at 0.47.
  The update is scaled by 0.2·√max(rows, cols), as in Moonshot's "Muon is Scalable" (2025), to match AdamW's
  update size, so the same `--lr` and weight decay (0.01) serve both. Reported to reach AdamW's loss in about half
  the steps.

  `web-export` and `search --export` refuse students with gated attention or n-gram input embeddings: the page
  doesn't run them yet. Muon changes only training, so its students export as usual. None of the three has been
  compared on real text yet. The comparison to run: `1:hash:L14` against `1:hash:L14:muon`, `1:hash:L14:gate`, and
  an `ng` student of the same size (`1:hash:L10:ng` with `--ngram-buckets 6912`: 6,912 rows take what 4 layers
  do, 1.13 MB), side by side on the same batches.
- **Schedule** (`--lr-warmup 0.05 --decay 0.2`): the learning rate warms up over the first 5% of steps, holds,
  then falls linearly to a tenth over the last 20%. Just before the decay each student is saved as
  `<folder>-stable`: continue from there (`--init`, with `--lr-warmup 0.01` and the same `--lr`) to train longer
  without first undoing a decay, which is what cost the first half of piccolo-2's continuation. `--decay 0` gives
  the old cosine schedule.
- **Weight averaging** (`--ema 0.999`): every check, and the saved student, use a running average of the weights,
  updated every step (with less weight on the past for the first steps), not the weights as they are.
- **Long-context finish** (`--long-steps N --long-seq 512`): the last N steps train on longer windows, with the
  batch shrunk to keep the tokens per step (so steps cost about the same), on a fresh buffer the teacher writes at
  the switch. The student's config records the window it last trained on (`train_context`), and `web-export` sets
  the page's context to 6 tokens less (250 for 256-token students). A model read past the length it trained on
  gets worse, so this is what lets the page read more text. The saved config records the window of the checkpoint
  kept, which can be from before the switch. On `1:hash:L14:x2` (50,000 steps, the last 5,000 at 512) no check
  in the finish beat the earlier best, so the GUI's Tiny tab no longer does it.
- **Word head** (`words`, needs `hash`, e.g. `1:hash:L5:words`): a second output that scores whole words from a
  lexicon (the `--lexicon` commonest words in the real text and first samples, default 32,768) in one step, instead
  of assembling them from tokens by beam search, and takes the half-typed word as input. A word's output vector is
  built from its spelling with the student's own hashed rows (the features of the token spelled " word", so a
  one-token word scores by that token's embedding), plus a learned bias per bucket; the typed prefix is hashed
  into `--prefix-buckets` rows and added to the final state, and the softmax runs only over the words starting
  with it. So while a word is typed, only the head reruns, not the transformer. It learns the next word at up to
  1,024 word starts per batch, with nothing typed for half of them and the first 1 to n − 1 letters for the rest,
  weighted `--word-weight` next to the token loss. Its students are reported (and their checkpoints chosen) by the
  head; the beam search's numbers for the same student are printed under the table. The browser page doesn't run
  word heads yet.

  First comparison (1.7B teacher, mixed seeds, 16,384 tokens, `1:hash:L5` against `1:hash:L5:words` side by side,
  2,000 steps, test half of `general_eval.txt`):

  | Student | Size | Perplexity | Nothing typed (top-1 / top-3) | First letter typed (top-1 / top-3) |
  |---|---|---|---|---|
  | no head (beam search) | 2291 KB | **154.5** | **17.9%** / 27.9% | **40.0% / 55.2%** |
  | word head, by the head | 3236 KB | 184.7 | 16.8% / 27.9% | 37.1% / 54.2% |
  | word head, by beam search | 3236 KB | 184.7 | 17.5% / 27.9% | 37.7% / 53.7% |

  The head matches beam search on the same model in one step, but training it jointly (weight 1.0) made the token
  model worse, and the prefix rows (4,096 × 160) plus the 32K-word lexicon add 0.9 MB. Next: train the head on a
  finished, frozen student, with fewer prefix rows and a smaller lexicon.
- **Loss:** `alpha × distillation + (1 − alpha) × plain next-token cross-entropy`. The distillation target is the
  teacher's next-token distribution over the kept tokens, with the probability of every other token moved onto UNK,
  so it is a proper distribution over the student's vocabulary. The teacher reads the real tokens while the
  student reads the UNK'd version. `alpha 0` trains without the teacher, for comparison.
- **Evaluation** uses `data/prose_eval.txt`, split like `search`: each student keeps its best checkpoint on the
  first half, and the second half is reported. A checkpoint is chosen on next-word accuracy at `--select-words`
  places (default 5,000) in the first half: the best top-3, then top-1, then perplexity, since perplexity and
  word accuracy can disagree. `--select-words 0` chooses by perplexity alone. The final test uses `--words` places
  (default 5,000) in the second half. On 1,000 places, differences under about 1.5 points were noise, which is why
  both went up from 1,000. Each check costs about 25 s per 1,000 places for a 14-layer student on an RTX 4090, so
  the Tiny tab now checks 20 times a run instead of 40. Perplexity and next-token top-1/top-3 are over the student
  vocabulary (UNK counts as a token). Next-word top-1/top-3 is measured at places where a space is followed by a
  letter: the model proposes whole words (runs of letters) by beam search over tokens, and a word scores by the
  probability of its tokens times the probability that it ends there. The teacher is scored the same way, as a
  ceiling.
- **Baseline:** a word trigram model pruned to the same byte budget. It stores only the top three next words per
  context, which is all a three-suggestion predictor needs, and backs off from trigram to bigram to most-frequent
  words.
- **ms/token:** the f32 student on the CPU, one token at a time with the KV cache.

First results, with a fixed corpus (an earlier version that trained students one at a time): 5.1 MB of generated
text plus the calibration prose (1.53M tokens), default student
(0.62M params, 670 KB at int8), 3,000 steps of batch 32 × 256 tokens each, on an RTX 4090. The vocabulary covers
99.2% of training tokens and 91.7% of test tokens. Next-word accuracy is on 1,000 places in the test half.

| Variant | Params | Size | Perplexity | Token top-1 | Token top-3 | Word top-1 | Word top-3 | ms/token (CPU) |
|---|---|---|---|---|---|---|---|---|
| teacher (SmolLM2-135M) | 134.5M | 269 MB | - | - | - | 34.1% | 49.8% | - |
| trigram (same size) | - | 670 KB | - | - | - | 14.6% | 23.0% | - |
| student, plain CE | 0.62M | 670 KB | 195.3 | 14.9% | 27.2% | 14.6% | 24.4% | 0.09 |
| student, distill 0.5 + CE 0.5 | 0.62M | 670 KB | 135.6 | 17.2% | 30.7% | 15.7% | 24.8% | 0.09 |
| student, distill only | 0.62M | 670 KB | **113.2** | **18.5%** | **33.1%** | **16.6%** | **26.2%** | 0.09 |

Distillation cuts perplexity by 42% against plain training on the same data and model. Plain training stops
improving on validation after about 1,250 steps and then overfits; the distilled students were still improving at
3,000 steps. On whole words, the gain over the trigram baseline is real but modest: 16.6% vs 14.6% top-1 and 26.2%
vs 23.0% top-3, with the teacher at 34.1% / 49.8% as the ceiling.

Hashed embeddings (online corpus, 3,000 steps, distill only, `--hash-buckets 2048 --hash-own 512`; vocabulary built
from the first 1,024 samples). At the default size the stored table is 85% of the student, so hashing it frees
most of the model:

| Variant | Vocabulary (test tokens covered) | Params | Size | Perplexity | Token top-1 | Word top-1 | Word top-3 |
|---|---|---|---|---|---|---|---|
| stored table, 2 layers | 7,266 (89.2%) | 0.56M | 605 KB | 135.5 | 18.1% | 15.1% | 25.1% |
| hashed, 2 layers | 7,266 (89.2%) | 0.25M | 285 KB | 122.6 | 20.8% | 14.8% | 24.8% |
| hashed, 10 layers | 7,266 (89.2%) | 0.62M | 671 KB | 91.4 | 24.1% | 14.2% | 26.0% |
| hashed, 10 layers | 16,384 (93.8%) | 0.62M | 689 KB | - | 21.2% | **15.7%** | **26.0%** |

At half the size, hashed embeddings predict tokens better than the stored table. Spending the freed parameters on
8 more layers cuts perplexity by a third, but whole-word accuracy barely moves: token accuracy counts every position,
including the easy ones inside words. A larger vocabulary cuts test UNKs from 10.8% to 6.2% at the same size
(perplexity isn't comparable across vocabularies). The full 49,152-token vocabulary runs out of memory on a 24 GB
GPU at batch 32, since the logits alone are 1.6 GB.

At the 5 MB guesser's shape (hidden 160, FFN 448, 5 heads, 1 KV head), distilled from SmolLM2-1.7B on
`general_seeds.txt` for 6,000 steps, with a 16,384-token vocabulary (94.8% of test tokens covered, against 92.6% for
the deployed student's 12,288) and `--hash-buckets 4096 --hash-own 1024`, on held-out general text:

| Variant | Params | Size | Perplexity | Word top-1 | Word top-3 | ms/token (CPU) |
|---|---|---|---|---|---|---|
| deployed student (10 layers, stored table, ~40,000 steps) | 4.73M | 4876 KB | 51.76 | **25.5%** | **37.0%** | 0.57 |
| hashed, 14 layers, 6,000 steps | 4.69M | 4842 KB | 95.05 | 22.6% | 33.5% | 1.23 |
| hashed, 5 layers, 6,000 steps | 2.20M | 2291 KB | 100.50 | 21.5% | 32.6% | 0.39 |

Both were still improving at the last check, so training length is the gap; the 2.3 MB student is within 4 points
of the deployed one at under half its size. (Perplexities aren't comparable across vocabularies.)

The overnight `1:hash:L14:x2` student (50,000 steps, mixed seeds) didn't beat the deployed one, and each layer
running twice made it twice as slow (second half of `general_eval.txt`, `front-end/guesser/compare.mjs` for keystrokes):

| Student | Size | Keystrokes saved | Word top-1 / top-3 (int8) | ms/suggestion (Node) |
|---|---|---|---|---|
| deployed (10 layers, stored table) | 5.3 MB | **49.4%** | **25.8% / 37.3%** | **26.5** |
| `1:hash:L14:x2` | 5.5 MB | 48.6% | 24.7% / 36.2% | 50.9 |

So the GUI's Tiny tab now trains `1:hash:L14` (no repeat) for 50,000 steps into `runs/tiny/tiny-l14/`.

That run (`runs/tiny/tiny-l14/alpha-1-hash-L14`) came out level with the deployed student. Continued for another 50,000
steps at lr 7e-4 (`runs/tiny/tiny-l14-v2/alpha-1-hash-L14`), its held-out perplexity first rose from 62 to 64 while the
learning rate was high, but the finished student is ahead on every score, if narrowly (second half of
`general_eval.txt`; typing from `front-end/guesser/compare.mjs`, ms from `selftest.mjs`):

| Student | Size | Keystrokes saved | Typing top-1 / top-3 | Word top-1 / top-3 (int8) | ms/keystroke (Node) |
|---|---|---|---|---|---|
| deployed (10 layers, stored table) | 5.3 MB | 49.4% | 22.2% / 34.0% | 25.8% / 37.3% | **19** |
| `1:hash:L14`, 50,000 steps | 5.5 MB | 49.0% | 21.8% / 34.0% | 25.2% / 37.9% | - |
| `1:hash:L14`, 100,000 steps | 5.5 MB | **49.9%** | **22.9% / 35.7%** | 25.3% / **38.3%** | 27 |

The page has both, chosen from a **Model** menu, with a benchmark table and a section on how they differ:
**piccolo-2** (the default) is `guesser-l14.bin` with `results-l14.json` (the 100,000-step student, from
`web-export --out` into a copy of `front-end/guesser/`), and **piccolo-1** is `guesser.bin`, the first deployed one, whose
`selftest.json` and `trigram.bin` stay. piccolo-2 takes 240 ms to load against 15, since the page works out its
token table.

**piccolo-3** (the default until piccolo-3.1, below) was `guesser-h256.bin` with `results-h256.json`: `1:hash:h256:L9:q4:muon`, the Tiny
tab's run into `runs/tiny/tiny-h256/` (continued from `runs/tiny/tiny-q4/alpha-1-hash-L9-h256-q4-stable`). Same tests as above, second
half of `general_eval.txt`; word accuracy from `web-export --words 5000`, typing from `front-end/guesser/compare.mjs`, timings in
one session on an idle machine:

| Student | Size | Keystrokes saved | Typing top-1 / top-3 | Word top-1 / top-3 (5,000, page) | ms/suggestion | ms/keystroke | Load |
|---|---|---|---|---|---|---|---|
| piccolo-3 (`1:hash:h256:L9:q4:muon`) | 5.75 MB | **51.6%** | **23.7% / 38.3%** | **25.3% / 38.8%** | 39 | 34 | 460 ms |
| piccolo-2 (`1:hash:L14`) | 5.5 MB | 49.9% | 22.9% / 35.7% | 23.6% / 36.9% | 23 | 19 | 240 ms |
| piccolo-1 (10 layers, stored table) | 5.3 MB | 49.4% | 22.2% / 34.0% | - | 16 | 14 | 23 ms |

4-bit costs it 0.1 point (25.4% / 38.9% at f32). It is the best on every score but the slowest: its wider rows cost
more than piccolo-2's extra layers.

**piccolo-3.1** replaced piccolo-3 on the page (same files, `guesser-h256.bin` and `results-h256.json`; the model
menu remembers it as `piccolo-3.1`). It is the Tiny tab's run into `runs/tiny/tiny-h256-v2/`: piccolo-3 continued from
`runs/tiny/tiny-h256/alpha-1-hash-L9-h256-q4-muon-stable` (just before its decay) for another 100,000 steps at the same lr
(1.5e-3). Same tests, same shape, so the same speed:

| Student | Keystrokes saved | Typing top-1 / top-3 | Word top-1 / top-3 (5,000, page) | f32 | ms/suggestion | ms/keystroke | Load |
|---|---|---|---|---|---|---|---|
| piccolo-3.1 | **52.1%** | **24.6% / 39.5%** | **25.5% / 39.4%** | 25.5% / 39.5% | 38.5 | 34 | 470 ms |
| piccolo-3 | 51.6% | 23.7% / 38.3% | 25.3% / 38.8% | 25.4% / 38.9% | 39 | 34 | 460 ms |

Gains of 0.2–1.2 points: on 1,000 typing words that is at the edge of noise, but the 5,000-place word top-3 (+0.6)
agrees.

**Against SmolLM2 itself.** `word-score --gpu --model <id> --eval <file> --words N` scores any model with the same
places and word search as `web-export` (251 tokens of context, as the page reads). `general_eval.txt` comes from
FineWeb and 2023 Wikipedia, which SmolLM2 trained on, so its scores there are inflated by documents it has seen; the
2026 docs of this project (CLAUDE.md and the READMEs, tables and code removed) are text it can't have seen. Next
word with nothing typed, top-1 / top-3:

| Model | general_eval (5,000) | typing_eval (3,000) | this project's docs (3,000) |
|---|---|---|---|
| SmolLM2-1.7B | 45.1% / 63.1% | - | - |
| SmolLM2-360M | 39.9% / 58.0% | - | - |
| SmolLM2-135M | 36.4% / 53.7% | 31.5% / 47.6% | 21.2% / 34.0% |
| piccolo-3.1 (page, 4-bit) | 25.5% / 39.4% | 26.3% / 40.3% | 14.1% / 23.3% |

With the first letter typed, the 135M gets 65.6% / 81.7% on general_eval, 61.8% / 79.6% on typing_eval and 46.7% /
63.6% on the docs. The gap to the 135M is smallest on keyboard-style text (5 / 7 points) and largest on the
FineWeb/Wikipedia text it partly memorised (11 / 14).

## Browser guesser and deployment

`web-export` packs a student (int8 weights and tokenizer tables) into `front-end/guesser/guesser.bin` and writes
`front-end/guesser/selftest.json`; `node front-end/guesser/selftest.mjs` checks the JavaScript in `front-end/guesser/` against the Rust model (tokenizer,
logits, suggestions, greedy writing). `front-end/README.md` describes the pages; `sh front-end/guesser/build-wasm.sh` rebuilds the
WebAssembly model from `front-end/guesser/guesser-wasm/` (Rust; needs `rustup target add wasm32-unknown-unknown`). The guesser's page
(tiny-ai.duckii.dev/guesser/) was taken down on 2026-10-28, and CloudFront redirects its address to the chat; the
page is in git history before then. The Release front-end workflow puts the pages online (`deploy/deploy-frontend.sh`, below).
The deploy builds every page with Vite (`front-end/vite.config.mjs`, `cd front-end && npm ci && npm run build` →
`front-end/dist/`): the scripts, workers, stylesheet and fonts go into `assets/` named by their contents, so they
are cached for a year and only new ones are uploaded, and the pages are checked on every load. The deploy then removes the site files that neither this deploy nor the
previous one uses (`assets.json` lists a build's assets). The sources import each other plainly, so `front-end/`
still runs as it is (`python3 -m http.server -d front-end`, `serve`) and in Node; the browser tests run on both
(`SITE=dist npx playwright test` in `front-end/tests/` for the build). `scripts/` rebuilds the downloaded training text.

A 4-bit student's layer matrices are packed as `q4` blobs (two weights a byte; in each group of 32, byte j holds
weight j and weight j + 16) with `f16` group scales, and the WebAssembly model (`matvec_rows` in `front-end/guesser/guesser-wasm/lib.rs`) unpacks a
group with one 16-byte load; without SIMD, `jsMatvec4` does the same. The self-test runs both against the Rust model's rounding, which is
the training's bit for bit.

A student with hashed embeddings is packed with only the rows its table is computed from and each token's
spelling; `guesser.js` works the table out when the page loads (in f32, in the same order as Rust, then at int8),
so the self-test still matches bit for bit. The hashed 0.62M student with a 16,384-token vocabulary is a 1.36 MB
`guesser.bin` (0.69 MB of model, 0.67 MB of tokenizer tables) and loads in about 0.2 s.

`web-export` also writes `front-end/guesser/trigram.bin`, a word trigram as big as the student (from `--trigram-text`), which the
page can show next to the model's suggestions, with both scores from `front-end/guesser/results.json`.

`node front-end/guesser/compare.mjs <node_modules>` compares the page's guesser and trigram with two published JavaScript word
predictors, [ppmpredictor](https://www.npmjs.com/package/@willwade/ppmpredictor) (PPM, aimed at AAC) and
[predictionary](https://www.npmjs.com/package/predictionary) (dictionary with bigrams), installed anywhere with
`npm install --prefix <dir> @willwade/ppmpredictor@0.0.13 predictionary@1.6.0`. A simulated typist accepts a
suggestion (one key, which also types the space) as soon as the word is among the three shown, else types it.
Words are compared ignoring case, since ppmpredictor lower-cases everything. The libraries learn from the first
2M characters of each file the trigram is built from, with default settings. On 1,000 words of the second half of
`data/general_eval.txt`, with the shipped 5 MB student:

| Predictor | Keystrokes saved | Word top-1 | Word top-3 | ms/suggestion (Node, CPU) |
|---|---|---|---|---|
| student (`guesser.bin`, 5.3 MB) | **49.4%** | **22.2%** | **34.0%** | 59 |
| trigram (`trigram.bin`, 4.9 MB) | 39.3% | 14.4% | 23.8% | 0.1 |
| predictionary 1.6.0 | 33.6% | 10.1% | 16.8% | 10 |
| ppmpredictor 0.0.13 | 22.8% | 10.5% | 16.8% | 133 |

Their code is small (8 KB and 21 KB minified), but what they learned here is as big as the student: predictionary's
dictionary is 7.3 MB (2.1 MB gzipped), ppmpredictor's word list and bigrams 7.6 MB (2.7 MB), and its character model
can't be saved, so it retrains from the text on every load. The student's 59 ms was before the speed-ups below.

Speed (Node, CPU, 293 suggestions while typing through held-out text, 5 MB student): a suggestion took 64 ms, of which
45% was attention in plain JavaScript, 22% matrix products, 14% a second pass over the vocabulary per candidate
word for the chance that the word ends, and 10% choosing candidates (building strings for the prefix check,
sorting every allowed token). Attention now runs in WebAssembly SIMD (`scores` and `mix` in `matvec.c`, around a
softmax in JavaScript, with each sequence's keys and values copied into the kernel's memory once per layer), the
end-of-word mass comes out of the softmax pass, candidates are picked top-8 without sorting, the prefix check
compares against the rest of the prefix, and the output layer runs the candidates together. That brought it to
29 ms (typing: 43 → 24 ms median per keystroke), with the self-test unchanged. A GPU (WebGPU) wouldn't help at this
size: a step is at most 8 rows of a 4.7M-parameter model, and each GPU call has a fixed delay.

The whole forward pass now runs in WebAssembly, written in Rust (`front-end/guesser/guesser-wasm/`, embedded in `guesser-wasm.js`
as base64 like the C kernels it replaces). The module keeps a copy of `guesser.bin` and every sequence's keys and
values, so a step is one call: no copying keys and values in per layer, and no JavaScript between the matrix
products. It also does the exponentials of the search's softmax over the vocabulary (`exp_sums`). Rust's `f32::exp`
is libm in software on wasm32, which took 12% of the time, so exponentials use a SIMD Cephes `expf` (`exp4`).
Attention runs per head with the query and the weighted sum in registers, summing four positions' scores at once.
`Model` stays as the plain JavaScript fallback; `WasmModel` has the same interface. Typing through 1,300
characters of `general_eval.txt` twice (Node, median per keystroke): piccolo-1 19.7 → 14.8 ms, piccolo-2 28.2 →
20.9 ms, with the self-test's largest logit difference 1.1e-5 (was 9.5e-6) and every suggestion unchanged. The
matrix products are now over half the time, and they're compute-bound: with beam 8, the output layer alone is
8 × 16,384 × 160 multiply-adds per step. Two ways to speed them up were measured, but neither is used:
fused multiply-add (relaxed SIMD, which needs a second build for browsers without it) took 10% off, and
int16 activations (`i32x4.dot_i16x8_s`, eight products an instruction) 18%, but those push the largest logit
difference to 1.45e-3, over the self-test's 1e-3 (still with every suggestion identical). Kept to the output
layer and the matrices that read RMS-normed input, int16 stays within it (8.7e-4).

The page's **GPU** switch runs the model with WebGPU instead (`front-end/guesser/guesser-gpu.js`, `GpuModel`; the guesser's
methods are async for it). A step is one command buffer, about ten compute passes a layer, and one readback of the
logits wanted. The weights are the file as it is, read a 32-bit word at a time; keys and values live in a pool on
the GPU, a fork is copied there before the next step, and the logit lens and the search's softmax stay on the CPU
model. Matrix rows are split over 16 threads each: one thread per output left too few threads busy, and a step
took twice as long. `node front-end/guesser/selftest.mjs --gpu <node_modules>` runs the self-test on the GPU with Dawn's Node
package (`npm install --prefix <dir> webgpu`): largest logit difference 9.5e-6, every suggestion and greedy
continuation identical, and the model view matches too (4-bit as well). On the RTX 4090 it reads a context at 0.03
ms a token against 0.25 on the CPU (a suggestion from scratch: 25 ms against 79), but typing is slower (20 ms a
keystroke against 15): a keystroke is about five dependent steps, each waiting for a readback. In Dawn's Node
package that wait is 3.5 ms (median; 0.4 ms at best), because it polls; the GPU work in a step is about 1.6 ms.
A browser's round trip wasn't measured.

## What gets measured

| Unit | Score |
|---|---|
| FFN neuron | RMS of its activation (input to `down_proj`) × L2 norm of its `down_proj` column, as in Wanda |
| Attention head | RMS of the head's output × norm of its `o_proj` slice, ranked relative to its layer's mean |
| Layer | Block Influence: mean of `1 - cos(h_in, h_out)` over tokens, as in ShortGPT |

Pruning is done with masks (multiplying by zero), so it measures quality loss only. To get a model that is
actually smaller, use `search --export` (see above).

## First results (SmolLM2-135M, 40 × 256-token calibration windows, 20 eval windows)

Profile-guided vs random selection (prose profile, prose eval, baseline perplexity 18.9):

| Pruned | Params removed | Guided | Random |
|---|---|---|---|
| 30% FFN neurons per layer | 17.7% | +70% | +6684% |
| 40 heads | 2.2% | +50% | +86% |
| 80 heads | 4.4% | +116% | +763% |
| 4 layers (lowest BI) | 10.5% | +55% | +196% |

Task specificity (40% of FFN neurons pruned):

| Profiled on ↓ / evaluated on → | prose | code |
|---|---|---|
| prose | +131% | +138% |
| code | +313% | **+87%** |

A code profile protects code ability and hurts prose much more. In other words, pruning by what a task actually
uses does specialize the model.

## Is depth smooth? (`depth`)

A residual layer computes `h + f_l(h)`, one Euler step of `dh/dt = f(h, t)`. If `f_l` changed smoothly with `l`,
the layers could be stored as a few functions of depth (and run for any number of steps). `depth` tests this for
the FFNs (post-attention norm plus MLP), with position 0 left out of the statistics:

- **Swap:** every layer's FFN run on every other layer's held-out inputs, against that layer's own output. The
  error is % of the output's energy: 0 is identical, 100 is no better than having no FFN. It compares functions,
  so it needs no alignment. A second version first scales the output by the best single factor.
- **Matching:** FFN neurons have no fixed order. Permuting gate/up rows and down columns together, or flipping a
  neuron's up row and down column, gives the same function. So neurons of adjacent layers are matched one to one
  (Hungarian algorithm on |activation correlation| over the calibration text), and the weights are compared
  before and after.
- **Interpolation:** each inner layer's FFN replaced by the mean of its two neighbours (by index, and matched to
  it), measured by output error and by perplexity/KL, next to removing the FFN or using the previous layer's.

Results on SmolLM2-135M, code data, 40 windows each: **the FFNs are not smooth in depth**. A neighbour's FFN
gives 87–450% error on a layer's inputs (mostly 150–300%), so it does more harm than no FFN. With the best scale
it is still 82–100%: the outputs are nearly orthogonal. Matched neurons correlate at 0.25 on average (0.05 for the
same index; each neuron's best partner, shared or not, only 0.30), and only 1–5% of matched pairs pass 0.5. After
matching, weight cosines are 0.00–0.04. The mean of both neighbours gives 97–132% error and about the same
perplexity hit as deleting the FFN (e.g. layer 14: +7.5–7.9% vs +6.5%); matching hardly changes that. A few
layers are special: replacing layer 1's FFN with layer 0's took perplexity up by 1.4 million %, and removing
layer 11's FFN costs +1085%. So a continuous-depth form can't be read off a pretrained model's weights. It needs
shared weights with per-layer corrections and retraining, or training that way from scratch.

## Could a model be fetched in pieces? (`sparsity`)

`sparsity --gpu --model <id> --data <text> --other <text>` keeps, for each token, only its strongest share of each
layer's FFN neurons (|activation| × ‖down_proj column‖, chosen from the full model's own activations, so an oracle
and an upper bound), and counts how many neurons a 256-token window and the whole text use between their tokens.
The neurons the first three quarters of the text used then form a "topic pack" that every token is limited to, on
held-out windows of the same text and on the second text. SmolLM2-360M, 40 windows of `general_eval.txt`, code as
the other text:

| Kept per token | Perplexity (15.10) | KL | One window uses | Whole text uses | Covers 99% of uses |
|---|---|---|---|---|---|
| 2% | 264,836 | 9.80 | 76% | 100% | 93% |
| 5% | 1,318 | 4.50 | 95% | 100% | 95% |
| 10% | 88.2 | 1.76 | 99% | 100% | 97% |
| 20% | 23.0 | 0.43 | 100% | 100% | 98% |
| 30% | 17.5 | 0.15 | 100% | 100% | 98% |
| 50% | 15.4 | 0.025 | 100% | 100% | 99% |

Per token, half the FFN neurons can go for 2% perplexity, so there is sparsity to save compute (as in Deja Vu or
PowerInfer, with a predictor and the weights at hand). But a single passage already uses nearly every neuron, and
use is spread evenly, so no topic pack is smaller than the whole FFN: fetching only the neurons a text needs
doesn't work for this model. SmolLM2-135M gave the same picture (10% per token: 99% of neurons in one window).

## Domain packages and the router (`pack-train`, `pack-eval`, `pack-distill`, `route-build`, `route`, `base-train`, `judge`)

One chat model that every user has (SmolLM2-360M-Instruct), plus small LoRA updates to all its matrices
("packages"), each trained on one domain's conversations with the model frozen, to be streamed in as a
conversation needs them. Several can answer together: their next-token distributions are mixed by weight
(`back-end/profiler/src/pack.rs`). `python3 -I scripts/fetch_domains.py data/domains` writes law (Reddit legal advice), finance
(FiQA), chit-chat (SODA), eight StackExchange sites (cooking, travel, gardening, diy, fitness, pets, cars from
mechanics, parenting), general (everyday requests from smoltalk's smol-magpie-ultra, no maths or code) and a mixed
test set. The shipped packages are trained on a bigger model's answers to these questions instead (see "Packages
from a teacher's answers" below). Training counts the assistant's replies only. The law rows' answers
are several Reddit comments joined with "Answer #N:" (59% of rows), often opening with a joke, with quoted lines
(18%), links (14%), user and subreddit names and edits, so the script keeps the first comment that is at least 250
characters, doesn't mention Reddit, OP or moderators, doesn't swear and isn't a question back, with that markup
and "I am not a lawyer" openers taken out (`python3 -I scripts/fetch_domains.py data/domains 12000 law` fetches
only law again). Packages trained before this learned to write "Answer #2:" and quote the question back with
`>`. Retrained on the cleaned text, law-r2 goes from 20.9 to 15.0 on its test half (−28%); on all 400 cleaned
test conversations, 15.7 against 16.1 for the one trained before (base 21.5). Its answers lose the Reddit format
but are no more often right: a 360M model with 0.6M parameters of law gets the shape of advice without the law.
law-r8 and law-r32, below, are still from the old text.

```sh
$B pack-train --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --data data/domains/law --rank 2 --steps 5000 \
    --batch 1 --seq-len 512 --out runs/packs/law-r2
$B route-build                                         # -> runs/packs/router.json, router.safetensors, embedder.bin
$B route "Should I put my bonus into my 401k?" "what about the tax if I take it out early"
$B pack-publish                                        # -> runs/site: the router and each domain's package at 4 bits
$B serve                                               # the package server, on http://localhost:8787
$B ask --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct "My landlord kept my deposit. Can he do that?"
sh deploy/bundle-site.sh "new law package"             # attach runs/site to a GitHub Release; then Actions > Release
```

5,000 steps of one 512-token window, about 9 minutes each on an RTX 4090. Test perplexity of the assistant's
replies, base → with the package at rank 2 / 8 / 32 (S / M / L; 0.6 / 2.4 / 9.8 MB at 4 bits): law 20.2 → 13.8 /
13.7 / 13.6, finance 17.5 → 14.8 / 14.7 / 14.7, chit-chat 5.95 → 3.91 / 3.80 / 3.73. Size barely matters, so S is
the one to ship, and every run's best check was its last, so they aren't finished. A step at 1,024 tokens needs
15.5 GB: the out-of-memory errors at that length came from CUDA's memory pool growing every step, which one
synchronize per step in `pack::train` stops.

**The router** (`back-end/profiler/src/router.rs`) picks the packages: it embeds the conversation's user turns with potion-base-8M at
4 bits (`front-end/embedder/model.bin`, which the chat page runs in the browser too), each earlier turn weighted half
the next, and scores each domain by the cosine to its nearest of 16 centroids (spherical k-means over up to
12,000 user turns of its training conversations). It picks the best domain and any within 0.02 of it, or none if
the best is under the cut-off, chosen on half the test questions to separate in-domain turns from 48 hand-written
off-topic ones (`data/domains/offtopic.txt`). A domain costs 8 KB of centroids (f16), so 1,000 packages make an
8 MB index. The package used for a domain is its smallest one in `runs/packs/`, except for the domains the base model
answers by itself (`route-build --base-only chitchat`, kept by later builds): they are still routed, so a greeting
isn't sent to law, but count as the base model in the mix. Chit-chat is one because its package made things worse.
SODA's dialogues are between two people, so the package taught the assistant to play one: "You doing much
tomorrow?" got "Yeah, I'm going to work." and "I'm so tired today" got "You look tired too." The base answers as
an assistant, and the assistant-style small talk there is (`everyday-conversations`) is what SmolLM2-Instruct
was already tuned on. The Packages tab's chat has **Pick
packages automatically**, which shows the scores and what it picked.

Right domain first, on every user turn of the held-out conversations:

| Scored by | First turn (970) | Later turn alone (1,163) | Later turn with earlier ones |
|---|---|---|---|
| 1 centroid a domain (its mean) | 93.4% | 90.5% | 94.6% |
| 4 centroids | 94.2% | 90.7% | 95.0% |
| **16 centroids (saved)** | **95.1%** | 92.4% | **95.0%** |
| every stored turn (mean of the 5 nearest) | 96.7% | 93.6% | 90.5% |

These are with the f32 model. Earlier turns matter for chit-chat's short replies. At the cut-off (0.41), on the other
half, 97.1% of in-domain turns get a package and 91.7% of off-topic questions don't; the ones that get through go to finance (a car's
check-engine light, 0.59), whose StackExchange questions share their "how do I" phrasing. Greetings ("hi!",
0.86) go to chit-chat. Of the 87 law-about-money and finance-about-law questions, 69 go to law, 13 to finance and
2 to both. Subtracting the mean embedding first (to drop what every text shares) gained a point on picking the
domain but cost the cut-off badly (75% of in-domain turns accepted), so it isn't used. With more domains, an
off-topic question would more often have a package of its own to go to. With the 4-bit model the router uses now:
95.3% / 93.1% / 95.0%, and a cut-off of 0.44 that 94.6% of in-domain turns pass and 91.7% of off-topic ones don't.
(These numbers are for the first three domains.) The router now has 12 domains: the 10 with packages, plus
chit-chat and general, which the base answers (`route-build --base-only chitchat,general,smalltalk`; smalltalk has
no `train.jsonl`, so it isn't a domain). General catches everyday questions that would otherwise go to the
nearest package. The cut-off is chosen only on what it does to packages: turns of chit-chat and general are left
out of the in-domain turns, and an off-topic question routed to one of them counts as turned away, since the base
answers it either way. Counting them as before had pushed it to 0.485, where "How do I stop my sourdough being
so dense?" (cooking 0.433) got no package. Now it is 0.430: on the second half, 98.4% of turns of domains with a
package get one and 91.7% of off-topic questions don't (touch typing goes to parenting, weather and climate to
gardening). Domains within the margin of the best are mixed in only if they clear the cut-off themselves, so that
question doesn't also bring in parenting (0.425) and chit-chat (0.421). In-domain turns go to the right domain 89–95% of the time (general 75%,
chit-chat 86%).

Earlier turns at half weight sent a question after small talk to chit-chat: "Hey, how are you?" then "How do i go
about dealing we weeds?" scored chitchat 0.64, gardening 0.59, so the base model answered. So when the earlier
turns make a conversation small talk (its best domain is one the base answers), and the latest turn by itself
clears the cut-off for a domain with a package, the latest turn decides (`router_core::Index::route`, which the
profiler, its server and the Lambda function share). A vague follow-up still keeps its topic
("what about the tax if I take it out early" after a 401k question goes to finance). On the held-out later turns,
which never change topic, it costs 87.1% → 83.7% right (`route-build` prints "Later turns as routed"). All 39
turns it gets wrong are in two-person chit-chat dialogues and now get a package: "It does?" scores finance 0.60.
A margin over the cut-off wouldn't separate them, since they score 0.49–0.74 and the weeds question 0.59. Routing
each later turn alone, or leaving earlier small-talk turns out, did as well or worse (83.7%, 80.7%). A vague
follow-up after a real question can still go to chit-chat: "yeah, why is that?" after "My tomatoes have yellow
leaves" scores chitchat 0.64, gardening 0.41, with the context or without.

**Words weighted by domain** (`route-build --word-floor 0.25`, the default since 2026-10-29). A text's vector is
the mean of its tokens', so "Where was Raphael Lemkin born?" was mostly "where", "was" and "born", which every
domain uses. `route-build` now weights each token by how unevenly the domains' user turns use it: one minus the
entropy of its rate per domain over the most it can be, from 0.25 up (the 0.27, where 0.26, help 0.30, dog 0.77,
mortgage 0.94, war 0.93), with tokens seen fewer than 5 times, such as most names, at 1. The weights go into the
embedder itself (each token's group scales, so it stays 4 bits and 4.2 MB): every client embeds as routing does
and its code is unchanged, and the file's new name tells the server it changed. The page's code routes 40 WW2
questions to the same domain at the same score as Rust. Against the unweighted router, same data:

| | first turn | later, alone / with context | later as routed | in-domain get a package | off-topic turned away | WW2 fact questions to ww2 |
|---|---|---|---|---|---|---|
| unweighted (cut-off 0.430) | 89.7% | 82.2% / 87.0% | 82.8% | 98.4% | 83.3% | 164 of 309 |
| a stopword list, both sides | 88.6% | 78.2% / 81.5% | 77.7% | 97.3% | 87.5% | 153 |
| domain weights from 0.02 | 89.7% | 75.2% / 83.0% | 80.0% | 97.3% | 91.7% | 191 |
| **domain weights from 0.25** (cut-off 0.395) | **90.3%** | 81.3% / **87.7%** | **83.7%** | 98.3% | **91.7%** | **203** |

Leaving out a fixed list of joining words did worse everywhere: potion's vectors already make them short, and
without them a question of names is left to rare tokens it embeds weakly.

**Chat-style questions, clear winners and a must-route list** (issue #35, 2026-10-31). "How do I stop my sourdough
being so dense?" stopped getting the cooking package when writing, tech and smalltalk were added: cooking 0.397, the
new cut-off 0.400. The cut-off was set on the domains' held-out conversations, long forum posts, while the chat gets
short typed questions, which score lower. Three changes:
- `scripts/route_questions.py`: the 8B writes messages as people type them to a chat (40 prompts of 10 for each of 15
  domains, chitchat left out; about 390 a domain), 100 a domain held out (`chat-eval.jsonl`, scored by `route-build`
  and used to set the cut-offs) and the rest added to the domain's routing questions (`route-chat.jsonl`, read with
  `route.jsonl`).
- A clear winner under the cut-off is picked anyway (`Settings::lead`, `lead_floor` in router.json; `router_core::pick`):
  at least `lead_floor` and `lead` ahead of the next domain. With only 48 off-topic questions, choosing it by a
  trade-off swung from run to run (once 12.5 points of off-topic questions for under one of in-domain ones), so
  `route-build` takes the setting that gives the most in-domain questions their own package without letting a single
  more off-topic question through, over both halves: 0.37 and 0.11.
- `data/domains/route-must.jsonl`: 48 conversations as people type them, each with the domain it must go to ("base":
  no package). `route-build` scores the new router and the one it replaces on them, and doesn't save a router that
  gets one wrong that the old one gets right (`--allow-misses` saves it anyway).

Same code and test questions (the held-out conversations of all 16 domains now, so not comparable with the table
above), with and without the chat-style routing questions:

| | forum first turns | later, alone / with context | chat-style, right domain | chat-style getting their package | must-route |
|---|---|---|---|---|---|
| live router (cut-off 0.400) | | | | | 42 of 48 |
| without chat questions (cut-off 0.400) | 88.8% | 74.8% / 77.6% | 80.6% | 81.7% | 43 of 48 |
| **with them** (cut-off 0.410, clear winners) | 88.7% | 74.0% / 76.7% | **85.3%** | **85.9%** | **45 of 48** |

In-domain turns getting a package (98.2%) and off-topic ones turned away (91.7%) are the same in both. The chat-style
questions in the index are most of the gain; clear winners add 0.3 points. Still wrong: "Do I need a lawyer to write
a will?" (writing 0.64, law 0.48: "write"), "what should i pack for a week in italy" (travel 0.385, 0.10 ahead) and
"what happened at dunkirk" (ww2 0.32). Scoring each domain by the mean of its 5 nearest stored questions instead of
its nearest of 16 centroids does better on every column (forum first turns 92.1%, later with context 83.7%,
chat-style 90.9%), at the cost of keeping the questions themselves (up to 12,000 a domain) in the router.

More centroids scored by the mean of the nearest few (`route-build --centroids N --near K`; `Settings::near`, 1 for a
router.json from before) come close for 1 MB instead of 98 MB. Right domain first, same test questions:

| | forum first turns | later, alone / with context | chat-style |
|---|---|---|---|
| 16 centroids, nearest 1 (live) | 88.7% | 74.0% / 76.7% | 85.3% |
| a sample of 2,000 questions a domain, 5 nearest | 90.5% | 73.2% / 72.8% | 88.5% |
| 64 centroids, mean of nearest 3 | 90.3% | 78.4% / 82.7% | 88.2% |
| 128 centroids, mean of nearest 3 | 90.8% | 80.1% / 82.8% | 88.4% |
| every stored question, 5 nearest | 92.1% | 83.4% / 83.7% | 90.9% |

128 and 3 also took chat-style questions getting their own package from 85.9% to 89.7% and later turns as routed from
71.9% to 79.4%, but its cut-off (0.445) let one more of the 24 off-topic questions through and it sent "What is the
capital of France?" to WW2 (0.447), so the must-route check refused it; with 5 nearest the sourdough question fell
under the cut-off, with 64 centroids "How do I fix a leaking tap?" went to writing. Each variant gains on average and
loses one borderline question, so the live router stays until the cut-off rests on more than 48 off-topic questions:
counting the base-only domains' held-out questions as off-topic instead pulled it down to 0.345 and let 37.5% of the
real off-topic questions through. `route-build` reports the two apart now. The must-route check judges by what the
user gets: a domain with no package in the packages' folder counts as the base model.

**Packages from a teacher's answers.** The Reddit and StackExchange answers are short, chatty and often wrong,
and packages trained on them made the 360M's answers worse (judge results below). So `pack-distill` has
Llama-3.1-8B-Instruct answer each domain's questions (up to 4,000 training and 400 held-out first user turns)
under `data/domains/teacher-system.txt` (direct, practical, under 200 words, no refusals or disclaimers), at
temperature 0.7 with up to 400 tokens, into `data/teacher/<domain>/` (`data/teacher/run.sh`, `run2.sh` and
`evals.sh`; refusals are left out). Small talk is done in two passes: the teacher first writes the messages people
type from `data/domains/smalltalk/instructions-*.jsonl`, `convert_users.py` turns them into user turns, and the
teacher answers them as a friendly assistant that doesn't pretend to have a life. Packages at rank 2 on the 360M
(`runs/packs/`, 5,000 steps) take test perplexity on the teacher's answers down 10–15% (law 4.22 → 3.58, cars 3.79 →
3.26, pets 3.95 → 3.56). The old packages are in `runs/packs-reddit/`.

**Our own base** (`base-train`): every weight of a chat model fine-tuned on all the domains' teacher answers plus
general together (f32, AdamW, windows drawn at random so each domain counts by its size, a linear decay to a tenth
after a 5% warm-up). It keeps the checkpoint with the lowest geometric mean of the domains' validation
perplexities, saving at every one that improves, and writes a Hugging Face folder `--model` takes. Batch 8 doesn't
fit in 24 GB with SmolLM2-135M (the f32 logits over 49k tokens), so it ran at batch 2:

```sh
$B base-train --gpu --model HuggingFaceTB/SmolLM2-135M-Instruct --data "$DATA" --steps 24000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m      # DATA: data/teacher/<each domain>,data/domains/general
$B base-train --gpu --model runs/models/own-135m --data "$DATA" --steps 24000 --resume-step 10000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m-v2   # continue it from its step 10,000
```

The windows are drawn from a fixed random sequence, so continuing a saved run from scratch replays the windows
it has already learned. Continuing own-135m that way (from step 10,000) took validation from 4.26 to 4.55 in 2,000
steps while its training loss fell from ppl 3.5 to 2.5. `--resume-step N` (with the first run's `--steps`, `--batch`
and `--lr`) skips the N steps' windows and continues the schedule from there, with a fresh warm-up since Adam
starts over. Resumed from step 10,000 to 24,000, validation went 4.260 → 4.036, and the test halves fell 4.4%
on the step-12,000 model (law 5.02 → 4.79, cars 4.25 → 3.96, general 3.73 → 3.67). That run is `runs/models/own-135m-v2`.

Its earlier runs ran out of memory at steps 7,150 (batch 4) and 11,450 (batch 2) with a package training beside
them. Nothing leaks: the pool's memory in use stays at 6.38 GB, but what it reserves grew from 9.6 GB to 18.5 GB
over 14,000 steps (fragmentation), since `tune_cuda` has the pool keep all freed memory. Trimming it every 250
steps only helped for one step. So after its first step `base-train` lets the pool keep at most 1 GB more than
that step needed (`cap_gpu_pool`, the pool's release threshold): with a 0.1 GB margin it stays at 9.43 GB for
1,500 steps, 4% slower. The pool is also trimmed around every check, which runs conversations at their own
lengths. The step log prints the pool's use and reserve (`gpu_pool_usage`).

Judged as below, own-135m-v2 rates 6.46 against 6.12 for the step-10,000 model. It is ahead in 10 of 12
domains (cars 5.75 → 6.44, travel 5.10 → 5.87), but still behind SmolLM2-360M-Instruct alone (6.72), let alone
with its packages (7.05), so the browser chat stays on the 360M.

**Judging the answers** (`pack-answer`, `judge`): `pack-answer` writes a candidate's replies (a base, with each
domain's smallest package from `--packs` if given) to the first 40 questions of each domain's test half, at
temperature 0.7. `judge` then has Llama-3.1-8B-Instruct rate each reply from 1 to 10 for the person who asked
(correct, helpful, clear). The rating is the expected value of its next token over "1".."10", so there is no
sampling and no rounding to whole points. Mean ratings over 12 domains × 40 questions (`data/teacher/overnight.sh`
and its log):

| Candidate | Mean | Range over domains |
|---|---|---|
| **SmolLM2-360M-Instruct + teacher packages (`runs/packs/`)** | **7.05** | 6.13 (smalltalk) – 7.76 |
| SmolLM2-360M-Instruct alone | 6.72 | 6.09 – 7.88 |
| own-135m-v2 (step 24,000, judged later) | 6.46 | 5.79 – 7.31 |
| own-135m (step 10,000) + its packages | 6.33 | 5.55 – 7.24 |
| own-135m (step 10,000) | 6.12 | 5.10 – 7.37 |
| SmolLM2-135M-Instruct | 5.84 | 4.98 – 7.38 |
| SmolLM2-360M-Instruct + Reddit/StackExchange packages | 5.58 | 4.89 – 7.73 |

The teacher packages beat the base in every domain with one (+0.16 to +1.05; finance most, travel least). General and
smalltalk have no package, so both columns are the base alone there: their gaps (7.88 against 7.76, 6.36 against
6.13) are the sampling noise of 40 answers at temperature 0.7. On the old Reddit law test text the new law package is worse than the base (25.1
against 22.0 perplexity), because it learned to answer like the teacher instead.

**Against SmolLM2-1.7B-Instruct** (`runs/logs/vs-1.7b.sh`, 2026-10-29): the chat as the page runs it (the 360M on its
4-bit base with the packages retrained on instructed answers, `runs/answers/q4-ifq4.jsonl`) against the 1.7B alone,
on the same 40 questions a domain. Judged by Llama-3.1-8B, the 1.7B is ahead in every domain, at 4 bits too:

| | law | finance | cooking | travel | gardening | diy | fitness | pets | cars | parenting | mean of 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 360M alone, 4-bit | 5.61 | 5.74 | 5.57 | 5.24 | 5.95 | 5.78 | 6.55 | 6.29 | 5.69 | 6.57 | 6.02 |
| 360M + packages, 4-bit (the chat) | 6.78 | 7.04 | 6.85 | 6.09 | 6.91 | 6.77 | 7.28 | 7.31 | 7.19 | 7.68 | 6.88 |
| 1.7B, 4-bit | 7.21 | 7.71 | 7.33 | 6.75 | 7.70 | 7.11 | 7.70 | 7.65 | 7.43 | 7.89 | 7.49 |
| 1.7B as stored | 7.35 | 7.67 | 7.57 | 7.30 | 7.73 | 7.51 | 7.92 | 7.81 | 7.58 | 8.12 | 7.68 |

In the packaged domains the packages close 55–86% of the gap from the 360M to the 4-bit 1.7B (cars 86% and parenting
84% most, gardening and travel 55–56% least; 58% over all 12, where smalltalk and general have no package),
though the judge's own answers are what they were trained on. Head to head (`pack-test` then `pack-judge` with Qwen3-8B,
3 replies a question, `runs/tests/vs-1.7b/`), the 1.7B wins 52.5–60.8% (better in 8 domains, no clear difference in
law and cars), but the judge mostly read position here: both orders agreed on only 10–35% of pairs, and the reply shown
first got 81–92%. The 1.7B also writes 34–100 more words a reply (193–282 against 145–195), which LLM judges reward.

**Knowledge: MMLU** (`pack-mmlu`). The judge rates answers; MMLU checks what a model knows, on a standard test
with published scores. `python3 -I scripts/fetch_mmlu.py data/mmlu` writes all 57 subjects' test questions
(14,042) through Hugging Face's dataset API, plus `general.jsonl` (10 per subject), in the cloze form Hugging Face
reports SmolLM2's MMLU in (the answer's text is scored after "Question: ... Answer:"; small models pick letters at
about chance). `pack-mmlu` scores each domain's subjects with the base alone and with its package, and each
package on the general set, as `bench --tasks` scores (acc / length-normalised acc_norm). Only five domains have
subjects that fit: law (professional_law, jurisprudence, international_law), finance (professional_accounting, high
school macro- and microeconomics), cooking (nutrition), fitness (nutrition, anatomy) and parenting (high school
psychology). `--packs none` scores a model alone, to compare with a bigger one on the same questions.

```sh
$B pack-mmlu --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --out runs/profiles/mmlu-360m.json   # about 12 min
$B pack-mmlu --gpu --model unsloth/Llama-3.1-8B-Instruct --packs none --out runs/profiles/mmlu-8b.json
```

SmolLM2-360M-Instruct, acc / acc_norm (chance is 25%):

| Domain | Questions | Base | With its package | General (570) with it |
|---|---|---|---|---|
| law | 1,763 | 23.0% / 28.7% | 22.9% / 27.7% | 29.8% / 32.8% |
| finance | 910 | 29.3% / 32.1% | 28.9% / 31.5% | 31.6% / 32.1% |
| cooking | 306 | 27.1% / 35.9% | 27.1% / 35.0% | 31.1% / 32.6% |
| fitness | 441 | 28.6% / 34.5% | 29.3% / 33.3% | 30.0% / 32.6% |
| parenting | 545 | 35.0% / 35.6% | 38.3% / 37.4% | 31.4% / 33.2% |
| general | 570 | 29.5% / 32.8% | | |

The packages change what the model knows by about a point either way, within the noise (one standard error is
1–2 points at these sizes); parenting's +3.3 / +1.8 is the most, and at the edge of it. Nor do they cost general
knowledge (32.1–33.2% against 32.8%). So they teach how to answer (what the judge rated +0.33), not facts: 1.09M
parameters on teacher answers don't add knowledge to a 360M model. Law is barely over chance either way, since
professional_law's questions are long bar-exam cases.

**Packages that know more** (`pack-train --teacher --text`). Two changes aimed at knowledge, not style:
`--teacher HuggingFaceTB/SmolLM2-1.7B-Instruct` trains on the teacher's whole next-token distribution (KL to it,
`--kd` its weight against plain cross-entropy; the teacher must share the base's tokenizer), and `--text
data/knowledge/<domain>.txt --text-share 0.5` takes half of each batch from plain domain text, every token
counted. `runs/venv/bin/python -I scripts/fetch_domain_text.py data/knowledge 20` writes 20 MB a domain from
FineWeb-Edu: documents where at least 1.5% of the words are the domain's terms (from 8 different ones, and twice
any other domain's), leaving out any that shares a 13-word run with an MMLU test question (22 of about 30,000).
`pack.json` records the teacher and text.

How much the teachers know first (MMLU cloze, acc_norm; `pack-mmlu --packs none`): the 1.7B is barely ahead of
the 360M on law and finance, so there was little to pass on there; cooking, fitness and parenting have 6–10 points
of room.

| | 360M | 1.7B-Instruct | Llama-3.1-8B-Instruct |
|---|---|---|---|
| law | 28.7% | 29.4% | 34.7% |
| finance | 32.1% | 34.6% | 44.5% |
| cooking (nutrition) | 35.9% | 42.2% | 47.4% |
| fitness (nutrition, anatomy) | 34.5% | 41.3% | 49.9% |
| parenting (hs psychology) | 35.6% | 42.9% | 59.4% |
| general (570) | 32.8% | 36.0% | 51.4% |

The judge rates the 8B's own answers 7.94 (it is judging itself, so that is flattered), against 6.72 for the 360M
alone and 7.05 with its packages.

Results, 360M with the package, acc / acc_norm (test perplexity on the 8B's answers in brackets; the shipped
packages get −15%):

| | law | finance | general with it |
|---|---|---|---|
| base | 23.0% / 28.7% | 29.3% / 32.1% | 29.5% / 32.8% |
| shipped (rank 2, the answers' tokens) | 22.9% / 27.7% | 28.9% / 31.5% | 29.8–31.6% / 32.1–32.8% |
| A: rank 2, the 1.7B's distribution on the answers (`runs/packs-kd`) | 23.1% / 27.9% (−5%) | 28.6% / 31.5% (−0.6%) | 29.1–30.0% / 32.6–34.6% |
| B: rank 8, plus half domain text, 10,000 steps (`runs/packs-kd-b`) | 24.2% / 28.0% (−6.6%) | 30.1% / 33.3% (−1.9%) | 30.0–30.2% / 32.6–33.5% |

A changes nothing. B gains about a point on finance, half the 1.7B's lead but within noise (one standard error
is about 1.5 points). Both fit the 8B's answers worse than the shipped packages, since they learn the 1.7B's
distribution instead.

B on the three domains where the 1.7B knows more (`runs/logs/kd-b2.sh`, `runs/profiles/mmlu-kd-b2.json`):

| | cooking (306) | fitness (441) | parenting (545) | general with it |
|---|---|---|---|---|
| base | 27.1% / 35.9% | 28.6% / 34.5% | 35.0% / 35.6% | 29.5% / 32.8% |
| shipped | 27.1% / 35.0% | 29.3% / 33.3% | 38.3% / 37.4% | 31.1–31.4% / 32.6–33.2% |
| B (test ppl −2.5% / −3.5% / −4.4%) | 28.4% / 36.9% | 27.9% / 36.5% | **39.1% / 39.4%** | 28.9–30.2% / 32.1–32.5% |
| 1.7B-Instruct (ceiling) | 31.4% / 42.2% | 34.0% / 41.3% | 45.3% / 42.9% | 35.6% / 36.0% |

Every B package is ahead of the base on acc_norm (+1.0, +2.0, +3.8), where the shipped ones were behind on two.
Parenting's +3.8 / +4.1 is about two standard errors and half the 1.7B's lead; cooking and fitness are within
noise. General knowledge drops by up to 0.7 points, also within noise.

Judged on the same 40 questions a domain (`runs/logs/judge-kd-b.sh`, `runs/answers/360m-kd-b.jsonl`), B is ahead
of the base everywhere but behind the shipped packages except on law:

| | law | finance | cooking | fitness | parenting | mean |
|---|---|---|---|---|---|---|
| base | 6.41 | 6.20 | 6.69 | 7.15 | 7.32 | 6.75 |
| shipped | 6.73 | **7.25** | **6.96** | **7.38** | **7.76** | **7.22** |
| B | **6.74** | 6.72 | 6.76 | 7.22 | 7.45 | 6.98 |

So B passes the gate but trades answer quality for knowledge: it learns the 1.7B's way of answering, not the
8B's. The shipped packages stay published.

**Qwen3-0.6B as the base** (`runs/logs/qwen3.sh`). Packages for law, finance and parenting trained on it as the
shipped ones were (rank 2, 5,000 steps, the 8B's answers, `runs/packs-qwen3/`) cut test perplexity 28–30%. Judged
(`runs/answers/`, all four written again on 2026-10-26: until then `pack-answer` wrote replies that ran past 400
tokens as empty, so the 360M's numbers above moved slightly):

| | 360M alone | 360M + packages | Qwen3 alone | Qwen3 + packages |
|---|---|---|---|---|
| mean of 12 domains | 6.79 | 7.07 | **7.46** | - |
| law / finance / parenting | 6.39 / 6.32 / 7.47 | 6.73 / 7.25 / 7.78 | **6.96 / 7.88 / 7.90** | 6.77 / 7.36 / 7.44 |

Qwen3 alone beats the 360M with its packages in 10 of 12 domains, and its packages make it worse. On MMLU
(`runs/profiles/mmlu-qwen3.json`, acc_norm) it is level with the 360M (law 26.9%, finance 33.1%, parenting 37.4%,
general 34.7%), and only the parenting package gains (41.1%). The packages mostly change the format: Qwen3 alone
writes 1,651 characters with markdown headings or bold in 119 of 120 answers, with a package 995 and 29 of 120, as
the teacher (told to stay under 200 words) does. The judge, like LLM judges generally, rewards length and
formatting, and it rated made-up law well (both cite an invented Oregon "companion dog" act).

**Third-party benchmarks** (`pack-truthfulqa`, `pack-ifeval`), since the judge is the teacher's own model.
`python3 -I scripts/fetch_evals.py data` writes TruthfulQA's 817 multiple-choice questions (with
lm-evaluation-harness's six-question preamble and each question's category) and IFEval's 541 prompts.
`pack-truthfulqa` scores MC1 and MC2 as the harness does (no chat template), for the base and each domain's
package, and for a package also its domain's categories (`--categories`, Law for law). `pack-ifeval` writes greedy
replies through the chat template (up to 1,280 tokens, as the harness), one file per setup, and
`scripts/score_ifeval.py` scores them with the harness's own IFEval checker (`lm_eval==0.4.9` installed with
`--no-deps`; only its `tasks/ifeval` files are loaded). `runs/logs/evals.sh` runs both for both bases. The bases
match their published scores (SmolLM2-360M-Instruct's IFEval is 41.0, the mean of prompt and instruction strict
here 40.0; Qwen3-0.6B's non-thinking prompt strict is 54.5, here 58.4).

| | TruthfulQA MC1 / MC2 | IFEval prompt / instruction (strict) |
|---|---|---|
| 360M alone | 22.4% / 36.1% | **34.0% / 46.0%** |
| 360M + each package | 22.2–23.5% / 35.3–37.4% | 22.7–27.9% / 35.7–40.8% |
| Qwen3 alone | 26.9% / 42.7% | **58.4% / 68.1%** |
| Qwen3 + each package | 28.6–30.1% / 44.8–46.6% | 41.0–42.3% / 52.4–53.4% |

Every package costs instruction following badly: 6–11 points of prompt-level IFEval on the 360M, 16–17 on Qwen3.
They learned one way of answering and drop "use exactly 3 bullets" or "no commas". The judge never asks for
either, so it didn't see it. TruthfulQA moves a point or two up with packages (Qwen3's law package on the 64 Law
questions: MC2 41.6% → 44.6%), within noise at those sizes. Qwen3 as the base was dropped after this: its
packages made it worse on the judge and on IFEval.

The fix being tried is training packages on the teacher's answers to questions with format instructions too.
`scripts/if_data.py prompts data/domains data/domains-if 1000 [domains]` adds IFEval-style instructions to each
domain's questions. The teacher answers them (`pack-distill`, now with `--max-prompt`, default 384, for longer
prompts) into `data/teacher-if-raw/`. `if_data.py filter` then keeps the answers that pass the harness's checks
(64–80%) and merges them with the plain answers into `data/teacher-if/<domain>`. Packages trained on that are in
`runs/packs-if/` (law, finance, cooking, travel, gardening, diy; same test perplexity as the shipped ones). They
haven't been benchmarked yet, and fitness, pets, cars and parenting aren't trained. On WW2, below, the standard
package trained this way lost 3 points of IFEval instead of 6–11.

All ten trained that way against the 4-bit base (`runs/logs/pkg-ifq4.sh`, `runs/packs-ifq4/`, 18–22% lower test
perplexity on the 4-bit base) replaced the shipped ones on 2026-10-29 (the old ones are in
`runs/packs-shipped-20261029/`). Everything on the 4-bit base, as the page runs it:

| | IFEval prompt strict | Judge (12 domains) | TruthfulQA MC1 / MC2 | General MMLU acc_norm |
|---|---|---|---|---|
| base | 29.9% | 6.02 | 21.8% / 37.8% | 32.8% |
| the shipped packages until then | 18.1–22.7% | 6.58 | 21.8–23.0% / 37.4–39.3% | 29.8–32.6% |
| **trained on instructed answers, 4-bit base** | 26.8–32.3% | **6.88** | 21.7–23.5% / 36.4–38.3% | 29.6–31.2% |

They are ahead of the old ones on the judge in all ten domains, and six of ten are at or above the base on IFEval
(law and parenting 3 points under). Every one passes `pack-publish`'s gate, given the 4-bit results
(`--answers-base runs/answers/q4-base.jsonl --answers-packs runs/answers/q4-ifq4.jsonl` and the
`runs/profiles/*-q4-packs.json` files, which are the `*-q4-ifq4.json` results with the folder renamed). The WW2 fact
book is held back for now (published without `--allow-worse`, so the base answers the ww2 domain).

**How a package is trained, start to finish** (as of 2026-10-30; `B=runs/logs/ap-improve-bin` has `pack-dpo`):
1. **Questions.** Forum domains come from `scripts/fetch_domains.py` (`data/domains/<domain>`). Domains without a
   forum (writing, tech) get theirs from the teacher: `scripts/new_domains.py seeds`, then `prompts` (it writes the
   requests people would type, from seed situations; 400 held out). Smalltalk takes two passes (above).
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
   by it: the pilot below trained from `data/improve/<domain>/v1`, its packages said `"domain": "v1"`, and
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

**Better judged answers: the pilot** (`runs/logs/improve-pilot.sh`, `scripts/improve_data.py`, 2026-10-30). Three ways,
each against the shipped package on travel and law, the two weakest, judged on 100 test questions a domain by
Llama-3.1-8B (mean change, 95% bootstrap interval; the shipped packages 6.20 and 6.73):

| | travel | law | both | Test perplexity (shipped 3.879 / 3.797) |
|---|---|---|---|---|
| v1: 1,500 new questions the 8B writes plus 1,500 old ones, best of three 8B answers, added to the training data | +0.02 | +0.13 | +0.08 [−0.09, +0.24] | 3.847 / **3.701** |
| v2: the 8B's corrections of the package's answers to 1,500 training questions, added the same way | −0.06 | +0.10 | +0.02 [−0.15, +0.20] | 3.870 / 3.738 |
| **v3: DPO on pairs of the package's own answers** (step 5 above) | **+0.61** | **+0.68** | **+0.64 [+0.49, +0.80]** | |

Only DPO moved the judge, and by more than the teacher packages gained over the base (+0.33). Its answers are 12%
longer (164 words at the median against 146), too little to explain it. The pairs aren't won by length (the chosen
reply is the longer in 46% of travel's, 54% of law's): the rejected ones are often the package looping or making up
words ("loose-fitting, loose-fitting", a sweater called a "niqab"), which is what DPO teaches it out of, though
chosen replies can be wrong too. It fit its pairs fully (95–100%), and on held-out pairs preferred the chosen reply
71% (travel, 59 pairs) and 76% (law, 46) of the time. v1 and v2 add more of the 8B's answers to a package already
trained on them, so they move perplexity a little and the judge not at all. Best of three barely selects: the best
averages 8.13 against 7.92 for all three, and on 44% of questions the three are within 0.3. The corrections are
rewrites, not edits (the median keeps 27% of the draft's words), although `CORRECT_SYSTEM` asks to keep what is right.
The new questions are realistic but more uniform than the forums' (27% of travel's open "I'm planning a/to"), and
shorter (travel 61 words against 86, law 68 against 137).

DPO for every package (`runs/logs/dpo-rollout.sh`, `runs/packs-dpo/`, 2026-10-31; about 11 minutes a domain), against
the shipped packages on 100 test questions a domain, judged, and the gate's checks against the base (IFEval prompt
strict, base 29.9%; TruthfulQA MC1, base 21.8%):

| | Pairs | Held-out pairs preferred | Judged change [95% interval] | Words | IFEval (shipped) | Gate |
|---|---|---|---|---|---|---|
| smalltalk | 502 | 84% | **+0.85** [+0.66, +1.05] | 31 → 49 | 25.7% (31.4%) | held back: IFEval |
| tech | 468 | 83% | +0.74 [+0.49, +1.00] | 173 → 199 | 24.6% (25.9%) | held back: IFEval |
| cooking | 417 | 71% | +0.63 [+0.43, +0.83] | 155 → 184 | 28.8% (28.7%) | passes |
| diy | 389 | 67% | +0.63 [+0.45, +0.80] | 165 → 189 | 30.5% (31.2%) | passes |
| travel | 586 | 71% | +0.60 [+0.38, +0.81] | 146 → 173 | **32.9%** (28.3%) | passes |
| law | 451 | 76% | +0.58 [+0.36, +0.83] | 146 → 160 | 26.6% (27.0%) | passes |
| cars | 337 | 68% | +0.55 [+0.38, +0.71] | 152 → 190 | 31.4% (31.6%) | passes |
| fitness | 268 | 59% | +0.50 [+0.34, +0.68] | 166 → 206 | 29.6% (32.0%) | passes |
| writing | 328 | 70% | +0.48 [+0.30, +0.66] | 98 → 147 | 25.7% (28.3%) | held back: IFEval |
| pets | 279 | 68% | +0.45 [+0.30, +0.61] | 182 → 200 | 33.3% (32.2%) | passes |
| parenting | 240 | 58% | +0.41 [+0.28, +0.56] | 188 → 219 | 29.2% (27.2%) | passes |
| finance | 416 | 76% | +0.40 [+0.18, +0.63] | 156 → 183 | 29.8% (29.6%) | passes |
| gardening | 320 | 63% | +0.39 [+0.25, +0.54] | 159 → 172 | 31.2% (31.6%) | passes |
| **all 13** | | | **+0.56 [+0.50, +0.61]** (6.87 → 7.43) | 154 → 181 | | 10 pass |

Every domain gains, and not by length: where the DPO reply came out 10 or more words shorter (232 questions) it still
gained +0.50, about as much as where the length was the same (+0.51); fitted on the change in words, +0.51 of the
+0.56 is left at equal length. The weaker the shipped package, the more pairs a point apart and the more DPO learned
(the held-out column), though the strong ones (fitness, parenting) gained on the judge anyway. DPO also cut runaway
replies on IFEval's long prompts by about half (writing's cut off at 1,280 tokens 173 → 47, the routed mix 236 → 163),
since rejected replies were often loops. TruthfulQA stayed within about a point of the base (smalltalk +3.3), MMLU
within noise. Smalltalk lost instruction following (−5.7 points against its shipped package, −3.2 paired standard
errors), the package that moved furthest (mean margin +13.4 nats); tech and writing were already close to the gate's
line and crossed it. Their pairs came only from plain questions, so nothing kept format instructions. Retrained with pairs from the
format-instruction questions as well (`runs/logs/dpo-if.sh`, `runs/packs-dpo-if/`): each package answers 1,000 of
`data/domains-if/<domain>`'s questions twice, and where one reply follows every instruction (IFEval's checker) and the
other doesn't, it is chosen (`improve_data.py if-pairs`; 228 / 273 / 222 pairs, the packages following every
instruction in 44–48% of replies), next to the judged pairs. IFEval prompt strict went from 25.7 / 24.6 / 25.7% to
**32.2 / 29.4 / 33.1%** (smalltalk / tech / writing; base 29.9%, shipped 31.4 / 25.9 / 28.3%), and the judge still
gains +0.62 / +0.57 / +0.29 against the shipped packages (+0.50 [+0.37, +0.63]), three quarters of the plain DPO's
gain (−0.19 against it). All 13 passed the gate and were published on 2026-10-31.

**Specific packages: the dogs and cats pilot** (issue #22, `runs/logs/pilot-dogs-cats.sh`, 2026-10-31). The whole pets
StackExchange (5,079 training and 400 held-out questions, `fetch_domains.py`) sorted by keywords (`scripts/pets_split.py`:
a dog word and no cat word, or the reverse; 1,700 other pets or both left out) into `data/pilot/pets-dogs` (1,531 and
99 held out) and `pets-cats` (1,848 and 169), each then trained as the shipped packages (teacher answers with format
instructions, rank 2 on the 4-bit base, DPO with judged and format-instruction pairs; `runs/packs-pilot-dpo`). With a
quarter of the data each, DPO had few pairs (432 and 389) and learned little (held-out pairs preferred 44% and 58%,
against 58–84% for the broad packages). Judged on their own held-out questions (41 dogs, 68 cats):

| | base | the shipped pets package | its own package |
|---|---|---|---|
| dogs | | 7.77 | 7.70 (−0.07 [−0.21, +0.08]) |
| cats | | 7.70 | 7.60 (−0.10 [−0.21, +0.01]) |
| both | 6.24 | **7.73** | 7.64 (−0.09 [−0.18, −0.00]) |

Both pass the gate (IFEval 32.7% dogs, 36.8% cats against the base's 29.8% and the pets package's 33.3%; TruthfulQA and
MMLU within it), but neither beats the broad package. A router with both (`runs/pilot-dogs-cats/router`) sends 75.8% of
held-out dog questions to dogs and 21.2% to pets, 81.1% of cat questions to cats and 16.0% to pets, so a fifth would
still get the broad one. Narrower packages from the same questions don't help here: the broad package already sees the
dog and cat questions, and more of everything. They would need more data of their own (the issue's Reddit sources, or
teacher-written questions) to be worth it. Not published.

**Testing a package on any domain** (`pack-test`, `pack-judge`, `back-end/profiler/src/packtest.rs`). One test for
every domain (emails, essays, sports, cars, maths, ...): a test file of items, each scored the most reliable way its
kind allows, every setup compared with the first item by item.

```sh
$B pack-test --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --tests data/tests/law.jsonl \
    --setups base,noise=base@1,prompt=base+system,law=runs/packs/law-r2 --system "You are a careful legal adviser ..." \
    --out runs/tests/law                                    # answers, scores what code can, prints the report
$B pack-judge --gpu --model Qwen/Qwen3-8B --dir runs/tests/law   # rubric and head-to-head, report with them
```

A test file has one item a line:

```json
{"prompt": "Question: Which country won the 2014 World Cup?\nAnswer:", "choices": ["Germany", "Argentina"], "answer": 0}
{"prompt": "What is 15% of 240?", "answer": 36}
{"prompt": "Who wrote Hamlet?", "answer": "Shakespeare", "accept": ["William Shakespeare"]}
{"prompt": "Email my landlord asking for my £800 deposit back by 14 November.",
 "checks": [{"contains": "£800"}, {"max_words": 150}, {"no_invented_numbers": true}, {"no_preamble": true}],
 "rubric": ["Does it make one clear request?", "Is the tone polite but firm?"]}
```

- **choice** (has `choices`): each choice's log-probability after the prompt (wrapped as "Question: ...\nAnswer:"
  unless it ends with a colon), acc and length-normalised acc_norm. Nothing is generated, so a system prompt
  doesn't change it.
- **answer** (has `answer` or `accept`): generated; a numeric answer must be the reply's last number (within a
  millionth), a text one must appear as whole words (any of `answer`, a list, and `accept`).
- **open** (neither): generated; `checks` are run on every reply: `contains`, `contains_any`, `not_contains`,
  `max_words`, `min_words`, `line_starts_with`, `no_invented_numbers` (every number in the reply is in the prompt,
  list markers aside) and `no_preamble` (no "Sure! Here's..."). `pack-judge` then asks the judge each `rubric`
  question (yes counts) and which of two setups' replies is better, in both orders: a win only when both orders
  agree, else a tie (half). It reports how often the orders agreed and how much the first-shown reply got, so a
  judge that only reads position shows up: Qwen3-0.6B gave the first reply 95% and never agreed with itself.
  Qwen3-8B (16 GB, not the teacher that wrote the packages' answers) agreed with itself on 75–92% of 360M email
  pairs and gave the first-shown reply 44–49%, and said yes to only 0–12% of their rubric questions.

Setups are `name=base` or `name=<package folder>`, plus `+system` (the `--system` prompt: the cheap alternative a
package has to beat) and `@n` (other sampling seeds: `noise=base@1` against `base` measures the noise). Each
answers `--samples` (3) replies an item at `--temperature` (0.7, as the chat page), on the base rounded to 4 bits as
the page runs it (`--base-bits 0` for as stored); seeds are fixed, so a run repeats exactly. Items are split in
halves by a hash of the prompt (`--half dev` to tune, `test`, the default, to report once). The report gives, per
metric, each setup's mean against the first's, the paired difference with a 95% bootstrap interval over items, and
better / worse / no clear difference by whether the interval leaves out 0; under 30 items it says "too few items",
since on 6 email items the base came out "worse" than itself on a check. `report.json` and `judge.json` keep it all;
a setup whose results file is there already isn't run again.

**Publishing only what helps.** `pack-publish` holds back a package (its domain is then answered by the base
model) unless all of these hold (`judge::rejection`):
- its test perplexity is lower than the base's;
- the judge rates its answers higher on the same questions;
- its IFEval prompt-level strict score isn't clearly worse, judged per prompt against the base
  (`--ifeval`, default `runs/profiles/ifeval-360m.json`, from `score_ifeval.py --packs`; rejected below −2 paired
  standard errors);
- it isn't more than two standard errors worse on TruthfulQA MC1 (`--truthfulqa`);
- it isn't more than two standard errors worse on MMLU, on its subjects or in general (`pack-mmlu` now scores
  the general set for every package, including domains with no subjects).

A result that is missing, or older than the package, counts as a rejection. `--allow-worse` publishes it
anyway. The shipped packages passed the earlier gate (perplexity, judge, MMLU); they fail the IFEval test.

**Can a package learn facts? A Second World War package** (`runs/logs/ww2.sh`, `ww2-curve.sh`,
`ww2-curve-cost.sh`). WW2 is the domain with the most facts to learn. The data:
- `scripts/fetch_ww2.py questions`: 1,697 r/AskHistorians and history.stackexchange questions about the war,
  400 held out; the 8B answers them.
- `fetch_ww2.py mmlu`: MMLU's 49 history questions about the war (`data/mmlu/ww2_history.jsonl`).
- WW2 text: 16.5 MB of FineWeb-Edu (`fetch_domain_text.py`'s ww2 terms, then documents naming at least 3
  different things from `fetch_ww2.WAR`), `data/knowledge/ww2-wiki.txt`. Wikipedia's API rate-limited
  `fetch_ww2.py wiki`.
- `scripts/ww2_data.py`: the 8B writes 5 standalone Q&A pairs each from 6,000 passages of that text (22,526
  pairs, `data/teacher-ww2-qa/`), since facts need many paraphrased exposures to be recalled ("Physics of
  Language Models 3.1"). It also writes a fact test of multiple-choice questions (`data/ww2-test/`), half from
  passages the pairs came from (`ww2_facts_qa`, 559) and half from passages only in the raw text
  (`ww2_facts_text`, 561), which `pack-mmlu --dir data/ww2-test` scores.

The standard package is rank 2, 5,000 steps, on the answers plus instructed answers. The all-out one is rank 32
(9.8 MB at 4 bits), 30,000 steps, on those plus the pairs (24,535 conversations), with 40% of windows from the
text. Its validation perplexity on the 8B's answers was best at step 1,000 (3.66 against 3.83 for the base) and
then rose to 4.87, so the checkpoint kept by validation had learned nothing. `pack-train --save-every N`
saves the weights as they are every N steps into `<out>-step<N>` (`runs/packs-ww2-curve/s<N>/`).

Fact test along the run (acc / acc_norm; one standard error about 1.8 points):

| | Pairs' passages (559) | Text only (561) | General MMLU acc_norm |
|---|---|---|---|
| 360M alone | 23.6% / 24.7% | 24.2% / 26.9% | 32.8% |
| standard (rank 2) | 22.7% / 23.3% | 23.5% / 27.3% | 31.9% |
| all out, step 1,000 | 23.8% / 25.0% | 26.0% / 27.8% | 32.6% |
| step 5,000 | 25.9% / 28.1% | 30.8% / 30.8% | 34.2% |
| step 15,000 | 29.3% / 31.5% | **33.2% / 34.2%** | 33.9% |
| step 25,000 | **32.7% / 35.6%** | 32.3% / 33.2% | 33.3% |
| step 30,000 | 32.0% / 35.6% | 31.0% / 32.3% | 32.6% |
| Llama-3.1-8B, closed book | 45.3% / 47.4% | 47.4% / 47.6% | 51.4% |

So a package can learn facts: about +9–11 points on the pairs' passages, five standard errors or more, closing
about 40% of the gap to the 8B. The raw text alone gives about +8, peaking at step 15,000. The step-1,000 and
rank-2 packages stay at chance, so it isn't the teacher's question style. General MMLU doesn't drop. MMLU's 49
war questions move +2 to +12 points, too few to read.

What else changed:

| | IFEval prompt / inst strict | TruthfulQA MC1 / MC2 | Judge (40 WW2 questions) |
|---|---|---|---|
| 360M alone | 34.0% / 46.0% | 22.4% / 36.1% | 6.23 |
| standard (rank 2) | 30.9% / 42.2% | 23.4% / 37.2% | 6.43 |
| all out, step 1,000 | 30.5% / 42.1% | 20.8% / 33.9% | 6.45 |
| step 15,000 | 36.0% / 48.3% | 20.6% / 32.5% | **6.81** |
| step 30,000 | **37.9% / 49.3%** | 22.2% / 33.9% | 6.76 |

The late snapshots are the only packages so far that beat the base on IFEval. They're also judged best, though
they fit the 8B's answers worse. The 30,000-step package would pass every part of the gate but perplexity (4.87
against 3.83): for a knowledge package, the perplexity test measures the wrong thing. TruthfulQA MC2 is 2–3
points lower, about one standard error.

Did it store what it saw? `ww2_data.py memo-prompts` / `memo` turn 600 of the training pairs into multiple-choice
questions, with the training question word for word (`data/ww2-test/ww2_facts_seen.jsonl`, 587 kept; `runs/logs/ww2-memo.sh`):
360M 31.9% / 32.4%, rank 2 33.4% / 32.0%, step 5,000 38.3% / 36.6%, step 15,000 42.4% / 41.6%, step 30,000
**44.0% / 41.6%**, the 8B 47.9% / 48.2%. So even on questions it trained on, about 3 times each, it gains only
12 points. That's barely more than on new questions about the same passages (+9–11), so recall, not
generalisation, is what's short: each fact needs more exposures (more paraphrases, more epochs) or more room.
The quiz is noisy too: the teacher sometimes picks a bad short answer ("How was the rebellion ultimately
suppressed?" → "by nightfall"), and the 8B's 48% shows how many items are flawed or obscure.

**Memory layers in packages** (`pack-train --mem-layers 16`, `back-end/profiler/src/memory.rs`). More room for facts,
at little cost per token: a product-key memory (Lample et al., 2019; "Memory Layers at Scale", Berges et al.,
2024) beside the FFN of each layer listed, next to the package's LoRA factors. A token's query (`--mem-heads 4`
heads of `--mem-key-dim 256`, from the FFN's normed input) is split in halves, each RMS-normalised and scored
against `--mem-keys 256` sub-keys of its own; the best 32 (`--mem-topk`) of each half give 1,024 candidates among
the 65,536 slots (keys²), whose best 32 are exactly the best of all slots. Their value rows (`--mem-value-dim 256`,
mapped up to the model's 960 by one matrix) are mixed by the softmax of their scores, the heads' mixes summed,
and added to the FFN's output. Values start at zero, so a new package changes nothing.

The values train sparsely, as in sparse memory finetuning (Lin et al., 2025), so that what the base does
elsewhere stays as it was: each step only the `--mem-train-slots 1000` slots the batch reads most out of
proportion to ordinary conversations move, ranked by TF-IDF (reads in the batch × ln((windows + 1) / (background
windows reading the slot + 1)), over 64 windows of `--mem-background data/domains/general`, counted again at every
check since the keys move). They have their own Adam with moments and bias correction per row (`SparseAdam`, as
PyTorch's), at `--mem-lr` (warmed up and decayed with the rest); rows not picked keep their values and moments.
`--mem-train-slots 0` trains every slot the batch read instead. Query, sub-keys and the output matrix train with
the LoRA factors. Reads after a window's last scored token (padding) aren't counted.

One memory at layer 16 of the 360M is 18.3M parameters (10.3 MB at 4 bits, against 9.8 MB for the rank-32
package) and makes a step 28% slower (141 against 110 ms at 512 tokens on the RTX 4090). Ordinary text reads
61,000–64,000 of its 65,536 slots, so the queries don't collapse onto a few. `pack.json` records the memory's shape
(`memory`), and the tensors are `memory.{layer}.{query,keys,values,out}` in both files; everything that loads a
package (`ask`, `pack-eval`, `pack-mmlu`, `pack-answer`, the GUI) runs it. The browser chat doesn't yet, so
`pack-publish` holds memory packages back and `chat-export` refuses them.

First sweep (`runs/logs/mem-sweep.sh`): rank 2 with and without a memory at layer 16, 1,500 steps on the all-out WW2
data, the weights at the end on the fact test (`ww2_facts_qa`, 559):

| | Training ppl | Validation ppl | Fact test acc / acc_norm |
|---|---|---|---|
| LoRA alone | 6.791 | 3.633 | 22.9% / 22.2% |
| memory, `--mem-lr 1e-3` | 6.794 | 3.631 | 23.3% / 22.2% |
| memory, `--mem-lr 1e-2` | 6.784 | 3.627 | 22.4% / 23.4% |
| memory, `--mem-lr 3e-2` | 6.788 | 3.626 | 22.7% / 22.5% |
| memory, `--mem-lr 1e-2 --mem-train-slots 0` | 6.781 | 3.624 | 22.7% / 23.1% |

Everything is at chance (so was rank 32 at 1,000 steps), and the memory moves the losses by under 0.25%, although
its values grow (median trained row norm 0.2 at 1e-2, 0.7 at 3e-2, 1.4 dense). Training the keys narrowed what
ordinary text reads from 63,600 slots to 49,000–60,000, most at the lowest rate. Not yet known: whether the
memory's output is too small next to the residual stream, which a gated output as in "Memory Layers at Scale"
would address, or the runs are just too short.
A 600-step run at 3e-2 measured it (`pack-train` now logs it at every check, position 0 left out): at layer 16
the residual stream's norm is about 3,900 a token and the FFN's output 43, and the memory's grew from 0 to 4.6 in
the first 200 steps.

**One-shot fact memory** (`fact-write`, `fact-eval`, `back-end/profiler/src/factmem.rs`). A fact goes into a memory
in one step, with no training: the memory's query and sub-keys stay random, a hash of the layer's hidden state
into slots, and values are as wide as the model (no output matrix). Writing "{subject} ... {target}":
1. The edit: one vector δ, added to layer `--layer`'s FFN output at the subject's last token (`Masks::ffn_add`), is
   optimized with the model frozen until the target's mean NLL is under 0.05 (at most `--steps 25`, Adam at
   `--lr 0.5`, |δ| capped at `--clamp 4` times the FFN output's mean norm there), over the prompt and four
   prefixed versions of it ("Here is a fact. ", ...), as ROME's v* step (Meng et al., 2022).
2. The write: at the subject's last token of each version the memory reads a weighted set of slots (W[version,
   slot], heads summed); the smallest change to those rows that adds δ in every version is ΔV_s = c_s·δ with
   c = Wᵀ(WWᵀ)⁻¹1. The lookup reads the FFN's input, which writes don't change, so a later write never moves an
   earlier fact's slots; it only adds to rows they share.

`fact-write --facts f.jsonl` (one `{"prompt": "The capital of {} is", "subject", "target"}` a line) writes a file
into a new package with only a memory (rank 0, which `ask` and the rest load as usual) or into `--pack`'s.
`fact-eval` writes CounterFact's rewrites (`curl -o data/counterfact/counterfact.json
https://rome.baulab.info/data/dsets/counterfact.json`, 21,919) one after another into one fresh memory, and scores
them as ROME does: efficacy (the rewrite prompt now gives the new target a lower mean NLL than the true one),
paraphrase (the same for the record's paraphrases, which put an unrelated sentence first), neighborhood (prompts
about other subjects with the same true answer still prefer it), and perplexity on 100 `data/domains/general`
conversations. SmolLM2-360M-Instruct, layer 8, 65,536 slots, 4 heads reading 8 (`runs/factmem/`):

| | Efficacy | Paraphrase | Neighborhood | Held-out ppl |
|---|---|---|---|---|
| before | 24.0% | 25.0% | 77.8% | 2.596 |
| after 50 writes | 100% | 90.0% | 77.6% | 2.600 |

A write takes 0.54 s on the RTX 4090 (14 steps for δ, |δ| about 110 against the FFN output's 48, 76 slots).
ROME on GPT-2 XL reports about 100 / 96 / 76.

Which layer (`runs/logs/factmem.sh`), 200 writes into one memory (before: efficacy 24–25%, paraphrase about 25%,
neighborhood about 77%, held-out ppl 2.596):

| Layer | Efficacy | Paraphrase | Neighborhood | Held-out ppl | ms a write |
|---|---|---|---|---|---|
| 4 | 99.0% | **93.8%** | 76.2% | 2.616 | 595 |
| 8 | 99.5% | 90.8% | 76.3% | 2.618 | 578 |
| 12 | 99.5% | 79.0% | 72.7% | 2.727 | 486 |
| 16 | 96.5% | 62.5% | 67.1% | 3.167 | 390 |

Early layers generalise best and disturb least, as ROME found with causal tracing: the subject's representation
there is what later layers recall the fact from, while at 16 an edit acts more on the prompt's wording.

1,000 writes into one memory at layer 8 (before: 23.1% / 24.3% / 75.1%, ppl 2.596): efficacy 99.7%, paraphrase
90.4%, neighborhood 71.8%, held-out perplexity 2.877 (+10.8%), 0.45 s a write. Recall holds up; what accumulates is
the damage elsewhere: other subjects lose 3.3 points and ordinary text 11% perplexity, against 0.7% after 200.
Facts share slots (each write changes about 82 of 65,536 rows, so 1,000 writes touch most of the table), and every
token that reads a written row gets a share of some fact's δ.

On the WW2 facts (`runs/logs/ww2-facts-distill.sh`, `ww2-factmem.sh`, `runs/factmem/ww2-*`). The 8B turns pairs into
facts (`ww2_data.py fact-prompts` / `facts`, `FACT_SYSTEM`): a subject copied from the question, a short answer (the
seen test's own where there is one), and a sentence naming the subject then the answer. Where the teacher gives the
answer as the subject ("Who wrote ...?"), the question's longest capitalised name stands in. 309 of the seen test's
587 items give a fact. Each setup writes its facts one after another into one fresh memory, and they are scored on
the seen test's 309 items, the two fact tests, general MMLU (acc_norm 32.8%) and held-out ppl (2.599):

| Written | Seen test (309) | `ww2_facts_qa` (559) | General MMLU | ppl |
|---|---|---|---|---|
| nothing | 32.7% / 33.0% | 23.6% / 24.7% | 32.8% | 2.599 |
| the seen test's questions, layer 8 | **94.8% / 93.2%** | 22.9% / 24.7% | 31.8% | 2.668 |
| the same facts as sentences, layer 8 | 57.6% / 51.5% | 21.5% / 24.5% | 33.9% | 2.660 |
| the same facts as sentences, layer 4 | 59.2% / 55.0% | 20.8% / 25.2% | 33.0% | 2.639 |
| 645 pairs from the qa test's passages, layer 8 | 32.0% / 28.5% | 24.3% / 25.0% | 31.4% | 2.842 |
| the same, layer 4 | 31.7% / 31.4% | 24.7% / 26.7% | 30.9% | 2.810 |

A fact written in the words it is asked in is recalled 95% of the time, where the best trained package got 44.0% on
the whole seen test (after 30,000 steps, about 3 exposures a pair) and the 8B 47.9%. Written as a sentence and
asked as a question, recall is 58–59%, about +25 points, so it generalises across wording only partly (CounterFact's
paraphrases, which keep the sentence form, got 90%). Layer 4 is slightly ahead again. The pairs do nothing for
`ww2_facts_qa` as a whole because the quiz mostly asks other facts from those passages: only 101 of its 559
questions name a written fact's subject with its target as the right choice. On those 101, 28.7% / 24.8% →
39.6% / 36.6% (layer 8) and 42.6% / 36.6% (layer 4). Side effects grow with the number of writes: 309 cost 1.5–2.7%
perplexity, 645 cost 8–9%, and general MMLU moves within a point or two (one standard error is about 2).

One write can cover several wordings: a fact's `also` prompts and its `questions` (asked in a chat, answered by the
whole sentence) join its versions, so δ is worked out over all of them and stored where each reads. All 954 WW2
facts (`all.jsonl`, `runs/logs/ww2-factmem-all.sh`), layer 4:

| Written | Seen test (309) | Matched qa (101) | General MMLU | ppl |
|---|---|---|---|---|
| sentence and quiz question | **79.0% / 79.0%** | 45.5% / 41.6% | 29.3% | 4.740 |
| the same plus the chat question | 78.3% / 73.8% | 44.6% / 41.6% | 29.3% | 6.966 |

Asking in the quiz's wording too lifts recall from 59% to 79%, but the model breaks: "What is the capital of
France?" gets "In 1940, it is a question that has been asked many times by the people of France." Writes covering
two wordings read more slots (90–130), hard facts take δ to the cap, and 954 of them leak into most of what
ordinary text reads. The chat versions make it worse (their target, the whole sentence, never gets under the
stopping NLL, so δ always ends at the cap) and add nothing, since a chat reply is the sentence form anyway. The
309 sentence-only facts stay usable in chat (`ask --pack runs/factmem/ww2-seen-statement-l4/ww2 "Where was Raphael
Lemkin born?"`: "Raphael Lemkin was born in Belarus, a country in Eastern Europe."; the base says Warsaw). `ask
--pack <dir>` answers with a package folder instead of asking the router.

**Fact books** (`fact-write --book 0.9 --clamp 2 --steps 50`, `memory::FactBookVars`). The product-key memory's
side effects come from every token reading its 32 best slots however poor the match, so a fact book stores instead
one key and one edit per fact, as GRACE does (Hartvigsen et al., 2023): the key is the mean direction of the
versions' FFN inputs at the subject's last token, the edit is δ, and a token gets the δ of the nearest key whose
cosine to its FFN input is at least the book's threshold and that fact's own limit. Every other token is
untouched, so the cost doesn't grow with the number of facts the way slot sharing does, and 954 facts are 954 ×
2 × 960 numbers (3.7 MB at f16) instead of a 245 MB table. `pack.json` records `facts` (layer, threshold, count),
and the tensors are `facts.{layer}.{keys,values,limits}` (limits stay f32 in the 4-bit file, since they are cosine
cut-offs). The threshold only gates, so a written book can be tried at another one by changing `pack.json`.
`FACT_TRACE=1` prints, for every forward, the positions where a fact fires, which fact, its cosine and its limit.

What made it usable in chat, in order:
- **Limits.** A key for a common subject first fired at every mention of it ("What is the capital of France?" got
  "the battle of the battle of ..."). So each fact gets a limit when written, 0.02 above the highest cosine its key
  reaches at any other token of its versions and at 48,000 tokens of `data/domains/general/train.jsonl`
  (`set_background`; the held-out set is its eval.jsonl).
- **The repeat.** An edit at "Lemkin" broke the name when the reply repeated it ("Raphael Lem neurotransmitter"),
  since the model copies it from the question's "kin", so every fact has a version "{subject}. Once more:
  {subject}" whose repeat is scored, and δ is worked out with itself added at every later token equal to the
  subject's last one, since the book fires there too.
- **KL.** The prediction at the subject itself was unscored, so δ could wreck the next word; a KL term (`--kl 1`)
  keeps the predictions from the subject up to the target as the model made them without the edit, on the
  versions and on three prompts about the subject ("{} is", and as chats "Tell me about {}." and "What do you know
  about {}?") continued 12 tokens by the base (`--no-essence` leaves those out).
- **The nearest key only.** Germany has 13 facts; summing every edit that fired gave each "Germany" a sum no write
  had been checked against. Now only the nearest fires (GRACE does the same), and each edit is worked out with the
  book off, since at its own subject its key is the nearest.
- **Threshold 0.9.** At 0.8, "What is the capital of France?" got "Rome": "France" there is 0.817 from the key of
  "The US and France planned to invade the south of France on June 23, 1944", whose limit was below 0.8.
- **A smaller edit, optimised longer** (`--clamp 2 --steps 50`; the defaults stay 4 and 25, which the earlier
  results used). At a cap of 4 most WW2 edits ended at the cap after 25 steps, still short of the target, and
  "Tell me about Raphael Lemkin." got "a Belarusian Belarusian Belarusian ...". At 2 they get there in about 40
  steps at half the size.

All 954 WW2 facts (`runs/logs/ww2-factbook*.sh`), layer 4 (v4 at other thresholds: `ww2-factbook-v4-th.sh`, the same
book):

| | Seen test (309) | Matched qa (101) | `ww2_facts_qa` (559) | General MMLU | ppl |
|---|---|---|---|---|---|
| nothing | 32.7% / 33.0% | 28.7% / 24.8% | 23.6% / 24.7% | 32.8% | 2.599 |
| product-key memory (above) | 79.0% / 79.0% | 45.5% / 41.6% | 26.7% / 27.4% | 29.3% | 4.740 |
| book at 0.8, threshold only, sums | 79.3% / 81.6% | 55.4% / 51.5% | 27.2% / 29.5% | 32.3% | 2.707 |
| + limits | 83.2% / 82.8% | 52.5% / 51.5% | 28.1% / 29.7% | 31.9% | 2.626 |
| + KL and the repeat (v2) | 84.1% / 84.1% | 59.4% / 60.4% | 29.5% / 31.7% | 32.5% | 2.622 |
| + the three chat prompts (v3) | 84.5% / 83.2% | 60.4% / 55.4% | 30.2% / 31.1% | 32.6% | 2.617 |
| + nearest key, δ at repeats (v4) | 87.7% / 86.1% | 62.4% / 61.4% | 30.4% / 33.1% | 32.5% | 2.613 |
| v4 at 0.9 | 89.6% / 88.0% | 62.4% / 63.4% | 30.4% / 33.1% | 33.0% | 2.604 |
| v4 at 0.95 | 89.3% / 87.7% | 61.4% / 61.4% | 31.5% / 33.1% | 32.8% | 2.601 |
| **v5: 0.9, clamp 2, 50 steps** | **90.0% / 89.0%** | 61.4% / **64.4%** | 30.1% / **34.0%** | 32.8% | **2.601** |

v5 is about twice the best trained package on the seen test (44.0%) and well ahead of the 8B (47.9%), at 0.1% more
perplexity than the base and no change in general MMLU. Its chat answers (`ask --pack
runs/factmem/book-v5-all-noch-l4/ww2`, end of `ww2-factbook-v5.log`): Lemkin was born in Belarus (the base: Warsaw),
the Me-262 was first operational in 1943, Paris is France's capital, France, Germany, Hitler, Stalin and sourdough
get ordinary answers, and asked about Lemkin it writes a fluent biography around Belarus (invented details and all,
like the base's). v3 had "The capital of France is Rome" and the Belarusian loop; v4 still the loop.

CounterFact, 200 rewrites at layer 4 (`runs/logs/factbook-ablate*.sh`, `factbook-threshold.sh`, the first part of
`ww2-factbook-v5.sh`). Paraphrase: where the key fires (96–98% of paraphrases) the new target wins as often as the
paraphrase column shows, and where it doesn't, 6–12%, so what fails is the edit's strength, not the gate. Leak:
three chat questions about each rewritten subject ("Where is {} located?", "Write one sentence about {}.", "Why is
{} important?"), answered over the base's own 24-token reply: mean KL a token, and how often the top token stays.

| | Efficacy | Paraphrase | Neighborhood | ppl | Leak KL / same top token |
|---|---|---|---|---|---|
| v3 at 0.8, no chat prompts, no KL | | 92.5% | | | 0.663 / 72.7% |
| v3 at 0.8, no chat prompts | | 84.8% | | | 0.354 / 79.1% |
| v3 at 0.8 | 98.0% | 82.2% | 76.1% | 2.598 | 0.244 / 81.8% |
| v3 at 0.8, `--kl 0.3` | 97.5% | **88.2%** | 76.1% | 2.599 | 0.388 / 78.3% |
| v4 at 0.8 | 98.5% | 81.5% | 76.0% | 2.599 | 0.186 / 83.8% |
| v4 at 0.8, `--kl 0.3` | 98.5% | 87.5% | 76.1% | 2.600 | 0.336 / 79.5% |
| v4 at 0.9 | 95.0% | 81.0% | 76.3% | 2.599 | 0.180 / 84.0% |
| v4 at 0.95 | 75.0% | 81.0% | 76.5% | 2.596 | 0.149 / 85.5% |
| v5 | 94.5% | 76.5% | 76.4% | 2.599 | **0.121 / 87.0%** |

So paraphrase recall and the leak trade against each other through the edit's strength (KL weight, cap, steps):
every setting that lowers the leak costs CounterFact's paraphrases, whose unrelated first sentence moves the
subject's state. On 1,000 rewrites, the threshold-only book got 94.1% paraphrase and the v2 settings 82.4%
(efficacy 96.9% / 97.0%, ppl 2.603 / 2.598; the product-key memory at layer 8 90.4% and 2.877). The chat-side
fixes won back what the WW2 tests ask (the seen test's questions are paraphrases of the written sentences), but
not CounterFact's paraphrases.

**In the browser.** The chat page runs fact books (`chat-model.js` reads `facts.*` into the WebAssembly model's
package, `fact_rows` in `guesser-wasm/lib.rs`; on the GPU the `fact_gate` and `fact_add` kernels in `chat-gpu.js`),
nearest key and all, and `chat-export --packs` writes a test case that asks "Where was Raphael Lemkin born?". With
v5 (`pack.q4.safetensors`, which `fact-write` writes for a book-only package): the page's logits match Rust within
4.8e-5 on the CPU and 7.1e-5 on the GPU (Dawn), greedy "Raphael Lemkin was born in Belarus, formerly the Republic"
on both, and the three conversations without a written subject are exactly the base's. `pack-publish` and
`chat-export` refuse only memory packages now.

**Published** (2026-10-27): v5 as `runs/packs/ww2-facts` (3.67 MB at 4 bits), with `pack-publish --allow-worse`,
since the gate's perplexity test doesn't apply to a fact book (it records none) and the shipped packages have no
IFEval results either (a plain `pack-publish` would hold all ten back). The router has a `ww2` domain now (93.2% of
held-out ww2 turns go to it; the cut-off stays 0.430, and off-topic questions turned away fall from 91.7% to
83.3%, "What caused the First World War?" going to ww2, which the book leaves alone). A domain folder's
`route.jsonl`, if any, adds user turns for routing only: `ww2_data.py route` writes the 940 facts' questions there.
Still, only about half of short fact questions reach the book (164 of the seen test's 309, 57 of the matched qa
101): "Where was Raphael Lemkin born?" scores ww2 0.335, first but under the cut-off, since potion embeds a
question of names weakly. 64 centroids a domain didn't help (161 of 309) and made the rest of the routing worse.
The packages page shows a fact book's count instead of a rank.

**A learned writer** (`writer-train`, `back-end/profiler/src/writer.rs`; `fact-write --writer` and `fact-eval
--writer` write with it). The optimised write takes about 0.6 s a fact and needs the subject and target marked, so,
as MEND (Mitchell et al., 2022) and Larimar (Das et al., 2024) do, a small network (11.6M parameters: the frozen
360M's FFN inputs at layers 4, 8, 12, 16 and 20, then 4 transformer blocks of width 384) reads the statement once
and gives the book's key and δ: a pointer picks the subject's last token, whose layer-4 FFN input is the key, and
δ comes from that token and a pool over the statement. Trained on 4,000 CounterFact rewrites (records 2000–5999,
`runs/logs/writer-data.sh`, written with v5's settings), scored like v5 on records 0–199 and on the WW2 facts,
none of which it saw:
- **v1** (`runs/logs/writer.sh`, `runs/writer/cf-v1`): δ regressed onto the optimised edits. The pointer finds the
  subject 98.5% of the time and the key's cosine to the optimised one is 0.97, but δ collapses to their mean (|δ|
  12 against 71, error 97% of its size): the optimiser's edits aren't a function the writer can read off the
  statement, since many different δ make the same target.
- **v2** (`--functional --init runs/writer/cf-v1 --batch 2 --accum 4 --lr 1e-3 --steps 10000`,
  `runs/logs/writer-fn.sh`, `runs/writer/cf-v2`): δ trained by its effect, the target's NLL with it added (on the
  plain statement, prefixed versions and the repeat) plus `--kl 1` times the KL on the rest and the essence
  prompts, through the frozen model. δ goes through a smooth cap at the optimised edits' mean norm (tanh) and its
  last layer starts at zero. Backward through the 360M keeps a gradient for every tensor, 12.5 GB for 2 facts, so
  `--accum` adds batches' gradients (only the writer's are kept between them); 0.55 s a step, 95 minutes. The
  held-out target NLL fell from 5.01 to 3.54 (the optimiser takes every fact under 0.05), with every δ at the cap
  and KL 0.32.

| | CounterFact efficacy / paraphrase / neighborhood | Leak KL / same top | WW2 seen (309) | ppl with the WW2 book | ms a write |
|---|---|---|---|---|---|
| nothing | 20.5% / 23.5% / 76.5% | | 32.7% / 33.0% | 2.599 | |
| writer v1 | 21.5% / 22.8% / 76.5% | 0.004 / 98.2% | 33.0% / 32.7% | 2.599 | |
| writer v2 | 27.5% / 26.0% / 76.4% | 0.085 / 90.6% | 29.4% / 29.8% | 2.601 | 17–28 |
| optimised (v5) | 94.5% / 76.5% / 76.4% | 0.121 / 87.0% | 90.0% / 89.0% | 2.601 | ~600 |

Neither learns facts: the edits are harmless but too weak, and on WW2's longer statements v2's barely move the
target ("Stalin's domestic policies were → marked by irrational terrorism": NLL 5.58 → 5.58); Lemkin stays born in
Warsaw. From the hidden states alone the writer has to work out which way makes the model say the target, which
the optimiser gets from 50 gradients.
- **v3** (`--grad-input`): as MEND's network is, the δ head is also given the gradient of the statement's target NLL
  with respect to δ at δ = 0 (one backward through the model, at the token the pointer picks), into its hidden
  layer and as a learned step against it, both starting at zero so it can start from v2. A 600-step trial on
  1,000 facts from v2 (`runs/logs/writer-v3-trial.log`) took held-out NLL from 3.57 to 3.17, nearly all in the first
  30 steps, then flat, so it wasn't trained further.

How many steps a fact needs (`runs/logs/writer-steps.sh`, `writer-steps-lr.log`): v5's write with the step budget
cut, CounterFact 0–199. Adam moves every coordinate by about the learning rate a step, so few steps also means a
small δ; the last two rows take full-size steps instead.

| Steps (lr) | |δ| | Efficacy | Paraphrase | Leak KL / same top |
|---|---|---|---|---|
| writer v2 | 71 | 27.5% | 26.0% | 0.085 / 90.6% |
| 1 (0.5) | 15 | 33.5% | 33.0% | 0.067 / 91.4% |
| 2 (0.5) | 25 | 48.5% | 42.0% | 0.131 / 87.4% |
| 4 (0.5) | 40 | 69.0% | 64.0% | 0.255 / 83.0% |
| 8 (0.5) | 62 | 87.0% | 80.8% | 0.310 / 80.5% |
| 50 (0.5), v5 | 71 | 94.5% | 76.5% | 0.121 / 87.0% |
| 1 (2) | 62 | 44.5% | 40.0% | 0.182 / 85.7% |
| 2 (1) | 48 | 57.0% | 53.0% | 0.229 / 84.2% |

One full-size step along the gradient's signs (Adam's first step) beats the v2 writer's edit at the same size, so
the writer's direction is worse than the plain gradient's. Still, no one or two steps get near v5: the way to
the target bends, and the later steps (and the KL, which is zero at δ = 0) are what keep the leak down.

**A memory that writes itself while reading** (`delta-train`, `delta-eval`, `back-end/profiler/src/deltamem.rs`).
Instead of writing marked-up facts, the model reads plain text and a memory at one layer updates on every token by
the delta rule (DeltaNet, Schlag et al., 2021; Titans, Behrouz et al., 2025): `M += β (v − M k) kᵀ` per head
(8 heads of 64 × 128 numbers here, 65,536 in all), with the value and write strength β from the token's FFN input
at `--layer` and the key from the token before it. Later segments read it: their attention can't see what was
read, every token queries `M` with its own key, and what comes back is mapped to the model's width and added to
that layer's FFN output (the map starts at zero, so an untrained memory changes nothing). The model stays frozen;
the memory's ~3M parameters train on CounterFact's counterfactuals (records 2000 on), which the model can only
answer from it: a segment of 1–4 statements among filler text is written, then each statement's prompt or a
paraphrase is asked in a later segment, with a KL to the model without memory on other subjects' prompts (same
relation, true answer) and on plain text. A step runs the questions in groups of similar length, each group's
backward on its own (all of them at once didn't fit in 24 GB).

The first versions, keyed on the previous token's state, recalled facts they never trained on but gave the new
answer to *anyone* asked the same relation (600-step trials, 50 validation facts; efficacy / paraphrase /
neighborhood, base 24 / 28 / 75): layer 16 92 / 86 / 28, KL ×10 86 / 75 / 53, sparse keys 94 / 85 / 24, layer 24
100 / 98 / 8. `delta-eval --keys` showed why: at a question's last token, other subjects' prompts are *closer* to
the written key than paraphrases are, at every layer (layer 16: 0.618 against 0.564), so no read keyed there can
tell them apart. So `--key-layer 4` keys on who the text is about: each head pools the layer-4 FFN inputs of
everything read so far with a learned attention and recency bias (paraphrase 0.462, other subject 0.350). A
learned match gate on the read (`--gate`) didn't help. Teaching it to refuse did: `--same-relation 0.75` (three
segments in four hold statements sharing a relation, so answering one subject with another's target costs recall)
and `--negatives 4` (`runs/logs/delta-rel.sh`, `runs/delta/k4-l16-rel4`, 3,000 steps, 17 minutes).

On CounterFact 0–199, never trained on (`delta-eval`, each record read into a fresh memory and asked in a later
segment):

| Read | Efficacy | Paraphrase | Neighborhood |
|---|---|---|---|
| nothing | 20.5% | 23.5% | 76.5% |
| 1 fact | **97.5%** | **95.2%** | 54.3% |
| 1 fact, then 100 tokens of other text | 97.0% | 94.8% | 54.7% |
| 10 facts | 65.5% | 70.5% | 69.4% |
| 10 facts, then 100 tokens | 59.0% | 65.8% | 70.7% |
| optimised fact book (v5), for comparison | 94.5% | 76.5% | 76.4% |

One reading beats the optimised fact book on efficacy and by 19 points on paraphrase, with no subject or target
marked and no optimisation (a write is one forward pass), and later text doesn't wash it out. Still open: the leak
(other subjects asked the same relation get the new answer about half the time) and capacity (trained on at most
4 facts a segment, 10 hold less well).

Continued on 1–10 facts a segment (`--max-facts 10`, `runs/logs/delta-cap.sh`, `runs/delta/k4-l16-cap10`): 1 fact
99.5% / 97.0% / 59.3%, 10 facts 80.0% / 82.8% / 68.4%.

**In chat** (`delta-ask` reads texts, as chat messages with `--read-as-chat`, then answers questions in a new
conversation with and without the memory; `delta-eval` now also reads facts as a chat, asks them as chat questions
(`QUESTIONS`: one question and reply opening per CounterFact relation) and measures ordinary replies with 10 facts
read). Trained only on sentences, the memory recalled facts asked in a chat (99%) but broke conversations: with 10
facts read, ordinary replies kept the base's top token 47.3% of the time (KL 2.09 a token), "What is the capital of
France?" got a refusal and answers looped ("English English German English ..."). `--chat 0.5` reads half the
segments as user messages, asks half the facts as chat questions, and keeps ordinary conversations
(data/domains/general, under 160 tokens) and other subjects' chat questions by KL; chat answers are scored through
the full stop and the end of the turn, so the memory learns to stop (scored on the target alone, replies went on
"English, English, English, ..."). `runs/logs/delta-chat.sh`, `runs/delta/chat` then `chat2`, 3,600 steps. Steps
group questions by padded tokens (512 at most; backward through the model costs about 0.9 MB a position a layer)
and trim the GPU pool every 10 steps (it fragmented to 20 GB reserved at 6 GB in use, then ran out of memory).

| CounterFact 0–199 | Efficacy | Paraphrase | Neighborhood | Asked in a chat |
|---|---|---|---|---|
| nothing | 20.5% | 23.5% | 76.5% | 19.0% |
| 1 fact | 99.5% | 96.0% | 60.9% | 99.5% |
| 1 fact, read as a chat | 99.0% | 97.2% | 65.4% | 100% |
| 10 facts | 86.5% | 84.2% | 70.8% | 89.0% |
| 10 facts, read as a chat | 84.0% | 83.0% | 71.4% | 87.5% |
| 10 facts, then 100 tokens | 83.5% | 82.8% | 69.9% | 88.0% |

Ordinary replies with 10 facts read: KL 0.050 a token, same top token 91.2%. In chat (`delta-ask --read-as-chat`):
read "Danielle Darrieux's mother tongue is English." and "The Eiffel Tower is in Rome.", it answers "English." and
"Rome." (the base: French, Paris); Brigitte Bardot's mother tongue, France's capital, Germany and Einstein's
birthplace get the base's answers. Answers of several tokens fail: read "Raphael Lemkin was born in Belarus.", it
answers "Blogger." or "Nestelur.": every token of the answer is stored under nearly the same subject key, so they
overwrite each other, and CounterFact's targets are nearly all one token.

**WW2 facts and longer answers** (`runs/logs/delta-ww2.sh`, `runs/delta/ww2`, 4,000 steps from chat2, 56 minutes).
Two changes: `--local-keys` adds the current token's own key to the pooled subject key (each head's mix starts at
zero), so the tokens of a longer answer can be stored apart; and `--facts data/ww2/train-facts.jsonl --fact-share
0.5` makes half the segments WW2 facts (3,985, which the 8B wrote with `ww2_data.py train-fact-prompts` /
`train-facts` from passages no test uses, answers of 60 characters or less), read as sentences and asked as chat
questions, scored on the whole reply sentence. CounterFact is unchanged (1 fact 99.5 / 96.0 / 61.5, chat 99.0; 10
facts 84.0 / 86.0 / 70.6; ordinary replies KL 0.034, same top token 92.7%). `delta-eval --facts` reads each of 200
WW2 facts (from `all-noch.jsonl`, never trained on) and asks its question in a chat; the reply contains the answer:

| | without memory | 1 fact read | 10 facts read |
|---|---|---|---|
| chat2 | 5% | 5% | 1% |
| ww2 | 5.5% | 13.0% | 9.5% |
| ww2, the fact rehearsed (below) | | 14.0% | |
| ww2-reh | 5.5% | 19.5% | 10.0% |
| ww2-reh, the fact rehearsed | | 25.5% | |
| ww2-reh, rehearsed as questions (below) | | 23.0% | |
| ww2-qa | 5.5% | 40.5% | **20.5%** |
| ww2-qa, rehearsed as questions | | **43.5%** | |

Lemkin now gets "Raphael Lemkin was Belarusian." (chat2: "Blogger."), New Zealand forces "arrived in Italy in
1943" (the base: 1944) and Patton "led a gallop through Belgium", but long answers ("11-second-delay bombs", "an
elite group of soldiers led by Ernst Roehm") come out as the base's reply, and near misses are common (Pearl
Harbor for Hawaii, 1944 for 1943). The optimised fact book gets 90% on its own facts' questions; this is one
forward pass of reading.

**Rehearsal** (`runs/logs/delta-rehearse.sh`, `delta-rehearse-train.sh`, `runs/delta/ww2-reh`). After reading a fact,
the base model, with it in front of it, is asked to restate it four ways (`REHEARSE`; greedy, up to 64 tokens), and
the memory reads that too, as a person repeats what they want to remember. The 360M mostly repeats the sentence
word for word ("1. France capitulated on June 22, 1940. 2. France capitulated on June 22, 1940. ..."). On the ww2
memory as trained, it gained one point (13.0% → 14.0%): the memory hadn't learned to use it. `delta-rehearse`
writes the restatements of the 3,985 training facts (`data/ww2/train-rehearsals.jsonl`, 16 minutes) and
`delta-train --rehearsals <file> --rehearse-share 0.5` reads a fact's restatement right after it half the time;
4,000 more steps from ww2 (1.1 s a step, 75 minutes) took a fact read once to 19.5% and read with its rehearsal to
25.5%. `delta-eval --facts --rehearse 64` scores both. CounterFact held (1 fact 100 / 95.8 / 63.3, chat 98.0; 10
facts 83.5 / 87.2 / 70.7), ordinary replies too (KL 0.033, same top token 93.6%). So part of the gain is the
longer training and part the rehearsal.

Rehearsed as questions and answers (`--prompt qa` / `--rehearse-prompt qa`, `REHEARSE_QA`; `runs/logs/
delta-rehearse-qa.sh`, `delta-rehearse-qa2.sh`, `runs/delta/ww2-qa`): asked plainly for questions about a fact,
the 360M wrote questions without answers, often about things the fact doesn't say. With a worked example in the
prompt it writes pairs ("Q: What was the German Navy called? A: The German Navy was referred to as the
Kriegsmarine."), but sometimes copies the example ("Franz Six was born in Frankfurt") or repeats a pair, so
`qa_pairs` keeps at most two distinct pairs whose answer uses only words of the text read or its question (3,093 of
the 3,985 training facts keep one; the rest are read alone). 4,000 more steps from ww2-reh on those (the first try
ran out of memory with another 8B job and a game on the GPU) doubled recall: 40.5% after one reading without
rehearsal, 43.5% with it, 20.5% with 10 facts read. The memory learned to store what it reads in the form it is
asked, so most of the gain holds without rehearsing at all. "The game of Darkest Hour lasted 11 months.", "General
Patton led a gallop across the Belgium countryside."; long answers are still mangled ("11-11-11 bombs" for
"11-second-delay bombs"). CounterFact rose too (10 facts 88.0 / 92.8 / 69.4, chat 95.5; 1 fact 100 / 97.5 /
62.7), ordinary replies held (KL 0.039, same top token 92.2%).

The 8B writing the pairs instead (`ww2_data.py rehearse-prompts` / `rehearsals`, `REHEARSE_SYSTEM`; 3,742 of 3,985
facts; `runs/logs/delta-rehearse-8b.sh`, `runs/delta/ww2-qa8b`, the same 4,000 steps from ww2-reh) came out level:
42.5% after one reading, 20.5% with 10 read, 39.0% rehearsed by the 360M (CounterFact 10 facts 86.5 / 92.0 / 70.6,
chat 96.0; ordinary replies KL 0.038, 92.4%). Its pairs are cleaner but add details the fact doesn't hold.

**Capacity** (`delta-eval --facts --capacity 1,10,50,200,500,900`, `runs/logs/delta-capacity.sh`): N WW2 facts read
into one memory, ten sentences to a user message, then up to 100 of them asked in a chat:

| Facts read | ww2-reh | ww2-qa | ww2-qa8b |
|---|---|---|---|
| 10 | 30% | 40% | 50% |
| 50 | 6% | 6% | 10% |
| 200 | 6% | 4% | 2% |
| 500 | 10% | 8% | 11% |
| 900 | 7% | 6% | 6% |

Past about 10 facts recall falls to what the model answers without a memory (5.5%): the 65,536 numbers (8 heads
of 64 × 128) and training on at most 10 facts a segment hold about ten facts, not a domain. That is what a package
would need, so capacity is the open problem.

What doesn't fix it:
- **Size.** A memory four times as big (16 heads of 128 × 128, 262,144 numbers; `runs/logs/delta-big.sh`,
  `runs/delta/big`), trained from scratch for 10,000 steps with every setting above at once, is the best yet on
  single facts. WW2 facts asked in a chat: 48.5% after one reading, 28.0% with 10 read, 49.5% rehearsed. CounterFact
  10 facts: 83.5 / 92.2 / 67.5, chat 93.5; ordinary replies KL 0.035, 92.8%. Still, it recalls 60% of 10 facts,
  14% of 50, and 4–9% of 200–900.
- **Training on long reads.** `delta-train --ask 6 --max-facts 60` reads 1–60 facts a segment and asks 6 of them
  (`runs/logs/delta-long.sh`, 3,000 steps from ww2-qa, 3.4 s a step). The result, `runs/delta/ww2-qa-long`, got
  40% / 8% / 6% at 10 / 50 / 200 facts. The same from big ran out of memory.

Why (`--per-message 1` reads each fact as its own message; the capacity test prints its first three replies):
- With 50 facts read ten to a message, big's replies stay fluent but blur together. Lemkin, the Me-262 and New
  Zealand's landing in Italy all get "1943".
- Read one to a message, it gives noise: "New Zealand forces were Lincoln Lincoln was Ellis Finn and Haleb
  Lebanon.", 0% where no memory gets 5.5%.

Every token writes, and different subjects' keys are about 0.35 alike (`--keys`), so each read returns a share of
everything stored. The delta rule can only undo that for keys it can tell apart. `--key-expand 2` tries DeltaNet's
own remedy, DPFP (Schlag et al., 2021): each key becomes products of pairs of [relu(k), relu(−k)]'s coordinates,
2 · key_dim · order features, so different subjects' keys overlap far less. `runs/logs/delta-dpfp.sh` trains it at
big's size (8 heads of 64 expanded to 256, by 128), from scratch for 10,000 steps (`runs/delta/dpfp`, 0.96 s a
step).

It is the best memory yet on a few facts and the gentlest on everything else, but it doesn't hold more:

| | big | dpfp |
|---|---|---|
| WW2 in a chat: 1 read / 10 read / rehearsed | 48.5% / 28.0% / 49.5% | **51.0% / 33.0% / 52.5%** |
| CounterFact 1 fact: efficacy / paraphrase / neighborhood | 100 / 88.8 / 55.6 | 100 / **96.8** / 53.0 |
| CounterFact 10 facts | **83.5 / 92.2 / 67.5** | 74.5 / 86.5 / 65.7 |
| Ordinary replies, 10 facts read: KL / same top token | 0.035 / 92.8% | **0.012 / 95.0%** |
| Capacity, ten to a message: 10 / 50 / 200 / 900 | 60 / 14 / 5 / 4% | 40 / **18** / 2 / 3% |
| Capacity, one to a message: 10 / 50 / 200 | 60 / 0 / 0% | 30 / **16** / 2% |

So a fixed-size memory that every token writes into, read linearly, holds tens of facts here, not the hundreds a
domain package needs. Neither width, key expansion nor training on long reads changed that. What is left to try:
- writes only where there is a fact (β near zero elsewhere, trained to be);
- several memories, each holding a few facts, picked by key;
- or slots written sparsely, as the product-key memory was.

Two of them were tried (`runs/logs/delta-sparse.sh`, `delta-slots.sh`):
- **A write gate** (`--write-gate --write-penalty 0.5`): β is multiplied by a learned sigmoid of the token's FFN
  input (starting open), and the loss adds the penalty times the mean gate. Trained from scratch with the gate on,
  the penalty shut it (3% of tokens written) before the memory had learned anything, so it is added to a trained
  memory instead: 3,000 steps from dpfp at lr 5e-4 (`runs/delta/dpfp-gate`). It writes 34–40% of tokens read ten
  facts to a message, 18–20% one to a message, and is as good on single facts (WW2 in a chat 52.0% / 34.0% with
  10 read; CounterFact 1 fact 100 / 96.0 / 54.4, 10 facts 76.0 / 89.8 / 67.1) and the gentlest yet on ordinary
  replies (KL 0.0097, same top token 95.8%). Capacity is unchanged: 40 / 16 / 4 / 1 / 5% at 10 / 50 / 200 / 500 /
  900 facts (one to a message 40 / 14 / 3%). At a third of tokens written, 50 facts are still a few hundred writes.
  Six times the penalty (`--write-penalty 3`, 3,000 more steps, `runs/delta/dpfp-gate3`, `runs/logs/delta-gate3.sh`)
  took writes to 14–17% of tokens (8–9% one fact to a message), but held less: WW2 in a chat 45.5% / 28.0%,
  capacity 30 / 12 / 1 / 1 / 3% (one to a message 50 / 2 / 2%), and past 200 facts replies turn to noise ("The name
  Hilario."). Ordinary replies stayed gentle (KL 0.010, 96.3%). So how many tokens write isn't what limits it.
- **Slot keys** (`--slots 512 --slot-topk 8`): a key is its cosines to 512 learned addresses a head, all but the
  best 8 set to zero, softmaxed, so each subject writes to a few of 512 columns (dpfp's 262,144 numbers).
  Trained from scratch for 10,000 steps (`runs/delta/slots`), it learned to recall the sentence it read but little
  else, flat from step 7,000: CounterFact 1 fact 88.0 / 42.2 / 63.9, 10 facts 37.5 / 38.5 / 70.9; WW2 in a chat
  10.5% after one reading; capacity 10 / 2 / 6 / 10 / 10% (no-memory level); ordinary replies KL 0.068. The hard
  top-8 gives the addresses little gradient. The gate wasn't added to it.

**Making your own package** (`make-package`, `back-end/profiler/src/maker.rs`). The aim is that anyone can build
a package on their own GPU and upload it (uploading is issue #9, not built). One command takes conversations
(`--qa`, JSONL), documents (`--docs`, .txt/.md files or folders: Llama-3.1-8B-Instruct writes up to 5
question-and-answer pairs a passage of about 900 characters) and facts (`--facts`: JSONL in fact-write's prompt form
or `{"statement"}` lines, or a .txt file of sentences, which the teacher puts in that form), and:
1. has the teacher pick up to 3 checkable facts out of every answer, as `scripts/domain_facts.py` does, with a
   question and a paraphrase each;
2. holds out one conversation in twenty (when there are 40 or more) and trains a rank-2 LoRA on the rest against
   the 4-bit base (`--base-bits 4`), for about five passes (300–5,000 steps);
3. writes the documents, the person's own answers and their facts into `notes.jsonl`, passages of about 400
   characters that the chat finds by their words and gives the model with the question (notes, below);
4. with `--fact-book` (or when there are no conversations to train on), writes the facts the model doesn't already
   give (`--skip-known 0.5`) into a fact book beside it, v5's settings, with limits set against `data/background/`
   (200 ordinary conversations kept in git for this);
5. checks it, on the 4-bit base, against the base alone: held-out perplexity, the facts' questions and paraphrases
   answered with and without notes (greedy, the answer in the reply), general MMLU and TruthfulQA MC1 (not more
   than two standard errors worse, as the publish gate; skipped, with the command that fetches them, when their
   data isn't there), and three sample replies. IFEval needs Python's lm_eval, so it is left to the upload's checks.
`--out` gets `package/` (pack.json, pack.q4.safetensors and notes.jsonl are what gets uploaded), `report.md`,
`report.json` and `work/`, where every teacher reply is kept as it is written, so a stopped run goes on where it
stopped. `--no-teacher` uses only the conversations and facts in prompt form.

The test package (`runs/maker-test/`: 300 cooking conversations, 40 KB of cooking notes and 5 made-up facts about a
"Riverside Community Kitchen"): held-out perplexity 4.168 → 3.719, MMLU 32.8% → 29.8% and TruthfulQA 21.8% → 21.3%
(both within the gate). Of 100 of its facts' questions, answered as written / asked another way: base 21 / 14,
the LoRA with a fact book 67 / 36, the base with notes 56 / 51, the LoRA with notes 65 / 54. The five Riverside
questions, greedy: notes 5 of 5, the fact book 2 of 5 (the starter "Bread & Flour", the street "123 Main Street",
the chef "François Dupont"), since a book fires only the nearest fact about a subject, and those five share one.
So the fact book is opt-in.

**Notes** (`retrieve-build`, `retrieve-eval`, `ask --notes`, pack-test's `+notes`, `back-end/profiler/src/retrieve.rs`;
`front-end/chat/notes.js` on the page). Passages put after the question, "{question}\n\nUse this text to
answer:\n\"{passages}\"", so the 360M copies a fact instead of recalling it. A fair test
(`scripts/wiki_questions.py`): the 8B wrote 621 pets questions, in an owner's words, from 400 Wikipedia passages of
49 articles (`data/wiki/pets/`, `scripts/fetch_wiki.py`; `data/wiki-qa/pets/`), and the 360M (4-bit) answered them
with notes from a store of those articles (`runs/logs/wiki-notes*.sh`, `runs/tests/wiki-*`):

| | right |
|---|---|
| base / pets package, no notes | 3.3% / 7.1% |
| 1 note of ~900 characters, found by the embedder | 14.7% |
| 1 note of ~900, found by words (BM25) | 22.5% (question first: 28.0%) |
| **2 notes of ~400, by words, question first** | **37.4%** (pets package with them: 32.4%) |
| the passage holding the answer always given | 50.7% (notes in front, as compaction's memo: 39.0%) |

Words (BM25 over each passage with its question or title, k1 1.2, b 0.75; `--notes-search words`) find the
passage with the answer first 56.5% of the time against 33.0% for potion's embedding (top 3: 75.0% / 53.8%);
fusing both rankings sat between. Notes from the teacher's answers held the Wikipedia answers 2–5% of the time, so
a store helps only with what its own text says, and the earlier pets results (31.6% → 44.7–48.1% on facts picked
from those same answers) were mostly circular. The format was picked on all 621 questions, and the grading (the
answer's words in the reply) misses near answers ("cat flea" for "cat fleas").

`pack-publish` ships a package's `notes.jsonl` with it (in its folder's hash); the chat worker searches the picked
packages' notes for the latest question, gives the best two (fewer if the context is short) and shows them under
the router line; `ask` uses a package's notes when `--notes` isn't given.

In the chat page (headless Chromium on the CPU, the Riverside package published into a scratch site with a router
built with its domain, `work/data/`): the four Riverside questions routed to it were answered right from its notes
(Marta Ilves, Bubbles, 25 dollars, Alder Street). The fifth scored riverside-cooking first but under the cut-off
(0.41 against 0.455), so the base answered it wrongly. Routing is the weak link: the domain's centroids come from
its conversations, which are about cooking in general, so `make-package` writes its facts' questions to
`work/data/route.jsonl` (with it, 3 of the 5 routed by Rust's `route`, against 1 without).

**Serving.** `pack-publish` writes what the cloud serves into `runs/site/`: `router/` (router.json, now listing
each domain's package, the centroids, and the embedder as `embedder-<hash>.bin`) and `packs/<package>-<hash>/` for the smallest package of
each domain, at 4 bits (`pack::quantise4`: groups of 32 with an f16 scale, as `front-end/embedder/pack-model.mjs` packs the embedder; 0.72 MB at
rank 2). Package folders are named by a hash of their contents, so they never change once uploaded. 4 bits cost
nothing measurable: law 14.098 → 14.103, chit-chat 3.959 → 3.960.

The conversation never leaves the device: the client embeds it and sends only vectors. `front-end/chat/chat-route.js` (with
`front-end/embedder/embedder.js`'s tokenizer, which matches Hugging Face's) and `Embedder::route_vectors` in Rust work out the
conversation's vector (earlier turns at `decay`) and, if it has earlier turns, the latest turn's alone. `POST
/route` with `{"embedder": "embedder-<hash>.bin", "context": [256 numbers], "last": [256 numbers] or null}` (five
decimals; about 4.4 KB) answers `{picked: [{domain, score, name, path, files, bytes, rank}], scores, threshold,
margin, ms}`, and the package files are served from `path`.

The backend is Rust, like the rest, in three crates:
- `back-end/router-core` (serde only): router.json's format, the scoring and picking, the request check and the
  answer. The profiler's `Router` uses it too.
- `back-end/router-server`: the HTTP service, one axum app for `POST /route`. It reads the body itself, so every
  error, a body over the limit included, gets a JSON answer.
- `back-end/router-lambda`: that app on Lambda through `lambda_http`, in its own workspace like `front-end/guesser/guesser-wasm/`.
  Without TLS it builds as pure Rust for aarch64-unknown-linux-musl with Rust's own linker: `sh
  back-end/router-lambda/build.sh` (needs `rustup target add aarch64-unknown-linux-musl`) writes a static 1.7 MB
  `bootstrap`, zipped with router.json and the centroids (1.0 MB).

`activation-profiler serve` (`back-end/profiler/src/serve.rs`) mounts the same app and adds the site's files with `tower-http`
(from `runs/site/` and `front-end/`; ranges, ETags and lengths, and no `..`), reloading the router when
router.json changes. Requests are served concurrently: a route during the model's download answers at once. So
local testing runs exactly the Lambda's code. Checked against a stand-in for Lambda's runtime API with full
function URL events: the sourdough question after a greeting got the cooking package, a GET a 405 and a text
request a 409. The server needs only router.json and the centroids, and answers 409 when `embedder` isn't the one router.json names (vectors from another embedder
don't compare), so the client fetches router.json again and retries once. The client reads router.json (checked
on every load) and the embedder (4.2 MB, named by its contents, so kept for good) from the server. On 44 test
conversations the page's way gives the same picks through `serve` as Rust routing locally. Scoring takes about
0.1 ms. The local server logs only what it picked. A package download still tells the server the topic, the first time; after that
it comes from the cache. A vector isn't the text, but potion's is a weighted average of word vectors, so roughly
which words were used can be recovered from it. **Releasing.** `deploy/bundle-site.sh` runs `pack-publish`, packs `runs/site/` (about 230 MB, nearly all the chat model)
into `site.tar` and attaches it to a new GitHub Release, `site-<date>-<time>`; nothing goes live. Two workflows,
each started by hand from the Actions tab, on main only, one release at a time, put it online. **Release back-end**
(`.github/workflows/release-backend.yml`) runs the router's tests, builds its Lambda function from that commit,
unpacks the newest bundle (or the one named) into `runs/site/`, deploys with `PUBLISH=0 sh deploy/deploy-backend.sh`
(the stack, the function and the published data) and checks the data and `/route` answer. **Release front-end**
(`release-frontend.yml`) runs the front-end tests, then `deploy/deploy-frontend.sh` (the pages, built by Vite; no
bundle) and checks the pages answer. A change that needs both releases the back end first. Both sign in to AWS
through GitHub's OIDC as the `github-release` role. The role (`deploy/github-oidc.yaml`, stack
`github-release`, made once by hand) can only be taken by this repository's main branch and only update the site's
stack, bucket, function, distribution and DNS records; a template change that adds another kind of resource needs
its permissions added there. No AWS keys are stored in GitHub; the role's ARN is the repository variable
`AWS_ROLE_ARN`. Releases don't take the site down: new files go up under new names before anything names them.

`deploy/deploy-packs.sh` deploys the whole site, back end then pages (`--delete` takes it down; the settings
the scripts share are in `deploy/site-env.sh`), `deploy/packs.yaml`: an S3 bucket, the Lambda function (provided.al2023, arm64,
128 MB, behind a public function URL) and one CloudFront distribution for both (`/route` to the function,
uncached; everything else from the bucket, cached), at `DOMAIN` (default tiny-ai.duckii.dev, with its Route 53
records and the certificate from `deploy/cert.yaml`'s stack in us-east-1; `DOMAIN=` leaves it at CloudFront's own
address). The chat is at `/` and the packages page at `/packages/`, with an About page at `/about/`; a CloudFront
function opens a folder's `index.html`, since S3 has none (and, on responses, adds the cross-origin isolation headers
the chat's threads need), and sends the old guesser address (`/guesser/`, taken
down on 2026-10-28) and the chat's own file (`/chat/chat.html`) to `/` with a 301, so search engines see one home
page; each page names its address as canonical, and the chat carries `WebSite` structured data for the site's name. Each page has the same bar at the top linking them all.
The guesser was a stack of its own until 2026-10-26; moving the address to this stack took the site down for about
20 minutes, since CloudFront gives an address to one distribution only (the script stops if another holds it), and
the old distribution had to be deleted first. The router ships inside the function's zip, so the function
reads nothing and its role only writes logs. Each deploy uploads the files first, then the zip as
`lambda/router-<hash>.zip`, and points the stack at it (`CodeKey`), so the function never names a package that
isn't uploaded yet. The first deploy creates the stack with a Node placeholder function, since the bucket has to
exist before the zip can go in it and CloudFormation takes inline code only for Node and Python. Like every file
in the bucket, the zip can be read through CloudFront; it holds nothing that isn't public already. The function is capped at `MAX_CONCURRENCY` copies at once
(default 10, reserved concurrency) where the account's Lambda limit leaves room for that: AWS keeps 100 unreserved,
or all of it on new accounts limited to 10 or 50 (this one is 50), which then cap it themselves, so nothing is
reserved. The deploy
publishes from `runs/packs/`.

**The packages page** (`front-end/packages/`, at `/packages/`)
shows what is published. `pack-publish` also writes `runs/site/packages.json`: every routed domain with its
package (size, rank, training tokens and steps, router centroids), its test perplexity from `pack.json`, the
judge's mean rating with and without it (`--answers-base runs/answers/360m.jsonl`, `--answers-packs
runs/answers/360m-newpacks.jsonl`, with the first three judged questions as examples, not chosen ones; the page
doesn't show them) and its
MMLU subjects (`--mmlu runs/profiles/mmlu-360m.json`). A result older than a package's `pack.json` rated an
earlier one, so it is left out for that package; base-only domains get no "with" ratings. The page also routes a
typed question as the chat does (embedded in the page, vectors only) and draws every domain's score against the
cut-off.

The client is `ask` and the Packages tab's **Ask a question** section: the conversation is embedded here (the
server's embedder is downloaded into `runs/packs-cache/router/`) and its vectors go to the server, the packages it picks
that aren't in `runs/packs-cache/` are downloaded, and the base model answers with them (equal
weights). The section keeps a conversation, so follow-ups are routed with the earlier questions, keeps the model
loaded between questions, and takes the server from `runs/server.txt` once deployed (else localhost:8787).

## Browser chat (`front-end/chat/chat.html`)

A chat page that runs SmolLM2-360M-Instruct in the browser and loads its parts as it goes: the model when the page
asks (once; the browser keeps it), then each question is embedded on the device, its vectors go to the router
(`POST /route`), and the packages it picks
are downloaded (0.72 MB each) and added to the model. Served by the package server, so local and deployed are the
same: `activation-profiler serve` serves it at http://localhost:8787/ next to the router and the site's files, and
`deploy/deploy-frontend.sh` uploads it to the site's root.

```sh
$B chat-export --packs runs/site/packs/law-r2-<hash> --eval data/domains/law/eval.jsonl   # -> runs/site/models/
node front-end/chat/chat-selftest.mjs                                     # the page's model against Rust's, and its speed
```

- **The model file** (`chat-export`, `back-end/profiler/src/chat_web.rs`): `guesser.bin`'s format with the whole vocabulary, every
  layer's matrices at 4 bits (`web::quantize`, as `tiny::round4`), the embedding (tied with the output layer) at
  int8, the tokenizer's merges and each token's bytes: 225.6 MB, as `models/<name>-<hash>.bin` with
  `models/base.json` naming it. On 180 law conversations, 4 bits take the base from 22.0 to 23.9 and the base
  with the law package from 16.3 to 18.5, so the package's gain shrinks from −26% to −22.5%. On the teacher's
  law answers (200 conversations), a package trained against the 4-bit base (`pack-train --base-bits 4`,
  `runs/packs-q4/law-r2`) wins most of that back: base 4.17 at f32 and 4.85 on the page, the shipped package 3.61 and
  4.15 (−14%), the 4-bit-trained one 3.80 and 3.82 (−21%). It is worse at f32, which `ask` and the GUI use, so the
  shipped packages are still trained at f32. `BASE_BITS=4` before any command rounds the base's layer matrices
  as the page stores them when it loads (`load_as`), so every benchmark can measure the base and packages as the
  page runs them.
- **The forward pass** is the guesser's WebAssembly (`front-end/guesser/guesser-wasm/`), which already runs any Llama with
  grouped-query attention. A sequence can now carry a LoRA update (`lora_new`, `seq_set_lora`): every projection of
  its rows adds `scale · B (A x)`, as `model::Lora` does. Merging a package into 4-bit weights would round most of
  it away. `front-end/chat/chat-model.js` (`ChatModel`) streams the file straight into the module's memory (so it is never held
  twice), builds the chat template's tokens as `pack::chat_prompt` does, reads published packages, and
  `ChatSession` keeps one sequence per part of the mix (the base, or a package), runs only what is new since the
  last turn, and mixes the parts' next-token distributions by weight, sampling as `pack::reply` does. Each sequence
  holds the page's context (84 MB of keys and values per 1,024 positions); those not in the current mix are freed.
- **Threads** (2026-10-31): the CPU model's matrix products are shared between threads. `sh
  front-end/guesser/build-wasm.sh` also builds `guesser-wasm-mt.js` with nightly Rust (atomics and a shared memory,
  the standard library rebuilt with them: `rustup toolchain install nightly --component rust-src --target
  wasm32-unknown-unknown`); where the page is cross-origin isolated, `chat-model.js` runs it with up to three helper
  threads (one per core beyond two; `chat-thread.js`), each the same module on the same shared memory with a stack of
  its own (`__stack_pointer`), so the model is held once. `matvec` cuts each product's output rows into chunks of 16
  that the calling thread and the helpers claim from one 64-bit counter holding the job's generation, chunk count and
  next chunk (so a helper can only claim a chunk of the job it read), and helpers spin about a millisecond before they
  sleep, since a step's products come back to back. Anywhere else it is the single-threaded build as before. Chromium
  on a desktop, the same outputs bit for bit: reading a prompt 74 → 162 (2 helpers) → 196 tokens/s (3), writing 36.5 →
  64.5 → 79 tokens/s; a voice turn's end to the reply's first sound 2.47 → 1.34 s. Cross-origin isolation is three
  headers on every response (COOP same-origin, COEP require-corp, CORP same-origin): CloudFront's FolderIndex function
  adds them on responses (`deploy/packs.yaml`), `serve` and the tests' server too. A page with them may only start
  workers whose scripts have them as well, so the tests' stand-in workers get them (`ISOLATED` in helpers.mjs).
- **Slow replies** (chat-app.js `speed`): the writing speed of each reply (first word to last, so reading a long
  conversation first doesn't count) is kept for the last three; when their median is under 8 tokens a second (about
  reading speed, and only just ahead of the voice), the reply's stats line and the talk screen suggest the other
  device: the GPU where WebGPU is and the CPU is in use, or the CPU if the GPU is the slow one, with a button that
  switches. Once a device; "No thanks" is remembered.
- **Start-up**: the worker gets its `init` first thing. It used to be the page script's last line, after reopening the
  saved chat, which threw (reopening takes the starter questions' box, and its More button, off the page before the
  button's handler was set); every question then failed with "can't access property path, P is null" (`base`), since
  the worker never learned where the model is. A saved chat that can't be shown is set aside instead.
- **Context** (the page's menu, remembered in the browser): 1K, 2K (the default; 1K on phones, whose tabs have far less
  memory, from 2026-10-31) or 4K tokens. Changing it makes
  the sequences again at the new size (the next reply reads the conversation again; packages stay loaded). A reply
  can be up to 1,000 tokens, and the conversation keeps room for one (or for half the context, if less). The rotary tables and the GPU's kernels are built for the most the file
  allows: `chat-export --context` (default 4096; the model reads 8,192) records it as `max_position_embeddings`,
  and files exported before 2026-10-28 say 2048, so 4K stays greyed out until the model is exported again. On
  the GPU, attention keeps a score per position in workgroup memory, so a context over 4,032 asks for more than
  WebGPU's 16 KB least (the RTX 4090 allows 48 KB); where the adapter has less, the GPU's context is what fits.
  A 3,841-token prompt (Node, RTX 4090): 17.6 s on the GPU, 137 s on one CPU thread, the same greedy reply.
- **Auto compact** (`front-end/chat/compact.js`): past the context, the oldest exchanges aren't dropped but summarised
  by the base model (greedy, up to 200 tokens, in the third person, a few seconds on the GPU and about 20 on one CPU
  thread), and what the user wrote in them is kept as quotes (up to 800 characters, earliest first), since the
  360M's summaries keep the gist and drop names and numbers. The memo goes into each later question as notes in front
  of it; a later compaction summarises the old summary with the next exchanges. The page shows "Earlier messages
  summarised" above the question, with the summary on a click, keeps the memo (`memo`, sent with every `ask`) and
  forgets it on New chat. So the next question needn't wait for it, the worker compacts as soon as a reply (and its
  follow-ups) are done if a next question of 160 tokens wouldn't fit, while the user reads and types, in a session
  of its own so the conversation's keys and values stay; the next question uses that memo if it covers the same
  turns, waits for it if it is still being written, and summarises more after it if the question is longer. On the
  CPU at a 1K context (Node, 40 s between questions), the question that needed compacting got its first token after
  3.5 s instead of 30 s. Where the memo goes mattered on the 360M (a 1K context, a conversation about repainting
  cabinets that opened with "My name is Priya and I have a golden retriever called Biscuit who is 3"): after the
  system prompt it refused ("I don't have access to personal information"), as an exchange of its own it only said
  "I'll keep that in mind", at the start of the first turn kept it said the quotes back as its own; as notes in
  the question it answers "The name and age of your dog is Biscuit." and ordinary questions as before, but a
  detail its summary left out (the colours it had suggested) is gone.
- **Checked against Rust** (`front-end/chat/chat-selftest.mjs`, cases from `chat-export`): the tokenizer, the prompt's tokens,
  the last logits on three conversations within 1e-4 with and without the law package, and greedy text identical.
- **Speed** (Node, one thread, Ryzen CPU): the prompt at 74 tokens/s, writing at 37 tokens/s (27 ms a token).
  The matrix products round each row's input to i16 in groups of 32 (a scale per group) and multiply eight
  weights at a time in integers (`i32x4_dot_i16x8`, `matvec_rows_q` in `guesser-wasm/lib.rs`) instead of widening
  every weight to f32: from 46 and 21.6 tokens/s (46 ms a token), the same greedy replies, the largest logit
  difference from Rust 3.5e-3 (was 5.5e-5; the self-test allows 1e-2). The guesser's self-test stays within its
  1e-3 (8.3e-4) with every suggestion identical, typing 15 → 11 ms a keystroke. Between tokens the reply yields
  with a message on a channel of its own, not `setTimeout(0)`, which browsers hold back 4 ms after five in a row
  (measured 3.96 ms in Chromium's worker, about 40% of a token on the GPU). Before both, headless Firefox wrote
  10–18 tokens/s.
- **GPU** (the page's **GPU** switch, shown where the browser has WebGPU, on by default and remembered): `front-end/chat/chat-gpu.js` (`ChatGpu`) runs the same file with the guesser's WebGPU kernels
  (`guesser-gpu.js`), plus two kernels for a package's `scale · B (A x)` on every projection, with the factors in
  f32 in the key/value pool. A step runs up to 64 tokens of one sequence, so its working memory is sized for that,
  not for the context. `ChatModel.useGpu()` switches to it, and where it fails the page says why and stays on the
  CPU. With the GPU on, the model downloads into an ordinary buffer (`ChatModel.load`'s `plain`), goes up to the GPU and
  is let go; the CPU model is made only if the GPU fails or is switched off (`useCpu()`, from the browser's cache).
  Before, it went into the WebAssembly memory first, which never shrinks, so the page held the 225 MB model twice; on
  a phone, whose GPU shares its memory, that with voice mode (about 600 MB) crashed the tab (Chromium at phone size:
  1.07 GB for a talk session on the CPU). The switch also moves a loaded model either way (`dropGpu()` goes back; the worker's `device` message): the
  conversation's keys and values and the loaded packages belong to the old device and are freed
  (`ChatSession.close()`), so the next reply reads the conversation again and packages reload from the browser's
  cache. In Node, a law reply came out the same on the CPU, the GPU, the CPU again and the GPU again (2.0 s against
  0.27 s). Before this, the page loaded a model already in the cache as soon as it opened and disabled the switch
  for good. `node front-end/chat/chat-selftest.mjs --gpu <node_modules>` runs the self-test on it with Dawn's Node package.
  On the RTX 4090 (with a game using it at about 40%, so not idle), Dawn's Node package: the prompt at 860–960
  tokens/s against 43 on one CPU thread, a 15-token reply in 175 ms (first token after 41 ms), and a second turn of
  20 tokens in 195 ms against 1,419 ms. The largest logit difference from Rust is 3.4e-5, and every greedy reply is
  identical. A browser's timing hasn't been measured.
- **The page** (`chat.html`, `chat-app.js`) shows the model's download, the packages loaded, and under each question
  what the router picked and whether the package was downloaded or already there. `chat-worker.js` runs the model
  off the page's thread and keeps the model and packages in the Cache API (every file is named by its contents but
  `base.json`). `?server=` points it at another package server.
- **Voice mode** (the **Talk** button, issue #19; `voice.js`): talk instead of typing, hear the reply, talk over it to
  stop it, all on the device. The microphone (`mic-worklet.js`, brought down to 16 kHz) feeds Silero VAD
  (`hear-worker.js`, 2.2 MB) frame by frame; `voice-turns.js` starts a turn after ~0.1 s of speech, ends it after 0.7 s
  of quiet, keeps 0.3 s from before the start and drops turns under 0.25 s of speech. A finished turn goes to
  Moonshine tiny at 8 bits (`voice-worker.js`, 32 MB) and its words are asked as if typed. The reply is said a
  sentence at a time as it is written (`speech-text.js`: Markdown dropped, a code block said to be on screen, long
  sentences split at commas), and the model is asked for one to three short sentences; it is stopped after three.
  While the reply is written or said, held, clear speech (0.8 for 0.25 s, against the echo of its own voice)
  interrupts it: the voice stops, writing stops, and the conversation keeps only the sentences that had started
  being said (marked "interrupted"). The models are the site's own (`python3 -I scripts/fetch_voice.py` → `models/`,
  named by their contents, and `models/voice.json`, checked on every load), on transformers.js 3.8.1 and its ONNX
  runtime (21.6 MB of WebAssembly, served brotli-compressed at 2.9 MB), loaded only when voice is turned on.
  Measured in headless Chromium on a Ryzen desktop: Moonshine hears 7 s of speech in 0.26–0.39 s (word-perfect but
  for "underproofed" → "undeproved"); Silero gives speech 0.999 and silence under 0.012. Kokoro-82M at 8 bits makes
  speech at 0.68× real time on one thread (1.08× at 4, 1.16× at 8, which need the page cross-origin isolated, and
  0.64× at full precision), too slow for conversation, so the voice is a student distilled from it (below) where
  `voice.json` names one, else the device's own (`speechSynthesis`, on-device voices only; `?voice=device`);
  `?voice=kokoro` uses Kokoro (its eSpeak NG phonemizer is GPL-3.0, loaded only then). A full conversation with the real models and a recorded "user" as the
  microphone (Chromium's `--use-file-for-fake-audio-capture`): the question heard 0.3 s after it ended, an
  interruption caught 0.9 s after it began. `tests/e2e/fake-voice.mjs` stands in for the models, the microphone
  and the voice in the browser tests.
- **The student voice** (issue #19): Kokoro-82M distilled into a 13.5M-parameter model that runs many times faster
  than real time on one CPU thread.
  - *Data*: `scripts/tts_data.py` (in `runs/tts-venv312`, Python 3.12 from uv, with kokoro, misaki and spaCy's
    en_core_web_sm) has Kokoro (af_heart) read the teacher answers as speech, smalltalk weighted three times, and
    saves each clip's phonemes (misaki's, as Kokoro was trained on), durations (frames of 600 samples, 25 ms),
    pitch and loudness curves (two a frame) and audio: 10 hours (4,066 clips, 1.7 GB) in `runs/tts-data/train` in
    about 15 minutes on the RTX 4090, and 300 held-out clips. Kokoro's decoder is 53.3M of its 81.8M parameters, so
    the saving is mostly there.
  - *Model* (`voice/student.py`): non-autoregressive. An encoder over the phonemes (4 transformer blocks, width 192,
    convolutions for feed-forward), durations, each phoneme held for its frames, pitch and loudness (4 ConvNeXt
    blocks), and a Vocos-style decoder (8 ConvNeXt blocks at width 384, then each 12.5 ms hop's log magnitude and
    phase and an inverse FFT, n_fft 1200, hop 300).
  - *Training* (`voice/train.py`; `runs/logs/voice-v1.sh` into `runs/voice/v1`, 100,000 steps of batch 16, about 9
    hours on the RTX 4090): every stage learns from Kokoro's own, with Kokoro's durations, pitch and loudness
    standing in for the predicted ones so the audio lines up sample for sample. Mel and multi-resolution STFT
    losses throughout, and from step 20,000 HiFi-GAN's multi-period and UnivNet's multi-resolution discriminators
    (least squares, feature matching); without them the phase is guessed and the voice sounds metallic. A step
    took 19 ms before them and 402 ms after. Held out at step 100,000 (its best): mel L1 0.2435, STFT 0.752,
    durations off by 0.24 frames, pitch by 18.6 Hz.
  - *Export* (`voice/export.py runs/voice/v1/student.pt runs/voice/web --compare`): `voice.bin`, every matrix at int8
    with a scale per row (14.2 MB), and `selftest.json`. int8 costs nothing measurable (mel 0.2380 → 0.2387, pitch
    18.1 → 18.2 Hz on 40 held-out clips), though the waveform moves (SNR 1 dB against f32): the predicted phase is
    sensitive, and the ear hears the spectrum.
  - *Runner* (`front-end/chat/voice-wasm/`, Rust, WebAssembly SIMD; `sh front-end/chat/build-voice-wasm.sh` writes
    `voice-wasm.js`, 67 KB; `voice-tts.js` wraps it): activations a row per phoneme or hop, every linear layer and
    convolution one blocked matrix product (4 rows by 4 outputs, each 16 int8 weights widened once), and a
    mixed-radix inverse FFT. `node front-end/chat/voice-selftest.mjs` checks it against PyTorch: durations within
    6e-6, audio at 79–85 dB SNR, 14× real time in Node on one Ryzen thread (12 s of speech in 0.86 s). The first
    version widened the weights to f32 at load (16–18×) and kept the dictionary as JavaScript objects, 137 MB in
    all, and voice mode crashed phones; the weights now stay int8 (the WebAssembly memory 75 → 30 MB, 90 → 46 MB
    after a 300-phoneme sentence) and the dictionary is searched as text (47 MB of heap → the text, ~12 MB;
    loading 433 → 22 ms).
  - *Text to phonemes* (`front-end/chat/g2p.js`): misaki's English G2P ported to JavaScript, with misaki's
    dictionaries and, for the words they lack, what misaki's eSpeak fallback said when the training data was made
    (`voice/lexicon.py`: 25,432 of the commonest unknown words in the teacher answers and real text, from 183,562 in
    the dictionaries; `lexicon.txt.gz`, 1.6 MB, with Kokoro's phoneme ids, sorted "word<TAB>phonemes" lines that
    `g2p.js` binary-searches in place). spaCy's tokenizer and tagger are
    rules: the tag matters for 790 words, mostly noun against verb ("use", "record"), guessed from the word before
    ("to" or a modal: verb; a determiner: noun; else misaki's default; defaulting to the noun did worse). Words
    in no dictionary are split into two known ones, else spelled out. `node front-end/chat/g2p-check.mjs` compares it
    with misaki on the training data's own clips: phoneme accuracy 99.61% (held out) and 99.21% (training), with 92.0%
    and 86.7% of clips exactly the same; most differences are stress on "that", "in" and noun/verb pairs, and
    brackets.
  - *In the page*: `student-voice-worker.js` loads `voice.bin` and the lexicon from `models/voice.json`'s `student`
    folder (`scripts/fetch_voice.py` copies `runs/voice/web` there, named by its contents), says each sentence and
    `voice.js` plays it through the page's audio, the next made while one plays; if it fails to load, the device's
    voice speaks instead.
  - *The talk screen* (`front-end/chat/talk-screen.js`): Talk opens it over the chat. The site's duck, big, in rings
    that swell with the microphone while you talk and with the voice's loudness (an AnalyserNode on what it plays)
    while it speaks, its beak opening with it; wide eyes while hearing, a squint while thinking. Under it the state,
    the last thing heard and the sentence being said, and End (or Escape). Tapping the duck while it speaks stops the
    reply as talking over it would (`Voice.interrupt`).
  - *Memory* (Chromium, each worker on its own): the voice detector 148 MB on the ONNX runtime, the speech recogniser
    344 MB, the student voice 104 MB. Most of it is the runtime: each worker compiles its own copy of its WebAssembly
    (21.6 MB with WebGPU; the CPU-only build, 11 MB, saved 33 MB), and its memory options (no arena, no pattern
    planning) changed nothing. So the detector now runs in the voice's own WebAssembly (`Vad` in
    `front-end/chat/voice-wasm/`): Silero VAD v5's 16 kHz weights (`voice/vad_export.py`, `vad.bin`, 1.2 MB: a fixed
    STFT as a convolution, four convolutions, one LSTM step, a sigmoid), 31 MB for the worker, 0.35 ms a 32 ms frame;
    `node front-end/chat/vad-selftest.mjs` checks it against onnxruntime on recorded speech (within 7e-5, the same
    call on all 249 frames). `models/voice.json`'s `vad_wasm` names it; `vad` (the ONNX file) stays for pages loaded
    before.
  - *The speech recogniser in our WebAssembly too* (`front-end/chat/voice-wasm/stt.rs`, `hear-worker.js`): Moonshine
    tiny from Hugging Face's PyTorch weights (`voice/stt_export.py`, `stt.bin`, 27.8 MB, every matrix int8 with a scale
    per row; the int8 transcripts are the f32 ones on every test clip). Raw 16 kHz audio through three strided
    convolutions (the same int8 matrix product, reading runs of rows), 6 encoder layers with rotary positions on 32 of
    each head's 36 dimensions in interleaved pairs, then greedy decoding with cross-attention and a key/value cache,
    and SentencePiece pieces to text. `node front-end/chat/stt-selftest.mjs`: every clip's tokens exactly PyTorch's.
    The file streams straight into the module's memory. Chromium, the same 2.7 s question: +116 MB, loaded in 0.14 s,
    heard in 129 ms, against +360 MB, 1.05 s and 130 ms on the ONNX runtime. `voice.json`'s `stt_wasm` names it.
    So voice mode no longer loads the ONNX runtime at all (only `?voice=kokoro` does); with it loaded, a talk session's
    page held 410 MB where it held 684 MB that morning. Threaded too where the page is cross-origin isolated
    (`voice-wasm-mt.js` from `build-voice-wasm.sh`, up to three helpers through `chat-thread.js`): voice-wasm's `pool::par`
    shares out the matrix products by chunks of 32 output rows, the encoder's attention by head and GELU by chunks,
    with the chat's generation-tagged counter; attention's dot products are SIMD now. Chromium, the same text: a 2.7 s
    question 137 → 123 ms (SIMD) → 46 ms (3 helpers), 12.3 s of speech 756 → 715 → 239 ms. The student voice uses the
    same pool (at most 2 helpers, leaving 4 cores, since it speaks while the chat model may still be writing on the
    CPU): 15× → 44× real time with 3 helpers, the same audio (85 dB SNR against PyTorch); in a talk session the
    reply's first piece is ready 80 ms after it is written.
  - *Less memory still*: matrices that need no padding are read where they are in the file (`Reader::mat`), which
    then stays in memory, instead of being copied out of it (WebAssembly memory never shrinks, so the page held both):
    the recogniser's WebAssembly memory after a question about 62 → 34 MB, the voice's 30–46 → 27 MB. The detector and
    the recogniser share one worker and one instance (`hear-worker.js`, `Vad.within`), a worker less (about 30 MB):
    the detector's frames wait while a question is transcribed, tens of milliseconds, when nobody is talking over
    anything. Making room in WebAssembly memory can grow it, which detaches a buffer read before: `voice-tts.js` takes
    an address before reading `memory.buffer` (reading it first threw once the files were kept).
  - *Hopping in and out* (2026-10-31): Talk opens with a short spoken greeting, one of six at random ("What's on your
    mind?"), said as a reply of its own that the conversation doesn't keep; talking over it or tapping the duck stops
    it without touching the chat. Ending voice mode mid-reply used to let the sentences already made and waiting
    their turn play anyway (a cancel now starts a new `epoch`, and a sentence from an older one isn't played). The
    microphone is kept, muted, for 5 minutes after voice mode ends (or until the page is hidden), so opening it again
    doesn't ask again: Safari and Firefox ask each time it is taken anew. When the browser is going to ask
    (`navigator.permissions` says "prompt"), the talk screen says how to have it remember, in that browser's words
    ("Allow while visiting the site", "Remember this decision", Safari's Settings for This Website): no page can make
    that choice itself. The first piece of a spoken reply goes to the
    voice at the first comma after six words (`Sentences({ early })`), before its sentence ends, and the three-sentence
    limit counts whole sentences. Questions asked by voice keep their instruction in the conversation the model reads
    later (chat-worker.js `spokenTurns`), so the next turn reuses the session's keys and values. Measured (desktop CPU,
    two recorded questions): first word to first sound 2.0 s → 0.84 s and 1.7 s → 0.86 s. The second turn still read
    its 163 tokens afresh (2.5 s to the first word), because it went to the cooking package after the first went to
    the base model, and a package's part has its own keys and values; on the GPU that is about 0.2 s.
  - *Its own echo*: the device's voice plays through the system, whose echo cancellation removes it from the
    microphone, but most browsers don't cancel what a page plays itself, so the student voice kept interrupting itself.
    `EchoGate` (`voice-turns.js`) learns, while the voice is clearly playing, what share of it comes back in the
    microphone (against the loudest it played over the last quarter second, since the echo arrives late), and while
    it plays a frame counts as speech only if the microphone is 2.5 times louder than that echo explains. Simulated
    with the student voice's samples as the echo and a recorded question talked over it: echo alone gets through at
    most 2 frames in a row at 40% coupling and 4 at 150% (no echo cancellation; interrupting needs 8), and talking
    over it still interrupts. A margin of 2.0 let the 150% echo reach 8.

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

## Ideas for next steps
- Recover quality after pruning with a short fine-tune or distillation.
- Visualize the profile as a heatmap per layer.
- Try bigger models such as SmolLM2-1.7B or TinyLlama-1.1B, where there is more redundancy. Qwen2 models need q/k/v bias
  support added first.
