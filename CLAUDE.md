# activation-profiler: working notes

The full reference for this project: every command, how each method works, and results so far. README.md is the
short public description.

Run text through an LLM with [Candle](https://github.com/huggingface/candle), record how much every FFN neuron,
attention head and layer contributes, then prune the weakest parts and measure the damage.

Works with Llama-architecture models (SmolLM2, Llama, TinyLlama, …). Default: `HuggingFaceTB/SmolLM2-135M`.

## Usage

```sh
cargo build --release
B=./target/release/activation-profiler

# 1. Profile on calibration text for your task -> profile.json
$B profile --data data/code_calib.txt --out code.json --max-windows 40

# 2. Prune using the profile and compare perplexity on *different* text
$B ablate --profile code.json --eval data/code_eval.txt --ffn-prune 0.4
$B ablate --profile code.json --eval data/code_eval.txt --head-prune 40
$B ablate --profile code.json --eval data/code_eval.txt --drop-auto 4      # or --drop-layers 13,14
$B ablate --profile code.json --eval data/code_eval.txt --ffn-prune 0.4 --random   # control
```

```sh
# 3. Interactive heatmap of one or more profiles -> report.html (open in a browser)
$B report prose.json code.json --out report.html
```

```sh
# 4. Desktop explorer: layer stack, raw weight matrices, and how units connect through the weights
$B gui code.json prose.json
$B gui --gpu                                          # no profiles: opens --model (default SmolLM2-135M)
$B gui --gpu --model HuggingFaceTB/SmolLM2-360M      # any Llama-architecture model on Hugging Face
```

The GUI's sidebar has a model picker: choose a model from the list (the SmolLM2 and TinyLlama families, base and
chat-tuned) or type any Hugging Face id, and press **Load**. It downloads the model the first time, reuses saved
profiles for it from this folder, or profiles it on a text file in `data/` and saves `<model>-<data>.json` for
next time. Only Llama-architecture models (`model_type: "llama"`) are supported; others are refused with a message.

```sh
# 5. Add new layers and train only them on your text (original weights stay frozen) -> added.safetensors
$B train --gpu --data data/code_calib.txt --eval data/code_eval.txt --add 2     # or --after 9,19
$B gui code.json --gpu --added added.safetensors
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
    --init tiny-l14/alpha-1-hash-L14 --students 1:hash --steps 50000 --lr 7e-4 --out tiny-l14-100k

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
  ignored. The students listed must match it (`hash` must, and `L`/`x`/`s` if given), and word heads can't be
  continued yet. The student is checked as loaded before training and kept unless a check beats it, so a
  continuation can't save anything worse. The learning-rate schedule (5% warm-up, cosine decay to a tenth) starts
  again, and Adam's averages start fresh, so pass about a third of the first run's `--lr`. The teacher writes a
  fresh buffer as usual.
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
  places (default 1,000) in the first half: the best top-3, then top-1, then perplexity, since perplexity and
  word accuracy can disagree. `--select-words 0` chooses by perplexity alone. Each check costs about 25 s per
  student on an RTX 4090. Perplexity and next-token top-1/top-3 are over the student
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
running twice made it twice as slow (second half of `general_eval.txt`, `web/compare.mjs` for keystrokes):

| Student | Size | Keystrokes saved | Word top-1 / top-3 (int8) | ms/suggestion (Node) |
|---|---|---|---|---|
| deployed (10 layers, stored table) | 5.3 MB | **49.4%** | **25.8% / 37.3%** | **26.5** |
| `1:hash:L14:x2` | 5.5 MB | 48.6% | 24.7% / 36.2% | 50.9 |

So the GUI's Tiny tab now trains `1:hash:L14` (no repeat) for 50,000 steps into `tiny-l14/`.

That run (`tiny-l14/alpha-1-hash-L14`) came out level with the deployed student. Continued for another 50,000
steps at lr 7e-4 (`tiny-l14-v2/alpha-1-hash-L14`), its held-out perplexity first rose from 62 to 64 while the
learning rate was high, but the finished student is ahead on every score, if narrowly (second half of
`general_eval.txt`; typing from `web/compare.mjs`, ms from `selftest.mjs`):

| Student | Size | Keystrokes saved | Typing top-1 / top-3 | Word top-1 / top-3 (int8) | ms/keystroke (Node) |
|---|---|---|---|---|---|
| deployed (10 layers, stored table) | 5.3 MB | 49.4% | 22.2% / 34.0% | 25.8% / 37.3% | **19** |
| `1:hash:L14`, 50,000 steps | 5.5 MB | 49.0% | 21.8% / 34.0% | 25.2% / 37.9% | - |
| `1:hash:L14`, 100,000 steps | 5.5 MB | **49.9%** | **22.9% / 35.7%** | 25.3% / **38.3%** | 27 |

The page has both, chosen from a **Model** menu, with a benchmark table and a section on how they differ:
**piccolo-2** (the default) is `guesser-l14.bin` with `results-l14.json` (the 100,000-step student, from
`web-export --out` into a copy of `web/`), and **piccolo-1** is `guesser.bin`, the first deployed one, whose
`selftest.json` and `trigram.bin` stay. piccolo-2 takes 240 ms to load against 15, since the page works out its
token table.

## Browser guesser and deployment

`web-export` packs a student (int8 weights and tokenizer tables) into `web/guesser.bin` and writes
`web/selftest.json`; `node web/selftest.mjs` checks the JavaScript in `web/` against the Rust model (tokenizer,
logits, suggestions, greedy writing). `web/README.md` describes the page; `sh web/build-matvec.sh` rebuilds the
WebAssembly kernel. `deploy/` (local only, not in git) puts the page on S3 + CloudFront at tiny-ai.duckii.dev:
`sh deploy/deploy.sh`, or `--delete` to remove it. `scripts/` rebuilds the downloaded training text.

A student with hashed embeddings is packed with only the rows its table is computed from and each token's
spelling; `guesser.js` works the table out when the page loads (in f32, in the same order as Rust, then at int8),
so the self-test still matches bit for bit. The hashed 0.62M student with a 16,384-token vocabulary is a 1.36 MB
`guesser.bin` (0.69 MB of model, 0.67 MB of tokenizer tables) and loads in about 0.2 s.

`web-export` also writes `web/trigram.bin`, a word trigram as big as the student (from `--trigram-text`), which the
page can show next to the model's suggestions, with both scores from `web/results.json`.

`node web/compare.mjs <node_modules>` compares the page's guesser and trigram with two published JavaScript word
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

## Tests

`cargo test --release` runs the unit tests on a tiny random model (no download needed). They check that cached
generation matches the full forward pass, that an exported model gives the same outputs as the masked one and
survives a save/load round trip, that an addressable stream reading only slot 0 is the plain model, that a
continued student starts exactly where the saved one ended, and that the KL, top-1 and task metrics behave as
expected.

## Ideas for next steps
- Recover quality after pruning with a short fine-tune or distillation.
- Visualize the profile as a heatmap per layer.
- Try bigger models such as SmolLM2-1.7B or TinyLlama-1.1B, where there is more redundancy. Qwen2 models need q/k/v bias
  support added first.
