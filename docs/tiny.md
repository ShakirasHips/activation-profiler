# The tiny next-word predictor and the browser guesser

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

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
page is in git history before then. The Release front-end workflow puts the pages online (`deploy/deploy-frontend.sh`, in docs/serving.md).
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
