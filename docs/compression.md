# Profiling, compressing and the GUI

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

## The commands in detail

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

`QUANT=q8` before a command keeps a model's layer matrices at 8 bits on the GPU (`model::proj`, 2026-10-31): Q8_0,
blocks of 32 weights with an f16 scale (8.5 bits a weight), multiplied by candle's quantized kernels (llama.cpp's
MMVQ and MMQ, which read bf16 input and give f32, cast back). Each matrix is read at bf16, quantized on the CPU and
uploaded, and the GPU pool is trimmed after loading. The embedding and output layer stay bf16. It is for commands
that only run a model, such as the teacher (`pack-distill`), `judge`, `pack-judge` and `yes-no`: reading a layer's
weights panics, so anything that exports, edits or trains them can't use it. An 8B model's layers take 7.4 GB
instead of 13.9. Qwen3-8B writing with thinking (up to 4,096 tokens a reply, 2,400-token prompts) ran out of the
RTX 4090's 24 GB at batch 8; at 8 bits it peaks at 20.2 GB, and 16 such replies took 126 s at batch 8 against 651 s
at bf16 and batch 2 (where two didn't finish). Perplexity barely moves: SmolLM2-360M-Instruct on 200 of the
teacher's law conversations 4.426 → 4.435, with the law package 4.346 → 4.354.

## What gets measured

| Unit | Score |
|---|---|
| FFN neuron | RMS of its activation (input to `down_proj`) × L2 norm of its `down_proj` column, as in Wanda |
| Attention head | RMS of the head's output × norm of its `o_proj` slice, ranked relative to its layer's mean |
| Layer | Block Influence: mean of `1 - cos(h_in, h_out)` over tokens, as in ShortGPT |

Pruning is done with masks (multiplying by zero), so it measures quality loss only. To get a model that is
actually smaller, use `search --export` (under "The commands in detail" above).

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
