# activation-profiler

```
      __
    <(o )___
     ( ._> /
      `---'
```

A toolkit for looking inside small language models and making them smaller.

- **See what fires.** Run text through a Llama-style model (SmolLM2, TinyLlama, Llama 3) and measure how much every
  neuron, attention head and layer contributes, then explore it in a desktop app.
- **Shrink models.** Prune, merge and compress the parts that matter least, heal the result, and measure what it
  costs in quality and speed.
- **Distill tiny models.** Train a next-word predictor of 5 MB or less from a big teacher model, which writes the
  training text itself.
- **Run it in the browser.** The tiny model runs entirely in a web page, suggesting your next word as you type and
  showing which neurons light up. Try it at **[tiny-ai.duckii.dev/guesser/](https://tiny-ai.duckii.dev/guesser/)**;
  the site's front page is the browser chat.

Built in Rust with [Candle](https://github.com/huggingface/candle); the web page is plain JavaScript with the model
in WebAssembly (compiled from Rust).

## Quick start

```sh
cargo build --release                      # CUDA by default; CPU only: --no-default-features
./target/release/activation-profiler --help
./target/release/activation-profiler gui --gpu
```

The Rust code is in `back-end/` (the tool, and the domain-package router), the browser pages are in `front-end/`,
and everything the tools write goes to `runs/`.

## Results

### A 5 MB next-word guesser

Distilled from SmolLM2-1.7B: 10 layers, hidden size 160, 4.7M parameters, 4.9 MB at int8. Next-word accuracy on
1,000 places in held-out general English text, against the teacher and a word trigram model of the same size.

| Model | Params | Size | Perplexity | Token top-1 | Token top-3 | Word top-1 | Word top-3 | ms/token (CPU) |
|---|---|---|---|---|---|---|---|---|
| teacher (SmolLM2-1.7B) | 1711M | 3423 MB | - | - | - | 46.5% | 63.8% | - |
| trigram (same size) | - | 4876 KB | - | - | - | 17.0% | 25.7% | - |
| **student, distilled** | 4.73M | 4876 KB | 51.76 | 30.9% | 46.8% | **25.5%** | **37.0%** | 0.57 |

At int8 in the browser it scores 25.8% / 37.3%: quantizing costs nothing measurable.

### Distillation vs plain training (0.6 MB student)

Distilled from SmolLM2-135M on 1.53M tokens: 0.62M params, 670 KB at int8.

| Variant | Params | Size | Perplexity | Token top-1 | Token top-3 | Word top-1 | Word top-3 | ms/token (CPU) |
|---|---|---|---|---|---|---|---|---|
| teacher (SmolLM2-135M) | 134.5M | 269 MB | - | - | - | 34.1% | 49.8% | - |
| trigram (same size) | - | 670 KB | - | - | - | 14.6% | 23.0% | - |
| student, plain CE | 0.62M | 670 KB | 195.3 | 14.9% | 27.2% | 14.6% | 24.4% | 0.09 |
| student, distill 0.5 + CE 0.5 | 0.62M | 670 KB | 135.6 | 17.2% | 30.7% | 15.7% | 24.8% | 0.09 |
| student, distill only | 0.62M | 670 KB | **113.2** | **18.5%** | **33.1%** | **16.6%** | **26.2%** | 0.09 |

### What gets measured

| Unit | Score |
|---|---|
| FFN neuron | RMS of its activation (input to `down_proj`) × L2 norm of its `down_proj` column, as in Wanda |
| Attention head | RMS of the head's output × norm of its `o_proj` slice, ranked relative to its layer's mean |
| Layer | Block Influence: mean of `1 - cos(h_in, h_out)` over tokens, as in ShortGPT |

### Pruning SmolLM2-135M

Profile-guided vs random selection (prose profile, prose eval, baseline perplexity 18.9), as the change in perplexity:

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

Pruning by what a task actually uses specializes the model: a code profile protects code and costs prose far more.
