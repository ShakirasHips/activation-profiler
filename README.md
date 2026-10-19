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
  showing which neurons light up. Try it at **[tiny-ai.duckii.dev](https://tiny-ai.duckii.dev/)**.

Built in Rust with [Candle](https://github.com/huggingface/candle); the web page is plain JavaScript with a small
WebAssembly kernel.

## Quick start

```sh
cargo build --release                      # CUDA by default; CPU only: --no-default-features
./target/release/activation-profiler --help
./target/release/activation-profiler gui --gpu
```
