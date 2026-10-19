# Next-word guesser in the browser

A tiny student (from `activation-profiler tiny`) suggesting the next word as you type, entirely in the page:
plain JavaScript, with WebAssembly SIMD kernels for the matrix products and attention. No libraries, no build step.

| File | What it is |
|---|---|
| `index.html` | The page: a suggestion bar over a text box. |
| `worker.js` | Runs the guesser off the page's thread. |
| `guesser.js` | The guesser: the teacher's BPE tokenizer, the student (int8, KV cache) and the word search. |
| `matvec.c`, `matvec-wasm.js` | The SIMD kernels and their compiled form (`sh build-matvec.sh` rebuilds it). |
| `guesser.bin` | The student at int8 and its tokenizer tables, written by `web-export`. |
| `trigram.bin`, `trigram.js`, `results.json` | A word trigram of the same size, shown next to the model when comparing, and both models' scores. |
| `selftest.json`, `selftest.mjs` | Cases from the Rust implementation, and the check against them. Not needed to serve the page. |
| `compare.mjs` | Compares the guesser and trigram with published JavaScript word predictors by simulated typing (see the file). |

## Use

```sh
# Export a student (and compare its next-word accuracy at f32 and int8):
./target/release/activation-profiler web-export --student tiny-5mb/alpha-1 --eval data/general_eval.txt
# Check the JavaScript against the Rust model (needs Node):
node web/selftest.mjs
# Serve it (pages can't load files from file:// URLs) and open http://localhost:8000:
python3 -m http.server -d web 8000
```

A student trained with hashed embeddings (`tiny --students 1:hash`) ships only the rows its embedding table is
computed from, plus each token's spelling; `guesser.js` works the table out when it loads.

To put it on a website, copy `index.html`, `worker.js`, `guesser.js`, `matvec-wasm.js` and `guesser.bin`
(5.3 MB; serve it compressed if you can).
