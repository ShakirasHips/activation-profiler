# Next-word guesser in the browser

A tiny student (from `activation-profiler tiny`) suggesting the next word as you type, entirely in the page:
JavaScript, with the model in WebAssembly SIMD (compiled from Rust, falling back to plain JavaScript). No libraries
or framework; the sources run as they are, and `build.mjs` only renames files for caching.

| File | What it is |
|---|---|
| `index.html` | The page: a suggestion bar over a text box. |
| `app.js`, `view.js` | The page's script, and its model view (which neurons light up). |
| `worker.js` | Runs the guesser off the page's thread. |
| `guesser.js` | The guesser: the teacher's BPE tokenizer, the student (int8, KV cache) and the word search. |
| `guesser-wasm/`, `guesser-wasm.js` | The model's forward pass in Rust and its compiled form (`sh build-wasm.sh` rebuilds it; needs `rustup target add wasm32-unknown-unknown`). |
| `guesser-gpu.js` | The model on the GPU (WebGPU compute shaders), loaded when the page's GPU switch is on. |
| `guesser.bin`, `guesser-l14.bin`, `guesser-h256.bin` | The students (piccolo-1, -2 and -3.1) and their tokenizer tables, written by `web-export`. |
| `trigram.bin`, `trigram.js`, `results*.json` | A word trigram of the same size, shown next to the model when comparing, and each model's scores. |
| `selftest.json`, `selftest.mjs` | Cases from the Rust implementation, and the check against them. Not needed to serve the page. |
| `build.mjs` | Writes the site into `dist/` with every file but `index.html` named by a hash of its contents, and the references rewritten, so browsers can keep files for good. `deploy/deploy.sh` runs it. |
| `compare.mjs` | Compares the guesser and trigram with published JavaScript word predictors by simulated typing (see the file). |
| `chat.html`, `chat-app.js`, `chat-worker.js`, `chat-model.js` | A separate page: a chat with SmolLM2-360M-Instruct at 4 bits in the same WebAssembly, adding the domain packages a question's router picks. It runs from the package server (`node cloud/serve.mjs`, then http://localhost:8787/), which serves its model, packages and router; see CLAUDE.md's "Browser chat". |
| `chat-gpu.js` | The chat's model on the GPU (the guesser's WebGPU kernels plus a package's LoRA update), used when the chat page's GPU switch is on; it falls back to the CPU where WebGPU fails. |
| `chat-selftest.mjs` | Checks the chat's model against Rust's (`activation-profiler chat-export` writes the cases); `--gpu <node_modules>` runs it on the GPU with Dawn's Node package (`npm install --prefix <dir> webgpu`). |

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

To put it on a website, run `node web/build.mjs` and copy `web/dist/`. Serve `index.html` so browsers check it on
every load (`Cache-Control: no-cache`) and the rest to be kept for good (`max-age=31536000, immutable`): a file
that changes gets a new name. The `.bin` files are 5 MB each; serve them compressed if you can. Builds of the same
sources give the same files.
