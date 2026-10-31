# The browser pages

Plain JavaScript with no framework; the sources run as they are. The one library is voice mode's
(transformers.js with its ONNX runtime, and phonemizer for the Kokoro test voice), imported from `node_modules/` by
relative path and loaded only when voice is turned on. For the site, Vite bundles them
(`vite.config.mjs`: `npm ci && npm run build` here → `dist/`), with everything the pages load in `dist/assets/`
under names from its contents, so browsers keep those for good and check only the pages. The models run in WebAssembly SIMD
(compiled from Rust in `guesser/guesser-wasm/`, falling back to plain JavaScript) or with WebGPU. Paths below are
relative to this folder; the commands run from the repository's root.

## What every page shares

The site looks like a console: near-black with one green accent (a warm "paper" version in light mode), all in
Geist Mono, hairline boxes with their label on the top border. Each page links these by absolute path, so they are
served from the site's root, and keeps only its own layout in its `<style>`.

| File | What it is |
|---|---|
| `site.css` | The colours (dark, and light from the device's setting or the theme button), the font, the top bar, boxes (`.box` with `data-label`), buttons, chips, checkboxes, switches, sliders, meters, tables. |
| `site.js` | The top bar's theme button (auto → light → dark, kept in the browser); each page's `<head>` applies a kept choice before it draws. It also registers the service worker. |
| `sw.js`, `manifest.webmanifest` | The service worker, which keeps the pages and their assets so the chat opens offline, and the manifest that lets browsers install the chat as an app (see docs/chat.md, "Offline and installing"). |
| `icon-192.png`, `icon-512.png`, `icon-maskable-512.png` | The manifest's icons: `favicon.svg` drawn by Chromium at 192 and 512 px, and for masks (which crop to a circle or squircle) its letters at 70% on a full square of its background. |
| `fonts/` | Geist Mono, latin, 400 and 600 (SIL Open Font License, `OFL.txt`). |
| `favicon.svg`, `og.png` | The tab icon (the ASCII duck's face, `<(o)`, in the light theme's colours with an orange beak) and the link preview. `og/icon.py` traces the letters out of Geist Mono into paths, so the icon needs no font, and writes `favicon.svg` and `og/icon.svg` (`python3 -I front-end/og/icon.py`, with `fonttools` and `brotli` installed). `og/og.html` is the preview's source: screenshot it at 1200 × 630 (the command is in the file). |
| `favicon.ico`, `apple-touch-icon.png` | The duck for browsers and phones that ask for these names whatever the page says: `rsvg-convert -w 180 -h 180 og/icon.svg -o apple-touch-icon.png` (square: iOS rounds it), and `favicon.svg` at 16, 32 and 48 px (`rsvg-convert -w 16 -h 16 favicon.svg -o 16.png`, …) joined with `magick 16.png 32.png 48.png favicon.ico`. |
| `robots.txt`, `sitemap.xml` | For crawlers: everything may be read, and the four pages. |
| `guesser/head-duck.js` | The header duck on every page (with its own styles). |
| `about/index.html` | The About page (`/about/`): what the site is, how a question travels, privacy, results. |
| `404.html` | What CloudFront answers for any address with nothing behind it (with a 404), so its links are absolute. |

## `guesser/`: the next-word guesser's model

A tiny student (from `activation-profiler tiny`) suggesting the next word as you type. Its page
(tiny-ai.duckii.dev/guesser/) was taken down on 2026-10-28 (the address redirects to the chat; the page is in git
history before then); the model code stays, since the chat runs on it, and so do the students and checks.

| File | What it is |
|---|---|
| `guesser.js` | The guesser: the teacher's BPE tokenizer, the student (int8, KV cache) and the word search. The chat uses its file reader and tokenizer too. |
| `guesser-wasm/`, `guesser-wasm.js` | The model's forward pass in Rust and its compiled form (`sh front-end/guesser/build-wasm.sh` rebuilds it; needs `rustup target add wasm32-unknown-unknown`). The chat runs the same module. |
| `guesser-gpu.js` | The model on the GPU (WebGPU compute shaders). |
| `guesser.bin`, `guesser-l14.bin`, `guesser-h256.bin` | The students (piccolo-1, -2 and -3.1) and their tokenizer tables, written by `web-export`. |
| `trigram.bin`, `trigram.js`, `results*.json` | A word trigram of the same size, and each model's scores. |
| `selftest.json`, `selftest.mjs` | Cases from the Rust implementation, and the check against them. |
| `compare.mjs` | Compares the guesser and trigram with published JavaScript word predictors by simulated typing (see the file). |

```sh
# Export a student (and compare its next-word accuracy at f32 and int8):
./target/release/activation-profiler web-export --student runs/tiny/tiny-5mb/alpha-1 --eval data/general_eval.txt
# Check the JavaScript against the Rust model (needs Node):
node front-end/guesser/selftest.mjs
```

A student trained with hashed embeddings (`tiny --students 1:hash`) ships only the rows its embedding table is
computed from, plus each token's spelling; `guesser.js` works the table out when it loads.

## `chat/`: the browser chat

A chat with SmolLM2-360M-Instruct at 4 bits in the guesser's WebAssembly, adding the domain packages the router
picks for each question. It runs from the package server (`activation-profiler serve`, then
http://localhost:8787/), which serves it with its model, packages and router; see docs/chat.md.

| File | What it is |
|---|---|
| `chat.html`, `chat-app.js` | The page. Its `<base href="/chat/">` lets it be served at / as well (CloudFront's default root object). A sent question goes to the top of the window and the reply is written into space kept under it, so nothing on screen moves while it is written (`tests/e2e/chat.spec.mjs` checks every frame). Conversations are kept in the browser's `localStorage` (**Chats** lists them, newest first, at most 50), and each reply's line says how full the context is. The last reply has **Retry** and **Edit**, and the router's line a choice of package. |
| `chat-worker.js` | Runs the model off the page's thread; downloads the model and packages and keeps them in the Cache API. |
| `chat-model.js` | The model (`ChatModel`) and a conversation over a mix of packages (`ChatSession`). |
| `dry.js` | The repetition guard: a token that would continue a run the reply has already written loses probability, more the longer the run (DRY, at llama.cpp's settings). |
| `route-local.js` | The router's scoring on the device (router-core's, in JavaScript), for **On device** and for when the server can't be reached. |
| `chat-gpu.js` | The model on the GPU (the guesser's WebGPU kernels plus a package's LoRA update), used when the GPU switch is on; it falls back to the CPU where WebGPU fails. |
| `followups.js` | The follow-up questions under a reply: the request the worker adds to the conversation after answering (with the same packages), and the reading of the model's answer into at most three questions. The **Follow-ups** switch turns them off. |
| `duck.js`, `md.js` | The duck scenes under a reply as it is written, and the Markdown renderer for replies. |
| `voice.js`, `voice-turns.js`, `speech-text.js` | Voice mode (the **Talk** button): the microphone, turn-taking from the voice detector's chances (starting, finishing, talking over a reply), and the reply said a sentence at a time as it is written, Markdown dropped. Spoken replies stop after three sentences. The speaker is the student voice where the server has one (below), else the device's own voices (on-device ones only, `?voice=device`); `?voice=kokoro` tries Kokoro, about real time on a fast desktop CPU. |
| `hear-worker.js`, `voice-worker.js`, `mic-worklet.js` | Silero VAD and Moonshine tiny (speech to text) in the voice's own WebAssembly (`voice-tts.js`'s `Vad` and `Stt`; `node vad-selftest.mjs` and `node stt-selftest.mjs` check them against onnxruntime and PyTorch), and Kokoro-82M on the ONNX runtime for `?voice=kokoro`, in workers; the microphone brought down to 16 kHz. The models are the site's own (`models/voice.json`, from `scripts/fetch_voice.py`). |
| `talk-screen.js` | The talk screen voice mode opens over the chat: the duck, its rings and beak following the microphone and the voice, the state, captions, and End. |
| `student-voice-worker.js`, `g2p.js`, `voice-tts.js`, `voice-wasm/` | The student voice (distilled from Kokoro, 14 MB): text to Kokoro's phonemes (misaki's G2P ported, with its dictionaries in `lexicon.txt.gz`), then a Rust/WebAssembly runner from phonemes to 24 kHz audio, about 16 times faster than real time on one thread. `sh build-voice-wasm.sh` rebuilds `voice-wasm.js`; `node voice-selftest.mjs` checks it against PyTorch and `node g2p-check.mjs` the phonemes against misaki. |
| `chat-route.js` | Embeds the user turns on the device with `../embedder/` and builds the request for the server's `POST /route`: only vectors, never the text. |
| `chat-selftest.mjs` | Checks the chat's model against Rust's (`activation-profiler chat-export` writes the cases); `--gpu <node_modules>` runs it on the GPU with Dawn's Node package (`npm install --prefix <dir> webgpu`). |

```sh
node front-end/chat/chat-selftest.mjs
```

## `packages/`: the packages page

`index.html` and `packages.js`, at `/packages/`, linked from every page's top bar. It
lists every published package from the server's `packages.json` (written by `activation-profiler pack-publish`):
its size and training, and how it scores against the base model alone, on the judge's ratings, perplexity on
held-out answers and, where a subject fits, MMLU. A box routes a question
as the chat does: embedded in the page with `../embedder/`, only its vectors sent to `POST /route`, and every
domain's score drawn against the cut-off.

## `embedder/`: the router's embedding model

`model.bin` is potion-base-8M (Model2Vec, a static embedding model) at 4 bits, and `embedder.js` reads it and
embeds text, with a BERT tokenizer that matches Hugging Face's exactly. The chat embeds the conversation with it;
the profiler's router reads the same file (`route-build`), and `pack-publish` publishes a copy named by its
contents. `pack-model.mjs` packs a Model2Vec model into that file.

## `tests/`: the front-end tests

Run in GitHub Actions on every push and first in every release (`.github/workflows/test.yml`); a release
deploys only if they pass.

- `unit/`: Node's own test runner on the pages' modules: the Markdown renderer, the follow-up reading, the router
  request (with the real embedder), and the ducks (every frame the same size, the right-facing duck the left-facing
  one mirrored, the 404 page's the same as the chat's).
- `e2e/`: Playwright in Chromium, at desktop and phone width. `serve.mjs` serves `front-end/` as CloudFront does,
  with recorded data from `fixtures/` (packages.json, router.json, a `POST /route` answer). The chat runs with
  `e2e/fake-worker.js` in place of its model, so its tests check the page: the router line, the Markdown reply,
  the follow-up questions, the switches. `pages.spec.mjs` checks the top bar, the theme button, the 404 page and the
  packages page.
- `e2e/visual.spec.mjs`: a screenshot of every page in both themes, compared with the saved ones. Those in
  `__screenshots__/ci/` are the CI runner's; a local run compares with its own in `__screenshots__/local/`
  (not in git), since fonts are drawn a little differently on each machine. After a deliberate change to how a
  page looks, run the Test workflow by hand with **Update screenshots** ticked, and commit its `screenshots`
  artifact into `__screenshots__/ci/`.

```sh
cd front-end/tests && npm ci && npx playwright install chromium
npm run unit                              # the unit tests
npx playwright test --update-snapshots    # once, to make this machine's screenshots
npx playwright test                       # the browser tests and screenshots
```

## `viewer/`

`template.html`, the profile report's page, which `activation-profiler report` fills in.
