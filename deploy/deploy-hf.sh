#!/bin/sh
# A copy of the chat on Hugging Face (docs/serving.md, "On Hugging Face"): the chat page (and the code page its Run
# opens; no packages or About page, and no links to them) as a static Space, and the published data (the models, packages, router and packages.json) in a model repo, which the pages fetch from
# huggingface.co (its files answer any origin's CORS). Nothing there answers POST /route, so the pages pick packages
# on the device (the router's centroids come beside router.json), and the Space sends COOP and COEP (its README's
# custom_headers), so the model runs on several CPU threads (in Hugging Face's frame too, which passes isolation on).
# Static Spaces serve no folder's index.html (/code/ goes to huggingface.co/code), so the pages name files, not
# folders. The AWS site is untouched.
#
#   HF_SPACE=<user>/<space> HF_DATA=<user>/<model repo> sh deploy/deploy-hf.sh
#
# SITE (default runs/site) is the data, as for deploy-backend.sh: models/ goes up only as far as base.json and
# voice.json name it (the voice folders of before stay here). The pages are built from the working tree into
# runs/build/hf-space (front-end/dist is left alone), with the last upload's assets kept for pages opened before it.
# PARTS (default "data pages") picks one or both, as the two Release workflows do for the AWS site. Needs the hf CLI,
# signed in (hf auth login; runs/tts-venv312/bin/hf where none is on the PATH), and Node. SRC (default .) is the
# checkout the pages are built from.
set -eu
cd "$(dirname "$0")/.."
: "${HF_SPACE:?set HF_SPACE=<user>/<space>}"
: "${HF_DATA:?set HF_DATA=<user>/<model repo>}"
SITE=${SITE:-runs/site}
HF=${HF:-$(command -v hf || echo runs/tts-venv312/bin/hf)}
DATA_URL="https://huggingface.co/$HF_DATA/resolve/main"
"$HF" auth whoami > /dev/null || { echo "Not signed in to Hugging Face: run $HF auth login" >&2; exit 1; }
PARTS=${PARTS:-data pages}
has() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
SRC=${SRC:-.}
MODELS=$(node -e 'const b = JSON.parse(require("fs").readFileSync(process.argv[1]));
  console.log([...new Set([b.model, ...(b.others ?? []).map((o) => o.model)])].map((m) => `  - ${m}`).join("\n"))' "$SITE/models/base.json")

# The data: a folder of what is published (copies by reflink where the file system has them, so nothing is
# written twice), then one upload (files the repo has already are skipped by their hashes).
if has data; then
DATA=runs/build/hf-data
rm -rf "$DATA"
mkdir -p "$DATA/models"
cp -R --reflink=auto "$SITE/packs" "$SITE/router" "$SITE/packages.json" "$DATA/"
node -e '
  const fs = require("fs"), path = require("path"), [, site] = process.argv;
  const base = JSON.parse(fs.readFileSync(path.join(site, "models/base.json")));
  const named = [base.path, base.mtp, ...(base.others ?? []).flatMap((o) => [o.path, o.mtp])];
  const voice = path.join(site, "models/voice.json");
  if (fs.existsSync(voice)) {
    const v = JSON.parse(fs.readFileSync(voice));
    named.push(v.tts, v.stt, v.vad, v.student, v.vad_wasm, v.stt_wasm);
  }
  // The top of each under models/: a file, or the folder a voice model is in.
  const tops = new Set(named.filter(Boolean).map((p) => p.split("/").slice(0, 2).join("/")));
  console.log([...tops, "models/base.json", ...(fs.existsSync(voice) ? ["models/voice.json"] : [])].join("\n"));' "$SITE" |
  while read -r p; do cp -R --reflink=auto "$SITE/$p" "$DATA/$p"; done
cat > "$DATA/README.md" << EOF
---
license: apache-2.0
base_model:
$MODELS
pipeline_tag: text-generation
tags:
  - webgpu
  - webassembly
  - browser
---

# tiny-ai's files

What the [tiny-ai chat](https://huggingface.co/spaces/$HF_SPACE) downloads and runs in your browser: Qwen3.5 at
4 bits in the chat's own format (\`models/\`), the packages it pulls in by subject (\`packs/\`), the router that picks
them (\`router/\`) and their scores (\`packages.json\`). They are files for that page, not for other libraries.

The models are Qwen's Qwen3.5 (Apache 2.0), changed by us: rounded to 4 bits, their vocabulary cut to the tokens
English and code use, and some of their weights edited. Also at [tiny-ai.duckii.dev](https://tiny-ai.duckii.dev).
EOF
"$HF" repos create "$HF_DATA" --type model --public --exist-ok > /dev/null
"$HF" upload "$HF_DATA" "$DATA" . --delete "*" --commit-message "${MESSAGE:-The site's published data}"
fi
if has pages; then

# The pages, built for that data. The last upload's assets stay (a page opened before it may still ask for them);
# anything else of it goes.
OUT=runs/build/hf-space
mkdir -p "$OUT"
node -e '
  const fs = require("fs"), path = require("path"), [, out] = process.argv;
  let keep = new Set();
  try { keep = new Set(JSON.parse(fs.readFileSync(path.join(out, "assets.json")))); } catch {}
  for (const e of fs.readdirSync(out, { recursive: true, withFileTypes: true }))
    if (e.isFile() && !keep.has(path.relative(out, path.join(e.parentPath, e.name)))) fs.rmSync(path.join(e.parentPath, e.name));' "$OUT"
[ -d "$SRC/front-end/node_modules" ] || (cd "$SRC/front-end" && ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci --no-audit --no-fund > /dev/null)
NEW=$PWD/runs/build/hf-space-new
(cd "$SRC/front-end" && SITE_DATA="$DATA_URL" SITE_ROUTER=device SITE_PAGES=chat,code npx vite build --outDir "$NEW" > /dev/null)
cp -R "$NEW/." "$OUT/"
rm -rf "$NEW"
# The Space opens index.html: the chat, whose <base href="/chat/"> makes its links work from there.
cp "$OUT/chat/chat.html" "$OUT/index.html"
cat > "$OUT/README.md" << EOF
---
title: tiny-ai
emoji: 🦆
colorFrom: yellow
colorTo: blue
sdk: static
app_file: index.html
fullWidth: true
header: mini
short_description: Browser-only Qwen3.5 chat with on-device LoRA routing
tags:
  - lora
  - on-device
  - webgpu
  - webassembly
  - qwen3.5
models:
$MODELS
  - $HF_DATA
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

A chat model that runs entirely in your browser, on your GPU (WebGPU) or CPU (WebAssembly). Nothing you type
leaves your device: there is no server behind this page, only files to download.

## LoRA packages, routed on the device

The base model is Qwen3.5-0.8B at 4 bits (364 MB). For each question, a small embedding model in the page (4 MB)
reads the conversation, and a router (a classifier, with each subject's centroids saying whether it is close enough)
picks a LoRA package to answer with, or none. There are 16, each rank 2 on every matrix and 0.8 MB at 4 bits,
trained on a larger model's answers: law, money, cooking, travel, gardening, DIY, fitness, pets, cars, parenting,
tech, writing, small talk, HTML, CSS and JavaScript. Pasted code goes to its own language's package. A package is
downloaded the first time a question needs it and kept, and the router's line under each reply shows what it chose
and why.

## Also

- **Think**: it can reason before answering (Auto, On or Off in the settings).
- **Bigger models**: Qwen3.5-2B and 4B in the settings (they answer without packages).
- **Long conversations**: up to 64K tokens.
- **Voice mode**: talk to it and it answers out loud, all on the device (Silero VAD, Moonshine tiny for speech, its
  own voice distilled from Kokoro). It answers ahead while you speak, and you can talk over it.
- **Documents**: ask for a letter, CV, report, invoice, spreadsheet, slides or PDF and get a Word, Excel, PowerPoint
  or PDF file made in the page, with themes, pictures and follow-up changes ("make it blue", "now as slides").
- **Pictures**: "draw a cat" gets a drawing in SVG.
- **Code**: Run under a reply's HTML, CSS and JavaScript opens the page it makes beside the chat, with its console,
  and Fix sends the errors back.
- **Tools**: the time anywhere, your device, a calculator with unit conversion, timers, dice, coins and random picks.
- **Kept in your browser** after the first download, so later visits start in seconds.

Its files are in [$HF_DATA](https://huggingface.co/$HF_DATA); also at [tiny-ai.duckii.dev](https://tiny-ai.duckii.dev).
EOF
"$HF" repos create "$HF_SPACE" --type space --sdk static --public --exist-ok > /dev/null
"$HF" upload "$HF_SPACE" "$OUT" . --repo-type space --delete "*" --commit-message "${MESSAGE:-The site's pages}"
echo "Space at https://huggingface.co/spaces/$HF_SPACE (data from $DATA_URL)"
fi
