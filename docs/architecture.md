# Architecture

How the deployed parts fit together: the AWS infrastructure, the one backend service (the router), and how
packages get from training to users. The files in `docs/` have the details behind each box. `deploy/` holds the templates and
scripts named here.

Keep this up to date: change it in the same commit as anything that adds, removes or rewires a service, a bucket,
an endpoint or a deploy step.

## Infrastructure

One CloudFormation stack in ap-southeast-2 serves the whole site at tiny-ai.duckii.dev, with its certificate in a
second stack in us-east-1, where CloudFront needs it. The chat is at `/` and the packages page at `/packages/`,
with an About page at `/about/` and the code page at `/code/` (opened beside the chat, or over it on a phone, from the
chat; not linked in the bar), and each has the same bar at the top, in the same place, linking the first three and the
same stylesheet, script, font and icon from the site's root (`front-end/site.css`, `site.js`, `fonts/`). Any address
with nothing behind it gets `404.html` with a 404 (the distribution's error responses, for S3's 403 and 404). The next-word guesser page
(`/guesser/`) was taken down on 2026-10-28; the distribution's function redirects its address to the chat (301). The account has a $100/month cost budget with email alerts.

```mermaid
flowchart LR
  subgraph device["User's device"]
    page["Chat page<br/>front-end/chat/"]
    pkpage["Packages page<br/>front-end/packages/"]
    codepage["Code page, beside the chat<br/>or over it on a phone<br/>front-end/code/<br/>reply's code via localStorage,<br/>run in a sandboxed frame"]
    page --> codepage
    pkpage --> embed
    worker["Worker<br/>chat-worker.js"]
    embed["Embedder<br/>front-end/embedder/"]
    llm["SmolLM2-360M, 4-bit<br/>WebAssembly or WebGPU"]
    cache[("Cache API<br/>model, packages, embedder,<br/>router (On device)")]
    sw["Service worker<br/>sw.js: pages kept for offline"]
    page <--> sw
    page <--> worker
    worker --> embed
    worker --> llm
    worker <--> cache
    voice["Voice mode (Talk)<br/>voice.js: mic, turn-taking"]
    vworkers["hear-worker.js (Silero and Moonshine),<br/>student-voice-worker.js (the voice): Rust WebAssembly<br/>voice-worker.js (Kokoro, to try): ONNX runtime"]
    page <--> voice
    voice <--> vworkers
  end

  subgraph packs["Stack packs-router (deploy/packs.yaml, deploy-backend.sh)"]
    dns["Route 53<br/>tiny-ai.duckii.dev"]
    cf1["CloudFront<br/>+ folder-index function"]
    fn["Lambda router, Rust<br/>router-server's axum app via lambda_http<br/>provided.al2023 arm64, max 10 at once<br/>router files inside its zip"]
    furl["Function URL"]
    s3a[("S3 bucket<br/>chat/ packages/ about/ code/ (pages)<br/>assets/ (Vite build, hashed names)<br/>models/ (chat model and its gzip copy, the other models base.json offers with theirs, voice models, voice.json)<br/>packs/ router/ lambda/<br/>packages.json, 404.html, robots.txt")]
    logs[("CloudWatch logs<br/>14 days")]
    cf1 -- "POST /route<br/>uncached" --> furl --> fn
    cf1 -- "everything else<br/>cached, via OAC" --> s3a
    s3a -. "lambda/router-HASH.zip<br/>(CodeKey, at deploy)" .-> fn
    dns --> cf1
    fn --> logs
  end

  subgraph certs["Stack tiny-ai-duckii-dev-cert (deploy/cert.yaml), us-east-1"]
    acm["ACM certificate"]
  end
  acm -.-> cf1

  worker -- "vectors only<br/>(nothing with On device)" --> cf1
  worker -- "page, model, packages,<br/>router.json, centroids, embedder" --> cf1
  pkpage -- "packages.json, router.json;<br/>POST /route (vectors only)" --> cf1
  vworkers -- "voice.json, voice models<br/>(nothing sent: speech stays on the device)" --> cf1
```

The router is the only code that runs on a server, and it is Rust: `back-end/router-server`, one axum app for
`POST /route` on `back-end/router-core` (the scoring, shared with the profiler), run on Lambda by `lambda_http` in a
static arm64 binary. It scores
the vectors the device sends with its classifier and the domains' centroids (well under a millisecond) and never sees the conversation's
text. Its router.json and centroids ship inside its zip, so it reads nothing from S3 and its role only writes
logs. Everything else is static files: the 226 MB
model, the 0.72 MB packages and the 4.2 MB embedder are named by their contents and cached for good, while
`router.json`, `models/base.json`, `packages.json` and the pages' files are checked on every load. The packages
page (`/packages/`) lists the published packages from `packages.json`, which
`pack-publish` writes with each package's scores, and routes a question the way the chat does.

Locally, `activation-profiler serve` (`back-end/profiler/src/serve.rs`) stands in for the whole packs-router
stack at http://localhost:8787: the same axum app for `/route`, with `tower-http` serving the files CloudFront
would, from `runs/site/` and `front-end/`, whose sources run unbuilt. The bucket holds the Vite build of
`front-end/` instead (`front-end/vite.config.mjs`): the pages at the same paths, and everything they load in
`assets/` under names from its contents.

## A question in the chat

```mermaid
sequenceDiagram
  participant W as Worker (device)
  participant C as CloudFront
  participant L as Lambda router (Rust)
  participant S as S3
  Note over W: first question only
  W->>C: GET router/router.json (no-cache)
  C->>S: router.json
  W->>C: GET router/embedder-HASH.bin (then from Cache API)
  Note over W: embed the user turns:<br/>conversation vector + latest turn's
  W->>C: POST /route {embedder, context, last}
  C->>L: forwarded, uncached
  L-->>W: picked: [{domain, score, path, files}], scores
  alt package not cached
    W->>C: GET packs/NAME-HASH/pack.json, pack.q4.safetensors
    C->>S: (cached at the edge)
  end
  Note over W: base model + packages mixed by weight,<br/>reply written on the device
```

If the embedder has changed since the worker read router.json, `/route` answers 409. The worker then reads
router.json again, fetches the new embedder and retries once.

With **On device** (a switch in the chat's settings), the worker keeps router.json, `router/router.safetensors` (the
centroids and, since 2026-11-03, the classifier, 570 KB) and every published package in the Cache API (about 14 MB with the embedder, once), and scores the
conversation itself with `front-end/chat/route-local.js`, router-core's scoring in JavaScript (it gives the server's
picks and scores on all 56 must-route conversations, `front-end/tests/unit/route-local.test.mjs`). Then nothing
about a question leaves the device: no `POST /route`, and no package download that names a topic. When the server
can't be reached, the worker scores the same way with whatever it has kept, and a package it never downloaded is
answered by the base model. The service worker (`front-end/sw.js`, registered by `site.js` on every page) keeps the
pages, the built assets and the small files that name what is published, so the chat opens and answers offline once
its model is downloaded; with `manifest.webmanifest` it can be installed as an app. It leaves the model, packages,
embedder and voice models to the pages' own caches.

## From training to users

```mermaid
flowchart LR
  teacher["pack-distill<br/>Llama-3.1-8B answers"] --> data[("data/teacher/DOMAIN")]
  data --> train["pack-train<br/>LoRA rank 2 on the 360M"]
  train --> packsdir[("runs/packs/<br/>packages + router")]
  domains[("data/domains/*<br/>user turns")] --> rb["route-build<br/>classifier + 16 centroids a domain, cut-off"]
  rb --> packsdir
  packsdir --> pub["pack-publish<br/>4-bit, hashed folders,<br/>packages.json"]
  evals[("runs/answers/ (judged)<br/>runs/profiles/mmlu-360m.json")] --> pub
  export["chat-export<br/>4-bit base model"] --> site[("runs/site/")]
  pub --> site
  site --> serve["activation-profiler serve<br/>local"]
  site --> lam["back-end/router-lambda/build.sh<br/>bootstrap + router, zipped"]
  site --> deploy["Release back-end → deploy/deploy-backend.sh<br/>files to S3, then the zip + stack"]
  lam --> deploy
```

Releases run in GitHub Actions, in two workflows started by hand on main, one release at a time:

- **Release back-end** (`release-backend.yml`): `deploy/bundle-site.sh` attaches what `runs/site/` has that the live site lacks (since
  2026-11-09; `FULL=1` all of it) to a GitHub Release
  (`site-<date>-<time>`); the workflow runs the router's tests (`router-core`, `router-server`), unpacks the
  newest bundle, builds the Lambda zip from that commit and runs `deploy-backend.sh` with `PUBLISH=0`: the stack,
  the function and the published data (packages, the model, the router's files, packages.json).
- **Release front-end** (`release-frontend.yml`): first the front-end tests (`test.yml`: unit, browser and
  screenshot tests of the pages, see `front-end/README.md`; skipped when the commit, or the newest commit with the
  same front end, passed them on its push), then `deploy-frontend.sh` builds the pages with Vite from that commit
  and uploads them. It needs no bundle.

Both sign in through GitHub's OIDC as the `github-release` role (`deploy/github-oidc.yaml`, limited to the site's
stack and its resources). A change that needs both releases the back end first. `deploy-packs.sh` runs both, back
end first, to set the site up from here (or `--delete` to take it down); the settings they share are in
`deploy/site-env.sh`.

```mermaid
flowchart LR
  local["This machine<br/>pack-publish → runs/site"] -- "deploy/bundle-site.sh" --> rel[("GitHub Release<br/>site-DATE-TIME / site.tar")]
  main["main branch"] --> rtests["Router tests"] --> wfb["Release back-end<br/>(Run workflow, by hand)"]
  rel --> wfb
  main --> tests["Test workflow<br/>front-end tests"] --> wff["Release front-end<br/>(Run workflow, by hand)"]
  wfb -- "OIDC → role github-release" --> awsb["deploy-backend.sh<br/>stack, Lambda zip, data in S3"]
  wff -- "OIDC → role github-release" --> awsf["deploy-frontend.sh<br/>pages in S3, CloudFront cleared"]
```

`deploy-backend.sh` uploads only what is new (package folders and models by name), then the router's files, then
the function's zip under a name from its contents, and updates the stack to it (`CodeKey`), so the function never
names a package that isn't uploaded yet. router.json goes last, since it names the rest. The first deploy
creates the stack with a placeholder function, because the bucket must exist before the zip can go in it.

## A copy on Hugging Face

`deploy/deploy-hf.sh` (run by hand, not by a workflow; `docs/serving.md`, *On Hugging Face*) puts the same site on
Hugging Face with no AWS in it: the chat page and the code page its Run opens (no other pages), built from a
checkout `SRC`, as a static Space, and `runs/site`'s published data in a model repo the chat fetches from across
origins. Nothing there answers `POST /route`, so the chat picks packages on the device.

```mermaid
flowchart LR
  site[("runs/site/")] -- "deploy-hf.sh: hf upload" --> repo[("Model repo HF_DATA<br/>models/ packs/ router/ packages.json")]
  fe["front-end/ (Vite, SITE_DATA, SITE_ROUTER=device,<br/>SITE_PAGES=chat,code)"] -- "deploy-hf.sh: hf upload" --> space["Static Space HF_SPACE<br/>index.html = the chat, code/; COOP/COEP/CORP"]
  space -- "pages" --> dev["User's device<br/>routes on the device"]
  repo -- "resolve/main/..., CORS" --> dev
```
