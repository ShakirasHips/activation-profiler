# Serving, releasing and the packages page

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

**Serving.** `pack-publish` writes what the cloud serves into `runs/site/`: `router/` (router.json, now listing
each domain's package, the centroids, and the embedder as `embedder-<hash>.bin`) and `packs/<package>-<hash>/` for the smallest package of
each domain, at 4 bits (`pack::quantise4`: groups of 32 with an f16 scale, as `front-end/embedder/pack-model.mjs` packs the embedder; 0.72 MB at
rank 2). Package folders are named by a hash of their contents, so they never change once uploaded. 4 bits cost
nothing measurable: law 14.098 → 14.103, chit-chat 3.959 → 3.960. A package whose domain the router hasn't (since
2026-11-08: `docschema`, the documents package; `svg`, the drawing package, when there is one) is published and listed
in router.json's `packages` too: the router never picks it, the chat asks for it by name for what is being written
(`docs/chat.md`, *The layout schema*), and the packages page doesn't list it. The live packages are published with
`--mmlu runs/profiles/mmlu-q35.json --evals runs/profiles/evals-q35-web6.json` (CLAUDE.md), which `packages.json`'s
MMLU line, fact check and blind verdicts come from: without them the page loses those.

**Packages of the site's other models** (2026-11-08). The 2B and 4B (base.json's `others`) can have packages of their
own, trained on them (`pack-train --recompute`, `docs/packages.md`): `pack-publish --model-packs Qwen/Qwen3.5-2B=<folder>`
(repeated for each model) publishes the smallest package of each domain in the folder, whatever the domain, into
`packs/` as above and lists them in router.json's `models`, by the model's Hugging Face name (as base.json's `others`
give it) and domain. No gate is applied to them: publish only what Claude has let through. Routing reads `packages`
alone, so the server and the Lambda function don't change (an older one ignores `models`); the chat, when one of the
other models is chosen, answers each pick of the router's with that model's own package for the domain, or that model
alone where it has none (`chat-worker.js`'s `forModel`), and finds its documents package there too, also while it
otherwise answers alone (`packages: false`). Since 2026-11-16 a model that answers alone but has a package of its own
that can be routed to (the 4B's JavaScript package) has its questions routed too, and uses only a pick it has its
own package for (`ownOnly`): any other pick, or none, and it answers alone as before, with nothing shown for the
router. The page sends its Packages switch as `own`, so switching packages off stops that too.

The conversation never leaves the device: the client embeds it and sends only vectors. `front-end/chat/chat-route.js` (with
`front-end/embedder/embedder.js`'s tokenizer, which matches Hugging Face's) and `Embedder::route_vectors` in Rust work out the
conversation's vector (earlier turns at `decay`) and, if it has earlier turns, the latest turn's alone. `POST
/route` with `{"embedder": "embedder-<hash>.bin", "context": [256 numbers], "last": [256 numbers] or null}` (five
decimals; about 4.4 KB) answers `{picked: [{domain, score, name, path, files, bytes, rank}], scores, threshold,
margin, ms}`, and the package files are served from `path`.

The backend is Rust, like the rest, in three crates:
- `back-end/router-core` (serde only): router.json's format, the scoring and picking, the request check and the
  answer. The profiler's `Router` uses it too.
- `back-end/router-server`: the HTTP service, one axum app for `POST /route`. It reads the body itself, so every
  error, a body over the limit included, gets a JSON answer.
- `back-end/router-lambda`: that app on Lambda through `lambda_http`, in its own workspace like `front-end/guesser/guesser-wasm/`.
  Without TLS it builds as pure Rust for aarch64-unknown-linux-musl with Rust's own linker: `sh
  back-end/router-lambda/build.sh` (needs `rustup target add aarch64-unknown-linux-musl`) writes a static 1.7 MB
  `bootstrap`, zipped with router.json and the centroids (1.0 MB).

`activation-profiler serve` (`back-end/profiler/src/serve.rs`) mounts the same app and adds the site's files with `tower-http`
(from `runs/site/` and `front-end/`; ranges, ETags and lengths, and no `..`), reloading the router when
router.json changes. Requests are served concurrently: a route during the model's download answers at once. So
local testing runs exactly the Lambda's code. Checked against a stand-in for Lambda's runtime API with full
function URL events: the sourdough question after a greeting got the cooking package, a GET a 405 and a text
request a 409. The server needs only router.json and the centroids, and answers 409 when `embedder` isn't the one router.json names (vectors from another embedder
don't compare), so the client fetches router.json again and retries once. The client reads router.json (checked
on every load) and the embedder (4.2 MB, named by its contents, so kept for good) from the server. On 44 test
conversations the page's way gives the same picks through `serve` as Rust routing locally. Scoring takes about
0.1 ms. The local server logs only what it picked. A package download still tells the server the topic, the first time; after that
it comes from the cache. A vector isn't the text, but potion's is a weighted average of word vectors, so roughly
which words were used can be recovered from it. **Releasing.** `deploy/bundle-site.sh` packs `runs/site/` as it is (since 2026-11-05; `PUBLISH=1` runs `pack-publish` from `runs/packs` first, SmolLM2's packages, which emptied the site's packs once by mistake: the live ones are published by hand from their folder with `--allow-worse`), that is (about 230 MB, nearly all the chat model)
into `site.tar` and attaches it to a new GitHub Release, `site-<date>-<time>`; nothing goes live. Since 2026-11-09 a
bundle holds only the files the live site doesn't serve yet (each looked for with a HEAD request: everything under
`models/` and `packs/` is named by its contents and nothing deletes it from the bucket), with the router, `packages.json`,
`base.json` and `voice.json` always: a package's change went from a 4.8 GB bundle (33-60 minutes to upload) to 5.7 MB
(19 s). `FULL=1` bundles all of `runs/site`, `DRY=1` lists what would go. Two workflows,
each started by hand from the Actions tab, on main only, one release at a time, put it online. **Release back-end**
(`.github/workflows/release-backend.yml`) runs the router's tests, builds its Lambda function from that commit,
unpacks the newest bundle (or the one named) into `runs/site/`, deploys with `PUBLISH=0 sh deploy/deploy-backend.sh`
(the stack, the function and the published data) and checks the data and `/route` answer. **Release front-end**
(`release-frontend.yml`) runs the front-end tests (unless the commit passed them when it was pushed, or its front end
is the same as the newest commit's that did: since 2026-11-02 a release of a tested commit takes about 2 minutes, not
20; test.yml runs eight browser jobs at once, about 5 minutes, and since 2026-11-05 only on pushes that change
`front-end/` or itself, a push cancelling the run before it: the month before, its 160 runs on every push went past
the plan's 2,000 minutes and GitHub stopped starting jobs),
then `deploy/deploy-frontend.sh` (the pages, built by Vite; no
bundle) and checks the pages answer. A change that needs both releases the back end first. Both sign in to AWS
through GitHub's OIDC as the `github-release` role. The role (`deploy/github-oidc.yaml`, stack
`github-release`, made once by hand) can only be taken by this repository's main branch and only update the site's
stack, bucket, function, distribution and DNS records; a template change that adds another kind of resource needs
its permissions added there. No AWS keys are stored in GitHub; the role's ARN is the repository variable
`AWS_ROLE_ARN`. Releases don't take the site down: new files go up under new names before anything names them.

`deploy/deploy-packs.sh` deploys the whole site, back end then pages (`--delete` takes it down; the settings
the scripts share are in `deploy/site-env.sh`), `deploy/packs.yaml`: an S3 bucket, the Lambda function (provided.al2023, arm64,
128 MB, behind a public function URL) and one CloudFront distribution for both (`/route` to the function,
uncached; everything else from the bucket, cached), at `DOMAIN` (default tiny-ai.duckii.dev, with its Route 53
records and the certificate from `deploy/cert.yaml`'s stack in us-east-1; `DOMAIN=` leaves it at CloudFront's own
address). The chat is at `/` and the packages page at `/packages/`, with an About page at `/about/`; a CloudFront
function opens a folder's `index.html`, since S3 has none (and, on responses, adds the cross-origin isolation headers
the chat's threads need), and sends the old guesser address (`/guesser/`, taken
down on 2026-10-28) and the chat's own file (`/chat/chat.html`) to `/` with a 301, so search engines see one home
page; each page names its address as canonical, and the chat carries `WebSite` structured data for the site's name. Each page has the same bar at the top linking them all.
The guesser was a stack of its own until 2026-10-26; moving the address to this stack took the site down for about
20 minutes, since CloudFront gives an address to one distribution only (the script stops if another holds it), and
the old distribution had to be deleted first. The router ships inside the function's zip, so the function
reads nothing and its role only writes logs. Each deploy uploads the files first, then the zip as
`lambda/router-<hash>.zip`, and points the stack at it (`CodeKey`), so the function never names a package that
isn't uploaded yet. The first deploy creates the stack with a Node placeholder function, since the bucket has to
exist before the zip can go in it and CloudFormation takes inline code only for Node and Python. Like every file
in the bucket, the zip can be read through CloudFront; it holds nothing that isn't public already. The function is capped at `MAX_CONCURRENCY` copies at once
(default 10, reserved concurrency) where the account's Lambda limit leaves room for that: AWS keeps 100 unreserved,
or all of it on new accounts limited to 10 or 50 (this one is 50), which then cap it themselves, so nothing is
reserved. The deploy
publishes from `runs/packs/`.

**On Hugging Face** (2026-11-09, `deploy/deploy-hf.sh`; live: the data in `LilVague/tiny-ai-files`, the pages, from ae66938, at
https://huggingface.co/spaces/LilVague/tiny-ai, or https://lilvague-tiny-ai.static.hf.space alone). A copy of the chat
with no AWS in it: the chat page (and the code page its Run opens) as a static Space and the published data in a model
repo; the packages, About, memtest and 404 pages are left out (`SITE_PAGES=chat,code`, which `vite.config.mjs` builds
alone, dropping the bar's links to the rest, and the chat's link to itself with them).
`PARTS=data` or `PARTS=pages` does one of the two (both by default), and `SRC` is the checkout the pages are built
from (the first one: the live commit plus these changes and the pages' wording fix, in `runs/build/hf-src`, so
unreleased work in the working tree stays out). `HF_SPACE=<user>/<space> HF_DATA=<user>/<repo>
sh deploy/deploy-hf.sh` (signed in with `hf auth login`; `runs/tts-venv312/bin/hf` where no `hf` is on the PATH)
puts `SITE`'s packages, router, packages.json and the models base.json and voice.json name (4.7 GB from `runs/site`;
the voice folders of before stay behind) in the model repo, with a model card (Apache 2.0, Qwen3.5 as the base, what
we changed), then builds the pages from the working tree into `runs/build/hf-space` with `SITE_DATA` (the repo's
`https://huggingface.co/<repo>/resolve/main`) and `SITE_ROUTER=device`, which `vite.config.mjs` puts in every page as
`<meta name="data-server">` and `<meta name="router" content="device">`: the chat and the packages page fetch
from there (`?server=` still wins), and since nothing there answers POST /route, both pick packages on the device
with the router's centroids (the chat's router line says "picked on this device", as with "private"). The Space
opens `index.html`, a copy of the chat's page (its `<base href="/chat/">` makes it work at `/`), and its README's
`custom_headers` sends COOP, COEP and CORP, so at the Space's own address the page is cross-origin isolated;
huggingface.co's files answer any origin's CORS (the CDN too, with ranges), which COEP needs of them. The last
upload's assets stay in the Space for pages opened before it. Both uploads replace what was there (`--delete "*"`).
Hugging Face's frame around the Space allows `cross-origin-isolated` (and the microphone), and its page is isolated
too when the Space asks for it, so the threads work there as well (its own Stripe and WAF scripts are then blocked:
theirs to mind). Static Spaces serve no folder's `index.html`: `/` goes to `/index.html`, but `/code/` to
huggingface.co/code, so the chat opens the code page as `/code/index.html` (here and on CloudFront, which serves
either), and the packages and About addresses lead to Hugging Face's own pages. Checked before any upload with the real model in headless Chromium, the pages and the data on two
origins served as the Space and huggingface.co answer (isolated, the 0.8B loaded across origins, law picked on the
device for a deposit question and answered, the packages page routing here, nothing failing), and the unit and e2e
tests. Not there: the models' gzip copies (the 0.8B downloads 364 MB, not 341). Embedding the AWS site in a Space
instead was looked at and not done: CloudFront sends `x-frame-options: SAMEORIGIN`, and framed it would lose the
threads and share no storage with the site itself.

**The packages page** (`front-end/packages/`, at `/packages/`)
shows what is published. `pack-publish` also writes `runs/site/packages.json`: every routed domain with its
package (size, rank, training tokens and steps, router centroids), its test perplexity from `pack.json`, the
judge's mean rating with and without it (`--answers-base runs/answers/360m.jsonl`, `--answers-packs
runs/answers/360m-newpacks.jsonl`, with the first three judged questions as examples, not chosen ones; the page
doesn't show them) and its
MMLU subjects (`--mmlu runs/profiles/mmlu-360m.json`). A result older than a package's `pack.json` rated an
earlier one, so it is left out for that package; base-only domains get no "with" ratings. Since 2026-11-02 the page
shows no judge's ratings (Llama-3.1-8B's made every Qwen3.5 package look worse; it rewards long markdown): `--evals`
(`scripts/evals_summary.py` on the fact check's report, `pack-truthfulqa`'s json and Claude's blind verdicts) adds
each domain's fact check and TruthfulQA, and the fact check over every question and the blind verdicts to the
summary. A code package (`evals.code`: html, css and js) also shows how many of its held-out questions got code
that ran in a browser, alone and with it, and Claude's blind verdicts on its answers. The page also routes a
typed question as the chat does (embedded in the page, vectors only) and draws every domain's score against the
cut-off; with a router that has a classifier (2026-11-03, `docs/router.md`) `POST /route` says `"scored":
"classifier"`, its scores are probabilities, and the page draws the six likeliest without a cut-off line.

The client is `ask` and the Packages tab's **Ask a question** section: the conversation is embedded here (the
server's embedder is downloaded into `runs/packs-cache/router/`) and its vectors go to the server, the packages it picks
that aren't in `runs/packs-cache/` are downloaded, and the base model answers with them (equal
weights). The section keeps a conversation, so follow-ups are routed with the earlier questions, keeps the model
loaded between questions, and takes the server from `runs/server.txt` once deployed (else localhost:8787).

## A model as an OpenAI-style endpoint (`chat-serve`, 2026-11-13)

`activation-profiler chat-serve --model <model> [--pack <folders>] [--gpu] [--port 8792]` loads a model and its
packages once and answers `POST /v1/chat/completions` (streamed as server-sent events with `"stream": true`) and `GET
/v1/models` on this machine (`back-end/profiler/src/chat_serve.rs`). The request's messages are written out with the
chat template: system messages first, then user, assistant and tool messages in order (a tool's result as a user turn
inside `<tool_response>`); a last message from the assistant is the start of the reply, which goes on from it.
`max_tokens`, `temperature` (default 0.1), `seed`, `stop` and `"think": true` are read; `tools` are not, the model
sees only text. One reply is written at a time, in the thread that holds the model; a reply stops when its client
goes away. It samples as `ask` does (`pack::reply_to`), without the repetition guard. On the CPU the 0.8B writes about
14 tokens a second. `agent/` (its README) is the coding agent that talks to it, or to any hosted endpoint.

`--route [server]` (the live site, https://tiny-ai.duckii.dev, when no server is given; `--cache`, default
`runs/packs-cache`): a request with `"route"` (a text, or `true` for its last user message) is answered with the
packages that server's router picks for the text, as `ask` does it (`router::ask_remote`: the text is embedded here
and only its vectors are sent; `router::fetch` downloads a package once), kept loaded by name; `"route_only"` lists
the domains whose packages may answer, and the response's `packages` names those that did. The last text routed is
remembered, so an agent's many requests about one message route once. `agent --packages` uses it.

## The experiments page (2026-11-13, not released yet)

`front-end/experiments/index.html`, at `/experiments/` and in every page's bar between Packages and About: what has
been tried, a short paragraph and its numbers each, grouped by area (programs, subject packages, the router, the
model in the browser, what the chat makes), each marked On the site, Didn't help, Unsettled, Measured or Running,
with buttons that show one kind. Static and written by hand, in the public pages' words (no model or person named as
judge; the hosted teacher is "a larger hosted model"). It is in the Vite build's pages, the sitemap, the service
worker's pages and `tests/e2e/pages.spec.mjs`; CloudFront's folder index serves any folder's index.html, so the stack
needs nothing. The bar's new link changes every page's screenshot, so the CI screenshots want taking again with the
release (as fbac1e4 did for the settings row).
