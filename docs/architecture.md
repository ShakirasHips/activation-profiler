# Architecture

How the deployed parts fit together: the AWS infrastructure, the one backend service (the router), and how
packages get from training to users. CLAUDE.md has the details behind each box. `deploy/` (the templates and
scripts named here) is local only, not in git.

Keep this up to date: change it in the same commit as anything that adds, removes or rewires a service, a bucket,
an endpoint or a deploy step.

## Infrastructure

Two independent CloudFormation stacks, both in ap-southeast-2 (the certificate is in us-east-1, where CloudFront
needs it). The account has a $100/month cost budget with email alerts.

```mermaid
flowchart LR
  subgraph device["User's device"]
    page["Chat page<br/>front-end/chat/"]
    worker["Worker<br/>chat-worker.js"]
    embed["Embedder<br/>front-end/embedder/"]
    llm["SmolLM2-360M, 4-bit<br/>WebAssembly or WebGPU"]
    cache[("Cache API<br/>model, packages, embedder")]
    guesser["Next-word guesser page"]
    page <--> worker
    worker --> embed
    worker --> llm
    worker <--> cache
  end

  subgraph packs["Stack packs-router (deploy/packs.yaml, deploy-packs.sh) — not deployed now"]
    cf1["CloudFront"]
    fn["Lambda router, Rust<br/>router-server's axum app via lambda_http<br/>provided.al2023 arm64, max 10 at once<br/>router files inside its zip"]
    furl["Function URL"]
    s3a[("S3 bucket<br/>chat/ guesser/ embedder/<br/>models/ packs/ router/ lambda/")]
    logs[("CloudWatch logs<br/>14 days")]
    cf1 -- "POST /route<br/>uncached" --> furl --> fn
    cf1 -- "everything else<br/>cached, via OAC" --> s3a
    s3a -. "lambda/router-HASH.zip<br/>(CodeKey, at deploy)" .-> fn
    fn --> logs
  end

  subgraph site["Stacks tiny-ai-duckii-dev-site / -cert (deploy/site.yaml, cert.yaml, deploy.sh) — live"]
    dns["Route 53<br/>tiny-ai.duckii.dev"]
    acm["ACM certificate<br/>us-east-1"]
    cf2["CloudFront"]
    s3b[("S3 bucket<br/>front-end/guesser/dist, hashed names")]
    dns --> cf2
    acm -.-> cf2
    cf2 -- "via OAC" --> s3b
  end

  worker -- "vectors only" --> cf1
  worker -- "page, model, packages,<br/>router.json, embedder" --> cf1
  guesser --> dns
```

The router is the only code that runs on a server, and it is Rust: `back-end/router-server`, one axum app for
`POST /route` on `back-end/router-core` (the scoring, shared with the profiler), run on Lambda by `lambda_http` in a
static arm64 binary. It scores
the vectors the device sends against the domains' centroids (about 0.1 ms) and never sees the conversation's
text. Its router.json and centroids ship inside its zip, so it reads nothing from S3 and its role only writes
logs. Everything else is static files: the 226 MB
model, the 0.72 MB packages and the 4.2 MB embedder are named by their contents and cached for good, while
`router.json`, `models/base.json` and the page's files are checked on every load.

Locally, `activation-profiler serve` (`back-end/profiler/src/serve.rs`) stands in for the whole packs-router
stack at http://localhost:8787: the same axum app for `/route`, with `tower-http` serving the files CloudFront
would, from `runs/site/` and `front-end/`. The bucket's folders mirror `front-end/` (`chat/`, `guesser/`,
`embedder/`), so the page's relative imports work the same in both.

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

## From training to users

```mermaid
flowchart LR
  teacher["pack-distill<br/>Llama-3.1-8B answers"] --> data[("data/teacher/DOMAIN")]
  data --> train["pack-train<br/>LoRA rank 2 on the 360M"]
  train --> packsdir[("runs/packs/<br/>packages + router")]
  domains[("data/domains/*<br/>user turns")] --> rb["route-build<br/>16 centroids a domain, cut-off"]
  rb --> packsdir
  packsdir --> pub["pack-publish<br/>4-bit, hashed folders"]
  export["chat-export<br/>4-bit base model"] --> site[("runs/site/")]
  pub --> site
  site --> serve["activation-profiler serve<br/>local"]
  site --> lam["back-end/router-lambda/build.sh<br/>bootstrap + router, zipped"]
  site --> deploy["deploy/deploy-packs.sh<br/>files to S3, then the zip + stack"]
  lam --> deploy
```

`deploy-packs.sh` uploads only what is new (package folders and models by name), then the router's files, then
the function's zip under a name from its contents, and updates the stack to it (`CodeKey`), so the function never
names a package that isn't uploaded yet. router.json goes last, since it names the rest. The first deploy
creates the stack with a placeholder function, because the bucket must exist before the zip can go in it.
