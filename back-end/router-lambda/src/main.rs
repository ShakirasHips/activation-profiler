//! The package router as an AWS Lambda function (the provided.al2023 runtime, arm64, behind a function URL and
//! CloudFront): `back-end/router-server`'s app, the same one `activation-profiler serve` runs, through `lambda_http`.
//! `POST /route` with a conversation's vectors (worked out on the user's device) answers which packages to
//! download. The router (router.json and router.safetensors) ships inside the function's zip, so the function reads
//! nothing else; `deploy-backend.sh` uploads a new zip on every deploy, after the packages it names. Built as pure
//! Rust for aarch64-unknown-linux-musl (`build.sh`).

use std::sync::Arc;

use router_core::Index;
use router_server::Source;

fn load(root: &str) -> Result<Index, String> {
    let read = |f: &str| std::fs::read(format!("{root}/router/{f}")).map_err(|e| format!("{root}/router/{f}: {e}"));
    Index::load(&read("router.json")?, &read("router.safetensors")?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), lambda_http::Error> {
    // A failure here ends the process, which Lambda reports as the function's init error.
    let index = load(&std::env::var("LAMBDA_TASK_ROOT").unwrap_or_else(|_| ".".into()))?;
    lambda_http::run(router_server::app(Source::Fixed(Arc::new(index)))).await
}
