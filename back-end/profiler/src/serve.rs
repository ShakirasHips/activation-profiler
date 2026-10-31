//! The package server on this machine, as the cloud runs it (`serve`): `POST /route` is the router's own app
//! (`back-end/router-server`, which the Lambda function runs too), and every other path is a file of the published
//! folder (`runs/site`, as CloudFront serves the bucket), or else of `front-end/` (the chat page at /, as CloudFront's
//! default root object, and the guesser and embedder code it imports). The router is loaded again when router.json
//! changes.

use std::path::Path;

use anyhow::{Context, Result};
use axum::http::{HeaderValue, header};
use router_server::Source;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::set_header::SetResponseHeaderLayer;

/// Serves `site` (written by `pack-publish` and `chat-export`) and the chat page on `port` until stopped.
pub fn run(site: &Path, port: u16) -> Result<()> {
    let app = router_server::app(Source::dir(site.join("router")))
        // At / as CloudFront serves it (its default root object); the page's <base> makes its links work there.
        .route_service("/", ServeFile::new("front-end/chat/chat.html"))
        .fallback_service(ServeDir::new(site).fallback(ServeDir::new("front-end")))
        // The page's files change as they are worked on; the browser keeps the model and packages itself.
        .layer(SetResponseHeaderLayer::if_not_present(header::CACHE_CONTROL, HeaderValue::from_static("no-cache")))
        // Cross-origin isolated, as CloudFront serves the site (deploy/packs.yaml's FolderIndex function), so the chat
        // model can share memory between threads.
        .layer(SetResponseHeaderLayer::overriding(
            header::HeaderName::from_static("cross-origin-opener-policy"),
            HeaderValue::from_static("same-origin"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            header::HeaderName::from_static("cross-origin-embedder-policy"),
            HeaderValue::from_static("require-corp"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            header::HeaderName::from_static("cross-origin-resource-policy"),
            HeaderValue::from_static("same-origin"),
        ));
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.with_context(|| format!("port {port}"))?;
        println!("Package server for {} on http://localhost:{port}", site.display());
        axum::serve(listener, app).await?;
        Ok(())
    })
}
