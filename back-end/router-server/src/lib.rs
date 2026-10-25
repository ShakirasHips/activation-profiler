//! The package router's HTTP service: `POST /route` with a conversation's vectors (`{"embedder", "context",
//! "last"}`, worked out on the user's device) answers which packages it needs, as `router_core` routes them. One
//! axum app, so the profiler's local server (`activation-profiler serve`, which adds the site's files around it) and
//! the Lambda function (`back-end/router-lambda`, through `lambda_http`) run the same code.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use router_core::{Index, MAX_BODY, parse_request};

/// Where the router comes from.
pub enum Source {
    /// Loaded once (the Lambda function, whose zip holds it).
    Fixed(Arc<Index>),
    /// `dir`'s router.json and router.safetensors, loaded again when router.json changes (the local server, while
    /// `pack-publish` rewrites them).
    Dir { dir: PathBuf, loaded: Mutex<Option<(SystemTime, Arc<Index>)>> },
}

impl Source {
    pub fn dir(dir: impl Into<PathBuf>) -> Self {
        Self::Dir { dir: dir.into(), loaded: Mutex::new(None) }
    }

    fn index(&self) -> Result<Arc<Index>, String> {
        match self {
            Self::Fixed(ix) => Ok(ix.clone()),
            Self::Dir { dir, loaded } => {
                let json = dir.join("router.json");
                let modified = std::fs::metadata(&json).and_then(|m| m.modified()).map_err(|_| format!("no {}: run `pack-publish`", json.display()))?;
                let mut loaded = loaded.lock().unwrap();
                if let Some((_, ix)) = loaded.as_ref().filter(|(m, _)| *m == modified) {
                    return Ok(ix.clone());
                }
                let read = |f: &str| std::fs::read(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
                let ix = Arc::new(Index::load(&read("router.json")?, &read("router.safetensors")?)?);
                *loaded = Some((modified, ix.clone()));
                Ok(ix)
            }
        }
    }
}

fn json(status: StatusCode, body: String) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "no-store")], body).into_response()
}

fn error(status: StatusCode, message: &str) -> Response {
    json(status, serde_json::json!({ "error": message }).to_string())
}

async fn route(State(source): State<Arc<Source>>, body: Body) -> Response {
    // Read here rather than by an extractor, so a body over the limit gets a JSON answer like every other error.
    let Ok(body) = axum::body::to_bytes(body, MAX_BODY).await else {
        return error(StatusCode::PAYLOAD_TOO_LARGE, "request too large");
    };
    let ix = match source.index() {
        Ok(ix) => ix,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e),
    };
    match parse_request(&body, &ix) {
        Ok((context, last)) => {
            let a = ix.answer(&context, last.as_deref());
            // What it picked, never anything of the conversation (it only gets vectors).
            let picked: Vec<&str> = a["picked"].as_array().unwrap().iter().filter_map(|p| p["name"].as_str().or(p["domain"].as_str())).collect();
            println!("{}  {:.2} ms", if picked.is_empty() { "(base)".to_string() } else { picked.join(" + ") }, a["ms"].as_f64().unwrap_or(0.0));
            json(StatusCode::OK, a.to_string())
        }
        Err(e) => json(StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST), e.body()),
    }
}

async fn not_post() -> Response {
    error(StatusCode::METHOD_NOT_ALLOWED, r#"POST {"embedder", "context", "last"} to /route"#)
}

/// The app: `POST /route`.
pub fn app(source: Source) -> Router {
    Router::new()
        .route("/route", post(route).fallback(not_post))
        .with_state(Arc::new(source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use tower::ServiceExt;

    async fn call(app: Router, method: &str, body: String) -> (StatusCode, serde_json::Value) {
        let r = app.oneshot(Request::builder().method(method).uri("/route").body(Body::from(body)).unwrap()).await.unwrap();
        let status = r.status();
        (status, serde_json::from_slice(&to_bytes(r.into_body(), 1 << 20).await.unwrap()).unwrap())
    }

    #[tokio::test]
    async fn answers_route() {
        // The published router, if there is one (`pack-publish`).
        let Ok(source) = Source::dir("../../runs/site/router").index() else { return };
        let ix = source;
        let app = || app(Source::Fixed(ix.clone()));
        let mut v = vec![0.0; ix.file.dims];
        v[0] = 1.0;
        let body = serde_json::json!({ "embedder": ix.file.settings.embedder, "context": v, "last": null }).to_string();
        let (status, a) = call(app(), "POST", body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(a["scores"].as_array().unwrap().len(), ix.file.domains.len());
        assert_eq!(call(app(), "GET", String::new()).await.0, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(call(app(), "POST", r#"{"turns": ["hi"]}"#.into()).await.0, StatusCode::CONFLICT);
        assert_eq!(call(app(), "POST", "x".repeat(MAX_BODY + 1)).await.0, StatusCode::PAYLOAD_TOO_LARGE);
    }
}
