//! The package router's backend half: its files (`router.json` and `router.safetensors`), how a conversation's
//! vectors are scored against the domains' centroids, and `POST /route`'s request and answer. The vectors are
//! worked out on the user's device (`front-end/chat/chat-route.js`, or the profiler's `Embedder::route_vectors`), so this
//! never sees the conversation's text. Shared by the profiler (`back-end/profiler/src/router.rs`), its local server (`serve`) and the
//! Lambda function (`back-end/router-lambda`), so all of them route alike. Depends only on serde.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Settings {
    /// The embedding model's file, next to router.json, and the tokenizer it was packed with.
    pub embedder: String,
    pub tokenizer: String,
    /// Weight of each earlier user turn relative to the next (see the profiler's `Embedder::embed_turns`).
    pub decay: f32,
    /// No package when the best domain scores under this (cosine to its nearest centroid).
    pub threshold: f32,
    /// Domains within this of the best are picked too, and mixed with it.
    pub margin: f32,
    /// A domain's score is the mean of its `near` centroids nearest the conversation (1: the nearest alone, as
    /// routers made before this setting score).
    #[serde(default = "one")]
    pub near: usize,
    /// Under the cut-off, the best domain is still picked when it scores at least `lead_floor` and is ahead of the
    /// next by `lead` or more: a short question ("how do i stop my sourdough being so dense") scores lower than the
    /// long ones the cut-off is set on, but a clear winner is still its domain. 0: never.
    #[serde(default)]
    pub lead: f32,
    #[serde(default)]
    pub lead_floor: f32,
    /// Domains the base model answers by itself, though they are still told apart from the others: a package
    /// can make it worse where the base already does well (chit-chat's, trained on dialogues between two
    /// people, has the assistant play one and invent a life).
    #[serde(default)]
    pub base_only: Vec<String>,
    /// Domains of talking rather than of a topic (small talk), answered by a package: like those the base answers,
    /// earlier turns of one of these don't hold the topic (`Index::route`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub talk: Vec<String>,
    /// A trained classifier says which domain (its weights in router.safetensors, `clf.*`); the centroids still say
    /// whether a package answers at all. None: the centroids alone, as routers built before 2026-11-03.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier: Option<Classifier>,
}

/// How the classifier (`Mlp`) picks (2026-11-03): its likeliest domain, when that domain's nearest centroid clears
/// `Settings::threshold` (a question near none of the domain's own is off-topic, however sure it is) or it is at least
/// `sure` of it; and the next likeliest too when it has `mix` of the best's probability and clears the cut-off.
/// `margin` and the clear winners (`lead`) are the centroids' alone and aren't used with it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Classifier {
    /// Units of its hidden layer (0: softmax regression straight from the vector).
    pub hidden: usize,
    /// The vector is multiplied by this first (a unit vector's components are small).
    pub scale: f32,
    /// Picked whatever the centroids say at this probability or more (above 1: never).
    pub sure: f32,
    /// The next domain is mixed in at this share of the best's probability (above 1: never).
    pub mix: f32,
    /// Models trained alike from different starts, their probabilities averaged (so a router doesn't depend on one
    /// start's luck).
    #[serde(default = "one")]
    pub members: usize,
}

impl Settings {
    /// Whether `domain` is small talk: one the base answers, or one of `talk`.
    pub fn is_talk(&self, domain: &str) -> bool {
        self.base_only.iter().chain(&self.talk).any(|d| d == domain)
    }
}

/// `router.json`.
#[derive(Serialize, Deserialize)]
pub struct RouterFile {
    #[serde(flatten)]
    pub settings: Settings,
    pub dims: usize,
    pub domains: Vec<String>,
    /// The domain (index into `domains`) of each row of `centroids`.
    pub owner: Vec<usize>,
    /// Domain folders `route-build` leaves out (not routed to at all), kept by later builds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<String>,
    /// Set by `publish`: the package each domain is answered with.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub packages: BTreeMap<String, Published>,
    /// Set by `publish` (`--model-packs`): other base models' own packages, by model (its Hugging Face name, as
    /// base.json's `others` give it) and domain, which the chat page answers with when that model is chosen. Routing
    /// reads `packages` alone; a domain a model has no package for is answered by that model alone.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, BTreeMap<String, Published>>,
}

/// A package as published: `path` (relative to the server, named by a hash of its contents so it can be cached
/// for good) holds `files`.
#[derive(Serialize, Deserialize, Clone)]
pub struct Published {
    pub name: String,
    pub path: String,
    pub files: Vec<String>,
    pub bytes: usize,
    pub rank: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn one() -> usize {
    1
}

/// Every domain's score (the mean cosine to `v` of its `near` nearest centroids), best first.
pub fn scores(centroids: &[f32], owner: &[usize], n_domains: usize, v: &[f32], near: usize) -> Vec<(usize, f32)> {
    let near = near.max(1);
    let mut best: Vec<Vec<f32>> = vec![Vec::with_capacity(near + 1); n_domains];
    for (c, &d) in centroids.chunks(v.len()).zip(owner) {
        let x = dot(c, v);
        let b = &mut best[d];
        if b.len() < near || x > *b.last().unwrap() {
            let at = b.partition_point(|&y| y >= x);
            b.insert(at, x);
            b.truncate(near);
        }
    }
    let mut s: Vec<(usize, f32)> = best.iter().enumerate().map(|(d, b)| (d, if b.is_empty() { f32::MIN } else { b.iter().sum::<f32>() / b.len() as f32 })).collect();
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    s
}

/// The classifier's weights, its `members` one after another: each `w1` [hidden × dims] and `b1` [hidden], then
/// `w2` [domains × hidden] and `b2` [domains] (with no hidden layer, `w2` is [domains × dims] and `w1`, `b1` are
/// empty).
#[derive(Clone, Debug)]
pub struct Mlp {
    pub members: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl Mlp {
    /// Each domain's probability for the unit vector `v` (scaled by `scale` first), its members' averaged.
    pub fn probs(&self, v: &[f32], scale: f32) -> Vec<f32> {
        let k = self.members.max(1);
        let (hidden, nd) = (self.b1.len() / k, self.b2.len() / k);
        let x: Vec<f32> = v.iter().map(|a| a * scale).collect();
        let mut out = vec![0f32; nd];
        for m in 0..k {
            let h: Vec<f32> = if hidden == 0 {
                x.clone()
            } else {
                self.w1[m * hidden * x.len()..][..hidden * x.len()].chunks(x.len()).zip(&self.b1[m * hidden..][..hidden]).map(|(row, b)| (dot(row, &x) + b).max(0.0)).collect()
            };
            let logits: Vec<f32> = self.w2[m * nd * h.len()..][..nd * h.len()].chunks(h.len()).zip(&self.b2[m * nd..][..nd]).map(|(row, b)| dot(row, &h) + b).collect();
            let top = logits.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
            let sum: f32 = e.iter().sum();
            out.iter_mut().zip(e).for_each(|(o, x)| *o += x / sum / k as f32);
        }
        out
    }
}

/// Picked by the classifier's probabilities `p` and the centroids' scores `near` (both by domain), as `Classifier`
/// says.
pub fn pick_classified(p: &[f32], near: &[f32], threshold: f32, c: &Classifier) -> Vec<usize> {
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let Some(&top) = order.first() else { return vec![] };
    if near[top] < threshold && p[top] < c.sure {
        return vec![];
    }
    let mut out = vec![top];
    if let Some(&next) = order.get(1).filter(|&&n| p[n] >= c.mix * p[top] && near[n] >= threshold) {
        out.push(next);
    }
    out
}

/// The domains picked from `scores` (best first): the best, and any within the margin of it, if they clear the
/// cut-off; or under it, the best alone if it is a clear winner (`Settings::lead`).
pub fn pick(scores: &[(usize, f32)], s: &Settings) -> Vec<usize> {
    let Some(&(top, best)) = scores.first() else { return vec![] };
    if best < s.threshold {
        let next = scores.get(1).map_or(f32::MIN, |x| x.1);
        return if s.lead > 0.0 && best >= s.lead_floor && best - next >= s.lead { vec![top] } else { vec![] };
    }
    // Those mixed in clear the cut-off too, so a question just over it doesn't bring in domains just under.
    scores.iter().take_while(|x| x.1 >= (best - s.margin).max(s.threshold)).map(|x| x.0).collect()
}

/// A router's centroids with its settings, ready to score.
pub struct Index {
    pub file: RouterFile,
    pub centroids: Vec<f32>,
    /// The classifier, when `Settings::classifier` says there is one.
    pub classifier: Option<Mlp>,
}

impl Index {
    /// From router.json's bytes and router.safetensors' (an f16 `centroids` tensor of `[centroids, dims]`).
    pub fn load(json: &[u8], safetensors: &[u8]) -> Result<Self, String> {
        let file: RouterFile = serde_json::from_slice(json).map_err(|e| format!("router.json: {e}"))?;
        let centroids = read_f16(safetensors, "centroids")?;
        if centroids.len() != file.owner.len() * file.dims {
            return Err("router.safetensors doesn't match router.json".into());
        }
        let classifier = match &file.settings.classifier {
            None => None,
            Some(c) => {
                let (nd, d, n) = (file.domains.len(), file.dims, c.members.max(1));
                let m = if c.hidden == 0 {
                    Mlp { members: n, w1: vec![], b1: vec![], w2: read_f16(safetensors, "clf.w2")?, b2: read_f16(safetensors, "clf.b2")? }
                } else {
                    Mlp { members: n, w1: read_f16(safetensors, "clf.w1")?, b1: read_f16(safetensors, "clf.b1")?, w2: read_f16(safetensors, "clf.w2")?, b2: read_f16(safetensors, "clf.b2")? }
                };
                let k = if c.hidden == 0 { d } else { c.hidden };
                if m.w1.len() != n * c.hidden * d || m.b1.len() != n * c.hidden || m.w2.len() != n * nd * k || m.b2.len() != n * nd {
                    return Err("router.safetensors' classifier doesn't match router.json".into());
                }
                Some(m)
            }
        };
        Ok(Self { file, centroids, classifier })
    }

    /// Each domain's centroid score (the mean of its `near` nearest), by domain.
    fn near_by_domain(&self, v: &[f32]) -> Vec<f32> {
        let f = &self.file;
        let mut out = vec![f32::MIN; f.domains.len()];
        for (d, x) in scores(&self.centroids, &f.owner, f.domains.len(), v, f.settings.near) {
            out[d] = x;
        }
        out
    }

    /// The domains picked and every domain's score (best first), as indices into `file.domains`. The earlier
    /// turns count (`context`), so a vague follow-up ("why is that?") keeps the topic before it. But when they make
    /// it small talk (`Settings::is_talk`) and the latest turn by itself (`last`) clears the cut-off for a domain
    /// of a topic, the latest turn decides: a question after "Hey, how are you?" goes to its own domain.
    ///
    /// With a classifier, the scores are its probabilities, and the same holds with the classifier's likeliest domain
    /// in place of the best-scoring one (the latest turn's domain must clear the cut-off by its centroids).
    pub fn route(&self, context: &[f32], last: Option<&[f32]>) -> (Vec<usize>, Vec<(usize, f32)>) {
        let f = &self.file;
        if let (Some(c), Some(m)) = (&f.settings.classifier, &self.classifier) {
            let talk_d = |d: usize| f.settings.is_talk(&f.domains[d]);
            let best = |p: &[f32]| (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0);
            let (mut p, mut near) = (m.probs(context, c.scale), self.near_by_domain(context));
            if let Some(last) = last.filter(|_| talk_d(best(&p))) {
                let (q, nq) = (m.probs(last, c.scale), self.near_by_domain(last));
                let k = best(&q);
                if !talk_d(k) && nq[k] >= f.settings.threshold {
                    (p, near) = (q, nq);
                }
            }
            let mut s: Vec<(usize, f32)> = p.iter().copied().enumerate().collect();
            s.sort_by(|a, b| b.1.total_cmp(&a.1));
            return (pick_classified(&p, &near, f.settings.threshold, c), s);
        }
        let talk = |x: &(usize, f32)| f.settings.is_talk(&f.domains[x.0]);
        let score = |v: &[f32]| scores(&self.centroids, &f.owner, f.domains.len(), v, f.settings.near);
        let mut s = score(context);
        if let Some(last) = last.filter(|_| s.first().is_some_and(talk)) {
            let alone = score(last);
            if alone.first().is_some_and(|x| x.1 >= f.settings.threshold && !talk(x)) {
                s = alone;
            }
        }
        (pick(&s, &f.settings), s)
    }

    /// `POST /route`'s answer: `{picked: [{domain, score, name, path, files, bytes, rank}], scores: [{domain,
    /// score}], threshold, margin, ms}`. A picked domain without a package (one the base model answers for) has
    /// only domain and score: its share of the mix is the base model's.
    pub fn answer(&self, context: &[f32], last: Option<&[f32]>) -> serde_json::Value {
        let t = std::time::Instant::now();
        let (picked, scores) = self.route(context, last);
        let f = &self.file;
        let score_of = |d: usize| scores.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        let picked: Vec<serde_json::Value> = picked
            .into_iter()
            .map(|d| {
                let mut p = serde_json::json!({ "domain": f.domains[d], "score": score_of(d) });
                if let Some(pkg) = f.packages.get(&f.domains[d]).filter(|_| !f.settings.base_only.contains(&f.domains[d])) {
                    if let (serde_json::Value::Object(p), serde_json::Value::Object(q)) = (&mut p, serde_json::json!(pkg)) {
                        p.extend(q);
                    }
                }
                p
            })
            .collect();
        let scores: Vec<serde_json::Value> = scores.iter().map(|&(d, x)| serde_json::json!({ "domain": f.domains[d], "score": x })).collect();
        // With a classifier the scores are probabilities, and the cut-off is on the centroids: "scored" says which.
        serde_json::json!({
            "picked": picked, "scores": scores, "threshold": f.settings.threshold, "margin": f.settings.margin,
            "scored": if f.settings.classifier.is_some() { "classifier" } else { "centroids" },
            "ms": t.elapsed().as_secs_f64() * 1e3,
        })
    }
}

/// A request that can't be answered, with the HTTP status to give.
#[derive(Debug)]
pub struct RouteError {
    pub status: u16,
    pub message: String,
}

impl RouteError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    /// The answer's body: `{"error": message}`.
    pub fn body(&self) -> String {
        serde_json::json!({ "error": self.message }).to_string()
    }
}

/// The largest request body taken: two vectors of 256 numbers at five decimals are about 4.4 KB.
pub const MAX_BODY: usize = 40_000;

#[derive(Deserialize)]
struct Request {
    embedder: Option<String>,
    context: Option<Vec<f64>>,
    last: Option<Vec<f64>>,
}

/// The vectors of a request body, `{"embedder": name, "context": [dims numbers], "last": [dims numbers] or null}`,
/// normalised. `embedder` must be the file router.json names, else the vectors don't compare with the centroids:
/// 409, and the client fetches router.json again.
pub fn parse_request(body: &[u8], index: &Index) -> Result<(Vec<f32>, Option<Vec<f32>>), RouteError> {
    if body.len() > MAX_BODY {
        return Err(RouteError::new(400, "request too large"));
    }
    let req: Request = serde_json::from_slice(body).map_err(|_| RouteError::new(400, r#"body must be JSON: {"embedder", "context", "last"}"#))?;
    let want = &index.file.settings.embedder;
    if req.embedder.as_ref() != Some(want) {
        return Err(RouteError::new(409, format!("vectors must come from {want} (see router/router.json)")));
    }
    let dims = index.file.dims;
    let vector = |v: Vec<f64>, name: &str| -> Result<Vec<f32>, RouteError> {
        if v.len() != dims || !v.iter().all(|x| x.is_finite()) {
            return Err(RouteError::new(400, format!(r#""{name}" must be {dims} numbers"#)));
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n == 0.0 {
            return Err(RouteError::new(400, format!(r#""{name}" is all zeros"#)));
        }
        Ok(v.iter().map(|x| (x / n) as f32).collect())
    };
    let context = vector(req.context.ok_or_else(|| RouteError::new(400, r#""context" is missing"#))?, "context")?;
    let last = req.last.map(|v| vector(v, "last")).transpose()?;
    Ok((context, last))
}

/// The f16 tensor `name` of a safetensors file, as f32.
fn read_f16(b: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let bad = || format!("not a safetensors file with an F16 tensor {name}");
    let len = u64::from_le_bytes(b.get(..8).ok_or_else(bad)?.try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(b.get(8..8 + len).ok_or_else(bad)?).map_err(|_| bad())?;
    let t = &header[name];
    if t["dtype"] != "F16" {
        return Err(bad());
    }
    let (start, end) = (t["data_offsets"][0].as_u64().ok_or_else(bad)? as usize, t["data_offsets"][1].as_u64().ok_or_else(bad)? as usize);
    let data = b.get(8 + len + start..8 + len + end).ok_or_else(bad)?;
    Ok(data.chunks_exact(2).map(|h| f16(u16::from_le_bytes([h[0], h[1]]))).collect())
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = (if h & 0x8000 != 0 { -1.0 } else { 1.0 }, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 if m != 0.0 => f32::NAN,
        31 => s * f32::INFINITY,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> Index {
        // Two domains in 2-D: "a" along x (with a package), "talk" along y (base only).
        let json = serde_json::json!({
            "embedder": "e.bin", "tokenizer": "t", "decay": 0.5, "threshold": 0.5, "margin": 0.02, "base_only": ["talk"],
            "dims": 2, "domains": ["a", "talk"], "owner": [0, 1],
            "packages": { "a": { "name": "a-r2", "path": "packs/a-r2-1", "files": ["pack.json"], "bytes": 1, "rank": 2 } },
        });
        let data: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0].iter().flat_map(|&x| if x == 1.0 { 0x3c00u16 } else { 0 }.to_le_bytes()).collect();
        let header = serde_json::json!({ "centroids": { "dtype": "F16", "shape": [2, 2], "data_offsets": [0, data.len()] } }).to_string();
        let st = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat();
        Index::load(json.to_string().as_bytes(), &st).unwrap()
    }

    /// A safetensors file of f16 tensors.
    fn safetensors(tensors: &[(&str, &[f32], &[usize])]) -> Vec<u8> {
        let to16 = |x: f32| -> u16 {
            // Exact for the small values the tests use: 0, ±1, ±2, ±4 and 0.5.
            if x == 0.0 { return 0 }
            let (sign, a) = (if x < 0.0 { 0x8000u16 } else { 0 }, x.abs());
            sign | (((a.log2().round() as i32 + 15) as u16) << 10)
        };
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, v, shape) in tensors {
            let start = data.len();
            data.extend(v.iter().flat_map(|&x| to16(x).to_le_bytes()));
            header.insert(name.to_string(), serde_json::json!({ "dtype": "F16", "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let h = serde_json::Value::Object(header).to_string();
        [&(h.len() as u64).to_le_bytes()[..], h.as_bytes(), &data].concat()
    }

    #[test]
    fn a_classifier_says_which_domain_and_the_centroids_whether() {
        // The two domains of `index()`, with a linear classifier that favours the axis the vector is nearer to.
        let mut json: serde_json::Value = serde_json::json!({
            "embedder": "e.bin", "tokenizer": "t", "decay": 0.5, "threshold": 0.5, "margin": 0.02, "base_only": ["talk"],
            "classifier": { "hidden": 0, "scale": 1.0, "sure": 2.0, "mix": 2.0 },
            "dims": 2, "domains": ["a", "talk"], "owner": [0, 1],
        });
        let st = safetensors(&[("centroids", &[1.0, 0.0, 0.0, 1.0], &[2, 2]), ("clf.w2", &[4.0, 0.0, 0.0, 4.0], &[2, 2]), ("clf.b2", &[0.0, 0.0], &[2])]);
        let ix = Index::load(json.to_string().as_bytes(), &st).unwrap();
        let (picked, s) = ix.route(&[1.0, 0.0], None);
        assert_eq!(picked, vec![0]);
        assert!((s[0].1 - 0.982_013_8).abs() < 1e-5, "scores are the classifier's probabilities: {s:?}");
        // Likeliest "talk", but near neither domain's centroids: nothing.
        assert!(ix.route(&[-1.0, 0.0], None).0.is_empty());
        // ... unless the classifier is sure enough.
        json["classifier"]["sure"] = serde_json::json!(0.5);
        let ix = Index::load(json.to_string().as_bytes(), &st).unwrap();
        assert_eq!(ix.route(&[-1.0, 0.0], None).0, vec![1]);
        // Two about as likely, both near their centroids: both, when `mix` lets the second in.
        let v = [0.7071f32, 0.7071];
        assert_eq!(ix.route(&v, None).0.len(), 1);
        json["classifier"]["mix"] = serde_json::json!(0.9);
        let ix = Index::load(json.to_string().as_bytes(), &st).unwrap();
        assert_eq!(ix.route(&v, None).0.len(), 2);
        // After small talk, a question that is near its own domain decides.
        assert_eq!(ix.route(&[0.3, 0.954], Some(&[0.95, 0.31])).0, vec![0]);
        assert_eq!(ix.answer(&[1.0, 0.0], None)["scored"], "classifier");
        // Weights that don't match the domains are refused.
        let bad = safetensors(&[("centroids", &[1.0, 0.0, 0.0, 1.0], &[2, 2]), ("clf.w2", &[4.0, 0.0], &[1, 2]), ("clf.b2", &[0.0], &[1])]);
        assert!(Index::load(json.to_string().as_bytes(), &bad).is_err());
        // A router.json from before has no classifier, and writes none back.
        assert!(index().classifier.is_none());
        assert!(serde_json::to_value(&index().file.settings).unwrap().get("classifier").is_none());
    }

    #[test]
    fn a_hidden_layer() {
        // One hidden unit that passes x on (ReLU), and a second that is always off.
        let m = Mlp { members: 1, w1: vec![1.0, 0.0, -1.0, -1.0], b1: vec![0.0, -1.0], w2: vec![2.0, 0.0, -2.0, 0.0], b2: vec![0.0, 0.0] };
        let p = m.probs(&[1.0, 0.0], 1.0);
        assert!((p[0] - 1.0 / (1.0 + (-4f32).exp())).abs() < 1e-6, "{p:?}");
        assert!((m.probs(&[-1.0, 0.0], 1.0)[0] - 0.5).abs() < 1e-6);
        // Two members, the second sure of the other domain: their probabilities averaged.
        let two = Mlp { members: 2, w1: [m.w1.clone(), m.w1.clone()].concat(), b1: [m.b1.clone(), m.b1.clone()].concat(), w2: [m.w2.clone(), vec![-2.0, 0.0, 2.0, 0.0]].concat(), b2: vec![0.0; 4] };
        assert!((two.probs(&[1.0, 0.0], 1.0)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn f16_decodes() {
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x3555), 0.333_251_95);
    }

    #[test]
    fn routes_and_answers() {
        let ix = index();
        let a = ix.answer(&[1.0, 0.0], None);
        assert_eq!(a["picked"][0]["domain"], "a");
        assert_eq!(a["picked"][0]["path"], "packs/a-r2-1");
        // Small talk gets the base model: no package fields.
        let t = ix.answer(&[0.0, 1.0], None);
        assert_eq!(t["picked"][0]["domain"], "talk");
        assert!(t["picked"][0].get("path").is_none());
        // Under the cut-off: nothing.
        assert!(ix.answer(&[-1.0, 0.0], None)["picked"].as_array().unwrap().is_empty());
        // A question after small talk goes to its own domain.
        let c = [0.3f32, 0.954];
        assert_eq!(ix.route(&c, Some(&[0.95, 0.31])).0, vec![0]);
        assert_eq!(ix.route(&c, None).0, vec![1]);
    }

    #[test]
    fn small_talk_with_a_package_lets_the_question_decide() {
        // "talk" answered by a package of its own instead of the base: it is picked with its package, and a question
        // after it still goes to its own domain.
        let mut ix = index();
        ix.file.settings.base_only.clear();
        ix.file.packages.insert("talk".into(), Published { name: "talk-r2".into(), path: "packs/talk-r2-1".into(), files: vec!["pack.json".into()], bytes: 1, rank: 2 });
        let c = [0.3f32, 0.954];
        assert_eq!(ix.route(&c, Some(&[0.95, 0.31])).0, vec![1]);
        ix.file.settings.talk = vec!["talk".into()];
        assert_eq!(ix.answer(&[0.0, 1.0], None)["picked"][0]["path"], "packs/talk-r2-1");
        assert_eq!(ix.route(&c, Some(&[0.95, 0.31])).0, vec![0]);
        // Small talk after small talk stays.
        assert_eq!(ix.route(&c, Some(&[0.2, 0.98])).0, vec![1]);
        // A router.json from before has neither field, and writes neither back.
        let st: Settings = serde_json::from_value(serde_json::json!({ "embedder": "e", "tokenizer": "t", "decay": 0.5, "threshold": 0.4, "margin": 0.02 })).unwrap();
        assert!(st.talk.is_empty() && serde_json::to_value(&st).unwrap().get("talk").is_none());
    }

    #[test]
    fn scores_by_the_mean_of_the_nearest_centroids() {
        // Domain 0 has one centroid on v and two far off; domain 1 three a little off.
        let v = [1.0f32, 0.0];
        let c = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.9, 0.436, 0.9, 0.436, 0.9, 0.436];
        let owner = [0, 0, 0, 1, 1, 1];
        assert_eq!(scores(&c, &owner, 2, &v, 1)[0].0, 0);
        let s = scores(&c, &owner, 2, &v, 3);
        assert_eq!(s[0].0, 1);
        assert!((s[0].1 - 0.9).abs() < 1e-6 && (s[1].1 - 1.0 / 3.0).abs() < 1e-6);
        // A router.json from before `near` scores by the nearest alone.
        let st: Settings = serde_json::from_value(serde_json::json!({ "embedder": "e", "tokenizer": "t", "decay": 0.5, "threshold": 0.4, "margin": 0.02 })).unwrap();
        assert_eq!(st.near, 1);
    }

    #[test]
    fn clear_winners_under_the_cut_off() {
        let mut s: Settings = serde_json::from_value(serde_json::json!({ "embedder": "e", "tokenizer": "t", "decay": 0.5, "threshold": 0.4, "margin": 0.02 })).unwrap();
        let scores = [(2, 0.39), (5, 0.30), (1, 0.2)];
        // Off unless set (a router.json from before has neither field).
        assert!(pick(&scores, &s).is_empty());
        s.lead = 0.05;
        s.lead_floor = 0.3;
        assert_eq!(pick(&scores, &s), vec![2]);
        // Not clear: too close to the next, or too low.
        assert!(pick(&[(2, 0.39), (5, 0.36)], &s).is_empty());
        assert!(pick(&[(2, 0.29), (5, 0.1)], &s).is_empty());
        // Over the cut-off nothing changes: the margin still mixes in close ones.
        assert_eq!(pick(&[(2, 0.5), (5, 0.49)], &s), vec![2, 5]);
    }

    #[test]
    fn checks_requests() {
        let ix = index();
        let ok = parse_request(br#"{"embedder": "e.bin", "context": [3, 4], "last": null}"#, &ix).unwrap();
        assert_eq!(ok.0, vec![0.6, 0.8]);
        assert!(ok.1.is_none());
        assert_eq!(parse_request(br#"{"embedder": "old.bin", "context": [1, 0]}"#, &ix).unwrap_err().status, 409);
        assert_eq!(parse_request(br#"{"turns": ["hi"]}"#, &ix).unwrap_err().status, 409);
        assert_eq!(parse_request(br#"{"embedder": "e.bin", "context": [1, 0, 0]}"#, &ix).unwrap_err().status, 400);
        assert_eq!(parse_request(br#"{"embedder": "e.bin", "context": [0, 0]}"#, &ix).unwrap_err().status, 400);
        assert_eq!(parse_request(b"nope", &ix).unwrap_err().status, 400);
    }
}
