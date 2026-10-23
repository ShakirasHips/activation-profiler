// Picks the domain packages a conversation needs, as `src/router.rs` does: the user turns are embedded with
// potion-base-8M at 4 bits (`faq/faq.js` reads it and tokenizes exactly as Hugging Face does), each earlier turn
// weighted `decay` times the next, and each domain scores by the cosine to its nearest centroid. The best domain
// and any within `margin` of it are picked, none if the best is under `threshold`.
//
// The router is three files, written by `activation-profiler pack-publish` into <site>/router/: router.json,
// router.safetensors (f16 centroids) and the embedder. No dependencies; runs in Node and browsers.
import { parseModel, embed } from '../faq/faq.js';

function f16(h) {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// The f16 tensor `name` of a safetensors file, as a Float32Array.
function readF16(buf, name) {
  const bytes = new Uint8Array(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.byteLength);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const len = Number(dv.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  const t = header[name];
  if (!t || t.dtype !== 'F16') throw new Error(`no F16 tensor ${name}`);
  const [start, end] = t.data_offsets, out = new Float32Array((end - start) / 2);
  for (let i = 0; i < out.length; i++) out[i] = f16(dv.getUint16(8 + len + start + i * 2, true));
  return out;
}

// `files`: { json: router.json's text, centroids: router.safetensors, embedder: the embedder's bytes }.
export function loadRouter({ json, centroids, embedder }) {
  const r = JSON.parse(json);
  const model = parseModel(embedder);
  if (model.dims !== r.dims) throw new Error(`embedder has ${model.dims} dimensions, router ${r.dims}`);
  const c = readF16(centroids, 'centroids');
  if (c.length !== r.owner.length * r.dims) throw new Error('centroids do not match router.json');
  return { ...r, model, centroids: c };
}

export function embedTurns(model, turns, decay) {
  const v = new Float32Array(model.dims);
  let w = 1;
  for (let i = turns.length - 1; i >= 0 && w >= 1e-3; i--, w *= decay) {
    const e = embed(model, turns[i]);
    for (let d = 0; d < v.length; d++) v[d] += w * e[d];
  }
  let n = 0;
  for (let d = 0; d < v.length; d++) n += v[d] * v[d];
  n = Math.sqrt(n);
  if (n > 0) for (let d = 0; d < v.length; d++) v[d] /= n;
  return v;
}

// { picked: [{ domain, score, name, path, files, bytes, rank }], scores: [{ domain, score }], threshold, margin }.
// A picked domain without a package (one the base model answers for) has only domain and score: its share of the
// mix is the base model's.
export function route(router, turns) {
  const { dims, domains, owner, centroids, threshold, margin, packages = {} } = router;
  const v = embedTurns(router.model, turns, router.decay);
  const best = domains.map(() => -Infinity);
  for (let i = 0; i < owner.length; i++) {
    let s = 0;
    for (let d = 0; d < dims; d++) s += centroids[i * dims + d] * v[d];
    best[owner[i]] = Math.max(best[owner[i]], s);
  }
  const scores = domains.map((domain, i) => ({ domain, score: best[i] })).sort((a, b) => b.score - a.score);
  const top = scores[0]?.score ?? -Infinity;
  const picked = top < threshold ? [] : scores
    .filter((s) => s.score >= top - margin)
    .map((s) => ({ ...s, ...packages[s.domain] }));
  return { picked, scores, threshold, margin };
}

// What a request may hold: the user turns, oldest first.
export const LIMITS = { turns: 8, chars: 8000, body: 80000 };

// Checks and trims a request body ({ turns: [...] }); returns the turns or throws a message for a 400.
export function parseRequest(body) {
  if (body.length > LIMITS.body) throw new Error('request too large');
  let req;
  try {
    req = JSON.parse(body);
  } catch {
    throw new Error('body must be JSON: {"turns": ["..."]}');
  }
  const turns = req?.turns;
  if (!Array.isArray(turns) || !turns.length || turns.some((t) => typeof t !== 'string')) throw new Error('"turns" must be a non-empty list of strings');
  return turns.slice(-LIMITS.turns).map((t) => t.slice(0, LIMITS.chars));
}
