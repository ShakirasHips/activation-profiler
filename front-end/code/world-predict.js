// What should be seen, predicted from what was asked for (2026-11-17; docs/packages.md, *A predictor from each
// expectation*). Each expectation the chat holds (world.js) and each thing seen when the page was used
// (page-check.js's claims) is a vector from the router's embedder, which the chat already has; a small trained
// predictor (world-predictor.bin, scripts/intent_jepa.py: 256 -> 512 -> 256, and a linear head on the claims' side)
// turns an expectation into where the observation that shows it should be, and the nearest thing seen is that
// expectation's evidence. It only points: the judge's verdicts decide what is written again. The file names the
// embedder it was trained on, and is used with no other.

const f16 = (h) => {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
};

/** world-predictor.bin: a JSON header's length and the header ({embedder, dims, hidden, out}), then float16s. */
export function parsePredictor(buf) {
  const bytes = new Uint8Array(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.byteLength);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = dv.getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + n)));
  let off = 4 + n;
  const take = (len) => {
    const a = new Float32Array(len);
    for (let i = 0; i < len; i++) a[i] = f16(dv.getUint16(off + i * 2, true));
    off += len * 2;
    return a;
  };
  const { dims, hidden, out } = head;
  return { ...head, mean: take(dims), std: take(dims), w1: take(hidden * dims), b1: take(hidden), w2: take(out * hidden), b2: take(out), tw: take(out * dims), tb: take(out) };
}

// GELU as PyTorch's (x Φ(x)), its erf by Abramowitz and Stegun's 7.1.26 (within 1.5e-7).
function gelu(x) {
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return 0.5 * x * (1 + (x < 0 ? -erf : erf));
}
function linear(w, b, x, rows) {
  const cols = x.length, y = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = b[r];
    for (let c = 0; c < cols; c++) s += w[r * cols + c] * x[c];
    y[r] = s;
  }
  return y;
}
function unit(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}
const standard = (p, v) => v.map((x, i) => (x - p.mean[i]) / p.std[i]);

/** Where the observation that shows an expectation should be (from the expectation's vector). */
export const predicted = (p, v) => unit(linear(p.w2, p.b2, linear(p.w1, p.b1, standard(p, v), p.hidden).map(gelu), p.out));
/** An observation's vector on the same side. */
export const observed = (p, v) => unit(linear(p.tw, p.tb, standard(p, v), p.out));

/** For each expectation's vector, the nearest of the observations' vectors: `{ claim, score }` (the claim's place
 *  in the list, and the cosine between it and what was predicted), or null with nothing observed. */
export function nearest(p, expectations, claims) {
  const seen = claims.map((c) => observed(p, c));
  return expectations.map((e) => {
    const want = predicted(p, e);
    let best = null;
    seen.forEach((s, i) => {
      let dot = 0;
      for (let d = 0; d < s.length; d++) dot += s[d] * want[d];
      if (!best || dot > best.score) best = { claim: i, score: dot };
    });
    return best;
  });
}
