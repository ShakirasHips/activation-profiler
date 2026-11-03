// The router's scoring on the device: what the server's POST /route does (`back-end/router-core`), from the same
// router.json and router.safetensors (the domains' centroids, f16). The chat uses it when packages are picked on
// the device (every package downloaded, so nothing about a question leaves it) and when the server can't be reached.

/** f16 bits as a number. */
function f16(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** The F16 tensor `name` of a safetensors file, as a Float32Array. */
export function readF16(buffer, name) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer instanceof ArrayBuffer ? buffer : bytes.buffer, bytes.byteOffset);
  const len = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  const t = header[name];
  if (t?.dtype !== 'F16') throw new Error(`not a safetensors file with an F16 tensor ${name}`);
  const [start, end] = t.data_offsets;
  const out = new Float32Array((end - start) / 2);
  for (let i = 0; i < out.length; i++) out[i] = f16(view.getUint16(8 + len + start + 2 * i, true));
  return out;
}

/** Every domain's score (the mean cosine to `v` of its `near` nearest centroids), best first: [[domain, score]]. */
export function scores(centroids, owner, nDomains, v, near = 1) {
  near = Math.max(1, near);
  const best = Array.from({ length: nDomains }, () => []);
  const dims = v.length;
  for (let c = 0; c < owner.length; c++) {
    // In f32, as router-core adds them, so scores match the server's to the bit.
    let x = 0;
    for (let d = 0; d < dims; d++) x = Math.fround(x + Math.fround(centroids[c * dims + d] * v[d]));
    const b = best[owner[c]];
    if (b.length < near || x > b[b.length - 1]) {
      let at = 0;
      while (at < b.length && b[at] >= x) at++;
      b.splice(at, 0, x);
      b.length = Math.min(b.length, near);
    }
  }
  const s = best.map((b, d) => [d, b.length ? Math.fround(b.reduce((a, x) => Math.fround(a + x), 0) / b.length) : -Infinity]);
  return s.sort((a, b) => b[1] - a[1]);
}

/** The domains picked from `scores` (best first): the best and any within the margin, if they clear the cut-off;
 *  under it, the best alone if it is a clear winner (`lead`, `lead_floor`). */
export function pick(scores, s) {
  if (!scores.length) return [];
  const [top, best] = scores[0];
  if (best < s.threshold) {
    const next = scores[1]?.[1] ?? -Infinity;
    return s.lead > 0 && best >= s.lead_floor && best - next >= s.lead ? [top] : [];
  }
  const floor = Math.max(best - s.margin, s.threshold);
  const out = [];
  for (const [d, x] of scores) {
    if (x < floor) break;
    out.push(d);
  }
  return out;
}

/** Picked by a classifier's probabilities `p` and the centroids' scores `near` (both by domain), as router-core's
 *  `pick_classified`: the likeliest when its centroid clears `threshold` or it is `c.sure` of it, and the next when it
 *  has `c.mix` of the best's probability and clears the cut-off too. */
export function pickClassified(p, near, threshold, c) {
  const order = Array.from(p, (_, d) => d).sort((a, b) => p[b] - p[a]);
  const top = order[0];
  const f = Math.fround;
  if (top === undefined || (near[top] < f(threshold) && p[top] < f(c.sure))) return [];
  const next = order[1];
  return next !== undefined && p[next] >= f(f(c.mix) * p[top]) && near[next] >= f(threshold) ? [top, next] : [top];
}

/** The classifier's probability of each domain for the unit vector `v`, its `members` averaged (router-core's
 *  `Mlp::probs`, in f32). */
export function classify(m, v) {
  const f = Math.fround;
  const k = m.members || 1, nd = m.b2.length / k, hidden = m.hidden || 0;
  const x = Array.from(v, (a) => f(a * m.scale));
  const out = new Array(nd).fill(0);
  for (let mm = 0; mm < k; mm++) {
    let h = x;
    if (hidden) {
      h = new Array(hidden);
      for (let j = 0; j < hidden; j++) {
        const row = (mm * hidden + j) * x.length;
        let s = 0;
        for (let i = 0; i < x.length; i++) s = f(s + f(m.w1[row + i] * x[i]));
        h[j] = Math.max(f(s + m.b1[mm * hidden + j]), 0);
      }
    }
    const logits = new Array(nd);
    for (let d = 0; d < nd; d++) {
      const row = (mm * nd + d) * h.length;
      let s = 0;
      for (let i = 0; i < h.length; i++) s = f(s + f(m.w2[row + i] * h[i]));
      logits[d] = f(s + m.b2[mm * nd + d]);
    }
    const top = Math.max(...logits);
    const e = logits.map((l) => f(Math.exp(f(l - top))));
    const sum = e.reduce((a, b) => f(a + b), 0);
    for (let d = 0; d < nd; d++) out[d] = f(out[d] + f(f(e[d] / sum) / k));
  }
  return out;
}

const normalised = (v) => {
  const n = Math.hypot(...v);
  return n > 0 ? Float32Array.from(v, (x) => x / n) : Float32Array.from(v);
};

/** A router from router.json (parsed) and router.safetensors' bytes. */
export class LocalRouter {
  constructor(info, safetensors) {
    this.info = info;
    this.centroids = readF16(safetensors, 'centroids');
    if (this.centroids.length !== info.owner.length * info.dims) throw new Error("router.safetensors doesn't match router.json");
    this.settings = { threshold: info.threshold, margin: info.margin, near: info.near ?? 1, lead: info.lead ?? 0, lead_floor: info.lead_floor ?? 0 };
    this.baseOnly = new Set(info.base_only ?? []);
    // Small talk: the domains the base answers, and those of talking rather than a topic that have a package.
    this.talk = new Set([...this.baseOnly, ...(info.talk ?? [])]);
    // A classifier says which domain, the centroids whether (router-core's `Classifier`, since 2026-11-03).
    const c = info.classifier;
    if (c) {
      const k = c.hidden || info.dims, nd = info.domains.length, n = c.members || 1;
      this.clf = { ...c, members: n, w1: c.hidden ? readF16(safetensors, 'clf.w1') : null, b1: c.hidden ? readF16(safetensors, 'clf.b1') : [],
        w2: readF16(safetensors, 'clf.w2'), b2: readF16(safetensors, 'clf.b2') };
      if (this.clf.w2.length !== n * nd * k || this.clf.b2.length !== n * nd || (c.hidden && this.clf.w1.length !== n * c.hidden * info.dims))
        throw new Error("router.safetensors' classifier doesn't match router.json");
    }
  }

  /** The domains picked and every domain's score, as indices into `info.domains` (router-core's `Index::route`):
   *  when the earlier turns make it small talk and the latest turn alone clears the cut-off for a domain with a
   *  package, the latest turn decides. */
  route(context, last = null) {
    const { info, settings } = this;
    if (this.clf) {
      // With a classifier: its likeliest domain, the centroids saying whether (and after small talk, the latest turn
      // by itself decides when its own likeliest domain is near enough).
      const nd = info.domains.length;
      const near = (v) => {
        const o = new Array(nd).fill(-Infinity);
        for (const [d, x] of scores(this.centroids, info.owner, nd, normalised(v), settings.near)) o[d] = x;
        return o;
      };
      const best = (p) => p.reduce((b, x, d) => (x > p[b] ? d : b), 0);
      let p = classify(this.clf, normalised(context)), n = near(context);
      if (last && this.talk.has(info.domains[best(p)])) {
        const q = classify(this.clf, normalised(last)), nq = near(last), k = best(q);
        if (!this.talk.has(info.domains[k]) && nq[k] >= Math.fround(settings.threshold)) [p, n] = [q, nq];
      }
      const s = p.map((x, d) => [d, x]).sort((a, b) => b[1] - a[1]);
      return { picked: pickClassified(p, n, settings.threshold, this.clf), scores: s };
    }
    const talk = (x) => this.talk.has(info.domains[x[0]]);
    const score = (v) => scores(this.centroids, info.owner, info.domains.length, normalised(v), settings.near);
    let s = score(context);
    if (last && s.length && talk(s[0])) {
      const alone = score(last);
      if (alone.length && alone[0][1] >= settings.threshold && !talk(alone[0])) s = alone;
    }
    return { picked: pick(s, settings), scores: s };
  }

  /** What POST /route answers for these vectors: {picked: [{domain, score, name, path, files, bytes, rank}], scores:
   *  [{domain, score}], threshold, margin, ms}. A picked domain the base answers has only domain and score. */
  answer(context, last = null) {
    const t = performance.now();
    const { picked, scores } = this.route(context, last);
    const { domains, packages = {} } = this.info;
    const scoreOf = (d) => scores.find((x) => x[0] === d)?.[1] ?? 0;
    return {
      picked: picked.map((d) => {
        const p = { domain: domains[d], score: scoreOf(d) };
        const pkg = packages[domains[d]];
        return pkg && !this.baseOnly.has(domains[d]) ? { ...p, ...pkg } : p;
      }),
      scores: scores.map(([d, x]) => ({ domain: domains[d], score: x })),
      threshold: this.settings.threshold,
      margin: this.settings.margin,
      // With a classifier the scores are probabilities, and the cut-off is on the centroids.
      scored: this.clf ? 'classifier' : 'centroids',
      ms: performance.now() - t,
    };
  }

  /** The published packages, one per domain with one (not those the base answers): [{domain, name, path, files,
   *  bytes, rank}]. */
  packages() {
    return Object.entries(this.info.packages ?? {}).filter(([d]) => !this.baseOnly.has(d)).map(([domain, p]) => ({ domain, ...p }));
  }
}
