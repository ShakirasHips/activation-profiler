// A next-word guesser in plain JavaScript: a tiny Llama distilled from a bigger model, the teacher's
// tokenizer, and the word search, as in the GUI's "try a student". Reads guesser.bin, written by
// `activation-profiler web-export` (src/web.rs describes the file). Runs in a page, a worker or Node.
//
//   const g = await loadGuesser('guesser.bin');
//   g.suggest('I\'ll see you at the ')        // → { words: [...], ms }
//   g.continueText('I\'ll see you at the ')   // → { text: ' end of the day.', ms }
// Both take { temperature }: above 1 flattens the model's predictions (bolder words), below 1 sharpens them.

export async function loadGuesser(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`loading ${url}: ${res.status} ${res.statusText}`);
  return new Guesser(await res.arrayBuffer());
}

import { MATVEC_WASM } from './matvec-wasm.js?v=6';

const TYPES = { i8: Int8Array, u8: Uint8Array, u16: Uint16Array, u32: Uint32Array, f32: Float32Array };
const MISSING = 0xffff;

/**
 * The blobs of guesser.bin (at byte `at` of `buffer`) as typed arrays over it, the header's metadata, and each blob
 * as it is listed with its bytes (`entries`, for `writeFile`).
 */
function readFile(buffer, at = 0) {
  const bytes = new Uint8Array(buffer, at);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'TNYG') throw new Error('not a guesser file');
  const len = new DataView(buffer, at).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  const base = at + Math.ceil((8 + len) / 8) * 8;
  const blobs = {};
  for (const b of header.blobs) {
    const n = b.shape.reduce((a, x) => a * x, 1);
    blobs[b.name] = new TYPES[b.dtype](buffer, base + b.offset, n);
  }
  const entries = header.blobs.map((b) => ({ ...b, bytes: new Uint8Array(buffer, base + b.offset, b.bytes) }));
  return { meta: header.meta, blobs, entries };
}

/** guesser.bin from its blobs: [{ name, dtype, shape, bytes (Uint8Array) }] and the header's metadata. */
function writeFile(meta, entries) {
  let offset = 0;
  const list = entries.map((e) => {
    offset = Math.ceil(offset / 8) * 8;
    const b = { name: e.name, dtype: e.dtype, shape: e.shape, offset, bytes: e.bytes.length };
    offset += e.bytes.length;
    return b;
  });
  const header = new TextEncoder().encode(JSON.stringify({ meta, blobs: list }));
  const base = Math.ceil((8 + header.length) / 8) * 8;
  const out = new Uint8Array(base + offset).fill(0x20, 8 + header.length, base);
  out.set(new TextEncoder().encode('TNYG'));
  new DataView(out.buffer).setUint32(4, header.length, true);
  out.set(header, 8);
  entries.forEach((e, i) => out.set(e.bytes, base + list[i].offset));
  return out.buffer;
}

/** 32-bit FNV-1a of a string's UTF-8 bytes, as `tiny::fnv1a`. */
function fnv1a(s) {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(s)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h;
}

/**
 * The hash buckets and weights a token's embedding sums, as `tiny::hash_features`: the whole token, then the
 * character trigrams, bigrams and single characters of `<token>`, at most `max`, each weighted 1/√count in f32.
 */
function hashFeatures(token, buckets, max) {
  const chars = ['<', ...token, '>'];
  const grams = [`#${token}`];
  for (const n of [3, 2, 1]) {
    for (let i = 0; i + n <= chars.length; i++) {
      if (n === 1 && (chars[i] === '<' || chars[i] === '>')) continue;
      grams.push(chars.slice(i, i + n).join(''));
    }
  }
  grams.length = Math.min(grams.length, max);
  const w = Math.fround(1 / Math.fround(Math.sqrt(grams.length)));
  const out = [];
  for (const g of grams) {
    const b = fnv1a(g) % buckets;
    const e = out.find((o) => o[0] === b);
    if (e) e[1] = Math.fround(e[1] + w);
    else out.push([b, w]);
  }
  return out;
}

/**
 * For a student with hashed embeddings (`meta.hash`), the same file with its embedding table worked out and the
 * rows it came from left out; any other file as it is. The table is computed as `page_table` in src/web.rs does,
 * in f32 and in the same order, then kept at int8 like the other matrices, so the page matches the Rust model.
 */
function withTable(buffer) {
  const { meta, blobs, entries } = readFile(buffer);
  if (!meta.hash || blobs['model.embed_tokens.weight']) return buffer;
  const { hidden_size: h, vocab_size: vocab } = meta.config;
  const [gq, gs, oq, os] = [blobs['hash.grams'], blobs['hash.grams.scale'], blobs['hash.own'], blobs['hash.own.scale']];
  const spell = blobs['tok.spell'], ends = blobs['tok.spell_ends'], dec = new TextDecoder();
  const q = new Int8Array(vocab * h), scales = new Float32Array(vocab), acc = new Float32Array(h);
  for (let i = 0; i < vocab; i++) {
    acc.fill(0);
    const token = dec.decode(spell.subarray(i ? ends[i - 1] : 0, ends[i]));
    for (const [b, w] of token ? hashFeatures(token, meta.hash.buckets, meta.hash.max_features) : []) {
      for (let j = 0; j < h; j++) acc[j] += Math.fround(w * Math.fround(gq[b * h + j] * gs[b]));
    }
    if (i < os.length) for (let j = 0; j < h; j++) acc[j] += Math.fround(oq[i * h + j] * os[i]);
    let m = 0;
    for (let j = 0; j < h; j++) m = Math.max(m, Math.abs(acc[j]));
    const s = Math.fround(m / 127) || 1;
    scales[i] = s;
    for (let j = 0; j < h; j++) {
      const v = Math.fround(acc[j] / s);
      q[i * h + j] = Math.max(-127, Math.min(127, Math.sign(v) * Math.round(Math.abs(v))));
    }
  }
  const kept = entries.filter((e) => !e.name.startsWith('hash.') && !e.name.startsWith('tok.spell'));
  kept.push({ name: 'model.embed_tokens.weight', dtype: 'i8', shape: [vocab, h], bytes: new Uint8Array(q.buffer) });
  kept.push({ name: 'model.embed_tokens.weight.scale', dtype: 'f32', shape: [vocab], bytes: new Uint8Array(scales.buffer) });
  return writeFile(meta, kept);
}

// ------------------------------------------------------------------------------------------- tokenizer

// GPT-2's pre-tokenizer: contractions, words, numbers, other symbols, and runs of space.
const PIECES = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/** The teacher's byte-level BPE tokenizer, giving student ids (0 for tokens the student doesn't keep). */
class Tokenizer {
  constructor(blobs, teacherVocab) {
    this.byteIds = blobs['tok.byte_ids'];
    const m = blobs['tok.merges'];
    // (left, right) → rank, and each rank's merged token.
    this.ranks = new Map();
    this.merged = new Uint16Array(m.length / 3);
    for (let r = 0; r < m.length / 3; r++) {
      const key = m[3 * r] * 65536 + m[3 * r + 1];
      if (!this.ranks.has(key)) this.ranks.set(key, r);
      this.merged[r] = m[3 * r + 2];
    }
    const teacherIds = blobs['tok.teacher_ids'];
    this.toStudent = new Uint16Array(teacherVocab);
    for (let i = 1; i < teacherIds.length; i++) if (teacherIds[i] !== MISSING) this.toStudent[teacherIds[i]] = i;
    this.utf8 = new TextEncoder();
    this.cache = new Map();
  }

  /** Teacher token ids for `text`, as the Hugging Face tokenizer gives them. */
  teacherIds(text) {
    const out = [];
    // Every digit is a piece of its own, then GPT-2's pieces within the rest.
    for (const part of text.split(/(\p{N})/u)) {
      if (!part) continue;
      for (const [piece] of part.matchAll(PIECES)) {
        let ids = this.cache.get(piece);
        if (!ids) {
          ids = this.bpe(piece);
          if (this.cache.size > 50000) this.cache.clear();
          this.cache.set(piece, ids);
        }
        out.push(...ids);
      }
    }
    return out;
  }

  /** Merges the bytes of one piece, lowest-ranked pair first (the leftmost of equals). */
  bpe(piece) {
    const ids = [];
    for (const b of this.utf8.encode(piece)) if (this.byteIds[b] !== MISSING) ids.push(this.byteIds[b]);
    for (;;) {
      let best = -1, rank = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < rank) [best, rank] = [i, r];
      }
      if (best < 0) return ids;
      ids.splice(best, 2, this.merged[rank]);
    }
  }

  studentIds(text) {
    return this.teacherIds(text).map((t) => this.toStudent[t]);
  }
}

/**
 * Splits typed text into the context to predict from and the half-typed last word: "the ca" gives
 * ["the", "ca"] and "the " gives ["the", ""]. The space before a word belongs to its first token.
 */
export function splitTyped(text) {
  let at = 0;
  for (const m of text.matchAll(/\P{Alphabetic}/gu)) at = m.index + m[0].length;
  const before = text.slice(0, at);
  return [before.endsWith(' ') ? before.slice(0, -1) : before, text.slice(at)];
}

// ------------------------------------------------------------------------------------------- model

/** Keys and values of one sequence's positions, layer by layer. A beam keeps only its own few positions and
 *  reads the rest from the context it continues (`parent`). */
class Seq {
  constructor(model, parent, cap) {
    this.parent = parent;
    this.start = parent ? parent.len : 0;
    this.len = this.start;
    this.cap = cap;
    const n = cap * model.kvDim;
    this.k = Array.from({ length: model.layers.length }, () => new Float32Array(n));
    this.v = Array.from({ length: model.layers.length }, () => new Float32Array(n));
  }

  /** A copy to continue differently (a beam's own positions are copied; the context is shared). */
  fork(model) {
    const s = new Seq(model, this.parent, this.cap);
    s.start = this.start;
    s.len = this.len;
    const used = (this.len - this.start) * model.kvDim;
    for (let l = 0; l < this.k.length; l++) {
      s.k[l].set(this.k[l].subarray(0, used));
      s.v[l].set(this.v[l].subarray(0, used));
    }
    return s;
  }
}

/** `out[r, o] = Σ_c W[o, c] · x[r, c]` for `rows` rows of `x`, with the int8 weights and their row scales, in
 *  JavaScript (when WebAssembly SIMD isn't available; see matvec.c). */
function jsMatvec(W, x, rows, out) {
  const { q, s, n, d } = W;
  for (let o = 0; o < n; o++) {
    const off = o * d, sc = s[o];
    let r = 0;
    // Four rows at a time, so each weight is read once for four products.
    for (; r + 3 < rows; r += 4) {
      const x0 = r * d, x1 = x0 + d, x2 = x1 + d, x3 = x2 + d;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let c = 0; c < d; c++) {
        const w = q[off + c];
        a0 += w * x[x0 + c];
        a1 += w * x[x1 + c];
        a2 += w * x[x2 + c];
        a3 += w * x[x3 + c];
      }
      out[r * n + o] = a0 * sc;
      out[(r + 1) * n + o] = a1 * sc;
      out[(r + 2) * n + o] = a2 * sc;
      out[(r + 3) * n + o] = a3 * sc;
    }
    for (; r < rows; r++) {
      const xo = r * d;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c = 0;
      for (; c + 3 < d; c += 4) {
        a0 += q[off + c] * x[xo + c];
        a1 += q[off + c + 1] * x[xo + c + 1];
        a2 += q[off + c + 2] * x[xo + c + 2];
        a3 += q[off + c + 3] * x[xo + c + 3];
      }
      for (; c < d; c++) a0 += q[off + c] * x[xo + c];
      out[r * n + o] = (a0 + a1 + a2 + a3) * sc;
    }
  }
}

/**
 * The WebAssembly version of `jsMatvec` (matvec.c), about 4× faster, with a memory holding the whole file (so
 * the weights are where it can read them) and room for the activations. Null where WebAssembly SIMD isn't
 * supported.
 */
function wasmKernel(file, scratchFloats) {
  try {
    const bytes = Uint8Array.from(atob(MATVEC_WASM), (c) => c.charCodeAt(0));
    if (!WebAssembly.validate(bytes)) return null;
    // The kernel's stack is below 1 MB.
    const fileAt = 1 << 20;
    const scratchAt = Math.ceil((fileAt + file.byteLength) / 64) * 64;
    const memory = new WebAssembly.Memory({ initial: Math.ceil((scratchAt + 4 * scratchFloats) / 65536) });
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });
    new Uint8Array(memory.buffer, fileAt, file.byteLength).set(new Uint8Array(file));
    const scratch = new Float32Array(memory.buffer, scratchAt, scratchFloats);
    return { memory, fileAt, scratch, matvec: exports.matvec, scores: exports.scores, mix: exports.mix };
  } catch {
    return null;
  }
}

function rmsNorm(x, rows, d, w, eps, out) {
  for (let r = 0; r < rows; r++) {
    let ss = 0;
    for (let c = 0; c < d; c++) ss += x[r * d + c] * x[r * d + c];
    const inv = 1 / Math.sqrt(ss / d + eps);
    for (let c = 0; c < d; c++) out[r * d + c] = x[r * d + c] * inv * w[c];
  }
}

/**
 * Floats of working memory a forward pass of up to `max_position_embeddings` rows needs, then room at the end for
 * the WebAssembly attention (`attnFloats`).
 */
function scratchFloats(c) {
  const hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
  const kv = (c.num_key_value_heads ?? c.num_attention_heads) * hd;
  const row = 4 * c.hidden_size + 2 * c.num_attention_heads * hd + 2 * kv + 2 * c.intermediate_size;
  return c.max_position_embeddings * row + c.hidden_size + c.vocab_size + 64 + attnFloats(c);
}

/** Room for the keys and values of twice `max_position_embeddings` positions, and one row's attention scores. */
function attnFloats(c) {
  const hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
  const kv = (c.num_key_value_heads ?? c.num_attention_heads) * hd;
  return 4 * c.max_position_embeddings * kv + c.num_attention_heads * c.max_position_embeddings;
}

class Model {
  /** `scratch`: working memory (`scratchFloats`), inside the kernel's memory when there is a `kernel`. */
  constructor(meta, blobs, kernel, scratch) {
    const c = meta.config;
    this.kernel = kernel;
    this.scratch = scratch;
    this.h = c.hidden_size;
    this.nh = c.num_attention_heads;
    this.nkv = c.num_key_value_heads ?? c.num_attention_heads;
    this.hd = c.head_dim ?? this.h / this.nh;
    this.inter = c.intermediate_size;
    this.vocab = c.vocab_size;
    this.eps = c.rms_norm_eps;
    this.maxPos = c.max_position_embeddings;
    this.kvDim = this.nkv * this.hd;
    // Scratch floats `forward` may use; the end is the attention kernel's (keys and values copied where it can
    // read them, then scores).
    this.work = scratch.length - attnFloats(c);
    if (kernel?.scores && kernel.mix && this.hd % 4 === 0) {
      const scores = this.nh * this.maxPos, kv = attnFloats(c) - scores, end = scratch.length;
      this.kvArea = scratch.subarray(end - scores - kv, end - scores);
      this.probs = scratch.subarray(end - scores);
    }
    const mat = (name) => {
      const q = blobs[name];
      const s = blobs[`${name}.scale`];
      if (!q || !s) throw new Error(`guesser.bin has no ${name}`);
      return { q, s, n: s.length, d: q.length / s.length };
    };
    this.embed = mat('model.embed_tokens.weight');
    this.head = c.tie_word_embeddings ? this.embed : mat('lm_head.weight');
    this.norm = blobs['model.norm.weight'];
    this.layers = Array.from({ length: c.num_hidden_layers }, (_, l) => {
      const p = `model.layers.${l}.`;
      return {
        q: mat(`${p}self_attn.q_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`),
        o: mat(`${p}self_attn.o_proj.weight`), gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`),
        down: mat(`${p}mlp.down_proj.weight`), ln1: blobs[`${p}input_layernorm.weight`], ln2: blobs[`${p}post_attention_layernorm.weight`],
      };
    });
    // A student whose layers each run several times in a row (`layer_repeat`) stores each layer once; every run is
    // an entry here, so it gets its own keys and values.
    const rep = c.layer_repeat ?? 1;
    if (rep > 1) this.layers = this.layers.flatMap((L) => Array(rep).fill(L));
    // Rotary embedding tables [position, hd / 2], rotating the halves of each head (as Llama does).
    const half = this.hd / 2;
    this.cos = new Float32Array(this.maxPos * half);
    this.sin = new Float32Array(this.maxPos * half);
    for (let i = 0; i < half; i++) {
      const f = Math.fround(1 / Math.pow(c.rope_theta, (2 * i) / this.hd));
      for (let p = 0; p < this.maxPos; p++) {
        const a = Math.fround(p * f);
        this.cos[p * half + i] = Math.cos(a);
        this.sin[p * half + i] = Math.sin(a);
      }
    }
  }

  matvec(W, x, rows, out) {
    if (this.kernel && W.d % 16 === 0) this.kernel.matvec(W.q.byteOffset, W.s.byteOffset, x.byteOffset, rows, W.n, W.d, out.byteOffset);
    else jsMatvec(W, x, rows, out);
  }

  /** Somewhere for `forward` to record what row `row` did: its FFN neuron activations [layer, neuron], each head's
   *  attention over the positions it sees [layer · heads + head], and the residual stream after each layer. */
  record(row) {
    return { row, ffn: new Float32Array(this.layers.length * this.inter), attn: [], resid: [] };
  }

  /** Logits for a residual-stream vector `v` read as the final layer's output (the "logit lens"). */
  lens(v) {
    const row = this.scratch.subarray(0, this.h), logits = this.scratch.subarray(this.h, this.h + this.vocab);
    rmsNorm(v, 1, this.h, this.norm, this.eps, row);
    this.matvec(this.head, row, 1, logits);
    return logits.slice();
  }

  /** What neuron `j` of layer `l` writes into the residual stream when it fires at +1: its down-projection column. */
  neuronOut(l, j) {
    const D = this.layers[l].down;
    return Float32Array.from({ length: this.h }, (_, o) => D.q[o * D.d + j] * D.s[o]);
  }

  /** Logits that adding `v` to the residual stream pushes towards, through the final norm's weights (the RMS
   *  scaling is left out: it scales every token alike). */
  pushes(v) {
    const row = this.scratch.subarray(0, this.h), logits = this.scratch.subarray(this.h, this.h + this.vocab);
    for (let c = 0; c < this.h; c++) row[c] = v[c] * this.norm[c];
    this.matvec(this.head, row, 1, logits);
    return logits.slice();
  }

  /**
   * Layer `l`'s attention for every row with the WebAssembly kernels, as the JavaScript loop in `forward` does it:
   * each sequence's keys and values are copied into the kernel's memory once, then each row's scores, a softmax
   * per head here, and the weighted sum of values. False (and nothing done) if they don't fit.
   */
  attendWasm(l, R, seqs, pos, next, q, att, rec) {
    const { nh, nkv, hd, kvDim, kernel } = this, rep = nh / nkv, area = this.kvArea;
    const placed = new Map();
    let at = 0;
    const place = (s) => {
      let p = placed.get(s);
      if (p) return p;
      const held = ((next.get(s) ?? s.len) - s.start) * kvDim;
      if (at + 2 * held > area.length) return null;
      area.set(s.k[l].subarray(0, held), at);
      area.set(s.v[l].subarray(0, held), at + held);
      p = { k: area.byteOffset + 4 * at, v: area.byteOffset + 4 * (at + held) };
      at += 2 * held;
      placed.set(s, p);
      return p;
    };
    const rows = [];
    for (let r = 0; r < R; r++) {
      const s = seqs[r], own = place(s), parent = s.parent ? place(s.parent) : null;
      if (!own || (s.parent && !parent)) return false;
      rows.push([own, parent]);
    }
    const scale = 1 / Math.sqrt(hd), p = this.probs;
    for (let r = 0; r < R; r++) {
      const s = seqs[r], n = pos[r] + 1, [own, parent] = rows[r];
      // Positions [0, start) are the parent's, [start, n) the sequence's own.
      const [a, n1, b, n2] = parent ? [parent, s.start, own, n - s.start] : [own, n, own, 0];
      kernel.scores(q.byteOffset + 4 * r * nh * hd, nh, rep, hd, kvDim, a.k, n1, b.k, n2, scale, p.byteOffset);
      for (let hh = 0; hh < nh; hh++) {
        const o = hh * n;
        let max = -Infinity, sum = 0;
        for (let j = 0; j < n; j++) if (p[o + j] > max) max = p[o + j];
        for (let j = 0; j < n; j++) sum += (p[o + j] = Math.exp(p[o + j] - max));
        for (let j = 0; j < n; j++) p[o + j] /= sum;
        if (rec && r === rec.row) rec.attn[l * nh + hh] = p.slice(o, o + n);
      }
      kernel.mix(p.byteOffset, nh, rep, hd, kvDim, a.v, n1, b.v, n2, att.byteOffset + 4 * r * nh * hd);
    }
    return true;
  }

  newSeq(parent = null, cap = this.maxPos) {
    return new Seq(this, parent, cap);
  }

  /**
   * Runs `tokens`, each continuing its sequence in `seqs` (a sequence's tokens in order), and adds their keys and
   * values. Returns the logits (Float32Array per row) of the rows in `want`. With `rec` ({row}), fills in what
   * that row did in each layer (see `Record`).
   */
  forward(tokens, seqs, want, rec = null) {
    const { h, nh, nkv, hd, inter, kvDim } = this;
    const R = tokens.length;
    const pos = new Int32Array(R);
    const next = new Map();
    for (let r = 0; r < R; r++) {
      const s = seqs[r];
      pos[r] = next.get(s) ?? s.len;
      next.set(s, pos[r] + 1);
      if (pos[r] >= this.maxPos) throw new Error(`more than ${this.maxPos} positions`);
      if (pos[r] - s.start >= s.cap) throw new Error('sequence is full');
    }
    // Working arrays, from the scratch memory (the kernel can only reach its own).
    let used = 0;
    const take = (n) => this.scratch.subarray(used, (used += n));
    const x = take(R * h);
    const e = this.embed;
    for (let r = 0; r < R; r++) {
      const off = tokens[r] * h, sc = e.s[tokens[r]];
      for (let c = 0; c < h; c++) x[r * h + c] = e.q[off + c] * sc;
    }
    const xn = take(R * h), q = take(R * nh * hd), k = take(R * kvDim), v = take(R * kvDim);
    const att = take(R * nh * hd), o = take(R * h), g = take(R * inter), u = take(R * inter);
    const row = take(h), logits = take(this.vocab);
    const scores = new Float64Array(this.maxPos);
    const scale = 1 / Math.sqrt(hd), half = hd / 2, rep = nh / nkv;
    const rope = (y, at, p) => {
      for (let i = 0; i < half; i++) {
        const a = y[at + i], b = y[at + half + i], cs = this.cos[p * half + i], sn = this.sin[p * half + i];
        y[at + i] = a * cs - b * sn;
        y[at + half + i] = b * cs + a * sn;
      }
    };
    this.layers.forEach((L, l) => {
      rmsNorm(x, R, h, L.ln1, this.eps, xn);
      this.matvec(L.q, xn, R, q);
      this.matvec(L.k, xn, R, k);
      this.matvec(L.v, xn, R, v);
      for (let r = 0; r < R; r++) {
        for (let hh = 0; hh < nh; hh++) rope(q, (r * nh + hh) * hd, pos[r]);
        for (let hh = 0; hh < nkv; hh++) rope(k, (r * nkv + hh) * hd, pos[r]);
        const s = seqs[r], at = (pos[r] - s.start) * kvDim;
        s.k[l].set(k.subarray(r * kvDim, (r + 1) * kvDim), at);
        s.v[l].set(v.subarray(r * kvDim, (r + 1) * kvDim), at);
      }
      // Each row attends to its sequence's positions up to its own: the context's, then its own.
      if (!(this.kvArea && this.attendWasm(l, R, seqs, pos, next, q, att, rec))) for (let r = 0; r < R; r++) {
        const s = seqs[r], n = pos[r] + 1;
        // Positions [from, to) are held by `owner`, from its own start.
        const parts = s.parent ? [[s.parent, 0, s.start], [s, s.start, n]] : [[s, 0, n]];
        for (let hh = 0; hh < nh; hh++) {
          const kv = Math.floor(hh / rep), qo = (r * nh + hh) * hd;
          let max = -Infinity;
          for (const [owner, from, to] of parts) {
            const ks = owner.k[l];
            for (let j = from; j < to; j++) {
              const ko = (j - owner.start) * kvDim + kv * hd;
              let dot = 0;
              for (let c = 0; c < hd; c++) dot += q[qo + c] * ks[ko + c];
              scores[j] = dot * scale;
              if (scores[j] > max) max = scores[j];
            }
          }
          let sum = 0;
          for (let j = 0; j < n; j++) sum += (scores[j] = Math.exp(scores[j] - max));
          if (rec && r === rec.row) rec.attn[l * nh + hh] = Float32Array.from(scores.subarray(0, n), (w) => w / sum);
          att.fill(0, qo, qo + hd);
          for (const [owner, from, to] of parts) {
            const vs = owner.v[l];
            for (let j = from; j < to; j++) {
              const vo = (j - owner.start) * kvDim + kv * hd, p = scores[j] / sum;
              for (let c = 0; c < hd; c++) att[qo + c] += p * vs[vo + c];
            }
          }
        }
      }
      this.matvec(L.o, att, R, o);
      for (let i = 0; i < R * h; i++) x[i] += o[i];
      rmsNorm(x, R, h, L.ln2, this.eps, xn);
      this.matvec(L.gate, xn, R, g);
      this.matvec(L.up, xn, R, u);
      for (let i = 0; i < R * inter; i++) g[i] = (g[i] / (1 + Math.exp(-g[i]))) * u[i];
      if (rec) rec.ffn.set(g.subarray(rec.row * inter, (rec.row + 1) * inter), l * inter);
      this.matvec(L.down, g, R, o);
      for (let i = 0; i < R * h; i++) x[i] += o[i];
      if (rec) rec.resid[l] = x.slice(rec.row * h, (rec.row + 1) * h);
    });
    for (const [s, n] of next) s.len = n;
    // The output layer for all wanted rows at once (the kernel reads each weight once for four rows), when they fit.
    const W = want.length, V = this.vocab;
    if (W > 1 && used + W * (h + V) <= this.work) {
      const rows = take(W * h), all = take(W * V);
      want.forEach((r, i) => rmsNorm(x.subarray(r * h, (r + 1) * h), 1, h, this.norm, this.eps, rows.subarray(i * h, (i + 1) * h)));
      this.matvec(this.head, rows, W, all);
      return want.map((_, i) => all.slice(i * V, (i + 1) * V));
    }
    return want.map((r) => {
      rmsNorm(x.subarray(r * h, (r + 1) * h), 1, h, this.norm, this.eps, row);
      this.matvec(this.head, row, 1, logits);
      return logits.slice();
    });
  }
}

/** Log-probabilities from `logits` at `temperature`. */
function logSoftmax(logits, temperature = 1) {
  return logSoftmaxMass(logits, temperature, null).lp;
}

/** Log-probabilities from `logits` at `temperature` (`lp`), and the total probability of the tokens `mask` marks. */
function logSoftmaxMass(logits, temperature, mask) {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
  let sum = 0, marked = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp((logits[i] - max) / temperature);
    sum += e;
    if (mask?.[i]) marked += e;
  }
  const z = Math.log(sum), lp = new Float64Array(n);
  for (let i = 0; i < n; i++) lp[i] = (logits[i] - max) / temperature - z;
  return { lp, mass: marked / sum };
}

/**
 * A token to write after `logits`, as the teacher wrote its training text: sampled at `temperature` among the
 * tokens at least `minP` times as likely as the likeliest (min-p), never UNK (id 0) or a token `banned` marks.
 * Temperature 0 takes the likeliest.
 */
function pick(logits, temperature, minP, banned) {
  let best = -1;
  for (let i = 1; i < logits.length; i++) if (!banned?.[i] && (best < 0 || logits[i] > logits[best])) best = i;
  if (temperature < 1e-3) return best;
  const floor = logits[best] + Math.log(minP);
  const w = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 1; i < logits.length; i++) if (!banned?.[i] && logits[i] >= floor) sum += (w[i] = Math.exp((logits[i] - logits[best]) / temperature));
  let r = Math.random() * sum;
  for (let i = 1; i < w.length; i++) if (w[i] > 0 && (r -= w[i]) <= 0) return i;
  return best;
}

// ------------------------------------------------------------------------------------------- guesser

export class Guesser {
  /** `buffer`: guesser.bin. `simd: false` keeps to plain JavaScript (for checking the WebAssembly kernel). */
  constructor(buffer, { simd = true } = {}) {
    // What was downloaded, before a hashed student's table is worked out.
    this.bytes = buffer.byteLength;
    buffer = withTable(buffer);
    let { meta, blobs } = readFile(buffer);
    const floats = scratchFloats(meta.config);
    const kernel = simd ? wasmKernel(buffer, floats) : null;
    // With the kernel, read the weights from its copy of the file.
    if (kernel) ({ meta, blobs } = readFile(kernel.memory.buffer, kernel.fileAt));
    this.meta = meta;
    this.simd = kernel !== null;
    this.model = new Model(meta, blobs, kernel, kernel ? kernel.scratch : new Float32Array(floats));
    this.tok = new Tokenizer(blobs, meta.teacher_vocab);
    const text = blobs['tok.text'], ends = blobs['tok.text_ends'], word = blobs['tok.word'];
    const dec = new TextDecoder();
    this.text = Array.from(ends, (end, i) => dec.decode(text.subarray(i ? ends[i - 1] : 0, end)));
    this.start = Array.from(word, (w) => (w & 1) !== 0);
    this.cont = Array.from(word, (w) => (w & 2) !== 0);
    this.search = meta.search;
    // Writing stays on the line it's on.
    this.lineBreaks = Uint8Array.from(this.text, (t) => (t.includes('\n') ? 1 : 0));
    this.reset();
  }

  /** Forgets the text seen so far (the next suggestion reads it all again). */
  reset() {
    this.ctx = null;
  }

  /** The student's logits after `ids` (student ids), from scratch. */
  logitsFor(ids) {
    const seq = this.model.newSeq();
    return this.model.forward(ids, ids.map(() => seq), [ids.length - 1])[0];
  }

  /**
   * Keeps the context in step with the text before the cursor, running only tokens it hasn't seen. The context is
   * the last `meta.context` tokens; once it outgrows that, it starts again from the last `context - 64`, so it
   * isn't recomputed on every word.
   */
  sync(text, room = 0, inspect = false) {
    const all = this.tok.studentIds(text);
    if (!all.length) all.push(0);
    // `room` positions are left free, for writing after it.
    const max = this.meta.context - room, c = this.ctx;
    let from;
    if (all.length <= max) from = 0;
    else if (c && c.from > 0 && c.from < all.length && all.length - c.from <= max) from = c.from;
    else from = all.length - (c ? max - 64 : max);
    const ids = all.slice(from);
    // Reuse what matches; the last token always runs again, for its logits.
    let same = 0;
    if (c && c.from === from) while (same < c.ids.length && same < ids.length - 1 && c.ids[same] === ids[same]) same++;
    const seq = same > 0 ? c.seq : this.model.newSeq();
    seq.len = same;
    const run = ids.slice(same);
    const rec = inspect ? this.model.record(run.length - 1) : null;
    const [logits] = this.model.forward(run, run.map(() => seq), [run.length - 1], rec);
    this.ctx = { from, ids, seq, logits, rec };
  }

  /** The most likely next words for `typed` (the text before the cursor), completing a half-typed last word. */
  suggest(typed, { temperature = 1, inspect = false } = {}) {
    const t0 = performance.now();
    const [context, prefix] = splitTyped(typed);
    this.sync(context, 0, inspect);
    const view = inspect ? this.view() : undefined;
    temperature = Math.max(temperature, 0.05);
    const found = this.searchWords(prefix, temperature);
    return { words: found.map((w) => w[0]), logp: found.map((w) => w[1]), temperature, view, ms: performance.now() - t0 };
  }

  /** Text of student token `t`, for showing. */
  tokenText(t) {
    return t === 0 ? '⟨unk⟩' : this.text[t];
  }

  /** The `k` likeliest tokens under `logits`, as [text, probability]. */
  top(logits, k) {
    const lp = logSoftmax(logits);
    const best = [];
    for (let i = 0; i < lp.length; i++) {
      if (best.length < k || lp[i] > best[best.length - 1][1]) {
        best.push([i, lp[i]]);
        best.sort((a, b) => b[1] - a[1]);
        if (best.length > k) best.pop();
      }
    }
    return best.map(([i, l]) => [this.tokenText(i), Math.exp(l)]);
  }

  /**
   * What the model did at the last token of the context (recorded by `sync`): the context's tokens, every FFN
   * neuron's activation, each head's attention over the tokens, and the logit lens's top guesses after each layer.
   */
  view() {
    const m = this.model, c = this.ctx, rec = c.rec;
    return {
      tokens: c.ids.map((t) => this.tokenText(t)),
      layers: m.layers.length,
      heads: m.nh,
      neurons: m.inter,
      ffn: rec.ffn,
      attn: rec.attn,
      lens: rec.resid.map((v) => this.top(m.lens(v), 3)),
    };
  }

  /** The tokens neuron `j` of layer `l` pushes the prediction towards (and away from) when it fires. */
  neuron(l, j) {
    const logits = this.model.pushes(this.model.neuronOut(l, j));
    const order = Array.from(logits.keys()).filter((i) => i > 0).sort((a, b) => logits[b] - logits[a]);
    const show = (i) => this.tokenText(i);
    return { up: order.slice(0, 8).map(show), down: order.slice(-5).reverse().map(show) };
  }

  /**
   * Writes about `words` more words after `typed`, sampled at `temperature` (see `pick`), without line breaks.
   * The text it returns starts with its own space where one is needed.
   */
  continueText(typed, { temperature = 1, words = 8, minP = 0.05 } = {}) {
    const t0 = performance.now();
    const maxTokens = Math.min(4 * words, 96);
    // A trailing space would be a token of its own, unlike anything the model learned from: each word's first
    // token carries its space.
    this.sync(typed.replace(/\s+$/, '') || typed, maxTokens);
    let started = 0;
    const stop = (out, t) => /^\s/.test(this.text[t]) && ++started > words;
    const c = this.ctx;
    const { ids, logits } = this.write(c.seq, c.logits, maxTokens, temperature, minP, stop, this.lineBreaks);
    // The context now runs on through what was written.
    c.ids.push(...ids);
    c.logits = logits;
    return { text: ids.map((t) => this.text[t]).join(''), ms: performance.now() - t0 };
  }

  /**
   * Up to `n` tokens written after the state `seq` with `logits` (see `pick`, and `banned`), until
   * `stop(written, next)`; each is run, so `seq` and the logits returned are after the last one.
   */
  write(seq, logits, n, temperature, minP, stop = () => false, banned = null) {
    const ids = [];
    for (let i = 0; i < n; i++) {
      const t = pick(logits, temperature, minP, banned);
      if (stop(ids, t)) break;
      ids.push(t);
      [logits] = this.model.forward([t], [seq], [0]);
    }
    return { ids, logits };
  }

  /**
   * [word, log-probability] of the likeliest words, by beam search over tokens from the context, as `tiny::predict_words`: a word is a token that starts with a
   * space then letters, followed by letter-only tokens, ending when the next token isn't one. Its score is the
   * probability of its tokens times the probability that the word ends there.
   */
  searchWords(prefix, temperature = 1) {
    const { words: nWords, beam, max_tokens: maxTokens } = this.search;
    const m = this.model, ctx = this.ctx;
    const spelled = (toks) => toks.map((t) => this.text[t]).join('').trimStart();
    // Whether a beam spelling `word` so far, plus token `t`, can still become a word starting with `prefix`. The
    // first token is the word's leading space and letters; later ones are letters only.
    const first = prefix ? this.text.map((t) => { const w = t.trimStart(); return w.startsWith(prefix) || prefix.startsWith(w); }) : null;
    const fitter = (word) => {
      if (!prefix) return () => true;
      if (!word) return (t) => first[t];
      if (word.length >= prefix.length) return () => true;
      const rest = prefix.slice(word.length);
      return (t) => { const x = this.text[t]; return x.startsWith(rest) || rest.startsWith(x); };
    };
    let beams = [{ toks: [], score: 0, seq: null }];
    let logits = [ctx.logits];
    const done = new Map();
    for (let step = 0; step <= maxTokens; step++) {
      if (step > 0) {
        // Run each beam's newest token, all beams together.
        logits = m.forward(beams.map((b) => b.toks[b.toks.length - 1]), beams.map((b) => b.seq), beams.map((_, i) => i));
      }
      const next = [];
      beams.forEach((b, bi) => {
        const { lp, mass: cont } = logSoftmaxMass(logits[bi], temperature, step > 0 ? this.cont : null);
        const word = spelled(b.toks);
        if (step > 0) {
          const end = Math.log(Math.max(1 - cont, 1e-12));
          if (word.startsWith(prefix)) {
            const s = b.score + end;
            const e = done.get(word);
            // The same word can come from different token splits: add their probabilities.
            done.set(word, e === undefined ? s : Math.max(e, s) + Math.log(1 + Math.exp(-Math.abs(e - s))));
          }
        }
        if (step === maxTokens) return;
        const allowed = step === 0 ? this.start : this.cont, fits = fitter(word);
        // The `beam` likeliest allowed tokens, likeliest first (ties keep the lower id, as a stable sort would).
        const cand = [];
        for (let i = 0; i < lp.length; i++) {
          const l = lp[i];
          if (!allowed[i] || (cand.length === beam && l <= cand[beam - 1][1]) || !fits(i)) continue;
          let k = cand.length < beam ? cand.length : beam - 1;
          while (k > 0 && cand[k - 1][1] < l) k--;
          cand.splice(k, 0, [i, l]);
          if (cand.length > beam) cand.pop();
        }
        for (const [t, l] of cand) next.push({ toks: [...b.toks, t], score: b.score + l, from: b });
      });
      next.sort((x, y) => y.score - x.score);
      next.length = Math.min(next.length, beam);
      if (!next.length) break;
      // Each new beam continues its parent's keys and values.
      for (const b of next) b.seq = b.from.seq ? b.from.seq.fork(m) : m.newSeq(ctx.seq, maxTokens + 1);
      beams = next;
    }
    return [...done].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, nWords);
  }
}
