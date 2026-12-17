// A next-word guesser in JavaScript: a tiny Llama distilled from a bigger model, the teacher's tokenizer, and the
// word search, as in the GUI's "try a student". The model runs in WebAssembly (guesser-wasm/) where it can, else
// in plain JavaScript. Reads guesser.bin, written by `activation-profiler web-export` (back-end/profiler/src/web.rs describes the
// file). Runs in a page, a worker or Node.
//
//   const g = await loadGuesser('guesser.bin');           // { gpu: true } runs it with WebGPU where it can
//   await g.suggest('I\'ll see you at the ')        // → { words: [...], ms }
//   await g.continueText('I\'ll see you at the ')   // → { text: ' end of the day.', ms }
// Both take { temperature }: above 1 flattens the model's predictions (bolder words), below 1 sharpens them.

export async function loadGuesser(url, { gpu = false } = {}) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`loading ${url}: ${res.status} ${res.statusText}`);
  const g = new Guesser(await res.arrayBuffer());
  if (gpu) await g.useGpu();
  return g;
}

import { GUESSER_WASM } from './guesser-wasm.js';

// q4: two 4-bit weights per byte (see `jsMatvec4`); f16: their group scales.
// dq: a matrix of integers as 12-bit dictionary codes (guesser-wasm's `matvec_rows_d`), its bytes as they are.
const TYPES = { i8: Int8Array, u8: Uint8Array, u16: Uint16Array, u32: Uint32Array, f32: Float32Array, q4: Uint8Array, f16: Uint16Array, dq: Uint8Array };
const MISSING = 0xffff;

/**
 * The blobs of guesser.bin (at byte `at` of `buffer`) as typed arrays over it, the header's metadata, and each blob
 * as it is listed with its bytes (`entries`, for `writeFile`).
 */
export function readFile(buffer, at = 0) {
  const bytes = new Uint8Array(buffer, at);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'TNYG') throw new Error('not a guesser file');
  const len = new DataView(buffer, at).getUint32(4, true);
  // A copy: TextDecoder won't read a view of shared memory (the chat's threaded build).
  const header = JSON.parse(new TextDecoder().decode(bytes.slice(8, 8 + len)));
  const base = at + Math.ceil((8 + len) / 8) * 8;
  const blobs = {};
  for (const b of header.blobs) {
    const n = b.shape.reduce((a, x) => a * x, 1);
    blobs[b.name] = new TYPES[b.dtype](buffer, base + b.offset, b.dtype === 'dq' ? b.bytes : b.dtype === 'q4' ? n / 2 : n);
    blobs[b.name].shape = b.shape;
    if (b.dtype === 'dq') blobs[b.name].dtype = 'dq';
  }
  const entries = header.blobs.map((b) => ({ ...b, bytes: new Uint8Array(buffer, base + b.offset, b.bytes) }));
  return { meta: header.meta, blobs, entries };
}

/** How many bytes a file's header takes (the data begins there), from its first 8 bytes at least; null with fewer. */
export function headLength(head) {
  if (head.byteLength < 8) return null;
  return Math.ceil((8 + new DataView(head.buffer, head.byteOffset).getUint32(4, true)) / 8) * 8;
}

/**
 * The file's metadata and its blobs described, from its header alone (`head`: its first headLength() bytes at
 * least), for a file that goes somewhere other than this memory (the GPU, as ChatModel.load streams it there): each
 * blob as readFile's typed array would describe itself (byteOffset, byteLength, length, shape) with its `dtype`,
 * and `half` for an f16 one. blobView() makes the typed array of one whose bytes are at hand.
 */
export function describeFile(head) {
  if (String.fromCharCode(...head.subarray(0, 4)) !== 'TNYG') throw new Error('not a guesser file');
  const len = new DataView(head.buffer, head.byteOffset).getUint32(4, true);
  if (head.byteLength < 8 + len) throw new Error('the file\'s header is cut short');
  const header = JSON.parse(new TextDecoder().decode(head.slice(8, 8 + len)));
  const base = Math.ceil((8 + len) / 8) * 8;
  const blobs = {};
  for (const b of header.blobs) {
    const n = b.shape.reduce((a, x) => a * x, 1);
    blobs[b.name] = { byteOffset: base + b.offset, byteLength: b.bytes, length: b.dtype === 'dq' ? b.bytes : b.dtype === 'q4' ? n / 2 : n, shape: b.shape, dtype: b.dtype, half: b.dtype === 'f16' };
  }
  return { meta: header.meta, blobs };
}

/** A described blob's typed array over `buffer`, where its bytes begin at `at`. */
export function blobView(b, buffer, at) {
  const v = new TYPES[b.dtype](buffer, at, b.length);
  v.shape = b.shape;
  if (b.dtype === 'dq') v.dtype = 'dq';
  return v;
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
 * rows it came from left out; any other file as it is. The table is computed as `page_table` in back-end/profiler/src/web.rs does,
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
// A pair of token ids as one number (ids are below 2^20).
const PAIR = 1 << 20;

/**
 * The teacher's byte-level BPE tokenizer, giving student ids (0 for tokens the student doesn't keep). Its tables
 * are 16-bit, or 32-bit for a vocabulary of more than 65,535 (Qwen's, with 0xffffffff for a missing byte).
 * `options` (a model file's `meta.tokenizer`): its split `pattern` (a regular expression's source, used with
 * `gu`; GPT-2's by default), whether every digit is first split off (`split_digits`, true by default), and
 * `normalize` ('NFC' or none).
 */
export class Tokenizer {
  constructor(blobs, teacherVocab, options = {}) {
    this.byteIds = blobs['tok.byte_ids'];
    this.missing = this.byteIds instanceof Uint32Array ? 0xffffffff : MISSING;
    const m = blobs['tok.merges'];
    const Ids = m instanceof Uint32Array ? Uint32Array : Uint16Array;
    // (left, right) → rank, and each rank's merged token.
    this.ranks = new Map();
    this.merged = new Ids(m.length / 3);
    for (let r = 0; r < m.length / 3; r++) {
      const key = m[3 * r] * PAIR + m[3 * r + 1];
      if (!this.ranks.has(key)) this.ranks.set(key, r);
      this.merged[r] = m[3 * r + 2];
    }
    const teacherIds = blobs['tok.teacher_ids'];
    const missing = teacherIds instanceof Uint32Array ? 0xffffffff : MISSING;
    this.toStudent = new (teacherIds instanceof Uint32Array ? Uint32Array : Uint16Array)(teacherVocab);
    for (let i = 1; i < teacherIds.length; i++) if (teacherIds[i] !== missing) this.toStudent[teacherIds[i]] = i;
    this.pieces = options.pattern ? new RegExp(options.pattern, 'gu') : PIECES;
    this.splitDigits = options.split_digits ?? true;
    this.nfc = options.normalize === 'NFC';
    this.utf8 = new TextEncoder();
    this.cache = new Map();
  }

  /** Teacher token ids for `text`, as the Hugging Face tokenizer gives them. */
  teacherIds(text) {
    const out = [];
    if (this.nfc) text = text.normalize('NFC');
    // Every digit a piece of its own (SmolLM2's tokenizer), then the pattern's pieces within the rest.
    for (const part of this.splitDigits ? text.split(/(\p{N})/u) : [text]) {
      if (!part) continue;
      for (const [piece] of part.matchAll(this.pieces)) {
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
    for (const b of this.utf8.encode(piece)) if (this.byteIds[b] !== this.missing) ids.push(this.byteIds[b]);
    for (;;) {
      let best = -1, rank = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.ranks.get(ids[i] * PAIR + ids[i + 1]);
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

  /** Nothing to give back (`WasmSeq` has). */
  free() {}
}

/** `out[r, o] = Σ_c W[o, c] · x[r, c]` for `rows` rows of `x`, with the int8 weights and their row scales. */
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

/** An f16 value (a 4-bit group's scale) as a number. */
function fromHalf(h) {
  const e = (h >> 10) & 31, m = h & 1023, sign = h & 0x8000 ? -1 : 1;
  return e === 0 ? sign * m * 2 ** -24 : sign * (1 + m / 1024) * 2 ** (e - 15);
}

/** `jsMatvec` for a 4-bit matrix: in each group of 32 weights along a row, byte j holds weight j in its low four
 *  bits and weight j + 16 in its high four, each stored + 8, and the group has one scale (`sf`, from f16). */
function jsMatvec4(W, x, rows, out) {
  const { q, sf, n, d } = W, groups = d / 32;
  for (let o = 0; o < n; o++) {
    for (let r = 0; r < rows; r++) {
      const xo = r * d;
      let acc = 0;
      for (let g = 0; g < groups; g++) {
        const b0 = o * (d / 2) + g * 16, x0 = xo + g * 32;
        let a = 0;
        for (let j = 0; j < 16; j++) {
          const b = q[b0 + j];
          a += ((b & 15) - 8) * x[x0 + j] + ((b >> 4) - 8) * x[x0 + j + 16];
        }
        acc += a * sf[o * groups + g];
      }
      out[r * n + o] = acc;
    }
  }
}

/** Matrix `name` of guesser.bin: its weights, scales and shape. */
function matrix(blobs, name) {
  const q = blobs[name];
  const s = blobs[`${name}.scale`];
  if (!q || !s) throw new Error(`guesser.bin has no ${name}`);
  // A 4-bit matrix (a student stored that way, `weight_bits` 4) has an f16 scale per group of 32 weights.
  if (s instanceof Uint16Array) {
    const [n, d] = q.shape;
    return { bits: 4, q, s, sf: Float32Array.from(s, fromHalf), n, d };
  }
  return { q, s, n: s.length, d: q.length / s.length };
}

/** What neuron `j` writes into the residual stream when it fires at +1: column `j` of down-projection `D`. */
function downColumn(D, j) {
  if (D.bits === 4) {
    const g = Math.floor(j / 32), k = j % 32;
    return Float32Array.from({ length: D.n }, (_, o) => {
      const b = D.q[o * (D.d / 2) + g * 16 + (k % 16)];
      return ((k < 16 ? b & 15 : b >> 4) - 8) * D.sf[o * (D.d / 32) + g];
    });
  }
  return Float32Array.from({ length: D.n }, (_, o) => D.q[o * D.d + j] * D.s[o]);
}

function rmsNorm(x, rows, d, w, eps, out) {
  for (let r = 0; r < rows; r++) {
    let ss = 0;
    for (let c = 0; c < d; c++) ss += x[r * d + c] * x[r * d + c];
    const inv = 1 / Math.sqrt(ss / d + eps);
    for (let c = 0; c < d; c++) out[r * d + c] = x[r * d + c] * inv * w[c];
  }
}

/** Floats of working memory a forward pass of up to `max_position_embeddings` rows needs. */
function scratchFloats(c) {
  const hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
  const kv = (c.num_key_value_heads ?? c.num_attention_heads) * hd;
  const row = 4 * c.hidden_size + 2 * c.num_attention_heads * hd + 2 * kv + 2 * c.intermediate_size;
  return c.max_position_embeddings * row + c.hidden_size + c.vocab_size + 64;
}

/** The sizes both models use, from the student's config. */
function sizes(model, c) {
  model.h = c.hidden_size;
  model.nh = c.num_attention_heads;
  model.nkv = c.num_key_value_heads ?? c.num_attention_heads;
  model.hd = c.head_dim ?? model.h / model.nh;
  model.inter = c.intermediate_size;
  model.vocab = c.vocab_size;
  model.eps = c.rms_norm_eps;
  model.maxPos = c.max_position_embeddings;
  model.kvDim = model.nkv * model.hd;
}

/** The student in plain JavaScript, where WebAssembly SIMD isn't supported (`WasmModel` is the same, faster). */
class Model {
  constructor(meta, blobs) {
    const c = meta.config;
    sizes(this, c);
    this.scratch = new Float32Array(scratchFloats(c));
    this.work = this.scratch.length;
    const mat = (name) => matrix(blobs, name);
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
    if (W.bits === 4) jsMatvec4(W, x, rows, out);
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
    return downColumn(this.layers[l].down, j);
  }

  logSoftmaxMass(logits, temperature, mask) {
    return logSoftmaxMass(logits, temperature, mask);
  }

  /** Logits that adding `v` to the residual stream pushes towards, through the final norm's weights (the RMS
   *  scaling is left out: it scales every token alike). */
  pushes(v) {
    const row = this.scratch.subarray(0, this.h), logits = this.scratch.subarray(this.h, this.h + this.vocab);
    for (let c = 0; c < this.h; c++) row[c] = v[c] * this.norm[c];
    this.matvec(this.head, row, 1, logits);
    return logits.slice();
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
      for (let r = 0; r < R; r++) {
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
    // The output layer for all wanted rows at once (each weight is read once for four rows), when they fit.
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

/** A `Seq` whose keys and values are in the WebAssembly module's memory (`seq_new`); `free` gives them back. */
class WasmSeq {
  constructor(model, parent, cap) {
    this.model = model;
    this.parent = parent;
    this.start = parent ? parent.len : 0;
    this.len = this.start;
    this.cap = cap;
    this.ptr = model.wasm.seq_new(cap);
    model.dropped?.register(this, this.ptr, this);
  }

  fork(model) {
    const s = new WasmSeq(model, this.parent, this.cap);
    s.start = this.start;
    s.len = this.len;
    model.wasm.seq_copy(s.ptr, this.ptr, this.len - this.start);
    return s;
  }

  free() {
    if (!this.ptr) return;
    this.model.dropped?.unregister(this);
    this.model.wasm.seq_free(this.ptr);
    this.ptr = 0;
  }
}

/**
 * `Model` in WebAssembly SIMD (guesser-wasm/): the module holds a copy of the file, so the weights are where it can
 * read them, and every sequence's keys and values, and runs a whole step per call. Views of its memory are made
 * as they are needed, since it moves when the module grows it.
 */
class WasmModel {
  /** Null where WebAssembly SIMD isn't supported. */
  static create(buffer, meta, blobs) {
    try {
      const bytes = Uint8Array.from(atob(GUESSER_WASM), (c) => c.charCodeAt(0));
      if (!WebAssembly.validate(bytes)) return null;
      return new WasmModel(new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports, buffer, meta, blobs);
    } catch {
      return null;
    }
  }

  constructor(wasm, buffer, meta, blobs) {
    const c = meta.config;
    this.wasm = wasm;
    sizes(this, c);
    // Sequences that are no longer reachable without having been freed (a backstop for `free`).
    this.dropped = typeof FinalizationRegistry === 'function' ? new FinalizationRegistry((p) => wasm.seq_free(p)) : null;
    const file = wasm.alloc(buffer.byteLength);
    new Uint8Array(wasm.memory.buffer, file, buffer.byteLength).set(new Uint8Array(buffer));
    const vec = (name) => {
      if (!blobs[name]) throw new Error(`guesser.bin has no ${name}`);
      return file + blobs[name].byteOffset;
    };
    const mat = (name) => {
      const m = matrix(blobs, name);
      return [m.bits ?? 8, file + m.q.byteOffset, file + m.s.byteOffset, m.n, m.d];
    };
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const stored = c.num_hidden_layers, rep = c.layer_repeat ?? 1;
    const desc = [this.h, this.nh, this.nkv, this.hd, this.inter, this.vocab, stored, rep, this.maxPos, f32(this.eps), f32(c.rope_theta)];
    desc.push(vec('model.norm.weight'), ...mat('model.embed_tokens.weight'), ...mat(c.tie_word_embeddings ? 'model.embed_tokens.weight' : 'lm_head.weight'));
    // Down-projections stay readable here, for `neuronOut`.
    this.layers = [];
    for (let l = 0; l < stored; l++) {
      const p = `model.layers.${l}.`;
      desc.push(vec(`${p}input_layernorm.weight`), vec(`${p}post_attention_layernorm.weight`));
      for (const m of ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']) {
        desc.push(...mat(`${p}${m}.weight`));
      }
      const down = matrix(blobs, `${p}mlp.down_proj.weight`);
      for (let i = 0; i < rep; i++) this.layers.push({ down });
    }
    this.put(Uint32Array.from(desc));
    wasm.init();
  }

  /** Copies `words` (Uint32Array or Float32Array) into the module's input buffer. */
  put(words) {
    const p = this.wasm.input(words.length);
    new words.constructor(this.wasm.memory.buffer, p, words.length).set(words);
  }

  floats(p, n) {
    return new Float32Array(this.wasm.memory.buffer, p, n);
  }

  newSeq(parent = null, cap = this.maxPos) {
    return new WasmSeq(this, parent, cap);
  }

  record(row) {
    return { row, ffn: new Float32Array(this.layers.length * this.inter), attn: [], resid: [] };
  }

  /** As `Model.forward`. */
  forward(tokens, seqs, want, rec = null) {
    const R = tokens.length, args = new Uint32Array(6 * R + want.length), next = new Map();
    let recPos = 0;
    for (let r = 0; r < R; r++) {
      const s = seqs[r], pos = next.get(s) ?? s.len;
      next.set(s, pos + 1);
      if (pos >= this.maxPos) throw new Error(`more than ${this.maxPos} positions`);
      if (pos - s.start >= s.cap) throw new Error('sequence is full');
      if (!s.ptr || (s.parent && !s.parent.ptr)) throw new Error('sequence was freed');
      if (s.parent?.parent) throw new Error('a sequence can only continue one without a parent');
      args.set([tokens[r], s.ptr, s.parent?.ptr ?? 0, s.parent?.start ?? 0, s.start, pos], 6 * r);
      if (rec && r === rec.row) recPos = pos;
    }
    args.set(want, 6 * R);
    this.put(args);
    const at = this.wasm.forward(R, rec ? rec.row : -1);
    for (const [s, n] of next) s.len = n;
    const V = this.vocab, out = this.floats(at, want.length * V);
    const logits = want.map((_, i) => out.slice(i * V, (i + 1) * V));
    if (rec) {
      // [run, neuron], then [run, hidden], then [run, head, position].
      const { inter, h, nh } = this, runs = this.layers.length, n = recPos + 1;
      const m = this.floats(this.wasm.record(), runs * (inter + h + nh * n));
      rec.ffn.set(m.subarray(0, runs * inter));
      for (let l = 0; l < runs; l++) {
        rec.resid[l] = m.slice(runs * inter + l * h, runs * inter + (l + 1) * h);
        for (let hh = 0; hh < nh; hh++) {
          const o = runs * (inter + h) + (l * nh + hh) * n;
          rec.attn[l * nh + hh] = m.slice(o, o + n);
        }
      }
    }
    return logits;
  }

  /** As `Model.lens`. */
  lens(v) {
    this.put(Float32Array.from(v));
    return this.floats(this.wasm.head_logits(1), this.vocab).slice();
  }

  /** As `Model.pushes`. */
  pushes(v) {
    this.put(Float32Array.from(v));
    return this.floats(this.wasm.head_logits(0), this.vocab).slice();
  }

  neuronOut(l, j) {
    return downColumn(this.layers[l].down, j);
  }

  /** `logSoftmaxMass` with the exponentials in the module. `mask` is copied into it the first time it's seen. */
  logSoftmaxMass(logits, temperature, mask) {
    const n = logits.length;
    let at = 0;
    if (mask) {
      this.masks ??= new WeakMap();
      at = this.masks.get(mask);
      if (at === undefined) {
        at = this.wasm.alloc(n);
        new Uint8Array(this.wasm.memory.buffer, at, n).set(Uint8Array.from(mask, Number));
        this.masks.set(mask, at);
      }
    }
    let max = -Infinity;
    for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
    this.put(logits);
    const [sum, marked] = this.floats(this.wasm.exp_sums(n, max, temperature, at), 2);
    const z = Math.log(sum), lp = new Float64Array(n);
    for (let i = 0; i < n; i++) lp[i] = (logits[i] - max) / temperature - z;
    return { lp, mass: marked / sum };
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
// Writing on: a small model soon loops ("the French capital, the French capital, ..."), most of all at low heat.
// A token that would repeat a run of `ngram` tokens already in the text is ruled out, and every token used in the
// last `window` loses `penalty` × log(1 + uses), so common words stay usable but the same ones fade.
const REPEATS = { ngram: 4, penalty: 1, window: 128 };
function avoidRepeats(logits, ids, { ngram, penalty, window } = REPEATS) {
  const out = Float32Array.from(logits), n = ids.length, k = ngram - 1;
  next: for (let i = 0; i + k < n; i++) {
    for (let j = 0; j < k; j++) if (ids[i + j] !== ids[n - k + j]) continue next;
    out[ids[i + k]] = -Infinity;
  }
  const uses = new Map();
  for (let i = Math.max(0, n - window); i < n; i++) uses.set(ids[i], (uses.get(ids[i]) ?? 0) + 1);
  for (const [t, u] of uses) out[t] -= penalty * Math.log1p(u);
  return out;
}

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
  /** `buffer`: guesser.bin. `simd: false` keeps to plain JavaScript (for checking the WebAssembly model). */
  constructor(buffer, { simd = true } = {}) {
    // What was downloaded, before a hashed student's table is worked out.
    this.bytes = buffer.byteLength;
    buffer = withTable(buffer);
    const { meta, blobs } = readFile(buffer);
    this.meta = meta;
    const wasm = simd ? WasmModel.create(buffer, meta, blobs) : null;
    this.simd = wasm !== null;
    this.model = wasm ?? new Model(meta, blobs);
    this.gpu = false;
    // Kept for `useGpu`.
    this.file = { buffer, meta, blobs };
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

  /**
   * Runs the model on the GPU from now on (guesser-gpu.js, WebGPU), keeping the CPU model for what needs no
   * sequence. Where that isn't possible, stays on the CPU and gives the reason in `gpuError`.
   */
  async useGpu() {
    try {
      const { GpuModel } = await import('./guesser-gpu.js');
      const { buffer, meta, blobs } = this.file;
      this.model = await GpuModel.create(buffer, meta, blobs, this.model);
      this.gpu = true;
      this.reset();
    } catch (e) {
      this.gpuError = e.message ?? String(e);
    }
  }

  /** Forgets the text seen so far (the next suggestion reads it all again). */
  reset() {
    this.ctx?.seq.free();
    this.ctx = null;
  }

  /** The student's logits after `ids` (student ids), from scratch. */
  async logitsFor(ids) {
    const seq = this.model.newSeq();
    const [logits] = await this.model.forward(ids, ids.map(() => seq), [ids.length - 1]);
    seq.free();
    return logits;
  }

  /**
   * Keeps the context in step with the text before the cursor, running only tokens it hasn't seen. The context is
   * the last `meta.context` tokens; once it outgrows that, it starts again from the last `context - 64`, so it
   * isn't recomputed on every word.
   */
  async sync(text, room = 0, inspect = false) {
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
    if (c && c.seq !== seq) c.seq.free();
    seq.len = same;
    const run = ids.slice(same);
    const rec = inspect ? this.model.record(run.length - 1) : null;
    const [logits] = await this.model.forward(run, run.map(() => seq), [run.length - 1], rec);
    this.ctx = { from, ids, seq, logits, rec };
  }

  /** The most likely next words for `typed` (the text before the cursor), completing a half-typed last word. */
  async suggest(typed, { temperature = 1, inspect = false } = {}) {
    const t0 = performance.now();
    const [context, prefix] = splitTyped(typed);
    await this.sync(context, 0, inspect);
    const view = inspect ? this.view() : undefined;
    temperature = Math.max(temperature, 0.05);
    const found = await this.searchWords(prefix, temperature);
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
  async continueText(typed, { temperature = 1, words = 8, minP = 0.05, repeats = REPEATS } = {}) {
    const t0 = performance.now();
    const maxTokens = Math.min(4 * words, 96);
    // A trailing space would be a token of its own, unlike anything the model learned from: each word's first
    // token carries its space.
    await this.sync(typed.replace(/\s+$/, '') || typed, maxTokens);
    let started = 0;
    // It also stops at the end of a document, where the teacher's text would start on something else.
    const stop = (out, t) => this.text[t] === '<|endoftext|>' || (/^\s/.test(this.text[t]) && ++started > words);
    const c = this.ctx;
    const { ids, logits } = await this.write(c.seq, c.logits, maxTokens, temperature, minP, stop, this.lineBreaks, repeats && { ...repeats, before: c.ids });
    // The context now runs on through what was written.
    c.ids.push(...ids);
    c.logits = logits;
    return { text: ids.map((t) => this.text[t]).join(''), ms: performance.now() - t0 };
  }

  /**
   * Up to `n` tokens written after the state `seq` with `logits` (see `pick`, and `banned`), until
   * `stop(written, next)`; each is run, so `seq` and the logits returned are after the last one. With `repeats`
   * (settings as `REPEATS`, and `before`: the ids before `seq`'s end), it avoids repeating itself (see `avoidRepeats`).
   */
  async write(seq, logits, n, temperature, minP, stop = () => false, banned = null, repeats = null) {
    const ids = [];
    for (let i = 0; i < n; i++) {
      const t = pick(repeats ? avoidRepeats(logits, [...repeats.before, ...ids], repeats) : logits, temperature, minP, banned);
      if (stop(ids, t)) break;
      ids.push(t);
      [logits] = await this.model.forward([t], [seq], [0]);
    }
    return { ids, logits };
  }

  /**
   * [word, log-probability] of the likeliest words, by beam search over tokens from the context, as `tiny::predict_words`: a word is a token that starts with a
   * space then letters, followed by letter-only tokens, ending when the next token isn't one. Its score is the
   * probability of its tokens times the probability that the word ends there.
   */
  async searchWords(prefix, temperature = 1) {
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
        logits = await m.forward(beams.map((b) => b.toks[b.toks.length - 1]), beams.map((b) => b.seq), beams.map((_, i) => i));
      }
      const next = [];
      beams.forEach((b, bi) => {
        const { lp, mass: cont } = m.logSoftmaxMass(logits[bi], temperature, step > 0 ? this.cont : null);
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
      for (const b of beams) b.seq?.free();
      beams = next;
    }
    for (const b of beams) b.seq?.free();
    return [...done].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, nWords);
  }
}
