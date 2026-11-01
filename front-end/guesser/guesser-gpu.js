// The guesser's model on the GPU, with WebGPU: the same interface as `Model` in guesser.js, but `forward` is async.
// A step is one command buffer of compute passes (about ten per layer) and one readback of the logits wanted.
// The weights are the file as it is (int8 or 4-bit, read a 32-bit word at a time), keys and values live in a pool
// on the GPU, and the rest (the logit lens, what a neuron pushes, the search's softmax) runs on the CPU model
// passed in, which shares no state with this one.

export const NONE = 0xffffffff;
// Words of row information per row: token, own keys (offset in the pool), parent's keys (or NONE), parent's start,
// start, position, own capacity, parent's capacity.
export const ROW = 8;
// A dispatch's parameters: 16 words, each in its own 256-byte slot (WebGPU's alignment for dynamic offsets).
export const SLOT = 256;

export const shader = (maxPos) => /* wgsl */ `
struct Params { v: array<vec4<u32>, 4> }
@group(0) @binding(0) var<storage, read> file: array<u32>;
@group(0) @binding(1) var<storage, read_write> work: array<f32>;
@group(0) @binding(2) var<storage, read_write> kv: array<f32>;
@group(0) @binding(3) var<storage, read> rows: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;

const NONE = 0xffffffffu;
fn prm(i: u32) -> u32 { return P.v[i / 4u][i % 4u]; }
fn prmf(i: u32) -> f32 { return bitcast<f32>(prm(i)); }

// One f16 of the scales starting at word s.
fn scale16(s: u32, i: u32) -> f32 {
  let w = unpack2x16float(file[s + i / 2u]);
  return select(w.x, w.y, (i & 1u) == 1u);
}

// Lane lane of LANES' share of row o of a matrix (bits, weights q and scales s as word offsets, d columns)
// times the d values at work[x]: every LANES-th word (int8) or group of 32 (4-bit).
// 4-bit: in each group of 32 weights, byte j holds weight j (low four bits) and j + 16 (high four), each + 8.
const LANES = 16u;
fn dot_part(bits: u32, q: u32, s: u32, d: u32, o: u32, x: u32, lane: u32) -> f32 {
  var acc = 0.0;
  if (bits == 4u) {
    let groups = d / 32u;
    for (var g = lane; g < groups; g += LANES) {
      let w0 = q + (o * (d / 2u) + g * 16u) / 4u;
      var a = 0.0;
      for (var t = 0u; t < 4u; t++) {
        let w = file[w0 + t];
        let xg = x + g * 32u + 4u * t;
        for (var k = 0u; k < 4u; k++) {
          let b = (w >> (8u * k)) & 255u;
          a += (f32(b & 15u) - 8.0) * work[xg + k] + (f32(b >> 4u) - 8.0) * work[xg + 16u + k];
        }
      }
      acc += a * scale16(s, o * groups + g);
    }
    return acc;
  }
  let w0 = q + o * (d / 4u);
  for (var c = lane; c < d / 4u; c += LANES) {
    let w = bitcast<i32>(file[w0 + c]);
    let xc = x + 4u * c;
    acc += f32(extractBits(w, 0u, 8u)) * work[xc] + f32(extractBits(w, 8u, 8u)) * work[xc + 1u]
         + f32(extractBits(w, 16u, 8u)) * work[xc + 2u] + f32(extractBits(w, 24u, 8u)) * work[xc + 3u];
  }
  return acc * bitcast<f32>(file[s + o]);
}

// Weight (o, c) of a matrix.
fn weight(bits: u32, q: u32, s: u32, d: u32, o: u32, c: u32) -> f32 {
  if (bits == 4u) {
    let g = c / 32u;
    let k = c % 32u;
    let i = o * (d / 2u) + g * 16u + k % 16u;
    let b = (file[q + i / 4u] >> (8u * (i % 4u))) & 255u;
    return (f32(select(b & 15u, b >> 4u, k >= 16u)) - 8.0) * scale16(s, o * (d / 32u) + g);
  }
  let i = o * d + c;
  return f32(extractBits(bitcast<i32>(file[q + i / 4u]), 8u * (i % 4u), 8u)) * bitcast<f32>(file[s + o]);
}

// The embedding row of each row's token. Params: matrix (5), out.
@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = prm(4u);
  if (id.x >= d) { return; }
  work[prm(5u) + id.y * d + id.x] = weight(prm(0u), prm(1u), prm(2u), d, rows[id.y * ${ROW}u], id.x);
}

var<workgroup> red: array<f32, 64>;

// The sum of v over each run of LANES threads, for all of them.
fn reduce_lanes(t: u32, v: f32) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var s = LANES / 2u; s > 0u; s >>= 1u) {
    if (t % LANES < s) { red[t] += red[t + s]; }
    workgroupBarrier();
  }
  let r = red[t - t % LANES];
  workgroupBarrier();
  return r;
}

// out[r, o] = (out[r, o] if accumulating) + Σ_c W[o, c] · x[r, c]; row rec_row is also copied to rec. A workgroup
// does four outputs of one row, LANES threads each. Params: matrix (bits, q, s, n, d), x, out, accumulate,
// rec_row, rec.
@compute @workgroup_size(64)
fn matvec(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(3u);
  let d = prm(4u);
  let o = wg.x * 4u + t / LANES;
  let r = wg.y;
  var part = 0.0;
  if (o < n) { part = dot_part(prm(0u), prm(1u), prm(2u), d, o, prm(5u) + r * d, t % LANES); }
  var y = reduce_lanes(t, part);
  if (o >= n || t % LANES != 0u) { return; }
  let at = prm(6u) + r * n + o;
  if (prm(7u) == 1u) { y += work[at]; }
  work[at] = y;
  if (r == prm(8u)) { work[prm(9u) + o] = y; }
}

// out[r, o] = SiLU(gate[o] · x[r]) · (up[o] · x[r]), laid out as matvec. Params: bits, gate q, gate s, up q,
// up s, n, d, x, out, rec_row, rec.
@compute @workgroup_size(64)
fn gate_up(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(5u);
  let d = prm(6u);
  let o = wg.x * 4u + t / LANES;
  let r = wg.y;
  let x = prm(7u) + r * d;
  var pg = 0.0;
  var pu = 0.0;
  if (o < n) {
    pg = dot_part(prm(0u), prm(1u), prm(2u), d, o, x, t % LANES);
    pu = dot_part(prm(0u), prm(3u), prm(4u), d, o, x, t % LANES);
  }
  let g = reduce_lanes(t, pg);
  let u = reduce_lanes(t, pu);
  if (o >= n || t % LANES != 0u) { return; }
  let y = g / (1.0 + exp(-g)) * u;
  work[prm(8u) + r * n + o] = y;
  if (r == prm(9u)) { work[prm(10u) + o] = y; }
}

// Sum (or max) of every thread's v, for all of them.
fn reduce(t: u32, v: f32, take_max: bool) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (t < s) { red[t] = select(red[t] + red[t + s], max(red[t], red[t + s]), take_max); }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// One row per workgroup: RMSNorm of x into out. Params: x, out, d, weights (word offset), eps, and where the rows
// wanted are listed in rows[] (or NONE: every row in order).
@compute @workgroup_size(64)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(2u);
  var row = wg.x;
  if (prm(5u) != NONE) { row = rows[prm(5u) + wg.x]; }
  let x = prm(0u) + row * d;
  let out = prm(1u) + wg.x * d;
  var ss = 0.0;
  for (var c = t; c < d; c += 64u) { ss += work[x + c] * work[x + c]; }
  let inv = 1.0 / sqrt(reduce(t, ss, false) / f32(d) + prmf(4u));
  for (var c = t; c < d; c += 64u) { work[out + c] = work[x + c] * inv * bitcast<f32>(file[prm(3u) + c]); }
}

// Rotates each row's queries and keys (rotary tables at work[cos], work[sin]; the first "rotated" dimensions of each
// head, or all of them if 0), and stores its key and value at its position in its sequence. Params: q, k, v, heads,
// kv heads, head size, run, runs, cos, sin, rotated.
@compute @workgroup_size(64)
fn rope_store(@builtin(global_invocation_id) id: vec3<u32>) {
  let nh = prm(3u);
  let nkv = prm(4u);
  let hd = prm(5u);
  let rot = select(prm(10u), hd, prm(10u) == 0u);
  let half = rot / 2u;
  let kvd = nkv * hd;
  let r = id.y;
  let pos = rows[r * ${ROW}u + 5u];
  let cap = rows[r * ${ROW}u + 6u];
  let slot = prm(6u) * cap + pos - rows[r * ${ROW}u + 4u];
  let keys = rows[r * ${ROW}u + 1u];
  let t = id.x;
  if (t < (nh + nkv) * half) {
    let is_q = t < nh * half;
    let u = select(t - nh * half, t, is_q);
    let head = u / half;
    let i = u % half;
    let at = select(prm(1u) + r * kvd, prm(0u) + r * nh * hd, is_q) + head * hd;
    let cs = work[prm(8u) + pos * half + i];
    let sn = work[prm(9u) + pos * half + i];
    let a = work[at + i];
    let b = work[at + half + i];
    let ya = a * cs - b * sn;
    let yb = b * cs + a * sn;
    work[at + i] = ya;
    work[at + half + i] = yb;
    if (!is_q) {
      let to = keys + slot * kvd + head * hd;
      kv[to + i] = ya;
      kv[to + half + i] = yb;
    }
  } else if (t < (nh + nkv) * half + kvd) {
    let c = t - (nh + nkv) * half;
    kv[keys + prm(7u) * cap * kvd + slot * kvd + c] = work[prm(2u) + r * kvd + c];
  } else if (t < (nh + nkv) * half + kvd + nkv * (hd - rot)) {
    // A key's dimensions past the rotated ones, stored as they are.
    let u = t - (nh + nkv) * half - kvd;
    let at = (u / (hd - rot)) * hd + rot + u % (hd - rot);
    kv[keys + slot * kvd + at] = work[prm(1u) + r * kvd + at];
  }
}

var<workgroup> p: array<f32, ${maxPos}>;

// Where position j's key is for row r in run l (its value is runs · capacity · kv_dim further on): the parent's
// positions [0, start), then the row's own.
fn key_at(r: u32, j: u32, l: u32, kvd: u32, runs: u32, value: bool) -> u32 {
  let parent = rows[r * ${ROW}u + 2u];
  let start = rows[r * ${ROW}u + 4u];
  if (parent != NONE && j < start) {
    let cap = rows[r * ${ROW}u + 7u];
    return parent + select(0u, runs * cap * kvd, value) + (l * cap + j - rows[r * ${ROW}u + 3u]) * kvd;
  }
  let cap = rows[r * ${ROW}u + 6u];
  return rows[r * ${ROW}u + 1u] + select(0u, runs * cap * kvd, value) + (l * cap + j - start) * kvd;
}

// One (head, row) per workgroup: the head's attention over the row's positions up to its own. Params: q, out,
// heads, query heads per kv head, head size, kv_dim, run, runs, scale, rec_row, rec (attention [run, head, position]).
@compute @workgroup_size(64)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let h = wg.x;
  let r = wg.y;
  let nh = prm(2u);
  let hd = prm(4u);
  let kvd = prm(5u);
  let l = prm(6u);
  let runs = prm(7u);
  let n = rows[r * ${ROW}u + 5u] + 1u;
  let kvh = (h / prm(3u)) * hd;
  let q = prm(0u) + (r * nh + h) * hd;
  var m = -3.0e38;
  for (var j = t; j < n; j += 64u) {
    let k = key_at(r, j, l, kvd, runs, false) + kvh;
    var s = 0.0;
    for (var c = 0u; c < hd; c++) { s += work[q + c] * kv[k + c]; }
    s *= prmf(8u);
    p[j] = s;
    m = max(m, s);
  }
  m = reduce(t, m, true);
  var sum = 0.0;
  for (var j = t; j < n; j += 64u) {
    let e = exp(p[j] - m);
    p[j] = e;
    sum += e;
  }
  let inv = 1.0 / reduce(t, sum, false);
  let rec = r == prm(9u);
  for (var j = t; j < n; j += 64u) {
    p[j] *= inv;
    if (rec) { work[prm(10u) + (l * nh + h) * n + j] = p[j]; }
  }
  workgroupBarrier();
  if (hd > 64u) {
    // Heads wider than the workgroup: each thread sums every 64th value over all positions.
    for (var c = t; c < hd; c += 64u) {
      var acc = 0.0;
      for (var j = 0u; j < n; j++) { acc += p[j] * kv[key_at(r, j, l, kvd, runs, true) + kvh + c]; }
      work[prm(1u) + (r * nh + h) * hd + c] = acc;
    }
    return;
  }
  // The weighted sum of values: 64 / hd threads per value, each over every (64 / hd)-th position.
  let parts = 64u / hd;
  let c = t % hd;
  var acc = 0.0;
  for (var j = t / hd; j < n; j += parts) { acc += p[j] * kv[key_at(r, j, l, kvd, runs, true) + kvh + c]; }
  red[t] = acc;
  workgroupBarrier();
  if (t < hd) {
    for (var k = 1u; k < parts; k++) { acc += red[t + k * hd]; }
    work[prm(1u) + (r * nh + h) * hd + c] = acc;
  }
}

// Copies n values of the pool (a sequence forked). Params: from, to, n.
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < prm(2u)) { kv[prm(1u) + id.x] = kv[prm(0u) + id.x]; }
}
`;

/** A sequence whose keys and values are a range of the GPU's pool: [k | v], each [run, position, kv_dim]. */
class GpuSeq {
  constructor(model, parent, cap) {
    this.model = model;
    this.parent = parent;
    this.start = parent ? parent.len : 0;
    this.len = this.start;
    this.cap = cap;
    this.size = 2 * model.layers.length * cap * model.kvDim;
    this.base = model.pool.alloc(this.size);
    this.live = true;
    model.dropped?.register(this, [this.base, this.size], this);
  }

  /** A copy to continue differently: copied on the GPU before the next step. */
  fork(model) {
    const s = new GpuSeq(model, this.parent, this.cap);
    s.start = this.start;
    s.len = this.len;
    model.copies.push([this.base, s.base, this.size]);
    return s;
  }

  free() {
    if (!this.live) return;
    this.live = false;
    this.model.dropped?.unregister(this);
    this.model.pool.free(this.base, this.size);
  }
}

/** First-fit ranges of a pool of `size` floats; `grow` makes it bigger. */
export class Ranges {
  constructor(size, grow) {
    this.size = size;
    this.grow = grow;
    this.gaps = [[0, size]];
  }

  alloc(n) {
    for (;;) {
      const i = this.gaps.findIndex(([, len]) => len >= n);
      if (i >= 0) {
        const [at, len] = this.gaps[i];
        if (len === n) this.gaps.splice(i, 1);
        else this.gaps[i] = [at + n, len - n];
        return at;
      }
      const old = this.size;
      // The gap at the end, if there is one, joins the new room: only what it lacks has to be added. `grow` gets
      // twice the old size (or that much more) to aim for, and the least that will do.
      const last = this.gaps.at(-1);
      const need = old + n - (last && last[0] + last[1] === old ? last[1] : 0);
      this.size = this.grow(Math.max(2 * old, need), need);
      this.free(old, this.size - old);
    }
  }

  free(at, n) {
    const g = this.gaps;
    let i = 0;
    while (i < g.length && g[i][0] < at) i++;
    g.splice(i, 0, [at, n]);
    // Join with the gaps either side.
    if (i + 1 < g.length && g[i][0] + g[i][1] === g[i + 1][0]) g.splice(i, 2, [g[i][0], g[i][1] + g[i + 1][1]]);
    if (i > 0 && g[i - 1][0] + g[i - 1][1] === g[i][0]) g.splice(i - 1, 2, [g[i - 1][0], g[i - 1][1] + g[i][1]]);
  }
}

export class GpuModel {
  /**
   * The model on the GPU, from guesser.bin as `buffer` (its hashed table worked out) and its blobs. `cpu` (a model
   * from guesser.js) answers the questions that need no sequence. Throws where WebGPU or a suitable GPU is missing.
   */
  static async create(buffer, meta, blobs, cpu) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) throw new Error('this browser has no WebGPU');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no GPU available to WebGPU');
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
    });
    const m = new GpuModel(device, buffer, meta, blobs, cpu);
    await m.ready();
    return m;
  }

  constructor(device, buffer, meta, blobs, cpu) {
    const c = meta.config;
    this.device = device;
    this.cpu = cpu;
    for (const k of ['h', 'nh', 'nkv', 'hd', 'inter', 'vocab', 'eps', 'maxPos', 'kvDim']) this[k] = cpu[k];
    this.layers = cpu.layers;
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || 'the GPU was lost'; });
    this.dropped = typeof FinalizationRegistry === 'function' ? new FinalizationRegistry(([at, n]) => this.pool.free(at, n)) : null;
    this.copies = [];

    // Matrices as [bits, weights, scales, rows, columns] with word offsets into the file.
    const word = (blob) => {
      if (blob.byteOffset % 4) throw new Error('a blob of guesser.bin is not 4-byte aligned');
      return blob.byteOffset / 4;
    };
    const vec = (name) => {
      if (!blobs[name]) throw new Error(`guesser.bin has no ${name}`);
      return word(blobs[name]);
    };
    const mat = (name) => {
      const q = blobs[name], s = blobs[`${name}.scale`];
      if (!q || !s) throw new Error(`guesser.bin has no ${name}`);
      const four = s instanceof Uint16Array;
      const [n, d] = four ? q.shape : [s.length, q.length / s.length];
      if (four ? d % 32 : d % 4) throw new Error(`${name} has ${d} columns, which the GPU kernels can't read`);
      return [four ? 4 : 8, word(q), word(s), n, d];
    };
    if (64 % this.hd || this.maxPos > 4096) throw new Error("the GPU kernels can't run this model's shape");
    this.embed = mat('model.embed_tokens.weight');
    this.head = c.tie_word_embeddings ? this.embed : mat('lm_head.weight');
    this.norm = vec('model.norm.weight');
    this.mats = Array.from({ length: c.num_hidden_layers }, (_, l) => {
      const p = `model.layers.${l}.`;
      return {
        ln1: vec(`${p}input_layernorm.weight`), ln2: vec(`${p}post_attention_layernorm.weight`),
        q: mat(`${p}self_attn.q_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`),
        o: mat(`${p}self_attn.o_proj.weight`), gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`),
        down: mat(`${p}mlp.down_proj.weight`),
      };
    });
    const rep = c.layer_repeat ?? 1;
    this.runs = this.mats.flatMap((L) => Array(rep).fill(L));

    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC;
    const file = device.createBuffer({ size: Math.ceil(buffer.byteLength / 4) * 4, usage: S | D });
    device.queue.writeBuffer(file, 0, buffer, 0, buffer.byteLength - (buffer.byteLength % 4));
    if (buffer.byteLength % 4) {
      const tail = new Uint8Array(4);
      tail.set(new Uint8Array(buffer, buffer.byteLength - (buffer.byteLength % 4)));
      device.queue.writeBuffer(file, buffer.byteLength - (buffer.byteLength % 4), tail);
    }
    this.file = file;

    // Working memory, in floats, for up to maxPos rows: the rotary tables (as guesser.js works them out), the
    // activations, the logits of every row, and what one row did.
    const M = this.maxPos, h = this.h, half = this.hd / 2, runs = this.runs.length;
    let at = 0;
    const take = (n) => ((at += n), at - n);
    this.at = {
      cos: take(M * half), sin: take(M * half), x: take(M * h), xn: take(M * h), q: take(M * this.nh * this.hd),
      k: take(M * this.kvDim), v: take(M * this.kvDim), att: take(M * this.nh * this.hd), g: take(M * this.inter),
      rows: take(M * h), logits: take(M * this.vocab), rec: take(runs * (this.inter + h + this.nh * M)),
    };
    this.work = device.createBuffer({ size: 4 * at, usage: S | D | SRC });
    const cos = new Float32Array(M * half), sin = new Float32Array(M * half);
    for (let i = 0; i < half; i++) {
      const f = Math.fround(1 / Math.pow(c.rope_theta, (2 * i) / this.hd));
      for (let p = 0; p < M; p++) {
        const a = Math.fround(p * f);
        cos[p * half + i] = Math.cos(a);
        sin[p * half + i] = Math.sin(a);
      }
    }
    device.queue.writeBuffer(this.work, 4 * this.at.cos, cos);
    device.queue.writeBuffer(this.work, 4 * this.at.sin, sin);

    this.rowsBuf = device.createBuffer({ size: 4 * (ROW * M + M), usage: S | D });
    this.params = null;
    this.paramSlots = 0;
    // Room for a few contexts and many beams to start with; it grows when it must.
    this.kv = null;
    this.pool = new Ranges(0, (n) => this.growPool(n));
    this.pool.alloc(1);
    this.staging = null;

    const module = device.createShaderModule({ code: shader(M) });
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
      ],
    });
    this.layout = layout;
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.pipelines = {};
    this.compiling = Promise.all(['embed', 'matvec', 'gate_up', 'rms_norm', 'rope_store', 'attention', 'copy'].map(async (entryPoint) => {
      this.pipelines[entryPoint] = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } });
    }));
    this.bindGroup = null;
  }

  /** Waits for the kernels to compile, and reports a compile error as an exception. */
  async ready() {
    this.device.pushErrorScope('validation');
    await this.compiling;
    const e = await this.device.popErrorScope();
    if (e) throw new Error(`the GPU kernels didn't build: ${e.message}`);
  }

  /** A pool of at least `n` floats, keeping what the old one held. Returns its size. */
  growPool(n) {
    const size = Math.max(n, 2 * this.layers.length * this.maxPos * this.kvDim * 4);
    const kv = this.device.createBuffer({ size: 4 * size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (this.kv) {
      const e = this.device.createCommandEncoder();
      e.copyBufferToBuffer(this.kv, 0, kv, 0, this.kv.size);
      this.device.queue.submit([e.finish()]);
    }
    this.kv = kv;
    this.bindGroup = null;
    return size;
  }

  newSeq(parent = null, cap = this.maxPos) {
    return new GpuSeq(this, parent, cap);
  }

  record(row) {
    return this.cpu.record(row);
  }

  /** As `Model.forward`, but async. */
  async forward(tokens, seqs, want, rec = null) {
    if (this.lost) throw new Error(`GPU: ${this.lost}`);
    const R = tokens.length, W = want.length, M = this.maxPos;
    if (R > M || W > M) throw new Error(`more than ${M} rows`);
    const info = new Uint32Array(ROW * R + W), next = new Map();
    let recPos = 0;
    for (let r = 0; r < R; r++) {
      const s = seqs[r], pos = next.get(s) ?? s.len;
      next.set(s, pos + 1);
      if (pos >= M) throw new Error(`more than ${M} positions`);
      if (pos - s.start >= s.cap) throw new Error('sequence is full');
      if (!s.live || (s.parent && !s.parent.live)) throw new Error('sequence was freed');
      if (s.parent?.parent) throw new Error('a sequence can only continue one without a parent');
      const p = s.parent;
      info.set([tokens[r], s.base, p ? p.base : NONE, p ? p.start : 0, s.start, pos, s.cap, p ? p.cap : 0], ROW * r);
      if (rec && r === rec.row) recPos = pos;
    }
    info.set(want, ROW * R);

    // The step's dispatches: [kernel, parameters, workgroups x, y].
    const A = this.at, { h, nh, nkv, hd, inter, vocab, kvDim } = this, runs = this.runs.length;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), recRow = rec ? rec.row : NONE, n = recPos + 1;
    const recFfn = A.rec, recResid = A.rec + runs * inter, recAttn = A.rec + runs * (inter + h);
    const steps = [];
    // Workgroups for x threads, or for x outputs at four a workgroup.
    const wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / 4);
    for (const [from, to, len] of this.copies) steps.push(['copy', [from, to, len], wg(len), 1]);
    this.copies = [];
    steps.push(['embed', [...this.embed, A.x], wg(h), R]);
    this.runs.forEach((L, l) => {
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln1, eps, NONE], R, 1]);
      steps.push(['matvec', [...L.q, A.xn, A.q, 0, NONE, 0], quads(L.q[3]), R]);
      steps.push(['matvec', [...L.k, A.xn, A.k, 0, NONE, 0], quads(L.k[3]), R]);
      steps.push(['matvec', [...L.v, A.xn, A.v, 0, NONE, 0], quads(L.v[3]), R]);
      steps.push(['rope_store', [A.q, A.k, A.v, nh, nkv, hd, l, runs, A.cos, A.sin], wg((nh + nkv) * (hd / 2) + kvDim), R]);
      steps.push(['attention', [A.q, A.att, nh, nh / nkv, hd, kvDim, l, runs, f32(1 / Math.sqrt(hd)), recRow, recAttn], nh, R]);
      steps.push(['matvec', [...L.o, A.att, A.x, 1, NONE, 0], quads(h), R]);
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln2, eps, NONE], R, 1]);
      steps.push(['gate_up', [L.gate[0], L.gate[1], L.gate[2], L.up[1], L.up[2], inter, h, A.xn, A.g, recRow, recFfn + l * inter], quads(inter), R]);
      steps.push(['matvec', [...L.down, A.g, A.x, 1, recRow, recResid + l * h], quads(h), R]);
    });
    steps.push(['rms_norm', [A.x, A.rows, h, this.norm, eps, ROW * R], W, 1]);
    steps.push(['matvec', [...this.head, A.rows, A.logits, 0, NONE, 0], quads(vocab), W]);

    const device = this.device;
    if (steps.length > this.paramSlots) {
      this.paramSlots = Math.max(steps.length, 2 * this.paramSlots);
      this.params = device.createBuffer({ size: SLOT * this.paramSlots, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.bindGroup = null;
    }
    this.bindGroup ??= device.createBindGroup({
      layout: this.layout,
      entries: [this.file, this.work, this.kv, this.rowsBuf].map((buffer, binding) => ({ binding, resource: { buffer } }))
        .concat([{ binding: 4, resource: { buffer: this.params, size: 64 } }]),
    });
    const params = new Uint32Array((SLOT / 4) * steps.length);
    steps.forEach(([, p], i) => params.set(p, (SLOT / 4) * i));
    device.queue.writeBuffer(this.params, 0, params);
    device.queue.writeBuffer(this.rowsBuf, 0, info);

    const logitBytes = 4 * W * vocab, recFloats = rec ? runs * (inter + h + nh * n) : 0;
    const readBytes = logitBytes + 4 * recFloats;
    if (!this.staging || this.staging.size < readBytes) {
      this.staging?.destroy();
      this.staging = device.createBuffer({ size: Math.max(readBytes, 4 * 8 * vocab), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    steps.forEach(([kernel, , x, y], i) => {
      pass.setPipeline(this.pipelines[kernel]);
      pass.setBindGroup(0, this.bindGroup, [SLOT * i]);
      pass.dispatchWorkgroups(x, y);
    });
    pass.end();
    enc.copyBufferToBuffer(this.work, 4 * A.logits, this.staging, 0, logitBytes);
    if (rec) enc.copyBufferToBuffer(this.work, 4 * A.rec, this.staging, logitBytes, 4 * recFloats);
    device.queue.submit([enc.finish()]);
    for (const [s, len] of next) s.len = len;

    await this.staging.mapAsync(GPUMapMode.READ, 0, readBytes);
    const out = new Float32Array(this.staging.getMappedRange(0, readBytes).slice(0));
    this.staging.unmap();
    const logits = want.map((_, i) => out.subarray(i * vocab, (i + 1) * vocab));
    if (rec) {
      // As the record is laid out at A.rec, but the attention read only up to the recorded row's position.
      const m = out.subarray(W * vocab);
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

  lens(v) {
    return this.cpu.lens(v);
  }

  pushes(v) {
    return this.cpu.pushes(v);
  }

  neuronOut(l, j) {
    return this.cpu.neuronOut(l, j);
  }

  logSoftmaxMass(logits, temperature, mask) {
    return this.cpu.logSoftmaxMass(logits, temperature, mask);
  }
}
