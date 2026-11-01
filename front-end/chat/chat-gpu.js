// The chat's model on the GPU, with WebGPU: the guesser's kernels (guesser-gpu.js) over the same file, plus a
// package's LoRA update on every projection (`scale · B (A x)`, as the WebAssembly model and `model::Lora` add it),
// and its fact book (the facts whose key a row's FFN input is within the limit of add their edits after the FFN).
// Used by ChatModel (chat-model.js) when the page asks for the GPU; the interface is ChatModel's sequences, with
// `forward` async. A step runs at most ROWS tokens of one sequence, so the working memory is sized for that, not for
// the context. Packages' factors are stored in f32 in the key/value pool.
import { NONE, ROW, Ranges, SLOT, shader } from '../guesser/guesser-gpu.js';

const ROWS = 64;
// The largest LoRA rank the scratch space holds.
const MAX_RANK = 64;

const loraKernels = /* wgsl */ `
// t[r, i] = A[i] · x[r] for each of the rank rows of A [rank, d] (in the pool). One workgroup per (i, r).
// Params: A, rank, d, x, t.
@compute @workgroup_size(64)
fn lora_a(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let i = wg.x;
  let r = wg.y;
  let d = prm(2u);
  let a = prm(0u) + i * d;
  let x = prm(3u) + r * d;
  var s = 0.0;
  for (var c = t; c < d; c += 64u) { s += kv[a + c] * work[x + c]; }
  let y = reduce(t, s, false);
  if (t == 0u) { work[prm(4u) + r * prm(1u) + i] = y; }
}

// out[r, o] += scale · B[o] · t[r], B [n, rank] in the pool. One thread per (o, r). Params: B, rank, n, t, out, scale.
@compute @workgroup_size(64)
fn lora_b(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = id.x;
  let r = id.y;
  let rank = prm(1u);
  let n = prm(2u);
  if (o >= n) { return; }
  var s = 0.0;
  for (var i = 0u; i < rank; i++) { s += kv[prm(0u) + o * rank + i] * work[prm(3u) + r * rank + i]; }
  work[prm(4u) + r * n + o] += prmf(5u) * s;
}

// gate[r, i] = x[r]'s cosine to fact i's unit key K[i] where it is at least its limit L[i], else -2 (all in the pool
// but x). One workgroup per (i, r). Params: K, L, n, d, x, gate.
@compute @workgroup_size(64)
fn fact_gate(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let i = wg.x;
  let r = wg.y;
  let d = prm(3u);
  let k = prm(0u) + i * d;
  let x = prm(4u) + r * d;
  var s = 0.0;
  var ss = 0.0;
  for (var c = t; c < d; c += 64u) {
    s += kv[k + c] * work[x + c];
    ss += work[x + c] * work[x + c];
  }
  let dotk = reduce(t, s, false);
  let norm = sqrt(reduce(t, ss, false)) + 1e-12;
  let cos = dotk / norm;
  if (t == 0u) { kv[prm(5u) + r * prm(2u) + i] = select(-2.0, cos, cos >= kv[prm(1u) + i]); }
}

// out[r, o] += V[i, o] for the fact i with the highest gate[r, i] over -2, V [n, d] in the pool. One thread per
// (o, r). Params: V, n, d, gate, out.
@compute @workgroup_size(64)
fn fact_add(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = id.x;
  let r = id.y;
  let n = prm(1u);
  let d = prm(2u);
  if (o >= d) { return; }
  // Only the nearest key that fires counts (the first of equals), as memory::FactBook::add.
  var best = -2.0;
  var bi = n;
  for (var i = 0u; i < n; i++) {
    let g = kv[prm(3u) + r * n + i];
    if (g > best) { best = g; bi = i; }
  }
  if (bi < n) { work[prm(4u) + r * d + o] += kv[prm(0u) + bi * d + o]; }
}

// g[r, o] = SiLU(g[r, o]) · u[r, o], for gate and up worked out apart (a package changes both before the SiLU).
// Params: g, u, n.
@compute @workgroup_size(64)
fn silu_mul(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = prm(2u);
  if (id.x >= n) { return; }
  let i = id.y * n + id.x;
  let g = work[prm(0u) + i];
  work[prm(0u) + i] = g / (1.0 + exp(-g)) * work[prm(1u) + i];
}
`;

// A hybrid model's (Qwen3.5): its gated attention's output gate, and its Gated DeltaNet layers, as guesser-wasm's
// `Hybrid` runs them.
const hybridKernels = /* wgsl */ `
// x[r, i] *= sigmoid(g[r, i]). Params: x, g, n.
@compute @workgroup_size(64)
fn sigmoid_mul(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = prm(2u);
  if (id.x >= n) { return; }
  let i = id.y * n + id.x;
  work[prm(0u) + i] *= 1.0 / (1.0 + exp(-work[prm(1u) + i]));
}

// Zeroes n values of the pool. Params: at, n.
@compute @workgroup_size(64)
fn zero(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < prm(1u)) { kv[prm(0u) + id.x] = 0.0; }
}

// A DeltaNet layer's depthwise causal convolution for every (channel, row), then SiLU: over the kernel − 1 inputs
// before the row (the step's earlier rows, else those the sequence saved) and its own. Params: x (the rows' qkv
// projections), out, conv_dim, kernel, weights (file: [conv_dim, kernel] f32), past (pool: [kernel − 1, conv_dim],
// oldest first).
@compute @workgroup_size(64)
fn delta_conv(@builtin(global_invocation_id) id: vec3<u32>) {
  let cd = prm(2u);
  let c = id.x;
  let r = id.y;
  if (c >= cd) { return; }
  let kk = prm(3u);
  let w = prm(4u) + c * kk;
  var y = bitcast<f32>(file[w + kk - 1u]) * work[prm(0u) + r * cd + c];
  for (var j = 0u; j + 1u < kk; j++) {
    let back = kk - 1u - j;
    var v = 0.0;
    if (r >= back) { v = work[prm(0u) + (r - back) * cd + c]; } else { v = kv[prm(5u) + (kk - 1u - (back - r)) * cd + c]; }
    y += bitcast<f32>(file[w + j]) * v;
  }
  work[prm(1u) + r * cd + c] = y / (1.0 + exp(-y));
}

// After delta_conv: the sequence's saved inputs become its last kernel − 1 (of the step's rows, or saved before).
// Params: x, rows, conv_dim, kernel, past.
@compute @workgroup_size(64)
fn delta_conv_keep(@builtin(global_invocation_id) id: vec3<u32>) {
  let cd = prm(2u);
  let c = id.x;
  if (c >= cd) { return; }
  let n = prm(1u);
  let kk = prm(3u);
  let past = prm(4u);
  for (var j = 0u; j + 1u < kk; j++) {
    let back = kk - 1u - j;
    if (n >= back) { kv[past + j * cd + c] = work[prm(0u) + (n - back) * cd + c]; } else { kv[past + j * cd + c] = kv[past + (j + n) * cd + c]; }
  }
}

var<workgroup> pp: array<f32, 128>;

// Attention in parts (wide heads, long conversations): one workgroup per (head, row, CHUNK positions), each the
// scores of its positions, their largest, the sum of e^(score − largest) and the values weighted by those, into
// part [row, head, chunk, head size + 2]; attn_join puts the parts together. So a token's work per workgroup stays
// the same however long the conversation, and more workgroups share it. Params: q, part, heads, query heads per kv
// head, head size, kv_dim, run, runs, scale, unused, chunks.
@compute @workgroup_size(64)
fn attn_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let h = wg.x;
  let r = wg.y;
  let nh = prm(2u);
  let hd = prm(4u);
  let kvd = prm(5u);
  let l = prm(6u);
  let runs = prm(7u);
  let n = rows[r * ${ROW}u + 5u] + 1u;
  let j0 = wg.z * 128u;
  let kvh = (h / prm(3u)) * hd;
  let q = prm(0u) + (r * nh + h) * hd;
  let out = prm(1u) + ((r * nh + h) * prm(10u) + wg.z) * (hd + 2u);
  var m = -3.0e38;
  for (var k = t; k < 128u; k += 64u) {
    var sc = -3.0e38;
    if (j0 + k < n) {
      let key = key_at(r, j0 + k, l, kvd, runs, false) + kvh;
      var a = 0.0;
      for (var c = 0u; c < hd; c++) { a += work[q + c] * kv[key + c]; }
      sc = a * prmf(8u);
    }
    pp[k] = sc;
    m = max(m, sc);
  }
  m = reduce(t, m, true);
  var sum = 0.0;
  for (var k = t; k < 128u; k += 64u) {
    let e = select(0.0, exp(pp[k] - m), j0 + k < n);
    pp[k] = e;
    sum += e;
  }
  sum = reduce(t, sum, false);
  let cnt = select(0u, min(128u, n - j0), n > j0);
  for (var c = t; c < hd; c += 64u) {
    var acc = 0.0;
    for (var k = 0u; k < cnt; k++) { acc += pp[k] * kv[key_at(r, j0 + k, l, kvd, runs, true) + kvh + c]; }
    work[out + c] = acc;
  }
  if (t == 0u) {
    work[out + hd] = m;
    work[out + hd + 1u] = sum;
  }
}

// attn_part's parts of each (head, row) put together into out [row, head, head size]. Params: part, out, heads,
// head size, chunks.
@compute @workgroup_size(64)
fn attn_join(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let h = wg.x;
  let r = wg.y;
  let nh = prm(2u);
  let hd = prm(3u);
  let chunks = prm(4u);
  let base = prm(0u) + (r * nh + h) * chunks * (hd + 2u);
  var mx = -3.0e38;
  for (var s = 0u; s < chunks; s++) { mx = max(mx, work[base + s * (hd + 2u) + hd]); }
  var total = 0.0;
  for (var s = 0u; s < chunks; s++) { total += exp(work[base + s * (hd + 2u) + hd] - mx) * work[base + s * (hd + 2u) + hd + 1u]; }
  for (var c = t; c < hd; c += 64u) {
    var acc = 0.0;
    for (var s = 0u; s < chunks; s++) {
      let at = base + s * (hd + 2u);
      acc += exp(work[at + hd] - mx) * work[at + c];
    }
    work[prm(1u) + (r * nh + h) * hd + c] = acc / total;
  }
}

var<workgroup> dq: array<f32, 128>;
var<workgroup> dkey: array<f32, 128>;
var<workgroup> red128: array<f32, 128>;

fn reduce128(t: u32, v: f32) -> f32 {
  red128[t] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (t < s) { red128[t] += red128[t + s]; }
    workgroupBarrier();
  }
  let r = red128[0];
  workgroupBarrier();
  return r;
}

// One DeltaNet head per workgroup, a thread per value dimension (128 of each), over the step's rows in order: the
// query and key to unit length (the query then over √dk); the memory M [dk, dv] (pool) decays by
// exp(−exp(A_log) · softplus(a + dt_bias)) and moves toward v by β = sigmoid(b) (δ = β (v − Mᵀk), M += k δᵀ); the
// output Mᵀq is normed (RMS, the norm's weights) and times SiLU(z). Params: conv out (each head's q, then k, then v),
// z, b, a, out, memory (pool: this layer's [head, dk, dv]), dt_bias, −exp(A_log), norm (file), heads, rows, eps.
@compute @workgroup_size(128)
fn delta_rule(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  const D = 128u;
  let i = wg.x;
  let heads = prm(9u);
  let cd = heads * 3u * D;
  let mem = prm(5u) + i * D * D;
  for (var r = 0u; r < prm(10u); r++) {
    let x = prm(0u) + r * cd;
    let qt = work[x + i * D + t];
    let kt = work[x + heads * D + i * D + t];
    let sq = reduce128(t, qt * qt);
    let sk = reduce128(t, kt * kt);
    dq[t] = qt * inverseSqrt(sq + 1e-6) / sqrt(f32(D));
    dkey[t] = kt * inverseSqrt(sk + 1e-6);
    workgroupBarrier();
    let beta = 1.0 / (1.0 + exp(-work[prm(2u) + r * heads + i]));
    let ax = work[prm(3u) + r * heads + i] + bitcast<f32>(file[prm(6u) + i]);
    let decay = exp(bitcast<f32>(file[prm(7u) + i]) * select(log(1.0 + exp(ax)), ax, ax > 20.0));
    var held = 0.0;
    for (var j = 0u; j < D; j++) { held += dkey[j] * kv[mem + j * D + t]; }
    let delta = (work[x + 2u * heads * D + i * D + t] - held * decay) * beta;
    var o = 0.0;
    for (var j = 0u; j < D; j++) {
      let m = kv[mem + j * D + t] * decay + dkey[j] * delta;
      kv[mem + j * D + t] = m;
      o += dq[j] * m;
    }
    let ss = reduce128(t, o * o);
    let z = work[prm(1u) + (r * heads + i) * D + t];
    work[prm(4u) + (r * heads + i) * D + t] = o * inverseSqrt(ss / f32(D) + prmf(11u)) * bitcast<f32>(file[prm(8u) + t]) * z / (1.0 + exp(-z));
    workgroupBarrier();
  }
}
`;

const KERNELS = ['embed', 'matvec', 'gate_up', 'rms_norm', 'rope_store', 'attention', 'lora_a', 'lora_b', 'silu_mul', 'fact_gate', 'fact_add', 'copy', 'zero', 'sigmoid_mul', 'delta_conv', 'delta_conv_keep', 'delta_rule', 'attn_part', 'attn_join'];
// Positions per attn_part workgroup.
const CHUNK = 128;
// The most workgroups one dispatch may have along x (WebGPU's least limit): longer copies go in pieces.
const MAX_GROUPS = 65535;

export class ChatGpu {
  /**
   * The model in `memory` (the WebAssembly module's, where ChatModel loaded the file at `file`, `bytes` long) on the
   * GPU, `blobs` being readFile's views of it. Throws where WebGPU or a suitable GPU is missing.
   */
  static async create(memory, file, bytes, meta, blobs, context) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) throw new Error('this browser has no WebGPU');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no GPU available to WebGPU');
    if (adapter.limits.maxStorageBufferBindingSize < bytes) throw new Error(`the GPU can't hold a ${(bytes / 1e6).toFixed(0)} MB buffer`);
    // Every sequence's keys and values are in one pool, a storage buffer: a conversation may take 80% of the most
    // one can hold (the rest for other sequences, packages and saved states), in steps of 1,024 positions. Most
    // desktop GPUs allow 2 GB, so Qwen3.5 (24 KB a position) gets 64K there.
    const c = meta.config, hybrid = !!c.layer_types;
    const runs = hybrid ? c.layer_types.filter((t) => t === 'full_attention').length : c.num_hidden_layers;
    const kvDim = (c.num_key_value_heads ?? c.num_attention_heads) * (c.head_dim ?? c.hidden_size / c.num_attention_heads);
    const most = Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
    context = Math.min(context, Math.max(1024, Math.floor((0.8 * most) / (4 * 2 * runs * kvDim) / 1024) * 1024));
    // SmolLM2's attention keeps a score per position in workgroup memory, next to 64 floats for its sums: 16 KB
    // (every adapter's least) holds 4,032 positions, so a longer context asks for more where the adapter has it. A
    // hybrid model's runs in parts of 128 positions (attn_part, attn_join), so its context needs none of it.
    const shared = adapter.limits.maxComputeWorkgroupStorageSize;
    if (!hybrid) context = Math.min(context, Math.floor(shared / 4) - 64);
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxComputeWorkgroupStorageSize: hybrid ? 16384 : Math.max(16384, 4 * (context + 64)),
      },
    });
    const m = new ChatGpu(device, memory, file, bytes, meta, blobs, context);
    device.pushErrorScope('validation');
    await m.compiling;
    const e = await device.popErrorScope();
    if (e) throw new Error(`the GPU kernels didn't build: ${e.message}`);
    return m;
  }

  /** Frees everything this holds on the GPU; the model can't be used after. */
  destroy() {
    this.device.destroy();
  }

  constructor(device, memory, file, bytes, meta, blobs, context) {
    const c = meta.config;
    this.device = device;
    // The largest buffer the kernels can use (the key/value pool must stay within it).
    this.most = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || 'the GPU was lost'; });
    this.hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
    this.h = c.hidden_size;
    this.nh = c.num_attention_heads;
    this.nkv = c.num_key_value_heads ?? this.nh;
    this.inter = c.intermediate_size;
    this.vocab = c.vocab_size;
    this.eps = c.rms_norm_eps;
    this.layers = c.num_hidden_layers;
    this.kvDim = this.nkv * this.hd;
    this.context = context;
    // The positions a conversation holds (ChatModel.setContext), which the pool's first size is made for.
    this.window = context;
    if (this.hd > 64 ? this.hd % 64 : 64 % this.hd) throw new Error("the GPU kernels can't run this model's shape");
    // A hybrid model (Qwen3.5): attention layers rotate only part of each head, and DeltaNet layers keep a state
    // in the sequence (each layer's memory [head, dk, dv], then each layer's last kernel − 1 convolution inputs).
    this.hybrid = !!c.layer_types;
    this.rot = this.hybrid ? c.rotary_dim : this.hd;
    this.runs = this.layers;
    if (this.hybrid) {
      this.dh = c.linear_num_heads;
      this.kernel = c.linear_conv_kernel_dim;
      if (c.linear_key_head_dim !== 128 || c.linear_value_head_dim !== 128) throw new Error("the GPU kernels run DeltaNet heads of 128 only");
      this.cd = 3 * this.dh * 128;
      this.memLen = this.dh * 128 * 128;
      this.runs = c.layer_types.filter((t) => t === 'full_attention').length;
      this.nDelta = this.layers - this.runs;
      this.stateLen = this.nDelta * (this.memLen + (this.kernel - 1) * this.cd);
    }

    const word = (blob) => {
      const at = blob.byteOffset - file;
      if (at % 4) throw new Error('a blob of the model file is not 4-byte aligned');
      return at / 4;
    };
    const vec = (name) => word(blobs[name]);
    const mat = (name) => {
      const q = blobs[name], s = blobs[`${name}.scale`];
      if (!q || !s) throw new Error(`the model file has no ${name}`);
      const four = s instanceof Uint16Array;
      const [n, d] = four ? q.shape : [s.length, q.length / s.length];
      if (four ? d % 32 : d % 4) throw new Error(`${name} has ${d} columns, which the GPU kernels can't read`);
      return [four ? 4 : 8, word(q), word(s), n, d];
    };
    this.embed = mat('model.embed_tokens.weight');
    this.head = c.tie_word_embeddings ? this.embed : mat('lm_head.weight');
    this.norm = vec('model.norm.weight');
    this.mats = Array.from({ length: this.layers }, (_, l) => {
      const p = `model.layers.${l}.`;
      const L = {
        ln1: vec(`${p}input_layernorm.weight`), ln2: vec(`${p}post_attention_layernorm.weight`),
        gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`), down: mat(`${p}mlp.down_proj.weight`),
      };
      if (this.hybrid && c.layer_types[l] !== 'full_attention') {
        const a = `${p}linear_attn.`;
        return Object.assign(L, {
          delta: true, qkv: mat(`${a}qkv_proj.weight`), z: mat(`${a}z_proj.weight`), b: mat(`${a}in_b.weight`), a: mat(`${a}in_a.weight`),
          out: mat(`${a}out_proj.weight`), conv: vec(`${a}conv1d.weight`), dt: vec(`${a}dt_bias`), na: vec(`${a}neg_a`), norm: vec(`${a}norm.weight`),
        });
      }
      Object.assign(L, { q: mat(`${p}self_attn.q_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`), o: mat(`${p}self_attn.o_proj.weight`) });
      if (this.hybrid) Object.assign(L, { g: mat(`${p}self_attn.gate_proj.weight`), qn: vec(`${p}self_attn.q_norm.weight`), kn: vec(`${p}self_attn.k_norm.weight`) });
      return L;
    });

    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC;
    const size = Math.ceil(bytes / 4) * 4;
    this.file = device.createBuffer({ size, usage: S | D });
    // Straight from the module's memory, in pieces (some drivers limit one write).
    const PIECE = 1 << 26;
    for (let at = 0; at < bytes - (bytes % 4); at += PIECE) device.queue.writeBuffer(this.file, at, memory.buffer, file + at, Math.min(PIECE, bytes - (bytes % 4) - at));
    if (bytes % 4) {
      const tail = new Uint8Array(4);
      tail.set(new Uint8Array(memory.buffer, file + bytes - (bytes % 4), bytes % 4));
      device.queue.writeBuffer(this.file, bytes - (bytes % 4), tail);
    }

    const M = context, h = this.h, half = this.rot / 2, hy = this.hybrid;
    let at = 0;
    const take = (n) => ((at += n), at - n);
    this.at = {
      cos: take(M * half), sin: take(M * half), x: take(ROWS * h), xn: take(ROWS * h), q: take(ROWS * this.nh * this.hd),
      k: take(ROWS * this.kvDim), v: take(ROWS * this.kvDim), att: take(ROWS * this.nh * this.hd), g: take(ROWS * this.inter),
      u: take(ROWS * this.inter), t: take(ROWS * MAX_RANK), rows: take(h), logits: take(this.vocab), rec: take(1),
      gate: take(hy ? ROWS * this.nh * this.hd : 0), qkv: take(hy ? ROWS * this.cd : 0), cv: take(hy ? ROWS * this.cd : 0),
      z: take(hy ? ROWS * this.dh * 128 : 0), b: take(hy ? ROWS * this.dh : 0), a: take(hy ? ROWS * this.dh : 0), core: take(hy ? ROWS * this.dh * 128 : 0),
      part: take(hy ? ROWS * this.nh * Math.ceil(M / CHUNK) * (this.hd + 2) : 0),
    };
    this.work = device.createBuffer({ size: 4 * at, usage: S | D | SRC });
    const cos = new Float32Array(M * half), sin = new Float32Array(M * half);
    for (let i = 0; i < half; i++) {
      const f = Math.fround(1 / Math.pow(c.rope_theta, (2 * i) / this.rot));
      for (let p = 0; p < M; p++) {
        const a = Math.fround(p * f);
        cos[p * half + i] = Math.cos(a);
        sin[p * half + i] = Math.sin(a);
      }
    }
    device.queue.writeBuffer(this.work, 4 * this.at.cos, cos);
    device.queue.writeBuffer(this.work, 4 * this.at.sin, sin);
    this.rowsBuf = device.createBuffer({ size: 4 * (ROW * ROWS + 1), usage: S | D });
    this.staging = device.createBuffer({ size: 4 * this.vocab, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.params = null;
    this.paramSlots = 0;
    this.kv = null;
    this.bindGroup = null;
    this.pool = new Ranges(0, (n, need) => this.growPool(n, need));
    this.pool.alloc(1);

    // The shared kernels' one-pass attention keeps a score per position in workgroup memory (`maxPos` of them); a
    // hybrid model's attention runs in parts (attn_part, attn_join) instead, so its copy is made tiny.
    const module = device.createShaderModule({ code: shader(hy ? 64 : M) + loraKernels + hybridKernels });
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipelines = {};
    this.compiling = Promise.all(KERNELS.map(async (entryPoint) => {
      this.pipelines[entryPoint] = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } });
    }));
  }

  /** A pool of `n` floats where the GPU allows it, else of at least `need` (and room for one sequence to start with,
   *  at its first size: ChatModel's FIRST_CAP), keeping what the old one held. */
  growPool(n, need = n) {
    const most = Math.floor(this.most / 4);
    const size = Math.max(need, Math.min(n, most), 2 * this.runs * Math.min(this.window, 2048) * this.kvDim + (this.stateLen ?? 0) + (1 << 22));
    // Past the GPU's limit WebGPU would make an unusable buffer without a word, and the replies would be garbage.
    if (size > most) throw new Error(`the conversations need ${(4 * size / 2 ** 20).toFixed(0)} MB of GPU memory in one buffer, more than this GPU allows: a shorter context fits`);
    const kv = this.device.createBuffer({ size: 4 * size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (this.kv) {
      const e = this.device.createCommandEncoder();
      e.copyBufferToBuffer(this.kv, 0, kv, 0, this.kv.size);
      this.device.queue.submit([e.finish()]);
      const old = this.kv;
      this.device.queue.onSubmittedWorkDone().then(() => old.destroy());
    }
    this.kv = kv;
    this.bindGroup = null;
    return size;
  }

  /** A sequence's keys and values: [k | v], each [layer, position, kv_dim]; a hybrid model's, of its attention
   *  layers, then its DeltaNet state (`state`, zeroed), with copies of it saved by `saveState` (`saved`, by slot). */
  newSeq(cap) {
    const kv = 2 * this.runs * cap * this.kvDim, size = kv + (this.stateLen ?? 0);
    const s = { base: this.pool.alloc(size), size, cap, len: 0, lora: null, state: 0, saved: [] };
    if (this.hybrid) {
      s.state = s.base + kv;
      this.clearState(s);
    }
    return s;
  }

  /** Room for `cap` positions in `s`, keeping its first `used` positions' keys and values and its DeltaNet state
   *  (the states it saved are apart, and stay where they are). They go through a buffer of their own: copied out,
   *  the old room freed, and the new room (which may take it) laid out from the copy, so the pool never has to hold
   *  both, which near the GPU's limit it couldn't (a 32K sequence growing to 62K needed 2.3 GB of a 2 GB limit). */
  growSeq(s, cap, used) {
    if (cap <= s.cap) return;
    const d = this.kvDim, runs = this.runs, st = this.hybrid ? this.stateLen : 0;
    const half = (c) => runs * c * d; // keys of `c` positions in every layer; the values follow them
    const n = 2 * half(used) + st;
    const temp = this.device.createBuffer({ size: 4 * Math.max(n, 1), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const out = this.device.createCommandEncoder();
    for (let l = 0; l < runs && used; l++) {
      out.copyBufferToBuffer(this.kv, 4 * (s.base + l * s.cap * d), temp, 4 * l * used * d, 4 * used * d);
      out.copyBufferToBuffer(this.kv, 4 * (s.base + half(s.cap) + l * s.cap * d), temp, 4 * (half(used) + l * used * d), 4 * used * d);
    }
    if (st) out.copyBufferToBuffer(this.kv, 4 * s.state, temp, 4 * 2 * half(used), 4 * st);
    this.device.queue.submit([out.finish()]);
    this.pool.free(s.base, s.size);
    const kv = 2 * half(cap), size = kv + st;
    // May make the pool again (growPool copies the old one over first, after the copy above).
    const base = this.pool.alloc(size);
    const back = this.device.createCommandEncoder();
    for (let l = 0; l < runs && used; l++) {
      back.copyBufferToBuffer(temp, 4 * l * used * d, this.kv, 4 * (base + l * cap * d), 4 * used * d);
      back.copyBufferToBuffer(temp, 4 * (half(used) + l * used * d), this.kv, 4 * (base + half(cap) + l * cap * d), 4 * used * d);
    }
    if (st) back.copyBufferToBuffer(temp, 4 * 2 * half(used), this.kv, 4 * (base + kv), 4 * st);
    this.device.queue.submit([back.finish()]);
    this.device.queue.onSubmittedWorkDone().then(() => temp.destroy());
    Object.assign(s, { base, size, cap, state: this.hybrid ? base + kv : s.state });
  }

  freeSeq(s) {
    if (s.size) this.pool.free(s.base, s.size);
    for (const at of s.saved ?? []) if (at !== undefined) this.pool.free(at, this.stateLen);
    s.size = 0;
    s.saved = [];
  }

  /** Copies (or with `from` null, zeroes) `n` values of the pool, on the queue after what came before. */
  poolOp(from, to, n) {
    const steps = [];
    for (let at = 0; at < n; at += 64 * MAX_GROUPS) {
      const k = Math.min(64 * MAX_GROUPS, n - at);
      steps.push(from === null ? ['zero', [to + at, k], Math.ceil(k / 64), 1] : ['copy', [from + at, to + at, k], Math.ceil(k / 64), 1]);
    }
    this.run(steps);
  }

  /** A hybrid model's sequence: its DeltaNet state kept in `slot`, put back from it, or that of position 0. */
  saveState(s, slot) {
    s.saved[slot] ??= this.pool.alloc(this.stateLen);
    this.poolOp(s.state, s.saved[slot], this.stateLen);
  }

  loadState(s, slot) {
    this.poolOp(s.saved[slot], s.state, this.stateLen);
  }

  clearState(s) {
    this.poolOp(null, s.state, this.stateLen);
  }

  /**
   * A package's factors ([layer][matrix] = { a: {rows, cols, w}, b }, or null at rank 0) and fact book ({ layer, n,
   * keys, values, limits } or null) into the pool, with room for the book's gates of a step's rows.
   */
  loadPackage(rank, scale, factors, facts) {
    if (rank > MAX_RANK) throw new Error(`rank ${rank} is more than the GPU's ${MAX_RANK}`);
    // Written as allocated: if the pool grows meanwhile, its copy is queued after the writes before it.
    const put = (w) => {
      const at = this.pool.alloc(w.length);
      this.device.queue.writeBuffer(this.kv, 4 * at, w);
      return [at, w.length];
    };
    // A hybrid model's layers have no factors in some places (chat-model.js's packMatrices): null there.
    const mats = factors ? factors.map((layer) => layer.map((f) => f && { a: put(f.a.w), b: put(f.b.w) })) : null;
    const book = facts && {
      layer: facts.layer, n: facts.n, keys: put(facts.keys), values: put(facts.values), limits: put(facts.limits),
      gate: [this.pool.alloc(ROWS * facts.n), ROWS * facts.n],
    };
    return { rank, scale, mats, facts: book, live: true };
  }

  freePackage(p) {
    if (!p.live) return;
    p.live = false;
    for (const layer of p.mats ?? []) for (const m of layer) if (m) for (const [at, n] of [m.a, m.b]) this.pool.free(at, n);
    if (p.facts) for (const [at, n] of [p.facts.keys, p.facts.values, p.facts.limits, p.facts.gate]) this.pool.free(at, n);
  }

  /** Runs `tokens` (at most ROWS) on `s` from position `s.len`; resolves to the logits after the last. */
  async forward(s, tokens) {
    if (this.lost) throw new Error(`GPU: ${this.lost}`);
    const R = tokens.length;
    if (R > ROWS) throw new Error(`more than ${ROWS} tokens a step`);
    if (s.len + R > s.cap) throw new Error(`more than ${s.cap} positions`);
    const info = new Uint32Array(ROW * R + 1);
    tokens.forEach((t, r) => info.set([t, s.base, NONE, 0, 0, s.len + r, s.cap, 0], ROW * r));
    info[ROW * R] = R - 1;

    const A = this.at, { h, nh, nkv, hd, inter, vocab, kvDim, layers } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), lora = s.lora?.mats ? s.lora : null, facts = s.lora?.facts;
    const wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / 4);
    const steps = [];
    // scale · B (A x) added to out, for matrix m (0 q, 1 k, 2 v, 3 o, 4 gate, 5 up, 6 down) of layer l.
    const addLora = (l, m, x, d, out, n) => {
      if (!lora) return;
      const f = lora.mats[l][m];
      if (!f) return;
      steps.push(['lora_a', [f.a[0], lora.rank, d, x, A.t], lora.rank, R]);
      steps.push(['lora_b', [f.b[0], lora.rank, n, A.t, out, f32(lora.scale)], wg(n), R]);
    };
    steps.push(['embed', [...this.embed, A.x], wg(h), R]);
    if (this.hybrid) this.hybridLayers(s, R, steps, addLora, !!lora);
    else this.mats.forEach((L, l) => {
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln1, eps, NONE], R, 1]);
      for (const [m, W, out] of [[0, L.q, A.q], [1, L.k, A.k], [2, L.v, A.v]]) {
        steps.push(['matvec', [...W, A.xn, out, 0, NONE, 0], quads(W[3]), R]);
        addLora(l, m, A.xn, h, out, W[3]);
      }
      steps.push(['rope_store', [A.q, A.k, A.v, nh, nkv, hd, l, layers, A.cos, A.sin], wg((nh + nkv) * (hd / 2) + kvDim), R]);
      steps.push(['attention', [A.q, A.att, nh, nh / nkv, hd, kvDim, l, layers, f32(1 / Math.sqrt(hd)), NONE, A.rec], nh, R]);
      steps.push(['matvec', [...L.o, A.att, A.x, 1, NONE, 0], quads(h), R]);
      addLora(l, 3, A.att, nh * hd, A.x, h);
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln2, eps, NONE], R, 1]);
      if (lora) {
        steps.push(['matvec', [...L.gate, A.xn, A.g, 0, NONE, 0], quads(inter), R]);
        addLora(l, 4, A.xn, h, A.g, inter);
        steps.push(['matvec', [...L.up, A.xn, A.u, 0, NONE, 0], quads(inter), R]);
        addLora(l, 5, A.xn, h, A.u, inter);
        steps.push(['silu_mul', [A.g, A.u, inter], wg(inter), R]);
      } else {
        steps.push(['gate_up', [L.gate[0], L.gate[1], L.gate[2], L.up[1], L.up[2], inter, h, A.xn, A.g, NONE, A.rec], quads(inter), R]);
      }
      steps.push(['matvec', [...L.down, A.g, A.x, 1, NONE, 0], quads(h), R]);
      addLora(l, 6, A.g, inter, A.x, h);
      if (facts && facts.layer === l) {
        // A.xn still holds the FFN's input.
        steps.push(['fact_gate', [facts.keys[0], facts.limits[0], facts.n, h, A.xn, facts.gate[0]], facts.n, R]);
        steps.push(['fact_add', [facts.values[0], facts.n, h, facts.gate[0], A.x], wg(h), R]);
      }
    });
    steps.push(['rms_norm', [A.x, A.rows, h, this.norm, eps, ROW * R], 1, 1]);
    steps.push(['matvec', [...this.head, A.rows, A.logits, 0, NONE, 0], quads(vocab), 1]);
    this.run(steps, info);
    s.len += R;
    await this.staging.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.staging.getMappedRange().slice(0));
    this.staging.unmap();
    return logits;
  }

  /** A hybrid model's layers for a step of `R` rows of `s`, into `steps`. */
  hybridLayers(s, R, steps, addLora, withLora) {
    const A = this.at, { h, nh, nkv, hd, inter, kvDim, cd, dh, kernel, memLen, nDelta, runs, rot } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / 4);
    // The attention's parts: CHUNK positions each, as many as the step's last row reads.
    const chunks = Math.ceil((s.len + R) / CHUNK);
    let ai = 0, di = 0;
    // A package's places (chat-model.js's packMatrices): an attention layer's q 0, k 1, v 2, o 3, gate 4, up 5,
    // down 6 and output gate 7; a DeltaNet layer's qkv 0, z 1, out 2, and gate, up and down as any layer's.
    this.mats.forEach((L, l) => {
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln1, eps, NONE], R, 1]);
      if (L.delta) {
        for (const [W, out] of [[L.qkv, A.qkv], [L.z, A.z], [L.b, A.b], [L.a, A.a]]) steps.push(['matvec', [...W, A.xn, out, 0, NONE, 0], quads(W[3]), R]);
        addLora(l, 0, A.xn, h, A.qkv, cd);
        addLora(l, 1, A.xn, h, A.z, dh * 128);
        const past = s.state + nDelta * memLen + di * (kernel - 1) * cd;
        steps.push(['delta_conv', [A.qkv, A.cv, cd, kernel, L.conv, past], wg(cd), R]);
        steps.push(['delta_conv_keep', [A.qkv, R, cd, kernel, past], wg(cd), 1]);
        steps.push(['delta_rule', [A.cv, A.z, A.b, A.a, A.core, s.state + di * memLen, L.dt, L.na, L.norm, dh, R, eps], dh, 1]);
        steps.push(['matvec', [...L.out, A.core, A.x, 1, NONE, 0], quads(h), R]);
        addLora(l, 2, A.core, dh * 128, A.x, h);
        di++;
      } else {
        for (const [W, out] of [[L.q, A.q], [L.g, A.gate], [L.k, A.k], [L.v, A.v]]) steps.push(['matvec', [...W, A.xn, out, 0, NONE, 0], quads(W[3]), R]);
        addLora(l, 0, A.xn, h, A.q, nh * hd);
        addLora(l, 7, A.xn, h, A.gate, nh * hd);
        addLora(l, 1, A.xn, h, A.k, kvDim);
        addLora(l, 2, A.xn, h, A.v, kvDim);
        // Each head's queries and keys normed in place (rows of hd), then rotated and stored.
        steps.push(['rms_norm', [A.q, A.q, hd, L.qn, eps, NONE], R * nh, 1]);
        steps.push(['rms_norm', [A.k, A.k, hd, L.kn, eps, NONE], R * nkv, 1]);
        steps.push(['rope_store', [A.q, A.k, A.v, nh, nkv, hd, ai, runs, A.cos, A.sin, rot], wg((nh + nkv) * (rot / 2) + kvDim + nkv * (hd - rot)), R]);
        steps.push(['attn_part', [A.q, A.part, nh, nh / nkv, hd, kvDim, ai, runs, f32(1 / Math.sqrt(hd)), NONE, chunks], nh, R, chunks]);
        steps.push(['attn_join', [A.part, A.att, nh, hd, chunks], nh, R]);
        steps.push(['sigmoid_mul', [A.att, A.gate, nh * hd], wg(nh * hd), R]);
        steps.push(['matvec', [...L.o, A.att, A.x, 1, NONE, 0], quads(h), R]);
        addLora(l, 3, A.att, nh * hd, A.x, h);
        ai++;
      }
      steps.push(['rms_norm', [A.x, A.xn, h, L.ln2, eps, NONE], R, 1]);
      if (withLora) {
        steps.push(['matvec', [...L.gate, A.xn, A.g, 0, NONE, 0], quads(inter), R]);
        addLora(l, 4, A.xn, h, A.g, inter);
        steps.push(['matvec', [...L.up, A.xn, A.u, 0, NONE, 0], quads(inter), R]);
        addLora(l, 5, A.xn, h, A.u, inter);
        steps.push(['silu_mul', [A.g, A.u, inter], wg(inter), R]);
      } else {
        steps.push(['gate_up', [L.gate[0], L.gate[1], L.gate[2], L.up[1], L.up[2], inter, h, A.xn, A.g, NONE, A.rec], quads(inter), R]);
      }
      steps.push(['matvec', [...L.down, A.g, A.x, 1, NONE, 0], quads(h), R]);
      addLora(l, 6, A.g, inter, A.x, h);
    });
  }

  /** Encodes and submits `steps` ([kernel, params, x, y]); with `info` (a forward step's rows), also its rows and the
   *  copy of the logits out. */
  run(steps, info = null) {
    const device = this.device;
    if (steps.length > this.paramSlots) {
      this.paramSlots = Math.max(steps.length, 2 * this.paramSlots);
      this.params?.destroy();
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
    if (info) device.queue.writeBuffer(this.rowsBuf, 0, info);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    steps.forEach(([kernel, , x, y, z = 1], i) => {
      pass.setPipeline(this.pipelines[kernel]);
      pass.setBindGroup(0, this.bindGroup, [SLOT * i]);
      pass.dispatchWorkgroups(x, y, z);
    });
    pass.end();
    if (info) enc.copyBufferToBuffer(this.work, 4 * this.at.logits, this.staging, 0, 4 * this.vocab);
    device.queue.submit([enc.finish()]);
  }
}
