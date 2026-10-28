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

const KERNELS = ['embed', 'matvec', 'gate_up', 'rms_norm', 'rope_store', 'attention', 'lora_a', 'lora_b', 'silu_mul', 'fact_gate', 'fact_add'];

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
    // Attention keeps a score per position in workgroup memory, next to 64 floats for its sums: 16 KB (every
    // adapter's least) holds 4,032 positions, so a longer context asks for more where the adapter has it.
    const shared = adapter.limits.maxComputeWorkgroupStorageSize;
    context = Math.min(context, Math.floor(shared / 4) - 64);
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxComputeWorkgroupStorageSize: Math.max(16384, 4 * (context + 64)),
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
    if (64 % this.hd) throw new Error("the GPU kernels can't run this model's shape");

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
      return {
        ln1: vec(`${p}input_layernorm.weight`), ln2: vec(`${p}post_attention_layernorm.weight`),
        q: mat(`${p}self_attn.q_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`),
        o: mat(`${p}self_attn.o_proj.weight`), gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`),
        down: mat(`${p}mlp.down_proj.weight`),
      };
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

    const M = context, h = this.h, half = this.hd / 2;
    let at = 0;
    const take = (n) => ((at += n), at - n);
    this.at = {
      cos: take(M * half), sin: take(M * half), x: take(ROWS * h), xn: take(ROWS * h), q: take(ROWS * this.nh * this.hd),
      k: take(ROWS * this.kvDim), v: take(ROWS * this.kvDim), att: take(ROWS * this.nh * this.hd), g: take(ROWS * this.inter),
      u: take(ROWS * this.inter), t: take(ROWS * MAX_RANK), rows: take(h), logits: take(this.vocab), rec: take(1),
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
    this.rowsBuf = device.createBuffer({ size: 4 * (ROW * ROWS + 1), usage: S | D });
    this.staging = device.createBuffer({ size: 4 * this.vocab, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.params = null;
    this.paramSlots = 0;
    this.kv = null;
    this.bindGroup = null;
    this.pool = new Ranges(0, (n) => this.growPool(n));
    this.pool.alloc(1);

    const module = device.createShaderModule({ code: shader(M) + loraKernels });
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

  /** A pool of at least `n` floats (room for one sequence to start with), keeping what the old one held. */
  growPool(n) {
    const size = Math.max(n, 2 * this.layers * this.window * this.kvDim + (1 << 22));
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

  /** A sequence's keys and values: [k | v], each [layer, position, kv_dim]. */
  newSeq(cap) {
    const size = 2 * this.layers * cap * this.kvDim;
    return { base: this.pool.alloc(size), size, cap, len: 0, lora: null };
  }

  freeSeq(s) {
    if (s.size) this.pool.free(s.base, s.size);
    s.size = 0;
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
    const mats = factors ? factors.map((layer) => layer.map((f) => ({ a: put(f.a.w), b: put(f.b.w) }))) : null;
    const book = facts && {
      layer: facts.layer, n: facts.n, keys: put(facts.keys), values: put(facts.values), limits: put(facts.limits),
      gate: [this.pool.alloc(ROWS * facts.n), ROWS * facts.n],
    };
    return { rank, scale, mats, facts: book, live: true };
  }

  freePackage(p) {
    if (!p.live) return;
    p.live = false;
    for (const layer of p.mats ?? []) for (const m of layer) for (const [at, n] of [m.a, m.b]) this.pool.free(at, n);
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
      steps.push(['lora_a', [f.a[0], lora.rank, d, x, A.t], lora.rank, R]);
      steps.push(['lora_b', [f.b[0], lora.rank, n, A.t, out, f32(lora.scale)], wg(n), R]);
    };
    steps.push(['embed', [...this.embed, A.x], wg(h), R]);
    this.mats.forEach((L, l) => {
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
    device.queue.writeBuffer(this.rowsBuf, 0, info);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    steps.forEach(([kernel, , x, y], i) => {
      pass.setPipeline(this.pipelines[kernel]);
      pass.setBindGroup(0, this.bindGroup, [SLOT * i]);
      pass.dispatchWorkgroups(x, y);
    });
    pass.end();
    enc.copyBufferToBuffer(this.work, 4 * A.logits, this.staging, 0, 4 * vocab);
    device.queue.submit([enc.finish()]);
    s.len += R;
    await this.staging.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.staging.getMappedRange().slice(0));
    this.staging.unmap();
    return logits;
  }
}
