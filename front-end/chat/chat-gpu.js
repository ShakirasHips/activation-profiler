// The chat's model on the GPU, with WebGPU: the guesser's kernels (guesser-gpu.js) over the same file, plus a
// package's LoRA update on every projection (`scale · B (A x)`, as the WebAssembly model and `model::Lora` add it),
// and its fact book (the facts whose key a row's FFN input is within the limit of add their edits after the FFN).
// Used by ChatModel (chat-model.js) when the page asks for the GPU; the interface is ChatModel's sequences, with
// `forward` async. A step runs at most ROWS tokens of one sequence, so the working memory is sized for that, not for
// the context. Packages' factors are stored in f32 in the key/value pool.
import { NONE, ROW, Ranges, SLOT } from '../guesser/guesser-gpu.js';
import { readFile } from '../guesser/guesser.js';

// The kernels this shares with the guesser (guesser-gpu.js: the bindings, matvec, gate_up, rms_norm, rope_store...),
// its own copy since 2026-11-04 so they can change for Qwen3.5 alone; with a dispatch's parameters 32 words, and
// matvec4.
// The kernels shared with every model, with `xs` (a row's staged input) as wide as the model's hidden size.
const commonSrc = (XS) => /* wgsl */ `
struct Params { v: array<vec4<u32>, 8> }
@group(0) @binding(0) var<storage, read> file: array<u32>;
@group(0) @binding(1) var<storage, read_write> work: array<f32>;
@group(0) @binding(2) var<storage, read_write> kv: array<f32>;
@group(0) @binding(3) var<storage, read> rows: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;

const NONE = 0xffffffffu;
fn prm(i: u32) -> u32 { return P.v[i / 4u][i % 4u]; }
fn prmf(i: u32) -> f32 { return bitcast<f32>(prm(i)); }

// Scale i of a 4-bit matrix: an f16 at word s, or (bits >> 3 being 1 + the word of the matrix's table of 256 f32
// scales) a byte at s into the table.
fn scale4(bits: u32, s: u32, i: u32) -> f32 {
  let t = bits >> 3u;
  if (t == 0u) {
    let w = unpack2x16float(file[s + i / 2u]);
    return select(w.x, w.y, (i & 1u) == 1u);
  }
  let b = (file[s + i / 4u] >> (8u * (i % 4u))) & 255u;
  return bitcast<f32>(file[t - 1u + b]);
}

// Lane lane of LANES' share of row o of a matrix (bits, weights q and scales s as word offsets, d columns)
// times the d values at work[x]: every LANES-th word (int8) or group of 32 (4-bit). bits & 7 is the bits; the rest
// names a 4-bit matrix's scale table (scale4).
// 4-bit: in each group of 32 weights, byte j holds weight j (low four bits) and j + 16 (high four), each + 8.
// The loops take two groups (4-bit) or four words (int8) at a time, their loads all out before the sums, which are
// in the order a group or word at a time sums them (until 2026-11-08 a load waited for the sums before it).
const LANES = 16u;
fn words4(at: u32) -> vec4<u32> { return vec4<u32>(file[at], file[at + 1u], file[at + 2u], file[at + 3u]); }
// A group of 32 4-bit weights (its four words) times the 32 values at work[xg].
fn group_w(w: vec4<u32>, xg: u32) -> f32 {
  var a = 0.0;
  for (var t = 0u; t < 4u; t++) {
    let x = xg + 4u * t;
    for (var k = 0u; k < 4u; k++) {
      let b = (w[t] >> (8u * k)) & 255u;
      a += (f32(b & 15u) - 8.0) * work[x + k] + (f32(b >> 4u) - 8.0) * work[x + 16u + k];
    }
  }
  return a;
}
// A word of four int8 weights times the four values at work[xc].
fn word8_w(w: i32, xc: u32) -> f32 {
  return f32(extractBits(w, 0u, 8u)) * work[xc] + f32(extractBits(w, 8u, 8u)) * work[xc + 1u]
       + f32(extractBits(w, 16u, 8u)) * work[xc + 2u] + f32(extractBits(w, 24u, 8u)) * work[xc + 3u];
}
fn dq_byte(q: u32, at: u32) -> u32 { return (file[q + at / 4u] >> (8u * (at % 4u))) & 255u; }
// A lane's share of row o of a matrix held as dictionary codes (dictcode.rs; bits 2, the lengths' word above it,
// s the strings), multiplied as coded: each 12-bit word names a string of 1 to 8 integers (zeros after them),
// which is multiplied with the input where the row stands, and the row moves on by the string's length. A row is
// LANES runs of columns, each starting at a code word the file lists, so a lane walks its own. Lane 0 adds the
// integers listed apart; the result is times the row's step (the columns' are in the input).
fn dot_codes_w(bits: u32, q: u32, s: u32, d: u32, o: u32, x: u32, lane: u32) -> f32 {
  let g = dq_byte(q, file[q + 7u] + o);
  let sy = s + g * 4096u * DQW;
  let ln = 4u * (bits >> 3u) + g * 4096u;
  let b0 = file[q + 9u] + file[q + file[q + 8u] / 4u + o];
  // A row's table of LANES: each run's first code word (runs of d / LANES columns; header word 19 is 16), or the
  // code words a run and each later run's first column (17: every lane the same number of steps, where runs of
  // equal columns had the lanes of a workgroup wait for its longest).
  let la = file[q + 18u] + 2u * o * LANES;
  let t0 = (file[q + la / 4u] >> (8u * (la % 4u))) & 65535u;
  let lb = la + 2u * lane;
  let tl = (file[q + lb / 4u] >> (8u * (lb % 4u))) & 65535u;
  var per = 65535u;
  var j0 = tl;
  var c = lane * (d / LANES);
  var end = c + d / LANES;
  if (file[q + 19u] >= 17u) {
    per = t0;
    j0 = lane * per;
    c = select(tl, 0u, lane == 0u);
    end = d;
  }
  // The code words are a stream of 12 bits each from bit p0: a word of the file is read once for the 2.7 it holds.
  let p0 = 8u * b0 + 12u * j0;
  var wi = q + p0 / 32u;
  var have = 32u - p0 % 32u;
  var buf = file[wi] >> (p0 % 32u);
  var acc = 0.0;
  for (var k = 0u; k < per && c < end; k++) {
    var v = buf;
    if (have < 12u) {
      wi++;
      let nx = file[wi];
      v |= nx << have;
      buf = nx >> (12u - have);
      have += 20u;
    } else {
      buf >>= 12u;
      have -= 12u;
    }
    v &= 4095u;
    let lo = bitcast<i32>(file[sy + DQW * v]);
    var len = 0u;
    if (DQW == 4u) { len = file[sy + 4u * v + 2u]; c += file[sy + 4u * v + 3u]; } else { len = (file[(ln + v) / 4u] >> (8u * ((ln + v) % 4u))) & 255u; }
    if (c + 8u <= d) {
      acc += f32(extractBits(lo, 0u, 8u)) * work[x + c] + f32(extractBits(lo, 8u, 8u)) * work[x + c + 1u]
           + f32(extractBits(lo, 16u, 8u)) * work[x + c + 2u] + f32(extractBits(lo, 24u, 8u)) * work[x + c + 3u];
      if (len > 4u) {
        let hi = bitcast<i32>(file[sy + DQW * v + 1u]);
        acc += f32(extractBits(hi, 0u, 8u)) * work[x + c + 4u] + f32(extractBits(hi, 8u, 8u)) * work[x + c + 5u]
             + f32(extractBits(hi, 16u, 8u)) * work[x + c + 6u] + f32(extractBits(hi, 24u, 8u)) * work[x + c + 7u];
      }
    } else {
      let hi = bitcast<i32>(file[sy + DQW * v + 1u]);
      for (var i = 0u; c + i < d; i++) { acc += f32(extractBits(select(lo, hi, i >= 4u), 8u * (i % 4u), 8u)) * work[x + c + i]; }
    }
    c += len;
  }
  if (lane == 0u) {
    let eo = q + file[q + 10u] / 4u + o;
    let es = q + file[q + 11u] / 4u;
    for (var e = file[eo]; e < file[eo + 1u]; e++) {
      let p = file[es + e];
      acc += f32(bitcast<i32>(p) >> 16u) * work[x + (p & 65535u)];
    }
  }
  return acc * bitcast<f32>(file[q + file[q + 12u] / 4u + o]);
}
// dot_codes_w for nr rows (d apart from x) at once, into acc: the codes are walked once for all of them.
const CR = 8u;
fn dot_codes_rows(bits: u32, q: u32, s: u32, d: u32, o: u32, x: u32, lane: u32, nr: u32, acc: ptr<function, array<f32, 8>>) {
  let g = dq_byte(q, file[q + 7u] + o);
  let sy = s + g * 4096u * DQW;
  let ln = 4u * (bits >> 3u) + g * 4096u;
  let b0 = file[q + 9u] + file[q + file[q + 8u] / 4u + o];
  // A row's table of LANES: each run's first code word (runs of d / LANES columns; header word 19 is 16), or the
  // code words a run and each later run's first column (17: every lane the same number of steps, where runs of
  // equal columns had the lanes of a workgroup wait for its longest).
  let la = file[q + 18u] + 2u * o * LANES;
  let t0 = (file[q + la / 4u] >> (8u * (la % 4u))) & 65535u;
  let lb = la + 2u * lane;
  let tl = (file[q + lb / 4u] >> (8u * (lb % 4u))) & 65535u;
  var per = 65535u;
  var j0 = tl;
  var c = lane * (d / LANES);
  var end = c + d / LANES;
  if (file[q + 19u] >= 17u) {
    per = t0;
    j0 = lane * per;
    c = select(tl, 0u, lane == 0u);
    end = d;
  }
  // The code words are a stream of 12 bits each from bit p0: a word of the file is read once for the 2.7 it holds.
  let p0 = 8u * b0 + 12u * j0;
  var wi = q + p0 / 32u;
  var have = 32u - p0 % 32u;
  var buf = file[wi] >> (p0 % 32u);
  for (var k = 0u; k < per && c < end; k++) {
    var v = buf;
    if (have < 12u) {
      wi++;
      let nx = file[wi];
      v |= nx << have;
      buf = nx >> (12u - have);
      have += 20u;
    } else {
      buf >>= 12u;
      have -= 12u;
    }
    v &= 4095u;
    let lo = bitcast<i32>(file[sy + DQW * v]);
    var len = 0u;
    if (DQW == 4u) { len = file[sy + 4u * v + 2u]; c += file[sy + 4u * v + 3u]; } else { len = (file[(ln + v) / 4u] >> (8u * ((ln + v) % 4u))) & 255u; }
    let full = c + 8u <= d;
    var hi = 0;
    if (len > 4u || !full) { hi = bitcast<i32>(file[sy + DQW * v + 1u]); }
    let l0 = f32(extractBits(lo, 0u, 8u));
    let l1 = f32(extractBits(lo, 8u, 8u));
    let l2 = f32(extractBits(lo, 16u, 8u));
    let l3 = f32(extractBits(lo, 24u, 8u));
    let h0 = f32(extractBits(hi, 0u, 8u));
    let h1 = f32(extractBits(hi, 8u, 8u));
    let h2 = f32(extractBits(hi, 16u, 8u));
    let h3 = f32(extractBits(hi, 24u, 8u));
    for (var r = 0u; r < nr; r++) {
      let xc = x + r * d + c;
      if (full) {
        var a = l0 * work[xc] + l1 * work[xc + 1u] + l2 * work[xc + 2u] + l3 * work[xc + 3u];
        if (len > 4u) { a += h0 * work[xc + 4u] + h1 * work[xc + 5u] + h2 * work[xc + 6u] + h3 * work[xc + 7u]; }
        (*acc)[r] += a;
      } else {
        for (var i = 0u; c + i < d; i++) { (*acc)[r] += f32(extractBits(select(lo, hi, i >= 4u), 8u * (i % 4u), 8u)) * work[xc + i]; }
      }
    }
    c += len;
  }
  if (lane == 0u) {
    let eo = q + file[q + 10u] / 4u + o;
    let es = q + file[q + 11u] / 4u;
    for (var e = file[eo]; e < file[eo + 1u]; e++) {
      let p = file[es + e];
      for (var r = 0u; r < nr; r++) { (*acc)[r] += f32(bitcast<i32>(p) >> 16u) * work[x + r * d + (p & 65535u)]; }
    }
  }
  let gain = bitcast<f32>(file[q + file[q + 12u] / 4u + o]);
  for (var r = 0u; r < nr; r++) { (*acc)[r] *= gain; }
}
fn dot_part(bits: u32, q: u32, s: u32, d: u32, o: u32, x: u32, lane: u32) -> f32 {
  if ((bits & 7u) == 2u) { return dot_codes_w(bits, q, s, d, o, x, lane); }
  var acc = 0.0;
  if ((bits & 7u) == 4u) {
    let groups = d / 32u;
    let row = o * (d / 2u);
    var g = lane;
    for (; g + LANES < groups; g += 2u * LANES) {
      let w0 = words4(q + (row + g * 16u) / 4u);
      let w1 = words4(q + (row + (g + LANES) * 16u) / 4u);
      let s0 = scale4(bits, s, o * groups + g);
      let s1 = scale4(bits, s, o * groups + g + LANES);
      acc += group_w(w0, x + g * 32u) * s0;
      acc += group_w(w1, x + (g + LANES) * 32u) * s1;
    }
    if (g < groups) { acc += group_w(words4(q + (row + g * 16u) / 4u), x + g * 32u) * scale4(bits, s, o * groups + g); }
    return acc;
  }
  let w0 = q + o * (d / 4u);
  let n4 = d / 4u;
  var c = lane;
  for (; c + 3u * LANES < n4; c += 4u * LANES) {
    let wa = bitcast<i32>(file[w0 + c]);
    let wb = bitcast<i32>(file[w0 + c + LANES]);
    let wc = bitcast<i32>(file[w0 + c + 2u * LANES]);
    let wd = bitcast<i32>(file[w0 + c + 3u * LANES]);
    acc += word8_w(wa, x + 4u * c);
    acc += word8_w(wb, x + 4u * (c + LANES));
    acc += word8_w(wc, x + 4u * (c + 2u * LANES));
    acc += word8_w(wd, x + 4u * (c + 3u * LANES));
  }
  for (; c < n4; c += LANES) { acc += word8_w(bitcast<i32>(file[w0 + c]), x + 4u * c); }
  return acc * bitcast<f32>(file[s + o]);
}

// Weight (o, c) of a matrix.
fn weight(bits: u32, q: u32, s: u32, d: u32, o: u32, c: u32) -> f32 {
  if ((bits & 7u) == 4u) {
    let g = c / 32u;
    let k = c % 32u;
    let i = o * (d / 2u) + g * 16u + k % 16u;
    let b = (file[q + i / 4u] >> (8u * (i % 4u))) & 255u;
    return (f32(select(b & 15u, b >> 4u, k >= 16u)) - 8.0) * scale4(bits, s, o * (d / 32u) + g);
  }
  let i = o * d + c;
  return f32(extractBits(bitcast<i32>(file[q + i / 4u]), 8u * (i % 4u), 8u)) * bitcast<f32>(file[s + o]);
}

// The embedding row of each row's token. Params: matrix (5), out.
@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = prm(4u);
  if (id.x >= d) { return; }
  // A row's token, or (NONE) the token the MTP head guessed, at work[prm 6]; rows from prm 7 (the head's own rows).
  var tok = rows[(prm(7u) + id.y) * ${ROW}u];
  if (tok == NONE) { tok = bitcast<u32>(work[prm(6u)]); }
  work[prm(5u) + id.y * d + id.x] = weight(prm(0u), prm(1u), prm(2u), d, tok, id.x);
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
// of 256 does OUTS (16) outputs of one row, LANES threads each, the row staged in workgroup memory a TILE at a time
// (until 2026-11-08 four outputs a workgroup of 64, each thread reading its inputs from the work buffer itself: on a
// small GPU most of the time went on reading them; on the Radeon in a Ryzen 7950X a layer's products 2.7-4 GB/s).
// Params: matrix (bits, q, s, n, d), x, out, accumulate, rec_row, rec.
@compute @workgroup_size(256)
fn matvec(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(3u);
  let d = prm(4u);
  let o = wg.x * OUTS + t / LANES;
  let r = wg.y;
  let x = prm(5u) + r * d;
  var part = 0.0;
  for (var lo = 0u; lo < d; lo += TILE) {
    let m = min(TILE, d - lo);
    stage_tile(t, x + lo, m);
    if (o < n && (prm(0u) & 7u) != 2u) { part = dot_tile(prm(0u), prm(1u), prm(2u), d, o, t % LANES, lo, m, part); }
    workgroupBarrier();
  }
  // (Codes aren't read a tile at a time: a lane takes its run of the row from the work buffer.)
  if (o < n && (prm(0u) & 7u) == 2u) { part = dot_codes_w(prm(0u), prm(1u), prm(2u), d, o, x, t % LANES); }
  // An int8 row's scale, on each lane's sum (as dot_part has it).
  if (o < n && (prm(0u) & 7u) == 0u) { part *= bitcast<f32>(file[prm(2u) + o]); }
  var y = reduce_lanes256(t, part);
  if (o >= n || t % LANES != 0u) { return; }
  let at = prm(6u) + r * n + o;
  if (prm(7u) == 1u) { y += work[at]; }
  work[at] = y;
  if (r == prm(8u)) { work[prm(9u) + o] = y; }
}

// matvec for a matrix held as codes, up to CR rows a workgroup (a prompt's: each row alone walked the codes again,
// 100 tokens/s read where the unpacked matrices read 1,100). Params: matvec's, then the step's rows.
@compute @workgroup_size(256)
fn cmatvec(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(3u);
  let d = prm(4u);
  let o = wg.x * OUTS + t / LANES;
  let r0 = wg.y * CR;
  let nr = min(CR, prm(10u) - r0);
  var acc = array<f32, 8>();
  if (o < n) { dot_codes_rows(prm(0u), prm(1u), prm(2u), d, o, prm(5u) + r0 * d, t % LANES, nr, &acc); }
  for (var i = 0u; i < CR; i++) {
    var y = reduce_lanes256(t, acc[i]);
    if (o < n && t % LANES == 0u && i < nr) {
      let r = r0 + i;
      let at = prm(6u) + r * n + o;
      if (prm(7u) == 1u) { y += work[at]; }
      work[at] = y;
      if (r == prm(8u)) { work[prm(9u) + o] = y; }
    }
  }
}

// out[r, o] = SiLU(gate[o] · x[r]) · (up[o] · x[r]), laid out as matvec. Params: gate bits, gate q, gate s, up q,
// up s, n, d, x, out, rec_row, rec, up bits (the two matrices' tables differ: scale4).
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
    pu = dot_part(prm(11u), prm(3u), prm(4u), d, o, x, t % LANES);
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
  let inv = 1.0 / sqrt(reduce(t, sum_sq(t, x, d), false) / f32(d) + prmf(4u));
  for (var c = t; c < d; c += 64u) { work[out + c] = work[x + c] * inv * bitcast<f32>(file[prm(3u) + c]); }
}

// Σ work[x + c]² over this thread's c (t, t + 64, ...), four loads at a time, summed in order.
fn sum_sq(t: u32, x: u32, d: u32) -> f32 {
  var ss = 0.0;
  var c = t;
  for (; c + 192u < d; c += 256u) {
    let v0 = work[x + c];
    let v1 = work[x + c + 64u];
    let v2 = work[x + c + 128u];
    let v3 = work[x + c + 192u];
    ss += v0 * v0;
    ss += v1 * v1;
    ss += v2 * v2;
    ss += v3 * v3;
  }
  for (; c < d; c += 64u) { ss += work[x + c] * work[x + c]; }
  return ss;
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

// Copies n values of the pool (a sequence forked). Params: from, to, n.
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < prm(2u)) { kv[prm(1u) + id.x] = kv[prm(0u) + id.x]; }
}

// A row's input in workgroup memory, RMSNormed with the weights at word nw (and eps) unless nw is NONE, with the same
// sums as rms_norm; the first workgroup of each row also writes it to work[xn] (a package's LoRA steps read it there).
// As wide as the hidden size (2,048 at least): 2,560 floats for the 4B, within the 16 KB every device allows.
// (Four values a vector: a group's 32 come in eight loads.)
var<workgroup> xs: array<vec4<f32>, ${XS / 4}>;
fn xs_at(i: u32) -> f32 { return xs[i >> 2u][i & 3u]; }
// The matrix kernels' workgroups (256 threads): OUTS outputs, LANES threads each; a row staged TILE values at a time.
const OUTS = 16u;
const TILE = ${XS - (XS % 512)}u;
var<workgroup> red256: array<f32, 256>;
// The sum of v over each run of LANES threads of 256, for all of them (as reduce_lanes sums it).
fn reduce_lanes256(t: u32, v: f32) -> f32 {
  red256[t] = v;
  workgroupBarrier();
  for (var s = LANES / 2u; s > 0u; s >>= 1u) {
    if (t % LANES < s) { red256[t] += red256[t + s]; }
    workgroupBarrier();
  }
  let r = red256[t - t % LANES];
  workgroupBarrier();
  return r;
}
// reduce's sum of the first 64 threads' v, in a workgroup of 256.
fn reduce64(t: u32, v: f32) -> f32 {
  if (t < 64u) { red[t] = v; }
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (t < s) { red[t] += red[t + s]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
// n values (a multiple of 4) from work[x] into xs by 256 threads, four in a row each.
fn stage_tile(t: u32, x: u32, n: u32) {
  for (var i = t; i < n / 4u; i += 256u) {
    let a = x + 4u * i;
    xs[i] = vec4<f32>(work[a], work[a + 1u], work[a + 2u], work[a + 3u]);
  }
  workgroupBarrier();
}
// A row (d values, at most XS, a multiple of 256) into xs by 256 threads, RMSNormed with the weights at word nw (and
// eps) unless nw is NONE, with rms_norm's sums (the first 64 threads, every 64th value each); the first workgroup of
// each row also writes it to work[xn] (a package's LoRA steps read it there).
fn stage_row(t: u32, x: u32, d: u32, nw: u32, eps: f32, xn: u32, first: bool) {
  stage_tile(t, x, d);
  if (nw != NONE) {
    var ss = 0.0;
    if (t < 64u) {
      for (var c = t; c < d; c += 64u) {
        let v = xs_at(c);
        ss += v * v;
      }
    }
    let inv = 1.0 / sqrt(reduce64(t, ss) / f32(d) + eps);
    for (var i = t; i < d / 4u; i += 256u) {
      let a = nw + 4u * i;
      let w = bitcast<vec4<f32>>(vec4<u32>(file[a], file[a + 1u], file[a + 2u], file[a + 3u]));
      xs[i] = xs[i] * inv * w;
    }
  }
  if (first) {
    for (var c = t; c < d; c += 256u) { work[xn + c] = xs_at(c); }
  }
  workgroupBarrier();
}
// Lane lane's share of row o of a matrix (as dot_part) over columns [lo, lo + n) of its d, staged in xs, added to
// acc: its groups of 32 (4-bit, each times its scale) or words (int8, not yet times the row's scale) in that range.
fn dot_tile(bits: u32, q: u32, s: u32, d: u32, o: u32, lane: u32, lo: u32, n: u32, acc0: f32) -> f32 {
  var acc = acc0;
  if ((bits & 7u) == 4u) {
    let groups = d / 32u;
    let row = o * (d / 2u);
    let end = (lo + n) / 32u;
    var g = lo / 32u + lane;
    for (; g + LANES < end; g += 2u * LANES) {
      let w0 = words4(q + (row + g * 16u) / 4u);
      let w1 = words4(q + (row + (g + LANES) * 16u) / 4u);
      let s0 = scale4(bits, s, o * groups + g);
      let s1 = scale4(bits, s, o * groups + g + LANES);
      acc += group_s(w0, g * 32u - lo) * s0;
      acc += group_s(w1, (g + LANES) * 32u - lo) * s1;
    }
    if (g < end) { acc += group_s(words4(q + (row + g * 16u) / 4u), g * 32u - lo) * scale4(bits, s, o * groups + g); }
    return acc;
  }
  let w0 = q + o * (d / 4u);
  let end = (lo + n) / 4u;
  var c = lo / 4u + lane;
  for (; c + 3u * LANES < end; c += 4u * LANES) {
    let wa = bitcast<i32>(file[w0 + c]);
    let wb = bitcast<i32>(file[w0 + c + LANES]);
    let wc = bitcast<i32>(file[w0 + c + 2u * LANES]);
    let wd = bitcast<i32>(file[w0 + c + 3u * LANES]);
    acc += word8_s(wa, 4u * c - lo);
    acc += word8_s(wb, 4u * (c + LANES) - lo);
    acc += word8_s(wc, 4u * (c + 2u * LANES) - lo);
    acc += word8_s(wd, 4u * (c + 3u * LANES) - lo);
  }
  for (; c < end; c += LANES) { acc += word8_s(bitcast<i32>(file[w0 + c]), 4u * c - lo); }
  return acc;
}

// group_w and word8_w with the input from workgroup memory (stage_x).
fn group_s(w: vec4<u32>, xg: u32) -> f32 {
  var a = 0.0;
  let x4 = xg / 4u;
  for (var t = 0u; t < 4u; t++) {
    let lo = xs[x4 + t];
    let hi = xs[x4 + 4u + t];
    for (var k = 0u; k < 4u; k++) {
      let b = (w[t] >> (8u * k)) & 255u;
      a += (f32(b & 15u) - 8.0) * lo[k] + (f32(b >> 4u) - 8.0) * hi[k];
    }
  }
  return a;
}
fn word8_s(w: i32, xc: u32) -> f32 {
  let x = xs[xc / 4u];
  return f32(extractBits(w, 0u, 8u)) * x.x + f32(extractBits(w, 8u, 8u)) * x.y
       + f32(extractBits(w, 16u, 8u)) * x.z + f32(extractBits(w, 24u, 8u)) * x.w;
}

// A lane's share of row o of a matrix held as dictionary codes (dictcode.rs; bits 2, the lengths' word above it,
// s the strings), multiplied as coded: each 12-bit word names a string of 1 to 8 integers (zeros after them),
// which is multiplied with the input where the row stands, and the row moves on by the string's length. A row is
// LANES runs of columns, each starting at a code word the file lists, so a lane walks its own. Lane 0 adds the
// integers listed apart; the result is times the row's step (the columns' are in the input).
fn dot_codes_s(bits: u32, q: u32, s: u32, d: u32, o: u32, lane: u32) -> f32 {
  let g = dq_byte(q, file[q + 7u] + o);
  let sy = s + g * 4096u * DQW;
  let ln = 4u * (bits >> 3u) + g * 4096u;
  let b0 = file[q + 9u] + file[q + file[q + 8u] / 4u + o];
  // A row's table of LANES: each run's first code word (runs of d / LANES columns; header word 19 is 16), or the
  // code words a run and each later run's first column (17: every lane the same number of steps, where runs of
  // equal columns had the lanes of a workgroup wait for its longest).
  let la = file[q + 18u] + 2u * o * LANES;
  let t0 = (file[q + la / 4u] >> (8u * (la % 4u))) & 65535u;
  let lb = la + 2u * lane;
  let tl = (file[q + lb / 4u] >> (8u * (lb % 4u))) & 65535u;
  var per = 65535u;
  var j0 = tl;
  var c = lane * (d / LANES);
  var end = c + d / LANES;
  if (file[q + 19u] >= 17u) {
    per = t0;
    j0 = lane * per;
    c = select(tl, 0u, lane == 0u);
    end = d;
  }
  // The code words are a stream of 12 bits each from bit p0: a word of the file is read once for the 2.7 it holds.
  let p0 = 8u * b0 + 12u * j0;
  var wi = q + p0 / 32u;
  var have = 32u - p0 % 32u;
  var buf = file[wi] >> (p0 % 32u);
  var acc = 0.0;
  for (var k = 0u; k < per && c < end; k++) {
    var v = buf;
    if (have < 12u) {
      wi++;
      let nx = file[wi];
      v |= nx << have;
      buf = nx >> (12u - have);
      have += 20u;
    } else {
      buf >>= 12u;
      have -= 12u;
    }
    v &= 4095u;
    let lo = bitcast<i32>(file[sy + DQW * v]);
    var len = 0u;
    if (DQW == 4u) { len = file[sy + 4u * v + 2u]; c += file[sy + 4u * v + 3u]; } else { len = (file[(ln + v) / 4u] >> (8u * ((ln + v) % 4u))) & 255u; }
    if (c + 8u <= d) {
      acc += f32(extractBits(lo, 0u, 8u)) * xs_at(c) + f32(extractBits(lo, 8u, 8u)) * xs_at(c + 1u)
           + f32(extractBits(lo, 16u, 8u)) * xs_at(c + 2u) + f32(extractBits(lo, 24u, 8u)) * xs_at(c + 3u);
      if (len > 4u) {
        let hi = bitcast<i32>(file[sy + DQW * v + 1u]);
        acc += f32(extractBits(hi, 0u, 8u)) * xs_at(c + 4u) + f32(extractBits(hi, 8u, 8u)) * xs_at(c + 5u)
             + f32(extractBits(hi, 16u, 8u)) * xs_at(c + 6u) + f32(extractBits(hi, 24u, 8u)) * xs_at(c + 7u);
      }
    } else {
      let hi = bitcast<i32>(file[sy + DQW * v + 1u]);
      for (var i = 0u; c + i < d; i++) { acc += f32(extractBits(select(lo, hi, i >= 4u), 8u * (i % 4u), 8u)) * xs_at(c + i); }
    }
    c += len;
  }
  if (lane == 0u) {
    let eo = q + file[q + 10u] / 4u + o;
    let es = q + file[q + 11u] / 4u;
    for (var e = file[eo]; e < file[eo + 1u]; e++) {
      let p = file[es + e];
      acc += f32(bitcast<i32>(p) >> 16u) * xs_at((p & 65535u));
    }
  }
  return acc * bitcast<f32>(file[q + file[q + 12u] / 4u + o]);
}
// dot_part with the input from workgroup memory (stage_x).
fn dot_xs(bits: u32, q: u32, s: u32, d: u32, o: u32, lane: u32) -> f32 {
  if ((bits & 7u) == 2u) { return dot_codes_s(bits, q, s, d, o, lane); }
  var acc = 0.0;
  if ((bits & 7u) == 4u) {
    let groups = d / 32u;
    let row = o * (d / 2u);
    var g = lane;
    for (; g + LANES < groups; g += 2u * LANES) {
      let w0 = words4(q + (row + g * 16u) / 4u);
      let w1 = words4(q + (row + (g + LANES) * 16u) / 4u);
      let s0 = scale4(bits, s, o * groups + g);
      let s1 = scale4(bits, s, o * groups + g + LANES);
      acc += group_s(w0, g * 32u) * s0;
      acc += group_s(w1, (g + LANES) * 32u) * s1;
    }
    if (g < groups) { acc += group_s(words4(q + (row + g * 16u) / 4u), g * 32u) * scale4(bits, s, o * groups + g); }
    return acc;
  }
  let w0 = q + o * (d / 4u);
  let n4 = d / 4u;
  var c = lane;
  for (; c + 3u * LANES < n4; c += 4u * LANES) {
    let wa = bitcast<i32>(file[w0 + c]);
    let wb = bitcast<i32>(file[w0 + c + LANES]);
    let wc = bitcast<i32>(file[w0 + c + 2u * LANES]);
    let wd = bitcast<i32>(file[w0 + c + 3u * LANES]);
    acc += word8_s(wa, 4u * c);
    acc += word8_s(wb, 4u * (c + LANES));
    acc += word8_s(wc, 4u * (c + 2u * LANES));
    acc += word8_s(wd, 4u * (c + 3u * LANES));
  }
  for (; c < n4; c += LANES) { acc += word8_s(bitcast<i32>(file[w0 + c]), 4u * c); }
  return acc * bitcast<f32>(file[s + o]);
}

// Two 4-bit matrices' rows o (the FFN's gate and up) times the staged input, their loads together: dot_xs of each.
fn dot_xs2(bg: u32, qg: u32, sg: u32, bu: u32, qu: u32, su: u32, d: u32, o: u32, lane: u32) -> vec2<f32> {
  if ((bg & 7u) != 4u || (bu & 7u) != 4u) { return vec2<f32>(dot_xs(bg, qg, sg, d, o, lane), dot_xs(bu, qu, su, d, o, lane)); }
  let groups = d / 32u;
  let row = o * (d / 2u);
  var ag = 0.0;
  var au = 0.0;
  for (var g = lane; g < groups; g += LANES) {
    let wg = words4(qg + (row + g * 16u) / 4u);
    let wu = words4(qu + (row + g * 16u) / 4u);
    let sgv = scale4(bg, sg, o * groups + g);
    let suv = scale4(bu, su, o * groups + g);
    ag += group_s(wg, g * 32u) * sgv;
    au += group_s(wu, g * 32u) * suv;
  }
  return vec2<f32>(ag, au);
}

// Up to four matrices of one input in one dispatch (a DeltaNet layer's qkv, z, b and a; an attention layer's q, gate,
// k and v), the input RMSNormed first (the layer's norm, folded in: stage_row): out_i[r, o] = Σ_c W_i[o, c] · xn[r, c].
// Each matrix has its own run of workgroups, OUTS outputs each, so a workgroup's outputs are all one matrix's. Params:
// d (the hidden size), x, matrices, norm weights (or NONE), eps, xn, then five words for each: bits, q, s, n, out.
@compute @workgroup_size(256)
fn matvec4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(0u);
  let r = wg.y;
  stage_row(t, prm(1u) + r * d, d, prm(3u), prmf(4u), prm(5u) + r * d, wg.x == 0u);
  var i = 0u;
  var first = 0u;
  for (; i + 1u < prm(2u); i++) {
    let groups = (prm(6u + 5u * i + 3u) + OUTS - 1u) / OUTS;
    if (wg.x < first + groups) { break; }
    first += groups;
  }
  let p = 6u + 5u * i;
  let n = prm(p + 3u);
  let o = (wg.x - first) * OUTS + t / LANES;
  var part = 0.0;
  if (o < n) { part = dot_xs(prm(p), prm(p + 1u), prm(p + 2u), d, o, t % LANES); }
  let y = reduce_lanes256(t, part);
  if (o >= n || t % LANES != 0u) { return; }
  work[prm(p + 4u) + r * n + o] = y;
}

// The FFN's first half with its norm folded in: out[r, o] = SiLU(gate[o] · xn[r]) · (up[o] · xn[r]), xn the RMSNorm of
// x (stage_row). OUTS outputs a workgroup. Params: gate bits, gate q, gate s, up q, up s, n, d (the hidden size), x,
// out, norm weights, eps, xn, up bits.
@compute @workgroup_size(256)
fn gate_up_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(5u);
  let d = prm(6u);
  let r = wg.y;
  stage_row(t, prm(7u) + r * d, d, prm(9u), prmf(10u), prm(11u) + r * d, wg.x == 0u);
  let o = wg.x * OUTS + t / LANES;
  var pg = 0.0;
  var pu = 0.0;
  if (o < n) {
    let p = dot_xs2(prm(0u), prm(1u), prm(2u), prm(12u), prm(3u), prm(4u), d, o, t % LANES);
    pg = p.x;
    pu = p.y;
  }
  let g = reduce_lanes256(t, pg);
  let u = reduce_lanes256(t, pu);
  if (o >= n || t % LANES != 0u) { return; }
  work[prm(8u) + r * n + o] = g / (1.0 + exp(-g)) * u;
}

// rms_norm (in place) of two sets of rows in one dispatch: an attention layer's query heads, then its key heads.
// Params: first rows' x, their count, their weights, second rows' x, their weights, d, eps.
@compute @workgroup_size(64)
fn rms_norm2(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(5u);
  let second = wg.x >= prm(1u);
  let x = select(prm(0u) + wg.x * d, prm(3u) + (wg.x - prm(1u)) * d, second);
  let w = select(prm(2u), prm(4u), second);
  let inv = 1.0 / sqrt(reduce(t, sum_sq(t, x, d), false) / f32(d) + prmf(6u));
  for (var c = t; c < d; c += 64u) { work[x + c] = work[x + c] * inv * bitcast<f32>(file[w + c]); }
}
`;

const ROWS = 64;
const HEAD_ROWS = ROWS, LISTS = ROW * 2 * ROWS;
// The MTP head's keys and values a sequence starts with room for (positions of the reply it drafts for).
const MTP_CAP = 1024;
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

// x[r, c] times the file's vector at w: the column steps of a matrix unpacked from dictionary codes, before its
// product. Params: x, w, d.
@compute @workgroup_size(64)
fn scale_rows(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = prm(2u);
  if (id.x >= d) { return; }
  let i = prm(0u) + id.y * d + id.x;
  work[i] = work[i] * bitcast<f32>(file[prm(1u) + id.x]);
}
`;

// 4-bit products with their inputs at 8 bits (where WGSL has packed_4x8_integer_dot_product: `inputs8`), as the CPU's
// relaxed-SIMD build takes them (guesser-wasm's quantize8 and matvec_rows_q8): each group of 32 inputs scaled so its
// largest magnitude is 127, rounded half away from zero; a group of weights times its inputs is exact in i32,
// dot4I8Packed doing four products of a weight's four bits as stored (0 to 15) and an input at once, less 8 · Σ q for
// the + 8 the stored weights carry, then times both scales. (Unpacking each weight into a float and multiplying it
// was 80% of a 4-bit product on the Radeon in the Ryzen 7950X, 2026-11-08.) And a workgroup takes up to QR rows of a
// step (a prompt's, or a speculative step's two), so each weight is read and unpacked once for all of them; a row's
// numbers are the same alone or with others. 8-bit matrices in a matvec4 (a DeltaNet layer's b and a) take their
// inputs as floats, normed as they are read, as the CPU's do.
const q8Kernels = /* wgsl */ `
// Rows a workgroup (QR), and columns a tile of the staged inputs (QT, 64 groups): QR · 32 or 4 · 64 groups at most.
const QR = 8u;
const QT = 2048u;
// The tile's inputs at 8 bits, each (row, group) two vectors of four words (four inputs a word), then its scale and
// 8 · Σ q; after the last tile, the lanes' sums (as floats) for the rows' reduction.
var<workgroup> qv: array<vec4<u32>, 512>;
var<workgroup> qsc: array<f32, 256>;
var<workgroup> qco: array<i32, 256>;
// Each row's RMSNorm factor (1 without a norm).
var<workgroup> qinv: array<f32, 8>;

// f32::round: half away from zero.
fn round_away(v: f32) -> f32 {
  let t = trunc(v);
  return t + select(0.0, sign(v), abs(v - t) >= 0.5);
}

// qinv[i] for each of the block's nr rows (at x + i · d): 1 / RMS(row) (nw not NONE), else 1. 32 threads a row.
fn q_norms(t: u32, x: u32, d: u32, nr: u32, nw: u32, eps: f32) {
  let i = t / 32u;
  let u = t % 32u;
  var ss = 0.0;
  if (i < nr && nw != NONE) {
    let xr = x + i * d;
    for (var c = u; c < d; c += 256u) {
      let v = array<f32, 8>(work[xr + c], work[xr + c + 32u], work[xr + c + 64u], work[xr + c + 96u],
                            work[xr + c + 128u], work[xr + c + 160u], work[xr + c + 192u], work[xr + c + 224u]);
      for (var j = 0u; j < 8u; j++) { ss += v[j] * v[j]; }
    }
  }
  red256[t] = ss;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (u < s) { red256[t] += red256[t + s]; }
    workgroupBarrier();
  }
  if (u == 0u) { qinv[i] = select(1.0, 1.0 / sqrt(red256[t] / f32(d) + eps), nw != NONE); }
  workgroupBarrier();
}

// Columns [lo, lo + m) of the block's nr rows (m a multiple of 32, nr · m / 32 at most 256) into qv, qsc and qco: eight
// threads a (row, group), four inputs each, normed (qinv and the weights at nw, unless NONE), the group's largest
// magnitude and Σ q taken over the eight, scaled and rounded as quantize8 does. The first workgroup of a step also
// writes the normed inputs to work[xn] (a package's LoRA steps). (A thread a group, its 32 inputs one after another,
// made a 4-bit product with its norm slower than the float kernels on the RTX 4090.)
fn q_stage(t: u32, x: u32, d: u32, nr: u32, lo: u32, m: u32, nw: u32, xn: u32, first: bool) {
  let gt = m / 32u;
  let items = nr * gt * 8u;
  let part = t % 8u;
  for (var at = 0u; at < items; at += 256u) {
    let it = at + t;
    let live = it < items;
    let k = it / 8u;
    var v = vec4<f32>(0.0);
    if (live) {
      let i = k / gt;
      let c0 = lo + 32u * (k % gt) + 4u * part;
      let a = x + i * d + c0;
      v = vec4<f32>(work[a], work[a + 1u], work[a + 2u], work[a + 3u]);
      if (nw != NONE) {
        v = v * qinv[i] * bitcast<vec4<f32>>(vec4<u32>(file[nw + c0], file[nw + c0 + 1u], file[nw + c0 + 2u], file[nw + c0 + 3u]));
      }
      if (first) {
        let b = xn + i * d + c0;
        work[b] = v.x;
        work[b + 1u] = v.y;
        work[b + 2u] = v.z;
        work[b + 3u] = v.w;
      }
    }
    let av = abs(v);
    red256[t] = max(max(av.x, av.y), max(av.z, av.w));
    workgroupBarrier();
    for (var s = 4u; s > 0u; s >>= 1u) {
      if (part < s) { red256[t] = max(red256[t], red256[t + s]); }
      workgroupBarrier();
    }
    let mx = red256[t - part];
    workgroupBarrier();
    let inv = select(0.0, 127.0 / mx, mx > 0.0);
    let q = clamp(vec4<i32>(i32(round_away(v.x * inv)), i32(round_away(v.y * inv)), i32(round_away(v.z * inv)), i32(round_away(v.w * inv))),
                  vec4<i32>(-128), vec4<i32>(127));
    if (live) {
      qv[2u * k + part / 4u][part % 4u] = pack4xI8(q);
      if (part == 0u) { qsc[k] = select(0.0, mx / 127.0, mx > 0.0); }
    }
    // Σ q over the group's 32 (at most 4,064 in magnitude: exact as a float).
    red256[t] = f32(q.x + q.y + q.z + q.w);
    workgroupBarrier();
    for (var s = 4u; s > 0u; s >>= 1u) {
      if (part < s) { red256[t] += red256[t + s]; }
      workgroupBarrier();
    }
    if (live && part == 0u) { qco[k] = 8 * i32(red256[t]); }
    workgroupBarrier();
  }
}

// One group (its four weight words, scale sw, at tile group gl of gt) times the staged inputs of the block's nr rows,
// added to acc.
fn q_group(w: vec4<u32>, sw: f32, gl: u32, gt: u32, nr: u32, acc: ptr<function, array<f32, 8>>) {
  let m = 0x0F0F0F0Fu;
  let l0 = w.x & m;
  let l1 = w.y & m;
  let l2 = w.z & m;
  let l3 = w.w & m;
  let h0 = (w.x >> 4u) & m;
  let h1 = (w.y >> 4u) & m;
  let h2 = (w.z >> 4u) & m;
  let h3 = (w.w >> 4u) & m;
  for (var i = 0u; i < QR; i++) {
    if (i < nr) {
      let k = i * gt + gl;
      let a = qv[2u * k];
      let b = qv[2u * k + 1u];
      let n = dot4I8Packed(l0, a.x) + dot4I8Packed(l1, a.y) + dot4I8Packed(l2, a.z) + dot4I8Packed(l3, a.w)
            + dot4I8Packed(h0, b.x) + dot4I8Packed(h1, b.y) + dot4I8Packed(h2, b.z) + dot4I8Packed(h3, b.w) - qco[k];
      (*acc)[i] += f32(n) * (sw * qsc[k]);
    }
  }
}

// Lane lane's share of row o of a 4-bit matrix over the staged tile (columns [lo, lo + m)), for the block's nr rows,
// two groups at a time.
fn q_dot(bits: u32, q: u32, s: u32, d: u32, o: u32, lane: u32, lo: u32, m: u32, nr: u32, acc: ptr<function, array<f32, 8>>) {
  let groups = d / 32u;
  let row = o * (d / 2u);
  let gt = m / 32u;
  let g0 = lo / 32u;
  var gl = lane;
  for (; gl + LANES < gt; gl += 2u * LANES) {
    let w0 = words4(q + (row + (g0 + gl) * 16u) / 4u);
    let w1 = words4(q + (row + (g0 + gl + LANES) * 16u) / 4u);
    let s0 = scale4(bits, s, o * groups + g0 + gl);
    let s1 = scale4(bits, s, o * groups + g0 + gl + LANES);
    q_group(w0, s0, gl, gt, nr, acc);
    q_group(w1, s1, gl + LANES, gt, nr, acc);
  }
  if (gl < gt) { q_group(words4(q + (row + (g0 + gl) * 16u) / 4u), scale4(bits, s, o * groups + g0 + gl), gl, gt, nr, acc); }
}

// Lane lane's share of row o of an int8 matrix times row x (d values), each value normed as it is read (inv and the
// weights at nw, unless NONE): as dot_xs over stage_row's inputs, without staging them.
// (Four words a loop, every load out before the sums.)
fn q_in4(x: u32, c: u32, inv: f32, nw: u32) -> vec4<f32> {
  var v = vec4<f32>(work[x + 4u * c], work[x + 4u * c + 1u], work[x + 4u * c + 2u], work[x + 4u * c + 3u]);
  if (nw != NONE) {
    v = v * inv * bitcast<vec4<f32>>(vec4<u32>(file[nw + 4u * c], file[nw + 4u * c + 1u], file[nw + 4u * c + 2u], file[nw + 4u * c + 3u]));
  }
  return v;
}
fn q_word8(w: i32, v: vec4<f32>) -> f32 {
  return f32(extractBits(w, 0u, 8u)) * v.x + f32(extractBits(w, 8u, 8u)) * v.y + f32(extractBits(w, 16u, 8u)) * v.z + f32(extractBits(w, 24u, 8u)) * v.w;
}
fn q_dot8(bits: u32, q: u32, s: u32, d: u32, o: u32, lane: u32, x: u32, inv: f32, nw: u32) -> f32 {
  var acc = 0.0;
  let w0 = q + o * (d / 4u);
  let n4 = d / 4u;
  var c = lane;
  for (; c + 3u * LANES < n4; c += 4u * LANES) {
    let wa = bitcast<i32>(file[w0 + c]);
    let wb = bitcast<i32>(file[w0 + c + LANES]);
    let wc = bitcast<i32>(file[w0 + c + 2u * LANES]);
    let wd = bitcast<i32>(file[w0 + c + 3u * LANES]);
    let va = q_in4(x, c, inv, nw);
    let vb = q_in4(x, c + LANES, inv, nw);
    let vc = q_in4(x, c + 2u * LANES, inv, nw);
    let vd = q_in4(x, c + 3u * LANES, inv, nw);
    acc += q_word8(wa, va);
    acc += q_word8(wb, vb);
    acc += q_word8(wc, vc);
    acc += q_word8(wd, vd);
  }
  for (; c < n4; c += LANES) { acc += q_word8(bitcast<i32>(file[w0 + c]), q_in4(x, c, inv, nw)); }
  return acc * bitcast<f32>(file[s + o]);
}

// The block's rows' sums over each output's LANES lanes: thread (output slot, lane)'s acc into qv (as floats), then
// thread t < OUTS · QR takes row t / OUTS of slot t % OUTS: its lanes' 16 sums in order. The same for a row whatever
// rows are with it.
fn q_reduce(t: u32, acc: ptr<function, array<f32, 8>>) -> f32 {
  workgroupBarrier();
  for (var i = 0u; i < QR; i++) {
    let k = i * 256u + t;
    qv[k / 4u][k % 4u] = bitcast<u32>((*acc)[i]);
  }
  workgroupBarrier();
  var y = 0.0;
  if (t < OUTS * QR) {
    let i = t / OUTS;
    let base = i * 256u + (t % OUTS) * LANES;
    for (var l = 0u; l < LANES; l++) {
      let k = base + l;
      y += bitcast<f32>(qv[k / 4u][k % 4u]);
    }
  }
  workgroupBarrier();
  return y;
}

// The block of rows a workgroup takes: rows a block (rb), the step's rows, and this one's first and count.
fn q_rows(wg: u32, rows: u32, rb: u32) -> vec2<u32> {
  let r0 = wg * rb;
  return vec2<u32>(r0, min(rb, rows - r0));
}

// matvec with the inputs at 8 bits (4-bit matrices): OUTS outputs of each of up to QR rows a workgroup. Params:
// matvec's, then the step's rows and rows a block.
@compute @workgroup_size(256)
fn qmatvec(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(3u);
  let d = prm(4u);
  let rr = q_rows(wg.y, prm(10u), prm(11u));
  let x = prm(5u) + rr.x * d;
  let o = wg.x * OUTS + t / LANES;
  var acc = array<f32, 8>();
  for (var lo = 0u; lo < d; lo += QT) {
    let m = min(QT, d - lo);
    q_stage(t, x, d, rr.y, lo, m, NONE, 0u, false);
    if (o < n) { q_dot(prm(0u), prm(1u), prm(2u), d, o, t % LANES, lo, m, rr.y, &acc); }
    workgroupBarrier();
  }
  var y = q_reduce(t, &acc);
  let oo = wg.x * OUTS + t % OUTS;
  let i = t / OUTS;
  if (t >= OUTS * QR || i >= rr.y || oo >= n) { return; }
  let r = rr.x + i;
  let at = prm(6u) + r * n + oo;
  if (prm(7u) == 1u) { y += work[at]; }
  work[at] = y;
  if (r == prm(8u)) { work[prm(9u) + oo] = y; }
}

// matvec4 with a 4-bit matrix's inputs at 8 bits, up to QR rows a workgroup (an int8 matrix's as floats, normed as
// read). Params: matvec4's (26 words), then the step's rows and rows a block.
@compute @workgroup_size(256)
fn qmatvec4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(0u);
  let rr = q_rows(wg.y, prm(26u), prm(27u));
  let x = prm(1u) + rr.x * d;
  let nw = prm(3u);
  let eps = prmf(4u);
  var i = 0u;
  var first = 0u;
  for (; i + 1u < prm(2u); i++) {
    let groups = (prm(6u + 5u * i + 3u) + OUTS - 1u) / OUTS;
    if (wg.x < first + groups) { break; }
    first += groups;
  }
  let p = 6u + 5u * i;
  let n = prm(p + 3u);
  let bits = prm(p);
  let o = (wg.x - first) * OUTS + t / LANES;
  q_norms(t, x, d, rr.y, nw, eps);
  var acc = array<f32, 8>();
  if ((bits & 7u) == 4u) {
    for (var lo = 0u; lo < d; lo += QT) {
      let m = min(QT, d - lo);
      q_stage(t, x, d, rr.y, lo, m, nw, prm(5u) + rr.x * d, wg.x == 0u);
      if (o < n) { q_dot(bits, prm(p + 1u), prm(p + 2u), d, o, t % LANES, lo, m, rr.y, &acc); }
      workgroupBarrier();
    }
  } else if (o < n) {
    for (var r = 0u; r < QR; r++) {
      if (r < rr.y) { acc[r] = q_dot8(bits, prm(p + 1u), prm(p + 2u), d, o, t % LANES, x + r * d, qinv[r], nw); }
    }
  }
  let y = q_reduce(t, &acc);
  let oo = (wg.x - first) * OUTS + t % OUTS;
  let r = t / OUTS;
  if (t >= OUTS * QR || r >= rr.y || oo >= n) { return; }
  work[prm(p + 4u) + (rr.x + r) * n + oo] = y;
}

// gate_up_norm with the inputs at 8 bits (both matrices 4-bit), up to QR rows a workgroup. Params: gate_up_norm's
// (13 words), then the step's rows and rows a block.
@compute @workgroup_size(256)
fn qgate_up_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(5u);
  let d = prm(6u);
  let rr = q_rows(wg.y, prm(13u), prm(14u));
  let x = prm(7u) + rr.x * d;
  let o = wg.x * OUTS + t / LANES;
  q_norms(t, x, d, rr.y, prm(9u), prmf(10u));
  var ag = array<f32, 8>();
  var au = array<f32, 8>();
  for (var lo = 0u; lo < d; lo += QT) {
    let m = min(QT, d - lo);
    q_stage(t, x, d, rr.y, lo, m, prm(9u), prm(11u) + rr.x * d, wg.x == 0u);
    if (o < n) {
      q_dot(prm(0u), prm(1u), prm(2u), d, o, t % LANES, lo, m, rr.y, &ag);
      q_dot(prm(12u), prm(3u), prm(4u), d, o, t % LANES, lo, m, rr.y, &au);
    }
    workgroupBarrier();
  }
  let g = q_reduce(t, &ag);
  let u = q_reduce(t, &au);
  let oo = wg.x * OUTS + t % OUTS;
  let r = t / OUTS;
  if (t >= OUTS * QR || r >= rr.y || oo >= n) { return; }
  work[prm(8u) + (rr.x + r) * n + oo] = g / (1.0 + exp(-g)) * u;
}
`;

// A hybrid model's (Qwen3.5): its gated attention's output gate, and its Gated DeltaNet layers, as guesser-wasm's
// `Hybrid` runs them. HD is the attention's head size (256) and G its query heads per key/value head (4 at most).
const hybridKernels = (HD, G) => /* wgsl */ `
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

// Sum (or max) of every thread's v in a workgroup of 256, for all of them.
var<workgroup> ared: array<f32, 256>;
fn reduce256(t: u32, v: f32, take_max: bool) -> f32 {
  ared[t] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s) { ared[t] = select(ared[t] + ared[t + s], max(ared[t], ared[t + s]), take_max); }
    workgroupBarrier();
  }
  let r = ared[0];
  workgroupBarrier();
  return r;
}

// Attention in parts (wide heads, long conversations): one workgroup per (key/value head, row, CHUNK positions), for
// each of the G query heads that share the key/value head, the scores of its positions, their largest, the sum of
// e^(score − largest) and the values weighted by those, into part [row, head, chunk, head size + 2]; attn_join puts
// the parts together. So a token's work per workgroup stays the same however long the conversation, more workgroups
// share it, and each key and value is read once for the G heads. 256 threads: for the scores two a position (each
// half the head's dimensions, four at a time), for the values one a pair of columns and every other position (four
// positions at a time); every load of a loop goes out before its sums, so many are in flight (until 2026-11-08 a
// workgroup per query head of 64 threads read one at a time: 232 us a layer on the RTX 4090, now about 9). Params: q,
// part, heads, query heads per kv head, head size, kv_dim, run, runs, scale, unused, chunks, rows from.
const AH = ${HD}u;
const AG = ${G}u;
// The group's queries, then the odd positions' weighted values.
var<workgroup> aq: array<f32, ${G * HD}>;
// Each head's scores, then e^(score − largest).
var<workgroup> asc: array<f32, ${G * 128}>;
// Where each position's key and value are.
var<workgroup> akey: array<u32, 128>;
var<workgroup> aval: array<u32, 128>;
var<workgroup> astat: array<f32, ${2 * G}>;
@compute @workgroup_size(256)
fn attn_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let kh = wg.x;
  let r = wg.y;
  let nh = prm(2u);
  let kvd = prm(5u);
  let l = prm(6u);
  let runs = prm(7u);
  let chunks = prm(10u);
  let rb = prm(11u) + r;
  let n = rows[rb * ${ROW}u + 5u] + 1u;
  let j0 = wg.z * 128u;
  let h0 = kh * AG;
  for (var i = t; i < AG * AH; i += 256u) { aq[i] = work[prm(0u) + (r * nh + h0) * AH + i]; }
  if (t < 128u) {
    let j = min(j0 + t, n - 1u);
    akey[t] = key_at(rb, j, l, kvd, runs, false) + kh * AH;
    aval[t] = key_at(rb, j, l, kvd, runs, true) + kh * AH;
  }
  workgroupBarrier();

  // Scores: thread (p, half) the half of each head's dot product with position p's key.
  let p = t % 128u;
  let half = t / 128u;
  let live = j0 + p < n;
  var acc = array<f32, ${G}>();
  if (live) {
    let kb = akey[p] + half * (AH / 2u);
    let qb = half * (AH / 2u);
    for (var c = 0u; c < AH / 2u; c += 4u) {
      let k0 = kv[kb + c];
      let k1 = kv[kb + c + 1u];
      let k2 = kv[kb + c + 2u];
      let k3 = kv[kb + c + 3u];
      for (var g = 0u; g < AG; g++) {
        let q = qb + g * AH + c;
        acc[g] += aq[q] * k0 + aq[q + 1u] * k1 + aq[q + 2u] * k2 + aq[q + 3u] * k3;
      }
    }
  }
  if (half == 1u) {
    for (var g = 0u; g < AG; g++) { asc[g * 128u + p] = acc[g]; }
  }
  workgroupBarrier();
  if (half == 0u) {
    for (var g = 0u; g < AG; g++) { asc[g * 128u + p] = select(-3.0e38, (acc[g] + asc[g * 128u + p]) * prmf(8u), live); }
  }
  workgroupBarrier();

  // Each head's largest score and Σ e^(score − largest): 64 threads a head, two positions each.
  let hg = t / 64u;
  let u = t % 64u;
  var mx = -3.0e38;
  if (hg < AG) { mx = max(asc[hg * 128u + u], asc[hg * 128u + u + 64u]); }
  ared[t] = mx;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (u < s) { ared[t] = max(ared[t], ared[t + s]); }
    workgroupBarrier();
  }
  let m = ared[t - u];
  workgroupBarrier();
  var e = 0.0;
  if (hg < AG) {
    let e0 = select(0.0, exp(asc[hg * 128u + u] - m), j0 + u < n);
    let e1 = select(0.0, exp(asc[hg * 128u + u + 64u] - m), j0 + u + 64u < n);
    asc[hg * 128u + u] = e0;
    asc[hg * 128u + u + 64u] = e1;
    e = e0 + e1;
  }
  ared[t] = e;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (u < s) { ared[t] += ared[t + s]; }
    workgroupBarrier();
  }
  if (u == 0u && hg < AG) {
    astat[2u * hg] = m;
    astat[2u * hg + 1u] = ared[t];
  }
  workgroupBarrier();

  // The values weighted: thread (c, ph) columns c and c + 128, positions ph, ph + 2, ...; a position past the
  // last reads the last one's value, weighted 0.
  let cnt = select(0u, min(128u, n - j0), n > j0);
  let c = t % 128u;
  let ph = t / 128u;
  var va = array<f32, ${2 * G}>();
  for (var k = ph; k < cnt; k += 8u) {
    let b0 = aval[min(k, cnt - 1u)] + c;
    let b1 = aval[min(k + 2u, cnt - 1u)] + c;
    let b2 = aval[min(k + 4u, cnt - 1u)] + c;
    let b3 = aval[min(k + 6u, cnt - 1u)] + c;
    let v0 = kv[b0];
    let w0 = kv[b0 + 128u];
    let v1 = kv[b1];
    let w1 = kv[b1 + 128u];
    let v2 = kv[b2];
    let w2 = kv[b2 + 128u];
    let v3 = kv[b3];
    let w3 = kv[b3 + 128u];
    for (var g = 0u; g < AG; g++) {
      let a = g * 128u;
      let p0 = asc[a + k];
      let p1 = select(0.0, asc[a + min(k + 2u, 127u)], k + 2u < cnt);
      let p2 = select(0.0, asc[a + min(k + 4u, 127u)], k + 4u < cnt);
      let p3 = select(0.0, asc[a + min(k + 6u, 127u)], k + 6u < cnt);
      va[2u * g] += p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
      va[2u * g + 1u] += p0 * w0 + p1 * w1 + p2 * w2 + p3 * w3;
    }
  }
  if (ph == 1u) {
    for (var g = 0u; g < AG; g++) {
      aq[g * AH + c] = va[2u * g];
      aq[g * AH + c + 128u] = va[2u * g + 1u];
    }
  }
  workgroupBarrier();
  if (ph == 0u) {
    for (var g = 0u; g < AG; g++) {
      let out = prm(1u) + ((r * nh + h0 + g) * chunks + wg.z) * (AH + 2u);
      work[out + c] = va[2u * g] + aq[g * AH + c];
      work[out + c + 128u] = va[2u * g + 1u] + aq[g * AH + c + 128u];
    }
  }
  if (t < AG) {
    let out = prm(1u) + ((r * nh + h0 + t) * chunks + wg.z) * (AH + 2u);
    work[out + AH] = astat[2u * t];
    work[out + AH + 1u] = astat[2u * t + 1u];
  }
}

// attn_part's parts of each (head, row) put together into out [row, head, head size], times the sigmoid of the
// head's output gate (as sigmoid_mul did after). 256 threads: the parts' largest and total shared, a column each.
// Params: part, out, heads, head size, chunks, gate.
@compute @workgroup_size(256)
fn attn_join(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let h = wg.x;
  let r = wg.y;
  let nh = prm(2u);
  let hd = prm(3u);
  let chunks = prm(4u);
  let base = prm(0u) + (r * nh + h) * chunks * (hd + 2u);
  var m = -3.0e38;
  for (var s = t; s < chunks; s += 256u) { m = max(m, work[base + s * (hd + 2u) + hd]); }
  let mx = reduce256(t, m, true);
  var tot = 0.0;
  for (var s = t; s < chunks; s += 256u) { tot += exp(work[base + s * (hd + 2u) + hd] - mx) * work[base + s * (hd + 2u) + hd + 1u]; }
  let total = reduce256(t, tot, false);
  for (var c = t; c < hd; c += 256u) {
    var acc = 0.0;
    for (var s = 0u; s < chunks; s++) {
      let at = base + s * (hd + 2u);
      acc += exp(work[at + hd] - mx) * work[at + c];
    }
    let i = (r * nh + h) * hd + c;
    work[prm(1u) + i] = acc / total * (1.0 / (1.0 + exp(-work[prm(5u) + i])));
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
// output Mᵀq is normed (RMS, the norm's weights) and times SiLU(z). Params: conv out (each key head's q, then each
// key head's k, then each value head's v), z, b, a, out, memory (pool: this layer's [head, dk, dv]), dt_bias,
// −exp(A_log), norm (file), heads (value heads), rows, eps, key heads (as many, or fewer: each key head's q and k
// serve the value heads in a row that share it).
@compute @workgroup_size(128)
fn delta_rule(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  const D = 128u;
  let i = wg.x;
  let heads = prm(9u);
  let kh = prm(12u);
  let g = i / (heads / kh);
  let cd = (2u * kh + heads) * D;
  let mem = prm(5u) + i * D * D;
  for (var r = 0u; r < prm(10u); r++) {
    let x = prm(0u) + r * cd;
    let qt = work[x + g * D + t];
    let kt = work[x + (kh + g) * D + t];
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
    let delta = (work[x + (2u * kh + i) * D + t] - held * decay) * beta;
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

// A DeltaNet layer in one dispatch: delta_conv, delta_conv_keep and delta_rule, one workgroup per head, its rows in
// order (the head's channel t of q, k and v: their convolutions over the inputs saved (pool) or earlier in the step
// (work), then SiLU; the rule; then the head's channels of the saved inputs become the last kernel − 1). Params:
// delta_rule's 0..11, then kernel, the convolution's weights, past, the projections x (each row's q, k, v of every
// head, before the convolution), pend, and the key heads: with fewer than value heads, the value heads in a row
// sharing a key head each convolve its q and k channels (the same sums), and the first of them saves them.
// 256 threads, two a value column (each half the memory's rows), and the memory read once a row: the output is
// Mᵀq after the update, decay · Mᵀq + δ (q · k) before it, so one pass gives Mᵀk and Mᵀq, and the update's pass is
// left with nothing waiting on it; each pass four rows at a time (until 2026-11-08 a thread a column read the memory
// twice, a row at a time: 25 us a layer on the RTX 4090).
var<workgroup> dv: array<f32, 128>;
var<workgroup> dhk: array<f32, 256>;
var<workgroup> dhq: array<f32, 256>;
var<workgroup> r3: array<vec4<f32>, 128>;
// The sums of the first 128 threads' v (each component as reduce128 sums it), for all of them.
fn reduce3(t: u32, v: vec4<f32>) -> vec4<f32> {
  if (t < 128u) { r3[t] = v; }
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (t < s) { r3[t] += r3[t + s]; }
    workgroupBarrier();
  }
  let r = r3[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(256)
fn delta_layer(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  const D = 128u;
  let i = wg.x;
  let heads = prm(9u);
  let kh = prm(17u);
  let rep = heads / kh;
  let g = i / rep;
  let cd = (2u * kh + heads) * D;
  let mem = prm(5u) + i * D * D;
  let rows_n = prm(10u);
  let kk = prm(12u);
  let past = prm(14u);
  let xin = prm(15u);
  // With pend (not NONE), the last row's update is kept back there (speculative decoding: the row is the MTP head's
  // guess): its key, δ and decay for each head, then its convolution input; delta_commit makes it.
  let pend = prm(16u);
  let keep_n = select(rows_n, rows_n - 1u, pend != NONE);
  let c = t % D;
  let j0 = (t / D) * (D / 2u);
  for (var r = 0u; r < rows_n; r++) {
    let held_back = pend != NONE && r + 1u == rows_n;
    var cv = array<f32, 3>();
    if (t < D) {
      for (var part = 0u; part < 3u; part++) {
        let ch = delta_channel(part, kh, g, i, t);
        let w = prm(13u) + ch * kk;
        var y = bitcast<f32>(file[w + kk - 1u]) * work[xin + r * cd + ch];
        for (var j = 0u; j + 1u < kk; j++) {
          let back = kk - 1u - j;
          var v = 0.0;
          if (r >= back) { v = work[xin + (r - back) * cd + ch]; } else { v = kv[past + (kk - 1u - (back - r)) * cd + ch]; }
          y += bitcast<f32>(file[w + j]) * v;
        }
        cv[part] = y / (1.0 + exp(-y));
      }
    }
    let sums = reduce3(t, vec4<f32>(cv[0] * cv[0], cv[1] * cv[1], cv[0] * cv[1], 0.0));
    let iq = inverseSqrt(sums.x + 1e-6) / sqrt(f32(D));
    let ik = inverseSqrt(sums.y + 1e-6);
    if (t < D) {
      dq[t] = cv[0] * iq;
      dkey[t] = cv[1] * ik;
      dv[t] = cv[2];
    }
    // q · k of the normed q and k.
    let qk = sums.z * iq * ik;
    workgroupBarrier();
    let beta = 1.0 / (1.0 + exp(-work[prm(2u) + r * heads + i]));
    let ax = work[prm(3u) + r * heads + i] + bitcast<f32>(file[prm(6u) + i]);
    let decay = exp(bitcast<f32>(file[prm(7u) + i]) * select(log(1.0 + exp(ax)), ax, ax > 20.0));
    // Mᵀk and Mᵀq of this thread's half of the rows, for column c.
    var hk = 0.0;
    var hq = 0.0;
    for (var j = j0; j < j0 + D / 2u; j += 8u) {
      let a = mem + j * D + c;
      let m = array<f32, 8>(kv[a], kv[a + D], kv[a + 2u * D], kv[a + 3u * D], kv[a + 4u * D], kv[a + 5u * D], kv[a + 6u * D], kv[a + 7u * D]);
      for (var u = 0u; u < 8u; u += 4u) {
        hk += dkey[j + u] * m[u] + dkey[j + u + 1u] * m[u + 1u] + dkey[j + u + 2u] * m[u + 2u] + dkey[j + u + 3u] * m[u + 3u];
        hq += dq[j + u] * m[u] + dq[j + u + 1u] * m[u + 1u] + dq[j + u + 2u] * m[u + 2u] + dq[j + u + 3u] * m[u + 3u];
      }
    }
    dhk[t] = hk;
    dhq[t] = hq;
    workgroupBarrier();
    let held = dhk[c] + dhk[c + D];
    let delta = (dv[c] - held * decay) * beta;
    let o = decay * (dhq[c] + dhq[c + D]) + delta * qk;
    if (!held_back) {
      for (var j = j0; j < j0 + D / 2u; j += 8u) {
        let a = mem + j * D + c;
        let m = array<f32, 8>(kv[a], kv[a + D], kv[a + 2u * D], kv[a + 3u * D], kv[a + 4u * D], kv[a + 5u * D], kv[a + 6u * D], kv[a + 7u * D]);
        for (var u = 0u; u < 8u; u++) { kv[a + u * D] = m[u] * decay + dkey[j + u] * delta; }
      }
    } else if (t < D) {
      let at = pend + i * (2u * D + 1u);
      kv[at + t] = dkey[t];
      kv[at + D + t] = delta;
      if (t == 0u) { kv[at + 2u * D] = decay; }
    }
    let ss = reduce3(t, vec4<f32>(o * o, 0.0, 0.0, 0.0)).x;
    if (t < D) {
      let z = work[prm(1u) + (r * heads + i) * D + t];
      work[prm(4u) + (r * heads + i) * D + t] = o * inverseSqrt(ss / f32(D) + prmf(11u)) * bitcast<f32>(file[prm(8u) + t]) * z / (1.0 + exp(-z));
    }
  }
  // The head's channels of the saved inputs: the step's last rows (not one held back), or those saved before.
  if (t < D) {
    for (var part = 0u; part < 3u; part++) {
      if (part < 2u && i % rep != 0u) { continue; }
      let ch = delta_channel(part, kh, g, i, t);
      for (var j = 0u; j + 1u < kk; j++) {
        let back = kk - 1u - j;
        if (keep_n >= back) { kv[past + j * cd + ch] = work[xin + (keep_n - back) * cd + ch]; } else { kv[past + j * cd + ch] = kv[past + (j + keep_n) * cd + ch]; }
      }
      if (pend != NONE) { kv[pend + heads * (2u * D + 1u) + ch] = work[xin + keep_n * cd + ch]; }
    }
  }
}

// Makes the updates delta_layer kept back, for every DeltaNet layer: one workgroup per (layer, head): M[j] =
// decay · M[j] + k[j] · δ, as delta_layer writes it, and the held row's convolution input joins the saved ones.
// Params: state (the memories), pend, floats a layer in pend, heads, kernel, conv_dim, past (the saved inputs),
// memory floats a layer, key heads.
@compute @workgroup_size(128)
fn delta_commit(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  const D = 128u;
  let heads = prm(3u);
  let kh = prm(8u);
  let rep = heads / kh;
  let di = wg.x / heads;
  let i = wg.x % heads;
  let g = i / rep;
  let mem = prm(0u) + di * prm(7u) + i * D * D;
  let at = prm(1u) + di * prm(2u) + i * (2u * D + 1u);
  let delta = kv[at + D + t];
  let decay = kv[at + 2u * D];
  for (var j = 0u; j < D; j += 4u) {
    let a = mem + j * D + t;
    let m0 = kv[a];
    let m1 = kv[a + D];
    let m2 = kv[a + 2u * D];
    let m3 = kv[a + 3u * D];
    kv[a] = m0 * decay + kv[at + j] * delta;
    kv[a + D] = m1 * decay + kv[at + j + 1u] * delta;
    kv[a + 2u * D] = m2 * decay + kv[at + j + 2u] * delta;
    kv[a + 3u * D] = m3 * decay + kv[at + j + 3u] * delta;
  }
  let kk = prm(4u);
  let cd = prm(5u);
  let past = prm(6u) + di * (kk - 1u) * cd;
  let x = prm(1u) + di * prm(2u) + heads * (2u * D + 1u);
  for (var part = 0u; part < 3u; part++) {
    if (part < 2u && i % rep != 0u) { continue; }
    let c = delta_channel(part, kh, g, i, t);
    for (var j = 0u; j + 1u < kk; j++) {
      if (j + 2u < kk) { kv[past + j * cd + c] = kv[past + (j + 1u) * cd + c]; } else { kv[past + j * cd + c] = kv[x + c]; }
    }
  }
}

// A DeltaNet projection's channel: thread t of key head g's query (part 0) or key (1), or of value head i's value
// (2): the layout is every key head's q, then every key head's k, then every value head's v, 128 each.
fn delta_channel(part: u32, kh: u32, g: u32, i: u32, t: u32) -> u32 {
  if (part == 2u) { return (2u * kh + i) * 128u + t; }
  return (part * kh + g) * 128u + t;
}

// RMSNorm of n rows into out, with strides: row i of x is at x + idx(i) · xs (idx(i) = i, or rows[list + i · ROW]
// when list isn't NONE: the MTP head's rows name the hidden state each goes on from), out at out + i · os. Params:
// x, xs, list, out, os, d, weights, eps.
@compute @workgroup_size(64)
fn norm_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(5u);
  var row = wg.x;
  if (prm(2u) != NONE) { row = rows[prm(2u) + wg.x * ${ROW}u]; }
  let x = prm(0u) + row * prm(1u);
  let out = prm(3u) + wg.x * prm(4u);
  let inv = 1.0 / sqrt(reduce(t, sum_sq(t, x, d), false) / f32(d) + prmf(7u));
  for (var c = t; c < d; c += 64u) { work[out + c] = work[x + c] * inv * bitcast<f32>(file[prm(6u) + c]); }
}

// The MTP head's rows' inputs in one dispatch (embed and norm_rows twice until 2026-11-08): each row (a workgroup) the
// RMSNorm of its token's embedding (the norm's weights at work[nw]) and of the hidden state it goes on from (row word
// 3; the weights at work[nw + d]), side by side into cat [row, 2d], with norm_rows' sums. Params: the embedding matrix
// (5: bits, q, s, n, d), hid, cat, nw, eps, rows from (the head's).
@compute @workgroup_size(64)
fn head_in(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let d = prm(4u);
  let rb = (prm(9u) + wg.x) * ${ROW}u;
  let tok = rows[rb];
  let out = prm(6u) + wg.x * 2u * d;
  let nw = prm(7u);
  var ss = 0.0;
  for (var c = t; c < d; c += 64u) {
    let v = weight(prm(0u), prm(1u), prm(2u), d, tok, c);
    work[out + c] = v;
    ss += v * v;
  }
  let inv = 1.0 / sqrt(reduce(t, ss, false) / f32(d) + prmf(8u));
  for (var c = t; c < d; c += 64u) { work[out + c] = work[out + c] * inv * work[nw + c]; }
  let x = prm(5u) + rows[rb + 3u] * d;
  let inv2 = 1.0 / sqrt(reduce(t, sum_sq(t, x, d), false) / f32(d) + prmf(8u));
  for (var c = t; c < d; c += 64u) { work[out + d + c] = work[x + c] * inv2 * work[nw + d + c]; }
}

// The token the MTP head guesses: the index of the largest of its n draft logits (the first, among equals), as the
// page id listed at word ids, into work[out] as bits. Params: logits, n, ids, out.
var<workgroup> aredi: array<u32, 256>;
@compute @workgroup_size(256)
fn draft_pick(@builtin(local_invocation_index) t: u32) {
  let n = prm(1u);
  var m = -3.0e38;
  var mi = 0u;
  for (var i = t; i < n; i += 256u) {
    let l = work[prm(0u) + i];
    if (l > m) { m = l; mi = i; }
  }
  ared[t] = m;
  aredi[t] = mi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s) {
      let better = ared[t + s] > ared[t] || (ared[t + s] == ared[t] && aredi[t + s] < aredi[t]);
      if (better) { ared[t] = ared[t + s]; aredi[t] = aredi[t + s]; }
    }
    workgroupBarrier();
  }
  if (t == 0u) { work[prm(3u)] = bitcast<f32>(file[prm(2u) + aredi[0]]); }
}

// The largest of n logits (one workgroup). Params: logits, n, out.
// The largest logit of each chunk of 1,024 tokens (one workgroup each), into out[chunk]: logit_pick takes the largest
// of those. (Until 2026-11-08 one workgroup read all 91,683, 190 us on the RTX 4090.) Params: logits, n, out.
@compute @workgroup_size(64)
fn logit_max(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(1u);
  // Row wg.y of the logits (a speculative step's two in one dispatch), its maxima after the row before's.
  let l = prm(0u) + wg.y * n;
  var m = -3.0e38;
  for (var i = wg.x * 1024u + t; i < min(n, (wg.x + 1u) * 1024u); i += 64u) { m = max(m, work[l + i]); }
  m = reduce(t, m, true);
  if (t == 0u) { work[prm(2u) + wg.y * ((n + 1023u) / 1024u) + wg.x] = m; }
}

// The logits within "cut" of the largest, by chunks of 1,024 tokens (one workgroup each): into out, per chunk a
// count then up to "slots" pairs (token as bits, logit); a count past the slots means the page reads every logit
// instead. Params: logits, n, where each chunk's largest is (logit_max), cut, out, slots.
var<workgroup> found: atomic<u32>;
@compute @workgroup_size(64)
fn logit_pick(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = prm(1u);
  let chunks = (n + 1023u) / 1024u;
  let slots = prm(5u);
  // Row wg.y (as logit_max): its logits, maxima and candidates each after the row before's.
  let l = prm(0u) + wg.y * n;
  var top = -3.0e38;
  for (var c = t; c < chunks; c += 64u) { top = max(top, work[prm(2u) + wg.y * chunks + c]); }
  let floor = reduce(t, top, true) - prmf(3u);
  let base = prm(4u) + (wg.y * chunks + wg.x) * (1u + 2u * slots);
  if (t == 0u) { atomicStore(&found, 0u); }
  workgroupBarrier();
  for (var i = wg.x * 1024u + t; i < min(n, (wg.x + 1u) * 1024u); i += 64u) {
    let v = work[l + i];
    if (v >= floor) {
      let k = atomicAdd(&found, 1u);
      if (k < slots) {
        work[base + 1u + 2u * k] = bitcast<f32>(i);
        work[base + 2u + 2u * k] = v;
      }
    }
  }
  workgroupBarrier();
  if (t == 0u) { work[base] = f32(atomicLoad(&found)); }
}

// An attention layer's rms_norm2 and rope_store in one dispatch: one workgroup per (row, head): a query head, or a
// key head with its value. The head normed (its weights; the same sums as rms_norm), then its first "rotated"
// dimensions rotated for the row's position, the key and value stored at the row's slot. Params: q, k, v, heads, kv
// heads, head size, run, runs, cos, sin, rotated, query norm weights, key norm weights, eps, rows from (the head's).
@compute @workgroup_size(64)
fn norm_rope_store(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let nh = prm(3u);
  let nkv = prm(4u);
  let hd = prm(5u);
  let rot = select(prm(10u), hd, prm(10u) == 0u);
  let half = rot / 2u;
  let kvd = nkv * hd;
  let r = wg.y;
  let u = wg.x;
  let is_q = u < nh;
  let head = select(u - nh, u, is_q);
  let at = select(prm(1u) + r * kvd, prm(0u) + r * nh * hd, is_q) + head * hd;
  let w = select(prm(12u), prm(11u), is_q);
  var ss = 0.0;
  for (var c = t; c < hd; c += 64u) { ss += work[at + c] * work[at + c]; }
  let inv = 1.0 / sqrt(reduce(t, ss, false) / f32(hd) + prmf(13u));
  for (var c = t; c < hd; c += 64u) { work[at + c] = work[at + c] * inv * bitcast<f32>(file[w + c]); }
  workgroupBarrier();
  let rb = (prm(14u) + r) * ${ROW}u;
  let pos = rows[rb + 5u];
  let cap = rows[rb + 6u];
  let slot = prm(6u) * cap + pos - rows[rb + 4u];
  let keys = rows[rb + 1u];
  // The position the rotation is for: the row's, or word 7 + 1 (the MTP head's rows, whose slots aren't positions).
  var rpos = pos;
  if (rows[rb + 7u] != 0u) { rpos = rows[rb + 7u] - 1u; }
  let to = keys + slot * kvd + head * hd;
  for (var i = t; i < half; i += 64u) {
    let cs = work[prm(8u) + rpos * half + i];
    let sn = work[prm(9u) + rpos * half + i];
    let a = work[at + i];
    let b = work[at + half + i];
    let ya = a * cs - b * sn;
    let yb = b * cs + a * sn;
    work[at + i] = ya;
    work[at + half + i] = yb;
    if (!is_q) {
      kv[to + i] = ya;
      kv[to + half + i] = yb;
    }
  }
  if (is_q) { return; }
  // The key's dimensions past the rotated ones, as they are, and the value.
  for (var c = rot + t; c < hd; c += 64u) { kv[to + c] = work[at + c]; }
  for (var c = t; c < hd; c += 64u) { kv[keys + prm(7u) * cap * kvd + slot * kvd + head * hd + c] = work[prm(2u) + r * kvd + head * hd + c]; }
}
`;

const KERNELS = ['head_in', 'embed', 'matvec', 'cmatvec', 'matvec4', 'gate_up', 'gate_up_norm', 'rms_norm', 'rms_norm2', 'rope_store', 'lora_a', 'lora_b', 'silu_mul', 'scale_rows', 'fact_gate', 'fact_add', 'copy', 'zero', 'sigmoid_mul', 'delta_conv', 'delta_conv_keep', 'delta_rule', 'delta_layer', 'norm_rope_store', 'attn_part', 'attn_join', 'logit_max', 'logit_pick', 'delta_commit', 'norm_rows', 'draft_pick'];
// The 4-bit products with 8-bit inputs (q8Kernels), where the GPU has them.
const Q8_KERNELS = ['qmatvec', 'qmatvec4', 'qgate_up_norm'];
// Positions per attn_part workgroup.
const CHUNK = 128;
// Outputs per workgroup of the matrix kernels (matvec, matvec4, gate_up_norm: OUTS in the shaders).
const OUTS = 16;
// The parameter buffer's regions: a step's, and the two a step prepared ahead may take (prepare, prepareDrafts).
const PARAM_REGIONS = 3;
// The most workgroups one dispatch may have along x (WebGPU's least limit): longer copies go in pieces.
const MAX_GROUPS = 65535;
// Reading the logits back (logit_pick): tokens within CUT of the largest logit (sampling takes none under e^-3 of
// the likeliest), at most SLOTS a chunk of 1,024 tokens (past that, every logit is read).
const CUT = 4, SLOTS = 64;

// The next task: a message on a channel of its own, which browsers don't hold back as they do a timer set from a
// timer (as chat-model.js's tick). In Node the port is held open only while a tick waits.
const tick = (() => {
  if (typeof MessageChannel === 'undefined') return () => new Promise((r) => setTimeout(r, 0));
  const ch = new MessageChannel(), waiting = [];
  ch.port1.onmessage = () => {
    waiting.shift()();
    if (!waiting.length) ch.port1.unref?.();
  };
  ch.port1.unref?.();
  return () => new Promise((r) => {
    waiting.push(r);
    ch.port1.ref?.();
    ch.port2.postMessage(0);
  });
})();

export class ChatGpu {
  /**
   * The model in `memory` (the WebAssembly module's, where ChatModel loaded the file at `file`, `bytes` long) on the
   * GPU, `blobs` being readFile's views of it. Throws where WebGPU or a suitable GPU is missing.
   */
  static async create(memory, file, bytes, meta, blobs, context, reserve = 0) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) throw new Error('this browser has no WebGPU');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no GPU available to WebGPU');
    // Every sequence's keys and values are in one pool, a storage buffer: a conversation may take 80% of the most
    // one can hold (the rest for other sequences, packages and saved states), in steps of 1,024 positions. Most
    // desktop GPUs allow 2 GB, so Qwen3.5 (24 KB a position) gets 64K there.
    const c = meta.config, hybrid = !!c.layer_types;
    const runs = hybrid ? c.layer_types.filter((t) => t === 'full_attention').length : c.num_hidden_layers;
    const kvDim = (c.num_key_value_heads ?? c.num_attention_heads) * (c.head_dim ?? c.hidden_size / c.num_attention_heads);
    const most = Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
    context = Math.min(context, Math.max(1024, Math.floor((0.8 * most) / (4 * 2 * runs * kvDim) / 1024) * 1024));
    if (!hybrid) throw new Error("the chat's GPU kernels run Qwen3.5's model only");
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
    });
    // Any validation error from here on (a buffer the device refuses, a kernel that doesn't build) is an error
    // to tell, not a model that answers with nonsense: Firefox allows a buffer of 2 GB, and the 4B's 2.4 GB one
    // was silently invalid there (2026-11-05).
    device.pushErrorScope('validation');
    const m = new ChatGpu(device, memory, file, bytes, meta, blobs, context, reserve);
    await m.compiling;
    const e = await device.popErrorScope();
    if (e) throw new Error(`the GPU refused the model: ${e.message}`);
    m.nudge = await ChatGpu.pollsSlowly(device);
    return m;
  }

  /** Whether the device answers a wait (a map, onSubmittedWorkDone) only when the browser next polls it. Firefox
   *  polls every 100 ms, or after a submit (bug 1870699), so each token waited 100 ms there for its logits. Timed on
   *  an empty submit once the queue is idle: 100 ms in Firefox 159, 0.02 ms in Dawn. */
  static async pollsSlowly(device) {
    device.queue.submit([]);
    await device.queue.onSubmittedWorkDone();
    const t = performance.now();
    device.queue.submit([]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - t > 20;
  }

  /** The staging buffer's first `bytes` once the GPU has written them. Where the device answers only when polled
   *  (`nudge`), an empty submit every millisecond makes it poll: a token's readback in Firefox 159, 100 ms -> 3 ms. */
  async read(bytes) {
    const mapped = this.staging.mapAsync(GPUMapMode.READ, 0, bytes);
    if (this.nudge) {
      let done = false;
      mapped.then(() => (done = true), () => (done = true));
      for (let last = performance.now(); !done; await tick()) {
        if (performance.now() - last >= 1) {
          this.device.queue.submit([]);
          last = performance.now();
        }
      }
    }
    await mapped;
    const got = new Float32Array(this.staging.getMappedRange(0, bytes).slice(0));
    this.staging.unmap();
    return got;
  }

  /** A buffer of `size` bytes, or a clear error where the device allows smaller ones (a refused buffer is invalid, not
   *  absent: the kernels then read nothing and the model answers with nonsense). */
  buffer(size, usage) {
    const most = this.device.limits.maxBufferSize;
    if (size > most) throw new Error(`the GPU allows buffers of ${(most / 1e6).toFixed(0)} MB and the model needs one of ${(size / 1e6).toFixed(0)}`);
    return this.device.createBuffer({ size, usage });
  }

  /** A piece of the model file arriving (a model made without its file in memory): `piece` holds the file's bytes
   *  from byte `at`, a multiple of 4, as many as a multiple of 4 unless the piece ends the file. It goes into the
   *  window or windows it falls in (the two overlap by up to 255 bytes around the embedding's end). */
  write(at, piece) {
    if (at % 4) throw new Error('a piece of the model file starts off a 4-byte boundary');
    const n = piece.byteLength;
    const put = (buffer, from, lo, hi) => {
      const a = Math.max(at, lo), b = Math.min(at + n, hi);
      if (a >= b) return;
      let part = piece.subarray(a - at, b - at);
      if (part.byteLength % 4) {
        const padded = new Uint8Array(Math.ceil(part.byteLength / 4) * 4);
        padded.set(part);
        part = padded;
      }
      this.device.queue.writeBuffer(buffer, a - from, part);
    };
    put(this.files[0], 0, 0, this.aEnd);
    put(this.files[1], this.shift, this.shift, this.size);
  }

  /** Frees everything this holds on the GPU; the model can't be used after. */
  destroy() {
    this.device.destroy();
  }

  /** The bytes of the buffers held on the GPU: the model, its working floats, the conversations' keys and values. */
  get held() {
    return [...this.files, this.work, this.rowsBuf, this.staging, this.kv, this.params].reduce((n, b) => n + (b?.size ?? 0), 0);
  }

  constructor(device, memory, file, bytes, meta, blobs, context, reserve = 0) {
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
    // attn_part: heads of 256, each key/value head shared by at most four query heads.
    if (c.layer_types && (this.hd !== 256 || this.nh % this.nkv || this.nh / this.nkv > 4)) throw new Error("the GPU kernels can't run this model's attention");
    // stage_x: four of a row's values a thread at a time.
    if (this.h % 256) throw new Error(`the GPU kernels can't stage a row of ${this.h} values`);
    // A hybrid model (Qwen3.5): attention layers rotate only part of each head, and DeltaNet layers keep a state
    // in the sequence (each layer's memory [head, dk, dv], then each layer's last kernel − 1 convolution inputs).
    this.hybrid = !!c.layer_types;
    this.rot = this.hybrid ? c.rotary_dim : this.hd;
    this.runs = this.layers;
    if (this.hybrid) {
      // Value heads, and key heads (as many, or fewer, each shared by the value heads in a row: the 4B's 16 for 32).
      this.dh = c.linear_num_heads;
      this.kh = c.linear_num_key_heads ?? this.dh;
      if (this.dh % this.kh) throw new Error(`${this.kh} DeltaNet key heads for ${this.dh} value heads`);
      this.kernel = c.linear_conv_kernel_dim;
      if (c.linear_key_head_dim !== 128 || c.linear_value_head_dim !== 128) throw new Error("the GPU kernels run DeltaNet heads of 128 only");
      this.cd = (2 * this.kh + this.dh) * 128;
      this.memLen = this.dh * 128 * 128;
      this.runs = c.layer_types.filter((t) => t === 'full_attention').length;
      this.nDelta = this.layers - this.runs;
      this.stateLen = this.nDelta * (this.memLen + (this.kernel - 1) * this.cd);
      // What a speculative step holds back a DeltaNet layer: each head's key, δ and decay, then the convolution input.
      this.pendLen = this.dh * (2 * 128 + 1) + this.cd;
    }

    // The file goes to the GPU in two buffers, since a buffer, like a storage binding, is 2 GB at most in Firefox
    // (Chrome allows far more) and the 4B's file is 2.4 GB: window 0 from the file's start to the embedding's end
    // (its first blobs, read by `embed` and the output layer's matvec), and window 1 from there (`shift`, aligned
    // down to 256, so the two overlap by up to 255 bytes) to the end, for everything else; the MTP head's file is a
    // third (`loadMtp`). A step names its window, and its file offsets are words from that window's start.
    const emb = blobs['model.embed_tokens.weight'], embS = blobs['model.embed_tokens.weight.scale'], embT = blobs['model.embed_tokens.weight.table'];
    // (With the embedding's scales as bytes, their table follows them: window 0 reaches past it, 2026-11-06.)
    const embEnd = Math.max(emb.byteOffset + emb.byteLength, embS.byteOffset + embS.byteLength, embT ? embT.byteOffset + embT.byteLength : 0) - file;
    if (embEnd > this.most) throw new Error(`the GPU can't hold a ${(embEnd / 1e6).toFixed(0)} MB embedding in one buffer`);
    this.shift = Math.floor(embEnd / 256) * 256;
    const word = (blob, win = 1) => {
      const at = blob.byteOffset - file - (win ? this.shift : 0);
      if (at % 4) throw new Error('a blob of the model file is not 4-byte aligned');
      return at / 4;
    };
    const vec = (name) => word(blobs[name]);
    const mat = (name) => {
      const q = blobs[name], s = blobs[`${name}.scale`];
      // Dictionary codes, multiplied as they are (dot_codes): the lengths' word above the kind, the strings as s.
      if (q?.dtype === 'dq') {
        const [n, d] = q.shape;
        if (d % 16) throw new Error(`${name} has ${d} columns, which the GPU's code kernels can't read`);
        return [2 + word(blobs['dq.lens']) * 8, word(q), word(blobs['dq.gpu'] ?? blobs['dq.syms']), n, d];
      }
      if (!q || !s) throw new Error(`the model file has no ${name}`);
      // 4-bit with f16 scales, or with byte scales into a table of 256 f32 (`name.table`, 2026-11-06), which the
      // bits word carries (1 + its word, shifted by 3; scale4), or int8. (`half`, `dtype`: a blob described
      // without the file, describeFile.)
      const four = s instanceof Uint16Array || s.half === true, bytes = s instanceof Uint8Array || s.dtype === 'u8';
      const [n, d] = four || bytes ? q.shape : [s.length, q.length / s.length];
      if (four || bytes ? d % 32 : d % 4) throw new Error(`${name} has ${d} columns, which the GPU kernels can't read`);
      const win = name === 'model.embed_tokens.weight' || name === 'lm_head.weight' ? 0 : 1;
      if (bytes) {
        const t = blobs[`${name}.table`];
        if (!t || t.length !== 256) throw new Error(`${name}'s scales are bytes, but the file has no table of 256 for them`);
        return [4 + (word(t, win) + 1) * 8, word(q, win), word(s, win), n, d];
      }
      return [four ? 4 : 8, word(q, win), word(s, win), n, d];
    };
    this.embed = mat('model.embed_tokens.weight');
    this.head = c.tie_word_embeddings ? this.embed : mat('lm_head.weight');
    this.norm = vec('model.norm.weight');
    this.mats = Array.from({ length: this.layers }, (_, l) => {
      const p = `model.layers.${l}.`;
      // A model unpacked from dictionary codes (ChatModel.unpacked): each norm's weights times the column steps of
      // the matrices that read it (`.cq`), and the column steps of those whose input isn't a norm's (`.col`).
      const opt = (name, or = NONE) => (blobs[name] ? vec(name) : or);
      const L = {
        ln1: vec(`${p}input_layernorm.weight`), ln2: opt(`${p}post_attention_layernorm.weight.cq`, vec(`${p}post_attention_layernorm.weight`)),
        ln1c: opt(`${p}input_layernorm.weight.cq`),
        gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`), down: mat(`${p}mlp.down_proj.weight`), dc: opt(`${p}mlp.down_proj.weight.col`),
      };
      if (this.hybrid && c.layer_types[l] !== 'full_attention') {
        const a = `${p}linear_attn.`;
        return Object.assign(L, {
          delta: true, qkv: mat(`${a}qkv_proj.weight`), z: mat(`${a}z_proj.weight`), b: mat(`${a}in_b.weight`), a: mat(`${a}in_a.weight`),
          out: mat(`${a}out_proj.weight`), oc: opt(`${a}out_proj.weight.col`), conv: vec(`${a}conv1d.weight`), dt: vec(`${a}dt_bias`), na: vec(`${a}neg_a`), norm: vec(`${a}norm.weight`),
        });
      }
      Object.assign(L, { q: mat(`${p}self_attn.q_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`), o: mat(`${p}self_attn.o_proj.weight`), oc: opt(`${p}self_attn.o_proj.weight.col`) });
      if (this.hybrid) Object.assign(L, { g: mat(`${p}self_attn.gate_proj.weight`), qn: vec(`${p}self_attn.q_norm.weight`), kn: vec(`${p}self_attn.k_norm.weight`) });
      return L;
    });

    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC;
    const size = Math.ceil(bytes / 4) * 4;
    if (size - this.shift > this.most) throw new Error(`the GPU can't hold ${((size - this.shift) / 1e6).toFixed(0)} MB of layers in one buffer`);
    const aEnd = Math.min(size, Math.ceil(embEnd / 256) * 256);
    this.files = [this.buffer(aEnd, S | D), this.buffer(size - this.shift, S | D)];
    this.aEnd = aEnd;
    this.size = size;
    this.mtp = null;
    this.mtpBuf = null;
    // Straight from the module's memory, in pieces (some drivers limit one write), each piece as a view (a data
    // offset past 2 GB, as the 4B's second half is, isn't carried right everywhere); the last piece padded to 4.
    // With no memory given, the file comes later, piece by piece (`write`: ChatModel.load streaming it here).
    const PIECE = 1 << 26;
    const upload = (buffer, from, to) => {
      for (let at = from; at < to; at += PIECE) {
        const n = Math.min(PIECE, to - at);
        if (n % 4 === 0) device.queue.writeBuffer(buffer, at - from, new Uint8Array(memory.buffer, file + at, n));
        else {
          const padded = new Uint8Array(Math.ceil(n / 4) * 4);
          padded.set(new Uint8Array(memory.buffer, file + at, n));
          device.queue.writeBuffer(buffer, at - from, padded);
        }
      }
    };
    if (memory) {
      upload(this.files[0], 0, Math.min(bytes, aEnd));
      upload(this.files[1], this.shift, bytes);
    }

    const M = context, h = this.h, half = this.rot / 2, hy = this.hybrid;
    let at = 0;
    const take = (n) => ((at += n), at - n);
    this.at = {
      cos: take(M * half), sin: take(M * half), x: take(ROWS * h), xn: take(ROWS * h), q: take(ROWS * this.nh * this.hd),
      k: take(ROWS * this.kvDim), v: take(ROWS * this.kvDim), att: take(ROWS * this.nh * this.hd), g: take(ROWS * this.inter),
      u: take(ROWS * this.inter), t: take(ROWS * MAX_RANK), rows: take(2 * h), logits: take(2 * this.vocab), rec: take(1),
      gate: take(hy ? ROWS * this.nh * this.hd : 0), qkv: take(hy ? ROWS * this.cd : 0), cv: take(hy ? ROWS * this.cd : 0),
      z: take(hy ? ROWS * this.dh * 128 : 0), b: take(hy ? ROWS * this.dh : 0), a: take(hy ? ROWS * this.dh : 0), core: take(hy ? ROWS * this.dh * 128 : 0),
      part: take(hy ? ROWS * this.nh * Math.ceil(M / CHUNK) * (this.hd + 2) : 0),
      // What a step reads back: the MTP head's guess, then each of up to two rows' candidate logits.
      lmax: take(2 * Math.ceil(this.vocab / 1024)), guess: take(1), cand: take(2 * Math.ceil(this.vocab / 1024) * (1 + 2 * SLOTS)),
      // The MTP head's working memory: its rows' input (normed embedding | normed hidden state), its residual
      // stream and its draft logits.
      cat: take(ROWS * 2 * h), mx: take(ROWS * h), dl: take(1 << 15),
      // The head's two input norms' weights (head_in reads them here, beside the embedding's window).
      mnorm: take(2 * h),
      // The last step's rows' final hidden states (`hidOwner` says whose), which the head's rows go on from.
      hid: take(ROWS * h),
    };
    this.chunks = Math.ceil(this.vocab / 1024);
    this.candLen = this.chunks * (1 + 2 * SLOTS);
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
    // Rows: a step's (up to ROWS), the MTP head's (up to ROWS, from HEAD_ROWS), then LISTS: the step's last row,
    // the head's last row, and [0, 1] (a speculative step's two rows, both wanted).
    this.rowsBuf = device.createBuffer({ size: 4 * (ROW * 2 * ROWS + 4), usage: S | D });
    this.staging = device.createBuffer({ size: 4 * Math.max(2 * this.vocab, 1 + 2 * this.candLen), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.params = null;
    this.paramSlots = 0;
    this.kv = null;
    this.bindGroups = null;
    this.pool = new Ranges(0, (n, need) => this.growPool(n, need));
    this.pool.alloc(1);

    if (4 * Math.max(2048, this.h) + 256 > device.limits.maxComputeWorkgroupStorageSize) throw new Error(`the GPU kernels can't stage a row of ${this.h} floats`);
    // 4-bit products with their inputs at 8 bits where WGSL has the dot product for them (q8Kernels), used unless
    // `tune` finds them slower here; ChatGpu.inputs8 true or false decides instead (false: the float kernels alone).
    // (A model held as codes has no 4-bit layer matrices for the 8-bit-input kernels.)
    this.q8 = ChatGpu.inputs8 !== false && !blobs['dq.syms'] && !!globalThis.navigator?.gpu?.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product');
    this.inputs8 = this.q8;
    // (DQW: words an entry of the code kernels' dictionary, 4 with each string's length beside it, `dq.gpu`.)
    const module = device.createShaderModule({ code: `const DQW = ${blobs['dq.gpu'] ? 4 : 2}u;\n` + commonSrc(Math.max(2048, this.h)) + loraKernels + hybridKernels(this.hd, this.nh / this.nkv) + (this.q8 ? q8Kernels : '') });
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 128 } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipelines = {};
    this.compiling = Promise.all(KERNELS.concat(this.q8 ? Q8_KERNELS : []).map(async (entryPoint) => {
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
    this.bindGroups = null;
    return size;
  }

  /** A sequence's keys and values: [k | v], each [layer, position, kv_dim]; a hybrid model's, of its attention
   *  layers, then its DeltaNet state (`state`, zeroed), with copies of it saved by `saveState` (`saved`, by slot). */
  newSeq(cap) {
    const kv = 2 * this.runs * cap * this.kvDim, size = kv + (this.stateLen ?? 0);
    const s = { base: this.pool.alloc(size), size, cap, len: 0, lora: null, state: 0, saved: [], hidPos: [], mk: 0, mkCap: 0, mtpN: 0, pend: 0, pending: false };
    if (this.hybrid) {
      s.state = s.base + kv;
      this.clearState(s);
    }
    return s;
  }

  /** The MTP head's buffers of `s`: its keys and values for `cap` of the reply's rows (grown as the reply goes), and
   *  the updates a speculative step holds back. */
  mtpRoom(s, cap) {
    s.pend ||= this.pool.alloc(this.nDelta * this.pendLen);
    if (cap <= s.mkCap) return;
    const want = Math.max(cap, 2 * s.mkCap, MTP_CAP), size = 2 * want * this.kvDim;
    const mk = this.pool.alloc(size);
    if (s.mk) {
      // The keys, then the values, each in the new room.
      this.poolOp(s.mk, mk, s.mtpN * this.kvDim);
      this.poolOp(s.mk + s.mkCap * this.kvDim, mk + want * this.kvDim, s.mtpN * this.kvDim);
      this.pool.free(s.mk, 2 * s.mkCap * this.kvDim);
    }
    Object.assign(s, { mk, mkCap: want });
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
    if (s.pend) this.pool.free(s.pend, this.nDelta * this.pendLen);
    if (s.mk) this.pool.free(s.mk, 2 * s.mkCap * this.kvDim);
    if (this.hidOwner === s) this.hidOwner = null;
    if (this.ahead?.some((a) => a.s === s)) this.ahead = null;
    Object.assign(s, { size: 0, saved: [], pend: 0, mk: 0, mkCap: 0 });
  }

  /** The step that makes `s`'s held-back updates (delta_commit), if any are waiting. */
  commitSteps(s) {
    if (!s.pending) return [];
    s.pending = false;
    return [['delta_commit', [s.state, s.pend, this.pendLen, this.dh, this.kernel, this.cd, s.state + this.nDelta * this.memLen, this.memLen, this.kh], this.nDelta * this.dh, 1]];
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
    if (s.pending) this.run(this.commitSteps(s));
    this.poolOp(s.state, s.saved[slot], this.stateLen);
  }

  loadState(s, slot) {
    s.pending = false;
    this.poolOp(s.saved[slot], s.state, this.stateLen);
  }

  clearState(s) {
    s.pending = false;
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

  /**
   * The MTP head from its file's bytes (scripts/mtp_export.py), into a buffer of its own: replies then
   * draft the token after next (`forward` with `draft`). `ids` are the draft vocabulary's page ids.
   */
  loadMtp(bytes) {
    if (!this.hybrid) return false;
    if (bytes.byteLength > this.most) throw new Error('the MTP head is more than the GPU binds');
    // Its own buffer, window 2 of the head's steps.
    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST;
    this.mtpBuf?.destroy();
    this.mtpBuf = this.buffer(Math.ceil(bytes.byteLength / 4) * 4, S | D);
    this.device.queue.writeBuffer(this.mtpBuf, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength - (bytes.byteLength % 4));
    this.bindGroups = null;
    const { meta, blobs } = readFile(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), 0);
    if (meta.kind !== 'mtp') throw new Error('not an MTP head file');
    const word = (b) => {
      if (b.byteOffset % 4) throw new Error('a blob of the MTP file is not 4-byte aligned');
      return b.byteOffset / 4;
    };
    const vec = (name) => word(blobs[name]);
    const mat = (name) => {
      const q = blobs[name], sc = blobs[`${name}.scale`];
      const four = sc instanceof Uint16Array;
      return [four ? 4 : 8, word(q), word(sc), q.shape[0], q.shape[1]];
    };
    const p = 'mtp.';
    this.mtp = {
      fc: mat(`${p}fc.weight`), ne: vec(`${p}pre_fc_norm_embedding.weight`), nh: vec(`${p}pre_fc_norm_hidden.weight`), nf: vec(`${p}norm.weight`),
      ln1: vec(`${p}input_layernorm.weight`), ln2: vec(`${p}post_attention_layernorm.weight`),
      q: mat(`${p}self_attn.q_proj.weight`), g: mat(`${p}self_attn.gate_proj.weight`), k: mat(`${p}self_attn.k_proj.weight`), v: mat(`${p}self_attn.v_proj.weight`), o: mat(`${p}self_attn.o_proj.weight`),
      qn: vec(`${p}self_attn.q_norm.weight`), kn: vec(`${p}self_attn.k_norm.weight`),
      gate: mat(`${p}mlp.gate_proj.weight`), up: mat(`${p}mlp.up_proj.weight`), down: mat(`${p}mlp.down_proj.weight`),
      head: mat(`${p}draft_head.weight`), ids: vec(`${p}draft_ids`), tokens: meta.draft_tokens,
    };
    if (this.mtp.tokens > (1 << 15)) throw new Error('more draft tokens than the GPU has room for');
    this.device.queue.writeBuffer(this.work, 4 * this.at.mnorm, blobs[`${p}pre_fc_norm_embedding.weight`]);
    this.device.queue.writeBuffer(this.work, 4 * (this.at.mnorm + this.h), blobs[`${p}pre_fc_norm_hidden.weight`]);
    return true;
  }

  /**
   * Runs `tokens` (at most ROWS) on `s` from position `s.len`; resolves to the logits after the last, or with
   * `sparse` only those sampling can use (-Infinity for the rest; logit_pick). With `draft` ({ pairs: [[hidden state
   * index, the token after it], ...] for the MTP head's rows, explicit: a token or null }), a speculative step: the
   * head runs first on its rows (the last forward kept its rows' hidden states, `s.hidPos` says whose), and the
   * step's last token (NONE in `tokens`) is its guess, or `explicit`; that row's DeltaNet updates are held back
   * until `commit` or `discard`; resolves to { logits: [each row's], guess }.
   */
  async forward(s, tokens, { sparse = false, draft = null } = {}) {
    if (this.lost) throw new Error(`GPU: ${this.lost}`);
    const R = tokens.length;
    if (R > ROWS) throw new Error(`more than ${ROWS} tokens a step`);
    if (s.len + R > s.cap) throw new Error(`more than ${s.cap} positions`);
    const info = new Uint32Array(LISTS + 4);
    tokens.forEach((t, r) => info.set([t, s.base, NONE, 0, 0, s.len + r, s.cap, 0], ROW * r));
    info[LISTS] = R - 1;
    info[LISTS + 2] = 0;
    info[LISTS + 3] = 1;
    if (draft) return this.forwardDraft(s, tokens, info, draft);

    // The step prepared while the last one ran (prepare), if it is this one; else encoded now.
    const candBytes = 4 * this.candLen, bytes = sparse ? candBytes : 4 * this.vocab;
    const cb = (R === 1 ? this.takeAhead({ kind: 'plain', s, sparse }) : null) ?? this.encode(this.plainSteps(s, R, sparse), [sparse ? this.at.cand : this.at.logits, bytes]);
    this.device.queue.writeBuffer(this.rowsBuf, 0, info);
    this.device.queue.submit([cb]);
    if (this.mtp) {
      // The rows' final hidden states (plainSteps keeps them), for the head.
      s.hidPos = tokens.map((_, r) => s.len + r);
      this.hidOwner = s;
    }
    s.len += R;
    // (Not after a prompt's pieces but its last: the next is another piece.)
    if (R === 1 || sparse) this.prepare(s, sparse);
    const got = await this.read(bytes);
    if (!sparse) return got;
    return this.expand(got, new Uint32Array(got.buffer), 0) ?? (await this.readLogits(0));
  }

  /** A step of `R` rows of `s` without a draft: its kernels (after the updates a speculative step held back), the
   *  rows' final hidden states kept for the MTP head, and the last row's logits, with `sparse` only those sampling can
   *  use (logit_pick). */
  plainSteps(s, R, sparse) {
    const A = this.at, { h, vocab } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), quads = (x) => Math.ceil(x / OUTS), wg = (x) => Math.ceil(x / 64);
    const steps = this.commitSteps(s);
    if (this.mtp) this.mtpRoom(s, 0);
    steps.push(['embed', [...this.embed, A.x, A.guess, 0], wg(h), R, 1, 0]);
    this.hybridLayers(s, R, steps, this.loraSteps(s, R, steps), !!s.lora?.mats);
    // The last row's logits from its normed final hidden state (kept for the MTP head where there is one: the same
    // norm, so not twice).
    let last = A.rows;
    if (this.mtp) {
      steps.push(['rms_norm', [A.x, A.hid, h, this.norm, eps, NONE], R, 1]);
      last = A.hid + (R - 1) * h;
    } else steps.push(['rms_norm', [A.x, A.rows, h, this.norm, eps, LISTS], 1, 1]);
    steps.push(['matvec', [...this.head, last, A.logits, 0, NONE, 0], quads(vocab), 1, 1, 0]);
    if (sparse) {
      // Only the logits sampling can use come back (logit_pick), into a full array with -Infinity elsewhere.
      steps.push(['logit_max', [A.logits, vocab, A.lmax], this.chunks, 1]);
      steps.push(['logit_pick', [A.logits, vocab, A.lmax, f32(CUT), A.cand, SLOTS], this.chunks, 1]);
    }
    return steps;
  }

  /** The step for one more token of `s`, encoded (its parameters written) while the GPU runs this one: the page
   *  writes a reply a token at a time, and encoding a step's 137 dispatches took about 0.45 ms on the CPU, which the
   *  GPU waited for (2026-11-08). Only where nothing is held back (a speculative step comes next otherwise); the
   *  next forward takes it if it is that step (takeAhead), and any other encoding drops it (encode). */
  prepare(s, sparse) {
    if (s.pending || s.len + 1 > s.cap || this.lost) return;
    const bytes = sparse ? 4 * this.candLen : 4 * this.vocab;
    const cb = this.encode(this.plainSteps(s, 1, sparse), [sparse ? this.at.cand : this.at.logits, bytes], 1);
    this.ahead = [{ cb, ...this.aheadKey({ kind: 'plain', s, sparse }) }];
  }

  /** What a prepared step depends on (`want`: its kind, sequence and the rest; the sequence's place, room and memory
   *  as they are, unless `want` gives them). */
  aheadKey(want) {
    const { s } = want;
    return {
      len: s.len, pending: !!s.pending, n: 0, sparse: true, mtpN: s.mtpN, ...want,
      cap: s.cap, base: s.base, state: s.state, lora: s.lora, mk: s.mk, mkCap: s.mkCap, pend: s.pend,
      mtp: this.mtp, bindGroups: this.bindGroups, params: this.params, inputs8: this.inputs8,
    };
  }

  /** A prepared step's command buffer, if one is the step asked for (`want`, as aheadKey) and nothing it depends on
   *  has changed since; the others go. */
  takeAhead(want) {
    const list = this.ahead ?? [];
    this.ahead = null;
    const key = this.aheadKey(want);
    const hit = list.find((a) => Object.keys(key).every((k) => a[k] === key[k]));
    return hit ? hit.cb : null;
  }

  /** After a speculative step, the next one prepared both ways it can go (prepare): its guess kept (the sequence two
   *  rows on, their updates held back, the head going on from both rows) or not (one row on, from one), each in a
   *  region of the parameters of its own. Not where the head's keys would need more room (mtpRoom moves them). A
   *  pause (a plain step next) isn't prepared. */
  prepareDrafts(s) {
    if (this.lost || !this.mtp) return;
    const bytes = 4 * (1 + 2 * this.candLen), list = [];
    for (const kept of [true, false]) {
      const n = kept ? 2 : 1, len = kept ? s.len : s.len - 1;
      if (s.mtpN + n > s.mkCap || len + 2 > s.cap) continue;
      const v = Object.create(s);
      v.len = len;
      v.pending = kept;
      const cb = this.encode(this.draftSteps(v, n), [this.at.guess, bytes], kept ? 1 : 2, list.length > 0);
      list.push({ cb, ...this.aheadKey({ kind: 'draft', s, n, len, pending: kept }) });
    }
    this.ahead = list.length ? list : null;
  }

  /** scale · B (A x) added to out, for matrix m (0 q, 1 k, 2 v, 3 o, 4 gate, 5 up, 6 down) of layer l: a function
   *  adding a package's steps to `steps` for `R` rows of `s` (nothing without a package). */
  loraSteps(s, R, steps) {
    const lora = s.lora?.mats ? s.lora : null, A = this.at;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0], wg = (x) => Math.ceil(x / 64);
    return (l, m, x, d, out, n) => {
      if (!lora) return;
      const f = lora.mats[l][m];
      if (!f) return;
      steps.push(['lora_a', [f.a[0], lora.rank, d, x, A.t], lora.rank, R]);
      steps.push(['lora_b', [f.b[0], lora.rank, n, A.t, out, f32(lora.scale)], wg(n), R]);
    };
  }

  /** A speculative step (forward with `draft`): the MTP head's rows, then the step's two rows, both rows' candidate
   *  logits and the head's guess read back. */
  async forwardDraft(s, tokens, info, draft) {
    const R = tokens.length;
    if (!this.mtp) throw new Error('no MTP head on the GPU');
    const n = draft.pairs.length;
    if (!n || n > HEAD_ROWS || R !== 2) throw new Error('a speculative step is two rows after the head drafts from one or more');
    if (this.hidOwner !== s) throw new Error("the last step was another sequence's: no hidden states to draft from");
    this.mtpRoom(s, s.mtpN + n);
    // The head's rows: its token, its keys, no parent; slot (as the position), room, and the hidden state's index
    // (word 3) and the rotation's position + 1 (word 7).
    draft.pairs.forEach(([hi, tok], i) => info.set([tok, s.mk, NONE, hi, 0, s.mtpN + i, s.mkCap, s.hidPos[hi] + 1], ROW * (HEAD_ROWS + i)));
    info[LISTS + 1] = n - 1;
    info[ROW] = draft.explicit ?? NONE;
    const bytes = 4 * (1 + 2 * this.candLen);
    // The step prepared while the last one ran (prepareDrafts), if it is this one; else encoded now.
    const cb = this.takeAhead({ kind: 'draft', s, n }) ?? this.encode(this.draftSteps(s, n), [this.at.guess, bytes]);
    this.device.queue.writeBuffer(this.rowsBuf, 0, info);
    this.device.queue.submit([cb]);
    s.mtpN += n;
    s.hidPos = tokens.map((_, r) => s.len + r);
    this.hidOwner = s;
    s.len += R;
    // (Updates held back before are made by this step; its second row's are held back now.)
    s.pending = true;
    this.prepareDrafts(s);
    const got = await this.read(bytes);
    const ids = new Uint32Array(got.buffer);
    const logits = [];
    for (let r = 0; r < 2; r++) {
      const l = this.expand(got, ids, 1 + r * this.candLen);
      logits.push(l ?? (await this.readLogits(r)));
    }
    return { logits, guess: ids[0] };
  }

  /** A speculative step's kernels for `s` (or a view of it as it will be: prepareDrafts) with `n` head rows: the
   *  updates held back before, the head's rows and guess, the two rows, and both rows' logits from their normed final
   *  hidden states (kept for the head's next rows). */
  draftSteps(s, n) {
    const A = this.at, { h, vocab } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / OUTS);
    const steps = this.commitSteps(s);
    this.headSteps(s, n, steps);
    steps.push(['embed', [...this.embed, A.x, A.guess, 0], wg(h), 2, 1, 0]);
    this.hybridLayers(s, 2, steps, this.loraSteps(s, 2, steps), !!s.lora?.mats, s.pend);
    steps.push(['rms_norm', [A.x, A.hid, h, this.norm, eps, NONE], 2, 1]);
    steps.push(['matvec', [...this.head, A.hid, A.logits, 0, NONE, 0], quads(vocab), 2, 1, 0]);
    // Both rows in each dispatch (wg.y).
    steps.push(['logit_max', [A.logits, vocab, A.lmax], this.chunks, 2]);
    steps.push(['logit_pick', [A.logits, vocab, A.lmax, f32(CUT), A.cand, SLOTS], this.chunks, 2]);
    return steps;
  }

  /** logit_pick's candidates read back (at `base` of `got`, `ids` its words) as every token's logit, or null where
   *  a chunk had more than its slots. */
  expand(got, ids, base) {
    const logits = new Float32Array(this.vocab).fill(-Infinity);
    for (let c = 0; c < this.chunks; c++) {
      const at = base + c * (1 + 2 * SLOTS), n = got[at];
      if (n > SLOTS) {
        this.overflows = (this.overflows ?? 0) + 1;
        return null;
      }
      for (let k = 0; k < n; k++) logits[ids[at + 1 + 2 * k]] = got[at + 2 + 2 * k];
    }
    return logits;
  }

  /**
   * Which 4-bit products this GPU uses, once the whole file is on it: with their inputs at 8 bits (q8Kernels) unless a
   * step writing a token takes far longer that way than with the float kernels (half as long again: a GPU without
   * the dot product, emulating it). The 8-bit ones read a prompt faster anyhow, 2.2 times on the RTX 4090 and 5 on
   * the Radeon in the Ryzen 7950X, where they also write twice as fast; on the RTX 4090 they write as fast
   * (2026-11-08), and a closer call is noise (another program on the GPU moved it by a third). Six steps each way,
   * in turn, on a sequence of its own, the first two of each a warm-up. A conversation then keeps the one chosen: a
   * row's numbers must not depend on its step. ChatGpu.inputs8 (true or false) decides instead.
   */
  async tune() {
    if (!this.q8 || ChatGpu.inputs8 !== undefined) return;
    const s = this.newSeq(64), tokens = [9707, 11, 1246, 525, 498, 30, 3555, 13];
    try {
      await this.forward(s, tokens, { sparse: true });
      const step = async (q8) => {
        this.inputs8 = q8;
        const t = performance.now();
        await this.forward(s, [tokens[s.len % tokens.length]], { sparse: true });
        return performance.now() - t;
      };
      const q = [], f = [];
      for (let i = 0; i < 6; i++) {
        q.push(await step(true));
        f.push(await step(false));
      }
      const mid = (a) => {
        const b = a.slice(2).sort((x, y) => x - y);
        return (b[1] + b[2]) / 2;
      };
      this.tuned = { q8: mid(q), float: mid(f) };
      this.inputs8 = !(this.tuned.q8 > 1.5 * this.tuned.float);
    } finally {
      this.freeSeq(s);
    }
  }

  /** Rows a workgroup of the q8 kernels takes for inputs of `d` values: as many as their staged tile holds (QR, 8,
   *  for 32 groups; 4 for a tile of 64). */
  q8Rows(d) {
    return Math.min(8, Math.floor(256 / Math.min(64, d / 32)));
  }

  /** A step out (+)= W x for `R` rows (matvec's parameters), in window `win`: on qmatvec, the inputs at 8 bits, for a
   *  4-bit matrix where the GPU has the dot product (`inputs8`). */
  mv(W, x, out, acc, R, win = 1) {
    const p = [...W, x, out, acc, NONE, 0], blocks = Math.ceil(W[3] / OUTS);
    if ((W[0] & 7) === 2 && R > 1) return ['cmatvec', [...p, R], blocks, Math.ceil(R / 8), 1, win];
    if (!this.inputs8 || (W[0] & 7) !== 4) return ['matvec', p, blocks, R, 1, win];
    const rb = this.q8Rows(W[4]);
    return ['qmatvec', [...p, R, rb], blocks, Math.ceil(R / rb), 1, win];
  }

  /** matvec4's step: the matrices [[W, out], ...] of the normed rows at x (d values, the norm `ln`, its result also to
   *  xn), on qmatvec4 where any is 4-bit and the GPU has the dot product. */
  mv4(d, x, ln, eps, xn, list, R, win = 1) {
    // Codes for several rows: the rows normed once, then each matrix's codes walked once for eight of them.
    if (R > 1 && list.every(([W]) => (W[0] & 7) === 2)) {
      return [['rms_norm', [x, xn, d, ln, eps, NONE], R, 1, 1, win], ...list.map(([W, out]) => this.mv(W, xn, out, 0, R, win))];
    }
    return [this.mv41(d, x, ln, eps, xn, list, R, win)];
  }

  mv41(d, x, ln, eps, xn, list, R, win = 1) {
    const p = [d, x, list.length, ln, eps, xn, ...list.flatMap(([W, out]) => [W[0], W[1], W[2], W[3], out])];
    const blocks = list.reduce((n, [W]) => n + Math.ceil(W[3] / OUTS), 0);
    if (!this.inputs8 || !list.some(([W]) => (W[0] & 7) === 4)) return ['matvec4', p, blocks, R, 1, win];
    const rb = this.q8Rows(d), q = new Array(26).fill(0);
    q.splice(0, p.length, ...p);
    return ['qmatvec4', [...q, R, rb], blocks, Math.ceil(R / rb), 1, win];
  }

  /** gate_up_norm's step (the FFN's gate and up of the normed rows at x), on qgate_up_norm where both are 4-bit and
   *  the GPU has the dot product. */
  gateUp(G, U, d, x, out, ln, eps, xn, R, win = 1) {
    if (R > 1 && (G[0] & 7) === 2 && (U[0] & 7) === 2) {
      const u = this.at.u;
      return [['rms_norm', [x, xn, d, ln, eps, NONE], R, 1, 1, win], this.mv(G, xn, out, 0, R, win), this.mv(U, xn, u, 0, R, win),
        ['silu_mul', [out, u, G[3]], Math.ceil(G[3] / 64), R, 1, win]];
    }
    return [this.gateUp1(G, U, d, x, out, ln, eps, xn, R, win)];
  }

  gateUp1(G, U, d, x, out, ln, eps, xn, R, win = 1) {
    const p = [G[0], G[1], G[2], U[1], U[2], G[3], d, x, out, ln, eps, xn, U[0]], blocks = Math.ceil(G[3] / OUTS);
    if (!this.inputs8 || (G[0] & 7) !== 4 || (U[0] & 7) !== 4) return ['gate_up_norm', p, blocks, R, 1, win];
    const rb = this.q8Rows(d);
    return ['qgate_up_norm', [...p, R, rb], blocks, Math.ceil(R / rb), 1, win];
  }

  /** The MTP head's steps for `n` of its rows (HEAD_ROWS on in the rows buffer): fc over each row's normed embedding
   *  and normed hidden state, its layer (keys and values in `s.mk`, after the reply's rows so far), the final norm of
   *  its last row, the draft logits and the guess into work[A.guess]. */
  headSteps(s, n, steps) {
    const A = this.at, M = this.mtp, { h, nh, nkv, hd, inter, kvDim, rot } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / OUTS);
    const chunks = Math.ceil((s.mtpN + n) / CHUNK);
    steps.push(['head_in', [...this.embed, A.hid, A.cat, A.mnorm, eps, HEAD_ROWS], n, 1, 1, 0]);
    steps.push(this.mv(M.fc, A.cat, A.mx, 0, n, 2));
    const four = [[M.q, A.q], [M.g, A.gate], [M.k, A.k], [M.v, A.v]];
    steps.push(...this.mv4(h, A.mx, M.ln1, eps, A.xn, four, n, 2));
    steps.push(['norm_rope_store', [A.q, A.k, A.v, nh, nkv, hd, 0, 1, A.cos, A.sin, rot, M.qn, M.kn, eps, HEAD_ROWS], nh + nkv, n, 1, 2]);
    steps.push(['attn_part', [A.q, A.part, nh, nh / nkv, hd, kvDim, 0, 1, f32(1 / Math.sqrt(hd)), NONE, chunks, HEAD_ROWS], nkv, n, chunks]);
    steps.push(['attn_join', [A.part, A.att, nh, hd, chunks, A.gate], nh, n]);
    steps.push(this.mv(M.o, A.att, A.mx, 1, n, 2));
    steps.push(...this.gateUp(M.gate, M.up, h, A.mx, A.g, M.ln2, eps, A.xn, n, 2));
    steps.push(this.mv(M.down, A.g, A.mx, 1, n, 2));
    // Its last row's final norm folded into the draft head's product.
    steps.push(...this.mv4(h, A.mx + (n - 1) * h, M.nf, eps, A.rows, [[M.head, A.dl]], 1, 2));
    steps.push(['draft_pick', [A.dl, M.head[3], M.ids, A.guess], 1, 1, 1, 2]);
  }

  /** The held-back row was wrong: its updates go, and the sequence goes on from the row before it. (Right: they stay
   *  `pending`, and the next step's commitSteps make them.) */
  discard(s) {
    s.pending = false;
    s.len -= 1;
  }

  /** Every logit of the last step (a chunk had more candidates than logit_pick's slots). */
  async readLogits(row = 0) {
    const e = this.device.createCommandEncoder();
    e.copyBufferToBuffer(this.work, 4 * (this.at.logits + row * this.vocab), this.staging, 0, 4 * this.vocab);
    this.device.queue.submit([e.finish()]);
    return this.read(4 * this.vocab);
  }

  /** A hybrid model's layers for a step of `R` rows of `s`, into `steps`. */
  hybridLayers(s, R, steps, addLora, withLora, pend = NONE) {
    const A = this.at, { h, nh, nkv, hd, inter, kvDim, cd, dh, kernel, memLen, nDelta, runs, rot } = this;
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    const eps = f32(this.eps), wg = (x) => Math.ceil(x / 64), quads = (x) => Math.ceil(x / OUTS);
    // The attention's parts: CHUNK positions each, as many as the step's last row reads.
    const chunks = Math.ceil((s.len + R) / CHUNK);
    // Matrices of the layer's normed input in one dispatch (matvec4, the norm `ln` folded in, its result also to
    // A.xn for a package's steps): [[matrix, out], ...].
    const four = (ln, list) => this.mv4(h, A.x, ln, eps, A.xn, list, R);
    let ai = 0, di = 0;
    // A package's places (chat-model.js's packMatrices): an attention layer's q 0, k 1, v 2, o 3, gate 4, up 5,
    // down 6 and output gate 7; a DeltaNet layer's qkv 0, z 1, out 2, and gate, up and down as any layer's.
    this.mats.forEach((L, l) => {
      if (L.delta) {
        if (L.ln1c === NONE) steps.push(...four(L.ln1, [[L.qkv, A.qkv], [L.z, A.z], [L.b, A.b], [L.a, A.a]]));
        else steps.push(...four(L.ln1c, [[L.qkv, A.qkv], [L.z, A.z]]), ...four(L.ln1, [[L.b, A.b], [L.a, A.a]]));
        addLora(l, 0, A.xn, h, A.qkv, cd);
        addLora(l, 1, A.xn, h, A.z, dh * 128);
        const past = s.state + nDelta * memLen + di * (kernel - 1) * cd;
        steps.push(['delta_layer', [A.cv, A.z, A.b, A.a, A.core, s.state + di * memLen, L.dt, L.na, L.norm, dh, R, eps, kernel, L.conv, past, A.qkv, pend === NONE ? NONE : pend + di * this.pendLen, this.kh], dh, 1]);
        if (L.oc !== NONE) steps.push(['scale_rows', [A.core, L.oc, dh * 128], wg(dh * 128), R]);
        steps.push(this.mv(L.out, A.core, A.x, 1, R));
        addLora(l, 2, A.core, dh * 128, A.x, h);
        di++;
      } else {
        steps.push(...four(L.ln1c === NONE ? L.ln1 : L.ln1c, [[L.q, A.q], [L.g, A.gate], [L.k, A.k], [L.v, A.v]]));
        addLora(l, 0, A.xn, h, A.q, nh * hd);
        addLora(l, 7, A.xn, h, A.gate, nh * hd);
        addLora(l, 1, A.xn, h, A.k, kvDim);
        addLora(l, 2, A.xn, h, A.v, kvDim);
        // Each head's queries and keys normed in place (rows of hd), then rotated and stored.
        steps.push(['norm_rope_store', [A.q, A.k, A.v, nh, nkv, hd, ai, runs, A.cos, A.sin, rot, L.qn, L.kn, eps], nh + nkv, R]);
        steps.push(['attn_part', [A.q, A.part, nh, nh / nkv, hd, kvDim, ai, runs, f32(1 / Math.sqrt(hd)), NONE, chunks], nkv, R, chunks]);
        steps.push(['attn_join', [A.part, A.att, nh, hd, chunks, A.gate], nh, R]);
        if (L.oc !== NONE) steps.push(['scale_rows', [A.att, L.oc, nh * hd], wg(nh * hd), R]);
        steps.push(this.mv(L.o, A.att, A.x, 1, R));
        addLora(l, 3, A.att, nh * hd, A.x, h);
        ai++;
      }
      if (withLora) {
        steps.push(['rms_norm', [A.x, A.xn, h, L.ln2, eps, NONE], R, 1]);
        steps.push(this.mv(L.gate, A.xn, A.g, 0, R));
        addLora(l, 4, A.xn, h, A.g, inter);
        steps.push(this.mv(L.up, A.xn, A.u, 0, R));
        addLora(l, 5, A.xn, h, A.u, inter);
        steps.push(['silu_mul', [A.g, A.u, inter], wg(inter), R]);
      } else {
        steps.push(...this.gateUp(L.gate, L.up, h, A.x, A.g, L.ln2, eps, A.xn, R));
      }
      if (L.dc !== NONE) steps.push(['scale_rows', [A.g, L.dc, L.down[4]], wg(L.down[4]), R]);
      steps.push(this.mv(L.down, A.g, A.x, 1, R));
      addLora(l, 6, A.g, inter, A.x, h);
    });
  }

  /** Encodes `steps` ([kernel, params, x, y, z, window]), their parameters written now into `region` (of
   *  PARAM_REGIONS: a step prepared ahead has one of its own), with `readback` ([word, bytes] of the work buffer) then
   *  copied to the staging buffer; returns the command buffer. The steps prepared ahead are dropped unless `keep`
   *  (prepareDrafts' second). */
  encode(steps, readback = null, region = 0, keep = false) {
    const device = this.device;
    if (!keep) this.ahead = null;
    if (steps.length > this.paramSlots) {
      this.paramSlots = Math.max(steps.length, 2 * this.paramSlots);
      this.params?.destroy();
      this.params = device.createBuffer({ size: SLOT * this.paramSlots * PARAM_REGIONS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.bindGroups = null;
    }
    // One bind group per window: the embedding's buffer, the layers', and the MTP head's (the layers' until loaded).
    this.bindGroups ??= [this.files[0], this.files[1], this.mtpBuf ?? this.files[1]].map((buffer) => device.createBindGroup({
      layout: this.layout,
      entries: [{ binding: 0, resource: { buffer } }]
        .concat([this.work, this.kv, this.rowsBuf].map((buffer, i) => ({ binding: i + 1, resource: { buffer } })))
        .concat([{ binding: 4, resource: { buffer: this.params, size: 128 } }]),
    }));
    const params = new Uint32Array((SLOT / 4) * steps.length), first = region * this.paramSlots;
    steps.forEach(([, p], i) => params.set(p, (SLOT / 4) * i));
    device.queue.writeBuffer(this.params, SLOT * first, params);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    steps.forEach(([kernel, , x, y, z = 1, win = 1], i) => {
      pass.setPipeline(this.pipelines[kernel]);
      pass.setBindGroup(0, this.bindGroups[win], [SLOT * (first + i)]);
      pass.dispatchWorkgroups(x, y, z);
    });
    pass.end();
    if (readback) enc.copyBufferToBuffer(this.work, 4 * readback[0], this.staging, 0, readback[1]);
    return enc.finish();
  }

  /** Encodes and submits `steps`; with `info` (a forward step's rows), also its rows, and the logits (or `readback`)
   *  copied out. */
  run(steps, info = null, readback = null) {
    const cb = this.encode(steps, info ? readback ?? [this.at.logits, 4 * this.vocab] : null);
    if (info) this.device.queue.writeBuffer(this.rowsBuf, 0, info);
    this.device.queue.submit([cb]);
  }
}
