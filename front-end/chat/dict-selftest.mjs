// The WebAssembly kernel for matrices held as 12-bit dictionary codes (`matvec_rows_d`), against the same product
// worked out here from the packed integers, and its speed beside the 4-bit and int8 kernels on matrices of the
// same shape:
//   node front-end/chat/dict-selftest.mjs <file from dict-pack> [part of a matrix's name ...] [--wasm <module>]
import { readFileSync } from 'node:fs';

const args = process.argv.slice(2);
const wasmAt = args.indexOf('--wasm');
const wasmPath = wasmAt >= 0 ? args.splice(wasmAt, 2)[1] : new URL('../guesser/guesser-wasm/target/wasm32-unknown-unknown/release/guesser_wasm.wasm', import.meta.url);
const passAt = args.indexOf('--pass');
const whole = passAt >= 0 && args.splice(passAt, 1).length > 0;
const [file, ...wanted] = args;
if (!file) throw new Error('usage: dict-selftest.mjs <file from dict-pack> [name ...]');
const data = readFileSync(file);
const jsonBytes = data.readUInt32LE(4);
const { matrices: index, shared } = JSON.parse(data.subarray(8, 8 + jsonBytes).toString());
const base = Math.ceil((8 + jsonBytes) / 8) * 8;
const ex = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(wasmPath)), {}).exports;
const put = (bytes) => {
  const at = ex.alloc(bytes.length);
  new Uint8Array(ex.memory.buffer, at, bytes.length).set(bytes);
  return at;
};

const pool = data.subarray(base + shared.offset, base + shared.offset + shared.dictionaries * 4096 * 10);
const [poolSyms, poolLens] = [put(pool.subarray(0, shared.dictionaries * 4096 * 8)), put(pool.subarray(shared.dictionaries * 4096 * 8))];

function integers(b) {
  const u = (i) => b.readUInt32LE(i * 4);
  const [n, d, gid, rows, codes, eoff, esc] = [u(1), u(2), u(7), u(8), u(9), u(10), u(11)];
  const own = u(3) > 0;
  const st = u(16);
  const [from, syms, lens] = own ? [b, u(5), u(6)] : [pool, 0, shared.dictionaries * 4096 * 8];
  const k = new Int16Array(n * d);
  const zeros = lens + 4096 * (own ? u(3) : shared.dictionaries);
  const tmp = new Int8Array(d + 512);
  for (let o = 0; o < n; o++) {
    const g = b[gid + o];
    let p = codes + b.readUInt32LE(rows + 4 * o);
    for (let part = 0; part < st; part++, p += 0) {
      for (let c = 0; c < d / st; p += 3) {
        const w = b.readUInt32LE(p);
        for (const v of [w & 0xfff, (w >>> 12) & 0xfff]) {
          const z = from[zeros + g * 4096 + v];
          tmp.fill(0, c, c + z);
          c += z;
          for (let j = 0; j < 8; j++) tmp[c + j] = from.readInt8(syms + (g * 4096 + v) * 8 + j);
          c += from[lens + g * 4096 + v];
        }
      }
      k.set(tmp.subarray(0, d / st), o * d + (part * d) / st);
    }
    for (let e = b.readUInt32LE(eoff + 4 * o); e < b.readUInt32LE(eoff + 4 * o + 4); e++) k[o * d + b.readUInt16LE(esc + 4 * e)] = b.readInt16LE(esc + 4 * e + 2);
  }
  const f = (at, len) => Float32Array.from({ length: len }, (_, i) => b.readFloatLE(at + 4 * i));
  return { n, d, k, row: f(u(12), n), col: f(u(13), d) };
}

let seed = 1;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;

function product(words, x, rows, n) {
  const xAt = put(new Uint8Array(x.buffer));
  const outAt = ex.alloc(rows * n * 4);
  new Uint32Array(ex.memory.buffer, ex.input(8), 8).set([...words, xAt, outAt]);
  ex.product(rows);
  const time = (reps) => {
    const t = performance.now();
    for (let i = 0; i < reps; i++) ex.product(rows);
    return (performance.now() - t) / reps;
  };
  time(3);
  const ms = Math.min(time(5), time(5), time(5));
  return { y: new Float32Array(ex.memory.buffer, outAt, rows * n).slice(), ms };
}

// --pass: every matrix once, as a token does (more than the cache holds), and the same shapes as 4-bit matrices.
if (whole) {
  const noise = (len) => Uint8Array.from({ length: len }, () => (rand() * 128) & 255);
  const sets = { dict: [], q4: [] };
  let weights = 0;
  for (const m of index) {
    const [n, d] = [m.rows, m.cols];
    const x = put(new Uint8Array(Float32Array.from({ length: d }, rand).buffer));
    const out = ex.alloc(n * 4);
    sets.dict.push([12, put(data.subarray(base + m.offset, base + m.offset + m.bytes)), poolSyms, n, d, poolLens, x, out]);
    sets.q4.push([4, put(noise((n * d) / 2)), put(new Uint8Array((n * d) / 16).fill(60)), n, d, 0, x, out]);
    weights += n * d;
  }
  const pass = (set) => {
    for (const w of set) {
      new Uint32Array(ex.memory.buffer, ex.input(8), 8).set(w);
      ex.product(1);
    }
  };
  const until = performance.now() + 1000 * Number(process.env.PASS_SECONDS || 6);
  const best = { dict: Infinity, q4: Infinity };
  while (performance.now() < until)
    for (const key of ['dict', 'q4']) {
      const t = performance.now();
      pass(sets[key]);
      best[key] = Math.min(best[key], performance.now() - t);
    }
  console.log(`a pass of ${index.length} matrices (${(weights / 1e6).toFixed(0)}M weights): dictionary codes ${best.dict.toFixed(1)} ms, 4-bit ${best.q4.toFixed(1)} ms (${(best.dict / best.q4).toFixed(2)}x)`);
  process.exit(0);
}

const picked = index.filter((m) => !wanted.length || wanted.some((w) => m.name.includes(w)));
let worst = 0;
const speed = { dict: [0, 0], q4: [0, 0], i8: [0, 0] };
for (const m of picked) {
  const blob = data.subarray(base + m.offset, base + m.offset + m.bytes);
  const { n, d, k, row, col } = integers(blob);
  const rows = 1;
  const x = Float32Array.from({ length: rows * d }, rand);
  const got = product([12, put(blob), poolSyms, n, d, poolLens], x, rows, n);
  let [err, scale] = [0, 0];
  for (let r = 0; r < rows; r++)
    for (let o = 0; o < n; o++) {
      let a = 0;
      for (let c = 0; c < d; c++) a += k[o * d + c] * (x[r * d + c] * col[c]);
      a *= row[o];
      err = Math.max(err, Math.abs(a - got.y[r * n + o]));
      scale = Math.max(scale, Math.abs(a));
    }
  worst = Math.max(worst, err / scale);
  // The same shape as 4-bit groups with f16 scales and as int8, for the time alone.
  const noise = (len) => Uint8Array.from({ length: len }, () => (rand() * 128) & 255);
  const q4 = product([4, put(noise((n * d) / 2)), put(new Uint8Array((n * d) / 16).fill(60)), n, d, 0], x, rows, n);
  const i8 = product([8, put(noise(n * d)), put(new Uint8Array(new Float32Array(n).fill(1).buffer)), n, d, 0], x, rows, n);
  const mw = (ms) => (rows * n * d) / ms / 1e3;
  for (const [key, r] of [['dict', got], ['q4', q4], ['i8', i8]]) (speed[key][0] += rows * n * d), (speed[key][1] += r.ms);
  console.log(`${m.name}: ${n}x${d}, ${m.bits.toFixed(2)} bits a weight held (entropy ${m.entropy.toFixed(2)}), off by ${(err / scale).toExponential(1)} of the largest output; ` +
    `${mw(got.ms).toFixed(0)}M weights/s, 4-bit ${mw(q4.ms).toFixed(0)}M, int8 ${mw(i8.ms).toFixed(0)}M`);
}
const total = (k) => speed[k][0] / speed[k][1] / 1e3;
console.log(`${picked.length} matrices: worst error ${worst.toExponential(1)} of the largest output; dictionary codes ${total('dict').toFixed(0)}M weights/s on one thread, ` +
  `the 4-bit kernel ${total('q4').toFixed(0)}M (${(total('q4') / total('dict')).toFixed(2)}x), int8 ${total('i8').toFixed(0)}M`);
if (worst > 1e-3) process.exit(1);
