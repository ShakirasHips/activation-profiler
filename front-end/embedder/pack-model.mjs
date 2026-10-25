// Packs a Model2Vec model (a folder with model.safetensors and tokenizer.json, e.g. minishlab/potion-base-8M)
// into the file `embedder.js` reads:
//
//   node front-end/embedder/pack-model.mjs <model folder> front-end/embedder/model.bin [--dims 128] [--bits 8] [--group 32]
//
// --dims keeps the leading dimensions (Model2Vec's are PCA components, so they hold the most variance), --bits
// is 32, 8 or 4, and --group the number of weights sharing an f16 scale.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf(`--${name}`); return i < 0 ? def : Number(args[i + 1]); };
const [dir, out] = args.filter((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--'));
if (!dir || !out) {
  console.error('usage: node front-end/embedder/pack-model.mjs <model folder> <out.bin> [--dims N] [--bits 32|8|4] [--group N]');
  process.exit(1);
}
const bits = opt('bits', 8), group = opt('group', 32);

const st = readFileSync(join(dir, 'model.safetensors'));
const headerLen = Number(st.readBigUInt64LE(0));
const header = JSON.parse(st.subarray(8, 8 + headerLen).toString());
const info = header.embeddings;
if (!info || info.dtype !== 'F32') throw new Error('expected an F32 "embeddings" tensor');
if (Object.keys(header).some((k) => k !== 'embeddings' && k !== '__metadata__')) {
  throw new Error(`unsupported tensors: ${Object.keys(header)}`); // token weights or a token mapping
}
const [n, full] = info.shape, dims = Math.min(opt('dims', full), full);
const data = st.subarray(8 + headerLen + info.data_offsets[0], 8 + headerLen + info.data_offsets[1]);
const src = new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
if (bits !== 32 && dims % group) throw new Error('--dims must be a multiple of --group');

const tok = JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8'));
if (tok.model.type !== 'WordPiece' || tok.normalizer?.type !== 'BertNormalizer') throw new Error('expected a BERT tokenizer');
const tokens = [];
for (const [t, id] of Object.entries(tok.model.vocab)) tokens[id] = t;
for (const a of tok.added_tokens ?? []) tokens[a.id] = a.content;
if (tokens.length !== n || tokens.some((t) => t === undefined || t.includes('\n'))) throw new Error('vocabulary does not match the table');

// Leading dimensions only.
const vecs = new Float32Array(n * dims);
for (let i = 0; i < n; i++) vecs.set(src.subarray(i * full, i * full + dims), i * dims);

function toF16(x) {
  const f = new Float32Array([x]), u = new Uint32Array(f.buffer)[0];
  const s = (u >> 16) & 0x8000, e = ((u >> 23) & 255) - 127 + 15;
  let m = u & 0x7fffff;
  if (e <= 0) return s | Math.round((m | 0x800000) / 2 ** (14 - e)); // subnormal
  if (e >= 31) return s | 0x7c00;
  m = Math.round(m / 8192);
  return m === 1024 ? s | ((e + 1) << 10) : s | (e << 10) | m;
}
function fromF16(h) {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
}

let body;
if (bits === 32) {
  body = Buffer.from(vecs.buffer);
} else {
  const levels = bits === 8 ? 127 : 7, groups = (n * dims) / group;
  const scales = Buffer.alloc((groups * 2 + 3) & ~3);
  const q = Buffer.alloc(bits === 8 ? n * dims : (n * dims) / 2);
  for (let g = 0; g < groups; g++) {
    let max = 0;
    for (let i = g * group; i < (g + 1) * group; i++) max = Math.max(max, Math.abs(vecs[i]));
    const h = toF16(max / levels), scale = fromF16(h) || 1;
    scales.writeUInt16LE(h, g * 2);
    for (let i = g * group; i < (g + 1) * group; i++) {
      const v = Math.max(-levels, Math.min(levels, Math.round(vecs[i] / scale)));
      if (bits === 8) q.writeInt8(v, i);
      else q[i >> 1] |= (v + 8) << ((i & 1) * 4);
    }
  }
  body = Buffer.concat([scales, q]);
}

const vocab = Buffer.from(tokens.join('\n'));
const head = Buffer.alloc(28);
[0x4d514146, 1, n, dims, bits, group, vocab.length].forEach((v, i) => head.writeUInt32LE(v, i * 4));
const file = Buffer.concat([head, vocab, Buffer.alloc(((vocab.length + 3) & ~3) - vocab.length), body]);
writeFileSync(out, file);
console.log(`${n} tokens x ${dims} dims at ${bits} bits -> ${out} (${(file.length / 1e6).toFixed(2)} MB)`);
