// What a speculative round's check would cost on the GPU: the time of one step over R new positions (R = 1, 2, 4,
// 8, 16, 32) after a prompt of some length, against R steps of one position.
//   node scripts/verify_cost.mjs <model file> <node_modules with Dawn's webgpu> [prompt positions]
import { openSync, fstatSync, readSync, closeSync } from 'node:fs';
const readFileSync = (path) => { const fd = openSync(path, 'r'), size = fstatSync(fd).size, out = new Uint8Array(new ArrayBuffer(size)); for (let at = 0; at < size; ) at += readSync(fd, out, at, Math.min(1 << 30, size - at), at); closeSync(fd); return out; };
import { createRequire } from 'node:module';
import { join } from 'node:path';
const [file, mods, positions = '1000'] = process.argv.slice(2);
const webgpu = createRequire(join(process.cwd(), mods, 'x.js'))('webgpu');
Object.assign(globalThis, webgpu.globals);
Object.defineProperty(globalThis, 'navigator', { value: { gpu: webgpu.create([]) } });
const { ChatModel } = await import(new URL('../front-end/chat/chat-model.js', import.meta.url));
const m = ChatModel.fromBytes(readFileSync(file), { maxContext: 16384, plain: true });
await m.useGpu();
const things = ['lantern', 'harbour', 'ledger', 'orchard', 'compass', 'kettle', 'bridge', 'signal', 'meadow', 'anchor'];
const text = Array.from({ length: 400 }, (_, i) => `Note ${i + 1}: the ${things[i % 10]} is beside the ${things[(i * 7 + 3) % 10]}, ${(i * 37) % 90 + 10} paces away.`).join(' ');
const ids = m.encode(text);
const n = Number(positions);
const s = m.newSeq(n + 4096);
for (let at = 0; at < n; at += 48) await m.forward(s, ids.slice(at, Math.min(n, at + 48)));
console.log(`${file.split('/').pop()}: ${s.len} positions read`);
let next = n;
const time = async (R, reps) => {
  const ts = [];
  for (let i = 0; i < reps; i++) {
    const part = ids.slice(next, next + R);
    next += R;
    const t = performance.now();
    await m.forward(s, part);
    ts.push(performance.now() - t);
  }
  ts.sort((a, b) => a - b);
  return ts[ts.length >> 1];
};
await time(1, 8);
const one = await time(1, 24);
console.log(`1 position: ${one.toFixed(2)} ms (${(1000 / one).toFixed(0)} a second)`);
for (const R of [2, 4, 8, 16, 32]) {
  const t = await time(R, 12);
  console.log(`${R} positions in a step: ${t.toFixed(2)} ms, ${(t / one).toFixed(2)}x one, ${(1000 * R / t).toFixed(0)} positions a second`);
}
process.exit(0);
