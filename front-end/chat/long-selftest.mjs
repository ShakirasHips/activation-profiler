// Long conversations on the page's model, on the CPU (node):
//   node front-end/chat/long-selftest.mjs [model file] [positions] [--gpu <node_modules with Dawn's webgpu>]
// 1. A sequence that starts small and grows (ChatModel.grow) gives exactly the logits of one made with room for
//    every position from the start, at every step;
// 2. going back to a state saved before it grew, and reading the rest again, gives them too;
// 3. a fact said at the start of a conversation of `positions` tokens (12,000 by default) is still answered at its
//    end, and how fast a token comes there.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { ChatModel, ChatSession, FIRST_CAP } from './chat-model.js';

const gpuAt = process.argv.indexOf('--gpu');
// --inputs8 on|off: the GPU's 4-bit products with their inputs at 8 bits or as floats (chat-selftest.mjs's).
const i8At = process.argv.indexOf('--inputs8');
if (i8At > 0) (await import('./chat-gpu.js')).ChatGpu.inputs8 = process.argv[i8At + 1] === 'on';
const skip = new Set([gpuAt, gpuAt + 1, i8At, i8At + 1].filter((i) => i > 0));
const argv = process.argv.slice(2).filter((_, i) => !skip.has(i + 2));
if (gpuAt > 0) {
  const webgpu = createRequire(join(process.argv[gpuAt + 1], 'x.js'))('webgpu');
  Object.assign(globalThis, webgpu.globals);
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: webgpu.create([]) } });
}

const ROOT = new URL('../..', import.meta.url).pathname;
const file = argv[0] ?? `${ROOT}runs/site/models/qwen3.5-0.8b-d791ac31.bin`;
const positions = Number(argv[1] ?? 12000);
// What base.json says the model reads (Qwen3.5: 262,144 positions; its file says 4,096).
const m = ChatModel.fromBytes(readFileSync(file), { maxContext: Number(process.env.MAX_CONTEXT ?? 262144), plain: gpuAt > 0 });
if (gpuAt > 0) await m.useGpu();
m.setContext(Math.min(m.limit, positions + 2048));
console.log(`${file.split('/').pop()}${m.gpu ? ' on the GPU' : ''}: context ${m.context} (this device holds ${m.limit}), ${(m.posBytes / 1024).toFixed(0)} KB a position`);

// Filler that doesn't repeat itself exactly, so the model has something to read.
const things = ['river', 'mill', 'orchard', 'bridge', 'market', 'harbour', 'chapel', 'meadow', 'quarry', 'forge'];
const verbs = ['runs past', 'stands beside', 'looks over', 'was built near', 'is older than', 'leads to'];
const filler = (n) => Array.from({ length: n }, (_, i) => `Note ${i + 1}: the ${things[i % 10]} ${verbs[i % 6]} the ${things[(i * 7 + 3) % 10]}, ${(i * 37) % 90 + 10} paces away.`).join(' ');

let failed = 0;
const same = (a, b) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));

// 1 and 2: growing against room from the start, on the same tokens in the same chunks.
{
  const ids = m.encode(filler(Math.ceil(positions / 14))).slice(0, Math.min(positions, 5000));
  const grown = m.newSeq();
  const room = ids.length + 64;
  const full = m.gpu ? { gpu: m.gpu.newSeq(room), len: 0, cap: room, max: room, lora: null, saved: [] } : { ptr: m.wasm.seq_new(room), len: 0, cap: room, max: room, lora: null, saved: [] };
  const chunk = 700;
  let steps = 0, differ = 0, grew = [];
  const states = [];
  for (let at = 0; at < ids.length; at += chunk) {
    const part = ids.slice(at, at + chunk);
    if (m.hybrid) {
      m.checkpoint(grown);
      states.push({ at, cap: grown.cap });
    }
    const before = grown.cap;
    const a = await m.forward(grown, part), b = await m.forward(full, part);
    if (grown.cap !== before) grew.push(grown.cap);
    steps++;
    if (!same(Array.from(a), Array.from(b))) differ++;
  }
  console.log(`grown ${FIRST_CAP} -> ${grew.join(' -> ')} over ${ids.length} positions: ${differ ? `${differ} of ${steps} steps differ` : `logits identical at all ${steps} steps`}`);
  if (differ || !grew.length) failed++;
  if (m.hybrid) {
    // Back to a state saved before the last growth, then the rest read again.
    // The latest state saved while it was smaller than it is now (only a few states are kept).
    const early = states.filter((s) => s.cap < grown.cap && grown.saved.some((x) => x.at === s.at)).at(-1) ?? { at: 0 };
    const at = m.rewind(grown, early.at);
    const last = await m.forward(grown, ids.slice(at));
    m.rewind(full, 0);
    const ref = await m.forward(full, ids);
    const ok = same(Array.from(last), Array.from(ref));
    console.log(`back to ${at}, a state saved before growing to ${grown.cap}, and read again: ${ok ? 'logits identical' : 'logits differ'}`);
    if (!ok) failed++;
  }
  m.freeSeq(grown);
  m.freeSeq(full);
}

// 3: a fact at the start, asked about at the end.
{
  const code = '4417';
  // As many notes as fill `positions` tokens (later notes take more tokens: their numbers are longer).
  const ask = (k) => [`Remember this: the secret code is ${code}. Now read my notes. ${filler(k)}`, 'Got it, I have read your notes.', 'What is the secret code I told you at the start?'];
  let words = Math.floor(positions / (m.encode(filler(10)).length / 10));
  while (m.prompt(ask(words)).length > Math.min(positions, m.context - 64)) words = Math.floor(words * 0.97);
  const chat = ask(words);
  const n = m.prompt(chat).length;
  const s = new ChatSession(m);
  const t0 = performance.now();
  let first = 0, tokens = 0;
  const reply = await s.reply(chat, [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: 40, onText: () => { if (!tokens++) first = performance.now(); } });
  const t1 = performance.now();
  const ok = reply.includes(code);
  console.log(`a ${n}-token conversation: read in ${((first - t0) / 1000).toFixed(1)} s, then ${((tokens - 1) / ((t1 - first) / 1000)).toFixed(1)} tokens/s; "${reply.trim().slice(0, 80)}" ${ok ? '(recalls the code)' : '(MISSES the code)'}`);
  if (!ok) failed++;
  if (m.wasm) console.log(`module memory ${(m.wasm.memory.buffer.byteLength / 2 ** 20).toFixed(0)} MB`);
}
console.log(failed ? `${failed} FAILED` : 'all passed');
process.exitCode = failed ? 1 : 0;
