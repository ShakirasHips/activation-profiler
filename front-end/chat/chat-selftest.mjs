// Checks the browser chat's model (chat-model.js) against the Rust model on the cases `activation-profiler
// chat-export` wrote: the tokenizer, the prompt's tokens, the last position's logits without a package and with
// each package, and a few greedy tokens. Also times it. Run from the repository:
//
//   node front-end/chat/chat-selftest.mjs [front-end/chat/chat-selftest.json] [runs/site] [--gpu <node_modules>]
//
// For Qwen3.5, which Rust doesn't run, the cases' logits come from PyTorch (scripts/qwen35_reference.py):
//
//   node front-end/chat/chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json runs/site-q35
//
// With --gpu, the model runs on the GPU (chat-gpu.js) with WebGPU from Dawn's Node package, installed there with
// `npm install --prefix <dir> webgpu`.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { ChatModel, ChatSession } from './chat-model.js';

const gpuAt = process.argv.indexOf('--gpu');
const args = process.argv.slice(2).filter((_, i) => gpuAt < 0 || (i + 2 !== gpuAt && i + 2 !== gpuAt + 1));
if (gpuAt > 0) {
  const webgpu = createRequire(join(process.argv[gpuAt + 1], 'x.js'))('webgpu');
  Object.assign(globalThis, webgpu.globals);
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: webgpu.create([]) } });
}
const test = JSON.parse(readFileSync(args[0] ?? 'front-end/chat/chat-selftest.json', 'utf8'));
const site = args[1] ?? 'runs/site';
let t = performance.now();
// On the GPU as the page loads it there: the file in a buffer of its own, let go once uploaded.
const m = ChatModel.fromBytes(readFileSync(join(site, test.model)), { plain: gpuAt > 0 });
if (gpuAt > 0) await m.useGpu();
console.log(`loaded ${test.model} in ${(performance.now() - t).toFixed(0)} ms${m.gpu ? ', on the GPU' : ''}`);
let failed = 0;
const fail = (msg) => {
  failed++;
  console.log(`FAIL ${msg}`);
};

for (const c of test.tokenizer) {
  const ids = m.encode(c.text);
  if (ids.join() !== c.ids.join()) fail(`tokenizer ${JSON.stringify(c.text)}: ${ids} vs ${c.ids}`);
}

const packs = new Map();
const pack = (dir) => {
  if (!packs.has(dir)) packs.set(dir, m.loadPackage(readFileSync(join(site, dir, 'pack.json'), 'utf8'), readFileSync(join(site, dir, 'pack.q4.safetensors'))));
  return packs.get(dir);
};
const maxDiff = (a, b) => a.reduce((d, x, i) => Math.max(d, Math.abs(x - b[i])), 0);
const argmax = (l) => l.reduce((b, x, i) => (x > l[b] ? i : b), 0);
const greedy = async (lora, ids, n) => {
  const s = m.newSeq();
  m.setLora(s, lora);
  const out = [];
  let next = ids;
  for (let i = 0; i < n; i++) {
    const tk = argmax(await m.forward(s, next));
    out.push(tk);
    next = [tk];
  }
  m.freeSeq(s);
  return out;
};

let worst = 0;
for (const [i, c] of test.cases.entries()) {
  const ids = m.prompt(c.chat);
  if (ids.join() !== c.ids.join()) fail(`case ${i + 1}: prompt tokens differ`);
  const s = m.newSeq();
  t = performance.now();
  const logits = await m.forward(s, c.ids);
  const prefill = performance.now() - t;
  m.freeSeq(s);
  const d = maxDiff(logits, c.logits);
  worst = Math.max(worst, d);
  if (argmax(logits) !== argmax(c.logits)) fail(`case ${i + 1}: likeliest token ${argmax(logits)} vs ${argmax(c.logits)}`);
  console.log(`case ${i + 1}: ${c.ids.length} tokens in ${prefill.toFixed(0)} ms (${((1000 * c.ids.length) / prefill).toFixed(1)}/s), largest logit difference ${d.toExponential(2)}`);
  const g = await greedy(null, c.ids, c.greedy.length);
  if (g.join() !== c.greedy.join()) fail(`case ${i + 1}: greedy ${JSON.stringify(m.decode(g))} vs ${JSON.stringify(m.decode(c.greedy))}`);
  for (const p of c.packs) {
    const s = m.newSeq();
    m.setLora(s, pack(p.pack));
    const l = await m.forward(s, c.ids);
    m.freeSeq(s);
    const d = maxDiff(l, p.logits);
    worst = Math.max(worst, d);
    console.log(`  with ${p.pack}: largest logit difference ${d.toExponential(2)}, base vs package ${maxDiff(logits, l).toFixed(2)}`);
    if (argmax(l) !== argmax(p.logits)) fail(`case ${i + 1} with ${p.pack}: likeliest token differs`);
    if (p.greedy) {
      const g = await greedy(pack(p.pack), c.ids, p.greedy.length);
      if (g.join() !== p.greedy.join()) fail(`case ${i + 1} with ${p.pack}: greedy ${JSON.stringify(m.decode(g))} vs ${JSON.stringify(m.decode(p.greedy))}`);
      else console.log(`  greedy with it: ${JSON.stringify(m.decode(g))}`);
    }
  }
}
if (worst > 1e-2) fail(`largest logit difference ${worst}`);

// A hybrid model (Qwen3.5) goes back by loading a state it saved: what it gives then must be exactly what a fresh
// sequence gives.
if (m.hybrid) {
  const ids = test.cases.at(-2).ids;
  const fresh = m.newSeq();
  const want = await m.forward(fresh, ids);
  m.freeSeq(fresh);
  const s = m.newSeq();
  await m.forward(s, ids.slice(0, 10));
  m.checkpoint(s);
  await m.forward(s, ids.slice(10, 30));
  m.checkpoint(s);
  await m.forward(s, [5, 6, 7, 8, 9]);
  for (const n of [33, 5]) {
    const at = m.rewind(s, n);
    const got = await m.forward(s, ids.slice(at));
    // On the CPU exactly; the GPU's sums may group the rows of a step differently.
    if (maxDiff(got, want) > (m.gpu ? 1e-4 : 0)) fail(`going back to ${n} (a state saved at ${at}) changed the logits by ${maxDiff(got, want)}`);
    else console.log(`back to ${n} (from the state at ${at}): logits as a fresh sequence's (largest difference ${maxDiff(got, want).toExponential(1)})`);
  }
  m.freeSeq(s);
}

// Speed of a whole reply, and that a second turn reuses the first's keys and values.
const chat = new ChatSession(m);
const turns = ['Hey, how are you?'];
t = performance.now();
let first = 0;
const reply = await chat.reply(turns, [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: 40, onText: () => (first ||= performance.now() - t) });
const ms = performance.now() - t;
console.log(`reply: ${JSON.stringify(reply)}\n  first token after ${first.toFixed(0)} ms, ${ms.toFixed(0)} ms in all`);
t = performance.now();
const tokens = m.encode(reply).length;
await chat.reply([...turns, reply, 'Tell me a fun fact.'], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: 20 });
console.log(`second turn: ${chat.parts.get('base').ids.length} positions kept, ${(performance.now() - t).toFixed(0)} ms for 20 tokens (first reply was ${tokens} tokens)`);
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
