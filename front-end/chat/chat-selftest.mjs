// Checks the browser chat's model (chat-model.js) against the Rust model on the cases `activation-profiler
// chat-export` wrote: the tokenizer, the prompt's tokens, the last position's logits without a package and with
// each package, and a few greedy tokens. Also times it. Run from the repository:
//
//   node front-end/chat/chat-selftest.mjs [front-end/chat/chat-selftest-qwen3.5-0.8b.json] [runs/site] [--gpu <node_modules>]
//
// For Qwen3.5, which Rust doesn't run, the cases' logits come from PyTorch (scripts/qwen35_reference.py):
//
//   node front-end/chat/chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json runs/site-q35
//
// With --gpu, the model runs on the GPU (chat-gpu.js) with WebGPU from Dawn's Node package, installed there with
// `npm install --prefix <dir> webgpu`. With --mtp <file> (scripts/mtp_export.py's), greedy replies drafting with the
// MTP head must be the same as without it, token for token (on the CPU or the GPU). On the CPU it runs the module a page would (the relaxed-SIMD build where Node
// has it, as Node 22 and later do; --plain for the other), and a hybrid model there, whose 4-bit products then take
// their inputs at 8 bits, is checked against the cases' `logits8` and `greedy8` (qwen35_reference.py inputs8).
import { readFileSync, openSync, fstatSync, readSync, closeSync, createReadStream } from 'node:fs';
import { Readable } from 'node:stream';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { ChatModel, ChatSession } from './chat-model.js';

const gpuAt = process.argv.indexOf('--gpu');
const plainCpu = process.argv.includes('--plain');
// --stream: the file streamed to the GPU as the page does it (ChatModel.loadToGpu), through a Response of it; without
// --gpu, the GPU is refused and the pieces go on into the CPU module (the same path's fallback).
const stream = process.argv.includes('--stream');
// --inputs8 on|off: the GPU's 4-bit products with their inputs at 8 bits or as floats, not as ChatGpu.tune chooses.
const i8At = process.argv.indexOf('--inputs8');
if (i8At > 0) (await import('./chat-gpu.js')).ChatGpu.inputs8 = process.argv[i8At + 1] === 'on';
const mtpAt = process.argv.indexOf('--mtp');
const skip = new Set([gpuAt, gpuAt + 1, mtpAt, mtpAt + 1, i8At, i8At + 1].filter((i) => i > 0));
const args = process.argv.slice(2).filter((a, i) => a !== '--plain' && a !== '--stream' && !skip.has(i + 2));
if (gpuAt > 0) {
  const webgpu = createRequire(join(process.argv[gpuAt + 1], 'x.js'))('webgpu');
  Object.assign(globalThis, webgpu.globals);
  // ADAPTER=<name>: another of Dawn's adapters (ADAPTER=RADV: the Radeon in a Ryzen beside the RTX 4090).
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: webgpu.create(process.env.ADAPTER ? [`adapter=${process.env.ADAPTER}`] : []) } });
}
const test = JSON.parse(readFileSync(args[0] ?? 'front-end/chat/chat-selftest-qwen3.5-0.8b.json', 'utf8'));
const site = args[1] ?? 'runs/site';
let t = performance.now();
// On the GPU as the page loads it there: the file in a buffer of its own, let go once uploaded. Read in pieces:
// readFileSync refuses a file over 2 GiB (the 4B's is 2.25 GB).
const bytes = readWhole(join(site, test.model));
function readWhole(path) {
  const fd = openSync(path, 'r');
  const size = fstatSync(fd).size;
  const out = new Uint8Array(size);
  for (let at = 0; at < size; ) at += readSync(fd, out, at, Math.min(1 << 30, size - at), at);
  closeSync(fd);
  return out;
}
const mtpFile = mtpAt > 0 ? readFileSync(process.argv[mtpAt + 1]) : null;
const asResponse = async (p) => new Response(Readable.toWeb(createReadStream(p)), { headers: { 'content-length': String(fstatSync(openSync(p, 'r')).size) } });
const m = stream ? await ChatModel.load(join(site, test.model), { toGpu: true, fetchFn: asResponse, mtpBytes: mtpFile?.byteLength ?? 0 })
  : gpuAt > 0 ? ChatModel.fromBytes(bytes, { plain: true, mtpBytes: mtpFile?.byteLength ?? 0 }) : await ChatModel.fromBytesCpu(bytes, { relaxed: !plainCpu });
if (stream) console.log(`streamed: ${m.gpu ? 'on the GPU' : `the GPU refused it (${m.gpuError}), so on the CPU`}`);
if (gpuAt > 0) await m.useGpu();
// The cases' logits and greedy tokens for what this model computes.
const in8 = m.inputs8;
const want = (c) => ({ logits: in8 ? c.logits8 : c.logits, greedy: in8 ? c.greedy8 : c.greedy });
if (in8 && !test.cases[0].logits8) throw new Error('the cases have no logits8: qwen35_reference.py inputs8 writes them');
console.log(`loaded ${test.model} in ${(performance.now() - t).toFixed(0)} ms${m.gpu ? `, on the GPU${in8 ? ', inputs at 8 bits (dot4I8Packed)' : ''}${m.gpu.tuned ? ` (a step ${m.gpu.tuned.q8.toFixed(2)} ms that way, ${m.gpu.tuned.float.toFixed(2)} with floats)` : ''}` : in8 ? ', inputs at 8 bits (relaxed SIMD)' : m.relaxedModule ? ' (relaxed-SIMD build)' : ''}`);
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
const logSoftmax = (l) => {
  let m = -Infinity;
  for (const x of l) m = Math.max(m, x);
  let s = 0;
  for (const x of l) s += Math.exp(x - m);
  const z = m + Math.log(s);
  return Array.from(l, (x) => x - z);
};
// KL of the distribution of logits `b` from that of `a`.
const kl = (a, b) => {
  const p = logSoftmax(a), q = logSoftmax(b);
  return p.reduce((d, x, i) => d + Math.exp(x) * (x - q[i]), 0);
};
// With 8-bit inputs a product's rounding flips with the smallest difference before it (the keys and values are
// halves, sums go in another order), and each flip is as large as the rounding itself, so logits move by up to 0.5
// and are judged by KL (PyTorch's 8-bit inputs are 1e-3 from its 16-bit ones) besides the likeliest and greedy tokens.
const KL_8 = 1e-2;
const argmax = (l) => l.reduce((b, x, i) => (x > l[b] ? i : b), 0);
const greedy = async (lora, ids, n, want = null) => {
  const s = m.newSeq();
  m.setLora(s, lora);
  const out = [];
  let next = ids;
  // With `want`, each step's margin of the token written over the one wanted (sameGreedy).
  out.margins = [];
  for (let i = 0; i < n; i++) {
    const l = await m.forward(s, next);
    const tk = argmax(l);
    out.push(tk);
    if (want) out.margins.push(l[tk] - l[want[i]]);
    next = [want ? want[i] : tk];
  }
  m.freeSeq(s);
  return out;
};
// Whether greedy tokens `g` are the reference's `w`: exactly, or (inputs at 8 bits, `slack` > 0) the same up to a
// step where the reference's token is within `slack` of the likeliest (a near tie, which one rounding flip of an
// 8-bit input decides: each moves a logit by about as much as the rounding). Read on the reference's tokens, so a
// step after one that differs is judged as the reference wrote it. Returns null, or what differs.
const sameGreedy = (g, w, slack) => {
  for (let i = 0; i < w.length; i++) {
    if (g[i] === w[i]) continue;
    if (slack > 0 && g.margins[i] <= slack) {
      nearTies.push(`step ${i + 1} (${JSON.stringify(m.decode([g[i]]))} for ${JSON.stringify(m.decode([w[i]]))}, ${g.margins[i].toFixed(3)} apart)`);
      continue;
    }
    return `step ${i + 1}: ${JSON.stringify(m.decode([g[i]]))} ahead of ${JSON.stringify(m.decode([w[i]]))} by ${g.margins[i]?.toFixed(3) ?? '?'}`;
  }
  return null;
};
const nearTies = [];

let worst = 0;
for (const [i, c] of test.cases.entries()) {
  const ids = m.prompt(c.chat);
  if (ids.join() !== c.ids.join()) fail(`case ${i + 1}: prompt tokens differ`);
  const s = m.newSeq();
  t = performance.now();
  const logits = await m.forward(s, c.ids);
  const prefill = performance.now() - t;
  m.freeSeq(s);
  const w = want(c);
  const d = maxDiff(logits, w.logits);
  if (in8) {
    const k = kl(w.logits, logits);
    if (k > KL_8) fail(`case ${i + 1}: KL ${k} from PyTorch's 8-bit inputs`);
    console.log(`case ${i + 1}: KL ${k.toExponential(2)} from PyTorch with 8-bit inputs`);
  } else worst = Math.max(worst, d);
  if (argmax(logits) !== argmax(w.logits)) {
    // With 8-bit inputs, a near tie as for greedy below (the reference's likeliest within the slack of ours).
    const apart = logits[argmax(logits)] - logits[argmax(w.logits)];
    if (in8 && apart <= Math.max(0.5, 1.5 * d)) nearTies.push(`case ${i + 1}'s first token (${JSON.stringify(m.decode([argmax(logits)]))} for ${JSON.stringify(m.decode([argmax(w.logits)]))}, ${apart.toFixed(3)} apart)`);
    else fail(`case ${i + 1}: likeliest token ${argmax(logits)} vs ${argmax(w.logits)}`);
  }
  console.log(`case ${i + 1}: ${c.ids.length} tokens in ${prefill.toFixed(0)} ms (${((1000 * c.ids.length) / prefill).toFixed(1)}/s), largest logit difference ${d.toExponential(2)}`);
  const g = await greedy(null, c.ids, w.greedy.length, w.greedy);
  const off = sameGreedy(g, w.greedy, in8 ? Math.max(0.5, 1.5 * d) : 0);
  if (off) fail(`case ${i + 1}: greedy differs at ${off}`);
  for (const p0 of c.packs) {
    if (in8 && !p0.logits8) {
      console.log(`  with ${p0.pack}: not checked (no logits8 for 8-bit inputs)`);
      continue;
    }
    const p = in8 ? { ...p0, logits: p0.logits8, greedy: p0.greedy8 } : p0;
    const s = m.newSeq();
    m.setLora(s, pack(p.pack));
    const l = await m.forward(s, c.ids);
    m.freeSeq(s);
    const d = maxDiff(l, p.logits);
    if (in8) {
      const k = kl(p.logits, l);
      if (k > KL_8) fail(`case ${i + 1} with ${p.pack}: KL ${k} from PyTorch's 8-bit inputs`);
    } else worst = Math.max(worst, d);
    console.log(`  with ${p.pack}: largest logit difference ${d.toExponential(2)}, base vs package ${maxDiff(logits, l).toFixed(2)}`);
    if (argmax(l) !== argmax(p.logits)) fail(`case ${i + 1} with ${p.pack}: likeliest token differs`);
    if (p.greedy) {
      const g = await greedy(pack(p.pack), c.ids, p.greedy.length, p.greedy);
      const off = sameGreedy(g, p.greedy, in8 ? Math.max(0.5, 1.5 * d) : 0);
      if (off) fail(`case ${i + 1} with ${p.pack}: greedy differs at ${off}`);
      else console.log(`  greedy with it: ${JSON.stringify(m.decode(g))}`);
    }
  }
}
if (worst > 1e-2) fail(`largest logit difference ${worst}`);
if (nearTies.length) console.log(`greedy at near ties (inputs at 8 bits): ${nearTies.join('; ')}`);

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

// Drafting with the MTP head changes how a reply is run, never what it says: greedy replies the same token for token.
if (mtpAt > 0) {
  if (!m.loadMtp(mtpFile)) fail('the MTP head did not load');
  for (const q of ['Write a short story about a lighthouse keeper.', 'Make a counter page with a button, in HTML and JavaScript.']) {
    const text = {};
    let kept = '';
    for (const speculate of [false, true]) {
      const c = new ChatSession(m);
      c.speculate = speculate;
      text[speculate] = await c.reply([q], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: 60 });
      if (speculate) kept = `${c.accepted}/${c.drafted}`;
      c.close();
    }
    if (text.true !== text.false) fail(`drafting changed a greedy reply: ${JSON.stringify(text.false)} vs ${JSON.stringify(text.true)}`);
    else console.log(`drafting: the same greedy reply, ${kept} guesses kept`);
  }
}
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
