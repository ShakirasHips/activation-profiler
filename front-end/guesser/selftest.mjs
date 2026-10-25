// Checks guesser.js against the Rust implementation, with the cases `activation-profiler web-export` wrote to
// selftest.json: the tokenizer, the model's logits, and whole suggestions. Run: node front-end/guesser/selftest.mjs
// With --gpu <node_modules>, the model runs on the GPU (guesser-gpu.js) with WebGPU from Dawn's Node package,
// installed there with `npm install --prefix <dir> webgpu`.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { Guesser, splitTyped } from './guesser.js';
import { Trigram } from './trigram.js';

const gpuAt = process.argv.indexOf('--gpu');
if (gpuAt > 0) {
  const webgpu = createRequire(join(process.argv[gpuAt + 1], 'x.js'))('webgpu');
  Object.assign(globalThis, webgpu.globals);
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: webgpu.create([]) } });
}

const dir = new URL('.', import.meta.url);
const file = readFileSync(new URL('guesser.bin', dir));
let t0 = performance.now();
const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.length);
let failed = 0;
const g = new Guesser(buffer);
if (gpuAt > 0) {
  await g.useGpu();
  if (!g.gpu) {
    console.log(`No GPU: ${g.gpuError}`);
    failed++;
  }
}
console.log(`Loaded ${(g.bytes / 1e6).toFixed(2)} MB in ${(performance.now() - t0).toFixed(0)} ms, ${g.simd ? 'with' : 'WITHOUT'} WebAssembly SIMD${g.gpu ? ', on the GPU' : ''}`);
if (!g.simd) failed++;
const test = JSON.parse(readFileSync(new URL('selftest.json', dir), 'utf8'));

let tokBad = 0;
for (const c of test.tokenizer) {
  const got = g.tok.teacherIds(c.text);
  if (got.join() !== c.ids.join()) {
    if (tokBad++ < 5) console.log(`tokenizer: ${JSON.stringify(c.text.slice(0, 80))}\n  want ${c.ids.slice(0, 20)}\n  got  ${got.slice(0, 20)}`);
  }
}
console.log(`Tokenizer: ${test.tokenizer.length - tokBad}/${test.tokenizer.length} texts match`);
failed += tokBad;

let worst = 0;
t0 = performance.now();
for (const c of test.logits) {
  const got = await g.logitsFor(c.ids);
  for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i] - c.logits[i]));
}
const per = (performance.now() - t0) / test.logits.reduce((a, c) => a + c.ids.length, 0);
console.log(`Logits: largest difference ${worst.toExponential(2)} over ${test.logits.length} contexts (${per.toFixed(2)} ms/token reading a context)`);
if (worst > 1e-3) failed++;

let same = 0, top1 = 0;
const times = [];
for (const c of test.typed) {
  g.reset();
  const { words, ms } = await g.suggest(c.text);
  times.push(ms);
  if (words.join('|') === c.words.join('|')) same++;
  else console.log(`suggest ${JSON.stringify(c.text.slice(-40))} [${splitTyped(c.text)[1]}]: want ${c.words} got ${words}`);
  if (words[0] === c.words[0]) top1++;
}
console.log(`Suggestions: ${same}/${test.typed.length} identical (${top1} with the same first word); ${median(times).toFixed(0)} ms median from scratch`);
if (same < test.typed.length * 0.95) failed++;

// Writing at zero temperature takes the likeliest token each time, as the Rust model does.
let greedySame = 0;
for (const c of test.greedy) {
  const seq = g.model.newSeq();
  const [logits] = await g.model.forward(c.ids, c.ids.map(() => seq), [c.ids.length - 1]);
  const { ids } = await g.write(seq, logits, c.out.length, 0, 0.05);
  seq.free();
  if (ids.join() === c.out.join()) greedySame++;
  else console.log(`greedy: want ${c.out}\n        got  ${ids}`);
}
console.log(`Writing: ${greedySame}/${test.greedy.length} greedy continuations identical`);
if (greedySame < test.greedy.length) failed++;

// Heat: hot suggestions differ from cold ones somewhere, and continuing writes about the words asked for.
let differ = 0;
for (const c of test.typed.slice(0, 30)) {
  g.reset();
  const cold = (await g.suggest(c.text, { temperature: 0.5 })).words.join('|');
  g.reset();
  differ += cold !== (await g.suggest(c.text, { temperature: 2 })).words.join('|');
}
g.reset();
const t = test.typed[0].text;
const samples = [];
for (const temperature of [0.2, 1, 1.8]) samples.push(await g.continueText(t, { temperature, words: 8 }));
for (const [i, s] of samples.entries()) console.log(`continue at ${[0.2, 1, 1.8][i]}: ${JSON.stringify(s.text)} (${s.ms.toFixed(0)} ms)`);
const counts = samples.map((s) => s.text.trim().split(/\s+/).length);
console.log(`Heat: hot and cold suggestions differ for ${differ}/30 texts; continuations of ${counts} words`);
if (!differ || counts.some((n) => n < 1 || n > 9)) failed++;

// The trigram gives the Rust model's next words.
const tf = readFileSync(new URL('trigram.bin', dir));
const tri = new Trigram(tf.buffer.slice(tf.byteOffset, tf.byteOffset + tf.length));
let triSame = 0;
for (const c of test.trigram) {
  const got = tri.suggest(c.text).words;
  if (got.join('|') === c.words.join('|')) triSame++;
  else console.log(`trigram ${JSON.stringify(c.text.slice(-40))}: want ${c.words} got ${got}`);
}
const done = tri.suggest('I went to the sh').words;
console.log(`Trigram: ${triSame}/${test.trigram.length} identical (${(tri.bytes / 1e6).toFixed(2)} MB); completes "the sh" with ${done}`);
if (triSame < test.trigram.length || !done.every((w) => w.startsWith('sh'))) failed++;

// The plain JavaScript fallback gives the same.
const plain = new Guesser(buffer, { simd: false });
let plainSame = 0;
for (const c of test.typed.slice(0, 10)) {
  plain.reset();
  plainSame += (await plain.suggest(c.text)).words.join('|') === c.words.join('|');
}
console.log(`Without SIMD: ${plainSame}/10 suggestions identical`);
if (plainSame < 10) failed++;

// Typing one character at a time, as the page does: only new tokens run.
g.reset();
const text = test.typed.reduce((a, c) => (c.text.length > a.length ? c.text : a), '').slice(-500);
const steps = [];
for (let i = 200; i < text.length; i++) steps.push((await g.suggest(text.slice(0, i))).ms);
console.log(`Typing: ${median(steps).toFixed(0)} ms median per keystroke, ${Math.max(...steps).toFixed(0)} ms worst, over ${steps.length} keystrokes`);

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}
process.exit(failed ? 1 : 0);
