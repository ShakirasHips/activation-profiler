// Checks voice mode's speech recogniser (voice-tts.js's Stt, voice-wasm/stt.rs) against PyTorch: voice/stt_export.py's
// stt-selftest.json has recorded speech with the tokens greedy decoding gives from the same int8 weights.
//   node front-end/chat/stt-selftest.mjs [runs/voice/web]
import { readFileSync } from 'node:fs';
import { Stt } from './voice-tts.js';

const dir = process.argv[2] ?? 'runs/voice/web';
const t0 = performance.now();
const stt = await Stt.load(readFileSync(`${dir}/stt.bin`));
console.log(`loaded in ${(performance.now() - t0).toFixed(0)} ms`);
const { cases } = JSON.parse(readFileSync(`${dir}/stt-selftest.json`, 'utf8'));
let ok = true;
for (const c of cases) {
  const audio = Float32Array.from(c.audio);
  const t = performance.now();
  const text = stt.hear(audio);
  const ms = performance.now() - t;
  const want = c.ids.filter((id) => id > 2);
  const got = stt.ids();
  const same = got.length === want.length && got.every((id, i) => id === want[i]) && text === c.text;
  ok &&= same;
  console.log(`${(audio.length / 16000).toFixed(1)} s in ${ms.toFixed(0)} ms: ${JSON.stringify(text)} ${same ? 'ok' : `FAILED (PyTorch: ${JSON.stringify(c.text)}; ${got.length} tokens against ${want.length})`}`);
}
process.exit(ok ? 0 : 1);
