// Checks the student voice's runner (voice-tts.js, voice-wasm/) against PyTorch: voice/export.py's selftest.json has
// phoneme ids with the durations' outputs and the audio the exported student makes from them.
//   node front-end/chat/voice-selftest.mjs [runs/voice/web]
import { readFileSync } from 'node:fs';
import { VoiceModel, RATE } from './voice-tts.js';

const dir = process.argv[2] ?? 'runs/voice/web';
const model = await VoiceModel.load(readFileSync(`${dir}/voice.bin`));
const { cases } = JSON.parse(readFileSync(`${dir}/selftest.json`, 'utf8'));
let ok = true;
for (const [i, c] of cases.entries()) {
  const t0 = performance.now();
  const audio = model.speak(c.ids);
  const ms = performance.now() - t0;
  const ld = model.logdur(c.ids.length);
  const durErr = Math.max(...c.logdur.map((v, k) => Math.abs(v - ld[k])));
  let sig = 0, noise = 0;
  const n = Math.min(audio.length, c.audio.length);
  for (let k = 0; k < n; k++) {
    sig += c.audio[k] ** 2;
    noise += (c.audio[k] - audio[k]) ** 2;
  }
  const snr = 10 * Math.log10(sig / noise);
  const good = audio.length === c.audio.length && durErr < 1e-3 && snr > 40;
  ok &&= good;
  console.log(`case ${i}: ${c.ids.length} phonemes, ${(audio.length / RATE).toFixed(2)} s (PyTorch ${(c.audio.length / RATE).toFixed(2)} s), ` +
    `largest duration difference ${durErr.toExponential(1)}, SNR against PyTorch ${snr.toFixed(1)} dB, ${ms.toFixed(0)} ms ` +
    `(${(audio.length / RATE / (ms / 1000)).toFixed(1)}x real time) ${good ? 'ok' : 'FAILED'}`);
}
process.exit(ok ? 0 : 1);
