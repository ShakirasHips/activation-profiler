// Checks voice mode's speech detector (voice-tts.js's Vad, voice-wasm/) against onnxruntime running Silero's own ONNX
// file: voice/vad_export.py's vad-selftest.json has frames of recorded speech and onnxruntime's chance for each.
//   node front-end/chat/vad-selftest.mjs [runs/voice/web]
import { readFileSync } from 'node:fs';
import { Vad } from './voice-tts.js';

const dir = process.argv[2] ?? 'runs/voice/web';
const vad = await Vad.load(readFileSync(`${dir}/vad.bin`));
const { frames, probs } = JSON.parse(readFileSync(`${dir}/vad-selftest.json`, 'utf8'));
let worst = 0, agree = 0;
const t = performance.now();
frames.forEach((f, i) => {
  const p = vad.frame(Float32Array.from(f));
  worst = Math.max(worst, Math.abs(p - probs[i]));
  agree += (p > 0.5) === (probs[i] > 0.5);
});
const ms = (performance.now() - t) / frames.length;
console.log(`${frames.length} frames: largest difference from onnxruntime ${worst.toExponential(2)}, same speech/not-speech call on ${agree}, ${ms.toFixed(3)} ms a frame (32 ms of audio)`);
process.exit(worst < 1e-3 && agree === frames.length ? 0 : 1);
