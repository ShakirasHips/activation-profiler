// The speech recogniser for voice mode (voice.js): Moonshine tiny in the page's own WebAssembly (voice-tts.js's Stt,
// voice-wasm/stt.rs; stt.bin from voice/stt_export.py). On the ONNX runtime (voice-worker.js's `stt` role) it took
// 344 MB of a phone's memory.
// { type: 'init', url } → 'ready' (with download progress); { type: 'hear', id, audio } (16 kHz) → { type: 'heard',
// id, text, ms }.
import { Stt } from './voice-tts.js';

let stt = null;
let queue = Promise.resolve();

async function load(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status}`);
  stt = await Stt.fromResponse(res, (got, total) => self.postMessage({ type: 'progress', got, total }));
}

self.onmessage = ({ data: m }) => {
  if (m.type === 'init') {
    queue = load(m.url).then(
      () => self.postMessage({ type: 'ready' }),
      (e) => self.postMessage({ type: 'error', message: `the speech recogniser didn't load: ${e.message ?? e}` }),
    );
  } else if (m.type === 'hear') {
    queue = queue.then(() => {
      const t = performance.now();
      try {
        self.postMessage({ type: 'heard', id: m.id, text: stt.hear(m.audio), ms: performance.now() - t });
      } catch (e) {
        self.postMessage({ type: 'error', id: m.id, message: e.message ?? String(e) });
      }
    });
  }
};
