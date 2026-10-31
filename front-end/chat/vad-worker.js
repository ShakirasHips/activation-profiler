// The voice detector for voice mode (voice.js): Silero VAD v5 in the page's own WebAssembly (voice-tts.js's Vad,
// voice-wasm/), giving the chance that each 32 ms frame of 16 kHz audio is speech. Each frame goes in with the last
// 64 samples of the one before, and the model's state carries over, as Silero's own wrapper does it. A worker of its
// own, so it keeps up while the voice is busy. It used to run Silero's ONNX file on the ONNX runtime, whose
// WebAssembly took 115-148 MB of a phone's memory for a 2 MB model; this takes about 2 MB, and 0.35 ms a frame.
import { Vad } from './voice-tts.js';

let vad = null;

self.onmessage = async ({ data: m }) => {
  if (m.type === 'init') {
    try {
      const res = await fetch(m.url);
      if (!res.ok) throw new Error(`${res.status}`);
      vad = await Vad.load(await res.arrayBuffer());
      self.postMessage({ type: 'ready' });
    } catch (e) {
      self.postMessage({ type: 'error', message: `the voice detector didn't load: ${e.message ?? e}` });
    }
  } else if (m.type === 'frame') {
    if (!vad) return;
    const chance = vad.frame(m.frame);
    self.postMessage({ type: 'chance', chance, frame: m.frame }, [m.frame.buffer]);
  } else if (m.type === 'reset') {
    vad?.reset();
  }
};
