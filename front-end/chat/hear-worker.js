// Hearing, for voice mode (voice.js): the voice detector (Silero VAD) and the speech recogniser (Moonshine tiny) in
// one worker and one instance of the voice's WebAssembly (voice-tts.js's Stt and Vad; threaded where the page is
// cross-origin isolated), so voice mode pays for one worker and one module, not two. Frames wait while a question is
// being transcribed (tens of milliseconds), which doesn't matter: nobody talks over a question they just finished.
// { type: 'init', vad, stt } (the files' addresses) → 'ready' (with download progress);
// { type: 'frame', frame } (512 samples at 16 kHz) → { type: 'chance', chance, frame }; { type: 'reset' };
// { type: 'hear', id, audio } (16 kHz) → { type: 'heard', id, text, ms }.
import { Stt, Vad } from './voice-tts.js';

let stt = null, vad = null, ready = null;

async function load(m) {
  const res = await fetch(m.stt);
  if (!res.ok) throw new Error(`${res.status}`);
  stt = await Stt.fromResponse(res, (got, total) => self.postMessage({ type: 'progress', got, total }));
  const v = await fetch(m.vad);
  if (!v.ok) throw new Error(`${v.status}`);
  vad = Vad.within(stt.x, await v.arrayBuffer());
}

self.onmessage = async ({ data: m }) => {
  if (m.type === 'init') {
    ready = load(m).then(
      () => self.postMessage({ type: 'ready' }),
      (e) => self.postMessage({ type: 'error', message: `speech recognition didn't load: ${e.message ?? e}` }),
    );
    return;
  }
  await ready;
  if (m.type === 'frame') {
    if (!vad) return;
    self.postMessage({ type: 'chance', chance: vad.frame(m.frame), frame: m.frame }, [m.frame.buffer]);
  } else if (m.type === 'reset') {
    vad?.reset();
  } else if (m.type === 'hear') {
    const t = performance.now();
    try {
      self.postMessage({ type: 'heard', id: m.id, text: stt.hear(m.audio), ms: performance.now() - t });
    } catch (e) {
      self.postMessage({ type: 'error', id: m.id, message: e.message ?? String(e) });
    }
  }
};
