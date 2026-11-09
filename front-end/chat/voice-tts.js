// The student voice (voice/student.py, distilled from Kokoro-82M) on the device: text to phonemes (g2p.js), then
// voice-wasm/ (Rust, WebAssembly SIMD) from phonemes to 24 kHz audio. voice.bin is voice/export.py's. The same module
// runs voice mode's speech detector (Vad, Silero VAD v5 from voice/vad_export.py's vad.bin) and speech recogniser (Stt,
// Moonshine tiny from voice/stt_export.py's stt.bin).
import { VOICE_WASM } from './voice-wasm.js';
import { VOICE_WASM_MT } from './voice-wasm-mt.js';

const b64 = (s) => (typeof atob === 'function' ? Uint8Array.from(atob(s), (c) => c.charCodeAt(0)) : Buffer.from(s, 'base64'));

export const RATE = 24000;

/**
 * The module with helper threads (chat-thread.js), where the page is cross-origin isolated: the threaded build on one
 * shared memory, every instance sharing the matrix products and attention heads (voice-wasm's pool); at most `most`
 * of them, leaving `spare` cores for everything else. Else the single-threaded build. Answers its exports (with
 * `memory`) and `helpers`.
 */
async function instantiate({ most = 0, spare = 2 } = {}) {
  const ok = globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined' && typeof Worker !== 'undefined';
  const helpers = ok ? Math.max(0, Math.min(most, (globalThis.navigator?.hardwareConcurrency ?? 1) - spare)) : 0;
  if (helpers > 0) {
    const started = [];
    try {
      const module = await WebAssembly.compile(b64(VOICE_WASM_MT));
      const memory = new WebAssembly.Memory({ initial: 17, maximum: 32768, shared: true });
      const { exports } = await WebAssembly.instantiate(module, { env: { memory } });
      const x = Object.assign({}, exports, { memory });
      const STACK = 1 << 20;
      await Promise.all(Array.from({ length: helpers }, () => {
        const w = new Worker(new URL('./chat-thread.js', import.meta.url), { type: 'module' });
        started.push(w);
        const stack = x.alloc(STACK) + STACK;
        return new Promise((resolve, reject) => {
          w.onmessage = ({ data }) => (data === 'ready' ? resolve() : reject(new Error(data)));
          w.onerror = (e) => reject(new Error(e.message || 'a helper thread failed to start'));
          w.postMessage({ module, memory, stack });
        });
      }));
      x.set_helpers(helpers);
      return { x, helpers };
    } catch (e) {
      started.forEach((w) => w.terminate());
      console.warn(`the speech recogniser runs on one thread: ${e.message ?? e}`);
    }
  }
  const { instance } = await WebAssembly.instantiate(b64(VOICE_WASM), {});
  return { x: instance.exports, helpers: 0 };
}

export class VoiceModel {
  /** voice.bin's bytes (an ArrayBuffer or Uint8Array); with `threads`, helper threads where it can have them. */
  static async load(bytes, { threads = false } = {}) {
    const m = new VoiceModel();
    // It speaks while the chat model may still be writing on the CPU, so it takes fewer cores than the recogniser.
    ({ x: m.x, helpers: m.helpers } = await instantiate(threads ? { most: 2, spare: 4 } : {}));
    const b = new Uint8Array(bytes);
    const at = m.x.alloc(b.length);
    new Uint8Array(m.x.memory.buffer, at, b.length).set(b);
    const err = m.x.init(at, b.length);
    // The file stays: the weights are read where they are in it (voice-wasm's Reader::mat).
    if (err) throw new Error(`voice.bin isn't a student voice (${err})`);
    m.positions = m.x.positions();
    return m;
  }

  /** Audio for phoneme ids (with the opening and closing 0), as a Float32Array; `speed` over 1 is faster, and
   *  `range` over 1 moves the pitch more than predicted (livelier). */
  speak(ids, speed = 1, range = 1) {
    if (ids.length > this.positions) throw new Error(`at most ${this.positions} phonemes at once`);
    // The address first: making room can grow the memory, which detaches a buffer read before it.
    const at = this.x.input(ids.length);
    new Uint32Array(this.x.memory.buffer, at, ids.length).set(ids);
    const n = this.x.speak(ids.length, speed, range);
    return new Float32Array(this.x.memory.buffer, this.x.audio(), n).slice();
  }

  /** The last speak()'s duration outputs, log(1 + frames) a phoneme. */
  logdur(n) {
    return new Float32Array(this.x.memory.buffer, this.x.logdur(), n).slice();
  }
}

/** Silero VAD v5 (vad.bin): the chance each 32 ms frame of 16 kHz audio is speech, its state carried over. */
export class Vad {
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(b64(VOICE_WASM), {});
    return Vad.within(instance.exports, bytes);
  }

  /** In a module already loaded (`x`, its exports: the recogniser's, so hearing takes one instance). */
  static within(x, bytes) {
    const v = new Vad();
    v.x = x;
    const b = new Uint8Array(bytes);
    const at = v.x.alloc(b.length);
    new Uint8Array(v.x.memory.buffer, at, b.length).set(b);
    const err = v.x.vad_init(at, b.length);
    v.x.free(at, b.length);
    if (err) throw new Error(`vad.bin isn't a speech detector (${err})`);
    v.context = new Float32Array(64);
    return v;
  }

  /** The chance that `frame` (512 samples at 16 kHz) is speech, read after the last 64 samples of the one before. */
  frame(frame) {
    const at = this.x.vad_input();
    const x = new Float32Array(this.x.memory.buffer, at, 576);
    x.set(this.context);
    x.set(frame, 64);
    this.context = frame.slice(-64);
    return this.x.vad_frame();
  }

  reset() {
    this.context = new Float32Array(64);
    this.x.vad_reset();
  }
}

/** Moonshine tiny (stt.bin): 16 kHz audio to text, greedy, as transformers.js decodes it. */
export class Stt {
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(b64(VOICE_WASM), {});
    const s = new Stt();
    s.x = instance.exports;
    const b = new Uint8Array(bytes);
    const at = s.x.alloc(b.length);
    new Uint8Array(s.x.memory.buffer, at, b.length).set(b);
    const err = s.x.stt_init(at, b.length);
    // The file stays: the weights are read where they are in it (voice-wasm's Reader::mat).
    if (err) throw new Error(`stt.bin isn't a speech recogniser (${err})`);
    return s;
  }

  /** From a fetch Response, streamed straight into the module's memory (a phone's tab can't spare a copy of
   *  the file on the side), calling `onProgress(got, total)`; with helper threads where it can have them. */
  static async fromResponse(res, onProgress = () => {}) {
    const total = +res.headers.get('content-length') || 0;
    if (!total || res.headers.get('content-encoding')) return Stt.load(await res.arrayBuffer());
    const s = new Stt();
    // It runs while the chat model waits for it, so it can take the cores the chat model's helpers use.
    ({ x: s.x, helpers: s.helpers } = await instantiate({ most: 3, spare: 2 }));
    const at = s.x.alloc(total);
    const reader = res.body.getReader();
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > total) throw new Error('stt.bin is longer than the server said');
      new Uint8Array(s.x.memory.buffer, at + got, value.length).set(value);
      got += value.length;
      onProgress(got, total);
    }
    const err = got === total ? s.x.stt_init(at, total) : 1;
    // The file stays: the weights are read where they are in it (voice-wasm's Reader::mat).
    if (err) throw new Error(`stt.bin isn't a speech recogniser (${err})`);
    return s;
  }

  /** The text of `audio` (16 kHz); at most `maxTokens` tokens, about six a second of speech by default. */
  hear(audio, maxTokens = Math.ceil((audio.length / 16000) * 6.5) + 4) {
    const at = this.x.stt_input(audio.length);
    new Float32Array(this.x.memory.buffer, at, audio.length).set(audio);
    const n = this.x.stt_run(maxTokens);
    // A copy: TextDecoder won't read a view of shared memory (the threaded build).
    return new TextDecoder().decode(new Uint8Array(this.x.memory.buffer, this.x.stt_text(), n).slice()).trim();
  }

  /** The last hear()'s token ids. */
  ids() {
    return Array.from(new Uint32Array(this.x.memory.buffer, this.x.stt_ids(), this.x.stt_count()));
  }
}
