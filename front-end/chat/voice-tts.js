// The student voice (voice/student.py, distilled from Kokoro-82M) on the device: text to phonemes (g2p.js), then
// voice-wasm/ (Rust, WebAssembly SIMD) from phonemes to 24 kHz audio. voice.bin is voice/export.py's. The same module
// runs voice mode's speech detector (Vad, Silero VAD v5 from voice/vad_export.py's vad.bin) and speech recogniser (Stt,
// Moonshine tiny from voice/stt_export.py's stt.bin).
import { VOICE_WASM } from './voice-wasm.js';

const b64 = (s) => (typeof atob === 'function' ? Uint8Array.from(atob(s), (c) => c.charCodeAt(0)) : Buffer.from(s, 'base64'));

export const RATE = 24000;

export class VoiceModel {
  /** voice.bin's bytes (an ArrayBuffer or Uint8Array). */
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(b64(VOICE_WASM), {});
    const m = new VoiceModel();
    m.x = instance.exports;
    const b = new Uint8Array(bytes);
    const at = m.x.alloc(b.length);
    new Uint8Array(m.x.memory.buffer, at, b.length).set(b);
    const err = m.x.init(at, b.length);
    m.x.free(at, b.length);
    if (err) throw new Error(`voice.bin isn't a student voice (${err})`);
    m.positions = m.x.positions();
    return m;
  }

  /** Audio for phoneme ids (with the opening and closing 0), as a Float32Array; `speed` over 1 is faster. */
  speak(ids, speed = 1) {
    if (ids.length > this.positions) throw new Error(`at most ${this.positions} phonemes at once`);
    new Uint32Array(this.x.memory.buffer, this.x.input(ids.length), ids.length).set(ids);
    const n = this.x.speak(ids.length, speed);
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
    const v = new Vad();
    v.x = instance.exports;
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
    const x = new Float32Array(this.x.memory.buffer, this.x.vad_input(), 576);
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
    s.x.free(at, b.length);
    if (err) throw new Error(`stt.bin isn't a speech recogniser (${err})`);
    return s;
  }

  /** From a fetch Response, streamed straight into the module's memory (a phone's tab can't spare a copy of
   *  the file on the side), calling `onProgress(got, total)`. */
  static async fromResponse(res, onProgress = () => {}) {
    const total = +res.headers.get('content-length') || 0;
    if (!total || res.headers.get('content-encoding')) return Stt.load(await res.arrayBuffer());
    const { instance } = await WebAssembly.instantiate(b64(VOICE_WASM), {});
    const s = new Stt();
    s.x = instance.exports;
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
    s.x.free(at, total);
    if (err) throw new Error(`stt.bin isn't a speech recogniser (${err})`);
    return s;
  }

  /** The text of `audio` (16 kHz); at most `maxTokens` tokens, about six a second of speech by default. */
  hear(audio, maxTokens = Math.ceil((audio.length / 16000) * 6.5) + 4) {
    new Float32Array(this.x.memory.buffer, this.x.stt_input(audio.length), audio.length).set(audio);
    const n = this.x.stt_run(maxTokens);
    return new TextDecoder().decode(new Uint8Array(this.x.memory.buffer, this.x.stt_text(), n)).trim();
  }

  /** The last hear()'s token ids. */
  ids() {
    return Array.from(new Uint32Array(this.x.memory.buffer, this.x.stt_ids(), this.x.stt_count()));
  }
}
