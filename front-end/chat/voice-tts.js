// The student voice (voice/student.py, distilled from Kokoro-82M) on the device: text to phonemes (g2p.js), then
// voice-wasm/ (Rust, WebAssembly SIMD) from phonemes to 24 kHz audio. voice.bin is voice/export.py's.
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
