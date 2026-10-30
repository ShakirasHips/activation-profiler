// The microphone for voice mode (voice.js), in the audio thread: its sound at the context's rate brought down to
// 16 kHz (each output sample the mean of the input samples it covers, which also filters out what 16 kHz can't
// hold) and posted to the page in frames of 512 samples, 32 ms each.
const OUT_RATE = 16000, FRAME = 512;

class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / OUT_RATE; // input samples an output sample
    this.pos = 0; // how far into the current output sample, in input samples
    this.sum = 0;
    this.frame = new Float32Array(FRAME);
    this.n = 0;
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    for (let i = 0; i < input.length; i++) {
      this.sum += input[i];
      if (++this.pos < this.step) continue;
      this.frame[this.n++] = this.sum / this.pos;
      this.pos -= this.step;
      this.sum = 0;
      if (this.n === FRAME) {
        this.port.postMessage(this.frame, [this.frame.buffer]);
        this.frame = new Float32Array(FRAME);
        this.n = 0;
      }
    }
    return true;
  }
}

registerProcessor('mic', Mic);
