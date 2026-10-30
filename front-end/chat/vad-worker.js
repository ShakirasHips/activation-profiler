// The voice detector for voice mode (voice.js): Silero VAD on the ONNX runtime, giving the chance that each 32 ms
// frame of 16 kHz audio is speech. Each frame goes in with the last 64 samples of the one before, and the model's
// state carries over, as Silero's own wrapper does it. A worker of its own, so it keeps up while the other models
// are busy. The runtime's WebAssembly is the same file transformers.js uses, so it is downloaded once.
import * as ort from '../node_modules/onnxruntime-web/dist/ort.bundle.min.mjs';

ort.env.wasm.wasmPaths = {
  mjs: new URL('../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.mjs', import.meta.url).href,
  wasm: new URL('../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.wasm', import.meta.url).href,
};
ort.env.wasm.numThreads = 1;

const FRAME = 512, CONTEXT = 64;
let session = null, state = null, context = new Float32Array(CONTEXT);
const rate = new ort.Tensor('int64', BigInt64Array.from([16000n]), []);
// Frames are scored one at a time, in order.
let queue = Promise.resolve();

function reset() {
  state = new ort.Tensor('float32', new Float32Array(2 * 128), [2, 1, 128]);
  context = new Float32Array(CONTEXT);
}

async function score(frame) {
  const input = new Float32Array(CONTEXT + FRAME);
  input.set(context);
  input.set(frame, CONTEXT);
  const out = await session.run({ input: new ort.Tensor('float32', input, [1, CONTEXT + FRAME]), state, sr: rate });
  state = out.stateN;
  context = input.slice(-CONTEXT);
  return out.output.data[0];
}

self.onmessage = ({ data: m }) => {
  if (m.type === 'init') {
    queue = queue.then(async () => {
      try {
        session = await ort.InferenceSession.create(m.url, { executionProviders: ['wasm'] });
        reset();
        self.postMessage({ type: 'ready' });
      } catch (e) {
        self.postMessage({ type: 'error', message: `the voice detector didn't load: ${e.message ?? e}` });
      }
    });
  } else if (m.type === 'frame') {
    queue = queue.then(async () => {
      if (!session) return;
      const chance = await score(m.frame);
      self.postMessage({ type: 'chance', chance, frame: m.frame }, [m.frame.buffer]);
    });
  } else if (m.type === 'reset') {
    queue = queue.then(reset);
  }
};
