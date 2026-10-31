// Speech to text and text to speech for voice mode (voice.js), with transformers.js on the CPU (the GPU stays the
// chat model's). One worker does one of them (`role` in the init message), so hearing a question never waits for
// a sentence still being spoken. Everything comes from the site's own server: models/voice.json names the models
// (scripts/fetch_voice.py), and the runtime's WebAssembly is served with the page.
//
// - stt: Moonshine tiny at 8 bits; { type: 'hear', id, audio } (16 kHz) → { type: 'heard', id, text, ms }.
// - tts: Kokoro-82M at 8 bits; { type: 'say', id, text, voice } → { type: 'said', id, audio, ms } (24 kHz).
//   Kokoro reads phonemes: the text is normalised (speech-text.js), turned into IPA with eSpeak NG (phonemizer)
//   and tidied as kokoro-js does (Apache-2.0); the voice's style vector is picked by the phonemes' length.
// { type: 'cancel' } drops the jobs waiting, after an interruption.
import { AutoTokenizer, env, pipeline, StyleTextToSpeech2Model, Tensor } from '../node_modules/@huggingface/transformers/dist/transformers.min.js';
import { normalise } from './speech-text.js';

env.allowLocalModels = false;
env.remotePathTemplate = '{model}/';
env.backends.onnx.wasm.wasmPaths = {
  mjs: new URL('../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.mjs', import.meta.url).href,
  wasm: new URL('../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.wasm', import.meta.url).href,
};
// Several threads need the page to be cross-origin isolated (COOP and COEP headers); without them, one.
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

// Without the runtime's memory arena and pattern planning, which keep what the largest run needed allocated for good:
// a phone's tab has little memory to spare.
const LEAN = { enableCpuMemArena: false, enableMemPattern: false };
const post = (m, transfer = []) => self.postMessage(m, transfer);
let role = null, config = null, ready = null;
let asr = null, tts = null, tokenizer = null;
const voices = new Map();
// Jobs run one at a time, in order; a cancel drops the ones waiting (`ticket`).
let queue = Promise.resolve(), ticket = 0;

// Download progress over every file of the model, as one fraction.
const files = new Map();
function progress(p) {
  if (p.status !== 'progress' || !p.total) return;
  files.set(p.file, [p.loaded, p.total]);
  let got = 0, total = 0;
  for (const [g, t] of files.values()) (got += g), (total += t);
  post({ type: 'progress', role, got, total });
}

async function load() {
  if (role === 'stt') {
    asr = await pipeline('automatic-speech-recognition', config.stt, { dtype: 'q8', device: 'wasm', progress_callback: progress, session_options: LEAN });
  } else {
    [tts, tokenizer] = await Promise.all([
      StyleTextToSpeech2Model.from_pretrained(config.tts, { dtype: 'q8', device: 'wasm', progress_callback: progress }),
      AutoTokenizer.from_pretrained(config.tts, { progress_callback: progress }),
    ]);
  }
}

// Kokoro's phonemes for `text`: punctuation kept as it is, everything between it through eSpeak NG (US English),
// then kokoro-js's corrections of eSpeak's output.
const PUNCTUATION = /(\s*[;:,.!?¡¿—…"«»“”(){}[\]]+\s*)+/g;
async function phonemes(text) {
  // Loaded only when Kokoro speaks (?voice=kokoro): eSpeak NG is GPL-3.0, and normal voice mode doesn't need it.
  const { phonemize } = await import('../node_modules/phonemizer/dist/phonemizer.js');
  const parts = [];
  let at = 0;
  for (const m of text.matchAll(PUNCTUATION)) {
    if (m.index > at) parts.push({ say: true, text: text.slice(at, m.index) });
    parts.push({ say: false, text: m[0] });
    at = m.index + m[0].length;
  }
  if (at < text.length) parts.push({ say: true, text: text.slice(at) });
  const out = (await Promise.all(parts.map(async (p) => (p.say ? (await phonemize(p.text, 'en-us')).join(' ') : p.text)))).join('');
  return out
    .replace(/kəkˈoːɹoʊ/g, 'kˈoʊkəɹoʊ')
    .replace(/kəkˈɔːɹəʊ/g, 'kˈəʊkəɹəʊ')
    .replace(/ʲ/g, 'j')
    .replace(/r/g, 'ɹ')
    .replace(/x/g, 'k')
    .replace(/ɬ/g, 'l')
    .replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g, ' ')
    .replace(/ z(?=[;:,.!?¡¿—…"«»“” ]|$)/g, 'z')
    .replace(/(?<=nˈaɪn)ti(?!ː)/g, 'di')
    .trim();
}

async function voice(name) {
  if (!voices.has(name)) {
    const res = await fetch(`${env.remoteHost}${config.tts}/voices/${name}.bin`);
    if (!res.ok) throw new Error(`no voice ${name} (${res.status})`);
    voices.set(name, new Float32Array(await res.arrayBuffer()));
  }
  return voices.get(name);
}

async function say(text, name) {
  const { input_ids } = tokenizer(await phonemes(normalise(text)), { truncation: true });
  // One style vector per length of phonemes (510 of them, 256 numbers each).
  const at = 256 * Math.min(Math.max(input_ids.dims.at(-1) - 2, 0), 509);
  const style = (await voice(name)).slice(at, at + 256);
  const { waveform } = await tts({ input_ids, style: new Tensor('float32', style, [1, 256]), speed: new Tensor('float32', [1], [1]) });
  return waveform.data;
}

async function hear(audio) {
  // About six tokens a second of speech at most, so a misheard stretch can't run on (as Moonshine's authors advise).
  const max_new_tokens = Math.ceil((audio.length / 16000) * 6.5) + 4;
  const { text } = await asr(audio, { max_new_tokens });
  return text.trim();
}

function job(m, run) {
  const mine = ticket;
  queue = queue.then(async () => {
    if (mine !== ticket) return;
    await ready;
    const t = performance.now();
    try {
      await run(t, mine);
    } catch (e) {
      post({ type: 'error', role, id: m.id, message: e.message ?? String(e) });
    }
  });
}

self.onmessage = ({ data: m }) => {
  if (m.type === 'init') {
    ({ role, config } = m);
    env.remoteHost = `${m.server.replace(/\/$/, '')}/`;
    ready = load().then(
      () => post({ type: 'ready', role }),
      (e) => post({ type: 'error', role, message: `the ${role === 'stt' ? 'speech recogniser' : 'voice'} didn't load: ${e.message ?? e}` }),
    );
  } else if (m.type === 'hear') {
    job(m, async (t) => post({ type: 'heard', id: m.id, text: await hear(m.audio), ms: performance.now() - t }));
  } else if (m.type === 'say') {
    job(m, async (t, mine) => {
      const audio = await say(m.text, m.voice);
      // Not if it was cancelled while being made.
      if (mine === ticket) post({ type: 'said', id: m.id, seq: m.seq, audio, ms: performance.now() - t }, [audio.buffer]);
    });
  } else if (m.type === 'cancel') {
    ticket++;
  }
};
