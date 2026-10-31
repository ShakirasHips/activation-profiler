// The student voice for voice mode (voice.js): text to phonemes (g2p.js), phonemes to 24 kHz audio (voice-tts.js,
// WebAssembly). models/voice.json's `student` folder holds voice.bin and lexicon.txt.gz (voice/export.py and
// voice/lexicon.py).
// { type: 'init', url } → 'ready'; { type: 'say', id, seq, text } → { type: 'said', id, seq, audio, ms };
// { type: 'cancel' } drops the sentences waiting, after an interruption.
import { G2P, parseLexicon } from './g2p.js';
import { VoiceModel } from './voice-tts.js';

const post = (m, transfer = []) => self.postMessage(m, transfer);
let ready = null, model = null, g2p = null, vocab = null;
let queue = Promise.resolve(), ticket = 0;

async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.split('/').pop()}: ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(value.length, total);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) (out.set(p, at), (at += p.length));
  return out;
}

async function load(url) {
  // One progress figure over both files (their sizes as they arrive).
  const seen = { got: 0, total: 0 }, totals = new Set();
  const progress = (name) => (n, total) => {
    if (!totals.has(name) && total) (totals.add(name), (seen.total += total));
    seen.got += n;
    post({ type: 'progress', got: seen.got, total: Math.max(seen.total, seen.got) });
  };
  const [bin, lex] = await Promise.all([fetchBytes(`${url}/voice.bin`, progress('bin')), fetchBytes(`${url}/lexicon.txt.gz`, progress('lex'))]);
  const text = await new Response(new Blob([lex]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  const lexicon = parseLexicon(text);
  vocab = new Map(Object.entries(lexicon.vocab));
  g2p = new G2P(lexicon);
  model = await VoiceModel.load(bin, { threads: true });
}

/** Phoneme ids for `text`, in pieces that fit the model (cut at a space, else anywhere). */
function pieces(text) {
  const ids = [...g2p.phonemize(text)].map((c) => [c, vocab.get(c)]).filter(([, i]) => i !== undefined);
  const most = model.positions - 2, out = [];
  for (let at = 0; at < ids.length;) {
    let end = Math.min(ids.length, at + most);
    if (end < ids.length) {
      const space = ids.slice(at, end).map(([c]) => c).lastIndexOf(' ');
      if (space > most / 2) end = at + space + 1;
    }
    out.push([0, ...ids.slice(at, end).map(([, i]) => i), 0]);
    at = end;
  }
  return out;
}

function say(text) {
  const parts = pieces(text).map((ids) => model.speak(ids));
  const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) (audio.set(p, at), (at += p.length));
  return audio;
}

self.onmessage = ({ data: m }) => {
  if (m.type === 'init') {
    ready = load(m.url).then(
      () => post({ type: 'ready' }),
      (e) => post({ type: 'error', message: `the voice didn't load: ${e.message ?? e}` }),
    );
  } else if (m.type === 'say') {
    const mine = ticket;
    queue = queue.then(async () => {
      if (mine !== ticket) return;
      await ready;
      const t = performance.now();
      try {
        const audio = say(m.text);
        if (mine === ticket) post({ type: 'said', id: m.id, seq: m.seq, audio, ms: performance.now() - t }, [audio.buffer]);
      } catch (e) {
        post({ type: 'error', id: m.id, message: e.message ?? String(e) });
        post({ type: 'said', id: m.id, seq: m.seq, audio: null });
      }
    });
  } else if (m.type === 'cancel') {
    ticket++;
  }
};
