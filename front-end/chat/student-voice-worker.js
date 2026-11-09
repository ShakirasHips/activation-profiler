// The student voice for voice mode (voice.js): text to phonemes (g2p.js), phonemes to 24 kHz audio (voice-tts.js,
// WebAssembly). models/voice.json's `student` folder holds voice.bin and lexicon.txt.gz (voice/export.py and
// voice/lexicon.py), kept in the browser's cache storage (voice-files.js).
// A reply is said a piece at a time as it is written, each piece made on its own as a fresh utterance (made after
// the end of the piece before, its starts were cut out of running speech and its pitch flatter: it sounded worse),
// then cut where its first phoneme starts (the durations say exactly where) and trimmed of the silence the model
// leaves at either end (a third of a second before every piece, a little after it), so voice.js decides the pauses
// between pieces.
// { type: 'init', url } → 'ready'; { type: 'say', id, seq, text, speed, range? } → { type: 'said', id, seq, audio, ms };
// { type: 'cancel' } drops the sentences waiting, after an interruption.
import { G2P, parseLexicon } from './g2p.js';
import { spoken } from './speech-text.js';
import { RATE, VoiceModel } from './voice-tts.js';
import { kept } from './voice-files.js';

const post = (m, transfer = []) => self.postMessage(m, transfer);
let ready = null, model = null, g2p = null, vocab = null;
let queue = Promise.resolve(), ticket = 0;
const FRAME = 600; // samples a duration frame (two 12.5 ms hops at 24 kHz)
const QUIET = 0.003; // RMS under this (about -50 dBFS) is silence
const WIN = 120; // 5 ms windows for finding it
// How much more the pitch moves than the voice predicts. Its decoder flattens the pitch it is given: on 40 held-out
// clips its audio's pitch moved 2.25 semitones (YIN) where Kokoro's moved 2.84, though the pitch it predicts moves
// 94% as much as Kokoro's; 1.35 brings it to Kokoro's and a little past, with Moonshine hearing as many words right
// (2026-11-09: "the voice and conversation still feels robotic"). `?pitch=` on the page sets another (1: as before).
const PITCH_RANGE = 1.35;

async function fetchBytes(url, onProgress) {
  const { res, fresh } = await kept(url);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(value.length, total, fresh);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) (out.set(p, at), (at += p.length));
  return out;
}

async function load(url) {
  // One progress figure over both files (their sizes as they arrive).
  const seen = { got: 0, total: 0, fresh: false }, totals = new Set();
  const progress = (name) => (n, total, fresh) => {
    if (!totals.has(name) && total) (totals.add(name), (seen.total += total));
    seen.got += n;
    seen.fresh ||= fresh;
    post({ type: 'progress', got: seen.got, total: Math.max(seen.total, seen.got), fresh: seen.fresh });
  };
  const [bin, lex] = await Promise.all([fetchBytes(`${url}/voice.bin`, progress('bin')), fetchBytes(`${url}/lexicon.txt.gz`, progress('lex'))]);
  const text = await new Response(new Blob([lex]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  const lexicon = parseLexicon(text);
  vocab = new Map(Object.entries(lexicon.vocab));
  g2p = new G2P(lexicon);
  model = await VoiceModel.load(bin, { threads: true });
}

/** `text`'s phonemes as [char, id] pairs, in chunks that fit the model (cut at a space, else anywhere). */
function chunks(text) {
  // spoken: ranges, units, money, fractions, times and abbreviations as a person says them (misaki reads "3-4" as
  // three four and "e.g." as ee-gee).
  const ps = [...g2p.phonemize(spoken(text))].map((c) => [c, vocab.get(c)]).filter(([, i]) => i !== undefined);
  const most = model.positions - 2, out = [];
  for (let at = 0; at < ps.length;) {
    let end = Math.min(ps.length, at + most);
    if (end < ps.length) {
      const space = ps.slice(at, end).map(([c]) => c).lastIndexOf(' ');
      if (space > most / 2) end = at + space + 1;
    }
    out.push(ps.slice(at, end));
    at = end;
  }
  return out;
}

const rms = (a, from, to) => {
  let s = 0;
  for (let i = from; i < to; i++) s += a[i] * a[i];
  return Math.sqrt(s / Math.max(1, to - from));
};

/** Audio for `chunk` ([char, id] pairs), trimmed of the silence at either end, with a short fade in and out so it
 *  never clicks. */
function speak(chunk, speed, range) {
  const ids = [0, ...chunk.map(([, i]) => i), 0];
  const audio = model.speak(ids, speed, range);
  // As voice-wasm rounds them: frames of the opening pad, ties to even, at least one.
  const f = Math.expm1(model.logdur(ids.length)[0]) / speed, r = Math.round(f);
  const start = Math.max(1, Math.abs(f % 1) === 0.5 && r % 2 ? r - 1 : r) * FRAME;
  // A frame early for the onset.
  let from = Math.max(0, start - FRAME);
  while (from + WIN < audio.length && rms(audio, from, from + WIN) < QUIET) from += WIN;
  from = Math.max(0, from - WIN);
  let to = audio.length;
  while (to - WIN > from && rms(audio, to - WIN, to) < QUIET) to -= WIN;
  // 60 ms after the last sound, for the soft ends of words.
  to = Math.min(audio.length, to + 12 * WIN);
  const out = audio.slice(from, to);
  const fadeIn = Math.min(72, out.length), fadeOut = Math.min(240, out.length);
  for (let i = 0; i < fadeIn; i++) out[i] *= i / fadeIn;
  for (let i = 0; i < fadeOut; i++) out[out.length - 1 - i] *= i / fadeOut;
  return out;
}

function say(text, speed, range) {
  const parts = chunks(text).map((chunk) => speak(chunk, speed, range));
  // Chunks of one long piece, as between words.
  const gap = Math.round(0.08 * RATE);
  const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0) + gap * Math.max(0, parts.length - 1));
  let at = 0;
  for (const p of parts) (audio.set(p, at), (at += p.length + gap));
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
        const audio = say(m.text, m.speed ?? 1, m.range ?? PITCH_RANGE);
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
