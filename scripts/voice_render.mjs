// Replies spoken as voice mode speaks them, to WAV files: cut into pieces as they are written (speech-text.js's
// Sentences, the first at an early comma), each piece through spoken(), the page's G2P and the student voice in its
// WebAssembly, trimmed as student-voice-worker.js trims it, and joined with voice.js's pauses (0.45 s after a
// sentence, 0.15 s after a piece ending at a comma). For hearing a change before it ships (2026-11-09).
//
//   node scripts/voice_render.mjs <replies.jsonl> <out folder> [--range 1.3] [--speed 1] [--voice runs/voice/web]
//     [--lexicon <lexicon.txt.gz>] [--n 8] [--only 0,3,4] [--pause 0.45,0.15] [--raw]
// Each line of replies.jsonl has `text` (and optionally `id`); writes <out>/<id or line number>.wav.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { G2P, parseLexicon } from '../front-end/chat/g2p.js';
import { Sentences, spoken } from '../front-end/chat/speech-text.js';
import { RATE, VoiceModel } from '../front-end/chat/voice-tts.js';

const [src, out] = process.argv.slice(2);
const arg = (k, d) => (process.argv.includes(k) ? process.argv[process.argv.indexOf(k) + 1] : d);
const RANGE = Number(arg('--range', 1)), SPEED = Number(arg('--speed', 1)), N = Number(arg('--n', 1e9));
// --raw: without spoken() (the page before 2026-11-09 read "3-4" and "e.g." as they are written).
const RAW = process.argv.includes('--raw');
// --only 0,3,4: those lines of replies.jsonl.
const ONLY = arg('--only', null)?.split(',').map(Number) ?? null;
const VOICE = arg('--voice', 'runs/voice/web');
const [SENTENCE, PIECE] = arg('--pause', '0.45,0.15').split(',').map(Number);
const lexicon = parseLexicon(gunzipSync(readFileSync(arg('--lexicon', `${VOICE}/lexicon.txt.gz`))).toString('utf8'));
const vocab = new Map(Object.entries(lexicon.vocab));
const g2p = new G2P(lexicon);
const model = await VoiceModel.load(readFileSync(`${VOICE}/voice.bin`));

// As student-voice-worker.js (chunks, speak, say).
const FRAME = 600, QUIET = 0.003, WIN = 120;
function chunks(text) {
  const ps = [...g2p.phonemize(RAW ? text : spoken(text))].map((c) => [c, vocab.get(c)]).filter(([, i]) => i !== undefined);
  const most = model.positions - 2, res = [];
  for (let at = 0; at < ps.length;) {
    let end = Math.min(ps.length, at + most);
    if (end < ps.length) {
      const space = ps.slice(at, end).map(([c]) => c).lastIndexOf(' ');
      if (space > most / 2) end = at + space + 1;
    }
    res.push(ps.slice(at, end));
    at = end;
  }
  return res;
}
const rms = (a, from, to) => {
  let s = 0;
  for (let i = from; i < to; i++) s += a[i] * a[i];
  return Math.sqrt(s / Math.max(1, to - from));
};
function speak(chunk) {
  const ids = [0, ...chunk.map(([, i]) => i), 0];
  const audio = model.speak(ids, SPEED, RANGE);
  const f = Math.expm1(model.logdur(ids.length)[0]) / SPEED, r = Math.round(f);
  const start = Math.max(1, Math.abs(f % 1) === 0.5 && r % 2 ? r - 1 : r) * FRAME;
  let from = Math.max(0, start - FRAME);
  while (from + WIN < audio.length && rms(audio, from, from + WIN) < QUIET) from += WIN;
  from = Math.max(0, from - WIN);
  let to = audio.length;
  while (to - WIN > from && rms(audio, to - WIN, to) < QUIET) to -= WIN;
  to = Math.min(audio.length, to + 12 * WIN);
  const o = audio.slice(from, to);
  const fadeIn = Math.min(72, o.length), fadeOut = Math.min(240, o.length);
  for (let i = 0; i < fadeIn; i++) o[i] *= i / fadeIn;
  for (let i = 0; i < fadeOut; i++) o[o.length - 1 - i] *= i / fadeOut;
  return o;
}
function say(text) {
  const parts = chunks(text).map(speak), gap = Math.round(0.08 * RATE);
  const a = new Float32Array(parts.reduce((n, p) => n + p.length, 0) + gap * Math.max(0, parts.length - 1));
  let at = 0;
  for (const p of parts) (a.set(p, at), (at += p.length + gap));
  return a;
}

function wav(samples) {
  const b = Buffer.alloc(44 + samples.length * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + samples.length * 2, 4); b.write('WAVEfmt ', 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(RATE, 24);
  b.writeUInt32LE(RATE * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36);
  b.writeUInt32LE(samples.length * 2, 40);
  samples.forEach((v, i) => b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32767), 44 + i * 2));
  return b;
}

mkdirSync(out, { recursive: true });
const all_ = readFileSync(src, 'utf8').trim().split('\n').map((l, i) => ({ i, ...JSON.parse(l) }));
const rows = (ONLY ? ONLY.map((i) => all_[i]) : all_).slice(0, N);
let words = 0, seconds = 0;
for (const r of rows) {
  // The pieces as voice mode takes them from the finished reply.
  const pieces = new Sentences({ early: true }).take(r.text, true);
  const clips = pieces.map((p) => [say(p), /,$/.test(p) ? PIECE : SENTENCE]);
  const total = clips.reduce((n, [a, pause], j) => n + a.length + (j < clips.length - 1 ? Math.round(pause * RATE) : 0), 0);
  const all = new Float32Array(total);
  let at = 0;
  for (const [a, pause] of clips) (all.set(a, at), (at += a.length + Math.round(pause * RATE)));
  writeFileSync(`${out}/${r.id ?? String(r.i).padStart(2, '0')}.wav`, wav(all));
  words += r.text.split(/\s+/).filter(Boolean).length;
  seconds += all.length / RATE;
}
console.log(`${rows.length} replies, ${seconds.toFixed(1)} s, ${((words / seconds) * 60).toFixed(0)} words a minute (range ${RANGE}, speed ${SPEED})`);
