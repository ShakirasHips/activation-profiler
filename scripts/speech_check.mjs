// The voice's reading of tricky text (front-end/tests/fixtures/speech/tricky.jsonl: numbers, units, money,
// abbreviations, fractions, symbols, heteronyms, from the chat's replies), each line against readings a person would
// accept: the page's (speech-text.js's plain and spoken, then g2p.js; --raw: without spoken) and, given scripts/speech_kokoro.py's file, Kokoro's own
// (misaki). Each is compared with its own reading of the accepted text, without stress marks, punctuation or spaces.
//   node scripts/speech_check.mjs --plain runs/build/speech/plain.jsonl && runs/tts-venv312/bin/python -I scripts/speech_kokoro.py runs/build/speech/plain.jsonl runs/build/speech/kokoro.json
//   node scripts/speech_check.mjs [test.jsonl] [--kokoro runs/build/speech/kokoro.json] [--lexicon runs/voice/web/lexicon.txt.gz] [--show]
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { G2P, parseLexicon } from '../front-end/chat/g2p.js';
import { plain, spoken } from '../front-end/chat/speech-text.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const file = args.find((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--')) ?? 'front-end/tests/fixtures/speech/tricky.jsonl';
const g2p = new G2P(parseLexicon(gunzipSync(readFileSync(opt('--lexicon', 'runs/voice/web/lexicon.txt.gz'))).toString()));
const rows = readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const kokoro = args.includes('--kokoro') ? JSON.parse(readFileSync(opt('--kokoro'), 'utf8')) : null;
// --plain <out.jsonl>: the lines as the page hands them to the voice (markdown taken out), for speech_kokoro.py, so
// Kokoro reads what the page's voice reads.
if (args.includes('--plain')) {
  writeFileSync(opt('--plain'), rows.map((r) => JSON.stringify({ ...r, text: plain(r.text) })).join('\n') + '\n');
  process.exit(0);
}

export const page = (s) => g2p.phonemize(args.includes('--raw') ? plain(s) : spoken(plain(s)));
const said = (s) => s.split(/<([^>]*)>/).map((p, i) => (i % 2 ? p : p.trim() ? g2p.phonemize(p) : p)).join('');
const bare = (ps) => ps.replace(/[ˈˌ\s;:,.!?—…"“”()\-]/g, '');

const tally = {};
for (const [i, r] of rows.entries()) {
  const t = (tally[r.kind] ??= { n: 0, page: 0, kokoro: 0 });
  t.n++;
  const ps = page(r.text), ok = r.say.some((s) => bare(said(s)) === bare(ps));
  t.page += ok;
  let kok = null;
  if (kokoro) {
    const k = kokoro[i];
    if (k.text !== plain(r.text)) throw new Error(`kokoro file out of step at line ${i + 1}`);
    kok = k.say.some((s) => bare(s) === bare(k.ps));
    t.kokoro += kok;
  }
  if (args.includes('--show') && (!ok || kok === false)) {
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${kok === null ? '' : kok ? 'ok   ' : 'FAIL '}${r.text}\n     page   ${ps}\n     want   ${said(r.say[0])}${kokoro ? `\n     kokoro ${kokoro[i].ps}` : ''}`);
  }
}
const all = Object.values(tally).reduce((a, t) => ({ n: a.n + t.n, page: a.page + t.page, kokoro: a.kokoro + t.kokoro }), { n: 0, page: 0, kokoro: 0 });
for (const [k, t] of [...Object.entries(tally), ['all', all]]) console.log(`${k.padEnd(13)} ${String(t.n).padStart(4)}  page ${String(t.page).padStart(4)}${kokoro ? `  kokoro ${String(t.kokoro).padStart(4)}` : ''}`);
