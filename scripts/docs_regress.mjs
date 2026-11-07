// The documents' heavy regression checks (2026-11-07; the user: "build in regression testing for everything up to
// this point"), the ones too big for `npm run unit` (whose front-end/tests/unit/docs-regression.test.mjs covers the
// fixtures, every form and look, and the layout invariants): each compared with its baseline in
// scripts/baselines/docs.json, and the run fails where one got worse.
//   round trip  the 2,000 DocLayNet pages and 2,000 Crello designs through the schema and back (scripts/doc_schema.mjs
//               score): words kept, how far elements moved, reading order, one page kept to one page
//   answers     the held-out requests' answers (runs/answers/docschema: the 0.8B's package, the base alone, the 2B and
//               4B alone) still fit to use by scripts/docschema_data.mjs's judgeDoc (looks the page ignores aside)
//
//   node scripts/docs_regress.mjs            run them all against the baselines
//   node scripts/docs_regress.mjs --update   write what they measure now as the baselines (after an intended change)
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const root = new URL('../', import.meta.url).pathname;
process.chdir(root);
const BASE = 'scripts/baselines/docs.json', DIR = 'runs/build/docschema';
const update = process.argv.includes('--update');
const baselines = existsSync(BASE) ? JSON.parse(readFileSync(BASE, 'utf8')) : {};
// How much worse a measure may get before it counts as a regression (noise in the scorers is smaller than this).
const SLACK = { words: 1.0, place: 1.0, order: 0.03, onePage: 1.0, valid: 2 };

// --- The round trip ---
function roundTrip(source) {
  if (!existsSync(`${DIR}/${source}.jsonl`)) return null;
  const out = execFileSync('node', ['scripts/doc_schema.mjs', 'score', DIR, source], { encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'ignore'] });
  const num = (re) => Number(re.exec(out)?.[1]);
  const pages = /one page kept to one page: (\d+) of (\d+)/.exec(out);
  return {
    words: num(/words of the original on the regenerated page: ([\d.]+)%/),
    place: num(/distance from where it was: ([\d.]+)%/),
    order: num(/reading order \(Kendall's tau\): ([\d.-]+)/),
    onePage: pages ? (100 * Number(pages[1])) / Number(pages[2]) : NaN,
  };
}

// --- The answers ---
async function answers() {
  const { judgeDoc } = await import(`${root}scripts/docschema_data.mjs`);
  const KNOWN = ['modern', 'elegant', 'outdoors', 'ocean', 'kitchen', 'party', 'festive', 'winter', 'garden', 'autumn', 'artdeco', 'plain'];
  const out = {};
  for (const name of ['pack', 'base', 'base-2b', 'base-4b']) {
    const f = `runs/answers/docschema/${name}.jsonl`;
    if (!existsSync(f)) continue;
    let valid = 0, n = 0;
    for (const l of readFileSync(f, 'utf8').split('\n').filter(Boolean)) {
      const r = JSON.parse(l), q = r.question ?? r.messages?.[0]?.content ?? '';
      const a = String(r.answer ?? r.messages?.at(-1)?.content ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').trim().replace(/^look:\s*(.+)$/im, (m, v) => (KNOWN.includes(v.trim().toLowerCase()) ? m : ''));
      n++;
      if (judgeDoc(a, q).ok) valid++;
    }
    out[name] = { valid, of: n };
  }
  return out;
}

const now = { roundTrip: {}, answers: await answers() };
for (const source of ['doclaynet', 'crello']) {
  const r = roundTrip(source);
  if (r) now.roundTrip[source] = r;
}

// --- Compared ---
const rows = [], worse = [];
const check = (what, value, base, better, slack) => {
  if (base === undefined || Number.isNaN(value)) { rows.push([what, value, '(no baseline)', '']); return; }
  const delta = value - base, bad = better === 'higher' ? delta < -slack : delta > slack;
  rows.push([what, value, base, bad ? 'WORSE' : 'ok']);
  if (bad) worse.push(what);
};
for (const [source, r] of Object.entries(now.roundTrip)) {
  const b = baselines.roundTrip?.[source] ?? {};
  check(`${source} words kept (%)`, r.words, b.words, 'higher', SLACK.words);
  check(`${source} distance moved (% of diagonal)`, r.place, b.place, 'lower', SLACK.place);
  check(`${source} reading order (tau)`, r.order, b.order, 'higher', SLACK.order);
  check(`${source} one page kept (%)`, Number(r.onePage.toFixed(2)), b.onePage, 'higher', SLACK.onePage);
}
for (const [name, a] of Object.entries(now.answers)) check(`answers ${name}: fit to use (of ${a.of})`, a.valid, baselines.answers?.[name]?.valid, 'higher', SLACK.valid);
for (const [what, value, base, verdict] of rows) console.log(`${String(verdict).padEnd(6)} ${what.padEnd(48)} ${String(value).padStart(8)}  baseline ${base}`);

if (update) {
  mkdirSync('scripts/baselines', { recursive: true });
  writeFileSync(BASE, `${JSON.stringify({ written: new Date().toISOString().slice(0, 10), ...now }, null, 2)}\n`);
  console.log(`baselines written to ${BASE}`);
} else if (worse.length) {
  console.log(`\n${worse.length} got worse: ${worse.join('; ')}`);
  process.exit(1);
} else console.log('\nnothing got worse');
