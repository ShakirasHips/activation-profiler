// Compares g2p.js with misaki (which made the student voice's training data) on the clips voice/export's cases
// hold: how many clips come out the same, and phoneme accuracy (1 − edit distance / length).
//   node front-end/chat/g2p-check.mjs [runs/voice/web] [shown differences]
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { G2P, parseLexicon } from './g2p.js';

const dir = process.argv[2] ?? 'runs/voice/web';
const show = +(process.argv[3] ?? 15);
const t0 = performance.now();
const g2p = new G2P(parseLexicon(gunzipSync(readFileSync(`${dir}/lexicon.txt.gz`)).toString()));
console.log(`lexicon loaded in ${(performance.now() - t0).toFixed(0)} ms`);
const cases = JSON.parse(readFileSync(`${dir}/g2p-cases.json`, 'utf8'));

function edits(a, b) {
  a = [...a];
  b = [...b];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}

const words = new Map();
for (const split of ['eval', 'train']) {
  const cs = cases.filter((c) => c.split === split);
  let same = 0, err = 0, len = 0, shown = 0, ms = 0;
  for (const c of cs) {
    const t = performance.now();
    const ps = g2p.phonemize(c.text);
    ms += performance.now() - t;
    const want = c.phonemes;
    if (ps === want) same++;
    else {
      const a = ps.split(' '), b = want.split(' ');
      if (a.length === b.length) a.forEach((w, i) => w !== b[i] && words.set(`${b[i]} → ${w}`, (words.get(`${b[i]} → ${w}`) ?? 0) + 1));
      if (split === 'eval' && shown++ < show) console.log(`  ${c.text}\n    misaki: ${want}\n    ours:   ${ps}`);
    }
    err += edits(ps, want);
    len += [...want].length;
  }
  console.log(`${split}: ${same} of ${cs.length} clips the same (${(100 * same / cs.length).toFixed(1)}%), phoneme accuracy ${(100 * (1 - err / len)).toFixed(2)}%, ${(ms / cs.length).toFixed(2)} ms a clip`);
}
console.log('commonest word differences (misaki → ours):');
for (const [k, n] of [...words].sort((a, b) => b[1] - a[1]).slice(0, 30)) console.log(`  ${n}  ${k}`);
