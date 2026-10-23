// Scores packed models on test questions: how often the right entry comes first or in the top 3, and how well a
// score cut-off separates questions the FAQ answers from ones it doesn't.
//
//   node faq/eval.mjs faq/help.json faq/help-eval.json model-a.bin [model-b.bin ...] [--mix 0.5] [--typos 2]
//
// Each test question lists the entries that answer it (any of them counts); an empty list means none does.
// --typos n also asks every question with n of its words (of 4+ letters) mistyped, the same way each run, with and
// without the spelling corrector.
import { existsSync, readFileSync, statSync } from 'node:fs';
import { parseModel, buildIndex, buildSpeller, correct, search } from './faq.js';

const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(`--${name}`); return i < 0 ? null : args[i + 1]; };
const mixes = (opt('mix') ?? '0,0.25,0.5,0.75,1').split(',').map(Number);
const typos = Number(opt('typos') ?? 0);
const [faqPath, evalPath, ...models] = args.filter((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--'));
const entries = JSON.parse(readFileSync(faqPath, 'utf8'));
const tests = JSON.parse(readFileSync(evalPath, 'utf8'));
const pct = (x) => `${(100 * x).toFixed(1)}%`.padStart(6);

// Typing mistakes: a letter dropped, doubled, swapped with the next, or replaced by (or added next to) a key
// beside it on a QWERTY keyboard.
const rows = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const near = (c) => {
  const r = rows.findIndex((row) => row.includes(c)), i = rows[r]?.indexOf(c);
  return r < 0 ? [c] : [rows[r][i - 1], rows[r][i + 1], rows[r - 1]?.[i], rows[r + 1]?.[i]].filter(Boolean);
};
function misspell(text, n, seed) {
  let s = seed;
  const rand = (k) => { s = (s * 1103515245 + 12345) >>> 0; return (s >>> 8) % k; };
  const words = text.split(' '), long = words.map((w, i) => [w, i]).filter(([w]) => /^[a-z]{4,}$/i.test(w));
  for (let t = 0; t < n && long.length; t++) {
    const [w, i] = long.splice(rand(long.length), 1)[0], p = 1 + rand(w.length - 1), c = w[p].toLowerCase();
    const k = near(c)[rand(near(c).length)];
    words[i] = [
      w.slice(0, p) + w.slice(p + 1),                     // dropped
      w.slice(0, p) + w[p] + w.slice(p),                  // doubled
      w.slice(0, p - 1) + w[p] + w[p - 1] + w.slice(p + 1), // swapped
      w.slice(0, p) + k + w.slice(p + 1),                 // wrong key
      w.slice(0, p) + k + w.slice(p),                     // extra key
    ][rand(5)];
  }
  return words.join(' ');
}

const answerable = tests.filter((t) => t.ids.length).length;
console.log(`${answerable} answerable and ${tests.length - answerable} off-topic questions, ${entries.length} entries`);
for (const path of models) {
  const t0 = performance.now();
  const model = parseModel(readFileSync(path));
  const t1 = performance.now();
  const index = buildIndex(model, entries);
  const wordsPath = new URL('words.txt', import.meta.url);
  const speller = buildSpeller(model, entries, existsSync(wordsPath) ? readFileSync(wordsPath, 'utf8').split('\n') : []);
  const t2 = performance.now();
  console.log(`\n${path}: ${(statSync(path).size / 1e6).toFixed(2)} MB, ${model.tokens.length} tokens x ${model.dims}; load ${(t1 - t0).toFixed(0)} ms, index ${(t2 - t1).toFixed(0)} ms`);
  const variants = [['as written', 0, false], ['corrected', 0, true]];
  if (typos) variants.push([`${typos} typos`, typos, false], [`${typos} typos, corrected`, typos, true]);
  for (const mix of mixes) {
    for (const [name, n, fix] of variants) {
      let top1 = 0, top3 = 0, ms = 0;
      const good = [], bad = []; // best scores of answerable and off-topic questions
      tests.forEach((t, i) => {
        const s0 = performance.now();
        let q = n ? misspell(t.q, n, i + 1) : t.q;
        if (fix) q = correct(speller, q);
        const hits = search(model, index, q, { k: 3, mix });
        ms += performance.now() - s0;
        if (!t.ids.length) { bad.push(hits[0].score); return; }
        good.push(hits[0].score);
        if (t.ids.includes(hits[0].entry.id)) top1++;
        if (hits.some((h) => t.ids.includes(h.entry.id))) top3++;
      });
      // The cut-off that rejects every off-topic question, and how many answerable ones it would also reject.
      const cut = Math.max(...bad);
      const lost = good.filter((s) => s <= cut).length / good.length;
      console.log(`  mix ${mix.toFixed(2)}, ${name.padEnd(19)} top-1 ${pct(top1 / answerable)}  top-3 ${pct(top3 / answerable)}  ` +
        `off-topic max ${cut.toFixed(3)} (rejects ${pct(lost)} of answerable)  ${(ms / tests.length).toFixed(2)} ms/question`);
    }
  }
}
