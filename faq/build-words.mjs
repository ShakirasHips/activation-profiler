// Writes the list of real words the spelling corrector leaves alone although the model has no token for them
// (like "reassign", "debtors", "amex"): the commonest words of some English text, minus the model's own.
//
//   node faq/build-words.mjs faq/model.bin faq/words.txt data/real_train.txt [--top 60000]
//
// A rare word (under 300 uses) one edit from one 30 times commoner ("recieve", 116 uses in data/real_train.txt,
// next to "receive", 9,712) is taken for a common misspelling and left out, so the corrector still fixes it. Real
// words near commoner ones ("bake" by "make") are commoner than that.
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { parseModel } from './faq.js';

const args = process.argv.slice(2);
const topAt = args.indexOf('--top');
const top = topAt < 0 ? 60000 : Number(args[topAt + 1]);
const [modelPath, out, ...texts] = args.filter((a, i) => a !== '--top' && args[i - 1] !== '--top');
const model = parseModel(readFileSync(modelPath));
const vocab = new Set(model.tokens);

const counts = new Map();
for (const path of texts) {
  let rest = '';
  for await (const chunk of createReadStream(path, { encoding: 'utf8', highWaterMark: 1 << 22 })) {
    const text = rest + chunk, cut = text.lastIndexOf(' ');
    rest = text.slice(cut + 1);
    // Lower-cased, accents stripped, as the tokenizer does; only plain letter words.
    for (const w of text.slice(0, cut).toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '').match(/[a-z]{4,}/g) ?? []) {
      counts.set(w, (counts.get(w) ?? 0) + 1);
    }
  }
}
const ranked = [...counts].sort((a, b) => b[1] - a[1]).slice(0, top);
const count = new Map(ranked);

// Words one edit (dropped, added, swapped or changed letter) from w.
function* edits(w) {
  const abc = 'abcdefghijklmnopqrstuvwxyz';
  for (let i = 0; i <= w.length; i++) {
    if (i < w.length) yield w.slice(0, i) + w.slice(i + 1);
    if (i < w.length - 1) yield w.slice(0, i) + w[i + 1] + w[i] + w.slice(i + 2);
    for (const c of abc) {
      yield w.slice(0, i) + c + w.slice(i);
      if (i < w.length) yield w.slice(0, i) + c + w.slice(i + 1);
    }
  }
}
const words = [], dropped = [];
for (const [w, n] of ranked) {
  if (vocab.has(w)) continue;
  let likelyTypo = null;
  if (n < 300) for (const e of edits(w)) if ((count.get(e) ?? 0) > 30 * n) { likelyTypo = e; break; }
  if (likelyTypo) dropped.push(`${w}->${likelyTypo}`); else words.push(w);
}
writeFileSync(out, words.sort().join('\n') + '\n');
console.log(`${counts.size} distinct words; of the top ${top}, ${words.length} not in the model's vocabulary -> ${out}` +
  ` (${dropped.length} left out as likely misspellings, e.g. ${dropped.slice(0, 8).join(' ')})`);
