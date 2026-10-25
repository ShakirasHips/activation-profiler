// Compares the page's guesser and trigram with two published JavaScript word predictors, ppmpredictor and
// predictionary, by simulated typing: keystrokes saved with three suggestions, and next-word top-1/top-3 where a
// word starts. The libraries aren't dependencies of the page; install them anywhere and pass their node_modules:
//
//   npm install --prefix /tmp/predictors @willwade/ppmpredictor@0.0.13 predictionary@1.6.0
//   node front-end/guesser/compare.mjs /tmp/predictors/node_modules [test file] [words] [training chars per file]
//
// Defaults: the second half of data/general_eval.txt (as web-export reports), 1,000 words, and the libraries
// trained on the first 2M characters of each file the trigram is built from.
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const repo = fileURLToPath(new URL('../..', import.meta.url)).replace(/\/$/, '');
const [mods, testArg, maxWordsArg, trainCharsArg] = process.argv.slice(2);
if (!mods) throw new Error('usage: node front-end/guesser/compare.mjs <node_modules with ppmpredictor and predictionary> [test file] [words] [chars]');
const testFile = testArg ?? `${repo}/data/general_eval.txt`;
const maxWords = Number(maxWordsArg ?? 1000), trainChars = Number(trainCharsArg ?? 2_000_000);
const imp = (p) => import(pathToFileURL(p).href);

const { Guesser } = await imp(`${repo}/front-end/guesser/guesser.js`);
const { Trigram } = await imp(`${repo}/front-end/guesser/trigram.js`);
const ppmMod = await imp(`${mods}/@willwade/ppmpredictor/src/index.js`);
const predMod = await imp(`${mods}/predictionary/src/index.mjs`);

const buf = (p) => { const f = readFileSync(p); return f.buffer.slice(f.byteOffset, f.byteOffset + f.length); };

// Test text: the second half of the held-out file, as `tiny` and `web-export` report.
const all = readFileSync(testFile, 'utf8');
const test = all.slice(Math.floor(all.length / 2));

// Training text for the baselines that learn from text: the same files the shipped trigram was built from, up to
// `trainChars` of each (the libraries keep everything in memory).
const trainFiles = ['general_seeds.txt', 'typing_seeds.txt', 'tiny_corpus.txt'].map((f) => `${repo}/data/${f}`);
const train = trainFiles.map((f) => readFileSync(f, 'utf8').slice(0, trainChars)).join('\n\n');

function lexicon(text) {
  const counts = new Map();
  for (const w of text.toLowerCase().match(/\p{L}+/gu) ?? []) counts.set(w, (counts.get(w) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1]).map((x) => x[0]);
}

const predictors = [];
const time = (label, f) => { const t = performance.now(); const r = f(); console.error(`${label}: ${((performance.now() - t) / 1000).toFixed(1)} s`); return r; };

const g = time('loading guesser', () => new Guesser(buf(`${repo}/front-end/guesser/guesser.bin`)));
// The student keeps its own context window and only runs new text, so it gets everything typed so far.
predictors.push({ name: `student (guesser.bin, ${(g.bytes / 1e6).toFixed(1)} MB)`, full: true, suggest: async (t) => (await g.suggest(t)).words });
const tri = time('loading trigram', () => new Trigram(buf(`${repo}/front-end/guesser/trigram.bin`)));
predictors.push({ name: `trigram (trigram.bin, ${(tri.bytes / 1e6).toFixed(1)} MB)`, suggest: (t) => tri.suggest(t).words });

const ppm = time('training ppmpredictor', () => {
  const p = ppmMod.createPredictor({ lexicon: lexicon(train), maxPredictions: 3 });
  p.train(train);
  return p;
});
predictors.push({
  name: 'ppmpredictor 0.0.13',
  suggest: (typed) => {
    const m = typed.match(/\p{L}*$/u)[0], before = typed.slice(0, typed.length - m.length);
    if (m) return ppm.predictWordCompletion(m, before).map((x) => x.text);
    const last = (before.match(/\p{L}+/gu) ?? []).pop();
    return last ? ppm.predictNextWord(last, 3).map((x) => x.text) : [];
  },
});

const pd = time('training predictionary', () => {
  const p = predMod.instance();
  p.learnFromText(train);
  return p;
});
predictors.push({ name: 'predictionary 1.6.0', suggest: (t) => pd.predict(t, { maxPredictions: 3 }) });

// Words of the test text, with where each starts. The typist accepts a suggestion as soon as the word is among
// the three shown (one keystroke, which also types the space after it); otherwise they type the whole word.
// Everything between words is typed. Compared ignoring case (some predictors lower-case everything).
const words = [...test.matchAll(/\p{L}+/gu)].filter((m) => m.index >= 200).slice(0, maxWords);
const span = words.at(-1).index + words.at(-1)[0].length - words[0].index;
console.log(`${words.length} words (${span} characters) of ${testFile}, second half; 3 suggestions shown\n`);
console.log(`${'predictor'.padEnd(36)} keys saved  word top-1  word top-3  ms/suggestion`);
for (const p of predictors) {
  let keys = 0, top1 = 0, top3 = 0, calls = 0, ms = 0, autoSpace = false;
  let at = words[0].index;
  for (const w of words) {
    const gap = test.slice(at, w.index);
    keys += gap.length - (autoSpace && gap.startsWith(' ') ? 1 : 0);
    const ctx = test.slice(p.full ? 0 : Math.max(0, w.index - 2000), w.index), word = w[0].toLowerCase();
    let cost = word.length;
    autoSpace = false;
    for (let k = 0; k < word.length; k++) {
      const t0 = performance.now();
      const sug = ((await p.suggest(ctx + w[0].slice(0, k))) ?? []).slice(0, 3).map((s) => s.toLowerCase());
      ms += performance.now() - t0;
      calls++;
      if (k === 0) {
        top1 += sug[0] === word;
        top3 += sug.includes(word);
      }
      if (sug.includes(word)) {
        cost = k + 1;
        autoSpace = true;
        break;
      }
    }
    keys += cost;
    at = w.index + w[0].length;
  }
  const n = words.length;
  const pct = (x) => `${(100 * x).toFixed(1)}%`.padStart(10);
  console.log(`${p.name.padEnd(36)} ${pct(1 - keys / span)}  ${pct(top1 / n)}  ${pct(top3 / n)}  ${(ms / calls).toFixed(1).padStart(13)}`);
}
