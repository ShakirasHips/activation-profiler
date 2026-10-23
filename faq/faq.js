// Question answering over an FAQ, in the page: a question is matched to the FAQ entries that answer it.
//
// Sentences are embedded with a static embedding model (Model2Vec, https://github.com/MinishLab/model2vec): a
// sentence's vector is the mean of its tokens' vectors, normalised, so there is no network to run, only a
// tokenizer and a table lookup. `pack-model.mjs` writes the table (quantised) and the tokenizer's vocabulary
// into one file, read here by `loadModel`.
//
// Works in browsers and Node; no dependencies.

const MAGIC = 0x4d514146; // "FAQM"

function f16(h) {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// File layout (little-endian): magic, version, vocabulary size, dimensions, bits (32, 8 or 4), group size, then
// the vocabulary's byte length and the tokens joined by "\n", padded to 4 bytes; then the rows. At 8 bits each row
// is int8 with one f16 scale per group; at 4 bits two weights a byte (low nibble first), each nibble − 8, again
// with an f16 scale per group. Scales come first, then weights.
export function parseModel(buf) {
  const bytes = new Uint8Array(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.byteLength);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== MAGIC) throw new Error('not an FAQ model file');
  const [, , n, dims, bits, group, vocabLen] = Array.from({ length: 7 }, (_, i) => dv.getUint32(i * 4, true));
  let off = 28;
  const tokens = new TextDecoder().decode(bytes.subarray(off, off + vocabLen)).split('\n');
  off += (vocabLen + 3) & ~3;
  const vecs = new Float32Array(n * dims);
  if (bits === 32) {
    vecs.set(new Float32Array(bytes.slice(off, off + n * dims * 4).buffer));
  } else {
    const groups = (n * dims) / group, scales = new Float32Array(groups);
    for (let g = 0; g < groups; g++) scales[g] = f16(dv.getUint16(off + g * 2, true));
    off += ((groups * 2 + 3) & ~3);
    for (let i = 0; i < n * dims; i++) {
      const q = bits === 8 ? (bytes[off + i] << 24) >> 24 : ((bytes[off + (i >> 1)] >> ((i & 1) * 4)) & 15) - 8;
      vecs[i] = q * scales[(i / group) | 0];
    }
  }
  const vocab = new Map(tokens.map((t, i) => [t, i]));
  return { tokens, vocab, dims, vecs, unk: vocab.get('[UNK]') ?? -1 };
}

export async function loadModel(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return parseModel(new Uint8Array(await res.arrayBuffer()));
}

// --- Tokenizer: BERT's (lower-cased, accents stripped, split on whitespace and punctuation, then WordPiece) ---

const isPunct = (c) => {
  const cp = c.codePointAt(0);
  return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)
    || /\p{P}/u.test(c);
};
const isCjk = (cp) => (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x20000 && cp <= 0x2a6df)
  || (cp >= 0x2a700 && cp <= 0x2b73f) || (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf)
  || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f);

function normalize(text) {
  let out = '';
  for (const c of text) {
    const cp = c.codePointAt(0);
    if (cp === 0 || cp === 0xfffd || (/\p{C}/u.test(c) && !/[\t\n\r]/.test(c))) continue;
    if (/\s/u.test(c)) out += ' ';
    else if (isCjk(cp)) out += ` ${c} `;
    else out += c;
  }
  return out.normalize('NFD').replace(/\p{Mn}/gu, '').toLowerCase();
}

export function tokenize(model, text) {
  const ids = [];
  for (const chunk of normalize(text).split(' ')) {
    let word = '';
    const words = [];
    for (const c of chunk) {
      if (isPunct(c)) { if (word) words.push(word); words.push(c); word = ''; } else word += c;
    }
    if (word) words.push(word);
    for (const w of words) {
      const chars = Array.from(w);
      if (chars.length > 100) { ids.push(model.unk); continue; }
      const pieces = [];
      for (let start = 0; start < chars.length;) {
        let end = chars.length, id;
        for (; end > start; end--) {
          id = model.vocab.get((start ? '##' : '') + chars.slice(start, end).join(''));
          if (id !== undefined) break;
        }
        if (end === start) { pieces.length = 0; pieces.push(model.unk); break; }
        pieces.push(id);
        start = end;
      }
      ids.push(...pieces);
    }
  }
  return ids;
}

// A sentence's vector: the mean of its tokens' vectors (unknown tokens left out, at most 512 tokens), normalised.
export function embed(model, text) {
  const { dims, vecs } = model, v = new Float32Array(dims);
  const ids = tokenize(model, text).filter((id) => id !== model.unk).slice(0, 512);
  for (const id of ids) for (let d = 0; d < dims; d++) v[d] += vecs[id * dims + d];
  let norm = 0;
  for (let d = 0; d < dims; d++) norm += v[d] * v[d];
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < dims; d++) v[d] /= norm;
  return v;
}

// --- Spelling: a misspelt word breaks into word pieces that mean something else ("reprots" is rep + ##rot + ##s),
// so before embedding, each unknown word is replaced by the closest known word. ---

// Known words are the FAQ's own (preferred) and the model's whole-word tokens. `words` (words.txt) are more real
// words to leave alone, but never to correct to, since rare words would make poor guesses.
export function buildSpeller(model, entries, words = []) {
  const faq = new Map(), byLength = [];
  for (const e of entries) {
    for (const w of normalize([e.section, e.q, e.a, ...(e.alt ?? [])].join(' ')).match(/[a-z]+/g) ?? []) {
      faq.set(w, (faq.get(w) ?? 0) + 1);
    }
  }
  const known = new Set([...faq.keys(), ...model.tokens.filter((t) => /^[a-z]{2,}$/.test(t))]);
  for (const w of known) (byLength[w.length] ??= []).push(w);
  for (const w of words) known.add(w);
  return { faq, known, byLength };
}

// Edit distance counting a swap of neighbouring letters as one edit, or Infinity once it's over max.
function distance(a, b, max) {
  if (Math.abs(a.length - b.length) > max) return Infinity;
  let prev2 = null, prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    let best = i;
    for (let j = 1; j <= b.length; j++) {
      let d = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (prev2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d = Math.min(d, prev2[j - 2] + 1);
      row.push(d);
      best = Math.min(best, d);
    }
    if (best > max) return Infinity;
    prev2 = prev;
    prev = row;
  }
  return prev[b.length] <= max ? prev[b.length] : Infinity;
}

// The closest known word: fewest edits (one allowed for words of 4–5 letters, two for longer, but only to the
// FAQ's own words, so a rare real word like "reassign" doesn't become "resign"), then the same first letter
// (rarely the one mistyped), then the commonest in the FAQ. Short and known words are kept.
function correctWord(speller, word) {
  if (word.length < 4 || speller.known.has(word) || !/^[a-z]+$/.test(word)) return word;
  const max = word.length <= 5 ? 1 : 2;
  let best = word, key = [Infinity];
  for (let len = word.length - max; len <= word.length + max; len++) {
    for (const w of speller.byLength[len] ?? []) {
      const d = distance(word, w, Math.min(max, key[0]));
      if (d === Infinity || (d === 2 && !speller.faq.has(w))) continue;
      const k = [d, w[0] === word[0] ? 0 : 1, -(speller.faq.get(w) ?? 0)];
      if (k[0] < key[0] || (k[0] === key[0] && (k[1] < key[1] || (k[1] === key[1] && k[2] < key[2])))) { best = w; key = k; }
    }
  }
  return best;
}

// The question with unknown words corrected (lower-cased where changed), e.g. "can reprots exprot to csv" ->
// "can reports export to csv".
export function correct(speller, text) {
  return text.replace(/\p{L}+/gu, (w) => {
    const n = normalize(w);
    const c = correctWord(speller, n);
    return c === n ? w : c;
  });
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

const plain = (s) => s.replace(/\*\*|`/g, '');

// Embeds each entry twice: its question (with the section's name, since many questions are like "What does this
// screen show?") and its question with the answer. An entry scores by a mix of both against the question asked.
// Entries may list other ways of asking in `alt` (e.g. "do you take amex"); the closest phrasing counts.
export function buildIndex(model, entries) {
  return entries.map((e) => {
    const title = e.section ? `${e.section}: ${e.q}` : e.q;
    return { entry: e, qs: [title, ...(e.alt ?? [])].map((q) => embed(model, q)), qa: embed(model, `${title} ${plain(e.a)}`) };
  });
}

// The k best entries for a question, best first, each with its score (cosine similarity, about 0.35 or less for
// questions the FAQ doesn't answer; see eval.mjs).
export function search(model, index, question, { k = 3, mix = 0.5, filter } = {}) {
  const v = embed(model, question);
  return index
    .filter((r) => !filter || filter(r.entry))
    .map((r) => ({ entry: r.entry, score: (1 - mix) * Math.max(...r.qs.map((q) => dot(v, q))) + mix * dot(v, r.qa) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}
