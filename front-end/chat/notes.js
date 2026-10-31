// A package's notes (notes.jsonl, from make-package): passages found by their words (BM25) and given to the model
// after the question, as `back-end/profiler/src/retrieve.rs` does. On 621 Wikipedia pets questions, two passages
// of about 400 characters found this way took the 360M from 3.3% to 37.4% right; found by the router's embedder
// instead, the right passage came first a third of the time against over half.

export const NOTE_K = 2;
// The least share of a question a note must cover to be given (`cover`). Given with every question, Wikipedia notes
// made the packages' answers to forum questions worse (judged -0.38 on 400); at 0.5, 11 of those 400 got notes and
// the judge saw no difference, while fact questions about the articles still got theirs. With the first stores,
// 27 of 500 typed chat questions got notes at 0.5 and were judged 0.86 worse: the stores held off-topic articles
// the search had found (a tomato-watering question got a passage of O.J. Simpson's book). With the stores cleaned
// (scripts/wiki_relevance.py), 10 of 500 do, judged +0.28 [-0.09, +0.68]. docs/maker.md.
export const NOTE_MIN = 0.5;

const words = (text) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

/** The text a passage is found by: its question or its document's title, then itself (retrieve.rs's key_text). */
function keyText(p) {
  if (p.question) return `${p.question}\n${p.text}`;
  const at = p.source.indexOf(': ');
  return `${at >= 0 ? p.source.slice(at + 2) : ''}\n${p.text}`;
}

export class Notes {
  /** `jsonl`: notes.jsonl's text, a passage ({text, source, question?}) a line. */
  constructor(jsonl) {
    this.passages = jsonl.split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
    this.docs = [];
    const df = new Map();
    for (const p of this.passages) {
      const tf = new Map();
      const w = words(keyText(p));
      for (const x of w) tf.set(x, (tf.get(x) ?? 0) + 1);
      for (const x of tf.keys()) df.set(x, (df.get(x) ?? 0) + 1);
      this.docs.push({ tf, len: w.length });
    }
    const n = this.docs.length;
    this.avgLen = this.docs.reduce((s, d) => s + d.len, 0) / Math.max(n, 1);
    this.idf = new Map([...df].map(([w, d]) => [w, Math.log(1 + (n - d + 0.5) / (d + 0.5))]));
  }

  /** The `k` passages sharing most of `query`'s rare words, best first: [{text, score}]. BM25, k1 1.2, b 0.75.
   *  With `min`, only passages covering at least that share of the query (`cover`), as retrieve.rs's search. */
  search(query, k = NOTE_K, min = 0) {
    const q = [...new Set(words(query))];
    const out = [];
    this.docs.forEach(({ tf, len }, i) => {
      let s = 0;
      for (const w of q) {
        const f = tf.get(w), idf = this.idf.get(w);
        if (f && idf) s += (idf * f * 2.2) / (f + 1.2 * (0.25 + (0.75 * len) / this.avgLen));
      }
      if (s > 0) out.push({ i, score: s });
    });
    return out
      .sort((a, b) => b.score - a.score)
      .filter(({ i }) => min <= 0 || this.cover(query, i) >= min)
      .slice(0, k)
      .map(({ i, score }) => ({ text: this.passages[i].text, score }));
  }

  /** How much of `query` passage `i` covers (retrieve.rs's cover): the summed weight of the query's distinct words
   *  it has, over the query's, a word no passage has counting at the highest weight. A long post covers little of
   *  any passage; a short question about something one names, most of it. */
  cover(query, i) {
    const n = this.docs.length, unseen = Math.log(1 + (n + 0.5) / 0.5);
    let has = 0, all = 0;
    for (const w of new Set(words(query))) {
      const idf = this.idf.get(w) ?? unseen;
      all += idf;
      if (this.docs[i].tf.has(w)) has += idf;
    }
    return all > 0 ? has / all : 0;
  }
}

/** The question, then the notes to answer it from (retrieve.rs's with_notes; unchanged without notes). */
export function withNotes(question, notes) {
  if (!notes.length) return question;
  const joined = notes.map((n) => n.split(/\s+/).filter(Boolean).join(' ')).join(' ');
  return `${question}\n\nUse this text to answer:\n"${joined}"`;
}
