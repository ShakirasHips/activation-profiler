// A package's notes (notes.jsonl, from make-package): passages found by their words (BM25) and given to the model
// after the question, as `back-end/profiler/src/retrieve.rs` does. On 621 Wikipedia pets questions, two passages
// of about 400 characters found this way took the 360M from 3.3% to 37.4% right; found by the router's embedder
// instead, the right passage came first a third of the time against over half.

export const NOTE_K = 2;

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

  /** The `k` passages sharing most of `query`'s rare words, best first: [{text, score}]. BM25, k1 1.2, b 0.75. */
  search(query, k = NOTE_K) {
    const q = [...new Set(words(query))];
    const out = [];
    this.docs.forEach(({ tf, len }, i) => {
      let s = 0;
      for (const w of q) {
        const f = tf.get(w), idf = this.idf.get(w);
        if (f && idf) s += (idf * f * 2.2) / (f + 1.2 * (0.25 + (0.75 * len) / this.avgLen));
      }
      if (s > 0) out.push({ text: this.passages[i].text, score: s });
    });
    return out.sort((a, b) => b.score - a.score).slice(0, k);
  }
}

/** The question, then the notes to answer it from (retrieve.rs's with_notes; unchanged without notes). */
export function withNotes(question, notes) {
  if (!notes.length) return question;
  const joined = notes.map((n) => n.split(/\s+/).filter(Boolean).join(' ')).join(' ');
  return `${question}\n\nUse this text to answer:\n"${joined}"`;
}
