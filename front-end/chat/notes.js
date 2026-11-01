// A package's notes (notes.jsonl, from make-package): passages found by their words (BM25) and given to the model
// after the question, as `back-end/profiler/src/retrieve.rs` does. On 621 Wikipedia pets questions, two passages
// of about 400 characters found this way took the 360M from 3.3% to 37.4% right; found by the router's embedder
// instead, the right passage came first a third of the time against over half.

export const NOTE_K = 2;
// The least share of a question's content words a note must cover to be given (`gate`), and whether notes are given
// at all. They aren't, since 2026-11-01: on 894 short typed questions, the 615 given Wikipedia notes at cover 0.5
// were judged 0.59 worse than without, and with Stack Exchange answers in the stores too, 958 of 991 got notes,
// judged 0.54 worse. A note helps when it answers the question (fact questions about the articles: 7% -> 32% right),
// but only about one in four found by words does, and the small model follows the rest. docs/maker.md.
export const NOTE_MIN = 0.5;
export const GIVE_NOTES = false;

const words = (text) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
// Words a question's notes aren't found by: question words, pronouns, auxiliaries and chat filler. Encyclopedia text
// rarely has them, so they weighed heavily ("what temperature should chicken be cooked to" found a barbecue passage by
// "what", "should" and "be"). retrieve.rs has the same list.
const STOP = new Set(`a an the and or but if so of to in on at by for from with about into over under as is are was were be been
being am do does did doing done have has had having can could should would will shall may might must i me my
mine we us our you your yours he him his she her they them their it its this that these those there here what
which who whom whose when where why how whats hows wheres not no yes any some all each every more most much
many lot lots very really just also too only then than get got make made go going want need know tell give take
let help please thanks thank anyone someone something anything way ways best good better tips tip idea ideas
thing things kind sort like im ive id dont doesnt cant isnt arent wont`.split(/\s+/));
const contentWords = (text) => [...new Set(words(text))].filter((w) => !STOP.has(w));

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

  /** The `k` passages sharing most of `query`'s rare words, best first: [{text, score}]. BM25, k1 1.2, b 0.75, over
   *  the query's content words. With `min`, only passages that pass `gate`, as retrieve.rs's search. */
  search(query, k = NOTE_K, min = 0) {
    const q = contentWords(query);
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
      .filter(({ i }) => min <= 0 || this.gate(query, i, min))
      .slice(0, k)
      .map(({ i, score }) => ({ text: this.passages[i].text, score }));
  }

  /** Whether passage `i` is given for `query` at least cover `min`: it covers that share of the query's content
   *  words and has at least two of them (all, if the query has fewer). With every word counted, 47% of short typed
   *  questions got notes and a fifth of those helped. */
  gate(query, i, min) {
    const n = contentWords(query).length;
    const { cover, hits } = this.coverage(query, i);
    return n > 0 && cover >= min && hits >= Math.min(2, n);
  }

  /** How much of `query` passage `i` covers (retrieve.rs's cover): the summed weight of the query's content words it
   *  has, over the query's, a word no passage has counting at the highest weight; and how many of them it has. */
  coverage(query, i) {
    const n = this.docs.length, unseen = Math.log(1 + (n + 0.5) / 0.5);
    let has = 0, all = 0, hits = 0;
    for (const w of contentWords(query)) {
      const idf = this.idf.get(w) ?? unseen;
      all += idf;
      if (this.docs[i].tf.has(w)) { has += idf; hits++; }
    }
    return { cover: all > 0 ? has / all : 0, hits };
  }

  cover(query, i) {
    return this.coverage(query, i).cover;
  }
}

/** The question, then the notes to answer it from (retrieve.rs's with_notes; unchanged without notes). */
export function withNotes(question, notes) {
  if (!notes.length) return question;
  const joined = notes.map((n) => n.split(/\s+/).filter(Boolean).join(' ')).join(' ');
  return `${question}\n\nUse this text to answer:\n"${joined}"`;
}
