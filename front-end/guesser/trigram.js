// The word trigram baseline in the browser: the same size as the guesser, for comparison. Reads trigram.bin,
// written by `activation-profiler web-export` (back-end/profiler/src/trigram.rs, Trigram::to_bytes, describes the file). For every
// stored context (the last two words, or one) it keeps the three most frequent next words, and backs off from two
// words to one to the most frequent words overall, as the Rust model does.
//
//   const t = await loadTrigram('trigram.bin');
//   t.suggest("I'll see you at the ")   // → { words: [...], ms }

import { splitTyped } from './guesser.js';

export async function loadTrigram(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`loading ${url}: ${res.status} ${res.statusText}`);
  return new Trigram(await res.arrayBuffer());
}

const NONE = 0xffff;

export class Trigram {
  constructor(buffer) {
    const bytes = new Uint8Array(buffer);
    if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'TRG1') throw new Error('not a trigram file');
    const [nWords, nBi, nTri, listBytes] = new Uint32Array(buffer, 4, 4);
    this.words = new TextDecoder().decode(bytes.subarray(20, 20 + listBytes)).split('\n');
    if (this.words.length !== nWords) throw new Error('trigram word list is damaged');
    this.index = new Map(this.words.map((w, i) => [w, i]));
    let at = Math.ceil((20 + listBytes) / 4) * 4;
    const take = (Type, n) => {
      const a = new Type(buffer, at, n);
      at = Math.ceil((at + a.byteLength) / 4) * 4;
      return a;
    };
    this.uni = take(Uint16Array, 3);
    this.biKeys = take(Uint16Array, nBi);
    this.biLists = take(Uint16Array, 3 * nBi);
    this.triKeys = take(Uint32Array, nTri);
    this.triLists = take(Uint16Array, 3 * nTri);
    this.bytes = buffer.byteLength;
  }

  /**
   * Up to three words for `typed` (the text before the cursor). After a space they're the next word, as the Rust
   * model predicts it. A half-typed word is completed from the stored next words that fit, then the most frequent
   * words that start with it.
   */
  suggest(typed) {
    const t0 = performance.now();
    const [context, prefix] = splitTyped(typed);
    const ws = context.match(/\p{Alphabetic}+/gu) ?? [];
    const id = (k) => (ws.length >= k ? this.index.get(ws[ws.length - k]) : undefined);
    const out = [];
    const add = (w) => {
      if (w !== NONE && out.length < 3 && !out.includes(w) && this.words[w].startsWith(prefix)) out.push(w);
    };
    const [a, b] = [id(2), id(1)];
    if (a !== undefined && b !== undefined) {
      const i = find(this.triKeys, a * 65536 + b);
      if (i >= 0) for (let j = 0; j < 3; j++) add(this.triLists[3 * i + j]);
    }
    if (b !== undefined) {
      const i = find(this.biKeys, b);
      if (i >= 0) for (let j = 0; j < 3; j++) add(this.biLists[3 * i + j]);
    }
    if (prefix) {
      // The word list is most frequent first.
      for (let w = 0; w < this.words.length && out.length < 3; w++) add(w);
    } else {
      for (const w of this.uni) add(w);
    }
    return { words: out.map((w) => this.words[w]), ms: performance.now() - t0 };
  }
}

/** Index of `key` in the ascending `keys`, or -1. */
function find(keys, key) {
  let lo = 0, hi = keys.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (keys[mid] === key) return mid;
    if (keys[mid] < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}
