// Text for the voice (voice.js): a reply, written in Markdown as it streams in, said a sentence at a time. Sentences
// are handed over as soon as they are complete, so speaking starts after the first one; list markers, headings,
// emphasis and links are dropped, a code block becomes a line saying it is on screen, and a heading or list item
// gets a full stop, so the voice pauses after it. normalise() then spells out what Kokoro would misread: years,
// times, money, decimals and titles (after kokoro-js's normalize_text, Apache-2.0).

const FENCE = /^[ \t]*```/;
// A heading, list or quote marker at the start of a line.
const MARKER = /^[ \t]*(#{1,6}[ \t]+|\d+[.)][ \t]+|[-*+][ \t]+|>[ \t]?)/;
// What could still become a marker or a code fence when more text comes.
const PARTIAL_MARKER = /^[ \t]*(#{1,6}|\d+[.)]?|[-*+>]|`{1,2})?$/;
// The end of a sentence: its punctuation and any closing quotes or brackets, then a space.
const END = /[.!?…]+["'”’)\]]*(?=\s)/g;
// Words a full stop doesn't end a sentence after.
const ABBREVIATIONS = new Set(['mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'mt', 'vs', 'etc', 'e.g', 'i.e', 'approx', 'no', 'fig', 'inc', 'ltd', 'co']);
// The longest piece said in one go; longer sentences are split at a comma.
const LONGEST = 220;

/** A line of Markdown as plain text to say: emphasis, code marks and links dropped, a full stop added if it has
 *  no closing punctuation (a heading or a list item). Empty if there is nothing to say. */
export function plain(s) {
  s = s
    .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, 'a link')
    .replace(/`([^`]*)`?/g, '$1')
    .replace(/(\*\*|__)(.*?)(\1|$)/g, '$2')
    .replace(/(^|[^\w*])[*_](?=\S)([^*_]*?\S)[*_](?![\w*])/g, '$1$2')
    .replace(/\s+/g, ' ')
    .trim()
    // A quote opened or closed with no partner (the model sometimes wraps a whole reply in quotes).
    .replace(/^["“](?=[^"”]*$)|(?<=^[^"“]*)["”]$/g, '');
  if (!/[\p{L}\p{N}]/u.test(s)) return '';
  return /[.!?…:;,]["'”’)\]]*$/.test(s) ? s : `${s}.`;
}

// Where the first sentence in `line` ends (after its punctuation), or -1.
function sentenceEnd(line) {
  for (const m of line.matchAll(END)) {
    const before = line.slice(0, m.index);
    const word = /([\p{L}.]+)$/u.exec(before)?.[1]?.toLowerCase() ?? '';
    if (m[0][0] === '.' && (ABBREVIATIONS.has(word) || /^\p{Lu}$/u.test(before.slice(-1)) && /(^|\s)\p{Lu}$/u.test(before))) continue;
    if (before.trim()) return m.index + m[0].length;
  }
  return -1;
}

// A sentence too long to say in one go, split after commas (or spaces) into pieces of at most LONGEST characters.
function pieces(s) {
  const out = [];
  while (s.length > LONGEST) {
    let at = s.lastIndexOf(', ', LONGEST);
    if (at < LONGEST / 3) at = s.lastIndexOf(' ', LONGEST);
    if (at <= 0) break;
    out.push(s.slice(0, at + 1).trim());
    s = s.slice(at + 1).trim();
  }
  if (s) out.push(s);
  return out;
}

/** The sentences of a reply as it is written: take(text) gives the ones completed since the last call, take(text,
 *  true) the rest as well, once the reply is done. `text` is the whole reply so far each time. With `early`, the
 *  reply's very first piece is given at the first comma after EARLY_WORDS words, before its sentence ends, so the
 *  voice can start sooner. `ended` counts whole sentences (a line ending counts as one). */
const EARLY_WORDS = 6;
export class Sentences {
  constructor({ early = false } = {}) {
    this.at = 0;
    this.lineStart = true;
    this.code = false;
    this.early = early;
    this.said = 0;
    this.ended = 0;
  }

  take(text, done = false) {
    const out = [];
    const say = (s) => {
      const p = plain(s);
      if (p) {
        out.push(...pieces(p));
        this.said++;
      }
      return !!p;
    };
    while (this.at < text.length) {
      const nl = text.indexOf('\n', this.at);
      const end = nl < 0 ? text.length : nl;
      const whole = nl >= 0 || done;
      const line = text.slice(this.at, end);
      const next = () => {
        this.at = nl < 0 ? text.length : nl + 1;
        this.lineStart = true;
      };
      if (this.lineStart) {
        if (FENCE.test(line)) {
          if (!whole) break;
          this.code = !this.code;
          if (this.code) out.push('I have put some code on screen.');
          next();
          continue;
        }
        if (this.code) {
          if (!whole) break;
          next();
          continue;
        }
        if (!whole && PARTIAL_MARKER.test(line)) break;
        const m = MARKER.exec(line);
        if (m) {
          this.at += m[0].length;
          this.lineStart = false;
          continue;
        }
        this.lineStart = false;
      }
      const stop = sentenceEnd(line);
      if (stop >= 0) {
        say(line.slice(0, stop));
        this.ended++;
        this.at += stop;
        while (this.at < text.length && text[this.at] === ' ') this.at++;
        continue;
      }
      if (!whole) {
        // The first piece of the reply, at a comma well into its first sentence.
        const comma = this.early && !this.said ? earlyBreak(line) : -1;
        if (comma < 0) break;
        say(line.slice(0, comma + 1));
        this.at += comma + 1;
        while (this.at < text.length && text[this.at] === ' ') this.at++;
        continue;
      }
      // A line that ends without a full stop counts as a sentence; an empty one, or the rest of one after its last
      // full stop, doesn't.
      if (say(line)) this.ended++;
      next();
    }
    return out;
  }
}

/** Where `line` (a sentence not yet finished) has a comma after at least EARLY_WORDS words, followed by more of it:
 *  -1 if nowhere yet. */
function earlyBreak(line) {
  for (let at = line.indexOf(', '); at >= 0; at = line.indexOf(', ', at + 1)) {
    if (line.slice(0, at).trim().split(/\s+/).length >= EARLY_WORDS) return at;
  }
  return -1;
}

/** A whole reply as text to say, sentence by sentence. */
export function sentences(text) {
  return new Sentences().take(text, true);
}

// Years ("1990" as nineteen ninety), times ("4:05" as four oh five) and numbers that are neither, left alone.
function yearOrTime(n) {
  if (n.includes('.')) return n;
  if (n.includes(':')) {
    const [h, m] = n.split(':').map(Number);
    return m === 0 ? `${h} o'clock` : m < 10 ? `${h} oh ${m}` : `${h} ${m}`;
  }
  const year = parseInt(n.slice(0, 4), 10);
  if (year < 1100 || year % 1000 < 10) return n;
  const left = n.slice(0, 2), right = parseInt(n.slice(2, 4), 10), s = n.endsWith('s') ? 's' : '';
  if (year % 1000 >= 100 && year % 1000 <= 999) {
    if (right === 0) return `${left} hundred${s}`;
    if (right < 10) return `${left} oh ${right}${s}`;
  }
  return `${left} ${right}${s}`;
}

// "$5" as five dollars, "£3.50" as three pounds and fifty pence.
function money(m) {
  const unit = m[0] === '$' ? 'dollar' : 'pound';
  const amount = m.slice(1);
  if (Number.isNaN(Number(amount))) return `${amount} ${unit}s`;
  if (!amount.includes('.')) return `${amount} ${unit}${amount === '1' ? '' : 's'}`;
  const [whole, part] = amount.split('.');
  const cents = parseInt(part.padEnd(2, '0'), 10);
  const small = m[0] === '$' ? (cents === 1 ? 'cent' : 'cents') : cents === 1 ? 'penny' : 'pence';
  return `${whole} ${unit}${whole === '1' ? '' : 's'} and ${cents} ${small}`;
}

// "3.14" as three point one four.
function point(n) {
  const [whole, part] = n.split('.');
  return `${whole} point ${part.split('').join(' ')}`;
}

/** Text as Kokoro should read it: curly quotes straightened, titles, years, times, money, decimals and ranges
 *  ("3-5" as three to five) written out. */
export function normalise(text) {
  return text
    .replace(/[‘’]/g, "'")
    .replace(/[“”«»]/g, '"')
    .replace(/[^\S \n]/g, ' ')
    .replace(/ {2,}/g, ' ')
    .replace(/\bD[Rr]\.(?= [A-Z])/g, 'Doctor')
    .replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g, 'Mister')
    .replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g, 'Miss')
    .replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g, 'Mrs')
    .replace(/\betc\.(?! [A-Z])/gi, 'etc')
    .replace(/\b(y)eah?\b/gi, "$1e'a")
    .replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g, yearOrTime)
    .replace(/(?<=\d),(?=\d)/g, '')
    .replace(/[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi, money)
    .replace(/\d*\.\d+/g, point)
    .replace(/(?<=\d)-(?=\d)/g, ' to ')
    .replace(/(?<=\d)S/g, ' S')
    .replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g, "'S")
    .replace(/(?<=X')S\b/g, 's')
    .replace(/(?:[A-Za-z]\.){2,} [a-z]/g, (m) => m.replace(/\./g, '-'))
    .replace(/(?<=[A-Z])\.(?=[A-Z])/gi, '-')
    .trim();
}
