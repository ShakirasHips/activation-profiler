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
    // Markdown's escapes (the model writes \\$4,000 so a renderer doesn't start maths).
    .replace(/\\([$*_#`~[\]()>+\-!.|{}\\])/g, '$1')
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

// ------------------------------------------------------------------------------------------- spoken()

// A unit after a number: [singular, plural].
const UNITS = {
  g: ['gram', 'grams'], kg: ['kilogram', 'kilograms'], mg: ['milligram', 'milligrams'], mcg: ['microgram', 'micrograms'],
  ml: ['milliliter', 'milliliters'], mL: ['milliliter', 'milliliters'], l: ['liter', 'liters'], L: ['liter', 'liters'],
  oz: ['ounce', 'ounces'], lb: ['pound', 'pounds'], lbs: ['pound', 'pounds'], tbsp: ['tablespoon', 'tablespoons'],
  Tbsp: ['tablespoon', 'tablespoons'], tsp: ['teaspoon', 'teaspoons'], cm: ['centimeter', 'centimeters'],
  mm: ['millimeter', 'millimeters'], km: ['kilometer', 'kilometers'], ft: ['foot', 'feet'], mi: ['mile', 'miles'],
  'sq ft': ['square foot', 'square feet'], 'km/h': ['kilometers per hour', 'kilometers per hour'],
  mph: ['miles per hour', 'miles per hour'], kph: ['kilometers per hour', 'kilometers per hour'],
  mpg: ['miles per gallon', 'miles per gallon'], V: ['volt', 'volts'], W: ['watt', 'watts'], kW: ['kilowatt', 'kilowatts'],
  kWh: ['kilowatt hour', 'kilowatt hours'], Hz: ['hertz', 'hertz'], kHz: ['kilohertz', 'kilohertz'],
  MHz: ['megahertz', 'megahertz'], GHz: ['gigahertz', 'gigahertz'], min: ['minute', 'minutes'], mins: ['minute', 'minutes'],
  psi: ['P.S.I.', 'P.S.I.'], hr: ['hour', 'hours'], hrs: ['hour', 'hours'], sec: ['second', 'seconds'], secs: ['second', 'seconds'],
};
const UNIT = new RegExp(String.raw`(?<![\w.])(\d+(?:\.\d+)?)\s?(${Object.keys(UNITS).sort((a, b) => b.length - a.length).map((u) => u.replace('/', '\\/')).join('|')})(?![\w-]|\.\d)`, 'g');
// Words after a number and its unit that mean it is a quantity ("500 grams of rice"), not a description ("a 16
// ounce hammer").
const AFTER_PART = new RegExp(String.raw`\b(half|halves|thirds?|quarters?|fifths?|sixths?|eighths?|twelfths?|sixteenths?|per)\s(${Object.keys(UNITS).sort((a, b) => b.length - a.length).map((u) => u.replace('/', '\\/')).join('|')})(?![\w-])`, 'g');
const DAYS = 'January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun';
const INCH = /(\d|half|thirds?|quarters?|eighths?|sixteenths?)["″](?=[\s,.;:)!?]|$)/g;
const AFTER_QUANTITY = new Set(['of', 'on', 'in', 'at', 'to', 'for', 'from', 'with', 'without', 'by', 'per', 'a', 'an', 'the',
  'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'will', 'can', 'each', 'every', 'off', 'over', 'under', 'into', 'than',
  'as', 'if', 'so', 'that', 'which', 'when', 'while', 'before', 'after', 'during', 'until', 'about', 'around', 'across',
  'between', 'below', 'above', 'daily', 'total', 'max', 'or', 'more', 'less', 'versus', 'vs', 'then', 'up', 'down', 'away',
  'should', 'would', 'could', 'may', 'might', 'must', 'it', 'you', 'they', 'we', 'this', 'these', 'those', 'there', 'here',
  // How long, wide or far: "2 inches long", "6 feet tall".
  'long', 'wide', 'tall', 'high', 'deep', 'thick', 'apart', 'old', 'heavy', 'longer', 'shorter', 'higher', 'lower', 'ahead', 'behind', 'back', 'further', 'farther', 'away']);
const CURRENCY = { $: ['dollar', 'dollars', 'cent', 'cents'], '£': ['pound', 'pounds', 'penny', 'pence'], '€': ['euro', 'euros', 'cent', 'cents'] };
const SCALE = { k: 'thousand', K: 'thousand', m: 'million', M: 'million', mm: 'million', b: 'billion', B: 'billion', bn: 'billion',
  thousand: 'thousand', million: 'million', billion: 'billion', trillion: 'trillion' };
const AMOUNT = String.raw`(\d+(?:\.\d+)?)(?:\s?(k|K|M|mm|B|bn|thousand|million|billion|trillion)\b|(?<=\d)(m|b)\b)?`;
const PARTS = { 2: ['half', 'halves'], 3: ['third', 'thirds'], 4: ['quarter', 'quarters'], 5: ['fifth', 'fifths'], 6: ['sixth', 'sixths'],
  8: ['eighth', 'eighths'], 12: ['twelfth', 'twelfths'], 16: ['sixteenth', 'sixteenths'] };
const PER = { month: 'a month', mo: 'a month', year: 'a year', yr: 'a year', week: 'a week', wk: 'a week', day: 'a day',
  night: 'a night', hour: 'an hour', hr: 'an hour', person: 'a person', kg: 'a kilogram', lb: 'a pound', serving: 'a serving' };

const isArticle = (before) => /\b(?:an?|one)\s+$/i.test(before);
function nextWord(after) {
  const m = /^\s*([A-Za-z]+)/.exec(after);
  return m && !/^[\s]*[,.;:!?)]/.test(after) ? m[1] : null;
}
// "a 16 ounce hammer" and "1 tablespoon" (one, or describing the next word), else plural.
function oneOf(number, before, after, forms) {
  const w = nextWord(after);
  const describes = w && !AFTER_QUANTITY.has(w.toLowerCase());
  return number === '1' || isArticle(before) || describes ? forms[0] : forms[1];
}

function sayMoney(sym, a, scaleA, b, scaleB, before, after) {
  const [one, many, small, smalls] = CURRENCY[sym];
  const scale = SCALE[scaleB ?? scaleA] ?? '';
  const n = b ?? a;
  if (!scale && b == null && /^0?\.\d+$/.test(n)) {
    const c = Math.round(parseFloat(n) * 100);
    return `${c} ${c === 1 ? small : smalls}`;
  }
  if (!scale && /\.\d\d$/.test(n) && b == null) {
    const [w, c] = n.split('.');
    return `${w} ${w === '1' ? one : many} and ${parseInt(c, 10)} ${c === '01' ? small : smalls}`;
  }
  const amount = b == null ? a : `${a}${scaleA && scaleA !== scaleB ? ` ${SCALE[scaleA]}` : ''} to ${b}`;
  const unit = (n === '1' && !scale && b == null) || (isArticle(before) && nextWord(after)) ? one : many;
  return `${amount}${scale ? ` ${scale}` : ''} ${unit}`;
}

function fraction(whole, n, d, before) {
  const [one, many] = PARTS[d];
  if (whole) return `${whole} and ${n === '1' ? (d === '8' ? 'an' : 'a') : n} ${n === '1' ? one : many}`;
  if (n === '1') return `${isArticle(before) ? '' : d === '8' ? 'an ' : 'a '}${one}`;
  return `${n} ${many}`;
}

function clock(h, m, ampm) {
  const t = m == null || m === '00' ? (ampm ? h : `${h} o'clock`) : m[0] === '0' ? `${h} oh ${m[1]}` : `${h} ${m}`;
  return ampm ? `${t} ${ampm[0].toUpperCase()}M` : t;
}

/** A sentence of a reply as the student voice should say it: what misaki (and so Kokoro) reads letter by letter or
 *  wrongly written out the way a person says it: ranges ("6–8" as six to eight), units ("500g" as 500 grams),
 *  temperatures, money ("$1.5M", "$20–$40", "$50,000/year"), fractions ("1 1/2 cups" as one and a half), times,
 *  abbreviations (e.g., i.e., vs., etc., approx., St., Mt., No.), arrows, "+", "2x4", "1:1" and words joined by a
 *  slash. Scored with scripts/speech_check.mjs on front-end/tests/fixtures/speech/tricky.jsonl. */
export function spoken(text) {
  let s = text
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"')
    // Thousands' commas, then a sum's minus ("2035 - 23 = 2012"), before ranges take the dash.
    .replace(/(?<=\d),(?=\d{3}(?!\d))/g, '')
    .replace(/(\d)\s+[-−]\s+(?=[$£€]?\d[^.!?]*=)/g, '$1 minus ')
    // Dates and phone numbers (three numbers or more joined by dashes) are left as they are.
    .replace(/\d+(?:[-–]\d+){2,}/g, (m) => m.replace(/[-–]/g, '‑'))
    .replace(/\b(?:e\.g\.|eg\.)(?=[\s,]|$),?/gi, 'for example,')
    .replace(/\bi\.e\.(?=[\s,]|$),?/gi, 'that is,')
    .replace(/\bvs\.?(?=\s)/gi, 'versus')
    .replace(/\betc\.(?=\s*$)/gi, 'et cetera.')
    .replace(/\betc\./gi, 'et cetera')
    .replace(/\bapprox\.?(?=\s)/gi, 'approximately')
    .replace(/\bw\/o(?=\s)/gi, 'without')
    .replace(/\bw\/(?=\s)/gi, 'with')
    .replace(/\bSt\.?(?=\s+\p{Lu})/gu, 'Saint')
    .replace(/(?<=(?:\p{Lu}\p{Ll}+|\d+(?:st|nd|rd|th))\s)St\.?(?=\s|$|[,;:])/gu, 'Street')
    .replace(/(?<=(?:\p{Lu}\p{Ll}+|\d+(?:st|nd|rd|th))\s)Ave\.?(?=\s|$|[,;:])/gu, 'Avenue')
    .replace(/(?<=\p{Lu}\p{Ll}+\s)Rd\.?(?=\s|$|[,;:])/gu, 'Road')
    .replace(/\bMt\.?(?=\s+\p{Lu})/gu, 'Mount')
    .replace(/\bNo\.\s?(?=\d)/g, 'Number ')
    // Retirement plans: "401(k)" as four oh one K.
    .replace(/\b([1-9])0([1-9])\s?\(?([kb])\)?(?![\w])/gi, (m, a, b, c) => `${a} oh ${b} ${c.toUpperCase()}`)
    .replace(/(^|\s|\()#(?=\d)/g, '$1number ')
    .replace(/\s*(?:->|→|=>)\s*/g, ', then ')
    // A ratio ("1:1") before times take the colon.
    .replace(/\b(\d+):(\d)\b(?!\d)/g, '$1 to $2')
    // Percentages and money with their ranges, then other ranges.
    .replace(/(\d+(?:\.\d+)?)\s?%\s?[-–—]\s?(\d+(?:\.\d+)?)\s?%/g, '$1 to $2 percent')
    .replace(new RegExp(String.raw`([$£€])${AMOUNT}(?:\s?(?:[-–—]|to)\s?\1?${AMOUNT})?`, 'g'), (m, sym, a, sa, sa2, b, sb, sb2, at, all) =>
      sayMoney(sym, a, sa ?? sa2, b, sb ?? sb2, all.slice(0, at), all.slice(at + m.length)))
    .replace(/(\d)\s?[-–—]\s?(?=\d)/g, '$1 to ')
    .replace(/‑/g, '-')
    .replace(new RegExp(String.raw`\b(${DAYS})\s?[-–—]\s?(?=(?:${DAYS})\b)`, 'g'), '$1 to ')
    // Temperatures and degrees ("-5°C" as minus five degrees Celsius).
    .replace(/(^|[\s(])[-−](?=\d+(?:\.\d+)?\s?°)/g, '$1minus ')
    .replace(/\s?°\s?C\b/g, ' degrees Celsius')
    .replace(/\s?°\s?F\b/g, ' degrees Fahrenheit')
    .replace(/\s?°/g, ' degrees')
    // So much a month or a year.
    .replace(/(?<=\d|dollars?|pounds?|euros?|cents?|pence)\s?\/\s?(month|mo|year|yr|week|wk|day|night|hour|hr|person|kg|lb|serving)\b/g, (m, u) => ` ${PER[u]}`)
    // Fractions: "1 1/2" as one and a half, "1/4" as a quarter, "9/10" as nine out of ten.
    .replace(/(?<![\d/])(?:(\d+)\s)?(\d{1,2})\/(\d{1,2})(?![\d/])/g, (m, whole, n, d, at, all) => {
      if (d === '10' || d === '5' || d === '100') return whole ? m : `${n} out of ${d}`;
      if (!PARTS[d] || +n >= +d) return m;
      return fraction(whole, n, d, all.slice(0, at));
    })
    // Times: "7:00 AM" as seven AM, "9:05" as nine oh five, "2-3 am" as two to three AM.
    .replace(/\b([01]?\d|2[0-3]):([0-5]\d)(?!\d|:)(?:\s?(a\.m\.|p\.m\.|am|pm|AM|PM)(?!\w))?/g, (m, h, mm, ap) => clock(h, mm, ap?.replace(/\./g, '').toLowerCase()))
    .replace(/\b(\d{1,2})\s?(a\.m\.|p\.m\.|am|pm)(?=[\s,.;:!?)]|$)/g, (m, h, ap) => `${h} ${ap[0].toUpperCase()}M`)
    // Inches: 3/16" as 3 sixteenths of an inch, 2" as 2 inches (not a quote's closing mark).
    .replace(INCH, (m, w, at, all) => {
      const before = all.slice(0, at), after = all.slice(at + m.length);
      if ((before.replace(INCH, '').match(/"/g) ?? []).length % 2) return m;
      const describes = nextWord(after) && !AFTER_QUANTITY.has(nextWord(after).toLowerCase());
      if (!/\d/.test(w)) return describes ? `${w} inch` : `${w} of an inch`;
      return `${w} ${oneOf(w.match(/\d+(?:\.\d+)?$/)[0], before, after, ['inch', 'inches'])}`;
    })
    // Units after numbers.
    .replace(UNIT, (m, n, u, at, all) => `${n} ${oneOf(n, all.slice(0, at), all.slice(at + m.length), UNITS[u])}`)
    // A range between two measures ("22 degrees Celsius – 27 degrees Celsius").
    .replace(/(?<=\b(?:Celsius|Fahrenheit|degrees|percent|dollars|pounds|euros|cents))\s?[-–—]\s?(?=[$£€]?\d)/g, ' to ')
    // A unit after a fraction ("a quarter tsp") or "per" is one of it.
    .replace(AFTER_PART, (m, w, u) => `${w} ${UNITS[u][0]}`)
    // "2x4" as two by four, "3x a day" as three times.
    .replace(/\b(\d+)(?:x| x | × )(\d+)\b/g, '$1 by $2')
    .replace(/\b(\d+)x\b/g, '$1 times')
    // "3+ liters" as three or more; "key + R" as key plus R.
    .replace(/(\d)\+(?=[\s,.;:)!?]|$)/g, '$1 or more')
    .replace(/\s\+\s/g, ' plus ')
    // Letters run into a number ("PM2.5", "V6").
    .replace(/\b([A-Z]{1,4})(?=\d)/g, '$1 ')
    // Words joined by a slash: "cheese/milk" as cheese or milk ("and/or" as it is); a spaced slash as a pause.
    .replace(/\b(\p{L}{2,})\/(\p{L}{2,})\b/gu, (m, a, b) => (a.toLowerCase() === 'and' && b.toLowerCase() === 'or' ? 'and or' : `${a} or ${b}`))
    .replace(/\s\/\s(?=[$£€]?\d[^.!?]*=)/g, ' divided by ')
    .replace(/\s+\/\s+/g, ', ')
    // A slash between a measure and the next ("165 degrees Fahrenheit/74 degrees Celsius") as a pause.
    .replace(/(?<=[\p{L}%])\/(?=[$£€]?\d)/gu, ', ');
  return s.replace(/ {2,}/g, ' ');
}
