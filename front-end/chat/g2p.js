// Text to Kokoro's phonemes (US English) for the student voice: misaki's G2P (github.com/hexgrad/misaki, en.py,
// Apache-2.0), which Kokoro and the student's training data used, ported. Pronunciations come from misaki's
// dictionaries plus the words they lack as the training data's converter said them (voice/lexicon.py), since the page
// can't run its eSpeak fallback. Two things differ from misaki: spaCy's tokenizer and part-of-speech tags are
// replaced by rules (tag() below; tags matter for a few hundred words such as "use", "read" and "record"), and a
// word in no dictionary is split into two known words if it can be, else spelled out.

const DIPHTHONGS = new Set('AIOQWYʤʧ');
const PUNCTS = new Set(';:,.!?—…"“”');
const NON_QUOTE_PUNCTS = new Set([...PUNCTS].filter((p) => !'"“”'.includes(p)));
const SUBTOKEN_JUNKS = new Set("',-._‘’/");
const PUNCT_TAGS = new Set(['.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'NFP']);
const PUNCT_TAG_PHONEMES = { '-LRB-': '(', '-RRB-': ')', '``': '“', '""': '”', "''": '”' };
const CONSONANTS = new Set('bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ');
const US_TAUS = new Set('AIOWYiuæɑəɛɪɹʊʌ');
const CURRENCIES = { $: ['dollar', 'cent'], '£': ['pound', 'pence'], '€': ['euro', 'cent'] };
const ORDINALS = new Set(['st', 'nd', 'rd', 'th']);
const ADD_SYMBOLS = { '.': 'dot', '/': 'slash' };
const SYMBOLS = { '%': 'percent', '&': 'and', '+': 'plus', '@': 'at' };
// Symbols eSpeak (the training data's fallback) read as words.
const SPOKEN = { '=': 'equals', '/': 'slash', '×': 'times', '°': 'degrees', '~': 'about' };
const PRIMARY = 'ˈ';
const SECONDARY = 'ˌ';
const STRESSES = 'ˌˈ';
const VOWELS = new Set('AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ');
const SUBTOKEN = /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$/gu;

const isAlpha = (s) => s.length > 0 && /^\p{L}+$/u.test(s);
const isDigit = (s) => /^[0-9]+$/.test(s);
const isLower = (s) => s === s.toLowerCase();
const capitalize = (s) => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
const lexiconOrds = (s) => /^['\-A-Za-z]*$/.test(s);
const any = (s, set) => [...s].some((c) => set.has(c));
const hasStress = (ps) => ps.includes(PRIMARY) || ps.includes(SECONDARY);

function stressWeight(ps) {
  return ps ? [...ps].reduce((n, c) => n + (DIPHTHONGS.has(c) ? 2 : 1), 0) : 0;
}

function restress(ps) {
  const ips = [...ps].map((p, i) => [i, p]);
  for (let i = 0; i < ips.length; i++) {
    if (!STRESSES.includes(ips[i][1])) continue;
    const j = ips.slice(i).find(([, v]) => VOWELS.has(v));
    if (j) ips[i] = [j[0] - 0.5, ips[i][1]];
  }
  return ips.sort((a, b) => a[0] - b[0]).map(([, p]) => p).join('');
}

function applyStress(ps, stress) {
  if (stress == null || ps == null) return ps;
  if (stress < -1) return ps.replaceAll(PRIMARY, '').replaceAll(SECONDARY, '');
  if (stress === -1 || ((stress === 0 || stress === -0.5) && ps.includes(PRIMARY))) return ps.replaceAll(SECONDARY, '').replaceAll(PRIMARY, SECONDARY);
  if ((stress === 0 || stress === 0.5 || stress === 1) && !hasStress(ps)) return any(ps, VOWELS) ? restress(SECONDARY + ps) : ps;
  if (stress >= 1 && !ps.includes(PRIMARY) && ps.includes(SECONDARY)) return ps.replaceAll(SECONDARY, PRIMARY);
  if (stress > 1 && !hasStress(ps)) return any(ps, VOWELS) ? restress(PRIMARY + ps) : ps;
  return ps;
}

function parentTag(tag) {
  if (tag == null) return tag;
  if (tag.startsWith('VB')) return 'VERB';
  if (tag.startsWith('NN')) return 'NOUN';
  if (tag.startsWith('ADV') || tag.startsWith('RB')) return 'ADV';
  if (tag.startsWith('ADJ') || tag.startsWith('JJ')) return 'ADJ';
  return tag;
}

// num2words (English) as misaki uses it: cardinal, ordinal, year and decimals.
const ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
  'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const SCALES = ['', 'thousand', 'million', 'billion', 'trillion', 'quadrillion', 'quintillion'];

function under1000(n) {
  const out = [];
  if (n >= 100) out.push(ONES[Math.floor(n / 100)], 'hundred');
  const r = n % 100;
  if (r && n >= 100) out.push('and');
  if (r >= 20) out.push(TENS[Math.floor(r / 10)] + (r % 10 ? '-' + ONES[r % 10] : ''));
  else if (r || n < 100) out.push(ONES[r]);
  return out.join(' ');
}

function cardinal(n) {
  n = BigInt(n);
  if (n < 0n) return 'minus ' + cardinal(-n);
  if (n < 1000n) return under1000(Number(n));
  const groups = [];
  for (let x = n; x > 0n; x /= 1000n) groups.push(Number(x % 1000n));
  const parts = [];
  for (let i = groups.length - 1; i >= 0; i--) {
    if (!groups[i]) continue;
    parts.push((i === 0 && groups[i] < 100 && parts.length ? 'and ' : '') + under1000(groups[i]) + (i ? ' ' + SCALES[i] : ''));
  }
  return parts.join(', ');
}

function ordinal(n) {
  const words = cardinal(n);
  const m = words.match(/^(.*?)([a-z]+)$/);
  const [, head, last] = m;
  const special = { one: 'first', two: 'second', three: 'third', five: 'fifth', eight: 'eighth', nine: 'ninth', twelve: 'twelfth' };
  const ord = special[last] ?? (last.endsWith('y') ? last.slice(0, -1) + 'ieth' : last + 'th');
  return head + ord;
}

function year(n) {
  const high = Math.floor(n / 100), low = n % 100;
  if (high === 0 || (high % 10 === 0 && low < 10) || high >= 100) return cardinal(n);
  return `${cardinal(high)} ${low === 0 ? 'hundred' : low < 10 ? 'oh-' + cardinal(low) : cardinal(low)}`;
}

function decimal(s) {
  // num2words(float(s)): the whole part, then each digit after the point (trailing zeros dropped, as a float's).
  let [whole, frac = ''] = String(parseFloat(s)).split('.');
  frac = frac.replace(/0+$/, '');
  return cardinal(whole || 0) + (frac ? ' point ' + [...frac].map((d) => ONES[+d]).join(' ') : '');
}

const tk = (text, tag, whitespace, extra = {}) => ({ text, tag, whitespace, phonemes: null, isHead: true, alias: null, stress: null,
  currency: null, numFlags: '', prespace: false, ...extra });

function mergeTokens(tokens, unk) {
  const stress = new Set(tokens.map((t) => t.stress).filter((s) => s != null));
  const currency = tokens.map((t) => t.currency).filter((c) => c != null);
  let phonemes = null;
  if (unk != null) {
    phonemes = '';
    for (const t of tokens) {
      if (t.prespace && phonemes && !/\s$/.test(phonemes) && t.phonemes) phonemes += ' ';
      phonemes += t.phonemes == null ? unk : t.phonemes;
    }
  }
  const weight = (t) => [...t.text].reduce((n, c) => n + (c === c.toLowerCase() ? 1 : 2), 0);
  return tk(tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + tokens.at(-1).text,
    tokens.reduce((a, b) => (weight(b) > weight(a) ? b : a)).tag, tokens.at(-1).whitespace, {
      phonemes, isHead: tokens[0].isHead, stress: stress.size === 1 ? [...stress][0] : null,
      currency: currency.length ? currency.sort().at(-1) : null,
      numFlags: [...new Set(tokens.flatMap((t) => [...t.numFlags]))].sort().join(''), prespace: tokens[0].prespace,
    });
}

/** A dictionary as voice/lexicon.py writes it, searched in place: "word\tphonemes" lines sorted by UTF-16 code
 *  units, from `from` to `to` in `text`. */
class Words {
  constructor(text, from, to) {
    const starts = [];
    for (let at = from; at < to; at = text.indexOf('\n', at) + 1 || to) starts.push(at);
    Object.assign(this, { text, starts: Uint32Array.from(starts), to, parsed: new Map() });
  }

  static fromObject(d) {
    const keys = Object.keys(d).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const text = keys.map((k) => `${k}\t${typeof d[k] === 'string' ? d[k] : JSON.stringify(d[k])}\n`).join('');
    return new Words(text, 0, text.length);
  }

  /** The entry for exactly `key`, or undefined. */
  exact(key) {
    let lo = 0, hi = this.starts.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1, at = this.starts[mid];
      const tab = this.text.indexOf('\t', at);
      const k = this.text.slice(at, tab);
      if (k === key) {
        const end = this.text.indexOf('\n', tab);
        const v = this.text.slice(tab + 1, end < 0 || end > this.to ? this.to : end);
        if (v[0] !== '{') return v;
        if (!this.parsed.has(key)) this.parsed.set(key, JSON.parse(v));
        return this.parsed.get(key);
      }
      if (k < key) lo = mid + 1;
      else hi = mid - 1;
    }
    return undefined;
  }

  /** As misaki's grown dictionary: a word of two letters or more is also found capitalised if it is stored in lower
   *  case, and in lower case if it is stored capitalised. */
  get(w) {
    const v = this.exact(w);
    if (v !== undefined || w.length < 2) return v;
    const lower = w.toLowerCase();
    if (w !== lower && w === capitalize(w) && lower !== capitalize(lower)) return this.exact(lower);
    if (w === lower) return this.exact(capitalize(w));
    return undefined;
  }

  has(w) {
    return this.get(w) !== undefined;
  }
}

/** The dictionaries in lexicon.txt (voice/lexicon.py), each a "#name" line and its words. */
export function parseLexicon(text) {
  const nl = text.indexOf('\n');
  const out = JSON.parse(text.slice(0, nl));
  const marks = [...text.matchAll(/^#(\w+)\n/gm)];
  marks.forEach((m, i) => {
    const from = m.index + m[0].length, to = i + 1 < marks.length ? marks[i + 1].index : text.length;
    out[m[1]] = new Words(text, from, to);
  });
  return out;
}

class Lexicon {
  /** `gold`, `silver` and `extra`: Words (parseLexicon's), or plain objects of word to phonemes. */
  constructor({ gold, silver, extra }) {
    const words = (d) => (d instanceof Words ? d : Words.fromObject(d ?? {}));
    this.golds = words(gold);
    this.silvers = words(silver);
    this.extra = words(extra);
  }

  getNNP(word) {
    const ps = [...word].filter(isAlpha).map((c) => this.golds.get(c.toUpperCase()));
    if (ps.some((p) => p == null)) return [null, null];
    const s = applyStress(ps.join(''), 0);
    const i = s.lastIndexOf(SECONDARY);
    return [i < 0 ? s : s.slice(0, i) + PRIMARY + s.slice(i + 1), 3];
  }

  specialCase(word, tag, stress, ctx) {
    if (tag === 'ADD' && word in ADD_SYMBOLS) return this.lookup(ADD_SYMBOLS[word], null, -0.5, ctx);
    if (word in SYMBOLS) return this.lookup(SYMBOLS[word], null, null, ctx);
    const stripped = word.replace(/^\.+|\.+$/g, '');
    if (stripped.includes('.') && isAlpha(word.replaceAll('.', '')) && Math.max(...word.split('.').map((p) => p.length)) < 3) return this.getNNP(word);
    if (word === 'a' || word === 'A') return [tag === 'DT' ? 'ɐ' : 'ˈA', 4];
    if (['am', 'Am', 'AM'].includes(word)) {
      if (tag.startsWith('NN')) return this.getNNP(word);
      if (ctx.futureVowel == null || word !== 'am' || (stress && stress > 0)) return [this.golds.get('am'), 4];
      return ['ɐm', 4];
    }
    if (['an', 'An', 'AN'].includes(word)) {
      if (word === 'AN' && tag.startsWith('NN')) return this.getNNP(word);
      return ['ɐn', 4];
    }
    if (word === 'I' && tag === 'PRP') return [`${SECONDARY}I`, 4];
    if (['by', 'By', 'BY'].includes(word) && parentTag(tag) === 'ADV') return ['bˈI', 4];
    if (word === 'to' || word === 'To' || (word === 'TO' && (tag === 'TO' || tag === 'IN'))) {
      return [ctx.futureVowel == null ? this.golds.get('to') : ctx.futureVowel ? 'tʊ' : 'tə', 4];
    }
    if (word === 'in' || word === 'In' || (word === 'IN' && tag !== 'NNP')) {
      return [(ctx.futureVowel == null || tag !== 'IN' ? PRIMARY : '') + 'ɪn', 4];
    }
    if (word === 'the' || word === 'The' || (word === 'THE' && tag === 'DT')) return [ctx.futureVowel === true ? 'ði' : 'ðə', 4];
    if (tag === 'IN' && /^vs\.?$/i.test(word)) return this.lookup('versus', null, null, ctx);
    if (['used', 'Used', 'USED'].includes(word)) {
      const u = this.golds.get('used');
      return [(tag === 'VBD' || tag === 'JJ') && ctx.futureTo ? u.VBD : u.DEFAULT, 4];
    }
    return [null, null];
  }

  isKnown(word) {
    if (this.golds.has(word) || word in SYMBOLS || this.silvers.has(word)) return true;
    if (!isAlpha(word) || !lexiconOrds(word)) return false;
    if (word.length === 1) return true;
    if (word === word.toUpperCase() && this.golds.has(word.toLowerCase())) return true;
    return word.slice(1) === word.slice(1).toUpperCase();
  }

  lookup(word, tag, stress, ctx) {
    let isNNP = null;
    if (word === word.toUpperCase() && !this.golds.has(word)) {
      word = word.toLowerCase();
      isNNP = tag === 'NNP';
    }
    let ps = this.golds.get(word) ?? null, rating = 4;
    if (ps == null && !isNNP) [ps, rating] = [this.silvers.get(word) ?? null, 3];
    if (ps && typeof ps === 'object') {
      if (ctx && ctx.futureVowel == null && 'None' in ps) tag = 'None';
      else if (!(tag in ps)) tag = parentTag(tag);
      ps = tag in ps ? ps[tag] : ps.DEFAULT;
    }
    if (ps == null || (isNNP && !ps.includes(PRIMARY))) {
      const [p, r] = this.getNNP(word);
      if (p != null) return [p, r];
    }
    return [applyStress(ps, stress), rating];
  }

  _s(stem) {
    if (!stem) return null;
    if ('ptkfθ'.includes(stem.at(-1))) return stem + 's';
    if ('szʃʒʧʤ'.includes(stem.at(-1))) return stem + 'ᵻz';
    return stem + 'z';
  }

  stemS(word, tag, stress, ctx) {
    if (word.length < 3 || !word.endsWith('s')) return [null, null];
    let stem;
    if (!word.endsWith('ss') && this.isKnown(word.slice(0, -1))) stem = word.slice(0, -1);
    else if ((word.endsWith("'s") || (word.length > 4 && word.endsWith('es') && !word.endsWith('ies'))) && this.isKnown(word.slice(0, -2))) stem = word.slice(0, -2);
    else if (word.length > 4 && word.endsWith('ies') && this.isKnown(word.slice(0, -3) + 'y')) stem = word.slice(0, -3) + 'y';
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._s(ps), rating];
  }

  _ed(stem) {
    if (!stem) return null;
    const last = stem.at(-1);
    if ('pkfθʃsʧ'.includes(last)) return stem + 't';
    if (last === 'd') return stem + 'ᵻd';
    if (last !== 't') return stem + 'd';
    if (stem.length < 2) return stem + 'ɪd';
    if (US_TAUS.has(stem.at(-2))) return stem.slice(0, -1) + 'ɾᵻd';
    return stem + 'ᵻd';
  }

  stemEd(word, tag, stress, ctx) {
    if (word.length < 4 || !word.endsWith('d')) return [null, null];
    let stem;
    if (!word.endsWith('dd') && this.isKnown(word.slice(0, -1))) stem = word.slice(0, -1);
    else if (word.length > 4 && word.endsWith('ed') && !word.endsWith('eed') && this.isKnown(word.slice(0, -2))) stem = word.slice(0, -2);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ed(ps), rating];
  }

  _ing(stem) {
    if (!stem) return null;
    if (stem.length > 1 && stem.at(-1) === 't' && US_TAUS.has(stem.at(-2))) return stem.slice(0, -1) + 'ɾɪŋ';
    return stem + 'ɪŋ';
  }

  stemIng(word, tag, stress, ctx) {
    if (word.length < 5 || !word.endsWith('ing')) return [null, null];
    let stem;
    if (word.length > 5 && this.isKnown(word.slice(0, -3))) stem = word.slice(0, -3);
    else if (this.isKnown(word.slice(0, -3) + 'e')) stem = word.slice(0, -3) + 'e';
    else if (word.length > 5 && /([bcdgklmnprstvxz])\1ing$|cking$/.test(word) && this.isKnown(word.slice(0, -4))) stem = word.slice(0, -4);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ing(ps), rating];
  }

  getWord(word, tag, stress, ctx) {
    const sc = this.specialCase(word, tag, stress, ctx);
    if (sc[0] != null) return sc;
    const wl = word.toLowerCase();
    if (word.length > 1 && isAlpha(word.replaceAll("'", '')) && word !== wl && (tag !== 'NNP' || word.length > 7) &&
        !this.golds.has(word) && !this.silvers.has(word) && (word === word.toUpperCase() || word.slice(1) === word.slice(1).toLowerCase()) &&
        (this.golds.has(wl) || this.silvers.has(wl) || [this.stemS, this.stemEd, this.stemIng].some((fn) => fn.call(this, wl, tag, stress, ctx)[0]))) {
      word = wl;
    }
    if (this.isKnown(word)) return this.lookup(word, tag, stress, ctx);
    if (word.endsWith("s'") && this.isKnown(word.slice(0, -2) + "'s")) return this.lookup(word.slice(0, -2) + "'s", tag, stress, ctx);
    if (word.endsWith("'") && this.isKnown(word.slice(0, -1))) return this.lookup(word.slice(0, -1), tag, stress, ctx);
    for (const [fn, s] of [[this.stemS, stress], [this.stemEd, stress], [this.stemIng, stress == null ? 0.5 : stress]]) {
      const r = fn.call(this, word, tag, s, ctx);
      if (r[0] != null) return r;
    }
    return [null, null];
  }

  static isCurrency(word) {
    if (!word.includes('.')) return true;
    if (word.split('.').length > 2) return false;
    return word.split('.')[1].length < 3;
  }

  getNumber(word, currency, isHead, numFlags) {
    const sm = word.match(/[a-z']+$/);
    const suffix = sm ? sm[0] : null;
    if (suffix) word = word.slice(0, -suffix.length);
    const result = [];
    if (word.startsWith('-')) {
      result.push(this.lookup('minus', null, null, null));
      word = word.slice(1);
    }
    const extend = (num, first = true, escape = false) => {
      const splits = (escape ? num : cardinal(num)).split(/[^a-z]+/);
      splits.forEach((w, i) => {
        if (w !== 'and' || numFlags.includes('&')) {
          if (first && i === 0 && splits.length > 1 && w === 'one' && numFlags.includes('a')) result.push(['ə', 4]);
          else result.push(this.lookup(w, null, w === 'point' ? -2 : null, null));
        } else if (w === 'and' && numFlags.includes('n') && result.length) result[result.length - 1] = [result.at(-1)[0] + 'ən', result.at(-1)[1]];
      });
    };
    if (isDigit(word) && ORDINALS.has(suffix)) extend(ordinal(word), true, true);
    else if (!result.length && word.length === 4 && !(currency in CURRENCIES) && isDigit(word)) extend(year(+word), true, true);
    else if (!isHead && !word.includes('.')) {
      const num = word.replaceAll(',', '');
      if (num[0] === '0' || num.length > 3) [...num].forEach((n) => extend(n, false));
      else if (num.length === 3 && !num.endsWith('00')) {
        extend(num[0]);
        if (num[1] === '0') {
          result.push(this.lookup('O', null, -2, null));
          extend(num[2], false);
        } else extend(num.slice(1), false);
      } else extend(num);
    } else if (word.split('.').length > 2 || !isHead) {
      let first = true;
      for (const num of word.replaceAll(',', '').split('.')) {
        if (!num) continue;
        if (num[0] === '0' || (num.length !== 2 && [...num.slice(1)].some((n) => n !== '0'))) [...num].forEach((n) => extend(n, false));
        else extend(num, first);
        first = false;
      }
    } else if (currency in CURRENCIES && Lexicon.isCurrency(word)) {
      let pairs = word.replaceAll(',', '').split('.').map((n, i) => [n ? +n : 0, CURRENCIES[currency][i]]).filter((p) => p[1]);
      if (pairs.length > 1) {
        if (pairs[1][0] === 0) pairs = pairs.slice(0, 1);
        else if (pairs[0][0] === 0) pairs = pairs.slice(1);
      }
      pairs.forEach(([num, unit], i) => {
        if (i > 0) result.push(this.lookup('and', null, null, null));
        extend(num, i === 0);
        result.push(Math.abs(num) !== 1 && unit !== 'pence' ? this.stemS(unit + 's', null, null, null) : this.lookup(unit, null, null, null));
      });
    } else {
      if (isDigit(word)) word = cardinal(word);
      else if (!word.includes('.')) word = ORDINALS.has(suffix) ? ordinal(word.replaceAll(',', '')) : cardinal(word.replaceAll(',', ''));
      else {
        word = word.replaceAll(',', '');
        word = word[0] === '.' ? 'point ' + [...word.slice(1)].map((n) => cardinal(n)).join(' ') : decimal(word);
      }
      extend(word, true, true);
    }
    if (!result.length || result.some(([p]) => p == null)) return [null, null];
    const ps = result.map(([p]) => p).join(' ');
    const rating = Math.min(...result.map(([, r]) => r));
    if (suffix === 's' || suffix === "'s") return [this._s(ps), rating];
    if (suffix === 'ed' || suffix === "'d") return [this._ed(ps), rating];
    if (suffix === 'ing') return [this._ing(ps), rating];
    return [ps, rating];
  }

  appendCurrency(ps, currency) {
    if (!currency) return ps;
    const c = CURRENCIES[currency];
    const s = c ? this.stemS(c[0] + 's', null, null, null)[0] : null;
    return s ? `${ps} ${s}` : ps;
  }

  static isNumber(word, isHead) {
    if (![...word].some((c) => isDigit(c))) return false;
    for (const s of ['ing', "'d", 'ed', "'s", ...ORDINALS, 's']) {
      if (word.endsWith(s)) {
        word = word.slice(0, -s.length);
        break;
      }
    }
    return [...word].every((c, i) => isDigit(c) || c === ',' || c === '.' || (isHead && i === 0 && c === '-'));
  }

  call(t, ctx) {
    let word = (t.alias ?? t.text).replaceAll('‘', "'").replaceAll('’', "'").normalize('NFKC');
    const stress = word === word.toLowerCase() ? null : word === word.toUpperCase() ? 2 : 0.5;
    const [ps, rating] = this.getWord(word, t.tag, stress, ctx);
    if (ps != null) return [applyStress(this.appendCurrency(ps, t.currency), t.stress), rating];
    if (Lexicon.isNumber(word, t.isHead)) {
      const [p, r] = this.getNumber(word, t.currency, t.isHead, t.numFlags);
      return [applyStress(p, t.stress), r];
    }
    return [null, null];
  }

  /** Where misaki asks eSpeak: the words voice/lexicon.py worked out, then two known words, then the letters. */
  fallback(t) {
    const w = t.text.replaceAll('’', "'");
    // getWord, not lookup: "degrees" and "times" are found from their stems, and lookup spelled them letter by letter.
    if (w in SPOKEN) return this.getWord(SPOKEN[w], null, null, { futureVowel: null, futureTo: false });
    const known = this.extra.exact(w) ?? this.extra.exact(w.toLowerCase()) ?? this.extra.exact(capitalize(w));
    if (known) return [known, 1];
    // A word with accents the dictionaries lack ("sauté", "Düsseldorf"), as its letters without them.
    const plainLetters = w.normalize('NFD').replace(/\p{M}/gu, '');
    if (plainLetters !== w && /^[\p{L}'-]+$/u.test(plainLetters) && /^[\x00-\x7f]+$/.test(plainLetters)) {
      const t2 = { ...t, text: plainLetters };
      const [ps] = this.call(t2, { futureVowel: null, futureTo: false });
      if (ps != null) return [ps, 2];
      return this.fallback(t2);
    }
    if (/^\p{L}+$/u.test(w) && w.length >= 6) {
      const ctx = { futureVowel: null, futureTo: false };
      for (let i = w.length - 3; i >= 3; i--) {
        const [a] = this.getWord(w.slice(0, i), 'X', null, ctx), [b] = this.getWord(w.slice(i).toLowerCase(), 'X', null, ctx);
        if (a && b && w.slice(0, i).length > 2) return [applyStress(a, -1) === a ? a + b : applyStress(a, -0.5) + b, 1];
      }
    }
    return lexiconOrds(w) ? this.getNNP(w) : [null, null];
  }
}

// ------------------------------------------------------------------------------------------- tokens and tags

const OPEN = '"\'“‘([{';
const CLOSE = '.,!?;:)]}"\'”’…%';
const MODALS = new Set(['to', 'will', 'would', 'can', 'could', 'should', 'must', 'may', 'might', 'shall', 'do', 'does', 'did',
  "don't", "doesn't", "didn't", "can't", "won't", "wouldn't", "couldn't", "shouldn't", "let's", 'please', 'i', 'you', 'we', 'they',
  "i'll", "you'll", "we'll", "they'll", "i'd", "you'd", "we'd", "they'd", 'not', 'never', 'just', 'also', 'and']);
const DETS = new Set(['a', 'an', 'the', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'these', 'those', 'some',
  'any', 'no', 'each', 'every', 'of', 'for', 'with', 'on', 'in', 'at', 'from', 'good', 'great', 'new', 'old', 'one', 'own']);

/** spaCy's tokens, roughly: words with their punctuation split off, each with the space after it and a tag. */
function tokenize(text) {
  const out = [];
  const re = /(\S+)(\s*)/g;
  let m;
  while ((m = re.exec(text))) {
    let [, w, ws] = m;
    const pre = [], post = [];
    while (w.length > 1 && (OPEN.includes(w[0]) || w[0] in CURRENCIES || w[0] === '#')) {
      pre.push(w[0]);
      w = w.slice(1);
    }
    // Trailing punctuation, but not an abbreviation's or a number's last dot inside the word ("e.g.").
    while (w.length > 1 && CLOSE.includes(w.at(-1)) && !(w.at(-1) === '.' && (/\.\p{L}\.$/u.test(w) || ABBREVIATIONS.has(w)))) {
      if (w.endsWith('...')) {
        post.unshift('...');
        w = w.slice(0, -3);
      } else {
        post.unshift(w.at(-1));
        w = w.slice(0, -1);
      }
    }
    const pieces = [...pre.map((p) => [p, 'open']), [w, 'word'], ...post.map((p) => [p, 'close'])];
    pieces.forEach(([p, at], i) => out.push({ text: p, at, whitespace: i === pieces.length - 1 ? ws.length ? ' ' : '' : '' }));
  }
  const starts = (i) => i === 0 || /^[.!?:]$/.test(out[i - 1].text) || out[i - 1].tag === '``' || out[i - 1].tag === '-LRB-';
  out.forEach((t, i) => (t.tag = tag(t, out[i - 1], out[i + 1], starts(i), out, i)));
  return out.map((t) => tk(t.text, t.tag, t.whitespace));
}

// Words whose last dot is their own (misaki's dictionaries have them with it).
const ABBREVIATIONS = new Set(['Dr.', 'Mr.', 'Mrs.', 'Ms.', 'St.', 'etc.', 'vs.', 'Jr.', 'Sr.', 'Prof.', 'approx.', 'Mt.', 'No.', 'Inc.', 'Ltd.', 'Co.']);
const BE = new Set(['be', 'is', 'are', 'was', 'were', 'been', 'being', "it's", 'get', 'gets', 'got', 'getting']);

// Words said two ways (the dictionary has both under part-of-speech tags), where misaki asks spaCy: rules from the
// words around them, for those common in the chat's replies (front-end/tests/fixtures/speech/tricky.jsonl). Each
// gives a tag the dictionary entry has, or null to leave the word to the rules below.
const OBJECT_START = new Set(['the', 'a', 'an', 'it', 'its', 'your', 'my', 'our', 'their', 'his', 'her', 'all', 'any', 'this',
  'that', 'these', 'those', 'them', 'him', 'me', 'us', 'every', 'each', 'some', 'out', 'down', 'off', 'up']);
const SUBJECT = new Set(['i', 'you', 'we', 'they', 'he', 'she', 'it', 'who', 'people']);
const ONE_SUBJECT = new Set(['he', 'she', 'it', 'who']);
const PERFECT = new Set(['have', 'has', 'had', "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd", "she'd", "we'd",
  "they'd", 'was', 'were', 'been', 'being', 'is', 'are', 'be', 'well', 'widely', 'poorly', 'badly', 'easily']);
const ADVERBS = new Set(['just', 'also', 'only', 'never', 'always', 'often', 'still', 'really', 'actually', 'already', 'ever', 'once',
  'not', 'first', 'then', 'usually', 'carefully', 'quickly', 'all', 'both', 'easily']);
const PAST = /^(yesterday|ago|last|earlier|once|already|recently)$|^(19|20)\d\d$/;
const COPULA = new Set([...BE_WORDS(), 'go', 'goes', 'went', 'going', "it's", "that's", "is", "isn't", "wasn't", "aren't"]);
const PLACE = new Set(['in', 'on', 'at', 'with', 'near', 'here', 'there', 'together', 'alone', 'abroad', 'by', 'off', 'longer', 'a', 'an', 'the', 'for', 'like', 'without', 'through']);
const LIVE_NOUNS = new Set(['music', 'show', 'shows', 'stream', 'streams', 'streaming', 'event', 'events', 'chat', 'broadcast', 'performance',
  'wire', 'wires', 'bait', 'plants', 'animals', 'updates', 'audience', 'band', 'recording', 'demo', 'version', 'feed', 'site', 'tv',
  'sports', 'coverage', 'concert', 'concerts', 'mode', 'preview', 'data', 'traffic', 'cultures', 'yogurt', 'insects', 'prey', 'theater', 'theatre',
  'web', 'flight', 'flights', 'video', 'videos', 'support', 'agent', 'agents', 'person', 'help', 'class', 'classes', 'lessons', 'map',
  'scores', 'results', 'weather', 'prices', 'news', 'search', 'internet', 'access', 'content', 'camera', 'cam', 'webcam', 'q', 'game',
  'games', 'match', 'matches', 'tv', 'radio', 'sound', 'audio', 'circuit', 'circuits', 'electrical', 'ammunition', 'rounds', 'oak', 'trees',
  'fish', 'feeder', 'food', 'foods', 'crickets', 'worms', 'mice', 'rats', 'chickens', 'lobster', 'crabs', 'sessions', 'tracking', 'status', 'view', 'feedback']);
const CONTENT_ADJ = new Set([...BE_WORDS(), 'am', "i'm", "you're", "we're", "they're", "he's", "she's", 'feel', 'feels', 'felt', 'seem',
  'seems', 'seemed', 'remain', 'remains', 'stay', 'stays', 'perfectly', 'quite', 'very', 'more', 'less', 'so', 'look', 'looks']);
const PRODUCE_NOUN = new Set(['fresh', 'local', 'organic', 'seasonal', 'farm', 'frozen', 'canned', 'raw', 'leftover']);
const EXTRACT_NOUN = new Set(['vanilla', 'almond', 'lemon', 'peppermint', 'mint', 'orange', 'coffee', 'yeast', 'herbal', 'plant', 'fruit', 'seed', 'leaf', 'garlic', 'malt', 'beef', 'chicken', 'tea']);
function BE_WORDS() { return ['be', 'is', 'are', 'was', 'were', 'been', 'being', "'s", 'am']; }

function twoWays(l, prev, next, sentenceStart, words, i) {
  const p = prev?.text.toLowerCase(), n = next?.text.toLowerCase(), pp = words?.[i - 2]?.text.toLowerCase();
  const verbHere = (sentenceStart || MODALS.has(p) || p === 'to') && OBJECT_START.has(n);
  switch (l) {
    case 'read': {
      const q = ADVERBS.has(p) ? pp : p;
      if (q === 'to' || ['will', 'can', 'could', 'should', 'must', 'may', 'might', 'shall', 'do', 'does', "don't", "doesn't", "didn't", 'did', 'please', "let's", "won't", "can't"].includes(q)) return 'VB';
      if (PERFECT.has(q)) return 'VBN';
      if (ONE_SUBJECT.has(p) || (prev && /^\p{Lu}\p{Ll}/u.test(prev.text) && !sentenceStart && i > 1)) return 'VBD';
      if (SUBJECT.has(p) && words?.some((w, j) => j > i && PAST.test(w.text.toLowerCase()))) return 'VBD';
      return null;
    }
    case 'close': return verbHere || (OBJECT_START.has(n) && !COPULA.has(p) && !['very', 'too', 'quite', 'really', 'pretty', 'fairly', 'come', 'came', 'get', 'got', 'stay', 'keep'].includes(p)) ? 'VB' : 'JJ';
    case 'record': case 'records': return verbHere || (SUBJECT.has(p) && p !== 'it') ? 'VB' : null;
    case 'present': return verbHere ? 'VB' : null;
    case 'tear': case 'tears':
      return MODALS.has(p) || p === 'to' || ONE_SUBJECT.has(p) || ['up', 'down', 'off', 'apart', 'out', 'open', 'through', 'into'].includes(n) || (p === 'and' && pp === 'wear') ? 'VB' : null;
    case 'live': case 'lives':
      if (l === 'lives' && (DETS.has(p) || p === 'our' || p === 'their')) return null;
      if (LIVE_NOUNS.has(n) || DETS.has(p) || (COPULA.has(p) && !PLACE.has(n)) || /^[\p{L}]{4,}(?:tions?|ments?|ances?|ences?|ings?|ures?)$/u.test(n ?? '')) return 'JJ';
      return 'VB';
    case 'wound': return SUBJECT.has(p) || PERFECT.has(p) || ['up', 'down', 'around', 'round', 'tightly'].includes(n) ? 'VBD' : null;
    case 'content': return CONTENT_ADJ.has(p) || n === 'with' || n === 'to' ? 'JJ' : 'NN';
    case 'produce': return ['these', 'those', 'they', 'we', 'you', 'which', 'that', 'who'].includes(p) ? 'VB' : PRODUCE_NOUN.has(p) || DETS.has(p) ? 'NN' : null;
    case 'extract': case 'extracts': return EXTRACT_NOUN.has(p) || DETS.has(p) ? 'NN' : 'VB';
    case 'closer': case 'invalid': return 'JJ';
    case 'wind': return n === 'up' || n === 'down' || (verbHere && n !== 'the') ? 'VB' : null;
    default: return null;
  }
}

// Noun or verb for a word the rules above don't settle (it matters only to words the dictionary says two ways):
// a verb after "which" or "that", or with an object after it ("affects the dish", "estimate the cost"); a noun with a
// determiner a few words back through adjectives, nouns and numbers ("a rough estimate", "the full tax refund").
const AFTER_NOUN = new Set(['of', 'for', 'in', 'on', 'at', 'to', 'with', 'from', 'by', 'and', 'or', 'are', 'were', 'can', 'will', 'may', 'should', 'that', 'which', 'like', 'such', 'than', 'is', 'was']);
function nounOrVerb(p, n, words, i) {
  if (p === 'which' || p === 'that' || p === 'who') return 'VB';
  if (OBJECT_START.has(n) || n === 'how' || n === 'what' || n === 'whether') return 'VB';
  for (let j = i - 2; j >= Math.max(0, i - 4); j--) {
    const t = words[j].text.toLowerCase();
    // "the system uses various sensors": a word in -s with more after it is the noun phrase's verb.
    if (DETS.has(t) && !['of', 'for', 'with', 'on', 'in', 'at', 'from'].includes(t)) return words[i].text.endsWith('s') && n && /^[\p{L}\d]/u.test(n) && !AFTER_NOUN.has(n) ? 'VB' : 'NN';
    if (!/^[\p{L}\d'-]+$/u.test(t) || MODALS.has(t) || BE.has(t) || t === 'to') break;
  }
  return null;
}

function tag({ text: w, at }, prev, next, sentenceStart, words, i) {
  if (/^[.!?]+$/.test(w)) return '.';
  if (w === ',') return ',';
  if (/^(:|;|\.\.\.|…|—|–|-|--)$/.test(w)) return ':';
  if (w === '(' || w === '{') return '-LRB-';
  if (w === ')' || w === ']' || w === '}') return '-RRB-';
  if (w === '[') return 'NFP';
  if (w === '#') return 'NFP';
  if (w === '"' || w === "'") return at === 'open' || (at === 'word' && next && !next.whitespace) ? '``' : "''";
  if (w === '“' || w === '‘') return '``';
  if (w === '”' || w === '’') return "''";
  if (w in CURRENCIES) return '$';
  if (/\d/.test(w)) return 'CD';
  const l = w.toLowerCase();
  if (l === 'a' || l === 'an' || l === 'the') return 'DT';
  if (w === 'I') return 'PRP';
  if (l === 'to') return 'TO';
  if (l === 'in') return 'IN';
  if (l === 'used') return BE.has(prev?.text.toLowerCase()) ? 'VBN' : 'VBD';
  const two = twoWays(l, prev, next, sentenceStart, words, i);
  if (two) return two;
  if (l === 'that' || l === "that's") return sentenceStart || !next || /^[.!?,;:]/.test(next.text) ? 'DT' : 'X';
  if (w.length > 1 && w === w.toUpperCase() && /\p{L}/u.test(w)) return 'NNP';
  if (!sentenceStart && /^\p{Lu}/u.test(w)) return 'NNP';
  const p = prev?.text.toLowerCase();
  if (p && MODALS.has(p)) return 'VB';
  // "This affects the result": this and that as the subject of a verb, not a determiner.
  if ((p === 'this' || p === 'that') && l.length >= 4 && l.endsWith('s') && next && /^[\p{L}"“]/u.test(next.text)) return 'VB';
  if (p && DETS.has(p)) return 'NN';
  if (l.length >= 4 && words) return nounOrVerb(p, next?.text.toLowerCase(), words, i) ?? 'X';
  return 'X';
}

function retokenize(tokens) {
  const words = [];
  let currency = null;
  tokens.forEach((token, i) => {
    let tks;
    if (token.alias == null && token.phonemes == null) {
      tks = (token.text.match(SUBTOKEN) ?? []).map((t) => tk(t, token.tag, '', { numFlags: token.numFlags, stress: token.stress }));
      if (!tks.length) tks = [tk(token.text, token.tag, '')];
    } else tks = [token];
    tks.at(-1).whitespace = token.whitespace;
    tks.forEach((t, j) => {
      if (t.alias != null || t.phonemes != null) {
        // already set
      } else if (t.tag === '$' && t.text in CURRENCIES) {
        currency = t.text;
        t.phonemes = '';
      } else if (t.tag === ':' && (t.text === '-' || t.text === '–')) {
        t.phonemes = '—';
      } else if (t.text === '[') {
        t.phonemes = '[';
      } else if (PUNCT_TAGS.has(t.tag) && ![...t.text].every((c) => /[a-z]/.test(c.toLowerCase()))) {
        t.phonemes = PUNCT_TAG_PHONEMES[t.tag] ?? [...t.text].filter((c) => PUNCTS.has(c)).join('');
      } else if (currency != null) {
        if (t.tag !== 'CD') currency = null;
        else if (j + 1 === tks.length && (i + 1 === tokens.length || tokens[i + 1].tag !== 'CD')) t.currency = currency;
      } else if (j > 0 && j < tks.length - 1 && t.text === '2' && /\p{L}/u.test(tks[j - 1].text.at(-1) + tks[j + 1].text[0]) &&
                 isAlpha(tks[j - 1].text.at(-1) + tks[j + 1].text[0])) {
        t.alias = 'to';
      }
      if (t.alias != null || t.phonemes != null) words.push(t);
      else if (words.length && Array.isArray(words.at(-1)) && !words.at(-1).at(-1).whitespace) {
        t.isHead = false;
        words.at(-1).push(t);
      } else words.push(t.whitespace ? t : [t]);
    });
  });
  return words.map((w) => (Array.isArray(w) && w.length === 1 ? w[0] : w));
}

function tokenContext(ctx, ps, token) {
  let vowel = ctx.futureVowel;
  if (ps) {
    for (const c of ps) {
      if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) {
        vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c);
        break;
      }
    }
  }
  const futureTo = token.text === 'to' || token.text === 'To' || (token.text === 'TO' && (token.tag === 'TO' || token.tag === 'IN'));
  return { futureVowel: vowel, futureTo };
}

function resolveTokens(tokens) {
  const text = tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + tokens.at(-1).text;
  const kinds = new Set([...text].filter((c) => !SUBTOKEN_JUNKS.has(c)).map((c) => (isAlpha(c) ? 0 : isDigit(c) ? 1 : 2)));
  const prespace = text.includes(' ') || text.includes('/') || kinds.size > 1;
  tokens.forEach((t, i) => {
    if (t.phonemes == null) {
      if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(t.text)) t.phonemes = t.text;
      else if ([...t.text].every((c) => SUBTOKEN_JUNKS.has(c))) t.phonemes = '';
    } else if (i > 0) t.prespace = prespace;
  });
  if (prespace) return;
  let indices = tokens.map((t, i) => [t.phonemes?.includes(PRIMARY) ? 1 : 0, stressWeight(t.phonemes), i]).filter(([, , i]) => tokens[i].phonemes);
  if (indices.length === 2 && tokens[indices[0][2]].text.length === 1) {
    const i = indices[1][2];
    tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
    return;
  }
  if (indices.length < 2 || indices.reduce((n, [b]) => n + b, 0) <= Math.floor((indices.length + 1) / 2)) return;
  indices = indices.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).slice(0, Math.floor(indices.length / 2));
  for (const [, , i] of indices) tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
}

export class G2P {
  /** `lexicon`: parseLexicon's result for voice/lexicon.py's file, or {gold, silver, extra} as objects. */
  constructor(lexicon) {
    this.lexicon = new Lexicon(lexicon);
  }

  /** Phonemes for a sentence or a few, as misaki writes them (unknown words left out). */
  phonemize(text) {
    const tokens = retokenize(tokenize(text.trimStart()));
    let ctx = { futureVowel: null, futureTo: false };
    for (let i = tokens.length - 1; i >= 0; i--) {
      const w = tokens[i];
      if (!Array.isArray(w)) {
        if (w.phonemes == null) [w.phonemes] = this.lexicon.call(w, ctx);
        if (w.phonemes == null) [w.phonemes] = this.lexicon.fallback(w);
        ctx = tokenContext(ctx, w.phonemes, w);
        continue;
      }
      let left = 0, right = w.length, fallback = false;
      while (left < right) {
        const t = w.slice(left, right).some((x) => x.alias != null || x.phonemes != null) ? null : mergeTokens(w.slice(left, right));
        const [ps] = t == null ? [null] : this.lexicon.call(t, ctx);
        if (ps != null) {
          w[left].phonemes = ps;
          for (const x of w.slice(left + 1, right)) x.phonemes = '';
          ctx = tokenContext(ctx, ps, t);
          right = left;
          left = 0;
        } else if (left + 1 < right) left++;
        else {
          right--;
          const x = w[right];
          if (x.phonemes == null) {
            if ([...x.text].every((c) => SUBTOKEN_JUNKS.has(c))) x.phonemes = '';
            else {
              fallback = true;
              break;
            }
          }
          left = 0;
        }
      }
      if (fallback) {
        const [ps] = this.lexicon.fallback(mergeTokens(w));
        if (ps != null) {
          w[0].phonemes = ps;
          for (const x of w.slice(1)) x.phonemes = '';
        } else {
          // Nothing for the whole: each piece left on its own (eSpeak would have read them all).
          for (const x of w) if (x.phonemes == null) [x.phonemes] = this.lexicon.call(x, ctx)[0] != null ? this.lexicon.call(x, ctx) : this.lexicon.fallback(x);
          resolveTokens(w);
        }
      } else resolveTokens(w);
    }
    return tokens
      .map((t) => (Array.isArray(t) ? mergeTokens(t, '') : t))
      .map((t) => (t.phonemes ?? '').replaceAll('ɾ', 'T').replaceAll('ʔ', 't') + t.whitespace)
      .join('');
  }
}
