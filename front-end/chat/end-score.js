// Voice mode's end of turn (voice-turns.js `endChance`): how the user's words so far read to the chat model, as a
// finished message or one that goes on. Two numbers from a short sequence of its own (the system prompt and "user",
// read once and kept, then the words):
//  - `raw`: the chance that the next token after the words, their punctuation left out (the recogniser puts a full
//    stop or a question mark on nearly everything it hears, cut off or not), is <|im_end|> or a full stop, question
//    or exclamation mark;
//  - `punct`: the chance of <|im_end|> after the punctuation the recogniser gave them ('?' or '.').
// The first tells fragments and preambles ("I was wondering", "I just moved into a new place") from finished
// sentences; the second, short requests ("Tell me a joke.") from fragments. Fitted for SmolLM2-360M-Instruct
// (FITTED_FOR): with another base model the chat answers null, and voice mode keeps its punctuation rule.
export const FITTED_FOR = 'HuggingFaceTB/SmolLM2-360M-Instruct';
const CAP = 256; // positions: the prefix and about 200 tokens of words (a long turn keeps its last words)

/** `text` as the scorer reads it: lower case, words only. */
export const plainWords = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}' ]+/gu, ' ').replace(/\s+/g, ' ').trim();

// The chance of any of `ids` under `logits`.
function chance(logits, ids) {
  let max = -Infinity;
  for (const l of logits) if (l > max) max = l;
  let all = 0;
  for (const l of logits) all += Math.exp(l - max);
  let some = 0;
  for (const i of ids) some += Math.exp(logits[i] - max);
  return some / all;
}

export class EndScorer {
  constructor(model) {
    this.model = model;
    this.gpu = !!model.gpu;
    const m = model, { im_start: s, im_end: e, system } = m.chat;
    this.prefix = [...(system ? [s, ...m.encode(`system\n${system}`), e, ...m.encode('\n')] : []), s, ...m.encode('user\n')];
    const single = (t) => {
      const ids = m.encode(t);
      return ids.length === 1 ? ids : [];
    };
    this.end = e;
    this.stops = [...new Set([e, ...['.', '?', '!', ' .', ' ?', ' !', '.\n', '?\n', '!\n'].flatMap(single)])];
    this.marks = { '?': single('?'), '.': single('.') };
    this.seq = null;
    this.ids = [];
  }

  /** { raw, punct } for the words `text` (null if it has none). */
  async score(text) {
    const m = this.model, words = plainWords(text);
    if (!words) return null;
    this.seq ??= m.newSeq(CAP);
    let ids = [...this.prefix, ...m.encode(words)];
    const mark = this.marks[/\?["'”’)]*$/.test(text.trim()) ? '?' : '.'];
    if (ids.length + mark.length > CAP) ids = [...this.prefix, ...ids.slice(ids.length - (CAP - mark.length - this.prefix.length))];
    // What the sequence already holds of these (a turn's words grow from pause to pause) is kept.
    let same = 0;
    while (same < this.ids.length && same < ids.length - 1 && this.ids[same] === ids[same]) same++;
    // Qwen3.5's sequences hold a state that can't be wound back by moving `len`; its model says how.
    if (typeof m.rewind === 'function') m.rewind(this.seq, same);
    else this.seq.len = same;
    this.ids = ids.slice(0, same);
    const raw = chance(await m.forward(this.seq, ids.slice(same)), this.stops);
    this.ids = ids;
    if (!mark.length) return { raw, punct: 0 };
    const punct = chance(await m.forward(this.seq, mark), [this.end]);
    this.ids = [...ids, ...mark];
    return { raw, punct };
  }

  free() {
    if (this.seq) this.model.freeSeq(this.seq);
    this.seq = null;
    this.ids = [];
  }
}
