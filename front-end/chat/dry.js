// Keeps a reply from going round in circles ("loose-fitting, loose-fitting, ...", a paragraph written again and
// again until the reply runs out of room), as DRY does ("Don't Repeat Yourself", the sampler in llama.cpp and
// text-generation-webui): a token that would continue a run of tokens the reply has already written loses
// probability, more the longer the run. Only the reply's own tokens count, so a reply can still quote the question,
// and a run is cut at a line break, colon, quote or asterisk, so lists, headings and dialogue can repeat their shape.
// `back-end/profiler/src/dry.rs` is the same rule for `pack-answer` and `pack-ifeval --dry`.

/** The settings the chat uses: a run of 2 tokens is free; the third token of a repeat loses e^-0.8 (to 45%), the
 *  fourth e^-1.4, the fifth e^-2.45, and so on (llama.cpp's defaults). */
export const DRY = { multiplier: 0.8, base: 1.75, allowed: 2, range: 1024, longest: 64, codeAllowed: 32 };

/** Whether a token's text breaks a run: a line break, colon, quote or asterisk in it. */
export const breaks = (text) => /[\n:"*]/.test(text);

/**
 * The penalty on each token that would repeat a run of `seq` (the reply's tokens so far): a Map from token to how
 * much its log-probability goes down. `breakers` is a Set of token ids (or a function of one) that end a run.
 */
export function dryPenalties(seq, breakers, { multiplier, base, allowed, range = 1024, longest = 64 } = DRY) {
  const out = new Map();
  const n = seq.length;
  const isBreak = typeof breakers === 'function' ? breakers : (t) => breakers.has(t);
  if (n < allowed || isBreak(seq[n - 1])) return out;
  const from = Math.max(0, n - range);
  // Every earlier place the last token was also written: how long the runs ending there and at the end agree, and
  // what came next there.
  for (let j = n - 2; j >= from; j--) {
    if (seq[j] !== seq[n - 1]) continue;
    let k = 0;
    while (k < longest && j - k >= from && seq[j - k] === seq[n - 1 - k] && !isBreak(seq[j - k])) k++;
    if (k < allowed) continue;
    const next = seq[j + 1];
    const p = multiplier * base ** (k - allowed);
    if (p > (out.get(next) ?? 0)) out.set(next, p);
  }
  return out;
}

/** Whether `text` (a reply so far) ends inside a fenced code block: ``` an odd number of times. dry.rs's `in_code` is
 *  the same count over a reply's tokens. */
export const inCode = (text) => (text.match(/```/g)?.length ?? 0) % 2 === 1;

/** The settings inside a code block: only runs of `codeAllowed` tokens (32) or longer, line breaks and all. Code
 *  repeats its names on purpose, and with the guard as for prose the packages bent them away from themselves
 *  (`document.getElement_byId`, `canvas.getContext '2d'`, `ball.Radius`: 3 of 64 programs worked, 24 of 64 this way;
 *  docs/packages.md, *The repetition guard and code*), while a loop of whole lines still stops (it halved the replies
 *  that ran to their limit). Use with no breakers. */
export const inCodeBlock = (s) => ({ ...s, allowed: s.codeAllowed ?? 32 });

/** `probs` with each penalised token's probability multiplied by e^-penalty (in place). */
export function applyDry(probs, penalties) {
  for (const [t, p] of penalties) probs[t] *= Math.exp(-p);
  return probs;
}
