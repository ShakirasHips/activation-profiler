// Auto compact: when a conversation outgrows the context, its oldest exchanges are replaced by a memo: the base
// model's summary of them, and what the user wrote in them, quoted (the 360M summarises the gist but drops details
// like names, which people give early and ask about later). The memo goes in the latest question as notes in front
// of it. Of the ways tried on the 360M, that was the one that answered from it: after the system prompt it refused
// ("I don't have access to personal information"), as an exchange of its own it only thanked, and at the start of
// the first turn kept it said the quotes back as its own lines. A later compaction summarises the old summary with
// the next exchanges and adds their quotes.

export const SUMMARY_TOKENS = 200;
// The memo's most: its summary, quotes up to QUOTE_CHARS (about 4 characters a token) and the wording around them.
export const MEMO_TOKENS = SUMMARY_TOKENS + 240;
const QUOTE_CHARS = 800, QUOTE_ONE = 240;

/** The request that has the model summarise `transcript` (the 360M keeps who is who best told this way). */
export function summaryRequest(transcript) {
  return `Below is a conversation between a user and an AI assistant.\n\n<conversation>\n${transcript}\n</conversation>\n\nSummarise the conversation above in 2 to 4 sentences, in the third person ("The user ..."). Include the user's name and every name, number and detail the user gave.`;
}

/** The earlier summary and turns `[from, to)` of `chat` as text for `summaryRequest`. */
export function transcript(chat, from, to, summary) {
  const lines = summary ? [`(Earlier: ${summary})`] : [];
  for (let i = from; i < to; i++) lines.push(`${i % 2 ? 'Assistant' : 'User'}: ${chat[i]}`);
  return lines.join('\n');
}

/** `quotes` (from earlier compactions) and the user's turns in `[from, to)` of `chat`, each cut to QUOTE_ONE
 *  characters, the earliest kept while they fit in QUOTE_CHARS. */
export function userQuotes(chat, from, to, quotes = []) {
  const out = [...quotes];
  let n = out.reduce((s, q) => s + q.length, 0);
  for (let i = from; i < to; i += 2) {
    let q = chat[i].trim().replace(/\s+/g, ' ');
    if (q.length > QUOTE_ONE) q = `${q.slice(0, QUOTE_ONE - 1)}…`;
    if (n + q.length > QUOTE_CHARS) break;
    out.push(q);
    n += q.length;
  }
  return out;
}

/** The latest question `q` as the model reads it with `memo` (none: as it is). */
export function withMemo(q, memo) {
  if (!memo) return q;
  const told = memo.quotes?.length ? ` I told you: ${memo.quotes.map((x) => `"${x}"`).join(' ')}.` : '';
  return `(Notes from earlier in this chat.${told} We discussed: ${memo.summary})\n\nMy question: ${q}\nAnswer just this question.`;
}

/** `turns` (ending with the latest question) with `memo` in the latest question. */
export const withMemoLast = (turns, memo) => [...turns.slice(0, -1), withMemo(turns.at(-1), memo)];

/**
 * Where to compact `chat` (alternating, user first, ending with the user's question), whose turns before `from`
 * are in the memo already: the first user turn whose rest fits with a memo of up to MEMO_TOKENS
 * (`fits(turns, extra)`: whether the turns, with `extra` more tokens, leave room for the reply). The latest
 * question is always kept, so the result is at most chat.length − 1; it is more than `from` whenever there is an
 * exchange to summarise.
 */
export function compactFrom(chat, from, fits) {
  let to = from + 2;
  while (to < chat.length - 1 && !fits(chat.slice(to), MEMO_TOKENS)) to += 2;
  return Math.min(to, chat.length - 1);
}
