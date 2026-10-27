// Follow-up questions offered under a reply. After answering, the model is asked for three more questions in a
// turn of its own (never shown), and its answer is read back here into at most three short questions.

export const FOLLOW_UP_PROMPT = 'Suggest three short follow-up questions I could ask you next about this. Write only the questions, one per line.';

/** The questions in the model's answer to FOLLOW_UP_PROMPT: one a line, without numbering, bullets or quotes,
 *  complete (ending in "?"), not too long, and none already asked (`asked`, compared ignoring case). */
export function parseFollowUps(text, asked = []) {
  const seen = new Set(asked.map((q) => q.trim().toLowerCase()));
  const out = [];
  for (let line of text.split('\n')) {
    line = line.trim().replace(/^(\d+[.)]|[-*•])\s*/, '').replace(/^\*\*|\*\*$/g, '').trim();
    line = line.replace(/^["'“]+|["'”]+$/g, '').trim();
    if (line.length < 8 || line.length > 110 || !line.endsWith('?')) continue;
    const key = line.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(line);
    if (out.length === 3) break;
  }
  return out;
}
