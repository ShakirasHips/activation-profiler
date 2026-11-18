// The model browsing through a relay (2026-11-18; docs/chat.md, *Reading other sites through a relay*). A page can't
// read another site, so the chat asks a relay for it (base.json's `relay`, or `?relay=<address>`), reads what came
// with web-read.js, and shows the model the page as a numbered list. Each step the model says one line: search the
// web, open a site, follow a number, type into a search box, or answer. The answer is then held against what was
// read: its [n] become links to those pages, and a price that was on none of them is said to be unconfirmed.
// Only with the Web switch on (off unless turned on): the pages asked for pass through the relay.
import { follow, readPage } from './web-read.js';

export const BROWSE_SYSTEM = [
  'You find things on the web for a person. Each turn you are shown the page you are on: things for sale with prices, search boxes and links, each with a number in [brackets]. You can\'t see anything else, so say only what a page showed you.',
  'Reply with ONE line, one of:',
  'FIND words            search the web for those words',
  'OPEN address          open a site by its address, such as target.com.au',
  'GO n                  follow the link or the thing for sale numbered n',
  'TYPE n words          type the words into search box n',
  'ANSWER text           the answer for the person, when the page shows what they asked for. Name the thing, give its price as shown, and cite its number like [3] so they get the link.',
  'Shops have a search box: use it. Don\'t go round in circles: if a page won\'t show, try another shop.',
].join('\n');

const WEB_WORDS = /\b(search (the )?(web|internet|online|for)\b|look (it|this|that|them)? ?up\b|on the (web|internet)\b|online\b|find me\b|where (can|do) i (buy|get|find)\b|\bbuy (a|an|some|me)\b|price of\b|how much (is|are|does|do)\b|cheapest\b|opening (hours|times)\b|what time does\b.*\b(open|close)|in stock\b|latest news\b|website\b)/i;
// A message that opens by asking for it ("Find linen shorts at Target"), or asks what something costs somewhere.
const WEB_OPENS = /^\s*(please |can you |could you )?(find|search for|look up|google)\b|\b(price|cost)s?\b.*\b(at|on|from)\b|\bhow much\b.*\b(at|on|from)\b|\b(what|how much) (do|does|did|is|are)\b.*\bcost\b/i;
const ADDRESS = /\b(?:https?:\/\/)?(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|co|au|uk|nz|ca|de|fr|shop|store)(?:\.[a-z]{2})?(?:\/\S*)?/i;

/** Whether a message is one to go to the web for: it starts with /web, names a site, or asks to find, buy or look
 *  something up. `/web` alone always is. */
export const wantsWeb = (text) => /^\s*\/web\b/i.test(text) || WEB_WORDS.test(text) || WEB_OPENS.test(text) || (ADDRESS.test(text) && !/```|<\w+[^>]*>/.test(text));
/** The task without the /web it may start with. */
export const webTask = (text) => text.replace(/^\s*\/web\b\s*/i, '').trim();

/** A page through the relay, read: { view, targets, url, host }. A page that can't be fetched reads as a line saying so. */
export async function fetchPage(relay, url, { most = 4500, fetcher = fetch } = {}) {
  const none = (why) => ({ view: `Address: ${url}\nThe page could not be fetched (${why}).`, targets: [null], url, host: hostOf(url), failed: true });
  try {
    const got = await fetcher(`${relay}${relay.includes('?') ? '&' : `${relay.endsWith('/') ? '' : '/'}fetch?`}url=${encodeURIComponent(url)}`);
    if (!got.ok) return none(decodeURIComponent(got.headers.get('x-relay-error') ?? String(got.status)));
    const at = decodeURI(got.headers.get('x-relay-url') ?? url);
    const read = readPage(await got.text(), at, { status: Number(got.headers.get('x-relay-status') ?? 200), most });
    return { view: read.view, targets: read.targets, url: at, host: hostOf(at), failed: !!read.blocked || read.bare };
  } catch (e) {
    // The relay itself gave no answer (not running, not allowed, no connection): nothing can be read through it.
    return { ...none(e.message ?? 'no answer'), unreachable: true };
  }
}
const hostOf = (url) => { try { return new URL(url).hostname.replace(/^www\./, ''); } catch { return url; } };

/** The model's line as { verb, rest }, or null where it is none of the five. */
export function parseStep(said) {
  const line = String(said).split('\n').map((l) => l.trim()).find((l) => /^(FIND|OPEN|GO|TYPE|ANSWER)\b/i.test(l));
  const m = line && /^(FIND|OPEN|GO|TYPE|ANSWER)\b[:\s]*(.*)$/is.exec(line);
  if (!m) return null;
  const verb = m[1].toUpperCase();
  // An answer may run over lines: everything from the word on.
  return { verb, rest: verb === 'ANSWER' ? String(said).slice(String(said).toUpperCase().indexOf('ANSWER') + 6).replace(/^[:\s]+/, '').trim() : m[2].trim(), line };
}

/** An answer as the reply's Markdown: each [n] a link to what n was on the last page, then the sites read, and a
 *  line for any price that was on no page read. */
export function answerText(answer, last, seen) {
  const cited = new Set();
  let text = answer.replace(/\s*\[(\d+)\]/g, (all, n) => {
    const to = last.targets[Number(n)]?.url;
    if (!to || cited.has(to)) return to ? '' : all.replace(/\[\d+\]/, '').trimEnd();
    cited.add(to);
    return ` ([${hostOf(to)}](${to.replace(/\)/g, '%29').replace(/\s/g, '%20')}))`;
  });
  const flat = (s) => s.replace(/\s/g, '');
  const unseen = [...new Set(answer.match(/\$\s?\d[\d,]*(?:\.\d{2})?/g) ?? [])].filter((p) => !seen.some((v) => flat(v.view).includes(flat(p))));
  const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
  if (unseen.length) text += `\n\n*Not confirmed: ${unseen.join(', ')} ${unseen.length === 1 ? 'was' : 'were'} on no page I read.*`;
  if (hosts.length) text += `\n\n*Read on the web: ${hosts.join(', ')}.*`;
  return { text, unseen, links: [...cited], hosts };
}

/** What was recorded of an answer, a line each, written here and not by the model: what it says, what each [n] it
 *  cites is and on which site, the sites read, and each price that was on no page read. The request check judges
 *  the answer against these (code/world.js, JUDGE_SYSTEM_WEB). */
export function claimsOf(answer, last, seen, unseen = []) {
  const claims = [`The answer says: "${answer.replace(/\s*\[\d+\]/g, '').replace(/\s+/g, ' ').trim().slice(0, 400)}"`];
  const cited = [...new Set([...answer.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])))].filter((n) => last.targets[n]?.url);
  for (const n of cited) {
    const line = last.view.split('\n').find((l) => l.startsWith(`[${n}] `))?.slice(`[${n}] `.length) ?? '';
    const [name, price] = line.split(' | ');
    claims.push(`The answer gives a link to "${(name ?? '').slice(0, 90)}"${price ? `, shown at ${price}` : ''}, a page on the site ${hostOf(last.targets[n].url)}.`);
  }
  if (!cited.length) claims.push('The answer gives no link to any page.');
  const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
  claims.push(hosts.length ? `Sites read: ${hosts.join(', ')}.` : 'No site could be read.');
  for (const p of unseen) claims.push(`The price ${p} in the answer was on no page read.`);
  return claims;
}

/**
 * Browses for `task`. `ask(system, user, maxTokens)` is the model (one line back), `relay` the relay's address,
 * `onStep(words)` is told what is being done, `stopped()` ends it early.
 * `check` ({ list(task) -> expectations, judge(expectations, claims) -> verdicts }, the request check): an answer is
 * judged against what was asked, and with something not met the model goes on looking, up to `rounds` more answers
 * while each meets more than the one before; the answer that met most is the one given.
 * -> { text, answer, did, seen, unseen, links, check }: `text` is the reply (Markdown); `answer` null where the steps
 * ran out; `check` { expectations, verdicts, claims, answers } where the request check judged it.
 */
export async function browse(task, { relay, ask, steps = 8, onStep = () => {}, stopped = () => false, fetcher = fetch, check = null, rounds = 2 } = {}) {
  const did = [], seen = [], opened = new Set();
  let now = { view: 'No page is open yet.', targets: [null] }, best = null, expectations = null, round = 0, budget = steps, again = 0;
  const answers = [];
  for (let step = 1; step <= budget && !stopped(); step++) {
    // Going round in circles (the same address asked for twice over): it is made to answer from what it has.
    const forced = again >= 2;
    const user = `Task: ${task}\n\n${did.length ? `What you have done so far:\n${did.map((d, i) => `${i + 1}. ${d}`).join('\n')}\n\n` : ''}The page you are on:\n${now.view}\n\n${forced ? 'You have seen these pages already. Your one line must start with ANSWER: say what the pages showed, citing numbers, or that you could not find it.\nANSWER' : 'Your one line:'}`;
    const said = await ask(BROWSE_SYSTEM, user, 160);
    // (Made to answer, its words are the answer; another search or link then ends the looking.)
    let s = parseStep(said);
    if (forced && !s && said.trim()) s = parseStep(`ANSWER ${said.trim()}`);
    if (stopped() || (forced && s?.verb !== 'ANSWER')) break;
    if (!s) { did.push('(a line that was none of FIND, OPEN, GO, TYPE, ANSWER)'); continue; }
    if (s.verb === 'ANSWER') {
      const t = { answer: s.rest, ...answerText(s.rest, now, seen) };
      if (check) {
        onStep('Checking the answer against what was asked…');
        expectations ??= await check.list(task);
        if (expectations.length && !stopped()) {
          t.claims = claimsOf(s.rest, now, seen, t.unseen);
          t.verdicts = await check.judge(expectations, t.claims);
          t.met = t.verdicts.filter((v) => v === 'met').length;
        }
      }
      answers.push(t);
      const closer = !best || (t.met ?? 0) > (best.met ?? 0);
      if (closer) best = t;
      const missed = (t.verdicts ?? []).map((v, i) => (v === 'not met' ? `"${expectations[i]}"` : null)).filter(Boolean);
      // Something asked for isn't met: it goes on looking, while each answer is closer than the last.
      if (missed.length && closer && round < rounds && !stopped()) {
        round++;
        again = 0;
        budget = Math.max(budget, step + 4);
        did.push(`${s.line.slice(0, 100)} (checked against what was asked, this does not show: ${missed.join(', ')}. Go on looking, somewhere else if need be, and ANSWER again)`);
        continue;
      }
      break;
    }
    let url = null;
    if (s.verb === 'FIND') { url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(s.rest)}`; onStep(`Searching the web for “${s.rest.slice(0, 60)}”…`); }
    else if (s.verb === 'OPEN') url = /^https?:/i.test(s.rest) ? s.rest : `https://${s.rest.replace(/^\/+/, '')}`;
    else { const m = /^\[?(\d+)\]?\s*(.*)$/.exec(s.rest); url = m ? follow(now.targets, Number(m[1]), m[2]) : null; }
    if (!url) { did.push(`${s.line.slice(0, 120)} (that number leads nowhere)`); continue; }
    // The same address again shows the same page: the model is told, and the step isn't spent fetching it.
    if (opened.has(url)) { did.push(`${s.line.slice(0, 120)} (you did this already and saw that page: do something else, or ANSWER with what you have)`); again++; continue; }
    opened.add(url);
    again = 0;
    if (s.verb !== 'FIND') onStep(`Reading ${hostOf(url)}…`);
    now = await fetchPage(relay, url, { fetcher });
    if (now.unreachable) return { text: `I couldn't reach the relay that fetches pages for me (${relay}), so nothing was looked up. Check that it is running, then ask again.`, answer: null, did, seen, unseen: [], links: [], unreachable: true };
    seen.push(now);
    did.push(`${s.line.slice(0, 120)}${now.failed ? ' (the page would not show)' : ''}`);
  }
  if (!best) {
    const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
    return { text: stopped() ? 'Stopped.' : `I looked on the web and couldn't find that in ${steps} steps${hosts.length ? ` (read: ${hosts.join(', ')})` : ''}. Try naming a shop or a site.`, answer: null, did, seen, unseen: [], links: [] };
  }
  return { ...best, did, seen, check: best.verdicts ? { expectations, verdicts: best.verdicts, claims: best.claims, answers: answers.length } : null };
}
