// The model browsing through a relay (2026-11-18; docs/chat.md, *Reading other sites through a relay*). A page can't
// read another site, so the chat asks a relay for it (base.json's `relay`, or `?relay=<address>`), reads what came
// with web-read.js, and shows the model the page as a numbered list. Each step the model says one line: search the
// web, open a site, follow a number, type into a search box, or answer. The answer is then held against what was
// read: its [n] become links to those pages, and a price that was on none of them is said to be unconfirmed.
// Only with the Web switch on (off unless turned on): the pages asked for pass through the relay.
import { follow, priceText, readPage, shopifyData, shopifyProducts } from './web-read.js';

export const BROWSE_SYSTEM = [
  'You find things on the web for a person. Each turn you are shown the page you are on: things for sale with prices, search boxes and links, each with a number in [brackets]. You can\'t see anything else, so say only what a page showed you.',
  'Reply with ONE line, one of:',
  'FIND <words>          search the web for those words',
  'OPEN <address>        open a site by its address, such as target.com.au',
  'GO <number>           follow the link, the search result or the thing for sale with that number',
  'TYPE <number> <words> type the words into the search box with that number, for example: TYPE 3 red umbrella',
  'ANSWER <text>         the answer for the person, when the page shows what they asked for. Name the thing, give its price as shown, and cite its number like [3] so they get the link ([0] is the page itself).',
  'Shops have a search box: use it. Search results are only a list of sites: GO to the one that fits (the shop\'s own site, if the person named a shop) and answer from its page. Never do the same thing twice: if a page won\'t show or doesn\'t have it, try another.',
].join('\n');

const WEB_WORDS = /\b(search (the )?(web|internet|online|for)\b|look (it|this|that|them)? ?up\b|on the (web|internet)\b|online\b|find me\b|where (can|do) i (buy|get|find)\b|\bbuy (a|an|some|me)\b|price of\b|how much (is|are|does|do)\b|cheapest\b|opening (hours|times)\b|(latest|newest|current) (version|release|price|model)\b|weather\b|forecast\b|who is the current\b|what time does\b.*\b(open|close)|in stock\b|latest news\b|website\b)/i;
// A message that opens by asking for it ("Find linen shorts at Target"), or asks what something costs somewhere.
const WEB_OPENS = /^\s*(please |can you |could you )?(find|search for|look up|google)\b|\b(price|cost)s?\b.*\b(at|on|from)\b|\bhow much\b.*\b(at|on|from)\b|\b(what|how much) (do|does|did|is|are)\b.*\bcost\b/i;
const ADDRESS = /\b(?:https?:\/\/)?(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|co|au|uk|nz|ca|de|fr|shop|store)(?:\.[a-z]{2})?(?:\/\S*)?/i;

/** Whether a message is one to go to the web for: it starts with /web, names a site, or asks to find, buy or look
 *  something up. `/web` alone always is. */
export const wantsWeb = (text) => /^\s*\/web\b/i.test(text) || WEB_WORDS.test(text) || WEB_OPENS.test(text) || (ADDRESS.test(text) && !/```|<\w+[^>]*>/.test(text));
// A question the lists above don't name may still need the web ("how old is Tom Cruise", "who won the cricket"):
// the model says, in a word. Only short questions are put to it: not code, not sums, not a request to write or make.
const ASKS = /\?\s*$|^\s*(who|whom|whose|what|what's|whats|when|where|which|how (old|many|much|tall|long|far|big|high|fast|heavy)|is|are|was|were|did|does|do|has|have|can you tell me|tell me)\b/i;
export const mayWantWeb = (text) => text.trim().length < 200 && ASKS.test(text) && !/```|<\w+[^>]*>|\d\s*[%+*\/^=]\s*\d|\d\s*%\s*of\b|\b(timer|what time is it|what day is it|roll|flip a coin|write|draw|make|create|code|function|convert)\b/i.test(text);
export const WEB_NEED_SYSTEM = 'Decide whether a message can only be answered properly by looking something up on the web. Say YES for a fact about the real world that has to be exactly right or changes with time: about a named real person (their age, job, where they are now), who holds a job or a title now (a company\'s CEO, a minister, a champion), a film\'s or show\'s cast or release, a named building\'s or place\'s figures (its height, population, opening hours), a company, a product, a price, a sports result, an event, a date, a record, the news. Say NO for everything else: general knowledge that does not change (science, history everyone knows, definitions, how things work), advice and what is better for someone, opinions, maths, writing, code, small talk, and anything about this conversation or about you. One word: YES or NO.';
// A message after an answer from the web that goes on from it ("can you find them in blue", "what about under $30",
// "any cheaper ones?"): short, and pointing back or changing what was asked.
const FOLLOW_WORDS = /\b(them|they|their|those|these|it|that one|this one|ones?|instead|what about|how about|and (in|at|from|under|for)|any (in|other|more|cheaper)|cheaper|another|others?|different|same (thing|ones?)|in (a |an )?(size|colou?r|blue|red|green|black|white|grey|gray|navy|pink|yellow|brown|beige|small|medium|large)|under \$?\d+|size \w+|more like)\b/i;
/** Whether a message goes on from an answer found on the web (for the turn after one). */
export const followsWeb = (text) => text.trim().length < 140 && !/```|<\w+[^>]*>/.test(text) && !/^\s*(thanks?|thank you|ok(ay)?|great|cool|nice|perfect|cheers)\b[\s!.]*$/i.test(text) && FOLLOW_WORDS.test(text);
/** Whether a reply was an answer from the web (as `browse` writes them). */
export const wasWeb = (reply) => /\*Read on the web: |^I looked on the web and couldn't find/.test(reply ?? '');
// A message that goes on from one is no task alone ("can you find them in the color blue" had the model search for
// "blue" and read a shop called Blue Bungalow; the user, 2026-11-18): the model writes it out whole first.
export const FOLLOW_SYSTEM = 'A person is asking an assistant that looks things up on the web. Write their newest message out as ONE complete request that can be understood without the conversation: keep what the newest message asks for or changes, and carry over from the earlier request everything it leaves unsaid (the thing, the shop or site, who it is for, any limit). One line, the request only.';
export const followAsk = (earlier, text) => `Earlier request: ${earlier}\nNewest message: ${text}\nThe complete request:`;
/** The model's line as the task; where it wrote none, the two requests together. */
export function followTask(said, earlier, text) {
  const line = String(said ?? '').split('\n').map((l) => l.trim().replace(/^(the complete request|request)\s*:\s*/i, '').replace(/^["“']|["”']$/g, '')).find((l) => l.length > 3);
  return line && line.length < 300 ? line : `${earlier} (and then: ${text})`;
}
/** The task without the /web it may start with. */
export const webTask = (text) => text.replace(/^\s*\/web\b\s*/i, '').trim();

/** Pages through a relay (scripts/relay.mjs's /fetch?url=): address -> { status, url, html }. A relay that gives no
 *  answer throws an error marked `unreachable`. */
export const relaySource = (relay, fetcher = fetch) => Object.assign(async (url) => {
  let got;
  try { got = await fetcher(`${relay}${relay.includes('?') ? '&' : `${relay.endsWith('/') ? '' : '/'}fetch?`}url=${encodeURIComponent(url)}`); } catch (e) { throw Object.assign(new Error(e.message ?? 'no answer'), { unreachable: true }); }
  if (!got.ok) throw new Error(decodeURIComponent(got.headers.get('x-relay-error') ?? String(got.status)));
  return { status: Number(got.headers.get('x-relay-status') ?? 200), url: decodeURI(got.headers.get('x-relay-url') ?? url), html: await got.text() };
}, {
  named: `the relay that fetches pages for me (${relay})`,
  // A picture is the relay's own address for it (it sends the header that lets this page show it).
  image: async (url) => `${relay}${relay.includes('?') ? '&' : `${relay.endsWith('/') ? '' : '/'}fetch?`}url=${encodeURIComponent(url)}`,
});

/** Pages through the tiny-ai web extension (front-end/extension): its bridge on this page carries each request to the
 *  extension, which fetches in this browser. No answer in 25 seconds: the extension is gone (`unreachable`). */
export function extensionSource(win = window) {
  let next = 1;
  const call = (kind, url, wait) => new Promise((done, fail) => {
    const id = `web-${next++}`;
    const end = (f, v) => { win.removeEventListener('message', hear); clearTimeout(timer); f(v); };
    const hear = (e) => {
      const m = e.data;
      if (e.source !== win || m?.from !== 'tiny-ai-web' || m.tinyAiWeb !== 'result' || m.id !== id) return;
      m.ok ? end(done, m) : end(fail, new Error(m.error ?? 'not fetched'));
    };
    const timer = setTimeout(() => end(fail, Object.assign(new Error('no answer from the extension'), { unreachable: true })), wait);
    win.addEventListener('message', hear);
    win.postMessage({ tinyAiWeb: kind, id, url }, win.location.origin);
  });
  return Object.assign((url) => call('fetch', url, 25000).then((m) => ({ status: m.status, url: m.url, html: m.html })), {
    named: 'the tiny-ai web extension',
    // A picture comes as a data: address (this page may show no other site's picture itself).
    image: (url) => call('image', url, 15000).then((m) => m.src ?? null),
  });
}

/** Tells `found(version)` when the extension's bridge says it is on this page (it does when the page loads, and
 *  when asked: a ping is sent now). */
export function watchExtension(found, win = window) {
  win.addEventListener('message', (e) => { if (e.source === win && e.data?.from === 'tiny-ai-web' && e.data.tinyAiWeb === 'hello') found(e.data.version ?? ''); });
  win.postMessage({ tinyAiWeb: 'ping' }, win.location.origin);
}

/** A page through `get` (a source above), read: { view, targets, url, host }. A page that can't be fetched reads as
 *  a line saying so. */
export async function fetchPage(get, url, { most = 4500, under = null, cheapest = false } = {}) {
  const none = (why) => ({ view: `Address: ${url}\nThe page could not be fetched (${why}).`, targets: [null], url, host: hostOf(url), failed: true });
  try {
    const got = await get(url);
    let read = readPage(got.html, got.url, { status: got.status, under, cheapest, most });
    // A Shopify shop's list or search built by its scripts: the shop's own data for the page says what is on it.
    const data = !read.blocked && read.products.filter((p) => p.url).length < 4 ? shopifyData(got.html, got.url) : null;
    if (data) {
      const extra = await get(data).then((d) => (d.status === 200 ? shopifyProducts(d.html, got.url) : []), () => []);
      if (extra.length) read = readPage(got.html, got.url, { status: got.status, under, cheapest, most, extra });
    }
    return { view: read.view, targets: read.targets, url: got.url, host: hostOf(got.url), failed: !!read.blocked || read.bare, status: got.status, title: read.title, icon: read.icon, picture: read.picture, products: read.products };
  } catch (e) {
    // The source itself gave no answer (not running, not allowed, no connection): nothing can be read through it.
    return { ...none(e.message ?? 'no answer'), unreachable: !!e.unreachable };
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
  // ("on this page ([0])": the link brings its own brackets.)
  let text = answer.replace(/\(\s*(\[\d+\])\s*\)/g, '$1').replace(/\s*\[(\d+)\]/g, (all, n) => {
    const to = last.targets[Number(n)]?.form ? null : last.targets[Number(n)]?.url;
    if (!to || cited.has(to)) return to ? '' : all.replace(/\[\d+\]/, '').trimEnd();
    cited.add(to);
    return ` ([${hostOf(to)}](${to.replace(/\)/g, '%29').replace(/\s/g, '%20')}))`;
  });
  const flat = (s) => s.replace(/\s/g, '');
  const unseen = [...new Set(answer.match(/\$\s?\d[\d,]*(?:\.\d{2})?/g) ?? [])].filter((p) => !seen.some((v) => flat(v.view).includes(flat(p))));
  const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
  // An answer from a site's page that cites nothing (an article, one thing's own page) gets that page's link; not
  // a price from a shop's list, where the thing named has a page of its own to cite.
  if (!cited.size && ownPage(last, answer)) { text += ` ([${hostOf(last.url)}](${last.url.replace(/\)/g, '%29').replace(/\s/g, '%20')}))`; cited.add(last.url); }
  if (unseen.length) text += `\n\n*Not confirmed: ${unseen.join(', ')} ${unseen.length === 1 ? 'was' : 'were'} on no page I read.*`;
  if (hosts.length) text += `\n\n*Read on the web: ${hosts.join(', ')}.*`;
  return { text, unseen, links: [...cited], hosts };
}

const ownPage = (page, answer = '') => !page.search && !page.failed && /^https?:/.test(page.url ?? '') && ((page.products?.length ?? 0) < 3 || !/\$\s?\d/.test(answer));

/** The page an answer was given from, as a card to show under it: its title, site and icon, and up to `most` of the
 *  things for sale it showed with their pictures and prices, the ones the answer cites first; a page with nothing
 *  for sale is its own picture, if it gives one. Null where there is nothing to show. */
export function cardOf(answer, page, most = 6) {
  if (!page || page.failed || !page.url) return null;
  const cited = new Set([...answer.matchAll(/\[(\d+)\]/g)].map((m) => page.targets[Number(m[1])]?.url).filter(Boolean));
  const all = (page.products ?? []).filter((p) => p.url).map((p) => ({ name: p.name.slice(0, 90), price: priceText(p), url: p.url, image: p.image ?? null, cited: cited.has(p.url) }));
  // (A price or two on a page that sells nothing, an article's or a shop's front page with "Free delivery over
  // $60", is not a shop's shelf: only what the answer cites.)
  const shelf = all.length >= 3 ? all : all.filter((p) => p.cited);
  const items = [...shelf.filter((p) => p.cited), ...shelf.filter((p) => !p.cited)].slice(0, most);
  if (!items.length && !page.picture) return null;
  return { title: page.title || page.host, host: page.host, url: page.url, icon: page.icon ?? null, picture: items.length ? null : page.picture, items };
}

/** What was recorded of an answer, a line each, written here and not by the model: what it says, what each [n] it
 *  cites is and on which site, the sites read, and each price that was on no page read. The request check judges
 *  the answer against these (code/world.js, JUDGE_SYSTEM_WEB). */
export function claimsOf(answer, last, seen, unseen = []) {
  const claims = [`The answer says: "${answer.replace(/\s*\[\d+\]/g, '').replace(/\s+/g, ' ').trim().slice(0, 400)}"`];
  const cited = [...new Set([...answer.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])))].filter((n) => last.targets[n]?.url);
  for (const n of cited) {
    const line = last.view.split('\n').find((l) => l.startsWith(`[${n}] `))?.slice(`[${n}] `.length) ?? '';
    const [name, price] = n === 0 ? [last.title ?? 'the page read'] : line.split(' | ');
    claims.push(`The answer gives a link to "${(name ?? '').slice(0, 90)}"${price ? `, shown at ${price}` : ''}, a page on the site ${hostOf(last.targets[n].url)}.`);
  }
  // (An answer from a site's page that cites nothing is given that page's link, answerText.)
  if (!cited.length && ownPage(last, answer)) claims.push(`The answer gives a link to the page it was read from, "${(last.title ?? '').slice(0, 90)}", on the site ${hostOf(last.url)}.`);
  else if (!cited.length) claims.push('The answer gives no link to any page.');
  const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
  claims.push(hosts.length ? `Sites read: ${hosts.join(', ')}.` : 'No site could be read.');
  for (const p of unseen) claims.push(`The price ${p} in the answer was on no page read.`);
  return claims;
}

/**
 * Browses for `task`. `ask(system, user, maxTokens)` is the model (one line back), `get` where pages come from (a
 * source above; or `relay`, a relay's address),
 * `onStep(words)` is told what is being done, `stopped()` ends it early.
 * `check` ({ list(task) -> expectations, judge(expectations, claims) -> verdicts }, the request check): an answer is
 * judged against what was asked, and with something not met the model goes on looking, up to `rounds` more answers
 * while each meets more than the one before; the answer that met most is the one given.
 * -> { text, answer, did, seen, unseen, links, card, check }: `text` is the reply (Markdown); `card` the page it was
 * given from (cardOf); `answer` null where the steps
 * ran out; `check` { expectations, verdicts, claims, answers } where the request check judged it.
 */
export async function browse(task, { relay, fetcher = fetch, get = relaySource(relay, fetcher), ask, steps = 8, onStep = () => {}, stopped = () => false, check = null, rounds = 2 } = {}) {
  const did = [], seen = [], opened = new Set();
  // A site's search box that showed things for sale, by site: a later page of the site whose box is a guess (a
  // thing's own page on Target names none) is searched the way that worked.
  const boxes = new Map();
  // A price limit or "the cheapest" in the task orders what a shop's long list shows of itself (web-read.js).
  const limit = /\b(?:under|below|less than|up to|no more than|max(?:imum)?(?: of)?|within)\s+(?:a\s+)?(?:budget of\s+)?(?:au|a|us)?\$?\s?(\d[\d,]*(?:\.\d+)?)/i.exec(task);
  const order = { under: limit ? Number(limit[1].replace(/,/g, '')) : null, cheapest: /\b(cheapest|lowest[- ]priced?|least expensive)\b/i.test(task) };
  const page = (url) => fetchPage(get, url, order);
  let sentOn = false;
  // `note` is said once, above the model's next line (a step that led nowhere is not written into what was done,
  // where the 4B read its own line back and said it again: ten FINDs of the same words, 2026-11-19).
  let now = { view: 'No page is open yet.', targets: [null] }, best = null, expectations = null, round = 0, budget = steps, again = 0, note = '';
  const answers = [];
  for (let step = 1; step <= budget && !stopped(); step++) {
    // Going round in circles (the same address asked for twice over): it is made to answer from what it has.
    const forced = again >= 2;
    const user = `Task: ${task}\n\n${did.length ? `What you have done so far:\n${did.map((d, i) => `${i + 1}. ${d}`).join('\n')}\n\n` : ''}The page you are on:\n${now.view}\n\n${forced ? 'You have seen these pages already. Your one line must start with ANSWER: say what the pages showed, citing numbers, or that you could not find it.\nANSWER' : `${note ? `${note}\n` : ''}Your one line:`}`;
    note = '';
    const said = await ask(BROWSE_SYSTEM, user, 160);
    // (Made to answer, its words are the answer; another search or link then ends the looking.)
    let s = parseStep(said);
    if (forced && !s && said.trim()) s = parseStep(`ANSWER ${said.trim()}`);
    if (stopped() || (forced && s?.verb !== 'ANSWER')) break;
    if (!s) { note = 'Your last line was none of FIND, OPEN, GO, TYPE, ANSWER.'; again += 0.5; continue; }
    // An answer from the search results, no site read yet: a result's few words are not the site's page (its price
    // may be old, and there is nothing to show of it). It is sent on to a result, once.
    if (s.verb === 'ANSWER' && now.search && !forced && !sentOn && now.targets.length > 1 && !seen.some((v) => !v.search && !v.failed)) {
      sentOn = true;
      note = 'These are search results, not a site\'s own page: GO to the result that fits and read its page, then ANSWER from what it shows.';
      continue;
    }
    if (s.verb === 'ANSWER') {
      // The card is of the page answered from; an answer from search results has none (no site's page is behind it).
      const t = { answer: s.rest, ...answerText(s.rest, now, seen), card: now.search ? null : cardOf(s.rest, now) };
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
        did.push(`Gave an answer (“${s.rest.replace(/\s+/g, ' ').slice(0, 90)}”); checked against what was asked, it did not show: ${missed.join(', ')}`);
        note = 'Go on looking for what the answer did not show, on another page or another site if need be, then ANSWER again.';
        continue;
      }
      break;
    }
    let url = null, what = '', tried = 0;
    // FIND straight after OPENing a site that has a search box means that site's search ("OPEN target.com.au", "FIND
    // blue linen shorts men" went to the whole web and ended on another shop): the words go into its box.
    // The same on any page of a site the task names ("at Target" on target.com.au, "on The Iconic" on theiconic.com.au).
    const flat = (t) => t.toLowerCase().replace(/[^a-z0-9]/g, '');
    const label = flat((now.host ?? '').split('.')[0]);
    const named = label.length > 2 && flat(task).includes(label);
    const form = now.failed ? -1 : boxes.has(now.host) ? now.targets.length : now.targets.findIndex((t) => t?.form);
    const typed = (n, words) => follow(boxes.has(now.host) ? [...now.targets.slice(0, n), boxes.get(now.host)] : now.targets, n, words);
    const box = s.verb === 'FIND' && !now.search && (now.by === 'OPEN' || named) ? form : -1;
    let searching = false;
    if (box > 0) { const words = withoutSite(s.rest, label); url = typed(box, words); tried = box; what = `Searched ${now.host} for “${words}”`; onStep(`Searching ${now.host} for “${words.slice(0, 60)}”…`); }
    else if (s.verb === 'FIND') {
      // (Quotation marks ask the search for the exact phrase, and "asics running shoes under 150" found nothing. On
      // the site the task names, where it has no search box, the search is kept to that site: "yoga mat" asked of
      // the whole web from Decathlon's page went to another shop.)
      const words = s.rest.replace(/["“”]/g, ' ').replace(/\s+/g, ' ').trim(), kept = named && !now.failed && !new RegExp(`site:|${now.host.split('.')[0]}`, 'i').test(words) ? `site:${now.host} ` : '';
      searching = true; url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(kept + words)}`; what = kept ? `Searched ${now.host} for “${words}” (through the web's search, kept to that site)` : `Searched the web for “${words}”`; onStep(`Searching the web for “${s.rest.slice(0, 60)}”…`);
    } else if (s.verb === 'OPEN') { url = /^https?:/i.test(s.rest) ? s.rest : `https://${s.rest.replace(/^\/+/, '')}`; what = `Opened ${hostOf(url)}`; }
    else if (s.verb === 'TYPE') {
      // ("TYPE linen shorts 4", the number last, and "TYPE linen shorts search box 3" are the 4B's now and then; a
      // number that is no search box means the page's box, if it has one.)
      const rest = s.rest.replace(/\b(in(to)?\s+)?(the\s+)?search\s*box\b/gi, ' ').replace(/[[\]<>]/g, ' ').replace(/\s+/g, ' ').trim();
      const first = /^(\d+)\s+(.+)$/.exec(rest), last = /^(.+?)\s+(\d+)$/.exec(rest);
      const m = first ?? (last ? [null, last[2], last[1]] : [null, '', rest]);
      const n = !boxes.has(now.host) && now.targets[Number(m[1])]?.form ? Number(m[1]) : form;
      const words = withoutSite(m[2] ?? '', named ? label : '');
      if (n > 0 && words && !/^words?$/i.test(words)) { url = typed(n, words); tried = n; what = `Searched ${now.host} for “${words}”`; onStep(`Searching ${now.host} for “${words.slice(0, 60)}”…`); }
      else { note = n > 0 ? 'TYPE needs the words to search for after the number, for example: TYPE 3 red umbrella' : 'This page has no search box. FIND <words> searches the web.'; again += 0.5; continue; }
    } else {
      const m = /^\[?(\d+)\]?/.exec(s.rest);
      url = m ? follow(now.targets, Number(m[1])) : null;
      const line = m && now.view.split('\n').find((l) => l.startsWith(`[${Number(m[1])}] `));
      what = `Followed [${m?.[1]}]${line ? ` “${line.slice(line.indexOf(']') + 2, 80)}”` : ''}`;
    }
    if (!url) { note = `There is no number ${s.rest.slice(0, 20)} on this page to follow.`; again += 0.5; continue; }
    // The same address again shows the same page: the model is told, and the step isn't spent fetching it.
    if (opened.has(url)) {
      note = now.search && now.targets.length > 1 ? `You have already searched for that, and the page you are on is its results. GO <number> opens one of them: pick the result that fits.`
        : `You have already done that (${what.slice(0, 80)}) and seen what it gave. Do something different: another number on this page, other words, another site, or ANSWER with what you have.`;
      again++;
      continue;
    }
    opened.add(url);
    again = 0;
    const box0 = tried ? boxes.get(now.host) ?? now.targets[tried] : null, from = now.host;
    if (s.verb !== 'FIND' && s.verb !== 'TYPE') onStep(`Reading ${hostOf(url)}…`);
    const before = now;
    now = await page(url);
    // A search box whose address was a guess (in no form, sent by the page's scripts) and the guess was wrong (The
    // Iconic's /search is "page not found"): the web's search, kept to that site, finds its pages instead.
    if (box0?.guessed && !now.unreachable && (now.status >= 400 || now.failed || !(now.products?.length > 0))) {
      const words = new URL(url).searchParams.get(box0.field) ?? '';
      const results = await page(`https://html.duckduckgo.com/html/?q=${encodeURIComponent(`site:${from} ${words}`)}`);
      if (!results.failed && results.targets.length > 1) { now = results; searching = true; what += ' (through the web\'s search, kept to that site)'; }
    }
    now.search = searching;
    now.by = s.verb;
    if (now.unreachable) return { text: `I couldn't reach ${get.named ?? 'what fetches pages for me'}, so nothing was looked up. Check that it is running, then ask again.`, answer: null, did, seen, unseen: [], links: [], unreachable: true };
    seen.push(now);
    // A page that would not show has nothing to go on from: the model stays on the page before it, whose other
    // numbers it can still follow ("kettle under $30": the first result refused, and it gave up with nine to try).
    if (now.failed && before.targets.length > 1) {
      did.push(`${what.slice(0, 140)}: the page would not show (${now.host} refuses to be read this way)`);
      note = `That page would not show, so you are still on the page before it. Pick another number${before.search ? ', a result from another site,' : ''} or search with other words.`;
      now = before;
      continue;
    }
    if (box0 && now.host === from && !searching && (now.products?.length ?? 0) >= 3) boxes.set(from, { form: true, field: box0.field, url: box0.url });
    did.push(`${what.slice(0, 140)}${now.failed ? ': the page would not show' : !searching && now.products ? `: ${now.products.length ? `${now.products.length} thing${now.products.length === 1 ? '' : 's'} for sale` : 'nothing for sale'} on the page` : ''}`);
  }
  if (!best) {
    const hosts = [...new Set(seen.filter((v) => !v.failed).map((v) => v.host))];
    return { text: stopped() ? 'Stopped.' : `I looked on the web and couldn't find that in ${steps} steps${hosts.length ? ` (read: ${hosts.join(', ')})` : ''}. Try naming a shop or a site.`, answer: null, did, seen, unseen: [], links: [] };
  }
  return { ...best, did, seen, check: best.verdicts ? { expectations, verdicts: best.verdicts, claims: best.claims, answers: answers.length } : null };
}

// Words for a site's own search box without the site's name or address in them ("white linen shirt iconic.com.au
// under $80" typed into The Iconic's box): the address goes, and any run of words that spell the site's name.
function withoutSite(words, label) {
  // (Nor quotation marks, nor a price limit: a shop's box looks for the words, and "under $80" finds nothing.)
  const ws = words.replace(new RegExp(ADDRESS.source, 'gi'), ' ').replace(/["“”]/g, ' ').replace(/\b(under|below|less than|up to|over|above|more than)\s+\$?\d[\d,.]*\s*(dollars|aud|usd)?/gi, ' ').replace(/\$\d[\d,.]*/g, ' ').split(/\s+/).filter(Boolean);
  const flat = (t) => t.toLowerCase().replace(/[^a-z0-9]/g, '');
  for (let n = 3; label && n >= 1; n--) for (let i = 0; i + n <= ws.length; i++) {
    const run = flat(ws.slice(i, i + n).join(''));
    if (run && (run === label || `the${run}` === label || run === `the${label}`)) { ws.splice(i, n); i--; }
  }
  return ws.join(' ').replace(/^(at|on|from|in)\s+|\s+(at|on|from|in)$/gi, '').trim() || words.trim();
}
