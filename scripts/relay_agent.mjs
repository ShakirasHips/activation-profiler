// A model browsing through the relay (2026-11-18, a prototype; docs/chat.md, *Reading other sites through a relay*):
// it is given a task and, each step, the page it is on as the chat's reader shows it (front-end/chat/web-read.js),
// and says one thing to do: search the web, follow a number, type into a search box, or answer. What it answers is
// then held against what was seen: every price in the answer must have been on a page it read, and every [n] it
// cites becomes that page's address.
//
//   node scripts/relay_agent.mjs <tasks.json | "a task"> <out.json> [port] [relay] [site]
import { createRequire } from 'node:module';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [what, out, port = '8795', relay = 'http://127.0.0.1:8899', site = 'http://localhost:8787/about/'] = process.argv.slice(2);
const tasks = existsSync(what) ? JSON.parse(readFileSync(what, 'utf8')) : [what];
const STEPS = Number(process.env.STEPS ?? 8);
const SYSTEM = [
  'You find things on the web for a person. Each turn you are shown the page you are on: things for sale with prices, search boxes and links, each with a number in [brackets]. You can\'t see anything else, so say only what a page showed you.',
  'Reply with ONE line, one of:',
  'FIND words            search the web for those words',
  'OPEN address          open a site by its address, such as target.com.au',
  'GO n                  follow the link or the thing for sale numbered n',
  'TYPE n words          type the words into search box n',
  'ANSWER text           the answer for the person, when the page shows what they asked for. Name the thing, give its price as shown, and cite its number like [3] so they get the link.',
  'Shops have a search box: use it. Don\'t go round in circles: if a page won\'t show, try another shop.',
].join('\n');

async function ask(messages) {
  const r = await fetch(`http://localhost:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, temperature: 0.1, seed: 1, max_tokens: 160 }) });
  return (await r.json()).choices[0].message.content.trim();
}

const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(site);
const open = (url) => page.evaluate(async ([relay, url]) => {
  const { readPage } = await import('/chat/web-read.js');
  try {
    const got = await fetch(`${relay}/fetch?url=${encodeURIComponent(url)}`);
    if (!got.ok) return { view: `Address: ${url}\nThe page could not be fetched (${decodeURIComponent(got.headers.get('x-relay-error') ?? got.status)}).`, targets: [null] };
    const read = readPage(await got.text(), decodeURI(got.headers.get('x-relay-url')), { status: Number(got.headers.get('x-relay-status')), most: 4500 });
    return { view: read.view, targets: read.targets };
  } catch (e) { return { view: `Address: ${url}\nThe page could not be fetched (${e.message}).`, targets: [null] }; }
}, [relay, url]);
const follow = (targets, n, words) => page.evaluate(async ([targets, n, words]) => (await import('/chat/web-read.js')).follow(targets, n, words), [targets, n, words]);

const res = [];
for (const task of tasks) {
  console.log(`\n=== ${task}`);
  const did = [], seen = [];
  let now = { view: 'No page is open yet.', targets: [null] }, answer = null, started = Date.now();
  for (let step = 1; step <= STEPS && answer === null; step++) {
    const user = `Task: ${task}\n\n${did.length ? `What you have done so far:\n${did.map((d, i) => `${i + 1}. ${d}`).join('\n')}\n\n` : ''}The page you are on:\n${now.view}\n\nYour one line:`;
    const said = await ask([{ role: 'system', content: SYSTEM }, { role: 'user', content: user }]);
    const line = said.split('\n').find((l) => /^\s*(FIND|OPEN|GO|TYPE|ANSWER)\b/i.test(l))?.trim() ?? said.split('\n')[0];
    const m = /^(FIND|OPEN|GO|TYPE|ANSWER)\s*(.*)$/is.exec(line);
    let url = null, note = '';
    if (!m) note = 'not one of the five lines';
    else if (m[1].toUpperCase() === 'ANSWER') { answer = said.slice(said.toUpperCase().indexOf('ANSWER') + 6).trim(); break; }
    else if (m[1].toUpperCase() === 'FIND') url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(m[2])}`;
    else if (m[1].toUpperCase() === 'OPEN') url = /^https?:/i.test(m[2]) ? m[2].trim() : `https://${m[2].trim()}`;
    else {
      const [, n, words = ''] = /^\[?(\d+)\]?\s*(.*)$/.exec(m[2]) ?? [];
      url = n ? await follow(now.targets, Number(n), words) : null;
      if (!url) note = 'that number leads nowhere';
    }
    if (url) { now = await open(url); seen.push(now.view); note = now.view.split('\n').slice(0, 3).join(' | ').slice(0, 200); }
    did.push(`${line.slice(0, 120)}${url ? '' : ` (${note})`}`);
    console.log(`  ${step}. ${line.slice(0, 110)}\n       -> ${note}`);
  }
  // The answer against what was seen: its prices on a page read, its [n] as the last page's addresses.
  let checked = null;
  if (answer !== null) {
    const prices = answer.match(/\$\s?\d[\d,]*(?:\.\d{2})?/g) ?? [];
    const unseen = prices.filter((p) => !seen.some((v) => v.replace(/\s/g, '').includes(p.replace(/\s/g, ''))));
    const cited = [...answer.matchAll(/\[(\d+)\]/g)].map((x) => Number(x[1]));
    const links = cited.map((n) => now.targets[n]?.url ?? null);
    const named = cited.map((n) => now.view.split('\n').find((l) => l.startsWith(`[${n}] `)) ?? null);
    checked = { prices, unseen, cited, links, named };
    console.log(`  ANSWER ${answer.slice(0, 300)}`);
    console.log(`  held against what was seen: ${prices.length} price${prices.length === 1 ? '' : 's'}, ${unseen.length} never on a page read${unseen.length ? ` (${unseen.join(', ')})` : ''}; cites ${cited.map((n, i) => `[${n}] ${named[i] ?? 'nothing'} -> ${links[i] ?? 'no address'}`).join('; ') || 'nothing'}`);
  } else console.log(`  no answer in ${STEPS} steps`);
  res.push({ task, did, answer, checked, seconds: Math.round((Date.now() - started) / 1000), last: now.view });
  writeFileSync(out, JSON.stringify(res, null, 1));
}
await browser.close();
