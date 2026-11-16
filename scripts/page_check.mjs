// The chat's own check of a page (front-end/code/page-check.js, events made in the page) beside the behaviour
// probe's (scripts/web_behave.mjs probe, a real mouse and keyboard), on the same programs (2026-11-15).
//   node scripts/page_check.mjs <conversations.jsonl> <the probe's PROBE_WHY file> [out.jsonl]
// Prints how often the two agree, and what the chat's check would do with each of the probe's kinds of failure.
import { readFileSync, writeFileSync } from 'fs';
import { createRequire } from 'module';
import { pageToCheck } from '../front-end/code/page-check.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const [convs, whys, out] = process.argv.slice(2);
const rows = (f) => readFileSync(f, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
const all = rows(convs), replies = all.map((r) => r.messages.at(-1).content), probe = rows(whys);
const asked = all.map((r) => r.messages.findLast((m) => m.role === 'user')?.content ?? '');
const HOME = 'http://check.test/';
const file = (name) => readFileSync(new URL(`../front-end/code/${name}`, import.meta.url), 'utf8');
const browser = await chromium.launch();
const results = new Array(replies.length);
let next = 0;
await Promise.all(Array.from({ length: Number(process.env.CHECK_PARALLEL ?? 4) }, async () => {
  // A program that never ends takes the checking page with it: a new one then, or every check after it fails too.
  const open = async () => {
  const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
  await page.route('**/*', (r) => {
    const u = r.request().url();
    if (u === HOME) return r.fulfill({ contentType: 'text/html', body: '<!doctype html><title>check</title><body>' });
    if (u.startsWith(HOME) && u.endsWith('.js')) return r.fulfill({ contentType: 'text/javascript', body: file(u.slice(HOME.length)) });
    return r.abort();
  });
  await page.goto(HOME);
  return page;
  };
  let page = await open();
  for (let i = next++; i < replies.length; i = next++) {
    const parts = pageToCheck(replies[i]);
    if (!parts) { results[i] = { works: null, why: 'not checked' }; continue; }
    results[i] = await Promise.race([
      page.evaluate(async ([p, q]) => (await import('/page-check.js')).checkPage(p, { asked: q }), [parts, asked[i]]),
      new Promise((ok) => setTimeout(() => ok({ works: false, why: 'the checking page hung' }), 20000)),
    ]).catch((e) => ({ works: false, why: `the checking page failed: ${e.message.split('\n')[0]}` }));
    if (results[i].why.startsWith('the checking page')) { page.close().catch(() => {}); page = await open(); }
  }
  await page.close().catch(() => {});
}));
await browser.close();
const kind = (w) => (w.works ? 'works' : String(w.why).split(':')[0]);
const table = {};
for (let i = 0; i < replies.length; i++) ((table[kind(probe[i])] ??= {})[results[i].works === null ? 'not checked' : kind(results[i])] ??= []).push(i);
let same = 0, checked = 0;
for (let i = 0; i < replies.length; i++) if (results[i].works !== null) { checked++; same += results[i].works === !!probe[i].works; }
console.log(`${replies.length} programs, ${checked} checked in the page; the two agree on ${same} (${((100 * same) / checked).toFixed(0)}%)`);
for (const [p, m] of Object.entries(table)) console.log(`  probe "${p}": ${Object.entries(m).map(([k, v]) => `${v.length} ${k}`).join(', ')}`);
if (out) writeFileSync(out, results.map((r, i) => JSON.stringify({ ...r, probe: probe[i].why })).join('\n') + '\n');
