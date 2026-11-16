// Retry and check in the chat itself, with its real model (headless Chromium; docs/packages.md, *Retry and check*):
// each request asked in a new chat with the check on or off, the final reply's code written out for
// `web_behave.mjs probe` and what the reply's footer says of the tries. 2026-11-16.
//
//   node scripts/page_check_chat.mjs <site url> <requests.jsonl> <n> <out.jsonl> <check 1|0> [profile folder]
import { createRequire } from 'node:module';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [url, file, n, out, check = '1', profile = 'runs/build/night-1115/chat/profile'] = process.argv.slice(2);
if (!url || !out) throw new Error('usage: page_check_chat.mjs <site url> <requests.jsonl> <n> <out.jsonl> <check 1|0> [profile folder]');
const prompts = readFileSync(file, 'utf8').trim().split('\n').slice(0, Number(n))
  .map((l) => { const r = JSON.parse(l); return r.question ?? r.messages.find((m) => m.role === 'user').content; });

const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1400, height: 900 } });
const page = ctx.pages()[0] ?? (await ctx.newPage());
// MODEL=models/<file>.bin: another of the site's models, as the settings' model menu would choose it.
await page.addInitScript(([c, m]) => { localStorage.setItem('chat-think', 'off'); localStorage.setItem('page-check', c); if (m) localStorage.setItem('chat-model-path', m); }, [check, process.env.MODEL ?? '']);
await page.goto(url);
writeFileSync(out, '');
for (const q of prompts) {
  await page.locator('#new').click().catch(() => {});
  const started = Date.now();
  await page.locator('#input').fill(q);
  await page.locator('#input').press('Enter');
  // Done when the last reply has its footer and, with the check on, a verdict that isn't "Trying the page…" and no
  // rewrite is under way (a rewrite replaces the reply, so its footer goes while it is written).
  await page.waitForFunction((on) => {
    const bots = document.querySelectorAll('.msg.bot');
    const last = bots[bots.length - 1];
    if (!last || !last.querySelector('.meta') || document.querySelector('.tried')) return false;
    if (!on) return true;
    const c = last.querySelector('.page-check');
    return c ? /^Page tried/.test(c.textContent) : !!last.dataset.settled || (last.dataset.settled = String(Date.now())) && false;
  }, check === '1', { timeout: 30 * 60e3, polling: 500 });
  await page.waitForTimeout(check === '1' ? 2500 : 0);
  const reply = page.locator('.msg.bot').last();
  const answer = await reply.evaluate((el) => [...el.querySelectorAll('pre')]
    .map((p) => '```' + (p.dataset.lang ?? '') + '\n' + (p.querySelector('code') ?? p).textContent + '\n```').join('\n\n'));
  const tried = await reply.locator('.page-check').textContent().catch(() => '');
  const meta = (await reply.locator('.meta').textContent()).trim();
  const route = await page.locator('.route').last().textContent().catch(() => '');
  appendFileSync(out, JSON.stringify({ question: q, answer, tried, route, meta, seconds: Math.round((Date.now() - started) / 1000) }) + '\n');
  console.log(`${q.slice(0, 50)} | ${tried || 'no check'} | ${Math.round((Date.now() - started) / 1000)} s`);
}
await ctx.close();
