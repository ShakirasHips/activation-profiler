// The behaviour test (scripts/web_behave.mjs) in the chat itself, with its real model (headless Chromium): each of the
// 8 prompts asked in a new chat `n` times, as a person would (the router, the package it picks, the page's sampler and
// repetition guard, Think as set), the reply's code blocks written out for `web_behave.mjs score`. 2026-11-04, after
// the guard was found to bend code's names (docs/packages.md, *The repetition guard and code*).
//
//   node scripts/web_behave_chat.mjs <site url> <n a prompt> <out.jsonl> [think on|off] [profile folder]
//   node scripts/web_behave.mjs score <out.jsonl> --show
import { createRequire } from 'node:module';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [url, per = '2', out, think = 'on', profile = 'runs/build/mem-check/local-chromium'] = process.argv.slice(2);
if (!url || !out) throw new Error('usage: web_behave_chat.mjs <site url> <n a prompt> <out.jsonl> [think on|off] [profile folder]');
// BEHAVE_PROMPTS: another file of prompts in the same form ({messages: [{role: 'user', content}]}).
const prompts = readFileSync(process.env.BEHAVE_PROMPTS || 'runs/build/webbehave/q/js/train.jsonl', 'utf8').trim().split('\n')
  .map((l) => JSON.parse(l).messages.find((m) => m.role === 'user').content);

const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1400, height: 900 } });
const page = ctx.pages()[0] ?? (await ctx.newPage());
await page.addInitScript((t) => localStorage.setItem('chat-think', t), think);
await page.goto(url);
writeFileSync(out, '');
for (const q of prompts) {
  for (let s = 0; s < Number(per); s++) {
    await page.locator('#new').click().catch(() => {});
    const n = await page.locator('.msg.bot .meta').count();
    await page.locator('#input').fill(q);
    await page.locator('#input').press('Enter');
    await page.locator('.msg.bot .meta').nth(n).waitFor({ timeout: 20 * 60e3 });
    const reply = page.locator('.msg.bot').last();
    // The reply's code blocks as fenced in its text (language and all), and what its line says (the package, tokens).
    const answer = await reply.evaluate((el) => [...el.querySelectorAll('pre')]
      .map((p) => '```' + (p.dataset.lang ?? '') + '\n' + (p.querySelector('code') ?? p).textContent + '\n```').join('\n\n'));
    const meta = (await page.locator('.msg.bot .meta').nth(n).textContent()).trim();
    appendFileSync(out, JSON.stringify({ question: q, answer, package: 'chat', meta }) + '\n');
    console.log(`${q.slice(0, 40)} | ${meta.slice(0, 80)} | ${answer.length} chars`);
  }
}
await ctx.close();
