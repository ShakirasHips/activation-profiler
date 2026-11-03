// Changing a page after it was written, in the chat itself with its real model (headless Chromium): for held-out
// short requests (scripts/web_edit.py asks --held, and the teacher's change asked for each), a new chat asks the request,
// then the change; the second reply's page must keep the first's ids, classes and functions (four in five at least),
// differ from it, and run without an error (the code page's Run and console). 2026-11-03, after the user's counter page
// came back as a new page with no counter when asked for a blue background.
//
//   node scripts/web_edit_chat.mjs <site url> <n a domain> [profile folder]
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [url = 'http://localhost:8787/', per = '10', profile = 'runs/build/mem-check/local-chromium'] = process.argv.slice(2);
const cases = [];
for (const d of ['html', 'css', 'js']) {
  const rows = readFileSync(`runs/build/web-edit/${d}-answer-held.jsonl`, 'utf8').trim().split('\n').map((l) => JSON.parse(l).turns);
  // One change for each page (the teacher wrote several for some), the first `per` pages.
  const seen = new Set();
  cases.push(...rows.filter(([q]) => !seen.has(q) && seen.add(q)).slice(0, Number(per)).map(([q, , ask]) => ({ d, q, ask })));
}
const codeOf = (t) => [...t.matchAll(/```[^\n]*\n([\s\S]*?)```/g)].map((m) => m[1]).join('\n');
const names = (c) => new Set([...c.matchAll(/\bid\s*=\s*["']([^"']+)/g)].map((m) => m[1])
  .concat([...c.matchAll(/\bclass\s*=\s*["']([^"']+)/g)].flatMap((m) => m[1].split(/\s+/)))
  .concat([...c.matchAll(/\bfunction\s+([A-Za-z_$][\w$]*)/g)].map((m) => m[1])));

const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1400, height: 900 } });
const page = ctx.pages()[0] ?? (await ctx.newPage());
await page.goto(url);
const ask = async (q) => {
  const n = await page.locator('.msg.bot .meta').count();
  await page.locator('#input').fill(q);
  await page.locator('#input').press('Enter');
  await page.locator('.msg.bot .meta').nth(n).waitFor({ timeout: 20 * 60e3 });
  const reply = page.locator('.msg.bot').last();
  // The reply's code as written (the code blocks' text without their buttons).
  return reply.evaluate((el) => [...el.querySelectorAll('pre')].map((p) => '```\n' + (p.querySelector('code') ?? p).textContent + '\n```').join('\n'));
};
const by = {};
for (const c of cases) {
  await page.locator('#new').click().catch(() => {});
  const first = codeOf(await ask(c.q));
  const second = codeOf(await ask(c.ask));
  const had = names(first), kept = [...had].filter((x) => names(second).has(x)).length;
  let verdict;
  if (!first.trim()) verdict = 'no first page';
  else if (!second.trim()) verdict = 'no code in the change';
  else if (first.replace(/\s+/g, '') === second.replace(/\s+/g, '')) verdict = 'unchanged';
  else if (had.size && kept < 0.8 * had.size) verdict = `a new page (kept ${kept} of ${had.size})`;
  else {
    const run = page.locator('.msg.bot').last().locator('.run-code');
    verdict = 'kept';
    if (await run.count()) {
      await run.last().click();
      await page.waitForTimeout(2000);
      const code = page.frameLocator('aside.side iframe');
      const errors = await code.locator('.cv-line.error').count().catch(() => 0);
      if (errors) verdict = 'kept, but its code fails';
      await code.getByRole('button', { name: 'Close' }).click().catch(() => {});
    }
  }
  const k = (by[c.d] ??= { kept: 0, n: 0 });
  k.n++;
  k.kept += verdict === 'kept';
  console.log(`${c.d}: ${verdict} | ${c.q.slice(0, 50)} / ${c.ask.slice(0, 50)}`);
}
console.log(Object.entries(by).map(([d, k]) => `${d} ${k.kept}/${k.n}`).join(', '), `— all ${Object.values(by).reduce((a, k) => a + k.kept, 0)}/${cases.length} changed and kept`);
await ctx.close();
