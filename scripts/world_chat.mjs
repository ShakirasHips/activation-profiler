// What was meant against what was made, in the chat itself with its real model (headless Chromium; `?world=1`,
// front-end/code/world.js; docs/packages.md, *A list of expectations*): each conversation's requests asked in turn
// in a new chat, and for each turn what the reply's footer says (the tries, how many expectations were seen, and the
// list with a mark each from its tooltip) and the final reply's code. 2026-11-16.
//
//   node scripts/world_chat.mjs <site url> <conversations.json> <out.jsonl> <world 1|0> [profile folder]
//
// <conversations.json>: [[first request, follow-up, ...], ...]. MODEL=models/<file>.bin: another of the site's models.
import { createRequire } from 'node:module';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [url, file, out, world = '1', profile = 'runs/build/night-1115/chat/profile'] = process.argv.slice(2);
if (!url || !out) throw new Error('usage: world_chat.mjs <site url> <conversations.json> <out.jsonl> <world 1|0> [profile folder]');
const convs = JSON.parse(readFileSync(file, 'utf8'));

// PACKAGES=off: the Packages switch off (a model with a package of its own answers alone). CONTEXT, TRIES: those menus.
// TESTS=0: no test written for each thing asked for (the judge alone, as before 2026-11-17).
// GPU=1: the system's Chromium with WebGPU on the graphics card, and the chat's GPU switch on.
const GPU = process.env.GPU === '1';
const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1400, height: 900 }, ...(GPU ? { executablePath: '/usr/bin/chromium', ignoreDefaultArgs: ['--enable-unsafe-swiftshader'],
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--disable-vulkan-surface'], env: { ...process.env, VK_DRIVER_FILES: '/usr/share/vulkan/icd.d/nvidia_icd.json' } } : {}) });
const page = ctx.pages()[0] ?? (await ctx.newPage());
page.on('pageerror', (e) => console.log('page error:', e.message));
await page.addInitScript(([w, m, g, c, t, k, x]) => { localStorage.setItem('chat-think', 'off'); localStorage.setItem('page-check', '1'); localStorage.setItem('page-world', w); if (m) localStorage.setItem('chat-model-path', m); localStorage.setItem('chat-gpu', g ? 'on' : 'off'); if (c) localStorage.setItem('chat-context', c); localStorage.setItem('page-tries', t || '4'); localStorage.setItem('chat-followups', 'off'); localStorage.setItem('chat-packages', k || 'on'); localStorage.setItem('chat-packages-own', k || 'on'); localStorage.setItem('page-tests', x || '1'); }, [world, process.env.MODEL ?? '', GPU, process.env.CONTEXT ?? '', process.env.TRIES ?? '', process.env.PACKAGES ?? '', process.env.TESTS ?? '']);
page.on('console', (m) => (m.type() === 'error' || /GPU memory|compact|shorter/i.test(m.text())) && console.log('console:', m.text().slice(0, 200)));
await page.goto(url);
writeFileSync(out, '');
// The last reply's footer when nothing more is coming: no rewrite under way, and the check's line not mid-way.
const settled = () => page.evaluate(() => {
  const last = [...document.querySelectorAll('.msg.bot')].at(-1);
  const stop = document.querySelector('#stop');
  if (!last || !last.querySelector('.meta') || document.querySelector('.tried') || (stop && !stop.hidden)) return null;
  const c = last.querySelector('.page-check');
  if (c && !/^Page tried/.test(c.textContent)) return null;
  if (c && /…$/.test(c.textContent)) return null;
  return { tried: c?.textContent ?? '', list: c?.title ?? '' };
});
for (const [ci, turns] of convs.entries()) {
  await page.locator('#new').click().catch(() => {});
  for (const [ti, q] of turns.entries()) {
    const started = Date.now();
    const lines = new Set();
    await page.locator('#input').fill(q);
    await page.locator('#input').press('Enter');
    let same = 0, was = null;
    // Settled the same way for three seconds (a rewrite starts a moment after the verdict that asks for it).
    while (same < 6) {
      await page.waitForTimeout(500);
      for (const t of await page.locator('.tried').allTextContents()) lines.add(t);
      const now = JSON.stringify(await settled());
      same = now !== 'null' && now === was ? same + 1 : 0;
      was = now;
      if (Date.now() - started > 30 * 60e3) break;
      if (await page.locator('.msg.error').count() && !(await page.evaluate(() => document.querySelector('#stop') && !document.querySelector('#stop').hidden))) { same++; }
    }
    const s = (await settled()) ?? { tried: 'timed out', list: '' };
    const reply = page.locator('.msg.bot').last();
    const answer = await reply.evaluate((el) => [...el.querySelectorAll('pre')]
      .map((p) => '```' + (p.dataset.lang ?? '') + '\n' + (p.querySelector('code') ?? p).textContent + '\n```').join('\n\n'));
    const route = await page.locator('.route').last().textContent().catch(() => '');
    const status = await page.locator('#model-text').textContent().catch(() => '');
    const failed = await page.locator('.msg.error').last().textContent().catch(() => '');
    const text = (await reply.locator('.md').first().textContent().catch(() => '')).slice(0, 400);
    const tries = await reply.locator('.tries li').allTextContents();
    const meta = await reply.locator('.meta').first().textContent().catch(() => '');
    const store = await reply.locator('.store').evaluate((d) => { d.open = true; return d.innerText; }).catch(() => '');
    appendFileSync(out, JSON.stringify({ conversation: ci, turn: ti, question: q, answer, text, tries, store, meta, status, failed, ...s, rewrites: [...lines], route, seconds: Math.round((Date.now() - started) / 1000) }) + '\n');
    console.log(`[${ci}.${ti}] ${q.slice(0, 60)} | ${s.tried || 'no check'} | ${Math.round((Date.now() - started) / 1000)} s`);
    console.log(`      meta: ${meta.slice(0, 160)}`);
    for (const l of tries) console.log(`      * ${l}`);
    if (store) console.log(store.replace(/^/gm, '      | '));
    for (const l of s.list.split('\n').filter(Boolean)) console.log(`      ${l}`);
  }
}
await ctx.close();
