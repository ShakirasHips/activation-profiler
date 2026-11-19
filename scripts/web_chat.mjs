// The Web switch in the chat itself with its real model (headless Chromium, WebGPU): each task asked in a new chat
// with a relay set (scripts/relay.mjs) and Web on, and what the reply says, its links and the line above it.
// 2026-11-18; docs/chat.md, *Reading other sites through a relay*.
//
//   node scripts/web_chat.mjs <site url> <tasks.json> <out.json> [relay] [profile folder]      MODEL=models/<file>.bin
//   WORLD=1: the request check on (the answer judged against what was asked)
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [url, file, out, relay = 'http://127.0.0.1:8899', profile = 'runs/build/night-1115/chat/profile'] = process.argv.slice(2);
const tasks = JSON.parse(readFileSync(file, 'utf8'));
const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1400, height: 900 }, executablePath: '/usr/bin/chromium', ignoreDefaultArgs: ['--enable-unsafe-swiftshader'],
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--disable-vulkan-surface'], env: { ...process.env, VK_DRIVER_FILES: '/usr/share/vulkan/icd.d/nvidia_icd.json' } });
const page = ctx.pages()[0] ?? (await ctx.newPage());
page.on('pageerror', (e) => console.log('page error:', e.message));
page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text().slice(0, 200)));
await page.addInitScript(([relay, m, w, t]) => { localStorage.setItem('chat-think', t || 'off'); localStorage.setItem('chat-relay', relay); localStorage.setItem('chat-web', 'on'); localStorage.setItem('chat-gpu', 'on'); if (w) localStorage.setItem('page-world', w); if (m) localStorage.setItem('chat-model-path', m); }, [relay, process.env.MODEL ?? '', process.env.WORLD ?? '', process.env.THINK ?? '']);
await page.goto(url);
const res = [];
for (const [q, fresh] of tasks.flatMap((t) => (Array.isArray(t) ? t.map((m, i) => [m, i === 0]) : [[t, true]]))) {
  if (fresh) await page.locator('#new').click().catch(() => {});
  const started = Date.now(), lines = new Set();
  await page.locator('#input').fill(q);
  await page.locator('#input').press('Enter');
  const done = () => page.evaluate(() => { const last = [...document.querySelectorAll('.msg.bot')].at(-1), stop = document.querySelector('#stop'); return !!last?.querySelector('.meta') && (!stop || stop.hidden); });
  while (!(await done()) && Date.now() - started < 10 * 60e3) { lines.add(await page.locator('.route').last().textContent().catch(() => '')); await page.waitForTimeout(250); }
  const reply = page.locator('.msg.bot').last();
  await page.waitForTimeout(4000);   // the card's pictures
  const r = { task: q, did: await page.locator('.route').last().getAttribute('title').catch(() => ''), steps: [...lines].filter(Boolean), route: await page.locator('.route').last().textContent().catch(() => ''), text: await reply.locator('.md').first().innerText().catch(() => ''),
    card: await reply.locator('.web-card').evaluateAll((cs) => cs.map((c) => ({ page: c.querySelector('.web-card-head')?.href, items: c.querySelectorAll('.web-card-item').length, cited: c.querySelectorAll('.web-card-item.cited').length, pictures: [...c.querySelectorAll('.web-card-pic img, .web-card-picture')].filter((i) => i.naturalWidth > 1).length }))[0] ?? null).catch(() => null),
    links: await reply.locator('.md a').evaluateAll((as) => as.map((a) => a.href)), meta: await reply.locator('.meta').first().textContent().catch(() => ''), status: await page.locator('#model-text').textContent().catch(() => ''), seconds: Math.round((Date.now() - started) / 1000) };
  res.push(r);
  writeFileSync(out, JSON.stringify(res, null, 1));
  console.log(`\n=== ${q}  (${r.seconds} s; ${r.status})`);
  for (const l of r.steps) console.log(`  ${l.slice(0, 120)}`);
  for (const l of (r.did ?? '').split('\n')) console.log(`    ${l}`);
  console.log(`  ${r.text.replace(/\n+/g, '\n  ')}`);
  for (const l of r.links) console.log(`  -> ${l}`);
  console.log(`  ${r.meta}`);
  const check = await reply.locator('.page-check').getAttribute('title').catch(() => null);
  for (const l of (check ?? '').split('\n').filter(Boolean)) console.log(`      ${l}`);
}
await ctx.close();
