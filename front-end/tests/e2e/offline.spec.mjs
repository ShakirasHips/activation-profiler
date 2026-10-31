// The site as an app: its manifest, and the service worker (sw.js) keeping the pages' files so the chat opens and
// answers without a network. The stand-in model (fake-worker.js) needs no network, so the page itself is what's tested.
import { readFileSync } from 'node:fs';
import { test, expect } from '@playwright/test';
import { ISOLATED } from './helpers.mjs';

const fake = readFileSync(new URL('fake-worker.js', import.meta.url), 'utf8');
test.use({ serviceWorkers: 'allow' });

test('the manifest names a start page and icons that are there', async ({ page, request }) => {
  await page.goto('/');
  const href = await page.locator('link[rel="manifest"]').getAttribute('href');
  const m = await (await request.get(href)).json();
  expect(m.start_url).toBe('/');
  expect(m.display).toBe('standalone');
  expect(m.icons.some((i) => i.sizes === '512x512' && i.purpose === 'maskable')).toBe(true);
  for (const i of m.icons) expect((await request.get(i.src)).status(), i.src).toBe(200);
});

test('once opened, the chat opens and answers with no network', async ({ page, context, browserName }) => {
  test.skip(browserName === 'webkit', "WebKit's service workers can't be taken offline in Playwright");
  // Through the context, which also sees the service worker's own requests.
  await context.route(/\/chat-worker[-.\w]*\.js$/, (r) => r.fulfill({ contentType: 'text/javascript', headers: ISOLATED, body: fake }));
  await page.goto('/');
  await page.evaluate(() => navigator.serviceWorker.ready);
  // Opened again, under the service worker, which keeps what the page loads.
  await page.reload();
  await expect.poll(() => page.evaluate(() => !!navigator.serviceWorker.controller)).toBe(true);
  await expect(page.locator('#model-text')).toContainText('226 MB to download once');
  await context.setOffline(true);
  await page.reload();
  await expect(page.locator('h1')).toHaveText('tiny-ai chat');
  await expect(page.locator('#model-text')).toContainText('226 MB to download once');
  await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
  await expect(page.locator('.msg.bot strong')).toHaveText('underproofed');
  // Still cross-origin isolated (the kept page has its headers), so the model can use threads.
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
  await context.setOffline(false);
});
