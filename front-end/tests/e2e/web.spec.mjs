// The Web switch (chat/web-browse.js, chat/web-read.js): with a relay set and the switch on, a question to go to the
// web for is answered by the model browsing through the relay, a line a step; its answer's [n] become links and a
// price that was on no page read is said to be unconfirmed.
import { test, expect } from '@playwright/test';
import { closeSettings, openChat, openSettings } from './helpers.mjs';

const RESULTS = '<html><head><title>linen shorts at Search</title></head><body><main><a href="https://shop.test/search?q=linen">Linen shorts | Shop</a> <a href="https://other.test/linen">Linen at Other</a> <a href="https://third.test/">Third shop</a></main></body></html>';
const SHOP = `<html><head><title>Shop: linen</title><script type="application/ld+json">${JSON.stringify({ '@type': 'Product', name: 'Linen Shorts', url: '/p/linen-shorts', offers: { price: '35.00', priceCurrency: 'AUD' } })}</script></head>
<body><form action="/search"><input type="search" name="q" placeholder="Search the shop"></form><main><article><a href="/p/cord-shorts"><h3>Cord Shorts</h3><span class="price">$49.95</span></a></article></main></body></html>`;

async function withRelay(page, on = true) {
  const asked = [];
  await page.route('http://relay.test/**', (route) => {
    const to = new URL(route.request().url()).searchParams.get('url');
    asked.push(to);
    route.fulfill({ status: 200, contentType: 'text/html', body: /shop\.test/.test(to) ? SHOP : RESULTS,
      headers: { 'access-control-allow-origin': '*', 'access-control-expose-headers': 'x-relay-status, x-relay-url', 'x-relay-status': '200', 'x-relay-url': to } });
  });
  await page.addInitScript((on) => { localStorage.setItem('chat-relay', 'http://relay.test'); if (on) localStorage.setItem('chat-web', 'on'); }, on);
  return asked;
}

test('with Web on, a question to find something is answered from pages read through the relay, with a link and what was not confirmed', async ({ page }) => {
  const asked = await withRelay(page);
  await openChat(page);
  await page.locator('#input').fill('Find linen shorts and tell me the price.');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot').last();
  await expect(reply).toContainText('The Linen Shorts are $35');
  await expect(reply.locator('a[href="https://shop.test/p/linen-shorts"]')).toHaveText('shop.test');
  // $20 was on no page the model read.
  await expect(reply).toContainText('Not confirmed: $20 was on no page I read.');
  await expect(reply).toContainText('Read on the web: html.duckduckgo.com, shop.test.');
  await expect(page.locator('.route').last()).toHaveText('On the web: 2 pages read through the relay.');
  await expect(reply.locator('.meta')).toContainText('2 steps on the web');
  expect(asked).toEqual(['https://html.duckduckgo.com/html/?q=linen%20shorts', 'https://shop.test/search?q=linen']);
});

test('Web is off until switched on, shows only where there is a relay, and other questions never go to the web', async ({ page }) => {
  await openChat(page);
  await openSettings(page);
  await expect(page.locator('#web-l')).toBeHidden();
  await closeSettings(page);
  const asked = await withRelay(page, false);
  await page.reload();
  await page.locator('#input').fill('Find linen shorts and tell me the price.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('tokens');
  expect(asked).toEqual([]);
  await openSettings(page);
  await page.getByLabel('Web').check();
  await closeSettings(page);
  await page.locator('#input').fill('How do I simmer a stock?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('tokens');
  expect(asked).toEqual([]);
});

test('the reader makes a shop page a numbered list: things for sale from its data and its layout, a search box, and where each number leads', async ({ page }) => {
  test.skip(!!process.env.SITE, 'the reader as a module of the sources (the build has it inside the chat\'s script)');
  await openChat(page);
  const r = await page.evaluate(async (html) => {
    const { readPage, follow, blockedBy } = await import('/chat/web-read.js');
    const read = readPage(html, 'https://shop.test/search?q=linen');
    return { view: read.view, products: read.products.map((p) => [p.name, p.price]), one: follow(read.targets, 1), box: follow(read.targets, 3, 'red shorts'),
      blocked: [blockedBy(403, ''), blockedBy(200, '<title>Just a moment...</title>'), blockedBy(200, '<p>fine</p>')] };
  }, SHOP);
  expect(r.products).toEqual([['Linen Shorts', 35], ['Cord Shorts', 49.95]]);
  expect(r.view).toContain('[1] Linen Shorts | $35');
  expect(r.view).toContain('[2] Cord Shorts | $49.95');
  expect(r.view).toContain('[3] Search the shop');
  expect(r.one).toBe('https://shop.test/p/linen-shorts');
  expect(r.box).toBe('https://shop.test/search?q=red+shorts');
  expect(r.blocked).toEqual(['refused (403)', 'a robot check (Cloudflare)', null]);
});

test('with the request check on, an answer that misses something asked for sends the model back to look, and the reply shows what was judged', async ({ page }) => {
  await withRelay(page);
  await page.addInitScript(() => { try { localStorage.setItem('page-world', '1'); } catch {} });
  await openChat(page, '/', { base: { packages: false } });
  await page.locator('#input').fill('Find linen shorts with a link (req check).');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot').last();
  // The first answer cited nothing; the second cites the page.
  await expect(reply.locator('a[href="https://shop.test/p/linen-shorts"]')).toHaveText('shop.test');
  await expect(reply.locator('.page-check')).toHaveText('Answer checked: 2 of 2 things asked for seen, after 2 answers');
  const store = reply.locator('.store');
  await store.evaluate((d) => { d.open = true; });
  await expect(store).toContainText('The answer gives a link to the shorts.');
  await expect(store).toContainText('The answer gives a link to "Linen Shorts", shown at $35, a page on the site shop.test.');
  await expect(page.locator('.route').last()).toHaveAttribute('title', /checked against what was asked, this does not show: "The answer gives a link to the shorts\."/);
});

test('a relay named in the address is taken only if it is on this machine', async ({ page }) => {
  await openChat(page, '/?relay=https://relay.elsewhere.test');
  expect(await page.evaluate(() => localStorage.getItem('chat-relay'))).toBe(null);
  await openChat(page, '/?relay=http://127.0.0.1:8899');
  expect(await page.evaluate(() => localStorage.getItem('chat-relay'))).toBe('http://127.0.0.1:8899');
  await openSettings(page);
  await expect(page.locator('#web-l')).toBeVisible();
  await expect(page.getByLabel('Web')).not.toBeChecked();
});
