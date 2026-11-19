// The Web switch (chat/web-browse.js, chat/web-read.js): with a relay set and the switch on, a question to go to the
// web for is answered by the model browsing through the relay, a line a step; its answer's [n] become links and a
// price that was on no page read is said to be unconfirmed.
import { test, expect } from '@playwright/test';
import { closeSettings, openChat, openSettings } from './helpers.mjs';

const RESULTS = '<html><head><title>linen shorts at Search</title></head><body><main><a href="https://shop.test/search?q=linen">Linen shorts | Shop</a> <a href="https://other.test/linen">Linen at Other</a> <a href="https://third.test/">Third shop</a></main></body></html>';
const SHOP = `<html><head><title>Shop: linen</title><script type="application/ld+json">${JSON.stringify({ '@type': 'Product', name: 'Linen Shorts', url: '/p/linen-shorts', image: ['https://shop.test/img/linen.png'], offers: { price: '35.00', priceCurrency: 'AUD' } })}</script></head>
<body><form action="/search"><input type="search" name="q" placeholder="Search the shop"></form><main><article><a href="/p/cord-shorts"><img data-src="/img/cord.png"><h3>Cord Shorts</h3><span class="price">$49.95</span></a></article></main></body></html>`;

async function withRelay(page, on = true) {
  const asked = [];
  await page.route('http://relay.test/**', (route) => {
    const to = new URL(route.request().url()).searchParams.get('url');
    asked.push(to);
    // A picture (a 1x1 PNG), or the icon, which the shop doesn't have.
    if (/\/img\//.test(to)) return route.fulfill({ status: 200, contentType: 'image/png', body: Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64'), headers: { 'access-control-allow-origin': '*' } });
    if (/favicon/.test(to)) return route.fulfill({ status: 404, headers: { 'access-control-allow-origin': '*' } });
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
  // The page it answered from, as a card: the thing it cites first and marked, each with its picture and price; the
  // icon the shop doesn't have leaves no broken picture.
  const card = reply.locator('.web-card');
  await expect(card.locator('.web-card-head')).toHaveAttribute('href', 'https://shop.test/search?q=linen');
  await expect(card.locator('.web-card-title')).toHaveText('Shop: linen');
  // (Two things for sale are no shelf: only the one the answer cites.)
  await expect(card.locator('.web-card-item')).toHaveCount(1);
  await expect(card.locator('.web-card-item').first()).toHaveClass(/cited/);
  await expect(card.locator('.web-card-item').first()).toHaveAttribute('href', 'https://shop.test/p/linen-shorts');
  await expect(card.locator('.web-card-item').first()).toContainText('$35');
  await expect.poll(() => card.locator('.web-card-pic img').evaluateAll((all) => all.filter((i) => i.naturalWidth === 1).length)).toBe(1);
  await expect(card.locator('.web-card-icon')).toHaveCount(0);
  expect(asked.filter((a) => !/\/img\/|favicon/.test(a))).toEqual(['https://html.duckduckgo.com/html/?q=linen%20shorts', 'https://shop.test/search?q=linen']);
});

test('a message that goes on from a web answer is written out whole from the request before, and looked up too', async ({ page }) => {
  await withRelay(page);
  await openChat(page);
  await page.locator('#input').fill('Find linen shorts and tell me the price.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('on the web');
  // ("them in blue" names nothing alone, and none of the words a question for the web has.)
  await page.locator('#input').fill('what about them in blue');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await expect(page.locator('.msg.bot .meta').last()).toContainText('on the web');
  await expect(page.locator('.route').last()).toHaveAttribute('title', /^Looked for: Find blue linen shorts and tell me the price\.\n1\. Searched the web for/);
  // Thanks after it is no question for the web.
  await page.locator('#input').fill('thanks');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('tokens');
});

test('Web is off until switched on, and other questions never go to the web', async ({ page }) => {
  const asked = await withRelay(page, false);
  await openChat(page);
  await page.reload();
  await page.locator('#input').fill('Find linen shorts and tell me the price.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('tokens');
  expect(asked).toEqual([]);
  await openSettings(page);
  await page.locator('#web').check();
  await closeSettings(page);
  await page.locator('#input').fill('How do I simmer a stock?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('tokens');
  expect(asked).toEqual([]);
});

test('a question the word lists don\'t send to the web is the model\'s to say: one about a person is looked up, another is answered as ever', async ({ page }) => {
  const asked = await withRelay(page);
  await openChat(page);
  await page.locator('#input').fill('how old is Tom Cruise');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('on the web');
  expect(asked.length).toBeGreaterThan(0);
  const before = asked.length;
  await page.locator('#input').fill('why is the sky blue?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await expect(page.locator('.msg.bot .meta').last()).not.toContainText('on the web');
  expect(asked.length).toBe(before);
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

test('the reader: a search engine\'s results with their sites, a results page\'s own search box, a thing\'s colours, a Shopify list, and prices that are no thing for sale', async ({ page }) => {
  test.skip(!!process.env.SITE, 'the reader as a module of the sources');
  await openChat(page);
  const r = await page.evaluate(async () => {
    const { readPage, follow, shopifyData, shopifyProducts } = await import('/chat/web-read.js');
    const ddg = readPage(`<title>hoodie at DuckDuckGo</title><body><div class="result result--ad"><a class="result__a" href="https://ad.test/">An advertisement</a></div>
      <div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=${encodeURIComponent('https://www.shop.test/hoodies')}">Hoodies | Shop</a><a class="result__snippet">Black and grey hoodies from $30.</a></div>
      <div class="result"><a class="result__a" href="https://other.test/h">Other hoodies</a></div><a href="/feedback">Feedback</a></body>`, 'https://html.duckduckgo.com/html/?q=hoodie');
    // A results page whose box names no address and another word than the search that made the page (Target's).
    const results = readPage('<body><form name="search-form"><input type="text" name="search" placeholder="Search products"></form><p>Nothing yet</p></body>', 'https://shop.test/search?sEngine=c&text=linen+shorts');
    const thing = readPage(`<title>Linen Shorts - Stone</title><script type="application/json">${JSON.stringify({ product: { name: 'Linen Shorts - Stone', price: 35, colourVariants: [{ label: 'Denim Blue', url: '/p/linen/2' }, { label: 'Stone', url: '/p/linen/1' }] } })}</script>
      <body><header><nav><a href="/x">Christmas trees</a></nav></header><div><a href="/delivery">Find out more</a> <span>$7.95</span></div><div><a href="/d2">Free delivery over</a> <span>$60</span></div><p>Made of European linen.</p></body>`, 'https://shop.test/p/linen/1');
    const shopify = '<script src="https://cdn.shopify.com/s/x.js"></script><script>const DATA = { products: [{"id":1,"title":"Women\'s Rain Jacket - Black","handle":"rain-jacket-black","description":"Dry.","variants":[{"title":"Black \\/ S"}],"price":16900,"price_min":16900}] };</script><body><a href="/help">Help Centre</a></body>';
    const list = readPage(shopify, 'https://outdoors.test/collections/womens-rain-jackets');
    return { ddg: ddg.view, first: follow(ddg.targets, 1), box: follow(results.targets, 1, 'blue shorts'), thing: thing.view, blue: follow(thing.targets, 1), products: thing.products.map((p) => p.name), self: follow(thing.targets, 0),
      list: list.view, jacket: follow(list.targets, 1),
      data: [shopifyData(shopify, 'https://outdoors.test/collections/womens-rain-jackets'), shopifyData(shopify, 'https://outdoors.test/search?q=parka'), shopifyData('<p>no shop</p>', 'https://a.test/collections/x')],
      suggested: shopifyProducts(JSON.stringify({ resources: { results: { products: [{ title: 'Rain Parka', url: '/products/rain-parka?_pos=1', price: '189.00', image: '//outdoors.test/p.png' }] } } }), 'https://outdoors.test/search?q=parka') };
  });
  expect(r.ddg).toContain('[1] Hoodies | Shop (shop.test)\n    Black and grey hoodies from $30.');
  expect(r.ddg).toContain('[2] Other hoodies (other.test)');
  expect(r.ddg).not.toMatch(/advertisement|Feedback/);
  expect(r.first).toBe('https://www.shop.test/hoodies');
  expect(r.box).toBe('https://shop.test/search?text=blue+shorts');
  expect(r.thing).toContain('[0] this page itself');
  expect(r.thing).toContain('Colours this comes in:\n[1] Denim Blue\n[0] Stone');
  expect(r.thing).toContain('Made of European linen.');
  expect(r.thing).not.toMatch(/Christmas trees[^\n]*Made of/);
  expect(r.products).toEqual(['Linen Shorts - Stone']);
  expect([r.blue, r.self]).toEqual(['https://shop.test/p/linen/2', 'https://shop.test/p/linen/1']);
  expect(r.list).toContain('[1] Women\'s Rain Jacket - Black | $169');
  expect(r.jacket).toBe('https://outdoors.test/products/rain-jacket-black');
  expect(r.data).toEqual(['https://outdoors.test/search/suggest.json?q=womens%20rain%20jackets&resources[type]=product&resources[limit]=10', 'https://outdoors.test/search/suggest.json?q=parka&resources[type]=product&resources[limit]=10', null]);
  expect(r.suggested).toEqual([{ name: 'Rain Parka', price: 189, currency: null, url: 'https://outdoors.test/products/rain-parka', image: 'https://outdoors.test/p.png' }]);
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
  await expect(page.locator('.route').last()).toHaveAttribute('title', /checked against what was asked, it did not show: "The answer gives a link to the shorts\."/);
});

test('a relay named in the address is taken only if it is on this machine', async ({ page }) => {
  await openChat(page, '/?relay=https://relay.elsewhere.test');
  expect(await page.evaluate(() => localStorage.getItem('chat-relay'))).toBe(null);
  await openChat(page, '/?relay=http://127.0.0.1:8899');
  expect(await page.evaluate(() => localStorage.getItem('chat-relay'))).toBe('http://127.0.0.1:8899');
  await openSettings(page);
  await expect(page.locator('#web-l')).toBeVisible();
  await expect(page.locator('#web')).not.toBeChecked();
});

// The extension's bridge as the page meets it (front-end/extension/bridge.js): it says hello, and answers a fetch
// with a page.
const fakeExtension = ([shop, results]) => {
  const say = (m) => window.postMessage({ ...m, from: 'tiny-ai-web' }, location.origin);
  window.addEventListener('message', (e) => {
    const m = e.data;
    if (e.source !== window || m?.from === 'tiny-ai-web') return;
    if (m?.tinyAiWeb === 'ping') say({ tinyAiWeb: 'hello', version: '0.1.0' });
    if (m?.tinyAiWeb === 'fetch') { (window.asked ??= []).push(m.url); say({ tinyAiWeb: 'result', id: m.id, ok: true, status: 200, url: m.url, html: /shop\.test/.test(m.url) ? shop : results }); }
  });
};

test('with the extension in the browser, Web reads pages through it and says nothing passes through us', async ({ page }) => {
  await page.addInitScript(fakeExtension, [SHOP, RESULTS]);
  await page.addInitScript(() => localStorage.setItem('chat-web', 'on'));
  await openChat(page);
  await openSettings(page);
  await expect(page.locator('#web-how')).toContainText('fetched by the tiny-ai web extension in this browser');
  await expect(page.locator('#web')).toBeChecked();
  await closeSettings(page);
  await page.locator('#input').fill('Find linen shorts and tell me the price.');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot').last();
  await expect(reply.locator('a[href="https://shop.test/p/linen-shorts"]')).toHaveText('shop.test');
  await expect(page.locator('.route').last()).toHaveText('On the web: 2 pages read.');
  expect(await page.evaluate(() => window.asked)).toEqual(['https://html.duckduckgo.com/html/?q=linen%20shorts', 'https://shop.test/search?q=linen']);
});

test('turned on with nothing to fetch pages with, Web opens a dialog that says how to get the extension, and turns on when it arrives', async ({ page }) => {
  await openChat(page);
  await openSettings(page);
  await expect(page.locator('#web-how')).toContainText('Needs the tiny-ai web extension');
  await page.locator('#web').click();
  await expect(page.locator('#web-box')).toBeVisible();
  await expect(page.locator('#web-box')).toContainText('nothing passes through a server of ours');
  // On this machine, with no store address: how to load it from its folder.
  await expect(page.locator('#web-dev')).toBeVisible();
  expect(await page.evaluate(() => document.querySelector('#web').checked)).toBe(false);
  // The extension arrives (its bridge answers the page's next ping).
  await page.evaluate(fakeExtension, ['', '']);
  await expect(page.locator('#web-box')).toBeHidden({ timeout: 5000 });
  expect(await page.evaluate(() => [document.querySelector('#web').checked, localStorage.getItem('chat-web')])).toEqual([true, 'on']);
});

test('where the site names the store for this browser, the dialog has the button for it', async ({ page }) => {
  await openChat(page, '/', { base: { webExtension: { chrome: 'https://store.test/tiny-ai-web', firefox: 'https://tiny.test/tiny-ai-web.xpi' } } });
  await openSettings(page);
  await page.locator('#web').click();
  const get = page.locator('#web-get');
  await expect(get).toBeVisible();
  await expect(get).toHaveText(/Add to (Chrome|Firefox)/);
  await expect(get).toHaveAttribute('href', /store\.test|tiny\.test/);
  await expect(page.locator('#web-dev')).toBeHidden();
});
