// The relay prototype on real shops (2026-11-18; docs/chat.md, *Reading other sites through a relay*): a page of
// our site (headless Chromium) fetches each shop's search for a word through the relay (scripts/relay.mjs) and reads
// it with the chat's reader (front-end/chat/web-read.js). Prints, a shop: whether it answered, what the reader found
// for sale, and how long the model's view of it is.
//
//   node scripts/relay_shops.mjs [word] [out.json] [relay] [site]      (a relay given as <address>?k=<key> is asked
//                                                                       as <address>?k=<key>&url=: the test one on AWS)
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [word = 'shorts', out = 'runs/build/relay/shops.json', relay = 'http://127.0.0.1:8899', site = 'http://localhost:8787/about/'] = process.argv.slice(2);
const q = encodeURIComponent(word);
export const SHOPS = [
  ['duckduckgo (search)', `https://html.duckduckgo.com/html/?q=${q}+buy`],
  ['theiconic.com.au', `https://www.theiconic.com.au/catalog/?q=${q}`],
  ['kmart.com.au', `https://www.kmart.com.au/search/?searchTerm=${q}`],
  ['cottonon.com', `https://cottonon.com/AU/search/?q=${q}`],
  ['uniqlo.com/au', `https://www.uniqlo.com/au/en/search?q=${q}`],
  ['amazon.com.au', `https://www.amazon.com.au/s?k=${q}`],
  ['asos.com', `https://www.asos.com/au/search/?q=${q}`],
  ['target.com.au', `https://www.target.com.au/search?text=${q}`],
  ['bigw.com.au', `https://www.bigw.com.au/search?text=${q}`],
  ['au.gymshark.com', `https://au.gymshark.com/search?q=${q}`],
  ['chubbiesshorts.com', `https://www.chubbiesshorts.com/search?q=${q}`],
  ['patagonia.com.au', `https://www.patagonia.com.au/search?q=${q}`],
  ['nike.com/au', `https://www.nike.com/au/w?q=${q}`],
  ['ebay.com.au', `https://www.ebay.com.au/sch/i.html?_nkw=${q}`],
];
if (import.meta.url === `file://${process.argv[1]}`) {
  // relay "extension": the tiny-ai web extension (front-end/extension), loaded into the browser from its folder.
  const EXT = relay === 'extension', folder = new URL('../front-end/extension', import.meta.url).pathname;
  const browser = EXT ? await chromium.launchPersistentContext('', { channel: 'chromium', args: [`--disable-extensions-except=${folder}`, `--load-extension=${folder}`] }) : await chromium.launch();
  const page = await browser.newPage();
  await page.goto(site);
  const res = [];
  for (const [name, url] of SHOPS) {
    const r = await page.evaluate(async ([relay, url]) => {
      const { readPage } = await import('/chat/web-read.js');
      const started = performance.now();
      try {
        let html, status, at;
        if (relay === 'extension') ({ html, status, url: at } = await (await import('/chat/web-browse.js')).extensionSource()(url));
        else {
          const got = await fetch(`${relay}${relay.includes('?') ? '&' : '/fetch?'}url=${encodeURIComponent(url)}`);
          if (!got.ok) return { error: decodeURIComponent(got.headers.get('x-relay-error') ?? String(got.status)) };
          html = await got.text(); status = Number(got.headers.get('x-relay-status')); at = decodeURI(got.headers.get('x-relay-url'));
        }
        const read = readPage(html, at, { status });
        return { status, bytes: html.length, ms: Math.round(performance.now() - started), blocked: read.blocked ?? (read.bare ? 'built by scripts' : null), products: read.products.length, data: read.data, links: read.links, forms: read.forms, text: read.text, view: read.view, some: read.products.slice(0, 3) };
      } catch (e) { return { error: String(e.message ?? e) }; }
    }, [relay, url]);
    res.push({ name, url, ...r });
    console.log(r.error ? `${name.padEnd(22)} failed: ${r.error}` : `${name.padEnd(22)} ${r.status} ${String(Math.round(r.bytes / 1000)).padStart(5)} kB ${String(r.ms).padStart(5)} ms | ${r.blocked ?? 'answered'} | for sale ${r.products} (${r.data} from data) | links ${r.links}, search ${r.forms}, text ${r.text} | view ${r.view.length} chars`);
    for (const p of r.some ?? []) console.log(`      ${p.name.slice(0, 70)} | ${p.shown ?? p.price}`);
  }
  await browser.close();
  writeFileSync(out, JSON.stringify(res, null, 1));
  const ok = res.filter((r) => !r.error && !r.blocked);
  console.log(`\n${ok.length} of ${res.length} answered; ${ok.filter((r) => r.products >= 5).length} with five or more things for sale read from the page as sent`);
}
