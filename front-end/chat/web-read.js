// Another site's page as something a small model can read (2026-11-18, a prototype; docs/chat.md, *Reading other
// sites through a relay*). The page comes as HTML through a relay and is never run: its scripts don't execute, so
// what can be read is what the site sent. A shop page is 50,000 to 300,000 tokens of HTML; `readPage` makes of it a
// numbered list of a thousand or two: the things for sale (name, price), a form to search with, the links that
// lead on, and some of the text. A number is something the model can follow (`targets`).

const MONEY = /(?:A\$|AU\$|US\$|[$£€])\s?\d[\d,]*(?:\.\d{2})?|\d[\d,]*(?:\.\d{2})?\s?(?:AUD|USD|EUR|GBP)\b/;
const NAME_KEYS = ['name', 'title', 'productName', 'displayName', 'product_name', 'productTitle'];
const PRICE_KEYS = ['price', 'salePrice', 'finalPrice', 'currentPrice', 'lowPrice', 'priceValue', 'sale_price', 'final_price', 'min_price', 'formattedPrice', 'displayPrice'];
const URL_KEYS = ['url', 'href', 'link', 'productUrl', 'pdpUrl', 'canonicalUrl', 'product_url', 'path', 'slug', 'handle'];
const tidy = (s) => String(s ?? '').replace(/\s+/g, ' ').trim();

/** What a site says when it has taken the visitor for a robot, or null. */
export function blockedBy(status, html) {
  const head = html.slice(0, 20000);
  if (/px-captcha|perimeterx|_pxhd|Press &amp; Hold|Press and hold/i.test(head)) return 'a robot check (PerimeterX)';
  if (/cf-chl|challenge-platform|Just a moment\.\.\.|Attention Required! \| Cloudflare/i.test(head)) return 'a robot check (Cloudflare)';
  if (/_Incapsula_Resource|Incapsula incident/i.test(head)) return 'a robot check (Imperva)';
  if (html.length < 20000 && /bm-verify|Access Denied<\/|errors\.edgesuite\.net/i.test(head)) return status === 200 ? 'a robot check (Akamai)' : 'refused (Akamai)';
  if (html.length < 60000 && /captcha|are you a (robot|human)|unusual traffic|verify you are human|Enter the characters you see/i.test(head)) return 'a robot check';
  if (status === 403 || status === 429 || status === 503) return `refused (${status})`;
  return null;
}

const priceOf = (v) => {
  if (v == null) return null;
  if (typeof v === 'number') return v > 0 && v < 100000 ? v : null;
  if (typeof v === 'string') { const m = /\d[\d,]*(?:\.\d+)?/.exec(v); const n = m ? Number(m[0].replace(/,/g, '')) : NaN; return n > 0 && n < 100000 ? n : null; }
  if (typeof v === 'object' && !Array.isArray(v)) {
    for (const k of ['value', 'amount', 'price', 'final', 'current', 'now', 'offerPrice', 'min', 'centAmount', 'lowPrice', ...PRICE_KEYS, 'original']) { const p = priceOf(v[k]); if (p != null) return k === 'centAmount' ? p / 100 : p; }
    for (const [k, x] of Object.entries(v)) if (/price|range/i.test(k)) { const p = priceOf(x); if (p != null) return p; }
  }
  if (Array.isArray(v) && v.length) return priceOf(v[0]);
  return null;
};

/** Things for sale found in a page's data (JSON-LD, a framework's state): objects with a name and a price. */
function fromData(json, base, out, depth = 0) {
  if (!json || typeof json !== 'object' || depth > 14 || out.length > 400) return;
  if (Array.isArray(json)) { for (const x of json) fromData(x, base, out, depth + 1); return; }
  const name = NAME_KEYS.map((k) => json[k]).find((v) => typeof v === 'string' && v.trim().length > 2 && v.length < 200);
  if (name) {
    const price = priceOf(json.offers) ?? PRICE_KEYS.map((k) => priceOf(json[k])).find((p) => p != null) ?? priceOf(json.priceRange) ?? priceOf(json.pricing) ?? priceOf(json.prices);
    if (price != null) {
      const address = (v) => typeof v === 'string' && v.length > 1 && v.length < 500 && !/\.(jpe?g|png|webp|gif|avif|svg)(\?|$)|\/(image|transform|assets)\//i.test(v);
      let url = URL_KEYS.map((k) => json[k]).find(address) ?? (address(json.offers?.url) ? json.offers.url : null)
        ?? Object.entries(json).find(([k, v]) => /url$/i.test(k) && !/ima?ge?|img|thumb|video/i.test(k) && address(v))?.[1] ?? null;
      try { url = url && /^(https?:)?\/|^\w[\w-]*\//.test(url) ? new URL(url, base).href : null; } catch { url = null; }
      const currency = json.offers?.priceCurrency ?? json.priceCurrency ?? json.currency ?? json.offers?.offers?.[0]?.priceCurrency ?? null;
      out.push({ name: tidy(name), price, currency: typeof currency === 'string' ? currency : null, url });
    }
  }
  for (const v of Object.values(json)) if (v && typeof v === 'object') fromData(v, base, out, depth + 1);
}

/** Things for sale found in the page as it is laid out: a price, the smallest box round it that has a link, and
 *  that box's name (its heading, its link's words, its picture's). */
function fromLayout(doc, base, out) {
  const walker = doc.createTreeWalker(doc.body, 4);
  const seen = new Set();
  // An element's words, a space between its parts (textContent runs "Cloud-10 Shorts" and "The Boss Modes" together).
  const words = (e) => { if (!e) return ''; const w = doc.createTreeWalker(e, 4), parts = []; for (let n = w.nextNode(); n; n = w.nextNode()) parts.push(n.nodeValue); return tidy(parts.join(' ')); };
  const plain = (n) => tidy(n.replace(new RegExp(MONEY.source, 'g'), ' ').replace(/\b(was|now|from|save|rrp|sale price|regular price|price)\b:?/gi, ' '));
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    const m = MONEY.exec(t.nodeValue);
    if (!m || t.parentElement.closest('header, footer, nav, form, [role="dialog"], [aria-modal]')) continue;
    // The box: the link the price is in, or the smallest thing round it that has a link.
    let box = t.parentElement.closest('a[href]') ?? t.parentElement;
    for (let up = 0; box && up < 7 && !box.matches('a[href]') && !box.querySelector('a[href]'); up++) box = box.parentElement;
    if (!box || seen.has(box)) continue;
    const a = box.matches('a[href]') ? box : box.querySelector('a[href]');
    if (!a || box.querySelectorAll('a[href]').length > 8) continue;
    seen.add(box);
    const named = [...box.querySelectorAll('h1,h2,h3,h4,h5,[class*="title" i],[class*="name" i]')].filter((e) => !e.querySelector('h1,h2,h3,h4,h5,[class*="title" i],[class*="name" i]')).map(words);
    const brand = words(box.querySelector('[class*="brand" i]'));
    const names = [...named, words(a), tidy(a.getAttribute('title')), tidy(a.getAttribute('aria-label')), tidy(box.querySelector('img[alt]')?.getAttribute('alt'))].map(plain);
    // A name is words ("-15% . 79", a price in pieces, isn't one); where the box has none, the nearest box round it
    // with one heading does (a shop that puts the price in a link of its own).
    const wordy = (n) => n.length > 3 && n.length < 160 && !/^[^a-z0-9("']/i.test(n) && !/typical:/i.test(n) && (n.match(/[a-z]{3,}/gi) ?? []).length >= 2 && n.replace(/[^a-z]/gi, '').length >= n.length * 0.5;
    let name = names.find(wordy), linked = a;
    for (let wide = box.parentElement, up = 0; !name && wide && up < 6 && wide.querySelectorAll('a[href]').length <= 14; wide = wide.parentElement, up++) {
      const heads = [...wide.querySelectorAll('h1,h2,h3,h4,h5')].filter((e) => wordy(plain(words(e))));
      if (heads.length > 1) break;
      if (heads.length === 1) { name = plain(words(heads[0])); linked = heads[0].closest('a[href]') ?? heads[0].querySelector('a[href]') ?? a; }
    }
    if (!name) continue;
    if (brand && brand.length < 40 && !name.toLowerCase().includes(brand.toLowerCase())) name = `${brand} ${name}`;
    let url = null;
    try { url = new URL(linked.getAttribute('href'), base).href; } catch { /* not an address */ }
    out.push({ name, price: priceOf(m[0]), currency: null, url: url && unwrapped(url), shown: tidy(m[0]) });
  }
}

/**
 * A page for the model. `html` as the relay gave it, `url` where it came from.
 * -> { title, blocked, products, view, targets }: `view` is the text the model reads, and `targets[n]` what its
 * number n leads to ({ url } for a link or a thing for sale, { form, field, url } for a search box).
 */
export function readPage(html, url, { status = 200, most = 6000, products: mostProducts = 20, links: mostLinks = 25 } = {}) {
  const blocked = blockedBy(status, html);
  const doc = new DOMParser().parseFromString(html, 'text/html');
  const title = tidy(doc.querySelector('title')?.textContent).slice(0, 120);
  const found = [];
  for (const s of doc.querySelectorAll('script[type="application/ld+json"], script#__NEXT_DATA__, script[type="application/json"]')) {
    if (s.textContent.length > 4_000_000) continue;
    try { fromData(JSON.parse(s.textContent), url, found); } catch { /* not JSON */ }
  }
  const data = found.length;
  for (const e of doc.querySelectorAll('script, style, noscript, svg, template, iframe')) e.remove();
  if (doc.body) fromLayout(doc, url, found);
  // One of each, the ones with somewhere to go first; names a site repeats on every page (its own, "Sale") are few.
  const by = new Map();
  for (const p of found) { const k = p.name.toLowerCase(); if (!by.has(k) || (!by.get(k).url && p.url)) by.set(k, { ...by.get(k), ...p }); }
  const products = [...by.values()].filter((p) => p.price != null).slice(0, 200);

  const targets = [null];
  const lines = [`Page: ${title || url}`, `Address: ${url}`];
  if (blocked) lines.push(`The site would not show this page to us: ${blocked}.`);
  const bare = !blocked && !found.length && tidy(doc.body?.textContent).length < 400 && (doc.body?.querySelectorAll('a[href]').length ?? 0) < 3;
  if (bare) lines.push('This page is built by its scripts, which we don\'t run: nothing on it can be read.');
  const number = (t) => targets.push(t) - 1;
  const money = (p) => p.shown ?? `${p.currency && !/^(AUD|USD)$/i.test(p.currency) ? `${p.currency} ` : '$'}${Number.isInteger(p.price) ? p.price : p.price.toFixed(2)}`;
  if (products.length) {
    lines.push('', `For sale on this page (${products.length}${products.length > mostProducts ? `, the first ${mostProducts}` : ''}):`);
    for (const p of products.slice(0, mostProducts)) lines.push(`[${p.url ? number({ url: p.url }) : '-'}] ${p.name.slice(0, 90)} | ${money(p)}`);
  }
  // A search box: a form sent by address (GET) with a text field.
  const forms = [];
  for (const f of doc.querySelectorAll('form')) {
    if ((f.getAttribute('method') ?? 'get').toLowerCase() !== 'get') continue;
    const field = f.querySelector('input[type="search"], input[type="text"], input:not([type])');
    if (!field?.getAttribute('name')) continue;
    let to;
    try { to = new URL(f.getAttribute('action') ?? '', url).href; } catch { continue; }
    if (forms.some((x) => x.url === to)) continue;
    forms.push({ form: true, field: field.getAttribute('name'), url: to, label: tidy(field.getAttribute('placeholder') || field.getAttribute('aria-label')) || 'Search' });
  }
  if (forms.length) {
    lines.push('', 'Search boxes:');
    for (const f of forms.slice(0, 2)) lines.push(`[${number(f)}] ${f.label.slice(0, 60)}`);
  }
  // Links that lead on, the page's own first (main, then the rest), one of each address.
  const gone = new Set(products.map((p) => p.url));
  const links = [];
  const chrome = (a) => !!a.closest('header, footer, nav, [role="navigation"], [role="banner"]');
  const every = [...doc.querySelectorAll('a[href]')];
  for (const a of [...every.filter((x) => !chrome(x)), ...every.filter(chrome)]) {
    const words = tidy(a.textContent || a.getAttribute('aria-label') || a.getAttribute('title')).slice(0, 70);
    let to;
    try { to = new URL(a.getAttribute('href'), url); } catch { continue; }
    if (!/^https?:$/.test(to.protocol) || words.length < 2 || gone.has(to.href) || to.href.split('#')[0] === url.split('#')[0]) continue;
    gone.add(to.href);
    links.push({ words, url: unwrapped(to.href) });
  }
  if (links.length) {
    lines.push('', `Links (${links.length}, the first of them):`);
    for (const l of links.slice(0, products.length >= 5 ? Math.min(mostLinks, 12) : mostLinks)) lines.push(`[${number({ url: l.url })}] ${l.words}`);
  }
  const main = doc.querySelector('main, [role="main"], article') ?? doc.body;
  const text = tidy(main?.textContent);
  let view = lines.join('\n');
  if (text && view.length < most - 200) view += `\n\nText on the page:\n${text.slice(0, most - view.length - 20)}`;
  return { title, blocked, bare, products, data, forms: forms.length, links: links.length, text: text.length, view: view.slice(0, most), targets };
}

// A search engine's link through itself (duckduckgo.com/l/?uddg=<the address>) is the address it carries.
function unwrapped(url) {
  try { const u = new URL(url), to = /duckduckgo\.com$/.test(u.hostname) && u.pathname.startsWith('/l/') && u.searchParams.get('uddg'); return to || url; } catch { return url; }
}

/** Where number `n` of a read page leads, `words` typed into it if it is a search box; null if it leads nowhere. */
export function follow(targets, n, words = '') {
  const t = targets[n];
  if (!t) return null;
  if (!t.form) return unwrapped(t.url);
  const u = new URL(t.url);
  u.searchParams.set(t.field, words);
  return u.href;
}
