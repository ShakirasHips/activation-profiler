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
// A picture's address, whole, or null: what a page's data or an <img> names (a string, the first of a list, an
// object's url), made whole against the page's address. Only http and https.
const pictureAt = (v, base, depth = 0) => {
  if (Array.isArray(v)) return v.length && depth < 3 ? pictureAt(v[0], base, depth + 1) : null;
  if (v && typeof v === 'object') return depth < 3 ? pictureAt(v.url ?? v.src ?? v.contentUrl ?? v.href, base, depth + 1) : null;
  if (typeof v !== 'string' || v.length < 2 || v.length > 1500 || /^data:/i.test(v)) return null;
  try { const u = new URL(v.trim(), base); return /^https?:$/.test(u.protocol) ? u.href : null; } catch { return null; }
};
const PICTURE_KEYS = ['image', 'images', 'thumbnail', 'thumbnailUrl', 'imageUrl', 'image_url', 'imageURL', 'img', 'primaryImage', 'featuredImage', 'media'];
/** A price as the page shows it, or as its data gives it ("$35", "$49.95", "EUR 12"). */
export const priceText = (p) => p.shown ?? `${p.currency && !/^(AUD|USD)$/i.test(p.currency) ? `${p.currency} ` : '$'}${Number.isInteger(p.price) ? p.price : p.price.toFixed(2)}`;

/** What a site says when it has taken the visitor for a robot, or null. */
export function blockedBy(status, html) {
  const head = html.slice(0, 20000);
  if (/px-captcha|perimeterx|_pxhd|Press &amp; Hold|Press and hold/i.test(head)) return 'a robot check (PerimeterX)';
  if (/cf-chl|challenge-platform|Just a moment\.\.\.|Attention Required! \| Cloudflare/i.test(head)) return 'a robot check (Cloudflare)';
  if (/_Incapsula_Resource|Incapsula incident/i.test(head)) return 'a robot check (Imperva)';
  if (html.length < 20000 && /bm-verify|Access Denied<\/|errors\.edgesuite\.net/i.test(head)) return status === 200 ? 'a robot check (Akamai)' : 'refused (Akamai)';
  if (html.length < 60000 && /captcha|are you a (robot|human)|unusual traffic|verify you are human|Enter the characters you see|bots use DuckDuckGo too|confirm this (search|request) was made by a human/i.test(head)) return 'a robot check';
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
      // (A whole address only: a path in a page's data is often a key for its scripts to build on, Target's
      // "/dam/grid/transform/<id>", and the picture laid out on the page is then the one to take.)
      const whole = (v) => (Array.isArray(v) ? whole(v[0]) : v && typeof v === 'object' ? whole(v.url ?? v.src ?? v.contentUrl) : typeof v === 'string' && /^(https?:)?\/\//i.test(v.trim()));
      const image = PICTURE_KEYS.filter((k) => whole(json[k])).map((k) => pictureAt(json[k], base)).find(Boolean) ?? null;
      out.push({ name: tidy(name), price, currency: typeof currency === 'string' ? currency : null, url, image });
    }
  }
  // The colours one thing comes in, each with its own page where the data gives one (Target's "colourVariants").
  for (const [k, v] of Object.entries(json)) {
    if (!/colou?r/i.test(k) || !Array.isArray(v) || v.length < 2 || v.length > 40 || !(out.colours ??= []) || out.colours.length) continue;
    for (const c of v) {
      const label = typeof c === 'string' ? c : c && typeof c === 'object' ? [c.label, c.name, c.title, c.colour, c.color, c.value].find((x) => typeof x === 'string') : null;
      if (!label || label.length > 40 || !/[a-z]/i.test(label)) { out.colours.length = 0; break; }
      let url = null;
      try { url = typeof c?.url === 'string' && c.url.length > 1 ? new URL(c.url, base).href : null; } catch { /* none */ }
      out.colours.push({ label: tidy(label), url });
    }
  }
  for (const v of Object.values(json)) if (v && typeof v === 'object') fromData(v, base, out, depth + 1);
}

const SHOPIFY = /cdn\.shopify\.com|\/cdn\/shop\/|Shopify\.(theme|shop)\b/;
/** A Shopify shop's page that shows nothing for sale without its scripts (Kathmandu's lists are built by them): the
 *  address of the shop's own data for it, or null: its search's suggestions (/search/suggest.json) for a search, and
 *  for a list (/collections/<name>) the same for the list's name (the list's own data, products.json, is refused
 *  with 429 at Kathmandu and Patagonia and missing at Chubbies; the suggestions answer). */
export function shopifyData(html, url) {
  if (!SHOPIFY.test(html)) return null;
  try {
    const u = new URL(url), list = /\/collections\/([^/]+)\/?$/i.exec(u.pathname), q = u.searchParams.get('q') ?? (list && list[1] !== 'all' ? list[1].replace(/[-_]+/g, ' ') : null);
    if ((list || /\/search\/?$/.test(u.pathname)) && q) return `${u.origin}/search/suggest.json?q=${encodeURIComponent(q)}&resources[type]=product&resources[limit]=10`;
  } catch { /* not an address */ }
  return null;
}
/** The things for sale a Shopify page carries in its scripts (a theme's own list of the page's products, in no JSON
 *  block: Kathmandu's): each "title" and "handle" with the price after them, in cents. */
function shopifyInline(html, url) {
  const out = [], at = [...html.matchAll(/"title":"((?:[^"\\]|\\.){3,160})","handle":"([a-z0-9][a-z0-9-]{2,200})"/g)];
  for (let i = 0; i < at.length && out.length < 80; i++) {
    const price = /"price":(\d{3,8})[,}]/.exec(html.slice(at[i].index, at[i + 1]?.index ?? at[i].index + 60000));
    if (!price) continue;
    let name = at[i][1];
    try { name = JSON.parse(`"${name}"`); } catch { /* as it is */ }
    try { out.push({ name: tidy(name), price: Number(price[1]) / 100, currency: null, url: new URL(`/products/${at[i][2]}`, url).href, image: null }); } catch { /* not an address */ }
  }
  return out;
}
/** The things for sale in that data, as the reader's own ({ name, price, url, image }). */
export function shopifyProducts(text, url) {
  let json;
  try { json = JSON.parse(text); } catch { return []; }
  const list = Array.isArray(json?.products) ? json.products : json?.resources?.results?.products ?? [];
  const out = [];
  for (const p of list) {
    const price = priceOf(p?.price ?? p?.variants?.[0]?.price);
    if (typeof p?.title !== 'string' || price == null) continue;
    let to = null;
    try { to = new URL(p.url ?? `/products/${p.handle}`, url).href.split('?')[0]; } catch { /* none */ }
    out.push({ name: tidy(p.title), price, currency: null, url: to, image: pictureAt(p.image ?? p.featured_image?.url ?? p.images?.[0]?.src, url) });
  }
  return out;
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
    // Its picture: the box's own, or that of the nearest box round it that is still one thing (few links).
    let img = box.querySelector('img');
    for (let wide = box.parentElement, up = 0; !img && wide && up < 8 && wide.querySelectorAll('a[href]').length <= 14; wide = wide.parentElement, up++) img = wide.querySelector('img');
    const image = img ? pictureAt(img.getAttribute('src'), base) ?? pictureAt(img.getAttribute('data-src'), base) ?? pictureAt((img.getAttribute('srcset') ?? img.getAttribute('data-srcset') ?? '').trim().split(/\s+/)[0], base) : null;
    out.push({ name, price: priceOf(m[0]), currency: null, url: url && unwrapped(url), shown: tidy(m[0]), image });
  }
}

/** A search engine's results (DuckDuckGo's plain page) as the view of them: each result's title, its site and the
 *  few words under it, numbered; the advertisements left out. Null for any other page. */
function searchResults(doc, url) {
  let host;
  try { host = new URL(url).hostname; } catch { return null; }
  if (!/(^|\.)duckduckgo\.com$/.test(host)) return null;
  const found = [...doc.querySelectorAll('.result')].filter((r) => !r.matches('.result--ad') && r.querySelector('a.result__a[href]'));
  if (!found.length) return null;
  const targets = [null], lines = [`Page: ${tidy(doc.querySelector('title')?.textContent).slice(0, 120)}`, '', `Search results (${found.length}), each with its site:`];
  const had = new Set();
  for (const r of found.slice(0, 12)) {
    const a = r.querySelector('a.result__a[href]');
    let to;
    try { to = unwrapped(new URL(a.getAttribute('href'), url).href); } catch { continue; }
    if (had.has(to)) continue;
    had.add(to);
    let site = '';
    try { site = new URL(to).hostname.replace(/^www\./, ''); } catch { /* as it is */ }
    targets.push({ url: to });
    lines.push(`[${targets.length - 1}] ${tidy(a.textContent).slice(0, 90)} (${site})`);
    const words = tidy(r.querySelector('.result__snippet')?.textContent).slice(0, 220);
    if (words) lines.push(`    ${words}`);
  }
  return targets.length > 1 ? { view: lines.join('\n'), targets } : null;
}

/**
 * A page for the model. `html` as the relay gave it, `url` where it came from.
 * -> { title, icon, picture, blocked, products, view, targets }: `view` is the text the model reads, and `targets[n]` what its
 * number n leads to ({ url } for a link or a thing for sale, { form, field, url } for a search box; number 0 is the page itself).
 */
export function readPage(html, url, { status = 200, most = 6000, products: mostProducts = 20, links: mostLinks = 25, extra = [], under = null, cheapest = false } = {}) {
  const blocked = blockedBy(status, html);
  const doc = new DOMParser().parseFromString(html, 'text/html');
  const title = tidy(doc.querySelector('title')?.textContent).slice(0, 120);
  // The site's icon and the page's own picture (what it gives to be shared with), for the card under an answer.
  const icon = pictureAt(doc.querySelector('link[rel~="icon" i]')?.getAttribute('href'), url) ?? pictureAt('/favicon.ico', url);
  const picture = pictureAt(doc.querySelector('meta[property="og:image"], meta[name="twitter:image"]')?.getAttribute('content'), url);
  // (`extra`: things for sale known from elsewhere, a Shopify shop's own data for this page.)
  const found = [...extra];
  for (const s of doc.querySelectorAll('script[type="application/ld+json"], script#__NEXT_DATA__, script[type="application/json"]')) {
    if (s.textContent.length > 4_000_000) continue;
    try { fromData(JSON.parse(s.textContent), url, found); } catch { /* not JSON */ }
  }
  const data = found.length;
  if (SHOPIFY.test(html)) found.push(...shopifyInline(html, url));
  for (const e of doc.querySelectorAll('script, style, noscript, svg, template, iframe')) e.remove();
  if (doc.body) fromLayout(doc, url, found);
  // One of each, the ones with somewhere to go first; names a site repeats on every page (its own, "Sale") are few.
  const by = new Map();
  for (const p of found) {
    const k = p.name.toLowerCase(), had = by.get(k);
    if (!had || (!had.url && p.url)) by.set(k, { ...had, ...p, image: p.image ?? had?.image ?? null });
    else if (!had.image && p.image) had.image = p.image;
  }
  // (Not a thing for sale: "Free delivery over $60", "Want $10 OFF?", "Find out more" by a delivery's price.)
  const NOT_SOLD = /^(free |standard |express )?(delivery|shipping|postage|returns?)\b|\b(delivery|shipping) (over|on orders|from)\b|^(find out|learn|read|see|show) more\b|^want\b.*\boff\b|^(sign up|subscribe|join)\b|\borders? over\b|^spend\b|^(gift ?cards?|afterpay|zip|klarna)\b|\brefer a friend\b/i;
  const products = [...by.values()].filter((p) => p.price != null && !NOT_SOLD.test(p.name)).slice(0, 200);

  // Number 0 is the page itself (an answer from an article, or from one thing's own page, cites it).
  const targets = [{ url, self: true }];
  const results = searchResults(doc, url);
  if (results && !blocked) return { title, icon, picture: null, blocked, bare: false, products: [], data: 0, forms: 0, links: results.targets.length - 1, text: 0, view: results.view.slice(0, most), targets: results.targets, results: true };
  const lines = [`Page: ${title || url}`, `Address: ${url}`, '[0] this page itself'];
  if (blocked) lines.push(`The site would not show this page to us: ${blocked}.`);
  const bare = !blocked && !found.length && tidy(doc.body?.textContent).length < 400 && (doc.body?.querySelectorAll('a[href]').length ?? 0) < 3;
  if (bare) lines.push('This page is built by its scripts, which we don\'t run: nothing on it can be read.');
  const number = (t) => targets.push(t) - 1;
  const money = priceText;
  if (products.length) {
    // What the person asked for decides which are shown of a long list: those within a price limit first ("under
    // $150": The Iconic's first 20 of 43 rain jackets were all dearer), or the cheapest first.
    const within = under ? products.filter((p) => p.price < under) : [];
    const shown = cheapest ? [...(under ? within : products)].sort((a, b) => a.price - b.price) : under ? [...within, ...products.filter((p) => !(p.price < under))] : products;
    const how = cheapest ? ', the cheapest first' : under ? (within.length ? `, the ${within.length} under $${under} first` : `, none under $${under}`) : products.length > mostProducts ? `, the first ${mostProducts}` : '';
    lines.push('', `For sale on this page (${products.length}${how}):`);
    for (const p of shown.slice(0, mostProducts)) lines.push(`[${p.url ? number({ url: p.url }) : '-'}] ${p.name.slice(0, 90)} | ${money(p)}`);
  }
  // One thing's own page: the colours it comes in, each a number where it has a page of its own.
  if (products.length <= 2 && found.colours?.length) {
    lines.push('', 'Colours this comes in:');
    for (const c of found.colours.slice(0, 16)) lines.push(`[${c.url && c.url.split('#')[0] !== url.split('#')[0] ? number({ url: c.url }) : c.url ? 0 : '-'}] ${c.label}`);
  }
  // A search box: a form sent by address (GET) with a text field.
  const forms = [];
  for (const f of doc.querySelectorAll('form')) {
    if ((f.getAttribute('method') ?? 'get').toLowerCase() !== 'get') continue;
    const field = f.querySelector('input[type="search"], input[type="text"], input:not([type])');
    if (!field?.getAttribute('name')) continue;
    // (Not a box for an email address, a postcode or a password: Target's newsletter form was taken for its search.)
    if (/e-?mail|newsletter|subscribe|post ?code|zip|password|coupon|promo|wish ?list/i.test(`${field.getAttribute('name')} ${field.getAttribute('placeholder')} ${field.getAttribute('class')} ${field.getAttribute('id')} ${field.getAttribute('aria-label')}`)) continue;
    let to;
    // (A search box whose form names no address, Target's, is sent by the page's scripts: /search is where most
    // shops' go, Target's among them.)
    const nowhere = !f.getAttribute('action') && /search/i.test(`${field.getAttribute('placeholder')} ${field.getAttribute('class')} ${field.getAttribute('aria-label')} ${field.getAttribute('type')}`);
    try { to = new URL(nowhere ? '/search' : f.getAttribute('action') ?? '', url).href; } catch { continue; }
    // (Guessed, on a page that is itself a search: its own address says how. Target's results page has a box named
    // "search" where its front page's is "text", and /search?search= shows nothing.)
    const own = nowhere ? searchOf(url) : null;
    if (own) { if (!forms.some((x) => x.url === own.url)) forms.push({ ...own, label: tidy(field.getAttribute('placeholder') || field.getAttribute('aria-label')) || 'Search' }); continue; }
    if (forms.some((x) => x.url === to)) continue;
    forms.push({ form: true, guessed: nowhere, field: field.getAttribute('name'), url: to, label: tidy(field.getAttribute('placeholder') || field.getAttribute('aria-label')) || 'Search' });
  }
  // A search box in no form at all (Target's: its scripts send it): the same guess, /search with the box's name.
  for (const field of doc.querySelectorAll('input[type="search"], input[type="text"], input:not([type])')) {
    if (forms.length || field.closest('form') || !field.getAttribute('name')) continue;
    if (!/search/i.test(`${field.getAttribute('placeholder')} ${field.getAttribute('class')} ${field.getAttribute('aria-label')} ${field.getAttribute('id')} ${field.getAttribute('type')}`)) continue;
    try { forms.push({ form: true, guessed: !searchOf(url), field: field.getAttribute('name'), url: new URL('/search', url).href, ...searchOf(url), label: tidy(field.getAttribute('placeholder') || field.getAttribute('aria-label')) || 'Search' }); } catch { /* not an address */ }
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
  // The page's own words: its main part, or (Target's pages name none) everything but the menus round it.
  let main = doc.querySelector('main, [role="main"], article');
  if (!main && doc.body) { for (const e of doc.body.querySelectorAll('header, nav, footer, [role="navigation"], [role="banner"], [role="dialog"]')) e.remove(); main = doc.body; }
  const text = tidy(main?.textContent);
  let view = lines.join('\n');
  if (text && view.length < most - 200) view += `\n\nText on the page:\n${text.slice(0, most - view.length - 20)}`;
  return { title, icon, picture, blocked, bare, products, data, forms: forms.length, links: links.length, text: text.length, view: view.slice(0, most), targets };
}

// A search engine's link through itself (duckduckgo.com/l/?uddg=<the address>) is the address it carries.
function unwrapped(url) {
  try { const u = new URL(url), to = /duckduckgo\.com$/.test(u.hostname) && u.pathname.startsWith('/l/') && u.searchParams.get('uddg'); return to || url; } catch { return url; }
}

// A page that is itself a search (its address has a word such as q, text or query with words in it): the search box
// that made it, as { form, field, url }.
const SEARCH_FIELDS = ['q', 'text', 'query', 'search', 's', 'k', 'keyword', 'keywords', 'term', 'searchTerm', 'w', 'Ntt'];
function searchOf(url) {
  try {
    const u = new URL(url), field = SEARCH_FIELDS.find((k) => /[a-z]/i.test(u.searchParams.get(k) ?? ''));
    return field ? { form: true, field, url: `${u.origin}${u.pathname}` } : null;
  } catch { return null; }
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
