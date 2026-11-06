// Pictures the models drew, looked at in headless Chromium (2026-11-06, the drawing package's pilot; docs/chat.md,
// Pictures). Two jobs:
//
//   node scripts/svg_check.mjs filter <teacher answers.jsonl> <kept.jsonl>
//     The teacher's drawings kept for training: one closed ```svg block that parses as XML and draws something (at
//     least 4% of it unlike the background, three colours or more), under 5,000 characters, of the plain shapes the
//     style asks for (no gradients, filters, masks, clip paths, images or scripts), no text unless the request names
//     words, no line repeated more than six times. The reply kept is the code block alone, as the chat wants it.
//
//   node scripts/svg_check.mjs sheet <out.png> <name=answers.jsonl> ...
//     The same questions' pictures side by side, a row each (the questions of the first file), a column a file (its
//     name), each a picture or why there is none; and how many drew something, per file. Answers are pack-answer's
//     ({ question, answer }) or a package's data ({ messages }).
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { svgFrom } from '../front-end/chat/documents.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [cmd, ...args] = process.argv.slice(2);
const rows = (path) => readFileSync(path, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
const qa = (r) => (r.messages ? { q: r.messages[0].content, a: r.messages.at(-1).role === 'assistant' ? r.messages.at(-1).content : '' } : { q: r.question, a: r.answer ?? '' });
const request = (q) => q.split('\n\n(Draw')[0];
const WORDS = /\b(called|named|saying|says|text|words?|letters?|name|title|reads?)\b|["“'][^"”']+["”']/i;
const BANNED = /<(linearGradient|radialGradient|filter|mask|clipPath|image|script|foreignObject|style)\b/i;

// In the page: does it parse, and how much does it draw (shares of 160 by 120 pixels unlike the commonest colour,
// and colours seen)?
async function looks(page, svgs) {
  return page.evaluate(async (list) => {
    const out = [];
    for (const s of list) {
      if (!s) { out.push(null); continue; }
      const parsed = !new DOMParser().parseFromString(s, 'image/svg+xml').querySelector('parsererror');
      let drawn = 0, colours = 0;
      try {
        const img = new Image();
        img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(s);
        await img.decode();
        const c = document.createElement('canvas');
        c.width = 160; c.height = 120;
        const g = c.getContext('2d');
        g.fillStyle = '#fff'; g.fillRect(0, 0, 160, 120);
        g.drawImage(img, 0, 0, 160, 120);
        const d = g.getImageData(0, 0, 160, 120).data, count = new Map();
        for (let i = 0; i < d.length; i += 4) {
          const k = (d[i] >> 4) * 256 + (d[i + 1] >> 4) * 16 + (d[i + 2] >> 4);
          count.set(k, (count.get(k) ?? 0) + 1);
        }
        const top = Math.max(...count.values());
        drawn = 1 - top / (160 * 120);
        colours = [...count.values()].filter((n) => n > 20).length;
      } catch {}
      out.push({ parsed, drawn, colours });
    }
    return out;
  }, svgs);
}

const browser = await chromium.launch();
const page = await browser.newPage();
await page.setContent('<!doctype html><body></body>');

if (cmd === 'filter') {
  const [src, dst] = args;
  const all = rows(src).map(qa);
  const blocks = all.map(({ a }) => {
    const m = /```svg\s*\n([\s\S]*?<\/svg>)\s*```/i.exec(a);
    return m ? m[1].trim() : null;
  });
  const seen = await looks(page, blocks);
  const why = new Map(), kept = [];
  const no = (r) => why.set(r, (why.get(r) ?? 0) + 1);
  all.forEach(({ q, a }, i) => {
    const s = blocks[i], l = seen[i];
    if (!s) return no('no closed svg block');
    if (s.length > 5000) return no('too long');
    if (BANNED.test(s)) return no('gradient, filter or the like');
    if (/<text\b/i.test(s) && !WORDS.test(request(q))) return no('text not asked for');
    const lines = s.split('\n').map((x) => x.trim()).filter((x) => x.length > 8);
    if (Math.max(0, ...[...lines.reduce((m, x) => m.set(x, (m.get(x) ?? 0) + 1), new Map()).values()]) > 6) return no('repeats');
    if (!l?.parsed) return no('not XML');
    if (l.drawn < 0.04 || l.colours < 3) return no('draws nothing much');
    kept.push(JSON.stringify({ messages: [{ role: 'user', content: q }, { role: 'assistant', content: '```svg\n' + s + '\n```' }] }));
  });
  writeFileSync(dst, kept.join('\n') + (kept.length ? '\n' : ''));
  console.log(`${src}: kept ${kept.length} of ${all.length}; left out: ${[...why].map(([k, n]) => `${k} ${n}`).join(', ') || 'none'}`);
} else if (cmd === 'sheet') {
  const [png, ...named] = args;
  const cols = named.map((x) => {
    const [name, path] = x.split('=');
    const list = rows(path).map(qa);
    return { name, by: new Map(list.map((r) => [request(r.q), r.a])), order: list.map((r) => request(r.q)) };
  });
  const questions = cols[0].order;
  const cells = [];
  for (const q of questions) for (const c of cols) {
    const a = c.by.get(q);
    cells.push(a === undefined ? null : svgFrom(a));
  }
  // The page repairs what isn't XML as the chat does (documents.js's svgFrom, in a browser).
  const fixed = await page.evaluate((list) => list.map((s) => {
    if (!s) return s;
    if (!new DOMParser().parseFromString(s, 'image/svg+xml').querySelector('parsererror')) return s;
    const el = new DOMParser().parseFromString('<!doctype html><body>' + s, 'text/html').querySelector('svg');
    return el ? new XMLSerializer().serializeToString(el) : null;
  }), cells);
  const seen = await looks(page, fixed);
  const drew = cols.map((_, k) => seen.filter((l, i) => i % cols.length === k && l && l.drawn >= 0.04 && l.colours >= 3).length);
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
  const html = `<!doctype html><style>body{margin:0;padding:8px;font:12px sans-serif;background:#ddd}table{border-collapse:collapse}td,th{padding:4px;vertical-align:top;background:#fff;border:4px solid #ddd}th{font-size:13px}img{width:200px;height:150px;object-fit:contain;display:block;background:#fafafa}.q{width:150px}.no{width:200px;height:150px;display:grid;place-items:center;color:#a33;background:#fafafa}</style>
<table><tr><th class="q">request</th>${cols.map((c, k) => `<th>${esc(c.name)}: ${drew[k]} of ${questions.length} drew something</th>`).join('')}</tr>
${questions.map((q, r) => `<tr><td class="q">${r + 1}. ${esc(q)}</td>${cols.map((_, k) => {
    const i = r * cols.length + k, s = fixed[i];
    return `<td>${s ? `<img src="data:image/svg+xml;charset=utf-8,${encodeURIComponent(s)}">` : `<div class="no">${cells[i] === null && cols[k].by.get(q) === undefined ? 'not asked' : 'no picture'}</div>`}</td>`;
  }).join('')}</tr>`).join('')}</table>`;
  await page.setViewportSize({ width: 200 + 220 * cols.length, height: 800 });
  await page.setContent(html);
  await page.waitForTimeout(300);
  await page.screenshot({ path: png, fullPage: true });
  console.log(`${png}: ${cols.map((c, k) => `${c.name} ${drew[k]}/${questions.length}`).join(', ')}`);
} else {
  console.error('usage: svg_check.mjs filter <in> <out> | sheet <out.png> <name=answers.jsonl> ...');
  process.exitCode = 2;
}
await browser.close();
