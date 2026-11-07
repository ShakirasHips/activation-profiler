// Real documents through the document schema and back (front-end/chat/schema.js; 2026-11-07, the user: "parse them,
// and see if we can regenerate the document from the schema"). Each record from scripts/doc_data.mjs is written in
// the schema (what each part is, never where: the renderer places it), rendered to a PDF, and scored against the
// original:
//   words      how many of the original's words the rendered page has (pdftotext of ours)
//   kept       how many of its elements became a block of the schema, by kind (the rest, and why, are counted)
//   place      how far each matched element's centre is from where it was, as a share of the page's diagonal
//   order      whether the elements read in the same order (Kendall's tau over the matched ones)
//   pages      whether a one-page original stays one page
// and a contact sheet sets originals beside the regenerated pages for a person (or Claude) to look at.
//
//   node scripts/doc_schema.mjs convert runs/build/docschema doclaynet|crello
//   node scripts/doc_schema.mjs render  runs/build/docschema doclaynet|crello
//   node scripts/doc_schema.mjs score   runs/build/docschema doclaynet|crello
//   node scripts/doc_schema.mjs sheet   runs/build/docschema doclaynet|crello <out.png> [n] [offset]
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const root = new URL('../', import.meta.url).pathname;
const { parseDoc, docPdf, BLOCKS } = await import(`${root}front-end/chat/schema.js`);

const records = (dir, source) => readFileSync(`${dir}/${source}.jsonl`, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const hex = (rgba) => {
  const m = /(\d+)\D+(\d+)\D+(\d+)/.exec(String(rgba ?? ''));
  return m ? [m[1], m[2], m[3]].map((v) => Number(v).toString(16).padStart(2, '0')).join('').toUpperCase() : null;
};
const lum = (h) => (h ? [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0) : 1);
const md = (s) => String(s ?? '').replace(/\s+/g, ' ').replace(/^([#>|:-])/, '\\$1').replace(/\|/g, '/').trim();

// --- DocLayNet: a page of a report, article, law or tender ---

// An element's text: its cells in lines (by their tops), each line left to right.
function cellText(cells) {
  const sorted = [...cells].sort((a, b) => a.y - b.y || a.x - b.x), lines = [];
  for (const c of sorted) {
    const l = lines.find((l) => Math.abs(l.y - c.y) < Math.max(3, c.h * 0.5));
    if (l) l.cells.push(c); else lines.push({ y: c.y, cells: [c] });
  }
  return lines.sort((a, b) => a.y - b.y).map((l) => l.cells.sort((a, b) => a.x - b.x).map((c) => c.text).join(' ')).join('\n');
}
// A table's cells as rows and columns: rows where cells share a line, columns by where cells start.
function tableOf(cells) {
  if (!cells.length) return null;
  const rows = [];
  for (const c of [...cells].sort((a, b) => a.y - b.y)) {
    const r = rows.find((r) => Math.abs(r.y - c.y) < Math.max(3, c.h * 0.6));
    if (r) r.cells.push(c); else rows.push({ y: c.y, cells: [c] });
  }
  // Column edges: the left edges of cells, merged where close.
  const xs = cells.map((c) => c.x).sort((a, b) => a - b), edges = [];
  for (const x of xs) if (!edges.length || x - edges.at(-1) > 14) edges.push(x);
  const cols = Math.min(edges.length, 8);
  const keep = edges.length > 8 ? [...edges].map((e, i) => [e, cells.filter((c) => Math.abs(c.x - e) < 14).length, i]).sort((a, b) => b[1] - a[1]).slice(0, 8).sort((a, b) => a[0] - b[0]).map((e) => e[0]) : edges;
  const colOf = (x) => keep.reduce((best, e, i) => (x >= e - 14 ? i : best), 0);
  const grid = rows.sort((a, b) => a.y - b.y).map((r) => {
    const out = Array(cols).fill('');
    for (const c of r.cells.sort((a, b) => a.x - b.x)) { const i = colOf(c.x); out[i] = out[i] ? `${out[i]} ${c.text}` : c.text; }
    return out;
  });
  return grid.length ? grid : null;
}

function doclaynetToSchema(r) {
  const W = r.width, mid = W / 2;
  const els = r.elements.map((e, i) => ({ ...e, i, text: e.kind === 'table' ? '' : cellText(e.cells) }));
  const content = els.filter((e) => !['header', 'footer'].includes(e.kind));
  // Two columns where text sits in both halves and none of it spans them.
  const texts = content.filter((e) => ['text', 'list', 'section'].includes(e.kind));
  const narrow = texts.filter((e) => e.w < W * 0.48), left = narrow.filter((e) => e.x + e.w / 2 < mid), right = narrow.filter((e) => e.x + e.w / 2 >= mid);
  const twoCols = left.length >= 2 && right.length >= 2 && narrow.length >= texts.length * 0.7;
  // Reading order: bands between elements that span the page; in each band the left column, then the right.
  let order;
  if (twoCols) {
    const spans = content.filter((e) => e.w >= W * 0.55).sort((a, b) => a.y - b.y);
    const bands = [];
    let from = -1;
    for (const s of [...spans, { y: Infinity }]) {
      const inBand = content.filter((e) => e.w < W * 0.55 && e.y >= from && e.y < s.y);
      bands.push(...inBand.filter((e) => e.x + e.w / 2 < mid).sort((a, b) => a.y - b.y), ...inBand.filter((e) => e.x + e.w / 2 >= mid).sort((a, b) => a.y - b.y));
      if (s.y !== Infinity) bands.push(s);
      from = s.y;
    }
    order = bands;
  } else order = [...content].sort((a, b) => a.y - b.y || a.x - b.x);
  // Font: serif where most of the text's cells are set in one.
  const fonts = content.flatMap((e) => e.cells.map((c) => c.font));
  const serif = fonts.filter((f) => /times|serif|roman|garamond|minion|georgia|palatino|cambria|book|caslon|baskerville/i.test(f) && !/sans/i.test(f)).length > fonts.length * 0.5;
  // Section heights: a smaller one is a ### under a larger.
  const lineH = (e) => (e.cells.length ? e.cells.reduce((s, c) => s + c.h, 0) / e.cells.length : 0);
  const secH = content.filter((e) => e.kind === 'section').map(lineH).sort((a, b) => b - a);
  const bigSection = secH[0] ?? 0;
  const head = els.filter((e) => e.kind === 'header').map((e) => e.text.replace(/\n/g, ' ')).join(' · ');
  const foot = els.filter((e) => e.kind === 'footer').map((e) => e.text.replace(/\n/g, ' ')).filter((s) => !/^\s*(page\s*)?[\divxlc]+(\s*(of|\/)\s*\d+)?\s*$/i.test(s)).join(' · ');
  const type = { financial_reports: 'report', scientific_articles: 'article', laws_and_regulations: 'law', government_tenders: 'tender', manuals: 'manual', patents: 'patent' }[r.category] ?? 'document';
  const pts = [Math.round(r.originalWidth ?? r.width * r.pointsPerPixel), Math.round(r.originalHeight ?? r.height * r.pointsPerPixel)];
  const fm = ['---', `type: ${type}`, `page: ${pts[0]}x${pts[1]}`, 'look: plain', 'fit: 1', ...(serif ? ['font: serif'] : []), ...(twoCols ? ['columns: 2'] : []), ...(head ? [`header: ${md(head)}`] : []), ...(foot ? [`footer: ${md(foot)}`] : []), 'flow: yes', '---'];
  const out = [], notes = [], kept = {}, lost = {};
  const keep = (k) => (kept[k] = (kept[k] ?? 0) + 1), lose = (k, why) => (lost[`${k}: ${why}`] = (lost[`${k}: ${why}`] ?? 0) + 1);
  let titled = false;
  const used = new Set();
  for (let k = 0; k < order.length; k++) {
    const e = order[k];
    if (used.has(e.i)) continue;
    const text = e.text.replace(/\s*\n\s*/g, ' ').trim();
    if (e.kind !== 'table' && e.kind !== 'picture' && !text) { lose(e.kind, 'no text'); continue; }
    switch (e.kind) {
      case 'title': out.push(`${titled ? '##' : '#'} ${md(text)}`, ''); titled = true; keep('title'); break;
      case 'section': out.push(`${lineH(e) < bigSection * 0.85 ? '###' : '##'} ${md(text)}`, ''); keep('section'); break;
      case 'text': out.push(md(text), ''); keep('text'); break;
      case 'list': {
        const item = text.replace(/^([•●▪■◦\-–—*·]|\(?[a-z0-9ivx]{1,3}[.)])\s*/i, '');
        const ordered = /^\(?(\d{1,3})[.)]\s/.exec(text);
        out.push(ordered ? `${ordered[1]}. ${md(item)}` : `- ${md(item)}`);
        if (order[k + 1]?.kind !== 'list') out.push('');
        keep('list');
        break;
      }
      case 'table': {
        const grid = tableOf(e.cells);
        if (!grid || grid.length < 2) { lose('table', 'no cells'); break; }
        const n = grid[0].length;
        out.push(`| ${grid[0].map(md).join(' | ')} |`, `|${' --- |'.repeat(n)}`, ...grid.slice(1).map((r) => `| ${r.map(md).join(' | ')} |`), '');
        keep('table');
        break;
      }
      case 'picture': {
        // Its caption: the caption nearest under it (or over it).
        const cap = order.filter((c) => c.kind === 'caption' && !used.has(c.i)).map((c) => [c, Math.min(Math.abs(c.y - (e.y + e.h)), Math.abs(e.y - (c.y + c.h)))]).sort((a, b) => a[1] - b[1])[0];
        const caption = cap && cap[1] < 60 ? cap[0].text.replace(/\s*\n\s*/g, ' ') : '';
        if (caption) { used.add(cap[0].i); keep('caption'); }
        // Its shape, its share of the width it sits in, and its side.
        const span = twoCols && e.w < W * 0.55 ? W * 0.42 : W * 0.8, share = e.w / span;
        const shape = e.h > e.w * 1.15 ? 'tall' : Math.abs(e.h - e.w) < e.w * 0.15 ? 'square' : e.w > e.h * 3 ? 'banner' : 'wide';
        const size = share < 0.18 ? 'icon' : share < 0.3 ? 'quarter' : share < 0.42 ? 'third' : share < 0.7 ? 'half' : 'whole';
        const cx = (e.x + e.w / 2) / W, side = size === 'whole' ? '' : cx > 0.62 ? ' right' : cx < 0.38 && !twoCols ? ' left' : ' centre';
        out.push(`::: picture ${shape} ${size}${side} | ${type} figure${caption ? ` | ${md(caption)}` : ''}`, ':::', '');
        keep('picture');
        break;
      }
      case 'caption': out.push(`*${md(text)}*`, ''); keep('caption'); break;
      case 'footnote': notes.push(`[^${notes.length + 1}]: ${md(text)}`); keep('footnote'); break;
      case 'formula': out.push('```', text, '```', ''); keep('formula'); break;
      default: lose(e.kind, 'unknown');
    }
  }
  for (const e of els) if (e.kind === 'header' || e.kind === 'footer') (e.text ? keep : (k) => lose(k, 'no text'))(e.kind);
  return { text: [...fm, ...out, ...(notes.length ? ['', ...notes] : [])].join('\n'), kept, lost, order: order.filter((e) => (e.text && e.kind !== 'picture') || e.kind === 'table').map((e) => ({ kind: e.kind, x: (e.x + e.w / 2) / r.width, y: (e.y + e.h / 2) / r.height, text: e.kind === 'table' ? e.cells.map((c) => c.text).join(' ') : e.text })), onePage: true };
}

// --- Crello: a designed piece (a poster, a flyer, an invitation, a card, a menu, a certificate…) ---

function crelloToSchema(r) {
  const W = r.width, H = r.height, area = W * H;
  const els = r.elements.map((e, i) => ({ ...e, i, text: String(e.text ?? '').trim() }));
  const kept = {}, lost = {};
  const keep = (k) => (kept[k] = (kept[k] ?? 0) + 1), lose = (k, why) => (lost[`${k}: ${why}`] = (lost[`${k}: ${why}`] ?? 0) + 1);
  const about = md((r.keywords ?? []).slice(0, 3).join(' ') || r.category || 'picture');
  // Visible part of an element (they run off the page).
  const vis = (e) => { const x0 = Math.max(0, e.x), y0 = Math.max(0, e.y), x1 = Math.min(W, e.x + e.w), y1 = Math.min(H, e.y + e.h); return { x0, y0, x1, y1, a: Math.max(0, x1 - x0) * Math.max(0, y1 - y0) }; };
  const centreIn = (t, b) => { const v = vis(b), cx = t.x + t.w / 2, cy = t.y + t.h / 2; return cx >= v.x0 && cx <= v.x1 && cy >= v.y0 && cy <= v.y1; };
  // The page's colour, and a picture behind it all.
  let background = null, backdrop = '';
  for (const e of els) {
    if (e.kind === 'background') { background = hex(e.colours?.[0]); keep('background'); e.used = true; continue; }
    if (e.kind !== 'text' && vis(e).a > area * 0.8) {
      if (e.kind === 'svg' && (e.colours?.length ?? 0) <= 1) { background = background ?? hex(e.colours?.[0]); keep('background'); }
      else { backdrop = about; keep('backdrop'); }
      e.used = true;
    }
  }
  const texts = els.filter((e) => e.kind === 'text' && e.text);
  const big = Math.max(0, ...texts.map((e) => e.size || 0));
  const titleEl = texts.find((e) => e.size === big);
  const centred = texts.filter((e) => e.align === 'centre').length >= texts.length / 2;
  // A picture down one side, the words on the other.
  const side = els.find((e) => !e.used && (e.kind === 'image' || e.kind === 'mask') && vis(e).y1 - vis(e).y0 > H * 0.5 && vis(e).x1 - vis(e).x0 > W * 0.28 && vis(e).x1 - vis(e).x0 < W * 0.72 && (vis(e).x0 < W * 0.06 || vis(e).x1 > W * 0.94));
  let split = null;
  if (side) {
    side.used = true;
    const left = vis(side).x0 < W * 0.06;
    split = { side: left ? 'left' : 'right', y: vis(side).y0, items: texts.filter((t) => (left ? t.x + t.w / 2 > vis(side).x1 : t.x + t.w / 2 < vis(side).x0) && t.y + t.h / 2 >= vis(side).y0 && t.y + t.h / 2 <= vis(side).y1) };
    split.items.forEach((t) => (t.used = 'split'));
    keep('split');
  }
  // Coloured panels with words on them.
  const panels = [];
  for (const e of els) {
    if (e.used || e.kind !== 'svg' || (e.colours?.length ?? 0) !== 1) continue;
    const a = vis(e).a;
    if (a < area * 0.04 || a > area * 0.75) continue;
    const on = texts.filter((t) => !t.used && centreIn(t, e));
    if (!on.length) continue;
    on.forEach((t) => (t.used = 'panel'));
    panels.push({ y: vis(e).y0, colour: hex(e.colours[0]), items: on });
    e.used = true;
    keep('panel');
  }
  const textColours = texts.map((e) => hex(e.textColours?.[0])).filter(Boolean);
  const titleColour = hex(titleEl?.textColours?.[0]);
  const ink = hex(texts.filter((e) => e !== titleEl && !e.used).sort((a, b) => b.text.length - a.text.length)[0]?.textColours?.[0]);
  // A text as a line of Markdown: the title, a heading, or a paragraph.
  let titled = false;
  const line = (e) => {
    const t = e.text.replace(/\s*\n\s*/g, ' ');
    if (e.angle && Math.abs(e.angle) > 5) lose('text', 'turned on its side (set upright)');
    if (!titled && e === titleEl) { titled = true; keep('title'); return [`# ${md(t)}`, '']; }
    if (e.size >= big * 0.55 && t.length < 60) { keep('heading'); return [`## ${md(t)}`, '']; }
    keep('text');
    return [md(t), ''];
  };
  // The page read top to bottom: texts, pictures, panels and the split as one each; what is near the foot after it.
  const flowItems = [], footItems = [];
  for (const e of els) {
    if (e.used) continue;
    if (e.kind === 'text') {
      if (!e.text) { lose('text', 'empty'); continue; }
      const cy = (e.y + e.h / 2) / H;
      (cy > 0.8 && e !== titleEl && e.size < big * 0.55 ? footItems : flowItems).push({ y: e.y, lines: () => line(e) });
      continue;
    }
    if (e.kind === 'background') continue;
    if (vis(e).a < area * 0.03) { lose(e.kind, 'ornament (a small shape or line)'); continue; }
    if (e.kind === 'svg' && !(e.colours?.length > 2)) { lose('svg', 'a coloured shape with nothing on it'); continue; }
    const v = vis(e), ew = v.x1 - v.x0, eh = v.y1 - v.y0;
    const shape = eh > ew * 1.2 ? 'tall' : ew > eh * 2.5 ? 'banner' : Math.abs(ew - eh) < ew * 0.2 ? 'square' : 'wide';
    const share = ew / W, size = share < 0.18 ? 'icon' : share < 0.3 ? 'quarter' : share < 0.42 ? 'third' : share < 0.7 ? 'half' : 'whole';
    const cx = (v.x0 + v.x1) / 2 / W, sd = size === 'whole' ? '' : cx > 0.62 ? ' right' : cx < 0.38 ? ' left' : ' centre';
    flowItems.push({ y: v.y0, lines: () => { keep('picture'); return [`::: picture ${shape} ${size}${sd} | ${about}`, ':::', '']; } });
  }
  if (split) flowItems.push({ y: split.y, lines: () => [`::: split ${split.side} | ${about}`, ...split.items.sort((a, b) => a.y - b.y).flatMap(line), ':::', ''] });
  for (const p of panels) flowItems.push({ y: p.y, lines: () => [`::: panel #${p.colour}`, ...p.items.sort((a, b) => a.y - b.y).flatMap(line), ':::', ''] });
  const out = [...flowItems.sort((a, b) => a.y - b.y).flatMap((x) => x.lines()), ...(footItems.length ? ['::: bottom', ...footItems.sort((a, b) => a.y - b.y).flatMap((x) => x.lines()), ':::'] : [])];
  // A design that isn't a one-page piece (a resume, an invoice, a newsletter) is still one page: kept to it.
  const piece = /poster|flyer|postcard|invitation|card|certificate|ticket|coupon|label|cover/i.test(r.format);
  // (A design reproduced keeps its own arrangement: schema.js's arrangementOf would set a third of them on a side panel.)
  const fm = ['---', `type: ${r.format}`, `page: ${W}x${H}`, 'look: plain', 'arrange: centred', ...(piece ? [] : ['fit: 1']), ...(titleColour ? [`colours: #${titleColour}`] : []), ...(background ? [`background: #${background}`] : []), ...(backdrop ? [`backdrop: ${backdrop}`] : []), ...(ink && !backdrop ? [`text: #${ink}`] : []), ...(centred ? ['align: centre'] : []), '---'];
  return { text: [...fm, ...out].join('\n'), kept, lost, order: els.filter((e) => e.kind === 'text' && e.text).sort((a, b) => a.y - b.y).map((e) => ({ kind: 'text', x: (e.x + e.w / 2) / W, y: (e.y + e.h / 2) / H, text: e.text })), onePage: true };
}

// --- Rendering and scoring ---

const words = (s) => String(s ?? '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').match(/[a-z0-9]+/g) ?? [];
// The rendered page's words with their centres (pdftotext -bbox), page by page.
function renderedWords(pdf) {
  const html = execFileSync('pdftotext', ['-bbox', pdf, '-'], { encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'ignore'] });
  const pages = [];
  for (const p of html.split(/<page /).slice(1)) {
    const w = Number(/width="([\d.]+)"/.exec(p)[1]), h = Number(/height="([\d.]+)"/.exec(p)[1]);
    pages.push([...p.matchAll(/<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)<\/word>/g)].map((m) => ({ x: (Number(m[1]) + Number(m[3])) / 2 / w, y: (Number(m[2]) + Number(m[4])) / 2 / h, w: words(m[5].replace(/&amp;/g, '&'))[0] ?? '' })).filter((x) => x.w));
  }
  return pages;
}
// Kendall's tau between two orders of the same items.
function tau(a) {
  let c = 0, d = 0;
  for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) (a[j] > a[i] ? c++ : d++);
  return c + d ? (c - d) / (c + d) : 1;
}

const convert = (r) => (r.source === 'crello' ? crelloToSchema(r) : doclaynetToSchema(r));

async function run(cmd, dir, source, ...rest) {
  const out = `${dir}/${source}-schema`;
  mkdirSync(out, { recursive: true });
  const recs = records(dir, source);
  if (cmd === 'convert' || cmd === 'render' || cmd === 'score') {
    const rows = [];
    const totals = { kept: {}, lost: {} };
    for (const r of recs) {
      const conv = convert(r);
      writeFileSync(`${out}/${r.id}.md`, conv.text);
      for (const [k, v] of Object.entries(conv.kept)) totals.kept[k] = (totals.kept[k] ?? 0) + v;
      for (const [k, v] of Object.entries(conv.lost)) totals.lost[k] = (totals.lost[k] ?? 0) + v;
      if (cmd === 'convert') continue;
      const doc = parseDoc(conv.text);
      let res;
      try { res = docPdf(doc); } catch (e) { rows.push({ id: r.id, error: String(e.message).slice(0, 120) }); continue; }
      writeFileSync(`${out}/${r.id}.pdf`, res.bytes);
      if (cmd === 'render') continue;
      // Words: the original's found in ours.
      const pages = renderedWords(`${out}/${r.id}.pdf`), ours = pages.flat();
      const bag = new Map();
      for (const w of ours) bag.set(w.w, (bag.get(w.w) ?? 0) + 1);
      const theirs = conv.order.flatMap((e) => words(e.text));
      let found = 0;
      const left = new Map(bag);
      for (const w of theirs) if ((left.get(w) ?? 0) > 0) { found++; left.set(w, left.get(w) - 1); }
      // Place and order: each original element's distinctive words found on our first page, their centre against the
      // element's centre (both as shares of the page), and where its first one comes in our page's reading.
      const first = pages[0] ?? [];
      const matched = [];
      for (const [k, e] of conv.order.entries()) {
        const hits = [];
        for (const w of [...new Set(words(e.text).filter((x) => x.length > 3))].slice(0, 40)) {
          const j = first.findIndex((x) => x.w === w && !x.taken);
          if (j >= 0) { first[j].taken = true; hits.push(j); }
        }
        if (!hits.length) continue;
        const cx = hits.reduce((s2, j) => s2 + first[j].x, 0) / hits.length, cy = hits.reduce((s2, j) => s2 + first[j].y, 0) / hits.length;
        matched.push({ k, dist: Math.hypot(cx - e.x, cy - e.y) / Math.SQRT2, at: Math.min(...hits) });
      }
      // The words of the original that ours lacks (a sample, for reading).
      const missing = theirs.filter((w) => !(bag.get(w) > 0)).slice(0, 12);
      rows.push({ id: r.id, kind: r.format ?? r.category, words: theirs.length ? found / theirs.length : 1, place: matched.length ? matched.reduce((s, m) => s + m.dist, 0) / matched.length : null, order: matched.length > 2 ? tau(matched.map((m) => m.at)) : null, pages: res.pages, unknown: res.unknown.length, missing });
    }
    if (cmd === 'convert') { console.log(`${recs.length} written to ${out}`); report(totals); return; }
    if (cmd === 'render') { console.log(`${recs.length} rendered in ${out}`); return; }
    writeFileSync(`${dir}/${source}-scores.jsonl`, rows.map((x) => JSON.stringify(x)).join('\n'));
    report(totals);
    const ok = rows.filter((x) => !x.error), mean = (f) => { const v = ok.map(f).filter((x) => x !== null && x !== undefined); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN; };
    console.log(`${source}: ${ok.length} rendered (${rows.length - ok.length} failed)`);
    console.log(`  words of the original on the regenerated page: ${(100 * mean((x) => x.words)).toFixed(1)}% (median ${(100 * median(ok.map((x) => x.words))).toFixed(1)}%)`);
    console.log(`  an element's distance from where it was: ${(100 * mean((x) => x.place)).toFixed(1)}% of the page's diagonal`);
    console.log(`  reading order (Kendall's tau): ${mean((x) => x.order).toFixed(3)}`);
    console.log(`  one page kept to one page: ${ok.filter((x) => x.pages === 1).length} of ${ok.length}`);
    const by = {};
    for (const x of ok) (by[x.kind] ??= []).push(x);
    for (const [k, xs] of Object.entries(by).sort((a, b) => b[1].length - a[1].length).slice(0, 14)) console.log(`  ${k.padEnd(22)} ${String(xs.length).padStart(4)}  words ${(100 * xs.reduce((s, x) => s + x.words, 0) / xs.length).toFixed(0)}%  place ${(100 * xs.reduce((s, x) => s + (x.place ?? 0), 0) / xs.length).toFixed(1)}%  one page ${xs.filter((x) => x.pages === 1).length}`);
    for (const x of rows.filter((x) => x.error).slice(0, 5)) console.log(`  failed ${x.id}: ${x.error}`);
  } else if (cmd === 'sheet') {
    // Originals beside the regenerated pages, a row of pairs each.
    const [png, n = '12', offset = '0'] = rest;
    const tmp = `${dir}/sheet-tmp`;
    mkdirSync(tmp, { recursive: true });
    const pick = recs.slice(Number(offset), Number(offset) + Number(n));
    const tiles = [];
    for (const r of pick) {
      const pdf = `${out}/${r.id}.pdf`;
      if (!existsSync(pdf)) continue;
      execFileSync('pdftoppm', ['-r', '40', '-png', '-f', '1', '-l', '1', '-singlefile', pdf, `${tmp}/${r.id}-ours`]);
      const orig = `${dir}/${source}/pictures/${r.id}.jpg`;
      const aspect = r.originalWidth && r.originalHeight ? r.originalWidth / r.originalHeight : r.width / r.height;
      execFileSync('magick', [orig, '-resize', `${Math.round(330 * aspect)}x330!`, `${tmp}/${r.id}-orig.png`]);
      execFileSync('magick', [`${tmp}/${r.id}-ours.png`, '-resize', 'x330', `${tmp}/${r.id}-ours.png`]);
      execFileSync('magick', [`${tmp}/${r.id}-orig.png`, `${tmp}/${r.id}-ours.png`, '-background', 'white', '-splice', '6x0', '+append', '-bordercolor', '#888', '-border', '1', `${tmp}/${r.id}-pair.png`]);
      tiles.push(`${tmp}/${r.id}-pair.png`);
    }
    execFileSync('magick', ['montage', ...tiles, '-tile', '3x', '-geometry', '+10+10', '-background', '#f2f2f2', png]);
    console.log(`${tiles.length} pairs (original, regenerated) in ${png}`);
  }
}
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] ?? NaN; };
function report({ kept, lost }) {
  const all = Object.values(kept).reduce((s, v) => s + v, 0) + Object.values(lost).reduce((s, v) => s + v, 0);
  console.log(`  elements kept as a block: ${Object.values(kept).reduce((s, v) => s + v, 0)} of ${all}: ${Object.entries(kept).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ')}`);
  console.log(`  left out: ${Object.entries(lost).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ') || 'none'}`);
}

// For the regression tests (front-end/tests/unit/docs-regression.test.mjs): the converters, run on their own.
export { doclaynetToSchema, crelloToSchema, convert, words };

const [cmd, dir = 'runs/build/docschema', source = 'doclaynet', ...rest] = process.argv.slice(2);
// (Imported, it runs nothing.)
if (import.meta.url !== `file://${process.argv[1]}`) {}
else if (['convert', 'render', 'score', 'sheet'].includes(cmd)) await run(cmd, dir, source, ...rest);
else console.log('node scripts/doc_schema.mjs convert|render|score|sheet <dir> doclaynet|crello');
