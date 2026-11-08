// The document schema (2026-11-07; the user: "we need to create a document schema, for describing layout", then, of
// Claude's pushback that a model can't place things on a page: "yes" to a schema of what each part is, the renderer
// doing the geometry). A document is front matter (its page, look, colours, font, columns, running header and footer)
// above Markdown, with blocks Markdown lacks written as fenced divs (`::: name`, as Pandoc and Docusaurus write them,
// which small models have read): stat tiles, a chart, a callout, columns, a sidebar, a picture's place, fields, lines
// to sign, contents, a call to action, a cover. Nothing in it is a position: `docPdf` flows the blocks into pages,
// columns and a side column, fits a one-page piece (a poster, a flyer, an invitation) to its page, and centres it.
// The forms (forms.js) are kinds of document with fields of their own; this is the general case.
//
//   ---
//   type: report            (what it is: report, poster, flyer, newsletter, brochure, letter, menu, certificate, …)
//   page: A4                (A4, A5, A3, letter, A4 landscape, square, business card, or 1080x1350 in pixels)
//   look: modern            (themes.js's: modern, elegant, outdoors, ocean, kitchen, party, festive, winter, …)
//   colours: navy, teal     (names or #hex: the main colour, then the accent)
//   background: #F7F2E6     (the page's colour), text: #222222
//   font: serif             (serif, sans, mono)
//   align: centre           (left, centre)
//   columns: 2              (the body in columns)
//   banner: yes             (the title in a band of the main colour, with the look's picture)
//   header: Ledgerly · Annual report 2026
//   footer: Confidential    (page numbers: yes/no as `numbers`)
//   ---
//   # Title
//   A subtitle (a line straight after the title)
//
//   ::: stats
//   - 42% | Growth
//   - £1.2m | Revenue | ▲ £0.2m vs target      (a change: green up, red down; "(good)" where down is good)
//   :::
//
//   ::: chart bar | Sales by quarter
//   | Quarter | Sales |
//   |---|---|
//   | Q1 | 120 |
//   :::
//
//   ::: callout tip | Before you start          (also note, warning, info, important, box)
//   ::: columns 2   ::: sidebar   ::: centre   ::: cover   ::: pagebreak
//   ::: picture wide | A rider on a mountain trail | Caption under it      (or ![caption](what it shows))
//   ::: fields      (- Key: value)      ::: signature (- Name, Role)     ::: contents     ::: action Book now
//   ::: quote       (a pull quote)      footnotes: [^1] and [^1]: its text
//   backdrop: a city at night     (a picture behind the whole page, the text on it)
//   ::: split right | a woman reading      (that picture on the right, the blocks inside on the left)
//   ::: panel #E53935   (the blocks on a panel of that colour)      ::: bottom   (the blocks at the page's foot)
//   fit: 1              (kept to that many pages)

import { parse, plain } from './md.js';
import { canvas } from './layouts.js';
import { FACES, clean, n2, nearest, pictograph, rg, widthOf } from './pdf-kit.js';
import { artShapes, iconFor, iconShapes, pdfShapes, pictureIcon, ART_ROOM } from './pictures.js';
import { colourAsks, mix, palette, stressed, themeFor } from './themes.js';

// --- Reading ---

const KEYS = new Set(['type', 'title', 'subtitle', 'page', 'look', 'style', 'theme', 'colours', 'colors', 'colour', 'color', 'background', 'backdrop', 'text', 'font', 'align', 'columns', 'banner', 'header', 'footer', 'numbers', 'logo', 'date', 'author', 'organisation', 'organization', 'justify', 'size', 'orientation', 'pictures', 'fit']);
/** The blocks the schema knows (and what each name may also be written as). */
export const BLOCKS = {
  stats: ['stats', 'stat', 'kpis', 'kpi', 'figures', 'numbers', 'tiles'],
  chart: ['chart', 'graph'],
  callout: ['callout', 'note', 'tip', 'warning', 'info', 'important', 'caution', 'box', 'aside', 'highlight'],
  columns: ['columns', 'cols', 'grid'],
  sidebar: ['sidebar', 'side'],
  picture: ['picture', 'image', 'photo', 'figure', 'illustration', 'map', 'infographic', 'icon', 'logo', 'diagram'],
  fields: ['fields', 'details', 'facts', 'info-list', 'contact', 'contacts'],
  signature: ['signature', 'signatures', 'sign'],
  contents: ['contents', 'toc'],
  action: ['action', 'button', 'cta'],
  cover: ['cover', 'title-page'],
  pagebreak: ['pagebreak', 'page-break', 'newpage', 'break'],
  centre: ['centre', 'center', 'centered', 'centred'],
  quote: ['quote', 'pullquote', 'pull-quote', 'blockquote'],
  footer: ['footer'],
  header: ['header'],
  // Added after the first round trip of designed pieces (Crello, 2026-11-07): a picture beside the text, a coloured
  // panel with text on it, what sits at the page's foot.
  split: ['split', 'beside', 'side-by-side'],
  panel: ['panel', 'band', 'block', 'card'],
  bottom: ['bottom', 'foot', 'footer-block'],
  // A grouping with nothing of its own (a column inside ::: columns, a section): its blocks as they are.
  group: ['column', 'col', 'section', 'div', 'group', 'row', 'left', 'right', 'table', 'checklist', 'list'],
  // Dated items on a line of time: a milestone a diamond, a span a bar (a roadmap, a project plan).
  timeline: ['timeline', 'gantt', 'roadmap'],
  // A picture's caption written as a block of its own (the 4B's "::: caption | Live data…").
  caption: ['caption', 'figcaption'],
};
const ALIAS = Object.fromEntries(Object.entries(BLOCKS).flatMap(([k, names]) => names.map((n) => [n, k])));

// Front matter, read as forms.js reads it but kept to the schema's keys (a key it doesn't know is kept too, as a
// field: an invoice's, a card's).
function front(text) {
  let s = String(text ?? '').replace(/^\s*```(?:ya?ml|markdown|md|text)?[ \t]*\n/i, '').replace(/\n?```\s*$/, '');
  // Its opening --- left out ("type: poster", "look: artdeco", "---", the 4B): a header all the same, where it starts with
  // a type or look and a --- closes it.
  const bare = /^\s*(?=(?:type|look)\s*:)/i.exec(s);
  if (bare && /^(?:\s*[A-Za-z][\w -]{0,30}\s*:.*\n){1,8}\s*---[ \t]*(\n|$)/.test(s.slice(bare[0].length))) s = `---\n${s.slice(bare[0].length)}`;
  // (Nor its closing one: "type: …" and "look: …" over a blank line and the title, the 2B's, printed as words.)
  else if (bare && /^(?:\s*(?:type|look|page|colou?rs?|font)\s*:.*\n){2,6}\s*\n\s*#\s/i.test(s.slice(bare[0].length))) s = s.slice(bare[0].length).replace(/^((?:\s*(?:type|look|page|colou?rs?|font)\s*:.*\n){2,6})/i, '---\n$1---\n');
  const open = /^\s*---[ \t]*\n/.exec(s);
  if (!open) return { meta: {}, body: s };
  const lines = s.slice(open[0].length).split('\n'), meta = {};
  let i = 0;
  for (; i < lines.length; i++) {
    if (/^\s*---\s*$/.test(lines[i])) { i++; break; }
    const kv = /^\s*([A-Za-z][\w -]{0,30}?)\s*:\s*(.*?)\s*$/.exec(lines[i]);
    if (!kv) { if (lines[i].trim()) break; continue; }
    // A slot of the note left unfilled ("colours: <the colours named>") isn't a value; one filled in its brackets
    // ("type: <invitation>", the 2B) is.
    if (/^<[^<>]*>$/.test(kv[2].trim())) {
      let v = kv[2].trim().slice(1, -1).trim();
      // "<what it is: poster>", "<the one that suits it: garden>" (the 2B): the value after the slot's words.
      const said = /^(?:what it is|the one that suits it)\s*:\s*(.+)$/i.exec(v);
      if (said && !/[,(]/.test(said[1])) v = said[1].trim();
      if (isSlot(v) || /^(what it is|the one that suits it)\b/i.test(v)) continue;
      kv[2] = v;
    }
    meta[kv[1].toLowerCase().replace(/[ -]+/g, '_')] = kv[2].replace(/^["'](.*)["']$/, '$1').trim();
  }
  // Header lines written under the header, before the title ("page: A5; landscape" printed as words, the 4B).
  // Several on one line ("page: A5; landscape; background: dark navy; text: gold") and a second --- under them.
  const HEAD = /^\s*(page|look|colou?rs?|columns|font|size|orientation|background|text)\s*:\s*(.+?)\s*$/i;
  for (; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    if (/^\s*---\s*$/.test(lines[i]) && Object.keys(meta).length) { const next = lines.slice(i + 1).find((l) => l.trim()); if (next && !HEAD.test(next.split(';')[0])) { i++; break; } continue; }
    const parts = lines[i].split(/\s*;\s*/);
    if (!HEAD.test(parts[0])) break;
    for (const part of parts) {
      const kv = HEAD.exec(part);
      if (kv) meta[kv[1].toLowerCase()] = kv[2];
      else if (/^(landscape|portrait)$/i.test(part.trim())) meta.orientation = part.trim().toLowerCase();
    }
  }
  // One document: a second header after it (the 4B wrote its poster again three times under the first, each with a
  // header of its own) ends it.
  const body = lines.slice(i).join('\n'), again = /\n\s*(?:---\s*\n\s*)?type\s*:[^\n]*\n\s*(?:look|colou?rs?|page)\s*:/i.exec(body);
  // (And what its model wrote between a rule and that header: "---", "outdoor: camping, hiking, yoga", the 4B's.)
  return { meta, body: again ? body.slice(0, again.index).replace(/\n\s*---\s*\n(?:\s*[A-Za-z][\w -]{0,30}\s*:[^\n]*\n?){1,3}\s*$/, '\n') : body };
}

// The blocks that hold no blocks of their own.
// A list whose every item ends in a price, as dishes: [{ name, desc, price }], or null.
// (A price left as a placeholder, "[Price]", is the price's place: the request gave none.)
const PRICE_END = /^(.*?)[\s.·…]*[-–—:]?\s*(?:[[(]?((?:[£$€]|A\$|AU\$|US\$)\s?\d[\d,]*(?:\.\d{1,2})?|\d[\d,]*\.\d{2}(?:\s?(?:€|eur|aud|usd|gbp))?)\s*[\])]?|([£$€]?\[(?:price|cost|\$|£|€)[^\]]{0,12}\]))\s*$/i;
export function menuItems(b, menu = false) {
  if (b.ordered || b.items.length < 2 || b.items.some((it) => it.sub)) return null;
  const out = [];
  for (const it of b.items) {
    const runs = it.lines.flatMap((ln, j) => (j ? [{ t: ' ' }, ...ln] : ln)), all = plain(runs).trim();
    // Marks after the price ("$7.00 (GF)", the 4B's, 2026-11-07: the price fell into the description): by the name.
    const marks = /((?:\s*\((?:GF|GFO|V|VG|VE|DF|NF|veg(?:an|etarian)?|gluten[- ]free|dairy[- ]free|spicy|hot)\))+)\s*$/i.exec(all);
    const text = marks ? all.slice(0, marks.index).trim() : all;
    // On a menu, a dish named in bold with no price is a dish too (the vegan menu's had none).
    const m = PRICE_END.exec(text) ?? (menu && runs[0]?.b && runs[0].t.trim() ? [text, text, ''] : null);
    if (!m || /^\[[ xX]?\]/.test(text)) return null;
    let head = m[1].trim().replace(/[\s,;:.(–—-]+$/, ''), name = '', desc = '';
    // The name in bold where it is, else before " - ", ": " or "—".
    const bold = runs.find((r) => r.b && r.t.trim());
    if (bold && head.startsWith(bold.t.trim())) { name = bold.t.trim(); desc = head.slice(name.length); }
    else { const cut = /\s[-–—]\s|:\s/.exec(head); [name, desc] = cut ? [head.slice(0, cut.index), head.slice(cut.index + cut[0].length)] : [head, '']; }
    desc = desc.replace(/^[\s:–—-]+/, '').trim();
    if (!name || name.length > 60) return null;
    out.push({ name: `${name.replace(/[:.]$/, '')}${marks ? ` ${marks[1].trim().replace(/\s+/g, ' ')}` : ''}`, desc, price: (m[2] ?? m[3] ?? '').trim() });
  }
  return out;
}
/** How many of `hs` (heights, in order) go in each of up to `n` columns: as many columns as there are pieces, the
 *  tallest column as short as can be, then the sum of their squares (the columns as even as can be). A column of one
 *  piece may be taller than `room`; null where no cut keeps the others within it. */
export function evenCuts(hs, n, room) {
  const m = hs.length, k = Math.min(n, m), pre = [0];
  for (const h of hs) pre.push(pre.at(-1) + h);
  // best[j][i]: the first i pieces in j columns, as [tallest, sum of squares, where the last column began].
  const best = Array.from({ length: k + 1 }, () => Array(m + 1).fill(null));
  best[0][0] = [0, 0, 0];
  for (let j = 1; j <= k; j++) for (let i = j; i <= m; i++) for (let p = j - 1; p < i; p++) {
    const b = best[j - 1][p], h = pre[i] - pre[p];
    if (!b || (h > room + 0.5 && i - p > 1)) continue;
    const c = [Math.max(b[0], h), b[1] + h * h, p], o = best[j][i];
    if (!o || c[0] < o[0] - 0.5 || (c[0] <= o[0] + 0.5 && c[1] < o[1])) best[j][i] = c;
  }
  if (!best[k][m]) return null;
  const counts = [];
  for (let j = k, i = m; j > 0; j--) { const p = best[j][i][2]; counts.unshift(i - p); i = p; }
  return counts;
}
/** An unknown block's name as the model wrote it ("::: Member Attendance": "Member Attendance"), or '' for one of a
 *  word that names no heading ("::: RSVP" kept as "RSVP"). */
export function unknownLabel(b) {
  // ("::: Text", "::: Body": the words alone, the 4B's brochure, 2026-11-07; it was headed "Text".)
  if (!b.title && /^(text|body|content|contents?|paragraphs?|copy|prose|main|blurb|words|para)$/i.test(b.name ?? '')) return '';
  // (An acronym kept as one: "::: RSVP" was headed "Rsvp", 2026-11-07.)
  const ACRONYM = { rsvp: 'RSVP', faq: 'FAQ', faqs: 'FAQs', bbq: 'BBQ', diy: 'DIY', qa: 'Q&A', 'q-a': 'Q&A', tldr: 'TL;DR', ps: 'P.S.' };
  if (!b.title && ACRONYM[String(b.name ?? '').toLowerCase()]) return ACRONYM[String(b.name).toLowerCase()];
  const words = [b.name, b.title].filter(Boolean).join(' ').replace(/[:|]+/g, ' ').trim();
  return /[a-z]/i.test(words) && words.length <= 40 ? (words[0].toUpperCase() + words.slice(1)).replace(/\s+/g, ' ') : '';
}
// Blocks with content of their own (not a picture, a break or the contents).
const TAKES = new Set(['stats', 'chart', 'callout', 'quote', 'fields', 'signature', 'action', 'panel', 'sidebar', 'bottom', 'caption', 'timeline', 'group', 'centre', 'columns', 'split']);
// …said of the document itself ("the card features", "the text is printed", "the name … is centred").
const DESIGN_SAID = /\b(the|this|its) (card|poster|flyer|invitation|menu|certificate|sign|design|layout|page|document|background|text|title|name|heading|contact details)\b[^.]*?\b(is|are|features?|uses?|appears?|printed|set|placed|sits?)\b/i;
const DESIGN_WORDS = /\b(layout|background|typeface|fonts?|font size|sans-serif|serif|cent(?:er|re)d|aligned|contrast|colou?r(?:ed|s)?|printed in|bold|italic|margins?|white ?space|clutter|design|palette)\b/gi;
// The note's own shorthand for what goes inside, copied as content.
const PLACEHOLDER = /^[-*]?\s*(key\s*:\s*value|value\s*\|\s*label|name,?\s*role|label\s*\|\s*value|what sits at the foot|words|title)\s*$/i;
const LEAF = new Set(['timeline', 'stats', 'chart', 'picture', 'fields', 'signature', 'contents', 'action', 'pagebreak', 'quote', 'caption', 'footer', 'header']);
// "::: name args" opens a block, ":::" alone closes the innermost; the args after the name, split at " | ".
const OPEN = /^\s*:{3,}\s*\{?\s*\.?([A-Za-z][\w-]*)\s*\}?\s*(.*?)\s*$/, CLOSE = /^\s*:{3,}\s*$/;
const PICTURE = /^\s*!\[([^\]]*)\]\(([^)]*)\)\s*$/, NOTE = /^\s*\[\^([^\]]+)\]:\s*(.*)$/, BREAK = /^\s*(\\pagebreak|\\newpage|<!--\s*page ?break\s*-->)\s*$/i;

// Lines as the bigger models wrote them, set right: a block closed on its last line ("- Until: 31 December :::"),
// an item with the block's marks before it ("::: - [ ] Pack a snack").
// A line drawn with characters ("─────", "═══", "~~~~", "* * *") is a rule.
const DRAWN_RULE = /^\s*(?:[\u2500-\u257f—–~_•·*=]\s*){3,}$/;
function tidyLines(lines) {
  lines = lines.map((l) => (DRAWN_RULE.test(l) && !/^\s*\*{3}\s*$/.test(l) && !/^\s*={3,}\s*$/.test(l) ? '---' : l));
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    const tail = /^(.*\S)\s+:{3,}\s*$/.exec(l);
    // A block's name between marks ("::: Contact Information :::", the 4B's CV, 2026-11-07; its details were printed
    // as loose text under an empty block): it opens the block, where its lines follow and a close ends them.
    if (tail && /^\s*:{3,}\s*[A-Za-z][\w-]*(?:\s+[A-Za-z][\w'-]*){0,3}\s+:{3,}\s*$/.test(l)) {
      let e = i + 1;
      while (e < lines.length && !/^\s*:{3,}/.test(lines[e]) && !/^\s*#{1,6}\s/.test(lines[e])) e++;
      if (e > i + 1 && e < lines.length && /^\s*:{3,}\s*$/.test(lines[e]) && lines.slice(i + 1, e).some((x) => /\S/.test(x))) { out.push(tail[1]); continue; }
    }
    if (tail) { out.push(tail[1], ':::'); continue; }
    const lead = /^\s*:{3,}\s*([^A-Za-z{.\s].*)$/.exec(l);
    // A sentence after the marks ("::: What to bring is on the back", "::: The end"): text, not a block of that name.
    const said = /^\s*:{3,}\s*([A-Za-z][\w'-]*)\s+([^|]+)$/.exec(l);
    if (said && !ALIAS[said[1].toLowerCase()] && said[2].trim().split(/\s+/).length >= 2) { out.push(`${said[1]} ${said[2].trim()}`); continue; }
    out.push(lead ? lead[1] : l);
  }
  return out;
}

// A line of the note's slots left unfilled ("- <figure> | <what it counts>", "<words>"): not the document's.
const SLOTS = /^\s*(?:[-*]\s*)?(?:<[^<>]{1,60}>|[|:,\s*_–—-])*<[^<>]{1,60}>(?:<[^<>]{1,60}>|[|:,\s*_–—-])*$/;
// The skeletons' slot words, copied into the text as words ("A warm message of a few sentences, for the person it is
// to: I hope…"): taken out.
const SLOT_WORDS = () => (SLOT_WORDS.list ??= [...new Set(Object.values(SKELETONS).flatMap((k) => [...k.matchAll(/<([^<>]{4,})>/g)].map((m) => m[1])))].sort((a, b) => b.length - a.length));
const unslotWords = (l) => {
  let cut = false;
  for (const w of SLOT_WORDS()) {
    const at = l.toLowerCase().indexOf(w.toLowerCase());
    if (at < 0) continue;
    const open = l[at - 1] === '<' && l[at + w.length] === '>';
    // A short slot's words only where they are a slot (in brackets): "figure" or "title" are words too.
    if (!open && w.length < 12) continue;
    const before = l.slice(0, at - (open ? 1 : 0)), after = l.slice(at + w.length + (open ? 1 : 0));
    // Where the slot began the line, the ": " that followed it goes too.
    l = (/^\s*(?:[-*]\s+)?$/.test(before) ? before + after.replace(/^\s*[:,–—-]\s*/, '') : before + after).replace(/ {2,}/g, ' ');
    cut = true;
  }
  // The bars a slot left ("- 20% | | "), on a line a slot was taken from (a table's own are kept).
  return cut ? l.replace(/(\s*\|\s*)+$/, '').replace(/\|\s*\|/g, '|') : l;
};
// A slot the model filled but left in its brackets ("<the restaurant's food is simple, fresh…>"): its words.
// Every slot of the skeletons, to tell one left unfilled from a value filled in its brackets.
// (And the one-word slots a model writes of its own, and the header's.)
const isSlot = (v) => (isSlot.set ??= new Set([...Object.values(SKELETONS).flatMap((k) => [...k.matchAll(/<([^<>]+)>/g)].map((m) => m[1].trim().toLowerCase())), 'price', 'dish', 'title', 'name', 'label', 'number', 'figure', 'value', 'words', 'date', 'time', 'place', 'column', 'heading', 'subtitle', 'the colours named'])).has(String(v).trim().toLowerCase());
// A value the model filled but left in its brackets ("<Saturday, 6 June 2027>", "<the restaurant's food is…>", the
// 2B and 4B): its words; a slot left unfilled: nothing; a tag ("<br>"): as it is.
// (A slot filled after its own words, "<a short line: Made by Nonna Rosa>", the 4B's label: the value.)
// (Not where the "value" is the slot's own description, "<a short line: the tagline>": that is unfilled.)
const slotValue = (inner) => { const m = /^([a-z][a-z' ,]{3,60}):\s*(\S.*)$/.exec(inner.trim()); return m && SLOT_WORDS().some((w) => w.toLowerCase().startsWith(m[1].toLowerCase())) && !SLOT_WORDS().some((w) => w.toLowerCase() === inner.trim().toLowerCase()) ? m[2] : inner; };
const unslot = (l) => l.replace(/<([^<>]{2,})>/g, (m, raw, at, all, inner = slotValue(raw)) => (/^\/?[a-z][a-z0-9]*(\s[^<>]*)?$/.test(inner) && !/\s/.test(inner.trim()) ? m : isSlot(inner) ? '' : !l.slice(0, at).trim() ? inner[0].toUpperCase() + inner.slice(1) : inner)).replace(/(\S) {2,}/g, '$1 ');
// A line of the note itself copied into the document (the 4B's Christmas card carried the note's rules paragraph,
// 2026-11-07): not the document's.
// (With the marks in backticks too: "opens with a `:::` line", the 2B's meal plan, 2026-11-07.)
const NOTE_ECHO = /opens with a `?:::`? line|closes with a `?:::`? line|slots to fill from the request|copy nothing else from this note|\[placeholder\] instead|this is a printed file|the page lays it out|how to make, style, save or print|set by the page: never write|write the rest in full|never on the ::: line|Say what each part is|can have one of these( in place of points)?:/i;
function blocksIn(lines, notes) {
  // A line of = under a title (Markdown's other heading, "=================" under "# Mia's 7th Birthday") is no text.
  // (A line of slots only where they are the note's: "<Jo>", the 2B's card signed in its slot, 2026-11-07, was dropped.)
  const unfilled = (l) => [...l.matchAll(/<([^<>]{1,60})>/g)].every((m) => slotValue(m[1]) === m[1] && (isSlot(m[1]) || SLOT_WORDS().includes(m[1].trim()) || /^[a-z]/.test(m[1].trim()) && /\s/.test(m[1].trim())));
  lines = tidyLines(lines).filter((l) => !(SLOTS.test(l) && unfilled(l)) && !/^\s*={3,}\s*$/.test(l) && !NOTE_ECHO.test(l) && !/^\s*[-*]\s+\[(?:placeholder|tbd|todo|\.\.\.)\]\s*$/i.test(l)).map((l) => (/<[^<>]{2,}>/.test(l) ? unslot(l) : l)).map(unslotWords).map((l) => l.replace(/\[([a-z][a-z ]{1,24}?) placeholder\]/gi, '[$1]')).map((l) => { const m = /^(\s*(?:[-*]\s+)?)([a-z][a-z' ,]{3,60}:\s*\S.*)$/.exec(l); return m && slotValue(m[2]) !== m[2] ? m[1] + slotValue(m[2]) : l; }).filter((l, i, all) => /\S/.test(l) || /\S/.test(all[i - 1] ?? ''));
  const out = [];
  let md = [];
  const flush = () => {
    if (!md.length) return;
    for (const b of parse(md.join('\n'))) {
      // A paragraph of quoted lines is a quote.
      if (b.type === 'para' && b.lines.every((l) => /^\s*>/.test(l[0]?.t ?? ''))) {
        out.push({ type: 'quote', text: b.lines.map((l) => plain(l).replace(/^\s*>\s?/, '')).join(' ').trim(), pull: false });
      } else out.push(b);
    }
    md = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const open = OPEN.exec(line);
    if (open && !CLOSE.test(line)) {
      flush();
      // Its lines up to the matching close (blocks inside blocks counted).
      let depth = 1, j = i + 1;
      const inner = [];
      for (; j < lines.length; j++) {
        if (OPEN.exec(lines[j]) && !CLOSE.test(lines[j])) depth++;
        else if (CLOSE.test(lines[j]) && --depth === 0) break;
        inner.push(lines[j]);
      }
      const name = open[1].toLowerCase();
      let args = open[2].replace(/^\|\s*/, '').replace(/\s*\|\s*$/, '').split(/\s+\|\s+/).map((s) => s.trim()).filter(Boolean);
      const type = ALIAS[name] ?? 'unknown';
      // "::: Quote of the Month": a title over the quote, not who said it.
      if (type === 'quote' && /^of\b/i.test(args[0] ?? '')) { flush(); out.push({ type: 'heading', level: 3, runs: [{ t: `Quote ${args.shift()}` }] }); }
      // A block that only says how it should look ("::: colour palette | Pink, Gold, and White", the 4B): not content.
      if (type === 'unknown' && /^(colou?rs?|palette|theme|style|look|fonts?|design|layout)$/.test(name)) { i = j; continue; }
      // Its content written into the opener in the note's shorthand ("::: stats (- 60% | Brown Material)",
      // "::: signature (- Jane Doe, Compost Expert)", the 4B, 2026-11-07; it was lost): a line inside, the note's own
      // placeholders ("(- Key: value)") left out.
      const said = /^\((.+)\)$/.exec(open[2].trim()), pre = [];
      if (said && LEAF.has(type)) {
        args = [];
        const line = said[1].trim();
        if (!PLACEHOLDER.test(line)) pre.push(/^[-*]\s/.test(line) ? line : `- ${line}`);
      }
      // A block closed before its content, the content after the close and a close of its own after that ("::: callout
      // tip | Dress code", ":::", the words, ":::", the 4B's poster, 2026-11-07; the box was drawn empty and the words
      // under it): the content inside. Only where a stray close ends it before any other block or heading.
      if (TAKES.has(type) && !pre.length && !inner.some((l) => /\S/.test(l)) && j < lines.length) {
        let e = j + 1;
        while (e < lines.length && !CLOSE.test(lines[e]) && !OPEN.exec(lines[e]) && !/^\s*#{1,6}\s/.test(lines[e]) && e - j <= 14) e++;
        if (e < lines.length && CLOSE.test(lines[e]) && lines.slice(j + 1, e).some((l) => /\S/.test(l))) {
          out.push(block(type, name, args, lines.slice(j + 1, e), notes));
          i = e;
          continue;
        }
      }
      // A chart closed before its data, its table after the close (the 4B on localhost, 2026-11-07: "::: chart bar |
      // Monthly Sales Trend (Q3) |", ":::", the table, ":::"; an empty chart was drawn): the table is its data.
      if (type === 'chart' && !pre.length && !inner.some((l) => /\S/.test(l))) {
        let k = j + 1;
        while (k < lines.length && !lines[k].trim()) k++;
        let e = k;
        while (e < lines.length && /^\s*\|/.test(lines[e])) e++;
        if (e - k >= 3) { out.push(block(type, name, args, lines.slice(k, e), notes)); i = e - 1; continue; }
      }
      // A block that holds no blocks (tiles, a chart, fields, a picture, a button…) ends at the next block or heading
      // where its close was left out (the 0.8B's chart swallowed the rest of its deck; the 4B nested a caption in a
      // picture in a split, none closed).
      if (LEAF.has(type)) {
        const stop = inner.findIndex((l) => (OPEN.exec(l) && !CLOSE.test(l)) || /^\s*#{1,6}\s/.test(l));
        if (stop >= 0) {
          out.push(block(type, name, args, [...pre, ...inner.slice(0, stop)], notes));
          i += stop;
          continue;
        }
      }
      out.push(block(type, name, args, [...pre, ...inner], notes));
      i = j;
      continue;
    }
    if (CLOSE.test(line)) continue;
    const pic = PICTURE.exec(line), note = NOTE.exec(line);
    if (pic) { flush(); out.push({ type: 'picture', about: pic[2] || pic[1], caption: pic[1], shape: 'wide' }); continue; }
    if (note) { notes.push({ id: note[1], text: note[2] }); continue; }
    if (BREAK.test(line)) { flush(); out.push({ type: 'pagebreak' }); continue; }
    // Notes on how it should look, written as lines of the document ("Background: Soft snowy white…", "Paper:
    // 5.5x7.5 inches", the 4B's Christmas card): not its words.
    // (As list items too, bold or not: "- Color Palette: Gold, deep red…", "- Font Style: Serif headers…" on the 4B's
    // last slide, 2026-11-07.)
    const styleLine = /^\s*([-*•]\s+)?(?:\*\*)?(background|paper|page size|paper size|fonts?|font size|font styles?|typefaces?|typography|colou?r palette|colou?r scheme|palette|layout|border|margins?|columns?|orientation|alignment|visual style|design style|header|footer)(?:\*\*)?\s*:(?:\*\*)?\s*(\S.*)$/i.exec(line);
    // (A list item only where its words are about the design: "- Background: ten years in nursing" is a CV's. A
    // "Header:" or "Footer:" line only so too: "Header: Minimalist, dark grey", the 4B's CV, 2026-11-07.)
    if (styleLine && /^(header|footer)$/i.test(styleLine[2]) && !/\b(minimal\w*|grey|gray|colou?rs?|fonts?|placeholder|logo|banner|style|design|dark|light|bold|thin|line|border|page numbers?|contact details)\b/i.test(styleLine[3])) { /* a line of the document's own */ }
    else if (styleLine && (!styleLine[1] || /\b(colou?rs?|fonts?|serif|sans|pattern|border|columns?|gradient|texture|palette|pastel|gold|navy|cream|white|black|layout|style|decorative|geometric|headers?|body text|margins?|spacing|design|1920s|minimal|bold|italic)\b/i.test(styleLine[3]))) continue;
    // A page size recommended in a sentence ("A page size of A4 is recommended for this chart", the 2B's).
    if (/\b(?:page|paper) size\b[^.]{0,40}\b(?:is |are )?(?:recommended|suggested|best|ideal|works best)\b|\b(?:recommend|suggest)(?:ed)? (?:an? )?(?:A[3-6]|letter)\b[^.]{0,20}\b(?:page|paper|size)\b/i.test(line) && line.length < 220) continue;
    // "Type: Standard Cover Letter", "Size: 11pt": what kind and size it is, as notes under a cover letter.
    if (/^\s*type\s*:\s*.*\b(letter|document|design|layout|template|poster|card|flyer|cv|resume|report)\b/i.test(line) || /^\s*(?:font\s+)?size\s*:\s*\d+(?:\.\d+)?\s*(?:pt|px|points?)\b/i.test(line)) continue;
    // The note's description of a look echoed ("outdoor: camping, hiking, yoga", the 4B's yoga flyer, 2026-11-07).
    const echo = /^\s*(outdoors?|garden|kitchen|party|festive|winter|autumn|art ?deco|elegant|modern|ocean|plain)\s*:\s*([a-z][\w ]{0,20}(?:,\s*[a-z][\w ]{0,20}){1,6})\s*$/i.exec(line);
    if (echo && /\b(camping|hiking|spring|flowers|food|birthdays|children|weddings|formal|1920s|galas|jazz|christmas|snow|harvest|halloween|beach|sea|business)\b/i.test(echo[2])) continue;
    // A heading over notes on the design ("Design Notes"), as the 4B wrote under its name tags.
    if (/^\s*(?:#+\s*)?\**(design|layout|style|formatting) notes?\**\s*:?\s*$/i.test(line)) continue;
    const styled = /^\s*(text|accent|primary|secondary|headings?|title|colou?rs?|theme|style|look|page)(?: colou?r)?\s*:\s*(.+)$/i.exec(line);
    if (styled && colourAsks(`in ${styled[2]}`).main.length) continue;
    // ("Colors: Black text on White background": the colours it is in, black and white too.)
    if (/^\s*colou?rs?\s*:\s*.*\b(black|white|grey|gray|text|background|on)\b/i.test(line) && line.length < 90) continue;
      // A footnote's mark as the page shows it ("[1]").
    md.push(line.replace(/\[\^(\w+)\](?!:)/g, '[$1]'));
  }
  flush();
  // A chart with nothing in it isn't drawn (its axes at 0 were); tiles in two blocks one after the other are one row
  // (the 4B wrote a stats block a figure).
  const kept = [];
  for (const b of out) {
    if (b.type === 'chart' && !b.rows?.length) continue;
    // A paragraph describing how the document looks ("The card features a clean, professional layout… printed in
    // white using a crisp, sans-serif typeface…", the 4B's business card): not its words.
    if (b.type === 'para' && (plain(b.lines.flat()).match(DESIGN_WORDS) ?? []).length >= 3 && DESIGN_SAID.test(plain(b.lines.flat()))) continue;
    // Tiles whose figure or words are only a placeholder ("01 act | [placeholder]") say nothing.
    if (b.type === 'stats') b.tiles = b.tiles.filter((x) => !/^\s*\[[^\]]*\]\s*$/.test(x.value) && !/^\s*\[[^\]]*\]\s*$/.test(x.label));
    if (b.type === 'stats' && !b.tiles.length) continue;
    // A box with a title and nothing in it ("::: callout tip | Chef's Note", closed at once) isn't drawn.
    if (b.type === 'callout' && !b.blocks?.length) continue;
    const last = kept.at(-1);
    if (b.type === 'stats' && last?.type === 'stats' && last.tiles.length + b.tiles.length <= 4) { last.tiles.push(...b.tiles); continue; }
    // Signatures one after the other side by side (the 4B's certificate wrote a block a person; they stacked).
    if (b.type === 'signature' && last?.type === 'signature' && last.people.length + b.people.length <= 3) { last.people.push(...b.people); continue; }
    kept.push(b);
  }
  return kept;
}

// Which way a change went, and whether that's good: "▲ 615", "+18.8%" up; "▼ 3.4 pts", "−0.2" down; "(good)" or
// "(bad)" after it says so where down is good (churn, costs); otherwise up is good.
export function changeOf(text) {
  const t = String(text ?? '').trim();
  const dir = /^(▲|\+|↑|up\b)/i.test(t) ? 'up' : /^(▼|−|–|-(?=\s?\d)|↓|down\b)/i.test(t) ? 'down' : null;
  const verdict = /\((good|better)\)/i.test(t) ? 'good' : /\((bad|worse)\)/i.test(t) ? 'bad' : dir === 'up' ? 'good' : dir === 'down' ? 'bad' : null;
  // The sign written as a symbol of its own ("▲ 615", "+ 615", which the page draws as a triangle) left out.
  return { dir, verdict, text: t.replace(/^(▲|▼|↑|↓)\s*/, '').replace(/^[+\-–−]\s+/, '').replace(/\s*\((good|better|bad|worse)\)\s*/i, ' ').trim() };
}
const GOOD = '2E7D32', BAD = 'C62828', WARN = 'B26A00';
/** A table cell's tone where its column says how things stand (status, severity, priority): good, warn, bad or null. */
export function statusTone(text) {
  // An emoji or mark before the words ("⚠️ Below Target") aside.
  const t = String(text ?? '').trim().toLowerCase().replace(/^[^\p{L}\p{N}]+/u, '');
  // Against a target or a budget (the 4B's "Below Target", "Missed Target").
  if (/^(above|ahead of|over|exceeded|beat|met|hit|on) (the )?(target|plan|goal)\b|^(under|within|on) budget\b/.test(t)) return 'good';
  if (/^(missed|failed) (the )?(target|plan|goal)\b|^over budget\b/.test(t)) return 'bad';
  if (/^(below|under|short of|behind) (the )?(target|plan|goal)\b/.test(t)) return 'warn';
  if (/^(on track|done|complete(d)?|yes|low|good|pass(ed)?|ok|green|active|approved|resolved|met|ahead|healthy)$/.test(t)) return 'good';
  if (/^(at risk|medium|in progress|pending|amber|partial|review|waiting|moderate|watch|due)$/.test(t)) return 'warn';
  if (/^(off track|critical|high|blocked|overdue|no|bad|fail(ed)?|red|late|rejected|severe|missed|behind)$/.test(t)) return 'bad';
  return null;
}
export const STATUS_HEAD = /^(status|severity|priority|rag|state|health|result|risk(?: level)?|progress|outcome|on track\??)\b/i;
export const CHANGE_HEAD = /(change|delta|\bvs\.?\b|growth|variance|diff|trend|yoy|mom|qoq|movement)/i;
export const TOTAL_ROW = /^(total|totals|grand total|sum|overall|net|all)\b/i;
export const TONE = { good: GOOD, warn: WARN, bad: BAD };

// A date as a day number (days since 1970), in `year` unless it names its own, a year on where it falls well before the
// one before it (a roadmap's Nov, Dec, then Jan): { day, year }, or null.
const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];
function dayOf(text, year, prev) {
  const s = String(text ?? '').toLowerCase().trim();
  let y = year, m = null, d = 1;
  const iso = /(\d{4})-(\d{1,2})-(\d{1,2})/.exec(s);
  if (iso) [y, m, d] = [Number(iso[1]), Number(iso[2]) - 1, Number(iso[3])];
  else {
    const md = /([a-z]{3,})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b/.exec(s) ?? null, dm = /(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3,})/.exec(s);
    const mon = (w) => MONTHS.indexOf(w.slice(0, 3));
    if (md && mon(md[1]) >= 0) [m, d] = [mon(md[1]), Number(md[2])];
    else if (dm && mon(dm[2]) >= 0) [m, d] = [mon(dm[2]), Number(dm[1])];
    else { const only = /\b([a-z]{3,})\b/.exec(s); if (only && mon(only[1]) >= 0) m = mon(only[1]); }
    const named = /\b((?:19|20)\d{2})\b/.exec(s);
    if (named) y = Number(named[1]);
  }
  if (m === null) return null;
  let day = Date.UTC(y, m, d) / 864e5;
  if (prev !== null && day < prev - 120 && !/\b(19|20)\d{2}\b/.test(s)) { y++; day = Date.UTC(y, m, d) / 864e5; }
  return { day, year: y };
}

/** A stat tile from a line however it was written: "42% | Growth", "Growth | 42%", "Growth: 42%", "Total: 12,500 |
 *  2023: 11,200" (the rest after the bar kept with the label), "43% of breaches involve phishing". */
export function tileOf(s) {
  const digit = /\d/;
  // The note's keys as parts of their own ("Value | 84% | Label: Target Achievement", the 4B on localhost).
  s = String(s).replace(/(^\s*|\|\s*)(value|label)\s*\|\s*/gi, '$1$2: ');
  // A third part is the change ("A$4.56M | Revenue | ▲ A$0.16M vs target").
  const parts = String(s).split(/\s*\|\s*/);
  if (parts.length >= 3 && !/^\s*(value|label)\s*:/i.test(parts[0])) { const head = tileOf(parts.slice(0, 2).join(' | ')); return { ...head, change: parts.slice(2).join(' | ').trim() }; }
  // The note's own words as keys ("Value: 3 Days | Label: Festival Duration", as the 4B wrote them).
  const vl = /^\s*value\s*:\s*(.+?)\s*\|\s*label\s*:\s*(.+)$/i.exec(String(s)), lv = /^\s*label\s*:\s*(.+?)\s*\|\s*value\s*:\s*(.+)$/i.exec(String(s));
  if (vl) return { value: vl[1].trim(), label: vl[2].trim() };
  if (lv) return { value: lv[2].trim(), label: lv[1].trim() };
  const [a, ...rest] = String(s).split(/\s*\|\s*/), b = rest.join(' · ');
  const kv = /^(.{1,60}?):\s+(.+)$/.exec(a);
  if (kv && digit.test(kv[2]) && !digit.test(kv[1])) return { value: kv[2].trim(), label: b ? `${kv[1].trim()} (${b})` : kv[1].trim() };
  if (rest.length) return !digit.test(a) && digit.test(b) ? { value: b, label: a } : { value: a, label: b };
  // A figure and what it counts in one ("24-hour delivery window for all domestic locations" was all figure, 2026-11-07).
  const lead = /^([£$€¥]?\s?[\d.,]+(?:[-–](?:hours?|days?|weeks?|months?|years?|minutes?|seconds?|steps?|stars?|points?|pages?|person|seats?))?\s*(?:%|[kKmMbB]n?\b|x\b|\+)?)\s+(.+)$/i.exec(a);
  if (lead) return { value: lead[1].trim(), label: lead[2].trim() };
  if (kv) return { value: kv[2].trim(), label: kv[1].trim() };
  // A sentence with a figure in it ("Earth has about 71% of its surface covered by water", the 4B's tile): the figure
  // large, the sentence under it.
  const fig = a.length > 18 && /([£$€]?\d[\d,.]*(?:\s*(?:to|-|–)\s*\d[\d,.]*)?\s*(?:%|percent\b|days?\b|hours?\b|years?\b|months?\b|weeks?\b|minutes?\b|km\b|kg\b|°[CF]|million\b|billion\b|thousand\b)?)/i.exec(a);
  if (fig && /\d/.test(fig[1])) return { value: fig[1].trim(), label: a };
  return { value: a, label: '' };
}
// A list's items as plain lines.
const items = (lines) => lines.map((l) => /^\s*(?:[-*+•]|\d+[.)])\s+(.*)$/.exec(l)?.[1] ?? null).filter((s) => s !== null && s.trim()).map((s) => inl(s));
const inl = (s) => clean(String(s ?? '').replace(/\*\*(.+?)\*\*/g, '$1').replace(/__(.+?)__/g, '$1').replace(/(?<![\w*])\*(?!\s)(.+?)\*(?!\w)/g, '$1').replace(/`([^`]*)`/g, '$1').replace(/\[\^([^\]]+)\]/g, '[$1]'));

function block(type, name, args, inner, notes) {
  const kids = () => blocksIn(inner, notes);
  switch (type) {
    case 'stats':
      return { type, tiles: items(inner).map(tileOf) };
    case 'chart': {
      const table = parse(inner.join('\n')).find((b) => b.type === 'table');
      // A table, or "label | value" (or "label: value") lines, a "Title: …" line naming it.
      const titled = inner.map((l) => /^\s*title\s*:\s*(.+)$/i.exec(l)?.[1]).find(Boolean);
      if (titled && !args.slice(1).length && !(args[0] && !/^(pie|donut|line|bar|column)s?$/i.test(args[0]))) args.push(inl(titled));
      let rows = table ? table.rows.map((r) => r.map((c) => inl(plain(c)))) : inner.filter((l) => !/^\s*title\s*:/i.test(l)).map((l) => /^\s*(?:[-*]\s+)?(.+?)\s*[|:]\s*([^|:]+?)\s*$/.exec(l)).filter(Boolean).map((m) => [inl(m[1]), inl(m[2])]);
      // A column of changes beside the figures ("Variance", "vs Target": the 4B on localhost) isn't a series of its own.
      let head = table ? table.head.map((c) => inl(plain(c))) : [];
      const changes = head.map((h, k) => k > 0 && CHANGE_HEAD.test(h));
      if (changes.some(Boolean) && head.some((h, k) => k > 0 && !changes[k])) { head = head.filter((_, k) => !changes[k]); rows = rows.map((r) => r.filter((_, k) => !changes[k])); }
      // A chart of things that aren't numbers ("Water | Yes"): its table, not empty bars.
      const numbers = rows.filter((r) => /\d/.test(r[1] ?? '') && Number.isFinite(Number(String(r[1]).replace(/[^\d.\-]/g, '')))).length;
      if (numbers < 2 && rows.length) return { type: 'table', head: (table ? head : ['Item', '']).map((t) => [{ t }]), rows: rows.map((r) => r.map((t) => [{ t: String(t ?? '') }])) };
      return { type, kind: /stack/i.test(args[0] ?? '') ? 'stacked' : /pie|donut|line|bar|column/i.exec(args[0] ?? '')?.[0].toLowerCase().replace('column', 'bar').replace('donut', 'pie') ?? 'bar', title: args.find((a, k) => k > 0 || !/^(pie|donut|line|bar|column|stacked(?: bars?)?)s?$/i.test(a)) ?? '', head, rows };
    }
    case 'callout': return { type, tone: ['note', 'tip', 'warning', 'info', 'important', 'caution'].includes(name) ? name : (args[0] ?? '').toLowerCase().split(/\s/)[0] || 'note', title: args.find((a) => !/^(note|tip|warning|info|important|caution)$/i.test(a)) ?? '', blocks: kids() };
    case 'columns': return { type, n: Math.max(2, Math.min(4, parseInt(args[0], 10) || 2)), blocks: kids() };
    case 'sidebar': case 'centre': case 'cover': case 'footer': case 'header': return { type, title: args[0] ?? '', blocks: kids() };
    case 'picture': {
      // Its shape, how much of the width it takes, and which side it sits on, in any order before the first " | ".
      const words = (args[0] ?? '').toLowerCase().split(/\s+/);
      const known = words.every((w) => /^(wide|tall|square|full|small|banner|icon|quarter|third|half|whole|left|right|centre|center)$/.test(w));
      const hints = known ? (args.shift(), words) : [];
      return { type, shape: hints.find((w) => /^(wide|tall|square|full|banner|small)$/.test(w)) ?? 'wide', size: hints.find((w) => /^(icon|quarter|third|half|whole)$/.test(w)) ?? null, side: hints.find((w) => /^(left|right|centre|center)$/.test(w))?.replace('center', 'centre') ?? null, about: args[0] ?? inl(inner.join(' ')), caption: args[1] ?? '' };
    }
    case 'fields': {
      // "- Key: Gluten-free / - Value: Clearly marked" (the note's words as keys): one field. Lines without a bullet
      // ("Email: [placeholder]", the 4B's CV) where none has one.
      const bare = !items(inner).length ? inner.filter((l) => /^\s*[^:\s][^:]{0,39}:\s*\S/.test(l)).map((l) => inl(l.trim())) : [];
      const list = bare.length ? bare : items(inner), fields = [];
      // (Words, not details: "::: contact" over a sentence, the 4B's price list, 2026-11-07, was dropped.)
      if (!list.length && inner.some((l) => /\S/.test(l))) return { type: 'group', blocks: kids() };
      for (let k = 0; k < list.length; k++) {
        const key = /^key\s*:\s*(.+)$/i.exec(list[k]), value = /^value\s*:\s*(.+)$/i.exec(list[k + 1] ?? '');
        if (key && value) { fields.push([key[1].trim(), value[1].trim()]); k++; continue; }
        // "- Key: Automated lead scoring" with no value: the words alone.
        if (key) { fields.push(['', key[1].trim()]); continue; }
        // (A time's colon isn't a key's: "14 March, 10:00 AM to 2:00 PM", the 4B, split as "14 March, 10" and "00 AM".)
        const m = /^([^:]{1,40}):\s*(.*)$/.exec(list[k]);
        fields.push(m && !(/\d$/.test(m[1]) && /^\d/.test(m[2])) ? [m[1].trim(), m[2].trim()] : ['', list[k]]);
      }
      // A field whose value is the items under it ("- What we're selling:" over "  - Cupcakes", the 4B's bake sale):
      // them, in a line. Only those indented under it ("- All items are sold as-is" after them was taken in too).
      const nested = bare.length ? [] : inner.filter((l) => /^\s*(?:[-*+•]|\d+[.)])\s+\S/.test(l)).map((l) => /^\s{2,}|^\t/.test(l));
      const under = (e) => nested.length !== list.length || nested[e];
      for (let k = 0; k < fields.length; k++) {
        if (!fields[k][0] || fields[k][1]) continue;
        let e = k + 1;
        while (e < fields.length && !fields[e][0] && under(e)) e++;
        if (e > k + 1) { fields[k][1] = fields.slice(k + 1, e).map(([, v]) => v).join(', '); fields.splice(k + 1, e - k - 1); }
      }
      // A field with nothing in it ("Web: (none)", the 2B's business card) isn't one.
      return { type, fields: fields.filter(([k, v]) => !(k && /^\(?\s*(none|n\/?a|not given|not provided|-+|—)\s*\)?\.?$/i.test(v.trim()))) };
    }
    case 'signature': {
      // "- Name: Sarah & James" then "- Role: The Couple" (the note's words as keys): one person, "Sarah & James, The Couple".
      const people = [];
      for (const l of items(inner).length ? items(inner) : inner.map((x) => inl(x)).filter(Boolean)) {
        const m = /^(name|role|title|position)\s*:\s*(.+)$/i.exec(l);
        if (m && /^(role|title|position)$/i.test(m[1]) && people.length) people[people.length - 1] += `, ${m[2]}`;
        else people.push(m ? m[2] : l);
      }
      return { type, people: (people.length ? people : args.length ? args : ['Signature']).map((x) => String(x).replace(/^\s*[-*–—]\s*/, '')) };
    }
    case 'contents': return { type, title: args[0] ?? 'Contents' };
    case 'action': {
      // The note's own words copied before the button's ("button words: Book now", "Button: Apply", "[Apply Now]",
      // "- Action: …"), as the 2B and 4B wrote them: the button's words alone.
      const bare = (x) => inl(String(x ?? '').replace(/^\s*[-*]\s+/, '').replace(/^(?:button(?:\s+words|\s+text)?|action|cta|label)\s*:?\s*/i, '').replace(/^\[(.+)\]$/, '$1'));
      if (/^button(\s+words)?$|^words$/i.test(args[0] ?? '')) args.shift();
      const lines = inner.map(bare).filter(Boolean), text = args.map(bare).filter(Boolean).join(' — ') || lines[0] || 'Find out more';
      return { type, text, more: args.length && lines.length ? lines.join(' ') : lines.slice(1).join(' ') };
    }
    case 'pagebreak': return { type };
    case 'caption': return { type, text: inl([args.join(' — '), ...inner].join(' ').trim()) };
    case 'timeline': {
      // "- Board decision | Nov 20" (a milestone), "- Fit-out | Jan 11 to Mar 5" (a span); "**…**" or "(key)" marks
      // the one that matters. Years roll on where the months go back (Nov, Dec, Jan).
      const raw = inner.map((l) => /^\s*[-*]\s+(.+)$/.exec(l)?.[1]).filter(Boolean), out = [];
      let prev = null, year = Number(/\b(19|20)\d{2}\b/.exec(inner.join(' '))?.[0]) || 2001;
      for (const line of raw) {
        const [labelRaw, whenRaw = ''] = line.split(/\s*\|\s*/);
        const key = /\*\*.+\*\*|\((key|important|critical)\)/i.test(labelRaw);
        const label = inl(labelRaw.replace(/\((key|important|critical)\)/i, '')), when = inl(whenRaw);
        const parts = when.split(/\s+(?:to|until|till|through|–|—|-)\s+|\s*[–—]\s*/).slice(0, 2);
        const days = [];
        for (const p of parts) {
          const d = dayOf(p, year, prev);
          if (d) { days.push(d.day); year = d.year; prev = d.day; }
        }
        if (days.length) out.push({ label, when, key, start: days[0], end: days[1] ?? null });
      }
      return { type, title: args[0] ?? '', items: out };
    }
    case 'split': {
      const side = /^(left|right)\b/i.exec(args[0] ?? '')?.[1].toLowerCase() ?? 'left';
      if (/^(left|right)\b/i.test(args[0] ?? '')) args.shift();
      return { type, side, about: args[0] ?? '', blocks: kids() };
    }
    case 'panel': return { type, colour: args[0] ?? '', blocks: kids() };
    case 'bottom': return { type, blocks: kids() };
    case 'group': return { type, blocks: kids() };
    case 'quote': {
      // The words on the opening line, the block empty ("::: quote | \"Beauty is…\" | Walter Crane", as the 4B wrote
      // them): the first quoted part is the quote, the rest who said it.
      let text = inl(inner.join(' ').replace(/^\s*>\s?/gm, '')), by = args[0] ?? '';
      if (!text && args.length) { text = args[0]; by = args[1] ?? ''; }
      // The words on the opener in quote marks and who said it inside ("::: quote | \"Jazz is…\"", ":::",
      // "- Louis Armstrong", ":::", the 4B): that way round.
      else if (/^\s*["“]/.test(args[0] ?? '') && /^\s*[-—–]/.test(inner.find((l) => l.trim()) ?? '') && inner.filter((l) => l.trim()).length === 1) { by = text; text = args[0]; }
      // Who said it after the closing mark, inside the words ("\"Most people buy coffee…\" - Coffee Industry Report").
      const said = /^\s*["“](.+?)["”]\s*(?:[-—–]+\s*)?([A-Z][^"“”]{2,60})$/.exec(text);
      if (said && !by) { text = said[1]; by = said[2]; }
      text = text.replace(/^["“”']+|["“”']+$/g, '').trim();
      return { type: 'quote', pull: true, text, by: by.replace(/^[-—–\s]+/, '') };
    }
    default: return { type: 'unknown', name, title: args[0] ?? '', blocks: kids() };
  }
}

/**
 * A reply in the schema: { meta (the front matter's keys), title, subtitle, blocks, notes (footnotes) }. A reply with
 * no front matter and no ::: blocks is still read (as plain Markdown).
 */
export function parseDoc(text) {
  const { meta, body } = front(text);
  const notes = [];
  const blocks = blocksIn(body.split('\n'), notes);
  let title = inl(meta.title ?? ''), subtitle = inl(meta.subtitle ?? '');
  // An opening # heading is the title, and a short paragraph straight after it the subtitle.
  const first = blocks.findIndex((b) => b.type !== 'cover');
  if (blocks[first]?.type === 'heading' && blocks[first].level === 1) {
    if (!title) title = inl(plain(blocks[first].runs));
    blocks.splice(first, 1);
    const next = blocks[first];
    if (!subtitle && next?.type === 'para' && next.lines.length <= 2 && plain(next.lines.flat()).length < 140) {
      subtitle = inl(next.lines.map(plain).join(' '));
      blocks.splice(first, 1);
    } else if (!subtitle && next?.type === 'heading' && next.level === 1 && plain(next.runs).length < 90) {
      // A second # straight after it ("# Priya & Tom", "# Save the Date for their Wedding", the 4B): the line under it.
      subtitle = inl(plain(next.runs));
      blocks.splice(first, 1);
    }
  }
  // A title set on a panel or beside a picture (a poster's "DEC 13" on its red panel), or under a line above it (an
  // address over a poster's headline): found there, and left there (drawn where it is, not again at the top).
  let inBlock = false;
  if (!title) {
    const find = (bs) => { for (const b of bs) { if (b.type === 'heading' && b.level === 1) return b; const f = b.blocks && find(b.blocks); if (f) return f; } return null; };
    const h = find(blocks);
    if (h) { title = inl(plain(h.runs)); inBlock = true; }
  }
  // A sign-up sheet or register: its table given blank rows to write in (it had one, or none).
  if (/sign[- ]?up|register|attendance|roster|roll call|sign[- ]in/i.test(`${meta.type ?? ''} ${title}`)) {
    const filled = (r) => r.some((x) => plain(x).trim() && !/^\s*\[[^\]]*\]\s*$/.test(plain(x)));
    for (const b of blocks) if (b.type === 'table' && b.head.length && b.rows.filter(filled).length < 3) {
      // A header cell that lists several columns ("Event Entry, Distance Choice, Registration Fee"): them, each a column.
      b.head = b.head.flatMap((h) => (plain(h).split(/\s*,\s*|\s+and\s+/).length >= 3 ? plain(h).split(/\s*,\s*|\s+and\s+/).filter(Boolean).map((x) => [{ t: x }]) : [h]));
      b.rows = b.rows.filter(filled);
      while (b.rows.length < 15) b.rows.push(b.head.map(() => [{ t: '' }]));
    }
  }
  // A rule left at the end, before only what sits at the foot (a second header cut away left its ---).
  for (let k = blocks.length - 1; k >= 0 && (blocks[k].type === 'bottom' || blocks[k].type === 'rule'); k--) if (blocks[k].type === 'rule') blocks.splice(k, 1);
  // Details: a name that is the title again ("Name: Tom Reid" under "# Tom Reid") isn't one, and a placeholder says
  // what goes there ("Email: [placeholder]": "[email]").
  for (const b of blocks) if (b.type === 'fields') {
    b.fields = b.fields.filter(([k, v]) => !(/^(full )?name$/i.test(k) && title && v.trim().toLowerCase() === String(title).trim().toLowerCase()));
    for (const f of b.fields) if (f[0] && f[0].length <= 20 && /^\[\s*(placeholder|\.\.\.|…)\s*\]$/i.test(f[1].trim())) f[1] = `[${f[0].toLowerCase()}]`;
  }
  // A certificate's recipient isn't one of its signatories ("Mia Lopez, Player of the Season" on a signature line, the
  // 2B's, 2026-11-07).
  if (/\b(certificate|award|diploma)\b/i.test(meta.type ?? '')) {
    const h = blocks.find((b) => b.type === 'heading'), who = h ? plain(h.runs).trim().toLowerCase() : '';
    if (who && who.split(/\s+/).length <= 4) for (const b of blocks) if (b.type === 'signature') b.people = b.people.filter((p) => !String(p).toLowerCase().startsWith(who));
  }
  // A CV's or a letter's contact details written at its end: under the name, where they go.
  if (/\b(cv|resume|résumé|letter)\b/i.test(meta.type ?? '')) {
    const k = blocks.findIndex((b) => b.type === 'fields' && b.fields.length && b.fields.every(([key]) => /^(e-?mail|phone|mobile|tel(ephone)?|address|location|city|website|web|portfolio|linkedin|github)$/i.test(key)));
    if (k > 0 && blocks.slice(k + 1).every((b) => b.type === 'fields' || b.type === 'signature')) blocks.unshift(...blocks.splice(k, 1));
  }
  return { meta, title, subtitle, blocks, notes, inBlock };
}

/** Whether a reply is written in the schema (front matter with its keys, or a ::: block). */
export const isSchema = (text) => /^\s*:{3,}\s*\w/m.test(String(text ?? '')) || Object.keys(front(text).meta).some((k) => KEYS.has(k));
/** A rewrite that lost its header ("---" alone over its title: the 4B's deck after "add a slide about choosing a good
 *  book", 2026-11-07, was laid out as plain Markdown, and "remove the last slide" and "make the text bigger" then did
 *  nothing): the header of the document it rewrites (`was`), over its words. */
export function withHeaderOf(text, was) {
  const t = String(text ?? '');
  const own = front(t).meta, old = front(was).meta;
  // (A look that isn't one, "look: calm, serene, soft" for "make it calmer": the look before.)
  const known = (l) => LOOK_NAMES.includes(String(l ?? '').toLowerCase().replace(/\s*\(.*?\)\s*/g, ' ').trim().replace(/[\s_-]+/g, ''));
  if (Object.keys(own).some((k) => KEYS.has(k))) return own.look && !known(own.look) && known(old.look) ? t.replace(/^(\s*look\s*:).*$/m, `$1 ${old.look}`) : t;
  if (!Object.keys(old).some((k) => KEYS.has(k)) || !/^\s*(?:---[ \t]*\n\s*)?#\s/.test(t)) return t;
  return `---\n${Object.entries(old).map(([k, v]) => `${k}: ${v}`).join('\n')}\n---\n${t.replace(/^\s*---[ \t]*\n/, '')}`;
}

// A change to a document as part of a new request for it (the 0.8B's documents package learnt only new documents,
// 2026-11-08): the first request, then each change as something it must also have ("can you add that there will be a
// raffle too" -> "there will be a raffle too"). Given as paragraphs after the request, three changes asked three times
// each were made 4 of 9 times in the real page; so, 7 of 9.
const asChange = (q) => String(q ?? '').trim().replace(/[.?!\s]+$/, '').replace(/^(?:(?:can|could|would|will) you\s+)?(?:please\s+)?(?:also\s+)?(?:add|include|put in|mention|say|write in)\s+(?:that\s+)?/i, '');
/** The request for a document written afresh with its changes (`asks`: the user's messages from its first request). */
export const freshRequest = (asks) => `${String(asks[0] ?? '').trim().replace(/[.?!\s]*$/, '.')} It must also include: ${asks.slice(1).map(asChange).join('; ')}.`;

// How a document looks, in its header (not what it is or says): kept through a change to its words.
const STYLE_KEYS = new Set(['page', 'look', 'style', 'theme', 'colours', 'colors', 'colour', 'color', 'background', 'backdrop', 'text', 'font', 'align', 'columns', 'banner', 'numbers', 'justify', 'size', 'orientation', 'pictures', 'fit', 'arrange']);
/** A document written afresh for a change to its words (the 0.8B's documents package, asked for it as a new request,
 *  2026-11-08: a bake sale's flyer came back in the kitchen look, not its party one): its own header and words, with the
 *  look of the one it replaces (`was`: its look, colours, page and the like), which nobody asked to change. */
export function withStyleOf(text, was) {
  const t = String(text ?? ''), old = front(was).meta;
  const keep = Object.entries(old).filter(([k]) => STYLE_KEYS.has(k));
  if (!keep.length || !isSchema(t)) return t;
  const { meta, body } = front(t);
  const merged = { ...Object.fromEntries(Object.entries(meta).filter(([k]) => !STYLE_KEYS.has(k))), ...Object.fromEntries(keep) };
  return `---\n${Object.entries(merged).map(([k, v]) => `${k}: ${v}`).join('\n')}\n---\n${body.replace(/^\s*\n/, '')}`;
}

// --- Laying out ---

// (A0 to A2 for posters: "make it A1 portrait" for a research poster set it portrait on A3, 2026-11-07.)
const PAGES = { a4: [595.28, 841.89], a5: [419.53, 595.28], a6: [297.64, 419.53], a3: [841.89, 1190.55], a2: [1190.55, 1683.78], a1: [1683.78, 2383.94], a0: [2383.94, 3370.39], letter: [612, 792], legal: [612, 1008], square: [595.28, 595.28], 'business card': [255.12, 155.91], postcard: [419.53, 297.64], dl: [283.46, 595.28] };
function pageSize(meta, doc = null) {
  // A card or an invitation is A5 unless a page is named (as the forms make them).
  // A business card is one (85 by 55 mm; it came out on A4).
  // A ticket is a long card (A6, landscape), a business card one (85 by 55 mm; it came out on A4). (Not a service or
  // support ticket: a repair shop's job sheet was set on a postcard, 2026-11-07.)
  // A certificate is landscape, as certificates are (the form's always was; the schema's was portrait, 2026-11-07),
  // where it is one: a few lines, no tables, tiles or columns (a membership "certificate" of those was set small).
  const words = (bs) => bs.reduce((n, b) => n + JSON.stringify(b).split(/\s+/).length, 0);
  const award = !doc || (!doc.blocks.some((b) => /^(table|stats|columns|chart|split)$/.test(b.type)) && words(doc.blocks) < 140);
  const p = String(meta.page ?? meta.size ?? (/\b(?<!(?:service|support|repair|job|help ?desk|work|it|maintenance|trouble|bug|parking|speeding) )(ticket|voucher|coupon|label)s?\b|\b(?:gift|luggage|bag|price|swing) tags?\b/i.test(meta.type ?? '') ? 'postcard landscape' : /\bdoor ?hangers?\b/i.test(meta.type ?? '') ? 'dl' : /\b(seating|table plan|brochure|tri-?fold)/i.test(meta.type ?? '') ? 'A4 landscape' : /\b(research|academic|scientific|conference|science|thesis|honours) posters?\b/i.test(meta.type ?? '') ? 'A3 landscape' : /\b(certificate|award|diploma)\b/i.test(meta.type ?? '') && award ? 'A4 landscape' : /business\s*card/i.test(meta.type ?? '') ? 'business card' : /\b(card|invitation|invite|postcard|save the date)\b/i.test(meta.type ?? '') ? 'A5' : 'A4')).toLowerCase();
  const px = /(\d{3,5})\s*[x×]\s*(\d{3,5})/.exec(p);
  let [w, h] = px ? (() => { const a = Number(px[1]), b = Number(px[2]), k = 841.89 / Math.max(a, b); return [a * k, b * k]; })()
    : PAGES[Object.keys(PAGES).find((k) => p.includes(k)) ?? 'a4'];
  if (/landscape/.test(`${p} ${meta.orientation ?? ''}`) && h > w) [w, h] = [h, w];
  if (/portrait/.test(`${p} ${meta.orientation ?? ''}`) && w > h) [w, h] = [h, w];
  return [w, h];
}
// Kinds of document that are one page, laid out as a piece: centred, large, fitted to the page.
// (A chore chart or a rota too: on the fridge, filling its page; it sat small at the top of one, 2026-11-07.)
// (A programme too: a graduation's sat small at the top of an empty A4, 2026-11-07.)
const PIECE = /\b(infographic|seating|table plan|programm?es?|order of service|running order|(?<!(?:research|academic|scientific|conference|science|thesis|honours) )poster|flyer|flayer|invitation|invite|card|postcard|certificate|(?<!(?:service|support|repair|job|help ?desk|work|it|maintenance|trouble|bug|parking|speeding) )ticket|coupon|label|cover|sign|announcement|save the date|menu|chore chart|chart|rota|roster|tracker|planner)\b/i;
const yes = (v) => /^(yes|true|on|1)$/i.test(String(v ?? ''));
const no = (v) => /^(no|false|off|0|none)$/i.test(String(v ?? ''));

/** The look for a document: the front matter's look and colours (themes.js), else one from what it is about. */
/** The look its header asks for, as themes.js's spec ({ name, main, accent }). */
const LOOK_NAMES = ['modern', 'elegant', 'outdoors', 'ocean', 'kitchen', 'party', 'festive', 'winter', 'garden', 'autumn', 'artdeco', 'plain'];
export function docSpec(doc) {
  const m = doc.meta, colours = [m.colours, m.colors, m.colour, m.color].filter(Boolean).join(', ');
  // ("modern (business)": the note's description of the look copied with it.)
  const look = String(m.look ?? m.style ?? m.theme ?? '').toLowerCase().replace(/\s*\(.*?\)\s*/g, ' ').trim();
  const spec = themeFor(`${look} theme ${colours ? `in ${colours}` : ''}`.trim(), null, `${doc.title} ${m.type ?? ''}`) ?? { name: 'modern' };
  // A look named as the note names them ("artdeco" in one word wasn't known: the 4B's art deco poster came out modern).
  const known = look.replace(/[\s_-]+/g, '');
  if (LOOK_NAMES.includes(known)) spec.name = known;
  if (/\bplain\b/.test(look)) spec.name = 'plain';
  return spec;
}
/** Its look as colours and faces: `spec` (the page's, for a change asked of it) or its header's, with the header's
 *  page colour, text colour and font, and words kept readable. */
export function docTheme(doc, spec = null) {
  const m = doc.meta;
  const t = palette(spec ?? docSpec(doc));
  // A page or text colour as a hex code or a name ("dark navy", "gold").
  const hexOf = (v) => (/#?[0-9a-f]{6}\b/i.test(v ?? '') ? /#?([0-9a-f]{6})\b/i.exec(v)[1].toUpperCase() : v ? colourAsks(`in ${v}`).main[0] ?? null : null);
  if (hexOf(m.background)) t.paper = hexOf(m.background);
  if (hexOf(m.text)) t.ink = hexOf(m.text);
  if (/serif/i.test(m.font ?? '') && !/sans/i.test(m.font)) t.headFont = t.bodyFont = 'serif';
  else if (/mono|typewriter|courier/i.test(m.font ?? '')) t.headFont = t.bodyFont = 'mono';
  else if (/sans|helvetica|arial|grotesk/i.test(m.font ?? '')) t.headFont = t.bodyFont = 'sans';
  if (t.name === 'plain') Object.assign(t, { head: t.head ?? '1A1A1A', accent: t.accent ?? '444444' });
  // Headings coloured where its only headings are a table's ("make the headings blue" on the 2B's meal plan, a title
  // and a table, changed nothing, 2026-11-07).
  if (t.parts?.headings && !doc.blocks.some((b) => b.type === 'heading') && doc.blocks.some((b) => b.type === 'table')) { t.tableHead = t.parts.headings; t.tableHeadInk = lum(t.parts.headings) > 0.45 ? '1A1A1A' : 'FFFFFF'; }
  // Words always read on their page: a colour too close to the page's gives way to black or white (WCAG's ratios).
  const on = lum(t.paper) > 0.45 ? '1A1A1A' : 'FFFFFF';
  if (contrast(t.ink, t.paper) < 4.5) t.ink = on;
  // (A colour asked for, "make the headings orange" on a cream page, darkened only as far as reads: replaced by the
  // page's ink, the slides' headings came out black, 2026-11-07.)
  if (contrast(t.head, t.paper) < 3) {
    let h = t.head;
    for (let k = 0; k < 10 && contrast(h, t.paper) < 3; k++) h = mix(h, lum(t.paper) > 0.5 ? '000000' : 'FFFFFF', 0.12);
    t.head = contrast(h, t.paper) >= 3 ? h : on;
  }
  if (contrast(t.accent, t.paper) < 2) t.accent = t.head;
  if (t.tableHead && contrast(t.tableHeadInk ?? 'FFFFFF', t.tableHead) < 3) t.tableHeadInk = lum(t.tableHead) > 0.45 ? '1A1A1A' : 'FFFFFF';
  return t;
}
// Contrast between two colours, as WCAG measures it (1 to 21).
function contrast(a, b) {
  const L = (hex) => [0, 2, 4].map((i) => parseInt(String(hex ?? '000000').slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
  const [x, y] = [L(a), L(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

// A tile's, a picture's, a callout's soft fill.
const soft = (t, k = 0.1) => mix(t.paper, t.accent, k);
const muted = (t) => mix(t.ink, t.paper, 0.38);

/**
 * The document as a PDF: { bytes, pages, unknown (blocks it couldn't place, by name) }. `theme`: a look to use in
 * place of the front matter's.
 */
export function docPdf(doc, theme = null) {
  const t = docTheme(doc, theme);
  let [W, H] = pageSize(doc.meta, doc);
  // A small piece (a ticket, a business card) with more on it than its page holds even at its smallest type, on a page
  // its kind chose (none asked for): the next size up, A5 then A4, rather than a second tiny page (the 2B's business
  // cards ran to two, 2026-11-07).
  if (!doc.meta.page && !doc.meta.size && W * H < 419.53 * 595.28 * 0.9 && PIECE.test(doc.meta.type ?? '') && !yes(doc.meta.flow)) {
    for (const [w, h] of [[W, H], [419.53, 595.28], [595.28, 841.89]]) {
      [W, H] = W > H && w < h ? [h, w] : [w, h];
      if (layout(doc, t, W, H, { piece: true, scale: 0.45, pics: 0.4 }).pages === 1) break;
    }
  }
  const piece = !yes(doc.meta.flow) && (PIECE.test(doc.meta.type ?? '') || (W < 450 && H < 650 && !doc.blocks.some((b) => b.type === 'table' && b.rows.length > 8)));
  // A piece is fitted to its one page: laid out at the largest scale that fits.
  // Its pictures give way first: the type is fitted with them small, then they grow into the room left.
  if (piece) {
    // (Beside a panel or under a large title the words stay the title's lesser: at the scale that filled the page they
    // were nearly the title's size, 2026-11-07.)
    const most = { centred: 2.2, side: 1.7, bold: 2 }[arrangementOf(doc, W, H, t.name)];
    const fitted = (pics) => {
      let lo = 0.45, hi = most, best = null;
      for (let k = 0; k < 9; k++) {
        const s = (lo + hi) / 2;
        if (layout(doc, t, W, H, { piece, scale: s, pics }).pages === 1) { best = s; lo = s; } else hi = s;
      }
      return best;
    };
    // Bigger words asked for: the pictures smaller, so the type can grow.
    const small = t.layout?.textSize === 'big';
    const s = fitted(small ? 0.25 : 0.4) ?? 0.45;
    let lo = small ? 0.25 : 0.4, hi = small ? 0.7 : 1.6, pics = lo;
    for (let k = 0; k < 6; k++) {
      const p = (lo + hi) / 2;
      if (layout(doc, t, W, H, { piece, scale: s, pics: p }).pages === 1) { pics = p; lo = p; } else hi = p;
    }
    // (Smaller words asked for: below the size that fills it, "make the text smaller" on a poster changed nothing.)
    return layout(doc, t, W, H, { piece, scale: t.layout?.textSize === 'small' ? s * 0.82 : s, pics, centre: true });
  }
  // A research poster fills its one page: its columns at the largest scale that keeps it to one (at A3 its words
  // filled the top third, 2026-11-07); one too long for a page at half size flows on as a document.
  if (/\b(research|academic|scientific|conference|science|thesis|honours) posters?\b/i.test(doc.meta.type ?? '') && !(parseInt(doc.meta.fit, 10) > 0)) {
    // (Up to more on a larger page: on A1 it stopped at the top half.)
    let lo = 0.5, hi = 2.4 * Math.max(1, Math.sqrt((W * H) / (841.89 * 1190.55))), best = null;
    for (let k = 0; k < 10; k++) {
      const s = (lo + hi) / 2;
      if (layout(doc, t, W, H, { piece: false, scale: s }).pages === 1) { best = s; lo = s; } else hi = s;
    }
    if (best) return layout(doc, t, W, H, { piece: false, scale: best * 0.97 });
  }
  // Kept to `fit` pages (a print constraint: "make it fit on one page"): its pictures give way first (to a fifth of their
  // size), then the type, down to half; then the pictures grow into the room left.
  const fit = parseInt(doc.meta.fit, 10);
  if (fit > 0) {
    let r = layout(doc, t, W, H, { piece: false, scale: 1 });
    if (r.pages > fit) {
      const fits = (s, p) => layout(doc, t, W, H, { piece: false, scale: s, pics: p }).pages <= fit;
      let s = 1;
      if (!fits(1, 0.2)) {
        let lo = 0.5, hi = 1, best = null;
        for (let k = 0; k < 7; k++) {
          const m = (lo + hi) / 2;
          if (fits(m, 0.2)) { best = m; lo = m; } else hi = m;
        }
        s = best ?? 0.5;
      }
      let lo = 0.2, hi = 1, pics = 0.2;
      for (let k = 0; k < 5; k++) {
        const p = (lo + hi) / 2;
        if (fits(s, p)) { pics = p; lo = p; } else hi = p;
      }
      r = layout(doc, t, W, H, { piece: false, scale: s, pics });
    }
    return r;
  }
  // Contents need each heading's page: laid out once to find them.
  const first = layout(doc, t, W, H, { piece: false, scale: 1 });
  return first.headings && doc.blocks.some((b) => b.type === 'contents') ? layout(doc, t, W, H, { piece: false, scale: 1, toc: first.headings }) : first;
}

// How a piece is arranged (2026-11-07, the user: two or three layouts a kind, every poster had been one band, one
// emblem, one table): centred under a band; side, its title on a panel of the look's colour down the left and the rest
// beside it; bold, a large title set to the left with a bar of colour down the page's edge. Asked for (`arrange`, a
// follow-up's) or chosen by the title, so documents differ and one keeps its arrangement through its changes.
export const ARRANGEMENTS = ['centred', 'side', 'bold'];
/** The arrangement `n` on from the one a document has by its title (n: "try a different layout" asked n times). */
export function arrangementAfter(doc, n = 1) {
  const [W, H] = pageSize(doc.meta, doc);
  const own = arrangementOf({ ...doc, meta: { ...doc.meta, arrange: null } }, W, H);
  if (own === 'centred' && arrangementOf({ ...doc, meta: { ...doc.meta, arrange: 'bold' } }, W, H) === 'centred') return 'centred';
  const ok = ARRANGEMENTS.filter((a) => a !== 'side' || W >= 500);
  return ok[(ok.indexOf(own) + n) % ok.length];
}
export function arrangementOf(doc, W = 595, H = 842, look = doc.meta?.look) {
  const asked = String(doc.meta?.arrange ?? '').toLowerCase().replace('centered', 'centred');
  const type = String(doc.meta?.type ?? '');
  if (!/\b(poster|flyer|flayer|announcement|invitation|invite|card|save the date)\b/i.test(type) || /\b(business|place|name|recipe|report)\s*cards?\b|research|science|academic/i.test(type)) return 'centred';
  const fits = (a) => a !== 'side' || W >= 500;
  if (ARRANGEMENTS.includes(asked) && fits(asked)) return asked;
  // (Art deco is symmetry: centred, unless another is asked for.)
  if (/^art\s*deco/i.test(String(look ?? ''))) return 'centred';
  let h = 7;
  for (const ch of String(doc.title ?? '')) h = (h * 31 + ch.codePointAt(0)) >>> 0;
  const ok = ARRANGEMENTS.filter(fits);
  return ok[h % ok.length];
}

function layout(doc, t0, W, H, { piece, scale, centre = false, toc = null, pics = 1 }) {
  const c = canvas([W, H]), meta = doc.meta;
  // A picture behind the page: the page dark with it, the words light on it.
  const t = { ...t0 };
  // Only a piece (a poster, a flyer, an invitation) has one: a report or a checklist on a dark page is hard to use.
  const backdrop = piece && meta.backdrop && !no(meta.backdrop) ? inl(meta.backdrop) : '';
  if (backdrop) {
    const dark = mix(t0.band ?? t0.head ?? '333333', '000000', 0.5);
    Object.assign(t, { paper: dark, ink: 'F4F4F4', head: contrast(t0.head ?? '000000', dark) >= 4.5 ? t0.head : 'FFFFFF', line: mix(dark, 'FFFFFF', 0.35), zebra: mix(dark, 'FFFFFF', 0.08), band: null, frame: null, icon: 'FFFFFF' });
    if (contrast(t.accent, dark) < 3) t.accent = mix(t.accent, 'FFFFFF', 0.55);
  }
  const body = FACES[t.bodyFont] ?? FACES.sans, head = FACES[t.headFont] ?? FACES.sans;
  // Names in the script (doc-fonts.js): a certificate's recipient, and the title of a short card or invitation, in the
  // elegant look ("Sam & Alex", "Thank You") or where the script was asked for (2026-11-07: every design was set in
  // Helvetica or Times).
  // (Not where another face was asked for: "use a sans serif font" on an elegant invitation is that.)
  const nameFace = (t.name === 'elegant' && t.headFont === 'display') || t.headFont === 'script' ? FACES.script : null;
  const scriptTitle = t.headFont === 'script' || (t.name === 'elegant' && t.headFont === 'display' && piece && /\b(invitation|invite|card|save the date)\b/i.test(meta.type ?? '') && String(doc.title ?? '').split(/\s+/).length <= 5);
  const titleFace = scriptTitle ? FACES.script : head;
  const M = Math.max(18, Math.min(56, Math.min(W, H) * 0.085));
  // The words bigger or smaller where asked (a piece is fitted to its page: there its pictures give way, docPdf).
  const tk = !piece && t.layout?.textSize === 'big' ? 1.15 : !piece && t.layout?.textSize === 'small' ? 0.9 : 1;
  const S = (v) => v * scale * tk;
  // Its arrangement (arrangementOf): the side panel's width, the bar's, and where the flow begins (LX) and how wide it
  // is (IW). Its first picture is drawn as the arrangement's own (on the panel, in a ring at the top), not in the flow.
  const arrange = piece && !doc.blocks.some((b) => b.type === 'cover' || b.type === 'columns') ? arrangementOf(doc, W, H, t.name) : 'centred';
  // (A title asked bigger: a wider panel, or the whole width in bold, the ring left out.)
  const titleBig = t.layout?.titleSize === 'big' && !t.layout?.byName;
  const panelW = arrange === 'side' ? W * (titleBig ? 0.5 : W > H ? 0.34 : 0.4) : 0, barW = arrange === 'bold' ? Math.max(8, M * 0.3) : 0;
  const LX = M + panelW + barW, IW = W - M - LX;
  // (No ring where pictures were taken out or the look is minimal: "remove the pictures" left it, 2026-11-07.)
  const ring = t.pictures !== false && !t.nopics && !t.minimal && !(arrange === 'bold' && titleBig);
  const hero = arrange !== 'centred' ? doc.blocks.find((b) => b.type === 'picture') ?? null : null;
  // (Its caption stays, in the flow, where the picture was.)
  if (hero) doc = { ...doc, blocks: doc.blocks.flatMap((b) => (b !== hero ? [b] : hero.caption ? [{ type: 'para', lines: [[{ t: hero.caption, i: true }]] }] : [])) };
  // (A colour asked for the title holds: on a pale panel, where it can be read.)
  const panelColour = t.titleInk ? mix(t.accent, t.paper, 0.86) : t.band ?? mix(t.accent, t.paper, 0.82), panelInk = t.titleInk ?? (t.band ? t.bandInk ?? 'FFFFFF' : t.head);
  const lineUp = t.layout?.align ?? meta.align ?? '';
  const align = arrange !== 'centred' ? 'left' : /left/i.test(lineUp) ? 'left' : centre || piece || /cent/i.test(lineUp) ? 'centre' : 'left';
  const justify = yes(meta.justify);
  const numbers = !piece && !no(meta.numbers);
  const unknown = [], headings = [];
  let header = meta.header ? inl(meta.header) : '', footer = meta.footer ? inl(meta.footer) : '';
  const notesById = Object.fromEntries(doc.notes.map((n) => [n.id, inl(n.text)]));

  // Pages, each with its frames: the main flow's columns and the side column; `bottom` where the main flow stops
  // (footnotes take room from it).
  const pages = [];
  const sideBlocks = doc.blocks.filter((b) => b.type === 'sidebar');
  const sideW = sideBlocks.length && W > 400 ? (W - 2 * M) * 0.3 : 0, gap = S(16);
  const cols = Math.max(1, Math.min(3, parseInt(meta.columns, 10) || 1));
  const newPage = () => {
    // The canvas starts with a page.
    if (pages.length) c.page();
    if (t.paper !== 'FFFFFF') c.fill(t.paper);
    if (panelW) c.rect(0, 0, panelW, H, panelColour);
    if (barW) c.rect(0, 0, barW, H, t.band ?? t.accent);
    if (backdrop) { const k = Math.min(W, H) * 0.7; c.icon(iconFor(backdrop, t0.name), W / 2 - k / 2, H / 2 - k / 2, k, mix(t.paper, 'FFFFFF', 0.08)); }
    if (t.frame && (t.name !== 'plain' || /^(add|thick|thin)$/.test(t.layout?.frame ?? '')) && (piece || W < 700)) c.frame(t, Math.min(18, M * 0.4));
    const p = { i: pages.length, top: M + (header ? 16 : 0), bottom: H - M - (numbers || footer ? 14 : 0), notes: [] };
    pages.push(p);
    return p;
  };
  let page = newPage();
  let y = page.top;
  const top0 = c.mark();

  // The title: in a band of the main colour with the look's picture, or set large on the page.
  const plainHead = /\b(letter|memo|cv|resume|résumé|invoice|minutes|contract|essay)\b/i.test(meta.type ?? '');
  const banner = arrange === 'centred' && !no(meta.banner) && t.band && t.name !== 'plain' && (yes(meta.banner) || ((!piece || W >= 400) && !plainHead)) && !doc.blocks.some((b) => b.type === 'cover');
  if (t.band && contrast(t.bandInk ?? 'FFFFFF', t.band) < 3) t.bandInk = lum(t.band) > 0.45 ? '1A1A1A' : 'FFFFFF';
  // A title asked to be bigger or smaller (themes.js's layoutAsks: "make the title bigger").
  // ("Make the name bigger" on a certificate is its recipient's name, set after "Presented to", not its title.)
  const TO = /\b(presented|awarded|given) to\b|\bthis (?:is to )?certif(?:y|ies) that\b|\bin recognition of\b/i;
  const headOne = doc.blocks.find((x) => x.type === 'heading'), beforeHead = doc.blocks[doc.blocks.indexOf(headOne) - 1];
  const recipient = /certificate|award|diploma/i.test(meta.type ?? '') && headOne && (TO.test(doc.subtitle ?? '') || (beforeHead?.type === 'para' && TO.test(plain(beforeHead.lines.flat()))));
  const sized = (v) => (v === 'big' ? 1.35 : v === 'small' ? 0.78 : 1);
  const tsz = recipient && t.layout?.byName ? 1 : sized(t.layout?.titleSize);
  const titleSize = S(piece ? 30 : 26) * tsz, subSize = S(piece ? 14 : 12);
  // A piece's title is display type: in one to three balanced lines, as large as fills the width (Crello's posters set
  // "40% OFF" across the page; at a fixed size it was lost in the round trip).
  const display = (width, most = tsz > 1 ? 4 : 3) => {
    const ws = doc.title.split(/\s+/).filter(Boolean);
    let best = null;
    for (let n = 1; n <= Math.min(most, ws.length); n++) {
      const per = Math.ceil(doc.title.length / n), lines = [];
      let cur = '';
      for (const w of ws) { if (cur && (cur + ' ' + w).length > per && lines.length < n - 1) { lines.push(cur); cur = w; } else cur = cur ? `${cur} ${w}` : w; }
      lines.push(cur);
      const size = Math.min((width * (tsz < 1 ? 0.7 : 0.94)) / Math.max(...lines.map((l) => c.width(l, 1, titleFace.b))), (H * 0.3 * tsz) / (lines.length * 1.1), titleSize * 2.6);
      // No line of a short word alone ("Certificate / of / Achievement"), and another line only for a clearly larger
      // title.
      if (n > 1 && lines.some((l) => l.length <= 3)) continue;
      if (!best || size > best.size * 1.12) best = { size, lines };
    }
    return best;
  };
  const titleAlign = /^(centre|center|left)$/i.test(meta.title_align ?? '') ? meta.title_align.toLowerCase().replace('center', 'centre') : align;
  const titleBlock = (x, width, ink, sub) => {
    // (Beside a panel or a ring the title has a narrow width: up to five lines, at the size its longest word fits,
    // "Psychology" ran off the side panel at the usual size, 2026-11-07.)
    const narrow = arrange === 'side' || arrange === 'bold';
    const big = piece && doc.title && !banner ? display(width, narrow ? 5 : undefined) : null;
    // (A long title whose lines fit only below the usual size is wrapped at that size, in more lines: forced up to it,
    // the 4B's "You Are Invited to Celebrate the Marriage of Sarah and James" ran off both sides, 2026-11-07.)
    const fits = big && (big.size >= titleSize || narrow);
    let tl = fits ? big.lines : c.wrap(doc.title, titleSize, width, titleFace.b), ts = fits ? big.size : titleSize;
    // (On one line, asked for: the size it fits the width at, "can the title be on one line", 2026-11-07.)
    if (t.layout?.titleLine === 1 && doc.title) { tl = [doc.title]; ts = Math.min(ts, (width * 0.97) / Math.max(1, c.width(doc.title, 1, titleFace.b))); }
    let yy = y;
    // (Capitals asked for, or none: "make the title all caps".)
    // (Never a script in capitals.)
    const upper = !scriptTitle && (t.layout?.caps === 'title' || (t.upper && !piece && t.layout?.caps !== 'none'));
    // (Its own line-up where asked: "centre the title" on a report, 2026-11-07.)
    const ta = titleAlign;
    // (A script's own space is narrow: "Sam & Alex" read "Sam &Alex". A little more between its words.)
    for (const l of tl) { yy += ts * 1.08; c.text(upper ? l.toUpperCase() : l, ta === 'centre' ? x + width / 2 : x, yy, { font: titleFace.b, size: ts, colour: ink, align: ta, words: scriptTitle ? ts * 0.14 : 0 }); }
    // The line under it clear of a large title's descenders (it touched "Birthday"'s y).
    // (Under a narrow title, smaller than it: on the side panel the line under the title was the larger.)
    if (doc.subtitle) yy = c.para(doc.subtitle, x, yy + Math.max(S(4), ts * 0.22), width, { font: body.i, size: narrow ? Math.min(subSize, ts * 0.55) : subSize, colour: sub, align: ta, leading: 1.3 });
    const by = [meta.author, meta.organisation ?? meta.organization, meta.date].filter(Boolean).map(inl).join('  ·  ');
    if (by) yy = c.para(by, x, yy + S(2), width, { font: body.r, size: S(9.5), colour: sub, align: ta, leading: 1.3 });
    return yy;
  };
  // The arrangement's subject: the first picture's, else the title's, else the look's own.
  const heroIcon = () => (hero ? pictureIcon(hero.about, doc.title) : null) ?? iconFor(doc.title, t.name, false) ?? iconFor(doc.title, t.name);
  if (doc.title && !doc.inBlock && arrange === 'side') {
    // The title on the panel, near its top; the subject in a ring at its foot (with the look's picture, where it has one).
    const px = Math.max(M * 0.7, panelW * 0.1);
    y = M * 1.3;
    titleBlock(px, panelW - 2 * px, panelInk, mix(panelInk, panelColour, t.titleInk ? 0.45 : 0.22));
    const r = Math.min(panelW * 0.26, H * 0.11), cx = panelW / 2, cy = H - M - r * 1.2;
    if (ring) {
      c.circle(cx, cy, r, mix(panelColour, panelInk, 0.14), mix(panelColour, panelInk, 0.4), 1);
      c.icon(heroIcon(), cx - r * 0.55, cy - r * 0.55, r * 1.1, mix(panelInk, panelColour, 0.1));
    }
    y = page.top;
  } else if (doc.title && !doc.inBlock && arrange === 'bold') {
    // A ring with the subject at the top right; the title large beside it, set to the left, a short rule under it.
    const r = ring ? Math.min(IW * 0.13, H * 0.08) : 0, cx = W - M - r, cy = M + r;
    if (ring) {
      c.circle(cx, cy, r, soft(t, 0.14), null, 0);
      c.icon(heroIcon(), cx - r * 0.58, cy - r * 0.58, r * 1.16, t.accent);
    }
    y = M * 1.05;
    y = titleBlock(LX, IW - (ring ? 2 * r + S(14) : 0), t.titleInk ?? t.head, muted(t)) + S(10);
    c.rect(LX, y, S(64), S(5), t.accent);
    y = Math.max(y + S(22), ring ? cy + r + S(10) : 0);
  } else if (doc.title && !doc.inBlock) {
    if (banner) {
      const room = ART_ROOM[t.art] ?? 0, inner = W - 2 * M;
      // (One line asked for: the banner as tall as one line at the size it fits at.)
      const one = t.layout?.titleLine === 1 && doc.title ? Math.min(titleSize, (inner * 0.97) / Math.max(1, c.width(doc.title, 1, titleFace.b))) : 0;
      const tl = one ? one / titleSize : c.wrap(doc.title, titleSize, inner, titleFace.b).length;
      // The line under the title as many lines as it wraps to (a second ran off the banner, white on white).
      const sl = doc.subtitle ? c.wrap(doc.subtitle, subSize, inner, body.i).length : 0;
      const bh = Math.min(H * 0.6, M * 0.7 + tl * titleSize * 1.12 + (sl ? Math.max(S(4), titleSize * 0.22) + sl * subSize * 1.3 + subSize * 0.3 : 0) + (meta.date || meta.author ? 14 : 0) + S(14) + room);
      c.rect(0, 0, W, bh, t.band);
      // The picture kept off the title and the lines under it.
      const under = (doc.subtitle ? c.wrap(doc.subtitle, subSize, inner, body.i).length * subSize * 1.3 + S(4) : 0) + (meta.date || meta.author ? 14 : 0);
      // As wide as the title's lines and the lines under it, not the page's (a short title's flowers were pushed into
      // the margin, three stacked by "Bright Smiles Dental" and the rest of the band empty, 2026-11-07).
      const by = [meta.author, meta.organisation ?? meta.organization, meta.date].filter(Boolean).map(inl).join('  ·  ');
      const tw = Math.min(inner, Math.max(...(one ? [doc.title] : c.wrap(doc.title, titleSize, inner, titleFace.b)).map((l) => c.width(l, one || titleSize, titleFace.b) * (t.upper ? 1.15 : 1)), ...(doc.subtitle ? c.wrap(doc.subtitle, subSize, inner, body.i).map((l) => c.width(l, subSize, body.i)) : []), by ? Math.min(inner, c.width(by, S(9.5), body.r)) : 0));
      const [cx0, cx1] = titleAlign === 'centre' ? [(W - tw) / 2, (W + tw) / 2] : [M, M + tw];
      if (t.pictures) c.art(t, 0, 0, W, bh, { x0: cx0 - 16, x1: cx1 + 16, y0: bh - M * 0.7 - tl * titleSize * 1.2 - under - 4, y1: bh });
      y = M * 0.7;
      titleBlock(M, inner, t.bandInk ?? 'FFFFFF', mix(t.bandInk ?? 'FFFFFF', t.band, 0.2));
      y = bh + S(18);
    } else {
      y = titleBlock(M, W - 2 * M - (sideW ? sideW + gap : 0), t.titleInk ?? t.head, muted(t)) + S(8);
      if (!piece && t.rule) { c.line(M, y, W - M - (sideW ? sideW + gap : 0), y, t.accent, 0.8, t.rule === 'dashed' ? '4 3' : null); y += S(12); }
      else y += S(6);
    }
  }
  const startY = y;

  const footBlocks = doc.blocks.filter((b) => b.type === 'bottom');
  // A box taller than most of a page can't be drawn whole: its blocks flow as they are instead (a split of the 4B's
  // with everything after it inside ran off its page).
  const tooTall = (h) => h > (H - 2 * M) * 0.85;
  // --- Atoms: pieces of a block with their height, drawn at (x, y) in a frame `w` wide ---
  const font = (b) => (b ? body.b : body.r);
  // Line spacing asked for ("make it double spaced"): an essay's.
  const LEAD = meta.spacing === 'double' ? 2.1 : meta.spacing === 'onehalf' ? 1.75 : 1.45;
  const lineAtoms = (text, w, { f = body.r, size = S(10.5), colour = t.ink, lead = LEAD, al = align, indent = 0, first = null, after = S(6), just = justify } = {}) => {
    const ls = c.wrap(text, size, w - indent, f);
    return ls.map((l, k) => ({
      h: size * lead + (k === ls.length - 1 ? after : 0),
      draw: (x, yy, ww) => {
        if (k === 0 && first) first(x, yy, ww);
        const words = just && al === 'left' && k < ls.length - 1 ? Math.max(0, (ww - indent - c.width(l, size, f)) / Math.max(1, l.split(' ').length - 1)) : 0;
        c.text(l, al === 'centre' ? x + ww / 2 : x + indent, yy + size * (lead - (lead - 1) / 2) - size * 0.22, { font: f, size, colour, align: al, words: words < size * 0.6 ? words : 0 });
      },
      refs: k === 0 ? [...String(text).matchAll(/\[(\w+)\]/g)].map((m) => m[1]).filter((id) => notesById[id]) : [],
    }));
  };
  // Runs (md.js) as words in their own styles, wrapped to `w`; each line an atom drawn word by word: bold, italic,
  // code on grey, a link underlined in the accent colour (and clickable), struck through.
  const tidyText = (s2) => [...nearest(s2)].filter((ch) => !pictograph(ch.codePointAt(0))).join('');
  const richAtoms = (rs, w, { size = S(10.5), colour = t.ink, lead = LEAD, al: a2 = align, indent = 0, first = null, after = S(6), base = body } = {}) => {
    const toks = [];
    for (const r of rs) {
      const f = r.c ? 'F4' : r.b && r.i ? base.bi ?? base.b : r.b ? base.b : r.i ? base.i : base.r;
      // (Measured as they are: the canvas's own measure trims, and a space would weigh nothing.)
      for (const piece of tidyText(r.t).split(/(\s+)/)) if (piece) toks.push({ s: piece.trim() ? piece : ' ', sp: !piece.trim(), f, r, w: widthOf(piece.trim() ? piece : ' ', r.c ? size * 0.92 : size, f) });
    }
    const lines = [[]];
    let lw = 0;
    for (const tok of toks) {
      if (tok.sp) { if (lines.at(-1).length) { lines.at(-1).push(tok); lw += tok.w; } continue; }
      if (lw + tok.w > w - indent && lines.at(-1).some((x) => !x.sp)) { while (lines.at(-1).at(-1)?.sp) lines.at(-1).pop(); lines.push([]); lw = 0; }
      lines.at(-1).push(tok);
      lw += tok.w;
    }
    while (lines.at(-1).at(-1)?.sp) lines.at(-1).pop();
    const kept = lines.filter((l) => l.length);
    const plainOf = (l) => l.map((x) => x.s).join('');
    return kept.map((l, k) => ({
      h: size * lead + (k === kept.length - 1 ? after : 0),
      refs: [...plainOf(l).matchAll(/\[(\w+)\]/g)].map((m) => m[1]).filter((id) => notesById[id]),
      draw: (x, yy, ww) => {
        if (k === 0 && first) first(x, yy, ww);
        const width = l.reduce((s2, x2) => s2 + x2.w, 0), gaps = l.filter((x2) => x2.sp).length;
        const spare = justify && a2 === 'left' && k < kept.length - 1 && gaps ? Math.min((ww - indent - width) / gaps, size * 0.6) : 0;
        let px = a2 === 'centre' ? x + (ww - width) / 2 : x + indent;
        const base2 = yy + size * (lead - (lead - 1) / 2) - size * 0.22;
        // Words of one style drawn as one string (spaces and all), justified by the PDF's word spacing.
        const segs = [];
        for (const tok of l) {
          const last = segs.at(-1), same = last && last.f === tok.f && last.r.href === tok.r.href && !!last.r.s === !!tok.r.s && !!last.r.c === !!tok.r.c;
          if (same) { last.s += tok.s; last.w += tok.w; last.gaps += tok.sp ? 1 : 0; } else segs.push({ s: tok.s, w: tok.w, f: tok.f, r: tok.r, gaps: tok.sp ? 1 : 0 });
        }
        for (const seg of segs) {
          const sw = seg.w + seg.gaps * spare, col = seg.r.href ? t.accent : colour, sz = seg.r.c ? size * 0.92 : size;
          if (seg.r.c && seg.s.trim()) c.rect(px - 1, base2 - size * 0.82, sw + 2, size * 1.08, mix(t.paper, t.ink, 0.07));
          // (The canvas trims a string: a leading space is the room before it.)
          const leadSp = /^\s*/.exec(seg.s)[0].length;
          c.text(seg.s, px + leadSp * (widthOf(' ', sz, seg.f) + spare), base2, { font: seg.f, size: sz, colour: col, words: spare });
          if (seg.r.href && seg.s.trim()) { c.line(px, base2 + size * 0.15, px + sw, base2 + size * 0.15, t.accent, 0.5); c.link(px, base2 - size * 0.85, sw, size * 1.1, seg.r.href); }
          if (seg.r.s && seg.s.trim()) c.line(px, base2 - size * 0.3, px + sw, base2 - size * 0.3, col, 0.6);
          px += sw;
        }
      },
    }));
  };
  const bullet = (x, yy, size, colour, level) => {
    const cx = x + size * 0.35, cy = yy + size * 0.95, r = size * 0.18;
    if (t.bullet === 'diamond' && level === 0) c.op(`${rg(colour)} ${n2(cx)} ${n2(H - cy + r * 1.4)} m ${n2(cx + r * 1.4)} ${n2(H - cy)} l ${n2(cx)} ${n2(H - cy - r * 1.4)} l ${n2(cx - r * 1.4)} ${n2(H - cy)} l h f`);
    else if (t.bullet === 'tri' && level === 0) c.op(`${rg(colour)} ${n2(cx - r * 1.3)} ${n2(H - cy - r)} m ${n2(cx + r * 1.3)} ${n2(H - cy - r)} l ${n2(cx)} ${n2(H - cy + r * 1.5)} l h f`);
    else c.rect(cx - r, cy - r, 2 * r, 2 * r, level ? 'FFFFFF' : colour, level ? colour : null, 0.6);
  };
  const atomsOf = (b, w, al = align) => {
    switch (b.type) {
      case 'heading': {
        // A certificate's first heading is who it is for: set large, in the title's italic face (the name was barely
        // bigger than the words, 2026-11-07).
        // (Only after "Presented to" or the like: the yoga certificate's first heading was "Annual Membership Certificate".)
        const before = doc.blocks[doc.blocks.indexOf(b) - 1], to = /\b(presented|awarded|given) to\b|\bthis (?:is to )?certif(?:y|ies) that\b|\bin recognition of\b/i;
        const named = piece && /certificate|award|diploma/i.test(meta.type ?? '') && b === doc.blocks.find((x) => x.type === 'heading') && (to.test(doc.subtitle ?? '') || (before?.type === 'para' && to.test(plain(before.lines.flat()))));
        // (A name in the script larger: its letters are small for their size.)
        const lvl = Math.min(3, b.level), size = S(named ? 30 * (nameFace ? 1.4 : 1) * (t.layout?.byName ? sized(t.layout?.titleSize) : 1) : [20, 15, 12.5][lvl - 1] * (piece ? 1.2 : 1) * sized(t.layout?.headingsSize)), text = inl(plain(b.runs));
        // (An infographic's points have their icons, as a page's sections do: it is pictures and few words.)
        const icon = t.pictures && lvl <= 2 && (!piece || /infographic/i.test(meta.type ?? '')) ? iconFor(text, t.name) : null, is = size * 1.35;
        const tx = icon && al !== 'centre' ? is + 6 : 0;
        const hf = named ? nameFace?.r ?? head.bi ?? head.b : head.b;
        const ls = c.wrap(((t.upper && t.layout?.caps !== 'none') || t.layout?.caps === 'headings') && lvl <= 2 && !named ? text.toUpperCase() : text, size, w - tx, hf);
        const rule = lvl <= 2 && t.rule && !piece;
        const h = S(lvl === 1 ? 14 : 10) + ls.length * size * 1.22 + (rule ? S(8) : S(4)) + (named && nameFace ? size * 0.25 : 0);
        return [{ h, keep: true, heading: { text, lvl }, draw: (x, yy, ww) => {
          let by = yy + S(lvl === 1 ? 14 : 10);
          if (icon && al !== 'centre') c.icon(icon, x, by + size * 1.05 - is * 0.86, is, t.icon);
          for (const l of ls) { by += size * 1.22; c.text(l, al === 'centre' ? x + ww / 2 : x + tx, by - size * 0.2, { font: hf, size, colour: named ? t.accent : t.head, align: al, words: named && nameFace ? size * 0.14 : 0 }); }
          if (rule) c.line(x, by + S(4), x + ww, by + S(4), t.accent, 0.7, t.rule === 'dashed' ? '4 3' : null);
        } }];
      }
      case 'para': {
        // Each line of the paragraph in its own styles (a line ends where the writer ended it).
        const ls = b.lines.filter((l) => plain(l).trim());
        // A phone number or email asked bigger or smaller where it is a line of its own words ("put the phone number at
        // the bottom in big text": the 4B wrote "Call 0400 111 222" at the foot, 2026-11-07; only the details grew).
        const ds = t.layout?.detailsSize, contact = (l) => ds && (/\S+@\S+\.\w/.test(plain(l)) || plain(l).replace(/[^\d]/g, '').length >= 8 && /\d[\d ()-]{6,}\d/.test(plain(l)));
        // (A price asked to stand out where it is a line's words: "$10 a class".)
        const hot = (l) => t.layout?.stress && plain(l).length < 90 && stressed(t.layout.stress, '', plain(l));
        // (Words asked "in small text": small and quiet.)
        const fine = (l) => t.layout?.small?.some((w) => plain(l).toLowerCase().includes(w.toLowerCase().replace(/[.!]+$/, '')));
        if (ls.some(fine)) return ls.flatMap((l, k) => richAtoms(l, w, { al, after: k === ls.length - 1 ? S(7) : 0, ...(fine(l) ? { size: S(10.5) * 0.78, colour: muted(t) } : {}) }));
        return ls.flatMap((l, k) => richAtoms(contact(l) || hot(l) ? l.map((r) => ({ ...r, b: ds === 'big' || hot(l) || r.b })) : l, w, { al, after: k === ls.length - 1 ? S(7) : 0, ...(contact(l) ? { size: S(10.5) * (ds === 'big' ? 1.7 : 0.85) } : hot(l) ? { size: S(10.5) * 1.5, colour: t.accent } : {}) }));
      }
      case 'list': {
        // Dishes with their prices ("**Bruschetta** - Toasted sourdough… £6.50", the 4B's menu, 2026-11-07: one
        // run-on line each, centred): the name, the price beside it, what is in it under them, as a menu sets them.
        const dishes = menuItems(b, /\bmenu\b/i.test(meta.type ?? ''));
        if (dishes) return dishes.map(({ name, desc, price }) => {
          // (Prices asked for on the right, or beside the names: "put the prices on the right", 2026-11-07.)
          const ns = S(11.5), ds = S(9.5), centre = al === 'centre' && t.layout?.prices !== 'right', beside = centre || t.layout?.prices === 'beside';
          // The prices asked to stand out ("make the prices stand out"): larger.
          const ps = /^(price|cost|fee)$/.test(t.layout?.stress ?? '') ? ns * 1.35 : ns;
          const dl = desc ? c.wrap(desc, ds, centre ? w * 0.86 : w - S(70), body.i) : [];
          // The name wrapped beside its price (a long one ran into the next column, 2026-11-07).
          const pw = price ? c.width(price, ps, body.b) : 0, gap = price ? S(10) : 0;
          const nl = c.wrap(name, ns, Math.max(w * 0.4, w - pw - gap - (centre ? 0 : S(8))), head.b);
          const nh = nl.length * ns * 1.25 + ns * 0.1;
          return { h: nh + dl.length * ds * 1.3 + S(7), draw: (x, yy, ww) => {
            nl.forEach((l, i) => {
              const last = i === nl.length - 1, lw = c.width(l, ns, head.b);
              const x0 = centre ? x + (ww - lw - (last ? gap + pw : 0)) / 2 : x;
              c.text(l, x0, yy + ns + i * ns * 1.25, { font: head.b, size: ns, colour: t.dish ?? t.head });
              if (last && price) c.text(price, beside ? x0 + lw + gap : x + ww, yy + ns + i * ns * 1.25, { font: body.b, size: ps, colour: t.parts?.prices ?? t.accent, align: beside ? 'left' : 'right' });
            });
            dl.forEach((l, i) => c.text(l, centre ? x + ww / 2 : x, yy + nh + (i + 0.8) * ds * 1.3, { font: body.i, size: ds, colour: muted(t), align: centre ? 'centre' : 'left' }));
          } };
        });
        const out = [];
        // Centred, a list of steps or things to tick is set as a left-aligned block in the middle, so its numbers
        // and boxes stay (a recipe card's checklist and method lost them, 2026-11-07); other lists stay centred.
        const marked = al === 'centre' && (b.ordered || b.items.some((it) => /^\s*\[[ xX✓✔]?\]/.test(plain(it.lines[0]))));
        const la = marked ? 'left' : al;
        const wide = marked ? Math.min(w, Math.max(...(b.measure ?? b.items).map((it) => c.width(it.lines.map((x) => plain(x)).join(' '), S(10.5), body.r))) + S(30)) : w;
        const shift = marked ? (w - wide) / 2 : 0;
        const walk = (l, level) => {
          let n = l.start;
          for (const it of l.items) {
            const raw = it.lines.map((x) => plain(x)).join(' ');
            const box = /^\s*\[([ xX✓✔]?)\]\s*/.exec(raw);
            const size = S(10.5), ind = S(14) * (level + 1);
            const mark = l.ordered ? `${n++}.` : null;
            // The item's runs (its lines joined), without its box; a done item struck through and muted.
            let rs = it.lines.flatMap((ln, j) => (j ? [{ t: ' ' }, ...ln] : ln));
            if (box) { let cut = box[0].length; rs = rs.map((r) => { if (cut <= 0) return r; const take = Math.min(cut, r.t.length); cut -= take; return { ...r, t: r.t.slice(take) }; }).filter((r) => r.t); }
            const done = box && box[1].trim();
            if (done) rs = rs.map((r) => ({ ...r, s: true }));
            const lineAtoms = richAtoms(rs, wide, { indent: la === 'centre' ? 0 : ind, al: la, after: S(2.5), colour: done ? muted(t) : t.ink, first: la === 'centre' ? null : (x, yy) => {
              const mx = x + ind - S(13);
              if (box) { c.rect(mx, yy + size * 0.45, size * 0.78, size * 0.78, 'FFFFFF', t.box, 0.8); if (box[1].trim()) c.line(mx + 1.5, yy + size * 0.85, mx + size * 0.7, yy + size * 0.6, t.accent, 1.2); }
              else if (mark) c.text(mark, mx, yy + size * 1.2, { font: body.b, size, colour: t.accent });
              else bullet(mx, yy, size, t.bulletColour ?? t.accent, level);
            } });
            // Its lines go together (in two columns an item's second line began the next column).
            for (const a of lineAtoms.slice(1)) a.cont = true;
            if (shift) for (const a of lineAtoms) { const d = a.draw; a.draw = (x, yy, ww) => d(x + shift, yy, wide); }
            out.push(...lineAtoms);
            if (it.sub) walk(it.sub, level + 1);
          }
        };
        walk(b, 0);
        if (out.length) out.at(-1).h += S(5);
        return out;
      }
      case 'table': return tableAtoms(b, w);
      case 'code': {
        const size = S(8.8), ls = b.code.split('\n').flatMap((l) => c.wrap(l || ' ', size, w - 14, 'F4'));
        return ls.map((l, k) => ({ h: size * 1.45 + (k === ls.length - 1 ? S(8) : 0), draw: (x, yy, ww) => {
          c.rect(x, yy, ww, size * 1.45, mix(t.paper, t.ink, 0.06));
          c.text(l, x + 7, yy + size * 1.08, { font: 'F4', size, colour: t.ink });
        } }));
      }
      case 'rule': return [{ h: S(14), draw: (x, yy, ww) => c.line(x, yy + S(7), x + ww, yy + S(7), t.line, 0.6) }];
      case 'quote': {
        if (!b.pull) return lineAtoms(b.text, w, { f: body.i, indent: S(14), colour: muted(t), al, first: (x, yy) => c.rect(x + S(3), yy + 2, 2, S(14), t.line) });
        const size = S(15), ls = c.wrap(`“${b.text}”`, size, w - S(20), head.i ?? body.i);
        const h = S(14) + ls.length * size * 1.35 + (b.by ? S(16) : 0) + S(14);
        // (Set to the left in an arrangement that is: a rule of the accent down its side, not centred between two.)
        if (arrange !== 'centred') return [{ h, draw: (x, yy, ww) => {
          let by = yy + S(10);
          for (const l of ls) { by += size * 1.35; c.text(l, x + S(14), by - size * 0.25, { font: head.i ?? body.i, size, colour: t.head }); }
          if (b.by) { by += S(14); c.text(`— ${b.by}`, x + S(14), by, { font: body.r, size: S(9.5), colour: muted(t) }); }
          c.rect(x, yy + S(10), S(3), by - yy - S(4), t.accent);
        } }];
        return [{ h, draw: (x, yy, ww) => {
          c.line(x + ww * 0.3, yy + S(6), x + ww * 0.7, yy + S(6), t.accent, 1);
          let by = yy + S(14);
          for (const l of ls) { by += size * 1.35; c.text(l, x + ww / 2, by - size * 0.25, { font: head.i ?? body.i, size, colour: t.head, align: 'centre' }); }
          if (b.by) { by += S(14); c.text(`— ${b.by}`, x + ww / 2, by, { font: body.r, size: S(9.5), colour: muted(t), align: 'centre' }); }
          c.line(x + ww * 0.3, by + S(8), x + ww * 0.7, by + S(8), t.accent, 1);
        } }];
      }
      case 'stats': {
        // Tiles: a figure, what it is, and where given how it moved (a triangle and the change, green or red; the
        // tile's edge in the same colour).
        const n = b.tiles.length, per = Math.min(n, w < 260 ? 1 : w < 420 ? 2 : 4), tw = (w - (per - 1) * S(10)) / per;
        const changed = b.tiles.some((x) => x.change), th = S(62) + (changed ? S(14) : 0);
        const rows = Math.ceil(n / per), out = [];
        for (let r = 0; r < rows; r++) out.push({ h: th + S(10), draw: (x, yy) => {
          b.tiles.slice(r * per, r * per + per).forEach((tile, k) => {
            const tx = x + k * (tw + S(10)), ch = tile.change ? changeOf(tile.change) : null;
            const edge = ch?.verdict ? TONE[ch.verdict] : t.accent;
            c.rect(tx, yy, tw, th, soft(t, 0.12));
            c.rect(tx, yy, S(3), th, edge);
            const vs = Math.min(S(22), (tw - S(16)) / Math.max(1, c.width(tile.value, 1, head.b)));
            c.text(tile.value, tx + S(12), yy + S(8) + vs, { font: head.b, size: vs, colour: t.head });
            const ly = c.para(tile.label, tx + S(12), yy + S(14) + vs, tw - S(18), { font: body.r, size: S(8.5), colour: muted(t), leading: 1.25 });
            if (ch) {
              const cy = Math.min(yy + th - S(6), ly + S(11)), tc = ch.verdict ? TONE[ch.verdict] : muted(t), sz = S(4.2);
              if (ch.dir) c.op(`${rg(tc)} ${n2(tx + S(12))} ${n2(H - cy + (ch.dir === 'up' ? 0 : sz * 1.2))} m ${n2(tx + S(12) + sz * 1.4)} ${n2(H - cy + (ch.dir === 'up' ? 0 : sz * 1.2))} l ${n2(tx + S(12) + sz * 0.7)} ${n2(H - cy + (ch.dir === 'up' ? sz * 1.2 : 0))} l h f`);
              c.text(ch.text, tx + S(12) + (ch.dir ? sz * 1.4 + S(4) : 0), cy, { font: body.b, size: S(8), colour: tc });
            }
          });
        } });
        return out;
      }
      case 'chart': return [chartAtom(b, w)];
      case 'timeline': return b.items.length ? [timelineAtom(b, w)] : [];
      case 'callout': {
        const inner = b.blocks.flatMap((x) => atomsOf(x, w - S(26), 'left'));
        const label = b.title || (b.tone !== 'box' ? b.tone[0].toUpperCase() + b.tone.slice(1) : '');
        // In a design (a poster, a menu, an invitation) its colours, not a tip's green (green on the black and gold menu).
        const tone = piece && !/^(warning|caution)$/.test(b.tone) ? t.accent : { warning: 'C0392B', caution: 'C0392B', important: 'B5652B', tip: '2E7D32' }[b.tone] ?? t.accent;
        // Its title wrapped to the box (a long one ran past its edge).
        const titleLines = label ? c.wrap(label, S(10), w - S(26), body.b) : [];
        const lh = titleLines.length ? titleLines.length * S(13) + S(3) : 0, h = S(10) + lh + inner.reduce((s, a) => s + a.h, 0) + S(6);
        if (tooTall(h)) return [...(label ? atomsOf({ type: 'heading', level: 3, runs: [{ t: label }] }, w, al) : []), ...b.blocks.flatMap((x) => atomsOf(x, w, al))];
        return [{ h: h + S(8), draw: (x, yy, ww) => {
          c.rect(x, yy, ww, h, mix(t.paper, tone, 0.09));
          c.rect(x, yy, S(3), h, tone);
          titleLines.forEach((l, k) => c.text(l, x + S(14), yy + S(8) + S(10) + k * S(13), { font: body.b, size: S(10), colour: tone }));
          let by = yy + S(8) + lh;
          for (const a of inner) { a.draw(x + S(14), by, ww - S(26)); by += a.h; }
        } }];
      }
      case 'picture': return [pictureAtom(b, w)];
      case 'fields': {
        // The details bigger or smaller where asked ("make the details bigger", "the phone number bigger").
        const fk = t.layout?.detailsSize === 'big' ? 1.3 : t.layout?.detailsSize === 'small' ? 0.85 : 1, F = (v) => S(v) * fk;
        const kw = Math.min(w * 0.34, Math.max(...b.fields.map(([k]) => c.width(k, F(9.5), body.b))) + F(12));
        return b.fields.flatMap(([k, v]) => {
          // The one asked to stand out ("make the price stand out more"): larger, bold, in the accent colour.
          const hot = stressed(t.layout?.stress, k, v), vs = hot ? 1.6 : 1, vf = hot ? body.b : body.r, vc = hot ? t.accent : t.ink;
          const ls = c.wrap(v || ' ', F(10) * vs, w - kw, vf);
          const lh = F(14) * vs, top = F(11) * (hot ? 1.35 : 1);
          // A key longer than its column wrapped in it ("Number of Employers" ran over "Over 60" once the details were
          // made bigger, 2026-11-07).
          const kl = k ? c.wrap(k, F(9.5), kw - F(8), body.b) : [], rh = Math.max(ls.length * lh, kl.length * F(12) + (lh - F(12)));
          return [{ h: rh + F(4), draw: (x, yy, ww) => {
            if (al === 'centre' && !k) { c.para(v, x, yy, ww, { font: vf, size: F(10) * vs, colour: vc, align: 'centre' }); return; }
            kl.forEach((l, i) => c.text(l, x, yy + top + i * F(12), { font: body.b, size: F(9.5), colour: muted(t) }));
            ls.forEach((l, i) => c.text(l, x + kw, yy + top + i * lh, { font: vf, size: F(10) * vs, colour: vc }));
            c.line(x, yy + rh + F(2), x + ww, yy + rh + F(2), mix(t.paper, t.line, 0.6), 0.4);
          } }];
        // A space under them, as under a paragraph (a CV's details touched the words under them, 2026-11-07).
        }).concat(b.fields.length ? [{ h: S(8), draw: () => {} }] : []);
      }
      case 'signature': {
        const n = b.people.length, per = Math.min(n, 3), sw = (w - (per - 1) * S(24)) / per;
        // Each name wrapped to its own line's width (a long one ran into the next, 2026-11-07).
        return Array.from({ length: Math.ceil(n / per) }, (_, r) => {
          const row = b.people.slice(r * per, r * per + per).map((p) => c.wrap(p, S(9), sw, body.r));
          const lines = Math.max(1, ...row.map((l) => l.length));
          return { h: S(46) + lines * S(12), draw: (x, yy) => {
            row.forEach((ls, k) => {
              const sx = x + k * (sw + S(24));
              c.line(sx, yy + S(34), sx + sw, yy + S(34), t.ink, 0.6);
              ls.forEach((l, i) => c.text(l, sx + (al === 'centre' ? sw / 2 : 0), yy + S(47) + i * S(12), { font: body.r, size: S(9), colour: muted(t), align: al === 'centre' ? 'centre' : 'left' }));
            });
          } };
        });
      }
      case 'contents': {
        const list = toc ?? [];
        return [{ h: S(28), draw: (x, yy) => c.text(b.title, x, yy + S(20), { font: head.b, size: S(16), colour: t.head }) },
          ...list.filter((e) => e.lvl <= 2).map((e) => ({ h: S(17), draw: (x, yy, ww) => {
            const ind = e.lvl === 2 ? S(14) : 0, size = S(e.lvl === 1 ? 11 : 10);
            const tw = c.text(e.text, x + ind, yy + S(12), { font: e.lvl === 1 ? body.b : body.r, size, colour: t.ink });
            c.line(x + ind + tw + 4, yy + S(12), x + ww - S(22), yy + S(12), t.line, 0.5, '1 2');
            c.text(String(e.page), x + ww, yy + S(12), { font: body.r, size, colour: t.ink, align: 'right' });
          } })), { h: S(10), draw: () => {} }];
      }
      case 'action': {
        // Its words on one line, smaller where they would run past the button.
        const size = Math.min(S(13), (w - S(30)) / Math.max(1, c.width(b.text, 1, body.b))), bw = Math.min(w, c.width(b.text, size, body.b) + S(40));
        return [{ h: S(44) + (b.more ? S(16) : 0), draw: (x, yy, ww) => {
          const bx = al === 'centre' ? x + (ww - bw) / 2 : x;
          c.rect(bx, yy + S(6), bw, S(30), t.accent);
          c.text(b.text, bx + bw / 2, yy + S(6) + S(19.5), { font: body.b, size, colour: readable(t.accent), align: 'centre' });
          if (b.more) c.text(b.more, al === 'centre' ? x + ww / 2 : x, yy + S(52), { font: body.r, size: S(9), colour: muted(t), align: al });
        } }];
      }
      case 'centre': return b.blocks.flatMap((x) => atomsOf(x, w, 'centre'));
      case 'caption': return b.text ? lineAtoms(b.text, w, { f: body.i, size: S(8.5), colour: muted(t), al: 'centre', after: S(8) }) : [];
      case 'split': {
        // The picture on its side, the blocks beside it, as tall as the taller.
        const half = (w - S(14)) / 2, inner = b.blocks.flatMap((x) => atomsOf(x, half, al === 'centre' ? 'centre' : 'left'));
        const ih = inner.reduce((s2, a) => s2 + a.h, 0), ph = Math.max(ih, half * 1.1 * (piece ? pics : 0.8 * pics));
        if (tooTall(ph)) return [pictureAtom({ shape: 'wide', size: 'half', side: b.side, about: b.about, caption: '' }, w), ...b.blocks.flatMap((x) => atomsOf(x, w, al))];
        return [{ h: ph + S(10), draw: (x, yy, ww) => {
          const px = b.side === 'right' ? x + ww - half : x, tx = b.side === 'right' ? x : x + half + S(14);
          c.rect(px, yy, half, ph, soft(t, 0.13));
          const is = Math.min(half, ph) * 0.45;
          c.icon(iconFor(b.about, t.name), px + half / 2 - is / 2, yy + ph / 2 - is / 2, is, mix(t.accent, t.paper, 0.25));
          let by = yy + (ph - ih) / 2;
          for (const a of inner) { a.draw(tx, by, half); by += a.h; }
        } }];
      }
      case 'tag': {
        // A name tag: the event small at its top, the name large in its middle, the role under it, a border to cut on;
        // every tag the same height, so they line up two to a row.
        const th = S(96), ns = Math.min(S(26), (w - S(24)) / Math.max(1, c.width(b.name, 1, head.b)));
        return [{ h: th + S(10), draw: (x, yy, ww) => {
          c.rect(x, yy, ww, th, 'FFFFFF', t.line, 0.8);
          c.rect(x, yy, ww, S(6), t.band ?? t.accent);
          if (b.event) c.text(b.event, x + ww / 2, yy + S(20), { font: body.b, size: S(8.5), colour: t.accent, align: 'centre' });
          c.text(b.name, x + ww / 2, yy + th / 2 + ns * 0.4, { font: head.b, size: ns, colour: t.head, align: 'centre' });
          if (b.role) c.text(b.role, x + ww / 2, yy + th / 2 + ns * 0.4 + S(16), { font: body.r, size: S(9.5), colour: muted(t), align: 'centre' });
        } }];
      }
      case 'panel': {
        // A panel of a colour (the look's accent where none is named), its words in what reads on it.
        // (A section asked to stand out: a pale tint of the accent, its heading in its own colour.)
        const named = b.soft ? mix(t.accent, t.paper, 0.86) : /#?([0-9a-f]{6})\b/i.exec(b.colour)?.[1]?.toUpperCase() ?? colourAsks(b.colour).main[0] ?? t.accent;
        const on = readable(named), keep = { ink: t.ink, head: t.head, accent: t.accent };
        const inks = b.soft ? keep : { ink: on, head: on, accent: on };
        Object.assign(t, inks);
        const inner = b.blocks.flatMap((x) => atomsOf(x, w - S(28), al));
        Object.assign(t, keep);
        const h = inner.reduce((s2, a) => s2 + a.h, 0) + S(24);
        if (tooTall(h)) return b.blocks.flatMap((x) => atomsOf(x, w, al));
        return [{ h: h + S(8), draw: (x, yy, ww) => {
          c.rect(x, yy, ww, h, named);
          Object.assign(t, inks);
          let by = yy + S(12);
          for (const a of inner) { a.draw(x + S(14), by, ww - S(28)); by += a.h; }
          Object.assign(t, keep);
        } }];
      }
      // A foot block at the top level goes to the page's foot (below); one left inside another block, in its place.
      case 'bottom': return footBlocks.includes(b) ? [] : b.blocks.flatMap((x) => atomsOf(x, w, al));
      case 'group': return b.blocks.flatMap((x) => atomsOf(x, w, al));
      case 'columns': return [{ columns: true, n: b.n, blocks: b.blocks, h: 0, draw: () => {} }];
      case 'pagebreak': return [{ h: 0, breakAfter: true, draw: () => {} }];
      case 'footer': footer = inl(b.blocks.map((x) => (x.type === 'para' ? x.lines.map(plain).join(' ') : '')).join(' ')) || footer; return [];
      case 'header': header = inl(b.blocks.map((x) => (x.type === 'para' ? x.lines.map(plain).join(' ') : '')).join(' ')) || header; return [];
      case 'cover': case 'sidebar': return [];
      // A part of the model's own naming ("::: Member Attendance", "::: Quote of the Month"): its name as a small heading
      // over what is in it (the name was lost, 2026-11-07).
      case 'unknown': { unknown.push(b.name); const label = unknownLabel(b); return [...(label && b.blocks.length ? atomsOf({ type: 'heading', level: 3, runs: [{ t: label }] }, w, al) : []), ...b.blocks.flatMap((x) => atomsOf(x, w, al))]; }
      default: unknown.push(b.type); return [];
    }
  };
  const readable = (hex) => (lum(hex) > 0.55 ? '1A1A1A' : 'FFFFFF');

  function tableAtoms(b, w) {
    const head = b.head.map((x) => inl(plain(x))), rows = b.rows.map((r) => r.map((x) => inl(plain(x))));
    const n = Math.max(head.length, ...rows.map((r) => r.length));
    const size = S(n > 5 ? 8.2 : 9.5), pad = S(6);
    // (A column with nothing in it isn't one of numbers: a sign-up sheet's "Shirt size" was set to the right.)
    const num = Array.from({ length: n }, (_, i) => rows.some((r) => String(r[i] ?? '').trim()) && rows.every((r) => !r[i] || /^[\s£$€¥%+\-−(),.\d]+[kmbKMB%]?\)?$/.test(r[i])));
    // A table to fill in (its rows blank, a sign-up sheet's): its columns of one width, not its headings' (the Name
    // column was the narrowest).
    const empty = rows.length > 0 && rows.every((r) => r.every((x) => !String(x ?? '').trim()));
    const want = Array.from({ length: n }, (_, i) => (empty ? 1 : Math.max(c.width(head[i] ?? '', size, body.b), ...rows.map((r) => c.width(r[i] ?? '', size, body.r))) + 2 * pad));
    const total = want.reduce((s, v) => s + v, 0);
    // Too wide for the page: each column its longest word first, the room left shared by what each wants beyond that
    // (a meal plan's "Breakfast" column, just over a fair share, was squeezed to a third of it by the long cells).
    const widths = total <= w ? want.map((v) => (v * w) / total) : (() => {
      const words = (x, f) => String(x ?? '').split(/\s+/).reduce((m, wd) => Math.max(m, c.width(wd, size, f)), 0);
      const least = Array.from({ length: n }, (_, i) => Math.min(want[i], (empty ? 0 : Math.max(words(head[i], body.b), ...rows.map((r) => words(r[i], body.r)))) + 2 * pad));
      const floor = least.reduce((s, v) => s + v, 0);
      if (floor >= w) return least.map((v) => (v * w) / floor);
      const extra = want.map((v, i) => v - least[i]), more = extra.reduce((s, v) => s + v, 0);
      return least.map((v, i) => v + (more ? (extra[i] / more) * (w - floor) : 0));
    })();
    // What the columns say: a status column's cells tinted by how things stand, a change column's signed figures
    // green or red, a totals row bold over a rule.
    const statusCol = head.map((h) => STATUS_HEAD.test(h)), changeCol = head.map((h) => CHANGE_HEAD.test(h));
    const row = (cells, k) => {
      const total = k >= 0 && k === rows.length - 1 && TOTAL_ROW.test(cells[0] ?? ''); // the last row only ("Total revenue" first in the 4B's metrics was no total)
      const fontOf = k < 0 || total ? body.b : body.r;
      // A word too wide for its column ("Wednesday" in a chore chart's narrow day column ran into "Thursday"): that
      // cell's words set smaller to fit, down to 60%.
      const sizes = cells.map((x, i) => { const room = widths[i] - 2 * pad, wide = Math.max(0, ...c.wrap(x ?? '', size, room, fontOf).map((l) => c.width(l, size, fontOf))); return wide > room ? Math.max(size * 0.6, (size * room) / wide) : size; });
      const ls = cells.map((x, i) => c.wrap(x ?? '', sizes[i], widths[i] - 2 * pad, fontOf));
      // A blank row (a sign-up sheet's) tall enough to write in.
      const blank = k >= 0 && cells.every((x) => !String(x ?? '').trim());
      const h = blank ? S(24) : Math.max(1, ...ls.map((l, i) => l.length * sizes[i] / size)) * size * 1.3 + 2 * pad * 0.8;
      return { h, draw: (x, yy) => {
        const all = widths.reduce((s, v) => s + v, 0);
        if (k < 0) c.rect(x, yy, all, h, t.tableHead ?? t.accent);
        else if (total) { c.rect(x, yy, all, h, mix(t.paper, t.ink, 0.07)); c.line(x, yy, x + all, yy, t.ink, 0.8); }
        else if (k % 2 === 1) c.rect(x, yy, all, h, t.zebra ?? mix(t.paper, t.ink, 0.04));
        let cx = x;
        ls.forEach((l, i) => {
          let colour = k < 0 ? t.tableHeadInk ?? 'FFFFFF' : t.ink;
          if (k >= 0 && statusCol[i] && statusTone(cells[i])) { const tone = TONE[statusTone(cells[i])]; c.rect(cx, yy, widths[i], h, mix(t.paper, tone, 0.14)); colour = mix(tone, '000000', 0.15); }
          else if (k >= 0 && changeCol[i]) { const ch = changeOf(cells[i]); if (ch.dir) colour = TONE[ch.verdict]; }
          // A box to tick ("[ ]", "[x]": a chore chart's cells), drawn in the middle of its cell.
          const box = k >= 0 && /^\s*\[([ xX✓✔]?)\]\s*$/.exec(cells[i] ?? '');
          if (box) {
            const bs = size * 0.95, bx = cx + (widths[i] - bs) / 2, by = yy + (h - bs) / 2;
            c.rect(bx, by, bs, bs, 'FFFFFF', t.box ?? t.ink, 0.8);
            if (box[1].trim()) c.line(bx + 1.5, by + bs * 0.55, bx + bs * 0.4, by + bs - 1.5, t.accent, 1.2), c.line(bx + bs * 0.4, by + bs - 1.5, bx + bs - 1.2, by + 1.5, t.accent, 1.2);
          } else l.forEach((s, j) => c.text(s, num[i] ? cx + widths[i] - pad : cx + pad, yy + pad * 0.8 + sizes[i] * (1.05 + j * 1.3), { font: fontOf, size: sizes[i], colour, align: num[i] ? 'right' : 'left' }));
          cx += widths[i];
        });
        if (k >= 0) c.line(x, yy + h, x + all, yy + h, mix(t.paper, t.line, 0.7), 0.4);
      } };
    };
    const out = [...(head.length ? [{ ...row(head, -1), keep: true }] : []), ...rows.map((r, k) => row(r, k))];
    if (out.length) out.at(-1).h += S(10);
    // A short table kept whole.
    const all = out.reduce((s2, a) => s2 + a.h, 0);
    if (out.length > 1 && all < (H - 2 * M) * 0.4) return [{ h: all, draw: (x, yy, ww) => { let by = yy; for (const a of out) { a.draw(x, by, ww); by += a.h; } } }];
    return out;
  }

  function chartAtom(b, w) {
    const labels = b.rows.map((r) => r[0] ?? ''), series = Math.max(1, (b.head.length || (b.rows[0]?.length ?? 2)) - 1);
    const vals = b.rows.map((r) => Array.from({ length: series }, (_, s) => Number(String(r[s + 1] ?? '').replace(/[^\d.\-]/g, '')) || 0));
    // Stacked: each column the sum of its series, the total over it.
    const stacked = b.kind === 'stacked' && series > 1;
    const max = Math.max(1e-9, ...(stacked ? vals.map((v) => v.reduce((a, x) => a + Math.max(0, x), 0)) : vals.flat())), ch = S(150), lh = b.title ? S(18) : 0;
    const colours = [t.accent, t.head, mix(t.accent, t.paper, 0.45), mix(t.head, t.paper, 0.45)];
    return { h: lh + ch + S(30) + (series > 1 ? S(14) : 0), draw: (x, yy, ww) => {
      if (b.title) c.text(b.title, x, yy + S(12), { font: body.b, size: S(10.5), colour: t.head });
      const top = yy + lh, bx = x + S(30), bw = ww - S(34), base = top + ch;
      if (b.kind === 'pie') {
        const tot = vals.reduce((s, v) => s + v[0], 0) || 1, r = ch / 2 - S(4), cx = x + r + S(6), cy = top + ch / 2;
        let a0 = -Math.PI / 2;
        vals.forEach((v, k) => {
          const a1 = a0 + (2 * Math.PI * v[0]) / tot, pts = [[cx, cy]];
          for (let a = a0; a < a1; a += 0.05) pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
          pts.push([cx + r * Math.cos(a1), cy + r * Math.sin(a1)]);
          c.op(`${rg(mix(colours[k % 2], t.paper, Math.floor(k / 2) * 0.3))} ${pts.map(([px, py], i) => `${n2(px)} ${n2(H - py)} ${i ? 'l' : 'm'}`).join(' ')} h f`);
          c.rect(cx + r + S(20), top + S(6) + k * S(15), S(9), S(9), mix(colours[k % 2], t.paper, Math.floor(k / 2) * 0.3));
          c.text(`${labels[k]} (${Math.round((100 * v[0]) / tot)}%)`, cx + r + S(34), top + S(14) + k * S(15), { font: body.r, size: S(9), colour: t.ink });
          a0 = a1;
        });
        return;
      }
      for (let g = 0; g <= 4; g++) {
        const gy = base - (ch * g) / 4;
        c.line(bx, gy, bx + bw, gy, mix(t.paper, t.ink, g ? 0.1 : 0.4), g ? 0.3 : 0.7);
        c.text(fmt((max * g) / 4), bx - S(4), gy + S(3), { font: body.r, size: S(7.5), colour: muted(t), align: 'right' });
      }
      const step = bw / Math.max(1, labels.length);
      if (b.kind === 'line') {
        for (let s = 0; s < series; s++) {
          const pts = vals.map((v, k) => [bx + step * (k + 0.5), base - (ch * v[s]) / max]);
          c.op(`${pts.map(([px, py], i) => `${n2(px)} ${n2(H - py)} ${i ? 'l' : 'm'}`).join(' ')} ${n2(1.8)} w ${rgbStroke(colours[s % 4])} S`);
          for (const [px, py] of pts) c.rect(px - 2, py - 2, 4, 4, colours[s % 4]);
        }
      } else if (stacked) {
        const bwid = step * 0.6;
        vals.forEach((v, k) => {
          let acc = 0;
          v.forEach((val, s) => {
            const h = (ch * Math.max(0, val)) / max;
            c.rect(bx + step * k + step * 0.2, base - acc - h, bwid, h, colours[s % 4]);
            acc += h;
          });
          c.text(fmt(v.reduce((a, x) => a + x, 0)), bx + step * k + step / 2, base - acc - S(3), { font: body.b, size: S(7.5), colour: t.ink, align: 'centre' });
        });
      } else {
        const bwid = (step * 0.7) / series;
        vals.forEach((v, k) => v.forEach((val, s) => {
          const h = (ch * Math.max(0, val)) / max;
          c.rect(bx + step * k + step * 0.15 + s * bwid, base - h, bwid - 1, h, colours[s % 4]);
          if (series === 1) c.text(fmt(val), bx + step * k + step / 2, base - h - S(3), { font: body.r, size: S(7.5), colour: t.ink, align: 'centre' });
        }));
      }
      labels.forEach((l, k) => c.text(c.wrap(l, S(8), step - 2, body.r)[0] ?? '', bx + step * (k + 0.5), base + S(12), { font: body.r, size: S(8), colour: t.ink, align: 'centre' }));
      if (series > 1) b.head.slice(1).forEach((name, s) => { c.rect(bx + s * S(90), base + S(20), S(8), S(8), colours[s % 4]); c.text(name, bx + s * S(90) + S(12), base + S(27), { font: body.r, size: S(8), colour: t.ink }); });
    } };
  }
  // A roadmap: each item's name on the left, its milestone (a diamond) or span (a bar) on a line of time with ticks,
  // the date beside it; the item that matters in the accent colour.
  function timelineAtom(b, w) {
    const rowH = S(17), lh = b.title ? S(18) : 0, head = S(18), size = S(8.5);
    const labelW = Math.min(w * 0.34, Math.max(...b.items.map((it) => c.width(it.label, size, it.key ? body.b : body.r))) + S(10));
    const from = Math.min(...b.items.map((it) => it.start)), to = Math.max(...b.items.map((it) => it.end ?? it.start));
    const span = Math.max(1, to - from), pad = Math.max(2, span * 0.04);
    const step = span <= 70 ? 7 : span <= 200 ? 14 : span <= 500 ? 30.44 : 91.3;
    const name = (day) => { const dt = new Date(day * 864e5); return step > 20 ? `${MONTHS[dt.getUTCMonth()][0].toUpperCase()}${MONTHS[dt.getUTCMonth()].slice(1)}` : `${MONTHS[dt.getUTCMonth()][0].toUpperCase()}${MONTHS[dt.getUTCMonth()].slice(1)} ${dt.getUTCDate()}`; };
    return { h: lh + head + b.items.length * rowH + S(12), draw: (x, yy, ww) => {
      if (b.title) c.text(b.title, x, yy + S(12), { font: body.b, size: S(10.5), colour: t.head });
      const x0 = x + labelW, x1 = x + ww - S(70), top = yy + lh;
      const X = (day) => x0 + ((day - (from - pad)) * (x1 - x0)) / (span + 2 * pad);
      const bottom = top + head + b.items.length * rowH;
      // Ticks: a light line down the rows each step, its date over it.
      const first = step > 20 ? Date.UTC(new Date(from * 864e5).getUTCFullYear(), new Date(from * 864e5).getUTCMonth(), 1) / 864e5 : from;
      for (let d = first; d <= to + pad; d += step) {
        if (d < from - pad) continue;
        c.line(X(d), top + head - S(3), X(d), bottom, mix(t.paper, t.ink, 0.1), 0.4);
        c.text(name(d), X(d), top + S(11), { font: body.r, size: S(7.5), colour: muted(t), align: 'centre' });
      }
      c.line(x0, top + head - S(3), x1, top + head - S(3), mix(t.paper, t.ink, 0.35), 0.6);
      b.items.forEach((it, k) => {
        const cy = top + head + k * rowH + rowH / 2, colour = it.key ? t.accent : mix(t.ink, t.paper, 0.45);
        c.text(it.label, x, cy + size * 0.35, { font: it.key ? body.b : body.r, size, colour: it.key ? t.head : t.ink });
        let after;
        if (it.end !== null) {
          const a = X(it.start), e = Math.max(X(it.end), a + 2);
          c.rect(a, cy - S(4.5), e - a, S(9), it.key ? mix(t.paper, t.accent, 0.35) : mix(t.paper, t.ink, 0.08), colour, 0.6);
          after = e;
        } else {
          const cx = X(it.start), r = S(4.6);
          c.op(`${rg(colour)} ${n2(cx)} ${n2(H - cy + r)} m ${n2(cx + r)} ${n2(H - cy)} l ${n2(cx)} ${n2(H - cy - r)} l ${n2(cx - r)} ${n2(H - cy)} l h f`);
          after = cx + r;
        }
        c.text(it.when, after + S(5), cy + S(3), { font: it.key ? body.b : body.r, size: S(7.5), colour: it.key ? t.head : muted(t) });
      });
    } };
  }
  const rgbStroke = (hex) => `${[0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255).toFixed(3)).join(' ')} RG`;
  const fmt = (v) => (Math.abs(v) >= 1000 ? `${+(v / 1000).toFixed(1)}k` : `${+v.toFixed(Math.abs(v) < 10 ? 1 : 0)}`);

  function pictureAtom(b, w) {
    // What the picture shows, else what the document is about, else the look's own; a title naming a particular
    // subject before a picture's long description (pictures.js's PARTICULAR; in a photo's frame too since a dental
    // brochure's showed its "smiling family", 2026-11-07).
    const subject = (b) => b.icon ?? pictureIcon(b.about, doc.title) ?? iconFor(b.about, t.name);
    // On a design (a poster, an invitation, a card, a menu): no photo, so no empty photo frame; its subject drawn as an
    // emblem in a ring, between two rules (a pale box with a small icon looked unfinished on every one, 2026-11-07).
    if ((piece && !b.size) || b.emblem) {
      const grow = b.emblemSize === 'big' ? 1.45 : b.emblemSize === 'small' ? 0.6 : 1;
      const d = Math.min(w * (b.emblem && !piece ? 0.22 : 0.42 * grow), (page.bottom - page.top) * (b.emblem && !piece ? 0.13 : 0.24 * grow)) * Math.max(0.55, Math.min(1.4, pics));
      const cap = b.caption ? c.wrap(b.caption, S(8.5), w * 0.8, body.i) : [];
      return { h: d + S(14) + cap.length * S(11.5), draw: (x, yy, ww) => {
        const cx = x + ww / 2, cy = yy + d / 2 + S(4), r = d / 2;
        c.line(x + ww * 0.08, cy, cx - r - S(10), cy, mix(t.accent, t.paper, 0.4), 0.6);
        c.line(cx + r + S(10), cy, x + ww * 0.92, cy, mix(t.accent, t.paper, 0.4), 0.6);
        c.circle(cx, cy, r, soft(t, 0.12), mix(t.accent, t.paper, 0.35), 1.2);
        const is = r * 1.1;
        c.icon(subject(b), cx - is / 2, cy - is / 2, is, t.parts?.icons ?? t.accent);
        cap.forEach((l, k) => c.text(l, cx, yy + d + S(16) + k * S(11.5), { font: body.i, size: S(8.5), colour: muted(t), align: 'centre' }));
      } };
    }
    const ratio = { tall: 1.25, square: 1, small: 0.75, banner: 0.3, full: 0.75, wide: 0.56 }[b.shape] ?? 0.56;
    const share = { icon: 0.12, quarter: 0.25, third: 0.34, half: 0.5, whole: 1 }[b.size] ?? (b.shape === 'small' ? 0.5 : 1);
    const pw = w * share, ph = Math.min(pw * ratio * pics, (page.bottom - page.top) * (b.shape === 'full' ? 0.85 : 0.55));
    const cap = b.caption ? c.wrap(b.caption, S(8.5), pw, body.i) : [];
    return { h: ph + cap.length * S(11.5) + S(12), draw: (x, yy, ww) => {
      const side = b.side ?? (align === 'centre' || (share < 1 && !b.size) ? 'centre' : 'left');
      const px = side === 'centre' ? x + (ww - pw) / 2 : side === 'right' ? x + ww - pw : x;
      c.rect(px, yy, pw, ph, soft(t, 0.13));
      const is = Math.min(ph * 0.5, pw * 0.35);
      c.icon(subject(b), px + pw / 2 - is / 2, yy + ph / 2 - is / 2, is, mix(t.accent, t.paper, 0.25));
      cap.forEach((l, k) => c.text(l, side === 'centre' ? px + pw / 2 : px, yy + ph + S(11) + k * S(11.5), { font: body.i, size: S(8.5), colour: muted(t), align: side === 'centre' ? 'centre' : 'left' }));
    } };
  }

  // --- Placing: the main flow into its frames (columns), page by page ---
  const mainW = IW - (sideW ? sideW + gap : 0);
  const colW = (n, width = mainW) => (width - (n - 1) * gap) / n;
  // Room the footnotes take at a page's foot.
  const noteH = (ids) => ids.reduce((s, id) => s + c.wrap(`[${id}] ${notesById[id]}`, S(8), mainW, body.r).length * S(10.5), 0) + (ids.length ? S(10) : 0);
  let frame = { col: 0, n: cols, top: y, x: LX };
  const fx = () => frame.x + frame.col * (colW(frame.n) + gap);
  const nextFrame = () => {
    if (frame.col + 1 < frame.n) { frame.col++; y = frame.top; return; }
    page = newPage();
    frame = { col: 0, n: frame.n, top: page.top, x: LX };
    y = page.top;
  };
  const room = () => page.bottom - noteH(page.notes) - y;
  const place = (a, w) => {
    if (a.breakAfter) { page = newPage(); frame = { col: 0, n: cols, top: page.top, x: LX }; y = page.top; return; }
    const extra = a.refs?.length ? noteH([...page.notes, ...a.refs]) - noteH(page.notes) : 0;
    if (a.h + extra > room() && y > frame.top + 1) nextFrame();
    if (a.refs?.length) page.notes.push(...a.refs.filter((r) => !page.notes.includes(r)));
    if (a.heading) headings.push({ ...a.heading, page: pages.length });
    a.draw(fx(), y, w);
    y += a.h;
    // (Placed whole though it didn't fit, as the first in its frame is: past the page's foot. A piece's fit counts it as
    // a page more: an A6 card's picture under a large title ran off the page, 2026-11-07.)
    if (y > page.bottom + 1) overflowed = true;
    if (pages.length !== lowPage) { lowPage = pages.length; low = 0; }
    low = Math.max(low, y);
  };
  // How far down the page any column has reached (the foot goes under the deepest, not the last, column).
  let low = 0, lowPage = 0, overflowed = false;
  const flow = (atoms) => {
    for (let k = 0; k < atoms.length; k++) {
      const a = atoms[k];
      if (a.columns) { columnsGroup(a); continue; }
      // A heading kept with what follows it.
      if (a.keep && atoms[k + 1] && a.h + Math.min(atoms[k + 1].h, S(40)) > room() && y > frame.top + 1) nextFrame();
      place(a, colW(frame.n));
    }
  };
  // A ::: columns block: its atoms at a column's width, balanced across the columns on the room left on the page.
  const columnsGroup = (g) => {
    const w = colW(g.n), atoms = [];
    // A list item's lines as one piece, so a column never begins inside one.
    for (const a of g.blocks.flatMap((b) => atomsOf(b, w, g.al ?? 'left'))) {
      const p = atoms.at(-1);
      if (a.cont && p && !p.heading) atoms[atoms.length - 1] = { ...p, h: p.h + a.h, draw: (x, yy, ww) => { p.draw(x, yy, ww); a.draw(x, yy + p.h, ww); } };
      else atoms.push(a);
    }
    // A page's columns: each section (a heading and what follows it) kept whole where it is short ("Main Plates" was
    // split across a menu's two columns).
    if (g.sections) {
      const merged = [];
      for (const a of atoms) {
        const p = merged.at(-1);
        if (p && !a.heading && p.section && p.h + a.h < room() * 0.9) merged[merged.length - 1] = { ...p, h: p.h + a.h, draw: (x, yy, ww) => { p.draw(x, yy, ww); a.draw(x, yy + p.h, ww); } };
        else merged.push(a.heading ? { ...a, section: true } : a);
      }
      atoms.splice(0, atoms.length, ...merged);
    }
    let at = 0;
    // How many atoms from `from` the columns take at a column height of `h`.
    const takes = (from, h) => {
      let k = from;
      for (let col = 0; col < g.n && k < atoms.length; col++) {
        let yy = 0;
        while (k < atoms.length && (yy + atoms[k].h <= h + 0.5 || yy === 0)) { yy += atoms[k].h; k++; }
      }
      return k - from;
    };
    while (at < atoms.length) {
      const total = atoms.slice(at).reduce((s, a) => s + a.h, 0);
      let target = Math.min(room(), Math.max(total / g.n, ...atoms.slice(at, at + 1).map((a) => a.h)) + S(4));
      // Taller columns till all of it fits where the page has the room (three items in two columns put the third on
      // a page of its own, and a poster that couldn't be one page was shrunk to nothing, 2026-11-07).
      for (let k = 0; k < atoms.length && at + takes(at, target) < atoms.length && target < room(); k++) target = Math.min(room(), target + Math.min(...atoms.slice(at).map((a) => a.h)));
      // Where the rest fits, it is cut into as many columns as it has pieces for, the tallest as short as can be and
      // then the columns as even as can be (filled greedily, a tri-fold's three sections went into two panels and the
      // third stayed empty, 2026-11-07).
      const cuts = at + takes(at, target) >= atoms.length ? evenCuts(atoms.slice(at).map((a) => a.h), g.n, room()) : null;
      const top = y;
      let bottom = top;
      for (let col = 0; col < g.n && at < atoms.length; col++) {
        let yy = top;
        const end = cuts ? at + cuts[col] : Infinity;
        while (at < atoms.length && (cuts ? at < end : yy - top + atoms[at].h <= target + 0.5 || yy === top)) {
          if (atoms[at].heading) headings.push({ ...atoms[at].heading, page: pages.length });
          atoms[at].draw(LX + col * (w + gap), yy, w);
          yy += atoms[at].h;
          at++;
          if (yy - top > room()) break;
        }
        bottom = Math.max(bottom, yy);
      }
      y = bottom + S(6);
      if (at < atoms.length) { page = newPage(); frame = { col: 0, n: cols, top: page.top, x: LX }; y = page.top; }
    }
  };

  // A cover first: its blocks on a page of their own, the title large in the band.
  const cover = doc.blocks.find((b) => b.type === 'cover');
  if (cover) {
    c.rect(0, 0, W, H * 0.62, t.band ?? t.head);
    if (t.pictures && t.band) c.art(t, 0, 0, W, H * 0.62, { x0: M - 6, x1: W - M + 6, y0: H * 0.18, y1: H * 0.5 });
    y = H * 0.3;
    titleBlock(M, W - 2 * M, t.bandInk ?? 'FFFFFF', mix(t.bandInk ?? 'FFFFFF', t.band ?? t.head, 0.2));
    y = H * 0.66;
    flow(cover.blocks.flatMap((b) => atomsOf(b, W - 2 * M)));
    page = newPage();
    frame = { col: 0, n: cols, top: page.top, x: M };
    y = page.top;
  }
  const mark = c.mark();
  // Columns asked of a piece, or of what fits on one page ("put it in two columns" on a menu, 2026-11-07: it all fit
  // in the first and the second stayed empty): what comes before the first heading across the page, the rest
  // balanced across the columns, set as the page sets it.
  const firstHead = doc.blocks.findIndex((b) => b.type === 'heading');
  const balance = cols > 1 && !sideW && !doc.blocks.some((b) => b.type === 'columns' || b.type === 'pagebreak') && (piece || doc.blocks.flatMap((b) => atomsOf(b, colW(cols))).reduce((n, a) => n + a.h, 0) <= room() * cols);
  if (balance) {
    // (A brochure's cover is a panel, its picture in the first column: across the page it pushed a panel off it.)
    // (A research poster's too: a picture asked for above its columns took half an A3 page, 2026-11-07.)
    const lead = firstHead > 0 && !/brochure|\b(research|academic|scientific|conference|science|thesis|honours) posters?\b/i.test(meta.type ?? '') ? doc.blocks.slice(0, firstHead) : [];
    frame = { ...frame, n: 1 };
    flow(lead.flatMap((b) => atomsOf(b, colW(1))));
    columnsGroup({ n: cols, blocks: doc.blocks.slice(lead.length), al: align, sections: true });
    frame = { ...frame, n: cols };
  } else flow(doc.blocks.flatMap((b) => atomsOf(b, colW(frame.n))));
  if (lowPage === pages.length) y = Math.max(y, low);
  let end = y;
  // What sits at the page's foot: under the flow on its last page (a page more if there's no room).
  const foot = doc.blocks.filter((b) => b.type === 'bottom').flatMap((b) => b.blocks.flatMap((x) => atomsOf(x, IW)));
  let footTop = page.bottom;
  if (foot.length) {
    const fh = foot.reduce((s2, a) => s2 + a.h, 0);
    if (y + fh + S(10) > page.bottom) { page = newPage(); y = page.top; end = y; }
    footTop = page.bottom - fh;
  }
  // Drawn after a piece is centred (which moves what was drawn before it).
  const drawFoot = () => { let fy = footTop; for (const a of foot) { a.draw(LX, fy, IW); fy += a.h; } };

  // The side column: on the first page of the body, beside the main flow, onto the next pages as it runs on.
  if (sideBlocks.length) {
    const sx = W - M - sideW;
    let sp = cover ? 1 : 0, sy = startY;
    const side = sideBlocks.flatMap((b) => [...(b.title ? atomsOf({ type: 'heading', level: 3, runs: [{ t: b.title }] }, sideW - S(16), 'left') : []), ...b.blocks.flatMap((x) => atomsOf(x, sideW - S(16), 'left'))]);
    c.withPage(sp, () => c.rect(sx, sy - S(6), sideW, pages[sp].bottom - sy + S(6), soft(t, 0.07)));
    for (const a of side) {
      if (sy + a.h > pages[sp].bottom) {
        sp++;
        if (sp >= pages.length) { newPage(); }
        sy = pages[sp].top;
        c.withPage(sp, () => c.rect(sx, sy - S(6), sideW, pages[sp].bottom - sy + S(6), soft(t, 0.07)));
      }
      c.withPage(sp, () => a.draw(sx + S(8), sy, sideW - S(16)));
      sy += a.h;
    }
  }

  // A piece sits in the middle of the room it has.
  // (Side: the column beside the panel in the middle of its room; bold: its words in the middle of the room under the
  // title, which stays at the top.)
  if (piece && centre && pages.length === 1) c.shift(banner || arrange !== 'centred' ? mark : top0, (footTop - end) / 2);
  drawFoot();

  // Running header and footer, page numbers, footnotes.
  pages.forEach((p, i) => c.withPage(i, () => {
    if (header && !(i === 0 && banner)) c.text(header, W - M, M * 0.6 + 4, { font: body.r, size: 8, colour: muted(t), align: 'right' });
    if (footer) c.text(footer, M, H - M * 0.55, { font: body.r, size: 8, colour: muted(t) });
    if (numbers && pages.length > 1) c.text(`${i + 1} / ${pages.length}`, W - M, H - M * 0.55, { font: body.r, size: 8, colour: muted(t), align: 'right' });
    if (p.notes.length) {
      let ny = p.bottom - noteH(p.notes) + S(6);
      c.line(M, ny, M + 80, ny, t.line, 0.5);
      for (const id of p.notes) ny = c.para(`[${id}] ${notesById[id]}`, M, ny + 1, mainW, { font: body.r, size: S(8), colour: muted(t), leading: 1.3 });
    }
  }));
  return { bytes: c.bytes(), pages: pages.length + (overflowed && piece ? 1 : 0), unknown, headings };
}

function lum(hex) {
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(String(hex).slice(i, i + 2), 16) / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** A reply in the schema as a PDF (its bytes), the look as written unless `theme` is given. */
export const schemaPdf = (text, theme = null) => docPdf(parseDoc(text), theme).bytes;

/**
 * A reply in the schema as plain Markdown, for a Word document, slides or a sheet: the blocks' words kept (a tile as
 * "**value** label", a callout's or chart's title as a bold line, a picture as its caption, a pull quote as a quote,
 * an action in bold) and the ::: lines and the header left out.
 */
/** The document as the page has it, after its own changes (headings numbered, a section moved or taken out, a title or
 *  subtitle asked for), as plain Markdown: a Word document's view was made from the reply's words and showed none of
 *  them (2026-11-07: "number the headings" numbered the file's, not the view's). */
export function docMarkdown(doc) {
  const md = (rs) => (rs ?? []).map((r) => (r.c ? `\`${r.t}\`` : r.b && r.i ? `***${r.t}***` : r.b ? `**${r.t}**` : r.i ? `*${r.t}*` : r.t)).join('');
  const cell = (x) => (Array.isArray(x) ? md(x) : String(x ?? '')).replace(/\|/g, '\\|');
  const out = [];
  if (doc.title) out.push(`# ${doc.title}`);
  if (doc.subtitle) out.push(doc.subtitle);
  out.push('');
  const list = (b, depth = 0) => b.items.forEach((it, k) => { out.push(`${'  '.repeat(depth)}${b.ordered ? `${(b.start ?? 1) + k}.` : '-'} ${it.lines.map(md).join(' ')}`); if (it.sub) list(it.sub, depth + 1); });
  const walk = (bs) => { for (const b of bs) {
    switch (b.type) {
      case 'heading': out.push(`${'#'.repeat(Math.min(6, b.level))} ${md(b.runs)}`, ''); break;
      case 'para': out.push(b.lines.map(md).join('  \n'), ''); break;
      case 'list': list(b); out.push(''); break;
      case 'table': case 'chart': {
        const head = b.head ?? [];
        if (b.type === 'chart' && b.title) out.push(`**${b.title}**`, '');
        if (head.length || b.rows?.length) out.push(`| ${head.map(cell).join(' | ')} |`, `|${head.map(() => '---').join('|')}|`, ...(b.rows ?? []).map((r) => `| ${r.map(cell).join(' | ')} |`), '');
        break;
      }
      case 'quote': out.push(`> ${b.text ?? ''}`, ...(b.by ? [`> — ${b.by}`] : []), ''); break;
      case 'fields': out.push(...b.fields.map(([k, v]) => `${k ? `**${k}:** ` : ''}${v}  `), ''); break;
      case 'stats': out.push(...b.tiles.map((x) => `- **${x.value}** ${x.label ?? ''}`), ''); break;
      case 'signature': for (const p of b.people) out.push(`______________________  ${p}`, ''); break;
      case 'action': out.push(`**${b.text}**`, ''); break;
      case 'picture': if (b.caption) out.push(`*${b.caption}*`, ''); break;
      case 'caption': if (b.text) out.push(`*${b.text}*`, ''); break;
      case 'rule': out.push('---', ''); break;
      // (A table of contents asked for, and where a new page begins: in the Word view and the words too, 2026-11-07.)
      case 'contents': {
        const heads = doc.blocks.filter((x) => x.type === 'heading' && x.level <= 2).map((x) => md(x.runs));
        if (heads.length) out.push(`**${b.title || 'Contents'}**`, '', ...heads.map((h, k) => `${k + 1}. ${h}`), '');
        break;
      }
      case 'pagebreak': out.push('---', ''); break;
      case 'header': case 'footer': case 'cover': break;
      default: {
        const label = b.type === 'unknown' ? unknownLabel(b) : b.title;
        if (label && b.blocks?.length) out.push(`**${label}**`, '');
        if (b.blocks) walk(b.blocks);
        else if (b.lines) out.push(b.lines.map(md).join('  \n'), '');
      }
    }
  } };
  walk(doc.blocks);
  // (A line to write on as a rule of dashes: underscores are Markdown's emphasis, and the Text view showed "__".)
  return out.join('\n').replace(/\n{3,}/g, '\n\n').replace(/_{3,}/g, (m) => '—'.repeat(Math.max(6, Math.ceil(m.length / 2))));
}

export function schemaMarkdown(text) {
  const { meta, body } = front(text);
  const out = [], stack = [];
  if (meta.title && !/^\s*#\s/m.test(body)) out.push(`# ${meta.title}`, '');
  for (const line of body.split('\n')) {
    const open = OPEN.exec(line);
    if (open && !CLOSE.test(line)) {
      const name = ALIAS[open[1].toLowerCase()] ?? 'unknown', args = open[2].replace(/^\|\s*/, '').replace(/\s*\|\s*$/, '').split(/\s+\|\s+/).map((x) => x.trim()).filter(Boolean);
      stack.push(name);
      if ((name === 'callout' || name === 'chart' || name === 'sidebar') && args.length) out.push(`**${args.filter((a) => !/^(note|tip|warning|info|important|caution|bar|line|pie|column|donut)$/i.test(a)).join(' — ') || args[0]}**`, '');
      // A picture's caption, not what it shows (the Word view printed "A warm, dimly lit room with vintage art deco
      // furniture…" under a poster's opening, 2026-11-07).
      else if (name === 'picture') { const words = args.filter((a) => !/^(wide|tall|square|full|small|banner|icon|quarter|third|half|whole|left|right|centre|center|\s)+$/i.test(a)); if (words.length > 1) out.push(`*${words.at(-1)}*`, ''); }
      else if (name === 'action' && args.length) out.push(`**${args.join(' — ')}**`, '');
      else if (name === 'caption' && args.length) out.push(`*${args.join(' — ')}*`, '');
      else if (name === 'timeline') { if (args.length) out.push(`**${args[0]}**`, ''); out.push('| Item | When |', '|---|---|'); stack[stack.length - 1] = 'timeline-rows'; }
      else if (name === 'quote' && args.length) stack[stack.length - 1] = `quote|${args[0]}`;
      continue;
    }
    if (CLOSE.test(line)) {
      const top = stack.pop();
      if (top?.startsWith('quote|')) out.push(`> — ${top.slice(6)}`);
      out.push('');
      continue;
    }
    const inside = stack.at(-1) ?? '';
    if (inside === 'stats') { const m = /^(\s*[-*]\s+)(.+?)\s*\|\s*(.+)$/.exec(line); if (m) { out.push(`${m[1]}**${m[2]}** ${m[3]}`); continue; } }
    if (inside.startsWith('quote') && line.trim()) { out.push(`> ${line.replace(/^\s*>\s?/, '')}`); continue; }
    if (inside === 'timeline-rows') { const m = /^\s*[-*]\s+(.+?)\s*\|\s*(.+)$/.exec(line); if (m) { out.push(`| ${m[1]} | ${m[2]} |`); continue; } }
    if (inside === 'signature') { const m = /^\s*[-*]\s+(.+)$/.exec(line); if (m) { out.push(`______________________  ${m[1]}`, ''); continue; } }
    if (BREAK.test(line)) continue;
    out.push(line);
  }
  return out.join('\n').replace(/^\s*\[\^(\w+)\]:\s*/gm, '[$1] ').replace(/\[\^(\w+)\]/g, '[$1]').replace(/\n{3,}/g, '\n\n').trim();
}

// --- What the models are told ---

/** The chat model's note for a document in the schema (short: the 0.8B reads it with every request for one). */
export const SCHEMA_NOTE = `(Write the document itself in this format and nothing else: a header between --- lines with its type and, where asked, its look, colours or page; then Markdown: a # title, a short subtitle line, ## headings, lists, tables, - [ ] for things to tick. Blocks Markdown lacks go between ::: lines, where they suit it: ::: stats (- value | label), ::: chart bar | title (a table under it), ::: callout tip | title, ::: columns 2, ::: picture wide | what it shows | caption, ::: split right | what the picture shows, ::: panel colour, ::: quote | who said it, ::: fields (- Key: value), ::: signature (- Name, role), ::: action button words, ::: bottom (what sits at the foot). For slides, a ## heading for each slide. Say what each part is, never where it goes or how big: the page is laid out for you. For example:
---
type: flyer
look: party
---
# Summer Fun Run
Saturday 14 June · Riverside Park

::: picture wide | runners crossing a finish line
:::

Join us for a 5 km run for all ages, with a medal for everyone who finishes.

::: fields
- Start: 10am
- Entry: £5, children free
:::

::: action Sign up at the school office
:::

Fill it from the request above, not from this example; a short [placeholder] where the request doesn't say. Say nothing about how to make, style, save or print it.)`;

/** The note for a model answering alone (the 2B and 4B; 2026-11-07, the user: "I expect high quality", "this is mostly
 *  just for designs, ask follow ups and see if it follows instructions"). SCHEMA_NOTE is the 0.8B's, short and in a
 *  shorthand the 4B copied ("::: stats (- 60% | Brown Material)", the content lost). A note with an example of each
 *  part had its values copied ("colours: navy and gold" on a poster nobody asked to colour), and one of every kind in
 *  slots left a menu without its prices and an invitation without a title: so the model is shown the shape of the one
 *  kind asked for (`what`: the page's forms.js kind or printed piece), in slots it fills. */
const SKELETONS = {
  menu: `# <the restaurant's name>
<a line about its food>

<a sentence welcoming the diner>

## <a course>
- **<dish>** - <what is in it> <its price>
- **<dish>** - <what is in it> <its price>

## <the next course>
- **<dish>** - <what is in it> <its price>

Prices are the request's, or fair ones for the place where it asks for prices and gives none.

::: bottom
<opening hours, address or bookings, as the request gives them>
:::`,
  poster: `# <the event's name>
<what it is, in a line>

<two or three short sentences that make people want to come>

::: picture wide | <what the picture shows>
:::

::: fields
- When: <day, date and time>
- Where: <the place>
- <another detail the request gives, such as the price>: <its value>
:::

::: bottom
<how to book or get in touch>
:::`,
  invitation: `# <the person and the occasion>
<a line under it>

<a warm sentence or two inviting the guest>

::: picture wide | <what the picture shows>
:::

::: fields
- Date: <the day and date>
- Time: <the time>
- Place: <the place>
:::

<how to reply, and by when>`,
  card: `# <the greeting>
<a line under it>

<a warm message of a few sentences, for the person it is to>

<who it is from>`,
  certificate: `# Certificate of <what it is for>
Presented to

## <the person's name>

<what they did to earn it, in a sentence>

<the date>

::: signature
- <name, role>
- <name, role>
:::`,
  slides: `# <the deck's title>
<a line under it>

As many slides as the request asks for, or about one for each minute of a talk.

## <a slide's title>
- <a point that carries a fact, figure, step or example>
- <another point>
- <another point>

## <the next slide's title>
- <a point>

A slide with numbers can have one of these in place of points:
::: stats
- <figure> | <what it counts>
:::
::: chart bar | <title>
| <label> | <number> |
:::`,
  // (A business card got the report's shape: the 4B wrote a report about the card, with a chart of its phone number.)
  businesscard: `# <the person's name>
<their role or business>

::: fields
- Phone: <the phone number>
- Email: <the email>
- Web: <the web address, if the request gives one>
:::`,
  // (A school concert's programme got the report's: its six performances as tiles of "[placeholder]".)
  programme: `# <the event's name>
<the date, time and place>

<a sentence welcoming the audience>

## <Programme, or the part of the day>
1. <the item or performer, with its time if given>
2. <the next>
3. <the next>

::: bottom
<thanks, or what happens after>
:::`,
  // (A banana bread recipe card got the report's: its ingredients as tiles and a chart of the baking time.)
  recipe: `# <the dish>
<a line about it>

<a sentence or two about the dish>

::: fields
- Serves: <how many>
- Prep: <the time>
- Cook: <the time>
:::

## Ingredients
- <amount> <ingredient>
- <amount> <ingredient>

## Method
1. <a step, in a full sentence>
2. <the next step>`,
  letter: `# <the subject>
<the sender's name and details, as the request gives them>

<the date>

Dear <the person>,

<the letter, in a few paragraphs>

<a closing, such as Yours sincerely>
<the sender's name>`,
  invoice: `# Invoice <its number>
<the business's name>

::: fields
- Date: <the date>
- To: <the client>
- Due: <the date it is due>
:::

| Item | Qty | Price | Amount |
|---|---|---|---|
| <an item> | <how many> | <its price> | <the amount> |
| Total | | | <the total> |

<how to pay>`,
  // (A chore chart got a running order, a sign-up sheet a poster's shape, 2026-11-07.)
  chart: `# <the chart's title>
<who or what it is for>

| <chore, task or time> | <a column for each day, person or week the request names> |
|---|---|
| <a chore> | [ ] |
| <another> | [ ] |

<a line on how it is used, if it helps>`,
  signup: `# <the event's name>: sign-up sheet
<what it is for, and where to hand it in>

| Name | <a thing to fill in> | <another thing to fill in> |
|---|---|---|
| | | |`,
  tags: `# <the event's name>

## <a person's name>
<their role or organisation, if the request gives it>

## <the next person's name>
<their role or organisation, if the request gives it>`,
  cv: `# <the person's name>
<the role they want>

<a short profile, in two or three sentences>

## Experience
### <role> - <where>, <years>
- <something they achieved there>

## Skills
- <a skill>

## Education
- <a qualification, where and when>`,
  // A brochure: a cover and its panels (2026-11-07: a tri-fold was laid out as a one-page poster).
  brochure: `# <its name>
<a line under it>

::: picture wide | <what the cover shows>
:::

## <a section: what it is or offers>
<a short paragraph>

## <another section>
- <a point>

## <how to find or reach it>
::: fields
- <a detail the request gives>
:::`,
  // An infographic: a few points, each in a few words and a sentence or two (2026-11-07: the 4B wrote recycling at
  // home as an event poster, with "When: Every Sunday" and "Where: Your Home Kitchen").
  infographic: `# <the topic>
<a line under it>

## <a first point, in a few words>
<one or two short sentences>

## <a second point>
<one or two short sentences>

## <a third point>
<one or two short sentences>

::: callout tip | <a tip>
<one sentence>
:::`,
  // A seating plan: each table and its seats (2026-11-07: the 4B drew a grid of guest groups against tables, "Left
  // Side", "(3)", with a guide to using it).
  seating: `# <the event: its seating plan>
<a line under it: the date or the venue, where the request gives them>

## Table 1
- <a guest's name the request gives, else [guest]>
- <one line for each seat at the table>

## Table 2
- <one line for each seat>

<a ## Table section for every table asked for, each with a line for every seat; nothing else>`,
  // A book's or an album's cover: its title, who made it, what it shows (2026-11-07: a novel's cover came back as an
  // event poster, with a date, a venue and a price).
  cover: `# <the title>
<by the author or artist>

::: picture full | <what the cover shows>
:::

<a short line: the tagline>`,
  // A label or a tag: what it is, who made it, a few details (2026-11-07: a jam label came back as a greeting card,
  // "Dear Friend, … With all my love").
  label: `# <what it is: the product's name>
<a short line: its flavour, or who made it>

::: fields
- <a detail the request gives: Made by, Date, Weight, Ingredients, Best before>
:::`,
  // A research poster: the sections research has, in columns (2026-11-07: "an academic research poster for my honours
  // thesis… with introduction, methods, results and conclusion" was written as an argumentative essay, none of them).
  research: `# <the research title>
<the researcher's name as given, else [your name]; the university or department as given, else [university]>

## Introduction
<the question, why it matters and what is known, in two or three sentences>

## Methods
- <how the data were gathered: where, when, how much>
- <how they were analysed>

## Results
::: stats
- <a figure the request gives, else [figure]> | <what it measures>
- <another, else [figure]> | <what it measures>
:::
<what was found, in two or three sentences, with no figures the request doesn't give>

## Conclusion
<what it means, its limits, and what should come next>

## References
- <a source: author, year, title; only ones you know exactly, else [source]>`,
  // An essay is prose (2026-11-07: the 4B's university essay had tiles and a chart of made-up figures, and no
  // references).
  essay: `# <the title: the question it answers>

<an introduction: the question, why it matters, and the essay's argument in a sentence or two>

## <a part of the argument>
<paragraphs in full sentences: a claim, the reasoning and evidence for it, and what it shows>

## <the strongest objection, and why it falls short>
<paragraphs in full sentences>

## Conclusion
<what the argument has shown, in a paragraph>

## References
- <a source the essay draws on: author, year, title; only ones you know exactly, else [source]>`,
  report: `# <the title>
<a line under it>

<an opening paragraph: its subject and its main point>

## <a section>
<paragraphs in full sentences, with specific facts and figures>

A section with numbers can have one of these:
::: stats
- <figure> | <what it counts>
:::
::: chart bar | <title>
| <label> | <number> |
:::
| <column> | <column> |
|---|---|
| <value> | <value> |`,
};
const SKELETON_OF = { research: 'research', brochure: 'brochure', infographic: 'infographic', seating: 'seating', cover: 'cover', label: 'label', essay: 'essay', tags: 'tags', chart: 'chart', signup: 'signup', ticket: 'poster', menu: 'menu', flyer: 'poster', poster: 'poster', invitation: 'invitation', card: 'card', certificate: 'certificate', cv: 'cv', businesscard: 'businesscard', programme: 'programme', agenda: 'programme', itinerary: 'programme', planner: 'chart', recipe: 'recipe', letter: 'letter', invoice: 'invoice' };
/** The note for a model answering alone, for the kind asked for (`what`: forms.js's kind or the printed piece; `kind`:
 *  the file). */
export function schemaNoteAlone(what, kind, { revise = false } = {}) {
  const shape = kind === 'pptx' ? 'slides' : SKELETON_OF[what] ?? 'report';
  // A change to the document before: no skeleton (it has its document; given one, the 4B rewrote its card along it
  // and copied a slot's words into it, "A warm message of a few sentences, for the person it is to: …").
  if (revise) return `(Write the document itself and nothing else, in this format, the same as before: its header between --- lines, then Markdown, other parts between ::: lines with what is in them on the lines between.

Colours, fonts, sizes and where things go are set by the page: never write them into the document's words. Never make up people's names, quotes, phone numbers, emails or web addresses: a short [placeholder] instead. Say nothing about how to make, style, save or print it.)`;
  return `(Write the document itself and nothing else, in this format. The <…> are slots to fill from the request; copy nothing else from this note.

---
type: <what it is: ${shape === 'report' ? 'report, handout, newsletter, letter, ...' : shape === 'essay' ? 'essay' : shape === 'label' ? 'label' : shape === 'cover' ? 'cover' : shape === 'seating' ? 'seating plan' : shape === 'infographic' ? 'infographic' : shape === 'brochure' ? 'brochure' : shape === 'research' ? 'research poster' : ({ businesscard: 'business card', tags: 'name tags', signup: 'sign-up sheet', ticket: 'ticket', flyer: 'flyer', planner: 'chart' })[what] ?? ({ businesscard: 'business card', tags: 'name tags', signup: 'sign-up sheet' })[shape] ?? shape}>
look: <the one that suits it: party (birthdays, children), elegant (weddings, formal), artdeco (1920s, galas, jazz), festive (Christmas), winter (snow), autumn (harvest, Halloween), garden (spring, flowers), ocean (the beach, the sea), outdoors (camping, hiking), kitchen (food), modern (business), plain>
---
${SKELETONS[shape]}

A part that isn't Markdown opens with a ::: line naming it and closes with a ::: line; what is in it goes on the lines between, never on the ::: line. If the request names colours, a page size or columns, put them in the header as it names them.

Colours, fonts, sizes and where things go are set by the page: never write them into the document's words. Use what the request gives, and write the rest in full: ideas, descriptions, suggestions, real books, dishes or places. Only people's names, dates, times, addresses, quotes, phone numbers, emails and web addresses the request doesn't give are a short [placeholder]. No buttons: this is a printed file. Say what each part is, never where it goes or how big: the page lays it out. Say nothing about how to make, style, save or print it.)`;
}
/** The note for a document of no known kind (a report), as tests and the page's checks read it. */
export const SCHEMA_NOTE_ALONE = schemaNoteAlone(null, 'pdf');

/** The note the worker adds to a request for a document in the layout schema (`doc`: the page's document info; `alone`:
 *  a model answering without packages, the 2B and 4B, which gets the fuller note; the 0.8B the short one its package
 *  learnt). */
export function schemaDocNote(doc, question = '', alone = false) {
  const kind = doc?.kind;
  // A model answering alone (the 2B and 4B) gets the fuller note (SCHEMA_NOTE_ALONE), the 0.8B the short one its
  // package learnt.
  let note = alone ? schemaNoteAlone(doc.what, kind, { revise: !!doc.revise }) : SCHEMA_NOTE;
  // References asked for where the shape has none ("a report on sleep deprivation… with references": the 4B wrote
  // none, 2026-11-07): a section of them at the end.
  if (!doc.revise && /\b(references?|sources|citations?|bibliography|cite|cited|works cited|reference list)\b/i.test(String(question ?? '')) && !/## References/.test(note)) note = note.replace(/\)\s*$/, ' The request asks for references: end with ## References, each an author, year and title you know exactly, else [source].)');
  // A change to the document before: the change said again where the model starts writing, the rest kept (asked to
  // "add a line saying featuring the Sam Okafor Trio", the 4B wrote the poster back unchanged, 2026-11-07).
  // A change to one part of a long document: that part alone, rewritten, which the page puts back (2026-11-07: asked
  // to change an essay's introduction, the 4B wrote all of it again, unchanged, in three minutes).
  if (doc.revise && doc.part) {
    const asked = String(question ?? '').trim().replace(/\s+/g, ' ').slice(0, 400);
    return `\n\n(Rewrite only this part of the document, with this change made: "${asked}". Reply with the new part alone, in Markdown, as it will stand in the document: no title, no header, no heading of its own, nothing before or after it.\n\nThe part as it is now:\n\n${doc.part})`;
  }
  if (doc.revise) {
    const asked = String(question ?? '').trim().replace(/\s+/g, ' ').slice(0, 400);
    note = note.replace(/^\(Write the document itself( and nothing else)?, in this format|^\(Write the document itself in this format/, `(Write the whole document again with this change made: "${asked}". Make that change in the document itself (a list as - lines, a line as its own line), never by writing the request into it, and keep everything else as it was. Write it$1, in this format`);
  }
  return `\n\n${note}`;
}


/** The teacher's guide to the schema (Qwen3-8B writes the training documents with it). */
export const SCHEMA_GUIDE = `You write documents in a layout format. Your whole reply is the document: a header between --- lines, then the document in Markdown with a few extra blocks. The page is laid out for you from what each part is.

The header's keys (leave out any you don't need):
type: what it is, in a word or two (report, newsletter, flyer, poster, invitation, card, menu, certificate, letter, cv, checklist, brochure, one-pager, programme, itinerary, agenda, invoice, study guide, handout, recipe, slides, ...)
look: exactly one of modern, elegant, outdoors, ocean, kitchen, party, festive, winter, garden, autumn, artdeco, plain
colours: only if the request asks for colours: one or two colour names or #hex codes
page: only if not A4: A5, letter, square, A4 landscape, postcard, business card
columns: 2 only for a newsletter or article with long paragraphs
backdrop: only for a poster or flyer that has a photo behind everything: what the photo shows

After the header: a # title, then a subtitle line if it has one, then the content: ## headings, paragraphs, - lists, 1. steps, - [ ] checklist items, | tables |. Where the content has them, these blocks, each opened by a ::: line and closed by a ::: line:
::: stats (key figures, a "- value | label" line each; where it moved, "| ▲ 615 vs target" or "| ▼ 3.4 pts" after it)
::: chart bar | its title (bar, stacked, line or pie; a table of labels and numbers inside, a column a series)
::: timeline | its title (a roadmap: "- Item | Nov 20" for a date, "- Item | Jan 11 to Mar 5" for a span, **bold** the one that matters)
::: callout tip | its title (note, tip, warning, info or important: an aside in a box)
::: columns 2 (what is inside set in two columns)
::: sidebar | its title (a column beside the main text: a CV's skills, a newsletter's dates)
::: picture wide | what it shows | a caption (the picture's shape: wide, tall, square or banner)
::: split right | what the picture shows (that picture on one side, what is inside beside it)
::: panel colour (what is inside on a coloured panel)
::: quote | who said it (a pull quote)
::: fields (details as "- Key: value" lines: date, time, venue, price, contact)
::: signature (lines to sign, a "- Name, role" line each)
::: contents (a table of contents, for a long report)
::: action the button's words (a call to action)
::: bottom (what goes at the foot of the page: an address, small print)

An example, for a request for a flyer for a pottery class:
---
type: flyer
look: garden
---
# Clay Days
Beginners' pottery on Thursday evenings

::: picture wide | hands shaping a bowl on a potter's wheel
:::

Learn to throw, glaze and fire your own pots in a friendly six-week course. All clay and tools are included.

::: fields
- Starts: Thursday [date], 7–9pm
- Where: [venue]
- Cost: [price] for six weeks
:::

::: action Book your place
:::

::: bottom
[Studio name] · [phone] · [website]
:::

Rules:
- Write real content for this request: what it says, in full. Use the names, dates, prices and places the request gives; where it doesn't give one that the document needs (a person's name, a date, an address, a phone number, an email, a website, a price), write a short [placeholder] in brackets. Never make up contact details or prices.
- Headings name the content ("What to bring", "Lineup"), never the blocks or their places ("Call to action", "Bottom of the page", "Sidebar").
- Never give positions, sizes in units, fonts or layout instructions, and nothing outside the document.
- A poster, flyer, invitation, card, certificate or ticket is short and fits one page: a title, a few lines, fields, perhaps a picture and an action; at most two headings.
- A report or newsletter uses stats, a chart, callouts, quotes, columns and tables only where its content has them.
- An essay or assignment is prose: an introduction with its argument, ## sections of reasoning and evidence, a conclusion and ## References; no stats, charts or callouts, and no figures or sources you can't name exactly.
- A checklist is "- [ ] item" lines, a few words each, under ## group headings; no backdrop.
- A letter is a letter: the date, the address, Dear …, its paragraphs, a sign-off; no title banner, no blocks but ::: fields for the address and ::: signature.
- Slides (a presentation, a deck): type: slides; the # title and a subtitle line are the cover; then a ## heading for each slide, five to eight of them, each with two to five short bullet points or one block (stats, a chart, a quote, a picture, a split, a callout) and a line or two.`;
