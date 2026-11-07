// Layouts for documents with a form (forms.js), as PDFs (2026-11-06; the user: "Come up and test and design as many
// ideas as you can. Pull from examples too"). Each is laid out from what its parts are, after the way such things are
// made: a card folds (its front a picture and the greeting, its inside the message); an invitation sets the names
// large and the date between rules, the reply at its foot; a CV has its name and contact over a main column of jobs
// (dates set right) and a side column of skills; an invoice works out its own sums; a menu centres its courses between
// rules; a recipe sets its ingredients beside numbered steps; a flyer is a headline, its details by icons and an
// action; a certificate is framed, landscape, with a seal and lines to sign; a letter is a letter; an itinerary is a
// timeline a day; an agenda works out when each item starts. The look (themes.js) colours them all.

import { parse, plain } from './md.js';
import { RG, clean, n2, pdfFile, pdfText, poly, rg, widthOf, wrap } from './pdf-kit.js';
import { artShapes, iconShapes, pdfShapes, star } from './pictures.js';
import { mix, palette } from './themes.js';

export const SIZES = { A4: [595.28, 841.89], A5: [419.53, 595.28], A4L: [841.89, 595.28] };

// Markdown's inline marks left out (the layouts set their own weights).
const inline = (s) => String(s ?? '').replace(/\*\*(.+?)\*\*/g, '$1').replace(/__(.+?)__/g, '$1').replace(/(?<![\w*])\*(?!\s)(.+?)\*(?!\w)/g, '$1').replace(/`([^`]*)`/g, '$1').trim();
// A field's value, or '' where it is empty or says there is none.
const value = (fields, key) => {
  const v = inline(fields?.[key] ?? '');
  return /^(none|n\/?a|-|—|null|no|not applicable)$/i.test(v) ? '' : v;
};

// A page to draw on, its y measured from the top (as the layouts think of it); text is cleaned of emoji and wrapped
// by the font's widths.
export function canvas(size) {
  const [W, H] = Array.isArray(size) ? size : SIZES[size] ?? SIZES.A4;
  const pages = [];
  let ops = null;
  const c = {
    W, H,
    page() { ops = []; pages.push(ops); return c; },
    count: () => pages.length,
    // Drawing on another page (the CV's side column goes on page one after its main column has run on).
    withPage(i, fn) { const keep = ops; ops = pages[i]; try { fn(); } finally { ops = keep; } },
    op(s) { if (s) ops.push(s); },
    fill(hex) { ops.push(`${rg(hex)} 0 0 ${n2(W)} ${n2(H)} re f`); },
    rect(x, y, w, h, fill, stroke = null, lw = 0.8) {
      ops.push(`${fill ? rg(fill) : ''} ${stroke ? `${RG(stroke)} ${lw} w` : ''} ${n2(x)} ${n2(H - y - h)} ${n2(w)} ${n2(h)} re ${fill && stroke ? 'B' : fill ? 'f' : 'S'}`);
    },
    // A filled circle (four Bézier quarters), its centre at (cx, cy) from the top; `stroke` draws its ring instead.
    circle(cx, cy, r, fill, stroke = null, lw = 0.8) {
      const k = 0.5523 * r, X = cx, Y = H - cy;
      ops.push(`${fill ? rg(fill) : ''} ${stroke ? `${RG(stroke)} ${lw} w` : ''} ${n2(X + r)} ${n2(Y)} m ${n2(X + r)} ${n2(Y + k)} ${n2(X + k)} ${n2(Y + r)} ${n2(X)} ${n2(Y + r)} c ${n2(X - k)} ${n2(Y + r)} ${n2(X - r)} ${n2(Y + k)} ${n2(X - r)} ${n2(Y)} c ${n2(X - r)} ${n2(Y - k)} ${n2(X - k)} ${n2(Y - r)} ${n2(X)} ${n2(Y - r)} c ${n2(X + k)} ${n2(Y - r)} ${n2(X + r)} ${n2(Y - k)} ${n2(X + r)} ${n2(Y)} c ${fill && stroke ? 'B' : fill ? 'f' : 'S'}`);
    },
    line(x1, y1, x2, y2, colour, lw = 0.8, dash = null) {
      ops.push(`${RG(colour)} ${lw} w ${dash ? `[${dash}] 0 d ` : ''}${n2(x1)} ${n2(H - y1)} m ${n2(x2)} ${n2(H - y2)} l S${dash ? ' [] 0 d' : ''}`);
    },
    // One line of text with its baseline at y; `spacing` between letters; returns its width.
    text(s, x, y, { font = 'F1', size = 11, colour = '1A1A1A', align = 'left', spacing = 0, words = 0 } = {}) {
      const t = clean(String(s ?? ''));
      if (!t) return 0;
      const w = widthOf(t, size, font) + spacing * Math.max(0, [...t].length - 1) + words * (t.split(' ').length - 1);
      const xx = align === 'centre' ? x - w / 2 : align === 'right' ? x - w : x;
      // The letter spacing set every time: a PDF keeps it from one text to the next.
      ops.push(`BT ${rg(colour)} /${font} ${size} Tf ${spacing} Tc ${n2(words)} Tw ${n2(xx)} ${n2(H - y)} Td (${pdfText(t)}) Tj ET`);
      return w;
    },
    width: (s, size, font = 'F1', spacing = 0) => { const t = clean(String(s ?? '')); return widthOf(t, size, font) + spacing * Math.max(0, [...t].length - 1); },
    wrap: (s, size, width, font = 'F1') => wrap(clean(String(s ?? '')), size, width, font).filter((l, i, a) => l || i < a.length - 1),
    // Wrapped text from y (its first line's top); returns the y under its last line.
    para(s, x, y, width, { font = 'F1', size = 11, colour = '1A1A1A', align = 'left', leading = 1.38, spacing = 0 } = {}) {
      for (const l of c.wrap(s, size, width, font)) {
        y += size * leading;
        c.text(l, align === 'centre' ? x + width / 2 : align === 'right' ? x + width : x, y - size * (leading - 1) * 0.5, { font, size, colour, align, spacing });
      }
      return y;
    },
    paraHeight: (s, width, size, font, leading = 1.38) => c.wrap(s, size, width, font).length * size * leading,
    // Shapes (pictures.js) drawn through `map`, which takes their points to the page's (y from the top).
    shapes(list, map) { if (list.length) ops.push(pdfShapes(list, (p) => { const [x, y] = map(p); return [x, H - y]; })); },
    icon(name, x, y, size, colour) { c.shapes(iconShapes(name, colour), ([px, py]) => [x + (px * size) / 100, y + (py * size) / 100]); },
    // A banner's picture in a box (x, y top-left, w by h), drawn in its own frame (y up from the box's foot), kept in it.
    art(t, x, y, w, h, clear = null) {
      const list = artShapes(t, w, h, clear);
      if (!list.length) return;
      ops.push(`q ${n2(x)} ${n2(H - y - h)} ${n2(w)} ${n2(h)} re W n ${pdfShapes(list, ([px, py]) => [x + px, H - y - h + py])} Q`);
    },
    // Two short rules with a small diamond between them, centred at (cx, y).
    ornament(cx, y, half, colour, gap = 10) {
      c.line(cx - half, y, cx - gap, y, colour, 0.6);
      c.line(cx + gap, y, cx + half, y, colour, 0.6);
      ops.push(`${rg(colour)} ${poly([[cx, H - y + 3.5], [cx + 3.5, H - y], [cx, H - y - 3.5], [cx - 3.5, H - y]])} f`);
    },
    frame(t, inset = 18) {
      // (Its weight asked for: "make the border thicker".)
      const k = t.layout?.frame === 'thick' ? 3 : t.layout?.frame === 'thin' ? 0.5 : 1;
      if (t.frame === 'double' || !t.frame) {
        c.rect(inset, inset, W - 2 * inset, H - 2 * inset, null, t.line, 0.6 * k);
        c.rect(inset + 4 * Math.max(1, k * 0.7), inset + 4 * Math.max(1, k * 0.7), W - 2 * inset - 8 * Math.max(1, k * 0.7), H - 2 * inset - 8 * Math.max(1, k * 0.7), null, t.line, 0.6 * k);
      } else ops.push(`${RG(t.line)} ${n2(1.2 * k)} w ${t.frame === 'dashed' ? '[5 4] 0 d ' : ''}${n2(inset)} ${n2(inset)} ${n2(W - 2 * inset)} ${n2(H - 2 * inset)} re S [] 0 d`);
    },
    // A link's area (x, y top-left, w by h), opening `url` (pdfFile writes it as an annotation).
    link(x, y, w, h, url) { (ops.links ??= []).push({ x0: x, y0: H - y - h, x1: x + w, y1: H - y, url }); },
    // What is drawn from `mark` on is moved down by dy (to sit a block in the middle of the room it has).
    mark: () => ops.length,
    shift(from, dy) { if (dy > 1) { ops.splice(from, 0, `q 1 0 0 1 0 ${n2(-dy)} cm`); ops.push('Q'); } },
    bytes: () => pdfFile(pages, W, H),
  };
  return c.page();
}

// The body's blocks (md.js), and its sections by ## heading: [{ title, blocks }] (what comes before the first, title '').
const blocksOf = (body) => parse(String(body ?? ''));
function sections(body) {
  const out = [{ title: '', blocks: [] }];
  for (const b of blocksOf(body)) {
    if (b.type === 'heading' && b.level <= 2) out.push({ title: inline(plain(b.runs)), blocks: [] });
    else out.at(-1).blocks.push(b);
  }
  return out.filter((s) => s.title || s.blocks.length);
}
// A block's lines as plain text: a paragraph's lines, a list's items, a table's rows.
function linesOf(b) {
  if (b.type === 'para') return b.lines.map((l) => inline(plain(l)));
  if (b.type === 'list') return b.items.flatMap((it) => [it.lines.map((l) => inline(plain(l))).join(' '), ...(it.sub ? linesOf(it.sub) : [])]);
  if (b.type === 'heading') return [inline(plain(b.runs))];
  if (b.type === 'table') return [b.head, ...b.rows].map((r) => r.map((c) => inline(plain(c))).join(' · '));
  if (b.type === 'code') return b.code.split('\n');
  return [];
}
const allLines = (body) => blocksOf(body).flatMap((b) => (b.type === 'heading' ? [] : linesOf(b))).filter((l) => l.trim());

// A body's paragraphs (and quotes, lists) as text, for a message: "Dear Grandma," and its lines kept apart.
const muted = (t) => mix(t.ink, t.paper, 0.4);

// --- A greeting card: two A5 pages, the front and the inside ---

// The picture at the heart of a card's front, by its occasion.
const OCCASION_ICON = [[/birthday/i, 'cake'], [/christmas|xmas|holiday|festive/i, null], [/wedding|anniversary|engage|valentine|love/i, 'heart'], [/thank/i, 'flower'], [/get well|sorry|sympathy|condolence/i, 'flower'], [/baby|christening/i, 'star'], [/graduat|exam|school/i, 'gradcap'], [/retire|leaving|new job/i, 'briefcase'], [/congrat|well done|achievement/i, 'star'], [/easter|spring/i, 'flower'], [/halloween|autumn/i, 'leaf'], [/new home|house/i, 'house']];
const occasionIcon = (text) => (OCCASION_ICON.find(([re]) => re.test(text)) ?? [null, 'gift'])[1];

function cardLayout(t, f, body, title) {
  const c = canvas('A5'), { W, H } = c;
  // The front: the look's picture over the top two thirds, the occasion's picture large at its heart, the greeting under.
  c.fill(t.paper);
  const greeting = value(f, 'greeting') || title;
  const bh = H * 0.64;
  const icon = occasionIcon(`${value(f, 'occasion')} ${greeting}`);
  if (t.band) {
    c.rect(0, 0, W, bh, t.band);
    c.art({ ...t, art: t.art === 'snow' ? 'snowpines' : t.art }, 0, 0, W, bh);
    const s = 116 * ({ big: 1.3, small: 0.6 }[t.layout?.iconSize] ?? 1);
    if (icon && t.layout?.icon !== 'none') {
      c.op(`${rg(mix(t.band, t.bandInk ?? 'FFFFFF', 0.14))} ${circlePath(W / 2, H - bh * 0.48, s * 0.67)} f`);
      c.icon(icon, W / 2 - s / 2, bh * 0.48 - s / 2, s, t.parts?.icons ?? (t.bandInk === 'FFFFFF' || !t.bandInk ? 'FFFFFF' : t.bandInk));
    }
  } else {
    c.frame(t);
    if (icon) c.icon(icon, W / 2 - 60, bh * 0.42 - 60, 120, t.accent);
    c.ornament(W / 2, bh * 0.42 + 84, 90, t.accent);
  }
  const tf = t.headFont === 'mono' ? 'F8' : t.headFont === 'sans' ? 'F2' : 'F9';
  // A greeting is a few words; a longer one (the 0.8B put a whole message there) is set smaller to fit the front.
  const gs = greeting.length > 70 ? 16 : greeting.length > 40 ? 21 : 28;
  const gl = c.wrap(greeting, gs, W - 70, tf).slice(0, 5);
  let y = bh + (H - bh - gl.length * gs * 1.15) / 2 - 6;
  for (const l of gl) { y += gs * 1.15; c.text(l, W / 2, y, { font: tf, size: gs, colour: t.head, align: 'centre' }); }
  c.ornament(W / 2, y + 16, 60, t.accent);
  // The inside: the message in italic, in the middle of the page, a small picture over it.
  c.page();
  c.fill(t.paper);
  if (t.frame || !t.band) c.frame(t);
  else { c.rect(0, 0, W, 10, t.band); c.rect(0, H - 10, W, 10, t.band); }
  const font = t.bodyFont === 'mono' ? 'F4' : 'F7';
  const paras = blocksOf(body).filter((b) => b.type === 'para' || b.type === 'list').map((b) => linesOf(b).join('\n'));
  const lines = paras.flatMap((p, i) => [...(i ? [''] : []), ...p.split('\n').flatMap((l) => c.wrap(l, 13.5, W - 90, font))]);
  const h = lines.length * 13.5 * 1.55;
  y = Math.max(70, (H - h) / 2);
  c.icon(icon ?? 'star', W / 2 - 16, y - 54, 32, t.accent);
  for (const l of lines) { y += 13.5 * 1.55; if (l) c.text(l, W / 2, y, { font, size: 13.5, colour: t.ink, align: 'centre' }); }
  return c.bytes();
}
const circlePath = (cx, cy, r) => {
  const k = 0.5523 * r;
  return `${n2(cx + r)} ${n2(cy)} m ${n2(cx + r)} ${n2(cy + k)} ${n2(cx + k)} ${n2(cy + r)} ${n2(cx)} ${n2(cy + r)} c ${n2(cx - k)} ${n2(cy + r)} ${n2(cx - r)} ${n2(cy + k)} ${n2(cx - r)} ${n2(cy)} c ${n2(cx - r)} ${n2(cy - k)} ${n2(cx - k)} ${n2(cy - r)} ${n2(cx)} ${n2(cy - r)} c ${n2(cx + k)} ${n2(cy - r)} ${n2(cx + r)} ${n2(cy - k)} ${n2(cx + r)} ${n2(cy)} c`;
};

// --- An invitation: A5, the names large, the date between rules, the reply at the foot ---

const EVENT_ICON = [[/wedding|engage|anniversary/i, 'heart'], [/birthday|party/i, 'cake'], [/baby|christening|shower/i, 'star'], [/dinner|lunch|brunch|supper/i, 'cutlery'], [/graduat/i, 'gradcap'], [/retire|leaving/i, 'briefcase'], [/christmas|xmas|festive/i, 'star'], [/bbq|barbecue|garden/i, 'sun'], [/house|home/i, 'house']];

function invitationLayout(t, f, body, title) {
  const c = canvas('A5'), { W, H } = c;
  c.fill(t.paper);
  const event = value(f, 'event');
  const icon = (EVENT_ICON.find(([re]) => re.test(`${event} ${title}`)) ?? [null, 'star'])[1];
  // The icon where asked (the user: "move the heart to the bottom"), its size and colour as asked.
  const iconAt = t.layout?.icon ?? 'top', scale = { big: 1.6, small: 0.6 }[t.layout?.iconSize] ?? 1;
  let y;
  if (t.band) {
    const bh = H * 0.27, s = 68 * scale;
    c.rect(0, 0, W, bh, t.band);
    c.art(t, 0, 0, W, bh);
    if (iconAt === 'top') c.icon(icon, W / 2 - s / 2, bh / 2 - s / 2, s, t.parts?.icons ?? t.bandInk ?? 'FFFFFF');
    y = bh + 30;
  } else {
    const s = 40 * scale;
    c.frame(t);
    if (iconAt === 'top') c.icon(icon, W / 2 - s / 2, 72 - s / 2, s, t.parts?.icons ?? t.accent);
    y = iconAt === 'top' ? Math.max(118, 72 + s / 2 + 26) : 96;
  }
  const serif = t.headFont !== 'sans' && t.headFont !== 'mono';
  const big = serif ? 'F9' : 'F2', small = serif ? 'F7' : 'F3', plainFont = serif ? 'F5' : 'F1';
  const blockTop = y, from = c.mark();
  const headline = value(f, 'headline');
  if (headline) y = c.para(headline.toUpperCase(), 40, y - 6, W - 80, { font: plainFont, size: 9.5, colour: t.accent, align: 'centre', spacing: 1.6 }) + 6;
  const names = value(f, 'names') || title;
  for (const l of c.wrap(names, 30, W - 70, big)) { y += 36; c.text(l, W / 2, y, { font: big, size: 30, colour: t.head, align: 'centre' }); }
  y += 8;
  const wording = blocksOf(body).filter((b) => b.type === 'para').flatMap(linesOf);
  for (const l of wording) y = c.para(l, 46, y, W - 92, { font: small, size: 12, colour: t.ink, align: 'centre', leading: 1.45 });
  // The date in letter-spaced capitals between two rules, the time under it.
  const date = value(f, 'date');
  if (date) {
    y += 26;
    const w = c.width(date.toUpperCase(), 11, plainFont, 1.4);
    c.text(date.toUpperCase(), W / 2, y, { font: plainFont, size: 11, colour: t.head, align: 'centre', spacing: 1.4 });
    c.line(W / 2 - w / 2 - 44, y - 4, W / 2 - w / 2 - 10, y - 4, t.accent, 0.7);
    c.line(W / 2 + w / 2 + 10, y - 4, W / 2 + w / 2 + 44, y - 4, t.accent, 0.7);
  }
  const time = value(f, 'time');
  if (time) { y += 18; c.text(time, W / 2, y, { font: small, size: 12, colour: t.ink, align: 'centre' }); }
  const place = value(f, 'place'), address = value(f, 'address');
  if (place) { y += 26; c.text(place, W / 2, y, { font: serif ? 'F6' : 'F2', size: 13, colour: t.head, align: 'centre' }); }
  if (address) y = c.para(address, 50, y + 2, W - 100, { font: small, size: 10.5, colour: muted(t), align: 'centre' });
  // The foot: how to reply, and what to wear (and under them the icon, where it was asked to go to the bottom); the
  // block above moved into the middle of the room between.
  const rsvp = value(f, 'rsvp'), dress = value(f, 'dress');
  let foot = H - (t.band ? 40 : 52);
  const low = iconAt === 'bottom' ? { s: 40 * scale, y: foot - 40 * scale + 6 } : null;
  if (low) foot -= low.s + 22;
  const footTop = foot - (rsvp ? 30 : 0) - (dress ? 16 : 0) - 10;
  c.shift(from, (footTop - y - (blockTop - (t.band ? H * 0.27 + 8 : 100))) / 2 - 6);
  if (low) c.icon(icon, W / 2 - low.s / 2, low.y, low.s, t.parts?.icons ?? t.accent);
  if (dress) { c.text(`Dress: ${dress}`, W / 2, foot, { font: small, size: 9.5, colour: muted(t), align: 'centre' }); foot -= 16; }
  if (rsvp) {
    c.text(`RSVP ${rsvp.replace(/^rsvp\s*:?\s*/i, '')}`, W / 2, foot, { font: plainFont, size: 9.5, colour: t.accent, align: 'centre', spacing: 0.6 });
    c.ornament(W / 2, foot - 16, 50, t.accent);
  }
  return c.bytes();
}

// --- A CV: A4, name and contact in a header, a main column of sections, a side column of skills ---

const SIDE = /^(skills?|key skills|languages?|certifications?|certificates?|licen[cs]es?|interests?|hobbies|awards?|tools|technologies|competencies|references?)$/i;
// Dates in a line: "2019 – 2023", "Jan 2020 - Present".
const DATES = /((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*(?:[-–—to]+\s*(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2}|present|current|now|today))?|present)/i;

function cvLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 44, headH = 116;
  const band = t.band ?? t.head, bandInk = t.bandInk ?? 'FFFFFF';
  const sideX = W * 0.66, sideW = W - sideX - M + 10, mainW = sideX - M - 26;
  const header = () => {
    c.fill(t.paper === 'FFFFFF' ? 'FFFFFF' : t.paper);
    c.rect(sideX - 12, 0, W - sideX + 12, H, mix(t.paper, band, 0.06));
  };
  header();
  c.rect(0, 0, W, headH, band);
  c.text(value(f, 'name') || title, M, 50, { font: 'F2', size: 26, colour: bandInk });
  const jobTitle = value(f, 'title');
  if (jobTitle) c.text(jobTitle, M, 72, { font: 'F1', size: 13, colour: mix(bandInk, band, 0.2) });
  // Contact details along the header's foot, each by its icon.
  let x = M;
  for (const [key, icon] of [['email', 'envelope'], ['phone', 'phone'], ['location', 'pin'], ['website', 'globe']]) {
    const v = value(f, key);
    if (!v || x > W - 80) continue;
    c.icon(icon, x, 88, 11, bandInk);
    x += 15 + c.text(v, x + 15, 97, { font: 'F1', size: 9, colour: bandInk }) + 16;
  }
  const secs = sections(body);
  const sideSecs = secs.filter((s) => SIDE.test(s.title)), mainSecs = secs.filter((s) => !SIDE.test(s.title));
  const heading = (s, x0, y0, w) => {
    c.text(s.toUpperCase(), x0, y0, { font: 'F2', size: 10, colour: t.accent === '1A1A1A' ? band : t.accent, spacing: 1.2 });
    c.line(x0, y0 + 6, x0 + w, y0 + 6, t.line, 0.7);
    return y0 + 20;
  };
  // The main column, over as many pages as it takes (the side column on the first).
  let y = headH + 34;
  const room = (h) => {
    if (y + h <= H - 40) return;
    c.page();
    header();
    y = 50;
  };
  for (const s of mainSecs) {
    room(60);
    if (s.title) y = heading(s.title, M, y, mainW);
    for (let i = 0; i < s.blocks.length; i++) {
      const b = s.blocks[i];
      if (b.type === 'heading') {
        // A job (or a course): "Job title — Employer", its dates (in it, or on the line after) set right.
        let role = inline(plain(b.runs)), where = '', when = '';
        const parts = role.split(/\s+[—–|]\s+|\s+-\s+|\s+at\s+/);
        if (parts.length > 1) [role, where] = [parts[0], parts.slice(1).join(' — ')];
        const d = DATES.exec(where) ?? DATES.exec(role);
        if (d) { when = d[1]; where = where.replace(d[0], '').replace(/[(),|—–-]\s*$/, '').replace(/\(\s*\)/, '').trim(); role = role.replace(d[0], '').replace(/[(),|—–-]\s*$/, '').trim(); }
        const next = s.blocks[i + 1];
        if (next?.type === 'para' && next.lines.length <= 2 && (DATES.test(plain(next.lines[0])) || plain(next.lines[0]).length < 70)) {
          const l = inline(plain(next.lines[0]));
          const dd = DATES.exec(l);
          if (dd && !when) when = dd[1];
          const rest = l.replace(dd?.[0] ?? '', '').replace(/^[\s|,·—–-]+|[\s|,·—–-]+$/g, '');
          if (rest) where = where ? `${where} · ${rest}` : rest;
          i++;
        }
        room(48);
        y += 14;
        c.text(role, M, y, { font: 'F2', size: 11.5, colour: t.ink });
        if (when) c.text(when, M + mainW, y, { font: 'F1', size: 9.5, colour: muted(t), align: 'right' });
        if (where) { y += 14; c.text(where, M, y, { font: 'F3', size: 10, colour: t.head === '1A1A1A' ? muted(t) : t.head }); }
        y += 4;
      } else if (b.type === 'list') {
        for (const l of linesOf(b)) {
          const h = c.paraHeight(l, mainW - 14, 10, 'F1', 1.4);
          room(h + 4);
          c.op(`${rg(t.accent === '1A1A1A' ? band : t.accent)} ${circlePath(M + 3, H - y - 9.5, 1.8)} f`);
          y = c.para(l, M + 12, y, mainW - 14, { font: 'F1', size: 10, colour: t.ink, leading: 1.4 }) + 2;
        }
        y += 4;
      } else if (b.type === 'para') {
        for (const l of linesOf(b)) {
          room(c.paraHeight(l, mainW, 10.5, 'F1') + 4);
          y = c.para(l, M, y, mainW, { font: 'F1', size: 10.5, colour: t.ink, leading: 1.45 }) + 6;
        }
      }
    }
    y += 16;
  }
  // The side column on page one, whatever the main column took: each item on its own line, by a small square.
  c.withPage(0, () => {
    let sy = headH + 34;
    for (const s of sideSecs) {
      c.text(s.title.toUpperCase(), sideX, sy, { font: 'F2', size: 10, colour: t.accent === '1A1A1A' ? band : t.accent, spacing: 1.2 });
      c.line(sideX, sy + 6, sideX + sideW, sy + 6, t.line, 0.7);
      sy += 20;
      for (const l of s.blocks.flatMap(linesOf)) {
        for (const part of l.split(/\s*[;·]\s*|,\s+(?=[A-Z])/).filter(Boolean)) {
          c.rect(sideX, sy + 4.5, 4, 4, t.accent === '1A1A1A' ? band : t.accent);
          for (const ln of c.wrap(part, 9.5, sideW - 16, 'F1')) { sy += 13; c.text(ln, sideX + 12, sy, { font: 'F1', size: 9.5, colour: t.ink }); }
          sy += 3;
        }
      }
      sy += 16;
    }
  });
  return c.bytes();
}

// --- An invoice: A4, its sums worked out here ---

// A price or quantity as a number ("£1,200.50", "3 hrs"), or null.
const number = (s) => {
  const m = /-?\d[\d,]*(?:\.\d+)?/.exec(String(s ?? '').replace(/\s/g, ''));
  return m ? Number(m[0].replace(/,/g, '')) : null;
};
const money = (n, cur) => `${n < 0 ? '-' : ''}${cur}${Math.abs(n).toLocaleString('en-GB', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/** An invoice's lines and sums from its table (and its tax field): { items: [{ what, qty, price, amount }], subtotal,
 *  rate, tax, total, currency }. Amounts in pence, so the sums are exact. */
export function invoiceSums(fields, body) {
  const table = blocksOf(body).find((b) => b.type === 'table');
  const text = `${fields?.currency ?? ''} ${body}`;
  const currency = (/[£$€¥₹]/.exec(fields?.currency ?? '') ?? /[£$€¥₹]/.exec(text) ?? [/\b(usd|dollars?)\b/i.test(text) ? '$' : /\b(eur|euros?)\b/i.test(text) ? '€' : '£'])[0];
  const items = [];
  if (table) {
    const head = table.head.map((h) => inline(plain(h)).toLowerCase());
    const col = (re) => head.findIndex((h) => re.test(h));
    const what = Math.max(0, col(/desc|item|service|product|work|detail/));
    const qty = col(/qty|quantity|hours?|hrs|units?|days?|no\.?$|number/);
    const price = col(/price|rate|cost|each|unit/);
    const amount = col(/amount|total|sum|line/);
    for (const r of table.rows) {
      const cell = (i) => (i >= 0 ? inline(plain(r[i] ?? [])) : '');
      const d = cell(what);
      if (!d || /^(sub-?total|total|tax|vat|grand total|balance)/i.test(d)) continue;
      const q = qty >= 0 ? number(cell(qty)) ?? 1 : 1;
      let p = price >= 0 ? number(cell(price)) : null;
      if (p === null && amount >= 0) p = number(cell(amount)) !== null ? number(cell(amount)) / (q || 1) : null;
      if (p === null) continue;
      items.push({ what: d, qty: q, price: p, amount: Math.round(q * p * 100) });
    }
  }
  const subtotal = items.reduce((s, it) => s + it.amount, 0);
  const rate = number(fields?.tax ?? '') ?? 0;
  const tax = Math.round((subtotal * rate) / 100);
  return { items, subtotal, rate, tax, total: subtotal + tax, currency };
}

function invoiceLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 50, band = t.band ?? t.head, accent = t.accent === '1A1A1A' ? band : t.accent;
  c.fill(t.paper);
  c.rect(0, 0, W, 8, band);
  const from = value(f, 'from') || title;
  c.text(from, M, 64, { font: 'F2', size: 20, colour: t.head });
  let y = 64;
  for (const l of value(f, 'from_address').split(/\s*,\s*/).filter(Boolean)) { y += 13; c.text(l, M, y, { font: 'F1', size: 9.5, colour: muted(t) }); }
  c.text('INVOICE', W - M, 66, { font: 'F2', size: 26, colour: accent, align: 'right', spacing: 3 });
  // Its number and dates, right, as a small table.
  let my = 88;
  for (const [label, key] of [['Invoice no.', 'number'], ['Date', 'date'], ['Due', 'due']]) {
    const v = value(f, key);
    if (!v) continue;
    c.text(label, W - M - 120, my, { font: 'F1', size: 9.5, colour: muted(t) });
    c.text(v, W - M, my, { font: 'F2', size: 9.5, colour: t.ink, align: 'right' });
    my += 15;
  }
  y = Math.max(y, my) + 28;
  c.text('BILL TO', M, y, { font: 'F2', size: 8.5, colour: muted(t), spacing: 1.2 });
  y += 16;
  c.text(value(f, 'to') || '[Client]', M, y, { font: 'F2', size: 12, colour: t.ink });
  for (const l of value(f, 'to_address').split(/\s*,\s*/).filter(Boolean)) { y += 13; c.text(l, M, y, { font: 'F1', size: 9.5, colour: muted(t) }); }
  y += 30;
  // The lines: description, quantity, price, amount (worked out here).
  const s = invoiceSums(f, body);
  const cols = [M, W - M - 250, W - M - 160, W - M];
  c.rect(M, y, W - 2 * M, 24, band);
  const headInk = t.tableHeadInk ?? 'FFFFFF';
  c.text('Description', cols[0] + 10, y + 16, { font: 'F2', size: 9.5, colour: headInk });
  c.text('Qty', cols[1] + 40, y + 16, { font: 'F2', size: 9.5, colour: headInk, align: 'right' });
  c.text('Price', cols[2] + 70, y + 16, { font: 'F2', size: 9.5, colour: headInk, align: 'right' });
  c.text('Amount', cols[3] - 10, y + 16, { font: 'F2', size: 9.5, colour: headInk, align: 'right' });
  y += 24;
  s.items.forEach((it, i) => {
    const lines = c.wrap(it.what, 10, cols[1] - cols[0] - 20, 'F1');
    const h = Math.max(24, lines.length * 13 + 11);
    if (i % 2) c.rect(M, y, W - 2 * M, h, mix(t.paper, band, 0.05));
    lines.forEach((l, k) => c.text(l, cols[0] + 10, y + 16 + k * 13, { font: 'F1', size: 10, colour: t.ink }));
    c.text(String(it.qty), cols[1] + 40, y + 16, { font: 'F1', size: 10, colour: t.ink, align: 'right' });
    c.text(money(it.price, s.currency), cols[2] + 70, y + 16, { font: 'F1', size: 10, colour: t.ink, align: 'right' });
    c.text(money(it.amount / 100, s.currency), cols[3] - 10, y + 16, { font: 'F1', size: 10, colour: t.ink, align: 'right' });
    y += h;
  });
  c.line(M, y, W - M, y, t.line, 0.7);
  // The totals, right; the total on the look's colour.
  y += 22;
  const row = (label, v, bold = false) => {
    c.text(label, W - M - 190, y, { font: bold ? 'F2' : 'F1', size: 10, colour: t.ink });
    c.text(v, W - M - 10, y, { font: bold ? 'F2' : 'F1', size: 10, colour: t.ink, align: 'right' });
    y += 18;
  };
  row('Subtotal', money(s.subtotal / 100, s.currency));
  if (s.rate) row(`Tax (${s.rate}%)`, money(s.tax / 100, s.currency));
  y += 4;
  c.rect(W - M - 200, y - 14, 200, 30, band);
  c.text('Total', W - M - 190, y + 5, { font: 'F2', size: 12, colour: headInk });
  c.text(money(s.total / 100, s.currency), W - M - 10, y + 5, { font: 'F2', size: 12, colour: headInk, align: 'right' });
  y += 56;
  const pay = value(f, 'payment');
  if (pay) {
    c.text('PAYMENT', M, y, { font: 'F2', size: 8.5, colour: muted(t), spacing: 1.2 });
    y = c.para(pay, M, y + 4, W - 2 * M - 220, { font: 'F1', size: 10, colour: t.ink });
    y += 10;
  }
  const notes = blocksOf(body).filter((b) => b.type === 'para').flatMap(linesOf);
  for (const l of notes) y = c.para(l, M, y, W - 2 * M - 220, { font: 'F3', size: 9.5, colour: muted(t) });
  c.text('Thank you for your business.', W / 2, H - 46, { font: 'F3', size: 10, colour: muted(t), align: 'centre' });
  return c.bytes();
}

// --- A menu: A4, framed, its courses between rules, its dishes centred ---

function menuLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const serif = t.headFont !== 'sans';
  const big = serif ? 'F9' : 'F2', bold = serif ? 'F6' : 'F2', ital = serif ? 'F7' : 'F3';
  const start = () => { c.fill(t.paper); c.frame({ ...t, frame: t.frame ?? 'double' }, 22); };
  start();
  let y = 70;
  const from = c.mark();
  c.icon('cutlery', W / 2 - 14, y - 26, 28, t.accent);
  y += 22;
  for (const l of c.wrap(value(f, 'title') || title, 32, W - 140, big)) { y += 34; c.text(l, W / 2, y, { font: big, size: 32, colour: t.head, align: 'centre' }); }
  const sub = value(f, 'subtitle');
  if (sub) { y += 20; c.text(sub, W / 2, y, { font: ital, size: 12, colour: t.accent, align: 'centre' }); }
  y += 14;
  c.ornament(W / 2, y, 110, t.accent);
  y += 18;
  for (const s of sections(body)) {
    if (y > H - 140) { c.page(); start(); y = 70; }
    if (s.title) {
      y += 26;
      const w = c.width(s.title.toUpperCase(), 12, bold, 2);
      c.text(s.title.toUpperCase(), W / 2, y, { font: bold, size: 12, colour: t.accent, align: 'centre', spacing: 2 });
      c.line(W / 2 - w / 2 - 50, y - 4, W / 2 - w / 2 - 12, y - 4, t.line, 0.7);
      c.line(W / 2 + w / 2 + 12, y - 4, W / 2 + w / 2 + 50, y - 4, t.line, 0.7);
      y += 6;
    }
    for (const b of s.blocks) {
      for (const raw of b.type === 'list' ? b.items.map((it) => it.lines.map((l) => plain(l)).join(' ')) : b.type === 'para' ? b.lines.map((l) => plain(l)) : []) {
        // "**Dish** — what it is (£12)": the dish bold, the words in italic under it, the price after the dish.
        const m = /^\s*\**([^*—–:]+?)\**\s*(?:[—–:-]\s+|\s*$)([\s\S]*)$/.exec(raw);
        let dish = inline(m ? m[1] : raw), about = inline(m ? m[2] : '');
        const price = /(?:[£$€]\s?\d+(?:[.,]\d{2})?|\d+(?:\.\d{2})\b)\s*\)?\s*$/.exec(about) ?? /(?:[£$€]\s?\d+(?:[.,]\d{2})?)/.exec(dish);
        if (price) { about = about.replace(price[0], '').replace(/[(\s·,—–-]+$/, '').trim(); dish = dish.replace(price[0], '').trim(); }
        if (y > H - 80) { c.page(); start(); y = 70; }
        y += 24;
        c.text(dish + (price ? `   ${price[0].replace(/[()\s]/g, '')}` : ''), W / 2, y, { font: bold, size: 13, colour: t.ink, align: 'centre' });
        if (about) y = c.para(about, 110, y + 1, W - 220, { font: ital, size: 10.5, colour: muted(t), align: 'centre', leading: 1.4 });
      }
    }
  }
  // A menu on one page sits in the middle of its frame.
  if (c.count() === 1) c.shift(from, (H - 60 - y - 40) / 2);
  return c.bytes();
}

// --- A recipe: A4, its banner, a row of facts by icons, ingredients beside numbered steps ---

function recipeLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 44, band = t.band ?? t.head, bandInk = t.bandInk ?? 'FFFFFF';
  c.fill(t.paper);
  const bh = 120;
  c.rect(0, 0, W, bh, band);
  c.art(t, 0, 0, W, bh, { x0: M - 10, x1: W - M, y0: 30, y1: bh });
  const serif = t.headFont !== 'sans';
  const big = serif ? 'F6' : 'F2';
  let y = 30;
  for (const l of c.wrap(value(f, 'title') || title, 28, W - 2 * M, big)) { y += 32; c.text(l, M, y, { font: big, size: 28, colour: bandInk }); }
  // Serves, preparation, cooking and how hard, each by its icon.
  y = bh + 34;
  let x = M;
  for (const [key, icon, label] of [['serves', 'people', 'Serves'], ['prep', 'clock', 'Prep'], ['cook', 'flame', 'Cook'], ['difficulty', 'chart', 'Difficulty']]) {
    const v = value(f, key);
    if (!v) continue;
    c.icon(icon, x, y - 18, 24, t.accent);
    c.text(label.toUpperCase(), x + 30, y - 8, { font: 'F2', size: 7.5, colour: muted(t), spacing: 1 });
    const w = c.text(v, x + 30, y + 5, { font: 'F2', size: 11, colour: t.ink });
    x += Math.max(110, 30 + Math.max(w, c.width(label.toUpperCase(), 7.5, 'F2', 1)) + 30);
  }
  y += 30;
  const secs = sections(body);
  const ing = secs.find((s) => /ingredient/i.test(s.title)), method = secs.find((s) => /method|steps|instructions|directions|how to/i.test(s.title));
  const tips = secs.filter((s) => s !== ing && s !== method && s.title);
  // Ingredients in a tinted box at the left.
  const iw = W * 0.34;
  const items = ing ? ing.blocks.flatMap(linesOf) : [];
  const ih = 40 + items.reduce((h, l) => h + c.paraHeight(l, iw - 40, 10, 'F1', 1.35) + 4, 0);
  c.rect(M, y, iw, ih, mix(t.paper, band, 0.07));
  c.text('INGREDIENTS', M + 16, y + 24, { font: 'F2', size: 10, colour: t.head, spacing: 1.2 });
  let iy = y + 32;
  for (const l of items) {
    c.op(`${RG(t.accent)} 0.8 w ${circlePath(M + 20, H - iy - 9, 3.2)} S`);
    iy = c.para(l, M + 30, iy, iw - 40, { font: 'F1', size: 10, colour: t.ink, leading: 1.35 }) + 4;
  }
  // The method's steps at the right, each number in a circle.
  const mx = M + iw + 24, mw = W - mx - M;
  let my = y + 10;
  c.text('METHOD', mx, my + 14, { font: 'F2', size: 10, colour: t.head, spacing: 1.2 });
  my += 26;
  const steps = method ? method.blocks.flatMap(linesOf) : [];
  steps.forEach((l, i) => {
    if (my > H - 60) { c.page(); c.fill(t.paper); my = 50; }
    c.op(`${rg(t.accent)} ${circlePath(mx + 10, H - my - 11, 10)} f`);
    c.text(String(i + 1), mx + 10, my + 15, { font: 'F2', size: 10, colour: 'FFFFFF', align: 'centre' });
    my = c.para(l.replace(/^\s*\d+[.)]\s*/, ''), mx + 28, my + 1, mw - 28, { font: 'F1', size: 10.5, colour: t.ink, leading: 1.42 }) + 10;
  });
  // Tips under both, in a box, by a light bulb.
  let ty = Math.max(iy, my) + 20;
  for (const s of tips) {
    const lines = s.blocks.flatMap(linesOf);
    const th = 34 + lines.reduce((h, l) => h + c.paraHeight(l, W - 2 * M - 60, 10, 'F3', 1.4), 0);
    if (ty + th > H - 30) { c.page(); c.fill(t.paper); ty = 50; }
    c.rect(M, ty, W - 2 * M, th, mix(t.paper, t.accent, 0.08));
    c.icon('lightbulb', M + 14, ty + 12, 22, t.accent);
    c.text(s.title.toUpperCase(), M + 46, ty + 22, { font: 'F2', size: 9.5, colour: t.head, spacing: 1 });
    let yy = ty + 26;
    for (const l of lines) yy = c.para(l, M + 46, yy, W - 2 * M - 60, { font: 'F3', size: 10, colour: t.ink, leading: 1.4 });
    ty += th + 14;
  }
  return c.bytes();
}

// --- A flyer: A4, a headline over the look's picture, its details by icons, an action across the foot ---

function flyerLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 48, band = t.band ?? t.head, bandInk = t.bandInk ?? 'FFFFFF';
  c.fill(t.paper);
  const headline = value(f, 'headline') || title;
  const hl = c.wrap(headline.toUpperCase(), 40, W - 2 * M, 'F2');
  const sub = value(f, 'subhead');
  const bh = Math.max(260, 120 + hl.length * 44 + (sub ? 40 : 0));
  c.rect(0, 0, W, bh, band);
  c.art(t, 0, 0, W, bh, { x0: M - 10, x1: W - M + 10, y0: bh - 60 - hl.length * 44 - (sub ? 40 : 0), y1: bh - 30 });
  let y = 70;
  for (const l of hl) { y += 44; c.text(l, W / 2, y, { font: 'F2', size: 40, colour: bandInk, align: 'centre' }); }
  if (sub) y = c.para(sub, M, y + 8, W - 2 * M, { font: 'F1', size: 16, colour: mix(bandInk, band, 0.15), align: 'centre' });
  // The details, each by its icon, two to a row (then the points), in the middle of the room above the action.
  y = bh + 40;
  const from = c.mark(), top = y;
  const details = [['date', 'calendar'], ['time', 'clock'], ['place', 'pin'], ['price', 'money']].map(([k, i]) => [value(f, k), i]).filter(([v]) => v);
  details.forEach(([v, icon], i) => {
    const x = i % 2 ? W / 2 + 10 : M;
    if (i % 2 === 0 && i) y += 44;
    c.rect(x, y - 4, 32, 32, mix(t.paper, t.accent, 0.12));
    c.icon(icon, x + 5, y + 1, 22, t.accent);
    c.para(v, x + 42, y - 6, W / 2 - 70, { font: 'F2', size: 12.5, colour: t.ink, leading: 1.25 });
  });
  if (details.length) y += 64;
  // What it is: the body's points.
  for (const l of allLines(body)) {
    if (y > H - 170) break;
    c.op(`${rg(t.accent)} ${circlePath(M + 6, H - y - 9, 3.2)} f`);
    y = c.para(l, M + 18, y, W - 2 * M - 18, { font: 'F1', size: 13, colour: t.ink, leading: 1.42 }) + 8;
  }
  // The action across the foot, the contact under it.
  const action = value(f, 'action'), contact = value(f, 'contact');
  const fh = contact ? 96 : 76;
  c.shift(from, Math.min(120, (H - fh - 30 - y) / 2) - 10 + (top - top));
  c.rect(0, H - fh, W, fh, t.accent === band ? mix(band, '000000', 0.2) : t.accent);
  c.text((action || 'Find out more').toUpperCase(), W / 2, H - fh + 42, { font: 'F2', size: 22, colour: 'FFFFFF', align: 'centre', spacing: 1.5 });
  if (contact) c.text(contact, W / 2, H - fh + 70, { font: 'F1', size: 13, colour: 'FFFFFF', align: 'centre' });
  return c.bytes();
}

// --- A certificate: A4 landscape, framed, the name large, lines to sign, a seal ---

function certificateLayout(t, f, body, title) {
  const c = canvas('A4L'), { W, H } = c;
  const gold = t.accent === '1A1A1A' ? 'B08D57' : t.accent;
  c.fill(t.paper);
  c.rect(20, 20, W - 40, H - 40, null, gold, 3);
  c.rect(30, 30, W - 60, H - 60, null, gold, 0.8);
  // A small flourish at each corner.
  for (const [x, y] of [[30, 30], [W - 30, 30], [30, H - 30], [W - 30, H - 30]]) c.op(`${rg(gold)} ${poly([[x, H - y + 9], [x + 9, H - y], [x, H - y - 9], [x - 9, H - y]])} f`);
  let y = 84;
  const org = value(f, 'organisation') || value(f, 'organization');
  if (org) c.text(org.toUpperCase(), W / 2, y, { font: 'F5', size: 11, colour: muted(t), align: 'centre', spacing: 2 });
  y += 46;
  const heading = (value(f, 'title') || title).toUpperCase();
  for (const l of c.wrap(heading, 30, W - 220, 'F6')) { c.text(l, W / 2, y, { font: 'F6', size: 30, colour: t.head, align: 'centre', spacing: 2.5 }); y += 36; }
  c.ornament(W / 2, y - 8, 120, gold);
  y += 30;
  c.text('This certificate is proudly presented to', W / 2, y, { font: 'F7', size: 14, colour: t.ink, align: 'centre' });
  y += 56;
  const name = value(f, 'recipient') || '[Name]';
  c.text(name, W / 2, y, { font: 'F9', size: 42, colour: t.head, align: 'centre' });
  c.line(W / 2 - 220, y + 14, W / 2 + 220, y + 14, gold, 0.8);
  y += 46;
  const reason = value(f, 'reason') || allLines(body)[0] || '';
  if (reason) y = c.para(reason, W / 2 - 250, y - 12, 500, { font: 'F7', size: 14, colour: t.ink, align: 'centre', leading: 1.4 });
  // The date at the left and the signature at the right, each over its line; the seal between them.
  const foot = H - 92;
  const date = value(f, 'date'), by = value(f, 'presented_by'), role = value(f, 'role');
  c.line(120, foot, 330, foot, t.ink, 0.6);
  c.text(date || ' ', 225, foot - 8, { font: 'F5', size: 12, colour: t.ink, align: 'centre' });
  c.text('DATE', 225, foot + 16, { font: 'F5', size: 8.5, colour: muted(t), align: 'centre', spacing: 1.5 });
  c.line(W - 330, foot, W - 120, foot, t.ink, 0.6);
  c.text(by || ' ', W - 225, foot - 8, { font: 'F7', size: 13, colour: t.ink, align: 'centre' });
  c.text((role || 'Signature').toUpperCase(), W - 225, foot + 16, { font: 'F5', size: 8.5, colour: muted(t), align: 'centre', spacing: 1.5 });
  // The seal: a gold rosette with a star.
  const sx = W / 2, sy = foot - 6;
  c.shapes(iconShapes('sun', gold).slice(1), ([px, py]) => [sx - 46 + (px * 92) / 100, sy - 46 + (py * 92) / 100]);
  c.op(`${rg(gold)} ${circlePath(sx, H - sy, 30)} f ${rg(mix(gold, 'FFFFFF', 0.25))} ${circlePath(sx, H - sy, 24)} f`);
  c.shapes([{ cmds: star(sx, sy + 2, 15, 6.5), fill: gold }], (p) => p);
  return c.bytes();
}

// --- A letter: A4, the writer's name and address over a rule, the date, the address it goes to, the letter ---

function letterLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 64, themed = t.name !== 'plain';
  const serif = !themed || t.bodyFont === 'serif' || t.headFont === 'serif';
  const reg = serif ? 'F5' : 'F1', bold = serif ? 'F6' : 'F2';
  c.fill(t.paper);
  let y = 70;
  const from = value(f, 'from_name');
  if (from) c.text(from, M, y, { font: bold, size: 17, colour: themed ? t.head : '1A1A1A' });
  const fromAddr = value(f, 'from_address').split(/\s*,\s*/).filter(Boolean);
  let ay = y;
  for (const l of fromAddr) { ay += 13; c.text(l, M, ay, { font: reg, size: 9.5, colour: muted(t) }); }
  y = Math.max(y, ay) + 14;
  c.line(M, y, W - M, y, themed ? t.accent : 'BBBBBB', themed ? 1.2 : 0.6);
  y += 34;
  const date = value(f, 'date');
  if (date) { c.text(date, W - M, y, { font: reg, size: 11, colour: t.ink, align: 'right' }); y += 26; }
  const to = value(f, 'to_name');
  if (to) { c.text(to, M, y, { font: reg, size: 11, colour: t.ink }); y += 14; }
  for (const l of value(f, 'to_address').split(/\s*,\s*/).filter(Boolean)) { c.text(l, M, y, { font: reg, size: 11, colour: t.ink }); y += 14; }
  y += 18;
  const subject = value(f, 'subject');
  if (subject) { c.text(subject, M, y, { font: bold, size: 11.5, colour: t.ink }); y += 22; }
  // The letter's paragraphs, over pages if it is long.
  for (const b of blocksOf(body)) {
    if (b.type === 'heading') continue;
    const text = b.type === 'list' ? linesOf(b).map((l) => `• ${l}`) : linesOf(b);
    for (const l of text) {
      for (const ln of c.wrap(l, 11, W - 2 * M, reg)) {
        if (y > H - 70) { c.page(); c.fill(t.paper); y = 70; }
        y += 15.5;
        c.text(ln, M, y, { font: reg, size: 11, colour: t.ink });
      }
    }
    y += 10;
  }
  return c.bytes();
}

// --- An itinerary: A4, a banner, then each day as a timeline ---

function itineraryLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 48, band = t.band ?? t.head, bandInk = t.bandInk ?? 'FFFFFF';
  const accent = t.accent === '1A1A1A' ? band : t.accent;
  c.fill(t.paper);
  const bh = 128;
  c.rect(0, 0, W, bh, band);
  c.art(t, 0, 0, W, bh, { x0: M - 10, x1: W * 0.75, y0: 34, y1: bh });
  const head = t.headFont === 'mono' ? 'F8' : t.headFont === 'serif' ? 'F6' : 'F2';
  c.text(value(f, 'title') || title, M, 56, { font: head, size: 26, colour: bandInk });
  const line = [value(f, 'destination'), value(f, 'dates'), value(f, 'travellers')].filter(Boolean).join('  ·  ');
  if (line) c.text(line, M, 80, { font: 'F1', size: 12, colour: mix(bandInk, band, 0.15) });
  let y = bh + 28;
  const restart = () => { c.page(); c.fill(t.paper); y = 50; };
  sections(body).forEach((s, i) => {
    if (y > H - 120) restart();
    // The day: its number in a pill, its title beside it.
    const day = /^day\s*(\d+)\s*[:—–-]?\s*(.*)$/i.exec(s.title);
    const pill = day ? `DAY ${day[1]}` : s.title ? `${i + 1}` : '';
    const name = day ? day[2] : s.title;
    if (pill) {
      const pw = c.width(pill, 9.5, 'F2', 1.2) + 20;
      c.rect(M, y, pw, 20, accent);
      c.text(pill, M + pw / 2, y + 14, { font: 'F2', size: 9.5, colour: 'FFFFFF', align: 'centre', spacing: 1.2 });
      c.text(name, M + pw + 12, y + 15, { font: 'F2', size: 13, colour: t.head });
      y += 34;
    }
    // Its parts: the time at the left, a dot on a line, what happens.
    const items = s.blocks.flatMap(linesOf);
    const x0 = M + 64;
    const top = y;
    for (const l of items) {
      const tm = /^\s*(\d{1,2}[:.]\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm)|morning|afternoon|evening|night|noon|midday|lunch|dinner)\b\s*[—–:-]?\s*/i.exec(l);
      const what = tm ? l.slice(tm[0].length) : l;
      const h = c.paraHeight(what, W - x0 - M - 14, 10.5, 'F1', 1.38);
      if (y + h > H - 40) { c.line(x0, top, x0, y, t.line, 1); restart(); }
      if (tm) c.text(tm[1], x0 - 14, y + 13, { font: 'F2', size: 9.5, colour: accent, align: 'right' });
      c.op(`${rg(accent)} ${circlePath(x0, H - y - 9.5, 3.6)} f`);
      y = c.para(what, x0 + 14, y, W - x0 - M - 14, { font: 'F1', size: 10.5, colour: t.ink, leading: 1.38 }) + 8;
    }
    if (items.length) c.line(x0, top + 9, x0, y - 12, t.line, 1);
    y += 16;
  });
  return c.bytes();
}

// --- An agenda: A4, its facts by icons, each item with the time it starts (worked out here) and its length ---

function agendaLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 50, band = t.band ?? t.head, accent = t.accent === '1A1A1A' ? band : t.accent;
  c.fill(t.paper);
  c.rect(0, 0, W, 8, band);
  c.text('AGENDA', M, 52, { font: 'F2', size: 10, colour: accent, spacing: 2 });
  let y = 52;
  for (const l of c.wrap(value(f, 'title') || title, 24, W - 2 * M, 'F2')) { y += 30; c.text(l, M, y, { font: 'F2', size: 24, colour: t.head }); }
  y += 26;
  let x = M;
  for (const [key, icon] of [['date', 'calendar'], ['time', 'clock'], ['place', 'pin'], ['chair', 'people']]) {
    const v = value(f, key);
    if (!v) continue;
    c.icon(icon, x, y - 12, 15, accent);
    x += 22 + c.text(v, x + 20, y, { font: 'F1', size: 10, colour: t.ink }) + 22;
    if (x > W - 120) { x = M; y += 20; }
  }
  y += 26;
  // Items: "1. Item — who leads it — 10 minutes"; when each starts, from the meeting's time and the lengths before it.
  const start = /(\d{1,2})[:.](\d{2})\s*(am|pm)?/i.exec(value(f, 'time'));
  let at = start ? ((Number(start[1]) % 12) + (/pm/i.test(start[3] ?? '') ? 12 : Number(start[1]) === 12 ? 12 : 0)) * 60 + Number(start[2]) : null;
  if (start && !start[3]) at = Number(start[1]) * 60 + Number(start[2]);
  const clock = (m) => `${String(Math.floor(m / 60) % 24).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
  let total = 0, n = 0;
  c.line(M, y, W - M, y, t.line, 0.8);
  for (const raw of allLines(body)) {
    const parts = raw.replace(/^\s*\d+[.)]\s*/, '').split(/\s+[—–|]\s+|\s+-\s+/);
    const mins = number(/(\d+)\s*(?:min|mins|minutes|m)\b/i.exec(raw)?.[1] ?? '') ?? null;
    const what = parts[0], who = parts.slice(1).filter((p) => !/\d+\s*(?:min|mins|minutes|m)\b/i.test(p)).join(', ');
    n++;
    if (y > H - 80) { c.page(); c.fill(t.paper); y = 50; }
    y += 30;
    if (at !== null) c.text(clock(at), M, y, { font: 'F2', size: 10.5, colour: accent });
    c.op(`${rg(mix(t.paper, accent, 0.15))} ${circlePath(M + 66, H - y + 3.5, 10)} f`);
    c.text(String(n), M + 66, y + 0.5, { font: 'F2', size: 9.5, colour: accent, align: 'centre' });
    c.text(what, M + 86, y, { font: 'F2', size: 11.5, colour: t.ink });
    if (who) c.text(who, M + 86, y + 15, { font: 'F1', size: 9.5, colour: muted(t) });
    if (mins) c.text(`${mins} min`, W - M, y, { font: 'F1', size: 10, colour: muted(t), align: 'right' });
    y += who ? 18 : 8;
    c.line(M, y, W - M, y, mix(t.line, t.paper, 0.5), 0.5);
    if (mins) { total += mins; if (at !== null) at += mins; }
  }
  if (total) { y += 26; c.text(`${total} minutes${at !== null ? `, ending at ${clock(at)}` : ''}`, W - M, y, { font: 'F3', size: 10, colour: muted(t), align: 'right' }); }
  return c.bytes();
}

// --- A magazine article: a large serif headline, a standfirst, the lead photo, then two justified columns from a drop
// cap, with subheads, pull quotes and photos with captions in them, over as many pages as it takes ---

// Words wrapped to a width that may change line by line (a drop cap narrows the first lines).
function wrapEach(c, text, size, font, widthAt) {
  const lines = [];
  let line = '';
  for (const word of clean(text).split(/\s+/).filter(Boolean)) {
    const next = line ? `${line} ${word}` : word;
    if (line && c.width(next, size, font) > widthAt(lines.length)) { lines.push(line); line = word; } else line = next;
  }
  if (line) lines.push(line);
  return lines;
}

function articleLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const M = 46, gap = 20, colW = (W - 2 * M - gap) / 2, foot = H - 46;
  const ink = t.ink, accent = t.accent === '1A1A1A' ? t.head : t.accent, grey = mix(t.paper, t.ink, 0.1);
  const size = 10.2, lead = size * 1.42;
  const section = value(f, 'section'), byline = value(f, 'byline').replace(/^by\s+/i, '');
  const footer = (n) => {
    c.line(M, foot + 10, W - M, foot + 10, mix(t.line, t.paper, 0.3), 0.5);
    c.text((section || 'Feature').toUpperCase(), M, foot + 24, { font: 'F2', size: 7.5, colour: muted(t), spacing: 1.2 });
    c.text(String(n), W - M, foot + 24, { font: 'F5', size: 9, colour: muted(t), align: 'right' });
  };
  c.fill(t.paper);
  // The opening: the section, the headline, the standfirst, the byline over a rule, the lead photo and its caption.
  let y = 66;
  if (section) c.text(section.toUpperCase(), M, y, { font: 'F2', size: 9, colour: accent, spacing: 2 });
  y += 8;
  for (const l of c.wrap(value(f, 'title') || title, 42, W - 2 * M, 'F6')) { y += 44; c.text(l, M, y, { font: 'F6', size: 42, colour: t.head }); }
  y += 8;
  const standfirst = value(f, 'standfirst');
  if (standfirst) y = c.para(standfirst, M, y, W - 2 * M - 40, { font: 'F7', size: 15, colour: ink, leading: 1.35 }) + 4;
  if (byline) { y += 14; c.text(`WORDS BY ${byline.toUpperCase()}`, M, y, { font: 'F2', size: 8, colour: muted(t), spacing: 1.4 }); }
  y += 12;
  c.line(M, y, W - M, y, t.line, 0.6);
  const photo = (x, top, w, h, caption) => {
    c.rect(x, top, w, h, grey);
    c.icon('camera', x + w / 2 - 18, top + h / 2 - 18, 36, mix(grey, t.ink, 0.25));
    let cy = top + h;
    if (caption) cy = c.para(caption, x, cy + 1, w, { font: 'F7', size: 8.5, colour: muted(t), leading: 1.3 });
    return cy + 6;
  };
  y = photo(M, y + 14, W - 2 * M, 190, value(f, 'image')) + 8;
  // The body as things to place: a paragraph's lines, subheads, pull quotes and photos, in order.
  const items = [];
  let first = true;
  for (const b of blocksOf(body)) {
    if (b.type === 'heading') items.push({ kind: 'sub', text: inline(plain(b.runs)) });
    else if (b.type === 'para' || b.type === 'list') {
      for (const raw of linesOf(b)) {
        const pic = /^\s*(?:!\[([^\]]*)\]\([^)]*\)|\[(?:image|photo|picture|img)\s*[:\-–—]?\s*([^\]]*)\])\s*$/i.exec(raw);
        const quote = /^\s*>\s*(.*)$/.exec(raw);
        if (pic) items.push({ kind: 'photo', text: (pic[1] ?? pic[2] ?? '').trim() });
        else if (quote) { if (quote[1].trim()) items.push({ kind: 'quote', text: quote[1].replace(/^["“]|["”]$/g, '') }); }
        else if (raw.trim()) { items.push({ kind: 'para', text: raw, first }); first = false; }
      }
    }
  }
  // The columns: page one's under the opening, the next pages' from the top, each filled before the next.
  let page = 1, col = 0, top = y, cy = top;
  const x = () => M + col * (colW + gap);
  const next = () => {
    if (col === 0) { col = 1; cy = top; return; }
    footer(page);
    c.page();
    c.fill(t.paper);
    page++;
    col = 0;
    top = 56;
    cy = top;
  };
  const room = (h) => { if (cy + h > foot) next(); };
  for (const it of items) {
    if (it.kind === 'sub') {
      room(lead * 3);
      cy += 8;
      cy = c.para(it.text, x(), cy, colW, { font: 'F6', size: 12, colour: t.head, leading: 1.3 }) + 2;
    } else if (it.kind === 'quote') {
      // A pull quote: large italic between two rules in the look's colour.
      const lines = c.wrap(`“${it.text}”`, 16, colW - 8, 'F7');
      room(lines.length * 21 + 34);
      cy += 10;
      c.line(x(), cy, x() + 46, cy, accent, 1.6);
      cy += 4;
      for (const l of lines) { cy += 21; c.text(l, x(), cy, { font: 'F7', size: 16, colour: accent }); }
      cy += 12;
      c.line(x(), cy, x() + colW, cy, mix(accent, t.paper, 0.5), 0.6);
      cy += 12;
    } else if (it.kind === 'photo') {
      room(150);
      cy = photo(x(), cy + 4, colW, 120, it.text) + 6;
    } else {
      // A paragraph, justified (its last line not), the first opening with a drop cap three lines deep.
      let text = it.text, cap = null, capW = 0;
      if (it.first) {
        const m = /^([“"']?)(\p{L})/u.exec(text);
        if (m) { cap = m[2].toUpperCase(); text = text.slice(m[0].length); capW = c.width(cap, 48, 'F6') + 6; }
      }
      const lines = wrapEach(c, text, size, 'F5', (i) => (cap && i < 3 ? colW - capW : colW));
      if (cap) {
        room(lead * 3);
        c.text(cap, x() - 1, cy + 40, { font: 'F6', size: 48, colour: t.head });
      }
      lines.forEach((l, i) => {
        room(lead);
        cy += lead;
        const w = cap && i < 3 ? colW - capW : colW, xx = x() + (cap && i < 3 ? capW : 0);
        const spaces = l.split(' ').length - 1, natural = c.width(l, size, 'F5');
        const words = i < lines.length - 1 && spaces ? Math.min(4, (w - natural) / spaces) : 0;
        c.text(l, xx, cy - 3, { font: 'F5', size, colour: ink, words });
      });
      cy += 5;
    }
  }
  footer(page);
  return c.bytes();
}

// --- A report's cover and contents: the cover in its main colour with shapes in its accent, the organisation's mark,
// the title and year large; the contents numbered, dotted out to their pages, key figures under them ---

function coverLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const navy = t.band ?? t.head, teal = t.accent === '1A1A1A' ? '2F80ED' : t.accent, white = 'FFFFFF';
  const org = value(f, 'organisation') || title, heading = value(f, 'title') || 'Annual Report', year = value(f, 'year'), sub = value(f, 'subtitle'), tagline = value(f, 'tagline');
  // The cover: arcs and a band of the accent at its foot and right, a grid of dots, all kept off the words.
  c.fill(navy);
  const deep = mix(navy, '000000', 0.25);
  c.op(`${rg(deep)} ${poly([[W * 0.42, 0], [W, 0], [W, H * 0.62]])} f`);
  for (let k = 0; k < 5; k++) c.op(`${RG(mix(teal, navy, k * 0.18))} ${n2(2.2 - k * 0.3)} w ${circlePath(W + 30, -40, 190 + k * 58)} S`);
  c.op(`${rg(teal)} ${poly([[0, 0], [W * 0.55, 0], [W * 0.38, 26], [0, 26]])} f`);
  for (let i = 0; i < 7; i++) for (let j = 0; j < 5; j++) c.op(`${rg(mix(teal, navy, 0.45))} ${circlePath(W - 70 + j * 10 - 40, H - 110 - i * 10, 1.4)} f`);
  // The mark: a rounded square of the accent with the organisation's initial, the name beside it.
  const initial = (org.match(/\p{L}/u)?.[0] ?? 'L').toUpperCase();
  c.op(`${rg(teal)} ${roundRect(56, H - 108, 40, 40, 9)} f`);
  c.text(initial, 76, 95, { font: 'F2', size: 24, colour: navy, align: 'centre' });
  c.text(org, 108, 95, { font: 'F2', size: 20, colour: white, spacing: 0.4 });
  let y = H * 0.44;
  if (year) { c.text(year, 56, y, { font: 'F2', size: 92, colour: teal }); y += 58; }
  for (const l of c.wrap(heading, 46, W - 140, 'F2')) { y += 48; c.text(l, 56, y, { font: 'F2', size: 46, colour: white }); }
  if (sub) y = c.para(sub, 56, y + 10, W - 180, { font: 'F1', size: 15, colour: mix(white, navy, 0.2), leading: 1.35 });
  c.rect(56, y + 18, 70, 4, teal);
  if (tagline) c.text(tagline.toUpperCase(), 56, H - 52, { font: 'F2', size: 8.5, colour: mix(white, navy, 0.3), spacing: 2 });
  // The contents: a strip of the main colour at the left, the entries numbered and dotted out to their pages.
  c.page();
  c.fill('FFFFFF');
  c.rect(0, 0, 18, H, navy);
  c.rect(18, 0, 4, H, teal);
  c.text('CONTENTS', 64, 74, { font: 'F2', size: 9, colour: teal, spacing: 2.5 });
  c.text(`${heading}${year ? ` ${year}` : ''}`, 64, 108, { font: 'F2', size: 28, colour: navy });
  let cy = 150;
  const secs = sections(body);
  const contents = secs.find((s) => /content/i.test(s.title)) ?? secs.find((s) => !/glance|figures|numbers|highlights/i.test(s.title)) ?? { blocks: [] };
  const glance = secs.find((s) => /glance|figures|numbers|highlights|key/i.test(s.title));
  const entries = [];
  for (const b of contents.blocks) {
    if (b.type === 'list') {
      const walk = (list, depth) => list.items.forEach((it, i) => { entries.push({ text: it.lines.map((l) => inline(plain(l))).join(' '), depth, n: list.ordered ? list.start + i : null }); if (it.sub) walk(it.sub, depth + 1); });
      walk(b, 0);
    } else if (b.type === 'para') for (const l of linesOf(b)) entries.push({ text: l, depth: /^\s{2,}/.test(l) ? 1 : 0, n: null });
  }
  let n = 0;
  for (const e of entries) {
    const m = /^\s*(?:(\d+)[.)]\s*)?(.*?)\s*(?:[—–:-]+|\.{2,}|\s{2,})\s*(\d+)\s*$/.exec(e.text) ?? /^\s*(?:(\d+)[.)]\s*)?(.*)$/.exec(e.text);
    const label = (m[2] ?? e.text).replace(/[—–-]\s*$/, '').trim(), pageNo = m[3] ?? '';
    const sub = e.depth > 0;
    if (!sub) n++;
    cy += sub ? 20 : 30;
    if (cy > H - 200 && glance) break;
    const x0 = sub ? 104 : 64;
    if (!sub) c.text(String(e.n ?? m[1] ?? n).padStart(2, '0'), 64, cy, { font: 'F2', size: 13, colour: teal });
    const lw = c.text(label, x0 + (sub ? 0 : 40), cy, { font: sub ? 'F1' : 'F2', size: sub ? 10.5 : 13, colour: sub ? mix(navy, 'FFFFFF', 0.25) : navy });
    if (pageNo) {
      const pw = c.text(pageNo, W - 56, cy, { font: 'F2', size: sub ? 10.5 : 13, colour: navy, align: 'right' });
      const from = x0 + (sub ? 0 : 40) + lw + 8, to = W - 56 - pw - 8;
      if (to > from) c.line(from, cy - 1, to, cy - 1, mix(navy, 'FFFFFF', 0.6), 0.9, '0.6 3.4');
    }
    if (!sub) c.line(64, cy + 10, W - 56, cy + 10, 'E6EBF2', 0.5);
  }
  // At a glance: the key figures large in the accent on a panel of the main colour.
  if (glance) {
    const figs = glance.blocks.flatMap(linesOf).map((l) => /^\s*(.+?)\s*[—–:-]+\s*(.+)$/.exec(l)).filter(Boolean).slice(0, 4);
    if (figs.length) {
      const ph = 150, py = H - ph - 56;
      c.rect(64, py, W - 120, ph, navy);
      c.text('AT A GLANCE', 84, py + 28, { font: 'F2', size: 8.5, colour: teal, spacing: 2 });
      const fw = (W - 160) / figs.length;
      figs.forEach(([, big, label], i) => {
        const fx = 84 + i * fw;
        c.text(big, fx, py + 82, { font: 'F2', size: big.length > 7 ? 22 : 30, colour: 'FFFFFF' });
        c.para(label, fx, py + 92, fw - 16, { font: 'F1', size: 9.5, colour: mix('FFFFFF', navy, 0.25), leading: 1.3 });
      });
    }
  }
  return c.bytes();
}
const roundRect = (x, y, w, h, r) => {
  const k = r * 0.4477;
  return `${n2(x + r)} ${n2(y)} m ${n2(x + w - r)} ${n2(y)} l ${n2(x + w - k)} ${n2(y)} ${n2(x + w)} ${n2(y + k)} ${n2(x + w)} ${n2(y + r)} c ${n2(x + w)} ${n2(y + h - r)} l ${n2(x + w)} ${n2(y + h - k)} ${n2(x + w - k)} ${n2(y + h)} ${n2(x + w - r)} ${n2(y + h)} c ${n2(x + r)} ${n2(y + h)} l ${n2(x + k)} ${n2(y + h)} ${n2(x)} ${n2(y + h - k)} ${n2(x)} ${n2(y + h - r)} c ${n2(x)} ${n2(y + r)} l ${n2(x)} ${n2(y + k)} ${n2(x + k)} ${n2(y)} ${n2(x + r)} ${n2(y)} c h`;
};

// --- A planner: A4 landscape, a grid (a meal plan, a timetable, a chore chart), its header on the look's colour ---

function plannerLayout(t, f, body, title) {
  const c = canvas('A4L'), { W, H } = c;
  const M = 36, band = t.band ?? t.head, bandInk = t.bandInk ?? 'FFFFFF', accent = t.accent === '1A1A1A' ? band : t.accent;
  c.fill(t.paper);
  const head = t.headFont === 'serif' ? 'F6' : t.headFont === 'mono' ? 'F8' : 'F2';
  c.text(value(f, 'title') || title, M, 50, { font: head, size: 24, colour: t.head });
  const sub = value(f, 'subtitle');
  if (sub) c.text(sub, M, 70, { font: 'F3', size: 11.5, colour: muted(t) });
  const blocks = blocksOf(body);
  const table = blocks.find((b) => b.type === 'table');
  let y = sub ? 92 : 78;
  if (table) {
    const cols = Math.max(table.head.length, ...table.rows.map((r) => r.length));
    const first = Math.min(130, (W - 2 * M) * 0.18), cw = (W - 2 * M - first) / Math.max(1, cols - 1);
    const xOf = (i) => (i === 0 ? M : M + first + (i - 1) * cw), wOf = (i) => (i === 0 ? first : cw) - 4;
    // The header: each column's name on the look's colour, rounded.
    c.rect(M, y, W - 2 * M, 26, band);
    table.head.forEach((h, i) => c.text(inline(plain(h)), xOf(i) + (i ? wOf(i) / 2 : 10), y + 17, { font: 'F2', size: 10, colour: bandInk, align: i ? 'centre' : 'left' }));
    y += 26;
    // The rows share what is left of the page, each at least as tall as its cells' words.
    const cells = table.rows.map((r) => Array.from({ length: cols }, (_, i) => inline(plain(r[i] ?? []))));
    const need = cells.map((r) => Math.max(...r.map((cell, i) => c.wrap(cell.replace(/^\s*\[[ xX]?\]\s*/, ''), 9.5, wOf(i) - (i ? 16 : 12), i ? 'F1' : 'F2').length)) * 9.5 * 1.35 + 14);
    const notes = blocks.filter((b) => b !== table && b.type !== 'heading').flatMap(linesOf);
    const room = H - y - 30 - (notes.length ? 26 + notes.length * 14 : 0);
    const grow = Math.max(1, room / need.reduce((a, b) => a + b, 0));
    cells.forEach((r, k) => {
      const h = need[k] * Math.min(grow, 2.4);
      if (k % 2) c.rect(M, y, W - 2 * M, h, mix(t.paper, band, 0.05));
      c.rect(M, y, first, h, mix(t.paper, band, 0.1));
      r.forEach((cell, i) => {
        const box = /^\s*\[([ xX]?)\]\s*/.exec(cell);
        const text = box ? cell.slice(box[0].length) : cell;
        let x = xOf(i) + (i ? 8 : 10);
        if (box) {
          c.rect(x, y + 10, 9, 9, 'FFFFFF', accent, 0.9);
          if (box[1].trim()) c.op(`${RG(accent)} 1.4 w 1 J 1 j ${n2(x + 2)} ${n2(H - y - 15)} m ${n2(x + 4)} ${n2(H - y - 17.5)} l ${n2(x + 8)} ${n2(H - y - 11)} l S 0 J 0 j`);
          x += 14;
        }
        c.para(text, x, y + 5, wOf(i) - (i ? 16 : 12) - (box ? 14 : 0), { font: i ? 'F1' : 'F2', size: i ? 9.5 : 10.5, colour: i ? t.ink : t.head, leading: 1.35 });
      });
      c.line(M, y + h, W - M, y + h, mix(t.line, t.paper, 0.4), 0.5);
      y += h;
    });
    for (let i = 1; i < cols; i++) c.line(xOf(i) - 2, (sub ? 92 : 78) + 26, xOf(i) - 2, y, mix(t.line, t.paper, 0.4), 0.5);
    if (notes.length) {
      y += 22;
      for (const l of notes) { c.text(l, M, y, { font: 'F3', size: 10, colour: muted(t) }); y += 14; }
    }
  } else {
    for (const l of allLines(body)) y = c.para(l, M, y, W - 2 * M, { font: 'F1', size: 11, colour: t.ink }) + 4;
  }
  return c.bytes();
}

// --- Business cards: an A4 sheet of ten, 85 by 55 mm, with marks to cut by ---

function businessCardLayout(t, f, body, title) {
  const c = canvas('A4'), { W, H } = c;
  const mm = 72 / 25.4, cw = 85 * mm, ch = 55 * mm;
  const band = t.band ?? t.head, accent = t.accent === '1A1A1A' ? band : t.accent;
  const x0 = (W - 2 * cw) / 2, y0 = (H - 5 * ch) / 2;
  c.fill('FFFFFF');
  const name = value(f, 'name') || title, role = value(f, 'title'), company = value(f, 'company'), tagline = value(f, 'tagline');
  const lines = [['phone', 'phone'], ['email', 'envelope'], ['website', 'globe'], ['address', 'pin']].map(([k, icon]) => [value(f, k), icon]).filter(([v]) => v);
  for (let r = 0; r < 5; r++) for (let k = 0; k < 2; k++) {
    const x = x0 + k * cw, y = y0 + r * ch;
    // A card: a band of the look's colour down its left edge, the name and role, the contact lines by icons.
    c.rect(x, y, cw, ch, t.paper === 'FFFFFF' ? 'FFFFFF' : mix(t.paper, 'FFFFFF', 0.5));
    c.rect(x, y, 10, ch, band);
    c.text(name, x + 22, y + 30, { font: 'F2', size: 13, colour: t.head });
    if (role) c.text(role, x + 22, y + 44, { font: 'F1', size: 8.5, colour: accent });
    let ly = y + 70;
    for (const [v, icon] of lines.slice(0, 4)) {
      c.icon(icon, x + 22, ly - 8, 9, accent);
      c.text(v, x + 35, ly, { font: 'F1', size: 7.5, colour: t.ink });
      ly += 13;
    }
    if (company) c.text(company.toUpperCase(), x + cw - 12, y + 22, { font: 'F2', size: 7.5, colour: muted(t), align: 'right', spacing: 1 });
    if (tagline) c.text(tagline, x + cw - 12, y + ch - 12, { font: 'F3', size: 7, colour: muted(t), align: 'right' });
  }
  // Marks to cut by, at each line's ends, outside the cards.
  const grey = 'AAAAAA';
  for (let r = 0; r <= 5; r++) { const y = y0 + r * ch; c.line(x0 - 18, y, x0 - 4, y, grey, 0.4); c.line(x0 + 2 * cw + 4, y, x0 + 2 * cw + 18, y, grey, 0.4); }
  for (let k = 0; k <= 2; k++) { const x = x0 + k * cw; c.line(x, y0 - 18, x, y0 - 4, grey, 0.4); c.line(x, y0 + 5 * ch + 4, x, y0 + 5 * ch + 18, grey, 0.4); }
  return c.bytes();
}

const LAYOUTS = { cover: coverLayout, article: articleLayout, planner: plannerLayout, businesscard: businessCardLayout, card: cardLayout, invitation: invitationLayout, cv: cvLayout, invoice: invoiceLayout, menu: menuLayout, recipe: recipeLayout, flyer: flyerLayout, certificate: certificateLayout, letter: letterLayout, itinerary: itineraryLayout, agenda: agendaLayout };

/** The PDF of a document with a form (forms.js's type), laid out for it, in look `theme` (themes.js's spec), or null
 *  for a type with no layout. `title`: the file's name, where its own fields give none. */
export function formPdf(form, fields, body, theme, title = '') {
  const lay = LAYOUTS[form];
  if (!lay) return null;
  const t = palette(theme);
  return lay(t, fields ?? {}, body ?? '', title);
}
