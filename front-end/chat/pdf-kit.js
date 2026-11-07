// The PDF's own drawing (documents.js and layouts.js), 2026-11-06: the standard fonts (Helvetica, Times and Courier),
// which every reader has, so nothing is embedded; text in WinAnsi (Latin-1), other characters as "?"; lines wrapped by
// each font's widths (Adobe's core font metrics, as pypdf carries them); colours and shapes as path operators; and the
// file itself put together from its pages' operators.

export const HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584];
export const HELV_B = [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584];
export const TIMES = [250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541];
export const TIMES_B = [250, 333, 555, 500, 500, 1000, 833, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722, 667, 611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000, 722, 722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333, 556, 278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394, 520];
export const TIMES_I = [250, 333, 420, 500, 500, 833, 778, 214, 333, 333, 500, 675, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 675, 675, 675, 500, 920, 611, 611, 667, 722, 611, 611, 722, 722, 333, 444, 667, 556, 833, 667, 722, 611, 722, 611, 500, 556, 722, 611, 833, 611, 556, 556, 389, 278, 389, 422, 500, 333, 500, 500, 444, 500, 444, 278, 500, 500, 278, 278, 444, 278, 722, 500, 500, 500, 500, 389, 389, 278, 500, 444, 667, 444, 444, 389, 400, 275, 400, 541];
// The fonts by id (F4 and F8, Courier, are 600 for every character), and each typeface's regular, bold and italic.
export const TIMES_BI = [250, 389, 555, 500, 500, 833, 778, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 832, 667, 667, 667, 722, 667, 667, 722, 778, 389, 500, 667, 611, 889, 722, 722, 611, 722, 667, 556, 611, 722, 667, 889, 667, 611, 611, 333, 278, 333, 570, 500, 333, 500, 500, 444, 500, 444, 333, 500, 556, 278, 278, 500, 278, 778, 556, 500, 500, 500, 389, 389, 278, 556, 444, 667, 500, 444, 389, 348, 220, 348, 570];
export const PDF_FONTS = [['F1', 'Helvetica', HELV], ['F2', 'Helvetica-Bold', HELV_B], ['F3', 'Helvetica-Oblique', HELV], ['F4', 'Courier', null], ['F5', 'Times-Roman', TIMES], ['F6', 'Times-Bold', TIMES_B], ['F7', 'Times-Italic', TIMES_I], ['F8', 'Courier-Bold', null], ['F9', 'Times-BoldItalic', TIMES_BI], ['F10', 'Helvetica-BoldOblique', HELV_B]];
export const WIDTHS = Object.fromEntries(PDF_FONTS.map(([id, , w]) => [id, w]));
// Fonts of our own embedded in the PDF where a document uses them (doc-fonts.js loads them; 2026-11-07, the user:
// a display serif for titles and a script for names, where the standard fonts made every design look the same):
// { id: { name, bytes, widths (codes 32 to 255, in thousandths), ascent, descent, capHeight, italic, bbox, flags } }.
export const EMBEDDED = {};
const face = (id, fallback) => (EMBEDDED[id] ? { r: id, b: id, i: id, bi: id } : fallback);
export const FACES = {
  sans: { r: 'F1', b: 'F2', i: 'F3', bi: 'F10' }, serif: { r: 'F5', b: 'F6', i: 'F7', bi: 'F9' }, mono: { r: 'F4', b: 'F8', i: 'F4', bi: 'F8' },
  // Until they are loaded (or where they can't be): Times, bold for the display face, italic for the script.
  get display() { return face('F11', { r: 'F6', b: 'F6', i: 'F9', bi: 'F9' }); },
  get script() { return face('F12', { r: 'F7', b: 'F9', i: 'F7', bi: 'F9' }); },
};
// A Windows-1252 code's character (the PDF's text is written in it).
const UNICODE_OF = (code) => (code < 127 || code >= 160 ? code : Object.entries(WIN).find(([, c]) => c === code)?.[0].codePointAt(0) ?? 0);
/** A TrueType font's measures for the PDF: each Windows-1252 code's advance (cmap format 4, hmtx), its heights and box. */
export function ttfInfo(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), tables = {};
  for (let i = 0, n = v.getUint16(4); i < n; i++) {
    const o = 12 + 16 * i;
    tables[String.fromCharCode(...bytes.subarray(o, o + 4))] = v.getUint32(o + 8);
  }
  if (tables.head === undefined || tables.hhea === undefined || tables.hmtx === undefined || tables.cmap === undefined) throw new Error('not a TrueType font');
  const upm = v.getUint16(tables.head + 18), k = 1000 / upm;
  const bbox = [36, 38, 40, 42].map((o) => Math.round(v.getInt16(tables.head + o) * k));
  const ascent = v.getInt16(tables.hhea + 4), descent = v.getInt16(tables.hhea + 6), metrics = v.getUint16(tables.hhea + 34);
  const advance = (g) => v.getUint16(tables.hmtx + 4 * Math.min(g, metrics - 1));
  // The Windows Unicode map (format 4).
  let sub = null;
  for (let i = 0, n = v.getUint16(tables.cmap + 2); i < n && sub === null; i++) {
    const pid = v.getUint16(tables.cmap + 4 + 8 * i), eid = v.getUint16(tables.cmap + 6 + 8 * i), at = tables.cmap + v.getUint32(tables.cmap + 8 + 8 * i);
    if ((pid === 3 && (eid === 1 || eid === 0)) || pid === 0) if (v.getUint16(at) === 4) sub = at;
  }
  const glyph = (u) => {
    if (sub === null) return 0;
    const two = v.getUint16(sub + 6), ends = sub + 14, starts = ends + two + 2, deltas = starts + two, ranges = deltas + two;
    for (let i = 0; i < two / 2; i++) {
      if (u > v.getUint16(ends + 2 * i)) continue;
      const start = v.getUint16(starts + 2 * i);
      if (u < start) return 0;
      const delta = v.getInt16(deltas + 2 * i), ro = v.getUint16(ranges + 2 * i);
      if (!ro) return (u + delta) & 0xffff;
      const g = v.getUint16(ranges + 2 * i + ro + 2 * (u - start));
      return g ? (g + delta) & 0xffff : 0;
    }
    return 0;
  };
  const widths = [];
  for (let code = 32; code <= 255; code++) { const u = UNICODE_OF(code); widths.push(u ? Math.round(advance(glyph(u)) * k) : 0); }
  const os2 = tables['OS/2'];
  const capHeight = os2 !== undefined && v.getUint16(os2) >= 2 ? v.getInt16(os2 + 88) : ascent * 0.7;
  const italic = tables.post !== undefined ? v.getInt32(tables.post + 4) / 65536 : 0;
  return { widths, ascent: Math.round(ascent * k), descent: Math.round(descent * k), capHeight: Math.round(capHeight * k), italic, bbox };
}
/** A font of our own, for the PDF to measure with and embed (`id`: F11 the display face, F12 the script). */
export function registerFont(id, name, bytes, { script = false } = {}) {
  EMBEDDED[id] = { name, bytes, ...ttfInfo(bytes), flags: script ? 40 : 34 };
}
// Emoji and other pictographs have no glyph in these fonts: left out.
export const pictograph = (cp) => cp >= 0x1f000 || (cp >= 0x2600 && cp <= 0x27bf) || cp === 0xfe0f || cp === 0x200d || (cp >= 0x2b00 && cp <= 0x2bff);
export const widthOf = (text, size, font = 'F1') => {
  const own = EMBEDDED[font];
  const table = WIDTHS[font];
  let w = 0;
  for (const ch of text) {
    const c = ch.codePointAt(0);
    if (pictograph(c)) continue;
    if (own) { const code = c < 127 ? c : WIN[ch] ?? (c >= 160 && c <= 255 ? c : 0); w += code >= 32 ? own.widths[code - 32] || 500 : 500; continue; }
    w += !table ? 600 : c >= 32 && c < 127 ? table[c - 32] : 556;
  }
  return (w * size) / 1000;
};
// Characters the PDF's standard fonts don't have, as the nearest they do (2026-11-07: a report's "−0.2 pts", "≤ 4.5" and
// "▲ A$0.16M" printed "?"): the minus as an en dash, signs spelt out, arrows as ASCII, invisible spaces dropped.
const NEAR = { '−': '–', '≤': '<=', '≥': '>=', '≈': '~', '≠': '!=', '→': '->', '←': '<-', '↑': '+', '↓': '-', '▲': '+', '▼': '-', '△': '+', '▽': '-', '′': "'", '″': '"', '‑': '-', '‐': '-', '\u2009': ' ', '\u202f': ' ', '\u2007': ' ', '\u200b': '', '\u2060': '', '\ufeff': '' };
// (Box-drawing lines, "─────" under the 4B's wedding title, printed as "?????": a dash.)
export const nearest = (s) => String(s).replace(/[−≤≥≈≠→←↑↓▲▼△▽′″‑‐\u2009\u202f\u2007\u200b\u2060\ufeff]/g, (ch) => NEAR[ch]).replace(/[\u2500-\u257f]/g, (ch) => (/[│┃║]/.test(ch) ? '|' : /[┼╋╬┬┴├┤┌┐└┘╔╗╚╝]/.test(ch) ? '+' : '-'));
// Text without the pictographs, and without the spaces they leave ("🏕️ THE TRAIL" is "THE TRAIL").
export const clean = (s) => [...nearest(s)].filter((ch) => !pictograph(ch.codePointAt(0))).join('').replace(/ {2,}/g, ' ').trim();
// WinAnsi: Latin-1 as it is, Windows-1252's typographic characters mapped, the rest "?".
export const WIN = { '€': 128, '‚': 130, 'ƒ': 131, '„': 132, '…': 133, '†': 134, '‡': 135, 'ˆ': 136, '‰': 137, 'Š': 138, '‹': 139, 'Œ': 140, 'Ž': 142, '‘': 145, '’': 146, '“': 147, '”': 148, '•': 149, '–': 150, '—': 151, '˜': 152, '™': 153, 'š': 154, '›': 155, 'œ': 156, 'ž': 158, 'Ÿ': 159 };
export const pdfText = (s) => {
  let out = '';
  for (const ch of nearest(s)) {
    const cp = ch.codePointAt(0);
    let c = cp;
    if (pictograph(cp)) continue;
    if (c > 255) c = WIN[ch] ?? 63;
    if (c === 40 || c === 41 || c === 92) out += `\\${String.fromCharCode(c)}`;
    else if (c < 32 || c > 126) out += `\\${c.toString(8).padStart(3, '0')}`;
    else out += String.fromCharCode(c);
  }
  return out.replace(/^ +/, '');
};
export const wrap = (text, size, width, font = 'F1') => {
  const lines = [];
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(/(\s+)/)) {
      if (!word) continue;
      if (line && widthOf(line + word, size, font) > width && word.trim()) {
        lines.push(line.trimEnd());
        line = word.trimStart();
      } else line += word;
    }
    lines.push(line.trimEnd());
  }
  return lines;
};

// Drawing: numbers, colours (fill, stroke), shapes as path operators.
export const n2 = (n) => n.toFixed(2);
export const rgb = (hex) => [0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255).toFixed(3)).join(' ');
export const rg = (hex) => `${rgb(hex)} rg`;
export const RG = (hex) => `${rgb(hex)} RG`;
export const poly = (pts) => `${pts.map(([x, y], i) => `${n2(x)} ${n2(y)} ${i ? 'l' : 'm'}`).join(' ')} h`;
export const circle = (cx, cy, r) => {
  const k = 0.5523 * r;
  return `${n2(cx + r)} ${n2(cy)} m ${n2(cx + r)} ${n2(cy + k)} ${n2(cx + k)} ${n2(cy + r)} ${n2(cx)} ${n2(cy + r)} c ${n2(cx - k)} ${n2(cy + r)} ${n2(cx - r)} ${n2(cy + k)} ${n2(cx - r)} ${n2(cy)} c ${n2(cx - r)} ${n2(cy - k)} ${n2(cx - k)} ${n2(cy - r)} ${n2(cx)} ${n2(cy - r)} c ${n2(cx + k)} ${n2(cy - r)} ${n2(cx + r)} ${n2(cy - k)} ${n2(cx + r)} ${n2(cy)} c`;
};

/** The PDF file of `pages` (each a list of content operators) on pages `W` by `H` points, as bytes. */
export function pdfFile(pages, W, H) {
  // The file: the catalog, the pages, the fonts, then each page and its content.
  const objs = [];
  const add = (s) => objs.push(s) && objs.length;
  const catalog = add(null), pagesObj = add(null);
  const fonts = PDF_FONTS.map(([id, f]) => [id, add(`<< /Type /Font /Subtype /Type1 /BaseFont /${f} /Encoding /WinAnsiEncoding >>`)]);
  // Our own fonts, embedded whole (they are subsets already, fonts/), where a page uses them.
  for (const [id, f] of Object.entries(EMBEDDED)) {
    if (!pages.some((p) => p.some((op) => op.includes(`/${id} `)))) continue;
    const file = add({ dict: `<< /Length ${f.bytes.length} /Length1 ${f.bytes.length} >>`, data: f.bytes });
    const desc = add(`<< /Type /FontDescriptor /FontName /${f.name} /Flags ${f.flags} /FontBBox [${f.bbox.join(' ')}] /ItalicAngle ${f.italic} /Ascent ${f.ascent} /Descent ${f.descent} /CapHeight ${f.capHeight} /StemV 80 /FontFile2 ${file} 0 R >>`);
    fonts.push([id, add(`<< /Type /Font /Subtype /TrueType /BaseFont /${f.name} /FirstChar 32 /LastChar 255 /Widths [${f.widths.join(' ')}] /FontDescriptor ${desc} 0 R /Encoding /WinAnsiEncoding >>`)]);
  }
  const res = `<< /Font << ${fonts.map(([id, n]) => `/${id} ${n} 0 R`).join(' ')} >> >>`;
  const pageIds = pages.map((p) => {
    const content = p.join('\n');
    const c = add(`<< /Length ${new TextEncoder().encode(content).length} >>\nstream\n${content}\nendstream`);
    // A link's area on the page, opening its address (a page's `links`).
    const annots = (p.links ?? []).map((l) => add(`<< /Type /Annot /Subtype /Link /Rect [${[l.x0, l.y0, l.x1, l.y1].map(n2).join(' ')}] /Border [0 0 0] /A << /S /URI /URI (${pdfText(l.url)}) >> >>`));
    return add(`<< /Type /Page /Parent ${pagesObj} 0 R /MediaBox [0 0 ${W} ${H}] /Resources ${res} /Contents ${c} 0 R${annots.length ? ` /Annots [${annots.map((n) => `${n} 0 R`).join(' ')}]` : ''} >>`);
  });
  objs[catalog - 1] = `<< /Type /Catalog /Pages ${pagesObj} 0 R >>`;
  objs[pagesObj - 1] = `<< /Type /Pages /Kids [${pageIds.map((n) => `${n} 0 R`).join(' ')}] /Count ${pageIds.length} >>`;
  let out = '%PDF-1.4\n%âãÏÓ\n';
  const offsets = [];
  const enc = new TextEncoder();
  const bytes = [enc.encode(out)];
  let pos = bytes[0].length;
  objs.forEach((o, i) => {
    offsets.push(pos);
    // (A stream of bytes, a font's file: written as it is.)
    const parts = o?.data ? [enc.encode(`${i + 1} 0 obj\n${o.dict}\nstream\n`), o.data, enc.encode('\nendstream\nendobj\n')] : [enc.encode(`${i + 1} 0 obj\n${o}\nendobj\n`)];
    for (const b of parts) { bytes.push(b); pos += b.length; }
  });
  const xref = `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}trailer\n<< /Size ${objs.length + 1} /Root ${catalog} 0 R >>\nstartxref\n${pos}\n%%EOF\n`;
  bytes.push(enc.encode(xref));
  const all = new Uint8Array(bytes.reduce((n, b) => n + b.length, 0));
  let o = 0;
  for (const b of bytes) { all.set(b, o); o += b.length; }
  return all;
}
