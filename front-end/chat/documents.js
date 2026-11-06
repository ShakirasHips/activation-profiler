// Documents from replies (2026-11-06): a question that asks for a document (a letter, a report, a CV, a spreadsheet,
// slides) gets its reply as a file, made here from the reply's Markdown with no server: Word (.docx), a spreadsheet
// (.xlsx), slides (.pptx) and PDF, each written by this module (zip.js for the three that are zips of XML). The page
// shows "Generating…" while the reply is written, then the file, to view in the browser (an HTML page of it, or the
// PDF itself) or save (the user: "it should just show up as a file and they can also view it in browser, and just
// say generating").

import { parse, plain } from './md.js';
import { zip } from './zip.js';

const WRITE = /\b(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|need|want)\b/i;
const KINDS = [
  ['xlsx', /\b(spreadsheet|excel|xlsx|csv|workbook|budget sheet|timesheet)\b/i],
  ['pptx', /\b(slides?|slide deck|deck|presentation|powerpoint|pptx|pitch deck)\b/i],
  ['pdf', /\b(pdf)\b/i],
  ['docx', /\b(letter|cover letter|resume|r[eé]sum[eé]|cv|curriculum vitae|report|essay|memo|minutes|contract|agreement|invoice|proposal|document|word (doc|document|file)|docx|statement|notice|press release|job description|lesson plan|itinerary|recipe card|meal plan|checklist|template)\b/i],
];
// Questions about documents, not for one ("what is a cover letter?", "how do I write a CV?"); "can you write me a
// CV?" is for one.
const ASKING = /^\s*(what|how|why|when|where|which|who|is|are|does|do|should)\b/i;

/** The kind of document `question` asks for ('docx', 'xlsx', 'pptx', 'pdf'), or null for an ordinary question. */
export function documentKind(question) {
  const q = String(question ?? '');
  if (!WRITE.test(q) || ASKING.test(q)) return null;
  for (const [kind, re] of KINDS) if (re.test(q)) return kind;
  return null;
}

/** What the page says of a kind. */
export const KIND_NAMES = { docx: 'Word document', xlsx: 'spreadsheet', pptx: 'slides', pdf: 'PDF' };

/** A file name for the document: the reply's first heading, else the question's words, as a slug, with the kind's extension. */
export function documentName(kind, markdown, question) {
  // The reply's title: a heading it opens with (a heading further down is a section's).
  const blocks = parse(markdown);
  const heading = blocks[0]?.type === 'heading' ? blocks[0] : null;
  let base = heading ? plain(heading.runs) : String(question ?? '').replace(/^\s*(please\s+)?(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|i need|i want)\s+(me\s+|us\s+)?(a|an|the|my|some)?\s*/i, '');
  base = base.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').split('-').slice(0, 6).join('-') || 'document';
  return `${base}.${kind}`;
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[c]);

// --- Word ---

function docxRuns(rs, extra = '') {
  return rs.map((r) => {
    const props = [r.b ? '<w:b/>' : '', r.i ? '<w:i/>' : '', r.c ? '<w:rStyle w:val="Code"/>' : '', extra].join('');
    return `<w:r>${props ? `<w:rPr>${props}</w:rPr>` : ''}<w:t xml:space="preserve">${esc(r.t)}</w:t></w:r>`;
  }).join('');
}
const docxPara = (inner, style = '', num = '') => `<w:p>${style || num ? `<w:pPr>${style ? `<w:pStyle w:val="${style}"/>` : ''}${num}</w:pPr>` : ''}${inner}</w:p>`;
const docxLines = (lines) => lines.map((l) => docxRuns(l)).join('<w:r><w:br/></w:r>');

function docxList(list, level, out) {
  const numId = list.ordered ? 2 : 1;
  for (const it of list.items) {
    out.push(docxPara(docxLines(it.lines), 'ListParagraph', `<w:numPr><w:ilvl w:val="${level}"/><w:numId w:val="${numId}"/></w:numPr>`));
    if (it.sub) docxList(it.sub, Math.min(level + 1, 8), out);
  }
}

function docxBody(blocks) {
  const out = [];
  for (const b of blocks) {
    if (b.type === 'heading') out.push(docxPara(docxRuns(b.runs), `Heading${Math.min(b.level, 3)}`));
    else if (b.type === 'para') out.push(docxPara(docxLines(b.lines)));
    else if (b.type === 'list') docxList(b, 0, out);
    else if (b.type === 'code') out.push(...b.code.split('\n').map((l) => docxPara(docxRuns([{ t: l, c: true }]), 'CodeBlock')));
    else if (b.type === 'rule') out.push('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="1" w:color="999999"/></w:pBdr></w:pPr></w:p>');
    else if (b.type === 'table') {
      const cols = Math.max(b.head.length, ...b.rows.map((r) => r.length));
      const cell = (rs, bold) => `<w:tc><w:tcPr><w:tcW w:w="${Math.floor(9000 / cols)}" w:type="dxa"/></w:tcPr>${docxPara(docxRuns(rs, bold ? '<w:b/>' : ''))}</w:tc>`;
      const row = (r, bold) => `<w:tr>${Array.from({ length: cols }, (_, i) => cell(r[i] ?? [], bold)).join('')}</w:tr>`;
      out.push(`<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblBorders>${['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((s) => `<w:${s} w:val="single" w:sz="4" w:space="0" w:color="999999"/>`).join('')}</w:tblBorders></w:tblPr>${row(b.head, true)}${b.rows.map((r) => row(r, false)).join('')}</w:tbl>`);
    }
  }
  return out.join('');
}

const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const DOCX_STYLES = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="${W}">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="60"/><w:ind w:left="720"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="CodeBlock"><w:name w:val="Code Block"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0"/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
<w:style w:type="character" w:styleId="Code"><w:name w:val="Code"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblCellMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>`;
const DOCX_NUMBERING = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="${W}">
<w:abstractNum w:abstractNumId="0">${Array.from({ length: 9 }, (_, l) => `<w:lvl w:ilvl="${l}"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="${l % 2 ? 'o' : '•'}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 + 360 * l}" w:hanging="360"/></w:pPr>${l % 2 ? '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/></w:rPr>' : ''}</w:lvl>`).join('')}</w:abstractNum>
<w:abstractNum w:abstractNumId="1">${Array.from({ length: 9 }, (_, l) => `<w:lvl w:ilvl="${l}"><w:start w:val="1"/><w:numFmt w:val="${l % 3 === 1 ? 'lowerLetter' : l % 3 === 2 ? 'lowerRoman' : 'decimal'}"/><w:lvlText w:val="%${l + 1}."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 + 360 * l}" w:hanging="360"/></w:pPr></w:lvl>`).join('')}</w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
</w:numbering>`;

/** A Word file of the Markdown, as bytes. */
export function docx(markdown) {
  const body = docxBody(parse(markdown));
  const document = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="${W}"><w:body>${body}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>`;
  return zip([
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>` },
    { name: 'word/_rels/document.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>` },
    { name: 'word/document.xml', data: document },
    { name: 'word/styles.xml', data: DOCX_STYLES },
    { name: 'word/numbering.xml', data: DOCX_NUMBERING },
  ]);
}

// --- The view in the browser: an HTML page of the document ---

const htmlRuns = (rs) => rs.map((r) => {
  let t = esc(r.t);
  if (r.c) t = `<code>${t}</code>`;
  if (r.b) t = `<strong>${t}</strong>`;
  if (r.i) t = `<em>${t}</em>`;
  return t;
}).join('');
const htmlLines = (lines) => lines.map(htmlRuns).join('<br>');
function htmlList(list) {
  const tag = list.ordered ? 'ol' : 'ul';
  return `<${tag}${list.ordered && list.start !== 1 ? ` start="${list.start}"` : ''}>${list.items.map((it) => `<li>${htmlLines(it.lines)}${it.sub ? htmlList(it.sub) : ''}</li>`).join('')}</${tag}>`;
}
function htmlBlocks(blocks) {
  return blocks.map((b) => {
    if (b.type === 'heading') return `<h${Math.min(b.level, 3)}>${htmlRuns(b.runs)}</h${Math.min(b.level, 3)}>`;
    if (b.type === 'para') return `<p>${htmlLines(b.lines)}</p>`;
    if (b.type === 'list') return htmlList(b);
    if (b.type === 'code') return `<pre><code>${esc(b.code)}</code></pre>`;
    if (b.type === 'table') return `<table><thead><tr>${b.head.map((c) => `<th>${htmlRuns(c)}</th>`).join('')}</tr></thead><tbody>${b.rows.map((r) => `<tr>${r.map((c) => `<td>${htmlRuns(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    if (b.type === 'rule') return '<hr>';
    return '';
  }).join('\n');
}

const PAGE_CSS = `
  :root { color-scheme: light; }
  body { margin: 0; padding: 32px 16px; background: #e9e7e2; font: 15px/1.55 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
  hr { border: 0; border-top: 1px solid #bbb; margin: 16px 0; }
  .page { max-width: 720px; margin: 0 auto; background: #fff; padding: 64px 72px; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); min-height: 900px; box-sizing: border-box; }
  h1 { font-size: 1.8em; margin: 0 0 16px; } h2 { font-size: 1.35em; margin: 24px 0 8px; } h3 { font-size: 1.1em; margin: 18px 0 6px; }
  p { margin: 0 0 11px; } ul, ol { margin: 0 0 11px; padding-left: 28px; } li { margin: 2px 0; }
  code { font: 0.92em Consolas, Menlo, monospace; background: #f2f2f2; padding: 0 3px; }
  pre { background: #f2f2f2; padding: 10px 12px; overflow: auto; } pre code { background: none; padding: 0; }
  table { border-collapse: collapse; margin: 0 0 14px; width: 100%; } th, td { border: 1px solid #999; padding: 4px 8px; text-align: left; vertical-align: top; } th { background: #f4f4f4; }
  @media (max-width: 600px) { body { padding: 12px 8px; } .page { padding: 28px 20px; min-height: 0; } }
  @media print { body { background: #fff; padding: 0; } .page { box-shadow: none; padding: 0; max-width: none; } }
`;

/** The document as a page in the browser (the "View" of a Word document or PDF). */
export function documentHtml(markdown, title) {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${PAGE_CSS}</style></head><body><div class="page">${htmlBlocks(parse(markdown))}</div></body></html>`;
}

// --- Spreadsheet ---

/** The reply's tables (Markdown tables, and CSV code blocks), each [[cells]] with its header first; none: the
 *  reply's lines as one column. */
export function sheets(markdown) {
  const blocks = parse(markdown), out = [];
  let title = null;
  for (const b of blocks) {
    if (b.type === 'heading') title = plain(b.runs);
    else if (b.type === 'table') out.push({ title, rows: [b.head.map(plain), ...b.rows.map((r) => r.map(plain))] });
    else if (b.type === 'code' && /^(csv|tsv)$/i.test(b.lang)) {
      const sep = /^tsv$/i.test(b.lang) ? '\t' : ',';
      out.push({ title, rows: b.code.split('\n').filter((l) => l.trim()).map((l) => csvCells(l, sep)) });
    }
  }
  if (!out.length) {
    const lines = [];
    for (const b of blocks) {
      if (b.type === 'heading') lines.push([plain(b.runs)]);
      else if (b.type === 'para') for (const l of b.lines) lines.push([plain(l)]);
      else if (b.type === 'list') for (const it of b.items) lines.push([plain(it.lines[0])]);
      else if (b.type === 'code') for (const l of b.code.split('\n')) lines.push([l]);
    }
    out.push({ title: null, rows: lines.length ? lines : [['']] });
  }
  return out;
}

// A CSV line's cells: quoted ones may hold the separator and doubled quotes.
function csvCells(line, sep) {
  const out = [];
  let cell = '', quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === sep) { out.push(cell.trim()); cell = ''; }
    else cell += ch;
  }
  out.push(cell.trim());
  return out;
}

const col = (i) => {
  let s = '';
  for (i += 1; i > 0; i = Math.floor((i - 1) / 26)) s = String.fromCharCode(65 + ((i - 1) % 26)) + s;
  return s;
};
const NUMBER = /^-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$/;
const sheetName = (t, i) => (t || `Sheet${i + 1}`).replace(/[\\/?*[\]:]/g, ' ').slice(0, 31) || `Sheet${i + 1}`;

/** A spreadsheet of the reply's tables, as bytes. */
export function xlsx(markdown) {
  const ss = sheets(markdown);
  const names = ss.map((sh, i) => sheetName(sh.title, i));
  for (let i = 1; i < names.length; i++) if (names.slice(0, i).includes(names[i])) names[i] = `${names[i].slice(0, 28)} ${i + 1}`;
  const sheetXml = (sh) => {
    const rows = sh.rows.map((r, ri) => `<row r="${ri + 1}">${r.map((c, ci) => {
      const ref = `${col(ci)}${ri + 1}`;
      if (NUMBER.test(c) && !c.endsWith('%')) return `<c r="${ref}"${ri === 0 ? ' s="1"' : ''}><v>${c.replace(/,/g, '')}</v></c>`;
      return `<c r="${ref}" t="inlineStr"${ri === 0 ? ' s="1"' : ''}><is><t xml:space="preserve">${esc(c)}</t></is></c>`;
    }).join('')}</row>`).join('');
    const width = Math.max(10, ...sh.rows.flat().map((c) => Math.min(60, String(c).length + 2)));
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cols><col min="1" max="${Math.max(1, ...sh.rows.map((r) => r.length))}" width="${width}" customWidth="1"/></cols><sheetData>${rows}</sheetData></worksheet>`;
  };
  const files = [
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>${ss.map((_, i) => `<Override PartName="/xl/worksheets/sheet${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`).join('')}</Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>` },
    { name: 'xl/workbook.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>${ss.map((_, i) => `<sheet name="${esc(names[i])}" sheetId="${i + 1}" r:id="rId${i + 1}"/>`).join('')}</sheets></workbook>` },
    { name: 'xl/_rels/workbook.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${ss.map((_, i) => `<Relationship Id="rId${i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet${i + 1}.xml"/>`).join('')}<Relationship Id="rId${ss.length + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>` },
    { name: 'xl/styles.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>` },
    ...ss.map((sh, i) => ({ name: `xl/worksheets/sheet${i + 1}.xml`, data: sheetXml(sh) })),
  ];
  return zip(files);
}

/** The spreadsheet as a page: a grid per sheet. */
export function sheetsHtml(markdown, title) {
  const ss = sheets(markdown);
  const body = ss.map((sh, i) => `<h2>${esc(sheetName(sh.title, i))}</h2><table class="sheet"><thead><tr><th></th>${(sh.rows[0] ?? []).map((_, c) => `<th>${col(c)}</th>`).join('')}</tr></thead><tbody>${sh.rows.map((r, ri) => `<tr><th>${ri + 1}</th>${r.map((c) => `<td class="${NUMBER.test(c) ? 'n' : ''}${ri === 0 ? ' h' : ''}">${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${PAGE_CSS}
  .page { padding: 32px; max-width: none; min-height: 0; }
  .sheet th { background: #eee; color: #555; font-weight: 500; font-size: 0.85em; text-align: center; }
  .sheet td.n { text-align: right; font-variant-numeric: tabular-nums; } .sheet td.h { font-weight: 700; }</style></head><body><div class="page">${body}</div></body></html>`;
}

// --- Slides ---

// How the models write slides without headings: "Slide 1: Title Slide", "Title: …", "Headline: …", and notes to a
// designer ("Visual Suggestion: …", "Speaker Note: …") that aren't slide text.
const SLIDE = /^\s*(?:\*\*)?slide\s*\d+\s*[:.)\u2013-]?\s*(.*?)(?:\*\*)?\s*$/i;
const TITLED = /^\s*(?:\*\*)?(title|headline|heading|subtitle)\s*:\s*(?:\*\*)?\s*(.*?)(?:\*\*)?\s*$/i;
const ASIDE = /^\s*(?:\*\*)?(visual suggestions?|speaker notes?|notes?|image|bullet points?|key points?|key concepts?)\s*:?\s*(?:\*\*)?\s*$/i;
const ASIDE_LINE = /^\s*(?:\*\*)?(visual suggestions?|speaker notes?|image)\s*:/i;

/** The reply as slides: a heading starts one (its text the title), what follows its bullets; no headings: one. */
export function slides(markdown, fallbackTitle) {
  const blocks = parse(markdown), out = [];
  let cur = null;
  const open = (title) => out.push((cur = { title, bullets: [] }));
  const bullet = (text, level = 0) => {
    if (!text.trim() || /^-{3,}$/.test(text.trim()) || ASIDE.test(text) || ASIDE_LINE.test(text)) return;
    const m = SLIDE.exec(text);
    if (m) return open(m[1] || `Slide ${out.length + 1}`);
    const t = TITLED.exec(text);
    if (t && /^(title|headline|heading)$/i.test(t[1]) && (!cur.bullets.length || !cur.title)) {
      cur.title = t[2] || cur.title;
      return;
    }
    cur.bullets.push({ text: t ? t[2] : text, level });
  };
  const listBullets = (list, level) => {
    for (const it of list.items) {
      bullet(it.lines.map(plain).join(' '), level);
      if (it.sub) listBullets(it.sub, Math.min(level + 1, 4));
    }
  };
  for (const b of blocks) {
    if (b.type === 'heading') open(SLIDE.exec(plain(b.runs))?.[1] || plain(b.runs));
    else {
      if (!cur) open(fallbackTitle);
      if (b.type === 'para') for (const l of b.lines) bullet(plain(l));
      else if (b.type === 'list') listBullets(b, 0);
      else if (b.type === 'code') for (const l of b.code.split('\n')) bullet(l);
      else if (b.type === 'table') for (const r of [b.head, ...b.rows]) bullet(r.map(plain).join(' · '));
    }
  }
  if (!out.length) open(fallbackTitle);
  // A slide the model titled "Title Slide" with a title line under it: the line is the title.
  for (const sl of out) if (/^title slide$/i.test(sl.title) && sl.bullets.length) sl.title = sl.bullets.shift().text;
  // A preamble before the first slide ("Here is a presentation.") isn't one.
  return out.filter((sl) => out.length === 1 || sl.title !== fallbackTitle || sl.bullets.length > 1);
}

const P_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"';
const REL_NS = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"';
const OD = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
// A 16:9 slide in EMUs (914,400 an inch): 13.333 by 7.5 inches.
const SW = 12192000, SH = 6858000;

function slideXml(sl, n) {
  const titleXml = `<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="365125"/><a:ext cx="10515600" cy="1325563"/></a:xfrm></p:spPr><p:txBody><a:bodyPr anchor="b"><a:normAutofit/></a:bodyPr><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="3600" b="1"/><a:t>${esc(sl.title)}</a:t></a:r></a:p></p:txBody></p:sp>`;
  const paras = sl.bullets.length ? sl.bullets.map((b) => `<a:p><a:pPr lvl="${b.level}"/><a:r><a:rPr lang="en-US" sz="${b.level ? 1800 : 2200}"/><a:t>${esc(b.text)}</a:t></a:r></a:p>`).join('') : '<a:p><a:endParaRPr lang="en-US"/></a:p>';
  const bodyXml = `<p:sp><p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph idx="1"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="1825625"/><a:ext cx="10515600" cy="4351338"/></a:xfrm></p:spPr><p:txBody><a:bodyPr><a:normAutofit/></a:bodyPr><a:lstStyle/>${paras}</p:txBody></p:sp>`;
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld ${P_NS}><p:cSld name="Slide ${n}"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>${titleXml}${bodyXml}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>`;
}

const PPTX_THEME = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Plain"><a:themeElements><a:clrScheme name="Plain"><a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F3864"/></a:dk2><a:lt2><a:srgbClr val="EEECE1"/></a:lt2><a:accent1><a:srgbClr val="0B6E4F"/></a:accent1><a:accent2><a:srgbClr val="C0504D"/></a:accent2><a:accent3><a:srgbClr val="9BBB59"/></a:accent3><a:accent4><a:srgbClr val="8064A2"/></a:accent4><a:accent5><a:srgbClr val="4BACC6"/></a:accent5><a:accent6><a:srgbClr val="F79646"/></a:accent6><a:hlink><a:srgbClr val="0563C1"/></a:hlink><a:folHlink><a:srgbClr val="954F72"/></a:folHlink></a:clrScheme><a:fontScheme name="Plain"><a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Plain"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="38100"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>`;

const PPTX_MASTER = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster ${P_NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Title Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="365125"/><a:ext cx="10515600" cy="1325563"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr anchor="b"/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Text Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="1825625"/><a:ext cx="10515600" cy="4351338"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp></p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle><a:lvl1pPr algn="l"><a:defRPr sz="3600" b="1"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mj-lt"/></a:defRPr></a:lvl1pPr></p:titleStyle><p:bodyStyle>${[0, 1, 2, 3, 4].map((l) => `<a:lvl${l + 1}pPr marL="${342900 + 457200 * l}" indent="-342900"><a:buFont typeface="Arial"/><a:buChar char="${l % 2 ? '–' : '•'}"/><a:defRPr sz="${[2200, 1800, 1600, 1400, 1400][l]}"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mn-lt"/></a:defRPr></a:lvl${l + 1}pPr>`).join('')}</p:bodyStyle><p:otherStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:otherStyle></p:txStyles></p:sldMaster>`;

const PPTX_LAYOUT = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout ${P_NS} type="obj" preserve="1"><p:cSld name="Title and Content"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>`;

/** A slides file of the reply, as bytes. */
export function pptx(markdown, fallbackTitle = 'Slides') {
  const ss = slides(markdown, fallbackTitle);
  const files = [
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>${ss.map((_, i) => `<Override PartName="/ppt/slides/slide${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>`).join('')}</Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/officeDocument" Target="ppt/presentation.xml"/></Relationships>` },
    { name: 'ppt/presentation.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation ${P_NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>${ss.map((_, i) => `<p:sldId id="${256 + i}" r:id="rId${i + 3}"/>`).join('')}</p:sldIdLst><p:sldSz cx="${SW}" cy="${SH}"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:defaultTextStyle></p:presentation>` },
    { name: 'ppt/_rels/presentation.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideMaster" Target="slideMasters/slideMaster1.xml"/><Relationship Id="rId2" Type="${OD}/theme" Target="theme/theme1.xml"/>${ss.map((_, i) => `<Relationship Id="rId${i + 3}" Type="${OD}/slide" Target="slides/slide${i + 1}.xml"/>`).join('')}</Relationships>` },
    { name: 'ppt/slideMasters/slideMaster1.xml', data: PPTX_MASTER },
    { name: 'ppt/slideMasters/_rels/slideMaster1.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="${OD}/theme" Target="../theme/theme1.xml"/></Relationships>` },
    { name: 'ppt/slideLayouts/slideLayout1.xml', data: PPTX_LAYOUT },
    { name: 'ppt/slideLayouts/_rels/slideLayout1.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>` },
    { name: 'ppt/theme/theme1.xml', data: PPTX_THEME },
    ...ss.flatMap((sl, i) => [
      { name: `ppt/slides/slide${i + 1}.xml`, data: slideXml(sl, i + 1) },
      { name: `ppt/slides/_rels/slide${i + 1}.xml.rels`, data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>` },
    ]),
  ];
  return zip(files);
}

/** The slides as a page: one card each. */
export function slidesHtml(markdown, title) {
  const ss = slides(markdown, title);
  const body = ss.map((sl, i) => `<section class="slide"><h2>${esc(sl.title)}</h2><ul>${sl.bullets.map((b) => `<li style="margin-left:${b.level * 1.4}em">${esc(b.text)}</li>`).join('')}</ul><span class="n">${i + 1} / ${ss.length}</span></section>`).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>
  :root { color-scheme: light; } body { margin: 0; padding: 24px 16px; background: #e9e7e2; font: 15px/1.5 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
  .slide { position: relative; max-width: 720px; aspect-ratio: 16 / 9; margin: 0 auto 20px; background: #fff; padding: 36px 48px; box-sizing: border-box; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); overflow: hidden; display: flex; flex-direction: column; }
  .slide h2 { margin: 0 0 16px; font-size: 1.7em; } .slide ul { margin: 0; padding-left: 22px; font-size: 1.05em; } .slide li { margin: 4px 0; list-style: disc; }
  .slide .n { position: absolute; right: 16px; bottom: 10px; font-size: 0.7em; color: #888; }
  @media (max-width: 600px) { .slide { padding: 20px 24px; aspect-ratio: auto; min-height: 160px; } }</style></head><body>${body}</body></html>`;
}

// --- PDF ---
// Written here too: A4 pages in the standard Helvetica (and Courier for code), which every reader has, so nothing is
// embedded; text in WinAnsi (Latin-1), other characters as "?". Lines are wrapped by Helvetica's widths.

const HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584];
const widthOf = (text, size, mono) => {
  let w = 0;
  for (const ch of text) {
    const c = ch.charCodeAt(0);
    w += mono ? 600 : c >= 32 && c < 127 ? HELV[c - 32] : 556;
  }
  return (w * size) / 1000;
};
// WinAnsi: Latin-1 as it is, a few typographic characters mapped, the rest "?".
const WIN = { '\u2013': 150, '\u2014': 151, '\u2018': 145, '\u2019': 146, '\u201c': 147, '\u201d': 148, '\u2022': 149, '\u2026': 133, '\u20ac': 128 };
const pdfText = (s) => {
  let out = '';
  for (const ch of s) {
    const cp = ch.codePointAt(0);
    let c = cp;
    // Emoji and other pictographs have no glyph in Helvetica: left out. Other characters past Latin-1: "?".
    if (cp >= 0x1f000 || (cp >= 0x2600 && cp <= 0x27bf) || cp === 0xfe0f || cp === 0x200d) continue;
    if (c > 255) c = WIN[ch] ?? 63;
    if (c === 40 || c === 41 || c === 92) out += `\\${String.fromCharCode(c)}`;
    else if (c < 32 || c > 126) out += `\\${c.toString(8).padStart(3, '0')}`;
    else out += String.fromCharCode(c);
  }
  return out.replace(/^ +/, '');
};
const wrap = (text, size, width, mono = false) => {
  const lines = [];
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(/(\s+)/)) {
      if (!word) continue;
      if (line && widthOf(line + word, size, mono) > width && word.trim()) {
        lines.push(line.trimEnd());
        line = word.trimStart();
      } else line += word;
    }
    lines.push(line.trimEnd());
  }
  return lines;
};

/** A PDF of the reply, as bytes. */
export function pdf(markdown, title = 'Document') {
  const W = 595.28, H = 841.89, M = 56, LINE = 1.4;
  const pages = [];
  let ops = [], y = H - M;
  const newPage = () => { ops = []; pages.push(ops); y = H - M; };
  newPage();
  const need = (h) => { if (y - h < M) newPage(); };
  const text = (font, size, x, yy, s) => ops.push(`BT /${font} ${size} Tf ${x.toFixed(2)} ${yy.toFixed(2)} Td (${pdfText(s)}) Tj ET`);
  // A run of lines of one font, wrapped to `width` from x, each on its own line; `prefix` goes before the first.
  const lines = (s, { font = 'F1', size = 11, x = M, width = W - 2 * M, before = 0, after = 6, mono = false } = {}) => {
    if (before) { y -= before; }
    for (const l of wrap(s, size, width, mono)) {
      need(size * LINE);
      y -= size * LINE;
      text(font, size, x, y, l);
    }
    y -= after;
  };
  const runsText = (rs) => rs.map((r) => r.t).join('');
  const boldish = (rs) => rs.length && rs.every((r) => r.b);
  const blocks = parse(markdown);
  // The title at the top, unless the document opens with its own heading.
  if (blocks[0]?.type !== 'heading') lines(title, { font: 'F2', size: 18, after: 14 });
  const list = (l, level) => {
    let n = l.start;
    for (const it of l.items) {
      const mark = l.ordered ? `${n++}.` : '\u2022';
      const x = M + 16 * level;
      need(11 * LINE);
      text('F1', 11, x, y - 11 * LINE, mark);
      lines(it.lines.map(runsText).join('\n'), { x: x + 16, width: W - 2 * M - 16 * level - 16, after: 3 });
      if (it.sub) list(it.sub, level + 1);
    }
    y -= 3;
  };
  for (const b of blocks) {
    if (b.type === 'heading') lines(runsText(b.runs), { font: 'F2', size: [18, 13.5, 12][Math.min(b.level, 3) - 1], before: 8, after: 6 });
    else if (b.type === 'para') lines(b.lines.map(runsText).join('\n'), { font: boldish(b.lines[0]) ? 'F2' : 'F1' });
    else if (b.type === 'list') list(b, 0);
    else if (b.type === 'rule') {
      need(14);
      y -= 7;
      ops.push(`0.7 G 0.5 w ${M} ${y.toFixed(2)} m ${(W - M).toFixed(2)} ${y.toFixed(2)} l S`);
      y -= 7;
    } else if (b.type === 'code') {
      const ls = b.code.split('\n').flatMap((l) => wrap(l, 9.5, W - 2 * M - 16, true));
      need(Math.min(ls.length, 3) * 9.5 * LINE + 10);
      let at = 0;
      while (at < ls.length) {
        const fit = Math.max(1, Math.min(ls.length - at, Math.floor((y - M - 10) / (9.5 * LINE))));
        const h = fit * 9.5 * LINE + 10;
        ops.push(`0.95 g ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re f 0 g`);
        let yy = y - 5;
        for (const l of ls.slice(at, at + fit)) { yy -= 9.5 * LINE; text('F4', 9.5, M + 8, yy, l); }
        y -= h;
        at += fit;
        if (at < ls.length) newPage();
      }
      y -= 8;
    } else if (b.type === 'table') {
      const cols = Math.max(b.head.length, ...b.rows.map((r) => r.length)), cw = (W - 2 * M) / cols;
      const row = (cells, bold) => {
        const wrapped = Array.from({ length: cols }, (_, i) => wrap(runsText(cells[i] ?? []), 10, cw - 8));
        const h = Math.max(...wrapped.map((w) => w.length)) * 10 * LINE + 8;
        need(h);
        if (bold) ops.push(`0.93 g ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re f 0 g`);
        ops.push(`0.6 G 0.5 w ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re S`);
        for (let i = 1; i < cols; i++) ops.push(`${(M + cw * i).toFixed(2)} ${y.toFixed(2)} m ${(M + cw * i).toFixed(2)} ${(y - h).toFixed(2)} l S`);
        wrapped.forEach((w, i) => w.forEach((l, k) => text(bold ? 'F2' : 'F1', 10, M + cw * i + 4, y - 4 - (k + 1) * 10 * LINE + 3, l)));
        y -= h;
      };
      row(b.head, true);
      for (const r of b.rows) row(r, false);
      y -= 8;
    }
  }
  // The file: the catalog, the pages, the fonts, then each page and its content.
  const objs = [];
  const add = (s) => objs.push(s) && objs.length;
  const catalog = add(null), pagesObj = add(null);
  const fonts = ['Helvetica', 'Helvetica-Bold', 'Helvetica-Oblique', 'Courier'].map((f) => add(`<< /Type /Font /Subtype /Type1 /BaseFont /${f} /Encoding /WinAnsiEncoding >>`));
  const res = `<< /Font << ${fonts.map((n, i) => `/F${i + 1} ${n} 0 R`).join(' ')} >> >>`;
  const pageIds = pages.map((p) => {
    const content = p.join('\n');
    const c = add(`<< /Length ${new TextEncoder().encode(content).length} >>\nstream\n${content}\nendstream`);
    return add(`<< /Type /Page /Parent ${pagesObj} 0 R /MediaBox [0 0 ${W} ${H}] /Resources ${res} /Contents ${c} 0 R >>`);
  });
  objs[catalog - 1] = `<< /Type /Catalog /Pages ${pagesObj} 0 R >>`;
  objs[pagesObj - 1] = `<< /Type /Pages /Kids [${pageIds.map((n) => `${n} 0 R`).join(' ')}] /Count ${pageIds.length} >>`;
  let out = '%PDF-1.4\n%\u00e2\u00e3\u00cf\u00d3\n';
  const offsets = [];
  const enc = new TextEncoder();
  const bytes = [enc.encode(out)];
  let at = bytes[0].length;
  objs.forEach((o, i) => {
    offsets.push(at);
    const b = enc.encode(`${i + 1} 0 obj\n${o}\nendobj\n`);
    bytes.push(b);
    at += b.length;
  });
  const xref = `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}trailer\n<< /Size ${objs.length + 1} /Root ${catalog} 0 R >>\nstartxref\n${at}\n%%EOF\n`;
  bytes.push(enc.encode(xref));
  const all = new Uint8Array(bytes.reduce((n, b) => n + b.length, 0));
  let o = 0;
  for (const b of bytes) { all.set(b, o); o += b.length; }
  return all;
}

/**
 * The document of `kind` from a reply's Markdown: { name, mime, bytes, html (the view in the browser; null where
 * the file itself is viewed, as a PDF is) }.
 */
export function makeDocument(kind, markdown, question) {
  const name = documentName(kind, markdown, question);
  const title = name.replace(/\.\w+$/, '').replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase());
  if (kind === 'docx') return { name, mime: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', bytes: docx(markdown), html: documentHtml(markdown, title) };
  if (kind === 'xlsx') return { name, mime: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', bytes: xlsx(markdown), html: sheetsHtml(markdown, title) };
  if (kind === 'pptx') return { name, mime: 'application/vnd.openxmlformats-officedocument.presentationml.presentation', bytes: pptx(markdown, title), html: slidesHtml(markdown, title) };
  if (kind === 'pdf') return { name, mime: 'application/pdf', bytes: pdf(markdown, title), html: null };
  throw new Error(`no writer for ${kind}`);
}
