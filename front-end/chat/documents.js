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
  const blocks = parse(markdown);
  const heading = blocks.find((b) => b.type === 'heading');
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
    return '';
  }).join('\n');
}

const PAGE_CSS = `
  :root { color-scheme: light; }
  body { margin: 0; padding: 32px 16px; background: #e9e7e2; font: 15px/1.55 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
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

/**
 * The document of `kind` from a reply's Markdown: { name, mime, bytes, html (the view in the browser; null where
 * the file itself is viewed, as a PDF is) }.
 */
export function makeDocument(kind, markdown, question) {
  const name = documentName(kind, markdown, question);
  const title = name.replace(/\.\w+$/, '').replace(/-/g, ' ');
  if (kind === 'docx') return { name, mime: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', bytes: docx(markdown), html: documentHtml(markdown, title) };
  throw new Error(`no writer for ${kind} yet`);
}
