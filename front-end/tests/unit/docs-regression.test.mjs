// Regression tests for documents (2026-11-07; the user: "build in regression testing for everything up to this point").
// Every fixture (front-end/tests/fixtures/docs: the Halcyon review, a report using every block, thirty real replies of
// the 0.8B's package and the 4B, plain Markdown, every form's example, the converters' records, the teacher's raw
// documents) is made into every kind of file it can be, and checked two ways:
//   invariants  every PDF: text inside its page; no two pieces of text overlapping on a line (the space that weighed
//               nothing put "reached" under "A$4.56M"); no "?" the source didn't have (the minus, ≤ and ▲ printed "?");
//               the source's words on the page. Word and slides: the file opens (its parts are there) and keeps the words.
//   snapshots   what each made, as text (a PDF's strings with their page, place, face and size; a Word file's
//               paragraphs; a deck's slides), in front-end/tests/__docsnap__. A change shows as a diff; after an
//               intended one, `UPDATE_DOCSNAP=1 npm run unit` writes them again (read the diff before committing).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { makeDocument } from '../../chat/documents.js';
import { parseDoc, docPdf, schemaMarkdown, isSchema } from '../../chat/schema.js';
import { FORMS, EXAMPLES } from '../../chat/forms.js';
import { unzip } from '../../chat/zip.js';
import { widthOf } from '../../chat/pdf-kit.js';
import { tidy, judgeDoc } from '../../../scripts/docschema_data.mjs';
import { convert } from '../../../scripts/doc_schema.mjs';
import { loadDocFonts } from '../../chat/doc-fonts.js';
// The documents' own fonts, as the page has them (a display serif, a script).
await loadDocFonts();

const HERE = new URL('../', import.meta.url).pathname, FIX = `${HERE}fixtures/docs`, SNAP = `${HERE}__docsnap__`;
const UPDATE = process.env.UPDATE_DOCSNAP === '1';
mkdirSync(SNAP, { recursive: true });

// --- Reading what was made ---

const latin = (b) => new TextDecoder('latin1').decode(b);
// A PDF string's characters (its escapes undone), as WinAnsi codes.
const unescape = (s) => s.replace(/\\([0-7]{3}|[()\\])/g, (_, e) => (e.length === 3 ? String.fromCharCode(parseInt(e, 8)) : e));
/** A PDF of ours (pdf-kit.js's pdfFile: one uncompressed stream a page) as its pages' text: [{ page, x, y, w, size, font, text }]. */
export function pdfTexts(bytes) {
  const s = latin(bytes), [W, H] = (/\/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]/.exec(s) ?? [0, 0, 0]).slice(1).map(Number);
  const out = [];
  [...s.matchAll(/stream\n([\s\S]*?)\nendstream/g)].forEach((m, page) => {
    const stack = [0];
    for (const line of m[1].split('\n')) {
      if (line.startsWith('BT ')) {
        // (The layouts set letter and word spacing every time; the plain writer doesn't.)
        const f = /\/(F\d+) ([\d.]+) Tf(?: (-?[\d.]+) Tc)?(?: (-?[\d.]+) Tw)? (-?[\d.]+) (-?[\d.]+) Td \(((?:\\.|[^\\)])*)\) Tj/.exec(line);
        if (!f) continue;
        const text = unescape(f[7]), size = Number(f[2]);
        const w = widthOf(text, size, f[1]) + Number(f[3] ?? 0) * Math.max(0, text.length - 1) + Number(f[4] ?? 0) * (text.split(' ').length - 1);
        out.push({ page, x: Number(f[5]), y: Number(f[6]) + stack.at(-1), w, size, font: f[1], text });
        continue;
      }
      // The page's moves: q and Q save and restore, "1 0 0 1 0 dy cm" shifts (a piece centred in its page).
      const tokens = line.split(/\s+/);
      tokens.forEach((tok, k) => {
        if (tok === 'q') stack.push(stack.at(-1));
        else if (tok === 'Q') stack.length > 1 && stack.pop();
        else if (tok === 'cm' && tokens[k - 6] === '1' && tokens[k - 3] === '1') stack[stack.length - 1] += Number(tokens[k - 1]);
      });
    }
  });
  return { W, H, pages: [...s.matchAll(/\/Type \/Page\b/g)].length, texts: out };
}
const wordsOf = (s) => String(s ?? '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').match(/[a-z0-9]+/g) ?? [];
const xmlText = (x) => x.replace(/<w:br\/>/g, ' ').replace(/<w:tab\/>/g, '\t').replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&amp;/g, '&');

// --- Invariants ---

function checkPdf(name, bytes, source) {
  const { W, H, pages, texts } = pdfTexts(bytes);
  assert.ok(pages >= 1, `${name}: has pages`);
  const problems = [];
  for (const t of texts) {
    if (t.x < -0.5 || t.x + t.w > W + 0.5 || t.y < 0 || t.y > H) problems.push(`off its page: "${t.text}" at ${t.x.toFixed(0)},${t.y.toFixed(0)} (w ${t.w.toFixed(0)})`);
  }
  // Two pieces of text on one line overlapping (by more than a hair).
  const byPage = new Map();
  for (const t of texts) (byPage.get(t.page) ?? byPage.set(t.page, []).get(t.page)).push(t);
  for (const list of byPage.values()) {
    for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
      const a = list[i], b = list[j];
      if (Math.abs(a.y - b.y) > Math.min(a.size, b.size) * 0.35) continue;
      const over = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      if (over > 1.5) problems.push(`overlap on page ${a.page + 1}: "${a.text}" and "${b.text}" (${over.toFixed(1)} pt)`);
    }
  }
  // No "?" the source didn't have.
  const drawn = texts.map((t) => t.text).join(' ');
  const q = (s) => (s.match(/\?/g) ?? []).length;
  if (q(drawn) > q(source)) problems.push(`${q(drawn) - q(source)} "?" not in the source`);
  assert.deepEqual(problems.slice(0, 8), [], `${name}`);
  return { texts, pages, drawn };
}

// What the source means to show, as words: a schema document's title, text, lists, tables, tiles, fields, quotes,
// buttons and captions (not a picture's description, a chart's figures or the note's own key words), or plain
// Markdown as it is.
function shown(doc) {
  const out = [doc.title, doc.subtitle, doc.meta.header, doc.meta.footer, ...doc.notes.map((n) => n.text)];
  const runsText = (rs) => (rs ?? []).map((r) => r.t).join('');
  const walk = (bs) => {
    for (const b of bs) {
      if (b.type === 'heading') out.push(runsText(b.runs));
      else if (b.type === 'para') out.push(b.lines.map(runsText).join(' '));
      else if (b.type === 'list') { const items = (l) => l.items.forEach((it) => { out.push(it.lines.map(runsText).join(' ')); if (it.sub) items(it.sub); }); items(b); }
      else if (b.type === 'table') out.push(...b.head.map(runsText), ...b.rows.flat().map(runsText));
      else if (b.type === 'code') out.push(b.code);
      else if (b.type === 'quote') out.push(b.text, b.by);
      else if (b.type === 'stats') b.tiles.forEach((x) => out.push(x.value, x.label, x.change));
      else if (b.type === 'fields') b.fields.forEach(([k, v]) => out.push(k, v));
      else if (b.type === 'signature') out.push(...b.people);
      else if (b.type === 'action') out.push(b.text, b.more);
      else if (b.type === 'picture') out.push(b.caption);
      else if (b.type === 'caption') out.push(b.text);
      else if (b.type === 'chart') out.push(b.title);
      else if (b.type === 'callout') { out.push(b.title); walk(b.blocks); }
      else if (b.blocks) walk(b.blocks);
    }
  };
  walk(doc.blocks);
  return out.filter(Boolean).join(' ');
}
function sourceWords(text) {
  return wordsOf(isSchema(text) ? shown(parseDoc(text)) : text);
}
// The share of the source's words found in what was made (and, for the message, some of those missing).
let missing = [];
function recall(source, drawn) {
  const bag = new Map();
  for (const w of wordsOf(drawn)) bag.set(w, (bag.get(w) ?? 0) + 1);
  const words = sourceWords(source).filter((w) => w.length > 2);
  let found = 0;
  missing = [];
  for (const w of words) if ((bag.get(w) ?? 0) > 0) { found++; bag.set(w, bag.get(w) - 1); } else missing.push(w);
  return words.length ? found / words.length : 1;
}

// --- Snapshots ---

function snapshot(file, lines) {
  const path = `${SNAP}/${file}`, now = `${lines.join('\n')}\n`;
  if (UPDATE || !existsSync(path)) { writeFileSync(path, now); return; }
  const was = readFileSync(path, 'utf8');
  if (was === now) return;
  const a = was.split('\n'), b = now.split('\n'), diff = [];
  for (let i = 0; i < Math.max(a.length, b.length) && diff.length < 6; i++) if (a[i] !== b[i]) diff.push(`line ${i + 1}:\n  was: ${a[i] ?? '(none)'}\n  now: ${b[i] ?? '(none)'}`);
  assert.fail(`${file} changed (UPDATE_DOCSNAP=1 to accept):\n${diff.join('\n')}`);
}
const pdfLines = (texts) => texts.map((t) => `p${t.page + 1} ${Math.round(t.x)},${Math.round(t.y)} ${t.font} ${t.size.toFixed(1)} ${t.text}`);
function docxLines(bytes) {
  const files = Object.fromEntries(unzip(bytes).map((f) => [f.name, new TextDecoder().decode(f.data)]));
  for (const part of ['word/document.xml', 'word/styles.xml', '[Content_Types].xml']) assert.ok(files[part], `docx has ${part}`);
  const doc = files['word/document.xml'];
  return [...doc.matchAll(/<w:p\b[\s\S]*?<\/w:p>/g)].map((m) => {
    const style = /<w:pStyle w:val="([^"]+)"/.exec(m[0])?.[1] ?? '';
    return `${style ? `[${style}] ` : ''}${xmlText(m[0]).trim()}`;
  }).filter((l) => l.trim());
}
function pptxLines(bytes) {
  const files = unzip(bytes).map((f) => [f.name, new TextDecoder().decode(f.data)]);
  const slides = files.filter(([n]) => /^ppt\/slides\/slide\d+\.xml$/.test(n)).sort((a, b) => Number(/(\d+)\.xml/.exec(a[0])[1]) - Number(/(\d+)\.xml/.exec(b[0])[1]));
  assert.ok(slides.length >= 1, 'pptx has slides');
  return slides.flatMap(([n, x], k) => [`slide ${k + 1} (${(x.match(/<p:sp>/g) ?? []).length} shapes)`, ...[...x.matchAll(/<a:p>[\s\S]*?<\/a:p>/g)].map((m) => `  ${xmlText(m[0]).trim()}`).filter((l) => l.trim())]);
}

// --- The fixtures ---

const read = (p) => readFileSync(p, 'utf8');
const schemaFixtures = [['halcyon-review', read(`${FIX}/halcyon-review.md`)], ['ledgerly-report', read(`${FIX}/ledgerly-report.md`)],
  ...readdirSync(`${FIX}/models`).sort().map((f) => [`model-${f.replace(/\.md$/, '')}`, read(`${FIX}/models/${f}`)])];
const plainFixtures = readdirSync(`${FIX}/plain`).sort().map((f) => [`plain-${f.replace(/\.md$/, '')}`, read(`${FIX}/plain/${f}`)]);
const formFixtures = Object.keys(FORMS).map((form) => [`form-${form}`, `---\ntype: ${form}\n${EXAMPLES[form][1]}\n---\n${EXAMPLES[form][2]}`, EXAMPLES[form][0]]);

for (const [name, text] of schemaFixtures) {
  test(`schema ${name}: PDF, Word and slides made, nothing off its page or overlapping, its words kept, as before`, () => {
    const pdf = makeDocument('pdf', text, name);
    assert.equal(pdf.schema, true, `${name} read as the schema`);
    const { texts, drawn } = checkPdf(`${name}.pdf`, pdf.bytes, text);
    const r = recall(text, drawn);
    assert.ok(r >= 0.95, `${name}: ${(100 * r).toFixed(1)}% of its words on the page; missing: ${missing.slice(0, 15).join(' ')}`);
    snapshot(`${name}.pdf.txt`, pdfLines(texts));
    const docx = makeDocument('docx', text, name);
    const dl = docxLines(docx.bytes);
    assert.ok(recall(text, dl.join(' ')) >= 0.95, `${name}: Word keeps its words; missing: ${missing.slice(0, 15).join(' ')}`);
    snapshot(`${name}.docx.txt`, dl);
    const pptx = makeDocument('pptx', text, name);
    snapshot(`${name}.pptx.txt`, pptxLines(pptx.bytes));
  });
}

for (const [name, text] of plainFixtures) {
  test(`plain ${name}: every kind of file made, the PDF's text in place, as before`, () => {
    for (const kind of ['pdf', 'docx', 'pptx', 'xlsx']) {
      const d = makeDocument(kind, text, name.replace(/^plain-/, '').replace(/-/g, ' '));
      assert.ok(d.bytes.length > 200, `${name}.${kind} made`);
      if (kind === 'pdf') { const { texts, drawn } = checkPdf(`${name}.pdf`, d.bytes, text); assert.ok(recall(text, drawn) >= 0.95, `${name}: its words`); snapshot(`${name}.pdf.txt`, pdfLines(texts)); }
      if (kind === 'docx') snapshot(`${name}.docx.txt`, docxLines(d.bytes));
      if (kind === 'pptx') snapshot(`${name}.pptx.txt`, pptxLines(d.bytes));
    }
  });
}

for (const [name, text, about] of formFixtures) {
  test(`form ${name}: its own layout, nothing off its page or overlapping, as before`, () => {
    const d = makeDocument('pdf', text, about);
    assert.ok(d.form, `${name} made as its form`);
    const { texts } = checkPdf(`${name}.pdf`, d.bytes, text);
    snapshot(`${name}.pdf.txt`, pdfLines(texts));
  });
}

// The looks a document can be given (a follow-up's "give it a camping theme"), on the report.
for (const look of ['outdoors', 'winter', 'festive', 'elegant', 'party', 'artdeco', 'ocean', 'plain']) {
  test(`the report in the ${look} look: laid out, readable, as before`, () => {
    const text = read(`${FIX}/ledgerly-report.md`);
    const d = makeDocument('pdf', text, 'annual report', { name: look, named: true, main: null, accent: null, pictures: true }, { revise: true });
    const { texts } = checkPdf(`ledgerly-${look}.pdf`, d.bytes, text);
    snapshot(`look-${look}.pdf.txt`, pdfLines(texts));
  });
}

// --- The training data's rules, and the round trip's converters ---

test("the teacher's documents tidied as Claude's review said, and judged as before", () => {
  const rows = read(`${FIX}/teacher-raw.jsonl`).split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const lines = [];
  for (const [k, r] of rows.entries()) {
    const t = tidy(r.answer, r.request), j = judgeDoc(t, r.request);
    lines.push(`=== ${k} ${r.request.slice(0, 60)} | ${j.ok ? 'ok' : `not: ${j.why}`}`, t.trim());
    // What the rules promise, whatever else changes: no page size nobody asked for, tiles a figure first, no foot of
    // placeholders, no "Slide 1:", every block closed.
    if (!/\b(landscape|a5|letter|square|postcard)\b/i.test(r.request)) assert.ok(!/^page:/m.test(t), `${k}: no page size`);
    for (const m of t.matchAll(/^::: stats\n([\s\S]*?)\n:::/gm)) for (const l of m[1].split('\n')) assert.match(l, /^- [£$€¥+\-−~≈<>]?\s?\d/, `${k}: a tile's figure first: ${l}`);
    assert.ok(!/^#{1,3} Slide \d/m.test(t), `${k}: no "Slide 1:"`);
    assert.equal((t.match(/^:::\s*[a-z]/gm) ?? []).length, (t.match(/^:::\s*$/gm) ?? []).length, `${k}: every block closed`);
  }
  snapshot('teacher-tidy.txt', lines);
});

test('the round trip: DocLayNet pages and Crello designs written in the schema, laid out, most of their words kept, as before', () => {
  const recs = read(`${FIX}/records/records.jsonl`).split('\n').filter(Boolean).map((l) => JSON.parse(l));
  for (const r of recs) {
    const conv = convert(r);
    const pdf = docPdf(parseDoc(conv.text));
    const { drawn } = checkPdf(`${r.source}-${r.id}`, pdf.bytes, conv.text);
    const theirs = conv.order.flatMap((e) => wordsOf(e.text)), bag = new Map();
    for (const w of wordsOf(drawn)) bag.set(w, (bag.get(w) ?? 0) + 1);
    let found = 0;
    for (const w of theirs) if ((bag.get(w) ?? 0) > 0) { found++; bag.set(w, bag.get(w) - 1); }
    assert.ok(found / Math.max(1, theirs.length) >= 0.8, `${r.source} ${r.id}: ${(100 * found / theirs.length).toFixed(0)}% of its words`);
    snapshot(`record-${r.source}-${r.id}.md`, [conv.text.trim()]);
  }
});
