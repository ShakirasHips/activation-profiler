import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parse, plain, runs } from '../../chat/md.js';
import { render } from '../../chat/md.js';
import { crc32, unzip, zip } from '../../chat/zip.js';
import { documentKind, documentName, docx, documentHtml, makeDocument } from '../../chat/documents.js';

const LETTER = `# Cover letter

Dear **Ms Lee**,

I am writing to apply for the *gardener* role at Green Thumbs.

## Why me

- Five years of planting
- A \`clean\` licence
  - and a van

1. First
2. Second

| Year | Role |
| --- | --- |
| 2024 | Head gardener |
| 2022 | Assistant |

\`\`\`text
code here
\`\`\`

Yours sincerely,
Sam`;

test('parse gives the Markdown as blocks: headings, paragraphs, nested lists, a table and code', () => {
  const b = parse(LETTER);
  assert.deepEqual(b.map((x) => x.type), ['heading', 'para', 'para', 'heading', 'list', 'list', 'table', 'code', 'para']);
  assert.equal(b[0].level, 1);
  assert.equal(plain(b[0].runs), 'Cover letter');
  assert.deepEqual(b[1].lines[0], [{ t: 'Dear ' }, { t: 'Ms Lee', b: true }, { t: ',' }]);
  assert.deepEqual(b[2].lines[0][1], { t: 'gardener', i: true });
  assert.equal(b[4].ordered, false);
  assert.deepEqual(b[4].items[1].lines[0], [{ t: 'A ' }, { t: 'clean', c: true }, { t: ' licence' }]);
  assert.equal(plain(b[4].items[1].sub.items[0].lines[0]), 'and a van');
  assert.equal(b[5].ordered, true);
  assert.deepEqual(b[6].head.map(plain), ['Year', 'Role']);
  assert.deepEqual(b[6].rows.map((r) => r.map(plain)), [['2024', 'Head gardener'], ['2022', 'Assistant']]);
  assert.deepEqual(b[7], { type: 'code', lang: 'text', code: 'code here' });
  assert.deepEqual(b[8].lines.map(plain), ['Yours sincerely,', 'Sam']);
});

test('runs keep bold, italic and code apart, and the rest as plain text', () => {
  assert.deepEqual(runs('a **b** c *d* e `f` g'), [{ t: 'a ' }, { t: 'b', b: true }, { t: ' c ' }, { t: 'd', i: true }, { t: ' e ' }, { t: 'f', c: true }, { t: ' g' }]);
  assert.deepEqual(runs('2 * 3 * 4'), [{ t: '2 * 3 * 4' }]);
});

test('the renderer shows a Markdown table as a table', () => {
  const html = render('| a | b |\n| --- | --- |\n| 1 | **2** |\n\nafter').join('');
  assert.match(html, /<table><thead><tr><th>a<\/th><th>b<\/th><\/tr><\/thead><tbody><tr><td>1<\/td><td><strong>2<\/strong><\/td><\/tr><\/tbody><\/table>/);
  assert.match(html, /<p>after/);
});

test('zip writes stored entries that read back whole, with the right CRC', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
  const bytes = zip([{ name: 'a.txt', data: 'hello' }, { name: 'dir/b.bin', data: new Uint8Array([0, 1, 2, 255]) }]);
  assert.equal(bytes[0], 0x50);
  const back = unzip(bytes);
  assert.deepEqual(back.map((e) => e.name), ['a.txt', 'dir/b.bin']);
  assert.equal(new TextDecoder().decode(back[0].data), 'hello');
  assert.deepEqual([...back[1].data], [0, 1, 2, 255]);
});

test('documentKind tells a request for a document from an ordinary question', () => {
  assert.equal(documentKind('Write me a cover letter for a gardener job'), 'docx');
  assert.equal(documentKind('draft a report on our Q3 sales with a table'), 'docx');
  assert.equal(documentKind('make a spreadsheet of my monthly budget'), 'xlsx');
  assert.equal(documentKind('create a 5 slide presentation about bees'), 'pptx');
  assert.equal(documentKind('I need a PDF of the recipe'), 'pdf');
  assert.equal(documentKind('can you write me a CV for a nursing job?'), 'docx');
  assert.equal(documentKind('what is a cover letter?'), null);
  assert.equal(documentKind('how do I write a CV?'), null);
  assert.equal(documentKind('How do I stop my sourdough being so dense?'), null);
  assert.equal(documentKind('Write a website with an increment button'), null);
});

test('documentName comes from the first heading, else the question', () => {
  assert.equal(documentName('docx', LETTER, 'write me a letter'), 'cover-letter.docx');
  assert.equal(documentName('xlsx', 'no heading here', 'Make me a spreadsheet of my monthly budget for 2026'), 'spreadsheet-of-my-monthly-budget-for.xlsx');
  assert.equal(documentName('docx', '', ''), 'document.docx');
});

test('docx is a Word package whose document holds the headings, runs, lists, table and code', () => {
  const entries = unzip(docx(LETTER));
  const names = entries.map((e) => e.name);
  assert.deepEqual(names, ['[Content_Types].xml', '_rels/.rels', 'word/_rels/document.xml.rels', 'word/document.xml', 'word/styles.xml', 'word/numbering.xml']);
  const doc = new TextDecoder().decode(entries[3].data);
  assert.match(doc, /<w:pStyle w:val="Heading1"\/>.*Cover letter/);
  assert.match(doc, /<w:b\/>.*>Ms Lee</);
  assert.match(doc, /<w:i\/>.*>gardener</);
  assert.match(doc, /<w:numId w:val="1"\/>/); // a bullet
  assert.match(doc, /<w:numId w:val="2"\/>/); // a number
  assert.match(doc, /<w:ilvl w:val="1"\/>.*and a van/);
  assert.match(doc, /<w:tbl>.*Head gardener.*<\/w:tbl>/);
  assert.match(doc, /CodeBlock.*code here/);
  assert.match(doc, /<w:br\/>.*>Sam</);
  // Well-formed XML: every tag closed.
  for (const e of entries) {
    const x = new TextDecoder().decode(e.data);
    assert.equal((x.match(/<w:p>/g) ?? []).length, (x.match(/<\/w:p>/g) ?? []).length, e.name);
  }
});

test('the view in the browser is a page with the same structure', () => {
  const html = documentHtml(LETTER, 'cover letter');
  assert.match(html, /<title>cover letter<\/title>/);
  assert.match(html, /<h1>Cover letter<\/h1>/);
  assert.match(html, /<strong>Ms Lee<\/strong>/);
  assert.match(html, /<ul><li>Five years of planting<\/li><li>A <code>clean<\/code> licence<ul><li>and a van<\/li><\/ul><\/li><\/ul>/);
  assert.match(html, /<ol><li>First<\/li><li>Second<\/li><\/ol>/);
  assert.match(html, /<th>Year<\/th>/);
  assert.match(html, /<pre><code>code here<\/code><\/pre>/);
  const d = makeDocument('docx', LETTER, 'write a letter');
  assert.equal(d.name, 'cover-letter.docx');
  assert.ok(d.bytes.length > 1000 && d.html.includes('<h1>'));
});

import { pdf, pptx, sheets, sheetsHtml, slides, slidesHtml, xlsx } from '../../chat/documents.js';

const BUDGET = `# Monthly budget

| Item | Cost |
| --- | --- |
| Rent | 1,200 |
| Food | 450.50 |
| Fun | 12% |

Notes below.

\`\`\`csv
day,steps
Mon,8000
Tue,"9,500"
\`\`\``;

test('sheets takes every table and CSV block, else the lines; xlsx types numbers and bolds the header', () => {
  const ss = sheets(BUDGET);
  assert.equal(ss.length, 2);
  assert.deepEqual(ss[0].rows, [['Item', 'Cost'], ['Rent', '1,200'], ['Food', '450.50'], ['Fun', '12%']]);
  assert.deepEqual(ss[1].rows, [['day', 'steps'], ['Mon', '8000'], ['Tue', '9,500']]);
  assert.deepEqual(sheets('just a line\n\nand another')[0].rows, [['just a line'], ['and another']]);
  const entries = unzip(xlsx(BUDGET));
  const names = entries.map((e) => e.name);
  assert.ok(names.includes('xl/worksheets/sheet1.xml') && names.includes('xl/worksheets/sheet2.xml'));
  const sheet = new TextDecoder().decode(entries.find((e) => e.name === 'xl/worksheets/sheet1.xml').data);
  assert.match(sheet, /<c r="A1" t="inlineStr" s="1"><is><t xml:space="preserve">Item<\/t><\/is><\/c>/);
  assert.match(sheet, /<c r="B2"><v>1200<\/v><\/c>/);
  assert.match(sheet, /<c r="B3"><v>450.50<\/v><\/c>/);
  assert.match(sheet, /<c r="B4" t="inlineStr"><is><t xml:space="preserve">12%<\/t>/);
  const wb = new TextDecoder().decode(entries.find((e) => e.name === 'xl/workbook.xml').data);
  assert.match(wb, /<sheet name="Monthly budget" sheetId="1"/);
  assert.match(wb, /<sheet name="Monthly budget 2" sheetId="2"/);
  assert.match(sheetsHtml(BUDGET, 'budget'), /<td class="n h">Cost<\/td>|<td class=" h">Cost/);
});

test('slides start at each heading with what follows as bullets; pptx holds a slide each', () => {
  const ss = slides(LETTER, 'fallback');
  assert.deepEqual(ss.map((s) => s.title), ['Cover letter', 'Why me']);
  assert.equal(ss[0].bullets[0].text, 'Dear Ms Lee,');
  assert.deepEqual(ss[1].bullets.slice(0, 3).map((b) => [b.text, b.level]), [['Five years of planting', 0], ['A clean licence', 0], ['and a van', 1]]);
  assert.deepEqual(slides('no headings here', 'The title').map((s) => s.title), ['The title']);
  const entries = unzip(pptx(LETTER, 'x'));
  const names = entries.map((e) => e.name);
  assert.ok(names.includes('ppt/slides/slide1.xml') && names.includes('ppt/slides/slide2.xml') && !names.includes('ppt/slides/slide3.xml'));
  const s2 = new TextDecoder().decode(entries.find((e) => e.name === 'ppt/slides/slide2.xml').data);
  assert.match(s2, /<a:t>Why me<\/a:t>/);
  assert.match(s2, /<a:pPr lvl="1"\/>.*<a:t>and a van<\/a:t>/);
  const pres = new TextDecoder().decode(entries.find((e) => e.name === 'ppt/presentation.xml').data);
  assert.equal((pres.match(/<p:sldId /g) ?? []).length, 2);
  assert.match(slidesHtml(LETTER, 'x'), /<section class="slide"><h2>Cover letter<\/h2>/);
});

test('pdf is a PDF with a cross-reference table that points at its objects, and the text in its pages', () => {
  const bytes = pdf(LETTER, 'Cover letter');
  const text = new TextDecoder('latin1').decode(bytes);
  assert.ok(text.startsWith('%PDF-1.4\n'));
  assert.match(text, /\/Type \/Catalog/);
  assert.match(text, /\/Count 1/);
  assert.match(text, /\(Cover letter\) Tj/);
  assert.match(text, /\(Head gardener\) Tj/);
  assert.match(text, /\/F4 9.5 Tf .*\(code here\) Tj/);
  const start = Number(/startxref\n(\d+)\n%%EOF/.exec(text)[1]);
  assert.equal(text.slice(start, start + 4), 'xref');
  const offsets = [...text.slice(start).matchAll(/(\d{10}) 00000 n/g)].map((m) => Number(m[1]));
  offsets.forEach((o, i) => assert.equal(text.slice(o, o + `${i + 1} 0 obj`.length), `${i + 1} 0 obj`));
  // Many paragraphs: more pages.
  const long = pdf(Array.from({ length: 80 }, (_, i) => `Paragraph ${i + 1} with enough words to wrap onto a second line when set in eleven point Helvetica on an A4 page.`).join('\n\n'), 'Long');
  assert.match(new TextDecoder('latin1').decode(long), /\/Count [3-9]/);
  assert.equal(makeDocument('pdf', LETTER, 'make a pdf').html, null);
  assert.equal(makeDocument('xlsx', BUDGET, 'make a spreadsheet').name, 'monthly-budget.xlsx');
  assert.equal(makeDocument('pptx', LETTER, 'make slides').name, 'cover-letter.pptx');
});

test("slides the model wrote as 'Slide 1: …' lines, with titles, headlines and notes to a designer", () => {
  const md = 'Here is a presentation.\n\nSlide 1: Title Slide\nTitle: The Vitality of Bees\nSubtitle: Why they matter\nVisual Suggestion: a honeycomb\nSpeaker Note: introduce bees\n\n---\n\n**Slide 2: The Global Food Source**\nHeadline: The Backbone of Nutrition\nBullet Points:\n- Food security\n- Economic impact\n\nSlide 3: Thanks\nQuestions?';
  const ss = slides(md, 'Bees');
  assert.deepEqual(ss.map((s) => [s.title, s.bullets.map((b) => b.text)]), [
    ['The Vitality of Bees', ['Why they matter']],
    ['The Backbone of Nutrition', ['Food security', 'Economic impact']],
    ['Thanks', ['Questions?']],
  ]);
  assert.equal(documentName('docx', 'Dear Sir,\n\n## Experience\n\nLots.', 'write me a cover letter for a job'), 'cover-letter-for-a-job.docx');
});

test('rules (***, ---) are breaks, not text; emoji leave the PDF, other characters past Latin-1 become ?', () => {
  const md = 'Before\n\n***\n\nAfter\n\n---\n\n# \u{1F3D5}\uFE0F Camp \u2014 \u4e2d';
  assert.deepEqual(parse(md).map((b) => b.type), ['para', 'rule', 'para', 'rule', 'heading']);
  assert.match(render(md).join(''), /<p>Before<\/p><hr><p>After<\/p><hr>/);
  const text = new TextDecoder('latin1').decode(pdf(md, 'T'));
  assert.match(text, /\(Camp \\227 \?\) Tj/);
  assert.doesNotMatch(text, /\(\\360|\(\?\?/);
  assert.match(text, / l S/); // the rule drawn
  assert.match(documentHtml(md, 't'), /<hr>/);
  assert.match(new TextDecoder().decode(unzip(docx(md)).find((e) => e.name === 'word/document.xml').data), /<w:pBdr>/);
});
