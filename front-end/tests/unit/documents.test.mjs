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
