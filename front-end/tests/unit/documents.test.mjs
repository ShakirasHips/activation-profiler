import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parse, plain, runs } from '../../chat/md.js';
import { render } from '../../chat/md.js';
import { crc32, unzip, zip } from '../../chat/zip.js';
import { documentKind, documentName, docx, documentHtml, makeDocument } from '../../chat/documents.js';
import { loadDocFonts } from '../../chat/doc-fonts.js';
// The documents' own fonts, as the page has them (a display serif, a script).
await loadDocFonts();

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
  assert.deepEqual(names, ['[Content_Types].xml', '_rels/.rels', 'word/_rels/document.xml.rels', 'word/document.xml', 'word/styles.xml', 'word/numbering.xml', 'word/settings.xml']);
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

import { checkbox, documentTurn, documentTurns } from '../../chat/documents.js';
import { mix, palette, themeFor } from '../../chat/themes.js';

test('a follow-up about the document just made is that document written again, with the look it asks for', () => {
  // The user's conversation (2026-11-06): a PDF checklist, then a camping theme for it.
  const [first, second] = documentTurns(['Make a PDF with a packing checklist for a week of camping.', 'can you adjust the style of the document to give it kind of a camping theme']);
  assert.deepEqual(first, { kind: 'pdf', revise: false, about: 'Make a PDF with a packing checklist for a week of camping.', theme: null, form: null });
  assert.equal(second.kind, 'pdf');
  assert.equal(second.revise, true);
  assert.equal(second.theme.name, 'outdoors');
  const prev = first;
  // Changes to it, a look for it, and another kind of file of it.
  assert.equal(documentTurn('add a section on cooking gear', prev)?.revise, true);
  // What it says found thin is written again by the model (the user's "its kind of light on information" went to the chat).
  for (const q of ['its kind of light on information', 'too thin', 'needs more detail', 'there is not enough information in it', 'can you flesh it out', 'it is a bit basic']) {
    const t = documentTurn(q, prev);
    assert.equal(t?.revise, true, q);
    assert.ok(!t.restyle, q);
  }
  for (const q of ['thanks!', 'how long does compost take?', 'the chicken is light on salt']) assert.equal(documentTurn(q, prev), null, q);
  assert.equal(documentTurn('Can you make it shorter?', prev)?.kind, 'pdf');
  assert.equal(documentTurn('what about adding a first aid section?', prev)?.revise, true);
  assert.equal(documentTurn('now turn it into slides', prev)?.kind, 'pptx');
  assert.equal(documentTurn('put it in a spreadsheet', prev)?.kind, 'xlsx');
  assert.equal(documentTurn('make it look nicer', prev)?.theme?.name, 'outdoors'); // named no look: what it is about
  assert.equal(documentTurn('in green please', prev)?.theme?.main, '2E8B3E');
  // Not about it: a question, thanks, a new subject.
  assert.equal(documentTurn("what's a good tent for rain?", prev), null);
  assert.equal(documentTurn('is there anything I missed?', prev), null);
  assert.equal(documentTurn('thanks!', prev), null);
  assert.equal(documentTurn('Love the colours', prev), null);
  assert.equal(documentTurn('How do I keep bears away?', prev), null);
  // With no document before, a follow-up's words are an ordinary question.
  assert.equal(documentTurn('make it shorter', null), null);
  // A new document after one is its own: a CV, in Word, in the CV's own look (forms.js).
  const cv = documentTurn('Write me a CV for a nursing job', prev);
  assert.deepEqual([cv.kind, cv.revise, cv.form, cv.theme.name], ['docx', false, 'cv', 'modern']);
  // A look is kept through later changes.
  const themed = documentTurns(['Make a PDF packing list for the beach', 'give it a theme', 'add sunscreen']);
  // (A packing list is a printed piece since 2026-11-07: the beach's look from the start.)
  assert.deepEqual(themed.map((d) => d.theme?.name), ['ocean', 'ocean', 'ocean']);
});

test('themeFor picks a look by the words asked, by name, by colour, another one, or none', () => {
  assert.equal(themeFor('a camping theme').name, 'outdoors');
  assert.equal(themeFor('make it more festive, christmassy').name, 'festive');
  assert.equal(themeFor('an elegant wedding invitation style').name, 'elegant');
  assert.equal(themeFor('Write a birthday party invitation with fun colours').name, 'party');
  assert.equal(themeFor('give it a theme', null, 'a recipe card for lasagne').name, 'kitchen');
  assert.equal(themeFor('give it a style', null, 'a report').name, 'modern');
  assert.deepEqual(themeFor('make it blue and orange'), { name: 'modern', named: false, main: '1F5FAD', accent: 'E07B24', pictures: true });
  const outdoors = { name: 'outdoors', main: null, accent: null };
  assert.notEqual(themeFor('try a different theme', outdoors).name, 'outdoors');
  assert.equal(themeFor('add more snacks', outdoors), outdoors);
  assert.equal(themeFor('make it plain again', outdoors).name, 'plain'); // asked for: it replaces a look the model chose (2026-11-07)
  assert.equal(themeFor('Make a PDF with a packing checklist for a week of camping.'), null);
  // The colours asked for replace the look's; an accent alone stays an accent.
  const blue = palette({ name: 'outdoors', main: '1F5FAD', accent: null });
  assert.equal(blue.band, '1F5FAD');
  assert.equal(blue.tableHead, '1F5FAD');
  assert.equal(mix('000000', 'FFFFFF', 0.5), '808080');
  assert.equal(palette(null).name, 'plain');
});

test('checklist boxes in every form the models write them', () => {
  assert.deepEqual(checkbox('[ ] Tent'), { done: false, rest: 'Tent' });
  assert.deepEqual(checkbox('[x] Tent'), { done: true, rest: 'Tent' });
  assert.deepEqual(checkbox('☐ Ground sheet'), { done: false, rest: 'Ground sheet' });
  assert.deepEqual(checkbox('✓ Stove'), { done: true, rest: 'Stove' });
  assert.equal(checkbox('Tent [ ]'), null);
});

const CAMP = `# 🏕️ THE TRAIL READY CHECKLIST

One Week of Adventure Awaits

## 🏔️ Shelter & Sleep

- [ ] Tent (rainfly and extra stakes)
- [x] Sleeping bag

☐ Headlamp
☐ Matches

| Layer | Item | Qty |
| --- | --- | --- |
| Base | ☐ Wicking shirts | 2 |
| Shell | Waterproof jacket | 1 |

---

Leave no trace.`;

test('a themed PDF: the look\'s paper, frame and banner with its picture, its typefaces, drawn checkboxes, page numbers', () => {
  const plainText = new TextDecoder('latin1').decode(pdf(CAMP, 'Camp'));
  const text = new TextDecoder('latin1').decode(pdf(CAMP, 'Camp', { name: 'outdoors', main: null, accent: null }));
  const t = palette({ name: 'outdoors' });
  const colour = (hex) => [0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255).toFixed(3)).join(' ');
  assert.match(text, new RegExp(`${colour(t.paper)} rg 0 0 595.28 841.89 re f`)); // the paper
  assert.match(text, /\[5 4\] 0 d 22 22/); // the dashed frame
  assert.match(text, new RegExp(`${colour(t.band)} rg 0 [\\d.]+ 595.28 [\\d.]+ re f`)); // the banner
  assert.match(text, /re W n/); // its picture, kept inside it
  assert.match(text, /\/F8 26 Tf [\d.]+ [\d.]+ Td \(THE TRAIL READY CHECKLIST\) Tj/); // the title in Courier-Bold, no emoji
  assert.match(text, /\/F3 12 Tf [\d.]+ [\d.]+ Td \(One Week of Adventure Awaits\) Tj/); // the line under it
  assert.match(text, /\/F8 14 Tf [\d.]+ [\d.]+ Td \(SHELTER & SLEEP\) Tj/); // a section heading, in capitals
  assert.match(text, /\/BaseFont \/Courier-Bold/);
  assert.match(text, /\(Tent \\\(rainfly and extra stakes\\\)\) Tj/); // the box's text without "[ ]"
  assert.doesNotMatch(text, /\(\[ \]|\(\[x\]/);
  assert.ok((text.match(/8.5 8.5 re B/g) ?? []).length >= 5); // five boxes drawn: list, paragraph and table
  assert.match(text, /\(1 \/ 1\) Tj/); // the page number
  // The plain look has none of it, but draws the boxes too.
  assert.doesNotMatch(plainText, /re W n|\[5 4\]/);
  assert.ok((plainText.match(/8.5 8.5 re B/g) ?? []).length >= 5);
  // Still a well-formed file.
  const start = Number(/startxref\n(\d+)\n%%EOF/.exec(text)[1]);
  const offsets = [...text.slice(start).matchAll(/(\d{10}) 00000 n/g)].map((m) => Number(m[1]));
  offsets.forEach((o, i) => assert.equal(text.slice(o, o + `${i + 1} 0 obj`.length), `${i + 1} 0 obj`));
  // Every look draws.
  for (const name of ['ocean', 'kitchen', 'party', 'festive', 'elegant', 'modern', 'garden', 'autumn']) {
    const s = new TextDecoder('latin1').decode(pdf(CAMP, 'Camp', { name }));
    assert.match(s, /\(1 \/ 1\) Tj/, name);
    assert.doesNotMatch(s, /NaN|undefined/, name);
  }
});

test('a themed Word file, spreadsheet and slides take the look\'s colours, typefaces and banner', () => {
  const theme = { name: 'outdoors', main: null, accent: null }, t = palette(theme);
  const entries = unzip(docx(CAMP, theme));
  const read = (name) => new TextDecoder().decode(entries.find((e) => e.name === name).data);
  const doc = read('word/document.xml'), styles = read('word/styles.xml');
  assert.match(doc, new RegExp(`<w:background w:color="${t.paper}"/>`));
  assert.match(read('word/settings.xml'), /<w:displayBackgroundShape\/>/);
  assert.match(doc, /<w:pgBorders w:offsetFrom="page"><w:top w:val="dashed"/);
  assert.match(doc, /<w:pStyle w:val="Title"\/><\/w:pPr><w:r><w:t xml:space="preserve">THE TRAIL READY CHECKLIST/); // its emoji gives way to the pictures
  assert.match(doc, /<w:pStyle w:val="Subtitle"\/>.*One Week of Adventure Awaits/);
  assert.match(styles, new RegExp(`w:styleId="Title">.*<w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/>`));
  assert.match(styles, new RegExp(`w:styleId="Heading2">.*<w:bottom w:val="dashed".*<w:rFonts w:ascii="Courier New".*<w:color w:val="${t.head}"/>`));
  assert.match(doc, /<w:t>☐<\/w:t><\/w:r><w:r><w:tab\/><\/w:r><w:r><w:t xml:space="preserve">Tent/);
  assert.match(doc, /<w:t>☒<\/w:t>/);
  assert.match(doc, new RegExp(`<w:shd w:val="clear" w:color="auto" w:fill="${t.tableHead}"/>`));
  assert.match(read('word/numbering.xml'), /<w:lvlText w:val="▲"\/>/);
  // Each part's paragraphs and runs closed.
  for (const e of entries) {
    const x = new TextDecoder().decode(e.data);
    assert.equal((x.match(/<w:p>/g) ?? []).length, (x.match(/<\/w:p>/g) ?? []).length, e.name);
    assert.equal((x.match(/<w:r>/g) ?? []).length, (x.match(/<\/w:r>/g) ?? []).length, e.name);
  }
  // Its view: the banner, the look's colours, the boxes.
  const html = documentHtml(CAMP, 'Camp', theme);
  assert.match(html, /<header class="band"><h1>THE TRAIL READY CHECKLIST<\/h1><p>One Week of Adventure Awaits<\/p><svg class="art"/);
  assert.match(html, new RegExp(`background: #${t.band}`));
  assert.match(html, /<li class="check"><span class="box"/);
  assert.match(html, /<span class="box done"/);
  // The spreadsheet's header row, and the slides' background, band and title colour.
  const xl = unzip(xlsx(BUDGET, theme));
  assert.match(new TextDecoder().decode(xl.find((e) => e.name === 'xl/styles.xml').data), new RegExp(`<fgColor rgb="FF${t.tableHead}"/>.*fillId="2"`));
  const pp = unzip(pptx(CAMP, 'Camp', theme));
  const master = new TextDecoder().decode(pp.find((e) => e.name === 'ppt/slideMasters/slideMaster1.xml').data);
  assert.match(master, new RegExp(`<p:bg><p:bgPr><a:solidFill><a:srgbClr val="${t.paper}"/>`));
  const s1 = new TextDecoder().decode(pp.find((e) => e.name === 'ppt/slides/slide1.xml').data);
  assert.match(s1, /name="Banner"/); // the cover
  assert.match(s1, new RegExp(`<a:srgbClr val="${t.bandInk}"/></a:solidFill><a:latin typeface="Courier New"/></a:rPr><a:t>THE TRAIL READY CHECKLIST`));
  const s2 = new TextDecoder().decode(pp.find((e) => e.name === 'ppt/slides/slide2.xml').data);
  assert.match(s2, /<a:t>☐ Tent/);
  // The plain look keeps its plain parts.
  assert.doesNotMatch(new TextDecoder().decode(unzip(docx(CAMP)).find((e) => e.name === 'word/document.xml').data), /<w:background|pgBorders|"Title"/);
});

import { ICONS, iconFor, path } from '../../chat/pictures.js';

test('icons: by the emoji before a heading, else its words, else the look\'s own; paths read as lines and curves', () => {
  assert.equal(iconFor('🍲 FEAST IN THE WILDERNESS', 'outdoors'), 'pot');
  assert.equal(iconFor('📋 Instructions'), 'clipboard');
  assert.equal(iconFor('1. Shelter & Sleep System'), 'tent');
  assert.equal(iconFor('2. Clothing & Layers'), 'shirt');
  assert.equal(iconFor('4. Hygiene & Health'), 'soap');
  assert.equal(iconFor('6. Final Pre-Trip Checklist'), 'flag');
  assert.equal(iconFor('Budget'), 'money');
  assert.equal(iconFor('Something else entirely', 'garden'), 'flower');
  assert.ok(Object.keys(ICONS).length >= 60);
  // Q becomes C at two thirds; relative commands add to the point before.
  assert.deepEqual(path('M0 0 Q30 30 60 0 l10 10 Z'), [['M', 0, 0], ['C', 20, 20, 40, 20, 60, 0], ['L', 70, 10], ['Z']]);
});

test('pictures in every kind: icons by the section headings, the banner\'s picture in Word and on the cover slide', () => {
  const theme = { name: 'outdoors', main: null, accent: null, pictures: true };
  const text = new TextDecoder('latin1').decode(pdf(CAMP, 'Camp', theme));
  // The heading moved right for its icon.
  const at = Number(/([\d.]+) [\d.]+ Td \(SHELTER & SLEEP\) Tj/.exec(text)[1]);
  assert.ok(at > 70, `heading at ${at}`);
  const plainHeading = Number(/([\d.]+) [\d.]+ Td \(SHELTER & SLEEP\) Tj/.exec(new TextDecoder('latin1').decode(pdf(CAMP, 'Camp', { ...theme, pictures: false })))[1]);
  assert.equal(plainHeading, 56);
  // Word: the pictures as groups of shapes, each with its own number; the banner's picture under the title.
  const entries = unzip(docx(CAMP, theme));
  const doc = new TextDecoder().decode(entries.find((e) => e.name === 'word/document.xml').data);
  assert.match(doc, /xmlns:wpg=/);
  assert.match(doc, /<w:pStyle w:val="Banner"\/><\/w:pPr><w:r><mc:AlternateContent><mc:Choice Requires="wpg"><w:drawing><wp:inline/);
  assert.match(doc, /<w:pStyle w:val="Heading2"\/><\/w:pPr><w:r><w:rPr><w:position w:val="-\d+"\/><\/w:rPr><mc:AlternateContent>.*?<a:custGeom>.*?<w:t xml:space="preserve">Shelter &amp; Sleep/);
  const ids = [...doc.matchAll(/<wp:docPr id="(\d+)"/g)].map((m) => m[1]);
  assert.equal(ids.length, 2); // the banner's picture and the one section's icon
  assert.equal(new Set(ids).size, ids.length);
  assert.equal((doc.match(/<wpg:wgp>/g) ?? []).length, (doc.match(/<\/wpg:wgp>/g) ?? []).length);
  // The view: an icon by each section heading.
  assert.match(documentHtml(CAMP, 'Camp', theme), /<h2><svg class="icon" viewBox="0 0 100 100"/);
  // Slides: the cover's banner and picture; each slide after it its icon on a circle, its text narrower.
  const pp = unzip(pptx(CAMP, 'Camp', theme));
  const slide = (n) => new TextDecoder().decode(pp.find((e) => e.name === `ppt/slides/slide${n}.xml`).data);
  assert.ok((slide(1).match(/<a:custGeom>/g) ?? []).length >= 3);
  assert.match(slide(2), /<a:custGeom>/);
  assert.doesNotMatch(slide(2), /<a:ext cx="10515600" cy="4351338"\/>/);
  const ids2 = [...slide(2).matchAll(/<p:cNvPr id="(\d+)"/g)].map((m) => m[1]);
  assert.equal(new Set(ids2).size, ids2.length);
  assert.match(slidesHtml(CAMP, 'Camp', theme), /<section class="slide cover"><div class="band"><svg class="art"/);
  // No pictures when asked for none, nor in the elegant look unless asked for, nor in a plain document.
  assert.doesNotMatch(new TextDecoder().decode(unzip(docx(CAMP, { ...theme, pictures: false })).find((e) => e.name === 'word/document.xml').data), /wpg:wgp/);
  assert.equal(palette({ name: 'elegant' }).pictures, false);
  assert.equal(themeFor('an elegant wedding invitation style').pictures, false);
  assert.equal(themeFor('an elegant wedding invitation with pictures').pictures, true);
  assert.equal(themeFor('remove the pictures', theme).pictures, false);
  assert.equal(themeFor('add some pictures', null, 'a camping checklist').name, 'outdoors');
  assert.doesNotMatch(new TextDecoder().decode(unzip(docx(CAMP)).find((e) => e.name === 'word/document.xml').data), /wpg:wgp/);
});

import { svgFrom, svgSize } from '../../chat/documents.js';

test('a request for a picture is one (a drawing verb first, or make… a picture word), and is named by what it shows', () => {
  for (const q of ['Draw a cat', 'can you draw me a cat wearing a hat?', 'Make me a logo for my bakery', 'create an image of a sunset over the sea', 'sketch a house'])
    assert.equal(documentKind(q), 'svg', q);
  for (const q of ['Write a story about a dragon who loves to paint', 'Write a story about a picture', 'how do I draw a cat?', 'draw up a contract for my tenant', 'Draw conclusions from this data', 'what is in this image?'])
    assert.equal(documentKind(q), null, q);
  assert.equal(documentKind('make a pdf with pictures of birds'), 'pdf');
  assert.equal(documentName('svg', '', 'can you draw me a cat wearing a hat?'), 'cat-wearing-a-hat.svg');
  assert.equal(documentName('svg', '', 'create an image of a sunset over the sea'), 'sunset-over-the-sea.svg');
  // A follow-up redraws it, with no look of the page's.
  const [, again] = documentTurns(['Draw a cat', 'make it orange']);
  assert.deepEqual(again, { kind: 'svg', revise: true, about: 'Draw a cat', theme: null });
});

test('svgFrom takes the SVG from a reply, made whole and safe', () => {
  const svg = svgFrom('Here:\n```svg\n<svg width="200" height="100" onload="alert(1)"><script>x()</script><a href="javascript:bad()"><rect width="10" height="10"/></a><foreignObject><div>hi</div></foreignObject></svg>\n```\nDone.');
  assert.equal(svg, '<svg viewBox="0 0 200 100" xmlns="http://www.w3.org/2000/svg" width="200" height="100"><a href="#"><rect width="10" height="10"/></a></svg>');
  // Cut off: closed.
  assert.match(svgFrom('```svg\n<svg viewBox="0 0 10 10"><circle r="3"/>\n```'), /<circle r="3"\/>\n<\/svg>$/);
  // Cut off in the middle of a tag: that tag left out.
  assert.equal(svgFrom('<svg viewBox="0 0 10 10"><circle r="3"/>\n  <path d="M 1 1 L 2'), '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><circle r="3"/>\n</svg>');
  assert.equal(svgFrom('no picture here'), null);
  assert.deepEqual(svgSize('<svg viewBox="0 0 400 300">'), [400, 300]);
  assert.deepEqual(svgSize('<svg width="64" height="32">'), [64, 32]);
  const d = makeDocument('svg', '```svg\n<svg viewBox="0 0 4 4"><rect width="4" height="4"/></svg>\n```', 'draw a square');
  assert.equal(d.name, 'square.svg');
  assert.equal(d.mime, 'image/svg+xml');
  assert.match(d.html, /<img alt="Square" src="data:image\/svg\+xml;charset=utf-8,%3Csvg/);
  assert.throws(() => makeDocument('svg', 'no picture', 'draw a square'));
});

import { colourAsks } from '../../chat/themes.js';

test('colours by part: "make the mountains purple" changes the mountains, not the look (the user, 2026-11-06)', () => {
  assert.deepEqual(colourAsks('make the mountains purple'), { main: [], parts: { mountains: '6A3DA8' }, less: [] });
  assert.deepEqual(colourAsks('purple mountains with an orange sun').parts, { mountains: '6A3DA8', sun: 'E07B24' });
  assert.deepEqual(colourAsks('make the mountains and trees dark purple').parts, { mountains: '45286D', trees: '45286D' });
  assert.deepEqual(colourAsks('headings in navy, text in charcoal').parts, { headings: '1F3A5F', text: '36393D' });
  assert.deepEqual(colourAsks('make the banner #2a9d8f').parts, { banner: '2A9D8F' });
  assert.deepEqual(colourAsks('green and orange').main, ['2E8B3E', 'E07B24']);
  // A thing that is also a colour counts only for a part or after "make it", "in", "colour"…
  assert.deepEqual(colourAsks('Make a PDF menu for my coffee shop'), { main: [], parts: {}, less: [] });
  assert.deepEqual(colourAsks('make it coffee coloured').main, ['6F4E37']);
  // On the camping document: the look kept, the colour where it was asked for, the rest as before.
  const camp = documentTurns(['Make a PDF with a packing checklist for a week of camping.', 'give it a camping theme', 'make the mountains purple', 'and the sun orange']);
  // ("give it a camping theme" named the look: it stays named, 2026-11-07.)
  assert.deepEqual(camp[2].theme, { name: 'outdoors', named: true, main: null, accent: null, pictures: true, parts: { mountains: '6A3DA8' } });
  assert.deepEqual(camp[3].theme.parts, { mountains: '6A3DA8', sun: 'E07B24' });
  const t = palette(camp[3].theme), plainCamp = palette(camp[1].theme);
  assert.equal(t.ridge, '6A3DA8');
  assert.equal(t.sun, 'E07B24');
  assert.equal(t.band, plainCamp.band);
  assert.equal(t.head, plainCamp.head);
  // "make the sea purple" on it isn't the ocean look.
  assert.equal(documentTurn('make the sea purple', camp[1]).theme.name, 'outdoors');
  // The banner changed: the title stays readable on it.
  assert.equal(palette({ name: 'outdoors', parts: { banner: 'F2DE4B' } }).bandInk, '1F1F1F');
  // Drawn so: the purple ridge in the PDF.
  const text = new TextDecoder('latin1').decode(pdf('# Camp\n\n## Gear\n\n- Tent', 'Camp', camp[3].theme));
  assert.match(text, /0\.416 0\.239 0\.659 rg/);
});

test('printed pieces (the user: "Create me some wedding invitations for Jayden & Conchita, this does not result in a pdf") are PDFs in the card layout, in a look of their own', () => {
  const wedding = documentTurn('Create me some wedding invitations for Jayden & Conchita');
  assert.deepEqual([wedding.kind, wedding.theme.name, wedding.theme.card, wedding.theme.pictures], ['pdf', 'elegant', true, false]);
  assert.deepEqual([documentTurn('make a birthday party invitation for my son Max').theme.name], ['party']);
  assert.equal(documentTurn('Make a flyer for my bake sale').kind, 'pdf');
  assert.equal(documentTurn('make a wedding invitation in Word').kind, 'docx');
  assert.equal(documentTurn('Write a letter to my credit card company').kind, 'docx');
  assert.equal(documentTurn('I need a new bank card, what do I do?'), null);
  // A follow-up keeps the card.
  assert.equal(documentTurns(['Create me some wedding invitations for Jayden & Conchita', 'make it gold and navy'])[1].theme.card, true);
  // Centred, in the middle of its page, no page number; Word's paragraphs centred.
  const md = '# Jayden & Conchita\n\nrequest the pleasure of your company\n\n## Saturday, [Date]\n\nat [Time]';
  const text = new TextDecoder('latin1').decode(pdf(md, 'Invitation', wedding.theme));
  assert.match(text, /q 1 0 0 1 0 -[\d.]+ cm/);
  assert.doesNotMatch(text, /\(1 \/ 1\) Tj/);
  const x = Number(/([\d.]+) [\d.]+ Td \(at \[Time\]\) Tj/.exec(text)[1]);
  // An invitation is a card: an A5 page, the line centred on it.
  const pageW = Number(/\/MediaBox \[0 0 ([\d.]+) /.exec(text)[1]);
  assert.equal(pageW, 419.53);
  assert.ok(Math.abs(x + widthOfTime(text) / 2 - pageW / 2) < 30, `at ${x}`);
  const styles = new TextDecoder().decode(unzip(docx(md, wedding.theme)).find((e) => e.name === 'word/styles.xml').data);
  assert.match(styles, /w:styleId="Normal"><w:name w:val="Normal"\/><w:pPr><w:jc w:val="center"\/>/);
});
// "at [Time]" in 14 pt Times: about 56 points wide.
const widthOfTime = () => 56;

import { judgedTurn, mightWantFile } from '../../chat/documents.js';

test('the format judge is asked only where the lists name nothing and the message asks for something; its choice is kept', () => {
  assert.equal(mightWantFile('Make me a handout for my class'), true);
  assert.equal(mightWantFile('Is it possible to make me a CV?'), true);
  assert.equal(mightWantFile("what's the capital of Peru?"), false);
  assert.equal(mightWantFile('create a strong password for me'), false);
  assert.equal(documentKind('design a menu for my cafe'), 'pdf');
  assert.equal(documentKind('make a budget for my trip to Japan'), 'xlsx');
  assert.equal(documentKind("I'd love an illustration of a castle"), 'svg');
  assert.equal(documentKind('make my essay intro better: Technology is everywhere.'), null);
  assert.equal(documentKind('make a sign for my garage sale'), 'pdf');
  assert.equal(documentKind('can you sign up for me'), null);
  // A judged kind is taken as it is, and what follows it reads it as the file before.
  const turns = documentTurns(['Make me a handout on the water cycle', 'add a section on rain'], ['docx']);
  assert.deepEqual(turns[0], { kind: 'docx', revise: false, about: 'Make me a handout on the water cycle', theme: null, form: null });
  assert.equal(turns[1].revise, true);
  assert.equal(documentTurns(['make me a handout'], ['chat'])[0], null);
  assert.equal(judgedTurn('make a poster for the fete', 'pdf').theme.card, true);
});

test('a printed piece without "PDF" said every way (the user: "i have to specifiy as a pdf for it to work")', () => {
  for (const q of ['Create a Christmas card for my grandma', 'Christmas card for my grandma', 'can you do a Christmas card for my grandma', 'I would like a Christmas card for my grandma',
    "I'd like a christmas card for grandma please", 'can I have a Christmas card for my nan', 'a christmas card for grandma', 'a flyer for my bake sale', 'birthday invitation for Max turning 7'])
    assert.equal(documentKind(q), 'pdf', q);
  // News or a question about one isn't a request: the judge is asked of the news, never of a question.
  assert.equal(documentKind('I got a lovely Christmas card from my grandma'), null);
  assert.equal(mightWantFile('what should I write in a Christmas card?'), false);
  assert.equal(documentKind('can I have a glass of water'), null);
  // The judge's Word for a printed piece is the PDF card.
  assert.equal(judgedTurn('Christmas card for my grandma', 'docx').kind, 'pdf');
});

test('a change to the look alone is laid out again without the model; what it says is written again (the user\'s wedding invitation)', () => {
  const asks = ['Create for me a wedding invitation for Jayden & Conchita', 'Can you change colors to more maroon', 'And can you make the heart black',
    'can you make the border red', 'Can you make the Dress code Fancy', 'Can you move the heart to the bottom', 'make the heart bigger',
    'change the date to June 14 and make it blue', 'remove the heart'];
  const turns = documentTurns(asks);
  assert.deepEqual(turns.map((t) => !!t?.revise), [false, true, true, true, true, true, true, true, true]);
  assert.deepEqual(turns.map((t) => !!t?.restyle), [false, true, true, true, false, true, true, false, true]);
  assert.equal(turns[2].theme.parts.icons, '1A1A1A');
  assert.equal(turns[3].theme.parts.frame, 'C0392B');
  assert.deepEqual(turns[6].theme.layout, { icon: 'bottom', iconSize: 'big' });
  assert.equal(turns[8].theme.layout.icon, 'none');
  // Laid out with the heart at the foot, the page differs from the one with it at the top.
  const text = '---\ntype: invitation\nevent: wedding\nnames: Jayden & Conchita\ndate: Saturday 14 June\nplace: The Old Boathouse\nrsvp: by 1 May\n---\nrequest the pleasure of your company';
  const top = makeDocument('pdf', text, asks[0], turns[4].theme), foot = makeDocument('pdf', text, asks[0], turns[5].theme);
  assert.notDeepEqual(top.bytes, foot.bytes);
});

import { boxItems, isChecklist } from '../../chat/documents.js';
test('a checklist (the user\'s school camp): its items boxed, two columns of short ones; follow-ups about how it looks or what it is for change it', () => {
  assert.ok(isChecklist('Create for me a camping check list pdf, with a camping vibe and mountains. This is for a school camp'));
  assert.ok(!isChecklist('make a flyer for my bake sale'));
  assert.equal(boxItems('## Take\n- Tent\n* [x] Stove\n1. First\n## Please do not bring\n- Phones'), '## Take\n- [ ] Tent\n* [x] Stove\n1. First\n## Please do not bring\n- Phones');
  const first = 'Create for me a camping check list pdf, with a camping vibe and mountains. This is for a school camp';
  const turn = (q) => documentTurns([first, q], ['pdf'])[1];
  for (const q of ['the formating of the document can be better', 'this looks bad', 'tidy it up', 'can you improve the layout']) assert.ok(turn(q)?.revise, q);
  for (const q of ['what does it look like on a phone?', 'is it better to bring a tent or a hammock?']) assert.equal(turn(q), null, q);
  // Winter is its own look, and said of what it is for, the model writes it again for winter.
  const snowy = turn('this is in winter so can you give it a more snowy feel');
  assert.equal(snowy.theme.name, 'winter');
  assert.ok(snowy.revise && !snowy.restyle);
  assert.ok(turn('give it a more snowy feel').restyle);
  assert.equal(turn('make it a Christmas theme').theme.name, 'festive');
  // Laid out: boxes, not bullets, and no file named "for me".
  const d = makeDocument('pdf', '# Camp\n\n## Sleeping\n- Sleeping bag\n- Pillow\n- Roll mat\n- Torch', first, snowy.theme);
  assert.ok(new TextDecoder('latin1').decode(d.bytes).includes('8.5 8.5 re B'));
  assert.equal(documentName('pdf', '- [ ] Tent', first).startsWith('for-me'), false);
});

test("slides from the schema: a section is one slide (a quote, a button, a callout said on it), a heading under a heading is its line, a table is a table", async () => {
  const { schemaSlides, makeDocument: make } = await import('../../chat/documents.js');
  const { parseDoc } = await import('../../chat/schema.js');
  const deck = `---\ntype: presentation\nlook: garden\n---\n# Compost\n\n## The Power of Composting\n\n::: picture wide | a compost heap\n:::\n\nComposting recycles food waste.\n\n::: quote | "Compost is nature's recycling plant."\n:::\n\n::: action button words | Read the Guide\n:::\n\n## What Goes In?\n## Kitchen Scraps Guide\n\n- Peels\n- Coffee grounds\n\n## What Goes Out?\n\n| Item | Avoid |\n|---|---|\n| Meat | Yes |\n| Dairy | Yes |\n\nPests follow these.`;
  const ss = schemaSlides(parseDoc(deck));
  assert.deepEqual(ss.map((s) => s.title), ['Compost', 'The Power of Composting', 'What Goes In?', 'What Goes Out?']);
  assert.ok(ss[1].bullets.some((b) => b.text.startsWith('“Compost is')) && ss[1].bullets.some((b) => b.text === '→ Read the Guide'));
  assert.equal(ss[2].bullets[0].text, 'Kitchen Scraps Guide');
  assert.equal(ss[3].visual.kind, 'table');
  assert.deepEqual(ss[3].visual.head, ['Item', 'Avoid']);
  assert.ok(!ss[3].bullets.some((b) => b.text.includes('Item')), 'the header is no bullet');
  const d = make('pptx', deck, 'slides on compost');
  assert.ok(d.html.includes('<table class="tbl">') && d.html.includes('<th'));
  const files = unzip(d.bytes), slide4 = new TextDecoder().decode(files.find((f) => f.name === 'ppt/slides/slide4.xml').data);
  assert.ok(slide4.includes('<a:tbl>') && slide4.includes('<a:t>Dairy</a:t>'));
});
