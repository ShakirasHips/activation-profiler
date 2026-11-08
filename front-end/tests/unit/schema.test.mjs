import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseDoc, docPdf, isSchema, schemaMarkdown, SCHEMA_NOTE } from '../../chat/schema.js';
import { makeDocument } from '../../chat/documents.js';
import { loadDocFonts } from '../../chat/doc-fonts.js';
// The documents' own fonts, as the page has them (a display serif, a script).
await loadDocFonts();

const latin = (b) => new TextDecoder('latin1').decode(b);
const pages = (b) => (latin(b).match(/\/Type \/Page\b/g) ?? []).length;

const REPORT = `---
type: report
look: modern
colours: navy, teal
footer: Ledgerly Ltd
---
# Ledgerly Annual Report
Confident growth

::: stats
- £48.2m | Revenue
- Customers | 1.2m
:::

## Growth

Revenue grew by a third[^1].

::: chart bar | Revenue by quarter
| Quarter | Revenue |
|---|---|
| Q1 | 10 |
| Q2 | 12 |
:::

::: callout tip | What changed
- Instant payouts
:::

::: quote | Mara Ellis
We built the bank we wanted.
:::

[^1]: Since 2019.`;

test('the schema is read: header, title and subtitle, blocks (a tile written label first turned round), footnotes', () => {
  const d = parseDoc(REPORT);
  assert.equal(d.meta.type, 'report');
  assert.equal(d.title, 'Ledgerly Annual Report');
  assert.equal(d.subtitle, 'Confident growth');
  assert.deepEqual(d.blocks.map((b) => b.type), ['stats', 'heading', 'para', 'chart', 'callout', 'quote']);
  assert.deepEqual(d.blocks[0].tiles, [{ value: '£48.2m', label: 'Revenue' }, { value: '1.2m', label: 'Customers' }]);
  assert.equal(d.blocks[3].kind, 'bar');
  assert.equal(d.blocks[3].rows.length, 2);
  assert.equal(d.blocks[5].by, 'Mara Ellis');
  assert.deepEqual(d.notes, [{ id: '1', text: 'Since 2019.' }]);
  assert.ok(isSchema(REPORT));
  assert.ok(!isSchema('# Just Markdown\n\nA paragraph.'));
});

test('laid out: every block drawn, nothing unknown; a piece fits its one page however much it says', () => {
  const r = docPdf(parseDoc(REPORT));
  assert.deepEqual(r.unknown, []);
  assert.ok(latin(r.bytes).includes('(Ledgerly Annual Report) Tj'));
  const long = `---\ntype: poster\nbackdrop: a crowd at a concert\n---\n# Big Night\n\n${Array.from({ length: 30 }, (_, i) => `Line ${i} of the poster's details.`).join('\n\n')}\n\n::: bottom\n12 High Street\n:::`;
  const p = docPdf(parseDoc(long));
  assert.equal(p.pages, 1);
  assert.ok(latin(p.bytes).includes('(12 High Street) Tj'), 'a line of one style is one string');
});

test('fit: 1 keeps a long document to one page; a split, a panel and columns lay out', () => {
  const body = Array.from({ length: 40 }, (_, i) => `Paragraph ${i} has a few sentences of text in it, enough to wrap onto a second line of the page.`).join('\n\n');
  assert.ok(docPdf(parseDoc(`---\ntype: report\n---\n# Long\n\n${body}`)).pages > 1);
  assert.equal(docPdf(parseDoc(`---\ntype: report\nfit: 1\n---\n# Long\n\n${body.split('\n\n').slice(0, 25).join('\n\n')}`)).pages, 1);
  const r = docPdf(parseDoc('---\ntype: flyer\n---\n# Open Day\n\n::: split right | a school building\n## Come and see\nTours all day.\n:::\n\n::: panel #E53935\nFree entry\n:::\n\n::: columns 2\n::: column\nLeft\n:::\n::: column\nRight\n:::\n:::'));
  assert.deepEqual(r.unknown, []);
  assert.equal(r.pages, 1);
});

test('as Markdown for Word and slides: tiles, titles, quotes and footnotes kept as words, no ::: lines', () => {
  const md = schemaMarkdown(REPORT);
  assert.ok(md.includes('- **£48.2m** Revenue'));
  assert.ok(md.includes('**Revenue by quarter**'));
  assert.ok(md.includes('> We built the bank we wanted.'));
  assert.ok(md.includes('> — Mara Ellis'));
  assert.ok(md.includes('[1] Since 2019.'));
  assert.ok(!/:::/.test(md));
});

test('the page makes a reply in the schema its laid-out PDF (and Word from its words); a form stays a form', () => {
  const d = makeDocument('pdf', REPORT, 'make our annual report');
  assert.equal(d.schema, true);
  assert.equal(d.name, 'ledgerly-annual-report.pdf');
  assert.ok(latin(d.bytes).includes('(Ledgerly Annual Report) Tj'));
  const w = makeDocument('docx', REPORT, 'make our annual report');
  assert.equal(w.name, 'ledgerly-annual-report.docx');
  const inv = makeDocument('pdf', '---\ntype: invitation\nevent: wedding\nnames: Jayden & Conchita\ndate: Saturday 14 June\n---\nrequest the pleasure of your company', 'wedding invitation');
  assert.equal(inv.form, 'invitation');
  assert.equal(inv.schema, undefined);
});

test("the chat model's note is short, and its own example is a document in the schema", () => {
  assert.ok(SCHEMA_NOTE.length < 1400);
  const ex = SCHEMA_NOTE.slice(SCHEMA_NOTE.indexOf('For example:\n') + 13, SCHEMA_NOTE.indexOf('Fill it'));
  const d = parseDoc(ex);
  assert.equal(d.title, 'Summer Fun Run');
  assert.equal(docPdf(d).pages, 1);
});

import { unzip } from '../../chat/zip.js';
test('Word and slides take the blocks as their own: tiles and fields as tables, columns as sections, a footer with the page number; a slide per section with its tiles, chart, quote or picture drawn', () => {
  const text = REPORT.replace('## Growth', '::: columns 2\nLeft words.\n\nRight words.\n:::\n\n## Growth');
  const w = makeDocument('docx', text, 'make our annual report');
  const files = Object.fromEntries(unzip(w.bytes).map((f) => [f.name, new TextDecoder().decode(f.data)]));
  const doc = files['word/document.xml'];
  assert.ok(doc.includes('£48.2m'));
  assert.ok(doc.includes('<w:cols w:num="2"'));
  assert.ok(doc.includes('w:footerReference'));
  assert.ok(files['word/footer1.xml'].includes(' PAGE '));
  assert.ok(files['word/footer1.xml'].includes('Ledgerly Ltd'));
  assert.ok(doc.includes('[1]') && !doc.includes('[^1]'));
  const p = makeDocument('pptx', text, 'make our annual report');
  const slides = unzip(p.bytes).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f.name)).map((f) => new TextDecoder().decode(f.data));
  // A section is a slide, its quote and callout said on it (2026-11-07: they were slides of their own).
  assert.ok(slides.length >= 3);
  assert.ok(slides.some((x) => x.includes('£48.2m')));
  assert.ok(slides.some((x) => x.includes('Revenue by quarter')));
  assert.ok(slides.some((x) => x.includes('We built the bank we wanted.')));
  assert.ok(p.html.includes('class="tiles"'));
});

import { runs, plain, parse, render } from '../../chat/md.js';
import { tileOf, changeOf, statusTone } from '../../chat/schema.js';
test('inline styles: bold, italic, bold italic, struck, code and links read as runs, drawn in their own fonts, links clickable', () => {
  assert.deepEqual(runs('a **b** *i* ***bi*** ~~s~~ `c` [l](https://x.org) [n](javascript:alert(1))'), [{ t: 'a ' }, { t: 'b', b: true }, { t: ' ' }, { t: 'i', i: true }, { t: ' ' }, { t: 'bi', b: true, i: true }, { t: ' ' }, { t: 's', s: true }, { t: ' ' }, { t: 'c', c: true }, { t: ' ' }, { t: 'l', href: 'https://x.org' }, { t: ' [n](javascript:alert(1))' }]);
  const r = docPdf(parseDoc('# T\n\n## Summary\n\nQ3 revenue reached **A$4.56M**, a ~~miss~~ [link](https://example.com) and `code`.'));
  const pdf = latin(r.bytes);
  assert.ok(/\/F2 [\d.]+ Tf[^(]*\(A\$4\.56M\) Tj/.test(pdf), 'the bold words in the bold face');
  assert.ok(pdf.includes('/Subtype /Link') && pdf.includes('(https://example.com)'), 'the link an annotation');
  assert.ok(pdf.includes('(Q3 revenue reached) Tj'), 'words of one style as one string');
});
test('tiles take a change (a triangle, green or red), tables colour a status column and signed changes, a totals row is bold', () => {
  assert.deepEqual(tileOf('A$4.56M | Revenue | ▲ A$0.16M vs target'), { value: 'A$4.56M', label: 'Revenue', change: '▲ A$0.16M vs target' });
  assert.deepEqual(changeOf('▼ 3.4 pts vs target'), { dir: 'down', verdict: 'bad', text: '3.4 pts vs target' });
  assert.deepEqual(changeOf('− 0.2 pts (good)'), { dir: 'down', verdict: 'good', text: '0.2 pts' });
  assert.equal(statusTone('On track'), 'good');
  assert.equal(statusTone('At risk'), 'warn');
  assert.equal(statusTone('Critical'), 'bad');
  assert.equal(statusTone('Finance'), null);
  const pdf = latin(docPdf(parseDoc('# T\n\n::: stats\n- 61 | NPS | ▲ 6 vs target\n- 58.6% | Margin | ▼ 3.4 pts\n:::\n\n| KPI | Change | Status |\n|---|---|---|\n| Revenue | +18.8% | On track |\n| Margin | −1.4 pts | Off track |\n| Total | +4% | On track |')).bytes);
  assert.ok(pdf.includes('0.180 0.490 0.196 rg'), 'green');
  assert.ok(pdf.includes('0.776 0.157 0.157 rg'), 'red');
  assert.ok(/\/F2 [\d.]+ Tf[^(]*\(Total\) Tj/.test(pdf), 'the totals row bold');
  const w = unzip(makeDocument('docx', '---\ntype: report\n---\n# T\n\n## Notes\n\nSee [the site](https://example.com), ~~not this~~.\n\n| KPI | Status |\n|---|---|\n| Revenue | On track |', 'a report').bytes);
  const doc = new TextDecoder().decode(w.find((f) => f.name === 'word/document.xml').data), rels = new TextDecoder().decode(w.find((f) => f.name === 'word/_rels/document.xml.rels').data);
  assert.ok(doc.includes('<w:hyperlink r:id="rIdL1">') && rels.includes('Target="https://example.com" TargetMode="External"'));
  assert.ok(doc.includes('<w:strike/>'));
  assert.ok(doc.includes('w:fill="DDEADE"') || /w:fill="[0-9A-F]{6}"/.test(doc));
});

test('a roadmap: milestones and spans, years rolling on after December, the one that matters marked; a stacked chart', () => {
  const d = parseDoc('# R\n\n## Plan\n\n::: timeline | Next quarter\n- Board vote | Nov 20\n- Campaign | Nov 23 to Dec 22\n- **Price rise** | Jan 15\n- Opening | 8 March\n:::\n\n::: chart stacked | By channel\n| Month | A | B |\n|---|---|---|\n| Apr | 5 | 3 |\n| May | 6 | 4 |\n:::');
  const tl = d.blocks.find((b) => b.type === 'timeline');
  assert.equal(tl.items.length, 4);
  assert.equal(tl.items[1].end - tl.items[1].start, 29);
  assert.ok(tl.items[2].start > tl.items[1].end, 'January after December');
  assert.equal(tl.items[2].key, true);
  assert.equal(tl.items[3].start - tl.items[2].start, 52);
  assert.equal(d.blocks.find((b) => b.type === 'chart').kind, 'stacked');
  const pdf = latin(docPdf(d).bytes);
  assert.ok(pdf.includes('(Jan 15) Tj') && pdf.includes('(Price rise) Tj'));
  assert.ok(pdf.includes('(10) Tj'), "a stacked column's total over it");
  assert.ok(schemaMarkdown('# R\n\n::: timeline\n- Vote | Nov 20\n:::').includes('| Vote | Nov 20 |'));
});

test("the 4B on localhost: a chart closed before its table takes it, a total only as the last row, and a one-page request kept to one page", () => {
  const table = '| Month | Revenue (£) | vs Target |\n|---|---|---|\n| July | 3,200 | -8% |\n| August | 6,500 | +12% |\n| September | 4,800 | -4% |';
  const d = parseDoc(`# T\n\n::: chart bar | Monthly Sales Trend (Q3) |\n:::\n${table}\n:::\n\nAfter.`);
  const ch = d.blocks.find((b) => b.type === 'chart');
  assert.equal(ch.rows.length, 3);
  assert.equal(ch.title, 'Monthly Sales Trend (Q3)', 'no trailing bar');
  assert.ok(!d.blocks.some((b) => b.type === 'table'), 'the table is the chart, not beside it');
  assert.ok(!parseDoc('# T\n\n::: chart bar | Empty\n:::\n\nText.').blocks.some((b) => b.type === 'chart'), 'an empty chart is not drawn');
  const pdf = latin(docPdf(parseDoc('# T\n\n| Metric | Actual |\n|---|---|\n| Total revenue | 14,500 |\n| Repairs | 85 |')).bytes);
  assert.ok(!/\/F2 [\d.]+ Tf[^(]*\(Total revenue\) Tj/.test(pdf), 'a first row named "Total" is no totals row');
  const long = `---\ntype: report\n---\n# Q3\n\n${Array.from({ length: 14 }, (_, k) => `## Part ${k}\n\n${'Words about the quarter and what changed in it. '.repeat(8)}`).join('\n\n')}\n\n::: picture wide | a workshop\n:::`;
  assert.ok(pages(makeDocument('pdf', long, 'a report about Q3').bytes) > 1);
  assert.equal(pages(makeDocument('pdf', long, 'Make a one-page Q3 report').bytes), 1);
  assert.equal(pages(makeDocument('pdf', long.replace('type: report', 'type: report\nfit: 2'), 'Make a one-page Q3 report').bytes), pages(makeDocument('pdf', long.replace('type: report', 'type: report\nfit: 2'), 'a report').bytes), "the header's fit wins");
});

test("the 4B's composting deck: content written into the opener kept, a stats block a figure made one row, the note's placeholders left out", () => {
  const d = parseDoc('# T\n\n## Ratio\n\n::: stats (- 60% | Brown Material)\n::: stats (- 40% | Green Material)\n:::\n\nText.\n\n::: fields (- Key: value)\n:::\n\n::: signature (- Jane Doe, Compost Expert)\n:::\n\n::: fields (- Time to mature: 3-6 months)\n:::');
  const stats = d.blocks.filter((b) => b.type === 'stats');
  assert.equal(stats.length, 1);
  assert.deepEqual(stats[0].tiles.map((x) => x.value), ['60%', '40%']);
  assert.deepEqual(d.blocks.find((b) => b.type === 'signature').people, ['Jane Doe, Compost Expert']);
  const fields = d.blocks.filter((b) => b.type === 'fields');
  assert.deepEqual(fields[0].fields, [], '"(- Key: value)" is the note, not the document');
  assert.deepEqual(fields[1].fields, [['Time to mature', '3-6 months']]);
});

test('designs with the real 4B, 2026-11-07: menus, empty boxes, signatures, titles, moves, pictures and colours as asked', async () => {
  const { menuItems } = await import('../../chat/schema.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const { themeFor, palette } = await import('../../chat/themes.js');
  // A list of dishes with prices is a menu: name, what is in it, price.
  const menu = parseDoc('---\ntype: menu\nlook: elegant\n---\n# Nonna\'s\n\n## Starters\n*   **Bruschetta al Pomodoro** - Toasted sourdough with tomatoes. £6.50\n*   **Carpaccio** - Thin beef. £12.00\n\n::: callout tip | Chef\'s Note\n:::\n:::');
  assert.deepEqual(menuItems(menu.blocks.find((b) => b.type === 'list')), [{ name: 'Bruschetta al Pomodoro', desc: 'Toasted sourdough with tomatoes', price: '£6.50' }, { name: 'Carpaccio', desc: 'Thin beef', price: '£12.00' }]);
  assert.equal(menuItems(parseDoc('# T\n\n- Bring a mat\n- Water $2').blocks.find((b) => b.type === 'list')), null, 'not every item priced: a list');
  assert.ok(!menu.blocks.some((b) => b.type === 'callout'), 'a box with only a title is not drawn');
  const mp = latin(docPdf(menu).bytes);
  assert.ok(mp.includes('(Bruschetta al Pomodoro) Tj') && mp.includes('(\\2436.50) Tj'), 'name and price set apart');
  // Signatures a block each are one row, each name wrapped to its line.
  const cert = parseDoc('---\ntype: certificate\n---\n# Certificate of Achievement\n\n::: signature - Dr. Aris Thorne, Head of Science Committee, 2026\n:::\n\n::: signature - Ms. Ortiz, Principal\n:::\n\n::: signature - Mr. Patel, Science Teacher\n:::');
  assert.deepEqual(cert.blocks.find((b) => b.type === 'signature').people, ['Dr. Aris Thorne, Head of Science Committee, 2026', 'Ms. Ortiz, Principal', 'Mr. Patel, Science Teacher']);
  const cp = latin(docPdf(cert).bytes);
  assert.ok(!cp.includes('(of) Tj'), '"of" on no line of its own in the title');
  // Follow-ups the page does itself: a bigger title, details at the bottom, two columns, no picture, green and white.
  const ts = documentTurns(['Design a flyer for free yoga in Centennial Park, Sundays 9am, bring a mat', 'make the title bigger', 'move the details to the bottom', 'put it in two columns', 'remove the picture']);
  assert.ok(ts.slice(1).every((t) => t.restyle), 'laid out again by the page');
  assert.deepEqual(ts[4].theme.layout, { titleSize: 'big', details: 'bottom', columns: 2 });
  assert.equal(ts[4].theme.nopics, true);
  const flyer = '---\ntype: flyer\nlook: outdoors\n---\n# Free Yoga\nSundays\n\n::: picture wide | a park\n:::\n\n::: fields\n- Time: 9am\n- Place: Centennial Park\n:::\n\nBring a mat.\n\n::: bottom\nFree\n:::';
  const before = makeDocument('pdf', flyer, ts[0].about, ts[0].theme), after = makeDocument('pdf', flyer, ts[0].about, ts[4].theme, { revise: true });
  const yOf = (pdf, s) => Number(new RegExp(`([\\d.]+) Td \\(${s}\\) Tj`).exec(latin(pdf))?.[1]);
  assert.ok(yOf(after.bytes, 'Bring a mat.') > yOf(after.bytes, '9am'), 'the details under the words now');
  assert.ok(yOf(before.bytes, 'Bring a mat.') < yOf(before.bytes, '9am'));
  const look = palette(themeFor('use green and white', { name: 'outdoors', main: null, accent: null }));
  assert.equal(look.paper, 'FFFFFF');
  assert.equal(look.accent, '2E8B3E');
  // A colour in a name is no colour asked for; a look named only by the person replaces the model's.
  assert.equal(documentTurns(['Design a poster for a jazz night at The Blue Room'])[0].theme.main, null);
  const jazz = '---\ntype: poster\nlook: elegant\n---\n# Jazz Night\n\nFriday.';
  const navy = documentTurns(['Design a poster for a jazz night', 'make the background dark navy with gold text']);
  const np = latin(makeDocument('pdf', jazz, navy[0].about, navy[1].theme, { revise: true }).bytes);
  assert.ok(np.includes('/F6 '), "the model's elegant serif kept");
  assert.ok(/0\.788 0\.635 0\.153 rg[^(]*\(Jazz Night\) Tj/.test(np), 'the title in the gold asked for');
});

test("the 4B's pitch deck and the fuller note, 2026-11-07: slots left unfilled dropped, an untitled deck titled and named from the request, buttons a line, full slides shrunk before split, a dark theme", async () => {
  const { SCHEMA_NOTE_ALONE } = await import('../../chat/schema.js');
  const { documentTurns, documentName, schemaSlides } = await import('../../chat/documents.js');
  const { palette, themeFor } = await import('../../chat/themes.js');
  // The note shows slots, not values the model copied ("colours: navy and gold" on a poster nobody asked to colour).
  assert.ok(!/navy|Riverside|Dress code|Smart casual/.test(SCHEMA_NOTE_ALONE));
  assert.ok(SCHEMA_NOTE_ALONE.includes('never on the ::: line'));
  const slotted = parseDoc('---\ntype: poster\ncolours: <the colours named>\n---\n# T\n\n::: stats\n- <figure> | <what it counts>\n- 30% | waste\n:::\n\n<words>\n\nKeep <this> line.');
  assert.equal(slotted.meta.colours, undefined);
  assert.deepEqual(slotted.blocks.find((b) => b.type === 'stats').tiles, [{ value: '30%', label: 'waste' }]);
  assert.ok(schemaMarkdown('# T\n\n<words>\n\nKeep <this> line.').includes('Keep <this> line.'));
  // A deck that begins at "## Slide 1: …": titled and named from the request.
  const q = 'Make a 6-slide pitch deck for Brewbox, a coffee subscription startup';
  const deck = '---\ntype: pitch deck\nlook: modern\n---\n\n## Slide 1: The Problem\n\n' + Array.from({ length: 12 }, (_, k) => `- Point ${k}: subscriptions often lead to stale beans or delivery nightmares for customers.`).join('\n') + '\n\n::: quote | "Most people buy coffee they don\'t drink." - Coffee Industry Report 2023\n:::\n\n::: action\nInvest in Brewbox Today\n:::';
  assert.equal(documentName('pptx', '## Slide 1: The Problem\n\ntext', q), '6-slide-pitch-deck-for-brewbox.pptx');
  const d = makeDocument('pptx', deck, q);
  assert.ok(d.html.includes('Pitch deck for Brewbox, a coffee subscription startup'), 'the cover titled from the request');
  const ss = schemaSlides(parseDoc(deck));
  assert.ok(ss.some((s) => s.bullets.some((b) => b.text === '→ Invest in Brewbox Today')), 'the button a line');
  assert.ok(ss.every((s) => !(s.visual?.kind === 'action')));
  assert.ok(ss.length <= 4, `twelve long points shrunk before split (${ss.length} slides)`);
  assert.ok(ss.some((s) => s.scale < 1));
  assert.ok(d.html.includes('— Coffee Industry Report 2023') || ss.some((s) => s.bullets.some((b) => b.text.includes('— Coffee Industry Report 2023'))), "the quote's source out of its words");
  // A dark theme: dark page, light words, and back.
  const ts = documentTurns([q, 'use a dark theme', 'go back to a light theme']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.dark, true);
  assert.ok(!ts[2].theme.dark);
  const dark = palette(themeFor('use a dark theme', { name: 'modern', main: null, accent: null }));
  assert.equal(dark.paper, '15181D');
  assert.equal(dark.ink, 'E4E4E0');
});

test("the 4B's second round, 2026-11-07: header lines under the header, colour names, a page size only when asked, a design's picture an emblem, a menu's dishes without prices", async () => {
  const { menuItems } = await import('../../chat/schema.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const d = parseDoc('---\ntype: poster\nlook: artdeco\n---\npage: A5; landscape; background: dark navy; text: gold\n---\n# Jazz Night\nA night\n\nWords.');
  assert.deepEqual(d.meta, { type: 'poster', look: 'artdeco', page: 'A5', orientation: 'landscape', background: 'dark navy', text: 'gold' });
  assert.equal(d.title, 'Jazz Night');
  const t = (await import('../../chat/schema.js')).docTheme(d);
  assert.equal(t.paper, '14263E');
  // The model's page size unasked is left out; asked, in the request or a follow-up, it is the page's.
  const pageOf = (pdf) => /\/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]/.exec(latin(pdf)).slice(1).map(Number);
  const poster = '---\ntype: poster\npage: A5 landscape\n---\n# Jazz\n\nFriday.';
  assert.deepEqual(pageOf(makeDocument('pdf', poster, 'Design a poster for a jazz night').bytes), [595.28, 841.89]);
  assert.deepEqual(pageOf(makeDocument('pdf', poster, 'Design an A5 landscape poster for a jazz night').bytes).map(Math.round), [595, 420]);
  const ts = documentTurns(['Design a poster for a jazz night', 'make it A5 landscape']);
  assert.equal(ts[1].restyle, true);
  assert.deepEqual(pageOf(makeDocument('pdf', '---\ntype: poster\n---\n# Jazz\n\nFriday.', ts[1].about, ts[1].theme, { revise: true }).bytes).map(Math.round), [595, 420]);
  // A design's picture: an emblem in a ring (curves), not a pale box.
  const pic = latin(docPdf(parseDoc('---\ntype: poster\n---\n# Jazz\n\n::: picture wide | a saxophone\n:::\n\nFriday.')).bytes);
  assert.ok(/ c [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ c /.test(pic), 'a ring drawn');
  // On a menu, dishes in bold without prices are dishes.
  const m = parseDoc('---\ntype: menu\n---\n# M\n\n- **Avocado Toast**\n  Sliced avocado on rye.\n- **Miso Soup**\n  Miso, tofu and noodles.');
  assert.deepEqual(menuItems(m.blocks.find((b) => b.type === 'list'), true), [{ name: 'Avocado Toast', desc: 'Sliced avocado on rye', price: '' }, { name: 'Miso Soup', desc: 'Miso, tofu and noodles', price: '' }]);
  assert.equal(menuItems(m.blocks.find((b) => b.type === 'list'), false), null);
});

test('a model answering alone is shown the shape of the kind asked for, in slots (2026-11-07)', async () => {
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const menu = schemaNoteAlone('menu', 'pdf'), deck = schemaNoteAlone(null, 'pptx'), poster = schemaNoteAlone('flyer', 'pdf'), report = schemaNoteAlone(null, 'docx');
  assert.ok(menu.includes('- **<dish>** - <what is in it> <its price>') && menu.includes('fair ones for the place') && !menu.includes('<a slide'));
  assert.ok(deck.includes("## <a slide's title>") && deck.includes('type: <what it is: slides>'));
  assert.ok(poster.includes('- When: <day, date and time>') && poster.includes('::: picture wide'));
  assert.ok(report.includes('<an opening paragraph'));
  for (const n of [menu, deck, poster, report]) {
    assert.ok(n.startsWith('(Write the document itself and nothing else, in this format.'), 'the opening a revise rewrites');
    assert.ok(n.includes('never on the ::: line') && n.includes('[placeholder]'));
    assert.ok(n.length < 1800, `short (${n.length})`); // the looks described and the rules grew it from 1,200
    // Every line of the skeleton that is all slots is one the page drops if left unfilled.
  }
  // A skeleton line left unfilled is dropped; one with words of its own is kept.
  const left = parseDoc(`---\ntype: menu\n---\n# Nonna's\n\n## Starters\n- **<dish>** - <what is in it> <price>\n- **Bruschetta** - tomato $9\n- **Ribollita** - <what is in it> $12`);
  assert.deepEqual(left.blocks.find((b) => b.type === 'list').items.map((it) => plain(it.lines[0])), ['Bruschetta - tomato $9', 'Ribollita - $12']);
});

test("the 4B's third round, 2026-11-07: a header without its opening ---, \"artdeco\" as a look, one document of several, colours of the text a restyle, the banner as tall as its lines, a subject's icon over a room's", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const { docSpec } = await import('../../chat/schema.js');
  const bare = parseDoc('type: poster\nlook: artdeco\n---\n# Jazz Night\nAn evening\n\nWords.');
  assert.deepEqual(bare.meta, { type: 'poster', look: 'artdeco' });
  assert.equal(bare.title, 'Jazz Night');
  assert.ok(isSchema('type: poster\nlook: artdeco\n---\n# Jazz Night'));
  assert.deepEqual(parseDoc('Type: notes about it\n\nMore text.').meta, {}, 'a line that only looks like a key is no header');
  assert.equal(docSpec(bare).name, 'artdeco');
  const twice = parseDoc('---\ntype: poster\nlook: artdeco\n---\n# Jazz Night\n\nFirst.\n\n---\n\ntype: poster\nlook: artdeco\n---\n# Jazz Night with navy\n\nSecond.');
  assert.equal(twice.title, 'Jazz Night');
  assert.ok(!JSON.stringify(twice.blocks).includes('Second'), 'the copy after it left out');
  for (const [q, restyle] of [['make the background dark navy with gold text', true], ['make the writing white', true], ['change the text to say Late Jazz', false]]) assert.equal(!!documentTurns(['Design a poster for a jazz night', q])[1].restyle, restyle, q);
  assert.equal(iconFor('A warm, dimly lit room with vintage art deco furniture, soft jazz instruments, and a crowd enjoying music'), 'music');
  // The banner grows with a line under the title that wraps: the words under it move down a line.
  const wordsY = (sub) => Number(new RegExp('([\\d.]+) Td \\(Words\\.\\) Tj').exec(latin(docPdf(parseDoc(`---\ntype: report\nlook: modern\n---\n# Jazz Night at The Blue Room\n${sub}\n\nWords.`)).bytes))[1]);
  assert.ok(wordsY('An evening of jazz') - wordsY('An evening of smooth jazz and live music with friends and the whole of the neighbourhood together and more') > 10);
});

test("the 4B's menu and invitation, 2026-11-07: bracketed prices, a filled slot unwrapped, a stray = line and a style-only block left out, looks described in the note", async () => {
  const { menuItems, schemaNoteAlone } = await import('../../chat/schema.js');
  const m = parseDoc("---\ntype: menu\n---\n# Nonna's\n<the restaurant's food is simple, fresh, and filled with warmth>\n\n## Antipasti\n- **Bruschetta** - toasted sourdough [£6.50]\n- **Arancini** - rice balls (£7.00)");
  assert.equal(m.subtitle, "The restaurant's food is simple, fresh, and filled with warmth");
  assert.deepEqual(menuItems(m.blocks.find((b) => b.type === 'list'), true).map((d) => d.price), ['£6.50', '£7.00']);
  const inv = parseDoc("---\ntype: invitation\nlook: party\n---\n# Mia's 7th Birthday\n=================\n\nWe warmly invite you.\n\n::: colour palette | Pink, Gold, and White\n:::");
  assert.equal(inv.subtitle, 'We warmly invite you.');
  assert.deepEqual(inv.blocks, [], 'nothing of the palette block');
  assert.ok(!JSON.stringify(inv.blocks).includes('==='));
  assert.ok(schemaNoteAlone('invitation', 'pdf').includes('party (birthdays, children)') && schemaNoteAlone('invitation', 'pdf').includes('festive (Christmas)'));
});

test("the 4B's certificate, flyer and deck, 2026-11-07: a border asked for is drawn, a subject's icon over \"in the background\", a figure split from its words", async () => {
  const { tileOf } = await import('../../chat/schema.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const { palette } = await import('../../chat/themes.js');
  assert.equal(palette({ name: 'festive', parts: { frame: '2E8B3E' } }).frame, 'solid');
  assert.equal(palette({ name: 'festive', parts: { frame: '2E8B3E' } }).line, '2E8B3E');
  assert.equal(iconFor('A wide shot of a yoga mat on a grassy park lawn with a park bench in the background'), 'leaf');
  assert.equal(iconFor('Background and context'), 'lightbulb');
  assert.deepEqual(tileOf('24-hour delivery window for all domestic locations'), { value: '24-hour', label: 'delivery window for all domestic locations' });
  assert.deepEqual(tileOf('85% | reduction in waste'), { value: '85%', label: 'reduction in waste' });
});

test("the 4B's wedding invitation, 2026-11-07: a second # the line under the title, \"more minimal\" the same look with less, a typeface asked for", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { palette } = await import('../../chat/themes.js');
  const d = parseDoc('---\ntype: invitation\nlook: elegant\n---\n# Priya & Tom\n# Save the Date for their Wedding\n\nWe cordially invite you.');
  assert.equal(d.title, 'Priya & Tom');
  assert.equal(d.subtitle, 'Save the Date for their Wedding');
  const ts = documentTurns(['Make a wedding invitation for Priya and Tom', 'make it more minimal', 'add a line asking guests to RSVP by 1 May', 'change the font to sans serif']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.name, 'elegant', 'not the modern look');
  assert.equal(ts[1].theme.minimal, true);
  assert.equal(ts[3].theme.minimal, true, 'kept through later turns');
  assert.equal(ts[3].theme.font, 'sans');
  const look = palette(ts[3].theme);
  assert.equal(look.frame, null);
  assert.equal(look.headFont, 'sans');
  const pdf = latin(makeDocument('pdf', '---\ntype: invitation\nlook: elegant\n---\n# Priya & Tom\n\n::: picture wide | a garden\n:::\n\nWords.', ts[3].about, ts[3].theme, { revise: true }).bytes);
  assert.ok(!/\/F6 [\d.]+ Tf/.test(pdf) && /\/F2 [\d.]+ Tf/.test(pdf), 'sans, not the elegant serif');
  assert.ok(!/ c [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ c /.test(pdf), 'no emblem');
});

test("the 4B's flyer and card, 2026-11-07: one light colour is the page, \"less red\" takes red out, style notes and the note's own words aren't the document's", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { palette, colourAsks } = await import('../../chat/themes.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const yellow = palette(documentTurns(['Design a garage sale flyer', 'make it bright yellow'])[1].theme);
  assert.equal(yellow.paper, 'E8C31E');
  assert.equal(yellow.ink, '1A1A1A');
  assert.deepEqual(colourAsks('make it less red'), { main: [], parts: {}, less: ['C0392B'] });
  const card = documentTurns(['Create a Christmas card for my grandma', 'make it less red']);
  assert.equal(card[1].restyle, true);
  const g = palette(card[1].theme);
  assert.equal(g.band, '1E5631', "the festive look's green for its red");
  // Style notes in the text, and the note copied into it, are left out.
  const d = parseDoc('---\ntype: card\nlook: festive\n---\n# To Grandma\n\nLove, Ella\n\n:::\nBackground: Soft snowy white with holly accents\nPaper: 5.5x7.5 inches, single column\n:::\n\n' + schemaNoteAlone('card', 'pdf').split('\n').filter((l) => l.length > 60 && !l.includes('<')).join('\n\n'));
  const words = JSON.stringify(d.blocks) + d.subtitle;
  assert.ok(words.includes('Love, Ella'));
  assert.ok(!/Background|Paper|::: line|placeholder|printed file/.test(words), words);
});

test("the 4B's business card, 2026-11-07: its own shape and size, black and white the plain look, the name bigger a size", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const note = schemaNoteAlone('businesscard', 'pdf');
  assert.ok(note.includes('- Phone: <the phone number>') && note.includes('type: <what it is: business card>') && !note.includes('<an opening paragraph'));
  const pdf = latin(makeDocument('pdf', '---\ntype: business card\nlook: modern\n---\n# Sam Lee\nFreelance Photographer\n\n::: fields\n- Phone: 0412 000 111\n:::', 'Design a business card for Sam Lee').bytes);
  assert.ok(pdf.includes('/MediaBox [0 0 255.12 155.91]'));
  const ts = documentTurns(['Design a business card for Sam Lee, freelance photographer', 'use black and white', 'make the name bigger', 'change the name to Samuel Lee']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.name, 'plain');
  assert.equal(ts[1].theme.named, true);
  assert.equal(ts[2].restyle, true);
  assert.equal(ts[2].theme.layout.titleSize, 'big');
  assert.ok(ts[3].revise && !ts[3].restyle, 'a new name is new words');
});

test("the 4B's deck and sign, 2026-11-07: \"more colourful\" a look asked for, a figure out of a sentence tile, a slide's icon only where its words name one, a drink's cup", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { tileOf } = await import('../../chat/schema.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const ts = documentTurns(['Make a 5-slide presentation about the water cycle for year 5 students', 'make it more colourful']);
  assert.equal(ts[1].theme.name, 'party');
  assert.equal(ts[1].theme.named, true);
  assert.deepEqual(tileOf('Earth has about 71% of its surface covered by water'), { value: '71%', label: 'Earth has about 71% of its surface covered by water' });
  assert.equal(tileOf('It takes about 40 to 60 days for water to cycle').value, '40 to 60 days');
  assert.equal(iconFor('Quarterly review', 'party', false), null);
  assert.equal(iconFor('Cloud Formation', 'party', false), 'umbrella');
  assert.equal(iconFor('A glass of bright yellow lemonade with a slice of lemon'), 'cup');
  const deck = makeDocument('pptx', '---\ntype: slides\nlook: party\n---\n# T\n\n## Quarterly review\n- One\n- Two\n\n## Cloud Formation\n- Vapour cools', 'slides');
  assert.ok(/<section class="slide"><h2>Quarterly review/.test(deck.html), 'no gift by a heading that names nothing');
  assert.ok(/<section class="slide pictured"><h2>Cloud Formation/.test(deck.html));
});

test('a menu as Word: each dish its name, a dotted tab to its price, what is in it under them (2026-11-07)', () => {
  const w = unzip(makeDocument('docx', "---\ntype: menu\nlook: elegant\n---\n# Nonna's\n\n## Antipasti\n- **Bruschetta** - toasted sourdough [£6.50]\n- **Arancini** - rice balls (£7.00)", 'menu as a word doc').bytes);
  const xml = new TextDecoder().decode(w.find((f) => f.name === 'word/document.xml').data);
  assert.ok(xml.includes('<w:tab w:val="right" w:leader="dot"'));
  assert.ok(/Bruschetta<\/w:t><\/w:r><w:r><w:tab\/><\/w:r><w:r><w:rPr><w:b\/>[^>]*(?:>[^<]*)*?<w:t xml:space="preserve">£6.50/.test(xml) || (xml.includes('>Bruschetta<') && xml.includes('>£6.50<')));
  assert.ok(!xml.includes('[£6.50]'));
  assert.ok(/<w:i\/>[\s\S]{0,120}toasted sourdough/.test(xml));
});

test('a line drawn with characters is a rule, and box-drawing characters never print as "?" (the 4B\'s wedding invitation, 2026-11-07)', async () => {
  const { pdfText } = await import('../../chat/pdf-kit.js');
  const d = parseDoc('---\ntype: invitation\n---\n# Priya and Tom\n─────────────────\n\nWe invite you.\n\n═══════\n\nMore.');
  assert.equal(d.subtitle, '');
  assert.deepEqual(d.blocks.map((b) => b.type), ['rule', 'para', 'rule', 'para']);
  assert.ok(!pdfText('a ─ b │ c ┼').includes('?'));
});

test("a change to a document is asked without a skeleton, and a skeleton's slot words copied as text are taken out (the 4B's card, 2026-11-07)", async () => {
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const n = schemaNoteAlone('card', 'pdf', { revise: true });
  assert.ok(!n.includes('<') && n.startsWith('(Write the document itself and nothing else, in this format'), 'the opening the worker rewrites with the change');
  const d = parseDoc("---\ntype: card\nlook: festive\n---\n# Dear Grandma,\n<a line under it>\n\nA warm message of a few sentences, for the person it is to: I hope this holiday brings you warmth.\n\n<who it is from>\n\nFrom Ella");
  const words = d.subtitle + JSON.stringify(d.blocks);
  assert.ok(words.includes('I hope this holiday brings you warmth.') && words.includes('From Ella'));
  assert.ok(!/warm message of a few sentences|who it is from|line under it/.test(words));
});

test("a paragraph describing the design isn't the document's, and a look written with its description is read (the 4B's business card, 2026-11-07)", async () => {
  const { docSpec } = await import('../../chat/schema.js');
  const d = parseDoc('---\ntype: business card\nlook: modern (business)\n---\n# Sam Lee\nFreelance Photographer\n\n::: fields\n- Phone: 0412 000 111\n:::\n\nThe card features a clean, professional layout. The background is a solid dark charcoal colour. The text is printed in white using a crisp, sans-serif typeface.');
  assert.deepEqual(d.blocks.map((b) => b.type), ['fields']);
  assert.equal(docSpec(d).name, 'modern');
  const kept = parseDoc('# Review\nQ3\n\nThis line mixes **bold**, *italic* and ***bold italic*** text with a layout note.\n\nOur design team grew, and the office layout and colour scheme changed.');
  assert.equal(kept.blocks.length, 2, 'words about bold or a design team are kept');
});

test('"add a picture of a lemon": the page sets what the picture shows (or adds one), with a fruit to draw (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const ts = documentTurns(['Make a sign for my lemonade stand, 50 cents a cup', 'add a picture of a lemon', 'add a picture of a cat and a line saying open daily']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.layout.picture, 'lemon');
  assert.ok(ts[2].revise && !ts[2].restyle, 'new words go to the model');
  assert.equal(iconFor('lemon'), 'fruit');
  const sign = '---\ntype: poster\nlook: kitchen\n---\n# Lemonade\n50 cents\n\nCold and fresh.\n\n::: fields\n- Price: 50 cents\n:::';
  const pdf = latin(makeDocument('pdf', sign, ts[1].about, ts[1].theme, { revise: true }).bytes);
  assert.ok(/ c [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ c /.test(pdf), 'a picture added where there was none');
  assert.ok(schemaNoteAlone('poster', 'pdf').includes('dates, times, addresses'));
});

test("a design's emblem: what the picture shows, else what the document is about (a science fair had a gift), a flask for science (2026-11-07)", async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(iconFor('A vibrant scene of students in lab coats examining colorful models'), 'flask');
  assert.equal(iconFor('Science Fair'), 'flask');
  assert.equal(iconFor('a happy crowd', 'party', false), null);
  const poster = (about) => latin(docPdf(parseDoc(`---\ntype: poster\nlook: party\n---\n# Science Fair\nCome along\n\n::: picture wide | ${about}\n:::\n\nWords.`)).bytes);
  assert.equal(poster('a happy crowd of visitors'), poster('a flask'), 'the title names it when the picture says nothing');
});

test('"make the text bigger", "centre everything", "add a border": the page does them, on a document with no look of its own too (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Write a one page report on remote work', 'make the text bigger', 'centre everything', 'add a border', 'change the text to say hello']);
  assert.ok(ts.slice(1, 4).every((t) => t.restyle), 'laid out again by the page');
  assert.deepEqual(ts[3].theme.layout, { fit: 1, textSize: 'big', align: 'centre', frame: 'add' }); // ("a one page report": kept to one page)
  assert.ok(ts[4].revise && !ts[4].restyle, 'new words go to the model');
  const doc = '---\ntype: report\nlook: modern\n---\n# Remote Work\nPros and cons\n\nRemote work saves commuting time.\n\n## Pros\n- Flexibility';
  const a = latin(makeDocument('pdf', doc, ts[0].about, null).bytes), b = latin(makeDocument('pdf', doc, ts[0].about, ts[3].theme, { revise: true }).bytes);
  const size = (s) => Number(/\/F1 ([\d.]+) Tf[^(]*\(Remote work saves/.exec(s)[1]);
  assert.ok(size(b) > size(a) * 1.1, 'bigger words');
  assert.ok(!/ re S/.test(a) && / re S/.test(b), 'a border');
});

test('a menu whose prices are placeholders ("[Price]", no prices given) still has them in the price\'s place (2026-11-07)', async () => {
  const { menuItems } = await import('../../chat/schema.js');
  const d = parseDoc('---\ntype: menu\n---\n# Bean There\n\n## Drinks\n- **Espresso** - Double shot of rich espresso [Price]\n- **Cappuccino** - Steamed milk, espresso and foam [Price]');
  assert.deepEqual(menuItems(d.blocks.find((b) => b.type === 'list'), true).map((x) => [x.desc, x.price]), [['Double shot of rich espresso', '[Price]'], ['Steamed milk, espresso and foam', '[Price]']]);
});

test("a picture's description isn't the document's words; its caption is (the Word view, 2026-11-07)", () => {
  const md = schemaMarkdown('---\ntype: poster\n---\n# Jazz\n\n::: picture wide | A warm, dimly lit room with vintage furniture\n:::\n\n::: picture wide | a crowd | The Blue Room on a Friday\n:::\n\nWords.');
  assert.ok(!md.includes('dimly lit room') && md.includes('The Blue Room on a Friday') && md.includes('Words.'));
});

test('"make it look vintage" is a look the page sets (it went to the model as an edit, 2026-11-07); "it looks great" is thanks', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const t = (q) => documentTurns(['Create a menu for a coffee shop called Bean There', q])[1];
  assert.equal(t('make it look vintage').restyle, true);
  assert.equal(t('make it look vintage').theme.name, 'elegant');
  assert.equal(t('make it look more modern').theme.name, 'modern');
  assert.equal(t('it looks great thanks'), null);
});

test("a rewrite that lost its header's type is the kind asked for; \"$[Price]\" is a price's place (the 4B's coffee menu, 2026-11-07)", async () => {
  const { menuItems } = await import('../../chat/schema.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Create a menu for a coffee shop called Bean There', 'make it look vintage']);
  const pdf = latin(makeDocument('pdf', "---\n# Bean There\nCoffee and pastries\n\n## Drinks\n- **Espresso** - rich [Price]\n- **Latte** - milky [Price]\n\n::: bottom\nOpen daily\n:::", ts[1].about, ts[1].theme, { revise: true }).bytes);
  assert.ok(/\(Bean\) Tj/.test(pdf) || /\/F6 (?:[4-9]\d|\d{3})[\d.]* Tf/.test(pdf), 'laid out as a design: the title as display type');
  const d = parseDoc('---\ntype: menu\n---\n# Bean\n\n- **Espresso** - Double shot $[Price]\n- **Latte** - Milky $[Price]');
  assert.deepEqual(menuItems(d.blocks.find((b) => b.type === 'list'), true).map((x) => [x.desc, x.price]), [['Double shot', '$[Price]'], ['Milky', '$[Price]']]);
});

test('a checklist or a menu put in a spreadsheet is a table: section, item, done; section, dish, what is in it, price (2026-11-07)', async () => {
  const { sheets, documentTurns } = await import('../../chat/documents.js');
  const list = sheets(schemaMarkdown('---\ntype: checklist\n---\n# Camping\n\n## Shelter\n- [ ] Tent\n- [x] Sleeping bag\n\n## Food\n- [ ] Stove'));
  assert.deepEqual(list[0].rows, [['Section', 'Item', 'Done'], ['Shelter', 'Tent', ''], ['Shelter', 'Sleeping bag', '✓'], ['Food', 'Stove', '']]);
  const menu = sheets(schemaMarkdown('---\ntype: menu\n---\n# Bean\n\n## Drinks\n- **Espresso** - rich $3.50\n- **Latte** - milky $4.50'));
  assert.deepEqual(menu[0].rows[1], ['Drinks', 'Espresso', 'rich', '$3.50']);
  assert.deepEqual(sheets('# Notes\n\nSome words.\n\n- one\n- two')[0].rows, [['Notes'], ['Some words.'], ['one'], ['two']], 'other replies: their lines');
  assert.equal(documentTurns(['make a packing checklist for a weekend camping trip as a PDF', 'put it in a spreadsheet'])[1].kind, 'xlsx');
});

test("a deck's cover is readable on a look with no banner of its own (art deco: gold on gold in the file, white on gold in the view, 2026-11-07)", () => {
  const d = makeDocument('pptx', '---\ntype: poster\nlook: artdeco\n---\n# Jazz Night\nAn evening of jazz\n\nJoin us.\n\n::: fields\n- When: Friday\n:::', 'Design a poster for a jazz night');
  const files = unzip(d.bytes), cover = new TextDecoder().decode(files.find((f) => f.name === 'ppt/slides/slide1.xml').data);
  assert.ok(/srgbClr val="1A1A1A"[^]*?<a:t>JAZZ NIGHT/i.test(cover) || /srgbClr val="1A1A1A"[^]*?<a:t>Jazz Night/.test(cover), 'dark words on the gold banner');
  assert.ok(/\.slide\.cover \.band \{[^}]*color: #1A1A1A/.test(d.html));
});

test("the 4B's sleep deck, 2026-11-07: short slots left half-filled taken out, a bullet that is only a placeholder dropped, enough slides asked for", async () => {
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const d = parseDoc('---\ntype: slides\n---\n# Sleep\n\n## Foundation\n- Most people under-sleep\n- [placeholder]\n\n## Brain\n- Toxins cleared\n::: stats\n- 20% | <figure> | <what it counts>\n:::');
  const lists = d.blocks.filter((b) => b.type === 'list').map((b) => b.items.map((it) => plain(it.lines[0])));
  assert.deepEqual(lists, [['Most people under-sleep'], ['Toxins cleared']]);
  assert.deepEqual(d.blocks.find((b) => b.type === 'stats').tiles, [{ value: '20%', label: '' }]);
  assert.ok(parseDoc('# T\nA line\n\nThe figure shows the title of the report.').blocks.length === 1, 'the words "figure" and "title" are kept');
  assert.ok(schemaNoteAlone(null, 'pptx').includes('about one for each minute of a talk'));
  assert.deepEqual(parseDoc('---\ntype: card\n---\n# Hi\n\n::: fields\n- Address: [placeholder]\n:::').blocks[0].fields, [['Address', '[address]']], 'a placeholder as a value stays, named by its key (2026-11-07)');
});

test("the 2B's slots, 2026-11-07: a value filled in its brackets is the value (the type and look were lost), a slot left unfilled is dropped, a tag is kept", () => {
  const d = parseDoc('type: <invitation>\nlook: <elegant>\n---\n# Priya and Tom\n<a line under it>\n\n<a warm sentence or two inviting the guest>\n\n::: picture wide | <a photo of Priya and Tom smiling>\n:::\n\n::: fields\n- Date: <Saturday, 6 June 2027>\n- Time: <3:00 PM>\n:::\n\nLine one<br>line two.');
  assert.deepEqual(d.meta, { type: 'invitation', look: 'elegant' });
  assert.equal(d.subtitle, '');
  assert.equal(d.blocks.find((b) => b.type === 'picture').about, 'a photo of Priya and Tom smiling');
  assert.deepEqual(d.blocks.find((b) => b.type === 'fields').fields, [['Date', 'Saturday, 6 June 2027'], ['Time', '3:00 PM']]);
  const words = JSON.stringify(d.blocks);
  assert.ok(!words.includes('warm sentence') && !words.includes('line under it'));
  assert.ok(words.includes('<br>') || words.includes('Line one'), 'a tag left as it is');
});

test("the 2B's header and fields, 2026-11-07: a slot's words with the value (\"<what it is: poster>\") give the value, an empty field is left out", () => {
  const d = parseDoc('type: <what it is: poster>\nlook: <the one that suits it: garden>\n---\n# Garage Sale\n\n::: fields\n- Phone: 0412 000 111\n- Web: (none)\n- Fax: N/A\n:::');
  assert.deepEqual(d.meta, { type: 'poster', look: 'garden' });
  assert.deepEqual(d.blocks[0].fields, [['Phone', '0412 000 111']]);
});

test('"make the phone number bigger": the details set larger by the page (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a lost dog poster for Max', 'make the phone number bigger', 'change the number to 0400 111 222']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.layout.detailsSize, 'big');
  assert.ok(ts[2].revise && !ts[2].restyle);
  const doc = '---\ntype: report\n---\n# Lost Dog\nMax\n\nHave you seen him?\n\n::: fields\n- Call: 0400 222 333\n:::';
  const size = (theme) => Number(/\/F1 ([\d.]+) Tf[^(]*\(0400 222 333\) Tj/.exec(latin(makeDocument('pdf', doc, 'a report about a lost dog', theme, { revise: !!theme }).bytes))[1]);
  assert.ok(size(ts[1].theme) > size(null) * 1.2);
});

test("a colour said of a thing in the request isn't the design's (\"a brown labrador\" made a lost-dog poster brown); a poster's third detail is the request's (\"Price: Free\" on a lost dog), 2026-11-07", async () => {
  const { colourAsks } = await import('../../chat/themes.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  assert.deepEqual(colourAsks('Make a lost dog poster for Max, a brown labrador').main, []);
  assert.deepEqual(colourAsks('a poster for my red bike sale').main, []);
  assert.deepEqual(colourAsks('a red and green Christmas card').main, ['C0392B', '2E8B3E']);
  // (White after a colour is the page's since 2026-11-07: as an accent it didn't show.)
  assert.deepEqual(colourAsks('make it blue and white'), { main: ['1F5FAD'], parts: { page: 'FFFFFF' }, less: [] });
  const poster = schemaNoteAlone('flyer', 'pdf');
  assert.ok(!poster.includes('Price: <the price, or Free>') && poster.includes('<another detail the request gives'));
  // A field whose name is still a slot, filled: the key is the slot's words taken out.
  const d = parseDoc('---\ntype: poster\n---\n# Lost Dog\n\n::: fields\n- When: Monday\n- <another detail the request gives, such as the price>: <its value>\n:::');
  assert.deepEqual(d.blocks[0].fields, [['When', 'Monday']]);
});

test('style notes such as "Page Size: A4" and "Columns: 2" in a card are not its words (2026-11-07)', () => {
  const d = parseDoc('---\ntype: card\n---\n# Happy Birthday Dad\n\nFrom Sophie\n\n:::\nPage Size: A4\nColumns: 2\n:::');
  assert.ok(!/Page Size|Columns/.test(JSON.stringify(d.blocks) + d.subtitle));
});

test("a programme: a printed design with a running order of its own (a concert's was a Word report of placeholder tiles); \"write a program\" stays code (2026-11-07)", async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const t = documentTurn('Create a programme for our school concert on 5 December with 6 performances');
  assert.equal(t.kind, 'pdf');
  assert.equal(whatOf(t.about, t.form), 'programme');
  assert.equal(whatOf(documentTurn('make a wedding program').about), 'programme');
  assert.equal(documentTurn('write a program in python'), null);
  assert.equal(documentTurn('write a program that sorts a list'), null);
  assert.ok(schemaNoteAlone('programme', 'pdf').includes('1. <the item or performer'));
  const d = parseDoc('---\ntype: programme\n---\n# Concert\n\n::: stats\n- 01 act | [placeholder]\n- 02 act | [placeholder]\n:::\n\n::: stats\n- 6 | performances\n:::');
  assert.deepEqual(d.blocks.filter((b) => b.type === 'stats').map((b) => b.tiles.length), [1], 'tiles of placeholders dropped');
});

test('every form the page knows has a shape for a model answering alone (a recipe card got the report\'s: ingredients as tiles, a chart of the baking time), 2026-11-07', async () => {
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const { FORMS } = await import('../../chat/forms.js');
  assert.ok(schemaNoteAlone('recipe', 'pdf').includes('## Ingredients') && schemaNoteAlone('recipe', 'pdf').includes('## Method'));
  assert.ok(schemaNoteAlone('letter', 'docx').includes('Dear <the person>,'));
  assert.ok(schemaNoteAlone('invoice', 'pdf').includes('| Item | Qty | Price | Amount |'));
  const report = schemaNoteAlone(null, 'pdf');
  for (const form of Object.keys(FORMS)) if (!['article', 'cover'].includes(form)) assert.notEqual(schemaNoteAlone(form, 'pdf'), report, `${form} has its own shape`);
});

test('"make the ingredients a checklist": that section\'s items, tiles or fields get boxes, by the page (the 4B sent the recipe back unchanged, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Design a recipe card for banana bread', 'make the ingredients a checklist', 'make it a checklist']);
  assert.equal(ts[1].restyle, true);
  assert.equal(ts[1].theme.layout.checklist, 'ingredients');
  assert.equal(ts[2].theme.layout.checklist, '*');
  const md = '---\ntype: recipe\n---\n# Banana Bread\nA loaf\n\n## Ingredients\n::: stats\n- 3 | ripe bananas\n- 2 cups | flour\n:::\n\n## Method\n1. Mash the bananas.\n2. Mix in the flour.';
  const pdf = latin(makeDocument('pdf', md, ts[1].about, ts[1].theme, { revise: true }).bytes);
  assert.ok(pdf.includes('(3 \\(ripe bananas\\)) Tj') && pdf.includes('(2 cups \\(flour\\)) Tj'), 'the tiles as items');
  assert.ok(pdf.includes('(Mash the bananas.) Tj'), 'the method untouched');
  assert.ok(/re B|re S/.test(pdf), 'boxes drawn');
});

test("a certificate's name, its first heading, is set large in the title's italic (2026-11-07)", () => {
  const pdf = latin(docPdf(parseDoc('---\ntype: certificate\nlook: elegant\n---\n# Certificate of Completion\nPresented to\n\n## Jordan Lee\n\nCompleted the First Aid Course')).bytes);
  // (In the script since 2026-11-07, doc-fonts.js: F12.)
  const size = Number(/\/F12 ([\d.]+) Tf[^(]*\(Jordan Lee\) Tj/.exec(pdf)?.[1]);
  assert.ok(size > 30, `large (${size})`);
});

test('a certificate heading is its name only after "Presented to" (not "Annual Membership Certificate")', () => {
  const pdf = latin(docPdf(parseDoc('---\ntype: certificate\nlook: elegant\n---\n# Green Leaf Yoga\nCongratulations\n\n## Annual Membership Certificate\n\nWords.')).bytes);
  assert.ok(!/\/F9 [\d.]+ Tf[^(]*\(Annual Membership Certificate\) Tj/.test(pdf));
});

test("a part of the model's own naming keeps its name as a small heading (\"::: Member Attendance\"), and the note asks for real suggestions, not placeholders (a book club newsletter was all [Title] and [Author])", async () => {
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const d = parseDoc('---\ntype: newsletter\n---\n# Club\n\n::: Member Attendance\n- 12 | Expected attendees\n:::\n\n::: Quote of the Month\n> "Books are a uniquely portable magic." Stephen King\n:::');
  const pdf = latin(docPdf(d).bytes);
  assert.ok(pdf.includes('(Member Attendance) Tj') && pdf.includes('(Quote of the Month) Tj'));
  const xml = new TextDecoder().decode(unzip(makeDocument('docx', '---\ntype: newsletter\n---\n# Club\n\n::: Member Attendance\n- 12 attending\n:::', 'a newsletter').bytes).find((f) => f.name === 'word/document.xml').data);
  assert.ok(xml.includes('>Member Attendance<'));
  assert.ok(schemaNoteAlone(null, 'docx').includes('real books, dishes or places'));
});

test('"put a picture of mountains in the background": the page puts it behind the poster; "add a picture of a tent" is its picture (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Design a poster for a hiking club open day', 'put a picture of mountains in the background', 'add a picture of a tent', 'remove the background picture']);
  assert.ok(ts.slice(1).every((t) => t.restyle));
  assert.equal(ts[1].theme.layout.backdrop, 'mountains');
  assert.equal(ts[2].theme.layout.picture, 'tent');
  assert.equal(ts[3].theme.layout.backdrop, 'none');
  const md = '---\ntype: poster\nlook: outdoors\n---\n# Hiking Club\nSaturday\n\nCome along.';
  const a = latin(makeDocument('pdf', md, ts[0].about, ts[0].theme).bytes), b = latin(makeDocument('pdf', md, ts[1].about, ts[1].theme, { revise: true }).bytes);
  assert.ok(/0\.957 0\.957 0\.957 rg/.test(b) && !/0\.957 0\.957 0\.957 rg/.test(a), 'light words on a dark page with the picture behind them');
});

test('a phone number or email the request gives is the one in the document (the 4B wrote "Call 0400 242 334" for 0400 222 333), dates and prices left alone (2026-11-07)', () => {
  const q = 'Make a lost dog poster for Max, call 0400 222 333 or email find.max@mail.com';
  const md = '---\ntype: poster\n---\n# Lost Dog\n\nMissing since 12 May 2026.\n\n::: fields\n- Phone: 0400 222 333\n- Reward: $200\n- Email: findmax@mail.com\n:::\n\n::: bottom\nCall 0400 242 334\n:::';
  const pdf = latin(makeDocument('pdf', md, q).bytes);
  assert.ok(pdf.includes('(Call 0400 222 333) Tj') && !pdf.includes('242 334'));
  assert.ok(pdf.includes('find.max@mail.com') && !pdf.includes('(findmax@mail.com)'));
  assert.ok(pdf.includes('12 May 2026') && pdf.includes('$200'));
  // Two numbers given: none replaced.
  const two = latin(makeDocument('pdf', md, 'call 0400 222 333 or 0411 111 111').bytes);
  assert.ok(two.includes('242 334'));
});

test('"add an interval after the third performance": the page puts it there (the 4B appended a jumble of ::: lines), 2026-11-07', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Create a programme for our school concert with 6 performances', 'add an interval after the third performance', 'add a welcome before the first item']);
  assert.equal(ts[1].restyle, true);
  assert.deepEqual(ts[1].theme.layout.insert, { text: 'interval', where: 'after', at: 3 });
  const md = '---\ntype: programme\n---\n# Concert\nTonight\n\n## Programme\n1. Choir\n2. Band\n3. Strings\n4. Drama\n5. Dance\n6. Finale';
  const items = (theme) => [...latin(makeDocument('pdf', md, ts[0].about, theme, { revise: true }).bytes).matchAll(/\((Choir|Band|Strings|Drama|Dance|Finale|Interval|Welcome)\) Tj/g)].map((m) => m[1]);
  assert.deepEqual(items(ts[1].theme), ['Choir', 'Band', 'Strings', 'Interval', 'Drama', 'Dance', 'Finale']);
  assert.equal(documentTurns(['Create a programme for our school concert', 'add a welcome before the first item'])[1].theme.layout.insert.where, 'before');
});

test('in a centred design, a checklist keeps its boxes and steps their numbers (a recipe card lost both, 2026-11-07)', () => {
  const pdf = latin(docPdf(parseDoc('---\ntype: recipe\npage: A5\n---\n# Banana Bread\nA loaf\n\n## Ingredients\n- [ ] 3 ripe bananas\n- [ ] 2 cups flour\n\n## Method\n1. Mash the bananas.\n2. Mix in the flour.')).bytes);
  assert.ok(pdf.includes('(1.) Tj') && pdf.includes('(2.) Tj'), 'numbers');
  assert.ok(/re B/.test(pdf), 'boxes');
});

test('"add a signature line for the instructor, Dana Wu": the page puts it in, in place of a placeholder, and later ones add up (the 4B sent it back unchanged, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a certificate of completion for a first aid course for Jordan Lee', 'add a signature line for the instructor, Dana Wu', 'add a signature line for Principal Ms Ortiz', 'make it landscape']);
  assert.ok(ts.slice(1).every((t) => t.restyle));
  assert.deepEqual(ts[3].theme.layout.sign, ['Dana Wu, Instructor', 'Principal Ms Ortiz']);
  const md = '---\ntype: certificate\n---\n# Certificate of Completion\nPresented to\n\n## Jordan Lee\n\n::: signature\n- [Name], [Role]\n- [Name], [Organization]\n:::';
  const pdf = latin(makeDocument('pdf', md, ts[0].about, ts[3].theme, { revise: true }).bytes);
  assert.ok(pdf.includes('(Dana Wu, Instructor) Tj') && pdf.includes('(Principal Ms Ortiz) Tj') && !pdf.includes('[Name]'));
});

test('a cupcake, a bake sale or cookies draw the cake (a cupcake had no picture, 2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  for (const s of ['cupcake', 'a bake sale']) assert.equal(iconFor(s), 'cake', s);
  assert.equal(iconFor('cookies and brownies'), 'cookie', 'a cookie of its own since 2026-11-07');
});

test("a field whose value is the items under it takes them in a line (the bake sale's list floated across the page, 2026-11-07)", () => {
  const d = parseDoc("---\ntype: poster\n---\n# Bake Sale\n\n::: fields\n- When: Friday 3pm\n- What we're selling:\n  - Cupcakes\n  - Brownies\n  - Cookies\n- Where: The hall\n:::");
  assert.deepEqual(d.blocks[0].fields, [['When', 'Friday 3pm'], ["What we're selling", 'Cupcakes, Brownies, Cookies'], ['Where', 'The hall']]);
});

test('"undo that", "change it back", "go back to how it was": the turn before the last change, laid out again; "actually make it smaller" after a resize resizes the same part (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const t = (...qs) => documentTurns(['Design a flyer for a bake sale', ...qs]).at(-1);
  for (const q of ['undo that', 'change it back', 'go back to how it was', 'actually, undo that']) {
    const u = t('make it blue', q);
    assert.ok(u.undo && u.restyle, q);
    assert.equal(u.theme.main, null, `${q}: the look before the blue`);
  }
  assert.equal(t('make the title bigger', 'actually make it smaller').theme.layout.titleSize, 'small');
  assert.equal(t('what does undo mean?'), null);
});

test('a ticket, a chore chart and a sign-up sheet: designs with shapes of their own, boxes drawn in table cells, blank rows to write in (2026-11-07)', async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const ticket = documentTurn('Design a ticket for our school disco on 28 November at 6pm, entry $5');
  assert.equal(ticket.kind, 'pdf');
  assert.equal(whatOf(ticket.about, ticket.form), 'ticket');
  assert.equal(whatOf(documentTurn('Make a weekly chore chart for my two kids, Mia and Leo').about), 'chart');
  assert.equal(whatOf(documentTurn('Make a sign-up sheet for our charity fun run').about, 'flyer'), 'signup');
  assert.equal(documentTurn('what time does the ticket office open?'), null);
  assert.ok(schemaNoteAlone('chart', 'pdf').includes('| <a chore> | [ ] |') && schemaNoteAlone('signup', 'pdf').includes('| Name |'));
  const tk = latin(makeDocument('pdf', '---\ntype: ticket\n---\n# School Disco\n28 November, 6pm\n\nEntry $5.', ticket.about).bytes);
  assert.ok(tk.includes('/MediaBox [0 0 419.53 297.64]'), 'a ticket is a long card');
  const chores = latin(docPdf(parseDoc('---\ntype: chore chart\n---\n# Chores\n\n| Chore | Mon | Tue |\n|---|---|---|\n| Make bed | [ ] | [x] |')).bytes);
  assert.ok(!chores.includes('([ ]) Tj') && !chores.includes('([x]) Tj') && /re B/.test(chores), 'boxes, not "[ ]"');
  const sheet = parseDoc('---\ntype: sign-up sheet\n---\n# Fun Run: sign-up sheet\n\n| Name | Email | Shirt size |\n|---|---|---|\n| | | |');
  assert.equal(sheet.blocks.find((b) => b.type === 'table').rows.length, 15);
});

test('name tags: a tag for each person, with the event, laid out two to a row (the 4B wrote a conference poster with none of the names, 2026-11-07)', async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const t = documentTurn('Make name tags for a conference: Ana Silva, Ben Okoro and Chloe Martin');
  assert.equal(whatOf(t.about, t.form), 'tags');
  assert.ok(schemaNoteAlone('tags', 'pdf').includes("## <a person's name>"));
  const pdf = latin(makeDocument('pdf', '---\ntype: name tags\n---\n# DevDays 2027\n\n## Ana Silva\nSpeaker\n\n## Ben Okoro\n\n## Chloe Martin\nOrganiser', t.about, t.theme).bytes);
  for (const n of ['Ana Silva', 'Ben Okoro', 'Chloe Martin']) assert.ok(pdf.includes(`(${n}) Tj`), n);
  assert.equal((pdf.match(/\(DevDays 2027\) Tj/g) ?? []).length, 4, 'the event on each tag, and as the title');
});

test('name tags in Word (a table of bordered tags) and slides (a line each): none lost (2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const t = documentTurn('Make name tags for a conference: Ana Silva, Ben Okoro and Chloe Martin');
  const md = '---\ntype: name tags\n---\n# DevDays 2027\n\n## Ana Silva\nSpeaker\n\n## Ben Okoro\n\n## Chloe Martin\nOrganiser';
  const xml = new TextDecoder().decode(unzip(makeDocument('docx', md, t.about, t.theme).bytes).find((f) => f.name === 'word/document.xml').data);
  for (const n of ['Ana Silva', 'Ben Okoro', 'Chloe Martin', 'Organiser']) assert.ok(xml.includes(`>${n}<`), n);
  assert.ok(/<w:insideV w:val="single"/.test(xml), 'lines to cut on');
  assert.ok(makeDocument('pptx', md, t.about, t.theme).html.includes('Chloe Martin — Organiser'));
});

test("name tags' event without \"Name Tags\", no role that repeats the name, and \"Design Notes\" left out (the 4B's tags, 2026-11-07)", async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const t = documentTurn('Make name tags for a conference: Ana Silva, Ben Okoro and Chloe Martin');
  const md = '---\ntype: tags\n---\n# Conference Name Tags: DevDays 2027\n\n## Ana Silva\nAna Silva\n\n## Ben Okoro\nSpeaker\n\n:::\nDesign Notes\n:::\nThese name tags are designed with a clean aesthetic. The layout features the name prominently, in a sans-serif font, centred on a white background.';
  const pdf = latin(makeDocument('pdf', md, t.about, t.theme).bytes);
  assert.equal((pdf.match(/\(DevDays 2027\) Tj/g) ?? []).length, 2);
  assert.equal((pdf.match(/\(Ana Silva\) Tj/g) ?? []).length, 1, 'the name once');
  assert.ok(pdf.includes('(Speaker) Tj') && !pdf.includes('Design Notes') && !pdf.includes('sans-serif'));
});

test('a ticket written as "type: poster" is a ticket (laid out on A4 before), and the note names the kind asked for (2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  assert.ok(schemaNoteAlone('ticket', 'pdf').includes('type: <what it is: ticket>'));
  const t = documentTurn('Design a ticket for our school disco on 28 November at 6pm, entry $5');
  const pdf = latin(makeDocument('pdf', '---\ntype: poster\nlook: party\n---\n# School Disco\n28 November\n\nDance!', t.about, t.theme).bytes);
  assert.ok(pdf.includes('/MediaBox [0 0 419.53 297.64]'));
});

test("a table's rows without a closing bar stay in it (most of a chore chart became a paragraph of bars), and a word too wide for its column is set smaller (2026-11-07)", () => {
  const md = '| Chore | Monday | Tuesday | Wednesday | Thursday | Friday | Saturday | Sunday |\n|---|---|---|---|---|---|---|---|\n| Make bed | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |\n| Clean toys | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ]\n| Feed pet | [ ] | Feed | [ ] | Walk | [ ] | Walk | Feed';
  const t = parse(md).find((b) => b.type === 'table');
  assert.equal(t.rows.length, 3);
  assert.ok(render(md).join('').includes('<td>Feed pet</td>'));
  assert.ok(parse('| a | b |\n|---|---|\n| 1 | 2\n\nNot a row.').find((b) => b.type === 'para'), 'a paragraph after it is still one');
  const pdf = latin(docPdf(parseDoc(`---\ntype: chore chart\n---\n# Chores\n\n${md}`)).bytes);
  const xs = ['Wednesday', 'Thursday'].map((w) => Number(new RegExp(`([\\d.]+) [\\d.]+ Td \\(${w}\\) Tj`).exec(pdf)[1]));
  const size = Number(/\/F2 ([\d.]+) Tf[^(]*\(Wednesday\) Tj/.exec(pdf)[1]);
  assert.ok(xs[0] + size * 4.6 < xs[1] + 1, 'Wednesday ends before Thursday starts');
});

test("a table without bars at its ends is a table (a sign-up sheet's printed as text), placeholder rows on a sign-up sheet are blank ones, a header cell listing columns is split, and a blank table's columns are even (2026-11-07)", () => {
  assert.deepEqual(parse('Name | Email | Shirt Size\n---|---|---\n[placeholder] | [placeholder] | [placeholder]\n\nAfter.').map((b) => b.type), ['table', 'para']);
  assert.deepEqual(parse('A sentence with a | bar in it.\n\nNext.').map((b) => b.type), ['para', 'para']);
  const d = parseDoc('---\ntype: signup\n---\n# Fun Run: Sign-Up Sheet\n\n| Name | Event Entry, Distance Choice, Registration Fee |\n|---|---|\n| | |');
  const t = d.blocks.find((b) => b.type === 'table');
  assert.deepEqual(t.head.map(plain), ['Name', 'Event Entry', 'Distance Choice', 'Registration Fee']);
  assert.equal(t.rows.length, 15);
  const pdf = latin(docPdf(d).bytes);
  const xs = ['Name', 'Event Entry', 'Distance Choice', 'Registration Fee'].map((w) => Number(new RegExp(`([\\d.]+) [\\d.]+ Td \\(${w}\\) Tj`).exec(pdf)[1]));
  const gaps = xs.slice(1).map((x, k) => x - xs[k]);
  assert.ok(Math.max(...gaps) - Math.min(...gaps) < 1, `even columns (${gaps.map(Math.round)})`);
});

test('a small design with more than its page holds moves up a size (A5, then A4) rather than onto a second tiny page; an asked-for size stays (2026-11-07)', () => {
  const long = '---\ntype: business card\n---\n# Lily Johnson\nEvent Coordinator\n\n' + Array.from({ length: 10 }, (_, k) => `## Part ${k}\n\nSome words about the event and what to bring along.`).join('\n\n');
  const pdf = latin(docPdf(parseDoc(long)).bytes);
  assert.equal((pdf.match(/\/Type \/Page\b/g) ?? []).length, 1);
  assert.ok(!pdf.includes('/MediaBox [0 0 255.12 155.91]'), 'not the business card size');
  assert.ok(latin(docPdf(parseDoc('---\ntype: business card\n---\n# Sam Lee\nPhotographer')).bytes).includes('/MediaBox [0 0 255.12 155.91]'), 'a short one keeps it');
});

test('deck and letter follow-ups: a new slide goes to the model, "remove the last slide" and "change the title to …" the page does (and they add up), "make it fit on one page" too, and a cover letter isn\'t US Letter paper (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a 5-slide presentation on the benefits of reading', 'add a slide about choosing a good book after the second slide', 'remove the last slide', 'change the title to Why We Love Reading', 'delete slide 2']);
  assert.ok(ts[1].revise && !ts[1].restyle, 'a new slide is written by the model');
  assert.ok(ts.slice(2).every((t) => t.restyle));
  const md = '---\ntype: slides\n---\n# Reading\nAssembly\n\n## One\n- a\n\n## Two\n- b\n\n## Three\n- c\n\n## Four\n- d';
  assert.deepEqual([...makeDocument('pptx', md, ts[0].about, ts[4].theme, { revise: true }).html.matchAll(/<h2>([^<]*)<\/h2>/g)].map((m) => m[1]), ['Why We Love Reading', 'Two', 'Three'], 'slide 2 is the one after the cover, as the view numbers them');
  const letter = documentTurns(['Write a cover letter for a junior designer job', 'make it fit on one page']);
  assert.equal(letter[0].theme?.layout?.page, undefined, 'no US Letter');
  assert.equal(letter[1].restyle, true);
  assert.equal(letter[1].theme.layout.fit, 1);
});

test('"make the text bigger" on a deck sets its words larger; a slide\'s icon comes from its title, not words in passing (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a 5-slide presentation on the benefits of reading', 'make the text bigger']);
  const md = '---\ntype: slides\nlook: party\n---\n# Reading\nAssembly\n\n## Stories that change lives\n- Seeing different cultures and experiences\n\n## Odds and ends\n- Work through the briefcase of tasks';
  const before = makeDocument('pptx', md, ts[0].about, ts[0].theme).html, after = makeDocument('pptx', md, ts[0].about, ts[1].theme, { revise: true }).html;
  assert.ok(!/<ul style="font-size/.test(before) && /<ul style="font-size:1\.2\d?em"/.test(after));
  assert.ok(/<section class="slide pictured"><h2>Stories that change lives/.test(after), 'stories: a book');
  assert.ok(/<section class="slide"><h2>Odds and ends/.test(after), 'no icon from the words under a title that names none');
});

test("a cover letter and a CV as the 4B wrote them (2026-11-07): made-up contact details and date, notes on its type and size, a block named between marks, the letter's own look", async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const q = 'Write a cover letter for a junior graphic designer job at Bright Studio, from Maya Chen';
  const turn = documentTurn(q);
  assert.ok(!turn.theme || turn.theme.name !== 'party', '"Bright Studio" is a name, not a bright look');
  const md = '---\n# Cover Letter Application\n\nMaya Chen\n123 Creative Avenue\nSan Francisco, CA 94102\nmayachen@email.com\n(555) 123-4567\n\nOctober 26, 2023\n\nDear Hiring Manager,\n\nI am writing to apply for the Junior Graphic Designer position at Bright Studio.\n\nSincerely,\n\nMaya Chen\n\n:::\nType: Standard Cover Letter\nFont: Helvetica Neue\nSize: 11pt\nColors: Black text on White background\nPage Size: Letter\n:::';
  const words = (heard) => {
    const files = unzip(makeDocument('docx', md, q, turn.theme, { heard }).bytes);
    return new TextDecoder().decode(files.find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
  };
  const t = words(q);
  for (const made of ['Creative Avenue', 'San Francisco', 'mayachen@email.com', '555', 'October 26, 2023', 'Cover Letter Application', 'Standard Cover', '11pt', 'Black text']) assert.ok(!t.includes(made), made);
  assert.ok(t.includes('[address]') && t.includes('[email]') && t.includes('[phone]'));
  assert.match(t, /(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}/);
  // Given later in the conversation: those, where the made-up ones were.
  const t2 = words(`${q}\nadd my phone number 0412 555 666 and email maya.chen@mail.com at the top`);
  assert.ok(t2.includes('0412 555 666') && t2.includes('maya.chen@mail.com') && !t2.includes('[phone]'));
  // Without the conversation (a file made again from its words alone): the words as written.
  assert.ok(words(null).includes('mayachen@email.com'));
  // A CV's "::: Contact Information :::" block: details, under the name, the name not again, each placeholder named.
  const cv = parseDoc('---\ntype: cv\n---\n# Tom Reid\nCafe Manager\n\nBarista of four years.\n\n## Skills\n- Latte art\n\n::: Contact Information :::\nName: Tom Reid\nEmail: [placeholder]\nPhone: [placeholder]\n:::');
  assert.equal(cv.blocks[0].type, 'fields');
  assert.deepEqual(cv.blocks[0].fields, [['Email', '[email]'], ['Phone', '[phone]']]);
  assert.ok(!cv.blocks.some((b) => b.type === 'para' && /Email/.test(JSON.stringify(b))));
  // A picture said on one line still is one, and the words after it stay words.
  const pic = parseDoc('# A\n\n::: picture wide | a cat :::\n\nWords here.');
  assert.deepEqual(pic.blocks.map((b) => b.type), ['picture', 'para']);
});

test("a rewrite that lost its header keeps the header of the document it rewrites, so the page's changes after it still apply (the 4B's deck, 2026-11-07)", async () => {
  const { withHeaderOf } = await import('../../chat/schema.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const was = '---\ntype: slides\nlook: party\n---\n# The Magic of Books\nA journey\n\n## One\n- a\n\n## Two\n- b';
  const now = '---\n# The Magic of Books\nA journey\n\n## One\n- a\n\n## Two\n- b\n\n## Choosing a book\n- c\n\n## Last\n- d';
  const kept = withHeaderOf(now, was);
  assert.ok(kept.startsWith('---\ntype: slides\nlook: party\n---\n# The Magic of Books'));
  assert.ok(isSchema(kept) && !isSchema(now));
  // Its own header, or none to give, or not a document: as it is.
  assert.equal(withHeaderOf(was, now), was);
  assert.equal(withHeaderOf(now, '# Plain\n\nwords'), now);
  assert.equal(withHeaderOf('Sure! Here it is.', was), 'Sure! Here it is.');
  // Then "remove the last slide" takes it out.
  const ts = documentTurns(['Make a 5-slide presentation on the benefits of reading', 'add a slide about choosing a good book after the second slide', 'remove the last slide']);
  const d = makeDocument('pptx', kept, ts[0].about, ts[2].theme, { revise: true });
  const slides = unzip(d.bytes).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f.name)).length;
  assert.equal(slides, 4, 'the cover and three slides');
});

test('a poster without a banner: "make the title red" colours its title, and "the phone number at the bottom in big text" sets that line large (the 4B\'s lost cat, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const qs = ['Design a poster for a lost cat named Biscuit, ginger with a white chest, last seen near Elm Park on Tuesday', 'add a reward of $200', 'make the title red', 'put the phone number 0400 111 222 at the bottom in big text'];
  const ts = documentTurns(qs);
  const md = '---\ntype: flyer\nlook: plain\n---\n# Biscuit Missing\nA lost ginger cat with a white chest\n\nPlease help find Biscuit.\n\n::: fields\n- When: Tuesday\n- Reward: $200\n:::\n\n::: bottom\nCall 0400 111 222\n:::';
  const text = (theme) => new TextDecoder('latin1').decode(makeDocument('pdf', md, ts[0].about, theme, { revise: true }).bytes);
  const before = text(ts[1].theme), red = text(ts[2].theme), big = text(ts[3].theme);
  const RED = /0\.75\d* 0\.2[2-3]\d* 0\.1[6-7]\d* rg/;
  assert.ok(!RED.test(before) && RED.test(red) && RED.test(big), 'the title red, and still red after the next change');
  const sizeOf = (pdf) => Number(/\/F\d+ ([\d.]+) Tf[^\n]*\n?[^\n]*\(Call 0400 111 222\)/.exec(pdf)?.[1] ?? /\/F\d+ ([\d.]+) Tf\s*(?:[\d.-]+ ){0,6}[^(]*\(Call/.exec(pdf)?.[1] ?? NaN);
  const callBefore = sizeOf(red), callAfter = sizeOf(big);
  assert.ok(callAfter > callBefore * 1.4, `the number set large (${callBefore} -> ${callAfter})`);
});

test("an invitation's made-up web address is a placeholder unless the conversation gave it; a long title is wrapped at its size, not forced past the page; \"make the names bigger\" is the title's size, the page's (the 4B's wedding, 2026-11-07)", async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const md = '---\ntype: invitation\nlook: elegant\n---\n# You Are Invited to Celebrate the Marriage of Sarah and James\n\nA warm invitation.\n\n::: fields\n- Date: 12 June 2027\n:::\n\nRSVP at www.sarahandjameswedding.com or https://rsvp.example.org/x. Version 2.0, e.g. this.';
  const words = (heard) => new TextDecoder().decode(unzip(makeDocument('docx', md, 'a wedding invitation', null, { heard }).bytes).find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, '');
  assert.ok(words('a wedding invitation').includes('RSVP at [website] or [website]. Version 2.0, e.g. this.'));
  assert.ok(words('a wedding invitation\nput www.sarahandjameswedding.com on it').includes('www.sarahandjameswedding.com'));
  // A report's helplines, sources and links are real: kept.
  const report = '---\ntype: report\nlook: modern\n---\n# Sleep\n\nCall 1800 123 456 or see www.sleephealth.org.au and [the study](https://www.nih.gov/x), or email info@sleep.org.\n\n::: callout tip | Help\nLifeline 13 11 14\n:::';
  const rw = new TextDecoder().decode(unzip(makeDocument('docx', report, 'a report on sleep', null, { heard: 'a report on sleep' }).bytes).find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, '');
  for (const real of ['1800 123 456', 'www.sleephealth.org.au', 'info@sleep.org']) assert.ok(rw.includes(real), real);
  // A street the request gave, written out in full: kept.
  const poster = '---\ntype: poster\nlook: party\n---\n# Garage Sale\n\nAt 12 Rose Street and 99 Fake Avenue.';
  const pw = new TextDecoder().decode(unzip(makeDocument('docx', poster, 'a garage sale poster, 12 Rose St', null, { heard: 'a garage sale poster, 12 Rose St' }).bytes).find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, '');
  assert.ok(pw.includes('At 12 Rose Street and [address].'), pw);
  // Every line of the title inside the page, at every size asked.
  const qs = ['Make a wedding invitation for Sarah and James, 12 June 2027 at 3pm, The Old Mill, Hobart', 'make it navy and gold', 'make the names bigger'];
  const ts = documentTurns(qs);
  assert.ok(ts[2].restyle && ts[2].theme.layout.titleSize === 'big');
  assert.ok(documentTurns(['Make a wedding invitation for Sarah and James', "make the couple's names bigger"])[1].restyle);
  for (const theme of [ts[0].theme, ts[1].theme, ts[2].theme]) {
    const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], theme, { revise: true }).bytes);
    let big = 0;
    // (A centred line wider than the page starts left of it.)
    for (const m of pdf.matchAll(/\/F\d+ ([\d.]+) Tf [^\n]*?(-?[\d.]+) (-?[\d.]+) Td \(((?:[^()\\]|\\.)*)\) Tj/g)) {
      if (Number(m[1]) < 20) continue;
      big++;
      assert.ok(Number(m[2]) >= 20, `"${m[4]}" starts inside the page's margin (x ${m[2]})`);
    }
    assert.ok(big >= 3, 'the title drawn large');
  }
});

test('a menu\'s made-up local number ("555-0199.") and its bare placeholders say what goes there (the 4B\'s food truck, 2026-11-07)', () => {
  const md = '---\ntype: menu\nlook: kitchen\n---\n# Taco Loco\n\n- **Tacos** - beef; $6.50\n- **Bowl** - beans; $9.50\n\n::: bottom\nLocated at [placeholder] Food District. Call [placeholder] to reserve. Or 555-0199. Email: [placeholder]. Since 2019-2024. Pi is 3.1415926.\n:::';
  const t = new TextDecoder().decode(unzip(makeDocument('docx', md, 'a menu for Taco Loco', null, { heard: 'a menu for Taco Loco' }).bytes).find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
  assert.ok(t.includes('Located at [address] Food District. Call [phone] to reserve. Or [phone]. Email: [email]. Since 2019-2024. Pi is 3.1415926.'), t);
});

test("a look of an occasion the request doesn't call for is the page's pick: Christmas for a science-fair certificate or a December birthday, art deco for a primary school assembly (the 4B's, 2026-11-07)", async () => {
  const { lookSuits } = await import('../../chat/themes.js');
  const { documentTurn } = await import('../../chat/documents.js');
  assert.equal(lookSuits('festive', 'Design a certificate of achievement for Liam Chen for first place in the 2026 science fair'), false);
  assert.equal(lookSuits('festive', 'Make a closed for the holidays sign for my shop window'), true);
  assert.equal(lookSuits('artdeco (1920s, galas, jazz)', 'Make a 5-slide presentation on the benefits of reading for a primary school assembly'), false);
  assert.equal(lookSuits('artdeco', 'Design a poster for a jazz night'), true);
  assert.equal(lookSuits('autumn', 'Make a newsletter for our book club, November edition'), false);
  assert.equal(lookSuits('kitchen', 'a lemonade stand sign'), true, 'only occasions and eras are checked');
  const q = 'Make a birthday invitation for Mia turning 7, unicorn theme, Sunday 14 December 2pm at 12 Rose St';
  const turn = documentTurn(q);
  const md = '---\ntype: invitation\nlook: festive\n---\n# Mia Turns 7\n\nJoin us.\n\n::: fields\n- Date: Sunday 14 December\n:::';
  const html = makeDocument('pdf', md, q, turn.theme).html;
  const party = makeDocument('pdf', md.replace('festive', 'party'), q, turn.theme).html;
  assert.equal(html, party, 'laid out in the party look, not Christmas');
  // Asked for by name later: the person's.
  const xmas = documentTurn('make it christmassy');
  assert.ok(!xmas || xmas.theme?.name !== 'party');
});

test("a subject's look the request doesn't call for gives way to the one its words are about, where they are about one (the 4B's garden for a dinosaur birthday, 2026-11-07)", async () => {
  const { lookFor } = await import('../../chat/themes.js');
  assert.equal(lookFor('garden (spring, flowers)', "Design a birthday party invitation for Leo's 5th birthday, dinosaur theme"), 'party');
  assert.equal(lookFor('garden', "Create a dinner menu for an Italian restaurant called Nonna's"), 'kitchen');
  assert.equal(lookFor('kitchen', 'Make a sign for my lemonade stand, 50 cents a cup'), 'kitchen', 'nothing else called for: the model\'s');
  assert.equal(lookFor('outdoors', 'Make a 5-slide presentation about the water cycle'), 'outdoors');
  // Its details written without bullets ("**Dress Code:** …") are kept.
  const d = parseDoc('---\ntype: invitation\nlook: party\n---\n# Leo\n\n::: details\n**Dress Code:** Dinosaur costumes.\n**Menu:** Nuggets.\n:::');
  assert.deepEqual(d.blocks[0].fields, [['Dress Code', 'Dinosaur costumes.'], ['Menu', 'Nuggets.']]);
});

test('"make it calmer looking", "make the price stand out more": the page\'s, on the look the flyer has; the note\'s look description and a second header\'s start aren\'t printed; a rewrite\'s made-up look keeps the one before (the 4B\'s yoga flyer, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { withHeaderOf } = await import('../../chat/schema.js');
  const { palette } = await import('../../chat/themes.js');
  const qs = ['Make a flyer for a yoga class in the park every Sunday at 8am, $10 a class', 'make it calmer looking', 'make the price stand out more'];
  const ts = documentTurns(qs);
  assert.ok(ts[1].restyle && ts[1].theme.soft && ts[2].restyle && ts[2].theme.soft && ts[2].theme.layout.stress === 'price');
  // Calmer: the look's colours greyer and lighter.
  const sat = (c) => { const v = [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16)); return Math.max(...v) - Math.min(...v); };
  const before = palette({ name: 'outdoors' }), after = palette({ name: 'outdoors', soft: true });
  assert.ok(sat(after.band) < sat(before.band) && sat(after.accent) < sat(before.accent));
  const md = '---\ntype: flyer\nlook: outdoors\n---\n# Sunday Yoga\nIn the park\n\nJoin us.\n\n::: fields\n- When: Sundays at 8am\n- Cost: $10 per class\n:::\n\n---\noutdoor: camping, hiking, yoga\n---\ntype: flyer\nlook:';
  const d = parseDoc(md);
  assert.deepEqual(d.blocks.map((b) => b.type), ['para', 'fields']);
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], ts[2].theme, { revise: true }).bytes);
  const size = (word) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${word}`).exec(pdf)?.[1]);
  assert.ok(size('\\$10 per class') > size('Sundays at 8am') * 1.4, 'the price larger than the other details');
  const w = new TextDecoder().decode(unzip(makeDocument('docx', md, qs[0], ts[2].theme, { revise: true }).bytes).find((f) => f.name === 'word/document.xml').data);
  assert.match(w, /<w:b\/><w:color w:val="[0-9A-F]{6}"\/><w:sz w:val="34"\/><\/w:rPr><w:t xml:space="preserve">\$10 per class/);
  assert.equal(withHeaderOf('---\ntype: flyer\nlook: calm, serene, soft\n---\n# Yoga', '---\ntype: flyer\nlook: outdoors\n---\n# Yoga'), '---\ntype: flyer\nlook: outdoors\n---\n# Yoga');
});

test('a certificate is landscape and its made-up date is today\'s; "move the date to the top" is the page\'s; a time\'s colon isn\'t a detail\'s key (the 4B\'s certificate and science fair, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const md = '---\ntype: certificate\nlook: modern\n---\n# Certificate of Completion\n\nPresented to\n\n## Ava Brown\n\nFor finishing the Junior Coding Course\n\nSeptember 24, 2023';
  const q = 'Create a certificate of completion for Ava Brown for finishing the Junior Coding Course';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, null, { heard: q }).bytes);
  assert.match(pdf, /\/MediaBox \[0 0 841\.89 595\.28\]/, 'A4 landscape');
  assert.ok(!pdf.includes('September 24, 2023') && /\((January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\)/.test(pdf));
  assert.ok(new TextDecoder('latin1').decode(makeDocument('pdf', md, q, null).bytes).includes('September 24, 2023'), 'without the conversation: as written');
  const ts = documentTurns(['Make a poster for a school science fair on 14 March in the school hall', 'move the date to the top', 'add the address 4 Oak Lane at the bottom']);
  assert.ok(ts[1].restyle && ts[1].theme.layout.details === 'top');
  assert.ok(!ts[2].restyle, 'a new value is the model\'s');
  assert.deepEqual(parseDoc('# A\n\n::: fields\n- 14 March, 10:00 AM to 2:00 PM\n- Where: School Hall\n:::').blocks[0].fields, [['', '14 March, 10:00 AM to 2:00 PM'], ['Where', 'School Hall']]);
});

test('"make the prices stand out" on a menu sets its prices larger, in the PDF and Word (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a menu for a breakfast cafe called Sunny Side with 8 dishes and prices', 'make the prices stand out']);
  assert.ok(ts[1].restyle && ts[1].theme.layout.stress === 'price');
  const md = '---\ntype: menu\nlook: kitchen\n---\n# Sunny Side\n\n## Breakfast\n- **Eggs Benedict** - Poached eggs; $16\n- **Pancakes** - Maple syrup; $14';
  const size = (theme) => Number(/\/F\d+ ([\d.]+) Tf [^\n]*?Td \(\$16\)/.exec(new TextDecoder('latin1').decode(makeDocument('pdf', md, ts[0].about, theme, { revise: true }).bytes))?.[1]);
  assert.ok(size(ts[1].theme) > size(ts[0].theme) * 1.25, `${size(ts[0].theme)} -> ${size(ts[1].theme)}`);
  const w = new TextDecoder().decode(unzip(makeDocument('docx', md, ts[0].about, ts[1].theme, { revise: true }).bytes).find((f) => f.name === 'word/document.xml').data);
  assert.match(w, /<w:sz w:val="30"\/><\/w:rPr><w:t xml:space="preserve">\$16</);
});

test('a service ticket is a document on A4, not an event ticket on a postcard (the 2B\'s bike repair job sheet, 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const box = (md) => /MediaBox \[([^\]]+)\]/.exec(new TextDecoder('latin1').decode(makeDocument('pdf', md, 'x').bytes))[1];
  assert.equal(box('---\ntype: service ticket\nlook: modern\n---\n# Bike Repair\n\nWords.'), '0 0 595.28 841.89');
  assert.equal(box('---\ntype: ticket\nlook: party\n---\n# School Disco\n\nWords.'), '0 0 419.53 297.64');
  assert.equal(documentTurn('I need to create a service ticket for my bike repair shop').kind, 'docx');
  assert.ok(documentTurn('Design a ticket for our school disco').theme.card);
});

test('"add a picture of a guitar" draws a guitar, not a music note (2026-11-07)', async () => {
  const { iconFor, iconShapes } = await import('../../chat/pictures.js');
  assert.equal(iconFor('a guitar'), 'guitar');
  assert.equal(iconFor('ukulele lessons'), 'guitar');
  assert.equal(iconFor('bass fishing'), 'fish', 'a bass, the fish');
  assert.equal(iconFor('jazz night'), 'music');
  assert.ok(iconShapes('guitar', '333333').length >= 2);
});

test('"put it in two columns" on a menu uses both, a section kept whole; "(GF)" after a price goes by the name; "(555) 123-4567" is one number (the 4B\'s café menu, 2026-11-07)', async () => {
  const { documentTurns, menuItems: _m } = await import('../../chat/documents.js');
  const { menuItems } = await import('../../chat/schema.js');
  const qs = ['Make a menu for a breakfast cafe called Sunny Side with 8 dishes and prices', 'make the prices stand out', 'put it in two columns'];
  const ts = documentTurns(qs);
  const dish = (n, p) => `- **${n}** - Something good with a few things in it and more, ${p}`;
  const md = `---\ntype: menu\nlook: kitchen\n---\n# Sunny Side\nBreakfast\n\nWelcome.\n\n## Starters\n${dish('Toast', '$5.50')}\n${dish('Muffin', '$7.00')}\n${dish('Roll', '$8.50')}\n\n## Mains\n${dish('Golden Egg', '$9.00')}\n${dish('Burger', '$12.00')}\n${dish('Quiche', '$10.50')}\n\n## Sweet\n${dish('Parfait', '$6.00')}\n${dish('Slice', '$7.50')}\n\n::: bottom\nReservations: (555) 123-4567\n:::`;
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], ts[2].theme, { revise: true, heard: qs.join('\n') }).bytes);
  const at = (word) => { const m = new RegExp(`(-?[\\d.]+) (-?[\\d.]+) Td \\(${word}\\)`).exec(pdf); return m && [Number(m[1]), Number(m[2])]; };
  const W = 595.28;
  assert.ok(at('Starters')[0] < W / 2 && at('Sweet')[0] > W / 2, 'a section in each column');
  assert.ok(at('Mains')[0] < W / 2 === at('Quiche')[0] < W / 2, 'a section kept in one column');
  assert.ok(pdf.includes('(Reservations: [phone])'), 'the number with its bracket');
  const d = parseDoc('---\ntype: menu\n---\n# M\n\n- **Avocado Muffin** - Mini muffins, $7.00 (GF)\n- **Toast** - Sourdough, $5.50');
  assert.deepEqual(menuItems(d.blocks[0], true).map((x) => [x.name, x.price]), [['Avocado Muffin (GF)', '$7.00'], ['Toast', '$5.50']]);
});

test('a chart asked for and written as a list of figures is drawn as a chart; a slide about taps gets a water drop, "the power of" no battery (the 4B\'s water deck, 2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  const md = '---\ntype: slides\nlook: modern\n---\n# Water Wise\nSaving water\n\n## Where Your Water Goes\n- Bathing: 40%\n- Laundry: 20%\n- Toilet flushing: 30%\n- Cooking: 10%\n\n## Habits\n- Short showers';
  const asked = 'Make a 6-slide presentation about saving water\nadd a slide with a chart of where household water goes';
  const html = makeDocument('pptx', md, 'Make a 6-slide presentation about saving water', null, { revise: true, heard: asked }).html;
  assert.ok(/class="[^"]*chart/.test(html) && !html.includes('Bathing: 40%'), 'a chart');
  assert.ok(makeDocument('pptx', md, 'Make a 6-slide presentation about saving water', null, { heard: 'Make a 6-slide presentation about saving water' }).html.includes('Bathing: 40%'), 'no chart asked: the list');
  assert.equal(iconFor('Turn Off the Tap While You Brush'), 'drop');
  assert.notEqual(iconFor('The Power of Simple Habits'), 'battery');
  assert.equal(iconFor('power bills'), 'battery');
  assert.equal(iconFor('Fix Leaks Before They Become Habits'), 'wrench');
});

test('"swap slides 2 and 3" is the page\'s, counted from the cover and in order with slides taken out; "double the quantities" changes the recipe card (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a 5-slide pitch deck for a dog-walking app called Walkies', 'swap slides 2 and 3', 'delete slide 2']);
  assert.ok(ts[1].restyle && ts[2].restyle);
  const md = '---\ntype: slides\n---\n# Walkies\nPitch\n\n## Problem\n- a\n\n## Solution\n- b\n\n## Market\n- c';
  const titles = (theme) => [...makeDocument('pptx', md, ts[0].about, theme, { revise: true }).html.matchAll(/<h2>([^<]*)<\/h2>/g)].map((m) => m[1]);
  assert.deepEqual(titles(ts[1].theme), ['Walkies', 'Solution', 'Problem', 'Market']);
  assert.deepEqual(titles(ts[2].theme), ['Walkies', 'Problem', 'Market']);
  const r = documentTurns(['Make a recipe card for chocolate chip cookies', 'double the quantities', 'make it serve 12']);
  assert.ok(r[1]?.revise && r[2]?.revise && r[1].kind === r[0].kind);
});

test('"make the background light blue" is a pale blue page, not a mid blue (2026-11-07)', async () => {
  const { colourAsks } = await import('../../chat/themes.js');
  const lum = (h) => [0, 2, 4].reduce((n, i) => n + parseInt(h.slice(i, i + 2), 16), 0) / 765;
  assert.ok(lum(colourAsks('make the background light blue').parts.page) > 0.8);
  assert.equal(colourAsks('make the headings light blue').parts.headings, '799FCE', 'a heading\'s light blue as before');
});

test('a dinosaur party: a dinosaur for its emblem, and the party look over the model\'s garden even where "dinosaur theme" named a look (2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  const { documentTurn } = await import('../../chat/documents.js');
  assert.equal(iconFor('Dinosaur Adventure'), 'dinosaur');
  assert.equal(iconFor("Leo's 5th Birthday dinosaur theme"), 'dinosaur');
  assert.equal(iconFor('birthday party'), 'cake');
  const q = "Design a birthday party invitation for Leo's 5th birthday, dinosaur theme, Saturday 3 May at 2pm, 4 Oak Lane";
  const turn = documentTurn(q);
  const md = (look) => `---\ntype: invitation\nlook: ${look}\n---\n# Leo's 5th Birthday\nDinosaur Adventure\n\nJoin us.\n\n::: fields\n- Date: Saturday 3 May\n:::`;
  assert.equal(makeDocument('pdf', md('garden (spring, flowers)'), q, turn.theme).html, makeDocument('pdf', md('party'), q, turn.theme).html);
});

test('a garage sale: only the items indented under "What\'s for sale:" join it, its emblem is a tag whatever its picture lists, and words added "in small text" are small (the 4B\'s poster, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const d = parseDoc("# A\n\n::: fields\n- When: Saturday\n- What's for sale:\n  - toys\n  - books\n- All items are sold as-is\n:::");
  assert.deepEqual(d.blocks[0].fields, [['When', 'Saturday'], ["What's for sale", 'toys, books'], ['', 'All items are sold as-is']]);
  assert.equal(iconFor('Community Garage Sale'), 'tag');
  assert.equal(iconFor('bake sale'), 'cake');
  assert.equal(iconFor("Sam's Guitar School"), 'guitar');
  const qs = ['Design a poster for a community garage sale, Saturday 8am to 1pm, 22 Hill Street', 'add No early birds please at the bottom in small text'];
  const ts = documentTurns(qs);
  assert.ok(ts[1].revise && !ts[1].restyle && ts[1].theme.layout.small[0] === 'No early birds please');
  const md = '---\ntype: flyer\nlook: plain\n---\n# Community Garage Sale\nBargains\n\nFresh items.\n\n::: picture wide | A collage of household items like furniture, kitchenware and toys\n:::\n\n::: bottom\nCome along!\nNo early birds please\n:::';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], ts[1].theme, { revise: true }).bytes);
  const size = (w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}\\)`).exec(pdf)?.[1]);
  assert.ok(size('No early birds please') < size('Come along!') * 0.85);
});

test('"add a picture of cookies" on a recipe card: a cookie, drawn as a small emblem, and the card still one page; "Biscuit" the cat is no cookie (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(iconFor('Classic Chocolate Chip Cookies'), 'cookie');
  assert.notEqual(iconFor('a ginger cat named Biscuit'), 'cookie');
  assert.notEqual(iconFor('Cookie the dog is lost'), 'cookie');
  const qs = ['Make a recipe card for chocolate chip cookies', 'make the ingredients a checklist', 'add a picture of cookies'];
  const ts = documentTurns(qs);
  const step = (n) => `${n}. Mix the butter, sugar and eggs together until the mixture is light and fluffy, then fold in more.`;
  const md = `---\ntype: recipe\nlook: kitchen\n---\n# Chocolate Chip Cookies\nWarm and buttery\n\nThe ultimate comfort food for a family baking session.\n\n::: fields\n- Serves: 24\n- Prep: 15 minutes\n:::\n\n## Ingredients\n${Array.from({ length: 9 }, (_, i) => `- ${i + 1} cups of something`).join('\n')}\n\n## Method\n${Array.from({ length: 8 }, (_, i) => step(i + 1)).join('\n')}`;
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], ts[2].theme, { revise: true }).bytes);
  assert.equal((pdf.match(/\/Type \/Page\b/g) ?? []).length, 1, 'one page');
});

test('"make the headings orange" on a cream deck: orange headings, darkened only as far as they read, not black (the 4B\'s pitch deck, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a 5-slide pitch deck for a dog-walking app called Walkies', 'make the headings orange']);
  const md = '---\ntype: slides\nlook: outdoors\n---\n# Walkies\nA pitch\n\n## The Problem\n- Walks get skipped';
  const head = /\.slide h2 \{ color: #([0-9A-F]{6})/.exec(makeDocument('pptx', md, ts[0].about, ts[1].theme, { revise: true }).html)[1];
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(head.slice(i, i + 2), 16));
  assert.ok(r > g + 40 && g > b + 20, `orange: #${head}`);
});

test('"put it in two columns" on a Word newsletter: the file and its view in two columns from the first heading; a swimming carnival gets a wave (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const ts = documentTurns(['Create a newsletter for Greenfield Primary School for Term 4', 'put it in two columns']);
  const md = '---\ntype: newsletter\nlook: garden\n---\n# Greenfield Newsletter\nTerm 4\n\nDear parents,\n\n## Garden\nWords.\n\n## Swimming Carnival\nMore words.';
  const d = makeDocument('docx', md, ts[0].about, ts[1].theme, { revise: true });
  const xml = new TextDecoder().decode(unzip(d.bytes).find((f) => f.name === 'word/document.xml').data);
  assert.ok(/<w:cols w:num="1"[^>]*\/>[\s\S]*Garden[\s\S]*<w:cols w:num="2"/.test(xml), 'one column, then two from the first heading');
  assert.ok(/column-count:2[^>]*><h2/.test(d.html));
  assert.equal(iconFor('Swimming Carnival', 'garden', false), 'wave');
  assert.notEqual(iconFor('car pool roster', 'garden', false), 'wave');
});

test('a certificate: "make the name bigger" is its recipient\'s name, not its title; "add the coach\'s signature line, Coach Dana Wu" is the page\'s; "make it A6" is A6, in Word too (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const qs = ['Create a certificate for Mia Lopez, Player of the Season, Under 10s Netball 2026', "add the coach's signature line, Coach Dana Wu", 'make the name bigger'];
  const ts = documentTurns(qs);
  assert.ok(ts[1].restyle && ts[2].restyle);
  const md = '---\ntype: certificate\nlook: elegant\n---\n# Player of the Season\n\nPresented to\n\n## Mia Lopez\n\nFor outstanding play\n\n::: signature\n- [Name], [Role]\n:::';
  const size = (pdf, w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}`).exec(pdf)?.[1]);
  const [a, b] = [ts[1], ts[2]].map((t) => new TextDecoder('latin1').decode(makeDocument('pdf', md, qs[0], t.theme, { revise: true }).bytes));
  assert.ok(a.includes('(Dana Wu, Coach)') && !a.includes('[Name]'));
  assert.equal(size(a, 'Player'), size(b, 'Player'), 'the title as it was');
  assert.ok(size(b, 'Mia Lopez') > size(a, 'Mia Lopez') * 1.2, 'the name bigger');
  // A6.
  const card = documentTurns(['Design a thank you card for my neighbour Pat, from Jo', 'make it A6']);
  const cmd = '---\ntype: card\nlook: garden\n---\n# Thank You, Pat\n\nFor watering my plants.';
  assert.match(new TextDecoder('latin1').decode(makeDocument('pdf', cmd, card[0].about, card[1].theme, { revise: true }).bytes), /MediaBox \[0 0 297\.64 419\.53\]/);
  assert.match(new TextDecoder().decode(unzip(makeDocument('docx', cmd, card[0].about, card[1].theme, { revise: true }).bytes).find((f) => f.name === 'word/document.xml').data), /<w:pgSz w:w="5953" w:h="8391"/);
});

test('common design follow-ups the page does: a darker blue, a fancier font, all caps, printer friendly, the details or the entry fee standing out, brighter, smaller headings, no subtitle; bold, underline and spacing are changes, not chat (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { palette } = await import('../../chat/themes.js');
  const first = 'Design a poster for a charity fun run on Sunday 10 May at 8am in Centennial Park, entry $20';
  const turn = (a) => documentTurns([first, a])[1];
  const lum = (h) => [0, 2, 4].reduce((n, i) => n + parseInt(h.slice(i, i + 2), 16), 0) / 765;
  assert.ok(lum(turn('use a darker blue').theme.main) < lum('1F5FAD'));
  assert.equal(turn('change the font to something fancier').theme.font, 'display', 'the display serif, since 2026-11-07');
  assert.equal(turn('make the title all caps').theme.layout.caps, 'title');
  assert.equal(turn('make it printer friendly').theme.name, 'plain');
  assert.equal(turn('make the details stand out').theme.layout.detailsSize, 'big');
  assert.equal(turn('make the entry fee stand out').theme.layout.stress, 'fee');
  assert.ok(turn('make it brighter').theme.vivid);
  assert.equal(turn('make the headings smaller').theme.layout.headingsSize, 'small');
  assert.equal(turn('remove the subtitle').theme.layout.subtitle, 'none');
  for (const a of ['make the title all caps', 'make it brighter', 'make the headings smaller', 'remove the subtitle', 'make the entry fee stand out']) assert.ok(turn(a).restyle, a);
  for (const a of ['make everything bold', 'underline the title', 'reduce the spacing']) assert.ok(turn(a)?.revise, `${a}: a change`);
  // Brighter: further from grey.
  const sat = (c) => { const v = [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16)); return Math.max(...v) - Math.min(...v); };
  assert.ok(sat(palette({ name: 'garden', vivid: true }).band) > sat(palette({ name: 'garden' }).band));
  // Drawn: the title in capitals, no subtitle, smaller headings, the fee large.
  const md = '---\ntype: poster\nlook: party\n---\n# Fun Run\nFor charity\n\nJoin us.\n\n## Course\nFive kilometres.\n\n::: fields\n- Entry: $20\n- When: Sunday 10 May\n:::';
  const pdf = (a) => new TextDecoder('latin1').decode(makeDocument('pdf', md, first, turn(a).theme, { revise: true }).bytes);
  assert.ok(pdf('make the title all caps').includes('(FUN RUN)'));
  assert.ok(!pdf('remove the subtitle').includes('(For charity)'));
  const size = (p, w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}`).exec(p)?.[1]);
  assert.ok(size(pdf('make the headings smaller'), 'Course') < size(pdf('make it brighter'), 'Course'));
  const fee = pdf('make the entry fee stand out');
  assert.ok(size(fee, '\\$20') > size(fee, 'Sunday 10 May') * 1.4);
});

test('an A6 card whose picture sits under a large title stays on its page; "<Jo>", a filled slot, is kept (the 2B\'s thank-you card, 2026-11-07)', () => {
  const d = parseDoc("---\ntype: card\nlook: party\npage: A6\n---\n# Hello Pat,\nI'm so grateful for your recent visit to help my plants thrive.\n\n<Jo>");
  assert.deepEqual(d.blocks.map((b) => b.type), ['para']);
  assert.equal(plain(d.blocks[0].lines[0]), 'Jo');
  d.blocks = [{ type: 'picture', about: 'watering can', caption: '', shape: 'wide', size: null, side: null }];
  const r = docPdf(d, { name: 'party', card: true, piece: 'card', pictures: true });
  const pdf = new TextDecoder('latin1').decode(r.bytes ?? r);
  const sizes = [...pdf.matchAll(/\/F\d+ ([\d.]+) Tf [^\n]*?Td \(I'm so/g)].map((m) => Number(m[1]));
  assert.ok(sizes[0] < 30, `the line under the title fitted, not at the largest scale (${sizes[0]})`);
  assert.equal((pdf.match(/\/Type \/Page\b/g) ?? []).length, 1);
});

test('a meal plan table wider than its page keeps its first column readable; "make the headings blue" colours a table\'s header where it has no other headings; the note echoed in backticks and a page size recommended aren\'t printed (the 2B\'s, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const cell = (d) => `Roast Chicken With Sweet Potatoes & Spinach ${d}`;
  const md = `---\ntype: chart\nlook: kitchen\n---\n# Weekly Meal Plan\n\n| Time of Day | Monday | Tuesday | Wednesday | Thursday | Friday | Saturday | Sunday |\n|---|---|---|---|---|---|---|---|\n| Breakfast | ${['a', 'b', 'c', 'd', 'e', 'f', 'g'].map(cell).join(' | ')} |\n| Dinner | ${['a', 'b', 'c', 'd', 'e', 'f', 'g'].map(cell).join(' | ')} |\n\n---\nA part that isn't Markdown opens with a \`:::\` line naming it and closes with a \`:::\` line; what is in it goes on the lines between.\n\nA page size of A4 is recommended for this chart, allowing space for notes.`;
  const d = parseDoc(md);
  assert.ok(!JSON.stringify(d.blocks).includes('opens with') && !JSON.stringify(d.blocks).includes('recommended'));
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, 'a weekly meal plan').bytes);
  const size = (w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}`).exec(pdf)?.[1]);
  assert.ok(size('Breakfast') > size('Monday') * 0.75, `Breakfast ${size('Breakfast')} against Monday ${size('Monday')}`);
  const ts = documentTurns(['Make a weekly meal plan for a family of four', 'make the headings blue']);
  const blue = new TextDecoder('latin1').decode(makeDocument('pdf', md, ts[0].about, ts[1].theme, { revise: true }).bytes);
  assert.match(blue, /0\.12\d* 0\.37\d* 0\.67\d* rg/, 'the table\'s header blue');
});

test('a certificate\'s recipient isn\'t one of its signatories (the 2B\'s netball certificate, 2026-11-07)', () => {
  const d = parseDoc('---\ntype: certificate\nlook: elegant\n---\n# Player of the Season\nPresented to\n\n## Mia Lopez\n\nFor leading the team.\n\n::: signature\n- Mia Lopez, Player of the Season, Under 10s\n- 2026 Netball Association\n:::');
  assert.deepEqual(d.blocks.find((b) => b.type === 'signature').people, ['2026 Netball Association']);
});

test('deck and report follow-ups the page does: bigger fonts, no pictures on a deck, a dark background, a slide moved to the end, numbered headings (after any move), double spacing (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const deck = 'Make a 6-slide presentation about climate change for year 9';
  const turn = (first, a) => documentTurns([first, a])[1];
  assert.equal(turn(deck, 'use bigger fonts').theme.layout.textSize, 'big');
  assert.ok(turn(deck, 'remove the pictures').restyle && turn(deck, 'remove the pictures').theme.nopics);
  assert.ok(turn(deck, 'change the background to dark').theme.dark);
  const dmd = '---\ntype: slides\n---\n# Climate\nYear 9\n\n## One\n- a\n\n## Two\n- b\n\n## Three\n- c\n\n## Four\n- d';
  const ts = documentTurns([deck, 'move slide 3 to the end']);
  assert.ok(ts[1].restyle);
  assert.deepEqual([...makeDocument('pptx', dmd, deck, ts[1].theme, { revise: true }).html.matchAll(/<h2>([^<]*)<\/h2>/g)].map((m) => m[1]), ['Climate', 'One', 'Three', 'Four', 'Two']);
  const report = 'Write a report on the benefits of urban trees for the council';
  const rs = documentTurns([report, 'number the headings', 'make it double spaced', 'move the second section to the end']);
  assert.ok(rs.slice(1).every((t) => t.restyle));
  const rmd = '---\ntype: report\nlook: modern\n---\n# Urban Trees\nA report\n\n## Shade\nTrees.\n\n## Wildlife\nBirds.\n\n## Cost\nCheap.';
  const files = unzip(makeDocument('docx', rmd, report, rs[3].theme, { revise: true }).bytes);
  const text = new TextDecoder().decode(files.find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
  assert.ok(text.includes('1. Shade Trees. 2. Cost Cheap. 3. Wildlife Birds.'), text);
  assert.ok(new TextDecoder().decode(files.find((f) => f.name === 'word/styles.xml').data).includes('w:line="480"'));
  const lines = (theme) => { const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', rmd.replace('Trees.', 'Trees cool streets in summer and lower the energy people use to cool their homes, which matters more every single year as the summers grow hotter and longer.'), report, theme, { revise: true }).bytes); const ys = [...pdf.matchAll(/(-?[\d.]+) (-?[\d.]+) Td \(([^)]*)\)/g)].filter((m) => /Trees cool|longer|hotter/.test(m[3])).map((m) => Number(m[2])); return ys[0] - ys[1]; };
  assert.ok(lines(rs[2].theme) > lines(rs[1].theme) * 1.3, 'lines further apart');
});

test('"use Times New Roman" keeps the look (its "New" isn\'t a new look); "give it a new look" is one, skipping occasions the request doesn\'t call for (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const essay = documentTurns(['Write a 1000-word university essay on whether social media harms democracy', 'number the headings', 'use Times New Roman']);
  assert.equal(essay[2].theme.name, essay[1].theme.name);
  assert.equal(essay[2].theme.font, 'serif');
  const looks = documentTurns(['Design a poster for a charity fun run', 'give it a new look', 'try another look']).slice(1).map((t) => t.theme.name);
  assert.ok(looks.every((l) => !['festive', 'winter', 'autumn', 'artdeco'].includes(l)) && looks[0] !== looks[1], looks.join(' '));
});

test('invitation and menu follow-ups: "make it rustic" and "more upmarket" are looks, "make the font cursive" a font, "make it smaller" a size down, "remove the date" only the date (the model\'s), "watercolour" soft, "make the text darker" the page\'s, "mark the spicy dishes" a change (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const inv = 'Make a baby shower invitation for Emma, Sunday 12 April at 2pm, 7 Lake Road';
  const turn = (first, a) => documentTurns([first, a])[1];
  assert.equal(turn(inv, 'make it rustic').theme.name, 'outdoors');
  assert.equal(turn('Make a menu for a Thai restaurant called Lotus', 'make it look more upmarket').theme.name, 'elegant');
  assert.equal(turn(inv, 'make the font cursive').theme.font, 'script', 'the script, since 2026-11-07');
  assert.ok(turn(inv, 'make it look like a watercolour').theme.soft);
  const del = turn(inv, 'remove the date');
  assert.ok(del.revise && !del.restyle && del.theme?.layout?.details !== 'none', 'only the date, by the model');
  const dark = turn(inv, 'make the text darker');
  assert.ok(dark.restyle && dark.theme.layout.inkDark);
  assert.ok(turn('Make a menu for a Thai restaurant called Lotus', 'mark the spicy dishes')?.revise);
  const small = turn(inv, 'make it smaller');
  assert.ok(small.restyle);
  const md = '---\ntype: invitation\nlook: elegant\n---\n# Baby Shower for Emma\n\nJoin us.\n\n::: fields\n- When: Sunday 12 April, 2pm\n:::';
  assert.match(new TextDecoder('latin1').decode(makeDocument('pdf', md, inv, small.theme, { revise: true }).bytes), /MediaBox \[0 0 297\.64 419\.53\]/, 'A5 to A6');
});

test('a university essay is an essay: its own note (a conclusion, references, no tiles or charts), a plain heading, and the 4B\'s tiles and chart of made-up figures left out (2026-11-07)', async () => {
  const { whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const q = 'Write a 1000-word university essay on whether social media harms democracy';
  assert.equal(whatOf(q), 'essay');
  const note = schemaNoteAlone('essay', 'docx');
  assert.ok(note.includes('## Conclusion') && note.includes('## References') && !note.includes('::: stats'));
  const md = '---\ntype: report\nlook: modern\n---\n# Does Social Media Harm Democracy?\n\nThe digital age has reshaped politics.\n\n## Shared Reality\nAlgorithms reward outrage.\n\n::: stats\n- 75% | felt more polarised\n:::\n\n::: chart bar | Polarisation\n| Group | % |\n|---|---|\n| Low | 15 |\n| High | 10 |\n:::\n\n## Conclusion\nIt harms it.';
  const words = new TextDecoder().decode(unzip(makeDocument('docx', md, q).bytes).find((f) => f.name === 'word/document.xml').data).replace(/<[^>]+>/g, ' ');
  assert.ok(!words.includes('75%') && !words.includes('Polarisation') && words.includes('Algorithms reward outrage'));
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q).bytes);
  assert.ok(pdf.includes('(Does Social Media Harm Democracy?)'));
});

test('a Word document\'s view shows the page\'s own changes: numbered headings, double spacing, no "=====" under the title (the 4B\'s essay, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const qs = ['Write a 1000-word university essay on whether social media harms democracy', 'number the headings', 'make it double spaced', 'remove the subtitle'];
  const ts = documentTurns(qs);
  const md = '---\ntype: report\nlook: modern\n---\n# Does Social Media Harm Democracy?\n===================\n\nThe digital age has reshaped politics.\n\n## Shared Reality\nAlgorithms reward **outrage**.\n\n## Conclusion\nIt harms it.';
  const html = makeDocument('docx', md, qs[0], ts[3].theme, { revise: true }).html;
  const heads = [...html.matchAll(/<h2[^>]*>([\s\S]*?)<\/h2>/g)].map((m) => m[1].replace(/<[^>]+>/g, '').trim());
  assert.deepEqual(heads, ['1. Shared Reality', '2. Conclusion']);
  assert.ok(/line-height: 2;/.test(html) && !html.includes('====') && /<strong>outrage<\/strong>|<b>outrage<\/b>/.test(html));
});

test('a deck\'s "make the title all caps" is in capitals on its slides; design notes written as bullets aren\'t printed, a CV\'s "Background:" is (the 4B\'s climate deck, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Make a 6-slide presentation about climate change for year 9', 'make the title all caps']);
  const md = '---\ntype: slides\n---\n# Climate Change: Our Shared Future\nA journey\n\n## Act Now\n- Every person has a role\n- Color Palette: Gold, deep red, and cream\n- Font Style: Serif headers, sans-serif body\n- Layout: Two-column text with decorative borders';
  const html = makeDocument('pptx', md, ts[0].about, ts[1].theme, { revise: true }).html;
  assert.ok(html.includes('CLIMATE CHANGE: OUR SHARED FUTURE'));
  assert.ok(!/Color Palette|Font Style|decorative borders/.test(html) && html.includes('Every person has a role'));
  const cv = parseDoc('---\ntype: cv\n---\n# Sam\n\n## About\n- Background: ten years in nursing');
  assert.equal(cv.blocks[1].items.length, 1);
});

test('a programme for a graduation ceremony is a printed programme; "add the national anthem after the welcome" goes after the welcome, where the model left it out (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(["Create a programme for Greenfield High School's graduation ceremony on 5 December at 6pm", 'add the national anthem after the welcome']);
  assert.equal(ts[0].kind, 'pdf');
  assert.ok(ts[0].theme.card);
  assert.ok(ts[1].revise && !ts[1].restyle, 'the model writes it; the page makes sure');
  const md = "---\ntype: programme\nlook: elegant\n---\n# Graduation\n\n## Running Order\n1. Welcome\n2. Principal's address\n3. Awards";
  const doc = makeDocument('pptx', md, ts[0].about, ts[1].theme, { revise: true }).html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
  assert.ok(/Welcome National anthem Principal/.test(doc), doc);
});

test('printed things the lists missed are designs, each its own shape: a price list a menu, a jam label and a gift tag cards, a quiz or score sheet a sheet to fill in, an award a certificate, a seating plan a chart (2026-11-07)', async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  const want = { 'I need a price list for my dog grooming business': 'menu', 'design a label for my homemade jam': 'label', 'Design a label for my homemade strawberry jam, made by Nonna Rosa': 'label', 'make a party bag tag': 'label', 'design a door hanger for a hotel': 'label', 'create an award for employee of the month': 'certificate', 'design a book cover for my novel': 'poster', 'design an infographic about recycling': 'poster', 'make a packing list for a beach holiday': 'poster' };
  for (const [q, piece] of Object.entries(want)) { const t = documentTurn(q); assert.equal(t?.kind, 'pdf', q); assert.equal(t.theme.piece, piece, q); }
  assert.equal(whatOf('make a scoresheet for netball'), 'signup');
  assert.equal(whatOf('make a quiz sheet for a pub quiz'), 'signup');
  assert.equal(whatOf('make a wedding seating chart'), 'seating', 'its own kind since the same evening');
  assert.equal(documentTurn('label the axes on the chart'), null);
  assert.equal(documentTurn('what is a price list?'), null);
});

test('an essay is in the plain look unless one is asked for, and a length asked for and missed is reported (the 4B\'s First World War essay, party look, 1,068 words of 1,500, 2026-11-07)', async () => {
  const { documentTurn, shortOf } = await import('../../chat/documents.js');
  const q = 'Write a 1500-word essay on the causes of the First World War for a first-year university history course';
  const para = 'The alliance system bound the great powers together so that a local quarrel could become a general war. ';
  const md = `---\ntype: essay\nlook: party\n---\n# The Causes of the First World War\n\n${para.repeat(10)}\n\n## Alliances\n${para.repeat(30)}\n\n## Conclusion\n${para.repeat(5)}`;
  const d = makeDocument('pdf', md, q, documentTurn(q).theme);
  const plain = makeDocument('pdf', md.replace('look: party', 'look: plain'), q, documentTurn(q).theme);
  assert.equal(new TextDecoder('latin1').decode(d.bytes), new TextDecoder('latin1').decode(plain.bytes), 'the plain look, not the party\'s');
  assert.ok(d.short && d.short.asked === 1500 && d.short.words < 1000);
  assert.equal(shortOf(parseDoc(md), 'Write an essay on the war'), null, 'no length asked: nothing said');
});

test('CV and letter follow-ups the page does: "put education first", "remove the references section", Arial as a sans, "make the section headings smaller", and the same document as a PDF or in Word without the model (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const cvq = 'Make a resume for Priya Shah, a final-year nursing student';
  const ts = documentTurns([cvq, 'put education first', 'remove the references section']);
  assert.ok(ts[1].restyle && ts[2].restyle);
  const md = '---\ntype: cv\nlook: modern\n---\n# Priya Shah\nGraduate nurse\n\n## Experience\n- Ward A\n\n## Education\n- BNurs\n\n## Skills\n- Care\n\n## References\n- On request';
  const heads = [...makeDocument('docx', md, cvq, ts[2].theme, { revise: true }).html.matchAll(/<h2[^>]*>([\s\S]*?)<\/h2>/g)].map((m) => m[1].replace(/<[^>]+>/g, '').trim());
  assert.deepEqual(heads, ['Education', 'Experience', 'Skills']);
  const turn = (first, a) => documentTurns([first, a])[1];
  assert.equal(turn(cvq, 'change the font to Arial').theme.font, 'sans');
  assert.ok(turn(cvq, 'make the section headings smaller').restyle);
  assert.ok(!turn(cvq, 'move the details to the top').theme.layout.drop, 'the details are a place, not a section');
  const letter = 'Write a letter to my landlord asking for a repair to the heater';
  const pdf = turn(letter, 'make it a pdf');
  assert.ok(pdf.restyle && pdf.kind === 'pdf');
  assert.ok(!turn(letter, 'make it a pdf and shorter').restyle, 'more than its format: the model');
});

test('the part of a long document a change is about, and the rewrite put back in its place (2026-11-07)', async () => {
  const { partOf, withPart } = await import('../../chat/documents.js');
  const P = 'The alliance system bound the great powers together, so that a quarrel in the Balkans could not stay local for long. ';
  const essay = `---\ntype: essay\n---\n# The Causes of the War\nA first-year essay\n\n${P.repeat(5)}\n\n## The System of Alliances\n${P.repeat(12)}\n\n## Militarism and the Arms Race\n${P.repeat(12)}\n\n## Conclusion\n${P.repeat(3)}\n\n## References\n- Taylor (1963)`;
  assert.equal(partOf('make the introduction state the argument more clearly', essay).text, P.repeat(5).trim(), 'not the subtitle');
  assert.equal(partOf('rewrite the conclusion', essay).text, P.repeat(3).trim());
  assert.equal(partOf('expand the militarism section', essay).text, P.repeat(12).trim());
  assert.equal(partOf('make the section on alliances shorter', essay).text, P.repeat(12).trim());
  assert.equal(partOf('make it shorter', essay), null, 'the whole');
  assert.equal(partOf('rewrite the conclusion', '# Short\n\nA few words.'), null, 'a short document is written whole');
  const part = partOf('rewrite the conclusion', essay);
  const out = withPart(essay, part, '## Conclusion\nAlliances, arms and empire made the war.');
  assert.ok(out.startsWith(essay.slice(0, essay.indexOf('## Conclusion'))), 'the same words earlier left as they were');
  assert.match(out, /## Conclusion\nAlliances, arms and empire made the war\.\s*\n\n## References/);
  assert.equal(withPart(essay, part, ''), essay, 'nothing came: as it was');
});

test('"type: modern" on a résumé is no kind (a CV, plain-headed); a graduation cap and a campus draw a graduation cap, not a tent (the 4B\'s, 2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(iconFor('graduation cap', 'modern', false), 'gradcap');
  assert.equal(iconFor('Southbank Campus Open Day', 'modern', false), 'gradcap');
  assert.equal(iconFor('summer camp', 'modern', false), 'tent');
  const q = 'Make a resume for Priya Shah, a final-year nursing student looking for a graduate nurse position';
  const md = (type) => `---\ntype: ${type}\nlook: modern\n---\n# Priya Shah\nGraduate Nurse\n\nA nursing student.\n\n## Skills\n- Care`;
  const pdf = (type) => new TextDecoder('latin1').decode(makeDocument('pdf', md(type), q).bytes);
  assert.equal(pdf('modern'), pdf('cv'));
});

test('a programme fills its page as a printed piece (a graduation\'s sat small at the top of an empty A4, 2026-11-07)', () => {
  const md = '---\ntype: programme\nlook: elegant\n---\n# Greenfield Graduation\n5 December, 6pm\n\n## Programme\n1. 6:00 PM - Procession\n2. 6:05 PM - National Anthem\n3. 6:15 PM - Address';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, 'a programme for our graduation').bytes);
  const size = (w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}`).exec(pdf)?.[1]);
  assert.ok(size('6:00 PM - Procession') > 13, `set large (${size('6:00 PM - Procession')})`);
});

test('"add a picture of a turtle" draws a turtle (2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(iconFor('a turtle', 'ocean', false), 'turtle');
  assert.equal(iconFor('sea turtles nesting', 'ocean', false), 'turtle');
});

test('"remove slides 5 and 6" and "change slide 2 title to …" are the page\'s (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const deck = 'Make a 6-slide presentation about climate change for year 9';
  const md = '---\ntype: slides\n---\n# Climate\nYear 9\n\n## One\n- a\n\n## Two\n- b\n\n## Three\n- c\n\n## Four\n- d\n\n## Five\n- e';
  const titles = (a) => { const t = documentTurns([deck, a])[1]; assert.ok(t.restyle, a); return [...makeDocument('pptx', md, deck, t.theme, { revise: true }).html.matchAll(/<h2>([^<]*)<\/h2>/g)].map((m) => m[1]); };
  assert.deepEqual(titles('remove slides 5 and 6'), ['Climate', 'One', 'Two', 'Three']);
  assert.deepEqual(titles('delete slides 2-3'), ['Climate', 'Three', 'Four', 'Five']);
  assert.deepEqual(titles('change slide 2 title to Why it matters'), ['Climate', 'Why it matters', 'Two', 'Three', 'Four', 'Five']);
});

test('an essay written as paragraphs with no headings: its introduction is the first, its conclusion the one that concludes (the 4B\'s car-free essay, 2026-11-07)', async () => {
  const { partOf, withPart } = await import('../../chat/documents.js');
  const P = (w) => `${w} cities should give their centres back to people, because cars crowd out walking, cycling and public life in them. `.repeat(4);
  const essay = `---\ntype: essay\n---\n# The Case for Car-Free Centres\n\n${P('Opening:')}\n\n${P('First,')}\n\n${P('Second,')}\n\n${P('Third,')}\n\nIn conclusion, ${P('so')}\n\nReferences\n- Jacobs (1961)`;
  assert.ok(partOf('make the introduction state the argument more clearly', essay).text.startsWith('Opening:'));
  const end = partOf('make the conclusion stronger', essay);
  assert.ok(end.text.startsWith('In conclusion,'));
  assert.match(withPart(essay, end, 'In conclusion, the centre belongs to people.'), /In conclusion, the centre belongs to people\.\s*\n\nReferences/);
});

test('a section asked for by name that the document hasn\'t is reported, not passed over in silence (the 4B\'s school gardens report had no recommendations or conclusion, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(['Write a report on the benefits of school gardens', 'put the recommendations first', 'remove the conclusion section']);
  const md = '---\ntype: report\nlook: modern\n---\n# School Gardens\n\nWhy they matter.\n\n## Learning\nWords.\n\n## Food\nWords.';
  assert.deepEqual(makeDocument('docx', md, ts[0].about, ts[2].theme, { revise: true }).unmatched, ['recommendations', 'conclusion']);
  assert.deepEqual(makeDocument('docx', md.replace('## Food', '## Conclusion'), ts[0].about, ts[2].theme, { revise: true }).unmatched, ['recommendations']);
});

test('casual design asks: "too plain" is brighter (not the plain look), "I don\'t like the green" takes green away, "make it pop", "jazz it up", "tone it down", "bigger pic", "everything is too small", "put the phone number in bold", "can the title be on one line" are the page\'s (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const first = 'Make a poster for a trivia night at the Royal Oak, Thursday 7pm, teams of up to 6';
  const turn = (a) => documentTurns([first, a])[1];
  assert.ok(turn('too plain').theme.vivid && turn('too plain').theme.name !== 'plain');
  assert.equal(turn('make it plain').theme.name, 'plain');
  const green = turn('i dont like the green').theme;
  assert.equal(green.main, null);
  assert.deepEqual(green.less, ['2E8B3E']);
  for (const a of ['can u make it pop more', 'jazz it up a bit', 'make it more eye-catching']) assert.ok(turn(a).restyle && turn(a).theme.vivid, a);
  assert.ok(turn('it is too much, tone it down').theme.soft);
  assert.equal(turn('bigger pic').theme.layout.iconSize, 'big');
  for (const a of ['everything is too small', 'make the writing easier to read']) assert.ok(turn(a).restyle && turn(a).theme.layout.textSize === 'big', a);
  assert.equal(turn('put the phone number in bold').theme.layout.stress, 'number');
  assert.ok(turn('can the title be on one line').restyle && turn('can the title be on one line').theme.layout.titleSize === 'small');
  assert.ok(turn('less text please')?.revise, 'a change, the model\'s');
});

test('a part rewrite keeps a references list after the conclusion (headed or not) and never takes an addition for a part (the 4B lost an essay\'s references, then its conclusion, 2026-11-07)', async () => {
  const { partOf, withPart } = await import('../../chat/documents.js');
  const P = 'Homework costs young children sleep, play and time with their families, and gives little back in learning. ';
  const essay = `---\ntype: essay\n---\n# Ban Homework\n\n${P.repeat(5)}\n\n## Sleep\n${P.repeat(12)}\n\n## The Objection\n${P.repeat(12)}\n\n## Conclusion\nIn conclusion, ${P.repeat(3)}\n\nReferences\n- [source]`;
  const end = partOf('make the conclusion stronger', essay);
  assert.ok(!end.text.includes('References'));
  const out = withPart(essay, end, '## Conclusion\nHomework should go from primary schools.');
  assert.match(out, /## Conclusion\nHomework should go from primary schools\.\s*\n\nReferences\n- \[source\]$/);
  assert.equal(partOf('add a counterargument section before the conclusion', essay), null);
  // A heading the model wrote that isn't the part's own stays.
  assert.ok(withPart(essay, end, '## A New Heading\nNew words for the end.').includes('## A New Heading'));
});

test('design follow-ups that name a part: the date bigger, the price or address moved, the picture changed to something, everything centred; vegetables draw a carrot (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const first = 'Design a flyer for a Saturday farmers market at Hillside Park, 7am to noon, free entry';
  const turn = (a) => documentTurns([first, a])[1];
  assert.equal(turn('make the date bigger').theme.layout.detailsSize, 'big');
  assert.equal(turn('move the price to the top').theme.layout.details, 'top');
  const addr = turn('put the address at the bottom');
  assert.ok(addr.restyle && addr.theme.layout.details === 'bottom' && !addr.theme.layout.drop, 'the details, not a section called "address at"');
  assert.equal(turn('change the picture to a carrot').theme.layout.picture, 'carrot');
  assert.equal(turn('swap the picture for a basket of vegetables').theme.layout.picture, 'basket of vegetables');
  assert.equal(turn('make everything centred').theme.layout.align, 'centre');
  for (const a of ['make the date bigger', 'move the price to the top', 'change the picture to a carrot', 'make everything centred']) assert.ok(turn(a).restyle, a);
  assert.equal(iconFor('a basket of vegetables', 'garden', false), 'carrot');
});

test('a jam label is a label: its own note (a name, who made it, details), on a label\'s page, even where the model calls it a card (the 4B wrote a greeting card, 2026-11-07)', async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const q = 'Design a label for my homemade strawberry jam, made by Nonna Rosa, 2026';
  assert.equal(whatOf(q), 'label');
  assert.ok(schemaNoteAlone('label', 'pdf').includes("the product's name") && !schemaNoteAlone('label', 'pdf').includes('warm message'));
  const md = '---\ntype: card\nlook: kitchen\n---\n# Strawberry Jam\nMade by Nonna Rosa\n\n::: fields\n- Made: 2026\n:::';
  assert.match(new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurn(q).theme).bytes), /MediaBox \[0 0 419\.53 297\.64\]/);
});

test('"::: contact" over a sentence keeps the sentence (the 4B\'s price list, 2026-11-07: it was dropped as empty details)', () => {
  const d = parseDoc('# Pampered Paws\n\n- **Bath** - Wash and dry. $45\n- **Trim** - Nails. $15\n\n::: contact\nBookings are accepted by calling us or emailing the salon.\n:::');
  assert.ok(JSON.stringify(d.blocks).includes('Bookings are accepted by calling us'));
});

test('a book cover is a cover: its own note (title, author, picture, tagline; the 4B wrote an event poster with a date and a price), and a lighthouse draws a lighthouse (2026-11-07)', async () => {
  const { whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(whatOf('Design a book cover for my mystery novel The Lighthouse Keeper by J. Moreno'), 'cover');
  const note = schemaNoteAlone('cover', 'pdf');
  assert.ok(note.includes('<by the author or artist>') && !note.includes('::: fields'));
  assert.equal(iconFor('The Lighthouse Keeper', 'ocean', false), 'lighthouse');
});

test('a seating plan is its tables, three to a row on a landscape page, with a line to write on for each empty seat (the 4B\'s was a grid of groups against tables, 2026-11-07)', async () => {
  const { whatOf, documentTurn } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const q = 'Make a seating plan for my wedding with 6 tables of 8';
  assert.equal(whatOf(q), 'seating');
  assert.ok(schemaNoteAlone('seating', 'pdf').includes('## Table 1'));
  const tables = Array.from({ length: 6 }, (_, k) => `## Table ${k + 1}\n${Array.from({ length: 8 }, () => '- [guest]').join('\n')}`).join('\n\n');
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', `---\ntype: seating plan\nlook: elegant\n---\n# Seating Plan\n\n${tables}`, q, documentTurn(q).theme).bytes);
  assert.match(pdf, /MediaBox \[0 0 841\.89 595\.28\]/);
  assert.ok(!pdf.includes('[guest]') && pdf.includes('______'));
  const x = (w) => Number(new RegExp(`(-?[\\d.]+) -?[\\d.]+ Td \\(${w}\\)`).exec(pdf)?.[1]);
  assert.ok(x('Table 1') < 300 && x('Table 3') > 300 && x('Table 5') > 550, 'three columns');
});

test('an infographic has its own note (points, not an event\'s details), and a look\'s name with its description as the type is no type (the 4B\'s recycling infographic, 2026-11-07)', async () => {
  const { whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  assert.equal(whatOf('Design an infographic about recycling at home'), 'infographic');
  const note = schemaNoteAlone('infographic', 'pdf');
  assert.ok(note.includes('<a first point, in a few words>') && !note.includes('::: fields'));
  const q = 'Make a poster for a trivia night';
  const a = new TextDecoder('latin1').decode(makeDocument('pdf', '---\ntype: artdeco (1920s, galas, jazz)\nlook: modern\n---\n# Trivia\n\nWords.', q).bytes);
  const b = new TextDecoder('latin1').decode(makeDocument('pdf', '---\nlook: modern\n---\n# Trivia\n\nWords.', q).bytes);
  assert.equal(a, b);
});

test('a slot filled after its own words ("<a short line: Made by Nonna Rosa>") is the value, and "[weight placeholder]" is "[weight]" (the 4B\'s jam label, 2026-11-07)', () => {
  const d = parseDoc('---\ntype: label\nlook: kitchen\n---\n# Nonna Rosa\'s Strawberry Jam\n<a short line: Made by Nonna Rosa>\n\n::: fields\n- Made by: Nonna Rosa\n- Weight: [weight placeholder]\n:::');
  assert.equal(d.subtitle, 'Made by Nonna Rosa');
  assert.deepEqual(d.blocks[0].fields, [['Made by', 'Nonna Rosa'], ['Weight', '[weight]']]);
  assert.deepEqual(parseDoc('# Hi\nThere\n\n<who it is from>').blocks, [], 'an unfilled slot still goes');
});

test('a seating plan\'s guests the conversation didn\'t name are lines to write on, and a slot\'s words before its value are taken off ("a line under it: …") (the 4B seated 48 invented guests, 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const q = 'Make a seating plan for my wedding with 6 tables of 8';
  const tables = ['## Table 1\n- Sarah\n- Michael Chen\n- Emily Thorne', '## Table 2\n- Patricia Moore\n- [guest]', '## Table 3\n- Linda Garcia'].join('\n\n');
  const d = makeDocument('pdf', `---\ntype: seating plan\nlook: elegant\n---\n# Wedding Seating Plan\na line under it: The Old Mill\n\n${tables}`, q, documentTurn(q).theme, { heard: `${q}\nput Sarah at table 1` });
  assert.ok(d.words.includes('- Sarah\n') && !/Michael|Emily|Patricia|Linda/.test(d.words) && d.words.includes('——————'));
  assert.ok(d.words.includes('The Old Mill') && !d.words.includes('a line under it'));
});

test('an infographic fills its page as a printed piece, not in the plain look unless asked (the 4B\'s sat in small type at the top of a plain page, 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const q = 'Design an infographic about recycling at home';
  const md = '---\ntype: infographic\nlook: plain\n---\n# Recycling at Home\nA guide\n\n## Sort your trash\nSeparate paper and glass.\n\n## Reduce waste\nBuy less packaging.\n\n## Reuse items\nKeep jars.';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurn(q).theme).bytes);
  const size = (w) => Number(new RegExp(`/F\\d+ ([\\d.]+) Tf [^\\n]*?Td \\(${w}`).exec(pdf)?.[1]);
  assert.ok(size('Sort your trash') > 16, `large (${size('Sort your trash')})`);
  assert.notEqual(pdf, new TextDecoder('latin1').decode(makeDocument('pdf', md, q, { name: 'plain', named: true, main: null, accent: null, pictures: false }).bytes));
});

test('university writing is made as a document: a literature review, a dissertation chapter, a reflective journal entry (essays), an annotated bibliography, a policy brief; asking about one or for help with one is a question (2026-11-07)', async () => {
  const { documentTurn, whatOf } = await import('../../chat/documents.js');
  for (const q of ['Write a literature review on screen time and sleep in teenagers', 'Write a 500-word reflective journal entry on my first nursing placement', 'Write a 2000-word dissertation chapter on urban heat islands']) { assert.equal(documentTurn(q)?.kind, 'docx', q); assert.equal(whatOf(q), 'essay', q); }
  for (const q of ['Write an annotated bibliography on climate policy', 'Write a policy brief on housing affordability']) assert.equal(documentTurn(q)?.kind, 'docx', q);
  for (const q of ['what is a literature review?', 'help me with my assignment on photosynthesis']) assert.equal(documentTurn(q), null, q);
});

test('"bigger pic" on a printed piece makes its emblem bigger, not a pale box with a small icon (the pool party invitation, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ts = documentTurns(["Make an invitation for Zoe's 10th birthday pool party", 'bigger pic']);
  const md = "---\ntype: invitation\nlook: party\n---\n# Zoe's 10th\n\nCome swim.\n\n::: picture wide | a pool\n:::\n\n::: fields\n- Date: Saturday\n:::";
  const pdf = (t) => new TextDecoder('latin1').decode(makeDocument('pdf', md, ts[0].about, t, { revise: !!t }).bytes);
  const ring = (p) => { const m = [...p.matchAll(/([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) c/g)]; return m.length; };
  const a = pdf(ts[0].theme), b = pdf(ts[1].theme);
  assert.ok(ring(b) > 0, 'drawn as an emblem (curves), not a box');
  assert.notEqual(a, b);
});

test('"can the title be on one line" puts it on one line, its banner as tall as that; coding draws a laptop, a dress code doesn\'t (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const ts = documentTurns(['Make a flyer for a free coding club for teens at the library', 'can the title be on one line']);
  assert.equal(ts[1].theme.layout.titleLine, 1);
  const md = '---\ntype: flyer\nlook: modern\n---\n# Free Coding Club for Teens\nJoin us\n\nCome learn.\n\n::: fields\n- When: Wednesdays\n:::';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, ts[0].about, ts[1].theme, { revise: true }).bytes);
  assert.ok(pdf.includes('(Free Coding Club for Teens) Tj'), 'the title whole on one line');
  assert.equal(iconFor('Free Coding Club for Teens', 'modern', false), 'laptop');
  assert.notEqual(iconFor('Dress Code: smart', 'modern', false), 'laptop');
});

test('"Guest 1" seats are lines to write on, and a label for marmalade is a label (the 2B\'s, 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  assert.equal(documentTurn('Design a label for my homemade lemon marmalade, made by Kate, 2026')?.theme?.piece, 'label');
  const q = 'Make a seating plan for a dinner party with 3 tables of 6';
  const d = makeDocument('pdf', '---\ntype: seating\n---\n# Dinner\n\n## Table 1\n- <Guest 1>\n- Guest 2\n\n## Table 2\n- Guest 3\n\n## Table 3\n- Guest 4', q, documentTurn(q).theme, { heard: q });
  assert.ok(!/Guest \d/.test(d.words) && d.words.includes('——————'));
});

test('the note\'s outline written back unfilled is reported; a header of type and look lines without its --- is a header; a slot "filled" with its own description is unfilled (the 2B\'s book cover, 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const md = 'type: <what it is: cover>\nlook: <the one that suits it: ocean (the beach, the sea), modern (business), plain>\n\n# <the title>\n<by the author or artist>\n\n::: picture full | <what the cover shows>\n:::\n\n<a short line: the tagline>';
  const d = parseDoc(md);
  assert.equal(d.meta.type, 'cover');
  assert.ok(!JSON.stringify(d.blocks).includes('type:') && !JSON.stringify(d.blocks).includes('tagline'));
  const q = 'Design a book cover for my fantasy novel The Last Dragon by A. Rivers';
  assert.equal(makeDocument('pdf', md, q, documentTurn(q).theme).outline, true);
  assert.equal(makeDocument('pdf', '---\ntype: cover\nlook: ocean\n---\n# The Last Dragon\nby A. Rivers\n\n::: picture full | a dragon over a castle\n:::\n\nThe last flight begins.', q, documentTurn(q).theme).outline, false);
});

test('a made-up address\'s town, postcode and country go with it, UK and Australian ones too (the 4B\'s graduate cover letter, 2026-11-07)', () => {
  const q = 'Write a cover letter for a graduate accountant role at Hartley & Co, from Daniel Wong';
  const md = '---\ntype: letter\nlook: modern\n---\n# Graduate Accountant Application\n\nDaniel Wong\n123 Oakwood Avenue\nLondon, SW1A 1AA\nUnited Kingdom\nPhone: 0400 123 456\n\nDear Recruitment Team,\n\nI am writing to apply.\n\nYours sincerely,\n\nDaniel Wong';
  const words = makeDocument('docx', md, q, null, { heard: `${q}\nadd my phone 0400 123 456` }).words;
  assert.ok(words.includes('[address]') && !/London|SW1A|United Kingdom|Oakwood/.test(words) && words.includes('0400 123 456'));
  const au = makeDocument('docx', md.replace('London, SW1A 1AA\nUnited Kingdom', 'Carlton VIC 3053'), q, null, { heard: q }).words;
  assert.ok(!/Carlton/.test(au));
});

test('"Header: Minimalist, dark grey" and "Footer: Contact details placeholder" are design notes; a footer\'s own words stay (the 4B\'s CV, 2026-11-07)', () => {
  const d = parseDoc('---\ntype: cv\n---\n# Aisha\n\n## Education\n- BCompSci\n\nHeader: Minimalist, dark grey\nFooter: Contact details placeholder\nFooter: Thanks for reading our newsletter!');
  const text = JSON.stringify(d.blocks);
  assert.ok(!text.includes('Minimalist') && !text.includes('Contact details placeholder') && text.includes('Thanks for reading'));
});

test('a slide never runs over onto a slide of one bullet, and six two-line bullets fit one slide (the 4B\'s tutorial deck, 2026-11-07)', async () => {
  const b = (n) => `- Point ${n}: a bias is a systematic error in thinking that affects judgment and decision-making in daily life`;
  const md = `---\ntype: slides\nlook: modern\n---\n# Biases\nA tutorial\n\n## Six\n${[1, 2, 3, 4, 5, 6].map(b).join('\n')}\n\n## Seven\n${[1, 2, 3, 4, 5, 6, 7].map(b).join('\n')}`;
  const titles = [...makeDocument('pptx', md, 'a deck on biases').html.matchAll(/<h2>([^<]*)<\/h2>/g)].map((m) => m[1]);
  assert.deepEqual(titles, ['Biases', 'Six', 'Seven']);
});

test('more design phrasings: a café specials board with pumpkin soup is the kitchen\'s look, "like a chalkboard" dark, "beachy" the ocean look as asked, "make the text huge", "a photo of us" people; "colour code the subjects" is no look (2026-11-07)', async () => {
  const { documentTurn, documentTurns } = await import('../../chat/documents.js');
  assert.equal(documentTurn('Make a specials board sign for our cafe: soup of the day pumpkin $9').theme.name, 'kitchen');
  const turn = (f, a) => documentTurns([f, a])[1];
  assert.ok(turn('Make a specials board sign for our cafe', 'make it look like a chalkboard').theme.dark);
  const beach = turn('Make a save the date card for Mia and Tom, Byron Bay', 'make it beachy').theme;
  assert.ok(beach.name === 'ocean' && beach.named);
  assert.equal(turn('Make a sign for my office door saying back in 5 minutes', 'make the text huge').theme.layout.textSize, 'big');
  assert.equal(turn('Make a save the date card for Mia and Tom', 'add a photo of us').theme.layout.picture, 'people');
  assert.ok(!turn('Make a weekly timetable for my year 11 subjects', 'colour code the subjects').restyle);
});

test('a brochure (a tri-fold) is three panels across a landscape page, its cover picture in the first; "make it a tri-fold" and "fold it in three" make one (2026-11-07)', async () => {
  const { documentTurn, documentTurns, whatOf } = await import('../../chat/documents.js');
  const q = 'Make a tri-fold brochure for a dental clinic called Bright Smiles';
  assert.equal(whatOf(q), 'brochure');
  for (const a of ['make it a tri-fold', 'fold it in three']) { const t = documentTurns(['Design a brochure for our holiday park', a])[1]; assert.ok(t.restyle && t.theme.layout.columns === 3, a); }
  const md = '---\ntype: brochure\nlook: modern\n---\n# Bright Smiles Dental\nGentle care\n\n::: picture wide | a smiling family\n:::\n\n## Our Services\n- Check-ups\n- Fillings\n\n## Why Choose Us\nTwenty years of gentle care.\n\n## New Patients\nBook online.\n\n## Find Us\n::: fields\n- Hours: 8am to 6pm\n:::';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurn(q).theme).bytes);
  assert.match(pdf, /MediaBox \[0 0 841\.89 595\.28\]/);
  assert.equal((pdf.match(/\/Type \/Page\b/g) ?? []).length, 1, 'one page');
  const x = (w) => Number(new RegExp(`(-?[\\d.]+) -?[\\d.]+ Td \\(${w}\\)`).exec(pdf)?.[1]);
  assert.ok(x('Bright Smiles Dental') < 280 && x('Our Services') > 280 && x('Find Us') > 560, 'panels across the page, the cover first');
});

test('a tri-fold\'s sections fill its three panels (the 4B\'s fitted two, the third empty); "::: Text" is its words, not a heading "Text"; a dentist\'s picture is a tooth, and a picture\'s "green background" isn\'t a lightbulb (2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const { evenCuts, unknownLabel } = await import('../../chat/schema.js');
  const { iconFor, PARTICULAR } = await import('../../chat/pictures.js');
  // The cut: the tallest column as short as can be, then the columns as even as can be, every column used.
  assert.deepEqual(evenCuts([110, 170, 150, 60, 70], 3, 400), [2, 1, 2]);
  assert.deepEqual(evenCuts([50, 50], 3, 400), [1, 1]);
  assert.deepEqual(evenCuts([30, 30, 30, 30], 2, 400), [2, 2]);
  assert.equal(evenCuts([300, 300], 1, 400), null, 'no cut within the room');
  assert.equal(unknownLabel({ name: 'text', title: '', blocks: [] }), '');
  assert.equal(unknownLabel({ name: 'member', title: 'Attendance', blocks: [] }), 'Member Attendance');
  assert.equal(iconFor('Bright Smiles Dental'), 'tooth');
  assert.ok(PARTICULAR.has('tooth'));
  assert.notEqual(iconFor('A bright, sunny garden scene featuring a smiling family, a large sunflower, and a soft green background', 'garden', false), 'lightbulb');
  assert.equal(iconFor('Project Background'), 'lightbulb');
  const q = 'Make a tri-fold brochure for Bright Smiles Dental, a family dental clinic in Fitzroy';
  const md = `---
type: brochure
look: garden (spring, flowers)
---
# Bright Smiles Dental
A family dental clinic in Fitzroy

::: picture wide | A bright, sunny garden scene featuring a smiling family, a large sunflower, and a soft green background
:::

## Your Family's Best Smile
Welcome to Bright Smiles Dental, a warm and welcoming family dental clinic located in the heart of Fitzroy. We believe that visiting the dentist should be a joyful experience for everyone, from your little ones to your grandparents. Our gentle approach and modern facilities are designed to make your smile as bright as the spring flowers in our garden.

## What We Offer
- **Comprehensive Family Care**: We provide a full range of dental services tailored for the whole family, ensuring everyone gets the care they need.
- **Comfortable Environment**: Our clinic is a peaceful sanctuary where you can relax and feel safe, free from the typical dental anxiety.
- **Expert Team**: Our friendly and skilled dentists are dedicated to providing personalized care with compassion and professionalism.

## How to Find or Reach Us
::: Fields
- **Address**: 123 Fitzroy Lane, Fitzroy, VIC 3065
:::

::: Text
Bright Smiles Dental is your partner in achieving a healthy, radiant smile. Come visit us today for a friendly consultation.
:::`;
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurn(q).theme).bytes);
  assert.equal((pdf.match(/\/Type \/Page\b/g) ?? []).length, 1, 'one page');
  assert.doesNotMatch(pdf, /\(Text\) Tj/, 'no heading "Text"');
  const x = (w) => Number(new RegExp(`(-?[\\d.]+) -?[\\d.]+ Td \\(${w}`).exec(pdf)?.[1]);
  assert.ok(x('Your Family') < 280 && x('What We Offer') > 280 && x('What We Offer') < 560 && x('How to Find') > 560, `three panels: ${x('Your Family')}, ${x('What We Offer')}, ${x('How to Find')}`);
});

test('a banner\'s picture keeps off its title, not off the whole band: a short title\'s flowers go across the band (three were stacked in the margin by "Bright Smiles Dental", 2026-11-07)', async () => {
  const { documentTurn } = await import('../../chat/documents.js');
  const q = 'Make a tri-fold brochure for Bright Smiles Dental, a family dental clinic in Fitzroy';
  const md = '---\ntype: brochure\nlook: garden\n---\n# Bright Smiles Dental\nA family dental clinic in Fitzroy\n\n## What We Offer\n- Check-ups\n\n## Find Us\n123 Fitzroy Lane';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurn(q).theme).bytes);
  // The curves' end points high on the page (the band), between the title's end and the right margin.
  const ends = [...pdf.matchAll(/(?:-?[\d.]+ ){4}(-?[\d.]+) (-?[\d.]+) c\b/g)].map((m) => [Number(m[1]), Number(m[2])]);
  assert.ok(ends.filter(([x, y]) => y > 520 && x > 330 && x < 780).length >= 20, 'flowers across the band');
});

test('a menu\'s follow-ups, the page\'s: "make the section headings gold" and "make the prices gold" colour those parts, "put the prices on the right" and "next to the dish names" set them there, "use a more elegant font" changes the font and keeps the look; "add an interval after the third item" goes into a running order written as a table (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Create a menu for a Thai restaurant called Lotus, with starters, curries, noodles and desserts';
  const turn = (a) => documentTurns([q, a])[1];
  assert.equal(turn('make the section headings gold').theme.parts.headings, 'C9A227');
  assert.ok(turn('make the section headings gold').restyle);
  const gold = turn('make the prices gold');
  assert.ok(gold.restyle && gold.theme.parts.prices === 'C9A227' && !gold.theme.main, 'the prices, not the whole look');
  for (const [a, side] of [['put the prices on the right', 'right'], ['line the prices up on the right', 'right'], ['put the prices next to the dish names', 'beside']]) {
    const t = turn(a);
    assert.ok(t.restyle && t.theme.layout.prices === side && !t.theme.layout.align, a);
  }
  for (const a of ['use a more elegant font', 'change the font to something more elegant']) {
    const t = turn(a);
    assert.ok(t.restyle && t.theme.name === 'kitchen' && t.theme.font === 'display' && t.theme.pictures, a);
  }
  assert.equal(turn('make it elegant').theme.name, 'elegant', 'a look asked for is still one');
  // Laid out: a centred menu's prices beside the names, at the right edge when asked, in the colour asked.
  const md = '---\ntype: menu\nlook: kitchen\nalign: centre\n---\n# Lotus\nThai kitchen\n\n## Curries\n- **Green Curry** - Chicken, Thai basil, coconut $18.50\n- **Massaman** - Beef, potato, peanuts $21.00\n';
  const at = (theme) => {
    const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, theme).bytes);
    return Number(/(-?[\d.]+) -?[\d.]+ Td \(\$18\.50\)/.exec(pdf)?.[1]);
  };
  const base = turn('make it dark').theme, right = turn('put the prices on the right').theme;
  assert.ok(at(right) > at({ ...base, dark: false }) + 60, `prices at the right edge: ${at(right)} against ${at({ ...base, dark: false })}`);
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, gold.theme).bytes);
  assert.match(pdf, /0\.788 0\.635 0\.153 rg[^]{0,80}\(\$18\.50\)/, 'the prices gold');
  // A concert's running order as a table: the interval a row after the third act, in the act's column.
  const prog = '---\ntype: programme\n---\n# Summer Concert\n\n## Running Order\n| Time | Performance |\n|---|---|\n| 6:00 | Choir |\n| 6:15 | Year 5 Recorders |\n| 6:30 | Jazz Band |\n| 6:50 | Drama |\n';
  const pq = "Make a programme for our school's end-of-year concert";
  const ins = documentTurns([pq, 'add an interval after the third item'])[1];
  const doc = makeDocument('pdf', prog, pq, ins.theme);
  assert.match(doc.words, /Jazz Band \|\s*\n\|\s*\|\s*\*\*Interval\*\*\s*\|\s*\n\|\s*6:50/, doc.words);
});

test('a detail\'s key longer than its column wraps in it ("Number of Employers" ran over "Over 60" once "make the date bigger" made the details bigger); "representatives" and "presentation" aren\'t presents (the careers fair\'s picture was a gift, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  assert.notEqual(iconFor('A diverse group of students engaging with representatives from various corporate booths in a modern hall', 'modern', false), 'gift');
  assert.notEqual(iconFor('Presentation Skills', 'modern', false), 'gift');
  assert.equal(iconFor('Christmas presents', 'modern', false), 'gift');
  const q = 'Make a poster for the university careers fair on 12 March in the Great Hall, 10am to 3pm, over 60 employers';
  const md = '---\ntype: flyer\nlook: modern\n---\n# University Careers Fair\nA day of discovery and connection for students and professionals\n\nExplore over 60 top employers and shape your future.\n\n::: picture wide | A diverse group of students engaging with representatives from various corporate booths in a modern hall\n:::\n\n::: fields\n- When: 12 March, 10am to 3pm\n- Where: The Great Hall\n- Number of Employers: Over 60\n:::\n\n::: bottom\nSimply walk in to visit the booths and register your interest.\n:::';
  const turns = documentTurns([q, 'use navy and gold', 'make the date bigger']);
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, turns[2].theme).bytes);
  const at = (w) => /(-?[\d.]+) (-?[\d.]+) Td \(([^)]*)\)/g;
  const texts = [...pdf.matchAll(at())].map((m) => ({ x: Number(m[1]), y: Number(m[2]), s: m[3] }));
  const key = texts.find((t) => t.s.startsWith('Number of')), value = texts.find((t) => t.s === 'Over 60');
  assert.ok(key && value && key.s !== 'Number of Employers', `the key wrapped: ${key?.s}`);
  // Its first line ends before the value begins (Helvetica Bold's widths, about 0.6 of the size a letter at most).
  const size = Number(new RegExp(`/F\\d+ ([\\d.]+) Tf[^]{0,60}\\(${key.s}\\)`).exec(pdf)?.[1] ?? 12);
  assert.ok(key.x + key.s.length * size * 0.62 < value.x, `${key.s} at ${key.x} against the value at ${value.x}`);
});

test('an interval put in a numbered running order isn\'t an act: the list is split round it and the acts after it numbered on ("add an interval after the third item" made the interval 4, the 4B\'s concert programme, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = "Make a programme for our school's end-of-year concert: choir, year 5 recorders, the jazz band, a drama piece and the staff band";
  const md = '---\ntype: programme\n---\n# School End-of-Year Concert\n\n## Concert Programme\n1. Choir - 6:00 PM\n2. Year 5 Recorders - 6:15 PM\n3. Jazz Band - 6:30 PM\n4. Drama Piece - 6:45 PM\n5. Staff Band - 7:15 PM\n';
  const t = documentTurns([q, 'add an interval after the third item'])[1];
  const d = makeDocument('pdf', md, q, t.theme);
  assert.match(d.words, /3\. Jazz Band - 6:30 PM\n\n\*\*Interval\*\*\n\n4\. Drama Piece/);
  const pdf = new TextDecoder('latin1').decode(d.bytes);
  assert.match(pdf, /\(4\.\) Tj[^]{0,200}\(Drama Piece/, 'the drama still number 4 in the PDF');
  // An act put in is one: numbered with the rest.
  const act = makeDocument('pdf', md, q, documentTurns([q, 'add a magic show after the third item'])[1].theme);
  assert.match(act.words, /4\. \*\*Magic show\*\*\n5\. Drama Piece/);
});

test('an event\'s date in a year gone by that the person didn\'t give loses its year ("June 15th, 2024" on this year\'s end-of-year concert, the 4B\'s, 2026-11-07); one they gave, or a report\'s, is kept', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = "Make a programme for our school's end-of-year concert";
  const md = '---\ntype: programme\n---\n# School End-of-Year Concert\nJune 15th, 2024, 6:00 PM, School Hall\n\n::: fields\n- Date: Saturday, 14 June 2025\n:::\n\n## Programme\n1. Choir\n2. Band\n';
  const theme = documentTurns([q])[0].theme;
  const words = (question, heard) => makeDocument('pdf', md, question, theme, { heard }).words;
  assert.match(words(q, q), /^June 15th, 6:00 PM, School Hall$/m);
  assert.match(words(q, q), /Date:\*\* Saturday, 14 June\s*$/m);
  assert.match(words(`${q} on June 15th, 2024`, `${q} on June 15th, 2024`), /June 15th, 2024, 6:00 PM/);
  assert.match(words(q, null), /June 15th, 2024/, 'outside the page, as written');
  const report = '---\ntype: report\n---\n# Sales\nFigures from June 15th, 2024\n\nSales rose.';
  assert.match(makeDocument('pdf', report, 'Write a sales report', null, { heard: 'Write a sales report' }).words, /June 15th, 2024/);
});

test('"make the section headings gold" on a menu colours its section headings, not every dish name (the 4B\'s Thai menu, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Create a menu for a Thai restaurant called Lotus, with starters, curries, noodles and desserts';
  const md = '---\ntype: menu\nlook: kitchen\n---\n# Lotus\nThai kitchen\n\n## Curries\n- **Green Curry** - Chicken, Thai basil, coconut $18.50\n- **Massaman** - Beef, potato, peanuts $21.00\n';
  const t = documentTurns([q, 'make it dark', 'make the section headings gold'])[2];
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, t.theme).bytes);
  const colourOf = (w) => new RegExp(`([\\d.]+ [\\d.]+ [\\d.]+) rg[^]{0,80}\\(${w}\\)`).exec(pdf)?.[1];
  assert.equal(colourOf('Curries'), '0.788 0.635 0.153');
  assert.notEqual(colourOf('Green Curry'), '0.788 0.635 0.153', 'the dish names their own colour');
});

test('"make the results section stand out" puts that section in a tinted panel, the page\'s ("pop" there doesn\'t make the whole look loud); "make the titles bigger" on a deck makes its slide titles bigger, in the file and its view (the 4B\'s research poster and tutorial deck, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make an academic research poster for my honours thesis on microplastics in Sydney Harbour, with introduction, methods, results and conclusion';
  for (const [a, name] of [['make the results section stand out', 'results'], ['highlight the methods section', 'methods'], ['put the conclusion in a box', 'conclusion'], ['make the key findings section pop', 'key findings']]) {
    const t = documentTurns([q, a])[1];
    assert.ok(t.restyle && t.theme.layout.standOut === name && !t.theme.vivid, a);
  }
  assert.ok(documentTurns([q, 'make it pop'])[1].theme.vivid, 'the whole made to pop is the look');
  const md = '---\ntype: poster\nlook: modern\n---\n# Microplastics in Sydney Harbour\n\n## Introduction\nPlastics break down.\n\n## Results\nWe found 4.2 particles per litre.\n\n## Conclusion\nMore study is needed.';
  const theme = documentTurns([q, 'make the results section stand out'])[1].theme;
  const doc = makeDocument('pdf', md, q, theme);
  const pdf = new TextDecoder('latin1').decode(doc.bytes);
  // One rectangle more than the same poster without it: the panel under the results.
  const plainPdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurns([q])[0].theme).bytes);
  const rects = (x) => (x.match(/ re\s+f\b/g) ?? []).length;
  assert.equal(rects(pdf), rects(plainPdf) + 1, 'a panel under the results');
  assert.match(doc.words, /## Results\n\nWe found 4\.2 particles per litre\./, "its words as they were");
  assert.deepEqual(makeDocument('pdf', md, q, documentTurns([q, 'highlight the discussion section'])[1].theme).unmatched, ['discussion'], 'a section it hasn\'t: said');
  // Slides: the titles bigger in the file and its view.
  const dq = 'Make a 6-slide presentation on renewable energy for my uni tutorial';
  const deck = '---\ntype: slides\n---\n# Renewable Energy\nA tutorial\n\n## Solar Power\n- Panels turn light into power\n\n## Wind Power\n- Turbines turn wind into power\n';
  const big = documentTurns([dq, 'make the titles bigger'])[1];
  assert.ok(big.restyle && big.theme.layout.headingsSize === 'big');
  const slideXml = async (theme) => new TextDecoder().decode(unzip(makeDocument('pptx', deck, dq, theme).bytes).find((f) => f.name === 'ppt/slides/slide2.xml').data);
  assert.match(await slideXml(big.theme), /sz="4400" b="1"[^]{0,300}Solar Power/);
  assert.match(await slideXml(documentTurns([dq])[0].theme), /sz="3600" b="1"[^]{0,300}Solar Power/);
  assert.match(makeDocument('pptx', deck, dq, big.theme).html, /<h2 style="font-size:2\.07em">Solar Power/);
});

test('a research poster is one, not an essay ("…poster for my honours thesis…" was written as an argumentative essay with none of the sections asked for): its own skeleton, three columns on A3 landscape, its words as large as fill the page (2026-11-07)', async () => {
  const { whatOf } = await import('../../chat/documents.js');
  const { schemaNoteAlone } = await import('../../chat/schema.js');
  const q = 'Make an academic research poster for my honours thesis on microplastics in Sydney Harbour, with introduction, methods, results and conclusion';
  assert.equal(whatOf(q), 'research');
  assert.equal(whatOf('Make a poster for my science fair project on plant growth'), 'research');
  assert.equal(whatOf('Write an essay on my thesis topic'), 'essay');
  assert.equal(whatOf('Make a poster for the careers fair'), 'poster');
  const note = schemaNoteAlone('research', 'pdf');
  for (const h of ['## Introduction', '## Methods', '## Results', '## Conclusion', '## References']) assert.ok(note.includes(h), h);
  const md = '---\ntype: report\nlook: ocean\n---\n# Microplastics in Sydney Harbour\n[Your Name], [University]\n\n## Introduction\nMicroplastics are everywhere.\n\n## Methods\n- Cores from 12 sites\n\n## Results\nOutlets held more.\n\n## Conclusion\nStormwater is the route.';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, null, { heard: q }).bytes);
  assert.match(pdf, /MediaBox \[0 0 1190\.55 841\.89\]/, 'A3 landscape');
  const at = (w) => /(-?[\d.]+) (-?[\d.]+) Td \(([^)]*)\)/g;
  const texts = [...pdf.matchAll(at())].map((m) => ({ x: Number(m[1]), y: Number(m[2]), s: m[3] }));
  const xs = new Set(['Introduction', 'Methods', 'Results', 'Conclusion'].map((h) => Math.round(texts.find((t) => t.s === h)?.x / 100)));
  assert.ok(xs.size >= 3, `in three columns: ${[...xs]}`);
  const size = Number(/\/F\d+ ([\d.]+) Tf[^]{0,60}\(Microplastics are everywhere\.\)/.exec(pdf)?.[1]);
  assert.ok(size > 14, `its words grown to fill the page: ${size}`);
});

test('"use pastel colours" gives light tints of the look\'s hues with dark words on them, not the look greyed (the planner\'s banner came out slate, 2026-11-07); "make it calmer" still mutes', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { palette } = await import('../../chat/themes.js');
  const q = 'Make a weekly study planner for my exams in June: biology, chemistry, maths and English';
  assert.equal(documentTurns([q, 'use pastel colours'])[1].theme.soft, 'pastel');
  assert.equal(documentTurns([q, 'make it calmer'])[1].theme.soft, true);
  const rgb = (c) => [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16));
  for (const name of ['modern', 'garden', 'party']) {
    const t = palette({ name, soft: 'pastel' }), [r, g, b] = rgb(t.band);
    assert.ok(Math.min(r, g, b) > 170, `${name}'s band light: ${t.band}`);
    assert.ok(Math.max(r, g, b) - Math.min(r, g, b) > 30, `${name}'s band a colour, not grey: ${t.band}`);
    assert.equal(t.bandInk, '1F1F1F', 'dark words on it');
  }
});

test('"add a signature line for the instructor" (a role, no name) is a line with the role under it, the page\'s; "make it A1 portrait" sets an A1 page; "make it more colourful" makes a document\'s own look vivid, not the party look (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const cq = 'Make a certificate of completion for a first aid course for Priya Sharma';
  for (const [a, sign] of [['add a signature line for the instructor', 'Instructor'], ["add the instructor's signature", 'Instructor'], ['add a line to sign for the course director', 'Course director'], ['add a signature line for the instructor, Dana Wu', 'Dana Wu, Instructor']]) {
    const t = documentTurns([cq, a])[1];
    assert.ok(t.restyle && t.theme.layout.sign?.[0] === sign, `${a}: ${JSON.stringify(t.theme?.layout)}`);
  }
  const md = '---\ntype: certificate\nlook: elegant\n---\n# Certificate of Completion\nFirst Aid Course\n\nThis certifies that\n\n## Priya Sharma\n\nhas completed the course.';
  const pdf = new TextDecoder('latin1').decode(makeDocument('pdf', md, cq, documentTurns([cq, 'add a signature line for the instructor'])[1].theme).bytes);
  assert.match(pdf, /\(Instructor\) Tj/);
  const rq = 'Make an academic research poster for my honours thesis on microplastics';
  const a1 = documentTurns([rq, 'make it A1 portrait'])[1];
  assert.equal(a1.theme.layout.page, 'a1 portrait');
  const poster = '---\ntype: research poster\n---\n# Microplastics\n\n## Introduction\nPlastics.\n\n## Results\nMore near outlets.';
  assert.match(new TextDecoder('latin1').decode(makeDocument('pdf', poster, rq, a1.theme).bytes), /MediaBox \[0 0 1683\.78 2383\.94\]/);
  const sq = 'Make a poster for my science fair project on which paper towel brand absorbs the most water';
  const more = documentTurns([sq, 'make it more colourful'])[1];
  assert.ok(more.restyle && more.theme.vivid && more.theme.name !== 'party', JSON.stringify(more.theme));
  assert.equal(documentTurns([sq, 'make it a party theme'])[1].theme.name, 'party');
});

test('a report\'s parts asked for are the page\'s: a table of contents, a cover page, page numbers, the references on a new page, justified text, the title centred; the details in a box (each went to the model or was missed, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Write a report on the impact of social media on teenagers for my psychology class';
  const para = 'Social media shapes how teenagers see themselves and each other, and the research on it is mixed. '.repeat(4);
  const md = `---\ntype: report\nlook: modern\n---\n# Social Media and Teenagers\nA report for Psychology 101\n\n## Introduction\n${para}\n\n## Findings\n${para}\n\n## Conclusion\n${para}\n\n## References\n- Twenge, J. (2017). iGen.`;
  const pdfOf = (a) => new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurns([q, a])[1].theme).bytes);
  const pageCount = (pdf) => (pdf.match(/\/Type \/Page\b/g) ?? []).length;
  const base = new TextDecoder('latin1').decode(makeDocument('pdf', md, q, documentTurns([q])[0].theme).bytes);
  for (const a of ['add a table of contents', 'add a cover page', 'add page numbers', 'put the references on a new page', 'justify the text', 'centre the title']) assert.ok(documentTurns([q, a])[1].restyle, a);
  assert.match(pdfOf('add a table of contents'), /\(Contents\) Tj/);
  assert.equal(pageCount(pdfOf('add a cover page')), pageCount(base) + 1, 'a page of its own for the cover');
  assert.equal(pageCount(pdfOf('put the references on a new page')), pageCount(base) + 1, 'the references begin a page');
  assert.match(pdfOf('justify the text'), /[1-9][\d.]* Tw/, 'words spaced to the line');
  const x = (pdf) => Number(/(-?[\d.]+) -?[\d.]+ Td \(Social Media and Teenagers\)/.exec(pdf)?.[1]);
  assert.ok(x(pdfOf('centre the title')) > x(base) + 40, `centred: ${x(pdfOf('centre the title'))} against ${x(base)}`);
  // A poster's details in a box: its fields in a panel.
  const pq = 'Make a poster for our book club';
  const poster = '---\ntype: poster\n---\n# Book Club\n\n::: fields\n- When: 3 December\n- Where: The library\n:::';
  const boxed = makeDocument('pdf', poster, pq, documentTurns([pq, 'put the details in a box'])[1].theme);
  const rects = (b) => (new TextDecoder('latin1').decode(b).match(/ re\s+f\b/g) ?? []).length;
  assert.equal(rects(boxed.bytes), rects(makeDocument('pdf', poster, pq, documentTurns([pq])[0].theme).bytes) + 1);
});

test('round d33 in the page: a research poster\'s invented author becomes placeholders, it fills an A1 page, a picture added sits in its columns; "Methods" is a flask; "more colourful" in the conversation doesn\'t make the model\'s look a party\'s; a certificate\'s role written as its own item goes with the name, and a signer the person never named is left off (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { iconFor } = await import('../../chat/pictures.js');
  const { lookFor } = await import('../../chat/themes.js');
  const q = 'Make an academic research poster for my honours thesis on microplastics in Sydney Harbour, with introduction, methods, results and conclusion';
  const para = 'Microplastics settle in the harbour and are taken up by what lives there. '.repeat(3);
  const md = `---\ntype: plain\nlook: plain\n---\n# Microplastics in Sydney Harbour\n**Dr. Sarah Chen; University of Sydney**\n\n## Introduction\n${para}\n\n## Methods\n- Samples from four stations\n\n## Results\n${para}\n\n## Conclusion\n${para}`;
  assert.match(makeDocument('pdf', md, q, null, { heard: q }).words, /^\[Your Name\], \[University\]$/m);
  assert.match(makeDocument('pdf', md.replace('Dr. Sarah Chen', 'Mia Tran'), `${q}, by Mia Tran`, null, { heard: `${q}, by Mia Tran` }).words, /Mia Tran/);
  const a1 = makeDocument('pdf', md, q, documentTurns([q, 'make it A1 portrait'])[1].theme, { heard: q });
  const size = Number(/\/F\d+ ([\d.]+) Tf[^]{0,60}\(Microplastics settle/.exec(new TextDecoder('latin1').decode(a1.bytes))?.[1]);
  assert.ok(size > 30, `its words grown to fill A1: ${size}`);
  // A picture added: in the first column, not across the page above them.
  const pic = makeDocument('pdf', md, q, documentTurns([q, 'add a picture of a microscope'])[1].theme, { heard: q });
  const pdf = new TextDecoder('latin1').decode(pic.bytes);
  const intro = /(-?[\d.]+) (-?[\d.]+) Td \(Introduction\)/.exec(pdf), concl = /(-?[\d.]+) (-?[\d.]+) Td \(Conclusion\)/.exec(pdf);
  assert.ok(Number(intro[2]) < Number(concl[2]) && Number(intro[1]) < Number(concl[1]), 'the picture above the introduction in its column');
  assert.equal(iconFor('Methods', 'kitchen', false), 'flask');
  assert.equal(iconFor('Method', 'kitchen', false), 'pot', "a recipe's method");
  assert.equal(lookFor('kitchen', 'Make a poster for my science fair project on paper towels make it more colourful'), 'kitchen');
  const cq = 'Make a certificate of completion for a first aid course for Priya Sharma';
  const cert = '---\ntype: certificate\n---\n# Certificate of Completion\n\n## Priya Sharma\n\nCompleted the First Aid Course.\n\n::: signature\n- Dr. Aris Thorne\n- Chief Instructor, Emergency Response Academy\n:::';
  assert.match(makeDocument('pdf', cert, cq, null, { heard: cq }).words, /—+\s+Chief Instructor\n/);
  assert.doesNotMatch(makeDocument('pdf', cert, cq, null, { heard: cq }).words, /Thorne|Academy/);
  assert.match(makeDocument('pdf', cert, cq).words, /Dr\. Aris Thorne, Chief Instructor/, 'outside the page, the name and role as one line');
});

test('"justify the text" on a Word report justifies its Normal style (the PDF did, Word didn\'t, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Write a report on social media';
  const md = '---\ntype: report\n---\n# Social Media\n\n## Introduction\nWords here.';
  const styles = (t) => new TextDecoder().decode(unzip(makeDocument('docx', md, q, t.theme).bytes).find((f) => f.name === 'word/styles.xml').data);
  assert.match(styles(documentTurns([q, 'make it a word document', 'justify the text']).at(-1)), /styleId="Normal"[^]{0,200}w:jc w:val="both"/);
  assert.doesNotMatch(styles(documentTurns([q, 'make it a word document']).at(-1)), /styleId="Normal"[^]{0,200}w:jc w:val="both"/);
});

test('"number the slides" puts each slide\'s number in the file (the view numbered them, the .pptx didn\'t), the cover left without (2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make a 5-slide presentation on the history of the internet for a first-year class';
  const deck = '---\ntype: slides\n---\n# The Internet\nA history\n\n## ARPANET\n- 1969\n\n## The Web\n- 1991\n';
  const t = documentTurns([q, 'number the slides'])[1];
  assert.ok(t.restyle && t.theme.layout.numbers);
  const slides = unzip(makeDocument('pptx', deck, q, t.theme).bytes).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f.name)).sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true })).map((f) => new TextDecoder().decode(f.data));
  assert.doesNotMatch(slides[0], /Slide Number/, 'not on the cover');
  assert.match(slides[1], /name="Slide Number"[^]*<a:t>2<\/a:t>/);
  assert.match(slides[2], /name="Slide Number"[^]*<a:t>3<\/a:t>/);
  const plainSlides = unzip(makeDocument('pptx', deck, q, documentTurns([q])[0].theme).bytes).filter((f) => /^ppt\/slides\/slide2\.xml$/.test(f.name)).map((f) => new TextDecoder().decode(f.data));
  assert.doesNotMatch(plainSlides[0], /Slide Number/, 'only where asked');
});

test('"make it sage green and cream" is sage green with a cream page (it was sage, then green, the cream lost); "navy and ivory" likewise; "make the names gold" colours the names, not the look; "use a script font for the names" is a font, not new names (a wedding invitation\'s follow-ups, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const { colourAsks } = await import('../../chat/themes.js');
  assert.deepEqual(colourAsks('make it sage green and cream'), { main: ['9CAF88'], parts: { page: 'F5EBD0' }, less: [] });
  assert.deepEqual(colourAsks('navy and ivory please'), { main: ['1F3A5F'], parts: { page: 'FBF6E9' }, less: [] });
  assert.deepEqual(colourAsks('add cream to the menu').main, [], 'cream the food');
  const q = 'Make a wedding invitation for Sam and Alex on 12 April 2027 at Brook Farm';
  const sage = documentTurns([q, 'make it sage green and cream'])[1];
  assert.ok(sage.restyle && sage.theme.main === '9CAF88' && sage.theme.parts.page === 'F5EBD0', JSON.stringify(sage.theme));
  const gold = documentTurns([q, 'make the names gold'])[1];
  assert.ok(gold.restyle && gold.theme.parts.title === 'C9A227' && !gold.theme.main, JSON.stringify(gold.theme));
  const script = documentTurns([q, 'use a script font for the names'])[1];
  assert.ok(script.restyle && script.theme.font === 'script', JSON.stringify(script));
});

test('the worker\'s note for a document (schemaDocNote): references asked for are asked of the model ("a report… with references" came back with none, the 4B, 2026-11-07); a change restated; a part alone', async () => {
  const { schemaDocNote } = await import('../../chat/schema.js');
  const q = 'Write a report on the effects of sleep deprivation on university students, with references';
  const note = schemaDocNote({ kind: 'docx', schema: true, what: null }, q, true);
  assert.match(note, /end with ## References, each an author, year and title you know exactly, else \[source\]\.\)$/);
  assert.doesNotMatch(schemaDocNote({ kind: 'docx', schema: true, what: null }, 'Write a report on sleep', true), /The request asks for references/);
  assert.equal((schemaDocNote({ kind: 'pdf', schema: true, what: 'essay' }, 'Write an essay on sleep with references', true).match(/## References/g) ?? []).length, 1, "the essay's own, not twice");
  assert.match(schemaDocNote({ kind: 'pdf', schema: true, revise: true }, 'add a section on caffeine', true), /^\n\n\(Write the whole document again with this change made: "add a section on caffeine"/);
  assert.match(schemaDocNote({ kind: 'pdf', schema: true, revise: true, part: 'The intro.' }, 'make the introduction shorter', true), /^\n\n\(Rewrite only this part of the document/);
});

test('a Word report\'s view and words show what was asked: its table of contents (the headings, numbered), a page begun anew (a rule), justified text (the view showed none of them, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Write a report on sleep deprivation with references';
  const md = '---\ntype: report\n---\n# Sleep\n\nAn opening.\n\n## Memory\nWords.\n\n## Mood\nWords.\n\n## Conclusion\nWords.';
  const t = documentTurns([q, 'make it a word document', 'add a table of contents', 'justify the text', 'start the conclusion on a new page']).at(-1);
  const d = makeDocument('docx', md, q, t.theme);
  assert.match(d.words, /\*\*Contents\*\*\n\n1\. Memory\n2\. Mood\n3\. Conclusion/);
  assert.match(d.words, /Words\.\n\n---\n\n## Conclusion/);
  assert.match(d.html, /text-align: justify/);
});

test('a trivia night or a quiz is a lightbulb, not the moon of its "Night" (the 4B\'s trivia flyer, 2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  assert.equal(iconFor('Psychology Society Trivia Night', 'modern', false), 'lightbulb');
  assert.equal(iconFor('Pub Quiz', 'modern', false), 'lightbulb');
  assert.equal(iconFor('Movie Night', 'modern', false), 'moon');
});

test('every follow-up the page lays out itself changes the document, asked first, on a document whose model chose its look ("make it dark", "make it elegant", "use a serif font", "remove the pictures"… left it as it was while the page said it had changed, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const ASKS = ['make it dark', 'make it elegant', 'make it calmer', 'use pastel colours', 'make it more colourful', 'use a serif font', 'make it minimal', 'remove the pictures', 'make it less blue', 'make it blue', 'make the title bigger', 'make the text smaller', 'make it landscape', 'add a border', 'make the headings red', 'make it brighter', 'try a different layout'];
  const cases = [
    ['pdf', 'Make a poster for our book club', '---\ntype: poster\nlook: modern\n---\n# Book Club\nMonthly meeting\n\n## What we read\nA novel a month.'],
    ['pdf', 'Write a PDF report on our book club', '---\ntype: report\nlook: modern\n---\n# Book Club\nA report\n\n## Members\nTwenty people.\n\n## Books\nTwelve a year.'],
    ['pptx', 'Make a 3-slide presentation on our book club', '---\ntype: slides\nlook: modern\n---\n# Book Club\nAn overview\n\n## Members\n- Twenty people\n\n## Books\n- Twelve a year'],
    // (A Word report: "make the title bigger" and "make the text smaller" changed nothing in Word.)
    ['docx', 'Write a Word document report on our book club', '---\ntype: report\nlook: modern\n---\n# Book Club\nA report\n\n## Members\nTwenty people.\n\n## Books\nTwelve a year.'],
  ];
  const bad = [];
  for (const [kind, q, md] of cases) {
    const out = (theme) => { const d = makeDocument(kind, md, q, theme); return new TextDecoder('latin1').decode(d.bytes) + (d.html ?? ''); };
    assert.equal(documentTurns([q])[0].kind, kind, q);
    const base = out(documentTurns([q])[0].theme);
    for (const a of ASKS) {
      const t = documentTurns([q, a])[1];
      // (Slides are landscape already.)
      // (Slides are landscape already; only a printed piece has arrangements.)
      if (t?.restyle && out(t.theme) === base && !(kind === 'pptx' && /landscape/.test(a)) && !(/layout/.test(a) && !/poster/.test(md))) bad.push(`${kind} "${a}"`);
    }
  }
  assert.deepEqual(bad, [], `laid out again, unchanged: ${bad.join(', ')}`);
});

test('a document\'s cited sources are counted (citedOf) so the page can say to check them: a year in each, placeholders not counted (the 4B\'s report "with references" made them up, 2026-11-07)', async () => {
  const { citedOf } = await import('../../chat/documents.js');
  const { parseDoc } = await import('../../chat/schema.js');
  const md = '---\ntype: report\n---\n# Sleep\n\n## Findings\nIn 2021 sleep fell.\n\n## References\n\nSmith, J. (2023). *Sleep*. Journal, 15(2).\n\nLee, S. (2021). *Rhythms*. Journal, 9(3).\n\n- [source]\n';
  assert.equal(citedOf(parseDoc(md)), 2);
  assert.equal(makeDocument('pdf', md, 'Write a report with references').sources, 2);
  assert.equal(citedOf(parseDoc('---\ntype: report\n---\n# Sleep\n\n## Findings\nIn 2021 sleep fell.')), 0, 'none without a references section');
});

test('a weekday written beside a full date is the calendar\'s ("Sunday, 12 April 2027" on the 4B\'s wedding invitation was a Monday); "::: RSVP" is headed RSVP, not "Rsvp"; a wedding\'s emblem is a heart (2026-11-07)', async () => {
  const { iconFor } = await import('../../chat/pictures.js');
  const md = '---\ntype: invitation\nlook: elegant\n---\n# Sam & Alex\nSaturday, April 12th, 2027\n\n::: fields\n- Date: Sunday, 12 April 2027\n:::\n\n- Rehearsal on Friday, 9 April 2027\n\n::: RSVP\nReply by Monday 1 March 2027.\n:::';
  const d = makeDocument('pdf', md, 'Make a wedding invitation for Sam and Alex on 12 April 2027 at Brook Farm');
  assert.match(d.words, /^Monday, April 12th, 2027$/m);
  assert.match(d.words, /Date:\*\* Monday, 12 April 2027/);
  assert.match(d.words, /Rehearsal on Friday, 9 April 2027/, 'a right one kept');
  assert.match(d.words, /Reply by Monday 1 March 2027/);
  assert.match(new TextDecoder('latin1').decode(d.bytes), /\(RSVP\) Tj/);
  assert.equal(iconFor('An elegant couple in white wedding attire on a lawn', 'elegant', false), 'heart');
});

test('"make the masthead bigger" on a newsletter is its title bigger, the page\'s (it went to the model, 2026-11-07); "make my name bigger" on a CV enlarges the name', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const m = documentTurns(['Make a newsletter for our netball club, spring edition', 'make the masthead bigger'])[1];
  assert.ok(m.restyle && m.theme.layout.titleSize === 'big');
  const q = 'Make a CV for a graduate nurse';
  const md = "---\ntype: cv\nlook: modern\n---\n# Priya Patel\nGraduate Registered Nurse\n\n## Experience\n- Clinical placement, 2025";
  const size = (t) => Number(/\/F\d+ ([\d.]+) Tf[^]{0,60}\(Priya Patel\)/.exec(new TextDecoder('latin1').decode(makeDocument('pdf', md, q, t, { heard: q }).bytes))?.[1]);
  assert.ok(size(documentTurns([q, 'make my name bigger'])[1].theme) > size(documentTurns([q])[0].theme) * 1.2);
});

test('a title that names books gives the picture its book before the description\'s words (a book club\'s library "with a warm glow from a lamp" drew a torch, 2026-11-07); a title only learning something doesn\'t', async () => {
  const { pictureIcon } = await import('../../chat/pictures.js');
  assert.equal(pictureIcon('A vintage-style illustration of a cozy library interior with a warm glow from a lamp', 'Book Club December Meeting'), 'book');
  assert.equal(pictureIcon('a surfer riding a wave', 'Learn to Surf'), 'wave');
});

test('"put a unicorn picture at the top" is a picture of one where pictures go, not a section called "a unicorn picture" (2026-11-07); "put the rules section at the top" is still a section', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = "Make a birthday invitation for Mia's 7th, unicorn theme";
  const t = documentTurns([q, 'put a unicorn picture at the top'])[1];
  assert.ok(t.restyle && t.theme.layout.picture === 'unicorn' && t.theme.layout.icon === 'top' && !t.theme.layout.drop, JSON.stringify(t.theme.layout));
  assert.equal(documentTurns([q, 'put the rules section at the top'])[1].theme.layout.drop[0].at, 'rules');
});

test('"dark blue" is a colour, not the dark look ("put the title slide in dark blue" made the deck dark, 2026-11-07); "make it dark" still is', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make a 6-slide presentation on climate change for my geography class';
  for (const a of ['put the title slide in dark blue', 'make it dark blue', 'make it dark green and white']) assert.ok(!documentTurns([q, a])[1].theme.dark, a);
  for (const a of ['make it dark', 'make it darker', 'use a dark theme', 'show it in dark']) assert.ok(documentTurns([q, a])[1].theme.dark, a);
});

test('"add a gold seal" on a certificate is an emblem in gold, and "make the border thicker" or "thinner" weighs its border, the page\'s (both went to the model, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make a certificate of achievement for Liam for winning the spelling bee';
  const md = '---\ntype: certificate\nlook: elegant\n---\n# Certificate of Achievement\nPresented to\n\n## Liam\n\nFor winning the school spelling bee.';
  const seal = documentTurns([q, 'add a gold seal'])[1];
  assert.ok(seal.restyle && seal.theme.layout.picture === 'seal' && seal.theme.parts.icons === 'C9A227');
  const pdf = (t) => new TextDecoder('latin1').decode(makeDocument('pdf', md, q, t.theme).bytes);
  assert.match(pdf(seal), /0\.788 0\.635 0\.153 rg/, 'the emblem gold');
  for (const [a, w] of [['make the border thicker', 'thick'], ['make the border thinner', 'thin']]) assert.equal(documentTurns([q, a])[1].theme.layout.frame, w, a);
  const width = (t) => Math.max(...[...pdf(t).matchAll(/([\d.]+) w\b/g)].map((m) => Number(m[1])));
  assert.ok(width(documentTurns([q, 'make the border thicker'])[1]) > width(documentTurns([q])[0]), 'a heavier line');
});

test('"make it fancier", "posher", "classier", "more glamorous" are the elegant look, the page\'s ("can you make it fancier" went to the model, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = "Make a poster for our school's science week";
  for (const a of ['can you make it fancier', 'make it posher', 'make it more glamorous', 'make it classier']) {
    const t = documentTurns([q, a])[1];
    assert.ok(t.restyle && t.theme.name === 'elegant' && t.theme.named, a);
  }
});

test('a weekday the person gave that its date isn\'t ("Saturday 14 March 2027", a Sunday) is kept as they wrote it and the clash said (the page corrected their own words, 2026-11-07); the model\'s own wrong weekday is still put right', async () => {
  const q = "Make a birthday invitation for Mia's 7th, Saturday 14 March 2027 at 2pm";
  const md = '---\ntype: invitation\n---\n# Mia\n\n::: fields\n- Date: Saturday 14 March 2027\n:::\n\nReply by Sunday 8 March 2027.';
  const d = makeDocument('pdf', md, q, null, { heard: q });
  assert.match(d.words, /Date:\*\* Saturday 14 March 2027/);
  assert.equal(d.dateClash, '14 March 2027 is a Sunday, not a Saturday: say which you meant.');
  assert.match(d.words, /Reply by Monday 8 March 2027/, "the model's own put right");
});

test('a slide named in a follow-up ("the title slide", "slide 2") on a document that isn\'t slides doesn\'t turn it into slides (a Word newsletter became a deck, 2026-11-07); "make it into slides" still does', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make a newsletter for our netball club, spring edition';
  assert.equal(documentTurns([q, 'put the title slide in dark blue'])[1].kind, 'docx');
  assert.equal(documentTurns([q, 'make slide 2 blue'])[1].kind, 'docx');
  assert.equal(documentTurns([q, 'make it into slides'])[1].kind, 'pptx');
  assert.equal(documentTurns([q, 'turn it into a presentation'])[1].kind, 'pptx');
});

test('"make the prices bigger" on a menu sets its prices larger, the page\'s (it went to the model, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = "Make a menu for our school's cake stall";
  const md = '---\ntype: menu\nlook: kitchen\n---\n# Cake Stall\n\n## Cakes\n- **Lemon Slice** - Tangy and sweet $2.50\n- **Brownie** - Rich chocolate $3.00\n';
  const t = documentTurns([q, 'make the prices bigger'])[1];
  assert.ok(t.restyle && t.theme.layout.stress === 'price');
  const size = (theme) => Number(/\/F\d+ ([\d.]+) Tf[^]{0,60}\(\$2\.50\)/.exec(new TextDecoder('latin1').decode(makeDocument('pdf', md, q, theme).bytes))?.[1]);
  assert.ok(size(t.theme) > size(documentTurns([q])[0].theme), `${size(t.theme)} against ${size(documentTurns([q])[0].theme)}`);
});

test('"put the date under the title" puts the details at the top, under it; the title stays (it went to the bottom with them, 2026-11-07)', async () => {
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make an agenda for our team meeting on Monday at 10am';
  assert.deepEqual(documentTurns([q, 'put the date under the title'])[1].theme.layout, { details: 'top' });
  assert.deepEqual(documentTurns([q, 'move the title to the bottom'])[1].theme.layout, { title: 'bottom' });
  assert.deepEqual(documentTurns([q, 'move the date to the bottom'])[1].theme.layout, { details: 'bottom' });
});

test('the documents\' own fonts: both parse (widths for the Windows-1252 codes), a PDF embeds one only where it uses it, an elegant invitation\'s names are in the script and its headings in the display serif, and before they load Times stands in (2026-11-07, the user: "do 1 and 2")', async () => {
  const { EMBEDDED, FACES, widthOf } = await import('../../chat/pdf-kit.js');
  for (const id of ['F11', 'F12']) {
    const f = EMBEDDED[id];
    assert.ok(f && f.widths.length === 224 && f.widths['A'.charCodeAt(0) - 32] > 300 && f.widths[233 - 32] > 0 && f.ascent > 500, id);
  }
  assert.ok(widthOf('Sam & Alex', 40, 'F11') > 100 && widthOf('Sam & Alex', 40, 'F12') > 50);
  const invite = latin(makeDocument('pdf', '---\ntype: invitation\nlook: elegant\n---\n# Sam & Alex\nrequest the pleasure of your company\n\n## The Day\nA garden wedding.', 'Make a wedding invitation for Sam and Alex').bytes);
  assert.ok(/\/BaseFont \/GreatVibes-Regular/.test(invite) && /\/BaseFont \/DMSerifDisplay-Regular/.test(invite) && (invite.match(/\/FontFile2/g) ?? []).length === 2, 'both embedded');
  assert.ok(/\/F12 [\d.]+ Tf[^]{0,80}\(Sam & Alex\) Tj/.test(invite), 'the names in the script');
  assert.ok(/\/F11 [\d.]+ Tf[^]{0,80}\(The Day\) Tj/.test(invite), 'a heading in the display serif');
  const report = latin(makeDocument('pdf', '---\ntype: report\nlook: modern\n---\n# Sales\n\nUp.', 'Write a sales report').bytes);
  assert.ok(!/FontFile2/.test(report), 'none embedded where none is used');
  assert.ok(report.length < 20000, `small without them (${report.length})`);
  // Not loaded (yet): Times in their place.
  const kept = { F11: EMBEDDED.F11, F12: EMBEDDED.F12 };
  delete EMBEDDED.F11; delete EMBEDDED.F12;
  try {
    assert.deepEqual(FACES.display, { r: 'F6', b: 'F6', i: 'F9', bi: 'F9' });
    const bare = latin(makeDocument('pdf', '---\ntype: invitation\nlook: elegant\n---\n# Sam & Alex\nrequest the pleasure of your company', 'Make a wedding invitation').bytes);
    assert.ok(!/F11|F12|FontFile2/.test(bare), 'Times in their place');
  } finally { Object.assign(EMBEDDED, kept); }
  // "Use a sans serif font" on it: no script.
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Make a wedding invitation for Sam and Alex';
  const sans = latin(makeDocument('pdf', '---\ntype: invitation\nlook: elegant\n---\n# Sam & Alex\nrequest the pleasure of your company', q, documentTurns([q, 'use a sans serif font'])[1].theme).bytes);
  assert.ok(!/\/F12 /.test(sans), 'no script where sans was asked for');
});

test('a Word file in a look with the documents\' own fonts embeds them (obfuscated with their key, as Word does), and one without names none', async () => {
  const { DOC_FONTS, obfuscated } = await import('../../chat/doc-fonts.js');
  const { EMBEDDED } = await import('../../chat/pdf-kit.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const q = 'Write a Word document invitation to our gala dinner';
  const files = unzip(makeDocument('docx', '---\ntype: invitation\nlook: elegant\n---\n# The Winter Gala\nAn evening of music\n\n## Details\nDinner at seven.', q, documentTurns([q])[0].theme).bytes);
  const text = (n) => new TextDecoder().decode(files.find((f) => f.name === n)?.data ?? new Uint8Array());
  assert.match(text('word/fontTable.xml'), /<w:font w:name="DM Serif Display">[^]*<w:embedRegular r:id="rIdF1" w:fontKey="\{5B0C6D1E/);
  assert.match(text('word/settings.xml'), /<w:embedTrueTypeFonts\/>/);
  assert.match(text('[Content_Types].xml'), /Extension="odttf"/);
  assert.match(text('word/_rels/document.xml.rels'), /relationships\/fontTable" Target="fontTable.xml"/);
  const font = files.find((f) => f.name === 'word/fonts/font1.odttf').data;
  assert.ok(obfuscated(font, DOC_FONTS.display.key).every((b, i) => b === EMBEDDED.F11.bytes[i]), 'the font, once un-obfuscated');
  const report = unzip(makeDocument('docx', '---\ntype: report\nlook: modern\n---\n# Sales\n\nUp.', 'Write a sales report').bytes);
  assert.ok(!report.some((f) => /fontTable|odttf/.test(f.name)), 'none where none is used');
});

test('a printed piece has one of three arrangements, by its title (the user: "two or three layouts a kind", every poster was a band, an emblem and a table): centred, side (its title on a panel down the left, the rest beside it) or bold (a large title to the left, a bar down the edge, its subject in a ring); a follow-up picks another, and it holds (2026-11-07)', async () => {
  const { arrangementOf, arrangementAfter, parseDoc, ARRANGEMENTS } = await import('../../chat/schema.js');
  const { documentTurns } = await import('../../chat/documents.js');
  const doc = (title, type = 'flyer', extra = '') => parseDoc(`---\ntype: ${type}\nlook: modern\n${extra}---\n# ${title}\nA line\n\nWords.`);
  const seen = new Set(['Trivia Night', 'Plant Swap', 'Jazz at the Blue Room', 'Bake Sale', 'Open Day', 'Car Boot Sale', 'Quiz Night', 'Summer Fete'].map((x) => arrangementOf(doc(x))));
  assert.deepEqual([...seen].sort(), [...ARRANGEMENTS].sort(), 'all three in use');
  assert.equal(arrangementOf(doc('Trivia Night')), arrangementOf(doc('Trivia Night')), 'the same title the same');
  assert.equal(arrangementOf(doc('Sales Report', 'report')), 'centred', 'a report is not a piece');
  assert.equal(arrangementOf(doc('Liam', 'business card')), 'centred');
  assert.equal(arrangementOf(doc('Trivia Night', 'flyer', 'arrange: side\n')), 'side', 'asked');
  assert.notEqual(arrangementOf(doc('Trivia Night', 'flyer', 'arrange: side\n'), 419, 595), 'side', 'no side panel on a page as small as A5');
  assert.notEqual(arrangementAfter(doc('Trivia Night'), 1), arrangementOf(doc('Trivia Night')));
  // Drawn: side's panel down the left with the title on it and the words beside it; bold's title at the left, the ring.
  const md = (a) => `---\ntype: flyer\nlook: modern\narrange: ${a}\n---\n# Psychology Society Trivia Night\nTest your brain\n\nChallenge your friends.\n\n::: picture | students at a quiz\n:::\n\n::: fields\n- When: Thursday 7pm\n- Where: The Bar\n:::`;
  const pdf = (a) => latin(makeDocument('pdf', md(a), 'Make a flyer for a trivia night').bytes);
  const x = (p, w) => Number(new RegExp(`(-?[\\d.]+) -?[\\d.]+ Td \\(${w}`).exec(p)?.[1]);
  const side = pdf('side');
  assert.match(side, /0 0 238\.11 841\.89 re f|0\.00 0\.00 238\.11 841\.89 re/, 'a panel 40% of A4 down the left');
  assert.ok(x(side, 'Psychology') < 238 && x(side, 'Challenge') > 238, `title on the panel, words beside it: ${x(side, 'Psychology')}, ${x(side, 'Challenge')}`);
  const bold = pdf('bold');
  assert.ok(x(bold, 'Psychology') < 80 && x(bold, 'Challenge') < 80, 'to the left');
  // Follow-ups: another, and another, held through a colour; the original back.
  const q = "Make a flyer for the Psychology Society's trivia night";
  const ts = documentTurns([q, 'try a different layout', 'make it red', 'try another layout', 'go back to the original layout']);
  assert.deepEqual(ts.slice(1).map((t) => t.theme.layout.arrange), ['next1', 'next1', 'next2', 'own']);
  assert.equal(documentTurns([q, 'put the title on the side'])[1].theme.layout.arrange, 'side');
  assert.equal(documentTurns([q, 'make it look like a magazine cover'])[1].theme.layout.arrange, 'bold');
  assert.equal(documentTurns([q, 'use a centred layout'])[1].theme.layout.arrange, 'centred');
});

test('a title naming a wedding gives its picture the heart before the description\'s words ("a sunlit garden path" drew a leaf on the 4B\'s invitation, 2026-11-07); a title only caring doesn\'t', async () => {
  const { pictureIcon } = await import('../../chat/pictures.js');
  assert.equal(pictureIcon('A soft-focus image of a sunlit garden path winding toward a white gazebo', 'Priya and Tom Invite You to Their Wedding'), 'heart');
  assert.equal(pictureIcon('a garden in bloom', 'Thank You for Your Care'), 'leaf');
});

test('a document written afresh for a change to its words keeps the look of the one it replaces (the 0.8B\'s bake sale flyer came back in the kitchen look, 2026-11-08)', async () => {
  const { withStyleOf } = await import('../../chat/schema.js');
  const was = '---\ntype: flyer\nlook: party\ncolours: purple, pink\n---\n# Oakwood Primary Bake Sale\nJoin us\n\n::: fields\n- When: Saturday 22 November\n:::';
  const now = '---\ntype: flyer\nlook: kitchen\n---\n# Oakwood Primary Bake Sale\nA day to taste and give\n\nThere will be a raffle too.';
  const kept = withStyleOf(now, was);
  assert.ok(kept.startsWith('---\ntype: flyer\nlook: party\ncolours: purple, pink\n---\n# Oakwood Primary Bake Sale\nA day to taste and give'), kept);
  assert.ok(kept.includes('There will be a raffle too.'));
  const doc = parseDoc(kept);
  assert.equal(doc.meta.look, 'party');
  // Its own type and title stay its own; a document before with no look gives none; not a document: as it is.
  assert.match(withStyleOf('---\ntype: poster\nlook: ocean\n---\n# New', was), /type: poster/);
  assert.equal(withStyleOf(now, '# Plain\n\nwords'), now);
  assert.equal(withStyleOf('Sure! Here it is.', was), 'Sure! Here it is.');
});

test('a change to a document is asked of the documents package as a new request: the first request, each change as something it must also have (7 of 9 changes made in the real page, 4 as paragraphs after it)', async () => {
  const { freshRequest } = await import('../../chat/schema.js');
  assert.equal(freshRequest(['Make a flyer for a bake sale on Saturday 22 November', 'can you add that there will be a raffle too']),
    'Make a flyer for a bake sale on Saturday 22 November. It must also include: there will be a raffle too.');
  assert.equal(freshRequest(['Write a newsletter for our running club!', 'add a short section about the Christmas party on 19 December.', 'Could you please also mention the new kit']),
    'Write a newsletter for our running club. It must also include: a short section about the Christmas party on 19 December; the new kit.');
  // A change that isn't an addition goes as it was said.
  assert.match(freshRequest(['An invitation for Sam and Priya', 'change the time to 3pm']), /include: change the time to 3pm\.$/);
});
