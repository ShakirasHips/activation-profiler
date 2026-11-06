import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FORMS, forcer, formNote, formOf, frontMatter } from '../../chat/forms.js';
import { formPdf, invoiceSums } from '../../chat/layouts.js';
import { documentTurn, makeDocument } from '../../chat/documents.js';
import { unzip } from '../../chat/zip.js';

test('frontMatter reads a header however a small model writes it', () => {
  const fm = frontMatter('---\ntype: invitation\nnames: Jayden & Conchita\nDate: "Saturday 14 June"\nrsvp:\n---\nrequest the pleasure of your company');
  assert.deepEqual(fm.fields, { type: 'invitation', names: 'Jayden & Conchita', date: 'Saturday 14 June', rsvp: '' });
  assert.equal(fm.body, 'request the pleasure of your company');
  // In a code fence; with its closing --- missing; keys with spaces.
  assert.equal(frontMatter('```yaml\n---\ntype: card\ngreeting: Hi\n---\n```\nHello').fields.greeting, 'Hi');
  const open = frontMatter('---\ntype: card\nPresented by: Tom\n\nDear Grandma,');
  assert.equal(open.fields.presented_by, 'Tom');
  assert.equal(open.body, 'Dear Grandma,');
  assert.equal(frontMatter('# Just a heading\n\ntext'), null);
});

test('formOf: the form a request asks for; the note gives the model the header to fill', () => {
  const cases = { 'Christmas card for my grandma': 'card', 'Create me some wedding invitations': 'invitation', 'Write me a CV for a nurse': 'cv', 'Make an invoice for 10 hours of web design': 'invoice',
    'Design a menu for an Italian dinner': 'menu', 'make a recipe card for lasagne': 'recipe', 'make a flyer for my bake sale': 'flyer', 'Make a certificate for employee of the month': 'certificate',
    'Write a letter to my landlord': 'letter', 'Make an itinerary for Bali': 'itinerary', 'Make an agenda for our meeting': 'agenda', 'Write a report on remote work': null, 'a newsletter for the club': null,
    'make a meal plan for the week': 'planner', 'make a chore chart for the kids': 'planner', 'Create a revision timetable': 'planner', 'make business cards for my plumbing business': 'businesscard' };
  for (const [q, f] of Object.entries(cases)) assert.equal(formOf(q, 'pdf'), f, q);
  assert.equal(formOf('Write me a CV', 'xlsx'), null);
  // An example of the form, its header filled (a blank one the 0.8B wrote back as it was), then the one asked for.
  const note = formNote('cv', 'docx');
  assert.match(note, /For example, a CV for a junior web developer:\n---\ntype: cv\nname: Leo Grant\ntitle: Junior Web Developer\n/);
  assert.match(note, /Fill each field from the request above, not from this example/);
  assert.match(note, /turned into a Word document/);
  assert.match(formNote('card', 'pdf', true), /^\n\n\(Write the whole card again with this change\./);
  for (const name of Object.keys(FORMS)) {
    assert.ok(formNote(name, 'pdf').length < 1600, name);
    // Each example is its own form, and every key of the form is in it.
    const head = /\n---\n([\s\S]*?)\n---\n/.exec(formNote(name, 'pdf'))[1];
    assert.equal(head.split('\n')[0], `type: ${name}`);
    for (const [k] of FORMS[name].fields) assert.match(head, new RegExp(`^${k}:`, 'm'), `${name}: ${k}`);
  }
});

test('an invoice adds up its own lines, exactly, whatever the table calls its columns', () => {
  const s = invoiceSums({ tax: '20%', currency: '£' }, '| Item | Hours | Rate |\n| --- | --- | --- |\n| Design | 10 | £50 |\n| Photos | 3 | 120.10 |\n| Total | | 999 |');
  assert.deepEqual(s.items.map((i) => [i.what, i.qty, i.price, i.amount]), [['Design', 10, 50, 50000], ['Photos', 3, 120.1, 36030]]);
  assert.deepEqual([s.subtotal, s.rate, s.tax, s.total, s.currency], [86030, 20, 17206, 103236, '£']);
  assert.equal(invoiceSums({}, '| Description | Amount |\n| --- | --- |\n| Consulting | $1,200 |').total, 120000);
});

const SAMPLE = {
  card: '---\ntype: card\noccasion: christmas\ngreeting: Merry Christmas, Grandma!\n---\nDear Grandma,\n\nLove you lots.\n\nJayden',
  invitation: '---\ntype: invitation\nevent: wedding\nnames: Jayden & Conchita\ndate: Saturday 14 June 2027\ntime: 3pm\nplace: The Boathouse\nrsvp: by 1 May\n---\nrequest the pleasure of your company',
  cv: '---\ntype: cv\nname: Amelia Clarke\ntitle: Nurse\nemail: a@example.com\n---\n## Profile\nCaring nurse.\n\n## Experience\n### Staff Nurse — Southmead\n2019 – 2022 · Bristol\n- Cared for patients\n\n## Skills\n- Wound care',
  invoice: '---\ntype: invoice\nfrom: Bright Pixel\nto: Green Leaf\nnumber: 42\ntax: 20\n---\n| Description | Qty | Price |\n| --- | --- | --- |\n| Design | 10 | 50 |',
  menu: '---\ntype: menu\ntitle: Dinner\n---\n## Mains\n**Lasagne** — beef ragù (£12)',
  recipe: '---\ntype: recipe\ntitle: Lasagne\nserves: 6\n---\n## Ingredients\n- Mince\n\n## Method\n1. Cook it.',
  flyer: '---\ntype: flyer\nheadline: Bake Sale\ndate: Saturday\naction: Come along\n---\n- Cakes',
  certificate: '---\ntype: certificate\ntitle: Certificate of Achievement\nrecipient: Priya\ndate: today\n---',
  letter: '---\ntype: letter\nfrom_name: Sam\nto_name: Mr Patel\nsubject: Deposit\n---\nDear Mr Patel,\n\nPlease return it.\n\nYours sincerely,\nSam',
  itinerary: '---\ntype: itinerary\ntitle: Bali\n---\n## Day 1 — Arrival\n- 14:00 Land',
  agenda: '---\ntype: agenda\ntitle: Launch\ntime: 10:00\n---\n1. Welcome — Priya — 5 minutes\n2. Design — Tom — 15 minutes',
  planner: '---\ntype: planner\ntitle: Chores\n---\n| Job | Mon | Tue |\n| --- | --- | --- |\n| Bins | [ ] | [x] Max |',
  businesscard: '---\ntype: businesscard\nname: Dan Reid\ntitle: Plumber\nphone: 07700 900333\n---',
};

test('every form lays out as a well-formed PDF (the right page size, its parts drawn, sums and times worked out)', () => {
  for (const [form, md] of Object.entries(SAMPLE)) {
    const fm = frontMatter(md);
    const bytes = formPdf(form, fm.fields, fm.body, { name: 'modern' }, form);
    const text = new TextDecoder('latin1').decode(bytes);
    assert.ok(text.startsWith('%PDF-1.4'), form);
    const start = Number(/startxref\n(\d+)\n%%EOF/.exec(text)[1]);
    const offsets = [...text.slice(start).matchAll(/(\d{10}) 00000 n/g)].map((m) => Number(m[1]));
    offsets.forEach((o, i) => assert.equal(text.slice(o, o + `${i + 1} 0 obj`.length), `${i + 1} 0 obj`, form));
    assert.doesNotMatch(text, /NaN|undefined/, form);
  }
  const page = (form) => /\/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]/.exec(new TextDecoder('latin1').decode(formPdf(form, frontMatter(SAMPLE[form]).fields, frontMatter(SAMPLE[form]).body, null, form))).slice(1).map(Number);
  assert.deepEqual(page('card'), [419.53, 595.28]);
  assert.deepEqual(page('certificate'), [841.89, 595.28]);
  assert.deepEqual(page('cv'), [595.28, 841.89]);
  // A card is two pages: its front and its inside.
  assert.match(new TextDecoder('latin1').decode(formPdf('card', frontMatter(SAMPLE.card).fields, frontMatter(SAMPLE.card).body, { name: 'festive' })), /\/Count 2/);
  const inv = new TextDecoder('latin1').decode(formPdf('invoice', frontMatter(SAMPLE.invoice).fields, frontMatter(SAMPLE.invoice).body, null));
  assert.match(inv, /\(\\243600\.00\) Tj/); // £600.00: 10 × 50 and 20% on it
  const ag = new TextDecoder('latin1').decode(formPdf('agenda', frontMatter(SAMPLE.agenda).fields, frontMatter(SAMPLE.agenda).body, null));
  assert.match(ag, /\(10:05\) Tj/);
  assert.match(ag, /\(20 minutes, ending at 10:20\) Tj/);
});

test('a reply with a header becomes its form\'s file, named from its fields; Word gets its fields set out', () => {
  const turn = documentTurn('Create me some wedding invitations for Jayden & Conchita');
  const d = makeDocument(turn.kind, SAMPLE.invitation, turn.about, turn.theme);
  assert.deepEqual([d.name, d.mime, d.form], ['jayden-conchita-wedding-invitation.pdf', 'application/pdf', 'invitation']);
  const cv = makeDocument('docx', SAMPLE.cv, 'Write me a CV', { name: 'modern' });
  assert.equal(cv.name, 'amelia-clarke-cv.docx');
  const doc = new TextDecoder().decode(unzip(cv.bytes).find((e) => e.name === 'word/document.xml').data);
  assert.match(doc, /Amelia Clarke/);
  assert.match(doc, /a@example\.com/);
  assert.match(doc, /Staff Nurse/);
  const invoice = makeDocument('docx', SAMPLE.invoice, 'an invoice', null);
  assert.match(new TextDecoder().decode(unzip(invoice.bytes).find((e) => e.name === 'word/document.xml').data), /£600\.00/);
  // No header: the reply's Markdown as before.
  assert.equal(makeDocument('pdf', '# Hi\n\nThere', 'make a pdf').form, undefined);
});

test('the forcer writes the header\'s keys for the model, in order, and asks for a value after each', () => {
  const f = forcer('invitation');
  let text = '';
  const values = ['wedding', 'Jayden & Conchita', '', 'Saturday', '3pm', 'The Boathouse', '', 'by 1 May', ''];
  let i = 0;
  for (let step = 0; step < 40 && !text.endsWith('---\n'); step++) {
    const s = f(text);
    if (s) { text += s; continue; }
    assert.equal(f.noBreak(text), text.endsWith(':'));
    text += ` ${values[i++]}\n`;
  }
  assert.equal(text, '---\ntype: invitation\nevent: wedding\nnames: Jayden & Conchita\nheadline: \ndate: Saturday\ntime: 3pm\nplace: The Boathouse\naddress: \nrsvp: by 1 May\ndress: \n---\n');
  assert.equal(f('---\n...body'), null);
  assert.equal(forcer('nothing'), null);
});
