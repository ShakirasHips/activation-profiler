// The documents package's pilot (2026-11-06; the user: "sure go ahead with that" — a document API — "Come up and test
// and design as many ideas as you can"): requests for each form (front-end/chat/forms.js), with the chat's own note
// after them, as the worker sends them; the teacher's answers kept where they are the form asked for; and the
// package's answers scored and drawn. Three jobs:
//
//   node scripts/docs_data.mjs requests <out folder>          train.jsonl and eval.jsonl (a tenth of each form held out)
//   node scripts/docs_data.mjs filter <answers.jsonl> <kept.jsonl>   the teacher's answers that are the form asked for
//   node scripts/docs_data.mjs score <name=answers.jsonl> ... [--sheet <out.png>]
//       how many answers have the header, the right type, their fields filled, the example not copied, and lay out;
//       with --sheet, each answer's first page side by side (pdftoppm and ImageMagick's montage)
import { mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { FORMS, formNote, frontMatter } from '../front-end/chat/forms.js';
import { documentTurn } from '../front-end/chat/documents.js';
import { formPdf } from '../front-end/chat/layouts.js';

const [cmd, ...args] = process.argv.slice(2);
let seed = 23;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const pick = (a) => a[Math.floor(rnd() * a.length)];

const ASKS = {
  card: () => pick(['{o} card for {r}', 'Make a {o} card for {r}', 'Can you do a {o} card for {r}?', 'Write a {o} card to {r}', 'I need a {o} card for {r}', 'Create a {o} card for {r} from {f}'])
    .replace('{o}', pick(['Christmas', 'birthday', 'thank-you', 'wedding', 'anniversary', 'get well', 'sympathy', 'congratulations', 'new baby', 'graduation', 'retirement', "Mother's Day", "Father's Day", "Valentine's", 'Easter', 'leaving']))
    .replace('{r}', pick(['my grandma', 'my mum', 'my dad', 'my brother Tom', 'my best friend Sarah', 'my teacher Mrs Hill', 'my neighbour', 'my boss', 'my nan', 'my wife', 'my husband', 'my son Max', 'my daughter Lily', 'our postman', 'a colleague who is leaving', 'my aunt Jo']))
    .replace('{f}', pick(['me', 'all of us', 'the kids', 'Jayden'])),
  invitation: () => pick(['Create invitations for {e}', 'Make an invitation to {e}', 'I need invites for {e}', 'Write an invitation for {e}', 'Create me some invitations for {e}'])
    .replace('{e}', pick(['the wedding of Jayden & Conchita', "Ruth's 40th birthday party", 'a baby shower for Emma', 'a dinner party at ours', 'our engagement party', 'the office Christmas party', 'a garden barbecue', 'the christening of baby Noah', "Dave's retirement party", 'our housewarming', 'a graduation party for Aisha', "my son Max's 7th birthday", 'a book launch', 'a summer wedding in Tuscany']) + pick(['', '', ' on Saturday 14 June', ' next Friday at 7pm at our house', ' on 3 May at the village hall', ' at The Old Boathouse'])),
  cv: () => pick(['Write me a CV for {x}', 'Make a CV for {x}', 'I need a resume for {x}', 'Create a CV for {x}'])
    .replace('{x}', pick(['a nurse with 5 years of experience', 'a junior software developer', 'a primary school teacher', 'a chef', 'a retail assistant', 'a marketing graduate', 'an electrician', 'a project manager with 10 years in construction', 'a receptionist', 'a data analyst', 'a care worker', 'a barista looking for a first job', 'a mechanic', 'an accountant', 'a graphic designer', 'a warehouse operative', 'a social media manager', 'a dental nurse', 'a student applying for a summer job', 'a delivery driver'])),
  invoice: () => pick(['Make an invoice for {s} for {c}', 'Create an invoice to {c} for {s}', 'Invoice {c} for {s}, with 20% VAT', 'I need an invoice for {c}: {s}'])
    .replace('{s}', pick(['10 hours of web design at £50 an hour', 'a wedding photography package at £1,200', '3 days of decorating at £180 a day', 'a logo design for £300', '5 dog walks at £12 each', '8 tutoring lessons at £30', 'garden clearance for £250 and £40 skip hire', '2 hours of plumbing at £60 plus £35 of parts', '4 blog posts at $150 each', '6 cleaning visits at £45']))
    .replace('{c}', pick(['Green Leaf Bakery', 'Mr and Mrs Patel', 'Acme Ltd', 'Sunrise Café', 'Dr Okafor', 'Bright Futures School'])),
  menu: () => pick(['Design a menu for {x}', 'Make a menu for {x}', 'Create a menu card for {x}'])
    .replace('{x}', pick(['an Italian dinner party', 'a wedding breakfast', 'Christmas dinner', 'a vegan brunch', 'a summer barbecue', 'a Thai street food night', "a kids' birthday party", 'a three-course French dinner', 'an afternoon tea', "a café's breakfast menu with prices", "a pub's Sunday roast menu with prices", 'a tapas evening', 'a curry night', 'a Burns Night supper'])),
  recipe: () => pick(['make a recipe card for {d}', 'Write a recipe for {d}', 'Recipe card for {d} please', 'I need a recipe card for {d} for 4 people'])
    .replace('{d}', pick(['lasagne', 'banana bread', 'chicken curry', 'pancakes', 'chocolate brownies', 'vegetable soup', "shepherd's pie", 'Victoria sponge', 'spaghetti carbonara', 'fish tacos', 'falafel', 'beef chilli', 'scones', 'apple crumble', 'pad thai', 'mushroom risotto', 'lemon drizzle cake', 'roast chicken', 'hummus', 'flapjacks', 'minestrone', 'tiramisu', 'quiche lorraine', 'Thai green curry', 'cottage pie', 'chocolate chip cookies'])),
  flyer: () => pick(['make a flyer for {x}', 'Make a poster for {x}', 'Create a sign for {x}', 'I need a leaflet for {x}'])
    .replace('{x}', pick(['our school bake sale on Saturday', 'a lost dog called Max', 'my dog walking business', 'a yoga class on Tuesday evenings', 'a car boot sale', 'a charity fun run', 'a garage sale', 'a new café opening', 'a piano teacher taking new students', 'a community litter pick', 'a quiz night at the Red Lion', 'a band playing at the village hall', 'a missing cat called Biscuit', 'a summer fair', 'a babysitting service', "a gym's January offer", 'a book swap at the library', 'a gardening service'])),
  certificate: () => pick(['Make a certificate for {x}', 'Create a certificate of achievement for {x}', 'I need a certificate for {x}'])
    .replace('{x}', pick(['Priya, employee of the month', 'Ella for swimming 25 metres', 'completing a first aid course', 'the best pumpkin in the village show', 'Tom for 10 years of service', 'a child who finished the summer reading challenge', 'the winner of our office bake off', 'volunteer of the year', 'completing a coding bootcamp', 'perfect attendance this term', 'our quiz night champions', 'Sam passing his driving test'])),
  letter: () => pick(['Write a letter to {x}', 'Draft a letter to {x}', 'I need a formal letter to {x}'])
    .replace('{x}', pick(['my landlord asking for my deposit back', 'my employer resigning from my job', 'the council about a broken street light', 'my bank disputing a charge', 'my school asking for term-time leave', 'a company complaining about a late delivery', 'my neighbour about their noisy dog', 'a hiring manager as a cover letter for a marketing job', 'my GP asking for a referral', 'my energy supplier about a wrong bill', 'a reference request to my old manager', 'my MP about potholes', 'a restaurant thanking them for a lovely evening'])),
  itinerary: () => pick(['Make an itinerary for {x}', 'Plan an itinerary for {x}', 'Create a day-by-day itinerary for {x}'])
    .replace('{x}', pick(['a week in Bali', '3 days in Rome', 'a weekend in Paris', '10 days in Japan', 'a 5-day road trip through Scotland', '4 days in New York', 'a family week in Cornwall', 'a long weekend in Barcelona', '3 days camping in the Lake District', 'a honeymoon in the Maldives', '2 days in London with kids', 'a week skiing in the Alps'])),
  agenda: () => pick(['Make an agenda for {x}', 'Create an agenda for {x}', 'Write an agenda for {x}'])
    .replace('{x}', pick(['our website launch meeting at 10am', 'a team meeting on Monday at 9:30', 'the PTA committee meeting', 'a book club meeting', 'a project kick-off with the client at 2pm', 'our quarterly board meeting', 'a wedding planning catch-up', "a residents' association meeting at 7pm", 'the weekly sales meeting at 11am', "a school governors' meeting"])),
  planner: () => pick(['Make a {x}', 'Create a {x}', 'I need a {x}'])
    .replace('{x}', pick(['meal plan for the week', 'weekly meal plan for a family of four', 'revision timetable for my exams', 'chore chart for the kids', 'workout plan for beginners', 'weekly planner for work', 'study timetable for my GCSEs', 'training plan for a 5k', 'chore rota for our flat', 'vegetarian meal plan for a week'])),
  businesscard: () => pick(['Make business cards for {x}', 'Design a business card for {x}', 'I need business cards for {x}'])
    .replace('{x}', pick(['my plumbing business', 'a wedding photographer called Mia Jones', 'my dog grooming salon', 'a freelance web developer', 'my bakery, Rise & Shine', 'an estate agent', 'my cleaning company', 'a personal trainer called Ben Cole', 'my florist shop', 'an accountant'])),
};
const COUNT = { planner: 50, businesscard: 30, card: 160, invitation: 110, cv: 90, invoice: 90, menu: 60, recipe: 90, flyer: 80, certificate: 50, letter: 70, itinerary: 60, agenda: 50 };

// The example in each form's note: its values, which an answer copying the example repeats ("Mrs Shaw", "Anna").
// Not the type line (every answer has its own), nor values any such document might have (10 minutes, easy).
const exampleValues = (form) => (/For example[\s\S]*?\n---\n([\s\S]*?)\n---/.exec(formNote(form, 'pdf'))?.[1] ?? '').split('\n').filter((l) => !/^type:/.test(l)).map((l) => l.split(':').slice(1).join(':').trim()).filter((v) => v.length > 3 && !/^(none|£|easy|medium|hard)$/i.test(v) && !/^\d+ (minutes|hours?)$/i.test(v));

// How an answer does: its header, its type, its fields filled, the example copied, and whether it lays out.
function judge(question, answer, form) {
  const fm = frontMatter(answer);
  const r = { header: !!fm, type: false, filled: 0, copied: false, lays: false };
  if (!fm) return r;
  r.type = String(fm.fields.type ?? '').toLowerCase().replace(/[^a-z]/g, '') === form;
  const keys = FORMS[form].fields.map(([k]) => k);
  r.filled = keys.filter((k) => String(fm.fields[k] ?? '').trim()).length / keys.length;
  r.copied = exampleValues(form).some((v) => answer.includes(v) && !question.includes(v));
  try { r.lays = formPdf(form, fm.fields, fm.body, { name: 'modern' }, form).length > 1000; } catch { r.lays = false; }
  return r;
}
const rows = (path) => readFileSync(path, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
const qa = (r) => (r.messages ? { q: r.messages[0].content, a: r.messages.at(-1).role === 'assistant' ? r.messages.at(-1).content : '' } : { q: r.question, a: r.answer ?? '' });
const formIn = (q) => /\ntype: (\w+)\n/.exec(q)?.[1];
const request = (q) => q.split('\n\n(Write')[0];

if (cmd === 'requests') {
  const [out] = args;
  mkdirSync(out, { recursive: true });
  const train = [], held = [];
  for (const [form, n] of Object.entries(COUNT)) {
    const seen = new Set();
    for (let tries = 0; seen.size < n && tries < n * 50; tries++) {
      const q = ASKS[form]();
      const turn = documentTurn(q);
      if (!turn || turn.form !== form) continue;
      seen.add(JSON.stringify([q, turn.kind]));
    }
    const list = [...seen].map((s) => JSON.parse(s));
    list.forEach(([q, kind], i) => (i % 10 === 9 ? held : train).push({ messages: [{ role: 'user', content: q + formNote(form, kind) }] }));
  }
  writeFileSync(`${out}/train.jsonl`, train.map((r) => JSON.stringify(r)).join('\n') + '\n');
  writeFileSync(`${out}/eval.jsonl`, held.map((r) => JSON.stringify(r)).join('\n') + '\n');
  console.log(`${train.length} train requests, ${held.length} held out, in ${out}`);
} else if (cmd === 'filter') {
  const [src, dst] = args;
  const all = rows(src).map(qa), kept = [], why = {};
  for (const { q, a } of all) {
    const form = formIn(q), r = judge(request(q), a, form);
    const no = !r.header ? 'no header' : !r.type ? 'wrong type' : r.filled < 0.6 ? 'fields empty' : r.copied ? 'copied the example' : !r.lays ? 'no layout' : !frontMatter(a).body && form !== 'certificate' ? 'no body' : null;
    if (no) { why[no] = (why[no] ?? 0) + 1; continue; }
    kept.push(JSON.stringify({ messages: [{ role: 'user', content: q }, { role: 'assistant', content: a.trim() }] }));
  }
  writeFileSync(dst, kept.join('\n') + (kept.length ? '\n' : ''));
  console.log(`${src}: kept ${kept.length} of ${all.length}; left out: ${Object.entries(why).map(([k, n]) => `${k} ${n}`).join(', ') || 'none'}`);
} else if (cmd === 'score') {
  const sheetAt = args.indexOf('--sheet');
  const sheet = sheetAt >= 0 ? args[sheetAt + 1] : null;
  const named = args.filter((a, i) => a.includes('=') && !(sheetAt >= 0 && i === sheetAt + 1));
  const cols = [];
  for (const x of named) {
    const [name, path] = x.split('=');
    const list = rows(path).map(qa);
    const scores = list.map(({ q, a }) => ({ q, a, form: formIn(q), ...judge(request(q), a, formIn(q)) }));
    const n = scores.length, pc = (k) => `${Math.round((100 * scores.filter((s) => s[k] === true).length) / n)}%`;
    const filled = Math.round((100 * scores.reduce((s, x) => s + x.filled, 0)) / n);
    console.log(`${name}: ${n} answers; header ${pc('header')}, right type ${pc('type')}, fields filled ${filled}%, copied the example ${pc('copied')}, lays out ${pc('lays')}`);
    cols.push({ name, scores });
  }
  if (sheet) {
    // Each answer's first page, a row a request, a column a set of answers (where it lays out).
    const tmp = `${sheet}.parts`;
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });
    const tiles = [];
    const per = Math.min(...cols.map((c) => c.scores.length), 40);
    for (let i = 0; i < per; i++) {
      for (const [k, c] of cols.entries()) {
        const s = c.scores[i], fm = frontMatter(s.a), base = `${tmp}/${String(i).padStart(3, '0')}-${k}`;
        let png = null;
        if (fm && s.lays) {
          writeFileSync(`${base}.pdf`, formPdf(s.form, fm.fields, fm.body, { name: 'modern' }, s.form));
          execFileSync('pdftoppm', ['-r', '22', '-png', '-f', '1', '-l', '1', '-singlefile', `${base}.pdf`, base]);
          png = `${base}.png`;
        }
        tiles.push(png ?? 'xc:#f4d4d4');
      }
    }
    execFileSync('montage', [...tiles.flatMap((t) => (t.startsWith('xc:') ? ['-size', '130x184', t] : [t])), '-tile', `${cols.length * 4}x`, '-geometry', '130x184+3+3', '-background', '#888', sheet]);
    console.log(`${sheet}: ${per} requests × ${cols.map((c) => c.name).join(', ')} (a red tile: no layout)`);
  }
} else {
  console.error('usage: docs_data.mjs requests <out> | filter <in> <out> | score <name=answers.jsonl> ... [--sheet out.png]');
  process.exitCode = 2;
}
