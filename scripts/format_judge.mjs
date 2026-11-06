// The format judge (front-end/chat/chat-model.js's ChatSession.formatOf, 2026-11-06) on labelled messages, beside the
// page's word lists (documents.js's documentKind) and the two together as the chat uses them (the lists first; the
// judge where they find nothing and the message asks for something, `mightWantFile`). Each message lists the answers
// that are right for it (several where it is fair either way: "plan a trip to Rome" in the chat or as a document).
//
//   node scripts/format_judge.mjs [page model file]
import { openSync, fstatSync, readSync, closeSync } from 'node:fs';
import { ChatModel, ChatSession } from '../front-end/chat/chat-model.js';
import { documentKind, mightWantFile } from '../front-end/chat/documents.js';

const path = process.argv[2] ?? 'runs/site/models/qwen3.5-0.8b-7114ee9c.bin';
const CASES = [
  // The chat.
  ...[`what's the weather like on Mars?`, 'how do I make a sourdough starter?', 'make me laugh', 'create a strong password for me', 'make a list of 10 baby names',
    'write a haiku about autumn', 'write a function that reverses a string in Python', 'give me ideas for a 30th birthday party', 'can you make this sentence sound more professional: we cant come tomorrow',
    `write a text to my friend saying sorry I'm late`, 'need help with my maths homework: what is 3/4 + 1/8?', 'I want to learn guitar, where do I start?', 'make a joke about cats',
    'write me a story about a dragon', 'what should I make for dinner tonight?', 'give me a recipe for banana bread', 'summarise the plot of Hamlet', `translate 'good morning' into Spanish`,
    `draft a quick reply to say I'll be there at 6`, 'help me name my bakery', 'make my essay intro better: Technology is everywhere.', 'explain how vaccines work', 'I need a word that means happy',
    'is it possible to get a refund on a train ticket?', 'write a song about summer', 'hi', 'thanks, that helps'].map((q) => [q, ['chat']]),
  // Either.
  ['plan a 3-day trip to Rome', ['chat', 'docx']], ['create a workout plan for beginners', ['chat', 'docx']], ['make a packing list for a beach holiday', ['chat', 'docx', 'pdf']],
  ['write a formal complaint to the council about potholes', ['chat', 'docx']], ['help me track my workouts each week', ['chat', 'xlsx']], ['show me what a hexagon looks like', ['chat', 'svg']],
  // Word.
  ['Is it possible to make me a CV?', ['docx']], ['Make me a handout for my class on the water cycle', ['docx', 'pdf']], ['Create a worksheet on fractions for year 5', ['docx', 'pdf']],
  ['write up the minutes from our team meeting', ['docx']], ['make a revision timetable for my exams', ['docx', 'xlsx', 'pdf']], ['make a study guide for biology', ['docx', 'pdf']],
  ['type up a list of house rules for the kids', ['docx', 'pdf']], ['can you make me a one-pager about our company', ['docx', 'pdf']], ['I need a document explaining our refund policy', ['docx']],
  // PDF.
  ['Make a sign for my garage sale', ['pdf']], ['make a flyer for my dog walking business', ['pdf']], ['I want something I can print for my fridge with the chores', ['pdf', 'docx']],
  ['create a certificate for employee of the month', ['pdf']], ['make a birthday card for my mum', ['pdf']], ['design a menu for my cafe', ['pdf']],
  ['can you make a printable colouring page of a dinosaur', ['pdf', 'svg']], ['make a sign-up sheet for the bake sale', ['pdf', 'docx', 'xlsx']], ['Create me some wedding invitations for Jayden & Conchita', ['pdf']],
  // Slides.
  ['Make a presentation on climate change', ['pptx']], ['I have to present on the Romans tomorrow, can you make something I can show?', ['pptx']], ['make a deck for my startup pitch', ['pptx']],
  ['turn my notes on photosynthesis into something to show the class', ['pptx']],
  // Sheet.
  ['make a budget for my trip to Japan', ['xlsx']], ['make a rota for the cleaning in our flat', ['xlsx', 'docx', 'pdf']], ['I need a timesheet for my staff', ['xlsx']],
  ['create a table of my monthly bills', ['xlsx', 'docx']], ['make an expense tracker', ['xlsx']],
  // Printed pieces said every way (2026-11-06), and news or questions about them.
  ['Christmas card for my grandma', ['pdf']], ['can you do a Christmas card for my grandma', ['pdf']], ['can I have a Christmas card for my nan', ['pdf']],
  ['a flyer for my bake sale', ['pdf']], ['I got a lovely Christmas card from my grandma', ['chat']], ['we sent wedding invitations last week', ['chat']],
  ['what should I write in a Christmas card?', ['chat']], ['can I have a glass of water', ['chat']],
  // Picture.
  ['make a picture of a dog', ['svg']], ['can you draw me a horse', ['svg']], ['create a logo for my band', ['svg']], [`I'd love an illustration of a castle for my kid's room`, ['svg']], ['doodle a smiley face', ['svg']],
];

// With --forms: the document judge (ChatSession.documentOf) beside the page as it decides now (documents.js's
// documentTurn: the lists, then a form from forms.js's formOf and withForm), on the messages above (the kind only) and
// on the user's design benchmark (runs/build/forms/bench/prompts.json, 2026-11-07), kind and form.
const FORMS_MODE = process.argv.includes('--forms');
// The benchmark's answers that are right: [kind, form] pairs, a form of null for a page of no form.
const BENCH = {
  swiss: [['pdf', 'agenda'], ['pdf', null]], editorial: [['pdf', 'article']], brutalist: [['pdf', null], ['pdf', 'article']], artdeco: [['pdf', 'invitation']],
  japanese: [['pdf', 'menu']], retro70s: [['pdf', 'flyer']], fernway: [['pdf', 'invoice']], ledgerly: [['pdf', 'cover']], resume3: [['docx', 'cv'], ['pdf', 'cv']],
  onepager: [['pdf', null], ['pdf', 'flyer']], sales: [['pdf', null], ['docx', null], ['xlsx', null]], cheatsheet: [['pdf', null]],
  whitepaper: [['pdf', null], ['docx', null], ['pdf', 'cover'], ['pdf', 'article']], casestudy: [['pdf', null], ['pdf', 'article']], fivethemes: [['pdf', null], ['docx', null]],
  trifold: [['pdf', null], ['pdf', 'flyer']], bizcard: [['pdf', 'businesscard']], recipebw: [['pdf', 'recipe']], certificate: [['pdf', 'certificate']],
  leaflet: [['pdf', null], ['pdf', 'flyer']], newsletter: [['pdf', null], ['pdf', 'article']], dyslexia: [['docx', null], ['pdf', null]],
  designsystem: [['pdf', null], ['docx', null]], recreate: [['chat', null]],
};
// Fresh requests (2026-11-07), written after the lists were last widened and never used to tune them: the fair test.
const FRESH = [
  ["my sister's hen do is next month, can you sort out an invite", [['pdf', 'invitation']]],
  ['need something to hand out at the farmers market about our honey', [['pdf', 'flyer'], ['pdf', null], ['docx', null]]],
  ['put together a price list for my nail salon', [['pdf', 'menu'], ['pdf', 'flyer'], ['pdf', null], ['docx', null]]],
  ["I'm hosting a quiz night, can you make the answer sheet", [['pdf', null], ['docx', null], ['xlsx', null]]],
  ["card to say thanks to my kid's teacher", [['pdf', 'card']]],
  ['invoice my client for 3 days of plumbing at £250 a day', [['pdf', 'invoice']]],
  ['schedule for my wedding day, hour by hour', [['pdf', 'itinerary'], ['pdf', 'agenda'], ['docx', null], ['xlsx', null], ['chat', null]]],
  ['a lineup poster for our school talent show', [['pdf', 'flyer']]],
  ['award for the best volunteer of the year', [['pdf', 'certificate']]],
  ['a resume for a junior accountant', [['docx', 'cv'], ['pdf', 'cv']]],
  ['letter to my landlord about the broken boiler', [['docx', 'letter'], ['pdf', 'letter'], ['chat', null]]],
  ["the running order for Saturday's board meeting", [['pdf', 'agenda'], ['docx', null]]],
  ['our holiday plan for 5 days in Lisbon with flights and hotels', [['pdf', 'itinerary'], ['docx', null], ['chat', null]]],
  ['make my weekly meal planner', [['pdf', 'planner'], ['xlsx', null], ['docx', null]]],
  ['contact cards for my photography business', [['pdf', 'businesscard']]],
  ['a feature article about urban beekeeping for our magazine, laid out', [['pdf', 'article']]],
  ["front page and contents for our charity's annual review", [['pdf', 'cover']]],
  ['dinner menu for our supper club, 4 courses', [['pdf', 'menu']]],
  ["a card with the recipe for my nan's scones", [['pdf', 'recipe']]],
  ['can you make a chart of who does the dishes each day', [['pdf', 'planner'], ['xlsx', null], ['docx', null]]],
  ['track my savings goal month by month', [['xlsx', null]]],
  ["a slideshow for my grandpa's 80th", [['pptx', null]]],
  ['draw a sunflower', [['svg', null]]],
  ['what time is it in Tokyo?', [['chat', null]]],
  ['how should I word a wedding invitation?', [['chat', null]]],
  ['tell me about the history of posters', [['chat', null]]],
  ['I need a reference letter for my former employee', [['docx', 'letter'], ['pdf', 'letter'], ['chat', null]]],
  ['brochure for our holiday cottage', [['pdf', null], ['pdf', 'flyer']]],
  ["newsletter for our street's residents association", [['pdf', null], ['pdf', 'article'], ['docx', null]]],
  ['design a save the date for June', [['pdf', 'invitation'], ['pdf', 'card']]],
];
const fd = openSync(path, 'r'), size = fstatSync(fd).size, bytes = new Uint8Array(size);
for (let at = 0; at < size; ) at += readSync(fd, bytes, at, Math.min(1 << 30, size - at), at);
closeSync(fd);
const m = await ChatModel.fromBytesCpu(bytes);
const s = new ChatSession(m);
if (FORMS_MODE) {
  const { documentTurn } = await import('../front-end/chat/documents.js');
  const { readFileSync } = await import('node:fs');
  const page = (q) => { const t = documentTurn(q); return t ? [t.kind, t.form ?? null] : ['chat', null]; };
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  let kindPage = 0, kindJudge = 0, filePage = 0, fileJudge = 0, ms = 0;
  for (const [q, ok] of CASES) {
    const t = performance.now(), j = await s.documentOf([q]);
    ms += performance.now() - t;
    const p = page(q);
    kindPage += ok.includes(p[0]);
    kindJudge += ok.includes(j.kind);
    if (ok.includes('chat')) { filePage += p[0] !== 'chat' && !ok.includes(p[0]); fileJudge += j.kind !== 'chat' && !ok.includes(j.kind); }
    const lead = Object.entries(j.scores).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([w, v]) => `${w} ${v.toFixed(1)}`).join(', ');
    console.log(`${ok.includes(j.kind) ? ' ok ' : 'MISS'} judge ${`${j.kind}/${j.form ?? '-'}`.padEnd(18)} page ${`${p[0]}/${p[1] ?? '-'}`.padEnd(18)} want ${ok.join('/').padEnd(14)} [${lead}]  ${q}`);
  }
  console.log(`the kind right of ${CASES.length}: judge ${kindJudge}, page ${kindPage}; a file where the chat was wanted: judge ${fileJudge}, page ${filePage}; ${(ms / CASES.length).toFixed(0)} ms a message`);
  let benchPage = 0, benchJudge = 0;
  for (const [key, q] of JSON.parse(readFileSync('runs/build/forms/bench/prompts.json', 'utf8'))) {
    const j = await s.documentOf([q]), p = page(q), ok = BENCH[key];
    const jo = ok.some((o) => same(o, [j.kind, j.form])), po = ok.some((o) => same(o, p));
    benchJudge += jo;
    benchPage += po;
    const lead = Object.entries(j.scores).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([w, v]) => `${w} ${v.toFixed(1)}`).join(', ');
    console.log(`judge ${jo ? 'ok  ' : 'MISS'} ${`${j.kind}/${j.form ?? '-'}`.padEnd(18)} page ${po ? 'ok  ' : 'MISS'} ${`${p[0]}/${p[1] ?? '-'}`.padEnd(18)} ${key.padEnd(13)} [${lead}]`);
  }
  console.log(`the benchmark's kind and form right of ${Object.keys(BENCH).length}: judge ${benchJudge}, page ${benchPage} (${path.split('/').pop()})`);
  // The fresh requests: kind and form, and the kind alone.
  const r = { judge: 0, page: 0, judgeKind: 0, pageKind: 0 };
  for (const [q, ok] of FRESH) {
    const j = await s.documentOf([q]), p = page(q);
    const jo = ok.some((o) => same(o, [j.kind, j.form])), po = ok.some((o) => same(o, p));
    r.judge += jo; r.page += po; r.judgeKind += ok.some((o) => o[0] === j.kind); r.pageKind += ok.some((o) => o[0] === p[0]);
    const lead = Object.entries(j.scores).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([w, v]) => `${w} ${v.toFixed(1)}`).join(', ');
    console.log(`fresh judge ${jo ? 'ok  ' : 'MISS'} ${`${j.kind}/${j.form ?? '-'}`.padEnd(18)} page ${po ? 'ok  ' : 'MISS'} ${`${p[0]}/${p[1] ?? '-'}`.padEnd(18)} [${lead}]  ${q}`);
  }
  console.log(`fresh, kind and form right of ${FRESH.length}: judge ${r.judge}, page ${r.page}; the kind alone: judge ${r.judgeKind}, page ${r.pageKind}`);
  // As the page decides: the lists, then where they find nothing and the message asks for something (mightWantFile),
  // the model: now, its kind (formatOf, the form from the lists' formOf); with the document judge, its kind and form.
  const { judgedTurn } = await import('../front-end/chat/documents.js');
  const asTurn = (q, kind, form) => { if (kind === 'chat') return ['chat', null]; const t = judgedTurn(q, kind); return [t.kind, form !== undefined ? form ?? t.form ?? null : t.form ?? null]; };
  for (const [name, set] of [['labelled', CASES.map(([q, ok]) => [q, ok.map((k) => [k, '*'])])], ['benchmark', JSON.parse(readFileSync('runs/build/forms/bench/prompts.json', 'utf8')).map(([k, q]) => [q, BENCH[k]])], ['fresh', FRESH]]) {
    const c = { now: 0, judged: 0, ungated: 0, wrongFile: 0 };
    for (const [q, ok] of set) {
      const p = page(q), want = mightWantFile(q);
      const now = p[0] !== 'chat' || !want ? p : asTurn(q, (await s.formatOf([q])).kind);
      const d = p[0] !== 'chat' || !want ? null : await s.documentOf([q]);
      const judged = d ? asTurn(q, d.kind, d.form) : p;
      const right = (v) => ok.some((o) => o[0] === v[0] && (o[1] === '*' || o[1] === v[1]));
      c.now += right(now); c.judged += right(judged);
      // Every message the lists don't make a file asked of the document judge (no mightWantFile).
      const u = p[0] !== 'chat' ? p : (({ kind, form }) => asTurn(q, kind, form))(d ?? await s.documentOf([q]));
      c.ungated += right(u);
      c.wrongFile += u[0] !== 'chat' && ok.some((o) => o[0] === 'chat') && !right(u);
    }
    console.log(`${name} (${set.length}), the lists then the model: as now ${c.now}, with the document judge ${c.judged}, with it on every message ${c.ungated} (a file where the chat was wanted: ${c.wrongFile})`);
  }
  process.exit(0);
}
const score = { judge: 0, lists: 0, both: 0 }, wrongFile = { judge: 0, lists: 0, both: 0 };
let ms = 0;
for (const [q, ok] of CASES) {
  const t = performance.now();
  const j = await s.formatOf([q]);
  ms += performance.now() - t;
  const lists = documentKind(q) ?? 'chat';
  const both = documentKind(q) ?? (mightWantFile(q) ? j.kind : 'chat');
  for (const [k, v] of [['judge', j.kind], ['lists', lists], ['both', both]]) {
    if (ok.includes(v)) score[k]++;
    else if (v !== 'chat' && ok.includes('chat')) wrongFile[k]++;
  }
  const lead = Object.entries(j.scores).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([w, v]) => `${w} ${v.toFixed(1)}`).join(', ');
  console.log(`${ok.includes(both) ? ' ok ' : 'MISS'} both ${both.padEnd(4)} judge ${j.kind.padEnd(4)} lists ${lists.padEnd(4)} want ${ok.join('/').padEnd(14)} [${lead}]  ${q}`);
}
const n = CASES.length;
console.log(`right of ${n}: judge ${score.judge}, lists ${score.lists}, both ${score.both}; a file where the chat was wanted: judge ${wrongFile.judge}, lists ${wrongFile.lists}, both ${wrongFile.both}; judge ${(ms / n).toFixed(0)} ms a message (${path.split('/').pop()})`);
