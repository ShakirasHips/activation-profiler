// What was meant against what was made (2026-11-16; docs/packages.md, *A list of expectations*). The chat holds each
// request for a page as a list of expectations, one sentence for each thing asked, and keeps the list through the
// conversation: a follow-up has the model write the list again from the one held, so a line the request changes is
// retired and the rest stay word for word. A page that runs (page-check.js) is then judged by the model, each
// expectation against what the probe saw (its claims: what the page shows, and what changed when it was left alone,
// clicked, typed into and each button pressed), and a page with an expectation not met is written again with the
// list and what was seen. The pieces here are the words asked of the model and the reading of its answers; the chat
// (chat-app.js, `worldCheck`) does the asking. Behind `?world=1` until it is measured.

export const LIST_SYSTEM = [
  'You write acceptance checks for small web pages. Given what a person asked for, list what a tester who opens the page and uses it must see for the request to be met.',
  'One short plain sentence a line, 3 to 6 lines, no numbering, nothing else. Each sentence states one thing that can be seen or heard: what the page shows, what changes when it is left alone, or what changes when a button is pressed, a key is held, or the page is clicked.',
  'Say nothing about the code, the file or how it looks.',
  '',
  'Example request: Make a coin flip with a button.',
  'The page shows a button for flipping the coin.',
  'The page shows heads or tails.',
  'Pressing the button changes the words shown.',
  '',
  'Example request: Make a ball bounce around a canvas.',
  'The page has a canvas with something drawn on it.',
  'The picture keeps changing when the page is left alone.',
  'The drawing moves.',
].join('\n');

// For a program with no page (run for what it prints): the same list, of what its run must print.
export const LIST_SYSTEM_SCRIPT = [
  'You write acceptance checks for small JavaScript programs that are run once and print to the console. Given what a person asked for, list what a tester who runs the program must see printed for the request to be met.',
  'One short plain sentence a line, 3 to 6 lines, no numbering, nothing else. Each sentence states one thing that can be seen in what the program prints. Say nothing about the code or how it is written.',
  '',
  'Example request: Write a function that adds a task to a list, rejecting an empty title, with example calls.',
  'The program prints a task after it is added.',
  'The program prints an error message when a task with an empty title is added.',
  'The program prints the list of tasks.',
].join('\n');
export const JUDGE_SYSTEM_SCRIPT = 'You check a small JavaScript program against a list of things it must do. You are given what it printed when it was run. For each numbered expectation answer on its own line with its number and one of: MET (what was printed shows it happens), NOT MET (what was printed shows it doesn\'t happen, or an error was printed where it should have happened), CAN\'T TELL (nothing printed is about it). Nothing else.';

// For something found on the web (chat/web-browse.js): the list is of what the answer must show, and it is judged
// against the answer and what the page recorded while the model browsed (what it cites and on which site, the sites
// read, a price that was on none of them), not against the model's word for it.
export const LIST_SYSTEM_WEB = [
  'You write acceptance checks for things found on the web. Given what a person asked for, list what the answer must show for the request to be met.',
  'One short plain sentence a line, 2 to 5 lines, no numbering, nothing else. Each sentence states one thing that can be checked in the answer: what kind of thing it is, which shop or site it is from, a limit on its price, that a price is given, that a link is given. Only what the person asked for: add nothing.',
  '',
  'Example request: Find me running shorts from Nike under $60.',
  'The answer names a pair of running shorts.',
  'The shorts are from Nike.',
  'The price given is under $60.',
  'The answer gives a link to the shorts.',
  '',
  'Example request: What are the opening hours of the city library?',
  'The answer gives opening hours.',
  'The hours are the city library\'s.',
].join('\n');
export const JUDGE_SYSTEM_WEB = 'You check an answer found on the web against a list of things it must show. You are given the answer and what was recorded while browsing: what the answer cites and the site each is on, the sites read, and any price that was on no page read. For each numbered expectation answer on its own line with its number and one of:\nMET: the answer or the record shows it.\nNOT MET: the answer or the record shows otherwise (it must be from one shop and what is cited is on another site; the price must be under a limit and the price given is over it; a link is needed and nothing is cited; the answer says it could not find the thing).\nCAN\'T TELL: neither shows it.\nNothing else.';
export const judgeAskWeb = (expectations, claims) => `What was recorded:\n${claims.join('\n')}\n\nExpectations:\n${expectations.map((e, i) => `${i + 1}. ${e}`).join('\n')}`;

/** What is asked for the list: the request alone, or with the expectations held (a follow-up alone, "make it stop at
 *  10 instead", doesn't say what the page is). */
export function listAsk(held, request, script = false) {
  if (!held.length) return `Request: ${request}`;
  return `The ${script ? 'program' : 'page'} already has to do this:\n${held.join('\n')}\n\nNow the person asks: ${request}\n\nWrite the whole list again as it stands after this request, up to 8 lines: copy word for word each line that still holds, rewrite a line the request changes, add a line for each new thing asked.`;
}

/** The model's list as sentences: its lines without numbers or bullets, the short ones and repeats left out. */
export function parseList(text, most = 6) {
  const lines = String(text).split('\n').map((l) => l.replace(/^[-*\d.)\s]+/, '').trim()).filter((l) => l.split(/\s+/).length >= 3 && !/^(example )?request:/i.test(l));
  return [...new Set(lines)].slice(0, most);
}

// The wording that agreed most with readers' own verdicts on 460 expectations (2026-11-17, scripts/judge_key.py: 75%,
// the plainer one before it 62%, and 19 NOT METs the readers didn't share where that had 112).
export const JUDGE_SYSTEM = 'You check a small web page against a list of things it must do. You are given what a tester saw when the page was opened and used; the tester can\'t see what a drawing is of, only that it changes or moves. For each numbered expectation answer on its own line with its number and one of:\nMET: a line of what was seen shows it happening.\nNOT MET: a line of what was seen is about the same thing and shows it failing (the expectation says pressing a button changes something, and what was seen says pressing that button changes nothing; it needs a button and the page has no buttons).\nCAN\'T TELL: nothing seen is about it. Most expectations about what something looks like are CAN\'T TELL.\nNothing else.\n\nExample.\nWhat the tester saw:\nThe page shows the words "0 Add".\nThe page has these buttons: Add.\nWhen the Add button is pressed, nothing changes.\n\nExpectations:\n1. The page shows a number.\n2. Pressing the button adds one to the number.\n3. The number turns red above ten.\n\n1. MET\n2. NOT MET\n3. CAN\'T TELL';

export const judgeAsk = (expectations, claims, script = false) => `${script ? 'What the program printed' : 'What the tester saw'}:\n${claims.join('\n')}\n\nExpectations:\n${expectations.map((e, i) => `${i + 1}. ${e}`).join('\n')}`;

/** The judge's answer as one verdict an expectation: 'met', 'not met' or 'unseen' (can't tell, or no line for it). */
export function parseVerdicts(text, n) {
  const out = Array(n).fill('unseen');
  for (const line of String(text).split('\n')) {
    const m = /^\s*(\d+)\W+(.*)/.exec(line);
    if (!m || m[1] < 1 || m[1] > n) continue;
    const w = m[2].toUpperCase();
    out[m[1] - 1] = /NOT MET/.test(w) ? 'not met' : /\bMET\b/.test(w) ? 'met' : 'unseen';
  }
  return out;
}

/** What the model is told when its page ran and an expectation wasn't met. */
export function feedbackOf(expectations, verdicts, claims, script = false, tests = '') {
  const said = { met: 'SEEN', 'not met': 'NOT SEEN', unseen: 'COULDN\'T TELL' };
  const marked = expectations.map((e, i) => `- ${e} [${said[verdicts[i]]}]`).join('\n');
  if (script) return `I ran your program. This is what it printed:\n${claims.join('\n')}\n\nWhat the program must do, and whether I saw it:\n${marked}${tests}\n\nWrite the whole program again, as JavaScript and nothing else, so that every one of these can be seen in what it prints.`;
  return `I opened your page and used it. This is what happened:\n${claims.join('\n')}\n\nWhat the page must do, and whether I saw it:\n${marked}${tests}\n\nWrite the whole page again so that every one of these can be seen when the page is opened and used.`;
}

// A test for each thing asked for (2026-11-17; docs/packages.md, *A test for each thing asked for*). What the probe
// sees is the same for every page (it is opened, left alone, clicked, typed into, its buttons pressed) and a script
// is only read for what it prints, so "no due date sorts last" or "stops at 100" is never tried and the judge can
// only say it can't tell. Here the model, shown the code, writes one small test for each expectation, and each is
// run among the program's own names (page-check.js, `runChecks`): a test that passes or fails is that expectation's
// verdict, and one that failed goes back to the model with its code.
export const TEST_SYSTEM = [
  'You write tests for a small web page. You are given the page\'s code and a numbered list of things it must do. For each one that can be tested by using the page, write one test:',
  'check(number, async () => { ... return true or false; });',
  'Each test runs inside the page, freshly opened, after it has loaded, so it can use the page\'s own ids and variables exactly as the code names them. It may call: el(selector) for the one element (a plain DOM element or null; there is no jQuery), all(selector) for an array of elements, text(selector) for the words shown in it (text() for the whole page\'s), await click(selector), await type(selector, words), await press(key), await wait(milliseconds).',
  'Return true only when the thing asked for happens. Compare with what was there before, not with a value you guess. Leave out a number that can\'t be tested this way (how something looks, a sound, what a drawing is of).',
  'JavaScript only, in one code block, nothing else.',
  '',
  'Example.',
  'The page:',
  '```html',
  '<p id="n">0</p><button id="add">Add</button>',
  '<script>let n = 0; document.getElementById("add").onclick = () => { n++; document.getElementById("n").textContent = n; };</script>',
  '```',
  'It must do this:',
  '1. The page shows a number.',
  '2. Pressing the button adds one to the number.',
  '3. The number turns red above ten.',
  '',
  '```js',
  'check(1, async () => /\\d/.test(text("#n")));',
  'check(2, async () => {',
  '  const before = Number(text("#n"));',
  '  await click("#add");',
  '  return Number(text("#n")) === before + 1;',
  '});',
  'check(3, async () => {',
  '  for (let i = 0; i < 11; i++) await click("#add");',
  '  return getComputedStyle(el("#n")).color === "rgb(255, 0, 0)";',
  '});',
  '```',
].join('\n');
export const TEST_SYSTEM_SCRIPT = [
  'You write tests for a JavaScript program. You are given its code and a numbered list of things it must do. For each one that can be tested by calling the program\'s own functions and classes, write one test:',
  'check(number, async () => { ... return true or false; });',
  'Each test runs after the program\'s own lines, in the same file, so it uses the program\'s functions and classes by the names the code gives them. Make new objects of your own in each test; don\'t rely on what the program\'s examples left behind, and don\'t define the program\'s functions again. await what is async. Where something must be refused, catch the error and return true.',
  'Return true only when the thing asked for happens. Leave out a number that can\'t be tested this way.',
  'JavaScript only, in one code block, nothing else.',
  '',
  'Example.',
  'The program:',
  '```js',
  'class Tasks { constructor() { this.list = []; } add(title) { if (!title) throw new Error("empty title"); this.list.push({ title, done: false }); } }',
  'const t = new Tasks(); t.add("Buy milk"); console.log(t.list);',
  '```',
  'It must do this:',
  '1. A task can be added to the list.',
  '2. A task with an empty title is refused.',
  '',
  '```js',
  'check(1, async () => {',
  '  const t = new Tasks();',
  '  t.add("Walk the dog");',
  '  return t.list.length === 1 && t.list[0].title === "Walk the dog";',
  '});',
  'check(2, async () => {',
  '  const t = new Tasks();',
  '  try { t.add(""); } catch (e) { return t.list.length === 0; }',
  '  return false;',
  '});',
  '```',
].join('\n');

/** What is asked for the tests: the code as the reply wrote it, and the expectations numbered. */
export const testAsk = (expectations, code, script = false) => `${script ? 'The program' : 'The page'}:\n${code}\n\nIt must do this:\n${expectations.map((e, i) => `${i + 1}. ${e}`).join('\n')}`;

/** The model's tests, one for an expectation: [{ n, code }], each `check(n, ...)` call up to the next one (the first
 *  for a number is kept; a call cut off at the end of the answer, its brackets not closed, is left out). */
export function parseTests(text, n) {
  const body = (/```[a-z]*\n([\s\S]*?)(```|$)/.exec(String(text)) ?? [null, String(text)])[1];
  const starts = [...body.matchAll(/^[ \t]*check\s*\(\s*(\d+)\s*,/gm)];
  const out = [];
  starts.forEach((m, k) => {
    const code = body.slice(m.index, k + 1 < starts.length ? starts[k + 1].index : body.length).trim();
    const num = Number(m[1]);
    const closed = [...code].reduce((d, c) => d + ('({['.includes(c) ? 1 : ')}]'.includes(c) ? -1 : 0), 0) === 0;
    if (num >= 1 && num <= n && closed && !out.some((t) => t.n === num)) out.push({ n: num, code });
  });
  return out;
}

/** The verdicts with the tests' results in: a test that passed is met, one that failed not met, and where there was
 *  no test or it was broken the verdict already there stays (the judge's, from what the probe saw). */
export function withChecks(verdicts, results) {
  const out = [...verdicts];
  for (const r of results) if (r.result === 'pass') out[r.n - 1] = 'met'; else if (r.result === 'fail') out[r.n - 1] = 'not met';
  return out;
}

/** What the model is told of the tests that failed, each with its code and what it gave. */
export function failedTests(expectations, tests, results) {
  const failed = results.filter((r) => r.result === 'fail');
  if (!failed.length) return '';
  return `\n\nThese tests of it failed:\n${failed.map((r) => `- ${expectations[r.n - 1]}${r.said ? ` (${r.said})` : ''}\n\`\`\`js\n${tests.find((t) => t.n === r.n)?.code ?? ''}\n\`\`\``).join('\n')}\n(check passes when its function returns true.)`;
}

/** The expectations held for a conversation. Nothing is taken out: a line no longer meant is marked retired, with
 *  the request that retired it. */
export class World {
  constructor() {
    this.intents = [];
    this.asked = null;
  }

  /** The expectations that hold now. */
  live() {
    return this.intents.filter((i) => !i.retired).map((i) => i.text);
  }

  /** The list as it stands after `request` (`now`, from the model): held lines it leaves out are retired, new ones
   *  added. An empty list changes nothing (the model wrote nothing usable). */
  hold(now, request) {
    this.asked = request;
    if (!now.length) return { added: [], retired: [] };
    const retired = this.intents.filter((i) => !i.retired && !now.includes(i.text));
    for (const i of retired) i.retired = request;
    const held = new Set(this.live());
    const added = now.filter((t) => !held.has(t));
    for (const text of added) this.intents.push({ text, from: request, retired: null });
    return { added, retired: retired.map((i) => i.text) };
  }
}
