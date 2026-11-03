// Questions for the HTML, CSS and JavaScript packages that ask them to fix broken code, worded exactly as the code
// page's "Fix with tiny-ai" asks (front-end/chat/chat-app.js): a page the teacher wrote that ran cleanly
// (data/teacher/<domain>, scripts/web_check.mjs) gets one bug of the kinds people make (a misspelt method or name, an
// id that isn't there, a bracket or quote missing, a const that is changed, .length called), and is run in Chromium
// as the code page runs it; a bug that makes an error there is kept, with the errors as the code page's console shows
// them (its JS or HTML line). The teacher then answers these questions (pack-distill), and web_check.mjs keeps the
// answers whose code runs.
//
//   node scripts/web_fix.mjs <teacher conversations.jsonl> <out questions.jsonl> <how many> [seed]
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { blocksOf, groupsOf, pageOf } from '../front-end/code/web-code.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const PARALLEL = 8;
const SETTLE = 400;
const LIMIT = 5000;
// Pages longer than this (all three parts) are left out: the question holds the whole page, and a package trains on
// 512-token windows.
const MOST = 1800;
const HOME = 'http://page.test/';

// A small seeded random generator (mulberry32), so a run gives the same questions again.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Misspellings of methods people use, each a way it is really got wrong.
const TYPOS = {
  getElementById: ['getElementbyId', 'getElementByID', 'getElementsById', 'getElementById_'],
  querySelector: ['querySelecter', 'queryselector', 'querySelectors'],
  querySelectorAll: ['querySelectAll', 'querySelectorall'],
  addEventListener: ['addEventListner', 'addEventlistener', 'AddEventListener', 'addListener'],
  appendChild: ['appendchild', 'appendChlid', 'appendChildren'],
  createElement: ['createElment', 'CreateElement', 'createElements'],
  forEach: ['foreach', 'ForEach', 'forEeach'],
  toFixed: ['tofixed', 'toFix'],
  toLowerCase: ['toLowercase', 'lowerCase'],
  toUpperCase: ['toUppercase', 'upperCase'],
  setAttribute: ['setAtribute', 'setAttributes'],
  removeChild: ['removechild', 'deleteChild'],
  push: ['Push', 'add'],
  setInterval: ['setinterval', 'SetInterval'],
  setTimeout: ['setTimeOut', 'settimeout'],
  preventDefault: ['preventdefault', 'preventDefaults'],
  getContext: ['getcontext', 'getContext2d'],
  parseInt: ['parseint', 'ParseInt'],
  stringify: ['Stringify', 'stringfy'],
  parse: ['Parse', 'parseJSON'],
};

const pick = (r, a) => a[Math.floor(r() * a.length)];
// Every match of `re` in `s` (with its index).
const all = (s, re) => [...s.matchAll(new RegExp(re.source, re.flags.includes('g') ? re.flags : re.flags + 'g'))];
const at = (s, i, len, text) => s.slice(0, i) + text + s.slice(i + len);

// The bugs: each takes the script's text and gives it back with one bug, or null where it has nowhere to go.
const BUGS = {
  // A method misspelt: "... is not a function".
  typo(s, r) {
    const ms = all(s, new RegExp(`\\.(${Object.keys(TYPOS).join('|')})\\s*\\(`)).filter((m) => TYPOS[m[1]]);
    if (!ms.length) return null;
    const m = pick(r, ms);
    return at(s, m.index + 1, m[1].length, pick(r, TYPOS[m[1]]));
  },
  // An element looked up by an id or class that isn't there (a near miss): null, then "Cannot read properties of null".
  wrongId(s, r) {
    const ms = all(s, /(getElementById\(\s*|querySelector\(\s*)(['"`])([#.]?)([\w-]{2,})\2/);
    if (!ms.length) return null;
    const m = pick(r, ms);
    const name = m[4];
    const near = pick(r, [name + 's', name.replace(/-/g, '_') !== name ? name.replace(/-/g, '_') : name + '-1', name[0].toUpperCase() + name.slice(1), name.slice(0, -1)]);
    if (near === name) return null;
    const i = m.index + m[1].length + 1 + m[3].length;
    return at(s, i, name.length, near);
  },
  // A function or variable called by a name it doesn't have: "... is not defined".
  wrongName(s, r) {
    const names = [...new Set(all(s, /\b(?:function\s+|(?:const|let|var)\s+)([A-Za-z_$][\w$]{3,})/).map((m) => m[1]))];
    const uses = names.flatMap((n) => all(s, new RegExp(`(?<![\\w$.])${n.replace(/\$/g, '\\$')}(?![\\w$])`)).slice(1).map((m) => ({ n, i: m.index })));
    if (!uses.length) return null;
    const u = pick(r, uses);
    const n = u.n;
    const wrong = pick(r, [n.toLowerCase() !== n ? n.toLowerCase() : n + 'e', n.slice(0, -1), n[0].toUpperCase() + n.slice(1), n + 's']);
    if (wrong === n || names.includes(wrong)) return null;
    return at(s, u.i, n.length, wrong);
  },
  // A closing bracket left out: a SyntaxError, and nothing in the script runs.
  bracket(s, r) {
    const ms = all(s, /[)}\]]/);
    if (ms.length < 2) return null;
    const m = pick(r, ms);
    return at(s, m.index, 1, '');
  },
  // A string's closing quote left out.
  quote(s, r) {
    const ms = all(s, /(['"])[^'"\n\\]{1,40}\1/);
    if (!ms.length) return null;
    const m = pick(r, ms);
    return at(s, m.index + m[0].length - 1, 1, '');
  },
  // A variable declared const and then changed: "Assignment to constant variable."
  constant(s, r) {
    const ms = all(s, /\blet\s+([A-Za-z_$][\w$]*)\s*=/).filter((m) => new RegExp(`(?<![\\w$.])${m[1].replace(/\$/g, '\\$')}\\s*(\\+\\+|--|[-+*/]?=(?!=))`).test(s.slice(m.index + m[0].length)));
    if (!ms.length) return null;
    const m = pick(r, ms);
    return at(s, m.index, 3, 'const');
  },
  // A property called as if it were a method.
  length(s, r) {
    const ms = all(s, /\.length\b(?!\s*\()/);
    if (!ms.length) return null;
    const m = pick(r, ms);
    return at(s, m.index, 7, '.length()');
  },
};
// How often each kind is tried first (the misspellings and wrong names are what people make most).
const ORDER = ['typo', 'typo', 'typo', 'wrongId', 'wrongId', 'wrongName', 'wrongName', 'bracket', 'quote', 'constant', 'length'];

// Where a page's script is: its JS part, or the inline scripts of its HTML. Each is { part, from, to }.
function scripts(parts) {
  const out = [];
  if (parts.js.trim()) out.push({ part: 'js', from: 0, to: parts.js.length });
  for (const m of parts.html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi)) {
    if (/\bsrc\s*=/i.test(m[1]) || (/\btype\s*=/i.test(m[1]) && !/javascript|module/i.test(m[1])) || !m[2].trim()) continue;
    const from = m.index + m[0].indexOf('>') + 1;
    out.push({ part: 'html', from, to: from + m[2].length });
  }
  return out;
}

function withBug(parts, r) {
  const places = scripts(parts);
  if (!places.length) return null;
  const tried = new Set();
  for (let k = 0; k < 6; k++) {
    const kind = pick(r, ORDER);
    if (tried.has(kind)) continue;
    tried.add(kind);
    const p = pick(r, places);
    const text = parts[p.part];
    const s = text.slice(p.from, p.to);
    const bad = BUGS[kind](s, r);
    if (bad === null || bad === s) continue;
    return { kind, parts: { ...parts, [p.part]: text.slice(0, p.from) + bad + text.slice(p.to) } };
  }
  return null;
}

// The page run as the code page runs it, with what its console bridge says kept: the error lines, as the code page
// shows them (`text (JS line n)`), up to three, as its Fix button sends them.
async function errorsOf(browser, parts) {
  const page = await browser.newPage();
  page.on('dialog', (d) => d.dismiss().catch(() => {}));
  const { doc, jsLine } = pageOf(parts);
  // On the first line, before the bridge, so the page keeps its line numbers.
  const keep = '<script>window.__said=[];addEventListener("message",(e)=>{if(e.data&&e.data.codeView===1)__said.push(e.data)})</script>';
  const html = doc.replace('<script>(()=>{const show=', keep + '<script>(()=>{const show=');
  // Loaded from an address (not setContent, which writes it into the page and moves its lines), with nothing else
  // let in.
  await page.route('**/*', (q) => (q.request().url() === HOME ? q.fulfill({ contentType: 'text/html', body: html }) : q.abort()));
  let said = [];
  try {
    await Promise.race([
      (async () => {
        await page.goto(HOME, { waitUntil: 'load', timeout: LIMIT });
        await page.waitForTimeout(SETTLE);
        await page.evaluate(() => {
          for (const f of document.forms) f.addEventListener('submit', (e) => e.preventDefault());
          for (const b of [...document.querySelectorAll('button, input[type=button], input[type=submit], [onclick]')].slice(0, 12)) {
            try {
              b.click();
            } catch {}
          }
        });
        await page.waitForTimeout(SETTLE);
        said = await page.evaluate(() => window.__said);
      })(),
      new Promise((_, no) => setTimeout(() => no(new Error('busy')), LIMIT + 2 * SETTLE)),
    ]);
  } catch {
    said = await page.evaluate(() => window.__said ?? []).catch(() => []);
  }
  page.close({ runBeforeUnload: false }).catch(() => {});
  return said.filter((m) => m.kind === 'error').slice(0, 3).map((m) => {
    const line = Number(m.line) || 0;
    const where = line && jsLine && line >= jsLine ? `JS line ${line - jsLine + 1}` : line ? `HTML line ${line}` : '';
    return `${String(m.text).trim()}${where ? ` (${where})` : ''}`;
  });
}

// The question, as chat-app.js words it.
function question(parts, errors) {
  const blocks = ['html', 'css', 'js'].filter((k) => parts[k].trim()).map((k) => `\`\`\`${k}\n${parts[k].trim()}\n\`\`\``).join('\n\n');
  return `This code gives an error. Please fix it and give me the whole corrected code.\n\n${blocks}\n\nThe console says:\n${errors.map((e) => `- ${e.slice(0, 300)}`).join('\n')}`;
}

async function main() {
  const [input, output, many, seed = '1'] = process.argv.slice(2);
  if (!output) {
    console.error(readFileSync(new URL(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n'));
    process.exit(2);
  }
  const r = rng(Number(seed));
  const rows = readFileSync(input, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
  // Pages with a script, short enough, one to a reply.
  const pages = [];
  for (const row of rows) {
    const reply = row.messages.filter((m) => m.role === 'assistant').at(-1)?.content ?? '';
    const { blocks, open } = blocksOf(reply);
    if (open) continue;
    const gs = groupsOf(blocks).filter((g) => g.parts.html.trim() || g.parts.js.trim());
    if (gs.length !== 1) continue;
    const p = gs[0].parts;
    if (p.html.length + p.css.length + p.js.length > MOST || !scripts(p).length) continue;
    pages.push(p);
  }
  // Shuffled, then a bug in each until there are enough.
  for (let i = pages.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [pages[i], pages[j]] = [pages[j], pages[i]];
  }
  const browser = await chromium.launch();
  const out = [], kinds = {};
  let next = 0, tried = 0;
  const want = Number(many);
  await Promise.all(Array.from({ length: PARALLEL }, async () => {
    while (next < pages.length && out.length < want) {
      const p = pages[next++];
      const bug = withBug(p, r);
      if (!bug) continue;
      tried++;
      const errors = await errorsOf(browser, bug.parts);
      if (!errors.length || out.length >= want) continue;
      // Firefox and Chrome say "Uncaught TypeError: ...", Safari "TypeError: ...": both are asked.
      const said = r() < 0.35 ? errors.map((e) => e.replace(/^Uncaught /, '')) : errors;
      out.push({ messages: [{ role: 'user', content: question(bug.parts, said) }] });
      kinds[bug.kind] = (kinds[bug.kind] ?? 0) + 1;
    }
  }));
  await browser.close();
  writeFileSync(output, out.map((x) => JSON.stringify(x)).join('\n') + (out.length ? '\n' : ''));
  console.log(`${input}: ${rows.length} replies, ${pages.length} pages with a script; ${tried} bugs tried, ${out.length} made an error: ${JSON.stringify(kinds)}`);
}

await main();
