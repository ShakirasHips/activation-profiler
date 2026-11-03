// Runs the HTML, CSS and JavaScript in answers in a browser (headless Chromium, from front-end/tests' Playwright),
// as the chat's code page would: each page an answer's blocks make (front-end/code/web-code.js's groupsOf and
// pageOf, with the code page's stand-in storage) is loaded with only its fetches let out, its buttons are clicked
// once, and an uncaught error, a page that shows nothing (and logs nothing), or one still busy after a few seconds
// fails it.
//
//   node scripts/web_check.mjs filter <in.jsonl> <out.jsonl>
//       Teacher conversations ({messages}): keeps those whose reply has no code that fails (a reply with no code,
//       a concept explained in words, is kept), and leaves out replies cut off inside a code block.
//   node scripts/web_check.mjs score <answers.jsonl>...
//       pack-answer's answers ({domain, question, answer, package}): by domain and setup (package or base), how many
//       answers have code to run and how many of those ran cleanly.
//   node scripts/web_check.mjs pairs <answers.jsonl> <out folder>
//       pack-answer's answers with --samples (each question's in a row): for DPO (pack-dpo), each question where one
//       answer's code ran cleanly and another's failed or was cut off gives { domain, question, chosen, rejected },
//       into <out folder>/<domain>.jsonl.
//   node scripts/web_check.mjs one <file>   One reply's text, to see what happens to it.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { blocksOf, groupsOf, pageOf } from '../front-end/code/web-code.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const PARALLEL = 8;
const SETTLE = 400;
const LIMIT = 5000;

// One page in a fresh tab: what failed, or null.
async function runPage(browser, parts) {
  const page = await browser.newPage();
  const errors = [];
  let logged = 0;
  page.on('pageerror', (e) => errors.push(e.message.split('\n')[0]));
  page.on('console', () => logged++);
  page.on('dialog', (d) => d.dismiss().catch(() => {}));
  // What the page fetches (an API's data) goes out, as it would from the code page; everything else (images,
  // stylesheets, libraries) is cut off.
  await page.route('**/*', (r) => (['fetch', 'xhr'].includes(r.request().resourceType()) ? r.continue() : r.abort()));
  const work = (async () => {
    // As the code page runs it: with its console messages and the stand-in storage.
    await page.setContent(pageOf(parts).doc, { waitUntil: 'load', timeout: LIMIT });
    await page.waitForTimeout(SETTLE);
    // Something to see: text, an element, or a background of its own (a gradient demo is all background).
    const shown = await page.evaluate(() => {
      const b = document.body;
      if (!b) return false;
      if (b.innerText.trim().length > 0 || b.querySelector('*:not(script):not(style)') !== null) return true;
      return [b, document.documentElement].some((e) => {
        const s = getComputedStyle(e);
        return s.backgroundImage !== 'none' || !/^(rgba\(0, 0, 0, 0\)|transparent)$/.test(s.backgroundColor);
      });
    });
    // Each button once (forms are kept from leaving the page), then a moment for what it starts.
    await page.evaluate(() => {
      for (const f of document.forms) f.addEventListener('submit', (e) => e.preventDefault());
      for (const b of [...document.querySelectorAll('button, input[type=button], input[type=submit], [onclick]')].slice(0, 12)) {
        try {
          b.click();
        } catch {}
      }
    });
    await page.waitForTimeout(SETTLE);
    return shown;
  })();
  let shown = true;
  try {
    shown = await Promise.race([work, new Promise((_, no) => setTimeout(() => no(new Error('busy')), LIMIT))]);
  } catch (e) {
    errors.push(/busy|Timeout/i.test(e.message) ? 'still busy after 5 s' : e.message.split('\n')[0]);
  }
  page.close({ runBeforeUnload: false }).catch(() => {});
  if (errors.length) return errors[0];
  // A page that shows nothing but writes to the console (a JavaScript example) shows what it does there.
  if (parts.html.trim() && !shown && !logged) return 'shows nothing';
  return null;
}

/** What happens to one reply: { pages, failed: [reasons], open }. */
async function check(browser, text) {
  const { blocks, open } = blocksOf(text);
  // A block cut off is left out (the reply counts as cut off), as it would never run whole.
  const pages = groupsOf(open ? blocks.slice(0, -1) : blocks).filter((g) => g.parts.html.trim() || g.parts.js.trim());
  const failed = [];
  for (const g of pages) {
    const why = await runPage(browser, g.parts);
    if (why) failed.push(why);
  }
  return { pages: pages.length, failed, open };
}

async function pool(items, fn) {
  const out = new Array(items.length);
  let next = 0, done = 0;
  await Promise.all(Array.from({ length: PARALLEL }, async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
      if (++done % 200 === 0) process.stderr.write(`${done}/${items.length}\n`);
    }
  }));
  return out;
}

const readJsonl = (f) => readFileSync(f, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
const pct = (a, b) => (b ? `${((100 * a) / b).toFixed(1)}%` : '-');

async function main() {
  const [cmd, ...args] = process.argv.slice(2);
  const browser = await chromium.launch();
  try {
    if (cmd === 'filter') {
      const rows = readJsonl(args[0]);
      const reply = (r) => r.messages.filter((m) => m.role === 'assistant').at(-1)?.content ?? '';
      const res = await pool(rows, (r) => check(browser, reply(r)));
      const kept = rows.filter((_, i) => !res[i].open && !res[i].failed.length);
      writeFileSync(args[1], kept.map((r) => JSON.stringify(r)).join('\n') + (kept.length ? '\n' : ''));
      const withCode = res.filter((r) => r.pages).length, open = res.filter((r) => r.open).length;
      const failed = res.filter((r) => !r.open && r.failed.length);
      const why = {};
      for (const r of failed) for (const w of r.failed) why[w.slice(0, 60)] = (why[w.slice(0, 60)] ?? 0) + 1;
      console.log(`${args[0]}: ${rows.length} replies, ${withCode} with code to run; kept ${kept.length}; ` +
        `left out ${open} cut off in a code block and ${failed.length} whose code failed`);
      for (const [w, n] of Object.entries(why).sort((a, b) => b[1] - a[1]).slice(0, 8)) console.log(`  ${n}  ${w}`);
    } else if (cmd === 'score') {
      const rows = args.flatMap(readJsonl);
      const res = await pool(rows, (r) => check(browser, r.answer ?? ''));
      const by = new Map();
      rows.forEach((r, i) => {
        // The package's folder and name (runs/packs-web/html-r2 -> packs-web/html-r2): versions share a name.
        const key = `${r.domain}\t${r.package ? r.package.split('/').slice(-2).join('/') : 'base'}`;
        const s = by.get(key) ?? { n: 0, code: 0, ran: 0, open: 0 };
        s.n++;
        if (res[i].open) s.open++;
        if (res[i].pages) {
          s.code++;
          if (!res[i].failed.length && !res[i].open) s.ran++;
        }
        by.set(key, s);
      });
      console.log('domain\tsetup\tanswers\twith code\tran cleanly\tcut off');
      for (const [k, s] of [...by].sort()) console.log(`${k}\t${s.n}\t${s.code}\t${s.ran} (${pct(s.ran, s.code)})\t${s.open}`);
    } else if (cmd === 'pairs') {
      const rows = readJsonl(args[0]);
      const res = await pool(rows, (r) => check(browser, r.answer ?? ''));
      const ran = (x) => x.pages > 0 && !x.open && !x.failed.length;
      const bad = (x) => x.open || (x.pages > 0 && x.failed.length > 0);
      const by = new Map();
      rows.forEach((r, i) => {
        const k = `${r.domain}\t${r.question}`;
        if (!by.has(k)) by.set(k, { domain: r.domain, question: r.question, ran: [], bad: [] });
        const g = by.get(k);
        if (ran(res[i])) g.ran.push(r.answer);
        else if (bad(res[i])) g.bad.push(r.answer);
      });
      const out = new Map(), asked = new Map();
      for (const g of by.values()) {
        asked.set(g.domain, (asked.get(g.domain) ?? 0) + 1);
        if (!g.ran.length || !g.bad.length) continue;
        // The shortest of each, so as many as can fit in pack-dpo's window.
        const short = (a) => a.reduce((x, y) => (y.length < x.length ? y : x));
        if (!out.has(g.domain)) out.set(g.domain, []);
        out.get(g.domain).push({ domain: g.domain, question: g.question, chosen: short(g.ran), rejected: short(g.bad) });
      }
      mkdirSync(args[1], { recursive: true });
      for (const d of asked.keys()) {
        const ps = out.get(d) ?? [];
        writeFileSync(`${args[1]}/${d}.jsonl`, ps.map((x) => JSON.stringify(x)).join('\n') + (ps.length ? '\n' : ''));
        console.log(`${d}: ${asked.get(d)} questions, ${ps.length} with an answer whose code ran and one whose code failed`);
      }
    } else if (cmd === 'one') {
      console.log(JSON.stringify(await check(browser, readFileSync(args[0], 'utf8')), null, 1));
    } else {
      console.error(readFileSync(new URL(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n'));
      process.exitCode = 2;
    }
  } finally {
    await browser.close();
  }
}

await main();
