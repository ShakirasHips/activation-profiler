// Runs the HTML, CSS and JavaScript in answers in a browser (headless Chromium, from front-end/tests' Playwright),
// as the chat's code page would: each page an answer's blocks make (front-end/code/web-code.js's groupsOf and
// pageOf) is loaded with the network cut off, its buttons are clicked once, and an uncaught error, a page that
// shows nothing, or one still busy after a few seconds fails it.
//
//   node scripts/web_check.mjs filter <in.jsonl> <out.jsonl>
//       Teacher conversations ({messages}): keeps those whose reply has no code that fails (a reply with no code,
//       a concept explained in words, is kept), and leaves out replies cut off inside a code block.
//   node scripts/web_check.mjs score <answers.jsonl>...
//       pack-answer's answers ({domain, question, answer, package}): by domain and setup (package or base), how many
//       answers have code to run and how many of those ran cleanly.
//   node scripts/web_check.mjs one <file>   One reply's text, to see what happens to it.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { groupsOf, pageOf } from '../front-end/code/web-code.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const PARALLEL = 8;
const SETTLE = 400;
const LIMIT = 5000;

/** A reply's fenced code blocks ({ lang, code }), read as the chat's md.js reads them, and whether a block was left
 *  open (the reply cut off inside it). */
export function blocksOf(text) {
  const lines = text.split('\n'), blocks = [];
  const FENCE = /^[ \t]*```/;
  for (let i = 0; i < lines.length; i++) {
    if (!FENCE.test(lines[i])) continue;
    const lang = /^[ \t]*```[ \t]*([\w+#.-]*)/.exec(lines[i])[1];
    const body = [];
    for (i++; i < lines.length && !FENCE.test(lines[i]); i++) body.push(lines[i]);
    if (i >= lines.length) return { blocks, open: true };
    blocks.push({ lang, code: body.join('\n') });
  }
  return { blocks, open: false };
}

// One page in a fresh tab: what failed, or null.
async function runPage(browser, parts) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message.split('\n')[0]));
  page.on('dialog', (d) => d.dismiss().catch(() => {}));
  await page.route('**/*', (r) => r.abort());
  const work = (async () => {
    await page.setContent(pageOf(parts, { bridge: false }).doc, { waitUntil: 'load', timeout: LIMIT });
    await page.waitForTimeout(SETTLE);
    const shown = await page.evaluate(() => {
      const b = document.body;
      return !!b && (b.innerText.trim().length > 0 || b.querySelector('*:not(script):not(style)') !== null);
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
  if (parts.html.trim() && !shown) return 'shows nothing';
  return null;
}

/** What happens to one reply: { pages, failed: [reasons], open }. */
async function check(browser, text) {
  const { blocks, open } = blocksOf(text);
  const pages = groupsOf(blocks).filter((g) => g.parts.html.trim() || g.parts.js.trim());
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
        const key = `${r.domain}\t${r.package ? r.package.split('/').pop() : 'base'}`;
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
