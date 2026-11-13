// Whether a program an answer writes works: each page is run in headless Chromium as the chat's code page would
// build it (front-end/code/web-code.js), something is done to it (wait, click, drag, keys) and it is watched (2026-11-04).
// web_check.mjs says only whether a page throws, and web_bench.py whether the code has the parts asked for: the user's
// own bouncing balls in the chat passed both and drew nothing.
//
//   node scripts/web_behave.mjs prompts <folder>       -> <folder>/js/train.jsonl, the prompts, for pack-answer
//                                                         (--data <folder>/js --train-split) or pack-distill
//   node scripts/web_behave.mjs score <answers.jsonl>... [--show]
//       pack-answer's answers ({question, answer, package}) or pack-distill's ({messages}): for each prompt and
//       setup, how many answers' programs work; --show prints why each one failed. BEHAVE_DEBUG=1 prints each
//       page's counts, BEHAVE_SHOTS=<path prefix> saves a screenshot at each snap, BEHAVE_PARALLEL pages at once (6).
//
// Two of the prompts are held out of every web package's data (the user's bouncing balls and Snake); the other six
// are kinds of program the data has (fireworks, pong, ...) in words of their own. A canvas is read back (the largest
// one, sampled on a grid of about 30,000 points); a page without one is watched through its DOM.
import { mkdirSync, readFileSync, writeFileSync } from 'fs';
import { createRequire } from 'module';
import { blocksOf, groupsOf, pageOf } from '../front-end/code/web-code.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const PARALLEL = Number(process.env.BEHAVE_PARALLEL ?? 6);
const HOME = 'http://page.test/';

// Each step: ['wait', ms] | ['snap', name] | ['click', x, y] | ['drag', x0, y0, x1, y1] | ['move', x0, y0, x1, y1]
// | ['key', name], positions as fractions of the main canvas (or of the window). `works` reads the snaps.
const PROMPTS = [
  { id: 'balls', held: true, prompt: 'Make a bouncing ball simulation on a canvas with gravity, friction, and click-to-add more balls.',
    steps: [['wait', 300], ['snap', 'a'], ['wait', 400], ['snap', 'b'], ['click', 0.3, 0.3], ['click', 0.5, 0.4], ['click', 0.7, 0.3],
      ['wait', 150], ['snap', 'c'], ['wait', 300], ['snap', 'd']],
    works: (s) => s.drawn('d') && (s.changed('a', 'b') || s.changed('c', 'd')) && s.grew('b', 'c'),
    needs: 'balls that move, and more of them after three clicks' },
  { id: 'snake', held: true, prompt: 'Build Snake in a single HTML file with a score, game over screen, and keyboard controls.',
    steps: [['wait', 300], ['snap', 'a'], ['key', 'ArrowDown'], ['wait', 500], ['key', 'ArrowRight'], ['wait', 500], ['snap', 'b'],
      ['wait', 400], ['snap', 'c']],
    works: (s) => s.drawn('b') && (s.changed('a', 'b') || s.changed('b', 'c')),
    needs: 'a game that moves after arrow keys' },
  { id: 'fireworks', prompt: 'Make fireworks on a canvas that burst wherever I click.',
    steps: [['wait', 300], ['snap', 'a'], ['click', 0.5, 0.5], ['wait', 200], ['snap', 'b'], ['wait', 250], ['snap', 'c']],
    works: (s) => s.drawn('b') && s.changed('a', 'b', 20) && s.changed('b', 'c'),
    needs: 'a burst after a click that keeps moving' },
  { id: 'paint', prompt: 'Make a drawing app on a canvas: hold the mouse button and drag to draw.',
    steps: [['wait', 300], ['snap', 'a'], ['drag', 0.3, 0.5, 0.7, 0.5], ['wait', 100], ['snap', 'b']],
    works: (s) => s.grew('a', 'b', 10),
    needs: 'a line where the mouse was dragged' },
  { id: 'starfield', prompt: 'Make a starfield animation on a canvas, with stars flying toward the viewer.',
    steps: [['wait', 300], ['snap', 'a'], ['wait', 400], ['snap', 'b']],
    works: (s) => s.drawn('b') && s.changed('a', 'b'),
    needs: 'stars that move' },
  { id: 'clock', prompt: 'Draw an analog clock on a canvas with hour, minute and second hands that move in real time.',
    steps: [['wait', 300], ['snap', 'a'], ['wait', 1100], ['snap', 'b']],
    works: (s) => s.drawn('b') && s.changed('a', 'b', 3),
    needs: 'a clock whose second hand moves' },
  { id: 'pong', prompt: 'Make a Pong game on a canvas where my paddle follows the mouse and the other paddle is the computer.',
    steps: [['wait', 300], ['snap', 'a'], ['move', 0.1, 0.2, 0.1, 0.8], ['wait', 300], ['snap', 'b'], ['wait', 300], ['snap', 'c']],
    works: (s) => s.drawn('c') && s.changed('a', 'b') && s.changed('b', 'c', 3),
    needs: 'a game whose ball moves and whose paddle follows the mouse' },
  { id: 'orbits', prompt: 'Make a canvas animation of planets orbiting a sun.',
    steps: [['wait', 300], ['snap', 'a'], ['wait', 500], ['snap', 'b']],
    works: (s) => s.drawn('b') && s.changed('a', 'b'),
    needs: 'planets that move' },
];

// None of the 8 is about text, and a canvas whose only change is its score (a Snake of nonsense whose "Score: n" counts
// up every frame) passed: text drawn on their canvases is drawn as nothing (fillText and strokeText do nothing), so
// what has to change is the drawing. Not for GENERIC, which a typing game or a timer should pass.
for (const p of PROMPTS) p.noText = true;

// For any program, without a prompt of its own (training data): it is waited on, clicked, given keys, dragged on,
// typed into and its first button pressed, and it works if it shows something and something changes on the way.
const GENERIC = {
  id: 'any',
  steps: [['wait', 300], ['snap', 'a'], ['wait', 400], ['snap', 'b'], ['click', 0.3, 0.3], ['click', 0.5, 0.5], ['click', 0.7, 0.6],
    ['wait', 200], ['snap', 'c'], ['key', 'ArrowRight'], ['key', 'ArrowDown'], ['wait', 400], ['snap', 'd'],
    ['drag', 0.3, 0.7, 0.6, 0.7], ['wait', 100], ['snap', 'e'], ['type', 'Buy milk'], ['button'], ['wait', 200], ['snap', 'f']],
  works: (s) => ['a', 'b', 'c', 'd', 'e', 'f'].some((x) => s.drawn(x)) && ['ab', 'bc', 'cd', 'de', 'ef'].some(([x, y]) => s.changed(x, y)),
  needs: 'anything that changes',
};

// In the page: a snap of the largest canvas (samples on a grid) or of the DOM, kept under a name, and the counts
// that `works` reads.
const PROBE = () => {
  const snaps = {};
  const canvas = () => [...document.querySelectorAll('canvas')].filter((c) => c.width * c.height > 0).sort((a, b) => b.width * b.height - a.width * a.height)[0];
  window.__rect = () => {
    const c = canvas();
    const r = c ? c.getBoundingClientRect() : { left: 0, top: 0, width: innerWidth, height: innerHeight };
    return { x: r.left, y: r.top, w: r.width || innerWidth, h: r.height || innerHeight };
  };
  window.__snap = (name) => {
    const c = canvas();
    let d = null;
    try { d = c?.getContext('2d')?.getImageData(0, 0, c.width, c.height).data; } catch {}
    if (d) {
      const step = Math.max(1, Math.ceil(Math.sqrt((c.width * c.height) / 30000)));
      const px = [];
      for (let y = 0; y < c.height; y += step) for (let x = 0; x < c.width; x += step) {
        const i = 4 * (y * c.width + x);
        px.push([d[i], d[i + 1], d[i + 2], d[i + 3]]);
      }
      // The background is the commonest colour (a corner may be drawn on).
      const count = new Map();
      for (const p of px) count.set(p.join(), (count.get(p.join()) ?? 0) + 1);
      const bg = [...count].sort((a, b) => b[1] - a[1])[0][0].split(',').map(Number);
      const far = (p, q) => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) + Math.abs(p[3] - q[3]) > 40;
      snaps[name] = { canvas: true, px, drawn: px.filter((p) => far(p, bg)).length, far };
    } else {
      const els = [...document.body.querySelectorAll('*:not(script):not(style)')];
      const seen = els.filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; });
      snaps[name] = { canvas: false, dom: document.body.innerHTML, drawn: seen.length };
    }
    return snaps[name].drawn;
  };
  window.__changed = (a, b) => {
    const p = snaps[a], q = snaps[b];
    if (!p || !q) return 0;
    if (p.canvas && q.canvas && p.px.length === q.px.length) return p.px.filter((x, i) => p.far(x, q.px[i])).length;
    return p.dom === q.dom ? 0 : 999;
  };
  window.__drawn = (a) => snaps[a]?.drawn ?? 0;
};

let shots = 0;
async function runPage(browser, parts, spec) {
  const shot = shots++;
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message.split('\n')[0]));
  page.on('dialog', (d) => d.dismiss().catch(() => {}));
  // Loaded from an address, as web_fix.mjs does, so its errors keep the page's line numbers; what the code page's
  // console bridge says is kept, for the question its Fix with tiny-ai would send.
  const { doc, jsLine } = pageOf(parts);
  const noText = spec.noText ? 'CanvasRenderingContext2D.prototype.fillText=CanvasRenderingContext2D.prototype.strokeText=function(){};' : '';
  const keep = `<script>${noText}window.__said=[];addEventListener("message",(e)=>{if(e.data&&e.data.codeView===1)__said.push(e.data)})</script>`;
  const html = doc.replace('<script>(()=>{const show=', keep + '<script>(()=>{const show=');
  await page.route('**/*', (r) => (r.request().url() === HOME ? r.fulfill({ contentType: 'text/html', body: html })
    : ['fetch', 'xhr'].includes(r.request().resourceType()) ? r.continue() : r.abort()));
  const counts = { drawn: {}, changed: {} };
  // A page stuck in a loop never answers: asked for a second at most.
  const said = async () => {
    const m = await Promise.race([page.evaluate(() => window.__said ?? []).catch(() => []), new Promise((ok) => setTimeout(() => ok([]), 1000))]);
    return m.filter((x) => x.kind === 'error').slice(0, 3).map((x) => {
      const line = Number(x.line) || 0;
      const where = line && jsLine && line >= jsLine ? `JS line ${line - jsLine + 1}` : line ? `HTML line ${line}` : '';
      return `${String(x.text).trim()}${where ? ` (${where})` : ''}`;
    });
  };
  let console_ = [];
  const work = (async () => {
    await page.goto(HOME, { waitUntil: 'load', timeout: 5000 });
    await page.evaluate(PROBE);
    // A game may wait for its Start button.
    await page.evaluate(() => {
      for (const b of document.querySelectorAll('button, input[type=button]')) if (/start|play|begin|new game/i.test(b.textContent || b.value)) { b.click(); break; }
    });
    for (const [what, ...a] of spec.steps) {
      const r = ['click', 'drag', 'move'].includes(what) ? await page.evaluate(() => window.__rect()) : null;
      const at = (fx, fy) => [r.x + fx * r.w, r.y + fy * r.h];
      if (what === 'wait') await page.waitForTimeout(a[0]);
      else if (what === 'snap') {
        counts.drawn[a[0]] = await page.evaluate((n) => window.__snap(n), a[0]);
        if (process.env.BEHAVE_SHOTS) await page.screenshot({ path: `${process.env.BEHAVE_SHOTS}-${spec.id}-${shot}-${a[0]}.png` });
      }
      else if (what === 'click') { await page.mouse.click(...at(a[0], a[1])); await page.waitForTimeout(60); }
      else if (what === 'key') await page.keyboard.press(a[0]);
      else if (what === 'type') {
        // The first box to type in, then Enter.
        const box = await page.$('input[type=text]:visible, input:not([type]):visible, textarea:visible');
        if (box) { await box.click().catch(() => {}); await page.keyboard.type(a[0]); await page.keyboard.press('Enter'); }
      } else if (what === 'button') {
        await page.evaluate(() => {
          const bs = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter((b) => b.getBoundingClientRect().width > 0);
          (bs.find((b) => /add|save|submit|\+/i.test(b.textContent || b.value)) ?? bs[0])?.click();
        });
      }
      else {
        const [x0, y0] = at(a[0], a[1]), [x1, y1] = at(a[2], a[3]);
        await page.mouse.move(x0, y0);
        if (what === 'drag') await page.mouse.down();
        await page.mouse.move(x1, y1, { steps: 12 });
        if (what === 'drag') await page.mouse.up();
      }
    }
    const names = spec.steps.filter((s) => s[0] === 'snap').map((s) => s[1]);
    for (const a of names) for (const b of names) if (a < b) counts.changed[a + b] = await page.evaluate(([x, y]) => window.__changed(x, y), [a, b]);
    console_ = await said();
  })();
  try {
    await Promise.race([work, new Promise((_, no) => setTimeout(() => no(new Error('still busy after 10 s')), 10000))]);
  } catch (e) {
    errors.push(e.message.split('\n')[0]);
    console_ = await said();
  }
  page.close({ runBeforeUnload: false }).catch(() => {});
  if (errors.length) return { works: false, why: `error: ${errors[0].slice(0, 70)}`, console: console_.length ? console_ : errors.slice(0, 3) };
  const s = {
    drawn: (a) => (counts.drawn[a] ?? 0) > 0,
    changed: (a, b, min = 5) => (counts.changed[a < b ? a + b : b + a] ?? 0) >= min,
    grew: (a, b, min = 20) => (counts.drawn[b] ?? 0) >= (counts.drawn[a] ?? 0) + min,
  };
  if (process.env.BEHAVE_DEBUG) console.error(spec.id, JSON.stringify(counts));
  if (spec.works(s)) return { works: true, why: 'works' };
  const anything = Object.values(counts.drawn).some((n) => n > 0);
  return { works: false, why: anything ? `not ${spec.needs}` : 'nothing drawn' };
}

async function check(browser, text, spec) {
  const { blocks, open } = blocksOf(text);
  const pages = groupsOf(open ? blocks.slice(0, -1) : blocks).filter((g) => g.parts.html.trim() || g.parts.js.trim());
  if (!pages.length) return { works: false, why: open ? 'cut off' : 'no page' };
  // The answer's main program: its largest page.
  const size = (g) => g.parts.html.length + g.parts.css.length + g.parts.js.length;
  const parts = pages.reduce((a, b) => (size(b) > size(a) ? b : a)).parts;
  return { ...(await runPage(browser, parts, spec)), parts };
}

// The question the code page's Fix with tiny-ai sends (front-end/chat/chat-app.js).
function fixQuestion(parts, errors) {
  const blocks = ['html', 'css', 'js'].filter((k) => String(parts[k] ?? '').trim()).map((k) => `\`\`\`${k}\n${String(parts[k]).trim()}\n\`\`\``).join('\n\n');
  return `This code gives an error. Please fix it and give me the whole corrected code.\n\n${blocks}\n\nThe console says:\n${errors.slice(0, 3).map((t) => `- ${String(t).slice(0, 300)}`).join('\n')}`;
}

const readJsonl = (f) => readFileSync(f, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));

async function main() {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === 'prompts') {
    mkdirSync(`${args[0]}/js`, { recursive: true });
    writeFileSync(`${args[0]}/js/train.jsonl`, PROMPTS.map((p) => JSON.stringify({ messages: [{ role: 'user', content: p.prompt }] })).join('\n') + '\n');
    console.log(`${PROMPTS.length} prompts in ${args[0]}/js/train.jsonl`);
    return;
  }
  if (cmd === 'page') {
    // One HTML file as it is on disk (the coding agent's check of a page it wrote, agent/): its local scripts and
    // stylesheets are put inline, it is run and used as `probe` does, and the result is one line of JSON:
    // {works, why, console}.
    const { dirname, join } = await import('path');
    const { existsSync } = await import('fs');
    const dir = dirname(args[0]);
    const local = (name) => (/^[a-z]+:|^\/\//i.test(name) ? null : join(dir, name.split(/[?#]/)[0]));
    let html = readFileSync(args[0], 'utf8');
    html = html.replace(/<script\b([^>]*)\bsrc=["']([^"']+)["']([^>]*)>\s*<\/script>/gi, (all, a, src, b) => {
      const f = local(src);
      return f && existsSync(f) ? `<script${a}${b}>\n${readFileSync(f, 'utf8')}\n</script>` : all;
    });
    html = html.replace(/<link\b[^>]*\bhref=["']([^"']+\.css)["'][^>]*>/gi, (all, href) => {
      const f = local(href);
      return f && existsSync(f) ? `<style>\n${readFileSync(f, 'utf8')}\n</style>` : all;
    });
    const browser = await chromium.launch();
    const r = await check(browser, '```html\n' + html + '\n```', GENERIC);
    await browser.close();
    console.log(JSON.stringify({ works: !!r.works, why: r.why ?? null, console: (r.console ?? []).slice(0, 3) }));
    return;
  }
  if (cmd === 'probe') {
    // Training conversations ({messages}): kept when the last reply's program does something (GENERIC).
    const [src, dst] = args;
    const rows = readJsonl(src);
    const browser = await chromium.launch();
    const res = new Array(rows.length);
    let next = 0;
    await Promise.all(Array.from({ length: PARALLEL }, async () => {
      while (next < rows.length) {
        const i = next++;
        const reply = rows[i].messages.filter((m) => m.role === 'assistant').at(-1)?.content ?? '';
        res[i] = await check(browser, reply, GENERIC);
      }
    }));
    await browser.close();
    const kept = rows.filter((_, i) => res[i].works);
    writeFileSync(dst, kept.map((r) => JSON.stringify(r)).join('\n') + (kept.length ? '\n' : ''));
    const why = {};
    for (const r of res) if (!r.works) { const k = r.why.slice(0, 50); why[k] = (why[k] ?? 0) + 1; }
    console.log(`${src}: kept ${kept.length} of ${rows.length}`);
    // PROBE_WHY=<file>: each conversation's result, a line each ({works, why}), for scripts/web_repair.py.
    if (process.env.PROBE_WHY) writeFileSync(process.env.PROBE_WHY, res.map((r) => JSON.stringify({ works: !!r.works, why: r.why ?? null, console: (r.console ?? []).slice(0, 3) })).join('\n') + '\n');
    for (const [k, n] of Object.entries(why).sort((a, b) => b[1] - a[1]).slice(0, 10)) console.log(`  ${n}  ${k}`);
    return;
  }
  if (cmd === 'fixround') {
    // One round of fixing as the chat's Fix with tiny-ai would: <state> is pack-answer's answers to the prompts (round
    // 0) or the last round's state; <fixes> pack-answer's answers to the last round's questions (or -). Each item's
    // answer becomes its fix's answer, every item is checked, and the ones whose page throws get the question.
    const [stateIn, fixes, stateOut, qDir] = args;
    const items = readJsonl(stateIn).map((r, i) => ({ id: r.id ?? i, prompt: r.prompt ?? r.question, answer: r.answer, package: r.package, rounds: r.rounds ?? 0, asked: r.asked ?? null }));
    if (fixes !== '-') {
      const by = new Map(readJsonl(fixes).map((r) => [r.question.trim(), r.answer]));
      for (const it of items) if (it.asked && by.has(it.asked.trim())) { it.answer = by.get(it.asked.trim()); it.rounds++; }
    }
    const browser = await chromium.launch();
    const res = new Array(items.length);
    let next = 0;
    await Promise.all(Array.from({ length: PARALLEL }, async () => {
      while (next < items.length) {
        const i = next++;
        const spec = PROMPTS.find((p) => p.prompt.trim() === items[i].prompt.trim());
        res[i] = spec ? await check(browser, items[i].answer, spec) : { works: false, why: 'not a prompt' };
      }
    }));
    await browser.close();
    const questions = [];
    items.forEach((it, i) => {
      it.works = res[i].works;
      it.why = res[i].why;
      it.asked = !res[i].works && res[i].console?.length && res[i].parts ? fixQuestion(res[i].parts, res[i].console) : null;
      if (it.asked) questions.push({ messages: [{ role: 'user', content: it.asked }] });
    });
    writeFileSync(stateOut, items.map((it) => JSON.stringify(it)).join('\n') + '\n');
    mkdirSync(`${qDir}/js`, { recursive: true });
    writeFileSync(`${qDir}/js/train.jsonl`, questions.map((q) => JSON.stringify(q)).join('\n') + (questions.length ? '\n' : ''));
    const works = items.filter((it) => it.works).length;
    console.log(`${works}/${items.length} work; ${questions.length} throw and get a fix question`);
    for (const p of PROMPTS) {
      const mine = items.filter((it) => it.prompt.trim() === p.prompt.trim());
      if (mine.length) console.log(`  ${p.id.padEnd(10)} ${mine.filter((it) => it.works).length}/${mine.length}`);
    }
    return;
  }
  if (cmd !== 'score') throw new Error('usage: web_behave.mjs prompts <folder> | score <answers.jsonl>... [--show] | fixround <state> <fixes|-> <state out> <questions folder>');
  const show = args.includes('--show');
  const files = args.filter((a) => a !== '--show');
  const rows = files.flatMap((f) => readJsonl(f).map((r, n) => {
    const q = r.question ?? r.messages?.find((m) => m.role === 'user')?.content ?? '';
    const answer = r.answer ?? r.messages?.filter((m) => m.role === 'assistant').at(-1)?.content ?? '';
    // Answers of several runs share package names: each is told by its file's folder when more than one file is read
    // (by its file's name when two share a folder).
    const who = r.package ? r.package.split('/').slice(-2).join('/') : r.messages ? 'teacher' : 'base';
    const sameFolder = new Set(files.map((x) => x.split('/').at(-2))).size < files.length;
    const where = sameFolder ? f.split('/').at(-1).replace(/\.jsonl$/, '') : f.split('/').at(-2);
    const setup = files.length > 1 ? `${where}:${who}` : who;
    return { spec: PROMPTS.find((p) => p.prompt.trim() === q.trim()), answer, setup, file: f, n };
  })).filter((r) => r.spec);
  const browser = await chromium.launch();
  const res = new Array(rows.length);
  let next = 0;
  await Promise.all(Array.from({ length: PARALLEL }, async () => {
    while (next < rows.length) {
      const i = next++;
      res[i] = await check(browser, rows[i].answer, rows[i].spec);
    }
  }));
  await browser.close();
  // BEHAVE_OUT=<file>: each answer's result ({file, n: its line, prompt, works, why}).
  if (process.env.BEHAVE_OUT) writeFileSync(process.env.BEHAVE_OUT, rows.map((r, i) => JSON.stringify({ file: r.file, n: r.n, prompt: r.spec.id, works: !!res[i].works, why: res[i].why ?? null })).join('\n') + '\n');
  const setups = [...new Set(rows.map((r) => r.setup))].sort();
  console.log(['prompt', ...setups].map((x, i) => (i ? x.padStart(Math.max(12, x.length + 2)) : x.padEnd(16))).join(''));
  for (const p of PROMPTS) {
    const cells = setups.map((s) => {
      const mine = rows.map((r, i) => [r, res[i]]).filter(([r]) => r.spec === p && r.setup === s);
      return mine.length ? `${mine.filter(([, x]) => x.works).length}/${mine.length}` : '-';
    });
    console.log([`${p.id}${p.held ? ' (held out)' : ''}`.padEnd(16), ...cells.map((c, i) => c.padStart(Math.max(12, setups[i].length + 2)))].join(''));
  }
  const total = setups.map((s) => {
    const mine = res.filter((_, i) => rows[i].setup === s);
    return `${mine.filter((x) => x.works).length}/${mine.length}`;
  });
  console.log(['all'.padEnd(16), ...total.map((c, i) => c.padStart(Math.max(12, setups[i].length + 2)))].join(''));
  if (show) for (const s of setups) {
    console.log(`\n${s}`);
    const why = {};
    rows.forEach((r, i) => { if (r.setup === s && !res[i].works) { const k = `${r.spec.id}: ${res[i].why}`; why[k] = (why[k] ?? 0) + 1; } });
    for (const [k, n] of Object.entries(why).sort()) console.log(`  ${n}  ${k}`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
