// What a program did when it was run and used, in words: the "real world" side of the intention-against-result
// experiment (2026-11-16, docs/packages.md, *An intention and what was made*). Each reply's page is loaded in headless
// Chromium and used as web_behave.mjs's probe uses one (left alone, clicked, arrow keys, a drag, text typed and a
// button pressed), and after each step what is on the page and what changed is written down.
//
//   node scripts/web_trace.mjs <conversations.jsonl | pack-answer file> <out.jsonl>     a line a row: { trace, works }
//
// The richer view (the same day; TRACE_PLAIN=1 for the first form): how the drawing moves while the page is left alone
// (four looks), numbers that count up or down, the words a canvas draws (fillText), each button and each arrow key
// tried by itself, whether a change goes on or happens once, sounds started and things saved.
//
// `works` is the probe's own rule on the same run (something shown, and something changed where the page is wired
// to), so the two can be compared without a second run. TRACE_PARALLEL pages at once (4).
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { pageToCheck, guardLoops, expectsChange } from '../front-end/code/page-check.js';
import { pageOf } from '../front-end/code/web-code.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url))('playwright');
const [file, out] = process.argv.slice(2);
if (!file || !out) throw new Error('usage: web_trace.mjs <conversations.jsonl> <out.jsonl> | web_trace.mjs file <page.html>');
// `file <page.html>`: one page from a file (the terminal agent's request check), its result printed as a line of
// JSON with the trace restated a claim a line (`claims`).
const ONE = file === 'file';
const rows = ONE ? [{ answer: '```html\n' + readFileSync(out, 'utf8').replace(/```/g, '` ` `') + '\n```' }] : readFileSync(file, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
const replies = rows.map((r) => r.answer ?? r.messages.findLast((m) => m.role === 'assistant').content);

// A trace as plain sentences, one claim each (as ~/contra/page_loop.py's claims_of and scripts/intent_beliefs.py).
const WHEN = [[/^Left alone$/, 'When the page is left alone'], [/^Clicked in the middle$/, 'When the page is clicked in the middle'], [/^Clicked top left$/, 'When the page is clicked at the top left'],
  [/^Arrow (\w+) held$/, 'When the $1 arrow key is held'], [/^Space held$/, 'When the space bar is held'], [/^Dragged across$/, 'When the mouse is dragged across the page'],
  [/^The (.+) button pressed$/, 'When the $1 button is pressed'], [/^(".*") typed and Enter$/, 'When $1 is typed and Enter is pressed']];
export function claimsOf(trace) {
  const lines = trace.split('\n'), out = [];
  const g = /Shows: (no words|"(.*?)")\. Buttons: (.*?)\. Fields: (.*?)\. (No canvas|A canvas[^.]*)\./.exec(lines[0]);
  if (g) {
    out.push(g[1] === 'no words' ? 'The page shows no words.' : `The page shows the words "${g[2]}".`);
    out.push(g[3] === 'none' ? 'The page has no buttons.' : `The page has these buttons: ${g[3]}.`);
    out.push(g[4] === 'none' ? 'The page has no fields to type in.' : `The page has these fields to type in: ${g[4]}.`);
    out.push(g[5] === 'No canvas' ? 'The page has no canvas.' : g[5].includes('blank') ? 'The page has a canvas with nothing drawn on it.' : 'The page has a canvas with something drawn on it.');
  } else if (lines[0].trim()) out.push(lines[0].trim());
  for (const line of lines.slice(1)) {
    if (line.startsWith('No errors') || !line.includes(': ')) continue;
    if (line.startsWith('Errors: ')) { out.push(`The page reports an error: ${line.slice(8)}`); continue; }
    const at = line.indexOf(': ');
    let when = line.slice(0, at);
    const pat = WHEN.find(([p]) => p.test(when));
    when = pat ? when.replace(pat[0], pat[1]) : `When ${when[0].toLowerCase()}${when.slice(1)}`;
    const what = line.slice(at + 2).replace(/ \([^)]*\)/g, '').replace(/\.$/, '').replace('it keeps changing: ', '').replace(', and it goes on changing', '; it goes on changing by itself');
    for (const piece of what.split('; ')) if (piece.trim()) out.push(`${when}, ${piece.trim()}.`);
  }
  return out;
}
const HOME = 'http://trace.test/';

// In the page: what it shows now.
const LOOK = () => {
  const shown = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const text = (document.body?.innerText ?? '').replace(/\s+/g, ' ').trim();
  const buttons = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter(shown).map((b) => (b.textContent || b.value || '').trim().slice(0, 20)).filter(Boolean);
  const inputs = [...document.querySelectorAll('input, textarea, select')].filter(shown).map((e) => `${e.tagName === 'INPUT' ? e.type : e.tagName.toLowerCase()}${e.placeholder ? ` "${e.placeholder.slice(0, 20)}"` : ''}${e.type === 'checkbox' || e.type === 'radio' ? (e.checked ? ' on' : ' off') : e.value ? ` = "${String(e.value).slice(0, 20)}"` : ''}`);
  const c = [...document.querySelectorAll('canvas')].filter((x) => x.width * x.height > 0).sort((a, b) => b.width * b.height - a.width * a.height)[0];
  let canvas = null;
  if (c) {
    let d = null;
    try { d = c.getContext('2d')?.getImageData(0, 0, c.width, c.height).data; } catch { d = null; }
    if (d) {
      const step = Math.max(1, Math.ceil(Math.sqrt((c.width * c.height) / 20000)));
      const px = [], count = new Map();
      for (let y = 0; y < c.height; y += step) for (let x = 0; x < c.width; x += step) {
        const i = 4 * (y * c.width + x), k = (d[i] >> 4) << 12 | (d[i + 1] >> 4) << 8 | (d[i + 2] >> 4) << 4 | (d[i + 3] >> 4);
        px.push(k);
        count.set(k, (count.get(k) ?? 0) + 1);
      }
      const bg = [...count].sort((a, b) => b[1] - a[1])[0][0];
      // Where the drawing is: the box around what isn't background, in tenths of the canvas.
      const cols = Math.ceil(c.width / step), rowsN = Math.ceil(px.length / cols), t = (v, n) => Math.round((10 * v) / Math.max(1, n));
      let x0 = 1e9, x1 = -1, y0 = 1e9, y1 = -1, drawn = 0, sx = 0, sy = 0;
      px.forEach((k, i) => { if (k !== bg) { drawn++; const x = i % cols, y = (i / cols) | 0; sx += x; sy += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } });
      canvas = { w: c.width, h: c.height, px, cx: drawn ? (100 * sx) / drawn / cols : -1, cy: drawn ? (100 * sy) / drawn / Math.max(1, rowsN) : -1, drawn: Math.round((100 * drawn) / px.length), colours: [...count].filter(([, n]) => n > px.length / 500).length,
        box: drawn ? `${t(x0, cols)}-${t(x1, cols)} across, ${t(y0, rowsN)}-${t(y1, rowsN)} down` : '' };
    } else canvas = { w: c.width, h: c.height, px: null, drawn: -1, colours: 0, box: '' };
  }
  const els = [...document.body.querySelectorAll('*:not(script):not(style)')].filter(shown).length;
  const style = document.body ? getComputedStyle(document.body).backgroundColor : '';
  const seen = window.__seen ?? { words: [], sounds: 0, saved: [] };
  const drew = [...new Set(seen.words.slice(-40))].slice(-8).join(' | ').slice(0, 160);
  seen.words.length = 0;
  return { title: document.title, text, buttons, inputs, canvas, els, style, drew, sounds: seen.sounds, saved: [...new Set(seen.saved)].slice(0, 4), html: document.body?.innerHTML.length ?? 0, dom: document.body?.innerHTML ?? '' };
};

const words = (s) => s.split(' ').filter(Boolean);
const RICH = !process.env.TRACE_PLAIN;
// The numbers in what is shown (a time as its seconds), to say which way one went.
const numbers = (s) => [...s.matchAll(/\d+(?::\d+)+(?:\.\d+)?|\d+(?:\.\d+)?/g)].map((m) => ({ said: m[0], n: m[0].includes(':') ? m[0].split(':').reduce((a, x) => 60 * a + Number(x), 0) : Number(m[0]) }));
function counted(a, b) {
  const p = numbers(a), q = numbers(b);
  if (!p.length || p.length !== q.length) return '';
  const i = p.findIndex((x, k) => x.said !== q[k].said);
  return i < 0 ? '' : `a number goes ${q[i].n > p[i].n ? 'up' : 'down'} (${p[i].said} to ${q[i].said})`;
}
// Which way the drawing's middle went between two looks ('' where it stayed within 1.5% of the canvas).
function moved(a, b) {
  if (!a.canvas || !b.canvas || a.canvas.cx < 0 || b.canvas.cx < 0) return '';
  const dx = b.canvas.cx - a.canvas.cx, dy = b.canvas.cy - a.canvas.cy;
  const way = [Math.abs(dx) >= 1.5 ? (dx > 0 ? 'right' : 'left') : '', Math.abs(dy) >= 1.5 ? (dy > 0 ? 'down' : 'up') : ''].filter(Boolean).join(' and ');
  return way ? `the drawing moves ${way}` : '';
}
// What changed between two looks, in words ('' for nothing).
function changeOf(a, b) {
  const said = [];
  if (a.canvas?.px && b.canvas?.px && a.canvas.px.length === b.canvas.px.length) {
    const n = a.canvas.px.filter((k, i) => k !== b.canvas.px[i]).length, share = (100 * n) / a.canvas.px.length;
    if (share >= 0.05) said.push(`the picture changes (${share < 1 ? 'under 1' : Math.round(share)}% of it${b.canvas.drawn !== a.canvas.drawn ? `, ${a.canvas.drawn}% to ${b.canvas.drawn}% drawn` : ''}${b.canvas.box !== a.canvas.box && b.canvas.box ? `, now ${b.canvas.box}` : ''})`);
  }
  if (RICH) {
    const m = moved(a, b);
    if (m) said.push(m);
    const n = counted(`${a.text} ${a.drew}`, `${b.text} ${b.drew}`);
    if (n) said.push(n);
    if (b.drew && a.drew !== b.drew && !n) said.push(`the canvas now says "${b.drew.slice(0, 80)}"`);
    if (b.sounds > a.sounds) said.push('a sound starts');
    if (b.saved.join() !== a.saved.join() && b.saved.length) said.push(`saved under ${b.saved.join(', ')}`);
  }
  if (a.text !== b.text) {
    const was = new Map(), now = new Map();
    for (const w of words(a.text)) was.set(w, (was.get(w) ?? 0) + 1);
    for (const w of words(b.text)) now.set(w, (now.get(w) ?? 0) + 1);
    const added = words(b.text).filter((w) => (now.get(w) ?? 0) > (was.get(w) ?? 0)), gone = words(a.text).filter((w) => (was.get(w) ?? 0) > (now.get(w) ?? 0));
    const cut = (l) => [...new Set(l)].slice(0, 12).join(' ').slice(0, 90);
    said.push(`the words change${added.length ? `: new "${cut(added)}"` : ''}${gone.length ? `${added.length ? ',' : ':'} gone "${cut(gone)}"` : ''}`);
  }
  if (a.buttons.join('|') !== b.buttons.join('|')) said.push(`buttons now ${b.buttons.slice(0, 8).join(', ') || 'none'}`);
  if (a.inputs.join('|') !== b.inputs.join('|')) said.push(`fields now ${b.inputs.slice(0, 6).join(', ') || 'none'}`);
  if (a.style !== b.style) said.push(`the background goes from ${a.style} to ${b.style}`);
  if (a.title !== b.title) said.push(`the title becomes "${b.title.slice(0, 40)}"`);
  if (!said.length && a.dom !== b.dom) said.push(`the page changes (${b.els - a.els >= 0 ? '+' : ''}${b.els - a.els} things shown)`);
  return said.join('; ');
}

const first = (l) => `Title: ${l.title.slice(0, 50) || 'none'}. `
  + `Shows: ${l.text ? `"${l.text.slice(0, 260)}"` : 'no words'}. `
  + `Buttons: ${l.buttons.slice(0, 10).join(', ') || 'none'}. Fields: ${l.inputs.slice(0, 8).join(', ') || 'none'}. `
  + (l.canvas ? `A canvas ${l.canvas.w} by ${l.canvas.h}${l.canvas.drawn < 0 ? '' : l.canvas.drawn ? `, ${l.canvas.drawn}% drawn in ${l.canvas.colours} colours, ${l.canvas.box}` : ', blank'}. ` : 'No canvas. ')
  + (RICH && l.drew ? `The canvas says "${l.drew}". ` : '')
  + `${l.els} things shown.`;

async function trace(browser, parts) {
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message.split('\n')[0].slice(0, 90)));
  page.on('dialog', (d) => { errors.push(`a dialog: "${d.message().slice(0, 60)}"`); d.dismiss().catch(() => {}); });
  // The program with its loops guarded (a program that never returns would hang the page), `__lg` as page-check has it.
  const guard = '<script>(()=>{let n=0,beat=0,seen=-1,since=0;setInterval(()=>{beat++},50);window.__lg=()=>{if((++n&255)===0){const t=performance.now();if(seen!==beat){seen=beat;since=t}else if(t-since>500)throw new Error("a loop that never ends")}return false};window.__seen={words:[],sounds:0,saved:[]};const C=CanvasRenderingContext2D.prototype;for(const k of ["fillText","strokeText"]){const f=C[k];C[k]=function(t){if(__seen.words.length<400)__seen.words.push(String(t).slice(0,40));return f.apply(this,arguments)}}for(const A of [window.AudioContext,window.webkitAudioContext,window.Audio]){if(!A)continue}const O=window.OscillatorNode&&OscillatorNode.prototype,B=window.AudioBufferSourceNode&&AudioBufferSourceNode.prototype;for(const P of [O,B]){if(!P)continue;const st=P.start;P.start=function(){__seen.sounds++;return st.apply(this,arguments)}}const pl=HTMLMediaElement.prototype.play;HTMLMediaElement.prototype.play=function(){__seen.sounds++;try{return pl.apply(this,arguments)}catch(e){return Promise.resolve()}};try{const si=Storage.prototype.setItem;Storage.prototype.setItem=function(k){__seen.saved.push(String(k).slice(0,20));return si.apply(this,arguments)}}catch(e){}})()</script>';
  const g = { css: parts.css, js: guardLoops(parts.js ?? ''), html: (parts.html ?? '').replace(/(<script\b(?![^>]*\bsrc\s*=)[^>]*>)([\s\S]*?)(<\/script\s*>)/gi, (m, a, b, c) => a + guardLoops(b) + c) };
  const { doc } = pageOf(g, { bridge: false });
  const at = /<head\b[^>]*>/i.exec(doc) ?? /<html\b[^>]*>/i.exec(doc) ?? /<!doctype\b[^>]*>/i.exec(doc);
  const html = at ? doc.slice(0, at.index + at[0].length) + guard + doc.slice(at.index + at[0].length) : guard + doc;
  await page.route('**/*', (r) => (r.request().url() === HOME ? r.fulfill({ contentType: 'text/html', body: html }) : r.abort()));
  const lines = [];
  let looks = [], changed = false;
  const look = async () => { const l = await page.evaluate(LOOK); looks.push(l); return l; };
  const step = async (name, f) => {
    const before = looks.at(-1);
    await f();
    const c = changeOf(before, await look());
    if (c) changed = true;
    lines.push(`${name}: ${c || 'nothing changes'}.`);
  };
  const work = (async () => {
    await page.goto(HOME, { waitUntil: 'load', timeout: 5000 });
    const started = await page.evaluate(() => {
      for (const b of document.querySelectorAll('button, input[type=button]')) if (/start|play|begin|new game/i.test(b.textContent || b.value)) { const was = (b.textContent || b.value).trim().slice(0, 20); b.click(); return was; }
      return '';
    });
    await page.waitForTimeout(300);
    lines.push(first(await look()) + (started ? ` (${started} pressed first.)` : ''));
    if (!RICH) await step('Left alone', () => page.waitForTimeout(400));
    else {
      // Four looks, 150 ms apart: what goes on by itself, and which way.
      const from = looks.at(-1), seen = [];
      for (let k = 0; k < 4; k++) { await page.waitForTimeout(150); seen.push(changeOf(looks.at(-1), await look())); }
      const all = changeOf(from, looks.at(-1)), n = seen.filter(Boolean).length;
      const ways = seen.map((c) => /the drawing moves ([a-z ]+?)(;|$)/.exec(c)?.[1] ?? '').filter(Boolean);
      const turn = new Set(ways).size > 1 ? ', changing direction' : '';
      if (n) changed = true;
      lines.push(`Left alone: ${n === 0 ? 'nothing changes' : `${n === 4 ? 'it keeps changing' : n === 1 ? 'it changes once' : 'it changes now and then'}${turn}: ${all || seen.find(Boolean)}`}.`);
    }
    const r = await page.evaluate(() => {
      const c = [...document.querySelectorAll('canvas')].filter((x) => x.width * x.height > 0).sort((a, b) => b.width * b.height - a.width * a.height)[0];
      const b = c ? c.getBoundingClientRect() : { left: 0, top: 0, width: innerWidth, height: innerHeight };
      return { x: b.left, y: b.top, w: b.width || innerWidth, h: b.height || innerHeight };
    });
    const p = (fx, fy) => [r.x + fx * r.w, r.y + fy * r.h];
    // In the richer view an action is looked at twice: at once, and a little later (does it go on?).
    const act = async (name, f) => {
      if (!RICH) return step(name, f);
      const before = looks.at(-1);
      await f();
      await page.waitForTimeout(120);
      const c = changeOf(before, await look());
      await page.waitForTimeout(330);
      const later = changeOf(looks.at(-1), await look());
      if (c || later) changed = true;
      lines.push(`${name}: ${c || 'nothing changes'}${c && later ? ', and it goes on changing' : !c && later ? `; a moment later ${later}` : ''}.`);
    };
    if (!RICH) await step('Clicked in three places', async () => { for (const [fx, fy] of [[0.3, 0.3], [0.5, 0.5], [0.7, 0.6]]) { await page.mouse.click(...p(fx, fy)); await page.waitForTimeout(60); } await page.waitForTimeout(200); });
    else {
      await act('Clicked in the middle', () => page.mouse.click(...p(0.5, 0.5)));
      await act('Clicked top left', () => page.mouse.click(...p(0.3, 0.3)));
    }
    if (!RICH) await step('Arrow keys right and down', async () => { await page.keyboard.press('ArrowRight'); await page.keyboard.press('ArrowDown'); await page.waitForTimeout(400); });
    else {
      for (const k of ['ArrowRight', 'ArrowLeft', 'ArrowUp', 'Space']) await act(`${k === 'Space' ? 'Space' : k.replace('Arrow', 'Arrow ').toLowerCase().replace('arrow', 'Arrow')} held`, async () => { await page.keyboard.down(k === 'Space' ? ' ' : k); await page.waitForTimeout(150); await page.keyboard.up(k === 'Space' ? ' ' : k); });
    }
    await (RICH ? act : step)('Dragged across', async () => { await page.mouse.move(...p(0.3, 0.7)); await page.mouse.down(); await page.mouse.move(...p(0.6, 0.7), { steps: 12 }); await page.mouse.up(); await page.waitForTimeout(100); });
    const box = await page.$('input[type=text]:visible, input:not([type]):visible, textarea:visible');
    if (box) await (RICH ? act : step)('"Buy milk" typed and Enter', async () => { await box.click().catch(() => {}); await page.keyboard.type('Buy milk'); await page.keyboard.press('Enter'); await page.waitForTimeout(150); });
    if (RICH) {
      // Each button by itself, as it is labelled now (four at most; one pressed twice says whether it toggles).
      const labels = (await page.evaluate(() => [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter((b) => b.getBoundingClientRect().width > 0).map((b) => (b.textContent || b.value || '').trim().slice(0, 20)))).slice(0, 4);
      for (let k = 0; k < labels.length; k++) {
        await act(`The ${labels[k] || 'unnamed'} button pressed`, () => page.evaluate((i) => { [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter((b) => b.getBoundingClientRect().width > 0)[i]?.click(); }, k));
      }
      const end = looks.at(-1);
      if (end.sounds) lines.push(`Sounds started: ${end.sounds}.`);
      if (end.saved.length) lines.push(`Saved in the browser under: ${end.saved.join(', ')}.`);
    } else {
    const label = await page.evaluate(() => {
      const bs = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter((b) => b.getBoundingClientRect().width > 0);
      const b = bs.find((x) => /add|save|submit|\+/i.test(x.textContent || x.value)) ?? bs[0];
      return b ? (b.textContent || b.value || 'a button').trim().slice(0, 20) : null;
    });
    if (label !== null) await step(`The ${label} button pressed`, async () => {
      await page.evaluate(() => {
        const bs = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter((b) => b.getBoundingClientRect().width > 0);
        (bs.find((x) => /add|save|submit|\+/i.test(x.textContent || x.value)) ?? bs[0])?.click();
      });
      await page.waitForTimeout(200);
    });
    }
  })();
  let hung = false;
  try { await Promise.race([work, new Promise((_, no) => setTimeout(() => no(new Error('still busy after 20 s')), 20000))]); }
  catch (e) { errors.push(e.message.split('\n')[0].slice(0, 90)); hung = /busy|Timeout|crash/i.test(e.message); }
  page.close({ runBeforeUnload: false }).catch(() => {});
  if (errors.length) lines.push(`Errors: ${[...new Set(errors)].slice(0, 3).join(' | ')}.`);
  else lines.push('No errors.');
  const shows = looks.some((l) => l.els > 0 && (l.text || l.canvas?.drawn > 0 || l.buttons.length || l.inputs.length));
  const real = errors.filter((e) => !e.startsWith('a dialog'));
  return { trace: lines.join('\n'), works: !real.length && shows && (changed || !expectsChange(parts)), hung };
}

let browser = await chromium.launch();
const results = new Array(replies.length);
let next = 0, done = 0;
await Promise.all(Array.from({ length: Number(process.env.TRACE_PARALLEL ?? 4) }, async () => {
  for (let i = next++; i < replies.length; i = next++) {
    const parts = pageToCheck(replies[i]);
    if (!parts) results[i] = { trace: 'No page: the reply has no HTML page, or its code was cut off.', works: false };
    else {
      results[i] = await Promise.race([trace(browser, parts), new Promise((ok) => setTimeout(() => ok({ trace: 'The page never finished loading.', works: false, hung: true }), 30000))])
        .catch((e) => ({ trace: `The page could not be run: ${e.message.split('\n')[0].slice(0, 80)}.`, works: false }));
    }
    if (++done % 200 === 0) console.error(`${done} of ${replies.length}`);
  }
}));
await browser.close().catch(() => {});
if (ONE) {
  console.log(JSON.stringify({ ...results[0], claims: claimsOf(results[0].trace) }));
  process.exit(0);
}
writeFileSync(out, results.map((r) => JSON.stringify(r)).join('\n') + '\n');
console.log(`${replies.length} programs: ${results.filter((r) => r.works).length} work, ${results.filter((r) => r.hung).length} never finished`);
