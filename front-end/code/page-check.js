// Whether a page a reply wrote works, tried on the device before the reader has to (2026-11-15). The JavaScript
// package's first answer works for about 83 of 200 requests for a program and one of four answers for about 136
// (docs/packages.md, the joint-embedding term's last table), so the chat runs each page it is given in a hidden
// sandboxed frame, uses it as scripts/web_behave.mjs's probe does (waits, clicks, arrow keys, a drag, text typed and
// a button pressed) and asks for the reply again when the page throws, shows nothing, or is wired to do something
// and nothing changes. The probe there drives a real mouse and keyboard through Playwright; here the events are
// made in the page (scripts/page_check.mjs compares the two on the same programs).
import { blocksOf, groupsOf, pageOf } from './web-code.js';
import { asNode, forNode } from './node-shim.js';

/** The page a reply's code makes that is worth trying: its largest one with HTML, null where the reply has none
 *  or its last block was cut off (written again, a cut-off reply runs out of room again). */
export function pageToCheck(text) {
  const { blocks, open } = blocksOf(text);
  if (open) return null;
  const pages = groupsOf(blocks).filter((g) => g.parts.html.trim());
  if (!pages.length) return null;
  const size = (g) => g.parts.html.length + g.parts.css.length + g.parts.js.length;
  return pages.reduce((a, b) => (size(b) > size(a) ? b : a)).parts;
}

/** A reply's JavaScript to run where it has no page: its largest JavaScript block, null where the reply has a page
 *  (pageToCheck's), none, or a block cut off. A program for Node (it asks for a module, the file system or the
 *  process, or is written with import and export lines) is run with stand-ins for those (node-shim.js): its files
 *  in memory, its tests run, and `before` (the reply before this one in the conversation) the file it may ask for. */
export function scriptToCheck(text, before = null, after = '') {
  const js = scriptOf(text);
  if (js === null) return null;
  if (forNode(js)) return asNode(js, before === null ? null : scriptOf(before), after);
  return after ? `${js}\n;{\n${after}\n}` : js;
}

/** The first printed line that is JavaScript's own complaint, not the program's (one it caught and printed, then
 *  carried on): a mistake in the code, so the run counts as failed. Each browser words these its own way: Chromium
 *  "Cannot read properties of undefined", Firefox "can't access property "includes", this.LEVELS is undefined" (the
 *  user's, 2026-11-17: not seen as an error, so never sent back), Safari "undefined is not an object". */
const SLIP = new RegExp([
  /\b(TypeError|ReferenceError|SyntaxError)\b/, /is not a function|is not defined|is not iterable|is not a constructor/,
  /Cannot read propert|Cannot set propert|Cannot access '|Cannot find module|Assignment to constant/,
  /can't access property|can't access lexical declaration|invalid assignment to const|can't convert (undefined|null) to object|has no properties/,
  /Error:.*[\w$.\][()]+ is (undefined|null)\b/,
  /is not an object \(evaluating|Can't find variable|Attempted to assign to readonly property/,
].map((r) => r.source).join('|'));
export const slipOf = (lines) => lines.find((l) => SLIP.test(l)) ?? null;

/** That JavaScript as the reply wrote it (what is sent back to be mended, not the copy that is run). */
export function scriptOf(text) {
  const { blocks, open } = blocksOf(text);
  if (open || groupsOf(blocks).some((g) => g.parts.html.trim())) return null;
  const scripts = blocks.filter((b) => /^(js|javascript|mjs|cjs|node)$/i.test(b.lang) && b.code.trim()).map((b) => b.code);
  return scripts.length ? scripts.reduce((a, b) => (b.length > a.length ? b : a)) : null;
}

/** Whether the page's code is wired to do something: a handler, a listener or a timer. A page with none (a card,
 *  a layout) is right when it shows and never changes. */
export function expectsChange({ html = '', js = '' }) {
  const code = `${js}\n${[...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi)].map((m) => m[1]).join('\n')}`;
  return /\baddEventListener\s*\(|\brequestAnimationFrame\s*\(|\bsetInterval\s*\(|\bsetTimeout\s*\(|\.on[a-z]+\s*=[^=]/.test(code)
    || /<[a-z][^>]*\son[a-z]+\s*=/i.test(html);
}

/** Whether a request asks for something that moves or answers when used. */
export function wantsChange(asked = '') {
  return /\b(click\w*|press\w*|tap|drag\w*|hover\w*|typ(e|es|ing)|toggl\w*|animat\w*|mov(e|es|ing)|spin\w*|bounc\w*|fall(s|ing)?|flicker\w*|glow\w*|scroll\w*|count(er|s|down|ing)?|timer|stopwatch|clock|game|play\w*|interactive|slider|calculat\w*|rain|fad(e|es|ing)|rotat\w*|blink\w*|puls\w*|when (i|you|the user))\b/i.test(asked);
}

/** Whether a page can move or answer with no script: a CSS animation or transition, a state the reader sets, or
 *  an element that works by itself. */
export function movesAlone({ html = '', css = '' }) {
  return /@keyframes|\banimation(-name)?\s*:|\btransition\s*:|:(hover|checked|focus|active|target)\b|<(marquee|details|video|audio|animate\w*)\b/i.test(`${css}\n${html}`);
}

// Scanning JavaScript far enough to find a loop's brackets: where the string, template, comment or regular
// expression at `i` ends, or -1 where none starts there. `prev` is the last thing of the code before it.
const REGEX_AFTER = /(^|[=(,;:!&|?{}[+\-*%<>~^])$|\b(return|typeof|case|do|else|in|of|void|throw|new|delete)$/;
function skipText(code, i, prev) {
  const c = code[i], d = code[i + 1];
  if (c === '/' && d === '/') { const e = code.indexOf('\n', i); return e < 0 ? code.length : e; }
  if (c === '/' && d === '*') { const e = code.indexOf('*/', i + 2); return e < 0 ? code.length : e + 2; }
  if (c === '"' || c === "'") {
    for (let j = i + 1; j < code.length; j++) {
      if (code[j] === '\\') j++;
      else if (code[j] === c || code[j] === '\n') return j + 1;
    }
    return code.length;
  }
  if (c === '`') {
    for (let j = i + 1; j < code.length; j++) {
      if (code[j] === '\\') j++;
      else if (code[j] === '`') return j + 1;
      else if (code[j] === '$' && code[j + 1] === '{') { j = closing(code, j + 1).end; if (j < 0) return code.length; }
    }
    return code.length;
  }
  if (c === '/' && REGEX_AFTER.test(prev)) {
    let set = false;
    for (let j = i + 1; j < code.length; j++) {
      if (code[j] === '\\') j++;
      else if (code[j] === '\n') return -1;
      else if (code[j] === '[') set = true;
      else if (code[j] === ']') set = false;
      else if (code[j] === '/' && !set) return j + 1;
    }
  }
  return -1;
}

// The bracket that closes the one at `open` ({ end: its index, or -1 }), and the semicolons directly inside.
function closing(code, open) {
  const semis = [];
  let depth = 0, prev = '';
  for (let j = open; j < code.length; j++) {
    const e = skipText(code, j, prev);
    if (e >= 0) { prev = 'x'; j = e - 1; continue; }
    const c = code[j];
    if (c === '(' || c === '[' || c === '{') depth++;
    else if (c === ')' || c === ']' || c === '}') { if (--depth === 0) return { end: j, semis }; }
    else if (c === ';' && depth === 1) semis.push(j);
    if (/\S/.test(c)) prev = /[\w$]/.test(c) ? (/[\w$]$/.test(prev) ? prev + c : c) : c;
  }
  return { end: -1, semis };
}

/** JavaScript with every `while` and `for (;;)` asking `__lg()` each time round, and every function and
 *  arrow function with a body as it starts (a recursion that never ends, too), which throws once the program has
 *  kept the page for half a second (the probe defines it): a program that never returns would hang the frame,
 *  and the chat's tab with it. Nothing else changes, and no line moves; code it can't follow is left as it is
 *  from there on. */
export function guardLoops(code) {
  let out = '', prev = '';
  for (let i = 0; i < code.length; i++) {
    const e = skipText(code, i, prev);
    if (e >= 0) { out += code.slice(i, e); prev = 'x'; i = e - 1; continue; }
    const c = code[i];
    if (c === '=' && code[i + 1] === '>') {
      const body = /^=>\s*\{/.exec(code.slice(i, i + 200));
      out += body ? `${body[0]}__lg();` : '=>';
      i += (body ? body[0].length : 2) - 1; prev = body ? '{' : '>';
      continue;
    }
    if (!/[A-Za-z_$]/.test(c)) {
      out += c;
      if (/\S/.test(c)) prev = /\d/.test(c) && /[\w$]$/.test(prev) ? prev + c : c;
      continue;
    }
    const word = /^[\w$]+/.exec(code.slice(i, i + 64))[0];
    const before = prev;
    out += word; i += word.length - 1; prev = word;
    if ((word !== 'while' && word !== 'for' && word !== 'function') || before.endsWith('.')) continue;
    const m = (word === 'function' ? /^\s*\*?\s*[\w$]*\s*\(/ : /^\s*\(/).exec(code.slice(i + 1, i + 300));
    if (!m) continue;
    const open = i + m[0].length, { end, semis } = closing(code, open);
    if (end < 0) return out + code.slice(i + 1);
    const g = (a, b) => guardLoops(code.slice(a, b));
    if (word === 'function') {
      const body = /^\s*\{/.exec(code.slice(end + 1, end + 200));
      out += `${m[0]}${g(open + 1, end)})${body ? `${body[0]}__lg();` : ''}`;
      i = end + (body ? body[0].length : 0); prev = body ? '{' : ')';
      continue;
    }
    if (word === 'while') out += `${m[0]}__lg()||(${g(open + 1, end)}))`;
    else if (semis.length === 2) {
      const cond = code.slice(semis[0] + 1, semis[1]);
      out += `${m[0]}${g(open + 1, semis[0])};__lg()||(${cond.trim() ? guardLoops(cond) : 'true'});${g(semis[1] + 1, end)})`;
    } else out += `${m[0]}${g(open + 1, end)})`;
    i = end; prev = ')';
  }
  return out;
}

const SCRIPT = /(<script\b([^>]*)>)([\s\S]*?)(<\/script\s*>)/gi;
const guarded = ({ html = '', css = '', js = '' }) => ({
  css,
  js: guardLoops(js),
  html: html.replace(SCRIPT, (all, tag, attrs, body, close) =>
    (/\bsrc\s*=/i.test(attrs) || (/\btype\s*=/i.test(attrs) && !/\btype\s*=\s*["']?(module|text\/javascript|application\/javascript)/i.test(attrs)) ? all : tag + guardLoops(body) + close)),
});

const SNAPS = ['a', 'b', 'c', 'd', 'e', 'f'];

/** The verdict from what the frame said: its uncaught errors, each snap's count of things drawn and how much
 *  changed between one snap and the next (null: the frame never answered). */
export function verdictOf(parts, errors, counts, asked = '') {
  if (errors.length) return { works: false, why: `error: ${String(errors[0]).slice(0, 120)}`, errors: errors.slice(0, 3) };
  if (!counts) return { works: false, why: 'still busy', errors: [] };
  if (!SNAPS.some((s) => (counts.drawn[s] ?? 0) > 0)) return { works: false, why: 'nothing drawn', errors: [] };
  const changed = ['ab', 'bc', 'cd', 'de', 'ef'].some((p) => (counts.changed[p] ?? 0) >= 5);
  // A page with no script is right when it shows, unless the request was for something that moves or answers and
  // nothing in the page can (the chat's HTML and CSS packages write such pages).
  if (!changed && (expectsChange(parts) || (wantsChange(asked) && !movesAlone(parts)))) return { works: false, why: 'nothing that changes', errors: [] };
  return { works: true, why: 'works', errors: [] };
}

// What runs in the frame, before the page's own scripts: after the page has loaded it takes the steps and tells
// the chat what it saw. Kept free of line comments and of anything but plain statements: its text is put on one
// line, so the page's own lines keep their numbers.
function probe(token) {
  let turns = 0, beat = 0, seen = -1, since = 0;
  setInterval(() => { beat++; }, 50);
  window.__lg = () => {
    if ((++turns & 255) === 0) {
      const t = performance.now();
      if (seen !== beat) { seen = beat; since = t; }
      else if (t - since > 500) throw new Error('a loop that never ends');
    }
    return false;
  };
  const snaps = {};
  const canvas = () => [...document.querySelectorAll('canvas')].filter((c) => c.width * c.height > 0).sort((a, b) => b.width * b.height - a.width * a.height)[0];
  const rect = () => {
    const c = canvas();
    const r = c ? c.getBoundingClientRect() : { left: 0, top: 0, width: innerWidth, height: innerHeight };
    return { x: r.left, y: r.top, w: r.width || innerWidth, h: r.height || innerHeight };
  };
  const far = (p, q) => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) + Math.abs(p[3] - q[3]) > 40;
  const seenNow = () => {
    const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
    const boxes = [...document.querySelectorAll('input:not([type=button]):not([type=submit]):not([type=hidden]), textarea, select')].filter(vis);
    return {
      w: ((document.body && document.body.innerText) || '').replace(/\s+/g, ' ').trim(),
      buttons: [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter(vis).map((b) => (b.textContent || b.value || '').replace(/\s+/g, ' ').trim().slice(0, 20)).filter(Boolean).slice(0, 8),
      fields: boxes.length ? boxes.length + (boxes.length > 1 ? ' fields' : ' field') : '',
    };
  };
  const snap = (name) => {
    takeSnap(name);
    Object.assign(snaps[name], seenNow());
  };
  const takeSnap = (name) => {
    const c = canvas();
    let d = null;
    try { d = c && c.getContext('2d') && c.getContext('2d').getImageData(0, 0, c.width, c.height).data; } catch (e) { d = null; }
    if (d) {
      const step = Math.max(1, Math.ceil(Math.sqrt((c.width * c.height) / 30000)));
      const px = [];
      const count = new Map();
      for (let y = 0; y < c.height; y += step) for (let x = 0; x < c.width; x += step) {
        const i = 4 * (y * c.width + x);
        const p = [d[i], d[i + 1], d[i + 2], d[i + 3]];
        px.push(p);
        count.set(p.join(), (count.get(p.join()) || 0) + 1);
      }
      const bg = [...count].sort((a, b) => b[1] - a[1])[0][0].split(',').map(Number);
      snaps[name] = { px, drawn: px.filter((p) => far(p, bg)).length };
    } else {
      const seen = [...document.body.querySelectorAll('*:not(script):not(style)')].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; });
      const fields = [...document.querySelectorAll('input, textarea, select')].map((e) => (e.type === 'checkbox' || e.type === 'radio' ? e.checked : e.value)).join('\u0001');
      snaps[name] = { dom: [document.documentElement.className, document.body.className, document.body.getAttribute('style'), document.title, fields, document.body.innerHTML].join('\u0002'), drawn: seen.length };
    }
  };
  const told = (when, a, b) => {
    const p = snaps[a], q = snaps[b], bits = [];
    const was = p.w.split(' '), now = q.w.split(' ');
    const fresh = now.filter((x) => x && !was.includes(x)).slice(0, 6), gone = was.filter((x) => x && !now.includes(x)).slice(0, 6);
    const n0 = /-?\d+(\.\d+)?/.exec(p.w), n1 = /-?\d+(\.\d+)?/.exec(q.w);
    if (n0 && n1 && Number(n0[0]) !== Number(n1[0])) bits.push('a number goes ' + (Number(n1[0]) > Number(n0[0]) ? 'up' : 'down') + ' (' + n0[0] + ' to ' + n1[0] + ')');
    if (fresh.length || gone.length) bits.push('the words change:' + (fresh.length ? ' new "' + fresh.join(' ') + '"' : '') + (fresh.length && gone.length ? ',' : '') + (gone.length ? ' gone "' + gone.join(' ') + '"' : ''));
    const moved = changed(a, b) >= 5;
    if (moved && p.px && q.px) bits.push('the picture changes');
    else if (moved && !bits.length) bits.push('the page changes');
    return when + ', ' + (bits.length ? bits.join('; ') : 'nothing changes') + '.';
  };
  const changed = (a, b) => {
    const p = snaps[a], q = snaps[b];
    if (!p || !q) return 0;
    if (p.px && q.px && p.px.length === q.px.length) return p.px.filter((x, i) => far(x, q.px[i])).length;
    return p.dom !== undefined && p.dom === q.dom ? 0 : 999;
  };
  const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
  const at = (fx, fy) => { const r = rect(); return [r.x + fx * r.w, r.y + fy * r.h]; };
  const mouse = (type, x, y, buttons) => {
    const el = document.elementFromPoint(x, y) || document.body;
    const init = { bubbles: true, cancelable: true, composed: true, view: window, clientX: x, clientY: y, screenX: x, screenY: y, button: 0, buttons };
    if (type !== 'click') el.dispatchEvent(new PointerEvent(type.replace('mouse', 'pointer'), Object.assign({ pointerId: 1, pointerType: 'mouse', isPrimary: true }, init)));
    el.dispatchEvent(new MouseEvent(type, init));
    return el;
  };
  const click = (x, y) => {
    mouse('mousemove', x, y, 0);
    const el = mouse('mousedown', x, y, 1);
    if (el.focus) el.focus();
    mouse('mouseup', x, y, 0);
    mouse('click', x, y, 0);
  };
  const CODES = { ArrowRight: 39, ArrowDown: 40, Enter: 13 };
  const key = (name) => {
    const el = document.activeElement || document.body;
    const init = { key: name, code: name, keyCode: CODES[name], which: CODES[name], bubbles: true, cancelable: true, composed: true, view: window };
    const went = el.dispatchEvent(new KeyboardEvent('keydown', init));
    if (name === 'Enter') el.dispatchEvent(new KeyboardEvent('keypress', init));
    el.dispatchEvent(new KeyboardEvent('keyup', init));
    return went;
  };
  const sweep = async (x0, y0, x1, y1, held) => {
    mouse('mousemove', x0, y0, 0);
    if (held) mouse('mousedown', x0, y0, 1);
    for (let i = 1; i <= 12; i++) { mouse('mousemove', x0 + ((x1 - x0) * i) / 12, y0 + ((y1 - y0) * i) / 12, held ? 1 : 0); await wait(8); }
    if (held) mouse('mouseup', x1, y1, 0);
  };
  const shown = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const type = (text) => {
    const box = [...document.querySelectorAll('input[type=text], input:not([type]), textarea')].filter(shown)[0];
    if (!box) return;
    box.focus();
    const proto = box instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(box, text);
    box.dispatchEvent(new InputEvent('input', { bubbles: true, data: text, inputType: 'insertText' }));
    box.dispatchEvent(new Event('change', { bubbles: true }));
    if (key('Enter') && box.form && !(box instanceof HTMLTextAreaElement)) { try { box.form.requestSubmit(); } catch (e) { void e; } }
  };
  const press = () => {
    const bs = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter(shown);
    const b = bs.find((x) => /add|save|submit|\+/i.test(x.textContent || x.value)) || bs[0];
    if (b) b.click();
  };
  const run = async () => {
    for (const b of document.querySelectorAll('button, input[type=button]')) if (/start|play|begin|new game/i.test(b.textContent || b.value)) { b.click(); break; }
    await wait(300); snap('a');
    await wait(400); snap('b');
    for (const [fx, fy] of [[0.3, 0.3], [0.5, 0.5], [0.7, 0.6]]) { click(...at(fx, fy)); await wait(60); }
    await wait(200); snap('c');
    key('ArrowRight'); key('ArrowDown');
    await wait(400); snap('d');
    await sweep(...at(0.3, 0.7), ...at(0.6, 0.7), true);
    await wait(100); snap('e');
    type('Buy milk'); press();
    await wait(200); snap('f');
    const names = Object.keys(snaps), counts = { drawn: {}, changed: {} };
    for (const n of names) counts.drawn[n] = snaps[n].drawn;
    for (let i = 0; i + 1 < names.length; i++) counts.changed[names[i] + names[i + 1]] = changed(names[i], names[i + 1]);
    const claims = [];
    try {
      const first = snaps.a;
      claims.push(first.w ? 'The page shows the words "' + first.w.slice(0, 120) + '".' : 'The page shows no words.');
      claims.push(first.buttons.length ? 'The page has these buttons: ' + first.buttons.join(', ') + '.' : 'The page has no buttons.');
      claims.push(first.fields ? 'The page has ' + first.fields + ' to type in.' : 'The page has no fields to type in.');
      claims.push(!first.px ? 'The page has no canvas.' : first.drawn > 0 ? 'The page has a canvas with something drawn on it.' : 'The page has a canvas with nothing drawn on it.');
      const STEPS = [['a', 'b', 'When the page is left alone'], ['b', 'c', 'When the page is clicked'], ['c', 'd', 'When the right and down arrow keys are pressed'], ['d', 'e', 'When the mouse is dragged across the page'], ['e', 'f', 'When "Buy milk" is typed and a button pressed']];
      for (const [p, q, when] of STEPS) claims.push(told(when, p, q));
      const buttons = [...document.querySelectorAll('button, input[type=button], input[type=submit]')].filter(shown).slice(0, 4);
      for (const b of buttons) {
        const label = (b.textContent || b.value || '').replace(/\s+/g, ' ').trim().slice(0, 20);
        if (!label || !b.isConnected) continue;
        snap('g'); b.click();
        await wait(150); snap('h');
        claims.push(told('When the ' + label + ' button is pressed', 'g', 'h'));
      }
    } catch (e) { void e; }
    parent.postMessage({ pageCheck: token, counts, claims }, '*');
  };
  const go = () => run().catch((e) => parent.postMessage({ pageCheck: token, failed: String(e) }, '*'));
  if (document.readyState === 'complete') go();
  else addEventListener('load', go);
}

const oneLine = (f) => f.toString().replace(/\s*\n\s*/g, ' ');
let checks = 0;

/** The page with the probe in it: before the console bridge's script, which every page pageOf makes starts with. */
export function probedPage(parts, token) {
  const { doc } = pageOf(guarded(parts));
  const mark = '<script>(()=>{const show=';
  return doc.replace(mark, () => `<script>(${oneLine(probe)})(${JSON.stringify(token)})</script>${mark}`);
}

/** Runs the page `parts` make in a hidden frame and uses it: { works, why, errors }. About two seconds; a page
 *  that never answers is given `timeout` ms. The frame is in the window (a frame out of sight isn't drawn, and its
 *  animation frames don't come), under everything and unseen. */
export function checkPage(parts, { timeout = 8000, doc = document, asked = '' } = {}) {
  return new Promise((done) => {
    const token = `check-${Date.now()}-${checks++}`;
    const frame = doc.createElement('iframe');
    frame.setAttribute('sandbox', 'allow-scripts allow-forms');
    frame.setAttribute('aria-hidden', 'true');
    frame.tabIndex = -1;
    frame.style.cssText = 'position:fixed;left:0;top:0;width:800px;height:600px;border:0;opacity:0;pointer-events:none;z-index:-1';
    const errors = [], printed = [];
    let timer = null, claims = [];
    const end = (counts) => {
      clearTimeout(timer);
      removeEventListener('message', hear);
      frame.remove();
      // `claims`: what the probe saw, a sentence each (world.js judges the request's expectations against them).
      // `printed`: what the code wrote to the console (a script alone is judged by that).
      done({ ...verdictOf(parts, errors, counts, asked), claims, printed });
    };
    function hear(e) {
      if (e.source !== frame.contentWindow || !e.data) return;
      // Uncaught errors (they come with a line) and rejections nobody handled, not what the page itself logs.
      if (e.data.codeView === 1 && e.data.kind === 'error') {
        if (e.data.line !== undefined || String(e.data.text).startsWith('Uncaught (in promise)')) errors.push(String(e.data.text).trim());
        else if (printed.length < 60) printed.push(`error: ${String(e.data.text).trim().slice(0, 300)}`);
      }
      else if (e.data.codeView === 1 && typeof e.data.text === 'string') { if (printed.length < 60) printed.push(String(e.data.text).trim().slice(0, 300)); }
      else if (e.data.pageCheck === token) { claims = Array.isArray(e.data.claims) ? e.data.claims.map(String).slice(0, 16) : []; end(e.data.counts ?? null); }
    }
    addEventListener('message', hear);
    timer = setTimeout(() => end(null), timeout);
    frame.srcdoc = probedPage(parts, token);
    doc.body.append(frame);
  });
}


// A test of one thing asked for (world.js's TEST_SYSTEM; 2026-11-17): the model's `check(n, async () => { ... })`
// run among the program's own names, in a frame of its own, and its answer printed on a line that starts with this.
const CHECK_MARK = '__CHECK__';
// What a test may call, as text put before it. `check` prints "pass", "fail" with what the test gave back (or what
// its assert said), or "broken" with the error: a test that threw anything else says nothing about the program
// (it may have guessed a name wrong), so it counts as not tested.
const CHECK_TOOLS = String.raw`
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
const __show = (v) => { try { return (typeof v === 'string' ? v : JSON.stringify(v) ?? String(v)).slice(0, 160); } catch (e) { return String(v).slice(0, 160); } };
const check = (n, fn) => { (async () => {
  let out;
  try { const v = await fn(); out = v === true ? 'pass' : 'fail ' + (v === false || v === undefined || v === null ? '' : 'it gave ' + __show(v)); }
  catch (e) { out = (e && (e.name === 'AssertionError' || e.code === 'ERR_ASSERTION') ? 'fail ' : 'broken ') + __show(e && e.message !== undefined ? e.message : e); }
  console.log('__CHECK__ ' + n + ' ' + out);
})(); };`;
const PAGE_TOOLS = String.raw`
const el = (s) => (typeof s === 'string' ? document.querySelector(s) : s);
const all = (s) => [...document.querySelectorAll(s)];
const text = (s) => { const e = s === undefined ? document.body : el(s); if (!e) throw new Error('nothing matches ' + s); return (e.value !== undefined && e.tagName !== 'BUTTON' && !e.children.length && e.value !== '' ? String(e.value) : e.innerText || e.textContent || '').replace(/\s+/g, ' ').trim(); };
const button = (label) => [...document.querySelectorAll('button, input[type=button], input[type=submit], [role=button]')].find((b) => (b.textContent || b.value || '').replace(/\s+/g, ' ').trim().toLowerCase().includes(String(label).toLowerCase()));
const __el = (s) => { let e = null; if (typeof s !== 'string') e = s; else { try { e = document.querySelector(s); } catch (x) { e = null; } e = e || button(s); } if (!e) throw new Error('nothing matches ' + s); return e; };
const click = async (s) => { const e = __el(s); for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup']) e.dispatchEvent(new MouseEvent(t, { bubbles: true, cancelable: true, view: window })); e.click(); await wait(80); };
const type = async (s, words) => { const e = __el(s); e.focus(); const proto = e instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : e instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype; Object.getOwnPropertyDescriptor(proto, 'value').set.call(e, String(words)); e.dispatchEvent(new InputEvent('input', { bubbles: true, data: String(words), inputType: 'insertText' })); e.dispatchEvent(new Event('change', { bubbles: true })); await wait(30); };
const press = async (key, s) => { const e = s === undefined ? (document.activeElement || document.body) : __el(s); const init = { key, code: key.length === 1 ? 'Key' + key.toUpperCase() : key, bubbles: true, cancelable: true, view: window }; e.dispatchEvent(new KeyboardEvent('keydown', init)); e.dispatchEvent(new KeyboardEvent('keypress', init)); e.dispatchEvent(new KeyboardEvent('keyup', init)); if (key === 'Enter' && e.form) { try { e.form.requestSubmit(); } catch (x) { void x; } } await wait(80); };`;

// The loop guard's own function (the probe has it for a page that is tried; a frame with a test in it has no probe).
const LOOP_GUARD = '<script>(()=>{let turns=0,beat=0,seen=-1,since=0;setInterval(()=>{beat++},50);window.__lg=()=>{if((++turns&255)===0){const t=performance.now();if(seen!==beat){seen=beat;since=t}else if(t-since>500)throw new Error("a loop that never ends")}return false}})()</script>';
const withGuard = (doc) => { const mark = '<script>(()=>{const show='; return doc.replace(mark, () => LOOP_GUARD + mark); };

/** The reply's code with one test in it, as what the frame is given: a script (Node's stand-ins around it where it
 *  is for Node) with the test after its own lines, or the page with the test in a script after its own, run once
 *  the page has loaded. Null where the reply has neither. */
export function partsWithCheck(text, test, before = null) {
  const page = pageToCheck(text);
  if (page) {
    const doc = withGuard(pageOf(guarded(page)).doc);
    const lower = doc.toLowerCase();
    let i = lower.lastIndexOf('</body');
    if (i < 0) i = lower.lastIndexOf('</html');
    if (i < 0) i = doc.length;
    const code = `{${CHECK_TOOLS}${PAGE_TOOLS}\nconst __go = () => setTimeout(() => {\n${test}\n}, 300);\nif (document.readyState === 'complete') __go(); else addEventListener('load', __go);\n}`.replace(/<\/(script)/gi, '<\\/$1');
    return { doc: `${doc.slice(0, i)}<script>${code}</script>${doc.slice(i)}` };
  }
  // (In a Node program's wrapper a test's own `await import('fs')` is the stand-ins' too.)
  const js = scriptToCheck(text, before, `{${CHECK_TOOLS}\n${forNode(scriptOf(text) ?? '') ? test.replace(/\bimport\s*\(/g, '__import(') : test}\n}`);
  return js === null ? null : { doc: withGuard(pageOf(guarded({ html: '', css: '', js })).doc) };
}

/** Runs each of `tests` ([{ n, code }], world.js's parseTests) against the reply's code, each in a hidden frame of
 *  its own, all at once: [{ n, result: 'pass' | 'fail' | 'broken', said }] in the tests' order. One that printed
 *  no answer in `timeout` ms (it never ended, or wasn't JavaScript) is broken. */
export function runChecks(text, tests, { before = null, timeout = 4000, doc = document } = {}) {
  return Promise.all(tests.map((t) => new Promise((done) => {
    const made = partsWithCheck(text, t.code, before);
    if (!made) return done({ n: t.n, result: 'broken', said: 'nothing to run' });
    const frame = doc.createElement('iframe');
    frame.setAttribute('sandbox', 'allow-scripts allow-forms');
    frame.setAttribute('aria-hidden', 'true');
    frame.tabIndex = -1;
    frame.style.cssText = 'position:fixed;left:0;top:0;width:800px;height:600px;border:0;opacity:0;pointer-events:none;z-index:-1';
    let timer = null;
    const end = (result, said) => {
      clearTimeout(timer);
      removeEventListener('message', hear);
      frame.remove();
      done({ n: t.n, result, said });
    };
    function hear(e) {
      if (e.source !== frame.contentWindow || !e.data || e.data.codeView !== 1 || typeof e.data.text !== 'string') return;
      const m = new RegExp(`^${CHECK_MARK} ${t.n} (pass|fail|broken) ?([\\s\\S]*)`).exec(e.data.text.trim());
      if (m) end(m[1], m[2].trim().slice(0, 200));
    }
    addEventListener('message', hear);
    timer = setTimeout(() => end('broken', 'it gave no answer'), timeout);
    frame.srcdoc = made.doc;
    doc.body.append(frame);
  })));
}
