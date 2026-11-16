// Whether a page a reply wrote works, tried on the device before the reader has to (2026-11-15). The JavaScript
// package's first answer works for about 83 of 200 requests for a program and one of four answers for about 136
// (docs/packages.md, the joint-embedding term's last table), so the chat runs each page it is given in a hidden
// sandboxed frame, uses it as scripts/web_behave.mjs's probe does (waits, clicks, arrow keys, a drag, text typed and
// a button pressed) and asks for the reply again when the page throws, shows nothing, or is wired to do something
// and nothing changes. The probe there drives a real mouse and keyboard through Playwright; here the events are
// made in the page (scripts/page_check.mjs compares the two on the same programs).
import { blocksOf, groupsOf, pageOf } from './web-code.js';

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
  const snap = (name) => {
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
    parent.postMessage({ pageCheck: token, counts }, '*');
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
    const errors = [];
    let timer = null;
    const end = (counts) => {
      clearTimeout(timer);
      removeEventListener('message', hear);
      frame.remove();
      done(verdictOf(parts, errors, counts, asked));
    };
    function hear(e) {
      if (e.source !== frame.contentWindow || !e.data) return;
      // Uncaught errors (they come with a line) and rejections nobody handled, not what the page itself logs.
      if (e.data.codeView === 1 && e.data.kind === 'error') {
        if (e.data.line !== undefined || String(e.data.text).startsWith('Uncaught (in promise)')) errors.push(String(e.data.text).trim());
      }
      else if (e.data.pageCheck === token) end(e.data.counts ?? null);
    }
    addEventListener('message', hear);
    timer = setTimeout(() => end(null), timeout);
    frame.srcdoc = probedPage(parts, token);
    doc.body.append(frame);
  });
}
