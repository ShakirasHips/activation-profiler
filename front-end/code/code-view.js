// The code page (code/index.html): HTML, CSS and JavaScript in an editor, beside the page they make. The chat opens
// it in a panel beside the conversation on a wide screen (?embed: without the site's bar, with New tab and Close)
// or else in a new tab: Run under a reply's code (its id after # in the address, the code itself handed over in localStorage,
// web-code.js's handOver), or the foot's Code button (no id: your own code, kept in this browser). The page runs in
// a sandboxed frame of its own (an opaque origin: no access to this page, its storage or the site), made again a
// moment after each change, and what it logs shows under it.
import { highlight, pageOf, takeOver } from './web-code.js';

const KINDS = ['html', 'css', 'js'];
const NAMES = { html: 'HTML', css: 'CSS', js: 'JS' };
const HINTS = { html: 'HTML: a whole page, or a piece of one', css: 'CSS', js: 'JavaScript' };
const MINE = 'code-mine';
// How long typing has to pause before the page is made again.
const PAUSE = 500;
const MAX_LINES = 500;
const LEVELS = ['log', 'info', 'warn', 'error', 'debug'];
const EMBED = 'embed' in document.documentElement.dataset && parent !== window;
// The chat this page was opened from, to tell (Close, Fix, another version) and to hear from (the code a reply is
// writing, which version this is): the chat around it (?embed), or the tab that opened it, if it is the site's.
const CHAT = EMBED ? parent : (() => {
  try {
    return opener && opener.location.origin === location.origin ? opener : null;
  } catch {
    return null;
  }
})();
const tell = (what, more = {}) => CHAT?.postMessage({ codeSide: what, ...more }, location.origin);
const STILL = matchMedia('(prefers-reduced-motion: reduce)');

const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};
const button = (text, props = {}) => el('button', { type: 'button', textContent: text, ...props });

// Where the code came from: a reply's (its id; its original and your edits kept in localStorage) or your own.
const from = { id: null, original: null, live: false };
const store = {
  get(id) {
    try {
      if (id) return takeOver(localStorage, id);
      const p = JSON.parse(localStorage.getItem(MINE));
      return p ? { original: null, edited: p } : null;
    } catch {
      return null;
    }
  },
  set(id, edited) {
    try {
      if (!id) return localStorage.setItem(MINE, JSON.stringify(edited));
      const k = takeOver(localStorage, id);
      if (k) localStorage.setItem(`code-${id}`, JSON.stringify({ original: k.original, edited }));
    } catch {}
  },
};

// An editor: the text box over a coloured copy of its text (aria-hidden), which follows it as it scrolls.
function editor(kind) {
  const layer = el('code');
  const pre = el('pre', {}, layer);
  pre.setAttribute('aria-hidden', 'true');
  const ta = el('textarea', { spellcheck: false, placeholder: HINTS[kind], wrap: 'off' });
  ta.setAttribute('aria-label', NAMES[kind]);
  ta.setAttribute('autocapitalize', 'off');
  ta.setAttribute('autocomplete', 'off');
  ta.setAttribute('autocorrect', 'off');
  ta.setAttribute('aria-describedby', 'cv-keys');
  const box = el('div', { className: 'cv-code', id: `cv-${kind}`, hidden: true }, pre, ta);
  box.setAttribute('role', 'tabpanel');
  const follow = () => {
    pre.scrollTop = ta.scrollTop;
    pre.scrollLeft = ta.scrollLeft;
  };
  const paint = () => {
    // A last line break would draw nothing under it; the space keeps the copy as tall as the text box.
    layer.innerHTML = highlight(ta.value, kind) + (ta.value.endsWith('\n') || !ta.value ? ' ' : '');
    follow();
  };
  ta.addEventListener('scroll', follow);
  ta.addEventListener('input', () => {
    paint();
    changed();
  });
  ta.addEventListener('keydown', (e) => keys(e, ta));
  return { box, ta, paint };
}

// Tab indents (and Shift+Tab takes it back), Enter keeps the line's indent, Ctrl/Cmd+Enter runs the page now and
// Escape leaves the text box (for the tabs), so Tab can move on again. Typed through execCommand, so undo still
// works; where that isn't there, set directly.
function keys(e, ta) {
  const type = (text, from = ta.selectionStart, to = ta.selectionEnd) => {
    ta.setSelectionRange(from, to);
    if (!document.execCommand?.('insertText', false, text)) {
      ta.setRangeText(text, from, to, 'end');
      ta.dispatchEvent(new Event('input'));
    }
  };
  const { selectionStart: a, selectionEnd: b, value } = ta;
  const lineStart = value.lastIndexOf('\n', a - 1) + 1;
  if (e.key === 'Escape') {
    e.preventDefault();
    ui.tabs[ui.tab]?.focus();
  } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    run();
  } else if (e.key === 'Enter' && !e.shiftKey && !e.altKey) {
    e.preventDefault();
    const indent = /^[ \t]*/.exec(value.slice(lineStart))[0];
    const more = /[{[(]\s*$/.test(value.slice(lineStart, a)) ? '  ' : '';
    type(`\n${indent}${more}`);
  } else if (e.key === 'Tab' && !e.ctrlKey && !e.altKey && !e.metaKey) {
    e.preventDefault();
    if (!e.shiftKey && !value.slice(a, b).includes('\n')) return type('  ');
    // Every line the selection touches.
    const end = b > a && value[b - 1] === '\n' ? b - 1 : b;
    const lines = value.slice(lineStart, end).split('\n');
    const moved = lines.map((l) => (e.shiftKey ? l.replace(/^( {1,2}|\t)/, '') : `  ${l}`));
    const text = moved.join('\n');
    type(text, lineStart, end);
    ta.setSelectionRange(Math.max(lineStart, a + moved[0].length - lines[0].length), lineStart + text.length);
  }
}

function build(root) {
  const tabs = {};
  const list = el('div', { className: 'cv-tabs' });
  list.setAttribute('role', 'tablist');
  list.setAttribute('aria-label', 'Code');
  for (const k of [...KINDS, 'page']) {
    const t = button(k === 'page' ? 'Page' : NAMES[k], { id: `cv-tab-${k}`, className: k === 'page' ? 'cv-page-tab' : '' });
    t.setAttribute('role', 'tab');
    t.setAttribute('aria-controls', k === 'page' ? 'cv-out' : `cv-${k}`);
    t.onclick = () => show(k);
    tabs[k] = t;
    list.append(t);
  }
  // The arrow keys move along the tabs.
  list.addEventListener('keydown', (e) => {
    const order = [...list.children].filter((t) => t.offsetParent);
    const i = order.indexOf(document.activeElement);
    const to = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : null;
    if (i < 0 || to === null) return;
    e.preventDefault();
    const t = order[(to + order.length) % order.length];
    t.focus();
    t.click();
  });
  const eds = Object.fromEntries(KINDS.map((k) => [k, editor(k)]));
  const runB = button('Run', { className: 'primary', title: 'Make the page again now (Ctrl+Enter)' });
  runB.onclick = () => run();
  const save = button('Save', { title: 'Download the page as one HTML file' });
  save.onclick = () => {
    const a = el('a', { href: URL.createObjectURL(new Blob([pageOf(code(), { bridge: false }).doc], { type: 'text/html' })), download: 'page.html' });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const reset = button('Reset', { title: 'Back to the code as the reply gave it' });
  reset.onclick = () => {
    load(from.original);
    store.set(from.id, from.original);
    run();
  };
  const acts = el('span', { className: 'cv-acts' }, runB, save, reset);
  // Beside the chat (?embed): a tab of its own instead, or closed (the chat closes its panel when told).
  if (EMBED) {
    const tab = button('New tab', { title: 'Open this in a tab of its own' });
    tab.onclick = () => {
      window.open(`/code/index.html${location.hash}`, '_blank');
      tell('close');
    };
    const close = button('Close', { title: 'Close the code beside the chat' });
    close.onclick = () => tell('close');
    acts.append(tab, close);
  }
  // The pages of the conversation, in order (the chat says which this is): ‹ 2 / 3 ›.
  const back = button('‹', { title: 'The page before this one in the chat' });
  const which = el('span', { className: 'n' });
  const on = button('›', { title: 'The next page in the chat' });
  back.setAttribute('aria-label', 'Previous page in the chat');
  on.setAttribute('aria-label', 'Next page in the chat');
  const vers = el('span', { className: 'cv-vers', hidden: true }, back, which, on);
  back.onclick = () => tell('go', { index: ui.index - 1 });
  on.onclick = () => tell('go', { index: ui.index + 1 });
  const bar = el('div', { className: 'cv-bar' }, el('h1', { id: 'cv-h', textContent: 'Code' }), vers, list, acts);
  const frameBox = el('div', { className: 'cv-frame' });
  const count = el('span', { className: 'n' });
  const toggle = button('Console', { className: 'cv-toggle' });
  toggle.append(count);
  toggle.setAttribute('aria-expanded', 'false');
  toggle.setAttribute('aria-controls', 'cv-lines');
  toggle.onclick = () => openConsole(toggle.getAttribute('aria-expanded') !== 'true');
  const clear = button('Clear', { title: 'Clear the console' });
  clear.onclick = () => log(null);
  const lines = el('div', { className: 'cv-lines', id: 'cv-lines', hidden: true });
  lines.setAttribute('role', 'log');
  lines.setAttribute('aria-label', 'Console');
  // An error, with a chat to ask: the code and what the console says go back to it as a question.
  const fix = button('Fix with tiny-ai', { className: 'cv-fix', hidden: true, title: 'Ask the chat to fix this: it gets the code and the errors' });
  fix.onclick = () => {
    const errors = [...ui.lines.querySelectorAll('.cv-line.error')].slice(0, 3)
      .map((r) => `${r.childNodes[1]?.textContent.trim() ?? ''}${r.querySelector('.at') ? ` (${r.querySelector('.at').textContent})` : ''}`);
    tell('fix', { parts: code(), errors });
    fix.textContent = 'Asked';
    setTimeout(() => (fix.textContent = 'Fix with tiny-ai'), 2000);
  };
  const con = el('div', { className: 'cv-console' }, el('div', { className: 'cv-chead' }, toggle, fix, clear), lines);
  const out = el('div', { className: 'cv-out', id: 'cv-out' }, frameBox, con);
  out.setAttribute('role', 'tabpanel');
  const edit = el('div', { className: 'cv-edit' }, ...KINDS.map((k) => eds[k].box),
    el('p', { className: 'cv-keys', id: 'cv-keys', textContent: 'Tab indents · Esc leaves the editor · Ctrl+Enter runs' }));
  const body = el('div', { className: 'cv-body' }, edit, out);
  root.append(bar, body);
  addEventListener('message', (e) => {
    if (!ui.frame || e.source !== ui.frame.contentWindow || e.data?.codeView !== 1) return;
    // What the frame says is its own page's, so only text: a kind it doesn't name is a log line.
    const { kind, text, line } = e.data;
    if (kind === 'clear') return log(null);
    // A browser keeps an error's details from the page when it came from a script on another site, and Safari also
    // when the page's own document is its source (the sandbox is an opaque origin): web-code.js's pageOf runs the
    // page's scripts from data: addresses and its handlers as its own functions, but code the page makes as it runs
    // (eval, a script it adds) can still be one.
    const said = String(text ?? '');
    log(LEVELS.includes(kind) ? kind : 'log', said === 'Script error.' ? 'Script error. (the browser hides what this was: an error in a script from another site, or in code the page made as it ran)' : said, Number(line) || 0);
  });
  // From the chat: the code a reply is writing (into the editors as it comes, run once it is done), and where this
  // page is among the chat's.
  addEventListener('message', (e) => {
    // WebKit can name this window as a message's source rather than the chat that sent it (as it does the other
    // way, the chat's panel): the origin is what keeps others out.
    if (!CHAT || e.origin !== location.origin || (e.source !== CHAT && e.source !== window)) return;
    const m = e.data ?? {};
    if (m.codeSide === 'stream' && from.live) {
      load(m.parts);
      const k = KINDS.includes(m.tab) ? m.tab : 'html';
      show(k);
      ui.eds[k].ta.scrollTop = ui.eds[k].ta.scrollHeight;
    } else if (m.codeSide === 'versions') {
      ui.versions = { id: String(m.id ?? ''), index: Number(m.index) || 0, count: Number(m.count) || 0 };
      drawVersions();
    }
  });
  // Shown for the code it was said for (it may come just before that code is opened, or just after).
  const drawVersions = () => {
    const v = ui.versions, ok = !!v && v.count > 1 && v.id === from.id;
    vers.hidden = !ok;
    if (!ok) return;
    ui.index = v.index;
    which.textContent = `${v.index + 1} / ${v.count}`;
    back.disabled = v.index <= 0;
    on.disabled = v.index >= v.count - 1;
  };
  return { tabs, eds, body, frameBox, reset, con, toggle, fix, drawVersions, versions: null, count, lines, tab: 'html', last: 'html', frame: null, jsLine: 0, timer: 0, shown: 0, index: 0 };
}

const code = () => Object.fromEntries(KINDS.map((k) => [k, ui.eds[k].ta.value]));

function load(parts) {
  for (const k of KINDS) {
    ui.eds[k].ta.value = parts?.[k] ?? '';
    ui.eds[k].paint();
  }
  marks();
}

// Which tabs hold code (an empty one is drawn faint).
function marks() {
  for (const k of KINDS) ui.tabs[k].classList.toggle('empty', !ui.eds[k].ta.value.trim());
}

function show(k) {
  ui.tab = k;
  for (const [t, b] of Object.entries(ui.tabs)) b.setAttribute('aria-selected', String(t === k));
  for (const t of KINDS) ui.eds[t].box.hidden = t !== (k === 'page' ? ui.last : k);
  if (k !== 'page') ui.last = k;
  document.body.dataset.tab = k;
}

function changed() {
  marks();
  if (!from.live) store.set(from.id, code());
  clearTimeout(ui.timer);
  ui.timer = setTimeout(run, PAUSE);
}

// The page made again, in a new frame: nothing of the last one's state is left. Sandboxed without
// allow-same-origin, it is an origin of its own: it can't reach this page, its storage or the site.
function run() {
  clearTimeout(ui.timer);
  const parts = code();
  const { doc, jsLine } = pageOf(parts);
  ui.jsLine = jsLine;
  log(null);
  const f = el('iframe', { title: 'The page your code makes' });
  f.setAttribute('sandbox', 'allow-scripts allow-modals allow-forms');
  f.setAttribute('referrerpolicy', 'no-referrer');
  f.srcdoc = doc;
  const empty = !KINDS.some((k) => parts[k].trim());
  ui.frame = empty ? null : f;
  ui.frameBox.replaceChildren(empty ? el('p', { className: 'cv-none', textContent: 'The page your code makes shows here.' }) : f);
}

// The console under the page, opened by its button or by an error.
function openConsole(open) {
  ui.toggle.setAttribute('aria-expanded', String(open));
  ui.lines.hidden = !open;
}

// A line in the console (null clears it). An error says where: the JS tab's line, or the HTML's.
function log(kind, text = '', line = 0) {
  if (kind === null) {
    ui.lines.replaceChildren();
    ui.shown = 0;
  } else {
    let where = '';
    if (line && ui.jsLine && line >= ui.jsLine) where = `JS line ${line - ui.jsLine + 1}`;
    else if (line) where = `HTML line ${line}`;
    const row = el('div', { className: `cv-line ${kind}` }, el('span', { className: 'k', textContent: kind === 'log' ? '›' : kind }), ` ${text}`);
    if (where) row.append(el('span', { className: 'at', textContent: where }));
    ui.lines.append(row);
    while (ui.lines.childElementCount > MAX_LINES) ui.lines.firstChild.remove();
    ui.shown++;
    if (kind === 'error') openConsole(true);
    ui.lines.scrollTop = ui.lines.scrollHeight;
  }
  ui.count.textContent = ui.shown ? ` (${ui.shown})` : '';
  const bad = !!ui.lines.querySelector('.error');
  ui.con.classList.toggle('bad', bad);
  ui.fix.hidden = !(bad && CHAT);
}

// The code the address names (#id: a reply's, as the chat handed it over; #live: the one a reply is writing, which
// the chat sends as it comes), or else your own.
function open() {
  const id = decodeURIComponent(location.hash.slice(1));
  from.live = id === 'live' && !!CHAT;
  if (from.live) {
    ui.drawVersions();
    from.id = from.original = null;
    ui.reset.hidden = true;
    load(null);
    show('html');
    openConsole(false);
    log(null);
    ui.frame = null;
    ui.frameBox.replaceChildren(el('p', { className: 'cv-none', textContent: 'Writing the page…' }));
    return;
  }
  const reply = id ? store.get(id) : null;
  const kept = reply ?? store.get(null);
  from.id = reply ? id : null;
  from.original = from.id ? kept.original : null;
  ui.reset.hidden = !from.id;
  ui.drawVersions();
  load(kept?.edited);
  ui.last = KINDS.find((k) => kept?.edited?.[k]?.trim()) ?? 'html';
  openConsole(false);
  // On a narrow screen a reply's code opens on its page; on a wide one the page is beside the code anyway.
  show(from.id && matchMedia('(max-width: 760px)').matches ? 'page' : ui.last);
  run();
  if (!STILL.matches) ui.body.animate([{ opacity: 0, transform: 'translateY(6px)' }, { opacity: 1, transform: 'none' }], { duration: 240, easing: 'cubic-bezier(0.32, 0.72, 0, 1)' });
  if (!from.id) ui.eds[ui.last].ta.focus();
}

const ui = build(document.getElementById('code'));
open();
addEventListener('hashchange', open);
tell('ready');

