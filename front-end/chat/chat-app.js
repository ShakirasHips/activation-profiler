// The chat page (chat.html): the conversation, what the router picked for each question, and the model's
// download. The model runs in chat-worker.js. The server (router, packages, model) is this page's own origin, or
// `?server=` in the address.
import { headDuck } from '../guesser/head-duck.js';
import { pickScene } from './duck.js';
import { render } from './md.js';

const $ = (id) => document.getElementById(id);
const server = new URLSearchParams(location.search).get('server') ?? location.origin;
const worker = new Worker(new URL('./chat-worker.js', import.meta.url), { type: 'module' });

const chat = []; // user and assistant turns, alternating
// The latest auto compaction (compact.js): a summary of chat's turns before `upTo` and what the user wrote in them
// (the worker reads the rest after it).
let memo = null;
let base = null, ready = false, busy = false, current = null, nextId = 1, context = 0, device = '';
// The last reply's follow-up questions: its row under the reply, shown once both the questions and the reply's
// last words are there.
let suggestions = null;
const loaded = new Set();

function send(m) {
  worker.postMessage(m);
}

function mb(b) {
  return `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB`;
}

function setModel(text, { meter = null, button = null } = {}) {
  $('model-text').textContent = text;
  $('meter').hidden = meter === null;
  if (meter !== null) $('meter').firstElementChild.style.width = `${(100 * meter).toFixed(1)}%`;
  $('load').hidden = !button;
  if (button) $('load').textContent = button;
}

function addPack(name, fresh) {
  if (loaded.has(name)) return;
  if (!loaded.size) $('packs').textContent = '';
  loaded.add(name);
  const c = document.createElement('span');
  c.className = fresh ? 'chip new' : 'chip';
  c.textContent = name.replace(/-r\d+$/, '');
  c.title = name;
  $('packs').append(c);
  if (fresh) setTimeout(() => c.classList.remove('new'), 1500);
}

// The reply is followed as it is written until the reader scrolls up, and again once they scroll back
// down to the bottom. Only the reader's own input stops it, not the page's smooth scroll to a new message.
// Scrolling up stops it at once: a smooth scroll has hardly moved by the next frame, so checking where the
// page is would find it still at the bottom, and following would pull it straight back down.
let follow = true;
// What is on screen: on phones, the window once the address bar has slid away is taller than clientHeight.
const visible = () => Math.max(document.scrollingElement.clientHeight, window.innerHeight || 0);
const atBottom = () => {
  const el = document.scrollingElement;
  return el.scrollHeight - el.scrollTop - visible() < 40;
};
addEventListener('wheel', (e) => { if (e.deltaY < 0) follow = false; }, { passive: true });
// A finger moving down the screen scrolls the page up.
let touchY = null;
addEventListener('touchstart', (e) => { touchY = e.touches[0]?.clientY ?? null; }, { passive: true });
addEventListener('touchmove', (e) => {
  const y = e.touches[0]?.clientY;
  if (y === undefined) return;
  if (touchY !== null && y > touchY + 2) follow = false;
  touchY = y;
}, { passive: true });
addEventListener('keydown', (e) => {
  if (e.target.closest?.('textarea, input, button')) return; // typing the next question
  if (['ArrowUp', 'PageUp', 'Home'].includes(e.key) || (e.key === ' ' && e.shiftKey)) follow = false;
});
// Dragging the page's scrollbar: a press on the root element, then only scroll events until release.
let dragging = false;
addEventListener('pointerdown', (e) => { dragging = e.target === document.documentElement; });
addEventListener('pointerup', () => { dragging = false; });
// Any upward move while dragging stops following; reaching the bottom by scrolling down starts it again.
// The page only scrolls itself while following (and once upwards as it stops), so a downward move that
// reaches the bottom is the reader's.
let lastTop = document.scrollingElement.scrollTop;
addEventListener('scroll', () => {
  const top = document.scrollingElement.scrollTop;
  if (dragging && top < lastTop) follow = false;
  else if (!follow && top > lastTop && atBottom()) follow = true;
  lastTop = top;
}, { passive: true });

// Tokens arrive in bursts, so the reply is revealed a few characters a frame instead, fast enough to clear
// what has arrived in about 150 ms. The page follows on a spring (position `pos`, speed `v`), which carries
// its speed from one line to the next, so a steady reply scrolls steadily instead of in a kick per line.
// Safari scrolls in whole pixels, which at a third of a pixel a frame is a visible shake, so the page itself
// jumps to the bottom and the conversation is drawn back down by what the spring has still to go (a
// transform, which can be fractional), easing to nothing. `at` is where the page was left scrolled to.
const typing = { el: null, text: '', shown: 0, then: null, last: 0, frame: 0, pos: null, v: 0, at: 0 };
const SPRING = 6; // per second; critically damped, so it never overshoots, and soft enough to run one line into the next

// The reply is rendered from Markdown (md.js) into a .md block, then the line under it. Only the blocks that
// changed are rebuilt, so a frame costs the paragraph being written. The rest of the word being revealed (and
// the space before it) is laid out in invisible text, so a long word lands on the line it ends up on instead
// of hopping to the next one when it stops fitting. Until the reply is done, a half-written marker at the end
// is held back, so a lone * or a list number never shows for a frame.
function showTyped(n) {
  const el = typing.el, text = typing.text;
  let md = el.firstChild;
  if (!md?.classList?.contains('md')) {
    md = document.createElement('div');
    md.className = 'md';
    el.prepend(md);
  }
  let m = n;
  while (m < text.length && /\s/.test(text[m])) m++;
  while (m < text.length && !/\s/.test(text[m])) m++;
  const html = render(text.slice(0, n), { partial: !(typing.then && n === text.length), ghost: text.slice(n, m) });
  html.forEach((h, k) => {
    const old = md.children[k];
    if (old?._html === h) return;
    const t = document.createElement('template');
    t.innerHTML = h;
    const node = t.content.firstChild;
    node._html = h;
    old ? old.replaceWith(node) : md.append(node);
  });
  while (md.children.length > html.length) md.lastChild.remove();
}

// Shows the rest of the reply being revealed at once (or drops it, for an error written over it).
function finishTyping(drop = false) {
  if (typing.el && !drop && (typing.shown < typing.text.length || typing.then)) {
    typing.shown = typing.text.length;
    showTyped(typing.shown);
  }
  if (!drop) typing.then?.();
  Object.assign(typing, { el: null, text: '', shown: 0, then: null });
}

function typeTo(el, text, then = null) {
  if (typing.el !== el) {
    finishTyping();
    typing.el = el;
  }
  // Detokenizing can rewrite the end of the text (a character split over tokens); restart from what still matches.
  let k = 0;
  while (k < typing.shown && k < text.length && text[k] === typing.text[k]) k++;
  if (k < typing.shown) showTyped(k);
  Object.assign(typing, { text, shown: k, then });
  if (!typing.frame) {
    typing.last = performance.now();
    typing.frame = requestAnimationFrame(typeFrame);
  }
}

function typeFrame(now) {
  const dt = Math.min(now - typing.last, 50);
  typing.last = now;
  const left = typing.text.length - typing.shown;
  if (typing.el && left > 0) {
    typing.shown += Math.min(left, Math.max(1, Math.round((left * dt) / 150)));
    showTyped(typing.shown);
  } else if (typing.then) {
    if (typing.el) showTyped(typing.shown);
    typing.then();
    typing.then = null;
  }
  let gliding = false;
  const el = document.scrollingElement, log = $('log');
  if (follow) {
    // Picked up from where the page is if something else moved it (a new message's scroll, the reader).
    if (typing.pos === null || Math.abs(el.scrollTop - typing.at) > 2) Object.assign(typing, { pos: el.scrollTop });
    el.scrollTop = el.scrollHeight - visible();
    // Wherever the browser stops it is the bottom (a phone's toolbars can make it nearer than it looks).
    const end = (typing.at = el.scrollTop);
    if (typing.pos > end) typing.pos = end;
    const s = dt / 1000;
    typing.v += (SPRING * SPRING * (end - typing.pos) - 2 * SPRING * typing.v) * s;
    typing.pos += typing.v * s;
    if (typing.pos >= end) Object.assign(typing, { pos: end, v: 0 });
    const behind = end - typing.pos;
    log.style.transform = behind > 0.05 ? `translateY(${behind.toFixed(2)}px)` : '';
    gliding = behind > 0.05 || Math.abs(typing.v) > 5;
  } else if (typing.pos !== null) {
    // The reader took over: the page scrolls up by what the conversation was drawn lower, so nothing moves.
    const behind = typing.at - typing.pos;
    log.style.transform = '';
    if (behind > 0.5) el.scrollTop -= Math.round(behind);
    Object.assign(typing, { pos: null, v: 0 });
  }
  typing.frame = left > 0 || typing.then || gliding ? requestAnimationFrame(typeFrame) : 0;
}

// A duck scene plays under the reply while it is written: a different one each reply (duck.js).
const stillDuck = matchMedia('(prefers-reduced-motion: reduce)');
const head = headDuck();

function startDuck(after) {
  const el = document.createElement('pre');
  el.className = 'pond';
  el.setAttribute('aria-hidden', 'true');
  const scene = pickScene();
  let i = 1;
  el.textContent = scene(i);
  after.after(el);
  const timer = setInterval(() => { if (!stillDuck.matches) el.textContent = scene(++i); }, 160);
  // When the reply ends the duck fades out but its space stays: taking five lines off the bottom of the page
  // would slide the whole conversation down. The space goes when the next question is asked, in the same frame
  // as the new messages arrive, so the page only grows.
  return () => {
    clearInterval(timer);
    el.classList.add('gone');
    lastPond = el;
  };
}
let lastPond = null;

// Until the first words arrive, the reply shows three dots rising in turn (after a label, if any).
function waiting(el, label) {
  const dots = document.createElement('span');
  dots.className = 'dots';
  dots.setAttribute('aria-label', 'writing');
  for (let k = 0; k < 3; k++) dots.append(document.createElement('i'));
  el.replaceChildren(...(label ? [label, ' '] : []), dots);
}

// A reply's raw text (its Markdown) to the clipboard; where the page may not use the clipboard API (an address
// that isn't https), through a hidden text box.
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch {}
  const t = document.createElement('textarea');
  t.value = text;
  t.style.cssText = 'position:fixed;opacity:0';
  document.body.append(t);
  t.select();
  const ok = document.execCommand('copy');
  t.remove();
  if (!ok) throw new Error('copy refused');
}

function copyButton(text) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = 'Copy';
  b.title = 'Copy this reply';
  b.onclick = async () => {
    try {
      await copyText(text);
      b.textContent = 'Copied';
    } catch {
      b.textContent = "Couldn't copy";
    }
    setTimeout(() => (b.textContent = 'Copy'), 1500);
  };
  return b;
}

function bubble(cls, text) {
  follow = true;
  $('empty')?.remove();
  const d = document.createElement('div');
  d.className = `msg ${cls}`;
  d.textContent = text;
  $('log').append(d);
  d.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return d;
}

function setBusy(b) {
  busy = b;
  $('send').hidden = b;
  $('stop').hidden = !b;
  $('input').disabled = false;
  // The model can move between the GPU and the CPU once loaded, but not while it writes.
  $('gpu').disabled = b || !ready;
  $('context').disabled = b;
}

// The context the worker set, and the sizes the model and device allow.
function showContext(m) {
  context = m.context;
  const sel = $('context');
  // A device that can't hold a size offered gets its own most instead.
  if (![...sel.options].some((o) => Number(o.value) === m.context)) sel.add(new Option(`${(m.context / 1024).toFixed(1)}K`, String(m.context)));
  sel.value = String(m.context);
  for (const o of sel.options) o.disabled = Number(o.value) > m.maxContext;
}

function where(m) {
  return m.gpu ? 'on the GPU' : m.gpuError ? `on the CPU (no GPU: ${m.gpuError})` : 'on the CPU';
}

// Follow-up questions under the reply `id`: a quiet line while the model writes them, then a button each.
function startFollowUps(id, reply) {
  if (!$('followups').checked) return;
  const row = document.createElement('div');
  row.className = 'followups';
  row.textContent = 'thinking of follow-ups…';
  suggestions = { id, row, reply, questions: null, typed: false };
}

function showFollowUps() {
  const f = suggestions;
  if (!f?.typed) return;
  if (!f.row.isConnected) f.reply.append(f.row);
  if (!f.questions) return;
  if (!f.questions.length) {
    f.row.remove();
    return;
  }
  f.row.replaceChildren(...f.questions.map((q) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = q;
    b.onclick = () => ask(q);
    return b;
  }));
  f.row.classList.add('ready');
  if (follow) f.row.scrollIntoView({ block: 'end', behavior: 'smooth' });
}

function ask(text) {
  text = text.trim();
  if (!text || busy) return;
  chat.push(text);
  lastPond?.remove();
  lastPond = null;
  // The last reply's suggestions go with the duck's space, in the same frame as the new messages.
  suggestions?.row.remove();
  suggestions = null;
  bubble('user', text);
  const route = document.createElement('div');
  route.className = 'route';
  route.textContent = $('packages').checked ? 'Asking the router…' : 'Packages off: the base model alone.';
  $('log').append(route);
  const reply = bubble('bot waiting', '');
  waiting(reply, ready ? '' : 'Loading the model first');
  const id = nextId++;
  current = { id, reply, route, stopDuck: startDuck(reply) };
  setBusy(true);
  head.asked();
  if (!ready) startLoad();
  send({ type: 'ask', id, chat: [...chat], memo, temperature: Number($('temp').value), maxTokens: 1000, packages: $('packages').checked, followUps: $('followups').checked });
}

function startLoad() {
  if (ready) return;
  setModel(`Downloading the model (${mb(base?.bytes ?? 0)}, once)…`, { meter: 0 });
  $('gpu').disabled = true;
  send({ type: 'load', gpu: $('gpu').checked, context: Number($('context').value) });
}

worker.onmessage = ({ data: m }) => {
  if (m.type === 'base') {
    base = m;
    if (m.cached) startLoad();
    else setModel(`${m.model.split('/').pop()}, ${mb(m.bytes)} to download once, then kept by your browser.`, { button: 'Download' });
  } else if (m.type === 'progress') {
    setModel(`Downloading the model: ${mb(m.got)} of ${mb(m.total)}`, { meter: m.got / m.total });
  } else if (m.type === 'ready') {
    ready = true;
    setModel(`${base.model.split('/').pop()}, ready ${where(m)} (${(m.ms / 1000).toFixed(1)} s to load). Context ${m.context} tokens.`);
    device = where(m);
    showContext(m);
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
  } else if (m.type === 'device') {
    showContext(m);
    setModel(`${base.model.split('/').pop()}, ready ${(device = where(m))} (moved in ${(m.ms / 1000).toFixed(1)} s). Context ${context} tokens.`);
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
    // The worker let go of the packages it had on the other device.
    loaded.clear();
    $('packs').textContent = 'none loaded on this device yet';
    if (current?.reply.classList.contains('waiting')) waiting(current.reply, '');
  } else if (m.type === 'context') {
    showContext(m);
    $('context').disabled = busy;
    setModel(`${base.model.split('/').pop()}, ready ${device}. Context ${context} tokens.`);
  } else if (m.type === 'route' && current?.id === m.id && m.off) {
    current.route.textContent = 'Packages off: the base model alone.';
  } else if (m.type === 'route' && current?.id === m.id) {
    const top = m.scores.slice(0, 3).map((s) => `${s.domain} ${s.score.toFixed(2)}`).join(', ');
    current.route.textContent = '';
    if (!m.picks.length) {
      current.route.append('No package close enough: the base model alone. ');
    }
    for (const p of m.picks) {
      const b = document.createElement('b');
      b.textContent = p.name ? p.name.replace(/-r\d+$/, '') : p.domain;
      current.route.append(b, p.name ? ` package, ${p.status}. ` : ' → the base model. ');
      if (p.name) addPack(p.name, p.status.startsWith('downloaded'));
    }
    const s = document.createElement('span');
    s.textContent = `(${top}; routed in ${m.ms.toFixed(0)} ms)`;
    current.route.append(s);
    if (m.notes?.length) {
      // The passages given with the question, opened on a click.
      const d = document.createElement('details'), sum = document.createElement('summary');
      sum.textContent = `${m.notes.length} ${m.notes.length > 1 ? 'notes' : 'note'} from ${[...new Set(m.notes.map((n) => n.from))].join(', ')}`;
      d.append(sum, ...m.notes.map((n) => Object.assign(document.createElement('p'), { textContent: n.text })));
      current.route.append(d);
    }
  } else if (m.type === 'compacting' && current?.id === m.id) {
    current.route.textContent = 'Summarising earlier messages to fit the context…';
  } else if (m.type === 'compacted' && current?.id === m.id) {
    memo = m.memo;
    // Shown above the question it was made for (whose router line sits right under it), opened on a click.
    const note = document.createElement('details');
    note.className = 'compacted';
    const head = document.createElement('summary');
    const n = memo.upTo / 2;
    head.textContent = `Earlier messages summarised to fit the context (${n} exchange${n === 1 ? '' : 's'})`;
    const body = document.createElement('p');
    body.textContent = memo.summary;
    note.append(head, body);
    current.route.previousElementSibling.before(note);
  } else if (m.type === 'text' && current?.id === m.id) {
    if (current.reply.classList.contains('waiting')) {
      current.reply.classList.remove('waiting');
      current.reply.textContent = '';
    }
    typeTo(current.reply, m.text);
  } else if (m.type === 'done' && current?.id === m.id) {
    const reply = current.reply;
    if (reply.classList.contains('waiting')) {
      reply.classList.remove('waiting');
      reply.textContent = '';
    }
    const meta = document.createElement('div');
    meta.className = 'meta';
    const stats = document.createElement('span');
    stats.textContent = `${m.tokens} tokens in ${(m.ms / 1000).toFixed(1)} s (${((1000 * m.tokens) / m.ms).toFixed(1)}/s)`;
    meta.append(stats);
    if (m.text) meta.append(copyButton(m.text));
    const stopDuck = current.stopDuck;
    if (m.text) startFollowUps(m.id, reply);
    typeTo(reply, m.text || '(no reply)', () => {
      stopDuck();
      if (!busy) head.done();
      reply.append(meta);
      if (suggestions?.reply === reply) {
        suggestions.typed = true;
        showFollowUps();
      }
    });
    chat.push(m.text);
    current = null;
    setBusy(false);
    $('input').focus();
  } else if (m.type === 'followups' && suggestions?.id === m.id) {
    suggestions.questions = m.questions;
    showFollowUps();
  } else if (m.type === 'error') {
    const where = current?.reply ?? bubble('bot', '');
    if (typing.el === where) finishTyping(true);
    current?.stopDuck();
    head.failed();
    where.classList.remove('waiting');
    where.classList.add('error');
    where.textContent = m.message;
    if (current) chat.pop();
    current = null;
    setBusy(false);
    if (!ready) setModel(`Couldn't load the model: ${m.message}`, { button: base ? 'Try again' : null });
  }
};

$('load').onclick = startLoad;
$('form').onsubmit = (e) => {
  e.preventDefault();
  const text = $('input').value;
  $('input').value = '';
  $('input').style.height = '';
  ask(text);
};
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('form').requestSubmit();
  }
});
$('input').addEventListener('input', () => {
  $('input').style.height = '';
  $('input').style.height = `${$('input').scrollHeight}px`;
});
$('stop').onclick = () => send({ type: 'stop' });
$('new').onclick = () => {
  if (busy) return;
  suggestions = null;
  chat.length = 0;
  memo = null;
  $('log').textContent = '';
  send({ type: 'reset' });
};
$('temp').oninput = () => ($('temp-v').textContent = $('temp').value);
// The GPU switch shows where WebGPU exists, on unless turned off before (remembered in this browser).
if (navigator.gpu) {
  $('gpu-l').hidden = false;
  let off = false;
  try {
    off = localStorage.getItem('chat-gpu') === 'off';
  } catch {}
  $('gpu').checked = !off;
  $('gpu').onchange = () => {
    try {
      localStorage.setItem('chat-gpu', $('gpu').checked ? 'on' : 'off');
    } catch {}
    if (!ready) return; // applies when the model loads
    $('gpu').disabled = true;
    setModel(`Moving the model to the ${$('gpu').checked ? 'GPU' : 'CPU'}…`);
    send({ type: 'device', gpu: $('gpu').checked });
  };
}
// How many tokens of the conversation the model reads (remembered in this browser). Longer holds more of a long
// conversation but takes more memory (about 84 MB per 1,024 tokens for each package in use) and gets slower.
try {
  const c = localStorage.getItem('chat-context');
  if (c && [...$('context').options].some((o) => o.value === c)) $('context').value = c;
} catch {}
$('context').onchange = () => {
  try {
    localStorage.setItem('chat-context', $('context').value);
  } catch {}
  if (!ready) return; // applies when the model loads
  $('context').disabled = true;
  setModel(`Setting the context to ${$('context').value} tokens…`);
  send({ type: 'context', context: Number($('context').value) });
};
// The packages switch, on unless turned off before (remembered in this browser). Off, questions skip the
// router, so nothing leaves the device; it applies from the next question.
const showPackages = () => {
  $('privacy').textContent = $('packages').checked
    ? 'Your questions go to the router to pick packages; the model itself runs on your device.'
    : 'Packages are off: nothing leaves your device, and the base model answers alone.';
};
try {
  $('packages').checked = localStorage.getItem('chat-packages') !== 'off';
} catch {}
showPackages();
$('packages').onchange = () => {
  try {
    localStorage.setItem('chat-packages', $('packages').checked ? 'on' : 'off');
  } catch {}
  showPackages();
};
// The follow-ups switch, on unless turned off before (remembered in this browser). Writing them keeps the
// device busy for a few seconds after each reply.
try {
  $('followups').checked = localStorage.getItem('chat-followups') !== 'off';
} catch {}
$('followups').onchange = () => {
  try {
    localStorage.setItem('chat-followups', $('followups').checked ? 'on' : 'off');
  } catch {}
  if (!$('followups').checked) {
    suggestions?.row.remove();
    suggestions = null;
  }
};
// Starting questions, three at a time: the page shows the first three, and More examples the next.
const STARTERS = [
  ...[...document.querySelectorAll('.try button')].map((b) => b.textContent),
  'Should I pay off my car loan early?',
  'What should I pack for a week in Japan?',
  'Write a short thank-you note to my neighbour for watering my plants.',
  'My tomato leaves are turning yellow. Why?',
  'How do I fix a dripping tap?',
  "What's a good beginner workout for three days a week?",
  'My cat keeps scratching the sofa. What can I do?',
  'My check engine light came on. Is it safe to drive?',
  'How do I get my toddler to sleep through the night?',
  'Can my employer make me work on a public holiday?',
  'How much should I keep in an emergency fund?',
  'What can I cook with chicken, rice and spinach?',
  'How do I find cheap flights?',
  'Give me three ideas for a rainy Saturday with kids.',
  'Explain what a mortgage is in simple terms.',
  'When should I plant garlic?',
  'How do I hang a heavy mirror on a plasterboard wall?',
  'How can I start running without hurting my knees?',
  'How often should I take my dog to the vet?',
  'How do I check my tyre pressure?',
  'Help me write a polite email asking for a day off.',
];
let starterAt = 0;
function showStarters() {
  const row = document.querySelector('.try');
  if (!row) return;
  row.replaceChildren(...STARTERS.slice(starterAt, starterAt + 3).map((q) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = q;
    b.onclick = () => ask(q);
    return b;
  }));
}
showStarters();
$('more').onclick = () => {
  starterAt = (starterAt + 3) % STARTERS.length;
  showStarters();
};
send({ type: 'init', server });
