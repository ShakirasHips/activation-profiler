// The chat page (chat.html): the conversation, what the router picked for each question, and the model's
// download. The model runs in chat-worker.js. The server (router, packages, model) is this page's own origin,
// `?server=` in the address, or where a build for a copy elsewhere put them (`<meta name="data-server">`, with
// `<meta name="router" content="device">` where there is no POST /route: vite.config.mjs, deploy/deploy-hf.sh).
import { blocksOf, groupsOf, handOver, idOf } from '../code/web-code.js';
import { checkPage, pageToCheck, runChecks, scriptOf, scriptToCheck, slipOf } from '../code/page-check.js';
import { JUDGE_SYSTEM, JUDGE_SYSTEM_SCRIPT, JUDGE_SYSTEM_WEB, LIST_SYSTEM, LIST_SYSTEM_SCRIPT, LIST_SYSTEM_WEB, judgeAskWeb, TEST_SYSTEM, TEST_SYSTEM_SCRIPT, World, failedTests, feedbackOf, judgeAsk, listAsk, parseList, parseTests, parseVerdicts, testAsk, withChecks } from '../code/world.js';
import { headDuck } from '../guesser/head-duck.js';
import { pickScene } from './duck.js';
import { intro } from './intro.js';
import { isSchema, schemaMarkdown, withHeaderOf, withStyleOf } from './schema.js';
import { kindWordOf, partOf, whatOf, withPart } from './documents.js';
import { documentTurns, isChecklist, isPrintPiece, judgedTurn, makeDocument, mightWantFile, pieceOf, svgSize, writingText } from './documents.js';
import { loadDocFonts } from './doc-fonts.js';
import { render } from './md.js';
import { Meter, meterElement } from './meter.js';
import { TalkScreen } from './talk-screen.js';
import { Voice } from './voice.js';
import { pageFacts, watchBattery } from './tools.js';
import { Timers } from './timers.js';
import { browse, extensionSource, FOLLOW_SYSTEM, followAsk, followsWeb, followTask, mayWantWeb, relaySource, wantsWeb, wasWeb, WEB_NEED_SYSTEM, watchExtension, webTask } from './web-browse.js';

// The documents' own fonts (a display serif and a script), loaded in the background: a document made before they are
// in uses Times in their place.
loadDocFonts().catch(() => {});

const $ = (id) => document.getElementById(id);
const meta = (name) => document.querySelector(`meta[name="${name}"]`)?.content || null;
const server = new URLSearchParams(location.search).get('server') ?? meta('data-server') ?? location.origin;
// No router beside the data (the Hugging Face copy): packages are picked here, as with "private" on.
const routeHere = meta('router') === 'device';
const worker = new Worker(new URL('./chat-worker.js', import.meta.url), { type: 'module' });
// First, before anything below can fail: the worker learns where the model is, and which of the site's models was
// chosen in the settings (`chat-model-path`; the site's own when none).
let modelChoice = null, helpersChoice = null;
try {
  modelChoice = localStorage.getItem('chat-model-path');
  // `chat-helpers`: a number of helper threads to use instead of the model's own choice (measuring what they cost).
  helpersChoice = localStorage.getItem('chat-helpers');
} catch {}
worker.postMessage({ type: 'init', server, routeHere, model: modelChoice, helpers: helpersChoice === null ? null : Number(helpersChoice) });

// Voice mode (voice.js): what it is doing, shown on the question box and on the talk screen (talk-screen.js) that
// opens with it; what was heard is asked as if typed, and talking over a reply stops it.
const VOICE_STATES = { loading: '', listening: 'Listening', hearing: 'Hearing you', thinking: 'Thinking', speaking: 'Speaking · talk to interrupt' };
// Words heard while a reply was still being stopped, asked once it has.
let heardWhileBusy = null;
let lastMeta = null;
// Voice mode asks ahead: words heard before the user is known to have finished are asked in the worker without being
// shown (`ahead`: its id, the words, and the worker's messages for it so far). The reply's words go to the voice as
// they come, which makes them into speech but holds it back; once the user has finished, the question is shown and
// the messages replayed as if they had just come (adopt), or, if they carried on, it is dropped and its later
// messages ignored (`dropped`).
let ahead = null;
const dropped = new Set();
const voice = new Voice(server, {
  state(s, detail, fraction) {
    const el = document.getElementById('voice-state');
    el.hidden = s === 'off';
    el.dataset.state = s;
    el.textContent = s === 'loading' || (s === 'thinking' && detail) ? detail : VOICE_STATES[s] ?? '';
    document.getElementById('talk').setAttribute('aria-pressed', String(s !== 'off'));
    if (s === 'off') talk?.hide();
    else talk?.state(s, s === 'loading' || (s === 'thinking' && detail) ? detail : '', fraction);
  },
  saying(sentence) {
    talk?.caption('bot', sentence);
  },
  caption(text) {
    talk?.caption('you', text);
  },
  // The words so far, while the user is still talking: the worker routes them and gets the packages and the
  // conversation ready, if it has nothing else to do.
  prepare(text) {
    if (ready && !busy && !ahead) send({ type: 'prepare', chat: [...chat, text], memo, packages: $('packages').checked && !alone, onDevice: $('private').checked, pin: chosen });
  },
  guess(text) {
    guess(text);
  },
  unguess() {
    dropAhead();
  },
  commit(text) {
    talk?.caption('you', text);
    talk?.caption('bot', '');
    if (ahead && ahead.text === text && !busy) return adopt();
    if (ahead) {
      dropAhead();
      voice.cancel();
    }
    if (busy) heardWhileBusy = text;
    else ask(text);
  },
  retract() {
    retract();
  },
  interrupt(said) {
    if (busy && current) {
      current.cut = said ?? '';
      send({ type: 'stop' });
    } else if (said !== null && chat.length % 2 === 0) {
      // The reply was written in full but not all said: the conversation keeps what was heard, and the reply
      // says it was cut short.
      chat[chat.length - 1] = said;
      save();
      // The last reply's stats line, which may not be on the page yet while the reply is still being typed out.
      const meta = lastMeta ?? [...document.querySelectorAll('.msg.bot .meta')].at(-1);
      meta?.prepend(Object.assign(document.createElement('span'), { className: 'cut', textContent: 'interrupted' }));
    }
  },
  error(message) {
    const el = document.getElementById('voice-state');
    el.hidden = false;
    el.dataset.state = 'error';
    el.textContent = `Voice: ${message}`;
    document.getElementById('talk').setAttribute('aria-pressed', String(voice.on));
    talk?.state('error', `Voice: ${message}`);
  },
});
const talk = new TalkScreen(voice, { end: () => voice.stop(), stop: () => voice.interrupt() });

const chat = []; // user and assistant turns, alternating
// The latest auto compaction (compact.js): a summary of chat's turns before `upTo` and what the user wrote in them
// (the worker reads the rest after it).
let memo = null;
// What models/base.json says of the model: its size in the heading's line, and, for a model the published packages
// aren't for (`packages: false`, as chat-export writes for Qwen3.5; they are SmolLM2's), `alone`: a lede without
// them, no packages row, switches or router line (chat.html's data-alone), and nothing sent to the router. Kept for
// the next visit (remember()), whose first frame is drawn that way, so the heading doesn't jump a line when this
// comes (it did, 40-250 ms after the page opened: a layout shift of 0.12).
let alone = document.documentElement.hasAttribute('data-alone');
// The relay other sites are read through (null: none), and whether a browsing turn was stopped.
let relay = null, webStop = false;
const whenReady = [];
// Whether a model answering alone writes its documents in the layout schema: not where its base.json entry says
// `"schema": false` (the 2B, 2026-11-08: given the schema's note it copied the note's slots into 83 of 235 documents,
// "<a line under it>"; it keeps the documents of before until it has a documents package of its own).
let schemaAlone = true;
// The Packages switch, remembered apart for a model that answers alone (the 2B and 4B: `chat-packages-own`), where
// it is off until switched on (the user, 2026-11-17: "turn off packages for 4b and 2b by default"; with its
// JavaScript package the 4B answered every level of a console program as an HTML page). The 0.8B's stays on.
const packsKey = () => (alone ? 'chat-packages-own' : 'chat-packages');
const packsOn = () => {
  try {
    const v = localStorage.getItem(packsKey());
    return alone ? v === 'on' : v !== 'off';
  } catch {
    return !alone;
  }
};
function describeModel(b) {
  schemaAlone = b.schema !== false;
  const size = b.model.split('/').pop().match(/(\d+(?:\.\d+)?)([MB])\b/i);
  const kicker = size ? `${size[1]}${size[2].toUpperCase()} parameters \u00b7 in your browser` : null;
  // Only if it differs (from what it says, while the first visit's intro is decoding it out of noise).
  const k = document.querySelector('.kicker');
  if (kicker && (k.dataset.text ?? k.textContent) !== kicker) k.textContent = kicker;
  alone = b.packages === false;
  if (!relay && b.relay) setRelay(String(b.relay));
  if (b.webExtension) {
    webLinks = b.webExtension;
    showWeb();
  }
  document.documentElement.toggleAttribute('data-alone', alone);
  $('packages').checked = packsOn();
  // Until the worker says this model has packages of its own (`own`).
  ownDomains = [];
  document.documentElement.removeAttribute('data-own');
  remember({ kicker, alone });
  showPackages();
  keepAll();
}

// What the page learnt of the model, for chat.html to draw the next visit's first frame with.
function remember(part) {
  store.set('chat-model', { ...store.get('chat-model'), ...part });
}

// The package the user chose for this conversation (a domain, or 'base' for the base model alone), or null for the
// router's pick: kept with the conversation.
let chosen = null;
// What the worker last said about keeping every package on the device (its `private` messages).
let keepState = null;
let base = null, ready = false, busy = false, current = null, nextId = 1, context = 0, device = '';
// The last reply's follow-up questions: its row under the reply, shown once both the questions and the reply's
// last words are there.
let suggestions = null;
const loaded = new Set();
// What the router picked for each question, kept with the conversation to show again after a reload.
const routes = [];
// What the model chose each question wants back, where it was asked (the worker's `format`: 'chat' or a kind of file;
// documents.js's formatOf), kept with the chat so a kept chat shows the same files.
const formats = [];
// The starter questions, shown again by New chat.
const empty = $('empty');

function send(m) {
  worker.postMessage(m);
}

function mb(b) {
  return `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB`;
}

/** The model's status row: `text` (null leaves it), its meter (a fraction, 'busy', or null for none) and a button. */
let modelName = null; // the model the menu shows, which the row's text then needn't repeat
// What the model holds now (the worker's `memory`: bytes in the page and on the GPU), in a row of its own under the
// Model row, said again after each reply, since a conversation's memory grows with it.
function showMemory(m) {
  if (!m?.memory) return;
  const { cpu, gpu } = m.memory;
  $('memory').textContent = gpu ? `${mb(gpu)} on the graphics card, ${mb(cpu)} in this tab` : `${mb(cpu)} in this tab`;
  $('memory-row').hidden = false;
}
function setReady(text, m) {
  showMemory(m);
  setModel(text);
}

function setModel(text, { meter = null, button = null } = {}) {
  if (text !== null) {
    if (modelName && !$('model').hidden && text.startsWith(modelName)) text = text.slice(modelName.length).replace(/^[,:]?\s*/, '');
    $('model-text').textContent = text;
    $('model-text').title = text; // cut to fit the row on a narrow screen
  }
  const el = $('meter'), shown = !el.hidden;
  el.hidden = meter === null;
  if (meter !== null) Meter.of(el).set(meter === 'busy' ? null : meter, { restart: !shown });
  $('load').hidden = !button;
  if (button) $('load').textContent = button;
}

// Before a download: a phone on mobile data, a browser saving data or a slow connection is told so (where the browser
// says: Chromium's navigator.connection), as the model is hundreds of megabytes.
function onMobileData() {
  const c = navigator.connection;
  if (!c) return '';
  if (c.type === 'cellular' || c.saveData) return ' You look to be on mobile data or saving it: Wi-Fi is better for this.';
  if (/^(slow-2g|2g|3g)$/.test(c.effectiveType ?? '')) return ' This connection looks slow, so it may take a while.';
  return '';
}

// The network light on the question box: lit while the worker talks to the server (its requests, from its resource
// timing: the router, a package or the model), and its title says what the last one was. Dark otherwise, as nothing
// else here goes over the network for a question.
const NET_WHAT = [[/^\/route$/, 'the router'], [/^\/packs\//, 'a package'], [/^\/models\/base\.json$/, "the model's description"],
  [/^\/models\//, 'the model'], [/^\/router\//, "the router's files"], [/^\/packages\.json$/, 'the list of packages']];
let netOff = 0;
function netHold(ms = 700) {
  $('net').classList.add('on');
  clearTimeout(netOff);
  netOff = setTimeout(() => $('net').classList.remove('on'), ms);
}
function netLight({ path, bytes = 0, ms = 0 }) {
  const el = $('net'), what = NET_WHAT.find(([re]) => re.test(path))?.[1] ?? path;
  const size = !bytes ? '' : bytes < 1e5 ? `${Math.max(1, Math.round(bytes / 1e3))} KB, ` : `${mb(bytes)}, `;
  const took = ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
  el.title = `Last talked to the server: ${what} (${size}${took}), at ${new Date().toLocaleTimeString()}. What you type is never sent: the router gets numbers worked out from it here.`;
  netHold();
}

// The model's load as the page shows it, on the status row and (while a question waits for it) in the reply: from
// the network ('download', with the time left once the speed is known), from this browser's cache ('cache': it said
// "Downloading" before, though nothing was), then 'start' (the file is in and the model is being set up; its meter
// turns busy if that takes a while, as on the GPU) until 'ready'. The meters follow every figure; the words change at
// most four times a second, so they can be read, and a download that stalls says so.
const WORDS = 250; // ms
const dl = { phase: null, got: 0, total: 0, seen: [], at: 0, lastAt: 0, doneAt: 0, wrote: 0, timer: 0, tick: 0, busy: 0, quarter: 0 };
// Under the meter while the first download runs (the reply's), what it is.
const FIRST = 'The model comes to your device once. After this it starts here in about a second, even offline, and every word of each reply is worked out on your device.';

// What a screen reader is told (#announce, a polite status): the load in steps (not its figures, which changed about 40
// times a download when the status row was a live region), and each reply once it is written (the conversation was
// one too, and read out each piece of a reply as it came).
function say(text) {
  const el = $('announce');
  el.textContent = '';
  // Set in a later frame, so the same words twice are still read twice.
  requestAnimationFrame(() => (el.textContent = text));
}

function startLoad() {
  if (ready || dl.phase) return;
  const now = performance.now();
  // A download is counted in what comes over the network (the model's gzip copy, where the worker takes that).
  const phase = base?.cached ? 'cache' : 'download';
  Object.assign(dl, { phase, got: 0, total: (phase === 'download' ? base?.download : null) ?? base?.bytes ?? 0, seen: [], at: now, lastAt: now, wrote: 0, quarter: 0 });
  say(dl.phase === 'cache' ? 'Loading the model.' : `Downloading the model, ${mb(dl.total)}.`);
  // Once a second, so the time left keeps up with a download that slows or stops.
  dl.tick = setInterval(() => showLoad(true), 1000);
  showLoad(true);
  $('gpu').disabled = true;
  send({ type: 'load', gpu: $('gpu').checked, context: Number($('context').value) });
}

function endLoad() {
  clearInterval(dl.tick);
  clearTimeout(dl.timer);
  clearTimeout(dl.busy);
  Object.assign(dl, { phase: null, timer: 0, tick: 0, busy: 0 });
}

function loadProgress(got, total) {
  if (!dl.phase) return;
  const now = performance.now();
  // The network light stays lit through a download (its request only ends with it).
  if (dl.phase === 'download') netHold();
  if (got > dl.got) dl.lastAt = now;
  Object.assign(dl, { got, total });
  dl.seen.push([now, got]);
  while (dl.seen.length > 2 && now - dl.seen[0][0] > 4000) dl.seen.shift();
  // A screen reader hears a fresh download's quarters.
  const q = Math.floor((4 * got) / total);
  if (dl.phase === 'download' && q > dl.quarter && q < 4) {
    dl.quarter = q;
    say(`Downloaded ${25 * q}%.`);
  }
  if (got >= total && dl.phase !== 'start') {
    say('Starting the model.');
    Object.assign(dl, { phase: 'start', doneAt: now });
    clearInterval(dl.tick);
    dl.busy = setTimeout(() => showLoad(true), 600);
    return showLoad(true);
  }
  showLoad();
}

const num = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0);

function timeLeft(now) {
  if (now - dl.lastAt > 3000) return 'stalled';
  const [t0, g0] = dl.seen[0] ?? [now, 0];
  if (now - dl.at < 1500 || now - t0 < 1000) return '';
  const s = (dl.total - dl.got) / ((dl.got - g0) / ((now - t0) / 1000));
  if (!Number.isFinite(s)) return '';
  // A countdown by the second near the end, in steps that don't flicker before.
  return s < 15 ? `${Math.max(1, Math.ceil(s))} s left` : s < 60 ? `${Math.ceil(s / 5) * 5} s left`
    : s < 5400 ? `${Math.round(s / 60)} min left` : `${(s / 3600).toFixed(1)} h left`;
}

/** The load's words now: the status row's, the reply's label (the same through each step) and the reply's figures. */
function loadWords(now) {
  if (dl.phase === 'start') return { status: 'Starting the model…', label: 'Starting the model', figures: '' };
  const of = `${num(dl.got)} of ${mb(dl.total)}`;
  if (dl.phase === 'cache') return { status: `Loading from this device: ${of}`, label: 'Loading the model', figures: of };
  if (!dl.got && now - dl.lastAt <= 3000) return { status: `Downloading the model (${mb(dl.total)}, once)…`, label: 'Downloading the model first', figures: `0 of ${mb(dl.total)}` };
  const left = timeLeft(now), figures = left ? `${of} · ${left}` : of;
  return { status: `Downloading: ${figures}${left === 'stalled' ? ', waiting for the network…' : ''}`, label: 'Downloading the model first', figures };
}

function showLoad(now = false) {
  if (!dl.phase) return;
  const t = performance.now();
  const write = now || t - dl.wrote >= WORDS;
  if (write) {
    clearTimeout(dl.timer);
    dl.timer = 0;
    dl.wrote = t;
  } else dl.timer ||= setTimeout(() => showLoad(true), WORDS - (t - dl.wrote));
  const busy = dl.phase === 'start' && t - dl.doneAt >= 600;
  const f = dl.total ? dl.got / dl.total : 0;
  const words = write ? loadWords(t) : null;
  setModel(words?.status ?? null, { meter: busy ? 'busy' : f });
  if (current?.reply.classList.contains('waiting')) {
    waiting(current.reply, words?.label ?? null, { f: busy ? null : f, figures: words?.figures, note: dl.phase === 'download' ? FIRST : '' });
  }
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

// When a question is sent the page scrolls it to the top once, and the reply is written into the space under
// it: a spacer at the end of the conversation keeps the page tall enough for that, shrinking by what the reply
// grows, so nothing on screen moves while it is written. The page doesn't scroll itself after that; once the
// conversation runs past the question box, a button on the box goes down to its end.
const still = matchMedia('(prefers-reduced-motion: reduce)');
const smooth = () => (still.matches ? 'auto' : 'smooth');
const PIN = 12; // px between the window's top and the question pinned there
// px more than that kept under the conversation, so the question box stays held at the bottom of the window
// even in a frame where the reply is briefly shorter (the download line and meter going), before the spacer catches up
const SLACK = 64;
const spacer = document.createElement('div');
spacer.setAttribute('aria-hidden', 'true');
// The question pinned at the top, and the window's height to leave room for: a phone's tallest (its toolbars
// slid away), or the page would get shorter as they slide and pull everything down.
let pin = null;
const tallest = () => {
  const probe = document.createElement('div');
  probe.style.cssText = 'position:fixed;top:0;height:100vh;height:100lvh;visibility:hidden';
  document.body.append(probe);
  const h = Math.max(probe.offsetHeight, innerHeight);
  probe.remove();
  return h;
};

// Adds to the conversation, before the spacer.
function put(el) {
  spacer.isConnected ? spacer.before(el) : $('log').append(el);
}

// The room the question box takes at the bottom of the window (the switches under it stay below the fold).
function boxRoom() {
  const form = $('form');
  return parseFloat(getComputedStyle($('log')).marginBottom) + form.offsetHeight + parseFloat(getComputedStyle(form).bottom);
}

// While a reply waits for the model, its download row and the first download's note go with it in one frame (about
// 100 px, more than SLACK): the room they take is kept as well, so nothing moves when they go.
function waitRoom() {
  let n = 0;
  for (const el of $('log').querySelectorAll('.msg.bot > .dl, .msg.bot > .dl-note')) n += el.offsetHeight + parseFloat(getComputedStyle(el).marginTop);
  return n;
}

function fitSpacer() {
  const r = spacer.getBoundingClientRect();
  let h = 0;
  if (pin?.el.isConnected && spacer.isConnected) h = Math.max(0, pin.screen - PIN - (r.top - pin.el.getBoundingClientRect().top) - boxRoom() + SLACK + waitRoom());
  if (Math.abs(h - r.height) > 0.5) spacer.style.height = `${h}px`;
}

// How far the end of the conversation is below the top of the question box.
function hidden() {
  const last = spacer.isConnected ? spacer.previousElementSibling : $('log').lastElementChild;
  return last ? last.getBoundingClientRect().bottom - $('form').getBoundingClientRect().top : 0;
}
const showJump = () => ($('jump').hidden = hidden() < 8);
// Brings the end of the conversation into view, above the question box.
function toEnd() {
  const d = hidden();
  if (d > 0) scrollBy({ top: d + 16, behavior: smooth() });
}

// Layout changes are seen after layout and before paint, so the spacer gives back what the reply took in the
// same frame.
new ResizeObserver(() => {
  fitSpacer();
  showJump();
}).observe($('log'));
addEventListener('scroll', showJump, { passive: true });
let width = innerWidth;
addEventListener('resize', () => {
  // A phone turned round (not its keyboard opening) has a new height to leave room for.
  if (pin && innerWidth !== width) pin.screen = tallest();
  width = innerWidth;
  fitSpacer();
  showJump();
});

// Tokens arrive in bursts, so the reply is revealed a few characters a frame instead, fast enough to clear
// what has arrived in about 150 ms.
const typing = { el: null, text: '', shown: 0, then: null, last: 0, frame: 0 };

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
    // The waiting dots go in the same frame as the first words come, so the reply never shrinks to nothing.
    if (el.classList.contains('waiting')) {
      el.classList.remove('waiting');
      el.replaceChildren();
    }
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
  typing.frame = left > 0 || typing.then ? requestAnimationFrame(typeFrame) : 0;
}

// A duck scene plays under the reply while it is written: a different one each reply (duck.js).
const head = headDuck();
// The first visit's intro: the heading decodes out of noise (intro.js).
intro({ happy: () => head.done() });

function startDuck(after) {
  const el = document.createElement('pre');
  el.className = 'pond';
  el.setAttribute('aria-hidden', 'true');
  const scene = pickScene();
  let i = 1;
  el.textContent = scene(i);
  after.after(el);
  const timer = setInterval(() => { if (!still.matches) el.textContent = scene(++i); }, 160);
  // When the reply ends the duck fades out but its space stays: taking five lines off the bottom of a page
  // scrolled to its end would slide the whole conversation down. The space goes when the next question is
  // asked, in the same frame as the new messages arrive.
  return () => {
    clearInterval(timer);
    el.classList.add('gone');
    lastPond = el;
  };
}
let lastPond = null;

// Until the first words arrive, the reply shows three dots rising in turn (after a label, if any; null leaves it).
// While the first question waits for the model, `load` adds a row under it: a meter (`f`, 0 to 1, or null while
// busy) and its figures (`figures`; undefined leaves them). Only the label and that row change, so the dots keep
// their rhythm.
function waiting(el, label, load = null) {
  let w = el.querySelector(':scope > .wait');
  if (!w) {
    w = document.createElement('span');
    w.className = 'wait';
    const dots = document.createElement('span');
    dots.className = 'dots';
    dots.setAttribute('aria-label', 'writing');
    for (let k = 0; k < 3; k++) dots.append(document.createElement('i'));
    el.replaceChildren(w, dots);
  }
  if (label !== null && w.textContent !== (label ? `${label} ` : '')) w.textContent = label ? `${label} ` : '';
  let row = el.querySelector(':scope > .dl');
  if (!load) {
    el.querySelector(':scope > .dl-note')?.remove();
    return row?.remove();
  }
  if (!row) {
    row = document.createElement('div');
    row.className = 'dl';
    row.append(meterElement('', 'Model download'), Object.assign(document.createElement('span'), { className: 'n num' }));
    el.append(row);
  }
  Meter.of(row.firstChild).set(load.f);
  if (load.figures !== undefined && row.lastChild.textContent !== load.figures) row.lastChild.textContent = load.figures;
  // What a first download is, under its row (the empty screen under the question has room for it).
  let note = el.querySelector(':scope > .dl-note');
  if (load.note && !note) el.append(Object.assign(document.createElement('p'), { className: 'dl-note', textContent: load.note }));
  else if (!load.note) note?.remove();
}

// A finished reply as Markdown, with its line underneath (stats, if known, and Copy).
function showReply(el, text, stats = '') {
  const md = document.createElement('div');
  md.className = 'md';
  md.innerHTML = render(text || '(no reply)').join('');
  const meta = document.createElement('div');
  meta.className = 'meta';
  if (stats) meta.append(Object.assign(document.createElement('span'), { textContent: stats }));
  if (text) meta.append(copyButton(text));
  el.replaceChildren(md, meta);
  codeButtons(md);
}

// A Copy button on each code block of a finished reply (`md`), copying just its code; and Run under each page its
// HTML, CSS and JavaScript make (an HTML block and the CSS and JS after it; web-code.js's groupsOf), which opens it
// on the code page: in a panel beside the chat, or in a new tab.
function codeButtons(md) {
  const pres = [...(md?.querySelectorAll('pre') ?? [])];
  const blocks = pres.map((pre) => ({ lang: pre.dataset.lang, code: pre.querySelector('code')?.textContent ?? '' }));
  pres.forEach((pre, k) => {
    if (pre.querySelector('.copy-code')) return;
    const b = copyButton(() => blocks[k].code);
    b.className = 'copy-code';
    b.title = 'Copy this code';
    pre.append(b);
  });
  for (const { parts, last } of groupsOf(blocks)) {
    if (pres[last].querySelector('.run-code')) continue;
    const run = Object.assign(document.createElement('button'), { type: 'button', className: 'run-code', textContent: 'Run' });
    run.title = 'Open the code and the page it makes in a panel beside the chat (over it on a small screen). It runs on your device, walled off from the chat';
    run.onclick = () => openCode(parts);
    pres[last].append(run);
  }
}

// The code page (code/index.html), with `parts` ({ html, css, js }) handed over in localStorage under the id in its
// address, or without, your own code: in a panel beside the chat where the window has room (SIDE_MIN), else in a
// sheet over it. (Until 2026-11-03 a narrow window opened it in a new tab, but a phone soon throws away a tab in the
// background that holds the model, so going back to the chat loaded it again, and an app installed on an iPhone
// opened the tab in Safari, which doesn't share its storage, so the code wasn't there.)
const SIDE_MIN = 1140;
let side = null;
function openCode(parts = null) {
  let id = '';
  try {
    if (parts) id = handOver(localStorage, parts);
  } catch {}
  const hash = id ? `#${id}` : '';
  side ??= sidePanel();
  // The file's own address, not its folder's: Hugging Face's static Spaces serve no folder's index.html (/code/
  // goes to huggingface.co/code), and CloudFront serves either.
  side.show(`/code/index.html?embed${hash}`);
  // Where this page is among the conversation's, for the panel's ‹ 2 / 3 ›.
  if (id) {
    const ids = chatPages().map(idOf), index = ids.lastIndexOf(id);
    if (index >= 0) side.post({ codeSide: 'versions', id, index, count: ids.length });
  }
}

// Every page the conversation's replies have made, in order (each reply's HTML, CSS and JS, grouped as its Run
// buttons are).
function chatPages() {
  const pages = [];
  for (const md of $('log').querySelectorAll('.msg.bot .md')) {
    const blocks = [...md.querySelectorAll('pre')].map((pre) => ({ lang: pre.dataset.lang, code: pre.querySelector('code')?.textContent ?? '' }));
    for (const g of groupsOf(blocks)) if (g.parts.html.trim() || g.parts.js.trim()) pages.push(g.parts);
  }
  return pages;
}

// Fix with tiny-ai, on the code page (beside the chat or in a tab of its own): its code and its errors come back as
// the next question, or into the question box if a reply is being written.
addEventListener('message', (e) => {
  const m = e.data;
  if (e.origin !== location.origin || m?.codeSide !== 'fix' || typeof m.parts !== 'object') return;
  const blocks = ['html', 'css', 'js'].filter((k) => String(m.parts[k] ?? '').trim())
    .map((k) => `\`\`\`${k}\n${String(m.parts[k]).trim()}\n\`\`\``).join('\n\n');
  const errors = (Array.isArray(m.errors) ? m.errors : []).slice(0, 3).map((t) => `- ${String(t).slice(0, 300)}`).join('\n');
  const q = `This code gives an error. Please fix it and give me the whole corrected code.\n\n${blocks}\n\nThe console says:\n${errors}`;
  if (busy) {
    $('input').value = q;
    $('input').dispatchEvent(new Event('input'));
  } else ask(q);
});

// The page a reply is writing, shown as it is written (as Claude's artifacts are): once a reply has a page's HTML,
// a wide window's panel opens on it and its code grows in the editor; when the reply is done the page is made and
// shown, as Run would. Closed while the reply is written, the panel stays closed for that reply.
const live = { id: null, on: false, closed: false, at: 0 };
function liveWrite(id, text) {
  if (live.id !== id) Object.assign(live, { id, on: false, closed: false, at: 0 });
  if (live.closed || innerWidth < SIDE_MIN) return;
  const now = performance.now();
  if (now - live.at < 200) return;
  live.at = now;
  const { blocks } = blocksOf(text);
  const page = groupsOf(blocks).filter((g) => g.parts.html.trim()).at(-1);
  // Two lines of it, so a stray tag in passing doesn't open the panel.
  if (!page || page.parts.html.trim().split('\n').length < 2) return;
  side ??= sidePanel();
  if (!live.on) {
    live.on = true;
    side.show('/code/index.html?embed#live');
  }
  const b = blocks[page.last];
  side.post({ codeSide: 'stream', parts: page.parts, tab: /^css$/i.test(b.lang) ? 'css' : /^(js|javascript|mjs)$/i.test(b.lang) ? 'js' : 'html' });
}
// Also for a reply that came too quickly to be shown as it was written.
function liveDone(id, text) {
  const shown = live.id === id;
  if ((shown && live.closed) || innerWidth < SIDE_MIN) return;
  live.on = false;
  const page = groupsOf(blocksOf(text).blocks).filter((g) => g.parts.html.trim()).at(-1);
  if (page) openCode(page.parts);
}

// The panel on the right, as Claude's artifacts and ChatGPT's canvas do it: the code page (?embed: without the site's
// bar, with New tab and Close in its own) slides in from the right edge as the chat moves over to make room, and out
// again when closed (the motion is CSS, chat.html). The line between them is dragged (or focused and moved with the
// arrow keys) to make the panel wider or narrower, kept in this browser (localStorage `code-panel-w`). It is fixed
// under the site's bar, and up to the top once that has scrolled away; the bar stays put. Another reply's code goes
// to the same panel (the code page fades it in). On a window narrower than SIDE_MIN it is a sheet over the whole
// chat instead, which Back closes (as it would a page) and Fix with tiny-ai closes, to show the reply.
function sidePanel() {
  const el = Object.assign(document.createElement('aside'), { className: 'side' });
  el.setAttribute('aria-label', 'Code');
  const edge = Object.assign(document.createElement('div'), { className: 'side-edge', tabIndex: 0 });
  edge.setAttribute('role', 'separator');
  edge.setAttribute('aria-orientation', 'vertical');
  edge.setAttribute('aria-label', 'Width of the code panel (drag, or the arrow keys)');
  const frame = Object.assign(document.createElement('iframe'), { title: 'Code: the editor and the page it makes' });
  // A document viewed here (documents.js) has no Close of its own: a bar with its name and one.
  const bar = Object.assign(document.createElement('div'), { className: 'side-bar' });
  const title = Object.assign(document.createElement('span'), { className: 'side-title' });
  const closeB = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Close', title: 'Close the document' });
  bar.append(title, closeB);
  el.append(edge, bar, frame);
  document.body.append(el);
  const nav = document.querySelector('.topnav');
  const width = () => document.documentElement.clientWidth;
  let w = null, open = false, blank = 0, page = null, ready = false, queue = [];
  try {
    w = Number(localStorage.getItem('code-panel-w')) || null;
  } catch {}
  // Wide enough to work in, and never so wide the chat has under 480 px.
  const size = () => {
    const px = Math.round(Math.min(Math.max(380, w ?? Math.min(960, Math.max(420, width() - 720))), width() - 480));
    document.documentElement.style.setProperty('--side', `${px}px`);
    edge.setAttribute('aria-valuenow', String(px));
  };
  const narrow = () => innerWidth < SIDE_MIN;
  // The frame goes somewhere else in place, not as a step in the tab's history (where Back would first take the
  // panel back through the pages it showed, and then still not leave the chat).
  let shown = null;
  const go = (url) => {
    shown = url;
    try {
      if (frame.contentWindow && frame.hasAttribute('src')) return frame.contentWindow.location.replace(new URL(url, location.href).href);
    } catch {}
    frame.src = url;
  };
  const top = () => open && (el.style.top = el.classList.contains('sheet') ? '0px' : `${Math.max(0, nav.getBoundingClientRect().bottom)}px`);
  const keep = () => {
    try {
      localStorage.setItem('code-panel-w', String(w));
    } catch {}
  };
  // Messages for the code page wait until it has loaded (it says `ready`); only the newest of each kind is kept.
  const post = (m) => {
    if (ready) return frame.contentWindow?.postMessage(m, location.origin);
    queue = [...queue.filter((q) => q.codeSide !== m.codeSide), m];
  };
  const show = (src, { document: docTitle = null } = {}) => {
    clearTimeout(blank);
    size();
    // A document (its name in the bar) or the code page.
    el.classList.toggle('document', docTitle !== null);
    frame.title = docTitle ?? 'Code: the editor and the page it makes';
    if (docTitle !== null) title.textContent = docTitle;
    // Another page (not only another #) loads afresh, and is ready when it says so.
    const at = src.replace(/#.*/, '');
    if (at !== page) {
      page = at;
      ready = false;
    }
    if (shown !== src) go(src);
    if (open) return;
    open = true;
    el.classList.toggle('sheet', narrow());
    top();
    // A sheet is a step back can undo.
    if (narrow() && !history.state?.codeSheet) history.pushState({ ...history.state, codeSheet: true }, '');
    // A frame later, so the panel is drawn off the edge first and slides in from there.
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (!el.classList.contains('sheet')) document.body.classList.add('side');
      el.classList.add('open');
    }));
  };
  // Closed with its step back taken, if it still has one.
  const hide = () => {
    if (open && history.state?.codeSheet) history.back();
    else close();
  };
  addEventListener('popstate', () => {
    if (!history.state?.codeSheet) close();
  });
  closeB.onclick = () => hide();
  const close = () => {
    if (!open) return;
    open = false;
    document.body.classList.remove('side');
    el.classList.remove('open');
    // The page stops once the panel is out of sight (its timers and sounds).
    blank = setTimeout(() => {
      go('about:blank');
      page = null;
      ready = false;
    }, 400);
    // A reply writing its page into it: closed, it stays closed for that reply.
    live.closed = true;
  };
  addEventListener('message', (e) => {
    // From the code page in the panel. WebKit (Safari, every iPhone browser) names this window as the source of a
    // message the frame sends with parent.postMessage from a tap (its Close button), not the frame, so that counts
    // too: the origin is still this site's, and nothing else here sends `codeSide`.
    if (e.origin !== location.origin || (e.source !== frame.contentWindow && e.source !== window)) return;
    const m = e.data ?? {};
    if (m.codeSide === 'close' || (m.codeSide === 'fix' && el.classList.contains('sheet'))) hide();
    else if (m.codeSide === 'ready') {
      ready = true;
      for (const q of queue.splice(0)) frame.contentWindow.postMessage(q, location.origin);
    } else if (m.codeSide === 'go') {
      const pages = chatPages(), i = Number(m.index);
      if (pages[i]) openCode(pages[i]);
    }
  });
  addEventListener('scroll', top, { passive: true });
  // Across SIDE_MIN (a tablet turned round) an open panel becomes the sheet, or the other way.
  addEventListener('resize', () => {
    if (!open) return size();
    el.classList.toggle('sheet', narrow());
    document.body.classList.toggle('side', !narrow());
    size();
    top();
  });
  edge.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    edge.setPointerCapture(e.pointerId);
    // No easing while it follows the pointer, and the frame doesn't take the pointer as it passes over it.
    document.body.classList.add('side-resizing');
    e.preventDefault();
  });
  edge.addEventListener('pointermove', (e) => {
    if (!document.body.classList.contains('side-resizing')) return;
    w = width() - e.clientX;
    size();
  });
  const drop = () => {
    if (!document.body.classList.contains('side-resizing')) return;
    document.body.classList.remove('side-resizing');
    keep();
  };
  edge.addEventListener('pointerup', drop);
  edge.addEventListener('pointercancel', drop);
  edge.addEventListener('keydown', (e) => {
    const d = { ArrowLeft: 40, ArrowRight: -40 }[e.key];
    if (!d) return;
    e.preventDefault();
    w = Number(edge.getAttribute('aria-valuenow')) + (e.shiftKey ? 4 * d : d);
    size();
    keep();
  });
  return { show, hide, post };
}

// The summary of the earlier messages, above the question it was made for, opened on a click.
function compactedNote(memo) {
  const note = document.createElement('details');
  note.className = 'compacted';
  const head = document.createElement('summary');
  const n = memo.upTo / 2;
  head.textContent = `Earlier messages summarised to fit the context (${n} exchange${n === 1 ? '' : 's'})`;
  const body = document.createElement('p');
  body.textContent = memo.summary;
  note.append(head, body);
  return note;
}

// Conversations are kept in this browser (they never leave the device), so a reload, or a phone dropping the tab
// in the background, doesn't lose one. The one open is saved after every reply; Chats lists the rest, newest
// first, to open again or delete. Past KEEP the oldest go. `chat-list` holds their titles, `chat-<id>` each one.
const KEEP = 50;
// A conversation's last runs kept with it (each a few dozen short lines).
const KEEP_RUNS = 20;
let chatId = null;
const store = {
  get(k) {
    try {
      return JSON.parse(localStorage.getItem(k));
    } catch {
      return null;
    }
  },
  set(k, v) {
    try {
      localStorage.setItem(k, JSON.stringify(v));
    } catch {}
  },
  drop(k) {
    try {
      localStorage.removeItem(k);
    } catch {}
  },
};
const chatList = () => {
  const l = store.get('chat-list');
  return Array.isArray(l) ? l : [];
};

function save() {
  if (!chat.length) return;
  chatId ??= `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  // With what the request check holds for it and its last runs (the claims), so they come back with the chat.
  const world = worlds.get(HELD);
  store.set(`chat-${chatId}`, { chat, memo, routes, chosen, formats, world: world ? { intents: world.intents, asked: world.asked } : null, runs: (runs.get(HELD) ?? []).slice(-KEEP_RUNS) });
  const list = chatList().filter((c) => c.id !== chatId);
  list.unshift({ id: chatId, title: chat[0].replace(/\s+/g, ' ').slice(0, 100), at: Date.now() });
  for (const c of list.splice(KEEP)) store.drop(`chat-${c.id}`);
  store.set('chat-list', list);
  store.set('chat-open', chatId);
  showChats();
}

// Back to no conversation: the starter questions and the full heading.
function clearChat() {
  voice.cancel();
  heardWhileBusy = null;
  suggestions = null;
  chat.length = 0;
  memo = null;
  chosen = null;
  pin = null;
  routes.length = formats.length = 0;
  chatId = null;
  worlds.clear();
  runs.clear();
  showClaims();
  store.drop('chat-open');
  document.body.classList.remove('chatting');
  $('log').replaceChildren(empty);
  send({ type: 'reset' });
  showChats();
}

// A saved conversation, shown as it was left (the model reads it again with the next question).
function openChat(id) {
  if (busy) return;
  const saved = store.get(`chat-${id}`);
  clearChat();
  if (!Array.isArray(saved?.chat) || !saved.chat.length || saved.chat.length % 2) return;
  chatId = id;
  store.set('chat-open', id);
  chat.push(...saved.chat);
  memo = saved.memo ?? null;
  chosen = saved.chosen ?? null;
  routes.push(...(saved.routes ?? []));
  formats.push(...(saved.formats ?? []));
  if (saved.world?.intents) worlds.set(HELD, Object.assign(new World(), { intents: saved.world.intents, asked: saved.world.asked ?? null }));
  if (Array.isArray(saved.runs) && saved.runs.length) runs.set(HELD, saved.runs);
  showClaims();
  document.body.classList.add('chatting');
  $('empty').remove();
  const docs = docTurns();
  for (let i = 0; i < chat.length; i += 2) {
    if (memo?.upTo === i) put(compactedNote(memo));
    bubble('user', chat[i]);
    if (routes[i / 2]) put(Object.assign(document.createElement('div'), { className: 'route', textContent: routes[i / 2] }));
    const reply = bubble('bot', '');
    showReply(reply, chat[i + 1]);
    if (docs[i / 2] && chat[i + 1]) documentCard(reply, docs[i / 2], chat[i + 1], chat[i], chat[i - 1], chat.slice(0, i + 1).filter((_, j) => j % 2 === 0).join('\n'));
  }
  againButtons();
  showChats();
  scrollTo(0, document.scrollingElement.scrollHeight);
}

function deleteChat(id) {
  store.drop(`chat-${id}`);
  store.set('chat-list', chatList().filter((c) => c.id !== id));
  if (id === chatId) clearChat();
  else showChats();
}

function when(at) {
  const d = new Date(at), today = new Date().toDateString() === d.toDateString();
  return today ? d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }) : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
}

function showChats() {
  const list = chatList();
  $('chats-b').textContent = list.length ? `Chats (${list.length})` : 'Chats';
  $('chats-list').replaceChildren(...(list.length ? list.map((c) => {
    const item = document.createElement('div');
    item.className = c.id === chatId ? 'item current' : 'item';
    const open = Object.assign(document.createElement('button'), { type: 'button', className: 'open', title: c.title });
    open.append(Object.assign(document.createElement('span'), { className: 't', textContent: c.title }),
      Object.assign(document.createElement('span'), { className: 'when', textContent: when(c.at) }));
    open.onclick = () => {
      $('chats').close();
      openChat(c.id);
    };
    open.disabled = busy;
    if (c.id === chatId) open.setAttribute('aria-current', 'true');
    const del = Object.assign(document.createElement('button'), { type: 'button', className: 'del', textContent: '×', title: 'Delete this chat' });
    del.setAttribute('aria-label', `Delete the chat "${c.title}"`);
    del.disabled = busy && c.id === chatId;
    del.onclick = () => deleteChat(c.id);
    item.append(open, del);
    return item;
  }) : [Object.assign(document.createElement('span'), { className: 'none', textContent: 'No saved chats yet: each one is kept here once it has a reply.' })]));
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

// What each question of the conversation asks for (documents.js's documentTurns): a document, the one before written
// again (a follow-up about it), or nothing.
// The Documents switch under the question box (on unless turned off, remembered): off, no reply is made a file or a
// picture, by the word lists or by the model's choice, and a kept chat's documents show as their text.
let DOCS_ON = true;
try {
  DOCS_ON = localStorage.getItem('chat-documents') !== 'off';
} catch {}
$('documents').checked = DOCS_ON;
$('documents').onchange = () => {
  DOCS_ON = $('documents').checked;
  try {
    localStorage.setItem('chat-documents', DOCS_ON ? 'on' : 'off');
  } catch {}
};
const docTurns = () => (DOCS_ON ? documentTurns(chat.filter((_, i) => i % 2 === 0), formats) : chat.filter((_, i) => i % 2 === 0).map(() => null));

// A reply that is a document (documents.js): the file at the top of the reply, with its kind, name and size, to view
// in the panel (the document as a page; a PDF itself), save, or read as the text it was written as (folded under
// it; the user: "it should just show up as a file and they can also view it in browser"). `turn`: docTurns' entry,
// its kind and look.
function documentCard(reply, turn, text, question, before = null, asked = '') {
  const kind = turn.kind;
  let d;
  try {
    // A document written again is named as the one it rewrites.
    d = makeDocument(kind, text, turn.revise ? turn.about : question, turn.theme, { revise: !!turn.revise, heard: asked });
  } catch (e) {
    // No file of it (a picture the model didn't draw): the reply as text, under a line that says so.
    console.warn(`no ${kind} of this reply: ${e.message ?? e}`);
    reply.classList.remove('doc');
    if (kind === 'svg') {
      const bigger = !alone && !$('model').hidden ? ' A bigger model (the Model menu in Settings) draws better.' : '';
      reply.prepend(Object.assign(document.createElement('p'), { className: 'nopic', textContent: `No picture came out of this reply; what it wrote is below.${bigger}` }));
    }
    return;
  }
  const url = URL.createObjectURL(new Blob([d.bytes], { type: d.mime }));
  const card = Object.assign(document.createElement('div'), { className: 'file' });
  const badge = Object.assign(document.createElement('span'), { className: 'kind', textContent: kind.toUpperCase() });
  const name = Object.assign(document.createElement('span'), { className: 'fname', textContent: d.name });
  const size = Object.assign(document.createElement('span'), { className: 'fsize', textContent: d.bytes.length < 1e6 ? `${Math.max(1, Math.round(d.bytes.length / 1e3))} KB` : `${(d.bytes.length / 1e6).toFixed(1)} MB` });
  const acts = Object.assign(document.createElement('div'), { className: 'acts' });
  const view = Object.assign(document.createElement('button'), { type: 'button', className: 'view', textContent: 'View', title: 'See the document here' });
  let viewUrl = null;
  view.onclick = () => {
    viewUrl ??= d.html ? URL.createObjectURL(new Blob([d.html], { type: 'text/html' })) : url;
    side ??= sidePanel();
    side.show(viewUrl, { document: d.name });
  };
  const save = Object.assign(document.createElement('a'), { className: 'save', textContent: 'Save', href: url, download: d.name, title: 'Save the file to this device' });
  const textB = Object.assign(document.createElement('button'), { type: 'button', className: 'text', textContent: 'Text', title: 'Show or hide the reply as text' });
  textB.onclick = () => reply.classList.toggle('text');
  // A document in the layout schema shows its words as Markdown, not its header and ::: lines (2026-11-07).
  // (As the page has it, its own changes made: numbered headings, a slide moved, a subtitle taken out.)
  if (d.schema) { const md = reply.querySelector('.md'); if (md) md.innerHTML = render(d.words ?? schemaMarkdown(text)).join(''); }
  acts.append(view, save);
  if (kind === 'svg') acts.append(pngButton(url, d));
  acts.append(textB);
  // A picture shows itself, above its name.
  if (kind === 'svg') card.append(Object.assign(document.createElement('img'), { className: 'thumb', src: url, alt: d.name.replace(/\.svg$/, '').replace(/-/g, ' ') }));
  card.append(badge, name, size, acts);
  reply.classList.add('doc');
  reply.prepend(card);
  // A change asked for that came back unchanged (the 4B sent a certificate back as it was, 2026-11-07): said, so the
  // same file isn't taken for the change.
  const same = (x) => String(x ?? '').replace(/\s+/g, ' ').trim();
  // A section asked for by name that the document hasn't ("put the recommendations first" on a report with none):
  // said, rather than nothing happening.
  const said = String(question ?? '').toLowerCase(), missing = (d.unmatched ?? []).filter((n) => said.includes(n.toLowerCase()));
  if (missing.length) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: `It has no section called “${missing[0]}”: nothing was moved or taken out. Its sections are its headings.` }));
  // Sources cited, which the page can't check (the 4B's report "with references" made them up, 2026-11-07): said, when
  // the document is written or its sources are asked about, not again on each change.
  if (d.sources && (!turn.revise || /\b(references?|sources|citations?|bibliography|cite)\b/i.test(String(question ?? '')))) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: `Check its ${d.sources === 1 ? 'reference' : `${d.sources} references`} before you rely on ${d.sources === 1 ? 'it' : 'them'}: a small model can make up sources that look real.` }));
  // A weekday the person gave that the date isn't ("Saturday 14 March 2027", a Sunday): said, their words kept.
  if (d.dateClash) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: d.dateClash }));
  // The note's outline written back unfilled (the 2B's book cover): said, with what to do.
  if (d.outline) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: 'The model wrote back the outline it was given, unfilled. Retry, or choose a bigger model in Settings.' }));
  // A length asked for and not reached ("a 1500-word essay" of about 1,070): said, with the way to more.
  if (d.short) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: `About ${d.short.words.toLocaleString()} words, short of the ${d.short.asked.toLocaleString()} asked for. Ask to "make it longer" or for more on a part.` }));
  if (turn.revise && !turn.restyle && before && same(before) === same(text)) card.after(Object.assign(document.createElement('p'), { className: 'nochange', textContent: 'This came back unchanged. Retry, or ask for the change in other words.' }));
}

// A picture saved as PNG: drawn on a canvas, its longer side 1,024 pixels, on white.
function pngButton(url, d) {
  const b = Object.assign(document.createElement('button'), { type: 'button', className: 'png', textContent: 'PNG', title: 'Save the picture as a PNG' });
  b.onclick = async () => {
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const [w, h] = svgSize(d.svg), k = 1024 / Math.max(w, h);
      const canvas = Object.assign(document.createElement('canvas'), { width: Math.round(w * k), height: Math.round(h * k) });
      const g = canvas.getContext('2d');
      g.fillStyle = '#fff';
      g.fillRect(0, 0, canvas.width, canvas.height);
      g.drawImage(img, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((r) => canvas.toBlob(r, 'image/png'));
      const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: d.name.replace(/\.svg$/, '.png') });
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    } catch (e) {
      b.textContent = "Couldn't";
      setTimeout(() => (b.textContent = 'PNG'), 1500);
    }
  };
  return b;
}

/** A Copy button for `text` (or what a function gives when it is pressed). */
function copyButton(text) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = 'Copy';
  b.title = 'Copy this reply';
  b.onclick = async () => {
    try {
      await copyText(typeof text === 'function' ? text() : text);
      b.textContent = 'Copied';
    } catch {
      b.textContent = "Couldn't copy";
    }
    setTimeout(() => (b.textContent = 'Copy'), 1500);
  };
  return b;
}

// The last exchange can be asked again: Retry writes the reply again (to the same question, with the same packages
// unless another is chosen), and Edit takes the question back into the box, its reply gone, to change and send. Both
// sit on the last reply's line, and leave the conversation before it as it was.
const lastQuestion = () => [...$('log').querySelectorAll(':scope > .msg.user')].at(-1);

function againButtons() {
  for (const b of document.querySelectorAll('.msg.bot .again')) b.remove();
  const meta = [...$('log').querySelectorAll(':scope > .msg.bot > .meta')].at(-1);
  if (!meta || chat.length < 2 || chat.length % 2) return;
  const retryB = Object.assign(document.createElement('button'), { type: 'button', className: 'again', textContent: 'Retry', title: 'Write this reply again' });
  retryB.onclick = () => retry();
  const editB = Object.assign(document.createElement('button'), { type: 'button', className: 'again', textContent: 'Edit', title: 'Take this question back to change it and ask again (its reply goes)' });
  editB.onclick = () => edit();
  meta.append(retryB, editB);
}

// The last reply off the page and out of the conversation, and with `question` the question too.
function dropLast(question) {
  const q = lastQuestion();
  if (!q) return;
  for (let el = q.nextElementSibling; el && el !== spacer;) {
    const next = el.nextElementSibling;
    el.remove();
    el = next;
  }
  if (question) q.remove();
  suggestions = null;
  lastPond = null;
  chat.length -= question ? 2 : 1;
  routes.length = formats.length = chat.length >> 1;
}

function retry(tried = null) {
  if (busy || chat.length < 2 || chat.length % 2) return;
  const q = chat.at(-2);
  dropLast(false);
  ask(q, { again: true, tried });
}

// A page a reply wrote is tried before the reader has to (code/page-check.js: run in a hidden frame, clicked, typed
// into): one that throws, shows nothing, or is wired to do something and never changes is written again, up to
// CHECK_TRIES replies in all (the JavaScript package's first answer works for about 83 requests in 200, one of four
// for about 136; docs/packages.md, *Retry and check*). `?check=0` on the page's address turns it off for this
// browser, `?check=1` back on.
let CHECK_TRIES = 4;
// The menu under the question box sets it (1: the page is tried and never written again; up to 8), remembered.
try {
  const kept = Number(localStorage.getItem('page-tries'));
  if (kept >= 1 && kept <= 8) CHECK_TRIES = kept;
} catch {}
$('tries').value = String(CHECK_TRIES);
$('tries').onchange = () => {
  CHECK_TRIES = Number($('tries').value) || 4;
  try {
    localStorage.setItem('page-tries', String(CHECK_TRIES));
  } catch {}
};
const CHECK_ON = (() => {
  try {
    const q = new URLSearchParams(location.search).get('check');
    if (q !== null) localStorage.setItem('page-check', q === '0' ? '0' : '1');
    return localStorage.getItem('page-check') !== '0';
  } catch {
    return true;
  }
})();
const CHECK_WHY = { 'nothing drawn': 'it showed nothing', 'nothing that changes': 'nothing happened when it was used', 'still busy': 'it never finished loading' };
const whyText = (r) => (r.why.startsWith('error') ? `it stopped with an error (${String(r.errors[0] ?? '').slice(0, 80)})` : CHECK_WHY[r.why] ?? r.why);
// The tries at a page as dot points, each with what was wrong and what was done about it; `last` says how it ended.
function triesList(log, last = null, cls = 'tries') {
  const ul = Object.assign(document.createElement('ul'), { className: cls });
  for (const entry of last ? [...log, last] : log) {
    const li = Object.assign(document.createElement('li'), { textContent: entry.line ?? entry });
    // A try that didn't stay can still be looked at: its code and its page, in the code panel.
    const parts = entry.text ? pageToCheck(entry.text) : null;
    if (parts) {
      const view = Object.assign(document.createElement('button'), { type: 'button', className: 'view-try', textContent: 'View', title: 'Open this try\'s code and the page it makes' });
      view.onclick = () => openCode(parts);
      li.append(' ', view);
    }
    ul.append(li);
  }
  return ul;
}
// Under the reply that stays, once the tries are over (none shown for a page that worked first time).
function showTries(reply, log, last) {
  reply.querySelector('.tries')?.remove();
  if (log.length) reply.append(triesList(log, last));
}

async function checkReply(reply, text, meta, n, kept = null, log = []) {
  try {
    await checkReplyHeld(reply, text, meta, n, kept, log);
  } finally {
    // The code shows now, and the panel opens on its page: it has been tried, and this is the reply that stays (one
    // written again is gone, and was never shown).
    reply.classList.remove('hold-code');
    if (reply.isConnected && !busy && chat.length % 2 === 0 && reply === [...$('log').querySelectorAll(':scope > .msg.bot')].at(-1)) liveDone(null, chat.at(-1));
  }
}
async function checkReplyHeld(reply, text, meta, n, kept, log) {
  // A reply with JavaScript and no page (a class, a function with its examples) is run too: it fails on an error
  // nobody caught or on never finishing, and is then sent back with the console's words as a page is.
  const script = scriptToCheck(text, chat.length >= 4 ? String(chat.at(-3)) : null);
  const parts = pageToCheck(text) ?? (script ? { html: '', css: '', js: script } : null);
  // A rewrite with nothing to try (cut off before its code ended, or no code at all): the earlier try stays.
  if (!parts && kept) return keepEarlier(reply, kept, Object.assign(document.createElement('span'), { className: 'page-check' }), log, { line: `Try ${n}: it had no whole program to run. Kept try ${kept.n}.`, text });
  if (!parts) return;
  const note = Object.assign(document.createElement('span'), { className: 'page-check', textContent: script ? 'Running the code…' : 'Trying the page…' });
  meta.append(note);
  let r = await checkPage(parts, { asked: String(chat.at(-2) ?? '') });
  // A script's claims are what it printed (run, not only parsed); a page's, what the probe saw of it.
  const ran = !!script;
  if (script) r.claims = r.printed.length ? r.printed.map((l) => `It printed: ${l}`) : ['It printed nothing.'];
  const run = recordRun({ request: String(chat.at(-2) ?? ''), n, kind: script ? 'script' : 'page', claims: r.claims ?? [], errors: r.errors ?? [] });
  // A script alone shows nothing and changes nothing, rightly: only its errors count.
  if (script) r = r.errors.length || r.why === 'still busy' ? r : { ...r, works: true, why: 'works' };
  // A mistake in the code that the program caught and printed is still a mistake (the 4B's save called
  // fs.existsSync on fs/promises inside a try, and "Save failed: fs.existsSync is not a function" was only printed):
  // JavaScript's own words for one, not a message the program wrote for a wrong input.
  const slip = script && r.works ? slipOf(r.printed) : null;
  if (slip) r = { ...r, works: false, why: `error: ${slip}`, errors: [slip.replace(/^error:\s*/, '')] };
  Object.assign(run, { works: r.works, why: r.works ? 'it works' : whyText(r) });
  saveHeld();
  showClaims();
  const tries = n > 1 ? `, try ${n} of ${CHECK_TRIES}` : '';
  // Still the last reply, and nothing asked since: it may be written again.
  const last = () => !busy && reply.isConnected && chat.length % 2 === 0 && chat.at(-1) === text;
  if (r.works) {
    note.textContent = `Page tried: it works${tries}`;
    if (!(WORLD_ON && alone && (!script || ran) && last())) showTries(reply, log, `Try ${n}: it works. Kept.`);
    // Only of a model that answers alone (the 2B and 4B): the 0.8B's lists invent things never asked for (a tip
    // calculator's "button to subtract money"), and a page would be written again for them.
    // A program with no page is judged as a program, by what it printed (as a page it was "0 of 8 seen", and
    // "write the whole page again" made the model write an HTML page); one only parsed, not at all.
    if (WORLD_ON && alone && (!script || ran) && last()) await worldCheck(reply, text, note, r, n, kept, tries, log, run, !!script);
    return;
  }
  const failed = `Try ${n}: ${whyText(r)}.`;
  // What went wrong goes back to the model with the code, worded as Fix with tiny-ai words it (the web packages
  // learnt to mend from that); a mend that fails too is followed by a fresh writing from the request, then a mend
  // of that.
  // Not of a model answering alone where nothing was thrown ("nothing happened when it was used"): the 4B, shown its
  // page and those words, wrote one 82% the same that failed the same way (a second try worked for 20 of 89, asked
  // again from the request for 35; after an error the two are level, 8 and 9 of 20; scripts/mend_arms.mjs).
  const mend = n % 2 === 1 && !(alone && !r.errors.length);
  // (A script as the reply wrote it, not the copy that was run: a Node program's has the stand-ins around it.)
  const wrote = script ? { js: scriptOf(text) } : parts;
  const blocks = ['html', 'css', 'js'].filter((k) => String(wrote[k] ?? '').trim()).map((k) => `\`\`\`${k}\n${String(wrote[k]).trim()}\n\`\`\``).join('\n\n');
  const feedback = r.errors.length
    ? `This code gives an error. Please fix it and give me the whole corrected code.\n\n${blocks}\n\nThe console says:\n${r.errors.map((t) => `- ${String(t).slice(0, 300)}`).join('\n')}`
    : `I opened this page and used it: ${whyText(r)}. Please fix it and give me the whole corrected code.\n\n${blocks}`;
  if (n < CHECK_TRIES && last()) retry({ n: n + 1, why: whyText(r), kept, before: mend ? text : null, feedback: mend ? feedback : null, mend, log: [...log, { line: `${failed} Fix: ${mend ? 'sent back with what went wrong, to be mended' : 'written again from the request'}.`, text }] });
  else if (kept && last()) keepEarlier(reply, kept, note, log, { line: `${failed} Kept try ${kept.n}, which ran.`, text });
  else {
    note.textContent = `Page tried: ${whyText(r)}${tries}`;
    showTries(reply, log, `${failed} No tries left: this is the last one.`);
  }
}

// What was meant against what was made (code/world.js; docs/packages.md, *A list of expectations*): off until
// the Req check button under the question box is pressed (or `?world=1`; `?world=0` off again). The request's expectations are held for the conversation, a page that runs is
// judged against them by the model from what the probe saw, and one with an expectation not met is written again
// with the list and what was seen. `kept` is the best page so far that ran ({ text, met, line }): a rewrite that
// doesn't run, or meets fewer, gives way to it at the end.
let WORLD_ON = (() => {
  try {
    const q = new URLSearchParams(location.search).get('world');
    if (q !== null) localStorage.setItem('page-world', q === '1' ? '1' : '0');
    return localStorage.getItem('page-world') === '1';
  } catch {
    return false;
  }
})();
// A test for each thing asked for (world.js's TEST_SYSTEM), written by the model from the code and run in the
// sandbox: on with the request check for programs with no page, where the judge has only what was printed to go on
// (`?tests=0` turns it off for a browser, `?tests=1` on again). For pages it is off: against readers' verdicts on 460
// expectations the 4B's tests were wrong more often than its judging from what the probe saw (docs/packages.md,
// *A test for each thing asked for*); `?tests=pages` has them written for pages too.
const TESTS = (() => {
  try {
    const q = new URLSearchParams(location.search).get('tests');
    if (q !== null) localStorage.setItem('page-tests', q === '0' ? '0' : q === 'pages' ? 'pages' : '1');
    return localStorage.getItem('page-tests') ?? '1';
  } catch {
    return '1';
  }
})();
// Its switch under the question box (shown where the model answers alone), remembered.
$('world').setAttribute('aria-pressed', String(WORLD_ON));
$('world').onclick = () => {
  WORLD_ON = !WORLD_ON;
  $('world').setAttribute('aria-pressed', String(WORLD_ON));
  try {
    localStorage.setItem('page-world', WORLD_ON ? '1' : '0');
  } catch {}
};
// The expectations held, a conversation each (by its first message; a page loaded again starts its list from the
// request then asked).
// What is held belongs to the conversation that is open (`HELD`): kept with it in the browser (`save`), put back
// when it is opened again (`openChat`), and gone with a new one (`clearChat`).
const HELD = 'open';
// Saved when what is held changes, between a reply and the next question (a conversation is kept whole or not at all).
const saveHeld = () => { if (chat.length && chat.length % 2 === 0 && !busy) save(); };
const worlds = new Map();
const sides = new Map();
let nextSide = 1;
const sideAsk = (system, user, maxTokens) => new Promise((done) => {
  const id = `side-${nextSide++}`;
  sides.set(id, done);
  send({ type: 'side', id, system, user, maxTokens });
});
// For each thing asked for, the thing seen that a trained predictor puts nearest to it (the worker's `near`,
// code/world-predict.js): `[{ claim, score }]`, or null where it can't be had. It points at the evidence; the judge decides.
const nearAsk = (expectations, claims) => new Promise((done) => {
  const id = `side-${nextSide++}`;
  sides.set(id, done);
  send({ type: 'near', id, expectations, claims });
});
/** The line under an expectation for its test: how it ended, with the test's code behind it (its tooltip). */
function testLine(tests, i) {
  const t = tests?.[i];
  if (!t) return null;
  const words = { pass: 'its test passed', fail: `its test failed${t.said ? ` (${t.said})` : ''}`, broken: `its test couldn't be run (${t.said})` }[t.result];
  return Object.assign(document.createElement('span'), { className: 'near', textContent: words, title: t.code });
}
/** The line under an expectation: the thing seen nearest to it, and how near (a cosine). */
function nearLine(near, claims, i) {
  const n = near?.[i];
  if (!n) return null;
  return Object.assign(document.createElement('span'), { className: 'near', textContent: `nearest thing seen (${n.score.toFixed(2)}): ${claims[n.claim]}` });
}
// The claims database, a conversation's (by its first message): every time a reply's page or script was run, what
// was seen of it (`runs`), beside what is held as asked for (`worlds`, where the request check is on). The Claims
// button under the question box pops it out in a box that stays open beside the chat and fills as runs come.
const runs = new Map();
function recordRun(run) {
  if (!runs.has(HELD)) runs.set(HELD, []);
  runs.get(HELD).push(run);
  saveHeld();
  return run;
}
function showClaims() {
  const box = $('claims-box');
  if (!box.open) return;
  const el = (tag, text = '', cls = '') => Object.assign(document.createElement(tag), { textContent: text, className: cls });
  const body = $('claims-body'), world = worlds.get(HELD), list = runs.get(HELD) ?? [];
  body.replaceChildren();
  body.append(el('h4', 'Asked for (held through the conversation)'));
  if (!world?.intents.length) body.append(el('p', WORLD_ON && alone ? 'Nothing held yet: the list is written when a page a reply wrote has run.' : 'Nothing held: the list is kept only with Request check on (the 2B and 4B).', 'none'));
  else {
    const held = el('ul');
    for (const i of world.intents) held.append(el('li', i.retired ? `${i.text} (from: ${i.from}; retired by: ${i.retired})` : `${i.text} (from: ${i.from})`, i.retired ? 'retired' : ''));
    body.append(held);
  }
  body.append(el('h4', `Runs (${list.length})`));
  if (!list.length) body.append(el('p', 'Nothing run yet in this conversation: a reply with a page or a script is run when it is written.', 'none'));
  list.forEach((r, k) => {
    const d = el('details', '', 'run');
    d.open = k === list.length - 1;
    d.append(el('summary', `${k + 1}. ${r.request.replace(/\s+/g, ' ').slice(0, 70)} \u00b7 try ${r.n} \u00b7 ${r.why ?? 'running\u2026'}${r.verdicts ? ` \u00b7 ${r.verdicts.filter((v) => v === 'met').length} of ${r.verdicts.length} seen` : ''}`));
    if (r.verdicts) {
      d.append(el('h5', 'Judged against what was asked for'));
      const v = el('ul');
      r.expectations.forEach((e, i) => {
        const li = el('li', `${{ met: '\u2713 seen', 'not met': '\u2717 not seen', unseen: "? couldn't tell" }[r.verdicts[i]]}: ${e}`, `v-${r.verdicts[i].replace(' ', '-')}`);
        const line = nearLine(r.near, r.claims, i), test = testLine(r.tests, i);
        if (test) li.append(test);
        if (line) li.append(line);
        v.append(li);
      });
      d.append(v);
    }
    if (r.errors.length) {
      d.append(el('h5', 'Errors'));
      const e = el('ul');
      for (const t of r.errors) e.append(el('li', t));
      d.append(e);
    }
    d.append(el('h5', r.kind === 'script' ? 'Seen when the script was run' : 'Seen when the page was used'));
    const c = el('ul');
    for (const t of r.claims) c.append(el('li', t));
    if (!r.claims.length) c.append(el('li', 'Nothing: it never finished loading.'));
    d.append(c);
    body.append(d);
  });
}
$('claims').onclick = () => {
  const box = $('claims-box');
  if (box.open) box.close();
  else box.show();
  $('claims').setAttribute('aria-pressed', String(box.open));
  showClaims();
};
$('claims-close').onclick = () => {
  $('claims-box').close();
  $('claims').setAttribute('aria-pressed', 'false');
};

// The claim store, under the reply, folded: what is held as asked for (each line with whether this page showed it;
// lines a later request retired, struck through, with that request) and what was seen when the page was used.
function showStore(reply, world, store) {
  const open = reply.querySelector('.store')?.open;
  reply.querySelector('.store')?.remove();
  if (!store) return;
  const el = (tag, text, cls = '') => Object.assign(document.createElement(tag), { textContent: text, className: cls });
  const box = el('details', '', 'store');
  Object.assign(box, { open: !!open, store });
  box.append(el('summary', `Claim store: ${store.expectations.length} held, ${store.claims.length} seen`));
  box.append(el('h4', 'Asked for (held through the conversation)'));
  const held = el('ul', '');
  store.expectations.forEach((e, i) => {
    const li = el('li', `${{ met: '\u2713 seen', 'not met': '\u2717 not seen', unseen: "? couldn't tell" }[store.verdicts[i]]}: ${e}`, `v-${store.verdicts[i].replace(' ', '-')}`);
    const line = nearLine(store.near, store.claims, i), test = testLine(store.tests, i);
    if (test) li.append(test);
    if (line) li.append(line);
    held.append(li);
  });
  for (const i of world.intents.filter((x) => x.retired)) held.append(el('li', `${i.text} (retired by: ${i.retired})`, 'retired'));
  box.append(held, el('h4', 'Seen when the page was used'));
  const seen = el('ul', '');
  for (const c of store.claims) seen.append(el('li', c));
  box.append(seen);
  reply.append(box);
}
function keepEarlier(reply, kept, note, log = [], last = null) {
  chat[chat.length - 1] = kept.text;
  showReply(reply, kept.text);
  reply.querySelector('.meta')?.append(Object.assign(note, { textContent: `${kept.line}; an earlier try kept` }));
  showTries(reply, log, last);
  if (kept.store) showStore(reply, worlds.get(HELD), kept.store);
  againButtons();
  save();
}
async function worldCheck(reply, text, note, r, n, kept, tries, log = [], run = null, script = false) {
  const request = String(chat.at(-2) ?? ''), key = chat[0];
  const still = () => !busy && reply.isConnected && chat.length % 2 === 0 && chat.at(-1) === text && chat[0] === key;
  let world = worlds.get(HELD);
  if (!world) worlds.set(HELD, (world = new World()));
  if (world.asked !== request) {
    note.textContent = 'Page tried: it works; listing what was asked for…';
    const held = world.live();
    world.hold(parseList(await sideAsk(script ? LIST_SYSTEM_SCRIPT : LIST_SYSTEM, listAsk(held, request, script), 300), held.length ? 8 : 6), request);
  }
  const expectations = world.live();
  if (!expectations.length || !r.claims?.length || !still()) return showTries(reply, log, `Try ${n}: it works. Kept.`);
  // A test for each expectation, written by the model from the code and run among the program's own names: one that
  // passes or fails is that expectation's verdict. The judge, from what the probe saw, is asked only where an
  // expectation has no test that ran.
  let tests = [], results = [];
  if (TESTS === 'pages' || (TESTS === '1' && script)) {
    note.textContent = 'Page tried: it works; writing a test for each thing asked for…';
    const parts = script ? { js: scriptOf(text) ?? '' } : pageToCheck(text) ?? {};
    const code = ['html', 'css', 'js'].filter((k) => String(parts[k] ?? '').trim()).map((k) => `\`\`\`${k}\n${String(parts[k]).trim()}\n\`\`\``).join('\n\n');
    tests = parseTests(await sideAsk(script ? TEST_SYSTEM_SCRIPT : TEST_SYSTEM, testAsk(expectations, code, script), 150 * expectations.length + 100), expectations.length);
    if (!still()) return;
    if (tests.length) {
      note.textContent = 'Page tried: it works; running the tests…';
      results = await runChecks(text, tests, { before: chat.length >= 4 ? String(chat.at(-3)) : null });
      if (!still()) return;
    }
  }
  const tested = withChecks(Array(expectations.length).fill(null), results);
  let judged = Array(expectations.length).fill('unseen');
  if (tested.includes(null)) {
    note.textContent = 'Page tried: it works; checking it against what was asked for…';
    judged = parseVerdicts(await sideAsk(script ? JUDGE_SYSTEM_SCRIPT : JUDGE_SYSTEM, judgeAsk(expectations, r.claims, script), 20 * expectations.length), expectations.length);
  }
  const verdicts = withChecks(judged, results);
  // Each expectation's test, where it had one: its code, how it ended and what it gave.
  const tried = expectations.map((_, i) => { const t = tests.find((x) => x.n === i + 1), g = results.find((x) => x.n === i + 1); return t && g ? { code: t.code, result: g.result, said: g.said } : null; });
  const met = verdicts.filter((v) => v === 'met').length, missed = verdicts.filter((v) => v === 'not met').length;
  const line = `Page tried: it works; ${met} of ${expectations.length} things asked for seen${tries}`;
  note.textContent = line;
  note.title = expectations.map((e, i) => `${{ met: '✓', 'not met': '✗', unseen: '?' }[verdicts[i]]} ${e}`).join('\n');
  if (!still()) return;
  // Written again only while that gets closer: a rewrite that met no more than the page before it ends the tries
  // (what the probe can't see, a counter stopping at 100, would otherwise be written four times), and that page stays.
  const store = { expectations, verdicts, claims: r.claims, tests: tried };
  if (run) Object.assign(run, { expectations, verdicts, tests: tried });
  saveHeld();
  showClaims();
  showStore(reply, world, store);
  // Each expectation's nearest thing seen, when it comes (pages only: the predictor never saw what scripts print).
  if (!script) nearAsk(expectations, r.claims).then((near) => {
    if (!near) return;
    store.near = near;
    if (run) run.near = near;
    saveHeld();
    showClaims();
    if (reply.querySelector('.store')?.store === store) showStore(reply, world, store);
  });
  const best = !kept || met > kept.met ? { text, met, line, n, store } : kept;
  const notSeen = expectations.filter((_, i) => verdicts[i] === 'not met').map((e) => `"${e}"`).join(', ');
  const ran = `Try ${n}: it ran, ${met} of ${expectations.length} things asked for seen${notSeen ? `; not seen: ${notSeen}` : ''}.`;
  if (missed && n < CHECK_TRIES && best !== kept) retry({ n: n + 1, why: `${missed} of ${expectations.length} things asked for weren't seen`, kept: best, before: text, feedback: feedbackOf(expectations, verdicts, r.claims, script, failedTests(expectations, tests, results)), log: [...log, { line: `${ran} Fix: written again with what was seen and the list.`, text }] });
  else if (kept && best === kept) keepEarlier(reply, kept, note, log, { line: `${ran} No closer: kept try ${kept.n}.`, text });
  else showTries(reply, log, `${ran} Kept.`);
}

function edit() {
  if (busy || chat.length < 2 || chat.length % 2) return;
  const q = chat.at(-2);
  dropLast(true);
  // Nothing left: the chat isn't kept, and the page starts again (with the question in the box).
  if (chat.length) {
    save();
    againButtons();
  } else deleteChat(chatId);
  const box = $('input');
  box.value = q;
  box.dispatchEvent(new Event('input'));
  box.focus();
  box.setSelectionRange(q.length, q.length);
}

// Under the router's line: what answers instead (the router's pick, any published package, or the base model alone).
// Choosing answers the question again with it, and keeps it for the rest of this chat. Scores order the packages.
function packagePicker(m) {
  const row = document.createElement('p');
  row.className = 'pick';
  const sel = document.createElement('select');
  sel.setAttribute('aria-label', 'Answer with');
  const order = new Map(m.scores.map((x, i) => [x.domain, i]));
  const rank = (d) => order.get(d) ?? Infinity;
  const choices = [...m.choices].sort((a, b) => rank(a.domain) - rank(b.domain) || a.domain.localeCompare(b.domain));
  sel.append(new Option("the router's pick", ''), ...choices.map((c) => new Option(`the ${c.domain} package`, c.domain)), new Option('the base model alone', 'base'));
  sel.value = chosen ?? '';
  sel.disabled = busy;
  sel.title = 'Answers this question again with it, and the rest of this chat too';
  sel.onchange = () => {
    chosen = sel.value || null;
    retry();
  };
  row.append('Answer with ', sel);
  return row;
}

function bubble(cls, text) {
  $('empty')?.remove();
  const d = document.createElement('div');
  d.className = `msg ${cls}`;
  d.textContent = text;
  put(d);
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
  showChats();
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

// Replies that are slow to write: past a few, a suggestion to try the other device (the GPU where WebGPU is, or the
// CPU if the GPU is the slow one), next to the reply's stats and on the talk screen, with a button that switches.
// Writing speed only (the first word to the end), so a long conversation read first doesn't count against it.
const SLOW = 8; // tokens a second: about reading speed, and only just ahead of the voice
const speed = {
  rates: [],
  gpu: false,
  canGpu: false,
  told: false,
  device(m) {
    if (m.gpu !== this.gpu) this.rates = [];
    this.gpu = m.gpu;
    this.canGpu = !!navigator.gpu && !m.gpuError;
    this.told = false;
  },
  /** A finished reply of `tokens`, its first at `firstAt`: answers the suggestion to show, if it is time for one. */
  add(tokens, firstAt) {
    if (!firstAt || tokens < 12) return null;
    this.rates.push((1000 * (tokens - 1)) / (performance.now() - firstAt));
    this.rates = this.rates.slice(-3);
    const median = [...this.rates].sort((a, b) => a - b)[Math.floor(this.rates.length / 2)];
    let dismissed = false;
    try {
      dismissed = localStorage.getItem('chat-slow-tip') === (this.gpu ? 'gpu' : 'cpu');
    } catch {}
    if (this.told || dismissed || this.rates.length < 2 || median >= SLOW || (!this.gpu && !this.canGpu)) return null;
    this.told = true;
    const text = this.gpu ? `Slow on the GPU here (${median.toFixed(1)}/s): the CPU may be faster` : `Slow on the CPU (${median.toFixed(1)}/s): try the GPU`;
    const tip = Object.assign(document.createElement('span'), { className: 'slow' });
    const go = Object.assign(document.createElement('button'), { type: 'button', textContent: this.gpu ? 'Use the CPU' : 'Use the GPU' });
    const no = Object.assign(document.createElement('button'), { type: 'button', textContent: 'No thanks', title: "Don't suggest this again" });
    const done = () => {
      tip.remove();
      talk.notice(null);
    };
    go.onclick = () => {
      done();
      if ($('gpu').disabled) return;
      $('gpu').checked = !this.gpu;
      $('gpu').onchange();
    };
    no.onclick = () => {
      done();
      try {
        localStorage.setItem('chat-slow-tip', this.gpu ? 'gpu' : 'cpu');
      } catch {}
    };
    tip.append(text, go, no);
    talk.notice(text, go.textContent, () => go.onclick());
    return tip;
  },
};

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
  // A reader at the end of the conversation is shown the questions; anyone scrolled elsewhere is left there.
  const atEnd = hidden() < 8;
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
  if (atEnd) toEnd();
}

// Asks `text`; with `again`, the conversation already ends with it (Retry), and its reply is written again. With
// `id`, it was asked ahead in voice mode (guess): it is shown, and its messages so far are replayed by adopt().
function ask(text, { again = false, id: given = null, enough = false, tried = null } = {}) {
  text = text.trim();
  if (!text || busy) return;
  if (given === null) dropAhead();
  if (!again) chat.push(text);
  lastPond?.remove();
  lastPond = null;
  // The last reply's suggestions go with the duck's space, in the same frame as the new messages.
  suggestions?.row.remove();
  suggestions = null;
  // Retry, Edit and the choice of package belong to the last exchange only.
  for (const el of document.querySelectorAll('.msg.bot .again, .route .pick')) el.remove();
  const question = again ? lastQuestion() : bubble('user', text);
  const route = document.createElement('div');
  route.className = 'route';
  // A model that answers alone has no router line (empty, it isn't shown).
  route.textContent = alone ? '' : !$('packages').checked ? 'Packages off: the base model alone.' : chosen ? 'Your choice of package…' : 'Asking the router…';
  put(route);
  // Written again because its page failed when tried (checkReply): a line says so while it is written.
  if (tried) put(triesList(tried.log ?? [], `Try ${tried.n} of ${CHECK_TRIES}: being written…`, 'tried'));
  const reply = bubble('bot waiting', '');
  waiting(reply, '');
  const id = given ?? nextId++;
  // In voice mode the reply is said as it is written: short, spoken, and without follow-up questions.
  const spoken = voice.on || given !== null;
  current = { id, reply, route, stopDuck: startDuck(reply), spoken, cut: null, enough, tried: tried?.n ?? 1, kept: tried?.kept ?? null, log: tried?.log ?? [] };
  // With pages tried before they are shown (checkReply), a reply's code stays folded while it is written and
  // tried (the user: "can you not dump the code, not until its done"): a try that fails is never shown.
  // (An earlier reply never stays folded: one cut short by this question would.)
  for (const el of document.querySelectorAll('.msg.hold-code')) el.classList.remove('hold-code');
  if (CHECK_ON && !spoken) reply.classList.add('hold-code');
  // A question for a document (documents.js), or about the one just made: the reply is a file, and "Generating…"
  // until it is written. The model may still choose one where the lists named none (`decide`, the `format` message).
  formats.length = Math.min(formats.length, (chat.length - 1) >> 1);
  current.doc = spoken ? null : docTurns().at(-1);
  if (current.doc) waiting(reply, writingText(current.doc.kind));
  // A picture is drawn by the model alone (the packages are trained on prose).
  if (current.doc?.kind === 'svg' && !alone && $('packages').checked) route.textContent = 'A picture: drawing…';
  if (spoken && given === null) voice.begin({ question: text });
  // The heading shrinks to the duck and the title in the same frame, before the question is scrolled to.
  document.body.classList.add('chatting');
  $('log').append(spacer);
  pin = { el: question, screen: tallest() };
  fitSpacer();
  scrollTo({ top: question.getBoundingClientRect().top + scrollY - PIN, behavior: smooth() });
  setBusy(true);
  head.asked();
  if (!ready) {
    // The reply shows the load from where it has got to, in the frame it appears.
    startLoad();
    showLoad(true);
  }
  // A question to go to the web for (web-browse.js), with the Web switch on: the model browses through the relay,
  // a line at a time beside the conversation, and what it answers is the reply.
  const forWeb = given === null && !spoken && !current.doc && !tried && webOn();
  if (forWeb && (wantsWeb(text) || (chat.length >= 3 && wasWeb(chat.at(-2)) && followsWeb(text)))) return void browseTurn(id, text, route, reply);
  // A question the word lists don't send there ("how old is Tom Cruise") is the model's to say: whether answering
  // it needs something looked up (WEB_NEED_SYSTEM, one word; the user, 2026-11-19).
  if (forWeb && mayWantWeb(text)) return void needsWeb(text).then((yes) => { if (current?.id !== id) return; if (yes) browseTurn(id, text, route, reply); else rest(); });
  rest();
  function rest() {
  // Only the look of the document before changed: it is laid out again from that reply, with no model (and so also
  // while the model loads).
  // (Undone: the reply before the last change.)
  const before = current.doc?.undo ? (chat.length >= 5 ? chat.at(-4) : null) : chat.length >= 3 ? chat.at(-2) : null;
  if (current.doc?.restyle && before && given === null) {
    route.textContent = 'The same document in its new look: laid out again, no model needed.';
    queueMicrotask(() => onWorker({ data: { type: 'done', id, text: before, tokens: 0, ms: 0, restyled: true } }));
    return;
  }
  // A page that ran and missed something asked for (worldCheck): the model sees that page and what was seen of it.
  // (No choice of a file for it: the 4B took "write the whole page again" for a document.)
  if (given === null) send(tried?.feedback ? { ...askMessage(id, [...chat, tried.before, tried.feedback], spoken, again, !tried.mend), decide: null } : tried ? { ...askMessage(id, [...chat], spoken, again, true), decide: null } : askMessage(id, [...chat], spoken, again, false));
  }
}

// The layout schema for documents (schema.js): on for everyone since 2026-11-08, after a day behind `?schema=1`.
// `?schema=0` on the page's address turns it off for this browser (the forms of forms.js again), `?schema=1` back on.
const SCHEMA_ON = (() => {
  try {
    const q = new URLSearchParams(location.search).get('schema');
    if (q !== null) localStorage.setItem('chat-schema', q === '0' ? '0' : '1');
    return localStorage.getItem('chat-schema') !== '0';
  } catch {
    return true;
  }
})();
// Whether this question's document is asked for in the schema: not of the 0.8B with packages off, which writes in it
// badly without its documents package (17 of 235 fit to use, against 233 with it; docs/chat.md, *The layout schema*),
// and gets the forms then; nor of a model alone whose base.json entry says no (`schemaAlone`).
const schemaNow = () => SCHEMA_ON && (alone ? schemaAlone : $('packages').checked);
// The user's messages since the document being changed was first asked for, this one last: a change is asked of the
// 0.8B's documents package as a new request of them all (chat-worker.js, `fresh`).
function docAsks() {
  const turns = docTurns(), users = chat.filter((_, i) => i % 2 === 0);
  let i = turns.length - 1;
  while (i > 0 && turns[i]?.revise) i--;
  return users.slice(i);
}

// `again`: Retry (the worker writes code a little less steadily then, so it can come out different).
// `tried`: written again because its page didn't work when tried (code is then written as freely as prose).
const askMessage = (id, chat, spoken, again = false, tried = false) => ({ type: 'ask', id, chat, memo, temperature: Number($('temp').value), again, tried, maxTokens: spoken ? 300 : 2000,
  packages: $('packages').checked && !alone, own: $('packages').checked, followUps: $('followups').checked && !spoken, spoken, onDevice: $('private').checked,
  // Tools (tools.js): the model may look up the time and this device's details, with what the page sees of it now.
  tools: $('tools').checked, facts: pageFacts(),
  // A picture asks for the drawing package by name (the base model draws where it isn't published).
  pin: current?.doc?.kind === 'svg' ? 'svg' : chosen,
  // Sent with every question, the first too (asked while the model downloads, before it says it can think): a model
  // that can't ignores it (ChatSession.reply).
  // Auto: the worker asks the model first whether this question wants thinking through (ChatSession.needsThinking).
  // A picture isn't thought through first: the 0.8B's thinking went round in circles to its cap before each one, and
  // the drawing package learnt without it.
  // A document with a form isn't thought through first on the 0.8B either: thinking, it signed a card from the note's
  // example and put the whole message in the greeting; without, it filled the header well (forms.js).
  // Nor is a document written again with a change: the 0.8B thought 2,806 tokens (31 s) before writing a checklist
  // again for winter, 43 s before an invitation with its heart moved (2026-11-07).
  // On every model since 2026-11-07: the 4B thought 3,095 tokens (178 s) before adding a school's name to a poster.
  thinking: spoken || current?.doc?.kind === 'svg' || current?.doc?.revise || (current?.doc?.form && !alone) ? false : $('think').value === 'on' ? true : $('think').value === 'auto' ? 'auto' : false,
  // The most it thinks, in tokens (the settings' menu; a phone starts at 512).
  // A document thinks 1,024 tokens at most: the 4B's thinking ran to the 3,072 cap before nearly every design (about
  // three minutes for 140 words), and its designs without thinking were as good (2026-11-07).
  thinkTokens: current?.doc ? Math.min(Number($('think-tokens').value) || 3072, 1024) : Number($('think-tokens').value) || undefined,
  // A question for a document (documents.js): the worker tells the model its reply becomes the file (or, about the
  // one before, that it writes it again with the change).
  // A change to one part of a long document ("make the introduction clearer"): that part alone, rewritten
  // (documents.js's partOf; put back when the reply comes, withPart).
  document: current?.doc ? { kind: current.doc.kind, revise: current.doc.revise, card: !!current.doc.theme?.card, piece: pieceOf(current.doc.about), form: schemaNow() ? null : current.doc.form ?? null, what: whatOf(current.doc.about, current.doc.form), list: isChecklist(current.doc.about), schema: schemaNow(), part: schemaNow() && current.doc.revise && !current.doc.restyle ? partOf(chat.at(-1), chat.at(-2))?.text ?? null : null, asks: schemaNow() && current.doc.revise ? docAsks() : null } : null,
  // None named: the model is asked what the message wants back, where it asks for something (documents.js's
  // mightWantFile; "make me a handout", "is it possible to make me a CV?"). `card`: laid out as a card if a file.
  // A model answering alone (the 2B, the 4B) is asked of every message, and chooses the form too (docs/chat.md,
  // *Changes to a document, checklists, and the model choosing the document*): the worker knows which model it runs
  // (a question asked before the page does is decided the same way); `might` says whether the 0.8B is asked.
  // `schema`: a document chosen so is asked for in the schema too, `kindWord` what its words name (whatOf's first).
  decide: DOCS_ON && !spoken && !current?.doc ? { card: isPrintPiece(chat.at(-1)), piece: pieceOf(chat.at(-1)), might: mightWantFile(chat.at(-1)), list: isChecklist(chat.at(-1)), schema: schemaNow(), kindWord: kindWordOf(chat.at(-1)) } : null });

// Voice mode: `text` asked ahead, as the user pauses, without showing it (see `ahead`). Not while a reply is being
// written (or stopped), whose end the conversation doesn't hold yet; the question is then asked when it comes.
function guess(text) {
  if (ahead?.text === text) return;
  dropAhead();
  if (busy || !ready || !text) return;
  ahead = { id: nextId++, text, msgs: [], done: false, enough: false };
  voice.begin({ question: text, ahead: true });
  send(askMessage(ahead.id, [...chat, text], true));
}

// The question asked ahead given up on: the worker stops it, and what comes of it is ignored, but for a summary of
// the conversation before it, which is still true.
function dropAhead() {
  if (!ahead) return;
  const a = ahead;
  ahead = null;
  if (!a.done) {
    dropped.add(a.id);
    send({ type: 'stop', id: a.id });
  }
  const c = a.msgs.findLast((m) => m.type === 'compacted');
  if (c) {
    memo = c.memo;
    save();
  }
}

// A message for the question asked ahead, kept for adopt(). Its words go to the voice now, which makes them into
// speech, held back: so the reply is ready to be said the moment the question is.
function holdAhead(m) {
  const a = ahead;
  if (m.type === 'text' && voice.text(m.text) >= 3 && !a.enough) {
    // Spoken replies end after three sentences.
    a.enough = true;
    send({ type: 'stop', id: a.id });
  } else if (m.type === 'done') {
    showMemory(m);
    a.done = true;
    if (a.enough) m = { ...m, text: m.text.slice(0, voice.stopAt ?? m.text.length).trimEnd() };
    voice.end(m.text);
  } else if (m.type === 'error') a.done = true;
  a.msgs.push(m);
}

// The question asked ahead is the user's question after all: shown, with what the worker has said of it so far.
function adopt() {
  const a = ahead;
  ahead = null;
  ask(a.text, { id: a.id, enough: a.enough });
  for (const m of a.msgs) onWorker({ data: m });
}

// Voice mode: the user carried on with the question just asked, so it and its reply go (once the worker has stopped
// writing it), and what they said is asked as one question.
function retract() {
  dropAhead();
  if (current?.spoken) {
    current.retract = true;
    send({ type: 'stop', id: current.id });
  } else if (chat.length >= 2 && chat.length % 2 === 0) {
    dropLast(true);
    keepAfterTakingBack();
  }
}

// After a question is taken back: the conversation saved as it now is, or, if nothing is left, not kept (clearChat()
// would forget a question waiting to be asked, so it is kept aside).
function keepAfterTakingBack() {
  const waiting = heardWhileBusy;
  if (chat.length) save();
  else if (chatId) deleteChat(chatId);
  heardWhileBusy = waiting;
  againButtons();
}

// The question being answered taken back (retract): it and the reply begun off the page and out of the conversation.
function takeBack() {
  if (typing.el === current.reply) finishTyping(true);
  current.stopDuck();
  const q = lastQuestion();
  for (let el = q?.nextElementSibling; el && el !== spacer;) {
    const next = el.nextElementSibling;
    el.remove();
    el = next;
  }
  q?.remove();
  chat.pop();
  current = null;
  setBusy(false);
  head.done();
  keepAfterTakingBack();
  afterReply();
}

// After a reply: what was said over it, now that it has stopped, else back to the box.
function afterReply() {
  if (heardWhileBusy) {
    const q = heardWhileBusy;
    heardWhileBusy = null;
    ask(q);
  }
  // Back to the text box for the next question, but not on a touch screen, where that opens the keyboard
  // over the reply, nor in voice mode.
  else if (matchMedia('(pointer: fine)').matches && !voice.on) $('input').focus();
}

worker.onmessage = onWorker;
function onWorker({ data: m }) {
  if (m.id !== undefined && dropped.has(m.id)) {
    if (m.type === 'compacted') {
      memo = m.memo;
      save();
    }
    if (m.type === 'done' || m.type === 'error') dropped.delete(m.id);
    return;
  }
  if (m.type === 'side') {
    sides.get(m.id)?.('near' in m ? m.near : m.text ?? '');
    sides.delete(m.id);
    return;
  }
  if (ahead && m.id === ahead.id) return holdAhead(m);
  if (m.type === 'base') {
    base = m;
    describeModel(m);
    offerModels(m);
    if (m.cached) startLoad();
    // A browser that offers less room than the model (a private window, a full disk) is told so before it downloads.
    // `download` is what comes over the network (its gzip copy); `bytes` what the browser keeps.
    else if (m.room !== null && m.room !== undefined && m.room < m.bytes * 1.05) {
      setModel(`${m.model.split('/').pop()}, ${mb(m.download ?? m.bytes)} to download. This browser offers only ${mb(Math.max(0, m.room))} of room, so it may not keep it, and would download it again next time.`, { button: 'Download' });
    } else setModel(`${m.model.split('/').pop()}, ${mb(m.download ?? m.bytes)} to download once, then kept by your browser.${onMobileData()}`, { button: 'Download' });
  } else if (m.type === 'progress') {
    // The status rows are scrolled away once a question is asked, so its reply shows the download too.
    loadProgress(m.got, m.total);
  } else if (m.type === 'own') {
    // The model in use has packages of its own: its Packages switch shows (chat.html's data-own).
    ownDomains = m.domains ?? [];
    document.documentElement.toggleAttribute('data-own', alone && ownDomains.length > 0);
    showPackages();
  } else if (m.type === 'ready') {
    ready = true;
    for (const go of whenReady.splice(0)) go();
    endLoad();
    say('The model is ready.');
    speed.device(m);
    setReady(`${base.model.split('/').pop()} ready ${where(m)} (${(m.ms / 1000).toFixed(1)} s). Context ${m.context} tokens.${m.warning ? ` ${m.warning}` : ''}`, m);
    if (m.warning) say(m.warning);
    device = where(m);
    showContext(m);
    if (current?.reply.classList.contains('waiting')) waiting(current.reply, '');
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
    // Think is offered for a model that can think first (Qwen's thinking blocks), and remembered for the next visit.
    $('think-l').hidden = !m.thinks;
    document.documentElement.toggleAttribute('data-thinks', !!m.thinks);
    remember({ thinks: !!m.thinks });
    // Downloaded now: the browser is asked to keep it even when space runs short (Chromium decides by itself; Firefox
    // asks the user, once).
    if (m.fresh) navigator.storage?.persisted?.().then((p) => p || navigator.storage.persist()).catch(() => {});
  } else if (m.type === 'net') {
    netLight(m);
  } else if (m.type === 'kept' && !m.ok) {
    // The browser took the download but didn't keep it: said under the model, so the next visit's download isn't a surprise.
    const t = $('model-text').textContent;
    setModel(`${t} This browser didn't keep it (a private window?), so it will download again next time.`);
  } else if (m.type === 'device') {
    speed.device(m);
    showContext(m);
    setReady(`${base.model.split('/').pop()}, ready ${(device = where(m))} (moved in ${(m.ms / 1000).toFixed(1)} s). Context ${context} tokens.${m.warning ? ` ${m.warning}` : ''}`, m);
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
    // The worker let go of the packages it had on the other device.
    loaded.clear();
    $('packs').textContent = 'none loaded on this device yet';
    if (current?.reply.classList.contains('waiting')) waiting(current.reply, '');
  } else if (m.type === 'context') {
    showContext(m);
    $('context').disabled = busy;
    setReady(`${base.model.split('/').pop()}, ready ${device}. Context ${context} tokens.`, m);
  } else if (m.type === 'route' && current?.id === m.id && m.off) {
    current.route.textContent = alone ? '' : current.doc?.kind === 'svg' ? 'A picture: the base model draws it.' : 'Packages off: the base model alone.';
  } else if (m.type === 'format' && current?.id === m.id) {
    // What the model chose the question wants back: a file from here on (and in the kept chat), or the chat.
    formats[(chat.length - 1) >> 1] = m.form ? { kind: m.kind, form: m.form } : m.kind;
    if (m.kind !== 'chat' && !current.doc) {
      current.doc = judgedTurn(chat.at(-1), m.kind, m.form ?? undefined);
      waiting(current.reply, writingText(m.kind));
      if (m.kind === 'svg' && !alone) current.route.textContent = 'A picture: drawing…';
    }
  } else if (m.type === 'route' && current?.id === m.id && current.doc?.kind === 'svg') {
    // A picture: drawn by the drawing package where it is published (asked for by name, `pin`), else the base model.
    const p = m.picks.find((x) => x.name);
    if (p) addPack(p.name, p.status.startsWith('downloaded'));
    current.route.textContent = p ? `A picture: drawn with the ${p.name.replace(/-r\d+$/, '')} package.` : 'A picture: the base model draws it.';
  } else if (m.type === 'route' && current?.id === m.id) {
    current.fresh = !!m.fresh;
    // One short line, what was picked; the downloads, scores and timing open on a tap.
    // A classifier's scores are probabilities (as percentages); the centroids' are closeness, 0 to 1.
    const top = m.scores.slice(0, 3).map((s) => `${s.domain} ${m.scored === 'classifier' ? `${Math.round(100 * s.score)}%` : s.score.toFixed(2)}`).join(', ');
    const d = document.createElement('details'), sum = document.createElement('summary'), more = document.createElement('p');
    if (m.offline) sum.append('offline: ');
    if (!m.picks.length) {
      sum.append(m.pinned === 'base' ? 'your choice: the base model alone'
        : m.pinned ? `your choice (${m.pinned}) isn't published: the base model alone`
        : m.offline && !m.scores.length ? 'the base model alone' : 'no package close enough: the base model alone');
    }
    m.picks.forEach((p, i) => {
      const b = document.createElement('b');
      b.textContent = p.domain === 'docschema' ? 'documents' : p.name ? p.name.replace(/-r\d+$/, '') : p.domain;
      sum.append(...(i ? [' + '] : []), b, p.name ? ' package' : p.missing ? ' → the base model (not downloaded)' : ' → the base model');
      if (p.name || p.missing) more.append(`${b.textContent}: ${p.status}. `);
      if (p.name) addPack(p.name, p.status.startsWith('downloaded'));
    });
    if (m.pinned && m.picks.length) sum.append(' (your choice)');
    if (m.pinned) more.append("Chosen by you for this chat, so the router wasn't asked.");
    else if (m.docs) more.append('A document: written with the documents package, which learnt the page\'s layout, so the router wasn\'t asked.');
    else if (m.scores.length) more.append(`Scores ${top}; ${m.here ? 'picked on this device' : m.offline ? 'picked on this device, as the router is out of reach' : 'routed'} in ${m.ms.toFixed(0)} ms.`);
    else if (m.offline) more.append("No network, and the router isn't kept on this device yet.");
    d.append(sum, more);
    if (m.choices?.length) d.append(packagePicker(m));
    current.route.className = 'route picked';
    current.route.replaceChildren(d);
    if (m.notes?.length) {
      // The passages given with the question, opened on a click.
      const d = document.createElement('details'), sum = document.createElement('summary');
      sum.textContent = `${m.notes.length} ${m.notes.length > 1 ? 'notes' : 'note'} from ${[...new Set(m.notes.map((n) => n.from))].join(', ')}`;
      d.append(sum, ...m.notes.map((n) => Object.assign(document.createElement('p'), { textContent: n.text })));
      current.route.append(d);
    }
  } else if (m.type === 'tools' && current?.id === m.id) {
    // The tools the model called for the question, in place of the router's line (such a turn is answered by the base
    // model alone); what they gave opens on a tap.
    const b = (text) => Object.assign(document.createElement('b'), { textContent: text });
    const what = {
      check_time: (a) => ['looked up ', b(a.timezone ? `the time in ${a.timezone.split('/').pop().replaceAll('_', ' ')}` : 'the time')],
      system_info: () => ['looked up ', b("this device's details")],
      calculate: (a) => ['worked out ', b(a.expression || 'a sum')],
      timer: (a, c) => (c.timer ? ['set a timer for ', b(c.timer.label)] : ['tried to set a timer']),
      random: () => ['picked ', b('at random')],
    };
    const d = document.createElement('details'), sum = document.createElement('summary');
    sum.append(...m.calls.flatMap((c, i) => [...(i ? [' and '] : []), ...(what[c.name] ?? (() => ['used ', b(c.name)]))(c.args, c)]), ' on this device');
    // A timer the model set: the page keeps it and rings it (timers.js); asked again (Retry), the new one takes its place.
    for (const c of m.calls) if (c.timer) timers.add({ ...c.timer, turn: chat.length - 1 });
    d.append(sum, ...m.calls.map((c) => Object.assign(document.createElement('p'), { textContent: c.result })),
      Object.assign(document.createElement('p'), { textContent: `Nothing was sent anywhere; the base model answers with it, without packages (${Math.round(m.ms)} ms).` }));
    current.route.className = 'route picked';
    current.route.replaceChildren(d);
  } else if (m.type === 'compacting' && current?.id === m.id) {
    current.route.textContent = 'Summarising earlier messages to fit the context…';
  } else if (m.type === 'compacted' && current?.id === m.id) {
    memo = m.memo;
    const note = compactedNote(memo);
    // It goes above the question (whose router line sits right under it), which stays where it is on screen.
    const q = current.route.previousElementSibling, y = q.getBoundingClientRect().top;
    q.before(note);
    scrollBy(0, q.getBoundingClientRect().top - y);
  } else if (m.type === 'thinking' && current?.id === m.id) {
    // The thoughts so far, folded above the reply (opened on a tap).
    if (!current.thought) {
      const d = document.createElement('details'), sum = document.createElement('summary'), p = document.createElement('p');
      d.className = 'thinking';
      sum.textContent = 'Thinking…';
      d.append(sum, p);
      current.reply.before(d);
      current.thought = { sum, p, from: performance.now() };
    }
    current.thought.p.textContent = m.text;
    if (!current.thought.done) current.thought.sum.textContent = `Thinking… ${Math.floor((performance.now() - current.thought.from) / 1000)} s`;
  } else if (m.type === 'text' && current?.id === m.id) {
    if (current.thought && !current.thought.done) thoughtFor(current.thought);
    current.firstAt ??= performance.now();
    if (current.doc) {
      // A document: nothing of the text shows while it is written, only that it is being generated.
      waiting(current.reply, writingText(current.doc.kind));
    } else {
      typeTo(current.reply, m.text);
      // (With pages tried first, the panel waits too: it opens on the reply that stays, checkReply.)
      if (!current.spoken && !CHECK_ON) liveWrite(m.id, m.text);
    }
    // Spoken replies end after three sentences: more is a lecture, not an answer, and the voice takes time.
    if (current.spoken && voice.text(m.text) >= 3 && !current.enough) {
      current.enough = true;
      send({ type: 'stop' });
    }
  } else if (m.type === 'done' && current?.id === m.id && current.retract) {
    takeBack();
  } else if (m.type === 'done' && current?.id === m.id) {
    if (current.thought && !current.thought.done) thoughtFor(current.thought);
    const reply = current.reply;
    // Talked over: the conversation keeps what was said of the reply, and the page shows where it stopped.
    const cut = current.cut;
    if (cut !== null) m.text = cut;
    // A part rewritten alone, put back in the document (documents.js's withPart); a document written again keeps the
    // header of the one it rewrites where it lost its own (schema.js's withHeaderOf).
    else if (current.doc?.revise && !m.restyled && m.text && schemaNow() && partOf(chat.at(-1), chat.at(-2))) m.text = withPart(chat.at(-2), partOf(chat.at(-1), chat.at(-2)), m.text);
    // One written afresh (the 0.8B's documents package, asked the change as a new request) keeps the look of the one
    // it replaces (schema.js's withStyleOf).
    else if (current.doc?.revise && !m.restyled && m.text) m.text = current.fresh ? withStyleOf(withHeaderOf(m.text, chat.at(-2)), chat.at(-2)) : withHeaderOf(m.text, chat.at(-2));
    // Asked in the schema, written without its header ("# Seating Plan for Dinner Party" and its tables, the 2B's,
    // 2026-11-07, laid out as plain Markdown, none of a seating plan's handling): the kind asked for as its header.
    else if (schemaNow() && current.doc && !current.doc.revise && m.text && current.doc.kind !== 'svg' && current.doc.kind !== 'xlsx' && !isSchema(m.text) && /^\s*#\s+\S/.test(m.text)) m.text = `---\ntype: ${whatOf(current.doc.about, current.doc.form) ?? (current.doc.kind === 'pptx' ? 'slides' : 'document')}\n---\n${m.text.trimStart()}`;
    else if (current.spoken) {
      // Stopped after three sentences: the start of a fourth goes.
      if (current.enough) m.text = m.text.slice(0, voice.stopAt ?? m.text.length).trimEnd();
      voice.end(m.text);
    }
    const meta = (lastMeta = document.createElement('div'));
    meta.className = 'meta';
    const stats = document.createElement('span');
    // The answer's tokens (and the thinking's), the reply's whole time, and how fast it wrote: every token, thought or
    // answer, from the first to the last, so reading the conversation first doesn't count (a worker that doesn't say,
    // the answer's tokens over the whole time).
    const wrote = m.tokens + (m.thought ?? 0);
    const rate = m.writeMs > 0 && wrote > 1 ? `writing ${((1000 * (wrote - 1)) / m.writeMs).toFixed(1)}/s` : `(${((1000 * m.tokens) / m.ms).toFixed(1)}/s)`;
    // With Think on Auto, whether the model chose to think, and how long the choice took.
    const judged = m.judgeMs ? ` · thinking ${m.thought ? 'chosen' : 'skipped'} in ${(m.judgeMs / 1000).toFixed(1)} s` : '';
    stats.textContent = m.browsed ? m.note : m.restyled ? 'Laid out again from the reply before' : `${m.tokens} tokens${m.thought ? ` (+${m.thought} thinking)` : ''} in ${(m.ms / 1000).toFixed(1)} s${m.writeMs > 0 ? ' · ' : ' '}${rate}${judged}${m.used ? ` · context ${Math.min(100, Math.round((100 * m.used) / m.context))}% full` : ''}`;
    meta.append(stats);
    if (m.text) meta.append(copyButton(m.text));
    const slow = !m.restyled && speed.add(m.tokens, current.firstAt);
    if (slow) meta.append(slow);
    const stopDuck = current.stopDuck;
    for (const sel of current.route.querySelectorAll('.pick select')) sel.disabled = false;
    if (m.text && !current.spoken && !m.restyled) startFollowUps(m.id, reply);
    const heard = current.spoken;
    const id = m.id, written = m.text, question = chat.at(-1), tried = current.tried, keptPage = current.kept, triesLog = current.log;
    for (const el of $('log').querySelectorAll(':scope > .tried')) el.remove();
    let doc = current.doc;
    // A reply in the layout schema to a follow-up about the document before that the lists didn't take for one: that
    // document again, as a file (it showed as the schema's text, 2026-11-07), kept so a kept chat shows it the same.
    if (!doc && written && isSchema(written)) {
      const before = docTurns().at(-2);
      if (before && before.kind !== 'svg' && before.kind !== 'xlsx') {
        doc = { ...before, revise: true, restyle: false };
        formats[(chat.length - 1) >> 1] = before.kind;
      }
    }
    // A document goes from "Generating…" straight to the file: its text, folded from the start, is put in at once
    // rather than typed out (typed, it showed for a moment and went: the user, "the text quickly shows then fades
    // away").
    const filed = !!(doc && written);
    if (filed) reply.classList.add('doc');
    typeTo(reply, cut !== null ? `${cut} —` : m.text || '(no reply)', () => {
      stopDuck();
      if (!busy) head.done();
      reply.append(meta);
      codeButtons(reply.querySelector('.md'));
      if (doc && written) documentCard(reply, doc, written, question, chat.at(-3), chat.filter((_, j) => j % 2 === 0).join('\n'));
      else if (!(CHECK_ON && written && !heard && cut === null && !m.restyled)) liveDone(id, written);
      if (!heard) say(`tiny-ai: ${reply.querySelector('.md')?.textContent ?? ''}`);
      againButtons();
      if (CHECK_ON && written && !doc && !heard && cut === null && !m.restyled) checkReply(reply, written, meta, tried, keptPage, triesLog);
      else reply.classList.remove('hold-code');
      if (suggestions?.reply === reply) {
        suggestions.typed = true;
        showFollowUps();
      }
    });
    chat.push(m.text);
    routes.push(current.route.querySelector('summary')?.textContent ?? current.route.textContent);
    save();
    current = null;
    setBusy(false);
    if (filed) finishTyping();
    afterReply();
  } else if (m.type === 'private') {
    if (m.state === 'downloading') netHold(1500);
    keepState = m;
    showPackages();
  } else if (m.type === 'followups' && suggestions?.id === m.id) {
    suggestions.questions = m.questions;
    showFollowUps();
  } else if (m.type === 'error') {
    voice.cancel();
    const where = current?.reply ?? bubble('bot', '');
    if (typing.el === where) finishTyping(true);
    current?.stopDuck();
    head.failed();
    where.classList.remove('waiting');
    where.classList.add('error');
    where.textContent = m.message;
    say(`Error: ${m.message}`);
    if (current) {
      // The question stays on the page, with a button that asks it again.
      const q = chat.pop();
      const again = Object.assign(document.createElement('button'), { type: 'button', className: 'again', textContent: 'Try again' });
      again.onclick = () => {
        if (busy) return;
        for (let el = lastQuestion()?.nextElementSibling; el && el !== spacer;) {
          const next = el.nextElementSibling;
          el.remove();
          el = next;
        }
        chat.push(q);
        ask(q, { again: true });
      };
      const meta = Object.assign(document.createElement('div'), { className: 'meta' });
      meta.append(again);
      where.append(meta);
    }
    current = null;
    setBusy(false);
    if (!ready) {
      endLoad();
      setModel(`Couldn't load the model: ${m.message}`, { button: base ? 'Try again' : null });
    }
  }
}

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
$('stop').onclick = () => {
  webStop = true;
  send({ type: 'stop' });
};
// Esc stops a reply being written (not over the talk screen or the chats, which Esc closes); / goes to the question
// box from anywhere that isn't a text box.
addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey || talk.open || $('chats').open) return;
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName ?? '') || document.activeElement?.isContentEditable;
  if (e.key === 'Escape' && busy) {
    e.preventDefault();
    send({ type: 'stop' });
  } else if (e.key === '/' && !typing) {
    e.preventDefault();
    $('input').focus();
  }
});
$('jump').onclick = toEnd;
$('talk').onclick = () => {
  if (voice.on) return voice.stop();
  talk.show();
  voice.start().catch((e) => voice.hooks.error(e.message));
};
// The settings, in a dialog over the page: closed by its button, Escape, or a click outside it.
$('settings').onclick = () => {
  $('settings-box').showModal();
  $('settings').setAttribute('aria-expanded', 'true');
};
$('settings-x').onclick = () => $('settings-box').close();
$('settings-box').onclick = (e) => { if (e.target === $('settings-box')) $('settings-box').close(); };
$('settings-box').addEventListener('close', () => $('settings').setAttribute('aria-expanded', 'false'));
$('chats-b').onclick = () => $('chats').showModal();
$('code-b').onclick = () => openCode();
$('chats-x').onclick = () => $('chats').close();
// A click on the dimmed page around it closes it too.
$('chats').addEventListener('click', (e) => {
  if (e.target === $('chats')) $('chats').close();
});
// iPhones don't resize the page for the keyboard (interactive-widget is Chrome's), so the question box is lifted
// by what the keyboard covers, to stay above it. Elsewhere nothing is covered and it stays at 0.
if (window.visualViewport) {
  const vv = visualViewport;
  const lift = () => {
    const covered = vv.scale > 1.01 ? 0 : innerHeight - vv.height - vv.offsetTop;
    document.documentElement.style.setProperty('--kb', `${covered > 40 ? Math.round(covered) : 0}px`);
  };
  vv.addEventListener('resize', lift);
  vv.addEventListener('scroll', lift);
}
$('new').onclick = () => {
  if (!busy) clearChat();
};
$('temp').oninput = () => ($('temp-v').textContent = $('temp').value);
// The site's models (base.json's `others` beside its own): a menu in the Model row, in front of its text (in the
// settings until 2026-11-06), remembered in this browser, and the page starts again with the choice, since the worker
// and everything the page knows of the model are the one it loaded.
function offerModels(b) {
  // An entry made for phones (`phones: true`: a smaller file of the same model, the 2B on its English-and-code
  // vocabulary, 2026-11-05) is listed on a phone in place of the model's full one, and left out on a desktop.
  const all = b.others ?? [];
  // (`phones: false`: not for phones at all, as the first 0.8B at 3 bits was, which a GPU held unpacked.)
  const others = all.filter((o) => (PHONE ? o.phones !== false && (o.phones || !all.some((p) => p.phones && p.model === o.model)) : !o.phones));
  $('model').hidden = others.length === 0;
  if (others.length === 0) return;
  const own = { model: b.chosen ? b.site : b.model, path: b.chosen ? b.sitePath : b.path, bytes: b.chosen ? b.siteBytes : b.bytes };
  modelName = (others.find((o) => o.path === b.chosen) ?? own).model.split('/').pop();
  const sel = $('model');
  // A phone's tab has about 1.5 GB whatever the phone holds: a model over PHONE_MOST (the 4B's 2.4 GB wouldn't
  // download on an iPhone) is listed there but can't be chosen, and one near it (the 2B's 1 GB file closed Safari's
  // tab on an iPhone once) is chosen only past a warning (the user's call, 2026-11-05: "give a major warning").
  sel.replaceChildren(...[own, ...others].map((o, i) => {
    const el = document.createElement('option');
    el.value = i === 0 ? '' : o.path;
    const phoneNo = i > 0 && PHONE && o.bytes > PHONE_MOST;
    const phoneRisk = i > 0 && PHONE && !phoneNo && o.bytes > PHONE_SAFE;
    // On a phone the menu is narrow and its text 16 px (no zoom on focus), so the size stays out of it: the row's
    // text says it for the model chosen, the warning dialog for a bigger one.
    const notes = [...(PHONE ? [] : [mb(o.bytes)]), ...(o.packages === false ? ['no packages'] : []), ...(o.note ? [o.note] : []), ...(phoneNo ? ['needs a desktop'] : phoneRisk ? ['may crash this phone'] : [])];
    el.textContent = `${o.model.split('/').pop()}${notes.length ? ` (${notes.join(', ')})` : ''}`;
    el.disabled = phoneNo;
    return el;
  }));
  sel.value = b.chosen ?? '';
  if (sel.value !== (b.chosen ?? '')) sel.value = '';
  sel.onchange = async () => {
    const o = others.find((x) => x.path === sel.value);
    if (o && PHONE && o.bytes > PHONE_SAFE) {
      // What this browser offers the site to keep the file in, so the dialog says whether it will download every time.
      let quota = null;
      try {
        quota = (await navigator.storage.estimate()).quota ?? null;
      } catch {}
      const keptNote = quota === null ? '' : quota >= o.bytes * 1.05 ? ` This browser offers ${mb(quota)} of storage, so it can keep the file.` : ` This browser offers only ${mb(quota)} of storage, so it can't keep the file and will download it every visit.`;
      if (!confirm(`WARNING: ${o.model.split('/').pop()} needs about ${mb(o.bytes * 1.4)} of memory, and a phone's browser tab usually gets around 1.5 GB whatever the phone has. On an iPhone this model has closed the tab. It also downloads ${mb(o.bytes)} once.${keptNote}\n\nTry it anyway?`)) {
        sel.value = b.chosen ?? '';
        return;
      }
    }
    try {
      if (sel.value) localStorage.setItem('chat-model-path', sel.value);
      else localStorage.removeItem('chat-model-path');
    } catch {}
    location.reload();
  };
}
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
    setModel(`Moving the model to the ${$('gpu').checked ? 'GPU' : 'CPU'}…`, { meter: 'busy' });
    send({ type: 'device', gpu: $('gpu').checked });
  };
}
// How many tokens of the conversation the model reads (remembered in this browser). Longer holds more of a long
// conversation but takes more memory once the conversation is that long (Qwen3.5: 24 MB per 1,024 tokens for each
// package in use; a conversation's memory grows with it) and each token gets slower, so a phone starts at 8K: its
// tab has far less memory to spare, and voice mode needs some of it, but thinking takes up to 3,072 tokens of a reply
// (THINK_TOKENS) and gets only what the answer leaves (4K left it about 1,000 once a conversation had 2,000 tokens).
// Sizes the device can't hold are greyed out.
const PHONE = navigator.userAgentData?.mobile ?? /Android|iPhone|iPod|Mobi/i.test(navigator.userAgent);
// Model files a phone can't hold at all, and ones it may not (its tab's memory, about 1.5 GB, against the file and
// about 0.4 of it again in working memory).
const PHONE_MOST = 1.6e9, PHONE_SAFE = 0.6e9;
if (PHONE) $('context').value = '8192';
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
// With On device (remembered too), the worker keeps the router and every package in the browser (about 14 MB, once)
// and picks packages here, so nothing about a question leaves the device.
// The domains the model in use has a package of its own for, where the site's packages aren't for it (the 4B's
// JavaScript package): told by the worker once the model is loaded.
let ownDomains = [];
const showPackages = () => {
  const on = $('packages').checked, k = keepState;
  $('private').disabled = !on;
  $('privacy').textContent = alone && ownDomains.length && on ? `This model has a package of its own (${ownDomains.join(', ')}): your questions go to the router to see if it fits; the model itself runs on your device.`
    : alone && ownDomains.length ? 'Packages are off: nothing leaves your device, and the model answers alone.'
    : alone ? 'Nothing you type leaves your device: the model answers here, on its own.'
    : !on ? 'Packages are off: nothing leaves your device, and the base model answers alone.'
    : !$('private').checked ? 'Your questions go to the router to pick packages; the model itself runs on your device.'
    : k?.state === 'downloading' ? `Keeping every package on this device: ${mb(k.got)} of ${mb(k.total)}…`
    : k?.state === 'error' ? `Couldn't keep the packages on this device: ${k.message}`
    : `Packages are picked on your device${k?.count ? ` (all ${k.count} kept here)` : ''}: nothing about your questions leaves it.`;
};
// Asked once models/base.json is known (describeModel): a model that answers alone has no use for them.
const keepAll = () => {
  if (base && !alone && $('packages').checked && $('private').checked) send({ type: 'private', on: true });
};
try {
  $('packages').checked = packsOn();
  $('private').checked = localStorage.getItem('chat-private') === 'on';
} catch {}
showPackages();
$('packages').onchange = () => {
  try {
    localStorage.setItem(packsKey(), $('packages').checked ? 'on' : 'off');
  } catch {}
  showPackages();
  keepAll();
};
$('private').onchange = () => {
  try {
    localStorage.setItem('chat-private', $('private').checked ? 'on' : 'off');
  } catch {}
  showPackages();
  keepAll();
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
// The Web switch (web-browse.js): the model reads other sites to answer, off until turned on. The pages come through
// the tiny-ai web extension where this browser has it (front-end/extension: the browser fetches them itself, nothing
// passes through us), else through a relay (base.json's `relay`, or `?relay=<address>` for this browser, a relay on
// this machine only, `?relay=0` to forget it). The switch shows where there is one of those, or a way to get the
// extension (base.json's `webExtension`: { chrome, firefox }, where each browser adds it; on this machine, how to
// load it from its folder): turned on without either, it opens a dialog that says how, and turns on by itself once
// the extension answers.
const FIREFOX = /Firefox\//.test(navigator.userAgent), LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname);
const fromExtension = extensionSource();
let extension = null, webLinks = null, lastWeb = null;
const installLink = () => webLinks?.[FIREFOX ? 'firefox' : 'chrome'] ?? null;
function showWeb() {
  $('web-l').hidden = !(relay || extension !== null || installLink() || LOCAL);
  $('web-how').textContent = extension !== null ? 'The pages it asks for are fetched by the tiny-ai web extension in this browser, without your logins: nothing passes through us.'
    : relay ? 'The pages it asks for are fetched through tiny-ai\'s relay: the one thing here that leaves your device.'
      : 'Needs the tiny-ai web extension: this browser then fetches the pages itself, and nothing passes through us.';
}
function setRelay(address) {
  relay = address;
  showWeb();
}
const webOn = () => (extension !== null || !!relay) && $('web').checked;
const keepWeb = (on) => { try { localStorage.setItem('chat-web', on ? 'on' : 'off'); } catch {} };
const wantWeb = (on) => { try { on ? localStorage.setItem('chat-web-wanted', '1') : localStorage.removeItem('chat-web-wanted'); } catch {} };
try {
  const q = new URLSearchParams(location.search).get('relay');
  // From the address, only a relay on this machine: a link mustn't be able to point someone's browser at a relay of
  // a stranger's (the site's own comes from base.json).
  const local = (a) => { try { return ['localhost', '127.0.0.1', '[::1]'].includes(new URL(a).hostname); } catch { return false; } };
  if (q !== null) q !== '0' && local(q) ? localStorage.setItem('chat-relay', q) : localStorage.removeItem('chat-relay');
  setRelay(localStorage.getItem('chat-relay') ?? relay);
  $('web').checked = localStorage.getItem('chat-web') === 'on';
} catch {}
showWeb();
// The extension says it is here (when the page loads, and when asked): Web turns on if that was what was waited for.
watchExtension((version) => {
  const first = extension === null;
  extension = version;
  showWeb();
  let wanted = $('web-box').open;
  try { wanted ||= localStorage.getItem('chat-web-wanted') === '1'; } catch {}
  if (first && wanted) {
    wantWeb(false);
    $('web').checked = true;
    keepWeb(true);
    if ($('web-box').open) $('web-box').close();
    say('The web extension is here: Web is on.');
  }
});
$('web').onchange = () => {
  if ($('web').checked && extension === null && !relay) {
    // Nothing to fetch pages with yet: the dialog says how to get the extension, and the switch waits for it.
    $('web').checked = false;
    wantWeb(true);
    const link = installLink();
    $('web-get').hidden = !link;
    $('web-dev').hidden = !!link;
    if (link) Object.assign($('web-get'), { href: link, textContent: FIREFOX ? 'Add to Firefox' : 'Add to Chrome', target: FIREFOX ? '' : '_blank' });
    $('settings-box').close();
    $('web-box').showModal();
    return;
  }
  keepWeb($('web').checked);
};
$('web-x').onclick = () => $('web-box').close();
$('web-box').onclick = (e) => { if (e.target === $('web-box')) $('web-box').close(); };
// While the dialog is open the extension is asked for every two seconds (a browser that adds it to open pages
// answers without a reload); closed without it, Web is no longer waited for.
setInterval(() => { if ($('web-box').open) postMessage({ tinyAiWeb: 'ping' }, location.origin); }, 2000);
$('web-box').addEventListener('close', () => { if (extension === null && !$('web-box').dataset.keep) wantWeb(false); });
$('web-get').onclick = () => { $('web-box').dataset.keep = '1'; };
// Whether the model says a question needs the web (asked once it is loaded; no answer in words is a no).
async function needsWeb(text) {
  if (!ready) await new Promise((go) => whenReady.push(go));
  return /^\W*yes\b/i.test(await sideAsk(WEB_NEED_SYSTEM, `Message: ${text.trim()}\nYES or NO:`, 3));
}
async function browseTurn(id, text, route, reply) {
  const started = performance.now();
  webStop = false;
  route.textContent = 'On the web…';
  // The first question may come while the model loads: the steps wait for it.
  if (!ready) await new Promise((go) => whenReady.push(go));
  if (current?.id !== id) return;
  // A message that goes on from the web answer before it ("can you find them in blue") is written out whole first,
  // from the request that answer was for.
  let task = webTask(text);
  const earlier = chat.length >= 3 && wasWeb(chat.at(-2)) ? (lastWeb?.asked === chat.at(-3) ? lastWeb.task : webTask(chat.at(-3))) : null;
  if (earlier) {
    task = followTask(await sideAsk(FOLLOW_SYSTEM, followAsk(earlier, task), 80), earlier, task);
    if (current?.id !== id) return;
    route.textContent = `On the web: ${task.slice(0, 80)}…`;
  }
  lastWeb = { asked: text, task };
  // With the request check on (a model answering alone): what was asked is held as a list, the answer is judged
  // against what was recorded while browsing, and with something not met the model goes on looking.
  let world = null;
  const check = WORLD_ON && alone ? {
    list: async (task) => {
      world = worlds.get(HELD) ?? worlds.set(HELD, new World()).get(HELD);
      world.hold(parseList(await sideAsk(LIST_SYSTEM_WEB, `Request: ${task}`, 200), 5), text);
      return world.live();
    },
    judge: async (expectations, claims) => parseVerdicts(await sideAsk(JUDGE_SYSTEM_WEB, judgeAskWeb(expectations, claims), 20 * expectations.length), expectations.length),
  } : null;
  const get = extension !== null ? fromExtension : relaySource(relay);
  const r = await browse(task, { get, ask: sideAsk, check, stopped: () => webStop || current?.id !== id, onStep: (words) => { if (current?.id === id) route.textContent = `On the web: ${words}`; } });
  if (current?.id !== id) return;
  const pages = r.seen.length;
  // What it did, a line a step, on the line above the reply (its tooltip).
  route.title = `${earlier ? `Looked for: ${task}\n` : ''}${r.did.map((d, i) => `${i + 1}. ${d}`).join('\n')}`;
  route.textContent = r.unreachable ? `On the web: ${extension !== null ? 'the extension' : 'the relay'} gave no answer.` : r.answer === null ? 'On the web: nothing found.' : `On the web: ${pages} page${pages === 1 ? '' : 's'} read${extension !== null ? '' : ' through the relay'}.`;
  onWorker({ data: { type: 'done', id, text: r.text, tokens: 0, ms: performance.now() - started, restyled: true, browsed: true, note: `${r.did.length} step${r.did.length === 1 ? '' : 's'} on the web in ${((performance.now() - started) / 1000).toFixed(1)} s` } });
  // The page the answer came from, as a card under the reply's words (put in once they have been typed out).
  const under = lastMeta;
  const carded = r.card ? (async () => {
    for (let i = 0; i < 600 && under && !under.isConnected; i++) await new Promise((go) => setTimeout(go, 50));
    if (under?.isConnected && reply.contains(under)) under.before(webCard(r.card, get));
  })() : null;
  if (!r.check) return;
  await carded;
  // The request check's line under the reply, its list with a mark each, and the run in the claims database.
  const { expectations, verdicts, claims, answers } = r.check;
  const met = verdicts.filter((v) => v === 'met').length;
  const note = Object.assign(document.createElement('span'), { className: 'page-check', textContent: `Answer checked: ${met} of ${expectations.length} things asked for seen${answers > 1 ? `, after ${answers} answers` : ''}` });
  note.title = expectations.map((e, i) => `${{ met: '✓', 'not met': '✗', unseen: '?' }[verdicts[i]]} ${e}`).join('\n');
  // (The reply's footer is put under it once its words have been typed out; the list's box goes in after that.)
  const footer = lastMeta;
  footer?.append(note);
  const store = { expectations, verdicts, claims, tests: [] };
  recordRun({ request: text, n: answers, kind: 'web', claims, errors: [], works: true, why: 'answered from the web', expectations, verdicts, tests: [] });
  showClaims();
  for (let i = 0; i < 600 && footer && !footer.isConnected; i++) await new Promise((go) => setTimeout(go, 50));
  if (footer?.isConnected && reply.contains(footer)) showStore(reply, world, store);
}
// A card for the page an answer came from (web-browse.js's cardOf): the site's icon and the page's title, then the
// things for sale it showed, a picture, a name and a price each, the ones the answer cites marked. Pictures come
// through what fetched the page (`get.image`); one that doesn't come leaves its place empty.
function webCard(card, get) {
  const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
  const link = (cls, to) => Object.assign(make('a', cls), { href: to, target: '_blank', rel: 'noopener noreferrer' });
  const show = (img, url) => {
    img.alt = '';
    img.crossOrigin = 'anonymous';
    img.onerror = () => img.remove();
    if (!url || !get.image) return void img.remove();
    get.image(url).then((src) => { if (src) img.src = src; else img.remove(); }, () => img.remove());
  };
  const box = make('div', 'web-card');
  const head = link('web-card-head', card.url);
  const icon = make('img', 'web-card-icon');
  head.append(icon, make('span', 'web-card-title', card.title), make('span', 'web-card-host', card.host));
  box.append(head);
  show(icon, card.icon);
  if (card.picture) { const pic = make('img', 'web-card-picture'); box.append(pic); show(pic, card.picture); }
  if (card.items.length) {
    // (No pictures at all, a page that names none: names and prices alone, no empty frames.)
    const strip = make('div', `web-card-items${card.items.some((p) => p.image) ? '' : ' plain'}`);
    for (const p of card.items) {
      const item = link(`web-card-item${p.cited ? ' cited' : ''}`, p.url);
      const pic = make('span', 'web-card-pic'), img = make('img');
      pic.append(img);
      item.append(pic, make('span', 'web-card-name', p.name), make('span', 'web-card-price', p.price));
      item.title = p.name;
      strip.append(item);
      show(img, p.image);
    }
    box.append(strip);
  }
  return box;
}
// The timers the model sets (tools.js's timer), kept and rung here.
const timers = new Timers($('timers'));
// The tools switch (tools.js: the time, this device's details), on unless turned off before.
try {
  $('tools').checked = localStorage.getItem('chat-tools') !== 'off';
} catch {}
$('tools').onchange = () => {
  try {
    localStorage.setItem('chat-tools', $('tools').checked ? 'on' : 'off');
  } catch {}
};
watchBattery();
// Think: Auto (the model says, for each question, whether it wants thinking through first), On or Off, remembered
// in this browser. On by default on a desktop (since 2026-11-02), Auto on a phone (2026-11-06, the user: "is there a
// way to limit thinking for only when it needs it"; thinking costs most time there).
try {
  const t = localStorage.getItem('chat-think');
  $('think').value = ['auto', 'on', 'off'].includes(t) ? t : PHONE ? 'auto' : 'on';
} catch {
  $('think').value = PHONE ? 'auto' : 'on';
}
$('think').onchange = () => {
  try {
    localStorage.setItem('chat-think', $('think').value);
  } catch {}
};
// How much it thinks at most, in tokens: 3K (THINK_TOKENS) on a desktop, 512 on a phone (2026-11-06, the user: "cap
// think on phones to 512 tokens", "also have a selection for this"), remembered in this browser.
try {
  const t = localStorage.getItem('chat-think-tokens');
  $('think-tokens').value = [...$('think-tokens').options].some((o) => o.value === t) ? t : PHONE ? '512' : '3072';
} catch {
  $('think-tokens').value = PHONE ? '512' : '3072';
}
$('think-tokens').onchange = () => {
  try {
    localStorage.setItem('chat-think-tokens', $('think-tokens').value);
  } catch {}
};
// A reply's thinking is over: how long it took, in its summary.
function thoughtFor(t) {
  t.done = true;
  t.sum.textContent = `Thought for ${((performance.now() - t.from) / 1000).toFixed(1)} s`;
}
// Installing the chat as an app, where the browser offers it to the page (Chromium's beforeinstallprompt: the button
// shows then); other browsers install from their own menu (Safari: Share > Add to Home Screen).
let installer = null;
addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  installer = e;
  $('install').hidden = false;
});
addEventListener('appinstalled', () => {
  installer = null;
  $('install').hidden = true;
});
$('install').onclick = async () => {
  if (!installer) return;
  installer.prompt();
  await installer.userChoice.catch(() => {});
  installer = null;
  $('install').hidden = true;
};
// Starting questions, three at a time, in a different order each visit; More examples shows the next three (the last
// three made up from the first ones, then back to the start). These are always among the first: a web page with a
// button (the user: "make sure it always shows"; it opens the code page) and the sourdough question.
const FAVOURITES = ['Write a website with an increment button', 'How do I stop my sourdough being so dense?'];
const STARTERS = [
  'Hey, how are you?',
  'My landlord kept my deposit. Can he do that?',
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
for (let i = STARTERS.length - 1; i > 0; i--) {
  const j = Math.floor(Math.random() * (i + 1));
  [STARTERS[i], STARTERS[j]] = [STARTERS[j], STARTERS[i]];
}
STARTERS.splice(1, 0, ...FAVOURITES);
let starterAt = 0;
function showStarters() {
  const row = document.querySelector('.try');
  if (!row) return;
  row.replaceChildren(...[0, 1, 2].map((k) => STARTERS[(starterAt + k) % STARTERS.length]).map((q) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = q;
    b.onclick = () => ask(q);
    return b;
  }));
  row.classList.add('ready');
}
showStarters();
// The conversation open when the page was left (or, saved before Chats, the one conversation kept then).
const old = store.get('chat-conversation');
if (Array.isArray(old?.chat) && old.chat.length) {
  chat.push(...old.chat);
  memo = old.memo ?? null;
  routes.push(...(old.routes ?? []));
  save();
  chat.length = routes.length = 0;
  memo = null;
}
store.drop('chat-conversation');
// Before a chat is reopened, which takes the starters' box (and this button in it) off the page until a new chat.
$('more').onclick = () => {
  starterAt = starterAt + 3 >= STARTERS.length ? 0 : starterAt + 3;
  showStarters();
};
showChats();
// A saved chat that can't be shown again is set aside, not left to stop the page starting.
try {
  if (store.get('chat-open')) openChat(store.get('chat-open'));
} catch (e) {
  console.error('the open chat could not be shown again', e);
  store.drop('chat-open');
  clearChat();
}
