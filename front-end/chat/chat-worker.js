// The chat page's model, off the page's thread: downloads the base model when asked (kept in the browser's cache
// after), embeds the conversation here and sends only the vectors to the server's router (`chat-route.js`), which
// answers which packages each question needs, downloads those not loaded yet, and writes the reply token by token. Messages in: init, load, ask, stop, reset, device, context; out: base, progress, ready, route,
// text, done, followups, device, context, error (see chat-app.js). After a reply asked with `followUps`, the same model and packages write
// a few follow-up questions (followups.js), dropped as soon as anything else is asked of the worker. `load` with `gpu` runs the model with WebGPU where it can, and `device` moves the
// loaded model between the GPU and the CPU (answered by `device`). `load` and `context` set how many tokens a
// conversation holds (answered by `context`). A conversation that outgrows it is compacted (compact.js): its oldest
// exchanges are summarised by the base model (`compacting`, then `compacted` with the memo, its summary and quotes
// and how many turns it covers, which the page sends back with every later `ask`). So that the next question needn't
// wait for it, a conversation that a next question would push past the context is compacted as soon as its reply
// (and its follow-ups) are done, while the user reads and types; the next `ask` uses that memo if it still covers
// what it was asked with.
import { ChatModel, ChatSession } from './chat-model.js';
import { parseModel, routeRequest } from './chat-route.js';
import { FOLLOW_UP_PROMPT, parseFollowUps } from './followups.js';
import { SUMMARY_TOKENS, compactFrom, summaryRequest, transcript, userQuotes, withMemo, withMemoLast } from './compact.js';
import { NOTE_K, Notes, withNotes } from './notes.js';

const CACHE = 'tiny-ai-chat-v1';
// `base` is models/base.json, and `baseReady` settles once it is read: it exists from the start, so a message that
// comes before 'init' (or while base.json is on its way) waits for it rather than reading a null `base`.
let server = '', base = null, model = null, loading = null, session = null, stop = false;
let gotBase;
const baseReady = new Promise((resolve, reject) => (gotBase = { resolve, reject }));
baseReady.catch(() => {});
// router.json (its embedder's name and settings) and the embedder, loaded at the first question.
let routerInfo = null, embedder = null;
const packs = new Map();
// The follow-up questions being written, if any, and whether to give up on them.
let suggesting = null, dropSuggest = false;
// The compaction worked out ahead of the next question (`precompact`), or being worked out, and whether to give up on
// it (a new chat).
let early = null, dropEarly = false;
// Counts the messages that use the model, so a compaction ahead doesn't start once another has come.
let asked = 0;
// The tokens kept free for the next question when compacting ahead of it.
const NEXT_QUESTION = 160;
// Added to a question asked in voice mode (only in what the model reads; the conversation keeps the question).
const SPOKEN = '\n\n(Answer briefly, in one to three short sentences, as in a conversation. No lists or headings.)';
// The questions asked by voice (their place in the conversation, and their text), which keep SPOKEN in the
// conversation the model reads from then on.
const spokenTurns = new Map();
// The longest reply the page asks for (it sends it with every question).
let maxReply = 1000;
// Room kept for a reply: a whole one, or half the context if that is less (a long reply then stops at the
// context's end).
const replyRoom = () => Math.min(maxReply, model.context >> 1);

const post = (m) => self.postMessage(m);
const url = (path) => `${server}/${path}`;

/** `path` from the browser's cache, or from the server (and then kept): every file but base.json is named by its
 *  contents, so a cached one is never stale. */
async function cached(path) {
  try {
    const c = await caches.open(CACHE);
    const hit = await c.match(url(path));
    if (hit) return { res: hit, fresh: false };
    const res = await fetch(url(path));
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    // The cache's copy fills as the download is read, so progress follows the network.
    c.put(url(path), res.clone()).catch(() => {});
    return { res, fresh: true };
  } catch (e) {
    if (e.message?.startsWith(path)) throw e;
    const res = await fetch(url(path));
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return { res, fresh: true };
  }
}

async function isCached(path) {
  try {
    return !!(await (await caches.open(CACHE)).match(url(path)));
  } catch {
    return false;
  }
}

function load(gpu = false, context = null) {
  loading ??= (async () => {
    const t = performance.now();
    await baseReady;
    const { res } = await cached(base.path);
    // For the GPU, the file isn't kept in the CPU model's memory as well (ChatModel.load's `plain`); reload() reads
    // the browser's cache again if the CPU is needed later.
    let first = res;
    model = await ChatModel.load(base.path, {
      fetchFn: async () => first ?? (await cached(base.path)).res,
      onProgress: (got, total) => post({ type: 'progress', got, total: base.bytes || total }),
      plain: gpu,
    });
    first = null;
    if (context) model.setContext(context);
    const gpuError = gpu ? await tryGpu() : null;
    if (!model.gpu) await model.useCpu();
    session = new ChatSession(model);
    post({ type: 'ready', ms: performance.now() - t, context: model.context, maxContext: model.limit, gpu: !!model.gpu, gpuError });
  })().catch((e) => {
    loading = null;
    throw e;
  });
  return loading;
}

// The GPU if there is one: null, or why not (the model stays on the CPU).
async function tryGpu() {
  try {
    await model.useGpu();
    return null;
  } catch (e) {
    return e.message ?? String(e);
  }
}

// Moves the model to the GPU or back. The conversation's keys and values and the loaded packages belong to the old
// device, so they go: the next reply runs the conversation again, and packages load again from the browser's cache.
async function setDevice(gpu) {
  await load(gpu);
  const t = performance.now();
  let gpuError = null;
  if (gpu !== !!model.gpu) {
    session.close();
    packs.clear();
    if (gpu) gpuError = await tryGpu();
    else await model.dropGpu();
    session = new ChatSession(model);
  }
  post({ type: 'device', gpu: !!model.gpu, gpuError, ms: performance.now() - t, context: model.context, maxContext: model.limit });
}

// A new context size: every sequence is made again at it, so the next reply reads the conversation again (the
// packages stay loaded).
async function setContext(n) {
  await load(false, n);
  if (n !== model.context) {
    session.close();
    model.setContext(n);
    session = new ChatSession(model);
  }
  post({ type: 'context', context: model.context, maxContext: model.limit });
}

// The router's settings and embedder, fetched again when `fresh` (the server has a new embedder).
async function loadEmbedder(fresh = false) {
  if (embedder && !fresh) return;
  const res = await fetch(url('router/router.json'), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`no router on the server (${res.status})`);
  routerInfo = await res.json();
  // Named by its contents, so the browser's cache keeps it for good.
  embedder = parseModel(await (await cached(`router/${routerInfo.embedder}`)).res.arrayBuffer());
}

// Which packages the conversation's user turns need: embedded here, and only the vectors sent.
async function routeTurns(users) {
  for (let attempt = 0; ; attempt++) {
    await loadEmbedder(attempt > 0);
    const res = await fetch(url('route'), { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(routeRequest(embedder, routerInfo, users)) });
    if (res.status === 409 && attempt === 0) continue;
    if (!res.ok) throw new Error(`the router answered ${res.status}`);
    return res.json();
  }
}

// Each loaded package's notes (notes.jsonl, if it has any), by its path.
const packNotes = new Map();

async function pack(p) {
  if (packs.has(p.path)) return { lora: packs.get(p.path), notes: packNotes.get(p.path), status: 'already loaded' };
  const t = performance.now();
  const files = await Promise.all(p.files.map((f) => cached(`${p.path}/${f}`)));
  const [json, st] = await Promise.all([files[0].res.text(), files[1].res.arrayBuffer()]);
  const lora = model.loadPackage(json, st);
  packs.set(p.path, lora);
  const at = p.files.indexOf('notes.jsonl');
  const notes = at >= 0 ? new Notes(await files[at].res.text()) : null;
  packNotes.set(p.path, notes);
  const fresh = files.some((f) => f.fresh);
  return { lora, notes, status: fresh ? `downloaded ${(p.bytes / 1e6).toFixed(2)} MB in ${((performance.now() - t) / 1000).toFixed(1)} s` : 'from the cache' };
}

// Gives up on the follow-up questions being written, and waits until the model is free.
async function quiet() {
  dropSuggest = true;
  await suggesting;
  await early?.done;
}

// Follow-up questions to the reply that ends `chat`, from the same mix of model and packages (whose keys and values
// for the conversation are already worked out, so only the request is new).
async function suggest(id, chat, mix) {
  dropSuggest = false;
  const turns = [...chat, FOLLOW_UP_PROMPT];
  if (model.prompt(turns).length + 100 > model.context) return;
  const text = await session.reply(turns, mix, { temperature: 0.3, maxTokens: 100, shouldStop: () => dropSuggest });
  if (!dropSuggest) post({ type: 'followups', id, questions: parseFollowUps(text, chat.filter((_, i) => i % 2 === 0)) });
}

// A summary of turns [from, to) of `chat` and the summary before them, by the base model alone, greedy.
async function summarise(chat, from, to, summary = null, shouldStop = () => stop) {
  let text = transcript(chat, from, to, summary);
  // Too long to summarise at once: its oldest part goes.
  while (model.prompt([summaryRequest(text)]).length + SUMMARY_TOKENS + 8 > model.context) text = text.slice(Math.ceil(text.length / 8));
  // In a session of its own, so the conversation's keys and values stay: a summary written ahead may not be used.
  const own = new ChatSession(model);
  try {
    const out = await own.reply([summaryRequest(text)], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: SUMMARY_TOKENS, shouldStop });
    return out.trim() || summary;
  } finally {
    own.close();
  }
}

// Whether `turns`, with `extra` more tokens, leave `room` for the reply.
const fitsWith = (room) => (turns, extra = 0) => model.prompt(turns).length + extra + room + 8 <= model.context;

// After a reply: if `chat` (ending with it) and a next question of NEXT_QUESTION tokens wouldn't fit with `memo`,
// summarises now what that question would have to, into `early` ({ from, prior, turns, memo, done }).
function precompact(chat, memo, room) {
  const from = memo?.upTo ?? 0, next = [...chat, ''];
  const fits = (turns, extra = 0) => fitsWith(room)(turns, extra + NEXT_QUESTION);
  if (fits(withMemoLast(next.slice(from), memo)) || next.length - from <= 1) return;
  dropEarly = false;
  const to = compactFrom(next, from, fits);
  const job = { from, prior: memo?.summary ?? null, turns: chat.slice(from, to), memo: null };
  job.done = summarise(chat, from, to, memo?.summary, () => dropEarly || stop).then((summary) => {
    if (!dropEarly) job.memo = { summary, quotes: userQuotes(chat, from, to, memo?.quotes), upTo: to };
  });
  early = job;
}

// The compaction worked out ahead for `chat` with `memo` (waiting for it if it is still being written), or null.
async function earlyMemo(chat, memo) {
  const job = early;
  early = null;
  if (!job) return null;
  await job.done;
  const from = memo?.upTo ?? 0, same = job.turns.every((t, i) => chat[from + i] === t);
  return job.memo && job.from === from && job.prior === (memo?.summary ?? null) && same && chat.length > job.memo.upTo ? job.memo : null;
}

async function ask({ id, chat, memo = null, temperature, maxTokens, packages = true, followUps = false, spoken = false }) {
  const m0 = memo;
  // Still summarising ahead of this question: say so while it finishes.
  if (early && !early.memo) post({ type: 'compacting', id });
  await quiet();
  stop = false;
  await load();
  maxReply = maxTokens;
  const room = replyRoom();
  const fits = fitsWith(room);
  // `memo`: the turns before `memo.upTo`, from an earlier compaction.
  let from = memo?.upTo ?? 0;
  if (!fits(withMemoLast(chat.slice(from), memo)) && chat.length - from > 1) {
    post({ type: 'compacting', id });
    // Summarised ahead, while the user typed: if the question is longer than allowed for, more is summarised
    // after it.
    const ahead = await earlyMemo(chat, memo);
    if (ahead) {
      memo = ahead;
      from = ahead.upTo;
    }
  }
  if (!fits(withMemoLast(chat.slice(from), memo)) && chat.length - from > 1) {
    const to = compactFrom(chat, from, fits);
    const summary = await summarise(chat, from, to, memo?.summary);
    memo = { summary, quotes: userQuotes(chat, from, to, memo?.quotes), upTo: to };
    from = to;
  }
  if (memo && memo.upTo !== (m0?.upTo ?? 0)) post({ type: 'compacted', id, memo });
  let kept = chat.slice(from);
  // A last exchange too long even so: dropped.
  while (kept.length > 1 && !fits(withMemoLast(kept, memo))) kept = kept.slice(2);
  // Routed by what the user wrote, without the notes.
  const users = kept.filter((_, i) => i % 2 === 0);
  // Earlier questions asked by voice read as they did when asked, instruction and all, so the session's keys and
  // values from then still match and only the new turn is read (without it, a voice turn read the last exchange
  // again: 2.5 s before the first word on a desktop CPU).
  if (spoken) spokenTurns.set(chat.length - 1, chat.at(-1));
  const at0 = chat.length - kept.length;
  kept = kept.map((t, j) => (j % 2 === 0 && j < kept.length - 1 && spokenTurns.get(at0 + j) === t ? `${t}${SPOKEN}` : t));
  let turns = withMemoLast(kept, memo);
  const picks = [];
  if (packages) {
    const t = performance.now();
    const r = await routeTurns(users);
    const routeMs = performance.now() - t;
    for (const p of r.picked) picks.push(p.path ? { ...p, ...(await pack(p)) } : { ...p, lora: null, status: 'the base model' });
    // The picked packages' notes for the latest question, the best NOTE_K of them all, after it (as few as fit).
    const q = kept.at(-1);
    let found = picks.flatMap((p) => p.notes?.search(q).map((n) => ({ ...n, from: p.name })) ?? []).sort((a, b) => b.score - a.score).slice(0, NOTE_K);
    while (found.length && !fits([...kept.slice(0, -1), withMemo(withNotes(q, found.map((n) => n.text)), memo)])) found = found.slice(0, -1);
    if (found.length) turns = [...kept.slice(0, -1), withMemo(withNotes(q, found.map((n) => n.text)), memo)];
    const notes = found.map(({ text, from }) => ({ text, from }));
    post({ type: 'route', id, ms: routeMs, threshold: r.threshold, scores: r.scores, picks: picks.map(({ lora, notes, ...p }) => p), notes });
  } else {
    // Off: no router call and no downloads; the base model answers alone.
    post({ type: 'route', id, off: true });
  }
  const mix = picks.length ? picks.map((p) => ({ key: p.name ?? 'base', lora: p.lora, weight: 1 })) : [{ key: 'base', lora: null, weight: 1 }];
  // Two domains answered by the base are one part.
  const seen = new Set(), unique = mix.filter((x) => !seen.has(x.key) && seen.add(x.key));
  // Voice mode: the reply will be heard, not read.
  if (spoken) turns = [...turns.slice(0, -1), `${turns.at(-1)}${SPOKEN}`];
  const start = performance.now();
  let n = 0;
  const text = await session.reply(turns, unique, {
    temperature,
    maxTokens,
    shouldStop: () => stop,
    onText: (s) => {
      n++;
      post({ type: 'text', id, text: s });
    },
  });
  // How much of the context the conversation now takes.
  post({ type: 'done', id, text, tokens: n, ms: performance.now() - start, used: model.prompt([...turns, text]).length, context: model.context });
  if (followUps && !stop && text) {
    suggesting = suggest(id, [...turns, text], unique)
      .catch(() => {})
      .finally(() => (suggesting = null));
  }
  if (!stop && text) {
    // After the follow-ups, which read the conversation as it is.
    const after = suggesting, ticket = asked;
    early = null;
    (async () => {
      await after;
      if (ticket === asked) precompact([...chat, text], memo, room);
    })().catch(() => {});
  }
}

self.onmessage = async ({ data: m }) => {
  if (['ask', 'device', 'context', 'reset'].includes(m.type)) asked++;
  try {
    if (m.type === 'init') {
      server = m.server.replace(/\/$/, '');
      (async () => {
        const res = await fetch(url('models/base.json'), { cache: 'no-cache' });
        if (!res.ok) throw new Error(`no model on the server (${res.status})`);
        base = await res.json();
      })().then(gotBase.resolve, gotBase.reject);
      await baseReady;
      post({ type: 'base', ...base, cached: await isCached(base.path) });
    } else if (m.type === 'load') {
      await load(m.gpu, m.context);
    } else if (m.type === 'device') {
      await quiet();
      await setDevice(m.gpu);
    } else if (m.type === 'context') {
      await quiet();
      await setContext(m.context);
    } else if (m.type === 'ask') {
      await ask(m);
    } else if (m.type === 'stop') {
      stop = true;
      dropSuggest = true;
    } else if (m.type === 'reset') {
      spokenTurns.clear();
      dropEarly = true;
      early = null;
      await quiet();
      session?.reset();
    }
  } catch (e) {
    post({ type: 'error', id: m.id, message: e.message ?? String(e) });
  }
};
