// The chat page's model, off the page's thread: downloads the base model when asked (kept in the browser's cache
// after), embeds the conversation here and sends only the vectors to the server's router (`chat-route.js`), which
// answers which packages each question needs, downloads those not loaded yet, and writes the reply token by token. Messages in: init, load, ask, stop, reset, device, context; out: base, progress, ready, route,
// text, done, followups, device, context, error (see chat-app.js). After a reply asked with `followUps`, the same model and packages write
// a few follow-up questions (followups.js), dropped as soon as anything else is asked of the worker. `load` with `gpu` runs the model with WebGPU where it can, and `device` moves the
// loaded model between the GPU and the CPU (answered by `device`). `load` and `context` set how many tokens a
// conversation holds (answered by `context`). A conversation that outgrows it is compacted (compact.js): its oldest
// exchanges are summarised by the base model (`compacting`, then `compacted` with the memo, its summary and quotes
// and how many turns it covers, which the page sends back with every later `ask`).
import { ChatModel, ChatSession } from './chat-model.js';
import { parseModel, routeRequest } from './chat-route.js';
import { FOLLOW_UP_PROMPT, parseFollowUps } from './followups.js';
import { SUMMARY_TOKENS, compactFrom, summaryRequest, transcript, userQuotes, withMemoLast } from './compact.js';

const CACHE = 'tiny-ai-chat-v1';
// `base` is models/base.json, and `baseReady` settles once it is read (a question can come before that).
let server = '', base = null, baseReady = null, model = null, loading = null, session = null, stop = false;
// router.json (its embedder's name and settings) and the embedder, loaded at the first question.
let routerInfo = null, embedder = null;
const packs = new Map();
// The follow-up questions being written, if any, and whether to give up on them.
let suggesting = null, dropSuggest = false;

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
    model = await ChatModel.load(base.path, {
      fetchFn: async () => res,
      onProgress: (got, total) => post({ type: 'progress', got, total: base.bytes || total }),
    });
    if (context) model.setContext(context);
    const gpuError = gpu ? await tryGpu() : null;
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
    else model.dropGpu();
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

async function pack(p) {
  if (packs.has(p.path)) return { lora: packs.get(p.path), status: 'already loaded' };
  const t = performance.now();
  const files = await Promise.all(p.files.map((f) => cached(`${p.path}/${f}`)));
  const [json, st] = await Promise.all([files[0].res.text(), files[1].res.arrayBuffer()]);
  const lora = model.loadPackage(json, st);
  packs.set(p.path, lora);
  const fresh = files.some((f) => f.fresh);
  return { lora, status: fresh ? `downloaded ${(p.bytes / 1e6).toFixed(2)} MB in ${((performance.now() - t) / 1000).toFixed(1)} s` : 'from the cache' };
}

// Gives up on the follow-up questions being written, and waits until the model is free.
async function quiet() {
  dropSuggest = true;
  await suggesting;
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
async function summarise(chat, from, to, summary = null) {
  let text = transcript(chat, from, to, summary);
  // Too long to summarise at once: its oldest part goes.
  while (model.prompt([summaryRequest(text)]).length + SUMMARY_TOKENS + 8 > model.context) text = text.slice(Math.ceil(text.length / 8));
  const out = await session.reply([summaryRequest(text)], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: SUMMARY_TOKENS, shouldStop: () => stop });
  return out.trim() || summary;
}

async function ask({ id, chat, memo = null, temperature, maxTokens, packages = true, followUps = false }) {
  await quiet();
  stop = false;
  await load();
  // Room for a reply: a whole one, or half the context if that is less (a long reply then stops at the context's end).
  const room = Math.min(maxTokens, model.context >> 1);
  const fits = (turns, extra = 0) => model.prompt(turns).length + extra + room + 8 <= model.context;
  // `memo`: the turns before `memo.upTo`, from an earlier compaction.
  let from = memo?.upTo ?? 0;
  if (!fits(withMemoLast(chat.slice(from), memo)) && chat.length - from > 1) {
    post({ type: 'compacting', id });
    const to = compactFrom(chat, from, fits);
    const summary = await summarise(chat, from, to, memo?.summary);
    memo = { summary, quotes: userQuotes(chat, from, to, memo?.quotes), upTo: to };
    from = to;
    post({ type: 'compacted', id, memo });
  }
  let kept = chat.slice(from);
  // A last exchange too long even so: dropped.
  while (kept.length > 1 && !fits(withMemoLast(kept, memo))) kept = kept.slice(2);
  // Routed by what the user wrote, without the notes.
  const users = kept.filter((_, i) => i % 2 === 0);
  const turns = withMemoLast(kept, memo);
  const picks = [];
  if (packages) {
    const t = performance.now();
    const r = await routeTurns(users);
    const routeMs = performance.now() - t;
    for (const p of r.picked) picks.push(p.path ? { ...p, ...(await pack(p)) } : { ...p, lora: null, status: 'the base model' });
    post({ type: 'route', id, ms: routeMs, threshold: r.threshold, scores: r.scores, picks: picks.map(({ lora, ...p }) => p) });
  } else {
    // Off: no router call and no downloads; the base model answers alone.
    post({ type: 'route', id, off: true });
  }
  const mix = picks.length ? picks.map((p) => ({ key: p.name ?? 'base', lora: p.lora, weight: 1 })) : [{ key: 'base', lora: null, weight: 1 }];
  // Two domains answered by the base are one part.
  const seen = new Set(), unique = mix.filter((x) => !seen.has(x.key) && seen.add(x.key));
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
  post({ type: 'done', id, text, tokens: n, ms: performance.now() - start });
  if (followUps && !stop && text) {
    suggesting = suggest(id, [...turns, text], unique)
      .catch(() => {})
      .finally(() => (suggesting = null));
  }
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') {
      server = m.server.replace(/\/$/, '');
      baseReady = (async () => {
        const res = await fetch(url('models/base.json'), { cache: 'no-cache' });
        if (!res.ok) throw new Error(`no model on the server (${res.status})`);
        base = await res.json();
      })();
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
      await quiet();
      session?.reset();
    }
  } catch (e) {
    post({ type: 'error', id: m.id, message: e.message ?? String(e) });
  }
};
