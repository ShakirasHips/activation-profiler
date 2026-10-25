// The chat page's model, off the page's thread: downloads the base model when asked (kept in the browser's cache
// after), asks the server's router which packages each question needs, downloads those not loaded yet, and writes
// the reply token by token. Messages in: init, load, ask, stop, reset; out: base, progress, ready, route, text,
// done, error (see chat-app.js). `load` with `gpu` runs the model with WebGPU where it can.
import { ChatModel, ChatSession } from './chat-model.js';

const CACHE = 'tiny-ai-chat-v1';
let server = '', base = null, model = null, loading = null, session = null, stop = false;
const packs = new Map();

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

function load(gpu = false) {
  loading ??= (async () => {
    const t = performance.now();
    const { res } = await cached(base.path);
    model = await ChatModel.load(base.path, {
      fetchFn: async () => res,
      onProgress: (got, total) => post({ type: 'progress', got, total: base.bytes || total }),
    });
    // The GPU when asked for and there is one, else the CPU.
    let gpuError = null;
    if (gpu) {
      try {
        await model.useGpu();
      } catch (e) {
        gpuError = e.message ?? String(e);
      }
    }
    session = new ChatSession(model);
    post({ type: 'ready', ms: performance.now() - t, context: model.context, gpu: !!model.gpu, gpuError });
  })().catch((e) => {
    loading = null;
    throw e;
  });
  return loading;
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

async function ask({ id, chat, temperature, maxTokens }) {
  stop = false;
  await load();
  // The oldest exchanges go when the conversation outgrows the context.
  while (chat.length > 1 && model.prompt(chat).length + maxTokens + 8 > model.context) chat = chat.slice(2);
  const users = chat.filter((_, i) => i % 2 === 0);
  const t = performance.now();
  const res = await fetch(url('route'), { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ turns: users }) });
  if (!res.ok) throw new Error(`the router answered ${res.status}`);
  const r = await res.json();
  const routeMs = performance.now() - t;
  const picks = [];
  for (const p of r.picked) picks.push(p.path ? { ...p, ...(await pack(p)) } : { ...p, lora: null, status: 'the base model' });
  post({ type: 'route', id, ms: routeMs, threshold: r.threshold, scores: r.scores, picks: picks.map(({ lora, ...p }) => p) });
  const mix = picks.length ? picks.map((p) => ({ key: p.name ?? 'base', lora: p.lora, weight: 1 })) : [{ key: 'base', lora: null, weight: 1 }];
  // Two domains answered by the base are one part.
  const seen = new Set(), unique = mix.filter((x) => !seen.has(x.key) && seen.add(x.key));
  const start = performance.now();
  let n = 0;
  const text = await session.reply(chat, unique, {
    temperature,
    maxTokens,
    shouldStop: () => stop,
    onText: (s) => {
      n++;
      post({ type: 'text', id, text: s });
    },
  });
  post({ type: 'done', id, text, tokens: n, ms: performance.now() - start });
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') {
      server = m.server.replace(/\/$/, '');
      const res = await fetch(url('models/base.json'), { cache: 'no-cache' });
      if (!res.ok) throw new Error(`no model on the server (${res.status})`);
      base = await res.json();
      post({ type: 'base', ...base, cached: await isCached(base.path) });
    } else if (m.type === 'load') {
      await load(m.gpu);
    } else if (m.type === 'ask') {
      await ask(m);
    } else if (m.type === 'stop') {
      stop = true;
    } else if (m.type === 'reset') {
      session?.reset();
    }
  } catch (e) {
    post({ type: 'error', id: m.id, message: e.message ?? String(e) });
  }
};
