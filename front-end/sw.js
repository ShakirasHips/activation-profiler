// The site's service worker (site.js registers it on every page): it keeps the pages' own files, so the chat opens
// and answers without a network once its model is downloaded, and with manifest.webmanifest it lets the chat be
// installed as an app.
//
// - The pages and the small files that say what is published (models/base.json, router/router.json, ...): from the
//   network, kept each time, and from what was kept when there is no network (a page waits at most a few seconds).
// - The built site's assets/ (named by their contents): kept for good, from the cache first. At install, every asset
//   the build lists (assets.json) is kept, so a page opened once works offline before it is opened again.
// - The model, packages, embedder and voice models: not touched. The pages' workers keep the ones they use in their
//   own cache (chat-worker.js), and keeping them twice would double what the site takes on the device.
const SHELL = 'tiny-ai-shell-v1';
const PAGES = ['/', '/packages/', '/about/', '/experiments/'];
// Left to the network and the pages' own caches.
const PASS = /^\/(models\/(?!base\.json$|voice\.json$)|packs\/|router\/embedder-|route$)/;
const FIXED = /^\/assets\//;
// Assets only the Kokoro voice uses (?voice=kokoro: its ONNX runtime is 21.6 MB), not kept unless used.
const BIG = /ort|onnx|kokoro|phonemizer|transformers/i;
// How long a page waits for the network before it is shown as it was kept.
const PATIENCE = 4000;

const keyOf = (r) => {
  const u = new URL(r.url);
  return r.mode === 'navigate' ? `${u.origin}${u.pathname}` : r.url;
};
const keepable = (res) => res.ok && res.status === 200 && res.type === 'basic';

async function listed() {
  try {
    const res = await fetch('/assets.json', { cache: 'no-cache' });
    return res.ok ? (await res.json()).map((a) => `/${a}`) : [];
  } catch {
    return [];
  }
}

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const c = await caches.open(SHELL);
    const assets = (await listed()).filter((a) => !BIG.test(a));
    await Promise.allSettled([...PAGES, ...assets].map(async (p) => {
      if (FIXED.test(p) && (await c.match(p))) return;
      const res = await fetch(p, { cache: 'no-cache' });
      if (keepable(res)) await c.put(new URL(p, location.origin).href, res);
    }));
    await self.skipWaiting();
  })());
});

// Kept assets that this build no longer lists go (the ones a page still open might want are on the server for one
// more release).
self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const assets = await listed();
    if (assets.length) {
      const now = new Set(assets.map((a) => new URL(a, location.origin).href));
      const c = await caches.open(SHELL);
      for (const r of await c.keys()) if (FIXED.test(new URL(r.url).pathname) && !now.has(r.url)) await c.delete(r);
    }
    await self.clients.claim();
  })());
});

async function cacheFirst(r) {
  const c = await caches.open(SHELL);
  const hit = await c.match(r.url, { ignoreVary: true });
  if (hit) return hit;
  const res = await fetch(r);
  if (keepable(res)) c.put(r.url, res.clone()).catch(() => {});
  return res;
}

async function networkFirst(r) {
  const c = await caches.open(SHELL);
  const key = keyOf(r);
  const kept = () => c.match(key, { ignoreVary: true });
  const net = fetch(r).then((res) => {
    if (keepable(res)) c.put(key, res.clone()).catch(() => {});
    return res;
  });
  if (r.mode !== 'navigate') {
    try {
      return await net;
    } catch (e) {
      const hit = await kept();
      if (hit) return hit;
      throw e;
    }
  }
  // A page: the network unless it is slow to answer and a copy is kept.
  const late = new Promise((resolve) => setTimeout(resolve, PATIENCE, 'late'));
  const first = await Promise.race([net.catch(() => 'failed'), late]);
  if (first !== 'late' && first !== 'failed') return first;
  const hit = await kept();
  if (hit) return hit;
  return net;
}

self.addEventListener('fetch', (e) => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== 'GET' || u.origin !== location.origin || PASS.test(u.pathname) || r.headers.has('range')) return;
  e.respondWith(FIXED.test(u.pathname) ? cacheFirst(r) : networkFirst(r));
});
