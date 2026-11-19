// tiny-ai web, on tiny-ai's own pages only (the manifest's matches): carries the page's requests to the extension.
// The page says { tinyAiWeb: 'fetch', id, url } and gets { tinyAiWeb: 'result', id, ok, status, url, html | error };
// { tinyAiWeb: 'image', id, url } gets { ..., ok, src } (a picture as a data: address);
// 'ping' is answered with 'hello' (and one is sent when the page loads), which is how the page knows it is here.
(() => {
  // Firefox takes no port in the manifest's matches, so the local site's ports are held to here.
  if (/^(localhost|127\.0\.0\.1)$/.test(location.hostname) && !['8787', '8788'].includes(location.port)) return;
  const api = globalThis.browser ?? globalThis.chrome;
  const version = api.runtime.getManifest().version;
  const say = (m) => window.postMessage({ ...m, from: 'tiny-ai-web' }, location.origin);
  window.addEventListener('message', (e) => {
    if (e.source !== window || e.origin !== location.origin || e.data?.from === 'tiny-ai-web') return;
    const m = e.data;
    if (m?.tinyAiWeb === 'ping') say({ tinyAiWeb: 'hello', version });
    else if ((m?.tinyAiWeb === 'fetch' || m?.tinyAiWeb === 'image') && typeof m.url === 'string') {
      Promise.resolve(api.runtime.sendMessage({ tinyAiWeb: m.tinyAiWeb, url: m.url }))
        .then((r) => say({ tinyAiWeb: 'result', id: m.id, ...(r ?? { ok: false, error: 'no answer from the extension' }) }),
          (err) => say({ tinyAiWeb: 'result', id: m.id, ok: false, error: String(err?.message ?? err).slice(0, 200) }));
    }
  });
  say({ tinyAiWeb: 'hello', version });
})();
