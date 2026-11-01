// The voice's files (the speech detector, the recogniser, the student voice and its lexicon), kept in the browser's
// cache storage as the chat model is (chat-worker.js). The HTTP cache doesn't keep files this big for long (Firefox
// not at all past 50 MB, phones hardly), so voice mode used to download them again on most visits, and couldn't
// start offline. Each file is named by its folder's contents (scripts/fetch_voice.py), so a kept one is never stale;
// those models/voice.json no longer names are deleted (forget). Used by the workers and the page alike.
export const VOICE_CACHE = 'tiny-ai-voice-v1';

/** `url` from the cache, else from the server (and then kept): { res, fresh }. The cache's copy fills as the
 *  download is read. Without cache storage (some private windows), straight from the server. */
export async function kept(url) {
  let c = null;
  try {
    c = await caches.open(VOICE_CACHE);
    const hit = await c.match(url);
    if (hit) return { res: hit, fresh: false };
  } catch {}
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.split('/').pop()}: ${res.status}`);
  c?.put(url, res.clone()).catch(() => {});
  return { res, fresh: true };
}

/** Deletes the kept files that aren't in `urls` (an older voice's, after a release). */
export async function forget(urls) {
  try {
    const c = await caches.open(VOICE_CACHE);
    const keep = new Set(urls.map((u) => new URL(u, location.href).href));
    for (const r of await c.keys()) if (!keep.has(r.url)) await c.delete(r);
  } catch {}
}
