// tiny-ai web: fetches a page for the tiny-ai chat (asked through bridge.js, which runs only on tiny-ai's own pages).
// What it will fetch: http and https addresses on the internet, with GET, without this browser's cookies or logins
// (the page is read as a stranger would see it), up to 3 MB and 15 seconds. Never this machine or a private network:
// a page the model reads mustn't be able to send it to a router's settings.
const MOST = 3 * 1024 * 1024;
const PRIVATE = /^(localhost|.*\.local|.*\.localhost|.*\.internal|127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|169\.254\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|0\.0\.0\.0|\[.*\])$/i;

function allowed(address) {
  let u;
  try { u = new URL(address); } catch { throw new Error('not an address'); }
  if (!/^https?:$/.test(u.protocol)) throw new Error('only http and https');
  if (PRIVATE.test(u.hostname) || !u.hostname.includes('.')) throw new Error('not an address on the internet');
  return u;
}

async function get(address) {
  const u = allowed(address);
  const r = await fetch(u.href, { credentials: 'omit', redirect: 'follow', cache: 'no-store', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(15000),
    headers: { accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8' } });
  // Where it ended after redirects must be on the internet too.
  allowed(r.url);
  const reader = r.body?.getReader(), parts = [];
  let size = 0;
  while (reader) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    if (size > MOST) { reader.cancel(); break; }
  }
  const bytes = new Uint8Array(Math.min(size, MOST));
  let at = 0;
  for (const p of parts) { bytes.set(p.subarray(0, Math.min(p.length, bytes.length - at)), at); at += Math.min(p.length, bytes.length - at); if (at >= bytes.length) break; }
  const charset = /charset=([\w-]+)/i.exec(r.headers.get('content-type') ?? '')?.[1] ?? 'utf-8';
  let html;
  try { html = new TextDecoder(charset).decode(bytes); } catch { html = new TextDecoder().decode(bytes); }
  return { ok: true, status: r.status, url: r.url, html };
}

// A picture (a thing for sale's, a site's icon) for the card under an answer, as a data: address: the chat's page
// may show no other site's picture itself. Pictures only, up to 1.5 MB, fetched as a page is.
async function picture(address) {
  const u = allowed(address);
  const r = await fetch(u.href, { credentials: 'omit', redirect: 'follow', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(10000),
    headers: { accept: 'image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8' } });
  allowed(r.url);
  const type = (r.headers.get('content-type') ?? '').split(';')[0].trim().toLowerCase();
  if (!r.ok || !/^image\/(png|jpeg|webp|avif|gif|x-icon|vnd\.microsoft\.icon|svg\+xml)$/.test(type)) throw new Error('not a picture');
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes.length > 1.5 * 1024 * 1024) throw new Error('too big a picture');
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return { ok: true, src: `data:${type};base64,${btoa(text)}` };
}

const api = globalThis.browser ?? globalThis.chrome;
api.runtime.onMessage.addListener((m, sender, reply) => {
  if (m?.tinyAiWeb !== 'fetch' && m?.tinyAiWeb !== 'image') return false;
  (m.tinyAiWeb === 'image' ? picture(m.url) : get(m.url)).then(reply, (e) => reply({ ok: false, error: String(e?.message ?? e).slice(0, 200) }));
  return true;
});
