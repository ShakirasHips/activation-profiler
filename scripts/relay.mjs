// A relay for the chat to read other sites through (2026-11-18, a prototype; docs/chat.md, *Reading other sites
// through a relay*). A page can't read another site (the browser's same-origin rule), so it asks this to fetch the
// address and gets the bytes back with the header that lets a page read them.
//
//   node scripts/relay.mjs [port]            GET /fetch?url=<address>  ->  the page, with x-relay-status and
//                                            x-relay-url (where it ended after redirects)
//
// It listens on this machine only, fetches http and https only, refuses addresses that resolve to this machine or a
// private network, stops at 3 MB and 15 seconds, and sends no cookies. It is the plain design: the relay sees what
// is fetched. (The one meant for the site would carry the page's own encrypted connection and see only the host.)
import { lookup } from 'node:dns/promises';
import { createServer } from 'node:http';
import { isIP } from 'node:net';

const PORT = Number(process.argv[2] ?? 8899);
const MOST = 3 * 1024 * 1024;
const HEADERS = {
  'user-agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36',
  accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
  'accept-language': 'en-AU,en;q=0.9',
};
const CORS = { 'access-control-allow-origin': '*', 'access-control-expose-headers': 'x-relay-status, x-relay-url, x-relay-error' };

const isPrivate = (ip) => /^(127\.|10\.|192\.168\.|169\.254\.|0\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip) || /^(::1$|f[cd]|fe80:|::ffff:(127|10|192\.168)\.)/i.test(ip);
async function allowed(address) {
  const u = new URL(address);
  if (!/^https?:$/.test(u.protocol)) throw new Error('only http and https');
  const host = u.hostname.replace(/^\[|\]$/g, '');
  const ips = isIP(host) ? [host] : (await lookup(host, { all: true })).map((a) => a.address);
  if (!ips.length || ips.some(isPrivate)) throw new Error('not an address on the internet');
  return u;
}

async function relay(address) {
  let u = await allowed(address);
  const signal = AbortSignal.timeout(15000);
  // Redirects one at a time, each checked: one mustn't lead back into this machine's network.
  for (let hop = 0; hop < 6; hop++) {
    const r = await fetch(u, { headers: HEADERS, redirect: 'manual', signal });
    const to = r.status >= 300 && r.status < 400 && r.headers.get('location');
    if (to) { u = await allowed(new URL(to, u).href); continue; }
    const parts = [];
    let size = 0;
    for await (const piece of r.body ?? []) { parts.push(piece); size += piece.length; if (size > MOST) break; }
    return { status: r.status, url: u.href, type: r.headers.get('content-type') ?? 'text/html', body: Buffer.concat(parts).subarray(0, MOST) };
  }
  throw new Error('too many redirects');
}

createServer(async (req, res) => {
  const at = new URL(req.url, 'http://relay');
  if (req.method === 'OPTIONS') return res.writeHead(204, CORS).end();
  if (at.pathname !== '/fetch' || !at.searchParams.get('url')) return res.writeHead(404, CORS).end('GET /fetch?url=<address>');
  try {
    const r = await relay(at.searchParams.get('url'));
    res.writeHead(200, { ...CORS, 'content-type': r.type, 'x-relay-status': String(r.status), 'x-relay-url': encodeURI(r.url) }).end(r.body);
  } catch (e) {
    res.writeHead(502, { ...CORS, 'x-relay-error': encodeURIComponent(String(e.cause?.code ?? e.message).slice(0, 200)) }).end();
  }
}).listen(PORT, '127.0.0.1', () => console.log(`relay on http://127.0.0.1:${PORT}/fetch?url=`));
