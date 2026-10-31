// The site as the tests see it: front-end/ served the way CloudFront serves it (/ is the chat, a folder opens
// its index.html, a missing address gets 404.html with a 404), with the published data from fixtures/ instead
// of runs/site/ (packages.json, the router's settings and a recorded POST /route answer) and the embedder from
// front-end/embedder/. No model is served: the chat tests stand in their own worker. Port: PORT, else 4173.
// SITE=dist serves the built site (npm run build in front-end/) instead of the sources.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const src = fileURLToPath(new URL('..', import.meta.url));
const site = process.env.SITE ? fileURLToPath(new URL(`../${process.env.SITE}/`, import.meta.url)) : src;
const fixtures = fileURLToPath(new URL('fixtures/', import.meta.url));
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.woff2': 'font/woff2', '.ico': 'image/x-icon', '.xml': 'application/xml', '.txt': 'text/plain; charset=utf-8', '.bin': 'application/octet-stream', '.wasm': 'application/wasm', '.webmanifest': 'application/manifest+json',
};

function file(path) {
  if (path === '/') return join(site, 'chat/chat.html');
  if (path === '/packages.json') return join(fixtures, 'packages.json');
  if (path === '/router/router.json') return join(fixtures, 'router.json');
  if (/^\/router\/embedder-[0-9a-f]+\.bin$/.test(path)) return join(src, 'embedder/model.bin');
  if (path === '/models/base.json') return join(fixtures, 'base.json');
  if (path.endsWith('/')) path += 'index.html';
  const p = normalize(join(site, path));
  return p.startsWith(site) && !p.includes(`${site}tests/`) ? p : null;
}

createServer(async (req, res) => {
  // Cross-origin isolated, as CloudFront serves the site (its FolderIndex function), so the chat model may use threads.
  res.setHeader('cross-origin-opener-policy', 'same-origin');
  res.setHeader('cross-origin-embedder-policy', 'require-corp');
  res.setHeader('cross-origin-resource-policy', 'same-origin');
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (path === '/route') {
    if (req.method !== 'POST') return void res.writeHead(405).end();
    for await (const _ of req);
    res.writeHead(200, { 'content-type': 'application/json' });
    return void res.end(await readFile(join(fixtures, 'route.json')));
  }
  const f = file(path);
  try {
    if (!f) throw new Error('outside the site');
    const body = await readFile(f);
    res.writeHead(200, { 'content-type': TYPES[extname(f)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    res.end(body);
  } catch {
    res.writeHead(404, { 'content-type': TYPES['.html'] });
    res.end(await readFile(join(site, '404.html')));
  }
}).listen(Number(process.env.PORT ?? 4173), '127.0.0.1');
