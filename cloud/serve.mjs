// The package server on this machine, as the cloud runs it: POST /route answers which packages a conversation
// needs (as cloud/lambda.mjs does), and every other path is a file of the published folder (as CloudFront serves
// the bucket), or else of web/ (the chat page, chat.html, also at /). The router is reloaded when router.json
// changes.
//
//   node cloud/serve.mjs [cloud/site] [port, default 8787]
import { createServer } from 'node:http';
import { readFileSync, statSync, createReadStream } from 'node:fs';
import { join, normalize, sep } from 'node:path';
import { loadRouter, route, parseRequest } from './router.mjs';

const root = normalize(process.argv[2] ?? 'cloud/site');
const page = normalize('web');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json' };
const port = Number(process.argv[3] ?? 8787);
let current = null, mtime = 0;

function router() {
  const file = join(root, 'router', 'router.json');
  const m = statSync(file).mtimeMs;
  if (!current || m !== mtime) {
    const json = readFileSync(file, 'utf8');
    current = loadRouter({ json, centroids: readFileSync(join(root, 'router', 'router.safetensors')), embedder: readFileSync(join(root, 'router', JSON.parse(json).embedder)) });
    mtime = m;
  }
  return current;
}

const send = (res, code, body) => {
  res.writeHead(code, { 'content-type': 'application/json' });
  res.end(JSON.stringify(body));
};

createServer((req, res) => {
  if (req.url === '/route') {
    if (req.method !== 'POST') return send(res, 405, { error: 'POST {"turns": [...]} to /route' });
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      let turns;
      try {
        turns = parseRequest(body);
      } catch (e) {
        return send(res, 400, { error: e.message });
      }
      const r = router(), t = performance.now();
      const out = route(r, turns);
      const ms = performance.now() - t;
      console.log(`${out.picked.map((p) => p.name).join(' + ') || '(base)'}  ${ms.toFixed(1)} ms  ${JSON.stringify(turns.at(-1).slice(0, 60))}`);
      send(res, 200, { ...out, ms });
    });
    return;
  }
  const want = decodeURIComponent(req.url.split('?')[0]);
  const file = [root, page]
    .map((dir) => [dir, normalize(join(dir, want === '/' ? 'chat.html' : want))])
    .find(([dir, p]) => p.startsWith(dir + sep) && statSync(p, { throwIfNoEntry: false })?.isFile());
  if (!file) return send(res, 404, { error: 'not found' });
  const ext = file[1].slice(file[1].lastIndexOf('.'));
  res.writeHead(200, { 'content-type': TYPES[ext] ?? 'application/octet-stream', 'content-length': statSync(file[1]).size, 'cache-control': 'no-cache' });
  createReadStream(file[1]).pipe(res);
}).listen(port, () => console.log(`Package server for ${root} on http://localhost:${port}`));
