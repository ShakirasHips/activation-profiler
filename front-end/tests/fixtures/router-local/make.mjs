// Makes this folder's test case for the router on the device (chat/route-local.js): the published router's files
// (runs/site/router/), and for each of data/domains/route-must.jsonl's conversations the vectors the chat sends
// (embedded with the published embedder) with what the Rust router answered for them (POST /route on a running
// `activation-profiler serve`, which serves runs/site). unit/route-local.test.mjs checks the JavaScript gives the same.
//
//   node front-end/tests/fixtures/router-local/make.mjs [http://localhost:8787]
import { copyFileSync, readFileSync, writeFileSync } from 'node:fs';
import { parseModel, routeRequest } from '../../../chat/chat-route.js';

const root = new URL('../../../../', import.meta.url);
const here = new URL('./', import.meta.url);
const server = process.argv[2] ?? 'http://localhost:8787';
const info = JSON.parse(readFileSync(new URL('runs/site/router/router.json', root)));
const model = parseModel(readFileSync(new URL(`runs/site/router/${info.embedder}`, root)).buffer);
copyFileSync(new URL('runs/site/router/router.json', root), new URL('router.json', here));
copyFileSync(new URL('runs/site/router/router.safetensors', root), new URL('router.safetensors', here));
const cases = [];
for (const line of readFileSync(new URL('data/domains/route-must.jsonl', root), 'utf8').split('\n').filter(Boolean)) {
  const { turns, to } = JSON.parse(line);
  const req = routeRequest(model, info, turns);
  const res = await (await fetch(`${server}/route`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(req) })).json();
  cases.push({ turns, to, context: req.context, last: req.last, picked: res.picked.map((p) => p.domain), scores: res.scores.slice(0, 4) });
}
writeFileSync(new URL('cases.json', here), `${JSON.stringify(cases)}\n`);
console.log(`${cases.length} cases`);
