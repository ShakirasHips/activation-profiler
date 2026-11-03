// Scores a router on data/domains/route-test.jsonl (requests as people type them, labelled by Claude, 2026-11-03), as
// the chat routes them on the device (route-local.js, the same scoring as router-core):
//   node scripts/route_test.mjs [router folder, default runs/site/router] [test file] [--show] [--words]
// A request is right when what answers it first is one of its `to` (a domain without a package, general or ww2, or
// no package at all, is "base"); `with` lists packages that should be mixed in too (a nice-looking page: html and css).
import { readFileSync } from 'node:fs';
import { LocalRouter } from '../front-end/chat/route-local.js';
import { parseModel } from '../front-end/embedder/embedder.js';
import { routeVectors, pastedCode } from '../front-end/chat/chat-route.js';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const show = process.argv.includes('--show');
const dir = (args[0] ?? 'runs/site/router').replace(/\/$/, '') + '/';
const tests = readFileSync(args[1] ?? 'data/domains/route-test.jsonl', 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const info = JSON.parse(readFileSync(dir + 'router.json', 'utf8'));
const buf = (p) => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const router = new LocalRouter(info, buf(dir + 'router.safetensors'));
const emb = parseModel(buf(dir + info.embedder));
const withPackage = new Set(router.packages().map((p) => p.domain));
// Without `packages` (a router not yet published), every domain but the base-only ones and ww2 has one.
const has = (d) => (withPackage.size ? withPackage.has(d) : !router.baseOnly.has(d) && d !== 'ww2');

export function routeAll(route) {
  const by = {}, wrong = [];
  let right = 0, withWanted = 0, withGot = 0;
  for (const t of tests) {
    const picked = route(t.turns).filter(has);
    const first = picked[0] ?? 'base';
    const ok = t.to.includes(first);
    const k = (by[t.kind] ??= [0, 0]);
    k[0] += ok; k[1]++;
    right += ok;
    if (t.with) {
      withWanted++;
      const extra = t.with.filter((d) => d !== first);
      if (ok && extra.every((d) => picked.includes(d))) withGot++;
    }
    if (!ok) wrong.push(`${t.turns.join(' / ')} → ${picked.join(' + ') || 'base'} (wanted ${t.to.join(' or ')})`);
  }
  return { right, n: tests.length, by, withGot, withWanted, wrong };
}

// As the chat routes: code pasted in the last turn goes to its web package when the router picked another domain's
// or none (chat-worker.js's keepCode; --words: the router alone).
const WEB = new Set(['html', 'css', 'js']);
const r = routeAll((turns) => {
  const { context, last } = routeVectors(emb, info, turns);
  const picked = router.route(context, last).picked.map((i) => info.domains[i]);
  const lang = process.argv.includes('--words') ? null : pastedCode(turns.at(-1));
  return lang && has(lang) && !WEB.has(picked.filter(has)[0]) ? [lang] : picked;
});
console.log(`${dir}: ${r.right} of ${r.n} right (${((100 * r.right) / r.n).toFixed(1)}%); mixed in as wanted: ${r.withGot} of ${r.withWanted}`);
console.log(Object.entries(r.by).map(([k, [a, n]]) => `${k} ${a}/${n}`).join(', '));
if (show) r.wrong.forEach((w) => console.log('  ' + w));
