// The router's training and test questions as the vectors the chat routes by (front-end/chat/chat-route.js, with the
// published embedder, whose words are weighted by domain), for trying other ways of scoring them (scripts/route_clf.py):
//   node scripts/route_vectors.mjs <router folder> <out folder> [extra training files: domain=path.jsonl ...]
// Writes <out>/train.f32 and train.json (each domain's distinct user turns of train.jsonl, route.jsonl and
// route-chat.jsonl, at most 12,000, alone, as route-build reads them) and <out>/tests.f32 and tests.json (held-out
// conversations' user turns with the earlier ones, chat-eval.jsonl, offtopic.txt, route-must.jsonl and
// route-test.jsonl: each with its context vector and its latest turn alone).
import { readFileSync, writeFileSync, existsSync, readdirSync, mkdirSync } from 'node:fs';
import { parseModel } from '../front-end/embedder/embedder.js';
import { routeVectors } from '../front-end/chat/chat-route.js';

const [dirArg, out, ...extra] = process.argv.slice(2);
const dir = dirArg.replace(/\/$/, '') + '/';
const info = JSON.parse(readFileSync(dir + 'router.json', 'utf8'));
const b = readFileSync(dir + info.embedder);
const emb = parseModel(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const D = 'data/domains/';
const domains = info.domains;
const userTurns = (p) => readFileSync(p, 'utf8').split('\n').filter((l) => l.trim()).map((l) => (JSON.parse(l).messages ?? []).filter((m) => m.role === 'user').map((m) => m.content));
let seed = 1;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
mkdirSync(out, { recursive: true });

// Training: each domain's turns alone.
const train = [], vecs = [];
const add = (d, t, src) => {
  const { context } = routeVectors(emb, info, [t]);
  vecs.push(context);
  train.push({ d, src });
};
for (const [d, name] of domains.entries()) {
  const seen = new Set();
  let turns = [];
  for (const [f, src] of [['train.jsonl', 'forum'], ['route.jsonl', 'route'], ['route-chat.jsonl', 'chat'], ['route-cross.jsonl', 'cross']])
    if (existsSync(D + name + '/' + f)) for (const c of userTurns(D + name + '/' + f)) for (const t of c) if (!seen.has(t)) { seen.add(t); turns.push([t, src]); }
  for (let i = turns.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [turns[i], turns[j]] = [turns[j], turns[i]]; }
  turns = turns.slice(0, 12000);
  for (const [t, src] of turns) add(d, t, src);
  // Typed questions are short, forum posts long: each forum post's opening (its title, or its first sentence, at most
  // 12 words) as a question of its own, so short ones are learnt too.
  let shorts = 0;
  for (const [t, src] of turns) {
    if (src !== 'forum') continue;
    const s = t.split(/(?<=[.?!])\s|\n/)[0].split(/\s+/).slice(0, 12).join(' ');
    if (s.split(' ').length >= 3 && s !== t) { add(d, s, 'short'); shorts++; }
  }
  console.error(`${name}: ${turns.length} (+${shorts} openings)`);
}
for (const e of extra) {
  const [name, path] = e.split('=');
  const d = domains.indexOf(name);
  if (d < 0) throw new Error(`no domain ${name}`);
  const turns = userTurns(path).map((c) => c[0]);
  turns.forEach((t) => add(d, t, 'extra'));
  console.error(`${name}: ${turns.length} more from ${path}`);
}
const write = (name, rows, vs) => {
  const f = new Float32Array(vs.length * info.dims);
  vs.forEach((v, i) => f.set(v, i * info.dims));
  writeFileSync(`${out}/${name}.f32`, Buffer.from(f.buffer));
  writeFileSync(`${out}/${name}.json`, JSON.stringify({ domains, dims: info.dims, rows }));
};
write('train', train, vecs);

// Tests: [context, last] vectors each (last = context for a single turn).
const tests = [], tv = [];
const test = (row) => {
  const { context, last } = routeVectors(emb, info, row.turns);
  tv.push(context, last ?? context);
  tests.push(row);
};
for (const [d, name] of domains.entries()) {
  const seen = new Set();
  for (const c of userTurns(D + name + '/eval.jsonl'))
    for (let k = 0; k < c.length; k++) {
      const key = c.slice(0, k + 1).join('\n');
      if (!seen.has(key)) { seen.add(key); test({ set: k === 0 ? 'first' : 'later', d, turns: c.slice(0, k + 1) }); }
    }
  if (existsSync(D + name + '/chat-eval.jsonl')) for (const c of userTurns(D + name + '/chat-eval.jsonl')) test({ set: 'chat', d, turns: c.slice(0, 1) });
  if (existsSync(D + name + '/cross-eval.jsonl')) for (const c of userTurns(D + name + '/cross-eval.jsonl')) test({ set: 'cross', d, turns: c.slice(0, 1) });
}
for (const l of readFileSync(D + 'offtopic.txt', 'utf8').split('\n').filter((l) => l.trim())) test({ set: 'off', d: null, turns: [l] });
for (const l of readFileSync(D + 'route-must.jsonl', 'utf8').split('\n').filter((l) => l.trim())) {
  const r = JSON.parse(l);
  test({ set: 'must', to: [r.to].flat(), turns: r.turns });
}
for (const l of readFileSync(D + 'route-test.jsonl', 'utf8').split('\n').filter((l) => l.trim())) {
  const r = JSON.parse(l);
  test({ set: 'test', kind: r.kind, to: r.to, with: r.with ?? [], turns: r.turns });
}
write('tests', tests, tv);
console.error(`${train.length} training turns, ${tests.length} tests`);
