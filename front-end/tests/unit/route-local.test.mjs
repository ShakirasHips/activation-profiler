import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LocalRouter, classify, pick, readF16, scores } from '../../chat/route-local.js';

const fixture = (f) => new URL(`../fixtures/router-local/${f}`, import.meta.url);

// A router file in 2-D, as router-core's tests make it: "a" along x (with a package), "talk" along y (base only).
function tiny() {
  const info = { embedder: 'e.bin', decay: 0.5, threshold: 0.5, margin: 0.02, base_only: ['talk'], dims: 2, domains: ['a', 'talk'], owner: [0, 1],
    packages: { a: { name: 'a-r2', path: 'packs/a-r2-1', files: ['pack.json'], bytes: 1, rank: 2 } } };
  return new LocalRouter(info, tinySafetensors());
}

function tinySafetensors() {
  const data = new Uint8Array([0x00, 0x3c, 0, 0, 0, 0, 0x00, 0x3c]);
  const header = new TextEncoder().encode(JSON.stringify({ centroids: { dtype: 'F16', shape: [2, 2], data_offsets: [0, data.length] } }));
  const st = new Uint8Array(8 + header.length + data.length);
  new DataView(st.buffer).setBigUint64(0, BigInt(header.length), true);
  st.set(header, 8);
  st.set(data, 8 + header.length);
  return st.buffer;
}

test('routes and answers as router-core does', () => {
  const ix = tiny();
  const a = ix.answer([1, 0]);
  assert.equal(a.picked[0].domain, 'a');
  assert.equal(a.picked[0].path, 'packs/a-r2-1');
  // Small talk gets the base model: no package fields.
  const t = ix.answer([0, 1]);
  assert.equal(t.picked[0].domain, 'talk');
  assert.equal(t.picked[0].path, undefined);
  // Under the cut-off: nothing.
  assert.equal(ix.answer([-1, 0]).picked.length, 0);
  // A question after small talk goes to its own domain.
  assert.deepEqual(ix.route([0.3, 0.954], [0.95, 0.31]).picked, [0]);
  assert.deepEqual(ix.route([0.3, 0.954]).picked, [1]);
  assert.deepEqual(ix.packages().map((p) => p.domain), ['a']);
});

test('small talk answered by a package still lets a question after it go to its own domain', () => {
  const ix = tiny();
  ix.info.packages.talk = { name: 'talk-r2', path: 'packs/talk-r2-1', files: ['pack.json'], bytes: 1, rank: 2 };
  ix.baseOnly = new Set();
  ix.talk = new Set();
  assert.deepEqual(ix.route([0.3, 0.954], [0.95, 0.31]).picked, [1]);
  const talk = new LocalRouter({ ...ix.info, base_only: [], talk: ['talk'] }, tinySafetensors());
  assert.equal(talk.answer([0, 1]).picked[0].path, 'packs/talk-r2-1');
  assert.deepEqual(talk.route([0.3, 0.954], [0.95, 0.31]).picked, [0]);
  assert.deepEqual(talk.route([0.3, 0.954], [0.2, 0.98]).picked, [1]);
  assert.deepEqual(talk.packages().map((p) => p.domain), ['a', 'talk']);
});

// A safetensors file of f16 tensors (values exact in f16: 0, ±1, ±2, ±4, 0.5).
function f16File(tensors) {
  const to16 = (x) => (x === 0 ? 0 : (x < 0 ? 0x8000 : 0) | ((Math.round(Math.log2(Math.abs(x))) + 15) << 10));
  const header = {}, parts = [];
  let at = 0;
  for (const [name, v, shape] of tensors) {
    header[name] = { dtype: 'F16', shape, data_offsets: [at, at + 2 * v.length] };
    parts.push(v.map(to16));
    at += 2 * v.length;
  }
  const h = new TextEncoder().encode(JSON.stringify(header));
  const b = new Uint8Array(8 + h.length + at), view = new DataView(b.buffer);
  view.setBigUint64(0, BigInt(h.length), true);
  b.set(h, 8);
  parts.flat().forEach((x, i) => view.setUint16(8 + h.length + 2 * i, x, true));
  return b.buffer;
}

test('a classifier says which domain and the centroids whether, as router-core does', () => {
  const info = { embedder: 'e.bin', decay: 0.5, threshold: 0.5, margin: 0.02, base_only: ['talk'], dims: 2, domains: ['a', 'talk'], owner: [0, 1],
    classifier: { hidden: 0, scale: 1, sure: 2, mix: 2 } };
  const st = f16File([['centroids', [1, 0, 0, 1], [2, 2]], ['clf.w2', [4, 0, 0, 4], [2, 2]], ['clf.b2', [0, 0], [2]]]);
  let ix = new LocalRouter(info, st);
  const r = ix.route([1, 0]);
  assert.deepEqual(r.picked, [0]);
  assert.ok(Math.abs(r.scores[0][1] - 0.9820138) < 1e-5, 'scores are the probabilities');
  assert.deepEqual(ix.route([-1, 0]).picked, [], "likeliest talk, but near no domain's centroids");
  ix = new LocalRouter({ ...info, classifier: { ...info.classifier, sure: 0.5 } }, st);
  assert.deepEqual(ix.route([-1, 0]).picked, [1], 'unless sure enough');
  assert.equal(ix.route([0.7071, 0.7071]).picked.length, 1);
  ix = new LocalRouter({ ...info, classifier: { ...info.classifier, sure: 0.5, mix: 0.9 } }, st);
  assert.equal(ix.route([0.7071, 0.7071]).picked.length, 2, 'two about as likely, both near: both');
  assert.deepEqual(ix.route([0.3, 0.954], [0.95, 0.31]).picked, [0], 'after small talk the question decides');
  assert.equal(ix.answer([1, 0]).scored, 'classifier');
  assert.equal(tiny().answer([1, 0]).scored, 'centroids');
  const bad = f16File([['centroids', [1, 0, 0, 1], [2, 2]], ['clf.w2', [4, 0], [1, 2]], ['clf.b2', [0], [1]]]);
  assert.throws(() => new LocalRouter(info, bad));
  // A hidden layer: one unit passing x on, one always off.
  const m = { hidden: 2, scale: 1, w1: [1, 0, -1, -1], b1: [0, -1], w2: [2, 0, -2, 0], b2: [0, 0] };
  assert.ok(Math.abs(classify(m, [1, 0])[0] - 1 / (1 + Math.exp(-4))) < 1e-6);
  assert.ok(Math.abs(classify(m, [-1, 0])[0] - 0.5) < 1e-6);
  // Two members, the second sure of the other domain: their probabilities averaged.
  const two = { ...m, members: 2, w1: [...m.w1, ...m.w1], b1: [...m.b1, ...m.b1], w2: [...m.w2, -2, 0, 2, 0], b2: [0, 0, 0, 0] };
  assert.ok(Math.abs(classify(two, [1, 0])[0] - 0.5) < 1e-6);
});

test('scores by the mean of the nearest centroids', () => {
  const c = [1, 0, 0, 1, 0, 1, 0.9, 0.436, 0.9, 0.436, 0.9, 0.436];
  const owner = [0, 0, 0, 1, 1, 1];
  assert.equal(scores(c, owner, 2, [1, 0], 1)[0][0], 0);
  const s = scores(c, owner, 2, [1, 0], 3);
  assert.equal(s[0][0], 1);
  assert.ok(Math.abs(s[0][1] - 0.9) < 1e-6 && Math.abs(s[1][1] - 1 / 3) < 1e-6);
});

test('clear winners under the cut-off', () => {
  const s = { threshold: 0.4, margin: 0.02, lead: 0, lead_floor: 0 };
  const sc = [[2, 0.39], [5, 0.3], [1, 0.2]];
  assert.deepEqual(pick(sc, s), []);
  Object.assign(s, { lead: 0.05, lead_floor: 0.3 });
  assert.deepEqual(pick(sc, s), [2]);
  assert.deepEqual(pick([[2, 0.39], [5, 0.36]], s), []);
  assert.deepEqual(pick([[2, 0.29], [5, 0.1]], s), []);
  assert.deepEqual(pick([[2, 0.5], [5, 0.49]], s), [2, 5]);
});

test('f16 decodes', () => {
  const st = (bits) => {
    const header = new TextEncoder().encode(JSON.stringify({ centroids: { dtype: 'F16', shape: [bits.length], data_offsets: [0, 2 * bits.length] } }));
    const b = new Uint8Array(8 + header.length + 2 * bits.length), v = new DataView(b.buffer);
    v.setBigUint64(0, BigInt(header.length), true);
    b.set(header, 8);
    bits.forEach((h, i) => v.setUint16(8 + header.length + 2 * i, h, true));
    return b.buffer;
  };
  assert.deepEqual([...readF16(st([0x3c00, 0xc000, 0x3555]), 'centroids')], [1, -2, Math.fround(0.33325195)]);
});

test("the published router picks what the server's Rust picks, with the same scores, on all 56 must-route conversations (with its classifier since 2026-11-03)", () => {
  const ix = new LocalRouter(JSON.parse(readFileSync(fixture('router.json'))), readFileSync(fixture('router.safetensors')).buffer);
  const cases = JSON.parse(readFileSync(fixture('cases.json')));
  assert.equal(cases.length, 56);
  for (const c of cases) {
    const a = ix.answer(c.context, c.last);
    assert.deepEqual(a.picked.map((p) => p.domain), c.picked, c.turns.join(' / '));
    for (const [i, s] of c.scores.entries()) {
      assert.equal(a.scores[i].domain, s.domain);
      assert.ok(Math.abs(a.scores[i].score - s.score) < 1e-6, `${c.turns.at(-1)}: ${a.scores[i].score} vs ${s.score}`);
    }
  }
});
