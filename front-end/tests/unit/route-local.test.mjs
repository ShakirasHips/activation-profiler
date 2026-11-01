import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LocalRouter, pick, readF16, scores } from '../../chat/route-local.js';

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

test("the published router picks what the server's Rust picks, with the same scores, on all 53 must-route conversations", () => {
  const ix = new LocalRouter(JSON.parse(readFileSync(fixture('router.json'))), readFileSync(fixture('router.safetensors')).buffer);
  const cases = JSON.parse(readFileSync(fixture('cases.json')));
  assert.equal(cases.length, 53);
  for (const c of cases) {
    const a = ix.answer(c.context, c.last);
    assert.deepEqual(a.picked.map((p) => p.domain), c.picked, c.turns.join(' / '));
    for (const [i, s] of c.scores.entries()) {
      assert.equal(a.scores[i].domain, s.domain);
      assert.ok(Math.abs(a.scores[i].score - s.score) < 1e-6, `${c.turns.at(-1)}: ${a.scores[i].score} vs ${s.score}`);
    }
  }
});
