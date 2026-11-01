import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Ranges } from '../../guesser/guesser-gpu.js';

test('the pool grows by what its last gap lacks, and is told the least that will do', () => {
  const asked = [];
  const r = new Ranges(0, (want, need) => {
    asked.push([want, need]);
    return want;
  });
  assert.equal(r.alloc(100), 0);
  // 100 used of 100: 60 more needs 160 (twice the size is 200).
  assert.equal(r.alloc(60), 100);
  assert.deepEqual(asked.at(-1), [200, 160]);
  // 160 used of 200, 40 free at the end: 100 more needs only 60 beyond the old 200.
  assert.equal(r.alloc(100), 160);
  assert.deepEqual(asked.at(-1), [400, 260]);
});

test('a pool that may only grow to what it needs still gives every range room of its own', () => {
  // A GPU's limit: never more than asked for as the least.
  const r = new Ranges(0, (want, need) => need);
  const a = r.alloc(1000), b = r.alloc(500);
  r.free(a, 1000);
  // The freed room is reused before the pool grows.
  assert.equal(r.alloc(800), 0);
  const c = r.alloc(900);
  const spans = [[0, 800], [b, b + 500], [c, c + 900]].sort((x, y) => x[0] - y[0]);
  for (let i = 1; i < spans.length; i++) assert.ok(spans[i][0] >= spans[i - 1][1], 'ranges overlap');
  assert.ok(r.size <= 1500 + 900, `grew to ${r.size}`);
});
