import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pick } from '../../chat/chat-model.js';

// A seeded generator, so the counts below are the same every run.
const seeded = (seed) => () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

// What `pick` should give at temperature T: the tokens within a twentieth of the likeliest, each p^(1/T) of their sum.
function expected(probs, T) {
  const best = Math.max(...probs), w = probs.map((p) => (p >= best / 20 ? p ** (1 / T) : 0));
  const sum = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / sum);
}

const counts = (probs, T, draft, n, rand) => {
  const c = new Array(probs.length).fill(0);
  for (let i = 0; i < n; i++) c[pick(Float32Array.from(probs), T, rand, draft)]++;
  return c.map((x) => x / n);
};

test('a draft is taken as often as sampling would give it, and every other token as often as without one', () => {
  const probs = [0.03, 0.4, 0.25, 0.001, 0.15, 0.12, 0.049];
  const want = expected(probs, 0.7);
  for (const draft of [null, 1, 2, 5, 3]) {
    const got = counts(probs, 0.7, draft, 200000, seeded(12345 + (draft ?? 0)));
    for (let i = 0; i < probs.length; i++) assert.ok(Math.abs(got[i] - want[i]) < 0.005, `draft ${draft}: token ${i} ${got[i]} vs ${want[i]}`);
  }
  // Token 3 is under the floor: never picked, offered or not.
  assert.equal(counts(probs, 0.7, 3, 20000, seeded(7))[3], 0);
});

test('greedy takes the likeliest whatever the draft', () => {
  const probs = Float32Array.from([0.1, 0.5, 0.4]);
  for (const draft of [null, 0, 1, 2]) assert.equal(pick(probs, 0, Math.random, draft), 1);
});

test('a draft that is the only token left is taken', () => {
  const probs = Float32Array.from([0, 1, 0.01]);
  for (let i = 0; i < 100; i++) assert.equal(pick(probs, 0.7, Math.random, 1), 1);
});
