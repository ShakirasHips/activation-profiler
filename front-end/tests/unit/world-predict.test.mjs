// The chat's predictor (code/world-predict.js) against PyTorch's on the same vectors (the fixture is written by
// scripts/intent_jepa.py with the file).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parsePredictor, predicted, observed, nearest } from '../../code/world-predict.js';

const p = parsePredictor(readFileSync(new URL('../../code/world-predictor.bin', import.meta.url)));
const fx = JSON.parse(readFileSync(new URL('../fixtures/world-predictor.json', import.meta.url), 'utf8'));

test('the file names its embedder and has every matrix', () => {
  assert.match(p.embedder, /^embedder-[0-9a-f]+\.bin$/);
  assert.equal(p.w1.length, p.hidden * p.dims);
  assert.equal(p.tw.length, p.out * p.dims);
  assert.ok(p.tb.every(Number.isFinite));
});

test('scores are PyTorch\'s', () => {
  fx.expectations.forEach((e, i) => fx.claims.forEach((c, j) => {
    const a = predicted(p, Float32Array.from(e)), b = observed(p, Float32Array.from(c));
    const dot = a.reduce((s, x, d) => s + x * b[d], 0);
    assert.ok(Math.abs(dot - fx.scores[i][j]) < 0.01, `${i},${j}: ${dot} against ${fx.scores[i][j]}`);
  }));
});

test('the nearest observation is the best scored, and nothing observed gives null', () => {
  const near = nearest(p, fx.expectations.map((e) => Float32Array.from(e)), fx.claims.map((c) => Float32Array.from(c)));
  near.forEach((n, i) => {
    assert.equal(n.claim, fx.scores[i].indexOf(Math.max(...fx.scores[i])));
    assert.ok(Math.abs(n.score - Math.max(...fx.scores[i])) < 0.01);
  });
  assert.deepEqual(nearest(p, [Float32Array.from(fx.expectations[0])], []), [null]);
});
