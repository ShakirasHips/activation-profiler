import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DRY, applyDry, breaks, dryPenalties, inCode, inCodeBlock } from '../../chat/dry.js';

const none = new Set();

test('a token that would repeat a run of two loses e^-0.8, and longer runs lose more', () => {
  // 1 2 3 ... 1 2: writing 3 again would repeat "1 2 3".
  let p = dryPenalties([1, 2, 3, 9, 1, 2], none);
  assert.deepEqual([...p], [[3, DRY.multiplier]]);
  // 1 2 3 4 ... 1 2 3: 4 continues a run of three.
  p = dryPenalties([1, 2, 3, 4, 9, 1, 2, 3], none);
  assert.ok(Math.abs(p.get(4) - DRY.multiplier * DRY.base) < 1e-12);
  // The longest run decides: "2 3" is followed by 5 once and by 4 after "1 2 3".
  p = dryPenalties([2, 3, 5, 1, 2, 3, 4, 1, 2, 3], none);
  assert.ok(Math.abs(p.get(4) - DRY.multiplier * DRY.base) < 1e-12);
  assert.ok(Math.abs(p.get(5) - DRY.multiplier) < 1e-12);
});

test('nothing repeated, or one token alone, is free', () => {
  assert.equal(dryPenalties([1, 2, 3, 4, 5], none).size, 0);
  // "2" was written before (followed by 3), but a single token is not a run.
  assert.equal(dryPenalties([1, 2, 3, 9, 2], none).size, 0);
  assert.equal(dryPenalties([], none).size, 0);
});

test('a breaker ends a run, so a list can repeat its shape', () => {
  // 7 is a line break: "\n 1 ." then "\n 1" again (a new list item numbered the same way) isn't a long repeat.
  const brk = new Set([7]);
  assert.equal(dryPenalties([7, 1, 2, 7, 1], brk).size, 0);
  // Ending on the breaker itself: no penalty at all.
  assert.equal(dryPenalties([1, 2, 7, 1, 2, 7], brk).size, 0);
  // Runs count back only to the breaker: "1 2" after a break, then "1 2" again, penalises what followed (two tokens).
  assert.deepEqual([...dryPenalties([7, 1, 2, 3, 7, 1, 2], brk)], [[3, DRY.multiplier]]);
  // A function of the token works as well as a set.
  assert.equal(dryPenalties([7, 1, 2, 7, 1], (t) => t === 7).size, 0);
});

test('a loop is stopped: the probability of going round again falls fast', () => {
  const loop = [5, 6, 5, 6, 5, 6, 5, 6];
  const p = dryPenalties(loop, none);
  // After "5 6 5 6 5 6 5 6", writing 5 again continues a run of six: e^-(0.8 · 1.75⁴) = e^-7.5.
  const probs = new Float32Array(10).fill(0.1);
  applyDry(probs, p);
  assert.ok(probs[5] < 1e-4 && probs[0] === Float32Array.of(0.1)[0]);
});

test('only the last `range` tokens count, and a run is measured up to `longest`', () => {
  const seq = [1, 2, 3, ...Array(50).fill(0).map((_, i) => 100 + i), 1, 2];
  assert.equal(dryPenalties(seq, none, { ...DRY, range: 10 }).size, 0);
  assert.equal(dryPenalties(seq, none).get(3), DRY.multiplier);
  const long = Array.from({ length: 40 }, (_, i) => i);
  const p = dryPenalties([...long, 99, ...long.slice(0, 39)], none, { ...DRY, longest: 5 });
  assert.ok(Math.abs(p.get(39) - DRY.multiplier * DRY.base ** 3) < 1e-9);
});

test('breakers: line breaks, colons, quotes and asterisks', () => {
  for (const s of ['\n', 'Step:', ' "', '**']) assert.ok(breaks(s), s);
  for (const s of [' the', ',', '1.', ' -']) assert.ok(!breaks(s), s);
});

test('a code block is ``` written an odd number of times, as dry.rs counts it', () => {
  assert.equal(inCode('Here is the page:\n\n```html\n<canvas>'), true);
  assert.equal(inCode('```html\n<p>hi</p>\n```\n\nOpen it in a browser.'), false);
  assert.equal(inCode('Use `const` here.'), false);
  // Four or five backticks are one fence, six are two (left to right, no overlaps).
  assert.equal(inCode('````'), true);
  assert.equal(inCode('`````'), true);
  assert.equal(inCode('``````'), false);
});

test('inside a code block only long runs count, across lines: a name written again is free, a loop is not', () => {
  const s = inCodeBlock({ ...DRY, codeAllowed: 4 });
  const off = () => false;
  // "1 2 3" again is a name written again: free.
  assert.equal(dryPenalties([1, 2, 3, 9, 1, 2], off, s).size, 0);
  // A run of 4 across a line break (7): 1 7 2 3 then 1 7 2 3 penalises 9.
  assert.deepEqual([...dryPenalties([1, 7, 2, 3, 9, 1, 7, 2, 3], off, s)], [[9, DRY.multiplier]]);
  assert.equal(inCodeBlock(DRY).allowed, 32);
});
