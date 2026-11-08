// When a reply's guesses pay (chat-model.js: draftNeed, draftPause): from the device's measured step times.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { draftNeed, draftPause, stepCost, DRAFT_PAUSE, DRAFT_PAUSE_MOST } from '../../chat/chat-model.js';

test('a guess must be kept as often as the drafting step costs over a plain one, less one', () => {
  // The RTX 4090 after 2026-11-08's kernels: 1.92 ms a plain step, 3.26 a drafting one.
  assert.ok(Math.abs(draftNeed({ plain: 1.92, draft: 3.26 }, 0.5) - (3.26 / 1.92 - 1 + 0.1)) < 1e-12);
  // The CPU at 7 helpers: a second row about 0.16-0.28 of a step.
  assert.ok(draftNeed({ plain: 10, draft: 12 }, 0.25) < 0.3);
  // A GPU reading the weights again for the second row: no guess can pay.
  assert.ok(draftNeed({ plain: 57, draft: 116 }, 0.5) >= 1);
});

test('before both step times are known, the fallback', () => {
  assert.equal(draftNeed({ plain: 0, draft: 3 }, 0.5), 0.5);
  assert.equal(draftNeed({ plain: 2, draft: 0 }, 0.25), 0.25);
  assert.equal(draftNeed(undefined, 0.5), 0.5);
});

test('the pause doubles with each window in a row that did not pay, and is longest where none can', () => {
  assert.equal(draftPause(0.7, 0), DRAFT_PAUSE);
  assert.equal(draftPause(0.7, 1), 2 * DRAFT_PAUSE);
  assert.equal(draftPause(0.7, 3), 8 * DRAFT_PAUSE);
  assert.equal(draftPause(0.7, 30), DRAFT_PAUSE_MOST);
  assert.equal(draftPause(1.05, 0), DRAFT_PAUSE_MOST);
});

test("a kind of step's time is the median of its last ones, known from four", () => {
  assert.equal(stepCost([2, 2, 2]), 0);
  assert.equal(stepCost([2.33, 1.79, 1.7, 1.86]), (1.79 + 1.86) / 2);
  // One slow step (the first after a drafting one) doesn't count.
  assert.equal(stepCost([9, 1.8, 1.9, 1.7, 1.8]), 1.8);
  assert.equal(stepCost(undefined), 0);
});
