import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MEMO_TOKENS, compactFrom, transcript, userQuotes, withMemo, withMemoLast } from '../../chat/compact.js';

// A turn costs its length in "tokens"; the context holds `limit` of them.
const fitter = (limit) => (turns, extra = 0) => turns.reduce((n, t) => n + t.length, 0) + extra <= limit;
const chat = ['q1'.repeat(50), 'a1'.repeat(50), 'q2'.repeat(50), 'a2'.repeat(50), 'q3'];

test('compacts the fewest exchanges that leave room for the memo', () => {
  assert.equal(compactFrom(chat, 0, fitter(MEMO_TOKENS + 300)), 2);
  assert.equal(compactFrom(chat, 0, fitter(MEMO_TOKENS + 10)), 4);
});

test('always keeps the latest question, and moves past what the memo has already', () => {
  assert.equal(compactFrom(chat, 0, fitter(0)), 4);
  assert.equal(compactFrom(chat, 2, fitter(1e9)), 4);
});

test('the memo goes into the latest question as notes, with what the user wrote', () => {
  const memo = { summary: 'S', quotes: ['My name is Priya.'], upTo: 4 };
  assert.equal(withMemo('q3', memo), '(Notes from earlier in this chat. I told you: "My name is Priya.". We discussed: S)\n\nMy question: q3\nAnswer just this question.');
  assert.deepEqual(withMemoLast(['a', 'b', 'q3'], memo), ['a', 'b', withMemo('q3', memo)]);
  assert.equal(withMemo('q3', null), 'q3');
  assert.equal(transcript(['q', 'a', 'q2'], 0, 2, 'S'), '(Earlier: S)\nUser: q\nAssistant: a');
});

test('quotes are the user turns, cut short, earliest kept while they fit', () => {
  assert.deepEqual(userQuotes(['hi  there\nyou', 'a', 'q2', 'a2'], 0, 4, ['old']), ['old', 'hi there you', 'q2']);
  const long = userQuotes(['x'.repeat(1000), 'a', 'y'.repeat(1000), 'a', 'z'.repeat(1000), 'a', 'w'.repeat(1000)], 0, 7);
  assert.equal(long.length, 3);
  assert.ok(long.every((q) => q.length === 240 && q.endsWith('…')));
});
