import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseFollowUps } from '../../chat/followups.js';

test('numbered, quoted questions come back plain', () => {
  const text = '1. "How does the interest rate on a car loan work?"\n2. "Can I get a better interest rate?"\n3. What happens if I pay it off early?';
  assert.deepEqual(parseFollowUps(text), [
    'How does the interest rate on a car loan work?',
    'Can I get a better interest rate?',
    'What happens if I pay it off early?',
  ]);
});

test('a preamble, a cut-off last line and bullets', () => {
  const text = 'Here are three short questions you might ask next:\n\n- What is the ideal temperature for sourdough?\n* **How long should it rise?**\n3. What are the total interest and total payments for a';
  assert.deepEqual(parseFollowUps(text), ['What is the ideal temperature for sourdough?', 'How long should it rise?']);
});

test('no repeats, nothing already asked, at most three', () => {
  const text = 'Why is it dense?\nwhy is it dense?\nCan I add more water?\nShould I use bread flour?\nWhat about rye?\nHow hot should the oven be?';
  assert.deepEqual(parseFollowUps(text, ['Can I add more water?']), ['Why is it dense?', 'Should I use bread flour?', 'What about rye?']);
});

test('too short or too long is left out', () => {
  assert.deepEqual(parseFollowUps(`Why?\n${'Is it '.repeat(30)}fine?`), []);
});
