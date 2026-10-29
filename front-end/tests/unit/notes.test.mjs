import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Notes, withNotes } from '../../chat/notes.js';

const notes = (rows) => new Notes(rows.map((r) => JSON.stringify(r)).join('\n'));

test('passages sharing the rarest words come first, and none share nothing', () => {
  const n = notes(['grapes are toxic to dogs', 'dogs like to walk', 'cats like to sleep'].map((text) => ({ text, source: 'x' })));
  assert.deepEqual(n.search('Can dogs eat grapes?').map((x) => x.text), ['grapes are toxic to dogs', 'dogs like to walk']);
  assert.deepEqual(n.search('What about parrots?'), []);
});

test('a passage is found by its question or title too, as retrieve.rs keys it', () => {
  const n = notes([
    { text: 'Ten gallons at least.', source: 'conversations', question: 'How big a tank does a betta need?' },
    { text: 'They are fish.', source: 'notes/betta.txt: Siamese fighting fish' },
    { text: 'Water changes weekly.', source: 'facts' },
  ]);
  assert.equal(n.search('betta tank size')[0].text, 'Ten gallons at least.');
  assert.equal(n.search('siamese fighting fish')[0].text, 'They are fish.');
});

test('notes go after the question, as retrieve.rs gives them, and none leave it alone', () => {
  assert.equal(withNotes('Why?', []), 'Why?');
  assert.equal(withNotes('Can my dog eat grapes?', ['Grapes are\ntoxic to dogs.', 'Raisins too.']), 'Can my dog eat grapes?\n\nUse this text to answer:\n"Grapes are toxic to dogs. Raisins too."');
});
