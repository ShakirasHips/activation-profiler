import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalise, plain, Sentences, sentences } from '../../chat/speech-text.js';

const REPLY = `Dense sourdough is usually **underproofed**. Here's what to try:

1. Let it rise longer, somewhere warm.
2. Feed your starter the day before
- Use [bread flour](https://example.com/flour) if you can.

## Baking

Bake at 230°C for 20 minutes. Dr. Smith says it works, e.g. for rye too!

\`\`\`
let x = 1;
\`\`\`
That's it.`;

const SAID = [
  'Dense sourdough is usually underproofed.',
  "Here's what to try:",
  'Let it rise longer, somewhere warm.',
  'Feed your starter the day before.',
  'Use bread flour if you can.',
  'Baking.',
  'Bake at 230°C for 20 minutes.',
  'Dr. Smith says it works, e.g. for rye too!',
  'I have put some code on screen.',
  "That's it.",
];

test('a reply is said a sentence at a time, without its Markdown', () => {
  assert.deepEqual(sentences(REPLY), SAID);
});

test('streamed a few characters at a time, the same sentences come out, each as soon as it is complete', () => {
  for (const step of [1, 3, 7, 40]) {
    const s = new Sentences(), out = [];
    for (let n = step; n < REPLY.length; n += step) out.push(...s.take(REPLY.slice(0, n)));
    out.push(...s.take(REPLY, true));
    assert.deepEqual(out, SAID, `step ${step}`);
  }
  // The first sentence is out before the second has started.
  assert.deepEqual(new Sentences().take('Dense sourdough is usually **underproofed**. H'), ['Dense sourdough is usually underproofed.']);
});

test('a list number, a decimal or a half-written marker never ends a sentence early', () => {
  assert.deepEqual(new Sentences().take('1'), []);
  assert.deepEqual(new Sentences().take('Pi is 3.'), []);
  assert.deepEqual(sentences('Pi is 3.14 or so. Yes.'), ['Pi is 3.14 or so.', 'Yes.']);
});

test('a very long sentence is split at commas', () => {
  const long = Array.from({ length: 12 }, (_, i) => `part number ${i} of the list`).join(', ') + '.';
  const out = sentences(long);
  assert.ok(out.length > 1);
  assert.ok(out.every((s) => s.length <= 220));
  assert.equal(out.join(' '), long);
});

test('plain drops emphasis, code marks and links, and ends with punctuation', () => {
  assert.equal(plain('**Bold** and *italic* and `code`'), 'Bold and italic and code.');
  assert.equal(plain('See https://x.dev/a for more'), 'See a link for more.');
  assert.equal(plain('---'), '');
  assert.equal(plain('"I suggest you mix it more.'), 'I suggest you mix it more.');
  assert.equal(plain('She said "hi" to me.'), 'She said "hi" to me.');
});

test('normalise writes out years, times, money and decimals', () => {
  assert.equal(normalise('In 1990 at 4:05 it cost $5.50, or £1.'), 'In 19 90 at 4 oh 5 it cost 5 dollars and 50 cents, or 1 pound.');
  assert.equal(normalise('Mr. Brown ran 3-5 km at 2.5 speed.'), 'Mister Brown ran 3 to 5 km at 2 point 5 speed.');
});

test('with early, the first piece is given at a comma well into the first sentence, and only the first', () => {
  const s = new Sentences({ early: true });
  assert.deepEqual(s.take('Sourdough gets dense when'), []);
  assert.deepEqual(s.take('Sourdough gets dense when the dough is underproofed, so'), ['Sourdough gets dense when the dough is underproofed,']);
  assert.deepEqual(s.take('Sourdough gets dense when the dough is underproofed, so let it rise longer, somewhere'), []);
  assert.deepEqual(s.take('Sourdough gets dense when the dough is underproofed, so let it rise longer, somewhere warm. Then'), ['so let it rise longer, somewhere warm.']);
  assert.equal(s.ended, 1);
  // Too early in the sentence for a comma to count.
  assert.deepEqual(new Sentences({ early: true }).take('Yes, it does'), []);
  // Without early, sentences only.
  assert.deepEqual(new Sentences().take('Sourdough gets dense when the dough is underproofed, so'), []);
});

test('whole sentences are counted, not blank lines or pieces', () => {
  const s = new Sentences();
  s.take('Paragraph one is done.\n\nParagraph two is done.\n\nThree', true);
  assert.equal(s.ended, 3);
});
