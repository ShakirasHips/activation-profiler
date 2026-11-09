import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalise, plain, Sentences, sentences, spoken } from '../../chat/speech-text.js';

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

test('plain drops Markdown escapes', () => {
  assert.equal(plain('Save \\$4,000 a month.'), 'Save $4,000 a month.');
});

// The student voice's text (spoken): what misaki and Kokoro misread, written out the way a person says it.
// scripts/speech_check.mjs scores it with the real dictionary on front-end/tests/fixtures/speech.
test('spoken writes out ranges, units, temperatures and money', () => {
  assert.equal(spoken('Rest for 10–15 minutes, 2-3 times a week.'), 'Rest for 10 to 15 minutes, 2 to 3 times a week.');
  assert.equal(spoken('Mix 2 tbsp of oil, 500g of rice and 1.5 L of water.'), 'Mix 2 tablespoons of oil, 500 grams of rice and 1.5 liters of water.');
  assert.equal(spoken('A 16 oz hammer, 1 tsp of salt, 6 ft tall, 2" long.'), 'A 16 ounce hammer, 1 teaspoon of salt, 6 feet tall, 2 inches long.');
  assert.equal(spoken('Bake at 375°F (190°C); it can drop to -5°C.'), 'Bake at 375 degrees Fahrenheit (190 degrees Celsius); it can drop to minus 5 degrees Celsius.');
  assert.equal(spoken('around 65-70°F or 22°C – 27°C'), 'around 65 to 70 degrees Fahrenheit or 22 degrees Celsius to 27 degrees Celsius');
  assert.equal(spoken('It costs $1.5M, or $20–$40, or $50,000/year, or a $1,500 match.'), 'It costs 1.5 million dollars, or 20 to 40 dollars, or 50000 dollars a year, or a 1500 dollar match.');
  assert.equal(spoken('About $0.50, £12.50 or €20-30.'), 'About 50 cents, 12 pounds and 50 pence or 20 to 30 euros.');
  assert.equal(spoken('Savings: ~$78,500 - $300 = ~$78,200.'), 'Savings: ~78500 dollars minus 300 dollars = ~78200 dollars.');
});

test('spoken writes out fractions, times, abbreviations and symbols', () => {
  assert.equal(spoken('Add 1/4 cup, then 1 1/2 cups and 3/4 cup; rate it 9/10.'), 'Add a quarter cup, then 1 and a half cups and 3 quarters cup; rate it 9 out of 10.');
  assert.equal(spoken('1/4 tsp Baking Soda'), 'a quarter teaspoon Baking Soda');
  assert.equal(spoken('Sleep from 10:30 PM to 7:00 AM, or 2-3 am, at 9:05.'), 'Sleep from 10 30 PM to 7 AM, or 2 to 3 AM, at 9 oh 5.');
  assert.equal(spoken('Toys (e.g., a ball), oak vs. pine, socks, etc.'), 'Toys (for example, a ball), oak versus pine, socks, et cetera.');
  assert.equal(spoken('Call Dr. Smith on Main St. near St. Paul\'s, by Mt. Fuji; No. 5, #3.'), 'Call Dr. Smith on Main Street near Saint Paul\'s, by Mount Fuji; Number 5, number 3.');
  assert.equal(spoken('Settings -> Security, key + R, 3+ liters, a 2x4, 3x a day, a 1:1 ratio.'), 'Settings, then Security, key plus R, 3 or more liters, a 2 by 4, 3 times a day, a 1 to 1 ratio.');
  assert.equal(spoken('cheese/milk and/or butter, 400°F / 205°C, a 401(k), PM2.5'), 'cheese or milk and or butter, 400 degrees Fahrenheit, 205 degrees Celsius, a 4 oh 1 K, PM 2.5');
  assert.equal(spoken('Open April–June; call 1-800-664-4314.'), 'Open April to June; call 1-800-664-4314.');
});
