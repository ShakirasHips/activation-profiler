// What was meant against what was made (code/world.js): the list held through a conversation, and the reading of the
// model's list and verdicts.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { World, feedbackOf, judgeAsk, listAsk, parseList, parseVerdicts } from '../../code/world.js';

test('the model\'s list: numbers and bullets off, short lines and repeats out, at most six', () => {
  assert.deepEqual(parseList('1. The page shows a number.\n- Pressing the button adds one.\n\nOK\nThe page shows a number.'), ['The page shows a number.', 'Pressing the button adds one.']);
  assert.equal(parseList(Array.from({ length: 9 }, (_, i) => `The page shows thing ${i}.`).join('\n')).length, 6);
});

test('a follow-up is asked with the list held, the first request alone', () => {
  assert.equal(listAsk([], 'a counter'), 'Request: a counter');
  const ask = listAsk(['The page shows a number.'], 'stop at 10');
  assert.match(ask, /already has to do this:\nThe page shows a number\.\n\nNow the person asks: stop at 10/);
});

test('the list held: a line left out is retired, never removed; the rest stay; an empty list changes nothing', () => {
  const w = new World();
  assert.deepEqual(w.hold(['The page shows a number.', 'The number stops at 100.'], 'a counter to 100'), { added: ['The page shows a number.', 'The number stops at 100.'], retired: [] });
  const r = w.hold(['The page shows a number.', 'The number stops at 10.', 'Reset sets it to zero.'], 'stop at 10, add reset');
  assert.deepEqual(r, { added: ['The number stops at 10.', 'Reset sets it to zero.'], retired: ['The number stops at 100.'] });
  assert.deepEqual(w.live(), ['The page shows a number.', 'The number stops at 10.', 'Reset sets it to zero.']);
  assert.equal(w.intents.length, 4);
  assert.equal(w.intents[1].retired, 'stop at 10, add reset');
  assert.deepEqual(w.hold([], 'make it blue'), { added: [], retired: [] });
  assert.equal(w.live().length, 3);
  assert.equal(w.asked, 'make it blue');
});

test('the judge\'s verdicts by number; a line missing or unclear is unseen', () => {
  assert.deepEqual(parseVerdicts('1. MET\n2: NOT MET\n3 - CAN\'T TELL\n9. MET', 4), ['met', 'not met', 'unseen', 'unseen']);
  assert.deepEqual(parseVerdicts('', 2), ['unseen', 'unseen']);
});

test('what the judge and the writer are told', () => {
  assert.equal(judgeAsk(['A.', 'B.'], ['The page shows no words.']), 'What the tester saw:\nThe page shows no words.\n\nExpectations:\n1. A.\n2. B.');
  const f = feedbackOf(['A.', 'B.', 'C.'], ['met', 'not met', 'unseen'], ['The page shows no words.']);
  assert.match(f, /- A\. \[SEEN\]\n- B\. \[NOT SEEN\]\n- C\. \[COULDN'T TELL\]/);
});

test('the tests the model writes are read one for an expectation, a cut-off one left out, and their results are the verdicts', async () => {
  const { parseTests, withChecks, failedTests, feedbackOf, testAsk } = await import('../../code/world.js');
  const said = 'Here:\n```js\ncheck(1, async () => {\n  return add(1, 2) === 3;\n});\ncheck(2, async () => text("#n") === "0");\ncheck(2, async () => true);\ncheck(9, async () => true);\ncheck(3, async () => { return (';
  const tests = parseTests(said, 3);
  assert.deepEqual(tests.map((t) => t.n), [1, 2]);
  assert.match(tests[0].code, /^check\(1, async \(\) => \{\n {2}return add\(1, 2\) === 3;\n\}\);$/);
  assert.equal(tests[1].code, 'check(2, async () => text("#n") === "0");');
  const results = [{ n: 1, result: 'pass', said: '' }, { n: 2, result: 'fail', said: 'it gave 4' }, { n: 3, result: 'broken', said: 'x is not defined' }];
  assert.deepEqual(withChecks(['unseen', 'met', 'not met'], results), ['met', 'not met', 'not met']);
  assert.deepEqual(withChecks([null, null, null], results), ['met', 'not met', null]);
  const failed = failedTests(['adds', 'shows zero', 'third'], tests, results);
  assert.match(failed, /These tests of it failed:\n- shows zero \(it gave 4\)\n```js\ncheck\(2,/);
  assert.equal(failedTests(['a'], tests, [results[0]]), '');
  assert.match(feedbackOf(['adds', 'shows zero'], ['met', 'not met'], ['It printed: 4'], true, failed), /\[NOT SEEN\]\n\nThese tests of it failed:[\s\S]*\n\nWrite the whole program again/);
  assert.match(testAsk(['adds'], '```js\nx\n```', true), /^The program:\n```js\nx\n```\n\nIt must do this:\n1\. adds$/);
});
