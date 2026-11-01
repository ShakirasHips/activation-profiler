import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULTS, EchoGate, FRAME, Turns, backchannel, finished, ms, stopWord, waitFor } from '../../chat/voice-turns.js';

// Frames whose first sample is their number, so the audio given back shows which frames it holds.
let n = 0;
const frame = () => Float32Array.from({ length: FRAME }, (_, i) => (i ? 0 : n++));

function feed(turns, chances, over = false) {
  const events = [];
  for (const c of chances) {
    const e = turns.push(c, frame(), over);
    if (e) events.push(e);
  }
  return events;
}
const quiet = (k) => Array(k).fill(0.01);
const speech = (k) => Array(k).fill(0.95);
const firsts = (audio) => Array.from({ length: audio.length / FRAME }, (_, i) => audio[i * FRAME]);
const types = (events) => events.map((e) => e.type);

test('speech starts a turn after a few frames, pauses, and ends after the quiet, with a little audio from before', () => {
  n = 0;
  const t = new Turns();
  assert.deepEqual(feed(t, quiet(20)), []);
  assert.deepEqual(types(feed(t, speech(DEFAULTS.startFrames))), ['start']);
  const events = feed(t, [...speech(30), ...quiet(DEFAULTS.stopFrames)]);
  assert.deepEqual(types(events), ['long', 'pause', 'end']);
  const kept = firsts(events.at(-1).audio);
  // From `before` frames ahead of the speech to its last frame, without the quiet after it.
  assert.equal(kept[0], 20 - DEFAULTS.before);
  assert.equal(kept.at(-1), 20 + DEFAULTS.startFrames + 30 - 1);
  // The pause held the same speech.
  assert.deepEqual(firsts(events[1].audio), kept);
});

test('a click or a cough is not a turn: too few frames to start, or too little speech to keep', () => {
  n = 0;
  const t = new Turns();
  assert.deepEqual(feed(t, [...speech(DEFAULTS.startFrames - 1), ...quiet(10)]), []);
  const events = feed(t, [...speech(DEFAULTS.startFrames), ...quiet(DEFAULTS.stopFrames)]);
  assert.deepEqual(types(events), ['start', 'drop']);
});

test('carrying on after a pause resumes the same turn, and the wait set from its words decides when it ends', () => {
  const t = new Turns();
  let events = feed(t, [...speech(10), ...quiet(DEFAULTS.pauseFrames)]);
  assert.deepEqual(types(events), ['start', 'pause']);
  // Words left hanging: wait longer than the usual quiet.
  t.wait(waitFor('I want to bake bread and'));
  assert.deepEqual(feed(t, quiet(DEFAULTS.stopFrames)), []);
  events = feed(t, [...speech(6), ...quiet(DEFAULTS.pauseFrames)]);
  assert.deepEqual(types(events), ['resume', 'pause']);
  // A question: answered after a short quiet.
  t.wait(waitFor('How do I bake bread?'));
  events = feed(t, quiet(ms(420) - DEFAULTS.pauseFrames));
  assert.deepEqual(types(events), ['end']);
});

test('a wait shorter than the quiet so far ends the turn at the next frame', () => {
  const t = new Turns();
  feed(t, [...speech(10), ...quiet(DEFAULTS.pauseFrames + 6)]);
  t.wait(ms(250));
  assert.deepEqual(types(feed(t, quiet(1))), ['end']);
});

test('over the voice, starting needs clearer speech, and `long` says when it is more than a "yeah"', () => {
  const t = new Turns();
  // The voice's own echo: middling chances, never held at the level needed over it.
  assert.deepEqual(feed(t, Array(60).fill(0.65), true), []);
  assert.deepEqual(feed(t, speech(DEFAULTS.overFrames - 1), true), []);
  t.reset();
  assert.deepEqual(feed(t, speech(DEFAULTS.overFrames), true).map((e) => [e.type, e.over]), [['start', true]]);
  // A "yeah": a pause, with no `long`.
  assert.deepEqual(types(feed(t, [...speech(4), ...quiet(DEFAULTS.stopFrames)])), ['pause', 'end']);
  feed(t, speech(DEFAULTS.overFrames), true);
  assert.deepEqual(types(feed(t, speech(DEFAULTS.longFrames))), ['long']);
});

test('what sounds finished, and how long to wait after it', () => {
  for (const s of ['How do I bake bread?', 'My starter smells of nail polish.', 'Thanks', "What's a good loaf for a beginner"]) assert.ok(finished(s), s);
  for (const s of ['I want to bake bread and', 'I want to bake bread and.', 'So the thing is,', 'It is for my', 'Can you tell me about the', 'Well um', '...', '']) {
    assert.ok(!finished(s), s);
  }
  assert.ok(waitFor('How do I bake bread?') < waitFor('My starter smells.'));
  assert.ok(waitFor('My starter smells.') < waitFor('My starter smells and'));
});

test('listening noises over the reply, and asking it to stop', () => {
  for (const s of ['Mm-hmm.', 'Yeah.', 'Right.', 'Okay, yeah.', 'Uh-huh', 'I see.', 'Hmm', 'mhm', '.', '']) assert.ok(backchannel(s), s);
  for (const s of ['Yeah, but what about rye?', 'Stop.', 'What about rye bread?', 'No']) assert.ok(!backchannel(s), s);
  for (const s of ['Stop.', 'Okay, stop.', 'Wait a second.', 'Hold on.', 'Never mind.', 'Please stop.', 'Shh.']) assert.ok(stopWord(s), s);
  for (const s of ['Stop the dough from sticking?', 'Wait, how long do I knead it?', 'Yeah.']) assert.ok(!stopWord(s), s);
});

test('the echo gate learns how much of the reply leaks back, and lets the user through over it', () => {
  const gate = new EchoGate();
  // The reply's echo at a fifth of its level, with a little noise: never the user, once learnt (and not before either).
  const out = (i) => 0.05 + 0.03 * Math.sin(i / 3);
  const echo = Array.from({ length: 200 }, (_, i) => gate.push(0.2 * out(i) * (1 + 0.2 * Math.sin(i * 7.1)), out(i)));
  assert.equal(echo.filter(Boolean).length, 0);
  assert.ok(Math.abs(gate.share - 0.2) < 0.05);
  // The user talking over it, louder than its echo: through for longer than taking over needs, as it doesn't
  // learn while a turn is on (voice.js).
  const over = Array.from({ length: 3 * DEFAULTS.longFrames }, (_, i) => gate.push(0.2 * out(i) + 0.08, out(i), false));
  assert.ok(over.every(Boolean));
  assert.ok(Math.abs(gate.share - 0.2) < 0.05);
  // Nothing playing: anything is let through.
  assert.equal(gate.push(0.001, 0), true);
});

test('an echo louder than the gate first allows for is learnt within a couple of seconds', () => {
  const gate = new EchoGate();
  // The microphone turned up: the echo three times the reply's level. It gets through at first (too briefly to
  // take over alone, with the detector's chance needed too), then not.
  const results = Array.from({ length: 100 }, () => gate.push(0.15, 0.05));
  assert.ok(results.slice(-50).every((r) => !r));
});
