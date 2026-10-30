import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULTS, FRAME, Turns } from '../../chat/voice-turns.js';

// Frames whose first sample is their number, so the audio given back shows which frames it holds.
let n = 0;
const frame = () => Float32Array.from({ length: FRAME }, (_, i) => (i ? 0 : n++));

function feed(turns, chances, speaking = false) {
  const events = [];
  for (const c of chances) {
    const e = turns.push(c, frame(), speaking);
    if (e) events.push(e);
  }
  return events;
}
const quiet = (k) => Array(k).fill(0.01);
const speech = (k) => Array(k).fill(0.95);
const firsts = (audio) => Array.from({ length: audio.length / FRAME }, (_, i) => audio[i * FRAME]);

test('speech starts a turn after a few frames and ends it after the quiet, with a little audio from before', () => {
  n = 0;
  const t = new Turns();
  assert.deepEqual(feed(t, quiet(20)), []);
  assert.deepEqual(feed(t, speech(DEFAULTS.startFrames)).map((e) => e.type), ['start']);
  const events = feed(t, [...speech(30), ...quiet(DEFAULTS.stopFrames)]);
  assert.equal(events.length, 1);
  assert.equal(events[0].type, 'end');
  const kept = firsts(events[0].audio);
  // From `before` frames ahead of the speech to its last frame, without the quiet after it.
  assert.equal(kept[0], 20 - DEFAULTS.before);
  assert.equal(kept.at(-1), 20 + DEFAULTS.startFrames + 30 - 1);
});

test('a click or a cough is not a turn: too few frames to start, or too little speech to keep', () => {
  n = 0;
  const t = new Turns();
  assert.deepEqual(feed(t, [...speech(DEFAULTS.startFrames - 1), ...quiet(10)]), []);
  const events = feed(t, [...speech(DEFAULTS.startFrames), ...quiet(DEFAULTS.stopFrames)]);
  assert.deepEqual(events.map((e) => e.type), ['start', 'drop']);
});

test('a short pause inside a sentence does not end the turn', () => {
  const t = new Turns();
  const events = feed(t, [...speech(10), ...quiet(DEFAULTS.stopFrames - 2), ...speech(10), ...quiet(DEFAULTS.stopFrames)]);
  assert.deepEqual(events.map((e) => e.type), ['start', 'end']);
});

test('while the reply is spoken, only clear, held speech interrupts it', () => {
  const t = new Turns();
  // The voice's own echo: middling chances, never held at the interrupt level.
  assert.deepEqual(feed(t, Array(60).fill(0.7), true), []);
  assert.deepEqual(feed(t, speech(DEFAULTS.interruptFrames - 1), true), []);
  t.reset();
  assert.deepEqual(feed(t, speech(DEFAULTS.interruptFrames), true).map((e) => e.type), ['interrupt']);
});
