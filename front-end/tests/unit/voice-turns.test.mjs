import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULTS, EchoGate, FRAME, Turns } from '../../chat/voice-turns.js';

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

test('the echo gate learns how much of the reply leaks back, and lets the user through over it', () => {
  const gate = new EchoGate();
  // The reply's echo at a fifth of its level, with a little noise: never the user, once learnt (and not before either).
  const out = (i) => 0.05 + 0.03 * Math.sin(i / 3);
  const echo = Array.from({ length: 200 }, (_, i) => gate.push(0.2 * out(i) * (1 + 0.2 * Math.sin(i * 7.1)), out(i)));
  assert.equal(echo.filter(Boolean).length, 0);
  assert.ok(Math.abs(gate.share - 0.2) < 0.05);
  // The user talking over it, louder than its echo: through for longer than an interruption needs.
  const over = Array.from({ length: 2 * DEFAULTS.interruptFrames }, (_, i) => gate.push(0.2 * out(i) + 0.08, out(i)));
  assert.ok(over.every(Boolean));
  // Nothing playing: anything is let through.
  assert.equal(gate.push(0.001, 0), true);
});

test('an echo louder than the gate first allows for is learnt within a couple of seconds', () => {
  const gate = new EchoGate();
  // The microphone turned up: the echo three times the reply's level. It gets through at first (too briefly to
  // interrupt alone, with the detector's chance needed too), then not.
  const results = Array.from({ length: 100 }, () => gate.push(0.15, 0.05));
  assert.ok(results.slice(-50).every((r) => !r));
});
