import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ChatGpu } from '../../chat/chat-gpu.js';

globalThis.GPUMapMode ??= { READ: 1 };

// A staging buffer holding [1, 2, 3, 4] whose map is answered by `answer` (given the map's resolve and reject).
const staging = (answer) => ({
  mapAsync: () => new Promise(answer),
  getMappedRange: () => new Float32Array([1, 2, 3, 4]).buffer,
  unmap() {},
});

test('a map the browser answers only when it polls is answered on an empty submit, not its 100 ms timer', async () => {
  // As Firefox (bug 1870699): the GPU is done after 5 ms, and the map is answered on the next poll, which a submit
  // makes (or the timer, 100 ms on).
  const ready = performance.now() + 5, submits = [];
  let answer = null;
  const device = { queue: { submit: (buffers) => {
    submits.push(buffers.length);
    if (answer && performance.now() >= ready) answer();
  } } };
  // (The timer stands a second off here: a loaded CI machine took 70 to 78 ms to the answer, 2026-12-17.)
  const timer = setTimeout(() => answer?.(), 1000);
  const t = performance.now();
  const got = await ChatGpu.prototype.read.call({ device, nudge: true, staging: staging((r) => (answer = r)) }, 16);
  clearTimeout(timer);
  const ms = performance.now() - t;
  assert.deepEqual([...got], [1, 2, 3, 4]);
  assert.ok(ms < 500, `took ${ms.toFixed(1)} ms`);
  assert.ok(submits.length >= 1 && submits.every((n) => n === 0), `submits: ${submits}`);
});

test('where the device answers by itself nothing is submitted while a map waits', async () => {
  const submits = [];
  const device = { queue: { submit: (b) => submits.push(b) } };
  const got = await ChatGpu.prototype.read.call({ device, nudge: false, staging: staging((r) => setTimeout(r, 3)) }, 16);
  assert.deepEqual([...got], [1, 2, 3, 4]);
  assert.equal(submits.length, 0);
});

test('a map that fails ends the wait with its error', async () => {
  const device = { queue: { submit() {} } };
  const failing = staging((_, reject) => setTimeout(() => reject(new Error('device lost')), 3));
  await assert.rejects(ChatGpu.prototype.read.call({ device, nudge: true, staging: failing }, 16), /device lost/);
});

test('a device whose empty submit takes a poll to be done is found; one that answers at once is not', async () => {
  const slow = { queue: { submit() {}, onSubmittedWorkDone: () => new Promise((r) => setTimeout(r, 30)) } };
  const fast = { queue: { submit() {}, onSubmittedWorkDone: () => Promise.resolve() } };
  assert.equal(await ChatGpu.pollsSlowly(slow), true);
  assert.equal(await ChatGpu.pollsSlowly(fast), false);
});
