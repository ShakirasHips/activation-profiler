import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ChatModel } from '../../chat/chat-model.js';
import { Tokenizer } from '../../guesser/guesser.js';

// A hybrid model's (Qwen3.5) saved DeltaNet states, with a stand-in for the WebAssembly module.
function fake() {
  const calls = [];
  const model = { hybrid: true, wasm: { seq_save: (p, slot) => calls.push(['save', slot]), seq_load: (p, slot) => calls.push(['load', slot]), seq_clear: () => calls.push(['clear']) } };
  return { model, calls, s: { ptr: 1, len: 0, saved: [] } };
}
const checkpoint = (m, s) => ChatModel.prototype.checkpoint.call(m, s);
const rewind = (m, s, n) => ChatModel.prototype.rewind.call(m, s, n);

test('states are saved where prompt text starts, three at most, dropping the one closest before another', () => {
  const { model, calls, s } = fake();
  checkpoint(model, s);
  assert.equal(s.saved.length, 0, 'position 0 needs no saved state');
  for (const at of [10, 50, 52]) {
    s.len = at;
    checkpoint(model, s);
  }
  checkpoint(model, s);
  assert.deepEqual(s.saved.map((x) => x.at), [10, 50, 52], 'the same position is saved once');
  s.len = 54;
  checkpoint(model, s);
  // 50 is 2 before 52, as 52 is before 54; the first of those goes, and its slot is reused.
  assert.deepEqual(s.saved.map((x) => [x.at, x.slot]), [[10, 0], [52, 2], [54, 1]]);
  assert.deepEqual(calls.at(-1), ['save', 1]);
});

test('going back loads the latest state at or before the position, and forgets those after it', () => {
  const { model, calls, s } = fake();
  for (const at of [10, 30, 60]) {
    s.len = at;
    checkpoint(model, s);
  }
  s.len = 80;
  assert.equal(rewind(model, s, 80), 80, 'no going back: nothing loaded');
  assert.equal(calls.filter(([c]) => c !== 'save').length, 0);
  assert.equal(rewind(model, s, 45), 30);
  assert.deepEqual(calls.at(-1), ['load', 1]);
  assert.deepEqual(s.saved.map((x) => x.at), [10, 30]);
  assert.equal(s.len, 30);
  assert.equal(rewind(model, s, 5), 0);
  assert.deepEqual(calls.at(-1), ['clear']);
  assert.deepEqual(s.saved, []);
});

test('a model without DeltaNet layers just moves the position', () => {
  const s = { len: 40, saved: [] };
  assert.equal(rewind({ hybrid: false }, s, 12), 12);
  assert.equal(s.len, 12);
  assert.equal(rewind({ hybrid: false }, s, 99), 12, 'never forward');
});

// A byte-level BPE with ids past 16 bits (Qwen's vocabulary has 248,070), its split pattern and NFC.
test('a tokenizer with 32-bit ids, its own split pattern and NFC', () => {
  const byteIds = Uint32Array.from({ length: 256 }, (_, b) => 70000 + b);
  const id = (c) => 70000 + c.charCodeAt(0);
  // "a"+"b" → 80000, then 80000+"c" → 80001.
  const merges = Uint32Array.of(id('a'), id('b'), 80000, 80000, id('c'), 80001);
  const vocab = 80002;
  const teacherIds = Uint32Array.from({ length: vocab }, (_, i) => i);
  const blobs = { 'tok.byte_ids': byteIds, 'tok.merges': merges, 'tok.teacher_ids': teacherIds };
  const qwen = new Tokenizer(blobs, vocab, { pattern: String.raw`'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, normalize: 'NFC', split_digits: false });
  assert.deepEqual(qwen.teacherIds('abc'), [80001]);
  assert.deepEqual(qwen.teacherIds('ba'), [id('b'), id('a')]);
  // "'M" is a piece of its own whatever its case, and "-ab" keeps its leading symbol.
  assert.deepEqual(qwen.teacherIds("I'M"), [id('I'), id("'"), id('M')]);
  assert.deepEqual(qwen.teacherIds('-ab'), [id('-'), 80000]);
  // e + a combining acute is é (c3 a9 in UTF-8) once normalised.
  assert.deepEqual(qwen.teacherIds('e\u0301'), [70000 + 0xc3, 70000 + 0xa9]);
  assert.deepEqual(qwen.studentIds('ab'), [80000], 'student ids are 32-bit too');
});
