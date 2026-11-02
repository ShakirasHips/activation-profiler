import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ChatSession } from '../../chat/chat-model.js';

// A stand-in model whose next token is set by the last one it read (`next`; [likeliest, next likeliest] for two),
// with Qwen's <think> (100) and </think> (101): a reply that thinks starts after an open <think>, one that doesn't
// after an empty thinking block (here 8).
const WORDS = { 3: 'think', 4: ' more', 5: '\n\n', 6: 'Answer', 7: '.', 11: ' Time', 12: ' up', 100: '<think>', 101: '</think>' };
function stub(next) {
  const vocab = 102;
  return {
    thinks: true,
    context: 4096,
    vocab,
    chat: { think: [100, 101], stop: [2], im_end: 2 },
    breakers: new Uint8Array(vocab),
    prompt: (chat, { thinking = false } = {}) => [1, thinking ? 9 : 8],
    encode: (t) => (t === '\n\n' ? [5] : t.includes('limited time') ? [11, 12] : []),
    decode: (ids) => ids.map((t) => WORDS[t] ?? '').join(''),
    newSeq: () => ({ len: 0, saved: [], lora: null }),
    setLora: (s, l) => (s.lora = l),
    rewind: (s, n) => (s.len = Math.min(n, s.len)),
    checkpoint: () => {},
    freeSeq: () => {},
    forward(s, tokens) {
      s.len += tokens.length;
      const l = new Float32Array(vocab).fill(-10);
      [next[tokens.at(-1)] ?? 2].flat().forEach((t, k) => (l[t] = 10 - 5 * k));
      return l;
    },
  };
}
const base = [{ key: 'base', lora: null, weight: 1 }];

test('a reply that thinks gives its thoughts apart, and the answer without the blank line after </think>', async () => {
  const m = stub({ 9: 3, 3: 4, 4: 101, 101: 5, 5: 6, 6: 7, 7: 2 });
  const thoughts = [], texts = [];
  const reply = await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true, onThinking: (t) => thoughts.push(t), onText: (t) => texts.push(t) });
  assert.equal(reply, 'Answer.');
  assert.equal(thoughts.at(-1), 'think more');
  assert.deepEqual(texts, ['Answer', 'Answer.'], 'the answer is shown only once it starts');
});

test('a reply that ends inside its thinking gets </think> written for it, and answers', async () => {
  // It ends (2) after "think more" without closing its thinking, as packages did with Think on: they are trained on
  // answers after an empty thinking block, so they wrote the answer as thoughts and ended. Until 2026-11-02 the
  // answer was empty and the page said "(no reply)".
  const m = stub({ 9: 3, 3: 4, 4: 2, 5: 6, 6: 7, 7: 2 });
  const thoughts = [];
  const reply = await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true, onThinking: (t) => thoughts.push(t) });
  assert.equal(thoughts.at(-1), 'think more');
  assert.equal(reply, 'Answer.');
});

test('the answer after thinking can\'t be empty: it ends only once it has a word', async () => {
  // After </think> and the blank line it would end at once (2), with "Answer" next likeliest.
  const m = stub({ 9: 3, 3: 101, 5: [2, 6], 6: 7, 7: 2 });
  assert.equal(await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true }), 'Answer.');
  // Sampled, too.
  assert.equal(await new ChatSession(m).reply(['q'], base, { temperature: 0.7, maxTokens: 50, thinking: true, rand: () => 0.5 }), 'Answer.');
});

test('thinking past its budget is closed for it, and the answer follows', async () => {
  // Left alone it would think for ever (3 after 3).
  const m = stub({ 9: 3, 3: 3, 12: 3, 5: 6, 6: 7, 7: 2 });
  const thoughts = [];
  const reply = await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true, thinkTokens: 4, onThinking: (t) => thoughts.push(t) });
  assert.equal(thoughts.at(-1), 'thinkthinkthinkthink Time up', 'its closing words end the thinking');
  assert.equal(reply, 'Answer.');
});

test('thinking in a nearly full context is cut short so the answer still comes, and never runs past the context', async () => {
  // It would think for ever (3 after 3); the context holds 30 positions, the prompt takes 2 and the closing 4, so
  // thinking gets 12 of the 24 left and the answer the rest. Until 2026-11-02 thinking took them all: no answer.
  const m = stub({ 9: 3, 3: 3, 12: 3, 5: 6, 6: 7, 7: 2 });
  m.context = 30;
  const forward = m.forward;
  m.forward = (s, tokens) => {
    assert.ok(s.len + tokens.length <= m.context, `position ${s.len + tokens.length} is past the context`);
    return forward(s, tokens);
  };
  const thoughts = [];
  const reply = await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true, onThinking: (t) => thoughts.push(t) });
  assert.equal(reply, 'Answer.');
  assert.equal(thoughts.at(-1), 'think'.repeat(12) + ' Time up');
  // An answer that never ends stops at the context's last position instead of running past it.
  const long = stub({ 9: 3, 3: 3, 12: 3, 5: 6, 6: 6 });
  long.context = 30;
  long.forward = (s, tokens) => {
    assert.ok(s.len + tokens.length <= long.context, `position ${s.len + tokens.length} is past the context`);
    return stub({ 9: 3, 3: 3, 12: 3, 5: 6, 6: 6 }).forward(s, tokens);
  };
  const r = await new ChatSession(long).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true });
  assert.ok(r.startsWith('Answer') && r.length > 'Answer'.length, 'the answer gets the room left');
});

test('without thinking, the reply is what it wrote, as before', async () => {
  const m = stub({ 8: 6, 6: 7, 7: 2 });
  const thoughts = [];
  const reply = await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, onThinking: (t) => thoughts.push(t) });
  assert.equal(reply, 'Answer.');
  assert.equal(thoughts.length, 0);
});

test('a model that can\'t think answers straight away when asked to', async () => {
  const m = { ...stub({ 8: 6, 6: 7, 7: 2 }), thinks: false };
  assert.equal(await new ChatSession(m).reply(['q'], base, { temperature: 0, maxTokens: 50, thinking: true }), 'Answer.');
});
