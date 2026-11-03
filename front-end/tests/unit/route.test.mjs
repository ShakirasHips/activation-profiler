import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseModel, routeRequest } from '../../chat/chat-route.js';

const model = parseModel(readFileSync(new URL('../../embedder/model.bin', import.meta.url)).buffer);
const router = { embedder: 'embedder-test.bin', decay: 0.5 };
const norm = (v) => Math.hypot(...v);
const cos = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0) / (norm(a) * norm(b));

test('one question: a unit vector of 256 numbers, and no latest-turn vector', () => {
  const r = routeRequest(model, router, ['My landlord kept my deposit. Can he do that?']);
  assert.equal(r.embedder, 'embedder-test.bin');
  assert.equal(r.context.length, 256);
  assert.ok(Math.abs(norm(r.context) - 1) < 1e-3);
  assert.equal(r.last, null);
  // Five decimals at most, to keep the request small.
  assert.ok(r.context.every((x) => Math.abs(x * 1e5 - Math.round(x * 1e5)) < 1e-6));
});

test('a follow-up carries the earlier question, and its own vector is the latest turn alone', () => {
  const turns = ['Should I put my bonus into my 401k?', 'what about the tax if I take it out early'];
  const r = routeRequest(model, router, turns);
  const alone = routeRequest(model, router, [turns[1]]).context;
  assert.ok(cos(r.last, alone) > 0.9999);
  assert.ok(cos(r.context, routeRequest(model, router, [turns[0]]).context) > cos(alone, routeRequest(model, router, [turns[0]]).context));
});

test('related questions are closer than unrelated ones', () => {
  const v = (q) => routeRequest(model, router, [q]).context;
  const bread = v('How do I stop my sourdough being so dense?');
  assert.ok(cos(bread, v('Why is my bread not rising?')) > cos(bread, v('Can my landlord keep my deposit?')));
});

test("pasted code goes to the web package of its language, whatever its names are about, and prose or another language's code to none", async () => {
  const { pastedCode } = await import('../../chat/chat-route.js');
  for (const t of ['why is this wrong? let total = price + price * tax / 100 * qty', "if (dogAge == '3') works but if (dogAge === '3') doesn't, why",
    'my mortgage calculator does monthly = principal * rate / 1 - Math.pow(1 + rate, -months) and the number is way off',
    'const avg = scores.reduce((a, b) => a + b) / scores.length gives a weird string', 'What does this log?\n\n```js\nfor (var i = 0; i < 3; i++) {}\n```',
    'Why doesn\'t this work?\n\n```html\n<button id="btn">Clicked 0 times</button>\n<script>\n  let count = 0;\n</script>\n```'])
    assert.equal(pastedCode(t), 'js', t);
  assert.equal(pastedCode('why is my recipe card not centered\n.card { margin: 0 auto; width: 300px; }'), 'css');
  assert.equal(pastedCode('my menu page shows <ul><li>Soup</li></ul> in a row, why'), 'html');
  for (const t of ['Should I put my bonus into my 401k?', 'let x = 5, what is 2x + 3?', 'I saved it as document.pdf', '===== notes =====',
    'is good => bad always true in logic', 'def total(price, tax):\n    return price * tax', 'print(price * tax) gives the wrong number',
    'public static void main(String[] args) {', 'How do I reverse a list in Python?', ''])
    assert.equal(pastedCode(t), null, t);
});
