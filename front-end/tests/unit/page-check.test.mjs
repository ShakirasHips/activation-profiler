// The chat's trying of a page a reply wrote (code/page-check.js): which page is tried, when a page is expected to
// change, and the verdict from what the frame saw.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { expectsChange, guardLoops, movesAlone, pageToCheck, probedPage, verdictOf, wantsChange } from '../../code/page-check.js';

const fence = (lang, code) => `\`\`\`${lang}\n${code}\n\`\`\``;
const still = { drawn: { a: 4, b: 4, c: 4, d: 4, e: 4, f: 4 }, changed: { ab: 0, bc: 0, cd: 0, de: 0, ef: 0 } };

test('the page tried is the reply\'s largest one with HTML; none for a script alone or a block cut off', () => {
  assert.equal(pageToCheck('No code here.'), null);
  assert.equal(pageToCheck(`Like this:\n\n${fence('js', 'console.log(1)')}`), null);
  assert.equal(pageToCheck('Here:\n\n```html\n<p>cut'), null);
  const two = `${fence('html', '<p>a</p>')}\n\nor\n\n${fence('html', '<main><p>a longer page</p></main>')}\n\n${fence('js', 'let n = 0;')}`;
  assert.deepEqual(pageToCheck(two), { html: '<main><p>a longer page</p></main>', css: '', js: 'let n = 0;' });
});

test('a page is expected to change when it has a handler, a listener or a timer', () => {
  assert.equal(expectsChange({ html: '<h1>Card</h1><p>Sam Lee</p>' }), false);
  assert.equal(expectsChange({ html: '<p>a</p>', js: 'const total = [1, 2].length; document.title = String(total);' }), false);
  assert.equal(expectsChange({ html: '<button onclick="add()">Add</button>' }), true);
  assert.equal(expectsChange({ html: '<canvas></canvas><script>requestAnimationFrame(draw)</script>' }), true);
  assert.equal(expectsChange({ html: '<p>a</p>', js: 'b.addEventListener("click", go)' }), true);
  assert.equal(expectsChange({ html: '<p>a</p>', js: 'box.oninput = () => show()' }), true);
  assert.equal(expectsChange({ html: '<p>a</p>', js: 'if (a.one == 2) run()' }), false);
});

test('the verdict: an error, nothing drawn, nothing that changes where something should, never answering', () => {
  const wired = { html: '<button onclick="add()">Add</button>' }, card = { html: '<h1>Card</h1>' };
  assert.deepEqual(verdictOf(wired, ['add is not defined'], still), { works: false, why: 'error: add is not defined', errors: ['add is not defined'] });
  assert.equal(verdictOf(card, [], null).why, 'still busy');
  assert.equal(verdictOf(card, [], { drawn: { a: 0, b: 0 }, changed: {} }).why, 'nothing drawn');
  assert.equal(verdictOf(wired, [], still).why, 'nothing that changes');
  assert.equal(verdictOf(card, [], still).works, true);
  assert.equal(verdictOf(wired, [], { ...still, changed: { ...still.changed, bc: 999 } }).works, true);
  // A canvas whose few pixels flicker isn't a change.
  assert.equal(verdictOf(wired, [], { ...still, changed: { ...still.changed, bc: 4 } }).works, false);
});

test('the probe goes into the page on one line, so the page keeps its lines', () => {
  const page = probedPage({ html: '<!doctype html>\n<html>\n<body>\n<p>a</p>\n</body>\n</html>', js: 'let n = 0;' }, 'check-1');
  assert.match(page.split('\n')[1], /^<html><script>\(function probe\(token\).*"check-1"\)<\/script><script>/);
  assert.equal(page.split('\n')[3], '<p>a</p>');
});

test('a page with no script fails only where the request wanted something that moves or answers and nothing can', () => {
  const card = { html: '<div class="card">Leaves</div>', css: '.card { color: green }', js: '' };
  assert.equal(verdictOf(card, [], still, 'Can I have a form that is all in one HTML file with no extra CSS or JS?').works, true);
  assert.equal(verdictOf(card, [], still, 'Make a webpage with falling leaves that move and spin').why, 'nothing that changes');
  const spins = { ...card, css: '@keyframes spin { to { transform: rotate(1turn) } } .card { animation: spin 2s infinite }' };
  assert.equal(verdictOf(spins, [], still, 'Make a webpage with falling leaves that move and spin').works, true);
  assert.equal(wantsChange('make it blue'), false);
  assert.equal(wantsChange('Add a button to start and stop the flicker'), true);
  assert.equal(movesAlone({ html: '<details><summary>More</summary>text</details>' }), true);
  assert.equal(movesAlone({ html: '<p>hi</p>', css: 'p { color: red }' }), false);
});

test('loops are guarded in their conditions alone: the same lines, the same results, and an endless one thrown out', () => {
  const run = (code, lg = () => false) => new Function('__lg', code)(lg);
  const code = `let n = 0, s = "for (;;) while (x)"; // while (true) {}
    const re = /while\\(/g, t = \`for (\${[1, 2].map((v) => { for (let k = 0; k < 2; k++) n += v; return v; })})\`;
    for (let i = 0; i < 3; i++) n += i;
    while (n < 20) n += 2;
    do n++; while (n < 25)
    for (const v of [1, 2]) n += v;
    for (const k in { a: 1 }) n += 1;
    const o = { for: 1, while: 2 }; n += o.for + o.while;
    let j = 0; for (;;) { if (++j > 3) break; }
    return [n, s, t, String(re), 10 / 2 / 5];`;
  const guarded = guardLoops(code);
  assert.deepEqual(run(guarded), run(code));
  assert.equal(guarded.split('\n').length, code.split('\n').length);
  assert.equal(guarded.match(/__lg\(\)/g).length, 4); // not what is inside the template's ${}, which is left as written
  assert.ok(guarded.includes('"for (;;) while (x)"') && guarded.includes('// while (true) {}') && guarded.includes('/while\\(/g'));
  let turns = 0;
  const stop = () => { if (++turns > 1000) throw new Error('a loop that never ends'); return false; };
  for (const endless of ['while (true) {}', 'for (;;) {}', 'let i = 0; for (; i < 10;) {}', 'do {} while (1)', 'for (let i = 0; i < 5; i++) for (let j = 0; j < 5; i--) ;',
    'function f(n) { if (n) { f(n - 1); f(n - 1); } } f(200);', 'const f = (n) => { if (n) { f(n - 1); f(n - 1); } }; f(200);', 'const o = { go: function* (n = [1].map((v) => { return v; })) { yield* o.go(); } }; [...o.go()];']) {
    turns = 0;
    assert.throws(() => run(guardLoops(endless), stop), /never ends/, endless);
  }
  assert.equal(guardLoops('while (a(b'), 'while (a(b');
  assert.equal(guardLoops('const sq = (x) => x * x, o = (x) => ({ x }); function a(b = () => 1) {\n  return b;\n}'),
    'const sq = (x) => x * x, o = (x) => ({ x }); function a(b = () => 1) {__lg();\n  return b;\n}');
  const page = decodeURIComponent(probedPage({ html: '<p>x</p><script>while (go()) step();</script><script type="application/json">{"while (x)": 1}</script>', css: '', js: 'for (;;) {}' }, 't'));
  assert.ok(page.includes('while (__lg()||(go())) step();') && page.includes('{"while (x)": 1}') && page.includes('for (;__lg()||(true);) {}'));
});

test('a script alone is run where it is a browser\'s: not with a page, not cut off, not Node\'s', async () => {
  const { scriptToCheck } = await import('../../code/page-check.js');
  assert.equal(scriptToCheck(`Here:\n\n${fence('js', 'class A {}\nconsole.log(new A())')}`), 'class A {}\nconsole.log(new A())');
  assert.equal(scriptToCheck(`${fence('html', '<p>a</p>')}\n${fence('js', 'let n = 0;')}`), null);
  assert.equal(scriptToCheck('```js\nlet n ='), null);
  // Node's: run with stand-ins (node-shim.js).
  assert.match(scriptToCheck(fence('js', "const fs = require('fs');")), /^\(async \(\) => \{[\s\S]*const fs = require\('fs'\);[\s\S]*__runTests\(\);\n\}\)\(\);$/);
  assert.equal(scriptToCheck(fence('js', "if (typeof module !== 'undefined' && module.exports) module.exports = {};")), "if (typeof module !== 'undefined' && module.exports) module.exports = {};");
  assert.equal(scriptToCheck('No code.'), null);
});

test('a printed line that is JavaScript\'s own complaint is a slip, in each browser\'s words', async () => {
  const { slipOf } = await import('../../code/page-check.js');
  for (const l of ['error: Error: can\'t access property "includes", this.PRIORITY_LEVELS is undefined', 'error: TypeError: x.map is not a function', 'Error: Cannot read properties of undefined (reading \'title\')',
    'error: Error: this.tasks is undefined', 'error: undefined is not an object (evaluating \'a.b\')', "error: Can't find variable: foo", "error: invalid assignment to const 'x'"]) assert.equal(slipOf(['It started', l]), l, l);
  for (const l of ['Error: Title cannot be empty.', 'error: Task with ID 12 not found.', 'The due date is undefined', 'Error: A task with this title already exists.']) assert.equal(slipOf([l]), null, l);
});
