import { test } from 'node:test';
import assert from 'node:assert/strict';
import { groupsOf, handOver, highlight, joinNames, kindOf, pageOf, takeOver } from '../../code/web-code.js';

test("a block's kind comes from its fence's language, or an untagged block that is plainly HTML", () => {
  assert.equal(kindOf('html', 'x'), 'html');
  assert.equal(kindOf('CSS', 'x'), 'css');
  assert.equal(kindOf('javascript', 'x'), 'js');
  assert.equal(kindOf('python', '<p>x</p>'), null);
  assert.equal(kindOf('', '<div class="a">hi</div>'), 'html');
  assert.equal(kindOf(undefined, '<!DOCTYPE html>\n<html></html>'), 'html');
  assert.equal(kindOf('', 'x < y && y > z'), null);
  assert.equal(kindOf('', 'print("hello")'), null);
});

test('each HTML block starts a page, with the CSS and JS after it; CSS or JS before the first goes with that', () => {
  const b = (lang, code) => ({ lang, code });
  // index.html, style.css and script.js: one page, its Run under the script.
  assert.deepEqual(groupsOf([b('html', '<p>a</p>\n'), b('css', 'p{}'), b('js', 'f()')]),
    [{ parts: { html: '<p>a</p>', css: 'p{}', js: 'f()' }, last: 2 }]);
  // Three versions of a page: three pages.
  const three = groupsOf([b('html', '<p>1</p>'), b('', 'Option 2:'), b('html', '<p>2</p>'), b('js', 'g()'), b('html', '<p>3</p>')]);
  assert.deepEqual(three.map((g) => g.last), [0, 3, 4]);
  assert.deepEqual(three[1].parts, { html: '<p>2</p>', css: '', js: 'g()' });
  assert.deepEqual(groupsOf([b('css', 'p{}'), b('html', '<p>a</p>'), b('sh', 'ls')]), [{ parts: { html: '<p>a</p>', css: 'p{}', js: '' }, last: 1 }]);
  assert.deepEqual(groupsOf([b('js', 'a()'), b('js', 'b()')]), [{ parts: { html: '', css: '', js: 'a()\n\nb()' }, last: 1 }]);
  assert.deepEqual(groupsOf([b('python', 'print(1)')]), []);
});

test("a DOM method's name split at a token boundary is joined back, in HTML and JS but not CSS", () => {
  assert.equal(joinNames('document.getElement ById("c"); el.querySelector All("p")'), 'document.getElementById("c"); el.querySelectorAll("p")');
  assert.equal(joinNames('const getElementById = 1;'), 'const getElementById = 1;');
  const [g] = groupsOf([
    { lang: 'html', code: '<canvas id="c"></canvas><script>document.getElement ById("c")</script>' },
    { lang: 'js', code: 'document.querySelector All("p")' },
    { lang: 'css', code: '.getElement ById { color: red }' },
  ]);
  assert.match(g.parts.html, /getElementById/);
  assert.equal(g.parts.js, 'document.querySelectorAll("p")');
  assert.match(g.parts.css, /getElement ById/);
});

test('the code goes to the code page in storage under an id from the code, the last 20 kept', () => {
  const m = new Map();
  const store = { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
  const parts = { html: '<p>é</p>', css: '', js: '' };
  const id = handOver(store, parts);
  assert.match(id, /^[0-9a-z]+$/);
  assert.deepEqual(takeOver(store, id), { original: parts, edited: parts });
  // Edited, then handed over again (Run on the same reply): the edits stay.
  store.setItem(`code-${id}`, JSON.stringify({ original: parts, edited: { ...parts, css: 'p{}' } }));
  assert.equal(handOver(store, parts), id);
  assert.equal(takeOver(store, id).edited.css, 'p{}');
  for (let i = 0; i < 25; i++) handOver(store, { html: `<p>${i}</p>`, css: '', js: '' });
  assert.equal(JSON.parse(store.getItem('code-list')).length, 20);
  assert.equal(takeOver(store, id), null);
  assert.equal(takeOver(store, 'nothing'), null);
});

const PAGE = '<!DOCTYPE html>\n<html>\n<head>\n<link rel="stylesheet" href="style.css">\n<link rel="stylesheet" href="https://cdn.example/x.css">\n</head>\n<body>\n<h1>Hi</h1>\n<script src="script.js"></script>\n<script src="//cdn.example/y.js"></script>\n</body>\n</html>';

// The text of the page's scripts loaded from data: addresses, in order.
const dataScripts = (doc) => [...doc.matchAll(/src="data:text\/javascript;charset=utf-8,([^"]*)"/g)].map((m) => decodeURIComponent(m[1]));

test("a whole page keeps its lines; its own stylesheet and script give way to the CSS and JS", () => {
  const { doc, jsLine } = pageOf({ html: PAGE, css: 'h1 {\n  color: red;\n}', js: 'console.log(1);\nboom();' }, { bridge: false });
  const lines = doc.split('\n');
  assert.equal(lines[7], '<h1>Hi</h1>');
  assert.ok(!doc.includes('style.css') && !/src="script\.js"/.test(doc));
  assert.ok(doc.includes('https://cdn.example/x.css') && doc.includes('//cdn.example/y.js'));
  assert.ok(lines[2].startsWith('<head><style>h1 {   color: red; }</style>'));
  assert.equal(lines[jsLine - 1], 'console.log(1);');
  assert.equal(lines[jsLine], 'boom();');
  assert.ok(doc.indexOf('boom();') < doc.lastIndexOf('</body>'));
  // Run (with the bridge), the JS comes from a data: address, its lines still the page's, and the page's lines kept.
  const run = pageOf({ html: PAGE, css: 'h1 {\n  color: red;\n}', js: 'console.log(1);\nboom();' });
  assert.ok(run.doc.split('\n')[2].startsWith('<head><script>'));
  assert.equal(run.jsLine, jsLine);
  assert.equal(run.doc.split('\n').length, lines.length);
  assert.equal(run.doc.split('\n')[7], '<h1>Hi</h1>');
  const js = dataScripts(run.doc)[0].split('\n');
  assert.equal(js[jsLine - 1], 'console.log(1);');
  assert.equal(js[jsLine], 'boom();');
  assert.ok(run.doc.lastIndexOf('data:') < run.doc.lastIndexOf('</body>'));
});

test("run, a page's own classic scripts come from data: addresses (Safari tells their errors), each line where it was", () => {
  const html = '<!doctype html>\n<html><body>\n<p>a</p>\n<script defer>\nlet n = 0;\nadd();\n</script>\n<p>b</p>\n'
    + '<script type="module">\nimport x from "./x.js";\n</script>\n<script type="text/template"><b>t</b></script>\n<script async src="https://cdn.example/z.js"></script>\n</body></html>';
  const { doc } = pageOf({ html });
  const lines = doc.split('\n');
  assert.equal(lines.length, html.split('\n').length);
  assert.equal(lines[7], '<p>b</p>');
  const [s] = dataScripts(doc);
  assert.equal(dataScripts(doc).length, 1);
  // Its text where it was in the page: `add();` on line 6.
  assert.equal(s.split('\n')[5], 'add();');
  assert.ok(!/<script defer/.test(doc));
  assert.ok(doc.includes('<script type="module">\nimport x') && doc.includes('<script type="text/template"><b>t</b></script>'));
  assert.ok(doc.includes('<script async src="https://cdn.example/z.js">'));
  // Saved as a file, the page is as written.
  assert.ok(pageOf({ html }, { bridge: false }).doc.includes('<script defer>\nlet n = 0;'));
});

test('a piece of a page is wrapped on one line; a script that names </script> or imports still runs', () => {
  const { doc, jsLine } = pageOf({ html: '<p>x</p>\n<p>y</p>', js: 'import { a } from "https://cdn.example/a.js";\nconst s = "</script>";' });
  assert.equal(doc.split('\n')[0].slice(-8), '<p>x</p>');
  assert.ok(doc.includes('<script type="module">\nimport'));
  assert.ok(doc.includes('const s = "<\\/script>";'));
  assert.equal(doc.split('\n')[jsLine - 1], 'import { a } from "https://cdn.example/a.js";');
});

test('saved as a file, the page has no console messages to this one', () => {
  assert.ok(pageOf({ html: '<p>x</p>' }).doc.includes('postMessage'));
  assert.ok(!pageOf({ html: '<p>x</p>' }, { bridge: false }).doc.includes('postMessage'));
  assert.equal(pageOf({ html: '<p>x</p>' }).jsLine, 0);
});

const text = (h) => h.replace(/<[^>]*>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&');

test('colouring changes no text, only wraps it', () => {
  const samples = {
    html: '<!-- c --><a href="x" data-y=\'1\'>a & b</a>\n<style>p { color: #fff; }</style><script>if (a < 2) x = "</a>"; // done\n</script><div class="unclosed',
    css: '@media (max-width: 600px) {\n  a:hover { margin: -1px 2em; content: "}" }\n}\n/* end',
    js: 'const x = 0x1F + 2.5e3; // hi\nlet s = `a${b}` + \'c\\\'d\' + "e";\n/* open',
  };
  for (const [kind, src] of Object.entries(samples)) assert.equal(text(highlight(src, kind)), src, kind);
  assert.equal(highlight('<b>', 'html'), '<span class="t-k">&lt;b</span><span class="t-k">&gt;</span>');
  assert.equal(highlight('return 1', 'js'), '<span class="t-k">return</span> <span class="t-n">1</span>');
  assert.equal(highlight('a { color: red }', 'css'), 'a { <span class="t-a">color</span>: red }');
});
