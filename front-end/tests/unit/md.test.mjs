import { test } from 'node:test';
import assert from 'node:assert/strict';
import { render } from '../../chat/md.js';

const html = (src, opts) => render(src, opts).join('').replace(/<span class="ghost" aria-hidden="true"><\/span>/g, '');

test('escapes HTML in the reply', () => {
  assert.equal(html('<script>alert(1)</script> & "x"'), '<p>&lt;script&gt;alert(1)&lt;/script&gt; &amp; &quot;x&quot;</p>');
});

test('bold, italics and inline code', () => {
  assert.equal(html('a **b** *c* `d <e>`'), '<p>a <strong>b</strong> <em>c</em> <code>d &lt;e&gt;</code></p>');
});

test('lists, headings and code blocks are one block each', () => {
  assert.deepEqual(render('# Title\n\nSome text\n\n1. one\n2. two\n\n- x\n  - y\n\n```\nlet a = 1 < 2;\n```').length, 5);
  assert.equal(html('1. one\n2. two'), '<ol><li>one</li><li>two</li></ol>');
  assert.equal(html('```\nlet a = 1 < 2;\n```'), '<pre><code>let a = 1 &lt; 2;</code></pre>');
  assert.equal(html('# Head'), '<p class="h">Head</p>');
});

test('a half-written marker is held back while the reply is written', () => {
  assert.equal(html('text *', { partial: true }), '<p>text <span class="ghost" aria-hidden="true">*</span></p>');
  assert.equal(html('go **bo', { partial: true }), '<p>go <strong>bo</strong></p>');
});

test('the rest of the word is laid out invisibly', () => {
  assert.equal(render('word', { ghost: 'ing' }).join(''), '<p>word<span class="ghost" aria-hidden="true">ing</span></p>');
});
