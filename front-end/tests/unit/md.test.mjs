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

test("a code block keeps its fence's language, and HTML, CSS and JavaScript are coloured", () => {
  assert.equal(html('```html\n<p>x</p>\n```'),
    '<pre data-lang="html"><code><span class="t-k">&lt;p</span><span class="t-k">&gt;</span>x<span class="t-k">&lt;/p</span><span class="t-k">&gt;</span></code></pre>');
  assert.equal(html('``` js\nlet a = 1\n```'), '<pre data-lang="js"><code><span class="t-k">let</span> a = <span class="t-n">1</span></code></pre>');
  assert.equal(html('```css\na { color: red }\n```'), '<pre data-lang="css"><code>a { <span class="t-a">color</span>: red }</code></pre>');
  // Other languages, and untagged code that isn't plainly HTML, stay plain.
  assert.equal(html('```python\nif x < 1: print("a")\n```'), '<pre data-lang="python"><code>if x &lt; 1: print(&quot;a&quot;)</code></pre>');
  assert.equal(html('```\nlet a = 1 < 2;\n```'), '<pre><code>let a = 1 &lt; 2;</code></pre>');
  // Untagged HTML is coloured as HTML; the text is the same either way.
  const plain = (h) => h.replace(/<[^>]*>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
  const src = '<div class="a">"hi" & bye</div>';
  assert.match(html(`\`\`\`\n${src}\n\`\`\``), /t-k/);
  assert.equal(plain(html(`\`\`\`\n${src}\n\`\`\``)), src);
});

test('a half-written marker is held back while the reply is written', () => {
  assert.equal(html('text *', { partial: true }), '<p>text <span class="ghost" aria-hidden="true">*</span></p>');
  assert.equal(html('go **bo', { partial: true }), '<p>go <strong>bo</strong></p>');
});

test('the rest of the word is laid out invisibly', () => {
  assert.equal(render('word', { ghost: 'ing' }).join(''), '<p>word<span class="ghost" aria-hidden="true">ing</span></p>');
});
