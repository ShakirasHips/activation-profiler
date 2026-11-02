// A small, safe Markdown renderer for the model's replies: paragraphs and line breaks, headings, numbered and
// bulleted lists (nested by indent), code blocks (with their language; HTML, CSS and JavaScript coloured), inline
// code, bold and italics. The text is escaped first and nothing else becomes HTML. A reply is rendered as a list of blocks, each one element's HTML, so
// the page only rebuilds the blocks that changed while it is written.
//
// While a reply is still being written (`partial`), a half-written marker at the end (a lone *, a list number
// with nothing after it yet, the start of a code fence) is held back, so it never shows for a frame as a stray
// character; an unclosed ** or ` runs to the end. `ghost` is text laid out after the end in invisible type (the
// rest of the word being revealed), so a word lands on the line it will end up on.

import { highlight, kindOf } from '../code/web-code.js';

const MARK = '';
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const ITEM = /^([ \t]*)(\d+[.)]|[-*+])[ \t]+(.*)$/;
const FENCE = /^[ \t]*```/;
const HEADING = /^[ \t]*#{1,6}[ \t]+(.*)$/;
const indentOf = (s) => s.replace(/\t/g, '    ').length;

function inline(s) {
  const codes = [];
  // Code spans first (an unclosed one runs to the end), kept out of the other rules.
  s = s.replace(/`([^`\n]*)(`|$)/g, (_, c) => `${codes.push(c) - 1}`);
  s = esc(s)
    .replace(/\*\*(?=\S)([^*]*?\S)\*\*/g, '<strong>$1</strong>')
    .replace(/__(?=\S)([^_]*?\S)__/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?![\w])/g, '$1<em>$2</em>')
    .replace(/\*\*(?=\S)([^*]*)$/, '<strong>$1</strong>');
  return s.replace(/(\d+)/g, (_, k) => `<code>${esc(codes[k])}</code>`);
}

// A list starting at line i, with its items at `indent`: items of one kind (numbered or not), lines indented
// under an item continuing it, more-indented items as a list inside it, and blank lines inside the list kept
// out of it.
function list(lines, i, indent) {
  const first = ITEM.exec(lines[i]);
  const ordered = /\d/.test(first[2]);
  const items = [];
  while (i < lines.length) {
    const line = lines[i];
    const m = ITEM.exec(line);
    if (!line.trim()) {
      let j = i + 1;
      while (j < lines.length && !lines[j].trim()) j++;
      const n = ITEM.exec(lines[j] ?? '');
      const sameList = n && indentOf(n[1]) === indent && /\d/.test(n[2]) === ordered;
      const underItem = j < lines.length && indentOf(/^[ \t]*/.exec(lines[j])[0]) > indent && items.length;
      if (!sameList && !underItem) break;
      i = j;
      continue;
    }
    if (m && indentOf(m[1]) === indent && /\d/.test(m[2]) === ordered) {
      items.push({ num: parseInt(m[2], 10), text: [m[3]], sub: '' });
      i++;
    } else if (m && indentOf(m[1]) > indent && items.length) {
      const inner = list(lines, i, indentOf(m[1]));
      items.at(-1).sub += inner.html;
      i = inner.next;
    } else if (items.length && indentOf(/^[ \t]*/.exec(line)[0]) > indent && !m) {
      items.at(-1).text.push(line.trim());
      i++;
    } else {
      break;
    }
  }
  const tag = ordered ? 'ol' : 'ul';
  const start = ordered && items[0].num !== 1 ? ` start="${items[0].num}"` : '';
  const lis = items.map((it) => `<li>${it.text.map(inline).join('<br>')}${it.sub}</li>`).join('');
  return { html: `<${tag}${start}>${lis}</${tag}>`, next: i };
}

function blocks(src) {
  const lines = src.split('\n'), out = [];
  for (let i = 0; i < lines.length; ) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
    } else if (FENCE.test(line)) {
      // The fence's language (```html) goes on the block, for the code view (chat-app.js's codeButtons).
      const lang = /^[ \t]*```[ \t]*([\w+#.-]*)/.exec(line)[1];
      const body = [];
      for (i++; i < lines.length && !FENCE.test(lines[i]); i++) body.push(lines[i]);
      i++;
      // HTML, CSS and JavaScript (and JSON) coloured as the code page colours them; anything else plain.
      const code = body.join('\n'), kind = /^json$/i.test(lang) ? 'js' : kindOf(lang, code);
      out.push(`<pre${lang ? ` data-lang="${esc(lang)}"` : ''}><code>${kind ? highlight(code, kind) : esc(code)}</code></pre>`);
    } else if (HEADING.test(line)) {
      out.push(`<p class="h">${inline(HEADING.exec(line)[1])}</p>`);
      i++;
    } else if (ITEM.test(line)) {
      const l = list(lines, i, indentOf(ITEM.exec(line)[1]));
      out.push(l.html);
      i = l.next;
    } else {
      const para = [];
      for (; i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !HEADING.test(lines[i]) && !ITEM.test(lines[i]); i++) {
        para.push(lines[i]);
      }
      out.push(`<p>${para.map(inline).join('<br>')}</p>`);
    }
  }
  return out;
}

export function render(src, { partial = false, ghost = '' } = {}) {
  let held = '';
  if (partial) {
    const keep = src
      .replace(/(^|\n)[ \t]*(?:\d+[.)]?|[-*+]|#{1,6}|`{1,3})[ \t]*$/, '$1')
      .replace(/[*_`]+$/, '');
    held = src.slice(keep.length);
    src = keep;
  }
  const out = blocks(src + MARK);
  const tail = `<span class="ghost" aria-hidden="true">${esc(held + ghost)}</span>`;
  // The mark is where the text ends; anything after it (an empty paragraph it alone made) goes.
  return out.map((b) => b.replace(MARK, tail)).filter((b) => b !== `<p>${tail}</p>` || out.length === 1);
}
