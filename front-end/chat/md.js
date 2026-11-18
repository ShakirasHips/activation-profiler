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
const HEADING = /^[ \t]*(#{1,6})[ \t]+(.*)$/;
// A table's row (| a | b |) and the line under its header (| --- | :-: |).
const ROW = /^[ \t]*\|.*\|[ \t]*$/;
// A row after the header may leave out its closing bar ("| Clean toys | [ ] | [ ]", the 4B's chore chart: the rest of
// its table became a paragraph of bars, 2026-11-07).
const BODY_ROW = /^[ \t]*\|[^|]*\|/;
// A table may leave out the bars at its ends altogether ("Name | Email", "---|---", the 4B's sign-up sheet): a line with
// a bar over a rule with bars starts one, and lines with a bar go on it.
const BARE = (line, next) => !/^[ \t]*\|/.test(line) && /\S[ \t]*\|[ \t]*\S/.test(line) && /\|/.test(next ?? '') && RULE.test(next ?? '');
const tableAt = (lines, i) => (ROW.test(lines[i]) || BARE(lines[i], lines[i + 1])) && RULE.test(lines[i + 1] ?? '');
const rowOf = (bare) => (l) => (bare ? /\S[ \t]*\|/.test(l) && l.trim() !== '' : BODY_ROW.test(l));
const RULE = /^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$/;
// A horizontal rule (***, ---, ___): a break between parts, drawn as a line.
const HR = /^[ \t]*([-*_])[ \t]*(?:\1[ \t]*){2,}$/;
const indentOf = (s) => s.replace(/\t/g, '    ').length;
const cells = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

function inline(s) {
  const codes = [];
  // Code spans first (an unclosed one runs to the end), kept out of the other rules.
  s = s.replace(/`([^`\n]*)(`|$)/g, (_, c) => `${codes.push(c) - 1}`);
  // Links to the web ([words](https://...)), kept out of the rules for emphasis (an address has underscores).
  const links = [];
  s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]*)\)/g, (_, words, to) => `\uE010${links.push([words, to]) - 1}\uE011`);
  s = esc(s)
    .replace(/\*\*(?=\S)([^*]*?\S)\*\*/g, '<strong>$1</strong>')
    .replace(/__(?=\S)([^_]*?\S)__/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?![\w])/g, '$1<em>$2</em>')
    .replace(/\*\*(?=\S)([^*]*)$/, '<strong>$1</strong>');
  s = s.replace(/(\d+)/g, (_, k) => `<code>${esc(codes[k])}</code>`);
  return s.replace(/\uE010(\d+)\uE011/g, (_, k) => `<a href="${esc(links[k][1])}" target="_blank" rel="noopener noreferrer">${esc(links[k][0])}</a>`);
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
      out.push(`<p class="h">${inline(HEADING.exec(line)[2])}</p>`);
      i++;
    } else if (HR.test(line)) {
      out.push('<hr>');
      i++;
    } else if (tableAt(lines, i)) {
      // A table: its header row, the rule under it, then rows until a line that isn't one.
      const head = cells(line), isRow = rowOf(!ROW.test(line));
      const rows = [];
      for (i += 2; i < lines.length && isRow(lines[i]); i++) rows.push(cells(lines[i]));
      const tr = (r, tag) => `<tr>${r.map((c) => `<${tag}>${inline(c)}</${tag}>`).join('')}</tr>`;
      out.push(`<table><thead>${tr(head, 'th')}</thead><tbody>${rows.map((r) => tr(r, 'td')).join('')}</tbody></table>`);
    } else if (ITEM.test(line)) {
      const l = list(lines, i, indentOf(ITEM.exec(line)[1]));
      out.push(l.html);
      i = l.next;
    } else {
      const para = [];
      for (; i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !HEADING.test(lines[i]) && !ITEM.test(lines[i]) && !HR.test(lines[i]) && !tableAt(lines, i); i++) {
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

// --- The same Markdown as structure, for documents (documents.js: Word, PDF, spreadsheets, slides) ---

/** Inline text as runs: [{ t, b (bold), i (italic), c (code), s (struck through), href (a link's address) }]. */
export function runs(s) {
  const out = [];
  // Code, a link, bold italic, bold, italic, struck through (links: http(s), mailto and #, the rest left as text).
  const re = /`([^`\n]*)(?:`|$)|\[([^\]\n]+)\]\(((?:https?:\/\/|mailto:|#)[^)\s]*)\)|\*\*\*(?=\S)([^*]*?\S)\*\*\*|\*\*(?=\S)([^*]*?\S)\*\*|__(?=\S)([^_]*?\S)__|(?<![*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)|(?<!\w)_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)|~~(?=\S)([^~]*?\S)~~/g;
  let at = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > at) out.push({ t: s.slice(at, m.index) });
    if (m[1] !== undefined) out.push({ t: m[1], c: true });
    else if (m[2] !== undefined) out.push({ t: m[2], href: m[3] });
    else if (m[4] !== undefined) out.push({ t: m[4], b: true, i: true });
    else if (m[5] !== undefined || m[6] !== undefined) out.push({ t: m[5] ?? m[6], b: true });
    else if (m[7] !== undefined || m[8] !== undefined) out.push({ t: m[7] ?? m[8], i: true });
    else out.push({ t: m[9], s: true });
    at = m.index + m[0].length;
  }
  if (at < s.length) out.push({ t: s.slice(at) });
  return out;
}

function listItems(lines, i, indent) {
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
      items.push({ lines: [runs(m[3])], sub: null });
      i++;
    } else if (m && indentOf(m[1]) > indent && items.length) {
      const inner = listItems(lines, i, indentOf(m[1]));
      items.at(-1).sub = inner.list;
      i = inner.next;
    } else if (items.length && indentOf(/^[ \t]*/.exec(line)[0]) > indent && !m) {
      items.at(-1).lines.push(runs(line.trim()));
      i++;
    } else {
      break;
    }
  }
  return { list: { type: 'list', ordered, start: ordered ? parseInt(first[2], 10) : 1, items }, next: i };
}

/**
 * The Markdown as blocks: { type: 'heading', level, runs }, { type: 'para', lines: [runs] }, { type: 'list',
 * ordered, start, items: [{ lines: [runs], sub: list or null }] }, { type: 'code', lang, code } and
 * { type: 'table', head: [runs], rows: [[runs]] } and { type: 'rule' } (***, ---).
 */
export function parse(src) {
  const lines = src.split('\n'), out = [];
  for (let i = 0; i < lines.length; ) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
    } else if (FENCE.test(line)) {
      const lang = /^[ \t]*```[ \t]*([\w+#.-]*)/.exec(line)[1];
      const body = [];
      for (i++; i < lines.length && !FENCE.test(lines[i]); i++) body.push(lines[i]);
      i++;
      out.push({ type: 'code', lang, code: body.join('\n') });
    } else if (HEADING.test(line)) {
      const m = HEADING.exec(line);
      out.push({ type: 'heading', level: m[1].length, runs: runs(m[2]) });
      i++;
    } else if (HR.test(line)) {
      out.push({ type: 'rule' });
      i++;
    } else if (tableAt(lines, i)) {
      const head = cells(line).map(runs), isRow = rowOf(!ROW.test(line));
      const rows = [];
      for (i += 2; i < lines.length && isRow(lines[i]); i++) rows.push(cells(lines[i]).map(runs));
      out.push({ type: 'table', head, rows });
    } else if (ITEM.test(line)) {
      const l = listItems(lines, i, indentOf(ITEM.exec(line)[1]));
      out.push(l.list);
      i = l.next;
    } else {
      const para = [];
      for (; i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !HEADING.test(lines[i]) && !ITEM.test(lines[i]) && !HR.test(lines[i]) && !tableAt(lines, i); i++) {
        para.push(runs(lines[i]));
      }
      out.push({ type: 'para', lines: para });
    }
  }
  return out;
}

/** The plain text of runs. */
export const plain = (rs) => rs.map((r) => r.t).join('');
