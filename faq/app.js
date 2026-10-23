import { loadModel, parseModel, buildIndex, buildSpeller, correct, search } from './faq.js';

// Below this score the best match is probably not an answer (off-topic questions scored up to 0.36 in eval.mjs).
const CONFIDENT = 0.4;

const $ = (id) => document.getElementById(id);
const input = $('q'), audience = $('audience'), status = $('status'), out = $('out');

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/`([^`]+)`/g, '<code>$1</code>');

// Answers are paragraphs separated by blank lines, with "- " lines as lists, **bold** and `code`.
function renderAnswer(text) {
  let html = '', list = false;
  for (const line of text.split('\n')) {
    const item = line.startsWith('- ');
    if (list && !item) { html += '</ul>'; list = false; }
    if (item) { if (!list) { html += '<ul>'; list = true; } html += `<li>${inline(line.slice(2))}</li>`; }
    else if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  return html + (list ? '</ul>' : '');
}

function card(entry) {
  return `<article class="answer"><div class="where">${esc(entry.section ?? '')}</div>` +
    `<h2>${esc(entry.q)}</h2>${renderAnswer(entry.a)}</article>`;
}

let model, index, speller, hits = [];

// Shows the best match (or the one chosen from the list), and the next matches below it. If even the best scores
// low, only the list is shown.
function show(chosen = null) {
  const q = input.value.trim();
  status.textContent = '';
  if (!q) { out.innerHTML = ''; status.textContent = `${index.length} topics. Type a question.`; return; }
  const fixed = correct(speller, q);
  if (fixed !== q) status.innerHTML = `Showing results for <strong>${esc(fixed)}</strong>`;
  const a = audience.value;
  hits = search(model, index, fixed, { k: 4, filter: a ? (e) => e.audience === a || e.audience === 'all' : null });
  if (!hits.length) { out.innerHTML = ''; status.textContent = 'No topics.'; return; }
  if (chosen === null && hits[0].score >= CONFIDENT) chosen = 0;
  let html = chosen !== null ? card(hits[chosen].entry)
    : `<p class="none">I couldn't find a topic that answers that. These are the closest:</p>`;
  const rest = hits.map((h, i) => [h, i]).filter(([, i]) => i !== chosen).slice(0, 3);
  html += `<div class="more">${chosen !== null ? '<h3>Related</h3>' : ''}` + rest.map(([h, i]) =>
    `<button data-i="${i}"><span class="score">${h.score.toFixed(2)}</span><span class="sec">${esc(h.entry.section ?? '')}:</span> ${esc(h.entry.q)}</button>`,
  ).join('') + '</div>';
  out.innerHTML = html;
}

out.addEventListener('click', (ev) => {
  const b = ev.target.closest('button[data-i]');
  if (b) show(Number(b.dataset.i));
});
input.addEventListener('input', () => show());
audience.addEventListener('change', () => show());

// The single-file page (bundle.mjs) carries the model and the FAQ inside it, so it opens without a server.
function embedded() {
  const model = document.getElementById('model-data'), help = document.getElementById('help-data');
  if (!model) return null;
  const bin = atob(model.textContent.trim()), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return [parseModel(bytes), JSON.parse(help.textContent), document.getElementById('words-data').textContent];
}

try {
  const get = (f) => fetch(f).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r; });
  const [m, entries, words] = embedded() ?? await Promise.all([
    loadModel('model.bin'),
    get('help.json').then((r) => r.json()),
    get('words.txt').then((r) => r.text()),
  ]);
  model = m;
  index = buildIndex(model, entries);
  speller = buildSpeller(model, entries, words.split('\n'));
  input.disabled = false;
  input.value = new URLSearchParams(location.search).get('q') ?? ''; // links can ask a question: ?q=...
  input.focus();
  show();
} catch (err) {
  status.textContent = `Couldn't load: ${err.message}`;
}
