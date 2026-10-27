// The packages page (index.html): every published package with what it was trained on and how it scores
// (`packages.json`, which `activation-profiler pack-publish` writes from the judge's ratings and pack-mmlu's
// results), and a box that routes a question as the chat does: embedded here, only its vectors sent to POST /route.
// The server is this page's own origin, or `?server=` in the address.
import { parseModel, routeRequest } from '../chat/chat-route.js';
import { headDuck } from '../guesser/head-duck.js';

const $ = (id) => document.getElementById(id);
const server = (new URLSearchParams(location.search).get('server') ?? location.origin).replace(/\/$/, '');
const url = (path) => `${server}/${path}`;
headDuck();
// The chat's cache, so the embedder downloaded by either page serves both.
const CACHE = 'tiny-ai-chat-v1';

const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter((k) => k != null));
  return e;
};
const title = (d) => ({ diy: 'DIY' })[d] ?? d[0].toUpperCase() + d.slice(1);
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const mb = (b) => `${(b / 1e6).toFixed(2)} MB`;
const signed = (x, digits, unit = '') => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}${unit}`;

/** A metric: its name, base → with, the change (coloured by whether it is better), and a paired bar. */
function metric(name, hint, base, withPack, { fmt, max, lowerIsBetter = false, digits = 2, unit = '', scale = 1, relative = false }) {
  const m = el('div', { className: 'metric', title: hint });
  if (withPack == null) {
    m.append(el('div', { className: 'row' }, el('span', { className: 'k', textContent: name }), el('span', { className: 'num', textContent: fmt(base) })));
    return m;
  }
  const change = relative ? (100 * (withPack - base)) / base : scale * (withPack - base);
  const better = lowerIsBetter ? change < 0 : change > 0;
  const delta = el('span', { className: `delta ${better ? 'up' : 'down'}`, textContent: signed(change, relative ? 0 : digits, relative ? '%' : unit) });
  m.append(el('div', { className: 'row' }, el('span', { className: 'k', textContent: name }),
    el('span', { className: 'num' }, `${fmt(base)} → ${fmt(withPack)} `, delta)));
  const bar = el('div', { className: 'pair', title: `base ${fmt(base)}, with the package ${fmt(withPack)}` });
  bar.append(el('div', { className: 'b' }), el('div', { className: 'w' }));
  bar.children[0].style.width = `${Math.min(100, (100 * base) / max)}%`;
  bar.children[1].style.width = `${Math.min(100, (100 * withPack) / max)}%`;
  m.append(bar);
  return m;
}

function examples(d) {
  const shown = d.examples.filter((x) => x.with);
  if (!shown.length) return null;
  const det = el('details', {}, el('summary', { textContent: `Example answers (${shown.length})` }));
  for (const x of shown) {
    const both = el('div', { className: 'both' });
    for (const [cls, label, a] of [['', 'Base model alone', x.base], ['with', 'With the package', x.with]]) {
      both.append(el('div', {}, el('div', { className: 'lbl' }, el('span', { textContent: label }), el('span', { className: 'num', textContent: `rated ${a.score.toFixed(1)} / 10` })),
        el('div', { className: `a ${cls}`, textContent: a.answer })));
    }
    det.append(el('div', { className: 'ex' }, el('div', { className: 'q', textContent: x.question }), both));
  }
  det.append(el('p', { className: 'small muted', textContent: 'The first three judged questions of the test set, not picked ones.' }));
  return det;
}

function card(d) {
  const p = d.package, i = d.info ?? {};
  const c = el('article', { className: 'card pack' });
  c.append(el('h3', {}, title(d.domain), el('span', { className: 'chip', textContent: p.name })));
  if (d.judge.with != null)
    c.append(metric('Answer rating', `Llama-3.1-8B-Instruct's mean rating (1–10) of ${d.judge.questions} answers to held-out questions`, d.judge.base, d.judge.with, { fmt: (x) => x.toFixed(2), max: 10 }));
  if (i.base_ppl)
    c.append(metric('Perplexity', 'On the teacher\'s answers to held-out questions: how surprised the model is by a good answer (lower is better)', i.base_ppl, i.ppl, { fmt: (x) => x.toFixed(2), max: Math.max(i.base_ppl, i.ppl) * 1.1, lowerIsBetter: true, relative: true }));
  if (d.mmlu?.with)
    c.append(metric('MMLU', `${d.mmlu.questions.toLocaleString()} questions from ${d.mmlu.subjects.join(', ').replaceAll('_', ' ')} (length-normalised accuracy; chance is 25%)`, d.mmlu.base[1], d.mmlu.with[1], { fmt: pct, max: 1, digits: 1, unit: ' pts', scale: 100 }));
  else if (i.facts)
    c.append(el('div', { className: 'small muted', textContent: `A fact book: ${i.facts.facts.toLocaleString()} facts, each written in one step as an edit to layer ${i.facts.layer} that only questions about that fact switch on.` }));
  else c.append(el('div', { className: 'small muted', textContent: 'No MMLU subject covers this domain.' }));
  const facts = el('div', { className: 'facts' },
    el('span', { textContent: i.facts ? `${i.facts.facts.toLocaleString()} facts` : `rank ${p.rank}` }),
    el('span', { textContent: mb(p.bytes) }),
    i.params ? el('span', { textContent: `${(i.params / 1e6).toFixed(2)}M parameters` }) : null,
    i.train_tokens ? el('span', { textContent: `${Math.round(i.train_tokens / 1000).toLocaleString()}k training tokens, ${i.steps.toLocaleString()} steps` }) : null,
    el('span', { textContent: `${d.centroids} router centroids` }),
    el('a', { href: url(`${p.path}/pack.q4.safetensors`), textContent: 'download', download: `${p.name}.q4.safetensors` }));
  c.append(facts, examples(d));
  return c;
}

function stat(v, k) {
  return el('div', { className: 'card stat' }, el('div', { className: 'v', textContent: v }), el('div', { className: 'k', textContent: k }));
}

async function showCatalog() {
  const res = await fetch(url('packages.json'), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`no packages.json on the server (${res.status}): run \`activation-profiler pack-publish\``);
  const cat = await res.json();
  const withPack = cat.domains.filter((d) => d.package);
  const judged = withPack.filter((d) => d.judge.with != null);
  const avg = (f) => judged.reduce((s, d) => s + f(d), 0) / judged.length;
  const bytes = withPack.reduce((s, d) => s + d.package.bytes, 0);
  $('summary').replaceChildren(
    stat(String(withPack.length), `packages, on ${cat.model?.split('/').pop() ?? 'the base model'}`),
    stat(mb(bytes / withPack.length), `each, ${mb(bytes)} in all`),
    judged.length ? stat(`${avg((d) => d.judge.base).toFixed(2)} → ${avg((d) => d.judge.with).toFixed(2)}`, `mean answer rating out of 10, over ${judged.length} domains`) : null,
    judged.length ? stat(`${judged.filter((d) => d.judge.with > d.judge.base).length} of ${judged.length}`, 'domains where the package is rated higher') : null,
  );
  $('note').textContent = 'Ratings are Llama-3.1-8B-Instruct\'s, from 1 to 10, of answers to held-out questions. MMLU is '
    + 'the length-normalised accuracy on its subjects for the domain (chance is 25%): the packages change how the model '
    + 'answers more than what it knows.';
  $('grid').replaceChildren(...withPack.map(card));
  const only = cat.domains.filter((d) => !d.package);
  $('baseonly').replaceChildren(
    el('p', { style: 'margin:0 0 6px', textContent: `${only.map((d) => title(d.domain)).join(', ')}: still routed, so a greeting isn't sent to a package, but answered by the base model alone.` }),
    el('p', { className: 'small muted', style: 'margin:0', textContent: `A question gets a package when its best domain scores at least ${cat.threshold.toFixed(2)} (cosine to the domain's nearest centroid); domains within ${cat.margin.toFixed(2)} of the best are mixed in.` }));
}

// --- Routing a question --------------------------------------------------------------------------------------

let routerInfo = null, embedder = null;

async function cachedBytes(path) {
  try {
    const c = await caches.open(CACHE);
    const hit = await c.match(url(path));
    if (hit) return hit.arrayBuffer();
    const res = await fetch(url(path));
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    c.put(url(path), res.clone()).catch(() => {});
    return res.arrayBuffer();
  } catch (e) {
    if (e.message?.startsWith(path)) throw e;
    const res = await fetch(url(path));
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return res.arrayBuffer();
  }
}

async function loadEmbedder(fresh) {
  if (embedder && !fresh) return;
  const res = await fetch(url('router/router.json'), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`no router on the server (${res.status})`);
  routerInfo = await res.json();
  embedder = parseModel(await cachedBytes(`router/${routerInfo.embedder}`));
}

async function route(q) {
  for (let attempt = 0; ; attempt++) {
    await loadEmbedder(attempt > 0);
    const res = await fetch(url('route'), { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(routeRequest(embedder, routerInfo, [q])) });
    if (res.status === 409 && attempt === 0) continue;
    if (!res.ok) throw new Error(`the router answered ${res.status}`);
    return res.json();
  }
}

function showRoute(r) {
  const picked = new Set(r.picked.map((p) => p.domain));
  const withPkg = r.picked.filter((p) => p.name);
  const verdict = withPkg.length
    ? `Gets ${withPkg.map((p) => `${p.name} (${mb(p.bytes)})`).join(' and ')}.`
    : r.picked.length ? `Closest to ${r.picked.map((p) => p.domain).join(', ')}, which the base model answers alone.`
    : 'No domain close enough: the base model answers alone.';
  const lo = 0, hi = Math.max(0.8, ...r.scores.map((s) => s.score));
  const x = (v) => `${(100 * Math.max(0, v - lo)) / (hi - lo)}%`;
  const bars = el('div', { className: 'bars' });
  for (const s of r.scores) {
    const on = picked.has(s.domain);
    const track = el('div', { className: 'track', title: `${s.domain}: ${s.score.toFixed(3)}` }, el('div', { className: `fill${on ? ' pick' : ''}` }), el('div', { className: 'cut' }));
    track.children[0].style.width = x(s.score);
    track.children[1].style.left = x(r.threshold);
    bars.append(el('span', { className: `name${on ? ' pick' : ''}`, textContent: s.domain }), track, el('span', { className: 'num small', textContent: s.score.toFixed(2) }));
  }
  $('try-out').replaceChildren(el('p', { className: 'verdict', style: 'margin:0 0 8px', textContent: verdict }), bars,
    el('p', { className: 'small muted', style: 'margin:8px 0 0', textContent: `The dark line is the cut-off (${r.threshold.toFixed(2)}). Routed in ${r.ms < 0.1 ? "under 0.1" : r.ms.toFixed(1)} ms.` }));
}

$('try-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = $('try-q').value.trim();
  if (!q) return;
  $('try-go').disabled = true;
  if (!embedder) $('try-out').replaceChildren(el('p', { className: 'small muted', textContent: 'Downloading the embedder (4 MB, once)…' }));
  try {
    showRoute(await route(q));
  } catch (err) {
    $('try-out').replaceChildren(el('p', { className: 'error', textContent: err.message }));
  } finally {
    $('try-go').disabled = false;
  }
});

showCatalog().catch((err) => $('summary').replaceChildren(el('div', { className: 'card stat error', textContent: err.message })));
