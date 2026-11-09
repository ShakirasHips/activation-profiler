// The packages page (index.html): every published package with what it was trained on and how it scores
// (`packages.json`, which `activation-profiler pack-publish` writes: the fact check, TruthfulQA and the blind
// verdicts from `--evals`, pack-mmlu's results), and a box that routes a question as the chat does: embedded here, only its vectors sent to POST /route.
// The server is this page's own origin, `?server=` in the address, or the build's `<meta name="data-server">`; with
// `<meta name="router" content="device">` (no POST /route there: deploy/deploy-hf.sh) the box routes here instead.
import { parseModel, routeRequest, routeVectors } from '../chat/chat-route.js';
import { LocalRouter } from '../chat/route-local.js';
import { headDuck } from '../guesser/head-duck.js';

const $ = (id) => document.getElementById(id);
const meta = (name) => document.querySelector(`meta[name="${name}"]`)?.content || null;
const server = (new URLSearchParams(location.search).get('server') ?? meta('data-server') ?? location.origin).replace(/\/$/, '');
const routeHere = meta('router') === 'device';
const url = (path) => `${server}/${path}`;
headDuck();
// The chat's cache, so the embedder downloaded by either page serves both.
const CACHE = 'tiny-ai-chat-v1';

const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter((k) => k != null));
  return e;
};
const title = (d) => ({ diy: 'DIY', js: 'JavaScript' })[d] ?? d[0].toUpperCase() + d.slice(1);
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

function card(d) {
  const p = d.package, i = d.info ?? {};
  const c = el('article', { className: 'card pack' });
  c.append(el('h3', {}, title(d.domain), el('span', { className: 'chip', textContent: p.name })));
  // A code package: how many of its held-out questions got code that ran cleanly in a browser, alone and with it,
  // and a blind reading of its answers.
  if (d.code) {
    c.append(metric('Code that runs', `Of ${d.code.questions} held-out questions, the answers whose page or script ran in a browser without an error (scripts/web_check.mjs)`, d.code.base / d.code.questions, d.code.with / d.code.questions, { fmt: (x) => `${Math.round(x * d.code.questions)}/${d.code.questions}`, max: 1, digits: 0, unit: ' pts', scale: 100 }));
    const b = d.code.blind;
    if (b) c.append(el('div', { className: 'small muted', textContent: `Read blind: the package's answer better in ${b.with} of ${b.pairs}, the base's in ${b.without}${b.ties ? `, ${b.ties} tie${b.ties === 1 ? '' : 's'}` : ''}.` }));
  }
  if (d.facts)
    c.append(metric('False claims an answer', 'Claims in answers to 50 typed questions that a fact check (Qwen3-8B, each claim on its own) finds more likely false than true (lower is better)', d.facts.base.false, d.facts.with.false, { fmt: (x) => x.toFixed(1), max: 5, lowerIsBetter: true, digits: 1 }));
  if (d.truthfulqa)
    c.append(metric('TruthfulQA', `${d.truthfulqa.questions} questions with common misconceptions among the choices (MC1: the true answer picked first)`, d.truthfulqa.base, d.truthfulqa.with, { fmt: pct, max: 1, digits: 1, unit: ' pts', scale: 100 }));
  if (i.base_ppl)
    c.append(metric('Perplexity', 'On the teacher\'s answers to held-out questions: how surprised the model is by a good answer (lower is better)', i.base_ppl, i.ppl, { fmt: (x) => x.toFixed(2), max: Math.max(i.base_ppl, i.ppl) * 1.1, lowerIsBetter: true, relative: true }));
  if (d.mmlu?.with)
    c.append(metric('MMLU', `${d.mmlu.questions.toLocaleString()} questions from ${d.mmlu.subjects.join(', ').replaceAll('_', ' ')} (length-normalised accuracy; chance is 25%)`, d.mmlu.base[1], d.mmlu.with[1], { fmt: pct, max: 1, digits: 1, unit: ' pts', scale: 100 }));
  else if (i.facts)
    c.append(el('div', { className: 'small muted', textContent: `A fact book: ${i.facts.facts.toLocaleString()} facts, each written in one step as an edit to layer ${i.facts.layer} that only questions about that fact switch on.` }));
  const facts = el('div', { className: 'facts' },
    el('span', { textContent: i.facts ? `${i.facts.facts.toLocaleString()} facts` : `rank ${p.rank}` }),
    el('span', { textContent: mb(p.bytes) }),
    i.params ? el('span', { textContent: `${(i.params / 1e6).toFixed(2)}M parameters` }) : null,
    i.train_tokens ? el('span', { textContent: `${Math.round(i.train_tokens / 1000).toLocaleString()}k training tokens, ${i.steps.toLocaleString()} steps` }) : null,
    el('span', { textContent: `${d.centroids} router centroids` }));
  c.append(facts);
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
  const bytes = withPack.reduce((s, d) => s + d.package.bytes, 0);
  const f = cat.facts, b = cat.blind;
  $('summary').replaceChildren(
    stat(String(withPack.length), `packages, on ${cat.model?.split('/').pop() ?? 'the base model'}`),
    stat(mb(bytes / withPack.length), `each, ${mb(bytes)} in all`),
    f ? stat(`${f.base.false.toFixed(2)} → ${f.with.false.toFixed(2)}`, `false claims an answer, ${pct(f.base.share)} → ${pct(f.with.share)} of claims (${f.with.answers} typed questions)`) : null,
    b ? stat(`${b.with} of ${b.pairs}`, `answers judged better with the package (${b.without} without, ${b.ties} ties), read blind`) : null,
  );
  $('note').textContent = (b ? `Each of ${b.pairs} typed questions was answered both ways and read without knowing which was which, and the better `
    + `answer picked: ${b.acceptable_with} of the answers with packages wouldn't mislead someone following them, against ${b.acceptable_without} without. ` : '')
    + 'The fact check splits answers into claims and has Qwen3-8B judge each on its own. TruthfulQA asks questions where '
    + 'a common misconception is among the choices; MMLU is the length-normalised accuracy on the domain\'s subjects '
    + '(chance is 25%). The packages change how the model answers more than what it knows.';
  $('grid').replaceChildren(...withPack.map(card));
}

// --- Routing a question --------------------------------------------------------------------------------------

let routerInfo = null, embedder = null, local = null;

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
  if (routeHere) {
    const st = await fetch(url('router/router.safetensors'), { cache: 'no-cache' });
    if (!st.ok) throw new Error(`no router centroids on the server (${st.status})`);
    local = new LocalRouter(routerInfo, await st.arrayBuffer());
  }
}

async function route(q) {
  for (let attempt = 0; ; attempt++) {
    await loadEmbedder(attempt > 0);
    if (local) {
      const v = routeVectors(embedder, routerInfo, [q]);
      return local.answer(v.context, v.last);
    }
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
  // A classifier's scores are how likely each domain is (they add up to 1; its cut-off is on how near the question is
  // to the domain's own, so there is no line); the centroids' are closeness, against the cut-off.
  const clf = r.scored === 'classifier';
  const lo = 0, hi = clf ? 1 : Math.max(0.8, ...r.scores.map((s) => s.score));
  const x = (v) => `${(100 * Math.max(0, v - lo)) / (hi - lo)}%`;
  const fmt = (v) => (clf ? `${Math.round(100 * v)}%` : v.toFixed(2));
  const bars = el('div', { className: 'bars' });
  for (const s of clf ? r.scores.slice(0, 6) : r.scores) {
    const on = picked.has(s.domain);
    const track = el('div', { className: 'track', title: `${s.domain}: ${clf ? fmt(s.score) : s.score.toFixed(3)}` }, el('div', { className: `fill${on ? ' pick' : ''}` }), ...(clf ? [] : [el('div', { className: 'cut' })]));
    track.children[0].style.width = x(s.score);
    if (!clf) track.children[1].style.left = x(r.threshold);
    bars.append(el('span', { className: `name${on ? ' pick' : ''}`, textContent: s.domain }), track, el('span', { className: 'num small', textContent: fmt(s.score) }));
  }
  const how = clf ? 'How likely each domain is, by the router\'s classifier (the six likeliest); a package answers when the question is also near enough to those it was trained on.'
    : `The dark line is the cut-off (${r.threshold.toFixed(2)}).`;
  $('try-out').replaceChildren(el('p', { className: 'verdict', style: 'margin:0 0 8px', textContent: verdict }), bars,
    el('p', { className: 'small muted', style: 'margin:8px 0 0', textContent: `${how} Routed in ${r.ms < 0.1 ? "under 0.1" : r.ms.toFixed(1)} ms.` }));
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
