// The page's script: suggestions as you type (from worker.js), writing on, the trigram comparison and the model view.
import { splitTyped } from './guesser.js';
import { headDuck } from './head-duck.js';
import { modelView } from './view.js';

headDuck();

const text = document.getElementById('text');
const buttons = [...document.querySelectorAll('#bar button')];
const status = document.getElementById('status');
const timing = document.getElementById('timing');
const heat = document.getElementById('heat');
const heatValue = document.getElementById('heat-value');
const words = document.getElementById('words');
const continueButton = document.getElementById('continue');
const modelSelect = document.getElementById('model');
const gpuToggle = document.getElementById('gpu');
if (!navigator.gpu) {
  gpuToggle.disabled = true;
  document.getElementById('gpu-switch').classList.add('off');
  document.getElementById('gpu-switch').title = "This browser doesn't have WebGPU";
}

// The students the page can run, each with its scores on held-out text.
// `id` is what the settings remember. Files are named with new URL(..., import.meta.url), which the build
// (front-end/vite.config.mjs) follows to the file and renames by its contents.
const models = [
  { id: 'piccolo-3.1', file: new URL('./guesser-h256.bin', import.meta.url).href, results: new URL('./results-h256.json', import.meta.url).href, label: 'piccolo-3.1 · 9 wide layers' },
  { id: 'piccolo-2', file: new URL('./guesser-l14.bin', import.meta.url).href, results: new URL('./results-l14.json', import.meta.url).href, label: 'piccolo-2 · 14 layers' },
  { id: 'piccolo-1', file: new URL('./guesser.bin', import.meta.url).href, results: new URL('./results.json', import.meta.url).href, label: 'piccolo-1 · 10 layers' },
];
for (const m of models) modelSelect.add(new Option(m.label, m.id));
const currentModel = () => models.find((m) => m.id === modelSelect.value) ?? models[0];
const markPicked = () => document.querySelectorAll('tr[data-model]').forEach((r) => r.classList.toggle('picked', r.dataset.model === currentModel().id));

// Settings are remembered in this browser (where storage is allowed).
try {
  const saved = JSON.parse(localStorage.getItem('guesser-settings') ?? '{}');
  if (saved.heat !== undefined) heat.value = saved.heat;
  if (saved.words) words.value = saved.words;
  if (saved.compare) document.getElementById('compare').checked = true;
  const savedModel = models.find((m) => m.id === saved.model);
  if (savedModel) modelSelect.value = savedModel.id;
} catch {}
function saveSettings() {
  const settings = { heat: heat.value, words: words.value, compare: document.getElementById('compare').checked, model: currentModel().id };
  try { localStorage.setItem('guesser-settings', JSON.stringify(settings)); } catch {}
}
function showHeat() {
  const t = Number(heat.value);
  const mood = t === 0 ? 'always the likeliest' : t < 0.6 ? 'safe' : t <= 1.2 ? 'balanced' : t <= 1.6 ? 'adventurous' : 'wild';
  heatValue.textContent = `${t.toFixed(2)} · ${mood}`;
}
showHeat();

const viewPanel = document.getElementById('view');
const mv = modelView({
  tokens: document.getElementById('view-tokens'),
  layers: document.getElementById('layers'),
  info: document.getElementById('neuron-info'),
  askNeuron: (layer, index) => worker.postMessage({ kind: 'neuron', layer, index }),
});
let viewRetried = false;
viewPanel.addEventListener('toggle', () => { viewRetried = false; if (viewPanel.open) ask(); });

// One request at a time; when it comes back for text that has changed since, ask again with the new text.
let ready = false, busy = false, sentText = null, shown = [];
const before = () => text.value.slice(0, text.selectionStart);

function ask() {
  updateTrigram();
  if (!ready || busy) return;
  busy = true;
  sentText = before();
  worker.postMessage({ kind: 'suggest', text: sentText, temperature: Number(heat.value), inspect: viewPanel.open });
}

// Writing on from the cursor: put in only if the text before the cursor hasn't changed meanwhile.
let writingFrom = null;
function write() {
  if (!ready || writingFrom !== null) return;
  writingFrom = before();
  continueButton.disabled = true;
  continueButton.textContent = 'Writing…';
  worker.postMessage({ kind: 'continue', text: writingFrom, temperature: Number(heat.value), words: Number(words.value) });
}
function written(data) {
  const from = writingFrom;
  writingFrom = null;
  continueButton.disabled = false;
  continueButton.textContent = 'Continue';
  if (from !== before()) return;
  // It brings its own leading space; a space after it gets the next word suggested (not the last one completed).
  let add = /\s$/.test(from) || !from ? data.text.replace(/^ /, '') : data.text;
  if (add && !/\s$/.test(add)) add += ' ';
  const at = text.selectionStart;
  text.value = from + add + text.value.slice(at);
  text.selectionStart = text.selectionEnd = (from + add).length;
  text.focus();
  timing.textContent = `wrote in ${Math.round(data.ms)} ms`;
}

let worker = null;
function startWorker() {
  worker?.terminate();
  ready = false;
  busy = false;
  if (writingFrom !== null) {
    writingFrom = null;
    continueButton.textContent = 'Continue';
  }
  continueButton.disabled = true;
  status.textContent = 'Loading the model…';
  timing.textContent = '';
  markPicked();
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = onMessage;
  worker.postMessage({ kind: 'load', model: currentModel().file, gpu: gpuToggle.checked });
}

function onMessage({ data }) {
  if (data.error) {
    const e = document.createElement('span');
    e.className = 'error';
    e.textContent = `Error: ${data.error}`;
    status.replaceChildren(e);
    busy = false;
    if (writingFrom !== null) written({ text: '', ms: 0 });
    return;
  }
  if (data.kind === 'neuron') {
    mv.neuron(data);
    return;
  }
  if (data.kind === 'continue') {
    written(data);
    ask();
    return;
  }
  if (data.ready) {
    const runs = data.gpu ? 'GPU (WebGPU)' : data.simd ? 'WebAssembly SIMD' : 'plain JavaScript';
    const noGpu = gpuToggle.checked && !data.gpu ? ` (no GPU: ${data.gpuError ?? 'this page needs reloading'})` : '';
    status.textContent = `Ready · ${(data.params / 1e6).toFixed(1)}M parameters, ${(data.bytes / 1e6).toFixed(1)} MB · ${runs}${noGpu}`;
    ready = true;
    continueButton.disabled = false;
  } else {
    busy = false;
    if (sentText === before()) {
      show(data.words, data.logp, data.temperature);
      if (data.view) {
        mv.draw(data.view);
        viewRetried = false;
      } else if (viewPanel.open && !viewRetried) {
        // Opened while a suggestion without the view was on its way: ask once more.
        viewRetried = true;
        ask();
        return;
      } else if (viewPanel.open) {
        mv.note('The model view needs the latest version of this page: reload it (Ctrl+Shift+R).');
      }
      timing.textContent = `${Math.round(data.ms)} ms`;
      return;
    }
  }
  ask();
}

/** Shows the suggestions, leaving out any under 1/150 as likely as the first (at heat 1; heat scales the gap):
 *  after a whole word (no space yet), the search otherwise pads the bar with junk like "is" → "ising". */
function show(found, logp, temperature) {
  const words = found.filter((_, i) => logp[i] >= logp[0] - Math.log(150) / temperature);
  shown = words;
  buttons.forEach((b, i) => {
    b.textContent = words[i] ?? '';
    b.disabled = !words[i];
    b.classList.toggle('first', i === 0);
  });
}

/** Puts `word` in place of the half-typed word before the cursor (or after it, as a new word), then a space. */
function take(word) {
  const at = text.selectionStart;
  const head = text.value.slice(0, at);
  const [, partial] = splitTyped(head);
  let start = head.slice(0, head.length - partial.length);
  // The word's first token carries a space: add one unless there is one (or this is the start).
  if (start && !/\s$/.test(start)) start += ' ';
  const insert = start + word + ' ';
  text.value = insert + text.value.slice(at);
  text.selectionStart = text.selectionEnd = insert.length;
  text.focus();
  ask();
}

buttons.forEach((b, i) => b.addEventListener('click', () => shown[i] && take(shown[i])));
text.addEventListener('input', ask);
text.addEventListener('click', ask);
text.addEventListener('keyup', (e) => e.key.startsWith('Arrow') || e.key === 'Home' || e.key === 'End' ? ask() : null);
text.addEventListener('keydown', (e) => {
  if (e.key === 'Tab' && !e.shiftKey && shown[0]) {
    e.preventDefault();
    take(shown[0]);
  } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    write();
  }
});
continueButton.addEventListener('click', write);

// ---- Trigram comparison: the classic keyboard predictor at the same size, loaded only when asked for ----
const compare = document.getElementById('compare');
const card = document.querySelector('.card');
const triBar = document.getElementById('tri-bar');
const triButtons = [...triBar.querySelectorAll('button')];
const scores = document.getElementById('scores');
let trigram = null, trigramLoading = null, triShown = [];

function setCompare(on) {
  card.classList.toggle('compare', on);
  triBar.hidden = !on;
  scores.hidden = !on;
  if (on && !trigramLoading) {
    scores.textContent = 'Loading the trigram…';
    trigramLoading = import('./trigram.js').then((m) => m.loadTrigram(new URL('./trigram.bin', import.meta.url).href)).then((t) => {
      trigram = t;
      showScores();
      updateTrigram();
    }).catch((e) => {
      scores.textContent = `Couldn't load the trigram: ${e.message}`;
      trigramLoading = null;
    });
  }
  updateTrigram();
}

// The chosen model's scores next to the trigram's (each model has its own results file).
async function showScores() {
  if (!trigram) return;
  const file = currentModel().results;
  const res = await fetch(file).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (file !== currentModel().results) return;
  const pct = (x) => `${(100 * x).toFixed(1)}%`;
  scores.innerHTML = res
    ? `On ${res.cases.toLocaleString()} next words of held-out text, the right word comes first / is among the three: ` +
      `<b>model ${pct(res.model.top1)} / ${pct(res.model.top3)}</b> · trigram ${pct(res.trigram.top1)} / ${pct(res.trigram.top3)}. Trigram ${(trigram.bytes / 1e6).toFixed(1)} MB, about the model's size.`
    : '';
}

function updateTrigram() {
  if (!trigram || triBar.hidden) return;
  triShown = trigram.suggest(before()).words;
  triButtons.forEach((b, i) => {
    b.textContent = triShown[i] ?? '';
    b.disabled = !triShown[i];
    b.classList.toggle('first', i === 0);
  });
}

triButtons.forEach((b, i) => b.addEventListener('click', () => triShown[i] && take(triShown[i])));
compare.addEventListener('change', () => { setCompare(compare.checked); saveSettings(); });
if (compare.checked) setCompare(true);

heat.addEventListener('input', () => { showHeat(); saveSettings(); ask(); });
words.addEventListener('change', saveSettings);
// The GPU starts off on every load: each suggestion waits on it several times, which is slower than the CPU while
// typing (about 50 ms a suggestion in Chrome, 500 ms in Firefox).
gpuToggle.addEventListener('change', startWorker);
modelSelect.addEventListener('change', () => {
  saveSettings();
  mv.clear();
  startWorker();
  showScores();
});
startWorker();
