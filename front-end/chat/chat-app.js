// The chat page (chat.html): the conversation, what the router picked for each question, and the model's
// download. The model runs in chat-worker.js. The server (router, packages, model) is this page's own origin, or
// `?server=` in the address.
const $ = (id) => document.getElementById(id);
const server = new URLSearchParams(location.search).get('server') ?? location.origin;
const worker = new Worker(new URL('./chat-worker.js', import.meta.url), { type: 'module' });

const chat = []; // user and assistant turns, alternating
let base = null, ready = false, busy = false, current = null, nextId = 1, context = 0;
const loaded = new Set();

function send(m) {
  worker.postMessage(m);
}

function mb(b) {
  return `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB`;
}

function setModel(text, { meter = null, button = null } = {}) {
  $('model-text').textContent = text;
  $('meter').hidden = meter === null;
  if (meter !== null) $('meter').firstElementChild.style.width = `${(100 * meter).toFixed(1)}%`;
  $('load').hidden = !button;
  if (button) $('load').textContent = button;
}

function addPack(name, fresh) {
  if (loaded.has(name)) return;
  if (!loaded.size) $('packs').textContent = '';
  loaded.add(name);
  const c = document.createElement('span');
  c.className = fresh ? 'chip new' : 'chip';
  c.textContent = name.replace(/-r\d+$/, '');
  c.title = name;
  $('packs').append(c);
  if (fresh) setTimeout(() => c.classList.remove('new'), 1500);
}

function bubble(cls, text) {
  $('empty')?.remove();
  const d = document.createElement('div');
  d.className = `msg ${cls}`;
  d.textContent = text;
  $('log').append(d);
  d.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return d;
}

function setBusy(b) {
  busy = b;
  $('send').hidden = b;
  $('stop').hidden = !b;
  $('input').disabled = false;
  // The model can move between the GPU and the CPU once loaded, but not while it writes.
  $('gpu').disabled = b || !ready;
}

function where(m) {
  return m.gpu ? 'on the GPU' : m.gpuError ? `on the CPU (no GPU: ${m.gpuError})` : 'on the CPU';
}

function ask(text) {
  text = text.trim();
  if (!text || busy) return;
  chat.push(text);
  bubble('user', text);
  const route = document.createElement('div');
  route.className = 'route';
  route.textContent = 'Asking the router…';
  $('log').append(route);
  const reply = bubble('bot waiting', ready ? '…' : 'Loading the model first…');
  const id = nextId++;
  current = { id, reply, route };
  setBusy(true);
  if (!ready) startLoad();
  send({ type: 'ask', id, chat: [...chat], temperature: Number($('temp').value), maxTokens: 400 });
}

function startLoad() {
  if (ready) return;
  setModel(`Downloading the model (${mb(base?.bytes ?? 0)}, once)…`, { meter: 0 });
  $('gpu').disabled = true;
  send({ type: 'load', gpu: $('gpu').checked });
}

worker.onmessage = ({ data: m }) => {
  if (m.type === 'base') {
    base = m;
    if (m.cached) startLoad();
    else setModel(`${m.model.split('/').pop()}, ${mb(m.bytes)} to download once, then kept by your browser.`, { button: 'Download' });
  } else if (m.type === 'progress') {
    setModel(`Downloading the model: ${mb(m.got)} of ${mb(m.total)}`, { meter: m.got / m.total });
  } else if (m.type === 'ready') {
    ready = true;
    setModel(`${base.model.split('/').pop()}, ready ${where(m)} (${(m.ms / 1000).toFixed(1)} s to load). Context ${m.context} tokens.`);
    context = m.context;
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
  } else if (m.type === 'device') {
    setModel(`${base.model.split('/').pop()}, ready ${where(m)} (moved in ${(m.ms / 1000).toFixed(1)} s). Context ${context} tokens.`);
    $('gpu').checked = m.gpu;
    $('gpu').disabled = busy;
    // The worker let go of the packages it had on the other device.
    loaded.clear();
    $('packs').textContent = 'none loaded on this device yet';
    if (current?.reply.classList.contains('waiting')) current.reply.textContent = '…';
  } else if (m.type === 'route' && current?.id === m.id) {
    const top = m.scores.slice(0, 3).map((s) => `${s.domain} ${s.score.toFixed(2)}`).join(', ');
    current.route.textContent = '';
    if (!m.picks.length) {
      current.route.append('No package close enough: the base model alone. ');
    }
    for (const p of m.picks) {
      const b = document.createElement('b');
      b.textContent = p.name ? p.name.replace(/-r\d+$/, '') : p.domain;
      current.route.append(b, p.name ? ` package, ${p.status}. ` : ' → the base model. ');
      if (p.name) addPack(p.name, p.status.startsWith('downloaded'));
    }
    const s = document.createElement('span');
    s.textContent = `(${top}; routed in ${m.ms.toFixed(0)} ms)`;
    current.route.append(s);
  } else if (m.type === 'text' && current?.id === m.id) {
    current.reply.classList.remove('waiting');
    current.reply.textContent = m.text;
    current.reply.scrollIntoView({ block: 'end' });
  } else if (m.type === 'done' && current?.id === m.id) {
    current.reply.classList.remove('waiting');
    current.reply.textContent = m.text || '(no reply)';
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${m.tokens} tokens in ${(m.ms / 1000).toFixed(1)} s (${((1000 * m.tokens) / m.ms).toFixed(1)}/s)`;
    current.reply.append(meta);
    chat.push(m.text);
    current = null;
    setBusy(false);
    $('input').focus();
  } else if (m.type === 'error') {
    const where = current?.reply ?? bubble('bot', '');
    where.classList.remove('waiting');
    where.classList.add('error');
    where.textContent = m.message;
    if (current) chat.pop();
    current = null;
    setBusy(false);
    if (!ready) setModel(`Couldn't load the model: ${m.message}`, { button: base ? 'Try again' : null });
  }
};

$('load').onclick = startLoad;
$('form').onsubmit = (e) => {
  e.preventDefault();
  const text = $('input').value;
  $('input').value = '';
  $('input').style.height = '';
  ask(text);
};
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('form').requestSubmit();
  }
});
$('input').addEventListener('input', () => {
  $('input').style.height = '';
  $('input').style.height = `${$('input').scrollHeight}px`;
});
$('stop').onclick = () => send({ type: 'stop' });
$('new').onclick = () => {
  if (busy) return;
  chat.length = 0;
  $('log').textContent = '';
  send({ type: 'reset' });
};
$('temp').oninput = () => ($('temp-v').textContent = $('temp').value);
// The GPU switch shows where WebGPU exists, on unless turned off before (remembered in this browser).
if (navigator.gpu) {
  $('gpu-l').hidden = false;
  let off = false;
  try {
    off = localStorage.getItem('chat-gpu') === 'off';
  } catch {}
  $('gpu').checked = !off;
  $('gpu').onchange = () => {
    try {
      localStorage.setItem('chat-gpu', $('gpu').checked ? 'on' : 'off');
    } catch {}
    if (!ready) return; // applies when the model loads
    $('gpu').disabled = true;
    setModel(`Moving the model to the ${$('gpu').checked ? 'GPU' : 'CPU'}…`);
    send({ type: 'device', gpu: $('gpu').checked });
  };
}
for (const b of document.querySelectorAll('.try button')) b.onclick = () => ask(b.textContent);
send({ type: 'init', server });
