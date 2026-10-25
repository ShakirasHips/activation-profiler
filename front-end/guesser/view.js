// The page's model view: what the model did at the last whole token before the cursor. Each layer's attention heads
// (click one to see what it looks at, in the tokens), its FFN neurons (hover one for what it pushes the guess
// towards), and what the model would guess after that layer.

const POS = [232, 89, 12], NEG = [28, 126, 214];
function rgb(c) {
  const m = getComputedStyle(document.body).getPropertyValue(c).trim().match(/[0-9a-f]{2}/gi);
  return m ? m.map((x) => parseInt(x, 16)) : [255, 255, 255];
}
const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
const css = (c) => `rgb(${c.join(',')})`;
const show1 = (t) => t.replace(/\n/g, '↵').replace(/^ /, '·');

/**
 * The view in the page's elements `tokens`, `layers` and `info`. `askNeuron(layer, index)` asks the worker what a
 * neuron pushes towards; its answer goes to `neuron`.
 */
export function modelView({ tokens: viewTokens, layers: layersEl, info: neuronInfo, askNeuron }) {
  const neuronCache = new Map();
  let view = null, head = null, hovered = null;

  function drawView(v) {
    view = v;
    if (!head || head[0] >= v.layers) head = [v.layers - 1, 0];
    const bg = rgb('--card'), ink = rgb('--accent');
    layersEl.replaceChildren();
    for (const t of ['layer', 'heads', 'neurons', 'would guess']) {
      const d = document.createElement('div');
      d.className = 'head-row' + (t === 'would guess' ? ' lens-head' : '');
      d.textContent = t;
      layersEl.append(d);
    }
    for (let l = 0; l < v.layers; l++) {
      const label = document.createElement('div');
      label.className = 'label';
      label.textContent = l + 1;
      const heads = document.createElement('div');
      heads.className = 'heads';
      for (let h = 0; h < v.heads; h++) {
        const a = v.attn[l * v.heads + h];
        const focus = Math.max(...a);
        const b = document.createElement('button');
        b.type = 'button';
        b.title = `Layer ${l + 1}, head ${h + 1}: strongest attention ${(focus * 100).toFixed(0)}% on "${v.tokens[a.indexOf(focus)]}"`;
        b.style.background = css(mix(bg, ink, focus));
        b.classList.toggle('on', head[0] === l && head[1] === h);
        b.addEventListener('click', () => { head = [l, h]; drawView(view); });
        heads.append(b);
      }
      // One pixel per neuron, stretched to the row.
      const c = document.createElement('canvas');
      c.width = v.neurons;
      c.height = 1;
      const ctx = c.getContext('2d');
      const img = ctx.createImageData(v.neurons, 1);
      const row = v.ffn.subarray(l * v.neurons, (l + 1) * v.neurons);
      const max = Math.max(1e-6, ...row.map(Math.abs));
      row.forEach((a, j) => {
        const px = mix(bg, a >= 0 ? POS : NEG, Math.pow(Math.abs(a) / max, 0.7));
        img.data.set([...px, 255], j * 4);
      });
      ctx.putImageData(img, 0, 0);
      const at = (e) => Math.min(v.neurons - 1, Math.floor((e.offsetX / c.clientWidth) * v.neurons));
      c.addEventListener('mousemove', (e) => hover(l, at(e)));
      c.addEventListener('click', (e) => hover(l, at(e)));
      const lens = document.createElement('div');
      lens.className = 'lens';
      const [[t, p], ...rest] = v.lens[l];
      lens.textContent = `${show1(t)} ${Math.round(p * 100)}% `;
      const more = document.createElement('small');
      more.textContent = rest.map(([t]) => show1(t)).join(' ');
      lens.append(more);
      lens.title = v.lens[l].map(([t, p]) => `"${t}" ${(p * 100).toFixed(1)}%`).join(', ');
      layersEl.append(label, heads, c, lens);
    }
    // The tokens, shaded by what the chosen head attends to.
    const a = v.attn[head[0] * v.heads + head[1]];
    const from = Math.max(0, v.tokens.length - 60);
    viewTokens.replaceChildren(...v.tokens.slice(from).map((t, i) => {
      const s = document.createElement('span');
      s.textContent = show1(t);
      const w = a[from + i] ?? 0;
      s.style.background = css(mix(bg, ink, Math.min(1, w * 1.5)));
      if (w > 0.45) s.style.color = 'var(--accent-text)';
      s.title = `layer ${head[0] + 1}, head ${head[1] + 1}: ${(w * 100).toFixed(1)}% of its attention`;
      if (from + i === v.tokens.length - 1) s.classList.add('last');
      return s;
    }));
    if (hovered) showNeuron();
  }

  function hover(l, j) {
    hovered = [l, j];
    const key = `${l}:${j}`;
    if (!neuronCache.has(key)) askNeuron(l, j);
    showNeuron();
  }

  function showNeuron() {
    if (!hovered || !view) return;
    const [l, j] = hovered;
    const a = view.ffn[l * view.neurons + j];
    const info = neuronCache.get(`${l}:${j}`);
    const code = (ws) => ws.map((w) => `<code>${show1(w).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c])}</code>`).join(' ');
    neuronInfo.innerHTML = `<b>Layer ${l + 1}, neuron ${j + 1}</b>: ${a.toFixed(2)}` +
      (info ? `<br>Firing pushes towards ${code(info.up)}; away from ${code(info.down)}` : '<br>…');
  }

  return {
    draw: drawView,
    /** What a neuron pushes towards, from the worker. */
    neuron(data) {
      neuronCache.set(`${data.layer}:${data.index}`, data);
      showNeuron();
    },
    /** Forgets everything (another model). */
    clear() {
      neuronCache.clear();
      view = null;
    },
    note(message) {
      neuronInfo.textContent = message;
    },
  };
}
