// Runs the guesser off the page's thread: posts {ready, ...} once loaded, then answers
// {kind: 'suggest', text, temperature} (text: before the cursor) with {kind, words, ms}, and
// {kind: 'continue', text, temperature, words} with {kind, text, ms} (what it wrote). With `inspect`, a
// suggestion also brings the model view (see Guesser.view); {kind: 'neuron', layer, index} gets what a neuron
// pushes towards. The first message is {kind: 'load', model, gpu}: the model file's URL, and with gpu it runs on
// the GPU (WebGPU) where it can; {ready} says whether it does (gpu) or why not (gpuError).
import { loadGuesser } from './guesser.js';

let ready = null;

onmessage = async ({ data }) => {
  if (data.kind === 'load') {
    ready = loadGuesser(data.model, { gpu: data.gpu });
    ready.then(
      (g) => postMessage({ ready: true, bytes: g.bytes, simd: g.simd, gpu: g.gpu, gpuError: g.gpuError, params: params(g.meta.config, g.meta.hash), teacher: g.meta.teacher }),
      (e) => postMessage({ error: String(e) }),
    );
    return;
  }
  try {
    const g = await ready;
    const { kind, text, temperature } = data;
    if (kind === 'continue') postMessage({ kind, ...(await g.continueText(text, { temperature, words: data.words })) });
    else if (kind === 'neuron') postMessage({ kind, layer: data.layer, index: data.index, ...g.neuron(data.layer, data.index) });
    else postMessage({ kind, ...(await g.suggest(text, { temperature, inspect: data.inspect })) });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};

// A hashed student stores only the rows its embedding table is computed from.
function params(c, hash) {
  const hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
  const kv = (c.num_key_value_heads ?? c.num_attention_heads) * hd;
  const layer = 2 * c.hidden_size * (c.num_attention_heads * hd + kv) + 3 * c.hidden_size * c.intermediate_size + 2 * c.hidden_size;
  const embed = hash ? hash.buckets + Math.min(hash.own, c.vocab_size) : c.vocab_size;
  return embed * c.hidden_size + c.num_hidden_layers * layer + c.hidden_size;
}
