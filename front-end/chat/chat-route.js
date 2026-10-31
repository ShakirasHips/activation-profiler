// The router's half that runs on the device: the conversation's user turns embedded with the router's embedder
// (potion-base-8M at 4 bits; `../embedder/embedder.js` reads it and tokenizes exactly as Hugging Face does), as the profiler's `router.rs`
// embeds them. Only the vectors go to the server's POST /route (`back-end/router-core`), never the text; or, when
// packages are picked on the device, nowhere (route-local.js scores them here).
import { parseModel, embed } from '../embedder/embedder.js';

export { parseModel };

// Each earlier turn weighted `decay` times the next, so the latest counts most and a short reply ("yes, why?")
// keeps the topic of what came before; `decay` 0 is the latest turn alone. Normalised.
function embedTurns(model, turns, decay) {
  const v = new Float32Array(model.dims);
  let w = 1;
  for (let i = turns.length - 1; i >= 0 && w >= 1e-3; i--, w *= decay) {
    const e = embed(model, turns[i]);
    for (let d = 0; d < v.length; d++) v[d] += w * e[d];
  }
  const n = Math.hypot(...v);
  if (n > 0) for (let d = 0; d < v.length; d++) v[d] /= n;
  return v;
}

// Five decimals keep every pick and score of the full vectors, at half the request's size.
const round = (v) => Array.from(v, (x) => Math.round(x * 1e5) / 1e5);

/** The conversation's vectors for `turns` (the user turns, oldest first), given router.json's settings: `context`
 *  (earlier turns at `decay`) and `last` (the latest turn alone, or null for a single turn). */
export function routeVectors(model, router, turns) {
  return { context: embedTurns(model, turns, router.decay), last: turns.length > 1 ? embedTurns(model, turns, 0) : null };
}

/** The body of a POST /route for `turns` (the user turns, oldest first), given router.json's settings. */
export function routeRequest(model, router, turns) {
  const { context, last } = routeVectors(model, router, turns);
  return { embedder: router.embedder, context: round(context), last: last && round(last) };
}
