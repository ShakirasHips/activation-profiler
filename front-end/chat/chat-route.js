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

// Pasted code (2026-11-03). The router reads words, and the embedder weights a domain's words up, so JavaScript whose
// names are a domain's went to that domain ("let total = price + price * tax / 100 * qty" to finance, "if (dogAge ===
// '3')" to pets) and much else to the base. What the code itself is says which web package answers. Each list: what
// marks that language in a message; another language's code (Python, Java, C, ...) is none of the web packages'.
const JS = [
  /```[ \t]*(js|javascript|jsx|ts|typescript)\b/i, /\b(const|let|var)\s+[A-Za-z_$][\w$]+\s*=/, /\([^()\n]*\)\s*=>|\b[\w$]+\s*=>\s*([{(]|[\w$]+\s*[.*+\-/%(<>=?])/,
  /[^=!<>]={3}[^=]|!==/, /\bconsole\.\w+\(/, /\bdocument\.(getElementById|querySelector|querySelectorAll|createElement|body|addEventListener|write|title|cookie)\b/,
  /\b(getElementById|querySelector(All)?|addEventListener|innerHTML|innerText|textContent)\b/, /\bMath\.\w+\(/,
  /\bfunction\s*[\w$]*\s*\([^)]*\)\s*\{/, /<script[\s>]/i, /\b(setTimeout|setInterval|parseInt|parseFloat|requestAnimationFrame)\(/,
  /\.(map|filter|reduce|forEach|push|then)\(/,
];
const CSS = [/```[ \t]*(css|scss)\b/i, /[\w\-.#:\])*]\s*\{[^{}]*?[\w-]+\s*:\s*[^;{}\n]+;/];
const HTML = [/```[ \t]*html\b/i, /<(html|head|body|div|span|button|p|a|ul|ol|li|form|input|img|h[1-6]|section|nav|header|footer|main|table|label|select|textarea|canvas|style)\b[^>]*>/i];
const OTHER = [
  /```[ \t]*(py|python|java|c|cpp|c\+\+|cs|csharp|go|rust|rb|ruby|php|sql|sh|bash|swift|kotlin|r)\b/i, /^\s*(def|import|from)\s+\w+/m,
  /\bprint\(/, /\b(public|private|protected)\s+(static\s+)?(void|int|String|class)\b/, /#include\b/, /\busing\s+System\b/, /\bSystem\.out\./,
];

/** The web package the code in `text` (a user's message) is for: 'js' for JavaScript (or a page with a script),
 *  'css' for a stylesheet, 'html' for markup; null for no code, or another language's. */
export function pastedCode(text) {
  if (!text || OTHER.some((r) => r.test(text))) return null;
  if (JS.some((r) => r.test(text))) return 'js';
  if (CSS.some((r) => r.test(text))) return 'css';
  if (HTML.some((r) => r.test(text))) return 'html';
  return null;
}
