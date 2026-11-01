// The talk screen (chat-app.js opens it with voice mode): the site's duck, big, over the chat. It breathes while it
// listens, its rings swell with the microphone while you talk, its eyes widen as it hears you, it squints while it
// thinks, and its beak moves with the loudness of its own voice while it speaks (voice.levels()). Under it, what
// it is doing, the last thing it heard and the sentence it is saying; tapping the duck while it speaks stops it,
// and End (or Escape) ends voice mode. The conversation goes on in the chat underneath. It doesn't label whose turn
// it is (the duck shows that): the line under it says only what is loading or what went wrong, and the turns are
// read out to screen readers alone.
import { Meter } from './meter.js';

const STYLE = `
  .talk { position: fixed; inset: 0; z-index: 50; display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 22px; padding: 24px 16px calc(24px + env(safe-area-inset-bottom)); background: var(--bg);
    overscroll-behavior: contain; touch-action: manipulation; }
  .talk[hidden] { display: none; }
  .talk-stage { position: relative; width: min(72vw, 300px); aspect-ratio: 1; display: grid; place-items: center;
    cursor: pointer; -webkit-tap-highlight-color: transparent; user-select: none; }
  .talk-ring { position: absolute; inset: 0; border-radius: 50%; border: 1px solid var(--accent); opacity: 0.18;
    transform: scale(var(--s, 1)); will-change: transform; }
  .talk-ring:nth-child(2) { inset: 12%; opacity: 0.32; }
  .talk-ring:nth-child(3) { inset: 24%; opacity: 0.5; background: var(--accent-dim); }
  .talk[data-state="thinking"] .talk-ring:nth-child(1) { border-style: dashed; animation: talk-spin 6s linear infinite; }
  .talk[data-state="loading"] .talk-ring { border-style: dotted; }
  .talk[data-state="error"] .talk-ring { border-color: var(--error); }
  @keyframes talk-spin { to { transform: rotate(360deg) scale(var(--s, 1)); } }
  .talk-duck { position: relative; margin: 0; font: 600 clamp(1.6rem, 7vw, 2.6rem)/1.1 var(--mono); color: var(--strong); }
  /* What is loading or went wrong, and the voice's download meter under it, in room kept for two lines and the meter:
     a line that wraps, or the meter coming and going, would move the duck (the column is centred). */
  .talk-status { min-height: calc(2.8em + 18px); display: flex; flex-direction: column; align-items: center; gap: 8px;
    font-size: 0.8rem; }
  .talk-status .meter { flex: none; width: min(240px, 60vw); min-width: 0; }
  .talk-status .meter.off { visibility: hidden; }
  .talk-state { margin: 0; min-height: 1.4em; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--accent); text-align: center; }
  .talk[data-state="loading"] .talk-state, .talk[data-state="thinking"] .talk-state { color: var(--muted); }
  .talk[data-state="error"] .talk-state { color: var(--error); }
  .talk[data-state="error"] .talk-state, .talk[data-state="loading"] .talk-state { text-transform: none; letter-spacing: 0; max-width: 34em; }
  .talk-captions { width: min(560px, 100%); min-height: 5.5em; display: flex; flex-direction: column; gap: 8px; text-align: center; }
  .talk-captions p { margin: 0; font-size: 0.85rem; overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical;
    -webkit-line-clamp: 3; line-clamp: 3; }
  .talk-captions .you { color: var(--muted); }
  .talk-captions .you:not(:empty)::before { content: "you: "; color: var(--faint); }
  .talk-captions .bot { color: var(--text); }
  .talk-end { min-width: 9rem; }
  .talk-hint { margin: 0; font-size: 0.75rem; color: var(--faint); text-align: center; }
  .talk-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  .talk-notice { margin: 0; font-size: 0.8rem; color: var(--muted); text-align: center; display: flex; gap: 8px;
    align-items: center; justify-content: center; flex-wrap: wrap; }
  .talk-notice[hidden] { display: none; }
  @media (prefers-reduced-motion: reduce) { .talk-ring { transform: none !important; animation: none !important; } }
`;

// The duck's head, as in head-duck.js: the beak is line 1's first character, the eye its third.
const HEAD = ['  __', '<(o )___', ' ( ._> /', "  `---'"];
const EYES = { listening: 'o', hearing: 'O', thinking: '-', speaking: 'o', loading: '.', error: 'x' };
const LABELS = { listening: 'Listening', hearing: 'Hearing you', thinking: 'Thinking', speaking: 'Speaking · tap the duck to stop' };
// The conversation's own states, which aren't written under the duck.
const QUIET = new Set(Object.keys(LABELS));

export class TalkScreen {
  /** `voice`: voice.js's Voice; `end()` when the user ends voice mode; `stop()` when they tap the duck while it speaks. */
  constructor(voice, { end, stop }) {
    Object.assign(this, { voice, s: 'off', smooth: 0, blink: 0, raf: 0 });
    if (!document.getElementById('talk-style')) document.head.append(Object.assign(document.createElement('style'), { id: 'talk-style', textContent: STYLE }));
    const el = (this.el = document.createElement('div'));
    el.className = 'talk';
    el.id = 'talk-screen';
    el.hidden = true;
    el.setAttribute('role', 'dialog');
    el.setAttribute('aria-modal', 'true');
    el.setAttribute('aria-label', 'Voice conversation');
    el.innerHTML = `<div class="talk-stage" title="Tap to stop it speaking"><div class="talk-ring"></div><div class="talk-ring"></div>
      <div class="talk-ring"></div><pre class="talk-duck" aria-hidden="true"></pre></div>
      <div class="talk-status"><p class="talk-state" id="talk-state" aria-live="polite"></p>
        <div class="meter off" aria-hidden="true"><div></div></div></div>
      <p class="talk-sr" id="talk-sr" aria-live="polite"></p>
      <div class="talk-captions"><p class="you"></p><p class="bot"></p></div>
      <p class="talk-notice" id="talk-notice" hidden></p>
      <p class="talk-hint">Just talk, any time. Tap the duck to stop it.</p>
      <button id="talk-end" class="talk-end" type="button">End</button>`;
    document.body.append(el);
    this.duck = el.querySelector('.talk-duck');
    this.rings = [...el.querySelectorAll('.talk-ring')];
    el.querySelector('#talk-end').onclick = end;
    el.querySelector('.talk-stage').onclick = () => this.s === 'speaking' && stop();
    document.addEventListener('keydown', (e) => this.open && e.key === 'Escape' && end());
    this.still = matchMedia('(prefers-reduced-motion: reduce)');
    this.draw();
  }

  get open() {
    return !this.el.hidden;
  }

  show() {
    if (this.open) return;
    this.el.hidden = false;
    this.caption('you', '');
    this.caption('bot', '');
    document.documentElement.style.overflow = 'hidden';
    this.el.querySelector('#talk-end').focus();
    const tick = () => {
      this.draw();
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  hide() {
    if (!this.open) return;
    this.el.hidden = true;
    document.documentElement.style.overflow = '';
    cancelAnimationFrame(this.raf);
  }

  /** What it is doing (`s`), the words for a state that isn't the conversation's own, and how far a download has got. */
  state(s, text, fraction = null) {
    this.s = s;
    this.el.dataset.state = s;
    this.el.querySelector('#talk-state').textContent = QUIET.has(s) ? '' : text || '';
    this.el.querySelector('#talk-sr').textContent = LABELS[s] ?? '';
    const meter = this.el.querySelector('.talk-status .meter'), off = meter.classList.contains('off');
    const on = s === 'loading' && fraction !== null && fraction !== undefined;
    meter.classList.toggle('off', !on);
    // Speech recognition, then the voice: a figure well under the last is the next download.
    if (on) Meter.of(meter).set(fraction, { restart: off || fraction < Meter.of(meter).target - 0.05 });
  }

  /** A note under the captions with a button (`label`, `act`), or none (`text` null). */
  notice(text, label, act) {
    const el = this.el.querySelector('#talk-notice');
    el.hidden = !text;
    el.replaceChildren();
    if (!text) return;
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: label });
    b.onclick = () => {
      el.hidden = true;
      act();
    };
    el.append(text, b);
  }

  /** The last words heard (`who` 'you') or being said ('bot'). */
  caption(who, text) {
    this.el.querySelector(`.talk-captions .${who}`).textContent = text;
  }

  draw() {
    const { input, output } = this.voice.levels();
    const now = performance.now() / 1000;
    // The level the rings follow: the voice while it speaks, else the microphone, else a slow breath.
    let target = this.s === 'speaking' ? output : this.s === 'listening' || this.s === 'hearing' ? input : 0;
    if (this.s === 'listening' || this.s === 'loading') target = Math.max(target, 0.06 + 0.05 * Math.sin(now * 1.6));
    if (this.s === 'thinking') target = 0.1 + 0.08 * Math.sin(now * 3);
    // Quick to rise, slower to fall, so it reads as speech rather than flicker.
    this.smooth += (target - this.smooth) * (target > this.smooth ? 0.5 : 0.15);
    const still = this.still.matches;
    this.rings.forEach((r, i) => r.style.setProperty('--s', still ? 1 : (1 + this.smooth * (0.12 + 0.12 * (2 - i))).toFixed(3)));
    // The beak: shut, half open or open with the voice's loudness; the eye: what it is doing, with a blink now and then.
    const beak = this.s === 'speaking' ? (output > 0.32 ? '<' : output > 0.12 ? '=' : '-') : '<';
    if (now > this.blink + 4 + (this.blink % 3)) this.blink = now;
    const blinking = now - this.blink < 0.15 && (this.s === 'listening' || this.s === 'speaking');
    const eye = blinking ? '-' : EYES[this.s] ?? 'o';
    const lines = HEAD.slice();
    lines[1] = beak + lines[1][1] + eye + lines[1].slice(3);
    const text = lines.join('\n');
    if (this.duck.textContent !== text) this.duck.textContent = text;
  }
}
