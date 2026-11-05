// The site's progress meters (site.css's .meter: a frame with a fill drawn in blocks). However often and unevenly the
// figures come (a download reports every 64 KB piece, thousands a second from the browser's cache, then nothing
// through a stall), the fill is drawn once a frame, gliding to the latest figure and never going back. Setting the
// width on every piece behind a CSS transition, as before, restarted the transition before it could begin: in a
// 10 s download the bar stood still in 568 of 581 frames and moved in 12 jumps of up to 44 px.
// With no figure (set(null)) the meter shows work of no known length: its blocks march (still, with reduced motion).
// The fill is drawn in whole blocks (site.css: BLOCK px of fill, GAP px between), so a block appears at once instead
// of growing from a sliver as the figure creeps up (2026-11-05; the user: "they look weird when going up").
// To a screen reader it is a progress bar (role progressbar, its figure as aria-valuenow; none while busy).
const TAU = 0.12; // s: how quickly the fill catches up (95% of a gap in about 0.35 s)
const BLOCK = 5, GAP = 2; // px: as site.css's .meter div draws them
const live = new Set();
let frame = 0, last = 0;

function tick(now) {
  const k = 1 - Math.exp(-Math.min(0.1, (now - last) / 1000) / TAU);
  last = now;
  for (const m of live) {
    m.shown += (m.target - m.shown) * k;
    if (m.target - m.shown < 0.0005) {
      m.shown = m.target;
      live.delete(m);
    }
    m.draw();
  }
  frame = live.size ? requestAnimationFrame(tick) : 0;
}

export class Meter {
  /** The meter of `el` (a .meter with its fill inside), made once. */
  static of(el) {
    return (el._meter ??= new Meter(el));
  }

  constructor(el) {
    Object.assign(this, { el, fill: el.firstElementChild, target: 0, shown: 0, said: null });
    if (!el.hasAttribute('role') && el.getAttribute('aria-hidden') !== 'true') el.setAttribute('role', 'progressbar');
    el.setAttribute('aria-valuemin', '0');
    el.setAttribute('aria-valuemax', '100');
  }

  /** What a screen reader is given: the figure (a whole percent, only when it changes), or none while busy. */
  tell(f) {
    const v = f === null ? null : Math.round(100 * f);
    if (v === this.said) return;
    this.said = v;
    if (v === null) this.el.removeAttribute('aria-valuenow');
    else this.el.setAttribute('aria-valuenow', String(v));
  }

  /** `f` from 0 to 1, or null for work of no known length. Never back, unless `restart` (drawn there at once). */
  set(f, { restart = false } = {}) {
    if (f === null) {
      this.tell(null);
      live.delete(this);
      this.el.classList.add('busy');
      this.fill.style.width = '';
      return;
    }
    if (this.el.classList.contains('busy')) {
      this.el.classList.remove('busy');
      restart = true;
    }
    f = Math.min(1, Math.max(0, f));
    if (restart) {
      live.delete(this);
      this.shown = this.target = f;
      this.tell(f);
      return this.draw();
    }
    if (f <= this.target) return;
    this.target = f;
    this.tell(f);
    live.add(this);
    if (!frame) {
      last = performance.now();
      frame = requestAnimationFrame(tick);
    }
  }

  draw() {
    // Whole blocks of the room inside the frame (its padding and border are outside the fill); at 1, the whole room.
    const room = this.el.clientWidth - 2;
    if (!(room > 0)) {
      this.fill.style.width = `${(100 * this.shown).toFixed(2)}%`;
      return;
    }
    const blocks = Math.floor((this.shown * room + GAP) / (BLOCK + GAP));
    this.fill.style.width = this.shown >= 1 ? '100%' : `${Math.max(0, blocks * (BLOCK + GAP) - GAP)}px`;
  }
}

/** A new meter's element (its fill inside), with `cls` added and `label` for screen readers. */
export function meterElement(cls = '', label = '') {
  const el = document.createElement('div');
  el.className = `meter ${cls}`.trim();
  if (label) el.setAttribute('aria-label', label);
  el.append(document.createElement('div'));
  return el;
}
