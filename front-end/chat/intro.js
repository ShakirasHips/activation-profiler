// The chat's first visit (chat.html's head sets data-intro: nothing of the chat's in localStorage yet and motion not
// reduced, or ?intro in the address). The heading decodes out of noise: a band of flickering characters sweeps along
// the duck, the heading line, the title and the line about the page, one starting just after another, and leaves
// each character as it is; the dotted rule is drawn and the rest of the page comes up meanwhile, and the duck is
// pleased at the end. About 2 s (?intro=1.5 plays it at 1.5 times the length, ?intro=0.7 quicker).
// Nothing moves: the font is monospaced, spaces stay spaces (so lines wrap where they will), the noise has no
// characters a line may break after (- / ? !), and what the band hasn't reached is there but transparent. A key, tap,
// click or scroll shows it all at once; on a computer it ends in the question box. Once seen (or skipped) it isn't
// shown again (localStorage chat-intro).
const NOISE = '#@&*=^~<>_ABCDEFGHJKLMNPQRSTUVWXYZabdeghkmnpqrsuvwxyz0123456789';
const noise = () => NOISE[Math.floor(Math.random() * NOISE.length)];

/** An element whose text decodes: what is done, the band of noise, and the rest (transparent). */
function prepare(el, { start, ms, band }) {
  const text = el.textContent, done = document.createTextNode('');
  const mess = Object.assign(document.createElement('span'), { className: 'intro-noise' });
  const rest = Object.assign(document.createElement('span'), { className: 'intro-rest', textContent: text });
  el.replaceChildren(done, mess, rest);
  // What it says, for the page to compare with while it is noise (chat-app.js's describeModel).
  el.dataset.text = text;
  // Its ::before (the heading line's "// ") waits for it too.
  el.classList.add('intro-wait');
  return { el, text, done, mess, rest, start, ms, band, at: -1 };
}

/** `p` of the way through `t` (0 to 1): the band's front at that point, noise behind it, all done at 1. False once the
 *  page has written something else there (models/base.json's heading line), which then stays as it is. */
function draw(t, p, flicker) {
  if (!t.rest.isConnected) return false;
  t.el.classList.toggle('intro-wait', p <= 0);
  const n = t.text.length, front = Math.round(p * (n + t.band)), from = Math.max(0, front - t.band), to = Math.min(n, front);
  if (from === t.at && !flicker) return true;
  t.at = from;
  t.done.data = t.text.slice(0, from);
  t.mess.textContent = [...t.text.slice(from, to)].map((c) => (/\s/.test(c) ? c : noise())).join('');
  t.rest.textContent = t.text.slice(to);
  return true;
}

function reveal(t) {
  t.el.classList.remove('intro-wait');
  delete t.el.dataset.text;
  if (t.rest.isConnected) t.el.textContent = t.text;
}

/** `happy`: the header duck's (head-duck.js), once it has all come through. */
export function intro({ happy = null } = {}) {
  const root = document.documentElement;
  if (!root.hasAttribute('data-intro')) return;
  const seen = () => {
    try {
      localStorage.setItem('chat-intro', '1');
    } catch {}
  };
  // Shown already, or nearly (chat.html shows it all 3 s after the page opened, should this never come).
  if (performance.now() > 2500) {
    root.removeAttribute('data-intro');
    return seen();
  }
  const pace = Math.min(4, Math.max(0.25, Number(/[?&]intro=([\d.]+)/.exec(location.search)?.[1]) || 1));
  const header = document.querySelector('header');
  const lede = [...header.querySelectorAll('.lede > span')].find((s) => getComputedStyle(s).display !== 'none') ?? header.querySelector('.lede');
  // When each part starts and how long its band takes to cross it (ms), and how wide the band is (characters).
  const parts = [
    [header.querySelector('.duck'), { start: 0, ms: 630, band: 5 }],
    [header.querySelector('.kicker'), { start: 300, ms: 570, band: 8 }],
    [header.querySelector('h1'), { start: 495, ms: 540, band: 4 }],
    [lede, { start: 705, ms: 1050, band: 14 }],
  ].map(([el, o]) => prepare(el, o));
  const later = [...document.querySelectorAll('main > .status, #log, #form, main > .foot')];
  root.classList.add('intro');
  root.removeAttribute('data-intro');

  const t0 = performance.now();
  const end = Math.max(...parts.map((t) => t.start + t.ms)) + 180;
  let over = false, frame = 0, ruled = false, up = false, flick = 0;
  const step = (now) => {
    if (over) return;
    const ms = (now - t0) / pace;
    // The noise changes every other frame: every frame is a blur.
    const flicker = (flick++ & 1) === 0;
    for (const t of parts) draw(t, Math.min(1, Math.max(0, (ms - t.start) / t.ms)), flicker);
    if (!ruled && ms > 225) {
      ruled = true;
      header.classList.add('ruled');
    }
    if (!up && ms > 570) {
      up = true;
      later.forEach((el, k) => {
        el.style.transitionDelay = `${k * 100}ms`;
        el.classList.add('intro-up');
      });
    }
    if (ms >= end) return finish(true);
    frame = requestAnimationFrame(step);
  };

  const EVENTS = ['pointerdown', 'keydown', 'wheel', 'touchstart'];
  function finish(atEnd = false) {
    if (over) return;
    over = true;
    cancelAnimationFrame(frame);
    for (const t of parts) reveal(t);
    root.classList.remove('intro');
    header.classList.remove('ruled');
    for (const el of later) {
      el.classList.remove('intro-up');
      el.style.transitionDelay = '';
    }
    for (const e of EVENTS) removeEventListener(e, skip, true);
    document.removeEventListener('visibilitychange', skip);
    seen();
    if (!atEnd) return;
    happy?.();
    // On a computer, it ends in the question box.
    if (matchMedia('(pointer: fine)').matches && document.activeElement === document.body) document.getElementById('input')?.focus({ preventScroll: true });
  }
  const skip = () => finish();
  for (const e of EVENTS) addEventListener(e, skip, { capture: true, passive: true });
  document.addEventListener('visibilitychange', skip);
  frame = requestAnimationFrame(step);
}
