// The header duck of every page (chat, packages, guesser), shared like guesser.js. Idle, it bobs (CSS), and every
// few seconds does something small: blinks (sometimes twice), squints happily, looks wide-eyed, droops sleepily,
// yawns, sneezes, gazes up at a twinkling star, ruffles its wing or sings a couple of notes; at night a shooting
// star sometimes crosses above the heading. It also reacts to the chat: wide-eyed when a question is sent,
// squinting (=) while the reply is written, happy (^) when it's done, x on an error. It dozes off with a z after
// a minute with nothing happening (waking wide-eyed), and quacks when tapped. Only single characters change, all
// within 8 columns, so the duck keeps its shape and the header never shifts. At night (9 pm to 6 am, the
// reader's clock) a moon sits by it and it dozes off sooner; in the morning the moon goes and, if it was asleep,
// it wakes up happy. Its styles come with it, so a page only calls headDuck(); the chat also tells it about
// questions and replies (asked, done, failed).
const HEAD = ['  __', '<(o )___', ' ( ._> /', "  `---'"];
const DOZE_MS = 60_000, NIGHT_DOZE_MS = 20_000;
const isNight = () => {
  const h = new Date().getHours();
  return h >= 21 || h < 6;
};

const STYLE = `
  header { position: relative; }
  header .duck { cursor: pointer; user-select: none; -webkit-tap-highlight-color: transparent; width: 8ch;
    transform-origin: 50% 85%; animation: duck-bob 4.6s linear infinite; }
  /* Floating: it rises and settles about a point at the waterline, tipping nose down while it lifts and tail
     down while it settles (level at the top and bottom), with a little drift, so it rides the water. Sampled
     from sine curves at twelve points with linear timing, so it moves fastest mid-rise rather than pausing. */
  @keyframes duck-bob {
    0%, 100% { transform: translate(0.2px, 0px) rotate(0deg); }
    8.3% { transform: translate(0.32px, -0.16px) rotate(-0.65deg); }
    16.7% { transform: translate(0.35px, -0.6px) rotate(-1.13deg); }
    25% { transform: translate(0.29px, -1.2px) rotate(-1.3deg); }
    33.3% { transform: translate(0.15px, -1.8px) rotate(-1.13deg); }
    41.7% { transform: translate(-0.03px, -2.24px) rotate(-0.65deg); }
    50% { transform: translate(-0.2px, -2.4px) rotate(0deg); }
    58.3% { transform: translate(-0.32px, -2.24px) rotate(0.65deg); }
    66.7% { transform: translate(-0.35px, -1.8px) rotate(1.13deg); }
    75% { transform: translate(-0.29px, -1.2px) rotate(1.3deg); }
    83.3% { transform: translate(-0.15px, -0.6px) rotate(1.13deg); }
    91.7% { transform: translate(0.03px, -0.16px) rotate(0.65deg); }
  }
  .duck-quack { position: absolute; left: 2px; top: -18px; font-size: 0.75rem; font-weight: 600; color: var(--accent);
    pointer-events: none; animation: duck-quack 1s ease-out forwards; }
  @keyframes duck-quack { 0% { opacity: 0; transform: translateY(4px); } 20% { opacity: 1; } 100% { opacity: 0; transform: translateY(-6px); } }
  .duck-moon { position: absolute; left: 58px; top: -17px; font-size: 0.9rem; color: var(--muted); pointer-events: none;
    animation: duck-moon 4s ease-in-out infinite; }
  @keyframes duck-moon { 0%, 100% { opacity: 0.55; } 50% { opacity: 0.9; } }
  .duck-note { position: absolute; left: 4px; top: 4px; font-size: 0.85rem; color: var(--accent); pointer-events: none;
    opacity: 0; animation: duck-note 1.5s ease-out forwards; }
  .duck-note.late { left: 12px; animation-delay: 0.1s; }
  @keyframes duck-note { 0% { opacity: 0; transform: translate(0, 4px); } 25% { opacity: 1; }
    100% { opacity: 0; transform: translate(-10px, -26px) rotate(-12deg); } }
  .duck-shooting { position: absolute; left: 110px; top: -22px; font-size: 0.8rem; color: var(--muted); pointer-events: none;
    opacity: 0; animation: duck-shoot 0.9s ease-in forwards; text-shadow: -6px -2px 2px currentColor; }
  @keyframes duck-shoot { 0% { opacity: 0; transform: translate(0, 0); } 15% { opacity: 1; }
    100% { opacity: 0; transform: translate(180px, 26px); } }
  @media (prefers-reduced-motion: reduce) { header .duck, .duck-quack, .duck-moon { animation: none; } }
`;

export function headDuck(el = document.querySelector('header .duck')) {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const style = document.createElement('style');
  style.textContent = STYLE;
  document.head.append(style);
  let night = isNight(), moon = null;
  let mode = 'idle', playing = 0, z = 0, zTimer = 0, idleTimer = 0, lastActive = performance.now();
  const resting = () => (mode === 'writing' ? '=' : mode === 'asleep' ? '_' : 'o');
  // The duck with its eye, and optionally its beak, its wing and characters in the row above its head.
  const show = (eye = resting(), { beak, wing, top: over } = {}) => {
    const lines = [...HEAD];
    lines[1] = HEAD[1].replace('o', eye);
    if (beak) lines[1] = beak + lines[1].slice(1);
    if (wing) lines[2] = lines[2].replace('._>', wing);
    const top = [...HEAD[0].padEnd(8)];
    if (mode === 'asleep') top[still.matches ? 6 : 5 + (z % 3)] = z % 2 ? 'Z' : 'z';
    for (const [col, c] of Object.entries(over ?? {})) top[col] = c;
    lines[0] = top.join('').trimEnd();
    el.textContent = lines.join('\n');
  };
  // Something that floats off beside the duck (a quack, a note, a shooting star) and goes.
  const float = (text, cls, ms = 1600) => {
    const f = document.createElement('span');
    f.className = cls;
    f.textContent = text;
    el.parentElement.append(f);
    setTimeout(() => f.remove(), ms);
  };
  // A run of [eye, ms, extras] steps, then back to resting. A new run cuts off the one playing.
  const play = (steps) => {
    const me = ++playing;
    const step = (i) => {
      if (me !== playing) return;
      if (i === steps.length) return ((playing = 0), show());
      const [eye, ms, extra = {}] = steps[i];
      show(eye, extra);
      if (extra.float) float(...extra.float);
      setTimeout(() => step(i + 1), ms);
    };
    step(0);
  };
  const moves = [
    [8, [['-', 140]]],
    [3, [['-', 120], ['o', 160], ['-', 120]]],
    [2, [['^', 1100]]],
    [2, [['O', 700], ['o', 200], ['-', 120]]],
    [1, [['.', 500], ['_', 900], ['.', 300], ['-', 120]]],
    // Yawn: droops, opens its beak, closes it with a blink.
    [1.5, [['.', 300], ['-', 900, { beak: '=' }], ['.', 250], ['-', 120]]],
    // Sneeze: squeezes, and a * pops off by its beak.
    [1, [['>', 250], ['>', 180], ['-', 200, { top: { 0: '*' } }], ['o', 250, { top: { 0: '.' } }]]],
    // Stargazing: looks up at a star that twinkles above its head.
    [1.5, [["'", 300], ["'", 350, { top: { 6: '.' } }], ["'", 350, { top: { 6: '+' } }], ["'", 600, { top: { 6: '*' } }],
      ["'", 350, { top: { 6: '+' } }], ['o', 250, { top: { 6: '.' } }], ['-', 120]]],
    // Flutter: ruffles its wing.
    [1.5, [['o', 140, { wing: '.~>' }], ['o', 140], ['o', 140, { wing: '.~>' }], ['o', 140], ['^', 500]]],
    // Sings: happy, with two notes floating off.
    [1.5, [['^', 450, { float: ['\u266A', 'duck-note'] }], ['^', 700, { float: ['\u266B', 'duck-note late'] }], ['^', 600]]],
  ];
  // At night now and then a shooting star crosses above the heading; the duck looks up at it.
  const nightMoves = [[1.5, [["'", 900, { float: ['*', 'duck-shooting', 1000] }], ['^', 600]]]];
  const idle = () => {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      idle();
      if (night !== isNight()) {
        night = !night;
        showMoon();
        if (!night && wake([['^', 1200]])) return;
      }
      if (mode !== 'idle' || playing || document.hidden) return;
      if (performance.now() - lastActive > (night ? NIGHT_DOZE_MS : DOZE_MS)) return sleep();
      if (still.matches) return;
      const all = night ? [...moves, ...nightMoves] : moves;
      let r = Math.random() * all.reduce((n, [w]) => n + w, 0);
      play(all.find(([w]) => (r -= w) < 0)[1]);
    }, 2500 + Math.random() * 4000);
  };
  const sleep = () => {
    mode = 'asleep';
    playing = 0;
    show();
    if (!still.matches) zTimer = setInterval(() => (z++, show()), 700);
  };
  const wake = (face = [['O', 500]]) => {
    if (mode !== 'asleep') return false;
    clearInterval(zTimer);
    mode = 'idle';
    play(face);
    return true;
  };
  const showMoon = () => {
    if (night && !moon) {
      moon = document.createElement('span');
      moon.className = 'duck-moon';
      moon.textContent = '\u263E';
      el.parentElement.append(moon);
    } else if (!night && moon) {
      moon.remove();
      moon = null;
    }
  };
  const duck = {
    // Anything the reader does: keeps it awake, or wakes it.
    active() {
      lastActive = performance.now();
      wake();
    },
    asked() {
      duck.active();
      mode = 'writing';
      play([['O', 600]]);
    },
    done() {
      mode = 'idle';
      lastActive = performance.now();
      play([['^', 1200]]);
    },
    failed() {
      mode = 'idle';
      play([['x', 1500]]);
    },
  };
  el.addEventListener('click', () => {
    if (!wake()) play([['^', 900]]);
    lastActive = performance.now();
    float('quack!', 'duck-quack', 1000);
  });
  // Anything the reader does keeps it awake, or wakes it.
  for (const ev of ['pointerdown', 'keydown', 'touchstart', 'wheel']) addEventListener(ev, () => duck.active(), { passive: true });
  show();
  showMoon();
  idle();
  return duck;
}
