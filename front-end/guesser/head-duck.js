// The header duck of every page (chat, packages, guesser), shared like guesser.js. Idle, it bobs (CSS) and now and then blinks (sometimes twice), squints happily, looks
// wide-eyed or droops sleepily. It also reacts to the chat: wide-eyed when a question is sent, squinting (=)
// while the reply is written, happy (^) when it's done, x on an error. It dozes
// off with a z after a minute with nothing happening (waking wide-eyed), and quacks when tapped. Only the eye
// and the z change, all within 8 columns, so the duck keeps its shape and the header never shifts. At night
// (9 pm to 6 am, the reader's clock) a moon sits by it and it dozes off sooner; in the morning the moon goes
// and, if it was asleep, it wakes up happy. Its styles come with it, so a page only calls headDuck(); the
// chat also tells it about questions and replies (asked, done, failed).
const HEAD = ['  __', '<(o )___', ' ( ._> /', "  `---'"];
const DOZE_MS = 60_000, NIGHT_DOZE_MS = 20_000;
const isNight = () => {
  const h = new Date().getHours();
  return h >= 21 || h < 6;
};

const STYLE = `
  header { position: relative; }
  header .duck { cursor: pointer; user-select: none; -webkit-tap-highlight-color: transparent; width: 8ch;
    animation: duck-bob 3.2s ease-in-out infinite; }
  @keyframes duck-bob { 0%, 100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-2px) rotate(-1.5deg); } }
  .quack { position: absolute; left: 2px; top: -18px; font-size: 0.75rem; font-weight: 600; color: var(--accent);
    pointer-events: none; animation: duck-quack 1s ease-out forwards; }
  @keyframes duck-quack { 0% { opacity: 0; transform: translateY(4px); } 20% { opacity: 1; } 100% { opacity: 0; transform: translateY(-6px); } }
  .moon { position: absolute; left: 58px; top: -17px; font-size: 0.9rem; color: var(--muted); pointer-events: none;
    animation: duck-moon 4s ease-in-out infinite; }
  @keyframes duck-moon { 0%, 100% { opacity: 0.55; } 50% { opacity: 0.9; } }
  @media (prefers-reduced-motion: reduce) { header .duck, .quack, .moon { animation: none; } }
`;

export function headDuck(el = document.querySelector('header .duck')) {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const style = document.createElement('style');
  style.textContent = STYLE;
  document.head.append(style);
  let night = isNight(), moon = null;
  let mode = 'idle', playing = 0, z = 0, zTimer = 0, idleTimer = 0, lastActive = performance.now();
  const resting = () => (mode === 'writing' ? '=' : mode === 'asleep' ? '_' : 'o');
  const show = (eye = resting()) => {
    const lines = [...HEAD];
    lines[1] = HEAD[1].replace('o', eye);
    if (mode === 'asleep') {
      const top = [...HEAD[0].padEnd(8)];
      top[still.matches ? 6 : 5 + (z % 3)] = z % 2 ? 'Z' : 'z';
      lines[0] = top.join('');
    }
    el.textContent = lines.join('\n');
  };
  // A run of [eye, ms] steps, then back to resting. A new run cuts off the one playing.
  const play = (steps) => {
    const me = ++playing;
    const step = (i) => {
      if (me !== playing) return;
      if (i === steps.length) return ((playing = 0), show());
      show(steps[i][0]);
      setTimeout(() => step(i + 1), steps[i][1]);
    };
    step(0);
  };
  const moves = [
    [8, [['-', 140]]],
    [3, [['-', 120], ['o', 160], ['-', 120]]],
    [2, [['^', 1100]]],
    [2, [['O', 700], ['o', 200], ['-', 120]]],
    [1, [['.', 500], ['_', 900], ['.', 300], ['-', 120]]],
  ];
  const total = moves.reduce((n, [w]) => n + w, 0);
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
      let r = Math.random() * total;
      play(moves.find(([w]) => (r -= w) < 0)[1]);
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
      moon.className = 'moon';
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
    const q = document.createElement('span');
    q.className = 'quack';
    q.textContent = 'quack!';
    el.parentElement.append(q);
    setTimeout(() => q.remove(), 1000);
  });
  // Anything the reader does keeps it awake, or wakes it.
  for (const ev of ['pointerdown', 'keydown', 'touchstart', 'wheel']) addEventListener(ev, () => duck.active(), { passive: true });
  show();
  showMoon();
  idle();
  return duck;
}
