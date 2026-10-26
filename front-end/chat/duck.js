// ASCII duck scenes shown under the chat's reply while it is written. Each scene maps a frame number to a
// picture of the pond: four rows above the water and the water row, all POND characters wide, so the
// element never changes size. ascii only, so every row lines up in any monospace font.

export const POND = 24;
const ROWS = 4;

const RIGHT = ['    __   ', ' ___( o)>', ' \\ <_. ) ', "  `---'  "];
const LEFT = ['   __    ', ' <(o )___', '  ( ._> /', "   `---' "];
const CHICK_LEFT = "<(')";
const CHICK_RIGHT = "(')>";
const W = RIGHT[0].length;

// Rows above the water, with sprites drawn in at (x, y); anything off the pond is clipped, and spaces in a
// sprite are see-through.
function pond() {
  return Array.from({ length: ROWS }, () => Array(POND).fill(' '));
}
function draw(rows, sprite, x, y) {
  sprite.forEach((line, dy) => {
    const r = rows[y + dy];
    if (!r) return;
    for (let k = 0; k < line.length; k++) {
      const c = x + k;
      if (line[k] !== ' ' && c >= 0 && c < POND) r[c] = line[k];
    }
  });
}
const blinking = (sprite, i) => (i % 23 === 0 ? sprite.map((l) => l.replace('o', '-')) : sprite);
const water = (i) => Array.from({ length: POND }, (_, k) => ' ~ -'[(k + i) % 4]).join('');
const picture = (rows, i, sea = water(i)) => [...rows.map((r) => r.join('')), sea].join('\n');

// Back and forth across the pond, turning at each end.
function swim(i) {
  const span = POND - W, step = i % (2 * span), right = step < span;
  const rows = pond();
  draw(rows, blinking(right ? RIGHT : LEFT, i), right ? step : 2 * span - step, 0);
  return picture(rows, i);
}

// A duck and two ducklings cross from right to left, then come round again.
function ducklings(i) {
  const track = POND + W + 12, x = POND - (i % track);
  const rows = pond();
  draw(rows, blinking(LEFT, i), x, 0);
  draw(rows, [CHICK_LEFT], x + W + 1 + ((i >> 1) % 2), 3);
  draw(rows, [CHICK_LEFT], x + W + 6, 3);
  return picture(rows, i);
}

// Sits, ducks under (bubbles come up), and pops back up with a splash.
function dive(i) {
  const t = i % 30, x = 7;
  const rows = pond();
  const depth = t < 8 ? 0 : t < 10 ? 1 : t < 12 ? 2 : t < 20 ? 4 : t < 21 ? 2 : t < 22 ? 1 : 0;
  draw(rows, blinking(RIGHT, i), x, depth);
  if (t >= 12 && t < 20) {
    const b = t - 12;
    draw(rows, ['o'], x + 4 + (b % 2), 3 - (b % 4));
    if (b > 1) draw(rows, ['.'], x + 6, 3 - ((b + 2) % 4));
  }
  if (t >= 20 && t < 23) draw(rows, ["\\ ' /"], x + 2, 0);
  return picture(rows, i);
}

// Asleep, with z's drifting up from its head.
function sleep(i) {
  const rows = pond(), x = 6;
  draw(rows, RIGHT.map((l) => l.replace('o', '-')), x, 0);
  for (let k = 0; k < 3; k++) {
    const t = (i + 6 * k) % 18;
    if (t < 12) draw(rows, [t < 6 ? 'z' : 'Z'], x + 10 + (t >> 2), 2 - (t >> 2));
  }
  return picture(rows, i, water(i >> 1));
}

// Paddles in place and quacks now and then.
function quack(i) {
  const t = i % 16, rows = pond(), x = 11;
  draw(rows, blinking(LEFT, i), x + ((i >> 2) % 2), 0);
  if (t >= 6 && t < 12) draw(rows, [t < 9 ? 'quack!' : 'quack'], x - 6, 1);
  return picture(rows, i);
}

export const scenes = { swim, ducklings, dive, sleep, quack };

// A different scene from the one before.
let last = null;
export function pickScene() {
  const names = Object.keys(scenes).filter((n) => n !== last);
  last = names[Math.floor(Math.random() * names.length)];
  return scenes[last];
}

// The page's header duck, idle: it bobs (CSS) and does things with its eye now and then: a blink (sometimes
// two), a happy squint, a wide-eyed look, a sleepy droop. Only the eye changes, so the duck keeps its shape.
const HEAD = ['  __', '<(o )___', ' ( ._> /', "  `---'"];

export function idleDuck(el, still) {
  const show = (eye = 'o') => (el.textContent = HEAD.map((l) => l.replace('o', eye)).join('\n'));
  // A run of [eye, ms] steps, then back to open and a pause before the next.
  const play = (steps) => {
    const [eye, ms] = steps[0] ?? ['o', 0];
    show(eye);
    setTimeout(() => (steps.length > 1 ? play(steps.slice(1)) : (show(), next())), ms);
  };
  const moves = [
    [8, [['-', 140]]],
    [3, [['-', 120], ['o', 160], ['-', 120]]],
    [2, [['^', 1100]]],
    [2, [['O', 700], ['o', 200], ['-', 120]]],
    [1, [['.', 500], ['_', 900], ['.', 300], ['-', 120]]],
  ];
  const total = moves.reduce((n, [w]) => n + w, 0);
  function act() {
    if (still.matches || document.hidden) return next();
    let r = Math.random() * total;
    play(moves.find(([w]) => (r -= w) < 0)[1]);
  }
  const next = () => setTimeout(act, 2500 + Math.random() * 4000);
  show();
  next();
}
