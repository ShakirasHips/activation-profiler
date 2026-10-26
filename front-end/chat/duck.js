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

// The page's header duck, idle: it bobs (CSS), blinks every few seconds, sometimes twice, and now and then
// looks the other way for a moment. Both poses are 8 columns wide, so the header never shifts.
const HEAD_LEFT = ['  __', '<(o )___', ' ( ._> /', "  `---'"];
const HEAD_RIGHT = ['   __', '___( o)>', '\\ <_. )', " `---'"];

export function idleDuck(el, still) {
  let facing = HEAD_LEFT, eyes = 'o';
  const show = () => (el.textContent = facing.map((l) => l.replace('o', eyes)).join('\n'));
  const later = (f, ms) => setTimeout(f, ms);
  const blink = (then) => {
    eyes = '-';
    show();
    later(() => ((eyes = 'o'), show(), then?.()), 140);
  };
  const next = () => later(act, 2500 + Math.random() * 4000);
  function act() {
    if (still.matches || document.hidden) return next();
    const r = Math.random();
    if (r < 0.2) {
      // Looks the other way, blinks, and turns back.
      facing = HEAD_RIGHT;
      show();
      later(() => blink(() => later(() => ((facing = HEAD_LEFT), show(), next()), 900)), 700);
    } else if (r < 0.4) {
      blink(() => later(() => blink(next), 160));
    } else {
      blink(next);
    }
  }
  show();
  next();
}
