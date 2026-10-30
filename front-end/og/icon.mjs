// The site's icon: the duck as pixel art on a 16 x 16 grid (# body, b beak), drawn as squares so it stays sharp at
// 16 px and needs no font (the ASCII duck set in text came out as a smudge in Google's results). Writes favicon.svg
// (rounded corners) and og/icon.svg (square, the source of apple-touch-icon.png, since iOS rounds its own); the
// PNG and favicon.ico commands are in front-end/README.md. Run: node front-end/og/icon.mjs
import { writeFileSync } from 'node:fs';

const DUCK = `
................
................
....####........
...######.......
...##.###.......
.bb######.......
..b######.....#.
....#####....##.
...###########..
..#############.
..#############.
..############..
...##########...
.....######.....
................
................`.trim().split('\n');

// The squares of character `c`, a run along a row at a time.
const path = (c) => {
  let d = '';
  DUCK.forEach((row, y) => {
    for (let x = 0; x < row.length; ) {
      if (row[x] !== c) {
        x++;
        continue;
      }
      let w = 0;
      while (row[x + w] === c) w++;
      d += `M${x} ${y}h${w}v1h-${w}z`;
      x += w;
    }
  });
  return d;
};

const svg = (rx) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges"><rect width="16" height="16"${rx ? ` rx="${rx}"` : ''} fill="#0b0e12"/><path fill="#00d892" d="${path('#')}"/><path fill="#ffb23f" d="${path('b')}"/></svg>\n`;

writeFileSync(new URL('../favicon.svg', import.meta.url), svg(3));
writeFileSync(new URL('icon.svg', import.meta.url), svg(0));
