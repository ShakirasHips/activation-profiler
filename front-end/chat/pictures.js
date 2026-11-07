// Pictures for documents (documents.js), 2026-11-06 (the user: "can we add 2d images?"): an icon for each section,
// picked from its heading's words or the emoji the model put in front of it, and the banner's picture (mountains,
// waves, confetti…). Each is a list of shapes, paths of straight lines and cubic curves, drawn the same way in every
// kind of file: PDF operators, SVG for the pages in the browser, and DrawingML for Word and slides (shapes of their
// own, so they stay sharp and need no image files).

import { mix } from './themes.js';

// --- Paths: commands ['M', x, y], ['L', x, y], ['C', x1, y1, x2, y2, x, y], ['Z'] ---

const K = 0.5523; // a quarter circle's control points, as a share of the radius
export const poly = (...pts) => [['M', ...pts[0]], ...pts.slice(1).map((p) => ['L', ...p]), ['Z']];
export const ellipse = (cx, cy, rx, ry) => [['M', cx + rx, cy], ['C', cx + rx, cy + K * ry, cx + K * rx, cy + ry, cx, cy + ry], ['C', cx - K * rx, cy + ry, cx - rx, cy + K * ry, cx - rx, cy], ['C', cx - rx, cy - K * ry, cx - K * rx, cy - ry, cx, cy - ry], ['C', cx + K * rx, cy - ry, cx + rx, cy - K * ry, cx + rx, cy], ['Z']];
export const circle = (cx, cy, r) => ellipse(cx, cy, r, r);
export function rect(x, y, w, h, r = 0) {
  if (!r) return poly([x, y], [x + w, y], [x + w, y + h], [x, y + h]);
  r = Math.min(r, w / 2, h / 2);
  const k = r * (1 - K);
  return [['M', x + r, y], ['L', x + w - r, y], ['C', x + w - k, y, x + w, y + k, x + w, y + r], ['L', x + w, y + h - r], ['C', x + w, y + h - k, x + w - k, y + h, x + w - r, y + h], ['L', x + r, y + h], ['C', x + k, y + h, x, y + h - k, x, y + h - r], ['L', x, y + r], ['C', x, y + k, x + k, y, x + r, y], ['Z']];
}
/** An SVG path's data (M, L, H, V, C, Q, Z, absolute or relative) as commands; Q becomes C. */
export function path(d) {
  const out = [], tokens = d.match(/[a-zA-Z]|-?\d*\.?\d+(?:e-?\d+)?/g);
  let i = 0, cmd = '', x = 0, y = 0, sx = 0, sy = 0;
  const num = () => Number(tokens[i++]);
  while (i < tokens.length) {
    if (/[a-zA-Z]/.test(tokens[i])) cmd = tokens[i++];
    const rel = cmd === cmd.toLowerCase(), C = cmd.toUpperCase();
    const ox = rel ? x : 0, oy = rel ? y : 0;
    if (C === 'Z') { out.push(['Z']); x = sx; y = sy; continue; }
    if (C === 'M') { x = ox + num(); y = oy + num(); sx = x; sy = y; out.push(['M', x, y]); cmd = rel ? 'l' : 'L'; }
    else if (C === 'L') { x = ox + num(); y = oy + num(); out.push(['L', x, y]); }
    else if (C === 'H') { x = ox + num(); out.push(['L', x, y]); }
    else if (C === 'V') { y = oy + num(); out.push(['L', x, y]); }
    else if (C === 'C') { const a = [ox + num(), oy + num(), ox + num(), oy + num(), ox + num(), oy + num()]; out.push(['C', ...a]); [x, y] = a.slice(4); }
    else if (C === 'Q') {
      const qx = ox + num(), qy = oy + num(), ex = ox + num(), ey = oy + num();
      out.push(['C', x + (2 / 3) * (qx - x), y + (2 / 3) * (qy - y), ex + (2 / 3) * (qx - ex), ey + (2 / 3) * (qy - ey), ex, ey]);
      x = ex; y = ey;
    } else throw new Error(`path: no ${cmd}`);
  }
  return out;
}
/** Commands with every point through `f` ([x, y] → [x, y]). */
export const mapPath = (cmds, f) => cmds.map(([c, ...n]) => {
  const out = [c];
  for (let k = 0; k < n.length; k += 2) out.push(...f([n[k], n[k + 1]]));
  return out;
});
/** Commands turned by `deg` degrees about (cx, cy). */
export const turn = (cmds, deg, cx = 50, cy = 50) => {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  return mapPath(cmds, ([x, y]) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c]);
};
const join = (...paths) => paths.flat();

// --- Icons: drawn in a 100 by 100 box, y down; each part [tone, path]: 0 the colour, 1 lighter, 2 pale, -1 darker ---

const rays = (n, cx, cy, r0, r1, half) => join(...Array.from({ length: n }, (_, k) => {
  const a = (2 * Math.PI * k) / n, p = (r, d) => [cx + r * Math.cos(a + d), cy + r * Math.sin(a + d)];
  return poly(p(r0, -half), p(r1, 0), p(r0, half));
}));
export const star = (cx, cy, r0, r1, n = 5) => poly(...Array.from({ length: 2 * n }, (_, k) => {
  const a = -Math.PI / 2 + (Math.PI * k) / n, r = k % 2 ? r1 : r0;
  return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
}));
const pine = (x, base, h) => join(rect(x - 2.5, base - h * 0.16, 5, h * 0.16), ...[0, 1, 2].map((k) => {
  const w = h * 0.62 * (1 - k * 0.24), b = base - h * (0.12 + k * 0.25);
  return poly([x - w / 2, b], [x, b - h * 0.42], [x + w / 2, b]);
}));

export const ICONS = {
  tent: [[0, poly([8, 86], [50, 16], [92, 86])], [2, poly([50, 42], [36, 86], [64, 86])], [-1, rect(4, 84, 92, 6, 3)], [-1, poly([46, 22], [50, 10], [54, 22])]],
  mountain: [[0, poly([4, 86], [36, 28], [52, 54], [66, 38], [96, 86])], [2, poly([36, 28], [27, 44], [34, 40], [39, 46], [45, 41])], [1, poly([66, 38], [60, 48], [66, 45], [72, 49])]],
  tree: [[0, pine(50, 92, 84)]],
  backpack: [[0, rect(22, 24, 56, 68, 14)], [-1, rect(38, 12, 24, 16, 8)], [2, rect(43, 16, 14, 8, 4)], [1, rect(31, 56, 38, 26, 6)], [2, rect(31, 40, 38, 5, 2)]],
  shirt: [[0, poly([30, 14], [42, 14], [50, 22], [58, 14], [70, 14], [92, 32], [81, 46], [72, 38], [72, 88], [28, 88], [28, 38], [19, 46], [8, 32])], [1, poly([42, 14], [50, 22], [58, 14], [54, 14], [50, 18], [46, 14])]],
  pot: [[0, rect(18, 40, 64, 44, 10)], [-1, rect(14, 32, 72, 9, 4)], [-1, rect(43, 22, 14, 11, 4)], [0, rect(6, 46, 14, 7, 3.5)], [0, rect(80, 46, 14, 7, 3.5)], [1, rect(26, 52, 48, 5, 2.5)]],
  cutlery: [[0, join(rect(18, 10, 5, 26, 2.5), rect(26, 10, 5, 26, 2.5), rect(34, 10, 5, 26, 2.5), rect(18, 30, 21, 14, 7), rect(25, 40, 7, 50, 3.5))], [0, join(path('M62 10 C80 18 80 44 72 54 L64 54 Z'), rect(63, 50, 9, 40, 4.5))]],
  cup: [[0, path('M16 32 L72 32 L68 76 C67 84 60 90 52 90 L36 90 C28 90 21 84 20 76 Z')], [0, path('M71 42 C86 40 92 50 89 58 C86 68 76 70 68 67 L69 59 C76 61 82 59 82 54 C82 49 77 48 71 50 Z')], [1, join(path('M32 26 C26 19 38 15 32 6 L37 6 C43 15 31 19 37 26 Z'), path('M50 26 C44 19 56 15 50 6 L55 6 C61 15 49 19 55 26 Z'))]],
  drop: [[0, path('M50 8 C50 8 18 46 18 63 C18 81 32 93 50 93 C68 93 82 81 82 63 C82 46 50 8 50 8 Z')], [2, ellipse(36, 64, 5, 10)]],
  flame: [[0, path('M50 6 C63 26 84 40 80 64 C77 82 64 93 50 93 C36 93 22 83 20 66 C18 50 30 42 35 28 C40 40 44 45 48 47 C51 34 46 20 50 6 Z')], [1, path('M51 48 C59 59 65 67 63 76 C61 85 56 89 50 89 C44 89 38 85 38 77 C38 68 47 62 51 48 Z')]],
  sun: [[0, circle(50, 50, 20)], [1, rays(8, 50, 50, 28, 46, 0.2)]],
  moon: [[0, path('M60 12 C36 14 16 32 16 56 C16 78 36 92 58 90 C72 89 82 82 88 72 C62 76 42 62 42 40 C42 28 49 18 60 12 Z')], [1, star(72, 30, 9, 3.6, 4)]],
  bed: [[0, rect(6, 26, 9, 60, 3)], [0, rect(6, 54, 88, 18, 4)], [0, join(rect(8, 70, 8, 16, 2), rect(84, 70, 8, 16, 2))], [2, rect(18, 42, 20, 13, 6)], [1, rect(38, 42, 56, 13, 4)]],
  firstaid: [[0, rect(12, 22, 76, 64, 14)], [-1, rect(36, 12, 28, 14, 5)], [2, join(rect(43, 34, 14, 40, 3), rect(30, 47, 40, 14, 3))]],
  pill: [[0, turn(rect(32, 12, 36, 76, 18), 45)], [1, turn(path('M32 50 L68 50 L68 70 C68 80 60 88 50 88 C40 88 32 80 32 70 Z'), 45)]],
  soap: [[0, rect(28, 40, 44, 52, 12)], [0, rect(42, 26, 16, 18, 3)], [-1, join(rect(36, 16, 30, 9, 4), rect(60, 16, 16, 6, 3))], [2, rect(36, 56, 28, 18, 4)], [1, join(circle(18, 34, 6), circle(12, 50, 4), circle(84, 40, 5))]],
  bug: [[-1, join(...[44, 58, 72].flatMap((y, k) => [turn(rect(12, y - 2, 24, 4.5, 2), [-20, 0, 20][k], 34, y), turn(rect(64, y - 2, 24, 4.5, 2), [20, 0, -20][k], 66, y)]), turn(rect(36, 6, 3.5, 18, 1.7), -20, 40, 24), turn(rect(61, 6, 3.5, 18, 1.7), 20, 60, 24))], [0, ellipse(50, 60, 20, 28)], [0, circle(50, 28, 12)], [1, rect(48.5, 36, 3, 50, 1.5)]],
  flashlight: [[0, poly([12, 28], [40, 38], [40, 62], [12, 72])], [0, rect(38, 40, 52, 20, 5)], [2, rect(10, 30, 6, 40, 3)], [1, rect(56, 45, 12, 10, 3)]],
  phone: [[0, rect(28, 6, 44, 88, 9)], [2, rect(33, 16, 34, 60, 3)], [2, circle(50, 85, 4)]],
  battery: [[0, rect(10, 30, 70, 40, 7)], [0, rect(80, 40, 10, 20, 3)], [2, poly([50, 34], [32, 54], [46, 54], [40, 66], [60, 46], [46, 46])]],
  map: [[0, poly([8, 20], [36, 12], [64, 20], [92, 12], [92, 80], [64, 88], [36, 80], [8, 88])], [1, poly([36, 12], [64, 20], [64, 88], [36, 80])], [2, path('M50 32 C44 32 40 36 40 42 C40 50 50 60 50 60 C50 60 60 50 60 42 C60 36 56 32 50 32 Z')], [1, circle(50, 42, 3.5)]],
  compass: [[0, circle(50, 50, 42)], [2, circle(50, 50, 33)], [0, poly([50, 20], [58, 50], [42, 50])], [1, poly([42, 50], [58, 50], [50, 80])], [-1, circle(50, 50, 4)]],
  pin: [[0, path('M50 94 C50 94 18 58 18 38 C18 20 32 6 50 6 C68 6 82 20 82 38 C82 58 50 94 50 94 Z')], [2, circle(50, 38, 13)]],
  clipboard: [[0, rect(18, 14, 64, 80, 8)], [2, rect(26, 24, 48, 62, 3)], [-1, rect(36, 8, 28, 14, 5)], [1, join(rect(46, 36, 22, 5, 2), rect(46, 52, 22, 5, 2), rect(46, 68, 22, 5, 2))], [0, join(rect(32, 34, 9, 9, 2), rect(32, 50, 9, 9, 2), rect(32, 66, 9, 9, 2))]],
  calendar: [[2, rect(12, 20, 76, 70, 8)], [0, path('M20 20 L80 20 C84 20 88 24 88 28 L88 40 L12 40 L12 28 C12 24 16 20 20 20 Z')], [-1, join(rect(28, 10, 8, 18, 4), rect(64, 10, 8, 18, 4))], [0, join(...[0, 1, 2].flatMap((r) => [0, 1, 2, 3].map((c) => rect(20 + c * 16, 48 + r * 13, 10, 8, 2))))]],
  clock: [[0, circle(50, 50, 42)], [2, circle(50, 50, 33)], [0, join(rect(46.5, 24, 7, 30, 3.5), rect(47, 46.5, 24, 7, 3.5))], [-1, circle(50, 50, 5)]],
  flag: [[-1, rect(18, 8, 7, 86, 3.5)], [0, path('M25 12 C42 6 54 22 82 14 L82 52 C54 60 42 44 25 50 Z')]],
  target: [[0, circle(50, 50, 42)], [2, circle(50, 50, 32)], [0, circle(50, 50, 22)], [2, circle(50, 50, 12)], [-1, circle(50, 50, 5)]],
  star: [[0, star(50, 53, 44, 19)]],
  // (A dentist's: "Bright Smiles Dental" drew a lightbulb, 2026-11-07.)
  tooth: [[0, path('M30 12 C20 12 14 22 16 36 C18 48 24 54 26 66 C28 80 30 92 36 92 C42 92 42 74 50 74 C58 74 58 92 64 92 C70 92 72 80 74 66 C76 54 82 48 84 36 C86 22 80 12 70 12 C60 12 58 18 50 18 C42 18 40 12 30 12 Z')], [2, ellipse(33, 30, 5, 9)]],
  lightbulb: [[0, path('M50 6 C69 6 82 20 82 38 C82 52 71 58 67 70 L33 70 C29 58 18 52 18 38 C18 20 31 6 50 6 Z')], [-1, join(rect(35, 72, 30, 7, 3), rect(37, 81, 26, 7, 3), rect(43, 90, 14, 5, 2.5))], [2, ellipse(37, 32, 6, 11)]],
  heart: [[0, path('M50 88 C20 66 8 50 8 34 C8 20 20 10 32 10 C41 10 47 16 50 22 C53 16 59 10 68 10 C80 10 92 20 92 34 C92 50 80 66 50 88 Z')], [2, ellipse(29, 32, 6, 9)]],
  money: [[0, rect(6, 26, 88, 48, 7)], [2, circle(50, 50, 13)], [1, join(circle(20, 38, 4), circle(80, 62, 4))], [0, path('M51 41 L49 41 L49 43 C45 44 44 46 44 48 C44 51 47 52 50 53 C52 54 53 54 53 56 C53 57 52 58 50 58 C48 58 46 57 45 56 L44 58 C45 59 47 60 49 60 L49 62 L51 62 L51 60 C55 59 56 57 56 55 C56 52 53 51 50 50 C48 49 47 49 47 47 C47 46 48 45 50 45 C52 45 53 46 54 46 L55 44 C54 43 53 43 51 43 Z')]],
  chart: [[0, rect(14, 56, 14, 30, 2)], [1, rect(34, 40, 14, 46, 2)], [0, rect(54, 26, 14, 60, 2)], [1, rect(74, 14, 14, 72, 2)], [-1, rect(8, 86, 86, 5, 2.5)]],
  briefcase: [[-1, join(rect(36, 16, 28, 7, 3), rect(36, 16, 7, 18, 3), rect(57, 16, 7, 18, 3))], [0, rect(10, 30, 80, 56, 8)], [1, rect(10, 52, 80, 6)], [2, rect(43, 47, 14, 16, 3)]],
  gradcap: [[-1, path('M26 46 L26 68 C36 77 64 77 74 68 L74 46 L50 56 Z')], [0, poly([50, 16], [94, 36], [50, 56], [6, 36])], [1, join(rect(82, 38, 3.5, 28, 1.7), circle(83.7, 68, 5))]],
  book: [[0, path('M47 22 C35 14 21 14 8 18 L8 82 C21 78 35 78 47 86 Z')], [0, path('M53 22 C65 14 79 14 92 18 L92 82 C79 78 65 78 53 86 Z')], [2, join(rect(16, 30, 22, 4, 2), rect(16, 40, 22, 4, 2), rect(16, 50, 22, 4, 2), rect(62, 30, 22, 4, 2), rect(62, 40, 22, 4, 2), rect(62, 50, 22, 4, 2))]],
  people: [[1, join(circle(68, 32, 11), rect(52, 47, 32, 40, 13))], [0, join(circle(36, 28, 13), rect(17, 45, 38, 46, 15))]],
  house: [[0, poly([6, 50], [50, 12], [94, 50], [86, 50], [50, 20], [14, 50])], [0, rect(66, 18, 10, 20)], [0, poly([18, 46], [50, 18], [82, 46], [82, 90], [18, 90])], [2, rect(43, 62, 14, 28, 2)], [2, rect(26, 54, 12, 12, 2)], [2, rect(62, 54, 12, 12, 2)]],
  car: [[0, poly([24, 50], [34, 30], [66, 30], [78, 50])], [0, rect(6, 46, 88, 26, 9)], [2, join(poly([30, 48], [37, 35], [48, 35], [48, 48]), poly([52, 48], [52, 35], [63, 35], [71, 48]))], [-1, join(circle(28, 74, 11), circle(72, 74, 11))], [2, join(circle(28, 74, 4.5), circle(72, 74, 4.5))], [1, join(rect(8, 54, 10, 6, 3), rect(82, 54, 10, 6, 3))]],
  plane: [[0, turn(path('M50 6 C55 6 57 12 57 18 L57 38 L92 58 L92 67 L57 57 L57 76 L68 84 L68 91 L50 86 L32 91 L32 84 L43 76 L43 57 L8 67 L8 58 L43 38 L43 18 C43 12 45 6 50 6 Z'), 45)]],
  suitcase: [[-1, join(rect(36, 14, 28, 7, 3), rect(36, 14, 7, 18, 3), rect(57, 14, 7, 18, 3))], [0, rect(14, 28, 72, 60, 9)], [1, join(rect(28, 28, 7, 60), rect(65, 28, 7, 60))], [-1, join(circle(26, 92, 4), circle(74, 92, 4))]],
  envelope: [[0, rect(8, 22, 84, 58, 7)], [1, poly([12, 26], [50, 56], [88, 26], [88, 32], [50, 62], [12, 32])]],
  pencil: [[0, turn(rect(40, 20, 20, 52), 45)], [2, turn(poly([40, 72], [60, 72], [50, 92]), 45)], [-1, turn(poly([46, 84], [54, 84], [50, 92]), 45)], [1, turn(rect(40, 8, 20, 14, 5), 45)], [-1, turn(rect(40, 19, 20, 5), 45)]],
  wrench: [[0, turn(join(rect(43, 40, 14, 54, 7), path('M37 8 L37 24 L50 32 L63 24 L63 8 C74 12 78 21 76 31 C74 41 64 47 50 47 C36 47 26 41 24 31 C22 21 26 12 37 8 Z')), 45)]],
  shield: [[0, path('M50 6 L86 18 L86 46 C86 68 72 84 50 94 C28 84 14 68 14 46 L14 18 Z')], [2, poly([32, 50], [44, 62], [68, 36], [74, 42], [44, 72], [26, 56])]],
  warning: [[0, path('M45 12 C47 8 53 8 55 12 L93 80 C95 84 92 89 88 89 L12 89 C8 89 5 84 7 80 Z')], [2, join(rect(46, 34, 8, 30, 4), circle(50, 75, 5))]],
  fish: [[0, poly([68, 50], [94, 28], [88, 50], [94, 72])], [0, ellipse(44, 50, 32, 20)], [1, path('M36 32 C42 22 52 22 58 32 Z')], [2, circle(28, 46, 4.5)], [1, path('M44 50 C48 58 48 62 44 68 C52 64 54 56 50 50 Z')]],
  // A flask (a science fair's poster had the party look's gift, 2026-11-07).
  flask: [[0, path('M38 8 L62 8 L62 15 L58 15 L58 40 L84 82 C87 88 84 93 78 93 L22 93 C16 93 13 88 16 82 L42 40 L42 15 L38 15 Z')], [1, path('M29 64 L71 64 L82 83 C84 87 82 90 78 90 L22 90 C18 90 16 87 18 83 Z')], [2, join(circle(42, 76, 4), circle(56, 70, 3), circle(60, 82, 3.5))]],
  // A lemon (a sign's "add a picture of a lemon", 2026-11-07, had no fruit to draw).
  fruit: [[0, path('M10 54 C12 32 32 20 52 20 C72 20 88 32 90 50 C92 53 94 55 96 56 C94 58 91 59 89 61 C84 78 68 86 50 86 C30 86 14 74 10 60 C8 58 5 57 4 56 C6 55 8 55 10 54 Z')], [2, ellipse(38, 40, 11, 6)], [-1, path('M52 21 C56 10 68 5 78 8 C72 17 62 22 52 21 Z')]],
  leaf: [[0, path('M16 84 C14 44 44 14 88 12 C88 54 62 82 22 84 Z')], [1, path('M18 84 C34 64 52 44 78 22 L81 25 C56 47 38 66 22 86 Z')]],
  flower: [[1, join(...[0, 1, 2, 3, 4].map((k) => circle(50 + 22 * Math.cos((k * 2 * Math.PI) / 5 - Math.PI / 2), 46 + 22 * Math.sin((k * 2 * Math.PI) / 5 - Math.PI / 2), 15)))], [-1, rect(48, 66, 4, 30, 2)], [0, circle(50, 46, 12)]],
  paw: [[0, path('M50 50 C64 50 80 64 80 76 C80 86 70 90 62 87 C56 85 54 83 50 83 C46 83 44 85 38 87 C30 90 20 86 20 76 C20 64 36 50 50 50 Z')], [0, join(ellipse(22, 44, 9, 12), ellipse(38, 26, 9, 12), ellipse(62, 26, 9, 12), ellipse(78, 44, 9, 12))]],
  dumbbell: [[-1, rect(20, 46, 60, 8, 3)], [0, join(rect(8, 28, 14, 44, 4), rect(78, 28, 14, 44, 4))], [1, join(rect(22, 34, 9, 32, 3), rect(69, 34, 9, 32, 3))]],
  gift: [[0, rect(16, 42, 68, 48, 4)], [0, rect(10, 30, 80, 15, 3)], [2, join(rect(45, 30, 10, 60), path('M50 30 C40 14 22 14 26 26 C28 30 40 30 50 30 Z'), path('M50 30 C60 14 78 14 74 26 C72 30 60 30 50 30 Z'))]],
  cake: [[0, rect(16, 52, 68, 36, 6)], [2, path('M16 60 C22 52 28 64 34 58 C40 52 46 64 50 58 C56 52 62 64 68 58 C74 52 80 64 84 58 L84 54 C84 52 82 50 78 50 L22 50 C18 50 16 52 16 54 Z')], [1, join(rect(33, 30, 6, 20, 2), rect(47, 30, 6, 20, 2), rect(61, 30, 6, 20, 2))], [-1, join(...[36, 50, 64].map((x) => path(`M${x} 18 C${x + 4} 23 ${x + 3} 28 ${x} 28 C${x - 3} 28 ${x - 4} 23 ${x} 18 Z`)))]],
  music: [[0, join(turn(ellipse(34, 74, 14, 10), -20, 34, 74), rect(42, 14, 7, 60, 2), path('M49 14 C62 20 74 28 72 46 C68 36 60 32 49 32 Z'))]],
  // A price tag (a garage sale's emblem was a cooking pot, from the "kitchenware" in its picture, 2026-11-07).
  tag: [[0, turn(join(poly([8, 32], [62, 32], [92, 50], [62, 68], [8, 68])), -25, 50, 50)], [2, turn(circle(70, 50, 6), -25, 50, 50)], [2, turn(join(rect(18, 44, 30, 4, 2), rect(18, 53, 22, 4, 2)), -25, 50, 50)]],
  // A cookie with its chips ("add a picture of cookies" drew a birthday cake, 2026-11-07).
  cookie: [[0, path('M50 10 C72 10 90 28 90 50 C90 72 72 90 50 90 C28 90 10 72 10 50 C10 28 28 10 50 10 Z')], [2, join(circle(36, 34, 5), circle(60, 30, 4.5), circle(66, 54, 5.5), circle(40, 60, 5), circle(54, 74, 4.5), circle(26, 52, 3.5), circle(72, 72, 3.5))]],
  // A laptop with code on its screen (2026-11-07: a coding club's emblem was a star).
  laptop: [[0, join(rect(18, 22, 64, 44, 5), path('M8 72 L92 72 L86 82 L14 82 Z'))], [2, rect(23, 27, 54, 34, 2)], [0, join(path('M38 38 L31 44 L38 50 L40 48 L35 44 L40 40 Z'), path('M62 38 L69 44 L62 50 L60 48 L65 44 L60 40 Z'), path('M52 36 L55 37 L48 52 L45 51 Z'))]],
  // A lighthouse with its beam (a mystery novel's cover drew an umbrella from its fog).
  lighthouse: [[0, join(poly([42, 34], [58, 34], [64, 88], [36, 88]), rect(40, 22, 20, 12, 2), poly([38, 22], [50, 10], [62, 22]), rect(28, 88, 44, 6, 2))], [2, join(rect(44, 26, 12, 6, 1), poly([40, 52], [60, 52], [61, 60], [39, 60]), poly([38, 72], [62, 72], [63, 80], [37, 80]))], [1, join(poly([60, 24], [96, 14], [96, 34]), poly([40, 24], [4, 14], [4, 34]))]],
  // A carrot, for vegetables (2026-11-07: a farmers market's "basket of vegetables" had none).
  carrot: [[0, path('M30 84 L64 34 C68 28 76 30 78 36 C80 42 76 46 70 50 Z')], [1, join(path('M70 34 C66 22 70 12 76 8 C76 18 74 26 72 32 Z'), path('M74 36 C82 28 90 28 94 30 C88 34 82 38 76 40 Z'), path('M72 34 C74 22 82 16 88 14 C86 22 80 30 74 36 Z'))], [2, join(rect(44, 58, 10, 3, 1.5), rect(52, 47, 9, 3, 1.5))]],
  // A sea turtle from above (2026-11-07: "add a picture of a turtle" had none).
  turtle: [[0, join(ellipse(50, 52, 22, 27), circle(50, 18, 9), turn(ellipse(26, 36, 13, 6), -35, 26, 36), turn(ellipse(74, 36, 13, 6), 35, 74, 36), turn(ellipse(30, 74, 10, 5), 35, 30, 74), turn(ellipse(70, 74, 10, 5), -35, 70, 74), poly([47, 78], [53, 78], [50, 90]))], [2, join(poly([50, 34], [62, 44], [58, 60], [42, 60], [38, 44]), circle(46, 16, 1.6), circle(54, 16, 1.6))]],
  // A long-necked dinosaur (2026-11-07: a dinosaur party's emblem was a clover).
  dinosaur: [[0, join(ellipse(48, 60, 25, 14), path('M60 52 C70 48 74 30 79 19 L89 20 C83 33 79 52 71 62 Z'), ellipse(86, 19, 8, 5), path('M28 55 C17 57 9 64 1 73 C13 71 22 69 31 67 Z'), rect(31, 66, 7, 20, 3), rect(41, 68, 7, 18, 3), rect(53, 68, 7, 18, 3), rect(63, 65, 7, 21, 3))], [2, circle(88, 18, 1.6)]],
  // A guitar, leaning (2026-11-07: "add a picture of a guitar" drew a music note).
  guitar: [[0, turn(join(circle(50, 72, 18), circle(50, 50, 13), rect(46.5, 10, 7, 44, 2), rect(43.5, 3, 13, 11, 3)), 30, 50, 55)], [2, turn(join(circle(50, 62, 6), rect(42, 78, 16, 4, 1.5)), 30, 50, 55)]],
  camera: [[0, rect(8, 30, 84, 56, 9)], [0, rect(32, 18, 30, 16, 5)], [2, circle(50, 58, 19)], [0, circle(50, 58, 11)], [2, rect(72, 38, 12, 7, 3)]],
  cart: [[-1, rect(4, 14, 18, 7, 3.5)], [0, poly([16, 22], [90, 22], [80, 60], [26, 60])], [-1, join(rect(24, 63, 56, 6, 3), circle(32, 80, 7), circle(72, 80, 7))], [2, join(rect(32, 32, 6, 20, 2), rect(48, 32, 6, 20, 2), rect(64, 32, 6, 20, 2))]],
  trash: [[0, join(rect(14, 18, 72, 9, 3), rect(38, 9, 24, 12, 4))], [0, poly([22, 32], [78, 32], [72, 92], [28, 92])], [2, join(rect(36, 42, 5, 40, 2.5), rect(47.5, 42, 5, 40, 2.5), rect(59, 42, 5, 40, 2.5))]],
  globe: [[0, circle(50, 50, 42)], [1, join(path('M30 20 C40 15 54 20 52 30 C50 40 40 38 37 47 C34 56 25 53 20 44 C16 35 20 25 30 20 Z'), path('M60 50 C68 46 79 50 79 61 C79 71 70 80 61 77 C55 75 57 67 53 63 C50 57 53 52 60 50 Z'), path('M62 16 C70 16 78 22 82 30 C74 32 66 28 62 16 Z'))]],
  snowflake: [[0, join(...[0, 60, 120].map((a) => turn(join(rect(46.5, 8, 7, 84, 3.5), turn(rect(46.5, 10, 6, 18, 3), 40, 50, 24), turn(rect(46.5, 10, 6, 18, 3), -40, 50, 24), turn(rect(46.5, 72, 6, 18, 3), 40, 50, 76), turn(rect(46.5, 72, 6, 18, 3), -40, 50, 76)), a)))]],
  umbrella: [[0, path('M8 52 C8 28 26 12 50 12 C74 12 92 28 92 52 C86 46 77 46 71 52 C65 46 56 46 50 52 C44 46 35 46 29 52 C23 46 14 46 8 52 Z')], [-1, join(rect(47, 50, 6, 32), path('M47 80 C47 92 30 92 30 82 L36 82 C36 86 41 86 41 80 Z'), rect(41, 76, 12, 6))], [1, path('M50 12 C40 22 36 36 36 50 C40 48 46 48 50 52 Z')]],
  wave: [[1, path('M6 34 C18 22 30 22 42 34 C54 46 66 46 78 34 C84 28 90 26 94 26 L94 40 C88 40 84 44 78 48 C66 58 54 58 42 48 C30 38 18 38 6 48 Z')], [0, path('M6 56 C18 44 30 44 42 56 C54 68 66 68 78 56 C84 50 90 48 94 48 L94 62 C88 62 84 66 78 70 C66 80 54 80 42 70 C30 60 18 60 6 70 Z')], [-1, path('M6 78 C18 66 30 66 42 78 C54 90 66 90 78 78 C84 72 90 70 94 70 L94 84 C88 84 84 88 78 92 C70 98 50 98 42 92 C30 82 18 82 6 92 Z')]],
};

// Which icon a heading wants: the emoji the model put in front of it, else its words, else the look's own.
const EMOJI = [
  ['tent', /\u{1F3D5}|⛺/u], ['mountain', /\u{1F3D4}|⛰|\u{1F5FB}/u], ['tree', /\u{1F332}|\u{1F333}|\u{1F384}/u], ['backpack', /\u{1F392}/u],
  ['shirt', /\u{1F9E5}|\u{1F455}|\u{1F456}|\u{1F9E6}|\u{1F97E}|\u{1F462}|\u{1F457}/u], ['pot', /\u{1F372}|\u{1F373}|\u{1F958}/u], ['cutlery', /\u{1F374}|\u{1F37D}|\u{1F354}|\u{1F96A}/u],
  ['cup', /☕|\u{1F375}|\u{1F964}/u], ['drop', /\u{1F4A7}|\u{1F6B0}/u], ['flame', /\u{1F525}/u], ['sun', /☀|\u{1F31E}|\u{1F305}/u], ['moon', /\u{1F319}|\u{1F31B}|\u{1F634}|\u{1F4A4}/u],
  ['bed', /\u{1F6CF}/u], ['firstaid', /\u{1FA79}|⛑|\u{1F3E5}|\u{1F691}/u], ['pill', /\u{1F48A}|\u{1F489}/u], ['soap', /\u{1F9FC}|\u{1F9F4}|\u{1F6BF}|\u{1FAA5}|\u{1F6C1}/u],
  ['bug', /\u{1F99F}|\u{1F41B}|\u{1F41C}|\u{1F577}/u], ['flashlight', /\u{1F526}/u], ['phone', /\u{1F4F1}|☎|\u{1F4DE}/u], ['battery', /\u{1F50B}|\u{1F50C}/u],
  ['map', /\u{1F5FA}/u], ['compass', /\u{1F9ED}/u], ['pin', /\u{1F4CD}|\u{1F4CC}/u], ['clipboard', /\u{1F4CB}|✅|☑/u], ['calendar', /\u{1F4C5}|\u{1F4C6}|\u{1F5D3}/u],
  ['clock', /⏰|⌚|\u{1F552}|⏳|⌛/u], ['flag', /\u{1F6A9}|\u{1F3C1}/u], ['target', /\u{1F3AF}/u], ['star', /⭐|\u{1F31F}|✨/u], ['lightbulb', /\u{1F4A1}/u],
  ['heart', /❤|\u{1F496}|\u{1F49B}|\u{1F49A}|\u{1F499}/u], ['money', /\u{1F4B0}|\u{1F4B5}|\u{1F4B2}|\u{1F4B3}/u], ['chart', /\u{1F4CA}|\u{1F4C8}|\u{1F4C9}/u], ['briefcase', /\u{1F4BC}/u],
  ['gradcap', /\u{1F393}|\u{1F3EB}/u], ['book', /\u{1F4DA}|\u{1F4D6}|\u{1F4D8}|\u{1F4D7}/u], ['people', /\u{1F465}|\u{1F46A}|\u{1F468}|\u{1F469}|\u{1F9D1}|\u{1F46B}/u], ['house', /\u{1F3E0}|\u{1F3E1}|\u{1F3D8}/u],
  ['car', /\u{1F697}|\u{1F699}|\u{1F68C}|\u{1F6FB}/u], ['plane', /✈|\u{1F6EB}|\u{1F6EC}/u], ['suitcase', /\u{1F9F3}/u], ['envelope', /✉|\u{1F4E7}|\u{1F48C}|\u{1F4E9}/u],
  ['pencil', /✏|\u{1F58A}|\u{1F4DD}|\u{1F58B}/u], ['wrench', /\u{1F527}|\u{1F6E0}|\u{1F528}|⚙/u], ['shield', /\u{1F6E1}|\u{1F512}/u], ['warning', /⚠|\u{1F6AB}|❗/u],
  ['fish', /\u{1F41F}|\u{1F3A3}|\u{1F420}/u], ['leaf', /\u{1F33F}|\u{1F343}|\u{1F342}|\u{1F331}|♻/u], ['flower', /\u{1F338}|\u{1F337}|\u{1F33B}|\u{1F33C}|\u{1F339}|\u{1F490}/u],
  ['paw', /\u{1F43E}|\u{1F436}|\u{1F431}|\u{1F415}|\u{1F408}/u], ['dumbbell', /\u{1F3CB}|\u{1F4AA}|\u{1F3C3}/u], ['gift', /\u{1F381}/u], ['cake', /\u{1F382}|\u{1F370}|\u{1F9C1}|\u{1F389}|\u{1F388}/u],
  ['dinosaur', /\u{1F995}|\u{1F996}/u], ['guitar', /\u{1F3B8}/u], ['music', /\u{1F3B5}|\u{1F3B6}|\u{1F3A4}/u], ['camera', /\u{1F4F7}|\u{1F4F8}/u], ['cart', /\u{1F6D2}|\u{1F6CD}/u], ['trash', /\u{1F5D1}/u], ['globe', /\u{1F30D}|\u{1F30E}|\u{1F30F}|\u{1F310}/u],
  ['snowflake', /❄|⛄/u], ['umbrella', /☔|\u{1F327}|☂|⛈/u], ['wave', /\u{1F30A}|\u{1F3D6}|\u{1F3C4}/u],
];
/** The icons of subjects particular enough that a design's title naming one is its emblem, whatever its picture's
 *  description lists ("Community Garage Sale" over "…furniture, kitchenware, toys…": a tag, not a pot). */
export const PARTICULAR = new Set(['tag', 'dinosaur', 'guitar', 'cookie', 'tooth']);
const WORDS = [
  // (A subject as particular as a dinosaur first: "Dinosaur Adventure" drew a mountain, a dinosaur birthday a cake.)
  ['guitar', /guitar|ukulele|\bbass\b(?![\s-]*(?:fish|ing))/i],
  // (Lowercase in the singular: "Biscuit" and "Cookie" are pets' names, the lost cat's poster.)
  ['laptop', /\bcoding\b|(?<!(?:dress|post|promo|discount|qr|zip|area|bar|voucher|colour|color|access|country|source) )\bcode\b(?! of (?:conduct|practice))|\bprogramm(?:ing|ers?)\b|\blaptops?\b|\bcomputers?\b|\bsoftware\b|\bhackathon|\bweb ?site design|\bapp development|\bdevelopers?\b|\bpython\b|\bjavascript\b|\bscratch club/i],
  ['tooth', /\bdent(?:al|ists?|istry)\b|\bteeth\b|\btooth\b|orthodont|\bbraces\b(?! and)|\bfloss/i],
  // (A wedding's emblem was the elegant look's star, 2026-11-07.)
  ['heart', /\bweddings?\b|\bcouple\b|\bbrides?\b|\bgrooms?\b|\bmarriage\b|\bengage(?:d|ment)\b|\bvalentine|\banniversar|\bvow renewal/i],
  ['lighthouse', /\blighthouses?\b|\blight ?house keeper\b/i],
  ['carrot', /\bcarrots?\b|\bvegetables?\b|\bveggies?\b|\bveg\b|farmers'? market|\bproduce\b|\bharvest box/i],
  ['turtle', /\b(?:sea )?turtles?\b|\btortoises?\b/i],
  ['cookie', /\b[Cc]ookies\b|\bcookie\b|\b[Bb]iscuits\b|\bbiscuit\b|\b[Cc]hoc(?:olate)?[- ][Cc]hip|\b[Ss]hortbread\b|\b[Mm]acarons?\b|\bCOOKIES?\b/],
  // (Swimming: "Swimming Carnival" got the garden look's flower.)
  ['wave', /\bswim(?:s|ming|mers?)?\b|(?<!car[ -])\bpool\b(?! (?:table|cue|hall))|\bsurf(?:ing|ers?)?\b|\bbeach(?:es)?\b|\bocean\b|\bseaside\b|\bsnorkel|\bwater ?polo\b/i],
  ['tag', /\b(?:garage|yard|boot|car[- ]boot|estate|clearance|closing[- ]down|stock|flash|moving|rummage|jumble|tag|sidewalk)\s+sales?\b|\bon sale\b|\bbargains?\b|\bdiscounts?\b|\d+\s*%\s*off\b|\bclearance\b/i],
  ['dinosaur', /dinosaurs?|\bdinos?\b|t-?rex|jurassic|prehistoric|triceratops|brontosaur|stegosaur/i],
  ['firstaid', /first.aid|medical|injur|hospital|doctor|emergency kit/i], ['pill', /medication|medicine|\bmeds\b|pills?\b|pharmac|prescription|vitamin/i],
  ['soap', /hygiene|toiletr|cleanli|\bclean\b|wash|soap|shower|bath/i], ['bug', /insect|\bbugs?\b|mosquito|repellent|\bpests?\b|\bticks\b/i],
  ['flashlight', /lighting|flashlight|headlamp|torch|lantern|\blamps?\b/i], ['flame', /\bfire|flame|matches|lighter|\bstoves?\b|\bfuel\b|\bheat/i],
  ['umbrella', /\brain|weather|forecast|\bstorm|\bclouds?\b|condens|precipitat/i], ['snowflake', /\bsnow|winter|\bcold\b|\bice\b|freez/i], ['drop', /water|absorb|\bpaper towels?\b|\bspills?\b|hydrat|drink|filter|evaporat|vapou?r|\bwet\b|\btaps?\b(?!\s+(?:dance|dancing|to pay|and go))|faucet|shower|\bbath(?:s|tub)?\b/i],
  ['tent', /shelter|\btents?\b|\bcamp(?!fire|us(?:es)?\b)|campsite/i], ['mountain', /mountain|\bhik|\btrails?\b|climb|summit|\bpeaks?\b|trek|adventure/i], ['tree', /forest|\btrees?\b|nature|woods|outdoor|wild/i],

  ['backpack', /backpack|\bpack\b|\bbags?\b|\bgear\b|equipment|essentials/i], ['shirt', /cloth|\bwear|layers?\b|\bdress|outfit|apparel|wardrobe|shirt|jacket|uniform|footwear|shoes|boots/i],
  ['pot', /\bcook(?!ies?\b)|kitchen|recipe|\bpots?\b|\bpans?\b|ingredient|\bmethod\b/i], ['cutlery', /\bfood|\bmeals?\b|\beat|dinner|lunch|breakfast|\bmenu|snack|nutrition|feast|\bdiet/i],
  ['cup', /coffee|\btea\b|beverage|\bcaf[eé]|lemonade|juice|\bdrinks?\b|smoothie|cocoa|hot chocolate|milkshake/i], ['phone', /phone|mobile|contact|\bcall|communicat|connect|electronic|device/i], ['battery', /batter(?:y|ies)\b|\bcharg(?:er|ers|ing)\b|\bpower(?:ed|s)?\b(?!\s+of\b)/i],
  ['map', /\bmaps?\b|\broute|navigation|directions/i], ['compass', /compass|navigat|orient|surviv/i], ['pin', /location|address|destination|\bplaces?\b|venue|itinerary|\bstops?\b/i],
  ['calendar', /schedule|calendar|\bdates?\b|\bday \d|\bweek|\bmonth|timeline|deadline/i], ['clock', /\btime\b|\bhours?\b|duration|timing/i],
  ['flag', /final|departure|finish|next steps|conclusion|milestone|getting started|before you (go|leave)/i], ['target', /objective|\baims?\b|target|\bgoals?\b|mission/i],
  ['lightbulb', /\btrivia\b|\bquiz(?:zes)?\b|\bbrain|\btips?\b|\bideas?\b|advice|\bhints?\b|insight|introduction|(?<!(?:in the|the|a|an|soft|plain|green|blue|white|black|dark|light|pale|pink|red|yellow|grey|gray|gold|purple|orange|brown|warm|cool|bright|simple|blurred|neutral|textured|gradient|colou?red|sunny|starry|cream) )background|\bwhy\b/i], ['heart', /\blove|\bcare\b|wellbeing|wellness|thank|appreciat|\bvalues\b/i],
  ['money', /budget|\bcosts?\b|price|money|financ|\bpay|salary|expense|fund|income|saving/i], ['chart', /result|report|\bdata\b|statistic|growth|sales|performance|analys|metric|market/i],
  ['briefcase', /\bwork|\bjobs?\b|career|experience|employ|business|professional|company/i], ['gradcap', /educat|school|degree|\bstudy|qualification|training|course|universit|college|graduat|mortarboard|\bcampus|\bopen day|\bdiploma|\bacademic/i],
  ['book', /\bstor(?:y|ies)\b|\bread(?:ing|ers?)?\b|librar|\bbooks?\b|reading|\blearn|literature|chapter|story|reference/i], ['people', /\bteam|family|people|\bkids?\b|children|guests|members|staff|parents|friends|community|attendees/i],
  ['house', /\bhome|\bhouse|household|property|\brent|moving|apartment/i], ['car', /\bcars?\b|driving|\bdrive|vehicle|\broad|transport|parking/i],
  ['plane', /flight|\btravel|\bplane|airport|\btrip|journey|abroad/i], ['suitcase', /luggage|suitcase|packing/i], ['envelope', /e-?mail|\bletter|\bmail\b|message|invitation|rsvp/i],
  ['pencil', /writing|\bwrite|\bnotes?\b|draft|\bedit|signature/i], ['wrench', /\btools?\b|repair|maintenance|\bfix|\bdiy\b|setup|install/i],
  ['shield', /safety|secur|protect|insurance|emergenc|\bsafe\b/i], ['warning', /warning|caution|hazard|danger|\bavoid|don'?t|mistake|\brisks?\b|\bbears?\b|wildlife/i],
  ['fish', /\bfish|seafood|aquarium/i], ['leaf', /garden|yoga|meditat|mindful|\bplants?\b|\bleaf|leaves|environment|\beco|sustainab|leave no trace|trace/i], ['flower', /flower|bloom|floral|spring|bouquet/i],
  ['paw', /\bpets?\b|\bdogs?\b|\bcats?\b|animal|pupp|kitten|\bvet\b/i], ['dumbbell', /fitness|exercise|workout|\bgym|strength|\bsports?\b/i], ['gift', /\bgifts?\b|\bpresents\b|\ba present\b|\bsurprise/i],
  ['cake', /cake|dessert|celebrat|\bpart(y|ies)\b|birthday|muffin|\bbak(?:e|ed|ing)\b|bake sale|pastr|cookie|brownie|biscuit|treats?\b/i], ['music', /music|\bsongs?\b|playlist|\bdanc|entertainment|\bjazz|\bband\b|concert|\bgig\b|saxophon|guitar|piano|orchestra|choir|singer|\bdj\b|karaoke|festival/i], ['camera', /photo|camera|picture|memories/i],
  ['cart', /shopping|grocer|\bbuy|purchase|supplies|\bstores?\b/i], ['trash', /trash|waste|garbage|recycl|rubbish|litter/i], ['globe', /\bworld|global|international|language|culture|countr/i],
  ['star', /highlight|feature|\bkey\b|\bbest\b|overview|summary/i], ['clipboard', /checklist|instruction|\blists?\b|requirement|\btasks?\b|to-?do|\bsteps?\b|agenda|\bplan\b|prepar/i],
  // (A research poster's "Methods": the kitchen look's pot, 2026-11-07. A recipe's "Method" stays the pot's.)
  ['flask', /scien(ce|tific|tist)|experiment|\blab\b|laborator|chemi(stry|cal)|physics|\bstem\b|biology|\bmethods\b|methodology|hypothes[ie]s|\bprocedures?\b(?! for)/i],
  ['fruit', /\blemons?\b|\blimes?\b|citrus|\bfruits?\b|\boranges?\b|grapefruit|\bapples?\b|\bpeach(es)?\b/i],
  // Times of day and rooms last: words a subject's picture mentions in passing ("a dimly lit room… a crowd enjoying
  // music" drew a bed on a jazz poster, 2026-11-07).
  ['sun', /\bsun|summer|\bday\b|daytime|morning/i], ['moon', /sleep|night|bedtime|evening|\brest\b/i], ['bed', /\bbeds?\b|accommodation|hotel|lodging|\brooms?\b/i],
];
// The look's own icon, for a heading that names nothing drawn.
const DEFAULT_ICON = { winter: 'tree', outdoors: 'tree', ocean: 'wave', kitchen: 'pot', party: 'gift', festive: 'star', elegant: 'star', modern: 'star', garden: 'flower', autumn: 'leaf', plain: 'star' };

/** The icon for a heading (or a slide's title): by its emoji, its words, else the look's. */
export function iconFor(text, look = 'plain', fallback = true) {
  const s = String(text ?? '');
  for (const [name, re] of EMOJI) if (re.test(s)) return name;
  for (const [name, re] of WORDS) if (re.test(s)) return name;
  // `fallback` false: none rather than the look's own (a gift by "Cloud Formation" on a party-look deck, 2026-11-07).
  return fallback ? DEFAULT_ICON[look] ?? 'star' : null;
}

/** A picture's icon: a title naming a particular subject first ("Bright Smiles Dental": a tooth, whatever the
 *  picture's long description mentions), then what the picture shows, then what the title is about; null for none
 *  (the look's own then). The same in the PDF, Word and slides. */
export function pictureIcon(about, title) {
  const titled = iconFor(title, 'plain', false);
  // (Books too, where the title names them: a book club's picture of a library "with a warm glow from a lamp" drew a
  // torch, 2026-11-07. Not every word the book icon has: "Learn to Surf" is the surf's.)
  // (And a wedding's heart: "a sunlit garden path" on Priya and Tom's invitation drew a leaf, 2026-11-07.)
  const particular = PARTICULAR.has(titled) || (titled === 'book' && /\b(books?|book club|library|libraries|reading|novels?|authors?)\b/i.test(String(title ?? ''))) || (titled === 'heart' && /\b(weddings?|marriage|engage(?:d|ment)|anniversar|brides?|grooms?|vow renewal)\b/i.test(String(title ?? '')));
  return (particular ? titled : null) ?? iconFor(about, 'plain', false) ?? titled;
}

/** An icon's shapes in its 100 box, in `colour` (its tones mixed from it). */
export function iconShapes(name, colour) {
  const tone = { 0: colour, 1: mix(colour, 'FFFFFF', 0.45), 2: mix(colour, 'FFFFFF', 0.85), [-1]: mix(colour, '000000', 0.3) };
  return (ICONS[name] ?? ICONS.star).map(([t, cmds]) => ({ cmds, fill: tone[t] }));
}

// --- The banner's pictures: in the band's own frame, x from its left, y up from its foot ---

// The same pictures every time: a small seeded generator.
const seeded = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
  return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
};
/** How tall each picture is at the banner's foot (scattered ones fill the band around the title instead). */
export const ART_ROOM = { mountains: 66, waves: 44, gingham: 26, snow: 14, stripe: 10, flowers: 6, leaves: 4, confetti: 4 };

/**
 * The banner's picture for look `t`, `W` wide and `h` tall, kept off `clear` (the title's box, { x0, x1, y0, y1 }, or
 * null): shapes { cmds, fill } or { cmds, stroke, width }, those of a colour as one.
 */
export function artShapes(t, W, h, clear = null) {
  const rnd = seeded(7), byColour = new Map();
  const add = (fill, cmds) => byColour.set(fill, [...(byColour.get(fill) ?? []), ...cmds]);
  const out = [];
  const off = (x, y, r) => clear && x + r > clear.x0 && x - r < clear.x1 && y + r > clear.y0 && y - r < clear.y1;
  const scatter = (n, draw) => {
    for (let i = 0, tries = 0; i < n && tries < n * 20; tries++) {
      const x = 20 + rnd() * (W - 40), y = 6 + rnd() * (h - 12), r = 2 + rnd() * 5;
      if (off(x, y, r + 12)) continue;
      draw(x, y, r, i++);
    }
  };
  if (t.art === 'mountains') {
    // A sun, a ridge of peaks with snow on the two highest, pines along the foot.
    const ridge = [[0, 0], [0, 20], [W * 0.084, 38], [W * 0.16, 26], [W * 0.252, 54], [W * 0.344, 30], [W * 0.428, 46], [W * 0.52, 24], [W * 0.62, 58], [W * 0.714, 32], [W * 0.806, 50], [W * 0.89, 28], [W, 44], [W, 0]];
    out.push({ cmds: circle(W - 112, 50, 14), fill: t.sun });
    out.push({ cmds: poly(...ridge), fill: t.ridge ?? mix(t.band, t.bandInk, 0.22) });
    const caps = [4, 8].flatMap((i) => {
      const [px, py] = ridge[i], [lx, ly] = ridge[i - 1], [rx, ry] = ridge[i + 1], s = 0.22;
      return poly([px + (lx - px) * s, py + (ly - py) * s], [px, py], [px + (rx - px) * s, py + (ry - py) * s], [px + (rx - px) * s * 0.4, py + (ry - py) * s * 0.75], [px, py + (ly - py) * s * 0.7]);
    });
    out.push({ cmds: caps, fill: t.snow ?? mix(t.bandInk, t.band, 0.08) });
    const trees = [rect(0, 0, W, 4)];
    for (let x = 12; x < W - 12; x += 16 + rnd() * 14) {
      const th = 16 + rnd() * 24;
      trees.push(mapPath(pine(0, 0, th), ([px, py]) => [x + px * 0.9, 3 - py]));
    }
    out.push({ cmds: trees.flat(), fill: t.pines ?? mix(t.band, '000000', 0.35) });
    // Winter's: snow falling over them.
    if (t.flakes) scatter(46, (x, y, r) => add('FFFFFF', circle(x, y, 0.6 + r * 0.22)));
  } else if (t.art === 'waves') {
    // A sun setting into two waves (the nearer one the page's colour), three gulls beside it.
    out.push({ cmds: circle(W - 110, 24, 15), fill: t.sun });
    out.push({ cmds: [[W - 172, 30], [W - 156, 37], [W - 190, 38]].flatMap(([gx, gy]) => [['M', gx - 6, gy], ['C', gx - 3, gy + 3, gx - 1, gy + 2, gx, gy], ['C', gx + 1, gy + 2, gx + 3, gy + 3, gx + 6, gy]]), stroke: t.gulls ?? t.bandInk, width: 1.1 });
    const wave = (yb, amp, len, phase) => poly([0, 0], ...Array.from({ length: Math.ceil(W / 4) + 1 }, (_, k) => {
      const x = Math.min(W, k * 4);
      return [x, yb + amp * 1.1 * Math.sin((2 * Math.PI * (x + phase)) / len)];
    }), [W, 0]);
    out.push({ cmds: wave(18, 4, 64, 10), fill: t.wave ?? mix(t.band, 'FFFFFF', 0.3) });
    out.push({ cmds: wave(8, 3, 48, 30), fill: t.paper });
  } else if (t.art === 'snowpines') {
    // A Christmas card's front: snow falling over a wood of pines on a snowy hill, a gold star above.
    scatter(70, (x, y, r) => add('FFFFFF', circle(x, y, 0.5 + r * 0.22)));
    out.push({ cmds: star(W / 2, 34, 15, 6.5).map(([c, ...n]) => [c, ...n.map((v, k) => (k % 2 ? h - v : v))]), fill: 'F2C14E' });
    const hill = [['M', 0, 0], ['L', 0, h * 0.2], ['C', W * 0.3, h * 0.3, W * 0.62, h * 0.27, W, h * 0.16], ['L', W, 0], ['Z']];
    // The hill's height at x (its curve, near enough).
    const ground = (x) => {
      const u = x / W;
      return h * (0.2 * (1 - u) ** 3 + 0.3 * 3 * u * (1 - u) ** 2 + 0.27 * 3 * u * u * (1 - u) + 0.16 * u ** 3);
    };
    const trees = [];
    for (const [fx, th] of [[0.12, 0.42], [0.24, 0.3], [0.36, 0.5], [0.5, 0.36], [0.63, 0.48], [0.76, 0.32], [0.88, 0.44]]) {
      const x = W * fx, base = ground(x) - 4, hh = h * th;
      trees.push(mapPath(pine(0, 0, hh), ([px, py]) => [x + px, base - py]));
    }
    // Evergreen (the look's green accent), unless the trees were asked for in a colour.
    out.push({ cmds: trees.flat(), fill: t.parts?.trees ?? mix(t.accent, '000000', 0.1) });
    out.push({ cmds: hill, fill: t.snow ?? 'F8F8F4' });
  } else if (t.art === 'gingham') {
    for (let row = 0; row < 2; row++) for (let i = 0; i * 10 < W; i++) add((i + row) % 2 ? 'FFFFFF' : t.gingham ?? mix(t.band, 'FFFFFF', 0.55), rect(i * 10, row * 10, Math.min(10, W - i * 10), 10));
  } else if (t.art === 'confetti') {
    // Confetti asked for in a colour: its shades.
    const c = t.confettiColour, colours = c ? [c, mix(c, 'FFFFFF', 0.45), mix(c, '000000', 0.25), 'FFFFFF'] : [t.sun, t.accent, '4CC9F0', '06D6A0', 'FFFFFF'];
    scatter(48, (x, y, r, i) => add(colours[i % colours.length], i % 3 ? circle(x, y, r * 0.55) : turn(rect(x - 4, y - 1.5, 8, 3), rnd() * 180, x, y)));
  } else if (t.art === 'snow') {
    // Snow around the title, a few flakes, and a green strip along the foot.
    scatter(54, (x, y, r) => add(t.snow ?? 'FFFFFF', circle(x, y, 0.6 + r * 0.25)));
    const flakes = [];
    scatter(7, (x, y, r) => {
      const s = 4 + r * 0.6;
      for (let k = 0; k < 3; k++) {
        const a = (k * Math.PI) / 3;
        flakes.push(['M', x - s * Math.cos(a), y - s * Math.sin(a)], ['L', x + s * Math.cos(a), y + s * Math.sin(a)]);
      }
    });
    out.push({ cmds: flakes, stroke: t.snow ?? 'FFFFFF', width: 0.8 });
    add(t.stripe ?? t.accent, rect(0, 0, W, 7));
    add('FFFFFF', rect(0, 7, W, 1.2));
  } else if (t.art === 'flowers') {
    scatter(11, (x, y, r, i) => {
      const s = 4 + r * 0.9;
      add(t.petals ? (i % 2 ? t.petals : mix(t.petals, 'FFFFFF', 0.35)) : i % 2 ? 'FFFFFF' : mix(t.accent, 'FFFFFF', 0.25), [0, 1, 2, 3, 4].flatMap((k) => circle(x + s * Math.cos((k * 2 * Math.PI) / 5), y + s * Math.sin((k * 2 * Math.PI) / 5), s * 0.62)));
      add(t.sun, circle(x, y, s * 0.5));
    });
  } else if (t.art === 'leaves') {
    const l = t.leafColour, colours = l ? [l, mix(l, 'FFFFFF', 0.35), mix(l, '000000', 0.25)] : [t.accent, t.sun, mix(t.band, 'FFFFFF', 0.35), 'B5402A'];
    scatter(20, (x, y, r, i) => {
      const s = 7 + r * 1.4;
      add(colours[i % colours.length], turn([['M', x, y], ['C', x + s * 0.55, y + s * 0.25, x + s * 0.45, y + s * 0.8, x, y + s], ['C', x - s * 0.45, y + s * 0.8, x - s * 0.55, y + s * 0.25, x, y], ['Z']], rnd() * 360, x, y + s / 2));
    });
  } else if (t.art === 'stripe') {
    // Two faint circles at the right, an accent strip along the foot.
    const r = Math.min(h * 0.42, 46);
    out.push({ cmds: circle(W - 30 - r, h * 0.55, r), fill: mix(t.band, 'FFFFFF', 0.08) });
    out.push({ cmds: circle(W - 60 - 2.2 * r, h * 0.35, r * 0.5), fill: mix(t.band, 'FFFFFF', 0.12) });
    add(t.stripe ?? t.accent, rect(0, 0, W, 6));
  }
  for (const [fill, cmds] of byColour) out.push({ cmds, fill });
  return out;
}

// --- Drawing the shapes: `map` takes a shape's points to the page's ([x, y] → [x, y]) ---

const n2 = (n) => (Math.round(n * 100) / 100).toString();
const rgb = (hex) => [0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255).toFixed(3)).join(' ');

/** PDF operators (points in the PDF's frame, y up). */
export function pdfShapes(shapes, map) {
  return shapes.map((s) => {
    const p = mapPath(s.cmds, map).map(([c, ...n]) => (c === 'Z' ? 'h' : `${n.map(n2).join(' ')} ${{ M: 'm', L: 'l', C: 'c' }[c]}`)).join(' ');
    return s.stroke ? `${rgb(s.stroke)} RG ${s.width} w 1 J 1 j ${p} S 0 J 0 j` : `${rgb(s.fill)} rg ${p} f`;
  }).join('\n');
}

/** SVG elements (points in the SVG's frame, y down). */
export function svgShapes(shapes, map = (p) => p) {
  return shapes.map((s) => {
    const d = mapPath(s.cmds, map).map(([c, ...n]) => (c === 'Z' ? 'Z' : `${c}${n.map(n2).join(' ')}`)).join('');
    return s.stroke ? `<path d="${d}" fill="none" stroke="#${s.stroke}" stroke-width="${s.width}" stroke-linecap="round"/>` : `<path d="${d}" fill="#${s.fill}"/>`;
  }).join('');
}

/** An icon as an inline SVG element. */
export const iconSvg = (name, colour, cls = 'icon') => `<svg class="${cls}" viewBox="0 0 100 100" aria-hidden="true">${svgShapes(iconShapes(name, colour))}</svg>`;

/**
 * DrawingML shapes (points in points, y down; 12,700 EMUs a point): `kind` 'p' for slides (p:sp), 'wps' for Word
 * (inside a group); `ids` gives each its number.
 */
export function dmlShapes(shapes, map, kind, ids) {
  return shapes.map((s) => {
    const cmds = mapPath(s.cmds, map);
    const xs = cmds.flatMap(([, ...n]) => n.filter((_, k) => k % 2 === 0)), ys = cmds.flatMap(([, ...n]) => n.filter((_, k) => k % 2 === 1));
    const x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(0.01, Math.max(...xs) - x0), h = Math.max(0.01, Math.max(...ys) - y0);
    const pt = (x, y) => `<a:pt x="${Math.round((x - x0) * 100)}" y="${Math.round((y - y0) * 100)}"/>`;
    const body = cmds.map(([c, ...n]) => {
      if (c === 'Z') return '<a:close/>';
      if (c === 'M') return `<a:moveTo>${pt(n[0], n[1])}</a:moveTo>`;
      if (c === 'L') return `<a:lnTo>${pt(n[0], n[1])}</a:lnTo>`;
      return `<a:cubicBezTo>${pt(n[0], n[1])}${pt(n[2], n[3])}${pt(n[4], n[5])}</a:cubicBezTo>`;
    }).join('');
    const emu = (v) => Math.round(v * 12700);
    const geom = `<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/><a:pathLst><a:path w="${Math.round(w * 100)}" h="${Math.round(h * 100)}"${s.stroke ? ' fill="none"' : ''}>${body}</a:path></a:pathLst></a:custGeom>`;
    const paint = s.stroke ? `<a:noFill/><a:ln w="${emu(s.width)}" cap="rnd"><a:solidFill><a:srgbClr val="${s.stroke}"/></a:solidFill><a:round/></a:ln>` : `<a:solidFill><a:srgbClr val="${s.fill}"/></a:solidFill><a:ln><a:noFill/></a:ln>`;
    const spPr = `<a:xfrm><a:off x="${emu(x0)}" y="${emu(y0)}"/><a:ext cx="${emu(w)}" cy="${emu(h)}"/></a:xfrm>${geom}${paint}`;
    if (kind === 'p') {
      const id = ids();
      return `<p:sp><p:nvSpPr><p:cNvPr id="${id}" name="Picture ${id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>${spPr}</p:spPr></p:sp>`;
    }
    return `<wps:wsp><wps:cNvSpPr/><wps:spPr>${spPr}</wps:spPr><wps:bodyPr/></wps:wsp>`;
  }).join('');
}

/** A picture in a Word paragraph's run: the shapes as one group, `w` by `h` points, drawn in line with the text
 *  (`rPr`: the run's properties, as a position that lowers it). */
export function wordPicture(shapes, map, w, h, id, rPr = '') {
  const emu = (v) => Math.round(v * 12700);
  const group = `<wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="${emu(w)}" cy="${emu(h)}"/><a:chOff x="0" y="0"/><a:chExt cx="${emu(w)}" cy="${emu(h)}"/></a:xfrm></wpg:grpSpPr>${dmlShapes(shapes, map, 'wps')}</wpg:wgp>`;
  return `<w:r>${rPr}<mc:AlternateContent><mc:Choice Requires="wpg"><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="${emu(w)}" cy="${emu(h)}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="${id}" name="Picture ${id}"/><wp:cNvGraphicFramePr/><a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup">${group}</a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice></mc:AlternateContent></w:r>`;
}
/** The namespaces a Word document with pictures declares. */
export const WORD_PICTURE_NS = 'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"';
