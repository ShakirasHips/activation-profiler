// Builds the site into a folder: the page's files, each but index.html named by a hash of its contents
// (guesser.js → guesser.1a2b3c4d5e.js), with every reference to them rewritten to match. A file that changes gets
// a new name, so browsers can keep files for good and still never run an old one; deploy/deploy.sh uploads the
// result. Also writes manifest.json, the files of this build. Run: node front-end/guesser/build.mjs [out, default front-end/guesser/dist]
//
// A reference is a site file's name in quotes or backticks, optionally after ./, ending at the closing quote or a ?
// ('guesser.js', "./app.js", `worker.js?model=...`). Files are hashed after their references are rewritten, so a
// change anywhere renames everything that leads to it.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const web = import.meta.dirname;
const out = process.argv[2] ?? join(web, 'dist');

// The page, and everything it loads.
const SITE = [
  'index.html', 'app.js', 'view.js', 'worker.js', 'head-duck.js', 'guesser.js', 'guesser-wasm.js', 'guesser-gpu.js', 'trigram.js',
  'guesser.bin', 'guesser-l14.bin', 'guesser-h256.bin', 'trigram.bin', 'results.json', 'results-l14.json',
  'results-h256.json',
];
const TEXT = /\.(html|js|json)$/;

const src = new Map(SITE.map((f) => [f, readFileSync(join(web, f))]));
const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const ref = (f) => new RegExp(`(["'\`])(\\./)?${escape(f)}(?=["'\`?])`, 'g');
const refs = (f) => (TEXT.test(f) ? SITE.filter((g) => g !== f && ref(g).test(src.get(f).toString())) : []);

// Names in dependency order: a file after everything it refers to.
const named = new Map();
const visiting = new Set();
function name(f) {
  if (named.has(f)) return named.get(f);
  if (visiting.has(f)) throw new Error(`${f} refers back to itself through other files`);
  visiting.add(f);
  let body = src.get(f);
  if (TEXT.test(f)) {
    let text = body.toString();
    for (const g of refs(f)) text = text.replace(ref(g), (_, q, dot) => `${q}${dot ?? ''}${name(g)}`);
    body = Buffer.from(text);
  }
  visiting.delete(f);
  const hash = createHash('sha256').update(body).digest('hex').slice(0, 10);
  const n = f === 'index.html' ? f : f.replace(/(\.[a-z]+)$/, `.${hash}$1`);
  named.set(f, n);
  src.set(f, body);
  return n;
}
SITE.forEach(name);

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const f of SITE) writeFileSync(join(out, named.get(f)), src.get(f));
const files = SITE.map((f) => named.get(f));
writeFileSync(join(out, 'manifest.json'), `${JSON.stringify({ files, from: Object.fromEntries(named) }, null, 1)}\n`);
for (const f of SITE) console.log(`${named.get(f).padEnd(32)} ${(src.get(f).length / 1e3).toFixed(1).padStart(8)} KB`);
console.log(`→ ${out}`);
