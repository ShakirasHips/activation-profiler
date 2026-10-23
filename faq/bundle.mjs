// Writes the page as one HTML file with the scripts, the model and the FAQ inside it, so it can be sent as an
// attachment and opened by double-clicking (pages opened from disk can't load other files).
//
//   node faq/bundle.mjs [faq/help-search.html]
import { readFileSync, writeFileSync } from 'node:fs';

const out = process.argv[2] ?? 'faq/help-search.html';
const read = (f) => readFileSync(new URL(f, import.meta.url), 'utf8');

// One module: faq.js without its exports, then app.js without its import.
const script = read('faq.js').replace(/^export /gm, '') + '\n' + read('app.js').replace(/^import .*\n/m, '');
const model = readFileSync(new URL('model.bin', import.meta.url)).toString('base64');
const help = JSON.stringify(JSON.parse(read('help.json'))).replace(/</g, '\\u003c'); // no "</script>" inside

const html = read('index.html').replace('<script type="module" src="app.js"></script>', () =>
  `<script type="application/octet-stream" id="model-data">${model}</script>\n` +
  `<script type="application/json" id="help-data">${help}</script>\n` +
  `<script type="text/plain" id="words-data">${read('words.txt')}</script>\n` +
  `<script type="module">\n${script.replace(/<\/script/gi, '<\\/script')}</script>`);
if (html === read('index.html')) throw new Error('script tag not found in index.html');
writeFileSync(out, html);
console.log(`${out}: ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB`);
