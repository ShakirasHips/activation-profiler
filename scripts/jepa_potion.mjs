// The sentences of scripts/jepa_sent.py as the router's embedder sees them (potion-base-8M at 4 bits,
// front-end/embedder: what the chat already has on the device), for scripts/intent_jepa.py:
//
//   node scripts/jepa_potion.mjs <jepa folder> [embedder file]     -> sent-potion.f32 (sentences x 256, float32)
//
// [embedder file]: the live router's (runs/site/router/embedder-<hash>.bin, its words weighted by domain), which is
// the one the chat's worker holds; front-end/embedder/model.bin without.
import { readFileSync, writeFileSync } from 'node:fs';
import { parseModel, embed } from '../front-end/embedder/embedder.js';

const d = process.argv[2].replace(/\/$/, '');
const model = parseModel(readFileSync(process.argv[3] ?? new URL('../front-end/embedder/model.bin', import.meta.url)));
const sentences = JSON.parse(readFileSync(`${d}/sentences-all.json`, 'utf8'));
const out = new Float32Array(sentences.length * model.dims);
sentences.forEach((s, i) => out.set(embed(model, s), i * model.dims));
writeFileSync(`${d}/sent-potion.f32`, Buffer.from(out.buffer));
console.log(`${sentences.length} sentences x ${model.dims}`);
