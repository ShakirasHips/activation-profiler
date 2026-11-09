// What voice mode says: the chat's model and packages (routed as the chat routes) answering questions as people say
// them out loud, with the note voice mode adds (chat-worker.js's SPOKEN, or another to try), and how written each
// reply sounds: its length, lists and labels ("Frequency: 4 days"), headings, contractions against the forms written
// out ("do not"), stock openers ("Certainly!", "Here are"), and whether it talks back (a question to the person).
// 2026-11-09, after the user: "the voice and conversation still feels robotic".
//
//   node scripts/voice_replies.mjs [--note "<note>"] [--system "<system prompt>"] [--n 40] [--seed 1] [--out file.jsonl] [--show]
//     [--no-packs] [--pack smalltalk=runs/packs-q35/smalltalk-r2]
import { openSync, fstatSync, readSync, closeSync, readFileSync, writeFileSync } from 'node:fs';
import { ChatModel, ChatSession } from '../front-end/chat/chat-model.js';
import { LocalRouter } from '../front-end/chat/route-local.js';
import { parseModel } from '../front-end/embedder/embedder.js';
import { routeVectors } from '../front-end/chat/chat-route.js';
import { DRY } from '../front-end/chat/dry.js';

const arg = (k, d) => (process.argv.includes(k) ? process.argv[process.argv.indexOf(k) + 1] : d);
const SITE = arg('--site', 'runs/site');
const NOTE = arg('--note', '\n\n(Answer briefly, in one to three short sentences, as in a conversation. No lists or headings.)');
const SYSTEM = arg('--system', null);
const N = Number(arg('--n', 40));
const OUT = arg('--out', null);
const SHOW = process.argv.includes('--show');
const NO_PACKS = process.argv.includes('--no-packs');
// --pack <domain>=<folder>: that domain answered by a package folder of pack-train's (pack.json and pack.safetensors)
// in place of the site's.
const OWN = new Map(process.argv.flatMap((a, i) => (process.argv[i - 1] === '--pack' ? [a.split('=')] : [])));

// Questions as people say them to a voice assistant (as Moonshine writes them: punctuated, no Markdown). Pairs are
// a question and its follow-up, the second asked after the model's own first reply.
const ASKS = [
  ['Hey, how are you doing today?'], ['I just got back from a run and I feel great.'], ['What should I make for dinner tonight?'],
  ['My dog keeps barking at night. What do I do?'], ['How do I get my toddler to sleep through the night?'],
  ['Is it worth fixing a car with two hundred thousand miles on it?'], ['How much should I be saving each month?'],
  ['What is a good beginner workout?'], ['My tomatoes have yellow leaves. Why?'], ['How do I fix a dripping tap?'],
  ['My landlord won\'t give my deposit back. Can he do that?'], ['What\'s the best way to see Japan in a week?'],
  ['Can you help me write a toast for my sister\'s wedding?'], ['My laptop is running really slow. Any ideas?'],
  ['Why is the sky blue?'], ['Tell me a joke.'], ['I\'m feeling a bit stressed about work.'], ['What\'s the capital of Australia?'],
  ['How long should I boil an egg?'], ['Do cats really need to go to the vet every year?'], ['Thanks, that\'s really helpful.'],
  ['What do you think about pineapple on pizza?'], ['I can\'t decide between a cat and a dog.'], ['How do I start running if I\'ve never run before?'],
  ['What should I name my new puppy?'], ['Good morning!'], ['How do vaccines work?'], ['I have a job interview tomorrow and I\'m nervous.'],
  ['Should I pay off my credit card or invest?'], ['How do I make my sourdough rise more?'],
  ['What should I make for dinner tonight?', 'Something with chicken, maybe.'], ['I want to start a garden.', 'I only have a small balcony.'],
  ['I\'m thinking about learning guitar.', 'Is it hard on your fingers?'], ['How do I clean a cast iron pan?', 'What if it\'s already rusty?'],
  ['Where should I go on holiday this summer?', 'Somewhere warm but not too expensive.'], ['My car makes a squealing noise when I brake.', 'Is it safe to drive?'],
  ['Can you recommend a book?', 'I like mysteries.'], ['How do I get better at public speaking?', 'I always freeze up.'],
  ['What\'s a good way to save for a house?', 'I earn about fifty thousand a year.'], ['My cat stopped eating.', 'It\'s been about a day.'],
].slice(0, N);

const fd = openSync(readFileSync(`${SITE}/models/base.json`, 'utf8') && `${SITE}/${JSON.parse(readFileSync(`${SITE}/models/base.json`, 'utf8')).path}`, 'r');
const size = fstatSync(fd).size, bytes = new Uint8Array(size);
for (let at = 0; at < size; ) at += readSync(fd, bytes, at, Math.min(1 << 30, size - at), at);
closeSync(fd);
const model = await ChatModel.fromBytesCpu(bytes);
const base = JSON.parse(readFileSync(`${SITE}/models/base.json`, 'utf8'));
if ('system' in base) model.setSystem(base.system);
if (SYSTEM !== null) model.setSystem(SYSTEM);

const buf = (p) => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const info = JSON.parse(readFileSync(`${SITE}/router/router.json`, 'utf8'));
const router = new LocalRouter(info, buf(`${SITE}/router/router.safetensors`));
const emb = parseModel(buf(`${SITE}/router/${info.embedder}`));
const loras = new Map();
function mixFor(turns) {
  if (NO_PACKS) return [[{ key: 'base', lora: null, weight: 1 }], []];
  const { context, last } = routeVectors(emb, info, turns);
  const picked = router.route(context, last).picked.map((i) => info.domains[i]).filter((d) => info.packages[d] && d !== 'docschema');
  const mix = picked.map((d) => {
    const p = info.packages[d];
    const own = OWN.get(d);
    if (!loras.has(d)) loras.set(d, own ? model.loadPackage(readFileSync(`${own}/pack.json`, 'utf8'), buf(`${own}/pack.safetensors`))
      : model.loadPackage(readFileSync(`${SITE}/${p.path}/pack.json`, 'utf8'), buf(`${SITE}/${p.path}/pack.q4.safetensors`)));
    return { key: p.name, lora: loras.get(d), weight: 1 };
  });
  return [mix.length ? mix : [{ key: 'base', lora: null, weight: 1 }], picked];
}

// A seeded random source, so two notes are compared on the same draws.
let seed = Number(arg('--seed', 1)) >>> 0;
const rand = () => ((seed = (seed + 0x6d2b79f5) >>> 0), (((seed ^ (seed >>> 15)) * (1 | seed)) >>> 0) / 4294967296);

const CONTRACTED = /\b(?:I'm|I've|I'd|I'll|you're|you've|you'd|you'll|it's|that's|there's|here's|what's|let's|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|can't|won't|wouldn't|shouldn't|couldn't|haven't|hasn't|they're|we're|he's|she's)\b/gi;
const SPELLED = /\b(?:I am|I have|you are|it is|that is|there is|do not|does not|did not|is not|are not|was not|cannot|can not|will not|would not|should not|could not|have not|has not|they are|we are)\b/gi;
const STOCK = /^(?:certainly|sure|absolutely|of course|great question|that's a great|here are|here is|here's|as an ai|i'm an ai|i am an ai|hello!|hi there)/i;
const BOT = /computer program|language model|\b(?:I'm|I am) (?:just )?an AI\b|as an AI|don't have (?:personal|feelings|emotions|taste)/i;
const sentences = (t) => t.split(/(?<=[.!?])\s+/).filter((s) => /\w/.test(s));
function measure(text) {
  const words = text.split(/\s+/).filter(Boolean).length;
  return {
    words, sentences: sentences(text).length,
    list: /^\s*(?:[-*•]|\d+[.)])\s/m.test(text), label: /^\s*(?:\*\*)?[A-Z][\w ()/-]{1,30}(?:\*\*)?:\s/m.test(text), heading: /^\s*#/m.test(text),
    bold: /\*\*/.test(text), contracted: (text.match(CONTRACTED) ?? []).length, spelled: (text.match(SPELLED) ?? []).length,
    stock: STOCK.test(text.trim()), bot: BOT.test(text), asks: /\?\s*$/.test(text.trim()), lines: text.trim().split(/\n+/).length,
  };
}

const session = new ChatSession(model);
const rows = [];
const t0 = performance.now();
for (const ask of ASKS) {
  const chat = [];
  for (const q of ask) {
    chat.push(q);
    const [mix, picked] = mixFor(chat);
    // Earlier questions keep the note as voice mode keeps them (asSpoken).
    const turns = chat.map((t, i) => (i % 2 === 0 ? `${t}${NOTE}` : t));
    const text = (await session.reply(turns, mix, { temperature: 0.7, maxTokens: 300, rand, dry: DRY })).trim();
    chat.push(text);
    const m = measure(text);
    rows.push({ q, picked, text, ...m });
    if (SHOW) console.log(`\n> ${q}  [${picked.join('+') || 'base'}]\n${text}`);
  }
}
const n = rows.length, sum = (k) => rows.reduce((a, r) => a + Number(r[k]), 0);
const pct = (k) => `${Math.round((100 * sum(k)) / n)}%`;
console.log(`\n${n} replies in ${((performance.now() - t0) / 1000).toFixed(0)} s; note ${JSON.stringify(NOTE)}${SYSTEM !== null ? `; system ${JSON.stringify(SYSTEM)}` : ''}`);
console.log(`words ${(sum('words') / n).toFixed(1)} a reply (most ${Math.max(...rows.map((r) => r.words))}), sentences ${(sum('sentences') / n).toFixed(1)}, more than one line ${Math.round((100 * rows.filter((r) => r.lines > 1).length) / n)}%`);
console.log(`lists ${pct('list')}, labels ${pct('label')}, headings ${pct('heading')}, bold ${pct('bold')}, stock opener ${pct('stock')}, "I'm a program" ${pct('bot')}, ends asking ${pct('asks')}`);
console.log(`contractions ${sum('contracted')} against ${sum('spelled')} written out (${Math.round((100 * sum('contracted')) / Math.max(1, sum('contracted') + sum('spelled')))}% contracted)`);
if (OUT) writeFileSync(OUT, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
