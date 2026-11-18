// Does showing the model what went wrong help it mend a program? (2026-11-17; docs/packages.md, *Does the evidence
// help?*) A model's failed first answers to the wide test's requests each get a second try three ways, and the same
// behaviour probe (web_behave.mjs probe) scores every one:
//
//   blind     the request asked again, nothing said of the first answer (temperature 0.7, as the chat's fresh try)
//   evidence  the first answer and what went wrong, in the chat's own words for it, the whole page written again (0.1)
//   warm      the evidence arm at 0.7 (added after the first three: is it the evidence or the temperature?)
//   patch     the same evidence, but only the lines that change are asked for, as SEARCH/REPLACE blocks the script
//             puts into the first answer (0.1); a reply that writes a whole page instead is taken as that page
//
//   node scripts/mend_arms.mjs first <requests.jsonl> <out folder> [port]     the first answers (0.1), then the probe
//   node scripts/mend_arms.mjs arms <out folder> [port]                        the three second tries, then the probe
//   node scripts/mend_arms.mjs table <out folder>                              the counts
//   node scripts/mend_arms.mjs data <map.jsonl> <kept.jsonl> <data folder>     the mend package's conversations
//   ARMS=one (the model alone) or ARMS=mend (a server with the mend package): the mend asked in one message
//
// Every step keeps what it has written: run again, it goes on from there. The endpoint is chat-serve's.
import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { pageToCheck } from '../front-end/code/page-check.js';

const [cmd, ...args] = process.argv.slice(2);
const MAX = Number(process.env.MEND_TOKENS ?? 4000);
const rows = (f) => (existsSync(f) ? readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);

async function ask(port, messages, temperature, seed) {
  const started = Date.now();
  const r = await fetch(`http://localhost:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, temperature, seed, max_tokens: MAX }) });
  const j = await r.json();
  return { answer: j.choices[0].message.content, finish: j.choices[0].finish_reason, tokens: j.usage?.completion_tokens ?? null, s: Math.round((Date.now() - started) / 100) / 10 };
}

/** The probe on a file of {question, answer}: its {works, why, console} a row, kept beside it as -why.jsonl. */
function probe(file) {
  const conv = file.replace(/\.jsonl$/, '-conv.jsonl'), why = file.replace(/\.jsonl$/, '-why.jsonl');
  writeFileSync(conv, rows(file).map((r) => JSON.stringify({ messages: [{ role: 'user', content: r.question }, { role: 'assistant', content: r.answer }] })).join('\n') + '\n');
  console.log(execFileSync('node', ['scripts/web_behave.mjs', 'probe', conv, file.replace(/\.jsonl$/, '-kept.jsonl')], { env: { ...process.env, PROBE_WHY: why }, encoding: 'utf8' }).trim());
  return rows(why);
}

// What went wrong, as the chat says it of a page it tried (chat-app.js, `whyText` and the feedback after it).
const WHY = { 'not anything that changes': 'nothing happened when it was used', 'nothing drawn': 'it showed nothing' };
const blocksOf = (parts) => ['html', 'css', 'js'].filter((k) => String(parts[k] ?? '').trim()).map((k) => `\`\`\`${k}\n${String(parts[k]).trim()}\n\`\`\``).join('\n\n');
function wrong(w) {
  const errors = w.why.startsWith('error') ? [w.why.replace(/^error:\s*/, ''), ...(w.console ?? [])].filter((t, i, a) => t && a.indexOf(t) === i) : [];
  return errors.length ? { head: 'This code gives an error.', tail: `\n\nThe console says:\n${errors.map((t) => `- ${String(t).slice(0, 300)}`).join('\n')}` }
    : { head: `I opened this page and used it: ${WHY[w.why] ?? w.why}.`, tail: '' };
}
const PATCH_FORM = [
  'Don\'t write the whole code again. Give only the lines that must change, as one or more blocks in exactly this form:',
  '',
  '<<<<<<< SEARCH',
  'lines copied exactly from the code above',
  '=======',
  'the lines to put in their place',
  '>>>>>>> REPLACE',
  '',
  'Copy the SEARCH lines exactly as they are in the code, whole lines, enough of them to be found in one place only. To add lines, copy the line they go after into both parts and add them after it in the second.',
].join('\n');
function feedback(parts, w, patch) {
  const { head, tail } = wrong(w);
  return patch ? `${head} Please fix it.\n\n${blocksOf(parts)}${tail}\n\n${PATCH_FORM}` : `${head} Please fix it and give me the whole corrected code.\n\n${blocksOf(parts)}${tail}`;
}

/** The mend asked in one message, as the mend package is trained on it: the request, then the feedback with the page. */
const oneAsk = (question, parts, w) => `I asked for this: ${question}\n\n${feedback(parts, w, false)}`;

/** A patch reply's blocks, [{search, replace}]. */
export function patchesOf(text) {
  const out = [];
  const re = /<{5,}\s*SEARCH\s*\n([\s\S]*?)\n?={5,}[^\n]*\n([\s\S]*?)\n?>{5,}\s*REPLACE/g;
  for (let m; (m = re.exec(text)); ) out.push({ search: m[1], replace: m[2] });
  return out;
}

/** `text` with each block put in: the SEARCH lines found exactly, or as the same lines but for the space around
 *  each (in one place only). Null where a block isn't found. */
export function applyPatches(text, patches) {
  let now = text;
  for (const { search, replace } of patches) {
    if (!search.trim()) return null;
    const at = now.indexOf(search);
    if (at >= 0) { now = now.slice(0, at) + replace + now.slice(at + search.length); continue; }
    const lines = now.split('\n'), want = search.split('\n').map((l) => l.trim()).filter((l, i, a) => l || (i > 0 && i < a.length - 1));
    const hits = [];
    for (let i = 0; i + want.length <= lines.length; i++) if (want.every((l, k) => lines[i + k].trim() === l)) hits.push(i);
    if (hits.length !== 1) return null;
    const indent = /^\s*/.exec(lines[hits[0]])[0], first = /^\s*/.exec(replace.split('\n')[0] ?? '')[0];
    const put = replace.split('\n').map((l) => (first.length < indent.length && l.trim() ? indent.slice(first.length) + l : l));
    lines.splice(hits[0], want.length, ...put);
    now = lines.join('\n');
  }
  return now;
}

if (cmd === 'first') {
  const [src, dir, port = '8795'] = args;
  const out = `${dir}/first.jsonl`, done = rows(out).length, qs = rows(src).map((r) => r.messages[0].content);
  for (const [i, q] of qs.entries()) {
    if (i < done) continue;
    const r = await ask(port, [{ role: 'user', content: q }], 0.1, 1);
    appendFileSync(out, JSON.stringify({ question: q, ...r }) + '\n');
    console.log(`[${i}] ${r.tokens ?? '?'} tokens, ${r.s} s, ${r.finish} | ${q.slice(0, 60)}`);
  }
  probe(out);
} else if (cmd === 'arms') {
  const [dir, port = '8795'] = args;
  const first = rows(`${dir}/first.jsonl`), why = rows(`${dir}/first-why.jsonl`);
  // The set: a first answer with a whole page that the probe says doesn't work (a cut-off reply has no page to mend).
  const set = first.map((r, i) => ({ ...r, i, w: why[i], parts: pageToCheck(r.answer) })).filter((r) => !r.w.works && r.parts);
  console.log(`${set.length} of ${first.length} first answers to mend (${why.filter((w) => w.works).length} work, ${first.length - why.filter((w) => w.works).length - set.length} without a whole page)`);
  const arms = {
    blind: (r) => [[{ role: 'user', content: r.question }], 0.7, 2],
    evidence: (r) => [[{ role: 'user', content: r.question }, { role: 'assistant', content: r.answer }, { role: 'user', content: feedback(r.parts, r.w, false) }], 0.1, 1],
    patch: (r) => [[{ role: 'user', content: r.question }, { role: 'assistant', content: r.answer }, { role: 'user', content: feedback(r.parts, r.w, true) }], 0.1, 1],
    // The evidence as freely as the blind try is written: is it the evidence that holds a rewrite to the first answer, or 0.1?
    warm: (r) => [[{ role: 'user', content: r.question }, { role: 'assistant', content: r.answer }, { role: 'user', content: feedback(r.parts, r.w, false) }], 0.7, 2],
  };
  // The one-message form, by the model alone (`one`) and with the mend package (`mend`: another server, with --pack).
  arms.one = arms.mend = (r) => [[{ role: 'user', content: oneAsk(r.question, r.parts, r.w) }], 0.1, 1];
  const only = process.env.ARMS ? process.env.ARMS.split(',') : ['blind', 'evidence', 'patch', 'warm'];
  for (const k of Object.keys(arms)) if (!only.includes(k)) delete arms[k];
  for (const r of set) {
    for (const [name, make] of Object.entries(arms)) {
      const out = `${dir}/${name}.jsonl`;
      if (rows(out).some((x) => x.i === r.i)) continue;
      const got = await ask(port, ...make(r));
      const row = { i: r.i, question: r.question, ...got };
      if (name === 'patch') {
        const patches = patchesOf(got.answer), put = patches.length ? applyPatches(r.answer, patches) : null;
        row.said = got.answer;
        row.how = put !== null ? 'applied' : pageToCheck(got.answer) ? 'whole page' : patches.length ? 'not found' : 'no blocks';
        row.blocks = patches.length;
        row.answer = put ?? (row.how === 'whole page' ? got.answer : '');
      }
      appendFileSync(out, JSON.stringify(row) + '\n');
      console.log(`[${r.i}] ${name}: ${got.tokens ?? '?'} tokens, ${got.s} s${row.how ? `, ${row.how}` : ''}`);
    }
  }
  for (const name of Object.keys(arms)) probe(`${dir}/${name}.jsonl`);
} else if (cmd === 'data') {
  // The mend package's conversations: web_repair.py's map ({question, failed, why}) and the teacher's repairs the
  // probe kept ({messages}), as the one-message mend and its repair; every `held`th goes to eval.jsonl.
  const [map, kept, dir, held = '10'] = args;
  const failed = new Map(rows(map).map((r) => [r.question, r]));
  const out = { train: [], eval: [] };
  let n = 0;
  for (const c of rows(kept)) {
    const q = c.messages[0].content, f = failed.get(q), parts = f && pageToCheck(f.failed);
    if (!parts) continue;
    const w = { why: f.why, console: f.console ?? [] };
    out[n++ % Number(held) === 0 ? 'eval' : 'train'].push(JSON.stringify({ messages: [{ role: 'user', content: oneAsk(q, parts, w) }, { role: 'assistant', content: c.messages.at(-1).content }] }));
  }
  for (const k of ['train', 'eval']) writeFileSync(`${dir}/${k}.jsonl`, out[k].join('\n') + '\n');
  console.log(`${out.train.length} to train on, ${out.eval.length} held out, in ${dir}`);
} else if (cmd === 'table') {
  const [dir] = args;
  const names = ['blind', 'evidence', 'patch', 'warm', 'one', 'mend'].filter((n) => existsSync(`${dir}/${n}.jsonl`));
  const got = Object.fromEntries(names.map((n) => [n, rows(`${dir}/${n}.jsonl`).map((r, k) => ({ ...r, w: rows(`${dir}/${n}-why.jsonl`)[k] }))]));
  const firstWhy = rows(`${dir}/first-why.jsonl`);
  const ids = got.blind.map((r) => r.i).filter((i) => names.every((n) => got[n].some((r) => r.i === i)));
  const works = (n, i) => !!got[n].find((r) => r.i === i).w.works;
  const kind = (i) => (firstWhy[i].why.startsWith('error') ? 'error' : firstWhy[i].why);
  const mean = (a) => (a.length ? Math.round(a.reduce((s, x) => s + x, 0) / a.length) : 0);
  console.log(`${ids.length} failed first answers, each given a second try three ways; a second try that works:`);
  for (const n of names) console.log(`  ${n.padEnd(9)} ${ids.filter((i) => works(n, i)).length}  (${mean(got[n].filter((r) => ids.includes(r.i)).map((r) => r.tokens ?? 0))} tokens, ${mean(got[n].filter((r) => ids.includes(r.i)).map((r) => r.s))} s a try)`);
  for (const k of [...new Set(ids.map(kind))]) {
    const of = ids.filter((i) => kind(i) === k);
    console.log(`  first answer failed by "${k}" (${of.length}): ${names.map((n) => `${n} ${of.filter((i) => works(n, i)).length}`).join(', ')}`);
  }
  for (const [a, b] of [['evidence', 'blind'], ['patch', 'blind'], ['patch', 'evidence'], ['warm', 'blind'], ['warm', 'evidence'], ['one', 'evidence'], ['mend', 'one'], ['mend', 'blind']].filter((p) => p.every((n) => names.includes(n)))) {
    const only = (x, y) => ids.filter((i) => works(x, i) && !works(y, i)).length;
    console.log(`  ${a} works where ${b} doesn't: ${only(a, b)}; ${b} where ${a} doesn't: ${only(b, a)}`);
  }
  console.log(`  any of them: ${ids.filter((i) => names.some((n) => works(n, i))).length}`);
  const how = {};
  for (const r of got.patch.filter((r) => ids.includes(r.i))) { how[r.how] ??= [0, 0]; how[r.how][0]++; if (r.w.works) how[r.how][1]++; }
  console.log(`  the patch replies: ${Object.entries(how).map(([k, [n, w]]) => `${k} ${n} (${w} work)`).join(', ')}`);
}
