// A test for each thing asked for, against the readers' key (2026-11-17; docs/packages.md, *A test for each thing
// asked for*): for each of the 145 read programs the 4B (chat-serve) is shown the code and its expectations and
// writes a test for each (front-end/code/world.js's TEST_SYSTEM), the tests are run in the chat's own sandbox
// (page-check.js's runChecks, in headless Chromium on the local site), and what they say is counted against what the
// readers said of each expectation (runs/build/jepa2/answer-key.json).
//
//   node scripts/checks_key.mjs <intent folder> <answer-key.json> <out.json> [port] [site]
//
// With a .jsonl of { request, reply, expectations } in place of the folder (and no key), it writes and runs the
// tests and prints them: for reading what the model makes of a program with no page.
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { TEST_SYSTEM, TEST_SYSTEM_SCRIPT, parseTests, testAsk } from '../front-end/code/world.js';
import { pageToCheck, scriptOf } from '../front-end/code/page-check.js';

const { chromium } = createRequire(new URL('../front-end/tests/', import.meta.url).pathname)('playwright');
const [folder, keyFile, out, port = '8794', site = 'http://localhost:8787/about/'] = process.argv.slice(2);
let rows;
if (folder.endsWith('.jsonl')) rows = readFileSync(folder, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
else {
  const beliefs = JSON.parse(readFileSync(`${folder}/beliefs.json`, 'utf8'));
  const key = new Map(JSON.parse(readFileSync(keyFile, 'utf8')).map((r) => [`${r.request}\u0001${r.try}`, r.labels.map((x) => x.verdict)]));
  rows = JSON.parse(readFileSync(`${folder}/label/key.json`, 'utf8')).map((k) => {
    const sheet = readFileSync(`${folder}/label/${k.id}.txt`, 'utf8');
    const b = beliefs.find((x) => x.request === k.request && x.try === k.try);
    return { request: k.request, reply: sheet.slice(sheet.indexOf('REPLY:') + 6), expectations: b.expectations, key: key.get(`${k.request}\u0001${k.try}`) };
  });
}

async function ask(system, user, n) {
  const r = await fetch(`http://localhost:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'system', content: system }, { role: 'user', content: user }], temperature: 0, seed: 1, max_tokens: n }) });
  return (await r.json()).choices[0].message.content;
}

const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(site);
const res = [], conf = {};
for (const [i, r] of rows.entries()) {
  const parts = pageToCheck(r.reply), js = scriptOf(r.reply);
  if (!parts && js === null) { res.push({ ...r, tests: [], results: [] }); continue; }
  const code = parts ? ['html', 'css', 'js'].filter((k) => parts[k].trim()).map((k) => `\`\`\`${k}\n${parts[k].trim()}\n\`\`\``).join('\n\n') : `\`\`\`js\n${js.trim()}\n\`\`\``;
  const started = Date.now();
  const said = await ask(parts ? TEST_SYSTEM : TEST_SYSTEM_SCRIPT, testAsk(r.expectations, code, !parts), 150 * r.expectations.length + 100);
  const tests = parseTests(said, r.expectations.length);
  const results = await page.evaluate(async ([text, tests]) => (await import('/code/page-check.js')).runChecks(text, tests), [r.reply, tests]);
  res.push({ request: r.request, expectations: r.expectations, key: r.key, said, tests, results });
  r.expectations.forEach((e, j) => {
    const got = results.find((x) => x.n === j + 1)?.result ?? 'none';
    if (r.key) conf[`${r.key[j]}|${got}`] = (conf[`${r.key[j]}|${got}`] ?? 0) + 1;
    else console.log(`  ${got.padEnd(6)} ${e}${results.find((x) => x.n === j + 1)?.said ? ` (${results.find((x) => x.n === j + 1).said})` : ''}`);
  });
  console.log(`[${i}] ${r.request.slice(0, 60)} | ${tests.length} tests of ${r.expectations.length} | ${results.map((x) => x.result[0]).join('')} | ${Math.round((Date.now() - started) / 1000)} s`);
  writeFileSync(out, JSON.stringify(res, null, 1));
}
await browser.close();
if (Object.keys(conf).length) {
  const c = (a, b) => conf[`${a}|${b}`] ?? 0;
  for (const a of ['met', 'not met', 'cant tell']) console.log(`key ${a}: pass ${c(a, 'pass')}, fail ${c(a, 'fail')}, broken ${c(a, 'broken')}, no test ${c(a, 'none')}`);
  const fails = c('met', 'fail') + c('not met', 'fail') + c('cant tell', 'fail');
  console.log(`of ${fails} failed tests ${c('not met', 'fail')} are the key's not mets (${c('met', 'fail')} the key calls met, ${c('cant tell', 'fail')} it can't tell); the tests find ${c('not met', 'fail')} of the key's ${['pass', 'fail', 'broken', 'none'].reduce((s, b) => s + c('not met', b), 0)} not mets`);
}
