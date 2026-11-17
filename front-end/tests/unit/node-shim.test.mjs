// A Node program run with stand-ins (code/node-shim.js): what it prints, its files in memory, its tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { asNode, forNode } from '../../code/node-shim.js';

async function run(js) {
  const printed = [];
  const log = (...a) => printed.push(a.map((x) => (typeof x === 'string' ? x : JSON.stringify(x))).join(' '));
  let error = null;
  try {
    await vm.runInNewContext(asNode(js), { console: { log, error: log, warn: log, info: log }, setTimeout, clearTimeout, setInterval, clearInterval });
  } catch (e) {
    error = e;
  }
  return { printed, error };
}

test('which programs are Node\'s', () => {
  assert.equal(forNode("const fs = require('fs/promises');"), true);
  assert.equal(forNode("import test from 'node:test';"), true);
  assert.equal(forNode('module.exports = { a: 1 };'), true);
  assert.equal(forNode("if (typeof module !== 'undefined') module.exports = {};"), false);
  assert.equal(forNode('class A {}\nconsole.log(new A());'), false);
});

test('files are kept in memory: saved, loaded with dates made again, a missing one is ENOENT', async () => {
  const r = await run(`
    const fs = require('fs/promises');
    class TaskManager {
      constructor() { this.tasks = []; }
      add(title) { this.tasks.push({ title, created: new Date('2026-01-02') }); }
      async save(p) { await fs.writeFile(p, JSON.stringify(this.tasks)); }
      async load(p) {
        try { this.tasks = JSON.parse(await fs.readFile(p, 'utf8')).map((t) => ({ ...t, created: new Date(t.created) })); }
        catch (e) { if (e.code === 'ENOENT') { this.tasks = []; return; } throw new Error('corrupted: ' + e.message); }
      }
    }
    (async () => {
      const a = new TaskManager(); a.add('one'); await a.save('./tasks.json');
      const b = new TaskManager(); await b.load('./tasks.json');
      console.log(b.tasks.length, b.tasks[0].created instanceof Date);
      await b.load('missing.json'); console.log('missing:', b.tasks.length);
      await fs.writeFile('bad.json', '{oops');
      try { await b.load('bad.json'); } catch (e) { console.log(e.message.startsWith('corrupted')); }
    })();`);
  await new Promise((ok) => setTimeout(ok, 20));
  assert.equal(r.error, null);
  assert.deepEqual(r.printed, ['1 true', 'missing: 0', 'true']);
});

test('import and export lines are rewritten, and node:test\'s tests run: one that fails makes the run fail', async () => {
  const ok = await run(`
    import test from 'node:test';
    import assert from 'node:assert/strict';
    import { join as j } from 'path';
    export function add(a, b) { return a + b; }
    export default add;
    test('adds', () => { assert.equal(add(1, 2), 3); });
    test('throws', async () => { await assert.rejects(async () => { throw new Error('no'); }, /no/); });
    console.log(j('a', 'b'));`);
  assert.equal(ok.error, null);
  assert.deepEqual(ok.printed, ['a/b', 'ok - adds', 'ok - throws', 'tests 2, pass 2, fail 0']);
  const bad = await run("const test = require('node:test'); const assert = require('assert');\ntest('wrong', () => assert.strictEqual(1, 2));");
  assert.match(bad.error.message, /1 of 1 tests failed: wrong/);
  assert.match(bad.printed[0], /^not ok - wrong: Expected 2, got 1/);
});

test('a module that isn\'t there fails as Node says it', async () => {
  const r = await run("const x = require('express');");
  assert.match(r.error.message, /Cannot find module 'express'/);
});

test('a program that declares __dirname itself runs, and one that asks for the earlier program as a file gets it', async () => {
  const run = async (js, earlier) => {
    const lines = [];
    const log = (...a) => lines.push(a.join(' '));
    await vm.runInNewContext(asNode(js, earlier), { console: { log, error: log, warn: log, info: log }, setTimeout, clearTimeout, setInterval, clearInterval });
    return lines;
  };
  assert.deepEqual(await run("import { fileURLToPath } from 'url';\nimport path from 'path';\nconst __filename = fileURLToPath(import.meta.url);\nconst __dirname = path.dirname(__filename);\nconsole.log(__dirname);"), ['.']);
  const esm = "export class TaskManager { constructor() { this.tasks = []; } add(t) { this.tasks.push(t); return this.tasks.length; } }\nexport const LIMIT = 3;\nconsole.log('example run');";
  assert.deepEqual(await run("import { TaskManager, LIMIT } from './taskManager.js';\nconsole.log(new TaskManager().add('a'), LIMIT);", esm), ['1 3']);
  assert.deepEqual(await run("import TaskManager from './taskManager.js';\nconsole.log(new TaskManager().add('a'));", esm.replace('export class', 'export default class')), ['1']);
  const cjs = "class TaskManager { add() { return 7; } }\nmodule.exports = { TaskManager };";
  assert.deepEqual(await run("const { TaskManager } = require('./taskManager');\nconst test = require('node:test');\nconst assert = require('node:assert');\ntest('adds', () => assert.strictEqual(new TaskManager().add(), 7));", cjs), ['ok - adds', 'tests 1, pass 1, fail 0']);
  await assert.rejects(run("const { X } = require('./missing.js');"), /Cannot find module/);
});

test('node:process is a module too (the 4B\'s tests import it)', async () => {
  const { asNode } = await import('../../code/node-shim.js');
  const out = [];
  const console = { log: (...a) => out.push(a.join(' ')), error() {} };
  await new Function('console', `return ${asNode("import process from 'node:process';\nimport { argv } from 'node:process';\nconsole.log(process.platform, argv.length);").replace(/;\s*$/, '')}`)(console);
  assert.deepEqual(out, ['linux 2']);
});
