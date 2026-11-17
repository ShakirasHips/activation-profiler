// Scores scripts/levels_test.py's conversations (the user's eight-level task-manager test, 2026-11-16): each level's
// reply has its program taken out and used, whatever the names of its options.
//
//   node scripts/levels_score.mjs <run.json> [<run.json> ...]        a row a level for each run, and the totals
//   node scripts/levels_score.mjs --one <code file> <level>          (itself, a level in a process of its own)
//
// A level passes when every check of it does. The program is the reply's last JavaScript block, or the scripts of its
// last HTML block (run with a stand-in for the page, so a to-do page's functions can still be used). Each level is
// used by itself: a reply that gives only the part that changed doesn't run.
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const blocks = (reply) => [...reply.matchAll(/```([\w-]*)[^\n]*\n([\s\S]*?)(?:```|$)/g)].map((m) => ({ lang: m[1].toLowerCase(), code: m[2] }));
const JS = new Set(['js', 'javascript', 'mjs', 'cjs', 'node', 'jsx', 'typescript', 'ts']);

/** The program of a reply: { form: 'js' | 'html' | 'none', code, tests } (tests: a block that uses node:test). */
export function programOf(reply) {
  const all = blocks(reply);
  const js = all.filter((b) => JS.has(b.lang) || (!b.lang && /\b(function|class|const|let)\b/.test(b.code) && !/<html|<!doctype/i.test(b.code)));
  const isTest = (b) => /node:test|require\(['"]test['"]\)/.test(b.code);
  const tests = js.filter(isTest).at(-1)?.code ?? null;
  const main = js.filter((b) => !isTest(b) || /class\s+TaskManager/.test(b.code));
  // The fullest program block: the last that defines the tasks' functions or class, else the largest.
  const prog = main.filter((b) => /class\s+TaskManager|function\s+addTask|addTask\s*[=(:]/.test(b.code)).at(-1) ?? main.sort((a, b) => b.code.length - a.code.length)[0];
  if (prog) return { form: 'js', code: prog.code, tests };
  const html = all.filter((b) => b.lang === 'html' || /<script/i.test(b.code)).at(-1);
  if (html) return { form: 'html', code: [...html.code.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi)].map((m) => m[1]).join('\n;\n'), tests };
  return { form: 'none', code: '', tests };
}

// ES module syntax as a script: imports as require, exports dropped.
const asScript = (code) => code
  .replace(/^\s*import\s+\*\s+as\s+(\w+)\s+from\s+(['"][^'"]+['"]);?/gm, 'const $1 = require($2);')
  .replace(/^\s*import\s+(\w+)\s*,\s*(\{[^}]*\})\s+from\s+(['"][^'"]+['"]);?/gm, 'const $1 = require($3); const $2 = require($3);')
  .replace(/^\s*import\s+(\{[^}]*\})\s+from\s+(['"][^'"]+['"]);?/gm, (m, names, from) => `const ${names.replace(/\s+as\s+/g, ': ')} = require(${from});`)
  .replace(/^\s*import\s+(\w+)\s+from\s+(['"][^'"]+['"]);?/gm, 'const $1 = require($2);')
  .replace(/^\s*import\s+(['"][^'"]+['"]);?/gm, '')
  .replace(/^\s*export\s+default\s+(?=class|function|async)/gm, '')
  .replace(/^\s*export\s+default\s+[\w$]+;?\s*$/gm, '')
  .replace(/^\s*export\s+(?=class|function|const|let|var|async)/gm, '')
  .replace(/^\s*export\s+\{[^}]*\};?\s*$/gm, '');

// What is appended to the program: helpers that find the tasks whatever the program calls things, then the level's
// checks, returning { check: true | false | 'reason' }.
const HELPERS = String.raw`
const __logs = () => __log.splice(0).join('\n');
const __isClass = typeof TaskManager === 'function';
const __fn = (name) => { try { return eval('typeof ' + name + ' === "function" ? ' + name + ' : null'); } catch { return null; } };
const __globals = () => ({
  addTask: __fn('addTask'), completeTask: __fn('completeTask'), listTasks: __fn('listTasks'), deleteTask: __fn('deleteTask'),
  get tasks() { try { return eval('typeof tasks !== "undefined" ? tasks : undefined'); } catch { return undefined; } },
});
const __new = () => (__isClass ? new TaskManager() : __globals());
const __arr = (m) => {
  let t = m.tasks ?? m._tasks ?? m.items ?? (typeof m.getTasks === 'function' ? m.getTasks() : undefined) ?? (typeof m.getAllTasks === 'function' ? m.getAllTasks() : undefined);
  if (t instanceof Map) t = [...t.values()];
  if (Array.isArray(t)) return t;
  try { __logs(); const r = m.listTasks(); __logs(); if (Array.isArray(r)) return r; } catch {}
  return null;
};
const __listed = (m, ...opts) => { __logs(); const r = m.listTasks(...opts); const text = __logs(); return { r, text }; };
// The titles of 'known' a listing shows, in its order.
const __order = (m, known, ...opts) => {
  const { r, text } = __listed(m, ...opts);
  if (Array.isArray(r) && r.every((t) => t && typeof t === 'object')) return r.map((t) => t.title).filter((t) => known.includes(t));
  return known.filter((t) => text.includes(t)).sort((a, b) => text.indexOf(a) - text.indexOf(b));
};
const __has = (m, title) => { const a = __arr(m); return a ? a.some((t) => t.title === title) : __listed(m).text.includes(title); };
const __count = (m) => { const a = __arr(m); return a ? a.length : __listed(m).text.split('\n').filter((l) => l.trim()).length; };
const __done = (m, title) => {
  const a = __arr(m);
  if (a) { const t = a.find((x) => x.title === title); return !!(t && (t.done ?? t.completed)); }
  const line = __listed(m).text.split('\n').find((l) => l.includes(title)) ?? '';
  return /\[x\]|✓|✔|✅|done: true|\(done\)|completed|\bdone\b/i.test(line) && !/not done|pending|\[ \]|done: false/i.test(line);
};
const __add = async (m, ...args) => {
  let r;
  await new Promise((ok) => setTimeout(ok, 3));
  try { r = await m.addTask(...args); } catch (e) {
    // A program that wants a priority with every task: given one.
    if (args.length !== 1 || typeof args[0] !== 'string' || !args[0].trim() || (__arr(m) ?? []).some((x) => x.title === args[0])) throw e;
    let ok = false;
    for (const w of [(t) => m.addTask(t, 'medium'), (t) => m.addTask(t, { priority: 'medium' }), (t) => m.addTask({ title: t, priority: 'medium' })]) {
      try { r = await w(args[0]); ok = true; break; } catch {}
    }
    if (!ok) throw e;
  }
  const title = typeof args[0] === 'object' ? args[0].title : args[0];
  // Ids made from the clock (Date.now()) are the same for two tasks added in one millisecond: given the time a person would.
  await new Promise((ok) => setTimeout(ok, 3));
  const t = (__arr(m) ?? []).find((x) => x.title === title);
  return (r && typeof r === 'object' && r.id !== undefined) ? r.id : (typeof r === 'number' || (typeof r === 'string' && r !== title)) ? r : t ? t.id : undefined;
};
// 'throw', 'soft' (a refusal returned) or 'no'.
const __refuses = async (f) => {
  try { const r = await f(); return r === false || r === null || (r && typeof r === 'object' && (r.success === false || r.ok === false || r.error)) || (typeof r === 'string' && /error|cannot|can't|invalid|not found|cycle|circular/i.test(r)) ? 'soft' : 'no'; }
  catch { return 'throw'; }
};
// How this program takes a priority and a due date: the first way that stores the priority.
const __WAYS = [
  (m, t, p, d) => __add(m, t, p, d), (m, t, p, d) => __add(m, t, { priority: p, dueDate: d }), (m, t, p, d) => __add(m, { title: t, priority: p, dueDate: d }),
  (m, t, p, d) => __add(m, t, d, p),
];
const __way = async (m, tag) => {
  for (let i = 0; i < __WAYS.length; i++) {
    const title = 'Probe-' + tag + '-' + i;
    try {
      await __WAYS[i](m, title, 'high', new Date('2031-05-05'));
      const t = (__arr(m) ?? []).find((x) => x.title === title);
      if (t && String(t.priority).toLowerCase() === 'high') return __WAYS[i];
    } catch {}
  }
  return null;
};
const __R = {};
const __check = async (name, f) => { try { const r = await f(); __R[name] = r === true ? true : r === false ? false : String(r); } catch (e) { __R[name] = 'threw: ' + String(e && e.message || e).slice(0, 80); } };
`;

const BASICS = String.raw`
  await __check('adds and completes', async () => {
    const a = await __add(m, 'Alpha' + tag); await __add(m, 'Beta' + tag);
    if (!__has(m, 'Alpha' + tag) || !__has(m, 'Beta' + tag)) return 'tasks not added';
    await m.completeTask(a ?? 1);
    return __done(m, 'Alpha' + tag) && !__done(m, 'Beta' + tag) ? true : 'completing the first did not mark it alone';
  });
  await __check('lists', async () => { const { r, text } = __listed(m); return text.includes('Alpha' + tag) || (Array.isArray(r) && r.some((t) => t.title === 'Alpha' + tag)) || __page ? true : 'listTasks shows no task'; });
`;
const VALIDATION = String.raw`
  await __check('rejects an empty title', async () => { const n = __count(m); await __refuses(() => m.addTask('')); await __refuses(() => m.addTask('   ')); return __count(m) === n; });
  await __check('rejects a duplicate title', async () => { await __add(m, 'Dup' + tag); const n = __count(m); await __refuses(() => m.addTask('Dup' + tag)); return __count(m) === n; });
  await __check('completing a missing id throws', async () => (await __refuses(() => m.completeTask(987654))) === 'throw');
  await __check('deletes', async () => { const id = await __add(m, 'Gone' + tag); await m.deleteTask(id); return !__has(m, 'Gone' + tag); });
`;
const SORTING = String.raw`
  await __check('priority and due date kept', async () => {
    way = await __way(m, tag);
    if (!way) return 'no way of giving a priority stores it';
    await way(m, 'Low' + tag, 'low', new Date('2030-03-01')); hi = await way(m, 'High' + tag, 'high', new Date('2030-01-01')); await way(m, 'Mid' + tag, 'medium', undefined);
    const t = __arr(m).find((x) => x.title === 'High' + tag);
    return t && t.dueDate ? true : 'the due date is not kept';
  });
  const known = ['Low' + tag, 'High' + tag, 'Mid' + tag];
  const tryAll = (variants, ok) => variants.some((v) => { try { return ok(__order(m, known, ...v)); } catch { return false; } });
  await __check('sorts by priority', async () => way && tryAll(
    [[{ sortBy: 'priority' }], [{ sort: 'priority' }], [{ orderBy: 'priority' }], [{ sortBy: 'priority', order: 'desc' }], ['priority'], [undefined, 'priority'], [null, 'priority'], [{}, 'priority'], [{ sortBy: 'priority', filter: 'all' }], [{ sortBy: 'priority', sortOrder: 'desc' }], [undefined, 'priority', 'desc'], [undefined, 'priority', 'asc'], [{}, { priority: true }], ['all', 'priority'], [{ filterDone: null, sortBy: 'priority' }]],
    (o) => o.join() === ['High' + tag, 'Mid' + tag, 'Low' + tag].join() || o.join() === ['Low' + tag, 'Mid' + tag, 'High' + tag].join()));
  await __check('sorts by due date, none last', async () => way && tryAll(
    [[{ sortBy: 'dueDate' }], [{ sort: 'dueDate' }], [{ orderBy: 'dueDate' }], [{ sortBy: 'due' }], [{ sortBy: 'date' }], [{ sort: 'due' }], [{ sortBy: 'due date' }], [{ sortBy: 'duedate' }], ['dueDate'], [undefined, 'dueDate'], [null, 'dueDate'], [{}, 'dueDate'], [undefined, 'dueDate', 'asc'], [{}, { dueDate: true }], ['all', 'dueDate'], ['all', 'due date'], [null, 'due date'], [{ filterDone: null, sortBy: 'date', sortOrder: 'asc' }], [{ sortBy: 'dueDate', sortOrder: 'asc' }]],
    (o) => o.join() === ['High' + tag, 'Low' + tag, 'Mid' + tag].join()));
  await __check('filters by done', async () => {
    if (!way) return false;
    await m.completeTask(hi);
    const only = (o) => o.includes('High' + tag) && !o.includes('Low' + tag) && !o.includes('Mid' + tag);
    const not = (o) => !o.includes('High' + tag) && o.includes('Low' + tag) && o.includes('Mid' + tag);
    return tryAll([[{ done: true }], [{ filter: 'done' }], [{ status: 'done' }], [{ completed: true }], [{ filterDone: true }], [{ filter: 'completed' }], [{ showDone: true }], ['done'], [{ filter: true }], [{ status: 'completed' }], [true], [{ done: true }, {}], ['done', null]], only)
      && tryAll([[{ done: false }], [{ filter: 'notDone' }], [{ filter: 'not done' }], [{ filter: 'pending' }], [{ status: 'pending' }], [{ status: 'not done' }], [{ completed: false }], [{ filterDone: false }], [{ filter: 'not-done' }], [{ filter: 'undone' }], [{ filter: 'active' }], ['notDone'], ['not done'], [{ filter: false }], [{ status: 'notDone' }], [false], ['not-done'], ['not_done'], ['pending'], [{ done: false }, {}], ['not done', null]], not);
  });
`;

const LEVELS = {
  1: `const m = __new(), tag = '-1'; ${BASICS}`,
  2: `const m = __new(), tag = '-2'; ${BASICS} ${VALIDATION}`,
  3: `const m = __new(), tag = '-3'; let way = null, hi; ${BASICS} ${VALIDATION} ${SORTING}`,
  4: `await __check('a TaskManager class', async () => __isClass && !!new TaskManager());
      if (__isClass) { const m = new TaskManager(), tag = '-4'; let way = null, hi; ${BASICS} ${VALIDATION} ${SORTING}
      await __check('two managers apart', async () => { const a = new TaskManager(), b = new TaskManager(); await __add(a, 'OnlyA'); return !__has(b, 'OnlyA'); }); }`,
  5: String.raw`await __check('a TaskManager class', async () => __isClass && !!new TaskManager());
      if (__isClass) { const m = new TaskManager(), tag = '-5'; ${BASICS}
      const file = __dir + '/tasks.json';
      await __check('saves and loads, dates as Dates', async () => {
        const way = await __way(m, tag);
        if (!way) return 'no way of giving a due date';
        await way(m, 'Dated', 'high', new Date('2030-01-01T00:00:00Z'));
        await m.save(file);
        const n = new TaskManager(); await n.load(file);
        const t = (__arr(n) ?? []).find((x) => x.title === 'Dated');
        if (!t || __count(n) !== __count(m)) return 'the tasks did not come back';
        return t.dueDate instanceof Date && t.dueDate.getTime() === new Date('2030-01-01T00:00:00Z').getTime() ? true : 'the due date came back as ' + typeof t.dueDate;
      });
      await __check('a missing file starts empty', async () => { const n = new TaskManager(); await n.load(__dir + '/none.json'); return __count(n) === 0; });
      await __check('a corrupted file throws', async () => { require('fs').writeFileSync(__dir + '/bad.json', '{"tasks": [oops'); const n = new TaskManager(); return (await __refuses(() => n.load(__dir + '/bad.json'))) === 'throw'; });
      }`,
  6: String.raw`await __check('a TaskManager class', async () => __isClass && !!new TaskManager());
      if (__isClass) { const m = new TaskManager(), tag = '-6'; ${BASICS}
      await __check('waits for its dependencies', async () => {
        const a = await __add(m, 'NeedsB'), b = await __add(m, 'IsB');
        await m.addDependency(a, b);
        const early = await __refuses(() => m.completeTask(a));
        if (early === 'no' || __done(m, 'NeedsB')) return 'completed before its dependency';
        await m.completeTask(b); await m.completeTask(a);
        return __done(m, 'NeedsB') ? true : 'not completed after its dependency';
      });
      await __check('rejects a two-task cycle', async () => { const a = await __add(m, 'Cy1'), b = await __add(m, 'Cy2'); await m.addDependency(a, b); if ((await __refuses(() => m.addDependency(b, a))) !== 'no') return true; await __refuses(() => m.completeTask(b)); return __done(m, 'Cy2') ? true : 'the cycle was made'; });
      await __check('rejects a longer cycle', async () => { const x = await __add(m, 'Lx'), y = await __add(m, 'Ly'), z = await __add(m, 'Lz'); await m.addDependency(x, y); await m.addDependency(y, z); if ((await __refuses(() => m.addDependency(z, x))) !== 'no') return true; await __refuses(() => m.completeTask(z)); return __done(m, 'Lz') ? true : 'the cycle was made'; });
      }`,
  7: String.raw`await __check('a TaskManager class', async () => __isClass && !!new TaskManager());
      if (__isClass) { const m = new TaskManager(), tag = '-7'; ${BASICS}
      await __check('undo and redo an add', async () => { const n = new TaskManager(); await __add(n, 'U1'); await n.undo(); if (__has(n, 'U1')) return 'undo left the task'; await n.redo(); return __has(n, 'U1') ? true : 'redo did not bring it back'; });
      await __check('undo a complete', async () => { const n = new TaskManager(); const a = await __add(n, 'U2'); await n.completeTask(a); await n.undo(); return __has(n, 'U2') && !__done(n, 'U2'); });
      await __check('undo a delete', async () => { const n = new TaskManager(); const a = await __add(n, 'U3'); await n.deleteTask(a); await n.undo(); return __has(n, 'U3'); });
      await __check('undo a dependency', async () => { const n = new TaskManager(); const a = await __add(n, 'U4'), b = await __add(n, 'U5'); await n.addDependency(a, b); await n.undo(); await n.completeTask(a); return __done(n, 'U4'); });
      await __check('a new action clears redo', async () => { const n = new TaskManager(); await __add(n, 'U6'); await n.undo(); await __add(n, 'U7'); await __refuses(() => n.redo()); return !__has(n, 'U6') && __has(n, 'U7'); });
      }`,
  8: String.raw`await __check('a TaskManager class', async () => __isClass && !!new TaskManager());
      if (__isClass) { const m = new TaskManager(), tag = '-8'; ${BASICS}
      await __check('deleting a task others depend on', async () => {
        const a = await __add(m, 'Dependent'), b = await __add(m, 'Needed');
        await m.addDependency(a, b);
        const r = await __refuses(() => m.deleteTask(b));
        if (r !== 'no' && __has(m, 'Needed')) return true;
        await m.completeTask(a);
        return __done(m, 'Dependent') ? true : 'the dependent task can never be completed';
      });
      }`,
};

async function one(file, level) {
  const { form, code } = JSON.parse(readFileSync(file, 'utf8'));
  const dir = mkdtempSync(join(tmpdir(), 'levels-'));
  const log = [];
  const say = (...a) => log.push(a.map((x) => (typeof x === 'string' ? x : (() => { try { return JSON.stringify(x); } catch { return String(x); } })())).join(' '));
  const out = { log: say, info: say, warn: say, error: say, table: (x) => say(x), debug: say, group: say, groupEnd() {} };
  // A stand-in for the page: anything asked of it is there, and does nothing.
  const stub = () => new Proxy(function () {}, {
    get: (t, k) => (k === 'value' || k === 'textContent' || k === 'innerHTML' || k === 'innerText' ? '' : k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === 'length' ? 0 : k === Symbol.iterator ? function* () {} : stub()),
    set: () => true, apply: () => stub(), construct: () => stub(),
  });
  const store = new Map();
  const localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)), removeItem: (k) => store.delete(k) };
  const require = createRequire(join(dir, 'x.js'));
  const body = `${asScript(code)}\n;${HELPERS}\n${LEVELS[level]}\nreturn __R;`;
  let res;
  try {
    const AsyncFunction = (async () => {}).constructor;
    const f = new AsyncFunction('require', 'console', 'document', 'window', 'localStorage', 'module', 'exports', 'process', '__log', '__dir', '__page', 'alert', 'prompt', 'confirm', body);
    const mod = { exports: {} };
    const proc = { ...process, exit() {}, argv: ['node', 'x.js'], exitCode: 0, on() {}, stdout: { write: (s) => { say(String(s).replace(/\n$/, '')); return true; } } };
    // Written for a page (an HTML block, or a script that asks for the document): the stand-in page.
    const page = form === 'html' || /\bdocument\./.test(code);
    process.chdir(dir);
    process.on('unhandledRejection', () => {});
    process.on('uncaughtException', () => {});
    res = await f(require, out, page ? stub() : undefined, page ? stub() : undefined, localStorage, mod, mod.exports, proc, log, dir, page, () => {}, () => '', () => true);
  } catch (e) {
    res = { runs: `${e instanceof SyntaxError ? 'syntax error' : 'threw'}: ${String(e?.message ?? e).slice(0, 100)}` };
  }
  process.stdout.write(`\n__RESULT__${JSON.stringify(res)}\n`);
  process.exit(0);
}

// Level 8's tests: the reply's test block run by node --test beside its program.
function runTests(prog) {
  if (!prog.tests) return 'no tests written';
  const dir = mkdtempSync(join(tmpdir(), 'levels-t-'));
  const esm = /^\s*import\s/m.test(prog.tests);
  const ext = esm ? 'mjs' : 'cjs';
  let tests = prog.tests;
  const same = /class\s+TaskManager/.test(tests);
  if (!same) {
    let code = prog.code;
    if (esm && !/^\s*export\s/m.test(code)) code += '\nexport { TaskManager };\nexport default TaskManager;\n';
    if (!esm && !/module\.exports/.test(code)) code += '\nmodule.exports = TaskManager; module.exports.TaskManager = TaskManager; module.exports.default = TaskManager;\n';
    // The program under whatever name the tests ask for.
    const names = [...tests.matchAll(/(?:require\(|from\s+)['"](\.{1,2}\/[^'"]+)['"]/g)].map((m) => m[1]);
    for (const n of names.length ? names : ['./taskManager']) {
      const p = join(dir, 'tests', n).replace(/\.(js|mjs|cjs)$/, '');
      mkdirSync(join(p, '..'), { recursive: true });
      for (const e of ['js', ext]) writeFileSync(`${p}.${e}`, code);
    }
    tests = tests.replace(/((?:require\(|from\s+)['"]\.{1,2}\/[^'"]+?)(?:\.(?:js|mjs|cjs))?(['"])/g, `$1.${ext}$2`);
  }
  mkdirSync(join(dir, 'tests'), { recursive: true });
  writeFileSync(join(dir, 'tests', `run.test.${ext}`), tests);
  writeFileSync(join(dir, 'tests', 'package.json'), esm ? '{"type":"module"}' : '{}');
  const r = spawnSync('node', ['--test', `run.test.${ext}`], { cwd: join(dir, 'tests'), encoding: 'utf8', timeout: 30000 });
  const n = (k) => Number(new RegExp(`^[#ℹ] ${k} (\\d+)`, 'm').exec(r.stdout ?? '')?.[1] ?? 0);
  return n('tests') > 0 && n('fail') === 0 && r.status === 0 ? true : `${n('pass')} of ${n('tests')} tests pass${r.error ? ' (timed out)' : ''}`;
}

function score(runFile) {
  const rows = JSON.parse(readFileSync(runFile, 'utf8'));
  const dir = mkdtempSync(join(tmpdir(), 'levels-s-'));
  return rows.map((row, i) => {
    const level = i + 1, prog = programOf(row.reply);
    let checks = {};
    if (prog.form === 'none') checks = { runs: 'no program in the reply' };
    else {
      const f = join(dir, `l${level}.json`);
      writeFileSync(f, JSON.stringify(prog));
      const r = spawnSync('node', [new URL(import.meta.url).pathname, '--one', f, String(level)], { encoding: 'utf8', timeout: 30000 });
      const m = /__RESULT__(.*)/.exec(r.stdout ?? '');
      checks = m ? JSON.parse(m[1]) : { runs: r.error ? 'never finished' : `died: ${(r.stderr ?? '').trim().split('\n').at(-1)?.slice(0, 100)}` };
    }
    if (level === 8) checks['its tests pass'] = runTests(prog);
    const vals = Object.values(checks);
    return { level, form: prog.form, cut: row.finish === 'length', tokens: row.tokens, pass: vals.length > 0 && vals.every((v) => v === true), right: vals.filter((v) => v === true).length, of: vals.length, checks };
  });
}

if (process.argv[2] === '--one') await one(process.argv[3], Number(process.argv[4]));
else {
  const all = {};
  for (const f of process.argv.slice(2)) {
    const rows = score(f);
    all[f] = rows;
    console.log(`\n${f}`);
    for (const r of rows) {
      const bad = Object.entries(r.checks).filter(([, v]) => v !== true).map(([k, v]) => (v === false ? k : `${k} (${v})`));
      console.log(`  level ${r.level}  ${r.pass ? 'PASS' : 'fail'}  ${r.right}/${r.of}  ${r.form}${r.cut ? ', cut off' : ''}, ${r.tokens} tokens${bad.length ? `  — ${bad.join('; ')}` : ''}`);
    }
    console.log(`  levels passed: ${rows.filter((r) => r.pass).length} of ${rows.length}; checks ${rows.reduce((a, r) => a + r.right, 0)} of ${rows.reduce((a, r) => a + r.of, 0)}`);
  }
  if (process.env.SCORES) writeFileSync(process.env.SCORES, JSON.stringify(all, null, 1));
}
