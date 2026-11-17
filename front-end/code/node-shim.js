// A Node program run in the page's sandbox (page-check.js's scriptToCheck; 2026-11-16): the chat tries what a reply
// wrote, and a console program for Node (`require`, `fs/promises`, `process`, `node:test`) can't run in a browser as
// it is, so nothing was seen of it. Here it is wrapped in a function with stand-ins for what such programs ask of
// Node: files kept in memory (a missing one fails with ENOENT, as Node's), `path`, `assert`, `node:test` (its tests
// run in order once the program's own lines are done; one that fails makes the run fail), `process`, `module`. Its
// `import` and `export` lines are rewritten as `require` and plain declarations. Not Node: enough of it for a
// program's own example calls to print what they would.

/** The stand-ins, as the text put before the program (inside the function that wraps it). */
export const NODE_SHIM = String.raw`
const __files = new Map();
const __name = (p) => String(p).replace(/^\.\//, '');
const __enoent = (p, call) => Object.assign(new Error("ENOENT: no such file or directory, " + call + " '" + p + "'"), { code: 'ENOENT', errno: -2, syscall: call, path: String(p) });
const __read = (p, o) => { if (!__files.has(__name(p))) throw __enoent(p, 'open'); const t = __files.get(__name(p)); return o === undefined || (typeof o === 'object' && o && !o.encoding) ? { toString: () => t, length: t.length } : t; };
const __fsSync = {
  readFileSync: __read,
  writeFileSync: (p, d) => { __files.set(__name(p), String(d)); },
  appendFileSync: (p, d) => { __files.set(__name(p), (__files.get(__name(p)) || '') + String(d)); },
  existsSync: (p) => __files.has(__name(p)),
  unlinkSync: (p) => { if (!__files.delete(__name(p))) throw __enoent(p, 'unlink'); },
  rmSync: (p) => { __files.delete(__name(p)); },
  mkdirSync: () => {},
  readdirSync: () => [...__files.keys()],
  statSync: (p) => { const t = __read(p, 'utf8'); return { size: t.length, isFile: () => true, isDirectory: () => false, mtime: new Date() }; },
  renameSync: (a, b) => { const t = __read(a, 'utf8'); __files.delete(__name(a)); __files.set(__name(b), t); },
  copyFileSync: (a, b) => { __files.set(__name(b), __read(a, 'utf8')); },
};
const __fsp = {};
for (const k of Object.keys(__fsSync)) __fsp[k.replace(/Sync$/, '')] = async (...a) => __fsSync[k](...a);
__fsp.access = async (p) => { if (!__files.has(__name(p))) throw __enoent(p, 'access'); };
__fsp.rm = async (p, o) => { if (!__files.delete(__name(p)) && !(o && o.force)) throw __enoent(p, 'rm'); };
delete __fsp.exists;
const __fs = Object.assign({ promises: __fsp, constants: { F_OK: 0, R_OK: 4, W_OK: 2 } }, __fsSync);
for (const k of ['readFile', 'writeFile', 'appendFile', 'unlink', 'mkdir', 'readdir', 'stat', 'rename', 'copyFile', 'access']) {
  __fs[k] = (...a) => { const cb = typeof a[a.length - 1] === 'function' ? a.pop() : () => {}; __fsp[k](...a).then((v) => cb(null, v), (e) => cb(e)); };
}
const __path = {
  sep: '/',
  join: (...a) => a.filter(Boolean).join('/').replace(/\/+/g, '/'),
  resolve: (...a) => a.filter(Boolean).join('/').replace(/\/+/g, '/'),
  basename: (p, ext) => { const b = String(p).split('/').pop(); return ext && b.endsWith(ext) ? b.slice(0, -ext.length) : b; },
  dirname: (p) => String(p).split('/').slice(0, -1).join('/') || '.',
  extname: (p) => { const b = String(p).split('/').pop(), i = b.lastIndexOf('.'); return i > 0 ? b.slice(i) : ''; },
};
const __same = (a, b) => {
  if (a === b || (a !== a && b !== b)) return true;
  if (a instanceof Date && b instanceof Date) return a.getTime() === b.getTime();
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (a instanceof Map && b instanceof Map) return __same([...a], [...b]);
  if (a instanceof Set && b instanceof Set) return __same([...a], [...b]);
  const ka = Object.keys(a), kb = Object.keys(b);
  return Array.isArray(a) === Array.isArray(b) && ka.length === kb.length && ka.every((k) => __same(a[k], b[k]));
};
const __show = (v) => { try { return typeof v === 'string' ? JSON.stringify(v) : v instanceof Error ? String(v) : JSON.stringify(v) ?? String(v); } catch (e) { return String(v); } };
const __fail = (m, d) => { throw Object.assign(new Error(m instanceof Error ? m.message : m || d), { code: 'ERR_ASSERTION', name: 'AssertionError' }); };
const __matches = (e, want) => !want || (want instanceof RegExp ? want.test(String(e && e.message !== undefined ? e.message : e)) : typeof want === 'function' ? (want.prototype !== undefined && e instanceof want) || (want.prototype === undefined && want(e) === true) : typeof want === 'object' ? Object.keys(want).every((k) => (want[k] instanceof RegExp ? want[k].test(e[k]) : __same(e[k], want[k]))) : true);
const __assert = (v, m) => { if (!v) __fail(m, 'The expression evaluated to a falsy value'); };
Object.assign(__assert, {
  ok: __assert,
  equal: (a, b, m) => { if (a != b) __fail(m, __show(a) + ' == ' + __show(b)); },
  notEqual: (a, b, m) => { if (a == b) __fail(m, __show(a) + ' != ' + __show(b)); },
  strictEqual: (a, b, m) => { if (!Object.is(a, b)) __fail(m, 'Expected ' + __show(b) + ', got ' + __show(a)); },
  notStrictEqual: (a, b, m) => { if (Object.is(a, b)) __fail(m, 'Expected something other than ' + __show(b)); },
  deepEqual: (a, b, m) => { if (!__same(a, b)) __fail(m, 'Expected ' + __show(b) + ', got ' + __show(a)); },
  deepStrictEqual: (a, b, m) => { if (!__same(a, b)) __fail(m, 'Expected ' + __show(b) + ', got ' + __show(a)); },
  notDeepStrictEqual: (a, b, m) => { if (__same(a, b)) __fail(m, 'Expected values to differ'); },
  match: (s, re, m) => { if (!re.test(s)) __fail(m, __show(s) + ' does not match ' + re); },
  fail: (m) => __fail(m, 'Failed'),
  throws: (fn, want, m) => { let threw = false; try { fn(); } catch (e) { threw = true; if (!__matches(e, typeof want === 'string' ? null : want)) throw e; } if (!threw) __fail(typeof want === 'string' ? want : m, 'Missing expected exception'); },
  doesNotThrow: (fn) => { fn(); },
  rejects: async (p, want, m) => { let threw = false; try { await (typeof p === 'function' ? p() : p); } catch (e) { threw = true; if (!__matches(e, typeof want === 'string' ? null : want)) throw e; } if (!threw) __fail(typeof want === 'string' ? want : m, 'Missing expected rejection'); },
  doesNotReject: async (p) => { await (typeof p === 'function' ? p() : p); },
});
__assert.strict = __assert;
const __tests = [], __hooks = { beforeEach: [], afterEach: [], before: [], after: [] };
let __prefix = '';
const __test = (name, opts, fn) => { if (typeof opts === 'function') fn = opts; if (typeof name === 'function') { fn = name; name = fn.name || 'test'; } __tests.push({ name: __prefix + name, fn, skip: !!(opts && opts.skip) || !fn }); };
const __describe = (name, opts, fn) => { if (typeof opts === 'function') fn = opts; const was = __prefix; __prefix += name + ' > '; try { fn(); } finally { __prefix = was; } };
Object.assign(__test, { test: __test, it: __test, describe: __describe, suite: __describe, skip: () => {}, todo: () => {},
  beforeEach: (f) => __hooks.beforeEach.push(f), afterEach: (f) => __hooks.afterEach.push(f), before: (f) => __hooks.before.push(f), after: (f) => __hooks.after.push(f), mock: { fn: (f) => f || (() => {}) } });
const __runTests = async () => {
  if (!__tests.length) return;
  const failed = [];
  const ctx = { diagnostic: () => {}, skip: () => {}, test: async (n, f) => f(ctx) };
  for (const h of __hooks.before) await h();
  for (let i = 0; i < __tests.length; i++) {
    const t = __tests[i];
    if (t.skip) { console.log('skipped - ' + t.name); continue; }
    try {
      for (const h of __hooks.beforeEach) await h();
      await t.fn(ctx);
      for (const h of __hooks.afterEach) await h();
      console.log('ok - ' + t.name);
    } catch (e) { failed.push(t.name); console.log('not ok - ' + t.name + ': ' + (e && e.message !== undefined ? e.message : e)); }
  }
  for (const h of __hooks.after) await h();
  console.log('tests ' + __tests.length + ', pass ' + (__tests.length - failed.length) + ', fail ' + failed.length);
  if (failed.length) throw new Error(failed.length + ' of ' + __tests.length + ' tests failed: ' + failed.slice(0, 3).join('; '));
};
class __Emitter { constructor() { this.l = {}; } on(n, f) { (this.l[n] = this.l[n] || []).push(f); return this; } once(n, f) { const g = (...a) => { this.off(n, g); f(...a); }; return this.on(n, g); } off(n, f) { this.l[n] = (this.l[n] || []).filter((x) => x !== f); return this; } emit(n, ...a) { (this.l[n] || []).slice().forEach((f) => f(...a)); return !!(this.l[n] || []).length; } }
__Emitter.prototype.addListener = __Emitter.prototype.on; __Emitter.prototype.removeListener = __Emitter.prototype.off; __Emitter.EventEmitter = __Emitter;
let __earlier = null;
// A default import: the module's default where it has one (an ESM program's), the module itself otherwise.
const __default = (m) => (m && m.default !== undefined ? m.default : m);
const module = { exports: {} };
let exports = module.exports;
const __dirname = '.', __filename = './index.js';
const process = { argv: ['node', 'index.js'], env: {}, platform: 'linux', exitCode: 0, exit: () => {}, cwd: () => '.', on: () => process, once: () => process, nextTick: (f, ...a) => { Promise.resolve().then(() => f(...a)); },
  stdout: { write: (s) => { console.log(String(s).replace(/\n$/, '')); return true; }, isTTY: false }, stderr: { write: (s) => { console.error(String(s).replace(/\n$/, '')); return true; } }, hrtime: Object.assign(() => [0, 0], { bigint: () => 0n }), memoryUsage: () => ({ heapUsed: 0 }), version: 'v22.0.0', versions: { node: '22.0.0' } };
const __modules = {
  fs: __fs, 'fs/promises': __fsp, path: __path, assert: __assert, 'assert/strict': __assert, test: __test, events: __Emitter,
  os: { EOL: '\n', tmpdir: () => 'tmp', homedir: () => '.', platform: () => 'linux' },
  util: { inspect: __show, promisify: (f) => (...a) => new Promise((ok, no) => f(...a, (e, v) => (e ? no(e) : ok(v)))), format: (...a) => a.join(' '), isDeepStrictEqual: __same },
  crypto: { randomUUID: () => (globalThis.crypto && globalThis.crypto.randomUUID ? globalThis.crypto.randomUUID() : 'id-' + Math.random().toString(36).slice(2)), randomBytes: (n) => ({ toString: () => Array.from({ length: n }, () => Math.floor(Math.random() * 256).toString(16).padStart(2, '0')).join('') }) },
  readline: { createInterface: () => ({ question: (q, cb) => cb(''), on: () => {}, close: () => {}, prompt: () => {}, setPrompt: () => {} }) },
  timers: { setTimeout, setInterval, clearTimeout, clearInterval }, 'timers/promises': { setTimeout: (ms, v) => new Promise((ok) => setTimeout(() => ok(v), ms)) },
  process, child_process: { execSync: () => '', exec: (c, cb) => { if (typeof cb === 'function') cb(null, '', ''); }, spawn: () => new __Emitter() },
  url: { fileURLToPath: (u) => String(u).replace(/^file:\/\//, ''), pathToFileURL: (p) => ({ href: 'file://' + p }) },
};
const require = (m) => { const k = String(m).replace(/^node:/, ''); if (/^\.{1,2}\//.test(k) && __earlier) return __earlier; if (!(k in __modules)) throw Object.assign(new Error("Cannot find module '" + m + "'"), { code: 'MODULE_NOT_FOUND' }); return __modules[k]; };
require.main = module;
const __import = async (m) => { const v = require(m); return Object.assign({ default: v }, v); };
`;

/** Whether `js` is a program for Node: it asks for a module, the process or the file's own folder, or is written
 *  with import and export lines. */
export function forNode(js) {
  return /\brequire\s*\(|^\s*(import|export)\s|\bprocess\.(argv|env|exit|stdout|stderr|stdin|on|cwd|exitCode|nextTick)\b|\b__dirname\b|\b__filename\b|\bimport\s*\(/m.test(js)
    || (/\bmodule\.exports\b/.test(js) && !/typeof\s+module\b/.test(js));
}

// A program's import and export lines as `require` and plain declarations, and the names it exports.
function plain(js) {
  const names = (list) => list.replace(/\b([\w$]+)\s+as\s+([\w$]+)/g, '$1: $2');
  const out = new Set();
  let byDefault = null;
  for (const m of js.matchAll(/^[ \t]*export\s+(?:async\s+)?(?:const|let|var|function\*?|class)\s+([\w$]+)/gm)) out.add(m[1]);
  for (const m of js.matchAll(/^[ \t]*export\s*\{([^}]*)\}\s*;?[ \t]*$/gm)) for (const n of m[1].split(',')) { const [a, b] = n.trim().split(/\s+as\s+/); if (a) out.add(b && b !== 'default' ? `${b}: ${a}` : a); if (b === 'default') byDefault = a; }
  byDefault ??= /^[ \t]*export\s+default\s+(?:async\s+)?(?:function\*?|class)\s+([\w$]+)/m.exec(js)?.[1] ?? null;
  const body = js
    .replace(/^[ \t]*#!.*$/m, '')
    .replace(/^([ \t]*)import\s+([\w$]+)\s*,\s*\{([^}]*)\}\s*from\s*(['"][^'"]+['"])\s*;?/gm, (_, s, d, list, m) => `${s}const ${d} = __default(require(${m})); const {${names(list)}} = require(${m});`)
    .replace(/^([ \t]*)import\s+\*\s+as\s+([\w$]+)\s+from\s*(['"][^'"]+['"])\s*;?/gm, '$1const $2 = require($3);')
    .replace(/^([ \t]*)import\s+\{([^}]*)\}\s*from\s*(['"][^'"]+['"])\s*;?/gm, (_, s, list, m) => `${s}const {${names(list)}} = require(${m});`)
    .replace(/^([ \t]*)import\s+([\w$]+)\s+from\s*(['"][^'"]+['"])\s*;?/gm, '$1const $2 = __default(require($3));')
    .replace(/^([ \t]*)import\s*(['"][^'"]+['"])\s*;?/gm, '$1require($2);')
    .replace(/\bimport\s*\(/g, '__import(')
    .replace(/\bimport\.meta\.url\b/g, '"file://./index.js"')
    .replace(/^([ \t]*)export\s+default\s+(?=(async\s+)?function\b|class\b)/gm, '$1')
    .replace(/^([ \t]*)export\s+default\s+/gm, '$1module.exports.default = ')
    .replace(/^[ \t]*export\s*\{[^}]*\}\s*;?[ \t]*$/gm, '')
    .replace(/^([ \t]*)export\s+(?=(const|let|var|function|class|async)\b)/gm, '$1');
  // What it exports, onto module.exports (a program that set module.exports itself keeps that).
  const given = [...out].map((n) => `try { __x[${JSON.stringify(n.split(':')[0].trim())}] = ${n.split(':').pop().trim()}; } catch (e) {}`).join(' ');
  const main = byDefault ? `try { if (__x.default === undefined) __x.default = ${byDefault}; } catch (e) {}` : '';
  return `${body}\n;{ const __x = module.exports; if (__x && (typeof __x === 'object' || typeof __x === 'function')) { ${given} ${main} } }`;
}

/** `js`, a program for Node, as one a browser can run: its import and export lines as `require` and plain
 *  declarations, inside a function that has the stand-ins, its tests (node:test) run when its own lines are done.
 *  `earlier`: the program the conversation wrote before, which this one may ask for as a file of its own
 *  (`require('./taskManager.js')`, tests written for the class of the reply before): it is run first, silently, and
 *  what it exports is what any relative module gives. `after`: lines run after the program's own, among its names
 *  (a test of one thing asked for, page-check.js's runChecks). */
export function asNode(js, earlier = null, after = '') {
  const wants = earlier && /(\brequire\s*\(|\bfrom\s*|\bimport\s*\(?\s*)['"]\.{1,2}\//.test(js);
  const first = wants
    ? `__earlier = await (async () => { const console = { log() {}, error() {}, warn() {}, info() {}, table() {}, debug() {} }; const __tests = [], module = { exports: {} }; let exports = module.exports; const __runTests = async () => {};\n{\n${plain(earlier)}\n}\nreturn module.exports; })().catch(() => null);`
    : '';
  // The program in a block of its own: its own `__dirname` or `__filename` (ESM programs declare them) shadow ours.
  return `(async () => {${NODE_SHIM}\n${first}\n{\n${plain(js)}\n;${after}\n}\n;await __runTests();\n})();`;
}
