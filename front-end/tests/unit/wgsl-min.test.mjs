// The build's WGSL minifier (wgsl-min.mjs): comments and whitespace go, nothing else.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { minWgsl, minWgslIn } from '../../wgsl-min.mjs';

test('comments, indentation and blank lines go; the code stays', () => {
  assert.equal(minWgsl('  // a note\n  let x = 1;   // more\n\n  /* a /* nested */ block */ let  y = x;\n'), 'let x = 1;\nlet y = x;');
});

test("a literal's ${…} stay where they were, and one inside a comment goes with it", () => {
  const code = 'const a = 1;\nconst s = (XS) => /* wgsl */ `\n  // the input, ${XS} floats\n  var<workgroup> xs: array<f32, ${XS}>;\n  fn f() { }\n`;\nconst t = `// not WGSL`;\n';
  assert.equal(minWgslIn(code), 'const a = 1;\nconst s = (XS) => /* wgsl */ `var<workgroup> xs: array<f32, ${XS}>;\nfn f() { }`;\nconst t = `// not WGSL`;\n');
});

test("chat-gpu.js's shaders: only comments and whitespace differ", () => {
  const src = readFileSync(new URL('../../chat/chat-gpu.js', import.meta.url), 'utf8');
  const min = minWgslIn(src);
  // Each literal marked wgsl, its text as words: the same once comments are taken out.
  const literals = (code) => [...code.matchAll(/\/\*\s*wgsl\s*\*\/\s*`([^`]*)`/g)].map((m) => m[1]);
  const words = (t) => t.replace(/\/\/[^\n]*/g, ' ').replace(/\/\*[\s\S]*?\*\//g, ' ').split(/\s+/).filter(Boolean);
  const a = literals(src), b = literals(min);
  assert.ok(a.length >= 4);
  assert.equal(b.length, a.length);
  a.forEach((t, i) => assert.deepEqual(words(b[i]), words(t)));
  assert.ok(b.every((t) => !t.includes('//')));
  // Outside the shaders the module is as it was.
  assert.equal(min.replace(/\/\*\s*wgsl\s*\*\/\s*`[^`]*`/g, ''), src.replace(/\/\*\s*wgsl\s*\*\/\s*`[^`]*`/g, ''));
});
