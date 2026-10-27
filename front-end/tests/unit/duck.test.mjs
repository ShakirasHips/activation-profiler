import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { scenes, POND, RIGHT, LEFT } from '../../chat/duck.js';

const SWAP = { '(': ')', ')': '(', '<': '>', '>': '<', '/': '\\', '\\': '/', '`': "'", "'": '`' };
const mirror = (row) => [...row].reverse().map((c) => SWAP[c] ?? c).join('');

test('the right-facing duck is the left-facing one mirrored', () => {
  const m = LEFT.map(mirror);
  // The same picture, moved sideways by one amount for every row.
  const shifts = [0, 1, 2, 3, -1, -2, -3];
  const fits = shifts.filter((s) => RIGHT.every((r, k) => {
    const want = s >= 0 ? ' '.repeat(s) + m[k] : m[k].slice(-s);
    return r.trimEnd() === want.trimEnd();
  }));
  assert.ok(fits.length === 1, `RIGHT isn't LEFT mirrored:\n${RIGHT.join('\n')}\n\nmirrored:\n${m.join('\n')}`);
});

test('every frame of every scene is the same size', () => {
  for (const [name, scene] of Object.entries(scenes)) {
    for (let i = 0; i < 120; i++) {
      const rows = scene(i).split('\n');
      assert.equal(rows.length, 5, `${name} frame ${i}`);
      for (const r of rows) assert.equal(r.length, POND, `${name} frame ${i}: ${JSON.stringify(r)}`);
    }
  }
});

test("the 404 page's lost duck is the chat's duck", () => {
  const page = readFileSync(new URL('../../404.html', import.meta.url), 'utf8');
  // The page writes the rows in JavaScript, so read them the same way.
  const rows = (name) => new Function(`return ${page.match(new RegExp(`var ${name} = (\\[.*\\]);`))[1]}`)();
  assert.deepEqual(rows('R'), RIGHT);
  assert.deepEqual(rows('L'), LEFT);
});
