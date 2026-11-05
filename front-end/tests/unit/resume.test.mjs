import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pieces, resumable } from '../../chat/resume.js';

const FILE = Uint8Array.from({ length: 100_000 }, (_, i) => (i * 31) % 251);

/** A server for FILE: each answer (from a Range's start, if asked with one) comes in 4 KB pieces, and `cut(n)` says
 *  what happens to the n-th answer: 'drop' after `at` bytes (an error), 'end' (the body ends short), 'hang' (nothing
 *  more ever comes), or nothing. `ranges: false` answers every request with the whole file (200). Records requests. */
function server({ cut = () => null, ranges = true, headers = {}, bytes = false } = {}) {
  const asked = [];
  const fetchFn = async (url, opts = {}) => {
    const range = opts.headers?.range;
    asked.push(range ?? 'all');
    const from = range && ranges ? Number(/bytes=(\d+)-/.exec(range)[1]) : 0;
    const how = cut(asked.length);
    let at = from;
    // A byte stream's close answers a waiting BYOB read with nothing, as the spec's sources do (Node's doesn't by itself).
    const close = (ctl) => {
      ctl.close();
      if (bytes) ctl.byobRequest?.respond(0);
    };
    const body = new ReadableStream({
      ...(bytes ? { type: 'bytes' } : {}),
      pull(ctl) {
        if (how && at - from >= how.at) {
          if (how.kind === 'drop') return ctl.error(new TypeError('network error'));
          if (how.kind === 'end') return close(ctl);
          return new Promise(() => {}); // hang
        }
        if (at >= FILE.length) return close(ctl);
        const piece = FILE.slice(at, Math.min(FILE.length, at + 4096));
        at += piece.length;
        ctl.enqueue(piece);
      },
    });
    const h = { 'content-length': String(FILE.length - from), ...headers };
    if (range && ranges) h['content-range'] = `bytes ${from}-${FILE.length - 1}/${FILE.length}`;
    return new Response(body, { status: range && ranges ? 206 : 200, headers: h });
  };
  return { fetchFn, asked };
}

const all = async (res) => new Uint8Array(await res.arrayBuffer());
const quick = { wait: () => 1, stallMs: 50 };

test('a connection that drops is picked up where it stopped, and the body is whole', async () => {
  const { fetchFn, asked } = server({ cut: (n) => (n === 1 ? { kind: 'drop', at: 30_000 } : n === 2 ? { kind: 'drop', at: 20_000 } : null) });
  const resumed = [];
  const res = resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick, onResume: (n) => resumed.push(n) });
  assert.deepEqual(await all(res), FILE);
  // Cut after whole 4 KB pieces: 8 (32,768 bytes), then 5 more.
  assert.deepEqual(asked, ['all', 'bytes=32768-', 'bytes=53248-']);
  assert.deepEqual(resumed, [32768, 53248]);
  assert.equal(res.headers.get('content-length'), String(FILE.length));
});

test('a body that ends short or stalls is picked up too', async () => {
  for (const kind of ['end', 'hang']) {
    const { fetchFn, asked } = server({ cut: (n) => (n === 1 ? { kind, at: 40_000 } : null) });
    assert.deepEqual(await all(resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick })), FILE, kind);
    assert.deepEqual(asked, ['all', 'bytes=40960-'], kind);
  }
});

test('the network still down is tried again, and given up on after `tries` in a row', async () => {
  // The first answer drops after 10 KB; the next `n` requests find no network.
  const run = async (n, opts = {}) => {
    const { fetchFn } = server({ cut: (k) => (k === 1 ? { kind: 'drop', at: 10_000 } : null) });
    let calls = 0;
    const down = async (url, o) => (++calls <= n ? Promise.reject(new TypeError('offline')) : fetchFn(url, o));
    return all(resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn: down, ...quick, ...opts }));
  };
  assert.deepEqual(await run(2), FILE);
  await assert.rejects(run(99, { tries: 3 }), /network error/);
});

test("a server that can't send a range ends it with the error, as before", async () => {
  const { fetchFn } = server({ ranges: false, cut: (n) => (n === 1 ? { kind: 'drop', at: 10_000 } : null) });
  await assert.rejects(all(resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick })), /network error/);
});

test('a body of unknown length or a compressed one is given back as it is', async () => {
  const { fetchFn } = server({ headers: { 'content-encoding': 'gzip' } });
  const res = await fetchFn('/m.bin');
  assert.equal(resumable('/m.bin', res, { fetchFn }), res);
  const plain = new Response(new ReadableStream({ pull: (c) => c.close() }));
  assert.equal(resumable('/m.bin', plain, { fetchFn }), plain);
});

/** The pieces of `res` gathered, counting the buffers they came in. */
async function gather(res, size) {
  const out = [];
  let largest = 0;
  for await (const p of pieces(res, size)) {
    largest = Math.max(largest, p.byteLength);
    out.push(p.slice());
  }
  return { file: new Uint8Array(await new Blob(out).arrayBuffer()), largest };
}

test('readInto reads a byte stream into one reused buffer, through a dropped connection', async () => {
  const { fetchFn, asked } = server({ bytes: true, cut: (n) => (n === 1 ? { kind: 'drop', at: 30_000 } : null) });
  const res = resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick });
  assert.ok(res.readInto);
  const { file, largest } = await gather(res, 16384);
  assert.deepEqual(file, FILE);
  assert.ok(largest <= 16384, `a piece of ${largest} bytes: the pieces come in the caller's buffer`);
  assert.deepEqual(asked, ['all', 'bytes=32768-']);
});

test('pieces() of a body that takes no view comes as the body gives it, through a body that ends short', async () => {
  const { fetchFn, asked } = server({ cut: (n) => (n === 1 ? { kind: 'end', at: 40_000 } : null) });
  const res = resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick });
  const { file } = await gather(res, 16384);
  assert.deepEqual(asked, ['all', 'bytes=40960-']);
  assert.deepEqual(file, FILE);
});

test('pieces() of a response without readInto comes as the body gives it', async () => {
  const plain = new Response(new Blob([FILE]).stream());
  assert.deepEqual((await gather(plain, 16384)).file, FILE);
});

test("pieces() lets a body's own piece go once the next is asked for (its buffer detached)", async () => {
  const plain = new Response(new ReadableStream({ start(c) { for (let i = 0; i < FILE.length; i += 4096) c.enqueue(FILE.slice(i, i + 4096)); c.close(); } }));
  const seen = [];
  for await (const p of pieces(plain)) seen.push(p);
  assert.ok(seen.length > 1);
  assert.ok(seen.every((p) => p.byteLength === 0), 'a piece of the body is detached after the next is asked for');
  // Through readInto on a body that takes no view, the same.
  const { fetchFn } = server({ cut: () => null });
  const res = resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick });
  const got = [];
  for await (const p of pieces(res, 16384)) got.push(p);
  assert.ok(got.length > 1 && got.every((p) => p.byteLength === 0));
  // Not a byte stream's: the caller's buffer comes back whole, read into again.
  const { fetchFn: bytesFn } = server({ bytes: true, cut: () => null });
  const bytes = resumable('/m.bin', await bytesFn('/m.bin'), { fetchFn: bytesFn, ...quick });
  const sizes = new Set();
  for await (const p of pieces(bytes, 16384)) sizes.add(p.buffer.byteLength);
  assert.deepEqual([...sizes], [16384]);
});

test('a byte stream read through the body (not readInto) is whole too', async () => {
  const { fetchFn } = server({ bytes: true, cut: (n) => (n === 1 ? { kind: 'drop', at: 30_000 } : null) });
  assert.deepEqual(await all(resumable('/m.bin', await fetchFn('/m.bin'), { fetchFn, ...quick })), FILE);
});
