import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gzipSync } from 'node:zlib';
import { resumable } from '../../chat/resume.js';
import { gunzipped } from '../../chat/unzip.js';

// Something like a model file: 4-bit weights compress a little (to about 0.9), so does this (7 random bits a byte).
let seed = 1;
const FILE = Uint8Array.from({ length: 300_000 }, () => {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return seed & 0x7f;
});
const GZ = new Uint8Array(gzipSync(FILE, { level: 9 }));

/** A server for `data`, as resume.test.mjs's: 4 KB pieces from a Range's start, `cut(n)` dropping the n-th answer
 *  after `at` bytes or leaving it hanging. Records requests. */
function server(data, { cut = () => null, status = 200 } = {}) {
  const asked = [];
  const fetchFn = async (url, opts = {}) => {
    const range = opts.headers?.range;
    asked.push(range ?? 'all');
    if (status !== 200) return new Response('missing', { status });
    const from = range ? Number(/bytes=(\d+)-/.exec(range)[1]) : 0;
    const how = cut(asked.length);
    let at = from;
    const body = new ReadableStream({
      pull(ctl) {
        if (how && at - from >= how.at) {
          if (how.kind === 'drop') return ctl.error(new TypeError('network error'));
          return new Promise(() => {}); // hang
        }
        if (at >= data.length) return ctl.close();
        const piece = data.slice(at, Math.min(data.length, at + 4096));
        at += piece.length;
        ctl.enqueue(piece);
      },
    });
    const h = { 'content-length': String(data.length - from) };
    if (range) h['content-range'] = `bytes ${from}-${data.length - 1}/${data.length}`;
    return new Response(body, { status: range ? 206 : 200, headers: h });
  };
  return { fetchFn, asked };
}

const quick = { wait: () => 1, stallMs: 50 };

test('the gzip copy comes out as the file: its length known up front, nothing left encoded', async () => {
  assert.ok(GZ.length < FILE.length * 0.95, `the test file should compress (${GZ.length} of ${FILE.length})`);
  const { fetchFn } = server(GZ);
  const res = gunzipped(resumable('/m.bin.gz', await fetchFn('/m.bin.gz'), { fetchFn, ...quick }), FILE.length);
  // What ChatModel.load asks before it writes each piece in place (its `direct`).
  assert.equal(res.headers.get('content-length'), String(FILE.length));
  assert.equal(res.headers.get('content-encoding'), null);
  assert.equal(res.ok, true);
  assert.deepEqual(res.download, { got: 0, total: GZ.length });
  assert.deepEqual(new Uint8Array(await res.arrayBuffer()), FILE);
  assert.deepEqual(res.download, { got: GZ.length, total: GZ.length });
});

test('a download that drops or stalls carries on in the gzip copy, and the file comes out whole', async () => {
  for (const kind of ['drop', 'hang']) {
    const { fetchFn, asked } = server(GZ, { cut: (n) => (n === 1 ? { kind, at: 100_000 } : n === 2 ? { kind, at: 50_000 } : null) });
    const res = gunzipped(resumable('/m.bin.gz', await fetchFn('/m.bin.gz'), { fetchFn, ...quick }), FILE.length);
    assert.deepEqual(new Uint8Array(await res.arrayBuffer()), FILE, kind);
    // Ranges of the compressed bytes, from whole 4 KB pieces: 25 (102,400), then 13 more.
    assert.deepEqual(asked, ['all', 'bytes=102400-', 'bytes=155648-'], kind);
    assert.equal(res.download.got, GZ.length, kind);
  }
});

test('progress counts the network: it reaches the copy\'s length as the file is read to its end', async () => {
  const { fetchFn } = server(GZ);
  const res = gunzipped(resumable('/m.bin.gz', await fetchFn('/m.bin.gz'), { fetchFn, ...quick }), FILE.length);
  const reader = res.body.getReader();
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    got += value.length;
    assert.ok(res.download.got >= last && res.download.got <= GZ.length);
    last = res.download.got;
  }
  assert.equal(got, FILE.length);
  assert.equal(res.download.got, GZ.length);
});

test('a copy that is broken fails the download instead of giving a wrong model', async () => {
  const bad = GZ.slice();
  bad[Math.floor(bad.length / 2)] ^= 0xff;
  const { fetchFn } = server(bad);
  const res = gunzipped(await fetchFn('/m.bin.gz'), FILE.length);
  await assert.rejects(res.arrayBuffer());
  // Cut short (the server's last byte never comes) fails too.
  const { fetchFn: short } = server(GZ.slice(0, GZ.length - 10));
  await assert.rejects(gunzipped(await short('/m.bin.gz'), FILE.length).arrayBuffer());
});
