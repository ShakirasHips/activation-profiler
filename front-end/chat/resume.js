// A download that carries on after the connection drops or stalls. A phone that loses its signal 300 MB into the
// chat's 379 MB model would otherwise start again from nothing. resumable() gives the response `res` (a fetch of
// `url`) back with a body that, when a read fails, the body ends short, or nothing comes for `stallMs`, asks the
// server for the rest (an HTTP Range request from the byte it got to) and goes on from there, so whoever reads it
// sees one unbroken body. Its waits grow from 1 s to 15 s, over `tries` attempts in a row (any data coming in starts
// the count again). A server that won't answer with that range (206 from the right byte) ends it with the error,
// as before. A body of unknown length or a compressed one (a range counts the bytes as sent) is given back as it is.
//
// The response also has `readInto(view)`, a read into the caller's own buffer where the browser's fetch allows it (a
// BYOB reader; WebKit, Chromium and Firefox do): { done, value }, `value` a view on the bytes read, whose buffer the
// caller gives back with its next read. So a download read this way (pieces(), below) leaves nothing behind: read in
// fresh pieces, WebKit frees them late (reading the 2B's 1 GB file peaked 475 MB over the page, 140 with BYOB,
// 2026-11-05), which on a phone is the difference between a model that loads and a tab that closes. Only one of
// `body` and `readInto` may be used; a response whose body is cloned (the Cache API's copy) has `readInto` taken off.
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function resumable(url, res, { fetchFn = fetch, stallMs = 20000, tries = 6, wait = (n) => Math.min(15000, 1000 * 2 ** (n - 1)), onResume = () => {} } = {}) {
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total || res.headers.get('content-encoding')) return res;
  let reader = null, byob = false, got = 0, failed = 0;
  const open = (body) => {
    try {
      reader = body.getReader({ mode: 'byob' });
      byob = true;
    } catch {
      reader = body.getReader();
      byob = false;
    }
  };
  open(res.body);

  // A read (into `view` where the reader takes one), or an error once nothing has come for stallMs.
  const read = (view = null) => {
    let timer;
    const stalled = new Promise((_, no) => (timer = setTimeout(() => no(new Error(`the download stalled at ${got} of ${total} bytes`)), stallMs)));
    return Promise.race([byob ? reader.read(view ?? new Uint8Array(1 << 20)) : reader.read(), stalled]).finally(() => clearTimeout(timer));
  };

  // The rest from the server, or `err` when it can't be had.
  async function reopen(err) {
    for (;;) {
      if (++failed > tries) throw err;
      await sleep(wait(failed));
      let r;
      try {
        r = await fetchFn(url, { headers: { range: `bytes=${got}-` } });
      } catch {
        continue; // still no network
      }
      const from = Number(/^bytes (\d+)-/.exec(r.headers.get('content-range') ?? '')?.[1]);
      if (r.status === 206 && from === got && r.body) {
        onResume(got);
        return open(r.body);
      }
      r.body?.cancel().catch(() => {});
      throw err;
    }
  }

  const body = new ReadableStream({
    async pull(ctl) {
      for (;;) {
        let err;
        try {
          const { done, value } = await read();
          if (!done) {
            got += value.byteLength;
            failed = 0;
            ctl.enqueue(value);
            return;
          }
          if (got >= total) return ctl.close();
          err = new Error(`the download ended at ${got} of ${total} bytes`);
        } catch (e) {
          err = e;
        }
        reader.cancel().catch(() => {});
        await reopen(err);
      }
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  }, { highWaterMark: 0 }); // nothing pulled until the body is read (readInto reads the same reader)
  const out = new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers });
  out.readInto = async (view) => {
    const size = view.byteLength;
    for (;;) {
      let err;
      try {
        const { done, value } = await read(view);
        if (!done) {
          got += value.byteLength;
          failed = 0;
          return { done: false, value };
        }
        if (got >= total) return { done: true, value: null };
        err = new Error(`the download ended at ${got} of ${total} bytes`);
      } catch (e) {
        err = e;
      }
      reader.cancel().catch(() => {});
      await reopen(err);
      // The buffer given went with the failed read; the next one gets a buffer of its own.
      view = new Uint8Array(size);
    }
  };
  return out;
}

/**
 * The response's bytes piece by piece: through `readInto` into one reused buffer of `size` where the response has
 * it, else as the body gives them. A piece is good until the next is asked for (its buffer is read into again, or
 * detached), so a caller keeping one copies it.
 */
export async function* pieces(res, size = 8 << 20) {
  if (res.readInto) {
    let buf = new ArrayBuffer(size);
    for (;;) {
      const { done, value } = await res.readInto(new Uint8Array(buf));
      if (done) return;
      yield value;
      if (buf.byteLength === 0) buf = value.buffer; // read into ours, given back as a new buffer
      else letGo(value); // the body's own piece
    }
  }
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    yield value;
    letGo(value);
  }
}

// A piece the body gave in a buffer of its own, used up: its memory given back now by detaching the buffer, not when
// the browser gets round to collecting it (WebKit frees a download's pieces late: the 971 MB 2B read into
// WebAssembly memory peaked 1,775 MB over the page in WebKit at iPhone size, 1,050 with the pieces let go, 2026-11-06).
function letGo(view) {
  try {
    if (view.byteOffset === 0 && view.byteLength === view.buffer.byteLength) view.buffer.transfer?.(0);
  } catch {}
}
