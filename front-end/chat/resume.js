// A download that carries on after the connection drops or stalls. A phone that loses its signal 300 MB into the
// chat's 379 MB model would otherwise start again from nothing. resumable() gives the response `res` (a fetch of
// `url`) back with a body that, when a read fails, the body ends short, or nothing comes for `stallMs`, asks the
// server for the rest (an HTTP Range request from the byte it got to) and goes on from there, so whoever reads it
// sees one unbroken body. Its waits grow from 1 s to 15 s, over `tries` attempts in a row (any data coming in starts
// the count again). A server that won't answer with that range (206 from the right byte) ends it with the error,
// as before. A body of unknown length or a compressed one (a range counts the bytes as sent) is given back as it is.
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function resumable(url, res, { fetchFn = fetch, stallMs = 20000, tries = 6, wait = (n) => Math.min(15000, 1000 * 2 ** (n - 1)), onResume = () => {} } = {}) {
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total || res.headers.get('content-encoding')) return res;
  let reader = res.body.getReader(), got = 0, failed = 0;

  // A read, or an error once nothing has come for stallMs.
  const read = () => {
    let timer;
    const stalled = new Promise((_, no) => (timer = setTimeout(() => no(new Error(`the download stalled at ${got} of ${total} bytes`)), stallMs)));
    return Promise.race([reader.read(), stalled]).finally(() => clearTimeout(timer));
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
        return r.body.getReader();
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
        reader = await reopen(err);
      }
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  });
  return new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers });
}
