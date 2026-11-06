// The chat's model kept as a file in the browser's origin private file system (OPFS), read back in pieces straight
// into the model's memory. Until 2026-11-03 it was kept in the Cache API, which Safari (WebKit, every browser on an
// iPhone) holds whole in the page's memory as it keeps the 379 MB response and again as it gives it back: measured in
// WebKit, the page's memory rose by 1,790 MB over the first download and 1,390 MB loading a kept model (1,090 MB of
// it still held afterwards), where the model itself needs 380 MB; an iPhone closes a tab long before that ("the chat
// randomly crashes on my phone"). From the file: 860 MB over the first download (the network's pieces until they are
// collected) and 373 MB loading it. Only in a worker (createSyncAccessHandle); where there is none, or another tab
// has the file open, the chat keeps to the Cache API as before (modelFile gives null).
//
// A finished file is marked by an empty `<name>.done` beside it (OPFS has no rename everywhere): one without its
// mark (the tab closed mid-download) is downloaded again.
//
// Where the browser refuses OPFS altogether (the user's iPhone, iOS 18.7: `getDirectory()` fails with UnknownError,
// "the operation failed for an unknown transient reason", as WebKit's contexts that keep nothing do; 2026-11-06), the
// model is kept in IndexedDB instead, in 8 MB pieces (`pieces`, keyed `<name>:<index>`) with a row per file in `files`
// ({ bytes, done }), and read back a piece at a time, each piece's buffer detached once copied (WebKit frees them
// late: reading 386 MB of pieces back held 470 MB of them in the local WebKit). IndexedDB counts against the same
// quota (1,000 MB on that iPhone, so the 0.8B keeps there and the 2B can't).

const DIR = 'models';
const PIECE = 8 << 20;

async function dir() {
  if (typeof FileSystemFileHandle === 'undefined' || !('createSyncAccessHandle' in FileSystemFileHandle.prototype)) return null;
  try {
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
  } catch {
    return null;
  }
}

async function exists(d, name) {
  try {
    await d.getFileHandle(name);
    return true;
  } catch {
    return false;
  }
}

/**
 * The model file `name` (`bytes` long) in OPFS (or IndexedDB where OPFS is refused), or null where it can't be kept:
 * { kind ('file' or 'db'), complete, read(view, at), writer() }. `complete` when it is there whole; `read` fills `view` from byte `at` (a
 * view on WebAssembly memory is read into in place); `writer()` (when not complete) gives { write(chunk, at), done() }
 * that keeps a download as it comes in: `done()` says whether all of it was kept (a write that fails, out of room,
 * ends the keeping, not the download), and `write` may give back a promise to wait for before the next piece, where
 * the store is behind. `keep` names the models the site offers: the others' files go once this one
 * is kept whole.
 */
export async function modelFile(name, bytes, keep = []) {
  const d = await dir();
  if (!bytes) return null;
  if (!d) return dbFile(name, bytes, keep);
  let complete = false;
  try {
    complete = (await exists(d, `${name}.done`)) && (await (await d.getFileHandle(name)).getFile()).size === bytes;
  } catch {}
  // A handle of our own, closed again after each use (another tab may want the file).
  const open = async (create = false) => (await d.getFileHandle(name, { create })).createSyncAccessHandle();
  let staging = null; // read()'s one piece, where the browser won't read into the caller's view
  return {
    kind: 'file',
    complete,
    async read(view, at) {
      let h = null;
      try {
        h = await open();
      } catch {}
      try {
        for (let o = 0; o < view.byteLength; o += PIECE) {
          const n = Math.min(PIECE, view.byteLength - o);
          const part = view.subarray(o, o + n);
          // Into WebAssembly memory where the browser reads into a shared view; else through one piece of its own,
          // kept for the whole read (a fresh one each time was a gigabyte of garbage WebKit frees late: the user's
          // iPhone, whose tab holds 1,984 MB, closed right after the 2B's download, 2026-11-05). And through the
          // file's Blob where another tab holds its handle.
          if (h) {
            try {
              if (h.read(part, { at: at + o }) === n) continue;
            } catch {}
            staging ??= new Uint8Array(PIECE);
            const b = staging.subarray(0, n);
            if (h.read(b, { at: at + o }) !== n) throw new Error('the kept model file is shorter than it should be');
            part.set(b);
          } else {
            const f = await (await d.getFileHandle(name)).getFile();
            part.set(new Uint8Array(await f.slice(at + o, at + o + n).arrayBuffer()));
          }
        }
      } finally {
        h?.close();
        staging = null;
      }
    },
    async writer() {
      let h = null, ok = true;
      try {
        await d.removeEntry(`${name}.done`).catch(() => {});
        h = await open(true);
        h.truncate(0);
      } catch {
        ok = false;
        h?.close();
        h = null;
      }
      return {
        write(chunk, at) {
          if (!h || !ok) return;
          try {
            if (h.write(chunk, { at }) !== chunk.byteLength) ok = false;
          } catch {
            ok = false;
          }
        },
        async done() {
          if (!h) return false;
          try {
            ok = ok && h.getSize() === bytes;
            h.flush();
          } catch {
            ok = false;
          }
          h.close();
          if (!ok) {
            await d.removeEntry(name).catch(() => {});
            return false;
          }
          await d.getFileHandle(`${name}.done`, { create: true });
          // Models the site no longer offers go (a model is named by its contents); `keep` names the ones it does
          // (the chat's and its others, so switching between them downloads nothing twice; until 2026-11-05 every
          // other file went, and a model switched back to came down again).
          const keeping = new Set([name, `${name}.done`, ...keep.flatMap((k) => [k, `${k}.done`])]);
          for await (const k of d.keys()) if (!keeping.has(k)) await d.removeEntry(k).catch(() => {});
          return true;
        },
      };
    },
  };
}

// --- IndexedDB, where OPFS is refused ---

const DB = 'tiny-ai-models';
// A request or transaction that neither completes nor fails within `ms` is given up on (a browser that refuses its
// storage may just never answer; the user's iPhone sat on "Starting the model", 2026-11-06).
const PATIENCE = 30000;
const within = (ms, p, what) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error(`${what} didn't finish in ${ms / 1000} s`)), ms))]);
const req = (r, what = 'a storage request') => within(PATIENCE, new Promise((ok, no) => {
  r.onsuccess = () => ok(r.result);
  r.onerror = () => no(r.error);
}), what);
const settled = (tx, what = 'a storage write') => within(PATIENCE, new Promise((ok, no) => {
  tx.oncomplete = () => ok();
  tx.onerror = () => no(tx.error);
  tx.onabort = () => no(tx.error ?? new Error('the transaction was aborted'));
}), what);

async function db() {
  if (typeof indexedDB === 'undefined') return null;
  try {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => {
      r.result.createObjectStore('files');
      r.result.createObjectStore('pieces');
    };
    return await req(r, 'opening the model store');
  } catch {
    return null;
  }
}

/** The index of the piece holding byte `at` of a file. */
const pieceOf = (at) => Math.floor(at / PIECE);
/** The pieces of `name`: a key range over `<name>:<index>` (indexes padded, so the order is theirs). */
const key = (name, i) => `${name}:${String(i).padStart(8, '0')}`;
const range = (name) => IDBKeyRange.bound(`${name}:`, `${name}:￿`);

/** Removes every piece and the row of `name`. */
async function dbRemove(x, name) {
  const tx = x.transaction(['files', 'pieces'], 'readwrite');
  tx.objectStore('files').delete(name);
  tx.objectStore('pieces').delete(range(name));
  await settled(tx).catch(() => {});
}

async function dbFile(name, bytes, keep) {
  const x = await db();
  if (!x) return null;
  let complete = false;
  try {
    const row = await req(x.transaction('files').objectStore('files').get(name));
    complete = !!row?.done && row.bytes === bytes;
  } catch {}
  return {
    kind: 'db',
    complete,
    async read(view, at) {
      for (let o = 0; o < view.byteLength; ) {
        const i = pieceOf(at + o), from = at + o - i * PIECE;
        const piece = await req(x.transaction('pieces').objectStore('pieces').get(key(name, i)));
        if (!piece) throw new Error('the kept model file is shorter than it should be');
        const n = Math.min(view.byteLength - o, piece.byteLength - from);
        if (n <= 0) throw new Error('the kept model file is shorter than it should be');
        view.set(new Uint8Array(piece, from, n), o);
        o += n;
        // Its memory given back now, not when the browser gets round to it.
        try {
          piece.transfer?.(0);
        } catch {}
      }
    },
    async writer() {
      let ok = true, chain = dbRemove(x, name), pending = 0;
      // Each piece gathered whole in one buffer (the network's pieces come in any size) and put at once: the store
      // copies it as `put` is called (its transactions run in order, after the removal above), so the one buffer
      // serves every piece. A fresh buffer a piece was a file's worth of copies WebKit frees late (440 MB over the
      // model at iPhone size, 2026-11-06).
      const staging = new Uint8Array(PIECE);
      let filled = 0, index = 0;
      const put = (data, i) => {
        pending++;
        let p;
        try {
          const tx = x.transaction('pieces', 'readwrite');
          tx.objectStore('pieces').put(data, key(name, i));
          p = settled(tx);
        } catch (e) {
          p = Promise.reject(e);
        }
        const q = p.catch(() => {
          ok = false;
        }).finally(() => pending--);
        chain = chain.then(() => q);
      };
      return {
        // Gives back a promise to wait for when the store is behind (more than two pieces unsettled).
        write(chunk, at) {
          if (!ok || at !== index * PIECE + filled) {
            ok = false; // out of order: not a download this keeps
            return;
          }
          for (let o = 0; o < chunk.byteLength; ) {
            const n = Math.min(PIECE - filled, chunk.byteLength - o);
            staging.set(chunk.subarray(o, o + n), filled);
            filled += n;
            o += n;
            if (filled === PIECE) {
              put(staging.buffer, index++);
              filled = 0;
            }
          }
          return pending > 2 ? chain : undefined;
        },
        async done() {
          if (ok && filled) {
            put(staging.buffer.slice(0, filled), index++); // (the last piece, short)
            filled = 0;
          }
          // (Each put has its own patience; the chain as a whole gets a little more.)
          await within(2 * PATIENCE, chain, 'keeping the model').catch(() => {
            ok = false;
          });
          ok = ok && index * PIECE - PIECE < bytes && index === Math.ceil(bytes / PIECE);
          if (ok) {
            try {
              const tx = x.transaction('files', 'readwrite');
              tx.objectStore('files').put({ bytes, done: true }, name);
              await settled(tx);
            } catch {
              ok = false;
            }
          }
          if (!ok) {
            await dbRemove(x, name);
            return false;
          }
          // Models the site no longer offers go (as above).
          const keeping = new Set([name, ...keep]);
          try {
            const names = await req(x.transaction('files').objectStore('files').getAllKeys());
            for (const k of names) if (!keeping.has(k)) await dbRemove(x, k);
          } catch {}
          return true;
        },
      };
    },
  };
}

/** Whether a kept model in the Cache API is worth reading back (not in WebKit: see above). */
export const cacheReadable = () => {
  const ua = globalThis.navigator?.userAgent ?? '';
  return !(/AppleWebKit/.test(ua) && !/Chrome\/|Android/.test(ua));
};

/** Removes every model file but `name`'s (and its mark): a phone's store can't hold two models (WebKit gives a site
 *  1 GB), so the one chosen takes the room of the other, which is downloaded again if chosen back. */
export async function dropOtherModels(name) {
  const d = await dir();
  if (d) {
    const keeping = new Set([name, `${name}.done`]);
    for await (const k of d.keys()) if (!keeping.has(k)) await d.removeEntry(k).catch(() => {});
    return;
  }
  const x = await db();
  if (!x) return;
  try {
    for (const k of await req(x.transaction('files').objectStore('files').getAllKeys())) if (k !== name) await dbRemove(x, k);
  } catch {}
}
