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
 * The model file `name` (`bytes` long) in OPFS, or null where it can't be kept there: { complete, read(view, at),
 * writer() }. `complete` when it is there whole; `read` fills `view` from byte `at` (a view on WebAssembly memory
 * is read into in place); `writer()` (when not complete) gives { write(chunk, at), done() } that keeps a download as
 * it comes in: `done()` says whether all of it was kept (a write that fails, out of room, ends the keeping, not the
 * download).
 */
export async function modelFile(name, bytes, keep = []) {
  const d = await dir();
  if (!d || !bytes) return null;
  let complete = false;
  try {
    complete = (await exists(d, `${name}.done`)) && (await (await d.getFileHandle(name)).getFile()).size === bytes;
  } catch {}
  // A handle of our own, closed again after each use (another tab may want the file).
  const open = async (create = false) => (await d.getFileHandle(name, { create })).createSyncAccessHandle();
  let staging = null; // read()'s one piece, where the browser won't read into the caller's view
  return {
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

/** Whether a kept model in the Cache API is worth reading back (not in WebKit: see above). */
export const cacheReadable = () => {
  const ua = globalThis.navigator?.userAgent ?? '';
  return !(/AppleWebKit/.test(ua) && !/Chrome\/|Android/.test(ua));
};

/** Removes every model file but `name`'s (and its mark): a phone's store can't hold two models (WebKit gives a site
 *  1 GB), so the one chosen takes the room of the other, which is downloaded again if chosen back. */
export async function dropOtherModels(name) {
  const d = await dir();
  if (!d) return;
  const keeping = new Set([name, `${name}.done`]);
  for await (const k of d.keys()) if (!keeping.has(k)) await d.removeEntry(k).catch(() => {});
}
