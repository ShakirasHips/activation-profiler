// A zip file written in the page (documents.js: a Word, spreadsheet or slides file is a zip of XML): entries stored
// as they are (no compression: the files are small, and every reader takes stored entries), with their CRC-32, a
// local header each, the central directory and its end record. Dates are the epoch's: a file's contents are what
// name it.

const TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  TABLE[n] = c;
}

/** CRC-32 of `bytes`. */
export function crc32(bytes) {
  let c = -1;
  for (let i = 0; i < bytes.length; i++) c = TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const enc = new TextEncoder();

/** The zip of `files`, [{ name, data (a string, or bytes) }], as bytes. */
export function zip(files) {
  const parts = [], central = [];
  let at = 0;
  for (const f of files) {
    const name = enc.encode(f.name), data = typeof f.data === 'string' ? enc.encode(f.data) : f.data;
    const crc = crc32(data);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true); // version needed
    local.setUint16(6, 0x0800, true); // names in UTF-8
    local.setUint16(8, 0, true); // stored
    local.setUint16(10, 0, true); // time
    local.setUint16(12, 0x21, true); // date: 1980-01-01
    local.setUint32(14, crc, true);
    local.setUint32(18, data.length, true);
    local.setUint32(22, data.length, true);
    local.setUint16(26, name.length, true);
    local.setUint16(28, 0, true);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(8, 0x0800, true);
    c.setUint16(10, 0, true);
    c.setUint16(12, 0, true);
    c.setUint16(14, 0x21, true);
    c.setUint32(16, crc, true);
    c.setUint32(20, data.length, true);
    c.setUint32(24, data.length, true);
    c.setUint16(28, name.length, true);
    c.setUint16(30, 0, true);
    c.setUint16(32, 0, true);
    c.setUint16(34, 0, true);
    c.setUint16(36, 0, true);
    c.setUint32(38, 0, true);
    c.setUint32(42, at, true);
    parts.push(new Uint8Array(local.buffer), name, data);
    central.push(new Uint8Array(c.buffer), name);
    at += 30 + name.length + data.length;
  }
  const size = central.reduce((n, p) => n + p.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(4, 0, true);
  end.setUint16(6, 0, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, size, true);
  end.setUint32(16, at, true);
  end.setUint16(20, 0, true);
  const all = [...parts, ...central, new Uint8Array(end.buffer)];
  const out = new Uint8Array(all.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of all) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** The entries of a zip written by `zip` (or any with stored entries): [{ name, data }], for the tests. */
export function unzip(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dec = new TextDecoder();
  let at = bytes.length - 22;
  while (at > 0 && v.getUint32(at, true) !== 0x06054b50) at--;
  const n = v.getUint16(10 + at, true), dir = v.getUint32(16 + at, true);
  const out = [];
  for (let i = 0, c = dir; i < n; i++) {
    if (v.getUint32(c, true) !== 0x02014b50) throw new Error('not a central directory entry');
    const method = v.getUint16(c + 10, true), size = v.getUint32(c + 24, true), nameLen = v.getUint16(c + 28, true);
    const extra = v.getUint16(c + 30, true), comment = v.getUint16(c + 32, true), local = v.getUint32(c + 42, true);
    if (method !== 0) throw new Error('a compressed entry');
    const name = dec.decode(bytes.subarray(c + 46, c + 46 + nameLen));
    const dataAt = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
    out.push({ name, data: bytes.subarray(dataAt, dataAt + size) });
    c += 46 + nameLen + extra + comment;
  }
  return out;
}
