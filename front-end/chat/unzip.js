// The chat's model downloaded as its gzip copy and undone in the browser as it comes: deploy-backend.sh uploads
// `<model>.bin.gz` beside each model file and names it in base.json (`gzip`: { path, bytes }); Qwen3.5's 379.2 MB
// file is 340.7 MB gzipped. The copy is served as plain bytes, not with Content-Encoding, for two reasons: a Range
// request can then carry on a dropped download from the byte it got to (resume.js; with Content-Encoding a range
// counts the bytes as sent, so it can't), and the model knows the file's length before it starts, so
// ChatModel.load writes each piece where it belongs instead of keeping them all and copying them at the end.

/**
 * `res` (a fetch of the gzip copy, through resume.js) as a response of the file it holds: `bytes` long (the file's
 * length, base.json's `bytes`), its body undone as it is read. `download` counts what came over the network,
 * { got, total }, for the page's progress (the file's own bytes run ahead of it by the compression).
 */
export function gunzipped(res, bytes) {
  const download = { got: 0, total: Number(res.headers.get('content-length')) || 0 };
  const count = new TransformStream({
    transform(chunk, ctl) {
      download.got += chunk.byteLength;
      ctl.enqueue(chunk);
    },
  });
  const body = res.body.pipeThrough(count).pipeThrough(new DecompressionStream('gzip'));
  const out = new Response(body, { status: 200, headers: { 'content-type': 'application/octet-stream', 'content-length': String(bytes) } });
  out.download = download;
  return out;
}

/** Whether this browser can undo a gzip download (DecompressionStream: Chromium 80, Firefox 113, Safari 16.4). */
export const canGunzip = () => typeof DecompressionStream !== 'undefined';
