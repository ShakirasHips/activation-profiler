// The router as an AWS Lambda function (Node 22, behind a function URL and CloudFront): POST /route with
// {"turns": [...]} answers which packages to download. The router's files are read from the packages' bucket
// (env BUCKET, under router/) when the function starts, and router.json is checked again at most once a minute,
// so publishing new packages needs no new code.
import { S3Client, GetObjectCommand, HeadObjectCommand } from '@aws-sdk/client-s3';
import { loadRouter, route, parseRequest } from './router.mjs';

const s3 = new S3Client({});
const Bucket = process.env.BUCKET;
let current = null, etag = null, checked = 0;

async function get(Key) {
  const r = await s3.send(new GetObjectCommand({ Bucket, Key }));
  return { bytes: await r.Body.transformToByteArray(), etag: r.ETag };
}

async function router() {
  if (current && Date.now() - checked < 60_000) return current;
  checked = Date.now();
  const head = await s3.send(new HeadObjectCommand({ Bucket, Key: 'router/router.json' }));
  if (current && head.ETag === etag) return current;
  const json = await get('router/router.json');
  const settings = JSON.parse(new TextDecoder().decode(json.bytes));
  const [centroids, embedder] = await Promise.all([get('router/router.safetensors'), get(`router/${settings.embedder}`)]);
  current = loadRouter({ json: new TextDecoder().decode(json.bytes), centroids: centroids.bytes, embedder: embedder.bytes });
  etag = json.etag;
  return current;
}

const reply = (statusCode, body) => ({ statusCode, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' }, body: JSON.stringify(body) });

export async function handler(event) {
  if (event.requestContext?.http?.method !== 'POST') return reply(405, { error: 'POST {"turns": [...]} to /route' });
  let turns;
  try {
    const body = event.isBase64Encoded ? Buffer.from(event.body ?? '', 'base64').toString() : event.body ?? '';
    turns = parseRequest(body);
  } catch (e) {
    return reply(400, { error: e.message });
  }
  const r = await router();
  const t = performance.now();
  const out = route(r, turns);
  return reply(200, { ...out, ms: performance.now() - t });
}
