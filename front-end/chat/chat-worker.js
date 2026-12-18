// The chat page's model, off the page's thread: downloads the base model when asked (kept in the browser after, as a
// file where it can: model-file.js), embeds the conversation here and sends only the vectors to the server's router (`chat-route.js`), which
// answers which packages each question needs, downloads those not loaded yet, and writes the reply token by token. Messages in: init, load, ask, prepare, stop, reset, device, context, private; out: base (with the
// browser's `room`), progress, ready, kept (whether a fresh download stayed in the cache), net (a request over the
// network, for the page's light), route,
// thinking, text, done, followups, device, context, private, error (see chat-app.js). An ask with `thinking` has a
// model that can (Qwen's) think first, its thoughts sent as `thinking`; with `thinking: 'auto'` the model says first
// whether the question wants that (ChatSession.needsThinking). An ask with `tools` lets the model call tools.js's
// (the time, the device; `facts`: what the page sees of it), answered by `tools` before the reply. `private` keeps the router and every
// published package in the browser's cache, and an `ask` with `onDevice` then picks packages here (route-local.js), so
// nothing about the question leaves the device; without the network, packages are picked here too, from what is kept.
// Asks run one at a time, in the order they came; `stop` with an ask's `id` stops that one (or skips it, if it hasn't
// started: its `done` then comes at once, empty), and without one whatever is being written. Voice mode asks ahead
// (a question heard before the user is known to have finished) and gives up on what it asked when they carry on.
// `prepare` (voice mode, while the question is still being said) routes the words so far, loads the packages they
// pick and reads the conversation into their keys and values, so the question has only its own words left to read;
// it is dropped if anything is being asked, and posts nothing.
// An `ask` with `pin` (a domain, or 'base') skips the router: the user chose what answers. After a reply asked with `followUps`, the same model and packages write
// a few follow-up questions (followups.js), dropped as soon as anything else is asked of the worker. `load` with `gpu` runs the model with WebGPU where it can, and `device` moves the
// loaded model between the GPU and the CPU (answered by `device`). `load` and `context` set how many tokens a
// conversation holds (answered by `context`). A conversation that outgrows it is compacted (compact.js): its oldest
// exchanges are summarised by the base model (`compacting`, then `compacted` with the memo, its summary and quotes
// and how many turns it covers, which the page sends back with every later `ask`). So that the next question needn't
// wait for it, a conversation that a next question would push past the context is compacted as soon as its reply
// (and its follow-ups) are done, while the user reads and types; the next `ask` uses that memo if it still covers
// what it was asked with.
import { ChatModel, ChatSession } from './chat-model.js';
import { parseModel, routeRequest, routeVectors, pastedCode } from './chat-route.js';
import { embed } from '../embedder/embedder.js';
import { parsePredictor, nearest } from '../code/world-predict.js';
import { LocalRouter } from './route-local.js';
import { DRY } from './dry.js';
import { FOLLOW_UP_PROMPT, parseFollowUps } from './followups.js';
import { SUMMARY_TOKENS, compactFrom, summaryRequest, transcript, userQuotes, withMemo, withMemoLast } from './compact.js';
import { GIVE_NOTES, NOTE_K, NOTE_MIN, Notes, withNotes } from './notes.js';
import { pieces, resumable } from './resume.js';
import { cacheReadable, dropOtherModels, modelFile } from './model-file.js';
import { canGunzip, gunzipped } from './unzip.js';
import { pictureNote } from './picture-note.js';
import { formNote, forcer } from './forms.js';
import { freshRequest, schemaDocNote } from './schema.js';
import { CHECKS } from './model-checks.js';
import { TOOL_MARK, mightWantTool, pageCalls, placeOf, toolsFor, useTool, withTool } from './tools.js';

const CACHE = 'tiny-ai-chat-v1';
// `base` is models/base.json, and `baseReady` settles once it is read: it exists from the start, so a message that
// comes before 'init' (or while base.json is on its way) waits for it rather than reading a null `base`.
let server = '', base = null, model = null, loading = null, session = null, stop = false;
// The page's `routeHere`: no POST /route beside the data (a copy of the site elsewhere), so packages are picked here.
let routeHere = false;
let gotBase;
const baseReady = new Promise((resolve, reject) => (gotBase = { resolve, reject }));
baseReady.catch(() => {});
// router.json (its embedder's name, settings and packages), the embedder, and the router for scoring here
// (route-local.js; null if its centroids couldn't be had), loaded at the first question.
let routerInfo = null, embedder = null, local = null;
const packs = new Map();
// The follow-up questions being written, if any, and whether to give up on them.
let suggesting = null, dropSuggest = false;
// The compaction worked out ahead of the next question (`precompact`), or being worked out, and whether to give up on
// it (a new chat).
let early = null, dropEarly = false;
// Counts the messages that use the model, so a compaction ahead doesn't start once another has come.
let asked = 0;
// Asks (and preparing) one at a time: the last one queued, how many are queued or running, the one running, and
// the ids asked to stop.
let queue = Promise.resolve(), queued = 0, running = null;
const stopIds = new Set();
// The tokens kept free for the next question when compacting ahead of it.
const NEXT_QUESTION = 160;
// Added to a question asked in voice mode (only in what the model reads; the conversation keeps the question).
const SPOKEN = '\n\n(Answer briefly, in one to three short sentences, as in a conversation. No lists or headings.)';
// The system prompt for a conversation in voice mode (its questions and the reading ahead of them), in place of the
// model's own. On 50 questions as people say them (scripts/voice_replies.mjs, 2026-11-09, after the user: "the voice
// and conversation still feels robotic"): replies 53.8 -> 45.3 words, lists 2% -> 0%, "I'm just a computer program"
// 10% -> 4%, 87% -> 95% of contractions made; another note on the question alone did worse (64 words, lists 10%).
// Switching between typing and talking in one conversation reads it again once (its first tokens differ).
const VOICE_SYSTEM = 'You are talking with someone out loud, like a friend on the phone. Keep every reply short: one to three sentences, warm and natural, in everyday words. Never use lists, headings or formatting. When someone greets you or shares how they feel, answer like a friendly person would, without talking about being a program.';
// The model's own system prompt (base.json's, or its file's), for everything that isn't spoken.
let ownSystem = null;
const systemFor = (spoken) => model.setSystem(spoken ? VOICE_SYSTEM : ownSystem);
// A question for a document (documents.js): the reply is turned into the file, so the model writes the document
// itself and nothing about making or saving one (asked for a PDF, Qwen3.5-0.8B wrote "I cannot directly generate or
// send a downloadable PDF file" and a "How to save this as a PDF" section, 2026-11-06). A follow-up about it
// (`revise`: "add a section", "give it a camping theme") has it written again with the change; its look is the
// page's (themes.js), so the model is told not to describe one (asked for a camping theme, it gave fonts and colours
// to set in Word or Canva).
const SHAPES = {
  docx: 'in Markdown: a # title first, then its text, with headings, lists and tables where they help',
  pdf: 'in Markdown: a # title first, then its text, with headings, lists and tables where they help',
  xlsx: 'as a Markdown table: a # title, then the table with a header row, numbers as plain numbers',
  pptx: 'in Markdown: a # heading for each slide with its points as a bulleted list under it, four to six slides unless asked otherwise. No notes about images or speakers',
};
const FILES = { docx: 'a Word document', pdf: 'a PDF', xlsx: 'a spreadsheet', pptx: 'a slides file' };
// A checklist (documents.js's isChecklist): the things themselves, each a box to tick (asked for a school camp's, the
// 0.8B wrote camping advice under bullets, 2026-11-07).
const LIST = 'in Markdown: a # title first and a line saying who or what it is for, then the checklist itself: ## headings for its groups, and under each the things to pack, bring or have ready as checklist items ("- [ ] Sleeping bag"), a few words each, not a timetable, advice or sentences';
// A printed piece, by kind (documents.js's pieceOf): its headline as the # title, then what it says, as it reads.
const PIECES = {
  invitation: 'who is invited to what, when and where, and how to reply',
  card: 'its message to the person it is for: a few warm lines in your own words, then a sign-off and a name; no dates, times or places',
  poster: 'the key details people need, and what to do (when, where, who to contact)',
  certificate: 'who it is presented to, what for, the date, and who presents it',
  menu: 'its courses as short headings, each with its dishes and a few words about each',
};
const CARD = (piece) => `in Markdown: a # title that is the piece's own headline (for a card, its greeting, such as Merry Christmas, Grandma!), then the piece itself in a few short lines as it should read: ${PIECES[piece] ?? PIECES.poster}. No lists or tables; where a detail isn't given and is needed, a short placeholder in brackets such as [Name]`;
// A tag of a picture's that has run on past 1,500 characters (a path drawn back and forth for ever).
const againDoc = (text) => /\S[\s\S]*\n\s*(?:---\s*\n\s*)?type\s*:[^\n]*\n\s*(?:look|colou?rs?|page)\s*:/i.test(String(text).replace(/^\s*(?:---\s*\n)?\s*type\s*:/i, ''));
const runaway = (text) => text.length - Math.max(text.lastIndexOf('>'), text.lastIndexOf('<svg')) > 1500;
const documentNote = (doc, question = '') => {
  const kind = typeof doc === 'string' ? doc : doc?.kind;
  // A picture (picture-note.js): drawn as SVG, which the page shows as the picture.
  if (kind === 'svg') return pictureNote(!!doc?.revise);
  // The layout schema (schema.js; `?schema=1` on the page, 2026-11-07): the document written in it, laid out by the
  // page. A model answering alone is told the looks there are (the 0.8B's package learnt them; the 2B and 4B made
  // their own up), unless it writes with a documents package of its own (`pkg`), which learnt the package's note.
  if (doc?.schema && kind !== 'xlsx') return schemaDocNote(doc, question, base?.packages === false && !doc.pkg);
  // A document with a form (forms.js: a card, an invitation, a CV, an invoice…): the header of fields to fill, then its body.
  if (doc?.form && (kind === 'pdf' || kind === 'docx')) return formNote(doc.form, kind, !!doc.revise);
  if (!SHAPES[kind]) return '';
  // A printed piece (an invitation, a card, a poster: documents.js's DESIGN) is laid out as a card.
  const shape = doc?.card && (kind === 'pdf' || kind === 'docx') ? CARD(doc.piece) : doc?.list && (kind === 'pdf' || kind === 'docx') ? LIST : SHAPES[kind];
  const what = doc?.revise ? `Write the whole document again with this change, ${shape}` : `Write the document itself, ${shape}`;
  return `\n\n(${what}. Its colours, fonts and layout are given to it for you, so say nothing about how to make, style, save or print a file: this reply is turned into ${FILES[kind]} as it is.)`;
};
// The questions asked by voice (their place in the conversation, and their text), which keep SPOKEN in the
// conversation the model reads from then on.
const spokenTurns = new Map();
// The questions a tool was called for (their place in the conversation: the question as asked, and the calls with
// their results), read with them from then on (`asAsked`).
const toolTurns = new Map();
// The page's turns as text: the mark tools.js puts between a question and its tool calls is the worker's own.
const clean = (chat) => chat.map((t) => String(t).replaceAll(TOOL_MARK, ''));
// The longest reply the page asks for (it sends it with every question).
let maxReply = 1000;
// Room kept for a reply: a whole one, or half the context if that is less (a long reply then stops at the
// context's end).
const replyRoom = () => Math.min(maxReply, model.context >> 1);

const post = (m) => self.postMessage(m);
// Each request this worker makes for the chat's data (the router, packages, the model; not its own code), as it ends:
// the page's network light (chat-app.js's netLight), so what goes over the network can be seen.
try {
  new PerformanceObserver((list) => {
    for (const e of list.getEntries()) {
      const path = new URL(e.name).pathname;
      if (/^\/(route$|packs\/|models\/|router\/|packages\.json$)/.test(path)) post({ type: 'net', path, bytes: e.transferSize || 0, ms: e.duration });
    }
  }).observe({ type: 'resource' });
} catch {}
const url = (path) => `${server}/${path}`;
const PHONE = /Android|iPhone|iPod|Mobi/i.test(globalThis.navigator?.userAgent ?? '');
let helpersOverride = null; // the page's `chat-helpers`, if set

// Each fresh download's copy going into the cache (by path), settled once it is kept or isn't.
const storing = new Map();
const name = (path) => path.split('/').pop();

/** The model's gzip copy (base.json's `gzip`: { path, bytes }) where there is one and this browser can undo it
 *  (unzip.js), else null and the model file itself is downloaded. Not in WebKit (every browser on an iPhone): the
 *  undone pieces are fresh buffers it frees late, where the file itself is read into one reused buffer (resume.js);
 *  the 11% more to download is worth a tab that stays open. */
const zipped = () => (base?.gzip && canGunzip() && cacheReadable() ? base.gzip : null);

/** `path` from the server, a download that picks up where it stopped if the connection drops (resume.js). The model
 *  comes as its gzip copy where there is one, undone as it arrives: the response is the model file's, with
 *  `download` counting the network's bytes. A copy the server hasn't got is passed over for the file. */
async function network(path) {
  const z = path === base?.path ? zipped() : null;
  if (z) {
    const res = await fetch(url(z.path));
    if (res.ok) return gunzipped(resumable(url(z.path), res), base.bytes);
    res.body?.cancel().catch(() => {});
  }
  return resumable(url(path), await fetch(url(path)));
}

/** The model from the Cache API (where it is worth reading back, model-file.js) or the network, for keeping as a
 *  file: no copy goes into the Cache API. */
async function fromCacheOrNetwork(path) {
  try {
    const c = await caches.open(CACHE);
    const hit = await c.match(url(path));
    if (hit && cacheReadable()) return { res: hit, fresh: false };
    if (hit) await c.delete(url(path));
  } catch {}
  const res = await network(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return { res, fresh: true };
}

/** `path` from the browser's cache, or from the server (and then kept): every file but base.json is named by its
 *  contents, so a cached one is never stale. A download picks up where it stopped if the connection drops
 *  (resume.js). */
async function cached(path) {
  try {
    const c = await caches.open(CACHE);
    const hit = await c.match(url(path));
    if (hit) return { res: hit, fresh: false };
    const res = await network(path);
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    // The cache's copy fills as the download is read, so progress follows the network (the body, so not readInto).
    const put = c.put(url(path), res.clone());
    delete res.readInto;
    put.catch(() => {}); // asked about (kept()) for the model only
    storing.set(path, put);
    return { res, fresh: true };
  } catch (e) {
    if (e.message?.startsWith(path)) throw e;
    const res = await network(path);
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    // No cache to keep it in (a private window may refuse it): it won't be kept.
    const none = Promise.reject(e);
    none.catch(() => {});
    storing.set(path, none);
    return { res, fresh: true };
  }
}

/** Whether the browser kept a fresh download of `path`: a private window may take the file and drop it (Chromium's
 *  in-memory storage put the 379 MB model's 268 MB and never finished), or refuse the cache altogether. Null while
 *  it can't be told (a minute after the download, still writing). */
async function kept(path) {
  const put = storing.get(path);
  if (!put) return null;
  const ok = await Promise.race([put.then(() => true, () => false), new Promise((r) => setTimeout(() => r(null), 60000))]);
  return ok === true ? isCached(path) : ok;
}

/** The room the browser gives this site, in bytes (quota less what is used), or null if it won't say. */
async function room() {
  try {
    const { quota, usage } = await navigator.storage.estimate();
    return quota ? quota - (usage ?? 0) : null;
  } catch {
    return null;
  }
}

async function isCached(path) {
  if (path === base?.path) {
    const f = await modelFile(name(path), base.bytes);
    if (f?.complete) return true;
    // Safari reads a model kept in the Cache API back whole into the page's memory: it is downloaded again (into a
    // file where it has one).
    if (!cacheReadable()) return false;
  }
  try {
    return !!(await (await caches.open(CACHE)).match(url(path)));
  } catch {
    return false;
  }
}

function load(gpu = false, context = null) {
  loading ??= (async () => {
    const t = performance.now();
    await baseReady;
    // The model kept as a file (model-file.js) where the browser can, read from there in pieces; else from the
    // network or the Cache API, a download kept in the file as it comes (and a copy in the Cache API moved there).
    const keepNames = [base.sitePath, ...(base.others ?? []).map((o) => o.path)].filter(Boolean).map(name);
    let store = await modelFile(name(base.path), base.bytes, keepNames);
    let res = null, fresh = false, keep = null;
    // No file to keep it in, in WebKit (the user's iPhone refused the file storage outright, 2026-11-06): no copy
    // in the Cache API either, which WebKit holds whole in the tab as it is put (the 971 MB file read into the
    // model with a copy going into the cache peaked at 4,210 MB in WebKit at iPhone size; without, 1,202). The
    // model is downloaded again next time, and the page says so.
    const noCache = !store && !cacheReadable();
    const fetchModel = async () => (await (store || noCache ? fromCacheOrNetwork(base.path) : cached(base.path))).res;
    // Short of the room for this model beside the others kept, the others go (a phone: WebKit gives a site 1 GB,
    // the 0.8B's 379 MB and the phones' 2B's 971 don't both fit; the model switched back to downloads again).
    if (store && !store.complete && (await room()) < base.bytes * 1.05) {
      await dropOtherModels(name(base.path));
      store = await modelFile(name(base.path), base.bytes, keepNames);
    }
    if (store?.kind === 'file' && !store.complete && (await room()) >= base.bytes * 1.05) {
      // Into the file first, the model loaded from it after (2026-11-05): a download going into the model and the
      // file at once held the pieces as well, and peaked at 2.2 times the file in WebKit at iPhone size (the 2B at
      // 2,367 MB, the 0.8B at 1,042; a phone's tab has about 1.5 GB), where a load from the file peaks at 1.3 times
      // it. Only where the browser offers the room: short of it, the download goes into the model as it comes, so
      // nothing is downloaded twice. Not for the IndexedDB store (2026-11-06): its writes may be slow or never
      // answer (the user's iPhone sat on "Starting the model" with the 2B), so there the download goes into the
      // model as it comes and is kept alongside, the keeping finishing after the model is ready.
      ({ res, fresh } = await fromCacheOrNetwork(base.path));
      keep = await store.writer();
      let got = 0;
      for await (const value of pieces(res)) {
        keep.write(value, got);
        got += value.length;
        post({ type: 'progress', ...(res.download ?? { got, total: base.bytes }) });
      }
      const ok = await keep.done();
      storing.set(base.path, Promise.resolve(ok));
      res = null;
      keep = null;
      if (ok) {
        store = await modelFile(name(base.path), base.bytes, keepNames);
        (await caches.open(CACHE).catch(() => null))?.delete(url(base.path));
      }
    }
    if (!store?.complete) {
      ({ res, fresh } = await (store || noCache ? fromCacheOrNetwork(base.path) : cached(base.path)));
      if (noCache) storing.set(base.path, Promise.resolve(false));
      // A store short of the room for the whole file isn't written to at all (2026-11-05): writing until it refused
      // kept the written part in memory beside the model in WebKit (the 2B peaked at 2,374 MB where the model takes
      // 1,139), and the part went at the end anyway. The page says it won't be kept (`kept`).
      const free = store ? await room() : null;
      const short = free !== null && free < base.bytes * 1.05;
      keep = store && !short ? await store.writer() : null;
      if (short) storing.set(base.path, Promise.resolve(false));
    }
    // For the GPU, the file goes there piece by piece and is never whole in this memory (ChatModel.loadToGpu); the
    // kept file (or a download again) gives it to the CPU if that is needed later.
    let first = res;
    try {
      model = await ChatModel.load(base.path, {
        file: store?.complete ? { size: base.bytes, read: store.read } : null,
        onChunk: keep?.write,
        fetchFn: async () => first ?? fetchModel(),
        // A gzip download is counted in the bytes that came over the network (unzip.js), as the page said it would be.
        onProgress: (got, total) => post({ type: 'progress', ...(res?.download ?? { got, total: base.bytes || total }) }),
        toGpu: gpu,
        ...(helpersOverride === null ? {} : { helpers: helpersOverride }),
        // base.json may say the model reads more positions than its file does.
        maxContext: base.context,
        // Room on the GPU for the MTP head (loaded once the model is ready).
        mtpBytes: base.mtpBytes ?? 0,
      });
    } catch (e) {
      // A download that failed: what was kept of it goes (and the file is let go for the next try).
      await keep?.done();
      throw e;
    }
    first = null;
    if (keep) {
      // The keeping finishes on its own (`kept` asks `storing` later): the model is ready as soon as it is loaded,
      // whatever the store's writes take. Kept: the Cache API's copy (an older page's) goes, and the CPU reads the
      // kept file if it needs the model again.
      const m = model;
      storing.set(base.path, keep.done().then(async (ok) => {
        if (ok) {
          (await caches.open(CACHE).catch(() => null))?.delete(url(base.path));
          m.source = { size: base.bytes, read: store.read };
        }
        return ok;
      }));
    }
    // base.json may give the system prompt (a model file is named by its contents, so changing the prompt there would
    // mean downloading the whole model again).
    if ('system' in base) model.setSystem(base.system);
    ownSystem = model.system;
    if (context) model.setContext(context);
    // On the GPU already where it could be (its self-check still to pass), else `gpuError` says why not.
    const gpuError = gpu ? (model.gpuError ?? await tryGpu()) : null;
    if (!model.gpu) await model.useCpu();
    warning = await checkCpu();
    // The MTP head (base.json's `mtp`), for the CPU model to draft the token after next: fetched (and kept in the
    // Cache API) only where the model uses it, after the model is ready; a reply begun before it simply doesn't draft.
    // Not on a phone's CPU for a model its tab can barely hold (the 2B): the head's file and its copy are memory
    // first; on the GPU the head goes where the model is.
    if (base.mtp && !(PHONE && base.bytes > 0.6e9 && !model.gpu)) {
      model.useMtp(async () => new Uint8Array(await (await cached(base.mtp)).res.arrayBuffer())).catch((e) => console.warn(`no drafting: ${e.message ?? e}`));
    }
    session = new ChatSession(model);
    post({ type: 'ready', memory: model.memory(), ms: performance.now() - t, context: model.context, maxContext: model.limit, gpu: !!model.gpu, gpuError, warning, thinks: model.thinks, fresh });
    // A model the site's packages aren't for, with packages of its own (router.json's `models`): the page then
    // shows its Packages switch, so they can be turned off.
    if (base.packages === false && base.chosen) {
      loadRouter().then(() => post({ type: 'own', domains: Object.keys(ownPackages() ?? {}).filter((d) => !ASKED_BY_NAME.has(d)) })).catch(() => {});
    }
    // Downloaded now: whether the browser kept it, so the page can say when it will download again next time.
    if (fresh) kept(base.path).then((ok) => ok !== null && post({ type: 'kept', ok }));
  })().catch((e) => {
    loading = null;
    throw e;
  });
  return loading;
}

// A loaded model's answer to a known prompt against the reference's (model-checks.json, scripts/model_checks.py): null
// where its likeliest token is among the reference's first few, else what went wrong. A device that computes wrongly
// says nothing by itself (Firefox's GPU with a buffer over its 2 GB wrote runs of ! and ", 2026-11-05), and a model
// file for which there is no check is taken as right.
async function selfCheck() {
  const c = CHECKS[name(base.path)];
  if (!c) return null;
  const s = model.newSeq(Math.max(64, c.ids.length + 8));
  try {
    const logits = await model.forward(s, c.ids);
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (!(logits[i] <= logits[best])) best = i;
    if (!Number.isFinite(logits[best])) return 'its logits are not numbers';
    if (!c.top.includes(best)) return `its first token was ${JSON.stringify(model.decode([best]))}, not ${JSON.stringify(model.decode([c.top[0]]))}`;
    return null;
  } catch (e) {
    return e.message ?? String(e);
  } finally {
    model.freeSeq(s);
  }
}

// The GPU if there is one: null, or why not (the model stays on the CPU). A GPU that loads the model but answers the
// check wrongly is left for the CPU, which is checked too (a warning then, in `ready`'s and `device`'s `warning`).
let warning = null;
async function tryGpu() {
  try {
    await model.useGpu();
  } catch (e) {
    return e.message ?? String(e);
  }
  let wrong = await selfCheck();
  // Wrong with the 4-bit products' inputs at 8 bits (a driver's dot4I8Packed), the float kernels may be right.
  if (wrong && model.gpu?.inputs8) {
    model.gpu.inputs8 = false;
    model.inputs8 = false;
    wrong = await selfCheck();
  }
  if (!wrong) return null;
  await model.dropGpu();
  await model.useCpu();
  return `it answered a known prompt wrongly (${wrong}), so the CPU answers instead`;
}

// The CPU's own check, once it is the device: a warning the page shows (the model answers all the same).
async function checkCpu() {
  if (model.gpu) return null;
  const wrong = await selfCheck();
  return wrong ? `This model answers a known prompt wrongly on this device (${wrong}): its replies may be nonsense.` : null;
}

// Moves the model to the GPU or back. The conversation's keys and values and the loaded packages belong to the old
// device, so they go: the next reply runs the conversation again, and packages load again from the browser's cache.
async function setDevice(gpu) {
  await load(gpu);
  const t = performance.now();
  let gpuError = null;
  if (gpu !== !!model.gpu) {
    session.close();
    packs.clear();
    if (gpu) gpuError = await tryGpu();
    else await model.dropGpu();
    warning = await checkCpu();
    session = new ChatSession(model);
  }
  post({ type: 'device', memory: model.memory(), gpu: !!model.gpu, gpuError, warning, ms: performance.now() - t, context: model.context, maxContext: model.limit });
}

// A new context size: every sequence is made again at it, so the next reply reads the conversation again (the
// packages stay loaded).
async function setContext(n) {
  await load(false, n);
  if (n !== model.context) {
    session.close();
    model.setContext(n);
    session = new ChatSession(model);
  }
  post({ type: 'context', memory: model.memory(), context: model.context, maxContext: model.limit });
}

// A fetch that failed for want of a network (each browser says it its own way).
const offline = (e) => e instanceof TypeError && /fetch|network|load failed/i.test(e.message);

// For each thing asked for, the nearest thing seen when the page was used (code/world-predict.js): both embedded with
// the router's embedder, which is here already. Null where the predictor's file was trained on another embedder
// (the router was rebuilt since) or can't be had.
let predictor = null;
async function near({ expectations, claims }) {
  await loadRouter();
  predictor ??= fetch(new URL('../code/world-predictor.bin', import.meta.url)).then((r) => (r.ok ? r.arrayBuffer() : null)).then((b) => b && parsePredictor(b)).catch(() => null);
  const p = await predictor;
  if (!p || p.embedder !== routerInfo.embedder) return null;
  return nearest(p, expectations.map((t) => embed(embedder, t)), claims.map((t) => embed(embedder, t)));
}

// The router's settings, embedder and centroids, fetched again when `fresh` (the server has a new embedder).
async function loadRouter(fresh = false) {
  if (embedder && !fresh) return;
  const res = await fetch(url('router/router.json'), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`no router on the server (${res.status})`);
  const info = await res.json();
  // Named by its contents, so the browser's cache keeps it for good.
  const e = parseModel(await (await cached(`router/${info.embedder}`)).res.arrayBuffer());
  // The centroids too (131 KB, checked like router.json), so packages can be picked here: when asked to, and when
  // the server can't be reached. A pair that doesn't match (a release half done) leaves them out.
  let l = null;
  try {
    const st = await fetch(url('router/router.safetensors'), { cache: 'no-cache' });
    if (st.ok) l = new LocalRouter(info, await st.arrayBuffer());
  } catch {}
  routerInfo = info;
  embedder = e;
  local = l;
}

// The packages the page asks for by what is being written, never routed to nor offered in the package menu: the
// documents package (the layout schema's) and the drawing package (pictures).
const DOCS = 'docschema';
const ASKED_BY_NAME = new Set([DOCS, 'svg']);
// The packages published for the model in use, by domain, when it isn't the site's own: another of the site's
// models (base.json's `others`) has its own (router.json's `models`, from pack-publish --model-packs; none, none).
function ownPackages() {
  if (!base?.chosen) return null;
  // (`own: false`: another file of a model with packages, which were trained on the 4-bit one.)
  if (base.own === false) return {};
  return routerInfo?.models?.[base.model] ?? {};
}

// The router's picks (the site model's packages) as the model in use answers them: with its own package for the
// domain, or alone.
function forModel(r) {
  const own = ownPackages();
  if (!own) return r;
  return { ...r, picked: r.picked.map(({ domain, score }) => (own[domain] ? { domain, score, ...own[domain] } : { domain, score })) };
}

// The published packages, one per domain the base doesn't answer: [{domain, name, path, files, bytes, rank}].
function packageList() {
  const own = ownPackages();
  if (own) return Object.entries(own).map(([domain, p]) => ({ domain, ...p }));
  if (local) return local.packages();
  const baseOnly = new Set(routerInfo?.base_only ?? []);
  return Object.entries(routerInfo?.packages ?? {}).filter(([d]) => !baseOnly.has(d)).map(([domain, p]) => ({ domain, ...p }));
}

// Which packages the conversation's user turns need: embedded here, and only the vectors sent to the server. With
// `onDevice`, or where the server has no router (`routeHere`), scored here and sent nowhere; and if the server
// can't be reached, scored here too (`offline`).
async function routeTurns(users, onDevice = false) {
  const here = (extra) => {
    const v = routeVectors(embedder, routerInfo, users);
    return { ...local.answer(v.context, v.last), ...extra };
  };
  for (let attempt = 0; ; attempt++) {
    await loadRouter(attempt > 0);
    if (onDevice || routeHere) {
      if (!local) throw new Error("the router's centroids couldn't be loaded, so packages can't be picked on this device");
      return here({ here: true });
    }
    let res;
    try {
      res = await fetch(url('route'), { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(routeRequest(embedder, routerInfo, users)) });
    } catch (e) {
      if (!offline(e) || !local) throw e;
      return here({ offline: true });
    }
    if (res.status === 409 && attempt === 0) continue;
    if (!res.ok) throw new Error(`the router answered ${res.status}`);
    return res.json();
  }
}

// Packages picked on the device: the router and every published package kept in the browser's cache, so a question
// needs nothing from the network (a question waits for this). Says how far it has got with `private` messages.
let keeping = null;
function keepAll() {
  keeping ??= (async () => {
    await loadRouter(true);
    if (!local) throw new Error("the router's centroids couldn't be loaded");
    const list = packageList(), total = list.reduce((n, p) => n + p.bytes, 0);
    let got = 0;
    const c = await caches.open(CACHE);
    post({ type: 'private', state: 'downloading', got, total, count: list.length });
    for (const p of list) {
      for (const f of p.files) {
        const u = url(`${p.path}/${f}`);
        if (await c.match(u)) continue;
        const res = await fetch(u);
        if (!res.ok) throw new Error(`${p.path}/${f}: ${res.status}`);
        await c.put(u, res);
      }
      got += p.bytes;
      post({ type: 'private', state: 'downloading', got, total, count: list.length });
    }
    post({ type: 'private', state: 'ready', total, count: list.length });
  })();
  keeping.catch((e) => {
    keeping = null;
    post({ type: 'private', state: 'error', message: e.message ?? String(e) });
  });
  return keeping;
}

// Each loaded package's notes (notes.jsonl, if it has any), by its path.
const packNotes = new Map();

async function pack(p) {
  if (packs.has(p.path)) return { lora: packs.get(p.path), notes: packNotes.get(p.path), status: 'already loaded' };
  const t = performance.now();
  const files = await Promise.all(p.files.map((f) => cached(`${p.path}/${f}`)));
  const [json, st] = await Promise.all([files[0].res.text(), files[1].res.arrayBuffer()]);
  const lora = model.loadPackage(json, st);
  packs.set(p.path, lora);
  const at = p.files.indexOf('notes.jsonl');
  const notes = at >= 0 ? new Notes(await files[at].res.text()) : null;
  packNotes.set(p.path, notes);
  const fresh = files.some((f) => f.fresh);
  return { lora, notes, status: fresh ? `downloaded ${(p.bytes / 1e6).toFixed(2)} MB in ${((performance.now() - t) / 1000).toFixed(1)} s` : 'from the cache' };
}

// Gives up on the follow-up questions being written, and waits until the model is free.
async function quiet() {
  dropSuggest = true;
  await suggesting;
  await early?.done;
}

// Follow-up questions to the reply that ends `chat`, from the same mix of model and packages (whose keys and values
// for the conversation are already worked out, so only the request is new).
async function suggest(id, chat, mix) {
  dropSuggest = false;
  const turns = [...chat, FOLLOW_UP_PROMPT];
  if (model.prompt(turns).length + 100 > model.context) return;
  const text = await session.reply(turns, mix, { temperature: 0.3, maxTokens: 100, shouldStop: () => dropSuggest });
  if (!dropSuggest) post({ type: 'followups', id, questions: parseFollowUps(text, chat.filter((_, i) => i % 2 === 0)) });
}

// A summary of turns [from, to) of `chat` and the summary before them, by the base model alone, greedy.
async function summarise(chat, from, to, summary = null, shouldStop = () => stop) {
  // In the model's own voice, whatever the conversation's.
  const was = model.system;
  model.setSystem(ownSystem);
  try {
    return await summariseWith(chat, from, to, summary, shouldStop);
  } finally {
    model.setSystem(was);
  }
}

async function summariseWith(chat, from, to, summary, shouldStop) {
  let text = transcript(chat, from, to, summary);
  // Too long to summarise at once: its oldest part goes.
  while (model.prompt([summaryRequest(text)]).length + SUMMARY_TOKENS + 8 > model.context) text = text.slice(Math.ceil(text.length / 8));
  // In a session of its own, so the conversation's keys and values stay: a summary written ahead may not be used.
  let own = new ChatSession(model);
  const write = () => own.reply([summaryRequest(text)], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens: SUMMARY_TOKENS, shouldStop });
  try {
    let out;
    try {
      out = await write();
    } catch (e) {
      // The GPU's one buffer can't hold the conversation and its summary's reading of it side by side (the 4B near
      // its longest context): the conversation's own keys and values go, since it is read again after a summary
      // anyway, and the summary is written with the buffer to itself.
      if (!/GPU memory in one buffer/.test(e?.message ?? '')) throw e;
      own.close();
      session.close();
      own = new ChatSession(model);
      out = await write();
    }
    return out.trim() || summary;
  } finally {
    own.close();
  }
}

// A question beside the conversation (`side`: the page's list of what a request expects and its judging of a page
// against it, code/world.js): the base model alone under `system`, greedy, in a session of its own so the
// conversation's keys and values stay.
async function side({ id, system, user, maxTokens = 200 }) {
  const was = model.system;
  model.setSystem(system);
  const own = new ChatSession(model);
  let text = '';
  try {
    stop = false;
    if (model.prompt([user]).length + maxTokens + 8 <= model.context) text = await own.reply([user], [{ key: 'base', lora: null, weight: 1 }], { temperature: 0, maxTokens, shouldStop: () => stop });
  } finally {
    own.close();
    model.setSystem(was);
  }
  post({ type: 'side', id, text });
}

// Whether `turns`, with `extra` more tokens, leave `room` for the reply.
const fitsWith = (room) => (turns, extra = 0) => model.prompt(turns).length + extra + room + 8 <= model.context;

// After a reply: if `chat` (ending with it) and a next question of NEXT_QUESTION tokens wouldn't fit with `memo`,
// summarises now what that question would have to, into `early` ({ from, prior, turns, memo, done }).
function precompact(chat, memo, room) {
  const from = memo?.upTo ?? 0, next = [...chat, ''];
  const fits = (turns, extra = 0) => fitsWith(room)(turns, extra + NEXT_QUESTION);
  if (fits(withMemoLast(next.slice(from), memo)) || next.length - from <= 1) return;
  dropEarly = false;
  const to = compactFrom(next, from, fits);
  const job = { from, prior: memo?.summary ?? null, turns: chat.slice(from, to), memo: null };
  job.done = summarise(chat, from, to, memo?.summary, () => dropEarly || stop).then((summary) => {
    if (!dropEarly) job.memo = { summary, quotes: userQuotes(chat, from, to, memo?.quotes), upTo: to };
  });
  early = job;
}

// The compaction worked out ahead for `chat` with `memo` (waiting for it if it is still being written), or null.
async function earlyMemo(chat, memo) {
  const job = early;
  early = null;
  if (!job) return null;
  await job.done;
  const from = memo?.upTo ?? 0, same = job.turns.every((t, i) => chat[from + i] === t);
  return job.memo && job.from === from && job.prior === (memo?.summary ?? null) && same && chat.length > job.memo.upTo ? job.memo : null;
}

// Earlier questions asked by voice read as they did when asked, instruction and all, so the session's keys and values
// from then still match and only the new turn is read (without it, a voice turn read the last exchange again: 2.5 s
// before the first word on a desktop CPU). `kept`: the end of a conversation `length` turns long.
function asSpoken(kept, length) {
  const at0 = length - kept.length;
  return kept.map((t, j) => (j % 2 === 0 && j < kept.length - 1 && spokenTurns.get(at0 + j) === t ? `${t}${SPOKEN}` : t));
}

// As asSpoken, and earlier questions a tool was called for with their calls and results (tools.js's withTool), as
// they were read when asked.
function asAsked(kept, length) {
  const at0 = length - kept.length;
  return asSpoken(kept, length).map((t, j) => {
    const k = toolTurns.get(at0 + j);
    return j % 2 === 0 && j < kept.length - 1 && k?.asked === kept[j] ? withTool(t, k.done) : t;
  });
}

// The parts of the model a reply is written with: the base and each package picked (two domains answered by the
// base are one part).
function mixOf(picks) {
  const mix = picks.length ? picks.map((p) => ({ key: p.lora ? p.name : 'base', lora: p.lora, weight: 1 })) : [{ key: 'base', lora: null, weight: 1 }];
  const seen = new Set();
  return mix.filter((x) => !seen.has(x.key) && seen.add(x.key));
}

// Voice mode, while the question is still being said: the words so far routed, the packages they pick loaded (with
// their notes) and the conversation read into their keys and values, as ask() would read it, so that when the
// question comes only its own words are new. Nothing is posted, and anything that fails is left to the ask.
async function prepare({ chat, memo = null, packages = true, onDevice = false, pin = null }) {
  await quiet();
  if (!model) return;
  // The published packages are for another base model (base.json's `packages: false`): it answers alone.
  if (base.packages === false) packages = false;
  maxReply = 300;
  systemFor(true);
  const from = memo?.upTo ?? 0;
  chat = clean(chat);
  const kept = asAsked(chat.slice(from), chat.length);
  // A conversation that must be summarised first is the ask's to do.
  if (!fitsWith(replyRoom())(withMemoLast(kept, memo))) return;
  const picks = [];
  if (packages) {
    if (onDevice && !local) return;
    await loadRouter();
    const users = chat.slice(from).filter((_, i) => i % 2 === 0);
    const r = pin ? { picked: packageList().filter((x) => x.domain === pin) } : keepCode(forModel(await routeTurns(users, onDevice)), users);
    for (const p of r.picked) picks.push(p.path ? { ...p, ...(await pack(p)) } : { ...p, lora: null });
  }
  await session.prefill(withMemoLast(kept, memo), mixOf(picks));
}

// Code (a reply with the html, css or js package) is written steadily: at the slider's 0.7 the chat's "Write a website
// with an increment button" made a counter that counted 3 times in 8 (the rest wrote "011", "[object
// HTMLDivElement]1" or read an element that wasn't there), at 0.3 7 in 8, at 0.1 8 in 8 (the live site, 2026-11-03).
// Retry writes it at up to CODE_AGAIN instead, so it can come out different.
const CODE = new Set(['html', 'css', 'js']);
const CODE_TEMPERATURE = 0.1;
const CODE_AGAIN = 0.4;
// Written again because the page it made didn't work when the chat tried it (code/page-check.js): as freely as the
// answers the retry was measured on (one more at 0.7 works for a third of requests; docs/packages.md).
const CODE_TRIED = 0.7;
// A complete program runs past a reply's usual 2,000 tokens (1,000 until 2026-11-05; the teacher's Snake with a score,
// game over and keyboard controls is about 1,200, a to-do list that saves and escapes its text about 1,000, and the
// 4B's bouncing balls with collisions between balls ran past 1,000), so code may run to CODE_TOKENS: a reply with a
// web package, or any reply of a model answering alone (the 2B and 4B have no packages, so no router pick says it is
// code; a reply stops at its end anyway, the limit only cuts a long one short).
const CODE_TOKENS = 4000;
// A model answering alone (the 2B, the 4B) writes longer still (2026-11-17, the user: "raise the cap, allow 6k or
// 8k"; the 4B's tests for its task manager ran past 4,000): 8,000 where the context is 24K or more, 6,000 under
// that, and never more than half the context, which is the room kept for a reply (`replyRoom`).
const aloneTokens = () => Math.min(model.context >= 24000 ? 8000 : 6000, model.context >> 1);

// A change asked for to a page with a script goes to the JavaScript package, whichever web package the router picks:
// the HTML one (CSS's update in it too) kept the page's button and dropped its script ("Can you add a blue background
// to it" after the counter page: "increment is not defined" in 5 of 6, the JavaScript package 3 of 6 right).
function keepScript(r, kept) {
  const last = kept.length > 1 ? kept.at(-2) : '';
  const top = r.picked[0]?.domain;
  if (!(top === 'html' || top === 'css') || !/<script[\s>]|```(js|javascript)\b/i.test(last)) return r;
  const js = packageList().find((p) => p.domain === 'js');
  return js ? { ...r, picked: [{ ...js, score: r.picked[0].score }], kept: 'js' } : r;
}

// Code pasted in the question goes to the web package of its language when the router picked a topic's package or none
// (it reads words: "let total = price + price * tax" went to finance; chat-route.js's pastedCode).
function keepCode(r, users) {
  const top = r.picked[0]?.domain;
  if (CODE.has(top)) return r;
  const lang = pastedCode(users.at(-1));
  const p = lang && packageList().find((x) => x.domain === lang);
  return p ? { ...r, picked: [{ ...p, score: r.picked[0]?.score ?? null }], kept: lang } : r;
}

async function ask({ id, chat, memo = null, temperature, again = false, tried = false, maxTokens, packages = true, own = true, followUps = false, spoken = false, onDevice = false, pin = null, dry = true, thinking = false, thinkTokens = undefined, document = null, decide = null, tools = false, facts = {} }) {
  chat = clean(chat);
  const m0 = memo;
  // Still summarising ahead of this question: say so while it finishes.
  if (early && !early.memo) post({ type: 'compacting', id });
  await quiet();
  // Asked to stop before it got here (voice mode gave up on it): stopped from the start.
  stop = stopIds.has(id);
  await load();
  // The published packages are for another base model (base.json's `packages: false`): it answers alone, but for
  // what it has a package of its own for (router.json's `models`: the 4B's JavaScript package, 2026-11-16), so
  // the question is still routed and only a pick it has its own package for is used (`ownOnly`).
  let ownOnly = false;
  if (base.packages === false) {
    if (own && base.chosen) {
      try {
        await loadRouter();
        ownOnly = Object.keys(ownPackages() ?? {}).some((d) => !ASKED_BY_NAME.has(d));
      } catch (e) {
        if (!offline(e)) throw e;
      }
    }
    packages = ownOnly;
  }
  // A model answering alone writes up to `aloneTokens()`: the room kept for its reply is that much, or a long
  // program ran into the end of the context (the eight-level conversation, 2026-11-17: "context 100% full", cut off).
  const alone = (!packages || ownOnly) && !spoken;
  maxReply = alone ? Math.max(maxTokens, aloneTokens()) : maxTokens;
  systemFor(spoken);
  const room = replyRoom();
  const fits = fitsWith(room);
  // `memo`: the turns before `memo.upTo`, from an earlier compaction.
  let from = memo?.upTo ?? 0;
  if (!fits(withMemoLast(chat.slice(from), memo)) && chat.length - from > 1) {
    post({ type: 'compacting', id });
    // Summarised ahead, while the user typed: if the question is longer than allowed for, more is summarised
    // after it.
    const ahead = await earlyMemo(chat, memo);
    if (ahead) {
      memo = ahead;
      from = ahead.upTo;
    }
  }
  if (!fits(withMemoLast(chat.slice(from), memo)) && chat.length - from > 1) {
    const to = compactFrom(chat, from, fits);
    const summary = await summarise(chat, from, to, memo?.summary);
    memo = { summary, quotes: userQuotes(chat, from, to, memo?.quotes), upTo: to };
    from = to;
  }
  if (memo && memo.upTo !== (m0?.upTo ?? 0)) post({ type: 'compacted', id, memo });
  let kept = chat.slice(from);
  // A last exchange too long even so: dropped.
  while (kept.length > 1 && !fits(withMemoLast(asAsked(kept, chat.length), memo))) kept = kept.slice(2);
  // Routed by what the user wrote, without the notes.
  const users = kept.filter((_, i) => i % 2 === 0);
  if (spoken) spokenTurns.set(chat.length - 1, chat.at(-1));
  kept = asAsked(kept, chat.length);
  let turns = withMemoLast(kept, memo);
  // No kind of file named (documents.js's lists): the model chooses what the message wants back, before the routing
  // (a picture is asked of the drawing package, with no thinking first). About half a second on the CPU.
  // A model answering alone (the 2B, the 4B) chooses the form too (`forms`: ChatSession.documentOf, 2026-11-07; on 30
  // fresh requests the 2B's choice, asked of every message the lists don't make a file, was right 28 times, the page's
  // 19; the 0.8B's choice among so many is worse than its lists', docs/chat.md).
  const forms = base.packages === false || !!base.chosen;
  if (decide && (forms || decide.might !== false) && !document && !spoken && !stop) {
    const t = performance.now();
    const f = forms ? await session.documentOf(chat) : await session.formatOf(chat);
    if (f.kind !== 'chat') {
      // In the layout schema where the page asks in it (2026-11-08: a document chosen here was written as a form, or
      // as plain Markdown, though the page then laid it out as the schema), its kind from the request's words first.
      const schema = !!decide.schema && f.kind !== 'svg' && f.kind !== 'xlsx';
      document = { kind: f.kind, revise: false, card: !!decide.card, piece: decide.piece, form: schema ? null : f.form ?? null, list: !!decide.list, schema, what: decide.kindWord ?? f.form ?? decide.piece ?? null };
      if (f.kind === 'svg') {
        pin = 'svg';
        thinking = false;
      }
    }
    post({ type: 'format', id, kind: f.kind, form: f.form ?? null, ms: performance.now() - t });
  }
  // Tools (tools.js): where the question might want the time or the device (its words say so, or a tool was called
  // for the question before it), the base model says first whether it calls one, and the worker runs it with what the
  // page saw (`facts`). The calls and their results go in the question's turn as Qwen's template writes them, kept
  // for the questions after (`toolTurns`). Such a turn is answered by the base model alone, unrouted: the packages
  // learnt without tools, and given the time the small-talk one answered "That's a pretty interesting date! November
  // 9th is a bit of a special time of year" (docs/chat.md, *Tools*).
  let used = null;
  if (tools && !document && !stop && (mightWantTool(chat.at(-1)) || toolTurns.has(chat.length - 3))) {
    const t0 = performance.now();
    // The model says whether, the question's words which (tools.js's toolsFor).
    let calls = await session.toolCalls([...kept.slice(0, -1), chat.at(-1)], { names: toolsFor(chat.at(-1)) });
    // Days the page can count, a pick or a sum the question makes by itself (tools.js's pageCalls): called whether the
    // model asks for them or not.
    for (const c of pageCalls(chat.at(-1))) if (!calls.some((x) => x.name === c.name)) calls = [...calls, c];
    if (calls.length) {
      const seen = { ...facts, question: chat.at(-1), model: String(base.model ?? '').split('/').pop(), runsOn: model.gpu ? 'the GPU (WebGPU)' : 'the CPU (WebAssembly)' };
      // A place the question names, where the model gave no time zone (the 0.8B can't: tools.js's placeOf).
      const place = placeOf(chat.at(-1));
      const now = new Date();
      // Calls a tool can't use are dropped (tools.js's useTool). A timer is the page's to keep and ring
      // (chat-app.js): it comes with its call.
      used = calls.map((c) => {
        const args = c.name === 'check_time' && !c.args.timezone && place ? { ...c.args, timezone: place } : c.args;
        const { result, applies, timer } = useTool(c.name, args, seen, now);
        return applies ? { name: c.name, args, result, ...(timer ? { timer } : {}) } : null;
      }).filter(Boolean);
      if (!used.length) used = null;
    }
    if (used) {
      toolTurns.set(chat.length - 1, { asked: chat.at(-1), done: used });
      post({ type: 'tools', id, calls: used, ms: performance.now() - t0, lead: session.toolJudged?.lead });
    }
  }
  if (!used) toolTurns.delete(chat.length - 1);
  // A document in the layout schema is written by the documents package where it is published (2026-11-08; the 0.8B:
  // 233 of 235 held-out documents fit to use with it, 17 without), not by the topic's. It learnt without thinking, as
  // it was measured. It learnt only new documents, so a change to one is asked of it as one (`fresh`): what the user
  // asked for since the document's first request (`document.asks`, the page's), without the document before. Given
  // five changes in the real page ("add that there will be a raffle", "add a slide with a quiz"), that way made four,
  // each document whole; asked to write the document again with the change, it made one, wrote two back unchanged and
  // dropped a newsletter's section; routed, as before, the newsletter was wiped and two went to the html and js
  // packages; the base alone ran away twice (docs/chat.md, *The layout schema for everyone*). Not a change to one
  // part of a long document (its Markdown alone comes back). The conversation's own choice of package (`pin`) comes
  // first.
  // Another of the site's models answering alone (the 2B) may have a documents package of its own (router.json's
  // `models`): it writes with it, and the rest alone.
  const docPin = !pin && ((packages && !ownOnly) || !!base.chosen) && !!document?.schema && (!document.revise || (!document.part && !!document.asks?.length)) && document.kind !== 'svg' && document.kind !== 'xlsx';
  const picks = [];
  // A change asked of the documents package as a new request: the user's messages from the document's first.
  let fresh = null;
  let docs = null;
  if (docPin && (!packages || ownOnly)) {
    try {
      await loadRouter();
      docs = packageList().find((x) => x.domain === DOCS) ?? null;
    } catch (e) {
      if (!offline(e)) throw e;
    }
  }
  if (!used && (packages || docs)) {
    const t = performance.now();
    if (onDevice && packages) await keepAll();
    let r;
    try {
      if (docPin) await loadRouter();
      docs ??= docPin ? packageList().find((x) => x.domain === DOCS) : null;
      if (docs) {
        r = { picked: [{ ...docs, score: null }], scores: [], docs: true };
        thinking = false;
        document = { ...document, pkg: true };
        if (document.revise) fresh = freshRequest(document.asks);
      } else if (pin) {
        // Chosen for this conversation: no routing.
        await loadRouter();
        const p = packageList().find((x) => x.domain === pin);
        r = { picked: p ? [{ ...p, score: null }] : [], scores: [] };
      } else {
        r = forModel(await routeTurns(users, onDevice));
        r = keepCode(keepScript(r, kept), users);
        if (ownOnly) r = { ...r, picked: r.picked.filter((p) => p.path) };
      }
    } catch (e) {
      // No network and no router kept: the base model answers.
      if (!offline(e)) throw e;
      r = { picked: [], scores: [], offline: true };
    }
    const routeMs = performance.now() - t;
    for (const p of r.picked) {
      if (!p.path) {
        picks.push({ ...p, lora: null, status: 'the base model' });
        continue;
      }
      try {
        picks.push({ ...p, ...(await pack(p)) });
      } catch (e) {
        if (!offline(e)) throw e;
        // Never downloaded, and no network to get it now.
        picks.push({ domain: p.domain, score: p.score, lora: null, missing: true, status: 'not on this device, and offline' });
      }
    }
    // The picked packages' notes for the latest question, the best NOTE_K of them all, after it (as few as fit).
    const q = kept.at(-1);
    let found = (GIVE_NOTES ? picks : []).flatMap((p) => p.notes?.search(q, NOTE_K, NOTE_MIN).map((n) => ({ ...n, from: p.name })) ?? []).sort((a, b) => b.score - a.score).slice(0, NOTE_K);
    while (found.length && !fits([...kept.slice(0, -1), withMemo(withNotes(q, found.map((n) => n.text)), memo)])) found = found.slice(0, -1);
    if (found.length) turns = [...kept.slice(0, -1), withMemo(withNotes(q, found.map((n) => n.text)), memo)];
    const notes = found.map(({ text, from }) => ({ text, from }));
    // Nothing of its own picked: alone, as the page shows a model without packages.
    if (ownOnly && !picks.length) post({ type: 'route', id, off: true });
    else post({ type: 'route', id, ms: routeMs, threshold: r.threshold, scored: r.scored, scores: r.scores, picks: picks.map(({ lora, notes, ...p }) => p), notes,
      choices: packageList().filter(({ domain }) => !ASKED_BY_NAME.has(domain)).map(({ domain, name }) => ({ domain, name })), pinned: pin, docs: !!r.docs, fresh: !!fresh, here: !!r.here, offline: !!r.offline });
  } else if (!used) {
    // Off: no router call and no downloads; the base model answers alone.
    post({ type: 'route', id, off: true });
  }
  const unique = mixOf(picks);
  const code = picks.some((p) => p.lora && CODE.has(p.domain));
  if (code) temperature = tried ? CODE_TRIED : Math.min(temperature, again ? CODE_AGAIN : CODE_TEMPERATURE);
  // Code by a model without a web package of its own (the 2B with packages for other topics) runs as long.
  if ((code || picks.some((p) => CODE.has(p.domain))) && !spoken) maxTokens = Math.max(maxTokens, CODE_TOKENS);
  if (alone) maxTokens = Math.max(maxTokens, aloneTokens());
  // A picture is code too: written steadily.
  // A form's fields want care more than flair (forms.js).
  if (document?.form) temperature = Math.min(temperature, again ? 0.6 : 0.4);
  if (document?.kind === 'svg') {
    temperature = Math.min(temperature, again ? CODE_AGAIN : CODE_TEMPERATURE);
    if (!spoken) maxTokens = Math.max(maxTokens, CODE_TOKENS);
  }
  // Voice mode: the reply will be heard, not read.
  if (spoken) turns = [...turns.slice(0, -1), `${turns.at(-1)}${SPOKEN}`];
  else if (fresh) turns = [`${fresh}${documentNote({ ...document, revise: false }, fresh)}`];
  else if (documentNote(document, turns.at(-1))) turns = [...turns.slice(0, -1), `${turns.at(-1)}${documentNote(document, turns.at(-1))}`];
  // Think set to Auto: the model says first whether this question wants thinking through (`judgeMs`, for the page).
  let judgeMs = 0;
  if (thinking === 'auto') {
    const t0 = performance.now();
    thinking = !spoken && !stop && (await session.needsThinking(turns));
    judgeMs = performance.now() - t0;
  }
  // The tools called for the question, after it (and after voice mode's words for it).
  if (used) turns = [...turns.slice(0, -1), withTool(turns.at(-1), used)];
  const start = performance.now();
  let written = '';
  // Answer tokens, thinking tokens, and when the first of either came (writing speed leaves out reading the prompt).
  let n = 0, thought = 0, firstAt = 0;
  const [drafted, accepted] = [session.drafted, session.accepted];
  const replyOptions = {
    temperature,
    maxTokens,
    // Thinking first (a model that can, asked to; never a reply that will be heard): its thoughts as `thinking`, at
    // most `thinkTokens` of them (the page's menu; ChatSession.reply's own limit otherwise).
    thinking: thinking && !spoken,
    thinkTokens,
    onThinking: (s) => {
      thought++;
      firstAt ||= performance.now();
      post({ type: 'thinking', id, text: s });
    },
    // The repetition guard (dry.js), on unless the page turns it off.
    dry: dry ? DRY : null,
    // A document with a form: its header's keys written for the model (forms.js's forcer), so it is always whole.
    force: document?.form && (document.kind === 'pdf' || document.kind === 'docx') ? forcer(document.form) : null,
    // A picture stops at a tag that runs away (the 4B zig-zagged one path to the 4,000-token cap and drew only the
    // sky and sun): the page keeps what came before it (documents.js's svgFrom).
    // A document in the layout schema stops where a second one begins (the 4B wrote its poster five times over, each
    // under a header of its own, 2026-11-07; the page keeps the first, schema.js).
    // Or where it starts writing out the note it was given (the 4B copied its rules under a lemonade sign).
    shouldStop: () => stop || (document?.kind === 'svg' && runaway(written)) || (!!document?.schema && (againDoc(written) || /opens with a ::: line|copy nothing else from this note|\[placeholder\] instead\. No buttons/i.test(written) || /(?:\n\s*:::\s*){4,}$/.test(written))),
    onText: (s) => {
      n++;
      firstAt ||= performance.now();
      written = s;
      post({ type: 'text', id, text: s });
    },
  };
  let text;
  try {
    text = await session.reply(turns, unique, replyOptions);
  } catch (e) {
    // The GPU's one buffer for every conversation ran out (chat-gpu.js's growPool): what else is kept in it (the
    // sequences of other packages, of the judges, room freed between them that the grown conversation doesn't fit)
    // is let go and the reply written again from a pool with this conversation alone. Still too much: the error.
    if (!/GPU memory in one buffer/.test(e?.message ?? '') || stop) throw e;
    await early?.done;
    session.close();
    n = thought = firstAt = 0;
    written = '';
    text = await session.reply(turns, unique, replyOptions);
  }
  // How much of the context the conversation now takes.
  // `thought`: thinking tokens; `writeMs`: from the first token written (thought or answer) to the end; `drafts`: the
  // MTP head's guesses this reply ran and how many were kept (none where it doesn't draft).
  const end = performance.now();
  post({ type: 'done', memory: model.memory(), id, text, tokens: n, thought, writeMs: firstAt ? end - firstAt : 0, ms: end - start, judgeMs, used: model.prompt([...turns, text]).length, context: model.context, drafts: [session.drafted - drafted, session.accepted - accepted] });
  if (followUps && !stop && text) {
    suggesting = suggest(id, [...turns, text], unique)
      .catch(() => {})
      .finally(() => (suggesting = null));
  }
  if (!stop && text) {
    // After the follow-ups, which read the conversation as it is.
    const after = suggesting, ticket = asked;
    early = null;
    (async () => {
      await after;
      if (ticket === asked) precompact([...chat, text], memo, room);
    })().catch(() => {});
  }
}

self.onmessage = async ({ data: m }) => {
  if (['ask', 'device', 'context', 'reset'].includes(m.type)) asked++;
  try {
    if (m.type === 'init') {
      server = m.server.replace(/\/$/, '');
      routeHere = m.routeHere === true;
      if (Number.isFinite(m.helpers)) helpersOverride = m.helpers;
      (async () => {
        const res = await fetch(url('models/base.json'), { cache: 'no-cache' });
        if (!res.ok) throw new Error(`no model on the server (${res.status})`);
        base = await res.json();
        // Another of the site's models, chosen in the settings (`others`: each with its own path, bytes, gzip copy,
        // MTP head and whether the packages are for it; the system prompt and context are the site's).
        const other = m.model && base.others?.find((o) => o.path === m.model);
        if (other) base = { ...base, gzip: null, mtp: null, mtpBytes: 0, packages: true, ...other, chosen: other.path, site: base.model, sitePath: base.path, siteBytes: base.bytes };
      })().then(gotBase.resolve, gotBase.reject);
      await baseReady;
      // `download`: what a download of the model costs (its gzip copy, where this browser will take that).
      post({ type: 'base', ...base, download: zipped()?.bytes ?? base.bytes, cached: await isCached(base.path), room: await room() });
    } else if (m.type === 'load') {
      await load(m.gpu, m.context);
    } else if (m.type === 'device') {
      await quiet();
      await setDevice(m.gpu);
    } else if (m.type === 'context') {
      await quiet();
      await setContext(m.context);
    } else if (m.type === 'ask') {
      queued++;
      const run = queue.then(async () => {
        try {
          // Given up on before it started: done at once, empty.
          if (stopIds.has(m.id)) return post({ type: 'done', id: m.id, text: '', tokens: 0, ms: 0, used: 0, context: model?.context ?? 0 });
          running = m.id;
          // The GPU's one buffer for every conversation can't hold this one at the context set (the 4B: 64 KB a
          // position, so its longest context, 25K, is 1.6 GB of a 2 GB buffer, and the judges' own sequences
          // beside it tipped a 17K-token conversation over): the context is shortened by a quarter and the question
          // asked again, its oldest turns summarised to fit, as the error itself advised.
          for (let shorter = 0; ; shorter++) {
            try {
              await ask(m);
              break;
            } catch (e) {
              if (!/GPU memory in one buffer/.test(e?.message ?? '') || shorter >= 3 || !model || model.context <= 4096) throw e;
              await setContext(Math.max(4096, Math.floor((model.context * 0.75) / 1024) * 1024));
            }
          }
        } finally {
          running = null;
          stopIds.delete(m.id);
          queued--;
        }
      });
      queue = run.catch(() => {});
      await run;
    } else if (m.type === 'near') {
      post({ type: 'side', id: m.id, near: await near(m).catch(() => null) });
    } else if (m.type === 'side') {
      queued++;
      const run = queue.then(async () => {
        // After the follow-up questions and anything read ahead, which it doesn't give up on.
        await suggesting;
        await early?.done;
        if (!model) return post({ type: 'side', id: m.id, text: '' });
        await side(m);
      }).finally(() => queued--);
      queue = run.catch(() => {});
      await run.catch(() => post({ type: 'side', id: m.id, text: '' }));
    } else if (m.type === 'prepare') {
      // Only with nothing asked: it is worth having only if it's done before the question comes.
      if (queued || !model) return;
      queued++;
      const run = queue.then(() => prepare(m)).finally(() => queued--);
      queue = run.catch(() => {});
      await run.catch(() => {});
    } else if (m.type === 'private') {
      // Says how it goes itself (`private` messages).
      if (m.on) keepAll().catch(() => {});
    } else if (m.type === 'stop') {
      if (m.id !== undefined) stopIds.add(m.id);
      if (m.id === undefined || m.id === running) {
        stop = true;
        dropSuggest = true;
      }
    } else if (m.type === 'reset') {
      spokenTurns.clear();
      toolTurns.clear();
      dropEarly = true;
      early = null;
      await quiet();
      session?.reset();
    }
  } catch (e) {
    post({ type: 'error', id: m.id, message: e.message ?? String(e) });
  }
};
