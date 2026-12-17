// The chat's model in the browser: Qwen3.5-0.8B (its Gated DeltaNet and gated attention layers; SmolLM2-360M until
// 2026-11-01, whose path went on 2026-11-04) in WebAssembly SIMD
// (guesser-wasm/), read from the file `activation-profiler chat-export` writes (back-end/profiler/src/chat_web.rs), with domain
// packages (LoRA updates, `activation-profiler pack-publish`) added as a conversation needs them. Runs in a page,
// a worker or Node. With `useGpu()`, the model runs with WebGPU instead (chat-gpu.js), from the same file.
//
//   const m = await ChatModel.load('models/….bin', { onProgress: (got, total) => … });
//   const law = m.loadPackage(packJson, packSafetensors);
//   const chat = new ChatSession(m);
//   await chat.reply(['My landlord kept my deposit…'], [{ key: 'law', lora: law, weight: 1 }], { onText });
import { GUESSER_WASM } from '../guesser/guesser-wasm.js';
import { blobView, describeFile, headLength, readFile, Tokenizer } from '../guesser/guesser.js';
import { ChatGpu } from './chat-gpu.js';
import { pieces } from './resume.js';
import { applyDry, dryPenalties, inCode, inCodeBlock } from './dry.js';
import { SPECIALS, TOOLS, TOOL_MARGIN, TOOL_MARK, TOOL_SYSTEM, parseCall, questionOf } from './tools.js';

// A hybrid model's package matrices in guesser-wasm's eight places a layer (`Lora`): an attention layer's seven and its
// output gate; a DeltaNet layer's qkv, z and out in the first three, and gate, up and down as any layer's.
const HYBRID_ATTN = ['q', 'k', 'v', 'o', 'gate', 'up', 'down', 'g'];
const HYBRID_DELTA = ['qkv', 'z', 'out', null, 'gate', 'up', 'down', null];
// The most a reply thinks before it answers (`ChatSession.reply`'s `thinking`): then its thinking is closed for it,
// after the words Qwen suggests for a thinking budget, so it answers from what it has instead of thinking on in the
// answer. 3,072 since 2026-11-03, with the base edited so its thinking ends (docs/chat.md, *Thinking that goes round in
// circles*): it then ends by itself in 81% of replies (median 2,207 tokens), and the judge rates its answers +0.11
// above those at 1,024 (+0.29 above the unedited base's). The unedited base thought past 1,024 tokens on all 39 of the
// comparison's questions, and looped.
export const THINK_TOKENS = 3072;
export const THINK_CLOSE = '\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n';
// Think set to Auto (2026-11-06): what the model is asked, with the question, to say whether it wants thinking through
// (ChatSession.needsThinking). One word, read from the first token's logits.
export const JUDGE_MARGIN = 1;
// What a message wants back, when the page's word lists (documents.js) name no kind of file (2026-11-06; the user:
// "how are we deciding the format the person is asking for", then "lets do 2"): the model's own one-word choice
// (ChatSession.formatOf), as for Think on Auto. The labels and the kinds of file they are.
export const FORMAT_JUDGE = `Decide what the person wants back from their message: an answer in the chat, or a file made for them. Answer with one word:
Chat: an answer, advice, an explanation, ideas, a story, a poem, code, or text to copy such as an email or a message
Word: a document to keep or edit: a letter, CV, report, essay, plan, handout, worksheet, notes
PDF: a finished page to print or send: an invitation, card, flyer, poster, certificate, sign, or anything asked for as a PDF or to print
Slides: a presentation or slide deck
Sheet: a spreadsheet or a table to fill in or work with: a budget, a tracker, a timesheet, a rota
Picture: a drawing, logo, icon or illustration

Examples:
Message: what's the capital of Peru? -> Chat
Message: write me a cover letter for a barista job -> Word
Message: make a poster for our lost cat -> PDF
Message: I need slides about volcanoes for my class -> Slides
Message: help me keep track of my monthly spending -> Sheet
Message: draw a fox -> Picture
Message: write a short poem about rain -> Chat
Message: can you help me write an email to my boss asking for Friday off -> Chat
Message: how do I make pancakes? -> Chat`;
export const FORMAT_LABELS = { Chat: 'chat', Word: 'docx', PDF: 'pdf', Slides: 'pptx', Sheet: 'xlsx', Picture: 'svg' };
// How far a file must lead Chat to be chosen: a file not wanted is worse than one not made (formats.mjs).
export const FORMAT_MARGIN = 1;
// The model choosing the kind of document too (2026-11-07; the user: "are we not asking the model what kind of document
// is best?"): FORMAT_JUDGE's six answers and a form's (forms.js) for each kind of printed piece the page lays out. Each
// label's first token differs from every other's (Poster's is "Post"). Measured beside the lists before it is used
// (scripts/format_judge.mjs --forms).
export const DOC_JUDGE = `Decide what the person wants back from their message: an answer in the chat, or a file made for them, and which kind. Answer with one word:
Chat: an answer, advice, an explanation, ideas, a story, a poem, code, or text to copy such as an email or a message
Word: a document to keep or edit: a report, essay, plan, handout, worksheet, notes, policy
PDF: a designed page to print or send that none of the words below fits: a one-pager, brochure, leaflet, cheat sheet, newsletter
Slides: a presentation or slide deck
Sheet: a spreadsheet or a table to fill in or work with: a budget, a tracker, a timesheet, a rota
Picture: a drawing, logo, icon or illustration
Card: a greeting card: birthday, Christmas, thank you, get well
Invite: an invitation to a wedding, party, gala or event
CV: a CV or resume
Invoice: an invoice or a bill for work
Menu: a menu for a restaurant, cafe or dinner
Recipe: a recipe card
Poster: a poster, flyer or sign
Certificate: a certificate or award
Letter: a letter or cover letter
Trip: a travel itinerary
Meeting: a meeting agenda or an event programme
Plan: a weekly planner, timetable or chore chart
Business: business cards
Article: a magazine article or feature, laid out
Cover: a report's cover and contents page

Examples:
Message: what's the capital of Peru? -> Chat
Message: write me a cover letter for a barista job -> Letter
Message: make a poster for our lost cat -> Poster
Message: I need slides about volcanoes for my class -> Slides
Message: help me keep track of my monthly spending -> Sheet
Message: draw a fox -> Picture
Message: make a birthday card for my dad -> Card
Message: invitations for my 30th birthday party -> Invite
Message: make me a handout on the water cycle -> Word
Message: write a short poem about rain -> Chat
Message: can you help me write an email to my boss asking for Friday off -> Chat
Message: how do I make pancakes? -> Chat`;
// Each label: the kind of file and the form (forms.js) it is laid out as.
export const DOC_LABELS = {
  Chat: ['chat', null], Word: ['docx', null], PDF: ['pdf', null], Slides: ['pptx', null], Sheet: ['xlsx', null], Picture: ['svg', null],
  Card: ['pdf', 'card'], Invite: ['pdf', 'invitation'], CV: ['docx', 'cv'], Invoice: ['pdf', 'invoice'], Menu: ['pdf', 'menu'], Recipe: ['pdf', 'recipe'],
  Poster: ['pdf', 'flyer'], Certificate: ['pdf', 'certificate'], Letter: ['docx', 'letter'], Trip: ['pdf', 'itinerary'], Meeting: ['pdf', 'agenda'],
  Plan: ['pdf', 'planner'], Business: ['pdf', 'businesscard'], Article: ['pdf', 'article'], Cover: ['pdf', 'cover'],
};
export const JUDGE = `Decide whether the question below needs to be thought through step by step before it is answered. Say Yes for maths, calculations, code, puzzles, planning, comparing options, or anything with several steps where a careless answer would go wrong. Say No for greetings, small talk, simple facts, definitions, rewording, or anything a good answer can give straight away. Answer with one word: Yes or No.

Examples:
Question: hi there -> No
Question: who painted the Mona Lisa? -> No
Question: what is 48 * 12 + 7? -> Yes
Question: tell me a joke -> No
Question: write a function that checks whether a number is prime -> Yes
Question: what does 'candid' mean? -> No
Question: plan a week of dinners for two on $60 -> Yes
Question: thanks, that helped -> No
Question: should I take the job with more pay or the one closer to home? -> Yes`;
// Prompt tokens run through the model per call: enough rows to use the 4-row kernels, little scratch memory.
const CHUNK = 64;
const ROWS = 8; // logits rows a model keeps for reuse (copyRow)
const NONE = 0xffffffff;
// The rotary tables are built for MAX_CONTEXT positions (or the model's own limit); each conversation holds up to
// `context` of them, which `setContext` changes, and a device may hold fewer (`limit`: the CPU's memory, the GPU's
// buffers). A conversation's sequence starts with room for FIRST_CAP positions and doubles as it fills, so a long
// context costs memory only once a conversation is long.
export const MAX_CONTEXT = 65536;
export const DEFAULT_CONTEXT = 16384;
export const FIRST_CAP = 2048;
// The module's memory on the CPU (guesser-wasm's --max-memory), shared by the model file and every sequence.
const CPU_MEMORY = 2 ** 32;
// Helper threads the CPU model needs before replies draft with the MTP head (`useMtp`).
const MTP_HELPERS = 3;
// Guesses judged together, and tokens written without guesses when they weren't paying (`reply`): DRAFT_PAUSE after
// the first window that didn't, doubled for each one after it, up to DRAFT_PAUSE_MOST.
export const DRAFT_WINDOW = 12, DRAFT_PAUSE = 8, DRAFT_PAUSE_MOST = 256;

/**
 * How often a reply's guesses must be kept to pay on this device: a drafting step's time over a plain step's, less
 * one, with a tenth to spare, from the device's steps so far (`costs`: each kind's stepCost, ms); before both are
 * known, `fallback`. (Fixed at 0.5 on the GPU until 2026-11-08, when its faster kernels made a plain step 1.92 ms
 * and a drafting one 3.26 on the RTX 4090, and the Radeon in a Ryzen 7950X, where two rows cost twice one, drafted at
 * 71 ms a token against 57 without.)
 */
export function draftNeed(costs, fallback) {
  return costs?.plain > 0 && costs?.draft > 0 ? costs.draft / costs.plain - 1 + 0.1 : fallback;
}

/** A kind of step's time on this device from its last `samples` (ms): their median once there are four, else 0 (not
 *  known), so a step slowed by something else (the first after a drafting one encodes its own commands) doesn't
 *  count. */
export function stepCost(samples) {
  if (!samples || samples.length < 4) return 0;
  const a = [...samples].sort((x, y) => x - y);
  return a.length % 2 ? a[a.length >> 1] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2;
}

/** Tokens to write without guesses after a window of them that didn't pay, `fails` windows in a row before it that
 *  didn't either: the most at once where no guess could pay (`need` 1 or more). */
export function draftPause(need, fails) {
  return need >= 1 ? DRAFT_PAUSE_MOST : Math.min(DRAFT_PAUSE_MOST, DRAFT_PAUSE * 2 ** fails);
}
// States a hybrid model's sequence keeps to go back to (`checkpoint`): where the latest turns began, which is where a
// next turn, follow-up questions or voice mode's reading ahead go back to.
const CHECKPOINTS = 3;

const fromBase64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

function instantiate(source = GUESSER_WASM) {
  const bytes = fromBase64(source);
  if (!WebAssembly.validate(bytes)) throw new Error('this browser lacks WebAssembly SIMD');
  return new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
}

/** Whether this browser's WebAssembly has relaxed SIMD: a module of one function using its i8 dot product, validated.
 *  Where it does, the CPU model is guesser-wasm's relaxed-SIMD build, whose Qwen3.5 products take their inputs at 8
 *  bits (KL 0.0009 on its answers; a third faster on one thread, the same where reading the weights is what limits). */
export const RELAXED_SIMD = (() => {
  try {
    return WebAssembly.validate(Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123, 3, 2, 1, 0, 10, 13, 1, 11, 0, 32, 0, 32, 1, 32, 2, 253, 147, 2, 11]));
  } catch {
    return false;
  }
})();

/** The CPU model's module (base64): threaded or not, with relaxed SIMD where `relaxed`. Only the one used is loaded. */
async function cpuModule(threaded, relaxed = RELAXED_SIMD) {
  if (threaded) return relaxed ? (await import('../guesser/guesser-wasm-mt-rx.js')).GUESSER_WASM_MT_RX : (await import('../guesser/guesser-wasm-mt.js')).GUESSER_WASM_MT;
  return relaxed ? (await import('../guesser/guesser-wasm-rx.js')).GUESSER_WASM_RX : GUESSER_WASM;
}

// Helper threads for the CPU model: one per core beyond two (one runs the model, one is left for the page and voice
// mode), at most three; with many cores, up to seven, leaving four for the page and voice mode (Qwen3.5-0.8B in
// Chromium on 32 cores wrote 40–46 tokens/s with 3, 50–58 with 7, 52–61 with 12). Only where the page is
// cross-origin isolated (shared memory needs it); 0 where not.
export function helpersWanted() {
  const ok = globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined' && typeof Worker !== 'undefined';
  const cores = globalThis.navigator?.hardwareConcurrency ?? 1;
  return ok ? Math.max(0, Math.min(3, cores - 2), Math.min(7, cores - 4)) : 0;
}

/**
 * The CPU model's module: the threaded build (guesser-wasm-mt.js) with `helpers` helper threads (chat-thread.js), each
 * an instance of the same module on one shared memory, which share every matrix product; or, with none, or if that
 * fails, the single-threaded one. Its memory is the shared one (up to 4 GB, the most the build allows).
 */
// The exports that return a pointer, as an unsigned number: the module gives them as i32, so a pointer past 2 GB
// (where the 4B's file reaches in the 4 GB memory) would come back negative, and a typed array can't start there.
const POINTERS = ['alloc', 'input', 'seq_new', 'lora_new', 'forward', 'forward_spec', 'record', 'head_logits'];
function unsigned(exports) {
  const out = Object.assign({}, exports);
  for (const name of POINTERS) if (typeof exports[name] === 'function') out[name] = (...a) => exports[name](...a) >>> 0;
  return out;
}

async function instantiateCpu(helpers = helpersWanted(), relaxed = RELAXED_SIMD) {
  if (helpers > 0) {
    const started = [];
    try {
      const module = await WebAssembly.compile(fromBase64(await cpuModule(true, relaxed)));
      const memory = new WebAssembly.Memory({ initial: 17, maximum: 65536, shared: true });
      const { exports } = await WebAssembly.instantiate(module, { env: { memory } });
      const wasm = Object.assign(unsigned(exports), { memory, helpers });
      const STACK = 1 << 20;
      await Promise.all(Array.from({ length: helpers }, () => {
        const w = new Worker(new URL('./chat-thread.js', import.meta.url), { type: 'module' });
        started.push(w);
        const stack = wasm.alloc(STACK) + STACK;
        return new Promise((resolve, reject) => {
          w.onmessage = ({ data }) => (data === 'ready' ? resolve() : reject(new Error(data)));
          w.onerror = (e) => reject(new Error(e.message || 'a helper thread failed to start'));
          w.postMessage({ module, memory, stack });
        });
      }));
      wasm.set_helpers(helpers);
      wasm.threads = started;
      return wasm;
    } catch (e) {
      started.forEach((w) => w.terminate());
      console.warn(`the chat model runs on one thread: ${e.message ?? e}`);
    }
  }
  return Object.assign(unsigned(instantiate(await cpuModule(false, relaxed))), { helpers: 0 });
}

/**
 * A matrix of the file as guesser-wasm reads it (`init_hybrid`, `init_mtp`): six words, bits (8 or 4), its weights'
 * and scales' addresses, rows, columns, and its scales' table (a 4-bit matrix whose scales are bytes into a table of
 * 256 f32 scales, `name.table`, 2026-11-06; 0 where they are f16).
 */
function matDesc(blobs, name, what) {
  const q = blobs[name], s = blobs[`${name}.scale`];
  // Dictionary codes: `bits` 12, the matrix, and the file's shared dictionaries' strings and lengths.
  if (q?.dtype === 'dq') return [12, q.byteOffset, blobs['dq.syms'].byteOffset, q.shape[0], q.shape[1], blobs['dq.lens'].byteOffset];
  if (!q || !s) throw new Error(`the ${what} file has no ${name}`);
  if (s instanceof Uint16Array) return [4, q.byteOffset, s.byteOffset, q.shape[0], q.shape[1], 0];
  if (s instanceof Uint8Array) {
    const t = blobs[`${name}.table`];
    if (!(t instanceof Float32Array) || t.length !== 256) throw new Error(`${name}'s scales are bytes, but the ${what} file has no table of 256 for them`);
    return [4, q.byteOffset, s.byteOffset, q.shape[0], q.shape[1], t.byteOffset];
  }
  return [8, q.byteOffset, s.byteOffset, s.length, q.length / s.length, 0];
}

/** Whether a file holds matrices as dictionary codes, which the CPU's module multiplies and unpacks for the GPU. */
/** Whether a file of codes has what the GPU needs to multiply them as they are: the norms' weights times the
 *  column steps (`.cq`, written by dict-pack --page with the lanes; a file without is unpacked to int8). */
function codesForGpu(blobs) {
  return Object.keys(blobs).some((n) => n.endsWith('.weight.cq'));
}
function codesOnly(blobs) {
  return !!blobs['dq.syms'];
}

/** One Uint8Array of several. */
function joined(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function fromHalf(h) {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
}

/** The tensors of a safetensors file: { name: { dtype, shape, bytes (Uint8Array) } }. */
function readSafetensors(buffer) {
  const bytes = new Uint8Array(buffer.buffer ?? buffer, buffer.byteOffset ?? 0, buffer.byteLength);
  const len = Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  const out = {};
  for (const [name, t] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    out[name] = { dtype: t.dtype, shape: t.shape, bytes: bytes.slice(8 + len + t.data_offsets[0], 8 + len + t.data_offsets[1]) };
  }
  return out;
}

/** A published package's factor (`Package::save_q4`): 4 bits, two a byte, low nibble first, + 8, f16 scale per 32. */
function factor(t, name) {
  const q = t[name], s = t[`${name}.scale`], shape = t[`${name}.shape`];
  if (!q || !s || !shape) throw new Error(`package has no ${name}`);
  const [rows, cols] = new Uint32Array(shape.bytes.buffer);
  const scales = new Uint16Array(s.bytes.buffer), w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = (((q.bytes[i >> 1] >> ((i & 1) * 4)) & 15) - 8) * fromHalf(scales[i >> 5]);
  return { rows, cols, w };
}

/** A raw tensor of a published package (F32 or F16) as a Float32Array. */
function raw(t, name) {
  const x = t[name];
  if (!x) throw new Error(`package has no ${name}`);
  if (x.dtype === 'F32') return new Float32Array(x.bytes.buffer, x.bytes.byteOffset, x.bytes.byteLength / 4);
  if (x.dtype !== 'F16') throw new Error(`${name} is ${x.dtype}, not F32 or F16`);
  const h = new Uint16Array(x.bytes.buffer, x.bytes.byteOffset, x.bytes.byteLength / 2);
  return Float32Array.from(h, fromHalf);
}

/**
 * A package's fact book (`Package::save_q4`: `facts.{layer}.keys` and `.values` [n, hidden] at f16, `.limits` [n]),
 * or null: each fact's limit raised to the book's threshold where that is higher, as the profiler's `FactBook` runs it.
 */
function factBook(t, info) {
  const f = info.facts;
  if (!f || !f.facts) return null;
  const limits = raw(t, `facts.${f.layer}.limits`).map((l) => Math.max(l, Math.fround(f.threshold)));
  return { layer: f.layer, n: f.facts, keys: raw(t, `facts.${f.layer}.keys`), values: raw(t, `facts.${f.layer}.values`), limits };
}

export class ChatModel {
  /**
   * Downloads the model, calling `onProgress(bytes, total)`: straight into the WebAssembly module's memory, or with
   * `plain` (for the GPU) into an ordinary buffer, which useGpu() uploads and lets go. WebAssembly memory never
   * shrinks, so a model that runs on the GPU would otherwise keep a second copy of itself for good (225 MB; on a
   * phone, whose GPU shares its memory, that and voice mode crashed the tab). `reload()` gives the file again (from
   * the browser's cache) should the CPU be needed after all. With `file` ({ size, read(view, at) }, a model kept by
   * model-file.js) it is read from there in pieces instead, and `onChunk(chunk, at)` sees each piece of a download.
   */
  static async load(url, { onProgress = () => {}, fetchFn = fetch, plain = false, toGpu = false, helpers = helpersWanted(), maxContext, file = null, onChunk = null, mtpBytes = 0 } = {}) {
    if (toGpu) return ChatModel.loadToGpu(url, { onProgress, fetchFn, helpers, maxContext, file, onChunk, mtpBytes });
    // From a kept file (model-file.js): read in pieces where it goes, nothing held twice.
    if (file) {
      const wasm = plain ? null : await instantiateCpu(helpers);
      const read = async (dest) => {
        for (let o = 0; o < file.size; o += 64 << 20) {
          const n = Math.min(64 << 20, file.size - o);
          await file.read(new Uint8Array(dest.buffer ?? dest, (dest.at ?? 0) + o, n), o);
          onProgress(o + n, file.size);
        }
      };
      const reload = async () => {
        const b = new Uint8Array(file.size);
        await read(b.buffer);
        return b;
      };
      if (plain) {
        const b = new ArrayBuffer(file.size);
        await read(b);
        return new ChatModel({ plain: new Uint8Array(b), reload, source: file, helpers, maxContext, mtpBytes });
      }
      const at = wasm.alloc(file.size);
      await read({ at, get buffer() { return wasm.memory.buffer; } });
      return new ChatModel({ wasm, file: at, bytes: file.size, reload, source: file, helpers, maxContext, mtpBytes });
    }
    const res = await fetchFn(url);
    if (!res.ok) throw new Error(`loading ${url}: ${res.status} ${res.statusText}`);
    const total = Number(res.headers.get('content-length')) || 0;
    const wasm = plain ? null : await instantiateCpu(helpers);
    // Where the file goes: the module's memory, or a buffer of its own.
    const room = (n) => (plain ? { buffer: new ArrayBuffer(n), at: 0 } : { at: wasm.alloc(n), get buffer() { return wasm.memory.buffer; } });
    let dest = null, got = 0;
    const chunks = [];
    // With its length known (and nothing compressed), each piece goes where it belongs, so the file is never held
    // twice; otherwise the pieces are kept and copied in at the end.
    const direct = total > 0 && !res.headers.get('content-encoding');
    if (direct) dest = room(total);
    for await (const value of pieces(res)) {
      if (direct && got + value.length <= total) new Uint8Array(dest.buffer, dest.at + got, value.length).set(value);
      else chunks.push(value.slice()); // a piece's buffer is read into again (resume.js)
      // A copy kept as it comes (model-file.js), where asked (a store behind gives back a promise: the download waits).
      await onChunk?.(value, got);
      got += value.length;
      onProgress(got, total || got);
    }
    if (!direct || got !== total) {
      const all = direct ? [new Uint8Array(dest.buffer, dest.at, total).slice(), ...chunks] : chunks;
      dest = room(got);
      let at = 0;
      for (const c of all) {
        new Uint8Array(dest.buffer, dest.at + at, c.length).set(c);
        at += c.length;
      }
    }
    const reload = async () => new Uint8Array(await (await fetchFn(url)).arrayBuffer());
    return plain ? new ChatModel({ plain: new Uint8Array(dest.buffer, 0, got), reload, helpers, maxContext, mtpBytes }) : new ChatModel({ wasm, file: dest.at, bytes: got, reload, helpers, maxContext, mtpBytes });
  }

  /**
   * The model for the GPU, its file written there piece by piece as it comes from the kept file or the network
   * (2026-11-06): never whole in this memory. Loaded into a buffer first and copied, the phones' 2B was its 971 MB
   * twice at once, and the user's iPhone closed the tab (1,984 MB) at "Starting the model". The header comes
   * first, and says where every matrix lies (describeFile); the GPU's buffers are made from that; each piece then
   * goes into them (ChatGpu.write), and the tokenizer's blobs, at the file's end, are kept here. Where the GPU
   * can't take the model (no WebGPU, a buffer it refuses), the pieces go on into the CPU module instead, and
   * `gpuError` says why. A GPU model that must move to the CPU later (dropGpu) reads the kept file, or downloads
   * again (`restream`): nothing of the file is held here for that.
   */
  static async loadToGpu(url, { onProgress = () => {}, fetchFn = fetch, helpers = helpersWanted(), maxContext, file = null, onChunk = null, mtpBytes = 0 } = {}) {
    let total, source;
    if (file) {
      total = file.size;
      source = (async function* () {
        const buf = new Uint8Array(8 << 20);
        for (let at = 0; at < total; at += buf.length) {
          const v = buf.subarray(0, Math.min(buf.length, total - at));
          await file.read(v, at);
          yield v;
        }
      })();
    } else {
      const res = await fetchFn(url);
      if (!res.ok) throw new Error(`loading ${url}: ${res.status} ${res.statusText}`);
      total = Number(res.headers.get('content-length')) || 0;
      // Of unknown length (or compressed on the way): gathered and copied, as before.
      if (!total || res.headers.get('content-encoding')) return ChatModel.load(url, { onProgress, fetchFn: async () => res, plain: true, helpers, maxContext, onChunk, mtpBytes });
      source = pieces(res);
    }
    const it = source[Symbol.asyncIterator]();
    // The header, whole (the first pieces, copied: a piece's buffer is read into again).
    const head = [];
    let headBytes = 0, headLen = null;
    while (headLen === null || headBytes < headLen) {
      const { done, value } = await it.next();
      if (done) throw new Error('the model file ended in its header');
      head.push(value.slice());
      headBytes += value.length;
      if (headLen === null && headBytes >= 8) headLen = headLength(head.length === 1 ? head[0] : joined(head));
    }
    const { meta, blobs } = describeFile(joined(head).subarray(0, headLen));
    const maxCtx = Math.min(maxContext ?? meta.config.max_position_embeddings, MAX_CONTEXT);
    // Where the pieces go: the GPU, or the CPU module if the GPU won't have the model.
    let gpu = null, gpuError = null, wasm = null, fileAt = 0;
    // (A file of dictionary codes goes to the CPU's module, which unpacks it for the GPU: useGpu.)
    const codes = codesOnly(blobs) && !codesForGpu(blobs);
    try {
      if (codes) throw new Error('codes');
      gpu = await ChatGpu.create(null, 0, total, meta, blobs, maxCtx, mtpBytes);
    } catch (e) {
      gpuError = codes ? null : e.message ?? String(e);
      wasm = await instantiateCpu(helpers);
      fileAt = wasm.alloc(total);
    }
    const sink = gpu ? (at, v) => gpu.write(at, v) : (at, v) => new Uint8Array(wasm.memory.buffer, fileAt + at, v.length).set(v);
    // The tokenizer's blobs (the file's last) are kept here, for encoding and decoding.
    const kept = Object.entries(blobs).filter(([k]) => k.startsWith('tok.'));
    const tailFrom = kept.length ? Math.min(...kept.map(([, b]) => b.byteOffset)) : total;
    const tail = new Uint8Array(total - tailFrom);
    let got = 0, at = 0, carry = new Uint8Array(0);
    const feed = async (v) => {
      await onChunk?.(v, got); // (a store behind gives back a promise: the download waits)
      const lo = Math.max(got, tailFrom), hi = Math.min(got + v.length, total);
      if (lo < hi) tail.set(v.subarray(lo - got, hi - got), lo - tailFrom);
      got += v.length;
      // The GPU takes whole words: what is left over waits for the next piece.
      let data = v;
      if (carry.length) {
        data = new Uint8Array(carry.length + v.length);
        data.set(carry);
        data.set(v, carry.length);
      }
      const end = got === total ? data.length : data.length - (data.length % 4);
      if (end) sink(at, data.subarray(0, end));
      at += end;
      carry = data.slice(end);
      onProgress(got, total);
    };
    try {
      for (const h of head) await feed(h);
      for (;;) {
        const { done, value } = await it.next();
        if (done) break;
        await feed(value);
      }
      if (got !== total) throw new Error(`the model file ended at ${got} of ${total} bytes`);
    } catch (e) {
      gpu?.destroy();
      throw e;
    }
    for (const [k, b] of kept) blobs[k] = blobView(b, tail.buffer, b.byteOffset - tailFrom);
    const restream = file ? null : async function* () { yield* pieces(await fetchFn(url)); };
    const src = { bytes: total, maxContext, mtpBytes, helpers, described: { meta, blobs }, source: file, restream, progress: onProgress };
    // (The whole file on the GPU: which products it uses.)
    if (gpu) await gpu.tune();
    const m = new ChatModel(gpu ? { ...src, gpu } : { ...src, wasm, file: fileAt });
    m.gpuError = gpuError;
    if (gpu) m.setContext(m.context);
    return m;
  }

  /** From the file's bytes (Node, tests); `plain` as in load(). */
  static fromBytes(bytes, { plain = false, maxContext, mtpBytes = 0 } = {}) {
    const b = new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength);
    if (plain) return new ChatModel({ plain: b.slice(), reload: async () => b.slice(), maxContext, mtpBytes });
    return ChatModel.inModule(instantiate(), b, { maxContext });
  }

  /** fromBytes on one thread with the module a page would use (`relaxed`: the relaxed-SIMD build, where the
   *  browser or Node has it), as the self-test checks it. */
  static async fromBytesCpu(bytes, { relaxed = RELAXED_SIMD, maxContext } = {}) {
    const b = new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength);
    return ChatModel.inModule(unsigned(instantiate(await cpuModule(false, relaxed))), b, { maxContext });
  }

  static inModule(wasm, b, { maxContext }) {
    const file = wasm.alloc(b.byteLength);
    new Uint8Array(wasm.memory.buffer, file, b.byteLength).set(b);
    return new ChatModel({ wasm, file, bytes: b.byteLength, maxContext });
  }

  /** `src`: { wasm, file, bytes } (the file in the module's memory), or { plain } (a Uint8Array of it); `reload`;
   *  `maxContext`, the positions the model reads if more than its file says (base.json's `context`). */
  constructor(src) {
    this.wasm = src.wasm ?? null;
    this.file = src.file ?? 0;
    this.plain = src.plain ?? null;
    this.fileBytes = src.bytes ?? src.plain.byteLength;
    this.reload = src.reload ?? null;
    // The kept file it came from ({ size, read(view, at) }, model-file.js), if there is one: the CPU model is read
    // from there in place.
    this.source = src.source ?? null;
    this.helpers = src.helpers ?? 0;
    // Room the GPU keeps for the MTP head's file (base.json's mtpBytes), which comes after the model is ready.
    this.mtpReserve = src.mtpBytes ?? 0;
    // Whether the CPU model's 4-bit products take their inputs at 8 bits (guesser-wasm's relaxed-SIMD build, for a
    // hybrid model; `hybrid` is known once the file is read, below).
    this.relaxedModule = !!this.wasm?.relaxed?.();
    // Made on the GPU already (loadToGpu), its file described (describeFile) and never in this memory.
    this.gpu = src.gpu ?? null;
    this.gpuContext = this.gpu?.context ?? null;
    this.described = src.described ?? null;
    this.restream = src.restream ?? null;
    this.progress = src.progress ?? null; // told of a download again (useCpu's restream), as of the first
    // Views of the module's memory last only until it grows: take addresses, and copy what is kept.
    const { meta, blobs } = this.read();
    const c = meta.config;
    this.meta = meta;
    this.config = c;
    this.chat = meta.chat;
    this.vocab = c.vocab_size;
    this.layers = c.num_hidden_layers;
    // The model's own limit, or the page's (`context`, set below once the memory each position takes is known). A
    // file can say less than its model reads (Qwen3.5's was exported for 4,096 positions: chat-export's --context),
    // and a new file would mean downloading it again, so base.json's `context` may say more (`src.maxContext`).
    this.maxContext = Math.min(src.maxContext ?? c.max_position_embeddings, MAX_CONTEXT);
    const copy = (name) => {
      const b = blobs[name].slice();
      b.shape = blobs[name].shape;
      return b;
    };
    this.tokenizer = new Tokenizer({ 'tok.byte_ids': copy('tok.byte_ids'), 'tok.merges': copy('tok.merges'), 'tok.teacher_ids': copy('tok.teacher_ids') }, this.vocab, meta.tokenizer);
    this.bytes = copy('tok.bytes');
    this.ends = copy('tok.bytes_ends');
    const hd = c.head_dim ?? c.hidden_size / c.num_attention_heads;
    this.desc = { h: c.hidden_size, inter: c.intermediate_size, kv: (c.num_key_value_heads ?? c.num_attention_heads) * hd, q: c.num_attention_heads * hd };
    // Qwen3.5: attention and Gated DeltaNet layers (guesser-wasm's `Hybrid`, chat-gpu.js's hybridLayers). Its DeltaNet layers
    // keep a state as of a sequence's last position instead of keys and values for each, so going back means
    // loading a state saved earlier (`rewind`, `checkpoint`). Packages made for it (`pack-train --model` on the
    // page's weights) update its own matrices (`packMatrices`). Whether the published packages are for this model is
    // base.json's to say (`packages: false` where they aren't).
    this.hybrid = !!c.layer_types;
    // Whether the 4-bit products take their inputs at 8 bits: the CPU's relaxed-SIMD build, or a GPU with WGSL's dot
    // product for them (ChatGpu's q8Kernels).
    this.codes = codesOnly(blobs);
    this.inputs8 = this.gpu ? !!this.gpu.inputs8 : this.relaxedModule && this.hybrid && !this.codes;
    if (!this.hybrid) throw new Error("the chat runs Qwen3.5's hybrid model only (SmolLM2's path went on 2026-11-04)");
    // Keys and values a sequence keeps per position on the CPU: 12 KB for Qwen3.5-0.8B (halves; its 18 DeltaNet
    // layers keep none). They share the module's 4 GB with the model: a conversation may take
    // what is left beside the file and 512 MB of scratch, with room for a sequence growing (its old values alive
    // next to its new keys: 1.25 times the new size), in steps of 1,024 positions.
    const runs = c.layer_types.filter((t) => t === 'full_attention').length;
    this.posBytes = 2 * runs * this.desc.kv * 2;
    this.cpuContext = Math.max(1024, Math.floor((CPU_MEMORY - this.fileBytes - 2 ** 29) / (1.25 * this.posBytes) / 1024) * 1024);
    this.context = Math.min(this.limit, DEFAULT_CONTEXT);
    // A system prompt instead of the file's (`setSystem`; base.json's `system`).
    this.system = this.chat.system ?? null;
    if (this.wasm) this.initCpu();
  }

  /** readFile's views of the model file, wherever it is. */
  read() {
    if (this.wasm) return readFile(this.wasm.memory.buffer, this.file);
    if (this.plain) return readFile(this.plain.buffer, this.plain.byteOffset);
    return this.described;
  }

  /** Sets the CPU model up from the file in the module's memory. */
  initCpu() {
    const c = this.config;
    const { blobs } = this.read();
    const vec = (name) => {
      if (!blobs[name]) throw new Error(`the model file has no ${name}`);
      return blobs[name].byteOffset;
    };
    const mat = (name) => matDesc(blobs, name, 'model');
    const f32 = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];
    if (this.hybrid) {
      // As guesser-wasm's `init_hybrid` reads it.
      const desc = [c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.intermediate_size, this.vocab, this.layers, c.rotary_dim, this.maxContext, f32(c.rms_norm_eps), f32(c.rope_theta)];
      desc.push(vec('model.norm.weight'), ...mat('model.embed_tokens.weight'), ...mat('model.embed_tokens.weight'));
      desc.push(c.linear_num_heads, c.linear_key_head_dim, c.linear_value_head_dim, c.linear_conv_kernel_dim, c.linear_num_key_heads ?? c.linear_num_heads);
      for (let l = 0; l < this.layers; l++) {
        const p = `model.layers.${l}.`, attn = c.layer_types[l] === 'full_attention';
        desc.push(attn ? 0 : 1, vec(`${p}input_layernorm.weight`), vec(`${p}post_attention_layernorm.weight`));
        for (const m of ['gate_proj', 'up_proj', 'down_proj']) desc.push(...mat(`${p}mlp.${m}.weight`));
        if (attn) {
          for (const m of ['q_proj', 'gate_proj', 'k_proj', 'v_proj', 'o_proj']) desc.push(...mat(`${p}self_attn.${m}.weight`));
          desc.push(vec(`${p}self_attn.q_norm.weight`), vec(`${p}self_attn.k_norm.weight`), 0, 0);
        } else {
          for (const m of ['qkv_proj', 'z_proj', 'in_b', 'in_a', 'out_proj']) desc.push(...mat(`${p}linear_attn.${m}.weight`));
          for (const v of ['conv1d.weight', 'dt_bias', 'neg_a', 'norm.weight']) desc.push(vec(`${p}linear_attn.${v}`));
        }
      }
      this.put(Uint32Array.from(desc));
      this.wasm.init_hybrid();
    }
  }

  /** The CPU model, made now if the model was loaded for the GPU (from the file still held, or reload()). */
  async useCpu() {
    if (this.wasm) return;
    const wasm = await instantiateCpu(this.helpers);
    if (this.source) {
      // Straight from the kept file into the module's memory (the GPU's copy let go first), never held twice.
      this.plain = null;
      const n = this.source.size, file = wasm.alloc(n);
      for (let o = 0; o < n; o += 64 << 20) await this.source.read(new Uint8Array(wasm.memory.buffer, file + o, Math.min(64 << 20, n - o)), o);
      Object.assign(this, { wasm, file, fileBytes: n });
    } else if (this.restream) {
      // Downloaded again, straight into the module's memory (a GPU model whose file was never here, loadToGpu).
      const n = this.fileBytes, file = wasm.alloc(n);
      let at = 0;
      for await (const v of this.restream()) {
        if (at + v.length > n) throw new Error('the model file downloaded again is longer than it was');
        new Uint8Array(wasm.memory.buffer, file + at, v.length).set(v);
        at += v.length;
        this.progress?.(at, n);
      }
      if (at !== n) throw new Error(`the model file downloaded again ended at ${at} of ${n} bytes`);
      Object.assign(this, { wasm, file, fileBytes: n });
    } else {
      const b = this.plain ?? (await this.reload());
      const file = wasm.alloc(b.byteLength);
      new Uint8Array(wasm.memory.buffer, file, b.byteLength).set(b);
      Object.assign(this, { wasm, file, fileBytes: b.byteLength, plain: null });
    }
    this.relaxedModule = !!wasm.relaxed?.();
    this.inputs8 = this.relaxedModule && this.hybrid && !this.codes;
    this.mtp = null;
    this.initCpu();
    if (this.mtpLoad) await this.useMtp(this.mtpLoad);
  }

  /** Moves the model to the GPU (WebGPU): sequences and packages made after this run there. Throws where it can't.
   *  A model loaded `plain` lets go of its file once it is on the GPU. */
  async useGpu() {
    if (this.gpu) return;
    const { meta, blobs } = this.read();
    if (codesOnly(blobs) && !codesForGpu(blobs)) {
      // (The CPU's module unpacks the codes.)
      if (!this.wasm) await this.useCpu();
      const u = this.unpacked();
      this.gpu = await ChatGpu.create({ buffer: u.buffer }, 0, u.buffer.byteLength, meta, u.blobs, this.maxContext, this.mtpReserve);
      // (No 4-bit matrices: nothing for the 8-bit-input kernels.)
      this.gpu.q8 = this.gpu.inputs8 = false;
    } else {
      const [memory, file] = this.wasm ? [this.wasm.memory, this.file] : [{ buffer: this.plain.buffer }, this.plain.byteOffset];
      this.gpu = await ChatGpu.create(memory, file, this.fileBytes, meta, blobs, this.maxContext, this.mtpReserve);
    }
    await this.gpu.tune();
    this.inputs8 = !!this.gpu.inputs8;
    this.mtp = null;
    if (this.mtpLoad) await this.useMtp(this.mtpLoad);
    this.gpuContext = this.gpu.context;
    this.plain = null;
    this.setContext(this.context);
  }

  /**
   * A file of dictionary codes as the GPU takes it: every blob but the codes and the tokenizer, then each coded
   * matrix as int8 with its row steps as its scales (the GPU's int8 matrices), and the column steps where the
   * kernels apply them: folded into the norm's weights for matrices that read a norm (`.cq`), into the up
   * matrix's scales for the down matrix (whose input is up's output times the gate), and by themselves (`.col`)
   * for the two whose input comes from attention or a DeltaNet's memory. Returns { buffer, blobs }.
   */
  unpacked() {
    const w = this.wasm, c = this.config;
    const all = Object.entries(this.read().blobs).map(([name, b]) => ({ name, at: b.byteOffset, bytes: b.byteLength, shape: b.shape, type: b.constructor, coded: b.dtype === 'dq' }));
    const by = Object.fromEntries(all.map((b) => [b.name, b]));
    const u32 = (at, i) => new Uint32Array(w.memory.buffer, at, 16)[i];
    const steps = (m, i) => new Float32Array(w.memory.buffer, m.at + u32(m.at, i), i === 12 ? m.shape[0] : m.shape[1]).slice();
    const times = (a, b) => a.map((v, i) => v * b[i]);
    const f32 = (name) => new Float32Array(w.memory.buffer, by[name].at, by[name].bytes / 4).slice();
    const made = [];
    const add = (name, type, shape, fill, bytes) => made.push({ name, type, shape, fill, bytes });
    for (let l = 0; l < this.layers; l++) {
      const p = `model.layers.${l}.`, attn = c.layer_types[l] === 'full_attention';
      const m = (name) => by[`${p}${name}.weight`];
      const [first, out] = attn ? [m('self_attn.q_proj'), m('self_attn.o_proj')] : [m('linear_attn.qkv_proj'), m('linear_attn.out_proj')];
      const vec = (name, v) => add(name, Float32Array, [v.length], (dst) => new Float32Array(dst.buffer, dst.byteOffset, v.length).set(v), 4 * v.length);
      if (first.coded) vec(`${p}input_layernorm.weight.cq`, times(f32(`${p}input_layernorm.weight`), steps(first, 13)));
      if (m('mlp.gate_proj').coded) vec(`${p}post_attention_layernorm.weight.cq`, times(f32(`${p}post_attention_layernorm.weight`), steps(m('mlp.gate_proj'), 13)));
      if (out.coded) vec(`${out.name}.col`, steps(out, 13));
      const down = m('mlp.down_proj');
      for (const b of all.filter((b) => b.coded && b.name.startsWith(p))) {
        const [n, d] = b.shape;
        add(b.name, Int8Array, b.shape, (dst) => {
          new Uint32Array(w.memory.buffer, w.input(6), 6).set([12, b.at, by['dq.syms'].at, n, d, by['dq.lens'].at]);
          if (w.dq_unpack(scratch)) throw new Error(`${b.name} has integers beyond int8, which the GPU can't hold`);
          dst.set(new Uint8Array(w.memory.buffer, scratch, n * d));
        }, n * d);
        const rows = b === m('mlp.up_proj') && down.coded ? times(steps(b, 12), steps(down, 13)) : steps(b, 12);
        if (b === down && !m('mlp.up_proj').coded) throw new Error(`${b.name} is held as codes, but the matrix before it is not`);
        vec(`${b.name}.scale`, rows);
      }
    }
    const kept = all.filter((b) => !b.coded && !b.name.startsWith('dq.') && !b.name.startsWith('tok.')).sort((a, b) => a.at - b.at);
    const scratch = w.alloc(Math.max(...all.filter((b) => b.coded).map((b) => b.shape[0] * b.shape[1])));
    let size = 0;
    const place = (b) => {
      b.to = size;
      size = Math.ceil((size + b.bytes) / 8) * 8;
    };
    kept.forEach(place);
    made.forEach(place);
    const buffer = new ArrayBuffer(size), blobs = {};
    for (const b of kept) {
      new Uint8Array(buffer, b.to, b.bytes).set(new Uint8Array(w.memory.buffer, b.at, b.bytes));
      blobs[b.name] = Object.assign(new b.type(buffer, b.to, b.bytes / b.type.BYTES_PER_ELEMENT), { shape: b.shape });
    }
    for (const b of made) {
      b.fill(new Uint8Array(buffer, b.to, b.bytes));
      blobs[b.name] = Object.assign(new b.type(buffer, b.to, b.bytes / b.type.BYTES_PER_ELEMENT), { shape: b.shape });
    }
    return { buffer, blobs };
  }

  /** The positions each conversation holds from now on (up to `maxContext`): sequences made before keep theirs, so
   *  close the session first. Returns the size taken. */
  setContext(n) {
    this.context = Math.max(64, Math.min(this.limit, Math.floor(n)));
    if (this.gpu) this.gpu.window = this.context;
    return this.context;
  }

  /** Back to the CPU (made now if the model was loaded for the GPU). Sequences and packages made on the GPU can't be
   *  used after: free the sequences first. */
  async dropGpu() {
    this.gpu?.destroy();
    this.gpu = null;
    this.gpuContext = null;
    await this.useCpu();
    this.inputs8 = !!this.relaxedModule && this.hybrid && !this.codes;
  }

  /** The bytes held now: `cpu` in the page (the module's memory, which only grows), `gpu` in the GPU's buffers. */
  memory() {
    return { cpu: (this.wasm?.memory.buffer.byteLength ?? 0) + (this.plain?.byteLength ?? 0), gpu: this.gpu?.held ?? 0 };
  }

  /** The most positions a conversation can hold on the device in use. */
  get limit() {
    return Math.min(this.maxContext, this.gpu ? this.gpuContext : this.cpuContext);
  }

  put(words) {
    const p = this.wasm.input(words.length);
    new words.constructor(this.wasm.memory.buffer, p, words.length).set(words);
  }

  encode(text) {
    return this.tokenizer.teacherIds(text);
  }

  /** Whether the model can think before it answers (Qwen's <think> blocks). */
  get thinks() {
    return !!this.chat.think;
  }

  /** The system prompt from now on (null: none, or the file's own when `undefined`). */
  setSystem(text) {
    this.system = text === undefined ? (this.chat.system ?? null) : text || null;
  }

  /** The tokens tools are called with (tools.js), where the file has them: Qwen3.5's special tokens, kept at the end
   *  of every vocabulary chat-export cuts and in the original's order there (<|im_start|> 23 before <think>,
   *  <tool_call> 10 before it, <tool_response> 2), so found from the ones the file names. Null where they aren't. */
  get toolIds() {
    if (this._toolIds === undefined) {
      const { im_start, im_end, think } = this.chat, t = think?.[0];
      const ok = t != null && im_start === t - 23 && im_end === t - 22 && think[1] === t + 1;
      this._toolIds = ok ? { call: t - 10, callEnd: t - 9, response: t - 2, responseEnd: t - 1 } : null;
    }
    return this._toolIds;
  }

  /** `text` with tools.js's SPECIALS as their tokens and the rest as text (for the page's own words only: the tools'
   *  system prompt and a tool call's turns; never the user's). */
  encodeSpecial(text) {
    const tid = this.toolIds, { im_start, im_end, think } = this.chat;
    const ids = new Map([[SPECIALS[0], im_start], [SPECIALS[1], im_end], [SPECIALS[2], think[0]], [SPECIALS[3], think[1]],
      [SPECIALS[4], tid.call], [SPECIALS[5], tid.callEnd], [SPECIALS[6], tid.response], [SPECIALS[7], tid.responseEnd]]);
    this._specialRe ??= new RegExp(`(${SPECIALS.map((x) => x.replace(/[|]/g, '\\|')).join('|')})`);
    const out = [];
    for (const part of text.split(this._specialRe)) if (part) out.push(...(ids.has(part) ? [ids.get(part)] : this.encode(part)));
    return out;
  }

  /** The conversation (user and assistant turns alternating, user first) as the chat template writes it, ready
   *  for the assistant's reply: the tokens `pack::chat_prompt` gives. With `thinking` (a model that `thinks`), the
   *  reply starts by thinking: its <think> is left open, as Qwen's template does with thinking on. A conversation in
   *  which a tool was called (a user turn with tools.js's withTool) is read with the tools listed in the system prompt
   *  before any other (`tools` lists them anyway), as Qwen's template writes it with tools; `system` in place of the
   *  model's own. */
  prompt(chat, { thinking = false, tools = false, system = this.system } = {}) {
    const { im_start: s, im_end: e, think } = this.chat;
    tools = !!this.toolIds && (tools || chat.some((t, i) => i % 2 === 0 && String(t).includes(TOOL_MARK)));
    if (tools) system = system ? `${TOOL_SYSTEM}\n\n${system}` : TOOL_SYSTEM;
    const ids = system ? [s, ...(tools ? this.encodeSpecial(`system\n${system}`) : this.encode(`system\n${system}`)), e, ...this.encode('\n')] : [];
    // Qwen's replies (`think`: its <think> and </think>) start after an empty thinking block, in earlier turns too
    // (pack::Template's reply_start).
    const reply = (t) => (think ? [s, ...this.encode('assistant\n'), think[0], ...this.encode('\n\n'), think[1], ...this.encode(`\n\n${t}`)] : [s, ...this.encode(`assistant\n${t}`)]);
    // A question and the tool calls made for it: the question as text, the calls and their results in the
    // template's tokens.
    const user = (t) => {
      const at = tools ? t.indexOf(TOOL_MARK) : -1;
      return at < 0 ? [s, ...this.encode(`user\n${t}`)] : [s, ...this.encode(`user\n${t.slice(0, at)}`), ...this.encodeSpecial(t.slice(at + TOOL_MARK.length))];
    };
    chat.forEach((t, i) => ids.push(...(i % 2 ? reply(t) : user(String(t))), e, ...this.encode('\n')));
    ids.push(...(thinking && think ? [s, ...this.encode('assistant\n'), think[0], ...this.encode('\n')] : reply('')));
    return ids;
  }

  /** The text of `ids` (special tokens left out). */
  decode(ids) {
    const parts = ids.map((t) => this.bytes.subarray(t ? this.ends[t - 1] : 0, this.ends[t]));
    const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) {
      all.set(p, at);
      at += p.length;
    }
    return new TextDecoder().decode(all);
  }

  /** Whether each token ends a run for the repetition guard (dry.js): a line break, colon, quote or asterisk in it. */
  get breakers() {
    if (!this._breakers) {
      const b = new Uint8Array(this.vocab), stops = new Set([0x0a, 0x3a, 0x22, 0x2a]);
      for (let t = 0; t < this.vocab; t++) {
        for (let i = t ? this.ends[t - 1] : 0; i < this.ends[t]; i++) if (stops.has(this.bytes[i])) b[t] = 1;
      }
      this._breakers = b;
    }
    return this._breakers;
  }

  /** A sequence that may hold up to `max` positions: room for FIRST_CAP of them to start with (`grow`). */
  newSeq(max = this.context) {
    const cap = Math.min(max, FIRST_CAP);
    if (this.gpu) return { gpu: this.gpu.newSeq(cap), len: 0, cap, max, lora: null, saved: [] };
    return { ptr: this.wasm.seq_new(cap), len: 0, cap, max, lora: null, saved: [] };
  }

  /** Room for `need` positions in `s`: twice what it had, or `need` if more, up to the `max` it was made for. */
  grow(s, need) {
    if (need > s.max) throw new Error(`more than ${s.max} positions`);
    const cap = Math.min(s.max, Math.max(need, 2 * s.cap));
    if (s.gpu) this.gpu.growSeq(s.gpu, cap, s.len);
    else this.wasm.seq_grow(s.ptr, cap, s.len);
    s.cap = cap;
  }

  /**
   * Takes `s` back to position `n` (at most its length) and returns the position it is at: `n`, or for a hybrid
   * model the latest saved state at or before `n` (`checkpoint`; position 0 needs none), from which the caller
   * runs the tokens up to `n` again. States saved after it go, since their keys and values will be written over.
   */
  rewind(s, n) {
    n = Math.min(n, s.len);
    if (!this.hybrid || n === s.len) return (s.len = n);
    s.saved = s.saved.filter((x) => x.at <= n);
    const best = s.saved.reduce((b, x) => (!b || x.at > b.at ? x : b), null);
    if (s.gpu) {
      if (best) this.gpu.loadState(s.gpu, best.slot);
      else this.gpu.clearState(s.gpu);
    } else if (best) this.wasm.seq_load(s.ptr, best.slot);
    else this.wasm.seq_clear(s.ptr);
    return (s.len = best ? best.at : 0);
  }

  /** For a hybrid model, saves `s`'s DeltaNet state at its position so `rewind` can come back to it. At most
   *  CHECKPOINTS are kept (each about 20 MB for Qwen3.5-0.8B): when full, the one closest before another goes, so
   *  voice mode's many states while a question is said don't push out the one where the turn began. */
  checkpoint(s) {
    if (!this.hybrid || s.len === 0 || s.saved.some((x) => x.at === s.len)) return;
    let slot;
    if (s.saved.length >= CHECKPOINTS) {
      const at = [...s.saved.map((x) => x.at), s.len].sort((a, b) => a - b);
      const gap = (x) => at[at.indexOf(x.at) + 1] - x.at;
      const drop = s.saved.reduce((b, x) => (gap(x) < gap(b) ? x : b));
      slot = drop.slot;
      s.saved = s.saved.filter((x) => x !== drop);
    } else {
      const used = new Set(s.saved.map((x) => x.slot));
      for (slot = 0; used.has(slot); slot++);
    }
    if (s.gpu) this.gpu.saveState(s.gpu, slot);
    else this.wasm.seq_save(s.ptr, slot);
    s.saved.push({ at: s.len, slot });
  }

  freeSeq(s) {
    if (s.gpu) this.gpu.freeSeq(s.gpu);
    else this.wasm.seq_free(s.ptr);
    s.ptr = 0;
  }

  setLora(s, lora) {
    if (s.gpu) s.gpu.lora = lora ? lora.gpu : null;
    else this.wasm.seq_set_lora(s.ptr, lora ? lora.ptr : 0);
    s.lora = lora;
  }

  /**
   * Drafting with Qwen3.5's MTP head where it pays: on the CPU with at least MTP_HELPERS helper threads (a second row
   * in a step costs 1.16 times one row with seven, 1.28 with three; with one, drafting gained nothing). `load()` gives
   * the head's file (`scripts/mtp_export.py`) and is asked only then, and again should the CPU model be made anew.
   */
  async useMtp(load) {
    this.mtpLoad = load;
    if (this.mtp) return true;
    if (this.gpu || (this.wasm && this.hybrid && this.helpers >= MTP_HELPERS)) this.loadMtp(await load());
    return !!this.mtp;
  }

  /** The MTP head from its file's bytes, for the CPU model, which then drafts the token after next in replies
   *  (`ChatSession.reply`; docs/chat.md, *Drafting the token after next*). */
  loadMtp(bytes) {
    if (this.gpu) {
      if (!this.gpu.loadMtp(bytes)) return false;
      this.mtp = { tokens: this.gpu.mtp.tokens };
      return true;
    }
    if (!this.wasm || !this.hybrid || !this.wasm.init_mtp) return false;
    const at = this.wasm.alloc(bytes.byteLength);
    new Uint8Array(this.wasm.memory.buffer, at, bytes.byteLength).set(bytes);
    const { meta, blobs } = readFile(this.wasm.memory.buffer, at);
    if (meta.kind !== 'mtp') throw new Error('not an MTP head file');
    const vec = (name) => {
      if (!blobs[name]) throw new Error(`the MTP file has no ${name}`);
      return blobs[name].byteOffset;
    };
    const mat = (name) => matDesc(blobs, name, 'MTP');
    const p = 'mtp.';
    // As guesser-wasm's `init_mtp` reads it.
    const desc = [...mat(`${p}fc.weight`)];
    for (const v of ['pre_fc_norm_embedding', 'pre_fc_norm_hidden', 'norm', 'input_layernorm', 'post_attention_layernorm']) desc.push(vec(`${p}${v}.weight`));
    for (const m of ['q_proj', 'gate_proj', 'k_proj', 'v_proj', 'o_proj']) desc.push(...mat(`${p}self_attn.${m}.weight`));
    desc.push(vec(`${p}self_attn.q_norm.weight`), vec(`${p}self_attn.k_norm.weight`));
    for (const m of ['gate_proj', 'up_proj', 'down_proj']) desc.push(...mat(`${p}mlp.${m}.weight`));
    desc.push(...mat(`${p}draft_head.weight`), vec(`${p}draft_ids`));
    this.put(Uint32Array.from(desc));
    this.wasm.init_mtp();
    this.mtp = { tokens: meta.draft_tokens };
    return true;
  }

  /** The MTP head starts afresh on `s` (a reply). */
  mtpBegin(s) {
    if (s.gpu) s.gpu.mtpN = 0;
    else this.wasm.mtp_begin(s.ptr);
  }

  /**
   * A speculative step: the head drafts from `pairs` ([position, the token after it], positions the last forward
   * ran) the token after `t`, and `t` and the draft (or `explicit`, the next closing word) run as two rows, the
   * draft's DeltaNet updates held back for `accept` or `reject`. Resolves to { logits: [t's row's, the draft's],
   * d: the draft }.
   */
  async stepDraft(s, t, pairs, explicit = null, reuse = false) {
    if (s.len + 2 > s.cap) this.grow(s, s.len + 2);
    if (s.gpu) {
      const g = s.gpu;
      g.len = s.len;
      const idx = pairs.map(([pos, tok]) => [g.hidPos.indexOf(pos), tok]);
      if (idx.some(([i]) => i < 0)) throw new Error('no hidden state kept for that position');
      const r = await this.gpu.forward(g, [t, explicit ?? NONE], { sparse: true, draft: { pairs: idx, explicit } });
      s.len += 2;
      return { logits: r.logits, d: explicit ?? r.guess };
    }
    const guess = this.draft(s, pairs.flat());
    const d = explicit ?? guess;
    return { logits: this.forwardSpec(s, [t, d], reuse), d };
  }

  /** The MTP head's guess at the token after next: `rows` [position, the token after it, ...], positions the last
   *  forward of `s` ran (the head's rows since `mtpBegin` that it hasn't had). */
  draft(s, rows) {
    this.put(Uint32Array.from(rows));
    return this.wasm.mtp_draft(s.ptr, rows.length / 2);
  }

  /** Runs `tokens` on `s` as `forward` does, the last a draft whose DeltaNet updates wait for `accept` or `reject`;
   *  returns each row's logits. */
  forwardSpec(s, tokens, reuse = false) {
    if (s.len + tokens.length > s.cap) this.grow(s, s.len + tokens.length);
    const n = tokens.length, args = new Uint32Array(7 * n);
    tokens.forEach((t, r) => args.set([t, s.ptr, 0, 0, 0, s.len + r], 6 * r));
    for (let r = 0; r < n; r++) args[6 * n + r] = r;
    this.put(args);
    const at = this.wasm.forward_spec(n);
    s.len += n;
    return Array.from({ length: n }, (_, r) => this.copyRow(at + 4 * r * this.vocab, reuse));
  }

  /** The logits at `at` in the module's memory as a copy: a fresh one, or with `reuse` one of ROWS rows the model
   *  keeps for the purpose, good until ROWS rows later (a reply's loop takes a step's rows and is done with them
   *  before the next: fresh rows of 141K floats a step, with the probabilities sampled from, were half a gigabyte
   *  WebKit hadn't freed by the end of a 247-token reply of the 2B, 2026-11-05). */
  copyRow(at, reuse) {
    const v = new Float32Array(this.wasm.memory.buffer, at, this.vocab);
    if (!reuse) return v.slice();
    this.rows ??= [];
    this.rowAt = ((this.rowAt ?? -1) + 1) % ROWS;
    const r = (this.rows[this.rowAt] ??= new Float32Array(this.vocab));
    r.set(v);
    return r;
  }

  /** The draft was right: its updates are made (on the GPU with the next step). */
  accept(s) {
    if (!s.gpu) this.wasm.seq_commit(s.ptr);
  }

  /** The draft was wrong: the sequence goes on from the token before it. */
  reject(s) {
    if (s.gpu) this.gpu.discard(s.gpu);
    else this.wasm.seq_discard(s.ptr);
    s.len -= 1;
  }

  /** Runs `tokens` on `s` from its position `s.len`; returns the logits after the last (a copy), or on the GPU a
   *  promise of them. */
  forward(s, tokens, { sparse = false, reuse = false } = {}) {
    if (s.len + tokens.length > s.cap) this.grow(s, s.len + tokens.length);
    if (s.gpu) return this.forwardGpu(s, tokens, sparse);
    let logits = null;
    for (let i = 0; i < tokens.length; i += CHUNK) {
      const part = tokens.slice(i, i + CHUNK), last = i + CHUNK >= tokens.length;
      const args = new Uint32Array(6 * part.length + (last ? 1 : 0));
      part.forEach((t, r) => args.set([t, s.ptr, 0, 0, 0, s.len + r], 6 * r));
      if (last) args[6 * part.length] = part.length - 1;
      this.put(args);
      const at = this.wasm.forward(part.length, -1);
      s.len += part.length;
      if (last) logits = this.copyRow(at, reuse);
    }
    return logits;
  }

  async forwardGpu(s, tokens, sparse = false) {
    let logits = null;
    // The GPU's sequence keeps its own position; s.len may have been moved back to reuse a prefix.
    s.gpu.len = s.len;
    for (let i = 0; i < tokens.length; i += CHUNK) logits = await this.gpu.forward(s.gpu, tokens.slice(i, i + CHUNK), { sparse: sparse && i + CHUNK >= tokens.length });
    s.len += tokens.length;
    return logits;
  }

  /** The matrices a package updates in layer `l`, in the places the model's code keeps them (null: none there). */
  packMatrices(l) {
    return this.config.layer_types[l] === 'full_attention' ? HYBRID_ATTN : HYBRID_DELTA;
  }

  /** A published package (its pack.json text and pack.q4.safetensors), ready for `setLora`. */
  loadPackage(json, safetensors) {
    const info = typeof json === 'string' ? JSON.parse(json) : json;
    if (info.layers !== this.layers) throw new Error(`package for ${info.layers} layers, model has ${this.layers}`);
    if (info.memory) throw new Error("the page doesn't run memory layers");
    const t = readSafetensors(safetensors);
    // A package for another base has other matrices (SmolLM2's none of a DeltaNet's).
    const ms = Array.from({ length: this.layers }, (_, l) => this.packMatrices(l));
    if (info.rank > 0 && ms.some((names, l) => names.some((m) => m && !t[`layers.${l}.${m}.a`]))) throw new Error(`the package is for another base model (${info.base}), not ${this.meta.model}`);
    const facts = factBook(t, info);
    if (facts && this.hybrid) throw new Error("the page doesn't run fact books on a hybrid model");
    if (this.gpu) {
      const factors = info.rank > 0 ? ms.map((names, l) => names.map((m) => (m ? { a: factor(t, `layers.${l}.${m}.a`), b: factor(t, `layers.${l}.${m}.b`) } : null))) : null;
      return { gpu: this.gpu.loadPackage(info.rank, info.scale, factors, facts), info, bytes: safetensors.byteLength };
    }
    const desc = [info.rank, new Uint32Array(Float32Array.of(info.scale).buffer)[0]];
    const put = (w) => {
      const p = this.wasm.alloc(w.length * 4);
      new Float32Array(this.wasm.memory.buffer, p, w.length).set(w);
      return p;
    };
    for (let l = 0; l < this.layers; l++) {
      for (const m of ms[l]) {
        for (const f of ['a', 'b']) desc.push(info.rank > 0 && m ? put(factor(t, `layers.${l}.${m}.${f}`).w) : 0);
      }
    }
    desc.push(...(facts ? [facts.layer, facts.n, put(facts.keys), put(facts.values), put(facts.limits)] : [0xffffffff, 0, 0, 0, 0]));
    this.put(Uint32Array.from(desc));
    return { ptr: this.wasm.lora_new(), info, bytes: safetensors.byteLength };
  }
}

/** Sampling as `pack::reply` does: among tokens at least a twentieth as likely as the best, by p^(1/temperature). */
export function pick(probs, temperature, rand, draft = null) {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  if (temperature <= 0) return best;
  const floor = probs[best] / 20, w = [];
  let sum = 0, wd = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] >= floor) {
      const x = probs[i] ** (1 / temperature);
      w.push([i, x]);
      sum += x;
      if (i === draft) wd = x;
    }
  }
  // A token already run after this one (speculative decoding) is taken with the chance this distribution gives it,
  // and otherwise a token from the rest of it: every token comes with the same chance as without the draft.
  if (draft !== null) {
    if (rand() * sum < wd) return draft;
    sum -= wd;
  }
  let r = rand() * sum;
  for (const [i, x] of w) if (i !== draft && (r -= x) <= 0) return i;
  return w.findLast(([i]) => i !== draft)?.[0] ?? best;
}

// Lets messages (a Stop) in between tokens. Browsers hold a timer set from a timer back at least 4 ms after five
// in a row (3.96 ms a token in Chromium's worker, about 40% of a token on the GPU); a message on a channel of its
// own isn't held back (0.004 ms).
const tick = (() => {
  if (typeof MessageChannel === 'undefined') return () => new Promise((r) => setTimeout(r, 0));
  const ch = new MessageChannel(), waiting = [];
  // In Node, an open port keeps the process alive, so it is held open only while a tick waits.
  ch.port1.onmessage = () => {
    waiting.shift()();
    if (!waiting.length) ch.port1.unref?.();
  };
  ch.port1.unref?.();
  return () => new Promise((r) => {
    waiting.push(r);
    ch.port1.ref?.();
    ch.port2.postMessage(0);
  });
})();

/** e^(l − largest) for the logits within 30 of the largest and 0 for the rest, unnormalised: what one part's
 *  reply samples from (`pick` and DRY only compare the values, and a token e^-30 less likely than the likeliest is
 *  never picked), without an exponential for each of the 91,683 tokens. */
function likelihoods(l) {
  let m = -Infinity;
  for (let i = 0; i < l.length; i++) if (l[i] > m) m = l[i];
  const p = scratch('likelihoods', l.length), cut = m - 30;
  for (let i = 0; i < l.length; i++) p[i] = l[i] > cut ? Math.exp(l[i] - m) : 0;
  return p;
}

// The probabilities a step samples from, in arrays kept for it (one a purpose), good until the next step: see
// ChatModel.copyRow.
const scratches = new Map();
function scratch(what, n) {
  let a = scratches.get(what);
  if (!a || a.length !== n) scratches.set(what, (a = new Float32Array(n)));
  return a;
}

function softmax(l) {
  let m = -Infinity;
  for (const x of l) m = Math.max(m, x);
  const p = scratch('softmax', l.length);
  let s = 0;
  for (let i = 0; i < l.length; i++) s += p[i] = Math.exp(l[i] - m);
  for (let i = 0; i < l.length; i++) p[i] /= s;
  return p;
}

/**
 * A conversation with the model and any mix of packages: one sequence of keys and values per part of the mix
 * (`key`: 'base' or a package's name), each kept between replies, so a turn only runs what is new since the last.
 */
export class ChatSession {
  constructor(model) {
    this.model = model;
    this.parts = new Map();
    // Whether replies draft with the MTP head where they can (`reply`); and how many guesses were run and kept.
    this.speculate = true;
    this.drafted = 0;
    this.accepted = 0;
  }

  /** The sequence for `key`, run up to `ids` minus the last token (whose logits the caller wants). */
  part(key, lora, ids) {
    let p = this.parts.get(key);
    if (!p) {
      p = { seq: this.model.newSeq(), ids: [] };
      this.parts.set(key, p);
    }
    if (p.seq.lora !== lora) {
      this.model.setLora(p.seq, lora);
      p.ids = [];
    }
    let same = 0;
    while (same < p.ids.length && same < ids.length - 1 && p.ids[same] === ids[same]) same++;
    // A hybrid model may go back further, to a state it saved, and read the rest again. (After `reset`, p.ids is
    // empty while the sequence still holds the old conversation: going back to 0 forgets it.)
    p.ids = ids.slice(0, this.model.rewind(p.seq, same));
    return p;
  }

  /** Runs `tokens` on part `p` from where it is, saving the state first if they are prompt text (more than one). */
  async feed(p, tokens, reuse = false) {
    if (tokens.length > 1) this.model.checkpoint(p.seq);
    // On the GPU only the logits sampling can use come back (-Infinity for the rest; chat-gpu.js's logit_pick).
    const logits = await this.model.forward(p.seq, tokens, { sparse: true, reuse });
    p.ids.push(...tokens);
    return logits;
  }

  /**
   * The assistant's next reply in `chat` (turns alternating, user first, ending with the user's), from the
   * next-token distributions of `mix` ([{ key, lora (or null for the base), weight }]) averaged by weight.
   * `onText(text so far)` after every token; `shouldStop()` is checked between tokens. `dry` (dry.js's settings, or
   * null) keeps the reply from repeating itself. With `thinking` (a model that `thinks`), the reply thinks first:
   * `onThinking(thoughts so far)` as it does, at most `thinkTokens` tokens (then its thinking is closed for it; fewer
   * when the context is nearly full, so the answer keeps at least half of what is left), and `maxTokens` counts the
   * answer after. A reply that thinks always answers: one that would end inside its thinking gets </think> and the
   * blank line instead, and after them it can't end until it has a word. (Packages are trained on answers after an
   * empty thinking block: with Think on they wrote the answer as thoughts and ended, and the page said "(no reply)".)
   * Resolves to the reply (without its thinking, which earlier turns don't keep). `force(answer so far)`, before each
   * token of the answer, may give text to write there instead of sampling (a form's header keys: forms.js's forcer).
   */
  /**
   * The tools the last question of `chat` wants called (tools.js): [{ name, args }], none if it wants none. The base
   * model is asked with the tools listed (the template's system prompt, about 400 tokens, read once for the session
   * and its state kept, as needsThinking keeps its instruction), after the exchange before it for a follow-up: it calls
   * one if its first token is <tool_call> by TOOL_MARGIN or more, and the calls are then written greedily to the end of
   * its turn, the function's name chosen among `names` where they are given (docs/chat.md, *Tools*). `toolJudged`
   * keeps how far it led or trailed, and how many tokens were read.
   */
  async toolCalls(chat, { names: allowed = null } = {}) {
    const m = this.model, tid = m.toolIds;
    if (!tid) return [];
    // The question before, with the tools called for it: shown them, the 0.8B called get_time again for "and in New
    // York?" (<tool_call> ahead by 3.2) where without them it trailed by 1.4.
    const clip = (t, n) => {
      const [q, ...calls] = String(t).split(TOOL_MARK);
      return q.slice(0, n) + (calls.length ? TOOL_MARK + calls.join(TOOL_MARK) : '');
    };
    const turns = chat.length >= 3 ? [clip(chat.at(-3), 300), String(chat.at(-2)).slice(0, 300), questionOf(chat.at(-1)).slice(0, 1500)] : [questionOf(chat.at(-1)).slice(0, 1500)];
    // The tools alone in the system prompt (not voice mode's or the file's), so the state kept is the same each time.
    const ids = m.prompt(turns, { tools: true, system: null });
    // Where the conversation's tokens begin: after the system prompt (the prompt of no turns is that and the reply's start).
    if (!this.tools) this.tools = { cut: m.prompt([], { tools: true, system: null }).length - m.prompt([], { system: null }).length, seq: null };
    const { cut } = this.tools;
    let s = this.tools.seq;
    if (!s || m.rewind(s, cut) !== cut) {
      if (s) m.rewind(s, 0);
      else s = this.tools.seq = m.newSeq(2048);
      await m.forward(s, ids.slice(0, cut));
      m.checkpoint(s);
    }
    let logits = await m.forward(s, ids.slice(cut));
    const top = (l, but = -1) => {
      let b = but === 0 ? 1 : 0;
      for (let i = 0; i < l.length; i++) if (i !== but && l[i] > l[b]) b = i;
      return b;
    };
    let t = top(logits);
    this.toolJudged = { lead: logits[tid.call] - logits[top(logits, tid.call)], tokens: ids.length - cut };
    if (t !== tid.call || this.toolJudged.lead < TOOL_MARGIN) return [];
    // The calls: <tool_call>, then "<function=" written for the model, which chooses among the tools' names a token at
    // a time, then the arguments. For a tool with required parameters the page writes each one's opening
    // (<parameter=…>) and the model its value, to the "</" that ends it. The 0.8B's vocabulary, cut to the tokens
    // English uses, lost Qwen's own tokens for these: "<parameter" (after <function=get_time> it wrote </parameter>),
    // and "=set", "_timer" and "=random", so left to itself it called get_device for "set a timer for 10 minutes" and
    // "pick a number between 1 and 50"; given "<function=" its likeliest next were "set" and "random". Other tools'
    // calls are the model's to their </tool_call> (the 2B and 4B write a time zone).
    const known = new Map(TOOLS.map((x) => [x.function.name, x.function]));
    const calls = [];
    let budget = 240;
    const feed = async (ids) => {
      logits = await m.forward(s, ids);
      budget -= ids.length;
      t = top(logits);
    };
    const room = () => budget > 0 && s.len + 24 < s.max;
    const ends = (x) => x === tid.callEnd || x === tid.call || m.chat.stop.includes(x);
    // The names it may choose among (`names`, from the page's word lists: tools.js's toolsFor), all where none are given.
    const names = [...known.keys()].filter((n) => !allowed?.length || allowed.includes(n)).map((n) => ({ n, ids: m.encode(n) }));
    while (t === tid.call && calls.length < 4 && room()) {
      await feed([tid.call, ...m.encode('\n<function=')]);
      // The likeliest of the names' next tokens, until one name is whole (none is the start of another).
      let live = names;
      for (let k = 0; live.length > 1 || k < live[0].ids.length; k++) {
        const next = [...new Set(live.filter((x) => x.ids.length > k).map((x) => x.ids[k]))];
        const best = next.reduce((a, b) => (logits[b] > logits[a] ? b : a));
        live = live.filter((x) => x.ids[k] === best);
        await feed([best]);
        if (live.length > 1 && live.some((x) => x.ids.length === k + 1)) live = live.filter((x) => x.ids.length === k + 1);
      }
      const name = live[0].n, f = known.get(name);
      await feed(m.encode('>\n'));
      const text = `<function=${name}>\n`;
      const need = f.parameters?.required ?? [];
      const args = {};
      if (need.length) {
        for (const k of need) {
          await feed(m.encode(`<parameter=${k}>\n`));
          const val = [];
          while (room() && !ends(t) && val.length < 80) {
            val.push(t);
            await feed([t]);
            if (m.decode(val).includes('</')) break;
          }
          const v = m.decode(val), at = v.indexOf('</');
          args[k] = (at < 0 ? v : v.slice(0, at)).trim();
          // The rest of its closing, as the template writes it.
          const close = '\n</parameter>\n', wrote = at < 0 ? '' : v.slice(at);
          await feed(m.encode(close.slice(1).startsWith(wrote) ? close.slice(1 + wrote.length) : close));
        }
        await feed([...m.encode('</function>\n'), tid.callEnd]);
      } else {
        const rest = [];
        while (room() && !ends(t) && rest.length < 40) {
          rest.push(t);
          await feed([t]);
        }
        Object.assign(args, parseCall(text + m.decode(rest))[0]?.args ?? {});
        if (t === tid.callEnd) await feed([tid.callEnd]);
      }
      calls.push({ name, args });
      // Between calls a new line; then another <tool_call>, or the end.
      while (room() && !ends(t) && !m.decode([t]).trim()) await feed([t]);
    }
    return calls;
  }

  /**
   * Whether the last question of `chat` wants thinking through before it is answered: the model's own one-word
   * judgement (Think set to Auto, 2026-11-06; the user: "is there a way to limit thinking for only when it needs
   * it"). A short prompt (JUDGE) with the question, and the question before it for a follow-up, answered after an
   * empty thinking block: the first token's logits for Yes against No decide. Only the question is read, about a
   * hundred tokens: a fraction of a second. On the base model alone, whatever packages the reply will use.
   */
  async needsThinking(chat) {
    const m = this.model;
    if (!m.thinks) return false;
    // (The questions alone, without the tool calls a turn carries after TOOL_MARK: with them the prompt took the
    // tools' system text, 1,100 tokens, and the question after any tool turn failed with "more than 1024
    // positions"; the user, 2026-11-19.)
    const q = questionOf(String(chat.at(-1) ?? '')).slice(0, 1500);
    const before = chat.length >= 3 ? `\nIt follows this earlier question: ${questionOf(String(chat.at(-3))).slice(0, 300)}` : '';
    const head = `${JUDGE}\n\nQuestion:`;
    const ids = m.prompt([`${head} ${q}${before} ->`]);
    const one = (words) => words.map((w) => m.encode(w)).filter((a) => a.length === 1).map((a) => a[0]);
    if (!this.judge) {
      // Where the question's own tokens begin: the instruction before it is read once and its state kept.
      const h = m.prompt([head]);
      let cut = 0;
      while (cut < h.length && cut < ids.length && h[cut] === ids[cut]) cut++;
      this.judge = { yes: one(['Yes', 'yes', 'YES']), no: one(['No', 'no', 'NO']), cut: Math.max(1, cut - 1), seq: null };
    }
    if (!this.judge.yes.length || !this.judge.no.length) return true;
    const { cut } = this.judge;
    let s = this.judge.seq;
    // The judge's own sequence, kept for the session: the instruction (about 200 tokens) is read once, its state
    // saved, and each question is read after a rewind to it (a few dozen tokens).
    if (!s || m.rewind(s, cut) !== cut) {
      if (s) m.rewind(s, 0);
      else s = this.judge.seq = m.newSeq(1024);
      await m.forward(s, ids.slice(0, cut));
      m.checkpoint(s);
    }
    const logits = await m.forward(s, ids.slice(cut));
    const best = (ts) => Math.max(...ts.map((t) => logits[t]));
    this.judged = { yes: best(this.judge.yes), no: best(this.judge.no), tokens: ids.length - cut };
    // Yes must win clearly: on 26 labelled questions the 0.8B's Yes led by 0.0-0.9 on simple ones it then answered
    // straight (the capital of France, is a tomato a fruit) and by 0.8-2.3 on ones to think through; the 2B by
    // 2.1-3.2 on those and under 1 on all but one simple one (autothink.mjs, 2026-11-06).
    return this.judged.yes - this.judged.no > JUDGE_MARGIN;
  }

  /**
   * What the last message of `chat` wants back: { kind ('chat' or a file's: docx, pdf, pptx, xlsx, svg), scores (each
   * label's first-token logit) }. The model's one-word choice (FORMAT_JUDGE), read as needsThinking reads its Yes or No:
   * the instruction once for the session, then each message (and the one before it, for a follow-up) after a rewind.
   */
  async formatOf(chat) {
    const { file, best, scores, tokens } = await this.#choose(chat, 'formats', FORMAT_JUDGE, Object.keys(FORMAT_LABELS));
    return { kind: best - scores.Chat > FORMAT_MARGIN ? FORMAT_LABELS[file] : 'chat', scores, tokens };
  }

  /**
   * As formatOf, with the form too (DOC_JUDGE): { kind, form (forms.js's, or null), label, scores, tokens }.
   */
  async documentOf(chat) {
    const { file, best, scores, tokens } = await this.#choose(chat, 'documents', DOC_JUDGE, Object.keys(DOC_LABELS));
    const [kind, form] = best - scores.Chat > FORMAT_MARGIN ? DOC_LABELS[file] : ['chat', null];
    return { kind, form, label: kind === 'chat' ? 'Chat' : file, scores, tokens };
  }

  // A one-word choice among `words` after `judge`'s instruction (kept once for the session, under `key`) and the last
  // message (and the one before it, for a follow-up): each word's first-token logit, and the best but Chat.
  async #choose(chat, key, judge, words) {
    const m = this.model;
    const q = questionOf(String(chat.at(-1) ?? '')).slice(0, 1500);
    const before = chat.length >= 3 ? `\nIt follows this earlier message: ${questionOf(String(chat.at(-3))).slice(0, 300)}` : '';
    const head = `${judge}\n\nMessage:`;
    const ids = m.prompt([`${head} ${q}${before} ->`]);
    if (!this[key]) {
      const h = m.prompt([head]);
      let cut = 0;
      while (cut < h.length && cut < ids.length && h[cut] === ids[cut]) cut++;
      // Each label's first token, as written and in lower case (the first tokens must differ from label to label).
      const labels = words.map((w) => [w, [...new Set([w, w.toLowerCase()].map((v) => m.encode(v)[0]))]]);
      this[key] = { labels, cut: Math.max(1, cut - 1), seq: null };
    }
    const { cut, labels } = this[key];
    let s = this[key].seq;
    if (!s || m.rewind(s, cut) !== cut) {
      if (s) m.rewind(s, 0);
      else s = this[key].seq = m.newSeq(2048);
      await m.forward(s, ids.slice(0, cut));
      m.checkpoint(s);
    }
    const logits = await m.forward(s, ids.slice(cut));
    const scores = Object.fromEntries(labels.map(([w, ts]) => [w, Math.max(...ts.map((t) => logits[t]))]));
    const [file, best] = Object.entries(scores).filter(([w]) => w !== 'Chat').sort((a, b) => b[1] - a[1])[0];
    return { file, best, scores, tokens: ids.length - cut };
  }

  async reply(chat, mix, { temperature = 0.7, maxTokens = 300, onText = () => {}, shouldStop = () => false, rand = Math.random, dry = null, thinking = false, onThinking = () => {}, thinkTokens = THINK_TOKENS, force = null } = {}) {
    const m = this.model, tid = m.toolIds;
    thinking = thinking && m.thinks;
    const ids = m.prompt(chat, { thinking });
    if (ids.length + 8 > m.context) throw new Error('the conversation is too long');
    const total = mix.reduce((s, x) => s + x.weight, 0) || 1;
    this.keepOnly(mix);
    const parts = mix.map((x) => ({ ...x, p: this.part(x.key, x.lora, ids) }));
    let next = parts.map((x) => ids.slice(x.p.ids.length));
    // While thinking, `thought` gets the tokens; the answer starts after </think> and the blank line after it.
    const out = [], thought = [];
    // Their text so far (the guard is different inside a code block).
    let outText = '', thoughtText = '';
    const end = m.chat.think?.[1];
    let inThought = thinking, closing = null;
    // Thinking and the answer share what the context has left, and the answer keeps at least half of it (or all of
    // `maxTokens`, if less): thinking alone could otherwise fill the context and leave no answer, as it did in longer
    // conversations. `written` counts every position taken after the prompt, </think> and the blank line included.
    const closeLen = thinking ? m.encode(THINK_CLOSE).length + 1 + m.encode('\n\n').length : 0;
    const free = m.context - ids.length - closeLen;
    const thinkBudget = thinking ? Math.max(0, Math.min(thinkTokens, free - Math.min(maxTokens, free >> 1))) : 0;
    let written = 0, n = 0;
    const flags = m.breakers;
    // The next-token distribution of the mix from each part's logits (one part's unnormalised: `likelihoods`).
    const mixed = (logits) => {
      if (parts.length === 1) return likelihoods(logits[0]);
      let probs = null;
      for (const [i, x] of parts.entries()) {
        const p = softmax(logits[i]);
        if (!probs) probs = scratch('mixed', p.length).fill(0);
        for (let j = 0; j < p.length; j++) probs[j] += (p[j] * x.weight) / total;
      }
      return probs;
    };
    // The next token, from `probs` (or the closing words written for it), taken into the reply or its thinking.
    // `draft`: a token already run after the last one (speculative), which sampling takes with the chance `probs`
    // give it. { t: the token to run next, end: the reply is over }.
    const decide = (probs, draft = null) => {
      let t;
      // Words written for the answer where `force` gives them (a form's header: its keys, forms.js), taken as the
      // closing words are.
      if (force && !inThought && !closing?.length) {
        const s = force(outText);
        if (s) closing = m.encode(s);
      }
      if (closing?.length) t = closing.shift();
      else {
        if (dry) {
          // Inside a code block only long runs count, across lines (dry.js, inCodeBlock).
          const code = inCode(inThought ? thoughtText : outText);
          applyDry(probs, dryPenalties(inThought ? thought : out, code ? () => false : (x) => flags[x] === 1, code ? inCodeBlock(dry) : dry));
        }
        // After thinking, no ending until the answer has a word.
        if (thinking && !inThought && !out.length) for (const s of m.chat.stop) probs[s] = 0;
        // A reply never calls a tool itself: the page calls them before it (toolCalls), and a conversation where it
        // did lists the tools in its system prompt.
        if (tid) probs[tid.call] = probs[tid.callEnd] = probs[tid.response] = probs[tid.responseEnd] = 0;
        // Where `force` asks for a value first (after a form's key), no new line or ending yet, if anything else is
        // likely at all.
        if (force?.noBreak?.(outText) && !inThought) {
          this.breaks ??= (() => {
            const ids = [...m.chat.stop];
            for (let id = 0; id < probs.length; id++) if (/^\s*\n/.test(m.decode([id]))) ids.push(id);
            return ids;
          })();
          const kept = this.breaks.map((id) => probs[id]);
          for (const id of this.breaks) probs[id] = 0;
          if (!probs.some((p) => p > 0)) this.breaks.forEach((id, k) => (probs[id] = kept[k]));
        }
        t = pick(probs, temperature, rand, draft);
        // Thought long enough: the closing words, </think> and its blank line are written for it.
        if (inThought && t !== end && thought.length >= thinkBudget) {
          closing = [...m.encode(THINK_CLOSE), end, ...m.encode('\n\n')];
          t = closing.shift();
        }
      }
      if (inThought) {
        // Ending inside its thinking would leave no answer: its thinking is closed for it instead.
        if (m.chat.stop.includes(t)) t = end;
        if (t === end) {
          inThought = false;
          closing ??= m.encode('\n\n');
        } else {
          thought.push(t);
          thoughtText = m.decode(thought);
          onThinking(thoughtText.trim());
        }
      } else {
        if (m.chat.stop.includes(t)) return { t, end: true };
        // The blank line after </think> isn't the answer's.
        if (out.length || closing === null || m.decode([t]).trim()) out.push(t);
        n++;
        if (out.length) onText((outText = m.decode(out)));
      }
      written++;
      return { t, end: false };
    };
    const room = (k) => n < maxTokens && ids.length + written + k <= m.context && !shouldStop();
    if (this.speculate && m.mtp && parts.length === 1) {
      // One part with the MTP head: each step runs the token decided and the head's guess at the one after it (or
      // the closing words written next), and keeps the guess when sampling gives it: two tokens for one step of
      // the model's weights where it was right (docs/chat.md, *Drafting the token after next*).
      const { p } = parts[0], seq = p.seq;
      m.mtpBegin(seq);
      let { t, end: over } = decide(mixed([await this.feed(p, next[0])]));
      // Where the head's rows go on from: each a position and the token after it.
      let from = p.ids.length - 1;
      // A guess pays only when it is kept often enough to cover the second row's cost (draftNeed, from this device's
      // steps: about 0.7 of a step on the RTX 4090, 0.16-0.28 on the CPU, more than a step where the GPU reads the
      // weights again for the second row): below that over the last DRAFT_WINDOW guesses, the reply goes without for
      // a while (draftPause), then the head starts afresh from where it is and tries again.
      // Each kind of step's last 16 times on this device (stepCost), kept on the model across replies; plain steps
      // are timed again after every 256 drafting ones (they are timed only while the reply goes without).
      const times = ((m.stepCosts ??= {})[m.gpu ? 'gpu' : 'cpu'] ??= { plain: [], draft: [], sincePlain: 0 });
      const note = (k, ms) => {
        times[k].push(ms);
        if (times[k].length > 16) times[k].shift();
        times.sincePlain = k === 'plain' ? 0 : times.sincePlain + 1;
      };
      let kept = [], pause = 0, fails = 0;
      while (!over && room(1)) {
        if (!room(2) || pause > 0) {
          // No room for a guess as well, or guesses not paying.
          const t0 = performance.now();
          const l = await this.feed(p, [t]);
          note('plain', performance.now() - t0);
          ({ t, end: over } = decide(mixed([l])));
          if (pause > 0 && --pause === 0) {
            m.mtpBegin(seq);
            from = p.ids.length - 1;
          }
          continue;
        }
        // The head has every row (it keeps only the last forward's hidden states), and its guess is the draft, unless
        // the closing words are written next: then the next of them is (a draft that can't be wrong).
        const pairs = [];
        for (let at = from; at < p.ids.length; at++) pairs.push([at, at + 1 < p.ids.length ? p.ids[at + 1] : t]);
        from = p.ids.length;
        const t0 = performance.now();
        const { logits: [l1, l2], d } = await m.stepDraft(seq, t, pairs, closing?.length ? closing[0] : null, true);
        note('draft', performance.now() - t0);
        p.ids.push(t, d);
        this.drafted = (this.drafted ?? 0) + 1;
        const u = decide(mixed([l1]), d);
        kept.push(u.t === d ? 1 : 0);
        if (u.t === d) {
          m.accept(seq);
          this.accepted = (this.accepted ?? 0) + 1;
          if (u.end || !room(1)) break;
          ({ t, end: over } = decide(mixed([l2])));
        } else {
          m.reject(seq);
          p.ids.pop();
          ({ t, end: over } = u);
        }
        if (kept.length >= DRAFT_WINDOW) {
          const plain = stepCost(times.plain), need = draftNeed({ plain, draft: stepCost(times.draft) }, m.gpu ? 0.5 : 0.25);
          // (A plain step's time not known on this device, or not lately: the pause measures it.)
          if (!plain || times.sincePlain > 256) pause = DRAFT_PAUSE;
          else if (kept.reduce((a, b) => a + b, 0) / kept.length < need) pause = draftPause(need, fails++);
          else fails = 0;
          kept = [];
        }
        await tick();
      }
    } else {
      for (;;) {
        if (!room(1)) break;
        const logits = [];
        for (const [i, x] of parts.entries()) logits.push(await this.feed(x.p, next[i], true));
        const { t, end: over } = decide(mixed(logits));
        if (over) break;
        next = parts.map(() => [t]);
        await tick();
      }
    }
    return thinking ? m.decode(out).trim() : m.decode(out);
  }

  // A sequence holds every layer's keys and values for the whole context, so only those of this mix are kept.
  keepOnly(mix) {
    for (const [key, p] of this.parts) {
      if (!mix.some((x) => x.key === key)) {
        this.model.freeSeq(p.seq);
        this.parts.delete(key);
      }
    }
  }

  /** Reads `chat` (all but its last token, as reply() would) into each part of `mix` ahead of a reply, so a reply to
   *  a conversation that starts the same way reads only what is new: voice mode reads the conversation while the
   *  question is still being asked (chat-worker.js's `prepare`). */
  async prefill(chat, mix) {
    const m = this.model;
    const ids = m.prompt(chat);
    if (ids.length + 8 > m.context) return;
    this.keepOnly(mix);
    // Where the question's words end: a hybrid model saves its state there (`feed`), so the question asked with more
    // words after these goes back only to here.
    const end = ids.lastIndexOf(m.chat.im_end);
    for (const x of mix) {
      const p = this.part(x.key, x.lora, ids);
      if (p.ids.length < end) await this.feed(p, ids.slice(p.ids.length, end));
      const next = ids.slice(p.ids.length, -1);
      if (next.length) await this.feed(p, next);
    }
  }

  /** Forgets every part's keys and values (a new conversation keeps the sequences). */
  reset() {
    for (const p of this.parts.values()) p.ids = [];
  }

  /** Frees every part's sequence; the session can't be used after. */
  close() {
    for (const p of this.parts.values()) this.model.freeSeq(p.seq);
    this.parts.clear();
    for (const key of ['judge', 'formats', 'documents', 'tools']) {
      if (this[key]?.seq) this.model.freeSeq(this[key].seq);
      this[key] = null;
    }
  }
}
