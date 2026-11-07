// Training data for a documents package in the layout schema (front-end/chat/schema.js; 2026-11-07, the user: "We then
// need to train packages for all the models on that schema", the 0.8B's first). Two sources:
//   teacher  Qwen3-8B writes requests people would type for some forty kinds of document on many subjects, then the
//            documents themselves under the schema's guide (SCHEMA_GUIDE);
//   crello   real designs (scripts/doc_data.mjs, scripts/doc_schema.mjs: each written in the schema), the teacher
//            writing the request each answers (back-translation).
// Every pair is the request as the chat sends it (with SCHEMA_NOTE) and the document; kept only if it parses, lays
// out, fits its page where it is a piece, and says nothing of positions.
//
//   node scripts/docschema_data.mjs seeds <dir>            -> <dir>/seeds/{train,eval}.jsonl (the teacher writes requests)
//   node scripts/docschema_data.mjs docs <dir>             -> <dir>/ask/{train,eval}.jsonl (the requests, for the teacher's documents)
//   node scripts/docschema_data.mjs back <dir>             -> <dir>/back/{train,eval}.jsonl (Crello's documents, for their requests)
//   node scripts/docschema_data.mjs review <dir> [n]       -> <dir>/review/: a sample for Claude to read, and sheets of it drawn
//   node scripts/docschema_data.mjs build <dir>            -> <dir>/train/docschema/{train,eval}.jsonl and <dir>/held.jsonl
//                                                             (only once Claude's <dir>/verified.json says "train")
//   node scripts/docschema_data.mjs score <dir> name=<answers.jsonl> ... [--sheet out.png]
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const root = new URL('../', import.meta.url).pathname;
const { parseDoc, docPdf, SCHEMA_NOTE, SCHEMA_GUIDE, BLOCKS, tileOf } = await import(`${root}front-end/chat/schema.js`);

const jsonl = (f) => (existsSync(f) ? readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const put = (f, rows) => writeFileSync(f, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''));
const rand = ((seed) => () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; })(20261107);
const pick = (a) => a[Math.floor(rand() * a.length)];

const KINDS = ['poster', 'flyer', 'event flyer', 'invitation', 'wedding invitation', 'birthday card', 'thank-you card', 'certificate', 'menu', 'recipe card',
  'newsletter', 'school newsletter', 'annual report', 'quarterly report', 'one-pager', 'brochure', 'leaflet', 'fact sheet', 'cheat sheet', 'study guide',
  'handout', 'worksheet', 'checklist', 'packing list', 'meeting agenda', 'event programme', 'itinerary', 'weekly planner', 'cover letter', 'formal letter',
  'CV', 'invoice', 'price list', 'product sheet', 'case study', 'press release', 'proposal', 'project update', 'safety notice', 'job advert', 'ticket', 'business card'];
const TOPICS = ['a bake sale', 'a dog walking business', 'a yoga studio', 'a school trip to the coast', 'a charity fun run', 'a coffee shop opening', 'a tech startup', 'a book club',
  'a wedding in Tuscany', "a child's 7th birthday", 'a retirement party', 'a community garden', 'a plumbing company', 'a hiking club', 'a jazz night', 'a farmers market',
  'quarterly sales', 'a new mobile app', 'cyber security tips', 'healthy eating', 'first aid basics', 'a camping weekend', 'a winter ski trip', 'a museum exhibition',
  'a football club', 'a dental practice', 'a pottery class', 'a city council consultation', 'a nursery', 'an electric car launch', 'a photography portfolio', 'a law firm',
  'a vegan restaurant', 'a science fair', 'a film festival', 'a cleaning rota for a shared flat', 'a beach holiday', 'GCSE revision', 'a house move', 'a volunteer drive',
  'an online course', 'a hotel', 'a bike repair shop', 'a craft beer festival', 'an IT help desk', 'a Christmas market', 'a fundraising gala', 'employee onboarding'];
const STYLES = ['short and casual, as people type on a phone', 'with specific names, dates, places and prices in it', 'asking for a particular look or colours', 'saying who it is for and why',
  'in two or three sentences with the details to include', 'as a busy person would, a few words only'];

// Slide decks, a second batch (the user: "Does this extend to slides and docx?"): the first had none.
const DECKS = ['presentation', 'slide deck', 'pitch deck', 'training presentation', 'lesson slides', 'project update slides', 'conference talk slides', 'team meeting slides'];
function seeds(dir, decks = false) {
  const into = decks ? `${dir}/seeds-slides` : `${dir}/seeds`;
  mkdirSync(into, { recursive: true });
  const rows = [];
  for (const kind of decks ? DECKS : KINDS) for (let k = 0; k < (decks ? 36 : 44); k++) {
    const topic = pick(TOPICS), style = pick(STYLES);
    rows.push({ messages: [{ role: 'user', content: `Write one request that a person might type to a chat assistant, asking it to make a ${kind} for ${topic}. Write it ${style}. Reply with the request only, no quotes.` }], kind });
  }
  // A tenth held out, by kind, so every kind is tested.
  put(`${into}/train.jsonl`, rows.filter((_, i) => i % 10 !== 9));
  put(`${into}/eval.jsonl`, rows.filter((_, i) => i % 10 === 9));
  console.log(`${rows.length} seeds`);
}

const answerOf = (r) => (r.messages?.at(-1)?.role === 'assistant' ? r.messages.at(-1).content : r.answer ?? '');
const questionOf = (r) => r.messages?.find((m) => m.role === 'user')?.content ?? r.question ?? '';
const clean = (s) => String(s ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').trim().replace(/^["“']|["”']$/g, '').trim();

// The teacher's requests, each to be written as a document (the guide is the teacher's system prompt).
function docs(dir, decks = false) {
  const from = decks ? `${dir}/requests-slides` : `${dir}/requests`, into = decks ? `${dir}/ask-slides` : `${dir}/ask`;
  mkdirSync(into, { recursive: true });
  for (const split of ['train', 'eval']) {
    const reqs = jsonl(`${from}/${split}.jsonl`).map((r) => clean(answerOf(r))).filter((q) => q.length > 8 && q.length < 600);
    put(`${into}/${split}.jsonl`, reqs.map((q) => ({ messages: [{ role: 'user', content: q }] })));
    console.log(`${split}: ${reqs.length} requests`);
  }
}

// A Crello design's schema as a training document: named page sizes in place of pixels, its colours kept.
function normalise(text, format) {
  const fm = /^---\n([\s\S]*?)\n---\n/.exec(text);
  if (!fm) return null;
  const lines = fm[1].split('\n').filter((l) => !/^(look: plain|flow:)/.test(l)).map((l) => {
    const px = /^page: (\d+)x(\d+)$/.exec(l);
    if (!px) return l;
    const a = Number(px[1]) / Number(px[2]);
    if (/business card/.test(format)) return 'page: business card';
    if (/postcard/.test(format)) return 'page: postcard';
    if (Math.abs(a - 1) < 0.06) return 'page: square';
    if (a > 1.3) return 'page: A4 landscape';
    if (a > 1.05) return 'page: postcard';
    if (Math.abs(a - 0.773) < 0.02) return 'page: letter';
    if (a < 0.6) return 'page: dl';
    return null;
  }).filter(Boolean);
  return `---\n${lines.join('\n')}\n---\n${text.slice(fm[0].length).trim()}\n`;
}
function back(dir) {
  mkdirSync(`${dir}/back`, { recursive: true });
  const recs = jsonl(`${dir}/crello.jsonl`), rows = [];
  for (const r of recs) {
    const file = `${dir}/crello-schema/${r.id}.md`;
    if (!existsSync(file)) continue;
    // Only one-page pieces: an invoice's, a resume's or a newsletter's columns of text boxes come apart in the
    // converter (an invoice's prices away from their items), so they teach the wrong structure.
    if (!/poster|flyer|postcard|invitation|card|certificate|ticket|coupon|label|cover|menu/i.test(r.format) || /business card/i.test(r.format)) continue;
    const doc = normalise(readFileSync(file, 'utf8'), r.format);
    const d = doc && parseDoc(doc);
    if (!d?.title || d.blocks.length < 2) continue;
    rows.push({ messages: [{ role: 'user', content: `Here is a ${r.format} written in a layout format:\n\n${doc}\nWrite the request a person might have typed to a chat assistant to get exactly this made: the kind of piece, what it is for, and the details in it (names, dates, prices, places), in one to three sentences as people type. Mention colours or a look only if they stand out. Reply with the request only.` }], id: r.id, doc });
  }
  put(`${dir}/back/train.jsonl`, rows.filter((_, i) => i % 20 !== 19));
  put(`${dir}/back/eval.jsonl`, rows.filter((_, i) => i % 20 === 19));
  console.log(`${rows.length} Crello designs to write requests for`);
}

// --- Claude's rules, from reading the first sample (2026-11-07): the teacher's words were good, its blocks weren't ---
// It put every block in every document: tiles of things that aren't numbers ("Format: Video + PDF"), a bar chart of
// them, a picture's place in a cheat sheet, a button on a press release, a sidebar in a product sheet, a foot of
// nothing but [Company Name] · [Email] · [Phone] on almost everything, A4 landscape nobody asked for, "Slide 1:" before
// a slide's heading, blocks left open. `tidy` writes each document as the package should learn it.
const ALIASES = Object.fromEntries(Object.entries(BLOCKS).flatMap(([k, names]) => names.map((n) => [n, k])));
const OPEN_RE = /^\s*:{3,}\s*\{?\s*\.?([A-Za-z][\w-]*)\s*\}?\s*(.*?)\s*$/, CLOSE_RE = /^\s*:{3,}\s*$/;
const ACTION_OK = /flyer|poster|invitation|invite|brochure|leaflet|product|one-?pager|price list|job|advert|event|ticket|course|menu|programme|program|card|slides|presentation|deck|newsletter/i;
const PICTURE_NO = /cheat|checklist|invoice|letter|cv|resume|minutes|agenda|worksheet|planner|rota|price list|notice|certificate|study guide|handout/i;
const SIDEBAR_OK = /newsletter|cv|resume|report|brochure|one-?pager|case study|magazine|article/i;
const numeric = (v) => /\d/.test(v ?? '') && Number.isFinite(Number(String(v).replace(/[^\d.\-]/g, ''))) && String(v).replace(/[^\d]/g, '').length > 0;
const placeholderOnly = (lines) => lines.join(' ').replace(/\[[^\]]*\]/g, '').replace(/[\s·|,.\-–—*_:]+/g, '').length < 3;
// A foot that is mostly placeholders ("Seaside Studio · [address] · [phone] · [website]"): its parts, most of them [..].
const mostlyPlaceholders = (lines) => { const parts = lines.join(' · ').split(/\s*[·|\n]\s*|\s{2,}/).map((x) => x.trim()).filter(Boolean); return parts.length > 0 && parts.filter((x) => /^\[[^\]]*\]$/.test(x.replace(/^[^:]{1,20}:\s*/, ''))).length / parts.length >= 0.5; };
// Looks the teacher named that don't exist, as the nearest that does (or none: the page picks one from the subject).
const LOOK_AS = [[/professional|corporate|clean|minimal|business|sleek|tech|formal/i, 'modern'], [/retro|vintage|warm|harvest|cosy|cozy/i, 'autumn'], [/rustic|nature|forest|adventure/i, 'outdoors'], [/christmas|holiday/i, 'festive'], [/beach|nautical|sea|coastal|summer/i, 'ocean'], [/floral|spring|botanical/i, 'garden'], [/luxury|classic|wedding/i, 'elegant'], [/fun|playful|bright|colou?rful|kids|birthday/i, 'party'], [/food|cafe|café|bakery|recipe/i, 'kitchen'], [/snow|ski|ice/i, 'winter'], [/deco|gatsby|1920/i, 'artdeco']];
const LOOKS_KNOWN = ['modern', 'elegant', 'outdoors', 'ocean', 'kitchen', 'party', 'festive', 'winter', 'garden', 'autumn', 'artdeco', 'plain'];
export function tidy(text, request = '') {
  const fm = /^\s*---\n([\s\S]*?)\n---\n/.exec(text);
  if (!fm) return text;
  let head = fm[1].split('\n');
  const type = (/^type:\s*(.+)$/im.exec(fm[1])?.[1] ?? '').trim();
  // A page size or orientation only where the request names one.
  if (!/\b(landscape|portrait|a5|a3|letter[- ]size|us letter|square|postcard|business cards?|dl)\b/i.test(request)) head = head.filter((l) => !/^page:/i.test(l));
  head = head.map((l) => {
    const m = /^look:\s*(.+)$/i.exec(l);
    if (!m || LOOKS_KNOWN.includes(m[1].trim().toLowerCase())) return l;
    const as = LOOK_AS.find(([re]) => re.test(m[1]))?.[1];
    return as ? `look: ${as}` : null;
  }).filter((l) => l !== null);
  const lines = text.slice(fm[0].length).split('\n'), out = [];
  let pictures = 0;
  const maxPictures = /slides|presentation|deck|newsletter|brochure|report|magazine/i.test(type) ? 3 : 1;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], open = OPEN_RE.exec(line);
    if (!open || CLOSE_RE.test(line)) {
      if (CLOSE_RE.test(line)) continue; // a stray close
      out.push(line.replace(/^(#{1,3})\s*Slide\s*\d+\s*[:.\-–—]\s*/i, '$1 ').replace(/\s+$/, ''));
      continue;
    }
    let depth = 1, j = i + 1;
    for (; j < lines.length; j++) {
      if (OPEN_RE.exec(lines[j]) && !CLOSE_RE.test(lines[j])) depth++;
      else if (CLOSE_RE.test(lines[j]) && --depth === 0) break;
    }
    const inner = lines.slice(i + 1, j), name = ALIASES[open[1].toLowerCase()] ?? 'unknown';
    i = j;
    const block = parseDoc(`::: ${open[1]} ${open[2]}\n${inner.join('\n')}\n:::`).blocks[0];
    const keep = () => out.push(line.trimEnd(), ...inner.map((l) => l.trimEnd()), ':::');
    // A box that says again what was just said (a deck's schedule as bullets, then as a split): left out.
    const said = new Set(out.map((l) => l.trim()).filter((l) => l.length > 12));
    const own = inner.map((l) => l.trim()).filter((l) => l.length > 12);
    if (['split', 'columns', 'sidebar', 'callout', 'panel', 'group', 'centre'].includes(name) && own.length && own.filter((l) => said.has(l)).length / own.length >= 0.6) continue;
    // A letter's sign-off is in its words: no lines to sign after "Yours sincerely, [Your Name]", no fields of blanks.
    if (/letter/i.test(type) && (name === 'signature' && /\b(regards|sincerely|faithfully|best wishes|thank you),?\s*$/im.test(out.join('\n')) || name === 'fields' && mostlyPlaceholders(inner.map((l) => l.replace(/^\s*[-*]\s+/, ''))))) continue;
    if (name === 'stats') {
      // A tile's value is a figure: it starts with a number (or a currency sign), and isn't "2023: June".
      const tiles = inner.filter((l) => /^\s*[-*]\s+/.test(l)).map((l) => tileOf(l.replace(/^\s*[-*]\s+/, '').replace(/\*\*/g, ''))).filter((t) => /^[£$€¥+\-−~≈<>]?\s?\d/.test(t.value) && !t.value.includes(':') && t.value.length <= 14);
      if (tiles.length >= 2) out.push('::: stats', ...tiles.slice(0, 4).map((t) => `- ${t.value}${t.label ? ` | ${t.label}` : ''}`), ':::');
    } else if (name === 'chart') {
      // Three figures or more, in one unit (not "2 hours" beside "$49").
      const rows = (block?.rows ?? []).filter((r) => numeric(r[1]));
      const unit = (v) => String(v).replace(/[\d.,\s]+/g, '').toLowerCase();
      if (rows.length >= 3 && new Set(rows.map((r) => unit(r[1]))).size === 1) {
        const h = block.head?.length >= 2 ? block.head.slice(0, 2) : ['Item', 'Value'];
        out.push(`::: chart ${block.kind}${block.title ? ` | ${block.title}` : ''}`, `| ${h[0]} | ${h[1]} |`, '| --- | --- |', ...rows.map((r) => `| ${r[0]} | ${r[1]} |`), ':::');
      }
    } else if (name === 'bottom') { if (!placeholderOnly(inner) && !mostlyPlaceholders(inner)) keep(); }
    else if (name === 'action') { if (ACTION_OK.test(type)) keep(); }
    else if (name === 'picture') { if (!PICTURE_NO.test(type) && pictures++ < maxPictures) keep(); }
    else if (name === 'sidebar') {
      if (SIDEBAR_OK.test(type)) keep();
      else out.push(...(block?.title ? [`### ${block.title}`, ''] : []), ...inner);
    } else if (name === 'signature') {
      if (!/slides|presentation|deck/i.test(type) && !placeholderOnly(inner.map((l) => l.replace(/\b(name|role|title|date|email|signature)\b/gi, '')))) keep();
    } else if (name === 'columns') {
      const kids = (block?.blocks ?? []).filter((b) => b.type !== 'rule');
      if (kids.length < 2 || kids.every((b) => b.type === 'table')) out.push(...inner); else keep();
    } else keep();
  }
  return `---\n${head.join('\n')}\n---\n${out.join('\n').replace(/\n{3,}/g, '\n\n').trim()}\n`;
}
// Eight words in a row from the guide's or the note's example: copied, whatever the request ("Clay Days" for a pottery
// class kept the example's "[price] for six weeks").
const grams = (t, n = 8) => { const w = String(t).toLowerCase().match(/[a-z0-9']+/g) ?? []; return new Set(w.slice(0, Math.max(0, w.length - n + 1)).map((_, i) => w.slice(i, i + n).join(' '))); };
const EXAMPLES = new Set([...grams(SCHEMA_GUIDE.slice(SCHEMA_GUIDE.indexOf('An example'), SCHEMA_GUIDE.indexOf('Rules:'))), ...grams(SCHEMA_NOTE.slice(SCHEMA_NOTE.indexOf('For example:'), SCHEMA_NOTE.indexOf('Fill it')))]);
const copies = (t) => [...grams(t)].some((g) => EXAMPLES.has(g));

// Whether a document in the schema is fit to learn from: parses, has a title, lays out (a piece on its one page, at a
// readable scale), uses only blocks the schema knows, says nothing of positions, and copies nothing of the note's
// example. Returns { ok, why, pages }.
// (Not a service or support ticket: a job sheet, a document of its own length.)
const PIECE = /\b(poster|flyer|invitation|card|certificate|(?<!(?:service|support|repair|job|help ?desk|work|it|maintenance|trouble|bug|parking|speeding) )ticket|coupon|label|postcard)\b/i;
export function judgeDoc(text, request = '') {
  const t = String(text ?? '').replace(/^\s*```\w*\n|\n```\s*$/g, '').trim();
  if (!/^---\n/.test(t)) return { ok: false, why: 'no header' };
  const d = parseDoc(t);
  if (!d.title && !/letter/i.test(d.meta.type ?? '')) return { ok: false, why: 'no title' };
  if (d.blocks.length < 1) return { ok: false, why: 'empty' };
  if (/lorem ipsum/i.test(t)) return { ok: false, why: 'lorem ipsum' };
  if (/\b\d+(\.\d+)?\s?(px|pt|mm|cm|in)\b|\b(top|left|x|y)\s*[:=]\s*\d/i.test(t.replace(/^page:.*$/m, ''))) return { ok: false, why: 'positions or sizes' };
  if (/Summer Fun Run/i.test(t) && !/fun run/i.test(request)) return { ok: false, why: "the note's example" };
  if (/Clay Days/i.test(t) || copies(t.replace(/^---[\s\S]*?---\n/, ''))) return { ok: false, why: "the guide's or the note's example" };
  if (/\[email[^\]]*protected\]|A short subtitle line|\(optional\)/i.test(t)) return { ok: false, why: 'template text or a scraped address' };
  if (/^#{1,3}\s*(call to action|bottom of the page|sidebar|stats|callout|panel|footer|header)\s*$/im.test(t)) return { ok: false, why: 'a heading naming a block' };
  const look = /^look:\s*(.+)$/m.exec(t)?.[1]?.trim().toLowerCase();
  if (look && !['modern', 'elegant', 'outdoors', 'ocean', 'kitchen', 'party', 'festive', 'winter', 'garden', 'autumn', 'artdeco', 'plain'].includes(look)) return { ok: false, why: 'a look that does not exist' };
  let r;
  try { r = docPdf(d); } catch (e) { return { ok: false, why: `layout: ${e.message}` }; }
  if (r.unknown.length) return { ok: false, why: `unknown blocks: ${r.unknown.join(', ')}` };
  if (PIECE.test(d.meta.type ?? '') && r.pages > 1) return { ok: false, why: 'a piece on more than one page' };
  if (r.pages > 8) return { ok: false, why: 'too long' };
  return { ok: true, pages: r.pages, blocks: d.blocks.map((b) => b.type), doc: d };
}

// Claude's review (the user: "Can you put yourself in there as a verification step"): `review` writes a sample of the
// documents that passed the checks, as text and drawn, for Claude to read; Claude writes <dir>/verified.json with
// { "rejected": [ids], "rules": [notes], "verdict": "train" | "stop" }, and `build` leaves the rejected out and refuses
// to write the training set without a verdict of "train".
const idOf = (q, a) => { let h = 2166136261; for (const ch of `${q}\u0000${a}`) h = Math.imul(h ^ ch.codePointAt(0), 16777619) >>> 0; return h.toString(36); };
function candidates(dir) {
  const rows = [];
  for (const split of ['train', 'eval']) {
    for (const r of [...jsonl(`${dir}/teacher/${split}.jsonl`), ...jsonl(`${dir}/teacher-slides/${split}.jsonl`)]) {
      const q = questionOf(r), a = tidy(clean(answerOf(r)).replace(/^\s*```\w*\n|\n```\s*$/g, '').trim(), q);
      rows.push({ split, source: 'teacher', q, a, id: idOf(q, a) });
    }
    // Crello's designs aren't trained on (Claude's reading of the first sample: the converter's structure is noisy,
    // a title split across panels, a template's "NAME: PREP TIME:", "J / AZZ"); they shaped and tested the schema.
  }
  return rows;
}
function review(dir, n = 60) {
  const ok = candidates(dir).filter((r) => r.q && r.q.length <= 600 && judgeDoc(r.a, r.q).ok);
  const sample = ok.filter((_, i) => i % Math.max(1, Math.floor(ok.length / n)) === 0).slice(0, n);
  mkdirSync(`${dir}/review`, { recursive: true });
  writeFileSync(`${dir}/review/sample.md`, sample.map((r) => `## ${r.id} (${r.source})\n\nREQUEST: ${r.q}\n\n${r.a}\n`).join('\n---8<---\n\n'));
  // Drawn, 24 to a sheet, each labelled with its id.
  const tiles = [];
  sample.forEach((r) => {
    const f = `${dir}/review/${r.id}`;
    try {
      writeFileSync(`${f}.pdf`, docPdf(parseDoc(r.a)).bytes);
      execFileSync('pdftoppm', ['-r', '28', '-png', '-f', '1', '-l', '1', '-singlefile', `${f}.pdf`, f]);
      execFileSync('magick', [`${f}.png`, '-resize', 'x260', '-gravity', 'south', '-background', 'white', '-splice', '0x14', '-pointsize', '11', '-annotate', '+0+1', r.id, `${f}.png`]);
      tiles.push(`${f}.png`);
    } catch {}
  });
  for (let k = 0; k * 24 < tiles.length; k++) execFileSync('magick', ['montage', ...tiles.slice(k * 24, k * 24 + 24), '-tile', '6x', '-geometry', '+6+6', '-background', '#ddd', `${dir}/review/sheet-${k + 1}.png`]);
  console.log(`${ok.length} passed the checks; ${sample.length} to read in ${dir}/review/sample.md, drawn in ${Math.ceil(tiles.length / 24)} sheets`);
}

function build(dir) {
  mkdirSync(`${dir}/train/docschema`, { recursive: true });
  const verified = existsSync(`${dir}/verified.json`) ? JSON.parse(readFileSync(`${dir}/verified.json`, 'utf8')) : null;
  if (verified?.verdict !== 'train') { console.log(`not built: Claude hasn't passed the data (${dir}/verified.json: ${verified?.verdict ?? 'none'})`); process.exit(3); }
  const rejected = new Set(verified.rejected ?? []);
  const why = {};
  const out = { train: [], eval: [] };
  // The teacher's documents for its own requests (slide decks too).
  for (const split of ['train', 'eval']) {
    for (const r of [...jsonl(`${dir}/teacher/${split}.jsonl`), ...jsonl(`${dir}/teacher-slides/${split}.jsonl`)]) {
      const q = questionOf(r), a = tidy(clean(answerOf(r)).replace(/^\s*```\w*\n|\n```\s*$/g, '').trim(), q);
      const j = judgeDoc(a, q);
      if (!j.ok) { why[j.why] = (why[j.why] ?? 0) + 1; continue; }
      if (rejected.has(idOf(q, a))) { why['rejected by Claude'] = (why['rejected by Claude'] ?? 0) + 1; continue; }
      out[split].push({ messages: [{ role: 'user', content: `${q}\n\n${SCHEMA_NOTE}` }, { role: 'assistant', content: a }] });
    }
  }
  // (Crello's designs aren't trained on: see `candidates`.)
  for (const s of ['train', 'eval']) out[s].sort(() => rand() - 0.5);
  put(`${dir}/train/docschema/train.jsonl`, out.train);
  put(`${dir}/train/docschema/eval.jsonl`, out.eval);
  // The requests to test on: the held-out teacher requests, and the user's own (the design benchmark, fresh requests).
  const held = [...jsonl(`${dir}/ask/eval.jsonl`).map((r) => questionOf(r)), ...jsonl(`${dir}/ask-slides/eval.jsonl`).map((r) => questionOf(r)), ...JSON.parse(readFileSync(`${root}runs/build/forms/bench/prompts.json`, 'utf8')).map(([, q]) => q)];
  put(`${dir}/held.jsonl`, held.map((q) => ({ messages: [{ role: 'user', content: `${q}\n\n${SCHEMA_NOTE}` }] })));
  console.log(`train ${out.train.length}, eval ${out.eval.length}, held-out requests ${held.length}`);
  console.log('left out:', Object.entries(why).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', '));
}

// Answers scored: in the schema at all, fit to learn from (judgeDoc), the blocks used; and drawn side by side.
function score(dir, args) {
  const sheetAt = args.indexOf('--sheet'), sheet = sheetAt >= 0 ? args[sheetAt + 1] : null;
  const sets = args.filter((a, i) => a.includes('=') && !(sheetAt >= 0 && i === sheetAt + 1)).map((a) => [a.split('=')[0], jsonl(a.split('=').slice(1).join('='))]);
  const pdfs = [];
  for (const [name, rows] of sets) {
    const why = {}, blocks = {};
    let ok = 0;
    rows.forEach((r, i) => {
      const a = clean(answerOf(r)), j = judgeDoc(a, questionOf(r));
      if (j.ok) { ok++; for (const b of new Set(j.blocks)) blocks[b] = (blocks[b] ?? 0) + 1; }
      else why[j.why] = (why[j.why] ?? 0) + 1;
      if (sheet && i < 12) {
        const f = `${dir}/sheet-tmp/${name}-${i}`;
        mkdirSync(`${dir}/sheet-tmp`, { recursive: true });
        try { writeFileSync(`${f}.pdf`, docPdf(parseDoc(a.replace(/^\s*```\w*\n|\n```\s*$/g, ''))).bytes); pdfs.push([name, i, f]); } catch {}
      }
    });
    console.log(`${name}: ${ok} of ${rows.length} fit to use (${(100 * ok / Math.max(1, rows.length)).toFixed(0)}%); blocks used: ${Object.entries(blocks).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ')}`);
    console.log(`  not: ${Object.entries(why).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ') || 'none'}`);
  }
  if (sheet) {
    // A row a request: each set's page side by side.
    const rowsOut = [];
    for (let i = 0; i < 12; i++) {
      const tiles = sets.map(([name]) => {
        const f = `${dir}/sheet-tmp/${name}-${i}`;
        if (!existsSync(`${f}.pdf`)) return null;
        execFileSync('pdftoppm', ['-r', '30', '-png', '-f', '1', '-l', '1', '-singlefile', `${f}.pdf`, f]);
        execFileSync('magick', [`${f}.png`, '-resize', 'x300', '-bordercolor', '#999', '-border', '1', `${f}.png`]);
        return `${f}.png`;
      }).filter(Boolean);
      if (!tiles.length) continue;
      execFileSync('magick', [...tiles, '-background', '#eee', '-splice', '8x0', '+append', `${dir}/sheet-tmp/row-${i}.png`]);
      rowsOut.push(`${dir}/sheet-tmp/row-${i}.png`);
    }
    execFileSync('magick', [...rowsOut, '-background', '#eee', '-splice', '0x8', '-append', sheet]);
    console.log(`sheet: ${sheet} (columns: ${sets.map(([n]) => n).join(', ')})`);
  }
}

// Claude's blind reading of two sets of answers to the same requests (the package's and the base's): each request's
// two documents as "1" and "2" in an order kept in a key Claude doesn't open, drawn side by side and as text. Claude
// writes <dir>/blind/verdicts.json ({ "<n>": "1" | "2" | "same", … }); `unblind` counts them by set.
function blind(dir, args) {
  const [a, b] = args.filter((x) => x.includes('=')).map((x) => [x.split('=')[0], jsonl(x.split('=').slice(1).join('='))]);
  const n = Math.min(Number(args.find((x) => /^\d+$/.test(x)) ?? 40), a[1].length, b[1].length);
  mkdirSync(`${dir}/blind`, { recursive: true });
  const byQ = (rows) => new Map(rows.map((r) => [questionOf(r), clean(answerOf(r))]));
  const A = byQ(a[1]), B = byQ(b[1]), qs = [...A.keys()].filter((q) => B.has(q));
  const step = Math.max(1, Math.floor(qs.length / n)), key = {}, text = [], rowsPng = [];
  qs.filter((_, i) => i % step === 0).slice(0, n).forEach((q, k) => {
    const flip = rand() < 0.5, pair = flip ? [[b[0], B.get(q)], [a[0], A.get(q)]] : [[a[0], A.get(q)], [b[0], B.get(q)]];
    key[k] = pair.map((p) => p[0]);
    text.push(`## ${k}\n\nREQUEST: ${q.split('\n\n(')[0]}\n\n### 1\n\n${pair[0][1]}\n\n### 2\n\n${pair[1][1]}\n`);
    const tiles = pair.map(([, ans], j) => {
      const f = `${dir}/blind/${k}-${j + 1}`;
      try {
        writeFileSync(`${f}.pdf`, docPdf(parseDoc(ans.replace(/^\s*```\w*\n|\n```\s*$/g, ''))).bytes);
        execFileSync('pdftoppm', ['-r', '28', '-png', '-f', '1', '-l', '1', '-singlefile', `${f}.pdf`, f]);
      } catch { execFileSync('magick', ['-size', '230x325', 'xc:#fdd', '-gravity', 'center', '-pointsize', '14', '-annotate', '0', 'no document', `${f}.png`]); }
      execFileSync('magick', [`${f}.png`, '-resize', 'x300', '-gravity', 'north', '-background', 'white', '-splice', '0x16', '-pointsize', '13', '-annotate', '+0+1', `${k}  ·  ${j + 1}`, `${f}.png`]);
      return `${f}.png`;
    });
    execFileSync('magick', [...tiles, '-background', '#ccc', '-splice', '6x0', '+append', `${dir}/blind/row-${k}.png`]);
    rowsPng.push(`${dir}/blind/row-${k}.png`);
  });
  writeFileSync(`${dir}/blind/answers.md`, text.join('\n---8<---\n\n'));
  writeFileSync(`${dir}/blind/.key.json`, JSON.stringify(key));
  for (let k = 0; k * 8 < rowsPng.length; k++) execFileSync('magick', ['montage', ...rowsPng.slice(k * 8, k * 8 + 8), '-tile', '4x', '-geometry', '+8+8', '-background', '#eee', `${dir}/blind/sheet-${k + 1}.png`]);
  console.log(`${rowsPng.length} pairs in ${dir}/blind (answers.md, sheet-*.png); the key is kept apart`);
}
function unblind(dir) {
  const key = JSON.parse(readFileSync(`${dir}/blind/.key.json`, 'utf8')), v = JSON.parse(readFileSync(`${dir}/blind/verdicts.json`, 'utf8'));
  const wins = {};
  for (const [k, pick] of Object.entries(v)) {
    const who = pick === 'same' ? 'same' : key[k]?.[Number(pick) - 1];
    if (who) wins[who] = (wins[who] ?? 0) + 1;
  }
  console.log(`Claude's blind preferences over ${Object.keys(v).length} requests:`, wins);
}

const [cmd, dir = 'runs/build/docschema', ...rest] = process.argv.slice(2);
// (Imported for its checks, it runs nothing.)
if (import.meta.url !== `file://${process.argv[1]}`) {}
else if (cmd === 'seeds') seeds(dir, rest[0] === 'slides');
else if (cmd === 'docs') docs(dir, rest[0] === 'slides');
else if (cmd === 'back') back(dir);
else if (cmd === 'build') build(dir);
else if (cmd === 'review') review(dir, Number(rest[0] ?? 60));
else if (cmd === 'blind') blind(dir, rest);
else if (cmd === 'unblind') unblind(dir);
else if (cmd === 'score') score(dir, rest);
else console.log('node scripts/docschema_data.mjs seeds|docs|back|build|score <dir>');
