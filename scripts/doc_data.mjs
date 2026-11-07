// Real documents for the document schema (front-end/chat/schema.js; 2026-11-07, the user: "Pull 1000s of documents
// from hugging face and parse them, and see if we can regenerate the document from the schema"). Two sources, from the
// Hugging Face dataset server (rows of 100, nothing else to install):
//   crello     cyberagent/crello (CDLA-Permissive-2.0): designs made in an online editor, each element's kind, box,
//              font, colours and text; only its print formats (posters, flyers, invitations, cards, certificates,
//              menus, resumes, invoices, newsletters, brochures…), not the social-media posts.
//   doclaynet  docling-project/DocLayNet-v1.2 (CDLA-Permissive-1.0): pages of reports, manuals, articles, laws, patents
//              and tenders, each box labelled (title, section header, text, list item, table, picture, caption,
//              footnote, formula, page header, page footer) with the PDF's text cells in it.
// Each record is written to <out>/<source>.jsonl with its picture (the design's preview, the page's image) beside it.
//
//   node scripts/doc_data.mjs fetch crello runs/build/docschema 2000
//   node scripts/doc_data.mjs fetch doclaynet runs/build/docschema 2000
import { mkdirSync, writeFileSync, appendFileSync, existsSync, readFileSync } from 'node:fs';

const API = 'https://datasets-server.huggingface.co';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function json(url, tries = 6) {
  for (let i = 0; ; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return await r.json();
      if (i >= tries) throw new Error(`${r.status} ${url}`);
    } catch (e) {
      if (i >= tries) throw e;
    }
    await sleep(2000 * 2 ** i);
  }
}
async function save(url, path) {
  for (let i = 0; i < 4; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return writeFileSync(path, Buffer.from(await r.arrayBuffer()));
    } catch {}
    await sleep(1500 * 2 ** i);
  }
}

// Crello's print formats (its `format` labels), by id.
const CRELLO_PRINT = { 6: 'poster', 11: 'flyer', 13: 'postcard', 14: 'invitation', 20: 'poster', 21: 'card', 27: 'gift certificate', 30: 'business card', 31: 'book cover', 34: 'certificate', 39: 'coupon', 40: 'letterhead', 45: 'schedule planner', 46: 'invoice', 47: 'resume', 48: 'recipe card', 49: 'menu', 52: 'label', 53: 'newsletter', 54: 'brochure', 55: 'ticket', 56: 'proposal' };
const CRELLO_TYPES = ['svg', 'text', 'image', 'background', 'mask'];
const CRELLO_ALIGN = ['', 'left', 'centre', 'right'];
const CRELLO_CATEGORIES = ['holidaysCelebration', 'foodDrinks', 'fashionStyle', 'businessFinance', 'homeStuff', 'handcraftArt', 'beauty', 'leisureEntertainment', 'natureWildlife', 'educationScience', 'technology', 'medical', 'socialActivityCharity', 'sportExtreme', 'realEstateBuilding', 'travelsVacations', 'pets', 'religions', 'citiesPlaces', 'industry', 'transportation', 'kidsParents', 'all'];

function crelloRecord(r) {
  const n = r.length, els = [];
  for (let i = 0; i < n; i++) {
    els.push({
      kind: CRELLO_TYPES[r.type[i]], x: r.left[i], y: r.top[i], w: r.width[i], h: r.height[i], angle: r.angle[i], opacity: r.opacity[i],
      colours: r.color[i] ?? [], text: r.text[i] ?? '', font: r.font[i], size: r.font_size[i], bold: (r.font_bold[i] ?? []).some(Boolean),
      italic: (r.font_italic[i] ?? []).some(Boolean), textColours: [...new Set(r.text_color[i] ?? [])], align: CRELLO_ALIGN[r.text_align[i]] ?? '',
      caps: !!r.capitalize[i], leading: r.line_height[i], spacing: r.letter_spacing[i],
    });
  }
  return { source: 'crello', id: r.id, format: CRELLO_PRINT[r.format] ?? String(r.format), category: CRELLO_CATEGORIES[r.category] ?? '', title: r.title, keywords: r.keywords, width: r.canvas_width, height: r.canvas_height, elements: els };
}

// DocLayNet's labels (its COCO categories, 1-based).
const DLN = [null, 'caption', 'footnote', 'formula', 'list', 'footer', 'header', 'picture', 'section', 'table', 'text', 'title'];
function doclaynetRecord(r) {
  const m = r.metadata, scale = m.original_width / m.coco_width;
  const els = r.bboxes.map(([x, y, w, h], i) => ({
    kind: DLN[r.category_id[i]], x, y, w, h,
    cells: (r.pdf_cells[i] ?? []).map((c) => ({ x: c.bbox[0], y: c.bbox[1], w: c.bbox[2], h: c.bbox[3], text: c.text, font: c.font?.name ?? '', colour: c.font?.color ?? null })),
  }));
  // The image and boxes are the page stretched to a square; its size in points is the original's.
  return { source: 'doclaynet', id: m.page_hash.slice(0, 16), category: m.doc_category, collection: m.collection, file: m.original_filename, pageNo: m.page_no, pages: m.num_pages, width: m.coco_width, height: m.coco_height, pointsPerPixel: scale, originalWidth: m.original_width, originalHeight: m.original_height, elements: els };
}

async function fetchSource(source, out, want) {
  const dir = `${out}/${source}`;
  mkdirSync(`${dir}/pictures`, { recursive: true });
  const file = `${out}/${source}.jsonl`;
  const have = new Set(existsSync(file) ? readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).id) : []);
  let got = have.size;
  const take = async (url, toRecord, pictureOf, given = null) => {
    const j = given ?? await json(url);
    for (const { row } of j.rows ?? []) {
      if (got >= want) break;
      const rec = toRecord(row);
      if (have.has(rec.id)) continue;
      have.add(rec.id);
      const pic = pictureOf(row);
      if (pic) await save(pic, `${dir}/pictures/${rec.id}.jpg`);
      appendFileSync(file, `${JSON.stringify(rec)}\n`);
      got++;
    }
    return j;
  };
  if (source === 'crello') {
    // Every print design in validation and test, then train's, until `want` (the rows read in hundreds, the print
    // formats kept here: the server's filter was failing, 2026-11-07).
    for (const [split, total] of [['validation', 1852], ['test', 1971], ['train', 19479]]) {
      for (let offset = 0; offset < total && got < want; offset += 100) {
        const j = await json(`${API}/rows?dataset=cyberagent/crello&config=default&split=${split}&offset=${offset}&length=100`);
        j.rows = (j.rows ?? []).filter(({ row }) => CRELLO_PRINT[row.format]);
        await take(null, crelloRecord, (r) => r.preview?.src, j);
        console.log(`crello ${split} ${offset}: ${got} of ${want}`);
        await sleep(400);
      }
      if (got >= want) break;
    }
  } else {
    // Pages from across the validation split (100 at a time from evenly spaced places, so many documents).
    const total = 6489, chunks = Math.ceil(want / 100) + 2;
    for (let k = 0; k < chunks && got < want; k++) {
      const offset = Math.floor((k * (total - 100)) / Math.max(1, chunks - 1));
      await take(`${API}/rows?dataset=docling-project/DocLayNet-v1.2&config=default&split=validation&offset=${offset}&length=100`, doclaynetRecord, (r) => r.image?.src);
      console.log(`doclaynet ${offset}: ${got} of ${want}`);
      await sleep(500);
    }
  }
  console.log(`${source}: ${got} records in ${file}`);
}

// Pages fetched before their size in points was kept: the same rows read again for it.
async function patchSizes(out, want) {
  const file = `${out}/doclaynet.jsonl`, recs = readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const need = new Map(recs.filter((r) => !r.originalHeight).map((r) => [r.id, r]));
  const total = 6489, chunks = Math.ceil(want / 100) + 2;
  for (let k = 0; k < chunks && need.size; k++) {
    const offset = Math.floor((k * (total - 100)) / Math.max(1, chunks - 1));
    const j = await json(`${API}/rows?dataset=docling-project/DocLayNet-v1.2&config=default&split=validation&offset=${offset}&length=100`);
    for (const { row } of j.rows ?? []) {
      const r = need.get(row.metadata.page_hash.slice(0, 16));
      if (r) { r.originalWidth = row.metadata.original_width; r.originalHeight = row.metadata.original_height; need.delete(r.id); }
    }
    console.log(`sizes ${offset}: ${need.size} left`);
  }
  writeFileSync(file, recs.map((r) => JSON.stringify(r)).join('\n') + '\n');
}

const [cmd, source, out = 'runs/build/docschema', n = '2000'] = process.argv.slice(2);
if (cmd === 'fetch' && (source === 'crello' || source === 'doclaynet')) await fetchSource(source, out, Number(n));
else if (cmd === 'sizes') await patchSizes(source ?? 'runs/build/docschema', Number(out === 'runs/build/docschema' ? n : out));
else console.log('node scripts/doc_data.mjs fetch crello|doclaynet <out> <n>');
