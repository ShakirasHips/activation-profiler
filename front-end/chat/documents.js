// Documents from replies (2026-11-06): a question that asks for a document (a letter, a report, a CV, a spreadsheet,
// slides) gets its reply as a file, made here from the reply's Markdown with no server: Word (.docx), a spreadsheet
// (.xlsx), slides (.pptx) and PDF, each written by this module (zip.js for the three that are zips of XML). The page
// shows "Generating…" while the reply is written, then the file, to view in the browser (an HTML page of it, or the
// PDF itself) or save (the user: "it should just show up as a file and they can also view it in browser, and just
// say generating"). A follow-up about it ("add a section on food", "give it a camping theme") is the document again,
// and a request for a look gets one (themes.js).

import { parse, plain } from './md.js';
import { zip } from './zip.js';
import { FACES, RG, circle, clean, n2, pdfFile, pdfText, poly, rg, widthOf, wrap } from './pdf-kit.js';
import { CSS_FONTS, OFFICE_FONTS, asksForLook, designTheme, mix, palette, themeFor, topicLook } from './themes.js';
import { FORMS, formLook, formOf, frontMatter } from './forms.js';
import { formPdf, invoiceSums } from './layouts.js';
import { ART_ROOM, WORD_PICTURE_NS, artShapes, circle as circlePath, dmlShapes, iconFor, iconShapes, iconSvg, pdfShapes, svgShapes, wordPicture } from './pictures.js';

const WRITE = /\b(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|need|want|design|lay out|layout|typeset|style|render|redesign|do (?:me |us )?(?:a|an|some)|(?:can|could|may) (?:i|we) (?:have|get)|i'?d (?:like|love)|i would (?:like|love)|how about)\b/i;
const KINDS = [
  ['xlsx', /\b(spreadsheet|excel|xlsx|csv|workbook|budget sheet|timesheet|budgets?|(?:expense|spending|habit|workout|savings|bill) trackers?|trackers?|rotas?)\b/i],
  ['pptx', /\b(slides?|slide deck|deck|presentation|powerpoint|pptx|pitch deck)\b/i],
  ['pdf', /\b(pdf)\b/i],
  ['docx', /\b(letter|cover letter|resume|r[eé]sum[eé]|cv|curriculum vitae|report|essay|memo|minutes|contract|agreement|invoice|proposal|document|agendas?|magazines?|articles?|(?:event |conference )?program(?:me)?s?|(?:artist )?bios?|bio pages?|biograph(?:y|ies)|one-?pagers?|white ?papers?|case[- ]stud(?:y|ies)|portfolios?|newsletters?|cheat ?sheets?|fact ?sheets?|brochures?|tri-?folds?|leaflets?|design systems?|letterheads?|(?:in|as) (?:\d+|two|three|four|five|six) (?:themes|styles|designs|looks|versions)|features? (?:on|about)|editorials?|zines?|timetables?|planners?|chore (?:charts?|rotas?)|(?:workout|training|study|revision) (?:plans?|schedules?)|word (doc|document|file)|(?:in|as a|into) word\b(?! of)|docx|statement|notice|press release|job description|lesson plan|itinerary|recipe card|meal plan|checklist|template)\b/i],
];
// Printed pieces (2026-11-06; the user: "Create me some wedding invitations for Jayden & Conchita, this does not result
// in a pdf"): a PDF unless another kind is named, in the card layout and a look of their own (themes.js's designTheme).
const DESIGN = /\b(invitations?|invites?|save[- ]the[- ]dates?|(?:greeting|birthday|thank[- ]you|wedding|christmas|holiday|place|get[- ]well|anniversary|valentine'?s?|sympathy|congratulations|name|business|menu|rsvp) ?cards?|postcards?|flyers?|posters?|certificates?|brochures?|leaflets?|order of service|bookmarks?|gift tags?|name tags?|menus?|announcements?|signs?(?!\s+(?:up|in|of|off|out|for me)\b)|printables?|colou?ring (?:pages?|sheets?))\b/i;
// A printed piece asked for with no verb: the message leads with it ("Christmas card for my grandma", "a flyer for my
// bake sale"), not someone's news of one ("I got a lovely Christmas card from my grandma").
const BARE = new RegExp(`^\\s*(?!(?:i|we|she|he|they|you|it|my \\w+ (?:sent|gave|got|made))\\b)(?:(?:a|an|some|the|my)\\s+)?(?:[\\w'&-]+\\s+){0,3}?${DESIGN.source.replace(/^\\b/, '')}`, 'i');
// Questions about documents, not for one ("what is a cover letter?", "how do I write a CV?"); "can you write me a
// CV?" is for one.
const ASKING = /^\s*(what|how|why|when|where|which|who|is|are|does|do|should)\b/i;
// Work on text the person has (pasted, or theirs already): answered in the chat ("make my essay intro better: …").
const EDITING = /\b(better|improve|proofread|check|fix|correct|rewrite|reword|rephrase|shorten|feedback on|review)\b/i;

// A request for a picture ("draw a cat", "make me a logo for my bakery"): the model draws it as SVG (the user: "can
// we add 2d images?"). Not "draw up a contract" or "draw conclusions".
const DRAW = /^\s*(?:please\s+)?(?:(?:can|could|would|will) you\s+)?(?:please\s+)?(?:draw|sketch|illustrate|paint|doodle)\b(?!\s+(?:up|on|from|upon|conclusions?|attention|inspiration|comparisons?|the line|a line between|lines between|blood|straws))/i;
const PICTURE = /\b(?:make|create|generate|design|produce|give me|i(?: want| need|'d like|'d love| would like| would love)|(?:can|could) i (?:have|get))\s+(?:me\s+|us\s+)?(?:a|an|some|the|my)?\s*(?:[\w-]+\s+){0,3}?(?:pictures?|images?|drawings?|illustrations?|logos?|icons?|svgs?|cartoons?|stickers?|avatars?|clip ?art|graphics?|emblems?|badges?|mascots?|portraits?|doodles?)\b/i;

/** The kind of document `question` asks for ('docx', 'xlsx', 'pptx', 'pdf', or 'svg' for a picture), or null for an
 *  ordinary question. */
export function documentKind(question) {
  const q = String(question ?? '');
  if (ASKING.test(q)) return null;
  if (WRITE.test(q) && !EDITING.test(q)) for (const [kind, re] of KINDS) if (re.test(q)) return kind;
  if ((WRITE.test(q) || BARE.test(q)) && DESIGN.test(q)) return 'pdf';
  if (DRAW.test(q) || PICTURE.test(q)) return 'svg';
  return null;
}

// A follow-up about the document just made ("can you adjust the style of the document to give it kind of a camping
// theme", "add a section on food", "make it shorter", "now as slides"): the reply is the document written again.
// Asked to restyle a PDF, the chat took it for an ordinary question, the model wasn't told its reply becomes the
// file, and it wrote "I cannot directly generate a downloadable .pdf file" (2026-11-06).
const REVISE = /\b(move|put|place|centre|center|align|swap|hide|show|enlarge|shrink|resize|bigger|smaller|adjust(?:ing)?|chang(?:e|ing)|edit(?:ing)?|updat(?:e|ing)|revis(?:e|ing)|rewrit(?:e|ing)|redo|re-do|add(?:ing)?|remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|includ(?:e|ing)|shorten(?:ing)?|lengthen(?:ing)?|expand(?:ing)?|extend(?:ing)?|cut(?:ting)?|trim(?:ming)?|fix(?:ing)?|turn(?:ing)?|convert(?:ing)?|put(?:ting)?|reformat|format|shorter|longer|simpler|replac(?:e|ing)|swap(?:ping)?|renam(?:e|ing)|translat(?:e|ing)|simplify|tweak|improv(?:e|ing)|modify|reword|rephrase|polish|tailor|reorder|sort|split|merg(?:e|ing)|combin(?:e|ing)|instead|mak(?:e|ing) (?:it|this|that|them|the|these|those|each|every|all|my|a bit|some))\b|\btoo (?:long|short|much|many|plain|boring|busy|wordy|formal|casual|bland|dull)\b/i;
// A question about it ("is there anything I've missed?") is answered as one; "what about adding a map?" isn't one.
const ASKING_BACK = /^\s*(what|how|why|when|where|which|who|is|are|does|do|should)\b(?!\s+about\b)/i;
// Thanks, which may name the look ("love the colours") without asking for another.
// What is said of the document before, which asks for it better ("the formatting of the document can be better", "this
// looks bad", "tidy it up": the user's went to the chat, 2026-11-07).
const FEEDBACK = /\b(format+(?:ing|ed)?|layout|laid out|design|spacing|looks?|looking|style|presentation)\b[^.?!]*\b(better|nicer|improved?|bad|ugly|plain|boring|off|wrong|messy|cluttered|cramped|weird|odd|poor|meh)\b|\b(tidy|neaten|clean|smarten|spruce)\b[^.?!]*\bup\b|\b(polish|improve|prettier|nicer|neater|cleaner|tidier|more professional)\b|\b(looks?|it'?s|that'?s) (?:bad|ugly|messy|boring|plain|off|wrong)\b/i;
// Words that change what a document says, not how it looks: with one, a follow-up is written again by the model.
const CONTENT = /\b(?:this|it) is (?:in|for|at|during|now)\b|\bit'?s (?:in|for|at|during|now)\b|\b(add(?:ing)?|write|include|mention|say|says|rename|replace|fix|spell(?:ing)?|correct|re-?word|rephrase|translate|longer|shorter|expand|shorten|summari[sz]e|instead|wording|text|date|time|venue|address|names?|rsvp|dress|menu|price|section|paragraph|sentence|line|greeting|message|signed?|from|to say|to read)\b/i;
const THANKS = /^\s*(thanks|thank you|cheers|great|perfect|nice|awesome|lovely|love (?:it|this|the)|looks good|that'?s (?:great|perfect|good|nice))\b/i;
// A file kind a follow-up names ("as slides", "put it in a spreadsheet"); "the document" names none.
const FORMATS = [
  ['xlsx', /\b(spreadsheet|excel|xlsx|csv|workbook)\b/i],
  ['pptx', /\b(slides?|slide deck|deck|presentation|powerpoint|pptx)\b/i],
  ['pdf', /\bpdf\b/i],
  ['docx', /\b(word (?:doc|document|file)|docx|ms word|microsoft word|(?:into|in|as a?) word)\b/i],
];

/**
 * What a question asks for, given the turn before it (`prev`, this function's answer for the question before, or
 * null): { kind, revise (the document before, written again), about (the request that made it), theme (themes.js's
 * themeFor) }, or null for an ordinary question.
 */
export function documentTurn(question, prev = null) {
  const q = String(question ?? '');
  // A kind of file named for the one before ("now as slides", "as a PDF", "put it in a spreadsheet").
  const convert = FORMATS.some(([, re]) => re.test(q)) && /\b(it|this|that|these|them|as|into|instead|now|same)\b/i.test(q);
  if (prev && !ASKING_BACK.test(q) && (REVISE.test(q) || FEEDBACK.test(q) || convert || (asksForLook(q) && !THANKS.test(q)))) {
    // A picture stays a picture ("make it blue", "add a hat"), and has no look of the page's: it is drawn as asked.
    if (prev.kind === 'svg') return { kind: 'svg', revise: true, about: prev.about, theme: null };
    const kind = FORMATS.find(([, re]) => re.test(q))?.[0] ?? prev.kind;
    // Its form (forms.js) kept while it is a PDF or Word document.
    const turn = withForm({ kind, revise: true, about: prev.about, theme: themeFor(q, prev.theme, prev.about), form: kind === 'pdf' || kind === 'docx' ? prev.form ?? null : null });
    // Only its look changed ("make the heart black", "move the heart to the bottom"): the reply before laid out again,
    // without the model (the user's "move the heart to the bottom" had the 0.8B think 43 s and write its text twice).
    return kind === prev.kind && !CONTENT.test(q) && JSON.stringify(turn.theme) !== JSON.stringify(prev.theme) ? { ...turn, restyle: true } : turn;
  }
  const kind = documentKind(q);
  if (!kind) return null;
  // A printed piece is laid out as a card, in a look of its own even unasked.
  const theme = kind === 'svg' ? null : kind !== 'xlsx' && kind !== 'pptx' && DESIGN.test(q) ? { ...designTheme(q), piece: pieceOf(q) } : themeFor(q, null, q);
  return withForm({ kind, revise: false, about: q, theme, form: formOf(q, kind) }, q);
}

// A turn with a form (forms.js): as the file the form is usually wanted as where none was named (an invoice, a recipe
// or an itinerary a PDF; a CV or a letter Word, which people edit), in the form's own look where none was asked for.
function withForm(turn, q = '') {
  // A request to design or lay something out, or for a look, is a PDF unless Word is named: a Word file can't hold the
  // design (2026-11-07, the user's list of design tests: "the way we guess if it is a document is not working").
  if (!turn.revise && turn.kind === 'docx' && !/\b(word|docx|doc|editable)\b/i.test(q) && (/\b(design|lay ?out|style|styled|typeset|render|printable|print|brochure|poster|page|one-?pager|themes?|mode)\b/i.test(q) || turn.theme)) turn = { ...turn, kind: 'pdf' };
  if (!turn.form) return turn;
  const prefer = FORMS[turn.form].prefer ?? 'pdf';
  if (!turn.revise && turn.kind !== prefer && !/\b(pdf|word|docx|doc)\b/i.test(q)) turn = { ...turn, kind: prefer };
  if (turn.theme) return turn;
  const look = topicLook(turn.about) ?? formLook(turn.form);
  return look ? { ...turn, theme: { name: look, main: null, accent: null, pictures: true } } : turn;
}

/** The turn for a question whose kind the model chose (chat-model.js's formatOf): as documentTurn makes it. */
export function judgedTurn(question, kind, form = undefined) {
  const q = String(question ?? '');
  if (!kind || kind === 'chat') return null;
  // The model's choice of form too (ChatSession.documentOf), where it made one, before the lists' (as measured).
  const chosen = form && (kind === 'pdf' || kind === 'docx') ? form : null;
  // A printed piece the judge called a Word document is made as the PDF card it is everywhere else.
  if (kind === 'docx' && DESIGN.test(q)) kind = 'pdf';
  const theme = kind === 'svg' ? null : kind !== 'xlsx' && kind !== 'pptx' && DESIGN.test(q) ? { ...designTheme(q), piece: pieceOf(q) } : themeFor(q, null, q);
  return withForm({ kind, revise: false, about: q, theme, form: chosen ?? formOf(q, kind) }, q);
}

/** Whether a request is for a printed piece (an invitation, a card, a poster), laid out as a card. */
export const isPrintPiece = (question) => DESIGN.test(String(question ?? ''));
// Which kind of printed piece, for what the model is told to write (chat-worker.js's PIECES): a Christmas card for
// grandma came back as an invitation with [Date], [Time] and [Location] (2026-11-06).
const PIECES = [
  ['invitation', /\b(invitations?|invites?|save[- ]the[- ]dates?|rsvp)\b/i], ['certificate', /\bcertificates?\b/i], ['menu', /\bmenus?\b/i],
  ['card', /\b(cards?|postcards?)\b/i], ['poster', /\b(posters?|flyers?|leaflets?|signs?|brochures?|printables?|announcements?)\b/i],
];
/** The kind of printed piece a request is for ('invitation', 'card', 'poster', 'certificate', 'menu'), or null. */
export const pieceOf = (question) => (DESIGN.test(String(question ?? '')) ? PIECES.find(([, re]) => re.test(question))?.[0] ?? 'poster' : null);

/** documentTurn for each of a conversation's questions, in order; `judged[i]`, where the model chose the kind of the
 *  i-th ('chat' or a kind of file), is taken as it is. */
export function documentTurns(questions, judged = []) {
  const out = [];
  // A judged turn: its kind, or { kind, form } where the model chose a form too.
  questions.forEach((q, i) => out.push(judged[i] !== undefined && judged[i] !== null ? judgedTurn(q, judged[i].kind ?? judged[i], judged[i].form) : documentTurn(q, out.at(-1) ?? null)));
  return out;
}

// A message that may want a file though the lists above name none ("make me a handout", "is it possible to make me a
// CV?", "something I can print"): the model is asked (chat-model.js's formatOf). Others, most of the chat, aren't.
const MIGHT = /\b(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|need|want|would like|'d like|'d love|design|lay out|layout|typeset|style|render|redesign|draw|sketch|print|printable|turn|convert|save|download|export|keep track|track|plan|organi[sz]e|set up|show)\b/i;
// A few words wanted in the chat, whatever the verb ("create a strong password for me": the judge said Word).
const SHORT = /\b(passwords?|passphrases?|usernames?|slogans?|taglines?|captions?|nicknames?|names? for|titles? for|hashtags?|bios?|one-liners?)\b/i;
/** Whether to ask the model what a message wants back, the lists having named no kind of file. */
// A question ("what should I write in a Christmas card?") is answered, never made a file; "is it possible to make me a
// CV?" and "can you…" are asked as requests.
const QUESTION = /^\s*(what|how|why|when|where|which|who|whose|should)\b/i;
export const mightWantFile = (question) => {
  const q = String(question ?? '');
  return (MIGHT.test(q) || DESIGN.test(q)) && !SHORT.test(q) && !QUESTION.test(q);
};

/** What the page says of a kind, and while it is written. */
export const KIND_NAMES = { docx: 'Word document', xlsx: 'spreadsheet', pptx: 'slides', pdf: 'PDF', svg: 'picture' };
export const writingText = (kind) => (kind === 'svg' ? 'Drawing the picture…' : `Generating the ${KIND_NAMES[kind]}…`);

/** A file name for the document: the reply's first heading, else the question's words, as a slug, with the kind's extension. */
export function documentName(kind, markdown, question) {
  // The reply's title: a heading it opens with (a heading further down is a section's). A picture: what was asked
  // for ("draw a cat wearing a hat": cat-wearing-a-hat.svg).
  const blocks = kind === 'svg' ? [] : parse(markdown);
  const heading = blocks[0]?.type === 'heading' ? blocks[0] : null;
  let base = heading ? plain(heading.runs) : String(question ?? '').replace(/^\s*(please\s+)?(((is|would) it (be )?possible (for you )?to|(can|could|would|will) you|i'?d like (you )?to|i would like (you )?to|i need you to|help me)\s+)?(please\s+)?(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|i need|i want|draw|sketch|illustrate|paint|doodle|design)\s+(me\s+|us\s+|for (?:me|us)\s+)?((a|an|the|my|some)\s+)?((simple|quick|little|cute|small)\s+)?((picture|image|drawing|illustration|sketch|cartoon|painting|svg)\s+(of\s+)?((a|an|the|my|some)\s+)?)?/i, '');
  base = base.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').split('-').slice(0, 6).join('-') || 'document';
  return `${base}.${kind}`;
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[c]);

// --- Checklists ---

// A request for a checklist (2026-11-07; the user's "camping check list pdf … for a school camp" came back as advice under
// bullets): its items get boxes whether the model wrote them or not, short ones in two columns, and the model is told
// to write one (chat-worker.js).
const CHECKLIST = /\b(check ?lists?|packing lists?|to-?do lists?|tick ?lists?|shopping lists?|kit lists?|gear lists?|what to (?:pack|bring|take))\b/i;
/** Whether a request (or the request a follow-up is about) is for a checklist. */
export const isChecklist = (q) => CHECKLIST.test(String(q ?? ''));
// Every bulleted item given a box ("- Tent" → "- [ ] Tent"); numbered steps, items with one already, and what is under
// a heading of things not to do or bring ("Please do not bring") kept as they are.
export function boxItems(markdown) {
  let not = false;
  return String(markdown).split('\n').map((l) => {
    if (/^\s*#{1,6}\s/.test(l)) not = /\b(not|don'?t|never|avoid|leave (?:at home|behind)|banned|forbidden)\b/i.test(l);
    return not ? l : l.replace(/^(\s*)[-*+•]\s+(?!\[[ xX✓✔]?\]|[☐□❏❑☑☒✓✔✅■])/u, '$1- [ ] ');
  }).join('\n');
}

// A checklist item's box before its text: "[ ]", "[x]", "☐", "☑", "✓" (the models write all of these).
const BOX = /^\s*(?:\[([ xX✓✔]?)\]|([☐□❏❑])|([☑☒✓✔✅■]))\s*/u;
/** A checkbox at the start of `text`: { done, rest (the text after it) }, or null. */
export function checkbox(text) {
  const m = BOX.exec(text);
  return m ? { done: !!(m[1]?.trim() || m[3]), rest: text.slice(m[0].length) } : null;
}
// Runs that start with a checkbox: { done, runs (without it) }, or null.
function boxed(rs) {
  const first = rs?.[0];
  if (!first || first.c) return null;
  const b = checkbox(first.t);
  return b ? { done: b.done, runs: [{ ...first, t: b.rest }, ...rs.slice(1)].filter((r, i) => i || r.t) } : null;
}

// The Markdown as blocks, with a paragraph of checkbox lines ("☐ Tent" on each) as a list of them.
function blocksOf(markdown) {
  return parse(markdown).map((b) => {
    if (b.type !== 'para') return b;
    if (b.lines.every((l) => boxed(l))) return { type: 'list', ordered: false, start: 1, items: b.lines.map((l) => ({ lines: [l], sub: null })) };
    // A quote ("> Happy Holidays…", and a bare ">" between its paragraphs): its text without the marks, set apart
    // (the PDF printed the marks, 2026-11-06).
    if (b.lines.every((l) => /^\s*>/.test(l[0]?.t ?? ''))) {
      const lines = b.lines.map((l) => [{ ...l[0], t: l[0].t.replace(/^\s*>\s?/, '') }, ...l.slice(1)].filter((r, i) => i || r.t)).filter((l) => plain(l).trim());
      return lines.length ? { type: 'quote', lines } : { type: 'skip' };
    }
    return b;
  });
}

// The title and subtitle a themed document opens with: a first heading, and a short line under it ("One Week of
// Adventure Awaits"); `at`: the first block after them.
function opening(blocks) {
  if (blocks[0]?.type !== 'heading') return { title: null, sub: null, at: 0 };
  const next = blocks[1];
  // Not a greeting ("Dear Grandma,"): that is the piece's first line.
  const line = next?.type === 'para' && next.lines.length === 1 ? plain(next.lines[0]) : '';
  const sub = line && line.length <= 90 && !/^\s*(dear|to|hi|hello|hey)\b/i.test(line) ? line : null;
  return { title: plain(blocks[0].runs), sub, at: sub ? 2 : 1 };
}

// An emoji the model put before a heading: left out where the heading has an icon of its own.
const LEADING_EMOJI = /^[\s\p{Extended_Pictographic}\u{1F3FB}-\u{1F3FF}\uFE0F\u200D]+/u;
const bare = (rs) => (rs.length ? [{ ...rs[0], t: rs[0].t.replace(LEADING_EMOJI, '') }, ...rs.slice(1)].filter((r, i) => i || r.t) : rs);
const bareText = (s) => String(s).replace(LEADING_EMOJI, '');
// The width of Word's text on A4 with inch margins, in points.
const WORD_WIDTH = (11906 - 2 * 1440) / 20;

// --- Word ---

const SYMBOL = '<w:rFonts w:ascii="Segoe UI Symbol" w:hAnsi="Segoe UI Symbol" w:cs="Segoe UI Symbol"/>';
const officeFont = (kind) => `<w:rFonts w:ascii="${OFFICE_FONTS[kind]}" w:hAnsi="${OFFICE_FONTS[kind]}" w:cs="${OFFICE_FONTS[kind]}"/>`;
const BORDER = { solid: 'single', dashed: 'dashed', double: 'double' };

// A run's properties in the order Word's schema wants them; `bold` and `colour` for every run (a table's header).
function docxRuns(rs, { bold = false, colour = null } = {}) {
  return rs.map((r) => {
    const props = [r.c ? '<w:rStyle w:val="Code"/>' : '', r.b || bold ? '<w:b/>' : '', r.i ? '<w:i/>' : '', colour ? `<w:color w:val="${colour}"/>` : ''].join('');
    return `<w:r>${props ? `<w:rPr>${props}</w:rPr>` : ''}<w:t xml:space="preserve">${esc(r.t)}</w:t></w:r>`;
  }).join('');
}
const docxPara = (inner, style = '', num = '') => `<w:p>${style || num ? `<w:pPr>${style ? `<w:pStyle w:val="${style}"/>` : ''}${num}</w:pPr>` : ''}${inner}</w:p>`;
const docxLines = (lines) => lines.map((l) => docxRuns(l)).join('<w:r><w:br/></w:r>');

function docxList(list, level, out, t) {
  const numId = list.ordered ? 2 : 1;
  for (const it of list.items) {
    const box = boxed(it.lines[0]);
    if (box) {
      // A checklist item: its box in place of a bullet, the text at the list's indent.
      const mark = `<w:r><w:rPr>${SYMBOL}${t.name !== 'plain' ? `<w:color w:val="${t.box}"/>` : ''}</w:rPr><w:t>${box.done ? '☒' : '☐'}</w:t></w:r><w:r><w:tab/></w:r>`;
      out.push(`<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:ind w:left="${720 + 360 * level}" w:hanging="360"/></w:pPr>${mark}${docxLines([box.runs, ...it.lines.slice(1)])}</w:p>`);
    } else out.push(docxPara(docxLines(it.lines), 'ListParagraph', `<w:numPr><w:ilvl w:val="${level}"/><w:numId w:val="${numId}"/></w:numPr>`));
    if (it.sub) docxList(it.sub, Math.min(level + 1, 8), out, t);
  }
}

function docxBody(blocks, t, ids) {
  const themed = t.name !== 'plain', out = [];
  let at = 0;
  if (themed) {
    // A themed document's title (and the line under it) in the look's banner, its picture under them (a paragraph
    // of the banner's colour too, so the three are one box).
    const o = opening(blocks);
    if (o.title !== null) out.push(docxPara(docxRuns([{ t: t.pictures ? bareText(o.title) : o.title }]), 'Title'));
    if (o.sub !== null) out.push(docxPara(docxRuns([{ t: o.sub }]), 'Subtitle'));
    if (o.title !== null && t.pictures && t.band && t.art) {
      const h = Math.max(ART_ROOM[t.art] ?? 0, 34);
      out.push(docxPara(wordPicture(artShapes(t, WORD_WIDTH, h), ([x, y]) => [x, h - y], WORD_WIDTH, h, ids()), 'Banner'));
    }
    at = o.at;
  }
  for (const b of blocks.slice(at)) {
    if (b.type === 'heading') {
      // A section's icon before it, lowered to sit on the text.
      const lvl = Math.min(b.level, 3), icon = t.pictures && lvl <= 2 ? iconFor(plain(b.runs), t.name) : null, size = lvl === 1 ? 20 : 17;
      const pic = icon ? `${wordPicture(iconShapes(icon, t.icon), ([x, y]) => [(x * size) / 100, (y * size) / 100], size, size, ids(), `<w:rPr><w:position w:val="-${Math.round(size * 0.45)}"/></w:rPr>`)}<w:r><w:t xml:space="preserve">  </w:t></w:r>` : '';
      out.push(docxPara(pic + docxRuns(icon ? bare(b.runs) : b.runs), `Heading${lvl}`));
    }
    else if (b.type === 'para') out.push(docxPara(docxLines(b.lines)));
    else if (b.type === 'quote') out.push(docxPara(docxLines(b.lines), 'Quote'));
    else if (b.type === 'list') docxList(b, 0, out, t);
    else if (b.type === 'code') out.push(...b.code.split('\n').map((l) => docxPara(docxRuns([{ t: l, c: true }]), 'CodeBlock')));
    else if (b.type === 'rule') out.push(`<w:p><w:pPr><w:pBdr><w:bottom w:val="${themed ? BORDER[t.rule] ?? 'single' : 'single'}" w:sz="4" w:space="1" w:color="${themed ? t.line : '999999'}"/></w:pBdr></w:pPr></w:p>`);
    else if (b.type === 'table') {
      const cols = Math.max(b.head.length, ...b.rows.map((r) => r.length));
      const cell = (rs, head, zebra) => {
        const box = boxed(rs);
        const fill = head && themed ? t.tableHead : zebra ? t.zebra : null;

        const mark = box ? `<w:r><w:rPr>${SYMBOL}${themed ? `<w:color w:val="${t.box}"/>` : ''}</w:rPr><w:t xml:space="preserve">${box.done ? '☒' : '☐'} </w:t></w:r>` : '';
        return `<w:tc><w:tcPr><w:tcW w:w="${Math.floor(9000 / cols)}" w:type="dxa"/>${fill ? `<w:shd w:val="clear" w:color="auto" w:fill="${fill}"/>` : ''}</w:tcPr>${docxPara(mark + docxRuns(box ? box.runs : rs, { bold: head, colour: head && themed ? t.tableHeadInk : null }))}</w:tc>`;
      };
      const row = (r, head, k) => `<w:tr>${Array.from({ length: cols }, (_, i) => cell(r[i] ?? [], head, themed && t.zebra && k % 2 === 1)).join('')}</w:tr>`;
      out.push(`<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblBorders>${['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((s) => `<w:${s} w:val="single" w:sz="4" w:space="0" w:color="${themed ? t.line : '999999'}"/>`).join('')}</w:tblBorders></w:tblPr>${row(b.head, true, 0)}${b.rows.map((r, k) => row(r, false, k)).join('')}</w:tbl>`);
    }
  }
  return out.join('');
}

const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
// The styles: the plain look as before, a themed one with its typefaces, colours, a rule under section headings
// and the title in its banner (borders of the banner's colour pad it).
function docxStyles(t) {
  const themed = t.name !== 'plain';
  const colour = (c) => (themed ? `<w:color w:val="${c}"/>` : '');
  const headFont = themed ? officeFont(t.headFont) : '';
  const caps = t.upper ? '<w:caps/>' : '';
  const rule = themed && t.rule ? `<w:pBdr><w:bottom w:val="${BORDER[t.rule]}" w:sz="${t.rule === 'double' ? 6 : 8}" w:space="4" w:color="${t.accent}"/></w:pBdr>` : '';
  const pad = (c) => ['top', 'left', 'bottom', 'right'].map((s) => `<w:${s} w:val="single" w:sz="96" w:space="0" w:color="${c}"/>`).join('');
  const title = !themed ? '' : t.band
    ? `<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>${t.card ? '<w:jc w:val="center"/>' : ''}</w:pPr><w:rPr>${headFont}<w:b/>${caps}<w:color w:val="${t.bandInk}"/><w:sz w:val="52"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="0" w:after="0"/>${t.card ? '<w:jc w:val="center"/>' : ''}</w:pPr><w:rPr><w:i/><w:color w:val="${t.bandInk}"/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Banner"><w:name w:val="Banner"/><w:basedOn w:val="Normal"/><w:pPr><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="120" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:style>`
    : `<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:pBdr><w:bottom w:val="double" w:sz="6" w:space="6" w:color="${t.accent}"/></w:pBdr><w:spacing w:before="0" w:after="120"/><w:jc w:val="center"/></w:pPr><w:rPr>${headFont}${caps}<w:color w:val="${t.head}"/><w:sz w:val="56"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="0" w:after="240"/><w:jc w:val="center"/></w:pPr><w:rPr><w:i/><w:color w:val="${t.accent}"/><w:sz w:val="26"/></w:rPr></w:style>`;
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="${W}">
<w:docDefaults><w:rPrDefault><w:rPr>${officeFont(themed ? t.bodyFont : 'sans')}${colour(t.ink)}<w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>${t.card ? '<w:pPr><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="26"/></w:rPr>' : ''}</w:style>
${title}
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/>${rule}<w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr>${headFont}<w:b/>${caps}${colour(t.head)}<w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/>${rule}<w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr>${headFont}<w:b/>${caps}${colour(t.head)}<w:sz w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="2"/></w:pPr><w:rPr>${headFont}<w:b/>${colour(t.head)}<w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:pPr><w:pBdr><w:left w:val="single" w:sz="12" w:space="8" w:color="${themed ? t.line : 'BBBBBB'}"/></w:pBdr><w:ind w:left="400"/></w:pPr><w:rPr><w:i/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="60"/><w:ind w:left="720"/>${t.card ? '<w:jc w:val="left"/>' : ''}</w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="CodeBlock"><w:name w:val="Code Block"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0"/><w:shd w:val="clear" w:color="auto" w:fill="${themed ? mix(t.paper, t.ink, 0.06) : 'F2F2F2'}"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
<w:style w:type="character" w:styleId="Code"><w:name w:val="Code"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblCellMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>`;
}
// The bullets: the plain look's, or the look's shape in its colour (a pine is the heading's green).
const BULLET_CHAR = { dot: '•', tri: '▲', diamond: '◆', square: '■' };
function docxNumbering(t) {
  const shape = t.name !== 'plain' && t.bullet ? t.bullet : null;
  const bullet = (l) => {
    if (!shape) return { text: l % 2 ? 'o' : '•', rpr: l % 2 ? '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/></w:rPr>' : '' };
    return { text: l % 2 ? '–' : BULLET_CHAR[shape], rpr: `<w:rPr>${shape === 'dot' || l % 2 ? '' : SYMBOL}<w:color w:val="${t.bulletColour}"/>${shape === 'dot' || l % 2 ? '' : '<w:sz w:val="16"/>'}</w:rPr>` };
  };
  const number = shape ? `<w:rPr><w:b/><w:color w:val="${t.accent}"/></w:rPr>` : '';
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="${W}">
<w:abstractNum w:abstractNumId="0">${Array.from({ length: 9 }, (_, l) => `<w:lvl w:ilvl="${l}"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="${bullet(l).text}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 + 360 * l}" w:hanging="360"/></w:pPr>${bullet(l).rpr}</w:lvl>`).join('')}</w:abstractNum>
<w:abstractNum w:abstractNumId="1">${Array.from({ length: 9 }, (_, l) => `<w:lvl w:ilvl="${l}"><w:start w:val="1"/><w:numFmt w:val="${l % 3 === 1 ? 'lowerLetter' : l % 3 === 2 ? 'lowerRoman' : 'decimal'}"/><w:lvlText w:val="%${l + 1}."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 + 360 * l}" w:hanging="360"/></w:pPr>${number}</w:lvl>`).join('')}</w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
</w:numbering>`;
}

/** A Word file of the Markdown, as bytes; `theme`: themes.js's themeFor (null: the plain look). */
export function docx(markdown, theme = null) {
  const t = palette(theme), themed = t.name !== 'plain';
  let pictures = 0;
  const body = docxBody(blocksOf(markdown), t, () => ++pictures);
  // A themed page: its colour (shown with displayBackgroundShape in the settings) and its frame.
  const background = themed && t.paper !== 'FFFFFF' ? `<w:background w:color="${t.paper}"/>` : '';
  const frame = themed && t.frame ? `<w:pgBorders w:offsetFrom="page">${['top', 'left', 'bottom', 'right'].map((s) => `<w:${s} w:val="${BORDER[t.frame]}" w:sz="${t.frame === 'double' ? 4 : 8}" w:space="24" w:color="${t.line}"/>`).join('')}</w:pgBorders>` : '';
  const document = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="${W}" ${WORD_PICTURE_NS}>${background}<w:body>${body}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>${frame}</w:sectPr></w:body></w:document>`;
  return zip([
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/></Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>` },
    { name: 'word/_rels/document.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/></Relationships>` },
    { name: 'word/document.xml', data: document },
    { name: 'word/styles.xml', data: docxStyles(t) },
    { name: 'word/numbering.xml', data: docxNumbering(t) },
    { name: 'word/settings.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="${W}">${background ? '<w:displayBackgroundShape/>' : ''}</w:settings>` },
  ]);
}

// --- The view in the browser: an HTML page of the document ---

const htmlRuns = (rs) => rs.map((r) => {
  let t = esc(r.t);
  if (r.c) t = `<code>${t}</code>`;
  if (r.b) t = `<strong>${t}</strong>`;
  if (r.i) t = `<em>${t}</em>`;
  return t;
}).join('');
const htmlLines = (lines) => lines.map(htmlRuns).join('<br>');
const htmlBox = (done) => `<span class="box${done ? ' done' : ''}" role="img" aria-label="${done ? 'done' : 'to do'}"></span>`;
const htmlCell = (rs) => {
  const box = boxed(rs);
  return box ? `${htmlBox(box.done)}${htmlRuns(box.runs)}` : htmlRuns(rs);
};
function htmlList(list) {
  const tag = list.ordered ? 'ol' : 'ul';
  return `<${tag}${list.ordered && list.start !== 1 ? ` start="${list.start}"` : ''}>${list.items.map((it) => {
    const box = boxed(it.lines[0]);
    const inner = box ? `${htmlBox(box.done)}${htmlLines([box.runs, ...it.lines.slice(1)])}` : htmlLines(it.lines);
    return `<li${box ? ' class="check"' : ''}>${inner}${it.sub ? htmlList(it.sub) : ''}</li>`;
  }).join('')}</${tag}>`;
}
function htmlBlocks(blocks, t) {
  return blocks.map((b) => {
    if (b.type === 'heading') {
      const lvl = Math.min(b.level, 3), icon = t.pictures && lvl <= 2 ? iconFor(plain(b.runs), t.name) : null;
      return `<h${lvl}>${icon ? iconSvg(icon, t.icon) : ''}${htmlRuns(icon ? bare(b.runs) : b.runs)}</h${lvl}>`;
    }
    if (b.type === 'para') return `<p>${htmlLines(b.lines)}</p>`;
    if (b.type === 'quote') return `<blockquote>${htmlLines(b.lines)}</blockquote>`;
    if (b.type === 'list') return htmlList(b);
    if (b.type === 'code') return `<pre><code>${esc(b.code)}</code></pre>`;
    if (b.type === 'table') return `<table><thead><tr>${b.head.map((c) => `<th>${htmlCell(c)}</th>`).join('')}</tr></thead><tbody>${b.rows.map((r) => `<tr>${r.map((c) => `<td>${htmlCell(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    if (b.type === 'rule') return '<hr>';
    return '';
  }).join('\n');
}

const PAGE_CSS = `
  :root { color-scheme: light; }
  body { margin: 0; padding: 32px 16px; background: #e9e7e2; font: 15px/1.55 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
  hr { border: 0; border-top: 1px solid #bbb; margin: 16px 0; }
  .page { max-width: 720px; margin: 0 auto; background: #fff; padding: 64px 72px; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); min-height: 900px; box-sizing: border-box; }
  h1 { font-size: 1.8em; margin: 0 0 16px; } h2 { font-size: 1.35em; margin: 24px 0 8px; } h3 { font-size: 1.1em; margin: 18px 0 6px; }
  p { margin: 0 0 11px; } ul, ol { margin: 0 0 11px; padding-left: 28px; } li { margin: 2px 0; }
  li.check { list-style: none; margin-left: -1.35em; }
  blockquote { margin: 0 0 11px; padding: 2px 0 2px 14px; border-left: 3px solid #bbb; font-style: italic; }
  .box { display: inline-block; width: 0.78em; height: 0.78em; border: 1.5px solid currentColor; border-radius: 2px; margin-right: 0.55em; vertical-align: -0.08em; background: #fff; position: relative; box-sizing: border-box; }
  .box.done::after { content: ''; position: absolute; left: 0.2em; top: -0.05em; width: 0.25em; height: 0.5em; border: solid currentColor; border-width: 0 2px 2px 0; transform: rotate(45deg); }
  code { font: 0.92em Consolas, Menlo, monospace; background: #f2f2f2; padding: 0 3px; }
  pre { background: #f2f2f2; padding: 10px 12px; overflow: auto; } pre code { background: none; padding: 0; }
  table { border-collapse: collapse; margin: 0 0 14px; width: 100%; } th, td { border: 1px solid #999; padding: 4px 8px; text-align: left; vertical-align: top; } th { background: #f4f4f4; }
  @media (max-width: 600px) { body { padding: 12px 8px; } .page { padding: 28px 20px; min-height: 0; } }
  @media print { body { background: #fff; padding: 0; } .page { box-shadow: none; padding: 0; max-width: none; } }
`;
// A look's page, over the plain one: its paper, typefaces and colours, the title in its banner.
function themeCss(t) {
  if (t.name === 'plain') return '';
  // The frame under the banner (an outline would be drawn over it).
  const frame = t.frame ? `.page::before { content: ''; position: absolute; inset: 18px; border: ${t.frame === 'double' ? '3px double' : `1.5px ${t.frame}`} #${t.line}; pointer-events: none; }` : '';
  const marker = { tri: '▲', diamond: '◆', square: '■' }[t.bullet];
  const rule = t.rule ? `border-bottom: ${t.rule === 'double' ? '3px double' : `2px ${t.rule}`} #${t.accent}; padding-bottom: 4px;` : '';
  return `
  .page { position: relative; background: #${t.paper}; color: #${t.ink}; font-family: ${CSS_FONTS[t.bodyFont]}; } ${frame}
  h1, h2, h3 { color: #${t.head}; font-family: ${CSS_FONTS[t.headFont]}; ${t.upper ? 'text-transform: uppercase; letter-spacing: 0.02em;' : ''} }
  h1, h2 { ${rule} }
  header.band { position: relative; z-index: 1; margin: -64px -72px 28px; padding: 44px 72px 30px; ${t.band ? `background: #${t.band}; color: #${t.bandInk};` : `text-align: center; color: #${t.head};`} }
  header.band h1 { color: inherit; font-size: 2.1em; margin: 0; border: 0; padding: 0; }
  header.band p { margin: 8px 0 0; font-style: italic; ${t.band ? 'opacity: 0.9;' : `color: #${t.accent};`} }
  ${t.band ? '' : `header.band::after { content: ''; display: block; margin: 16px auto 0; width: 60%; border-top: 3px double #${t.accent}; }`}
  ul li::marker { color: #${t.bulletColour}; } ${marker ? `ul > li { list-style-type: '${marker}\\00a0\\00a0'; } ul li::marker { font-size: 0.7em; }` : ''} ol li::marker { color: #${t.accent}; font-weight: 700; }
  .box { color: #${t.box}; }
  hr { border-top: 1px ${t.rule === 'dashed' ? 'dashed' : 'solid'} #${t.line}; }
  th, td { border-color: #${t.line}; } th { background: #${t.tableHead}; color: #${t.tableHeadInk}; } tbody tr:nth-child(even) td { background: #${t.zebra ?? t.paper}; }
  pre, code { background: #${mix(t.paper, t.ink, 0.06)}; }
  ${t.card ? `.page { text-align: center; } .page p { font-size: 1.12em; } .page ul, .page ol { display: inline-block; text-align: left; } header.band { text-align: center; } h1, h2 { border-bottom: 0; }` : ''}
  header.band svg.art { display: block; width: calc(100% + 144px); height: auto; margin: 18px -72px -30px; }
  h1 svg.icon, h2 svg.icon { width: 1.25em; height: 1.25em; vertical-align: -0.3em; margin-right: 0.45em; }
  @media (max-width: 600px) { header.band { margin: -28px -20px 20px; padding: 28px 20px 20px; } header.band svg.art { width: calc(100% + 40px); margin: 14px -20px -20px; } }`;
}

/** The document as a page in the browser (the "View" of a Word document); `theme` as for docx. */
export function documentHtml(markdown, title, theme = null) {
  const t = palette(theme), blocks = blocksOf(markdown);
  let head = '', at = 0;
  if (t.name !== 'plain') {
    const o = opening(blocks);
    if (o.title !== null) {
      // The banner's picture as in the Word file: a strip under the title, as wide as the banner.
      const h = Math.max(ART_ROOM[t.art] ?? 0, 34);
      const art = t.pictures && t.band && t.art ? `<svg class="art" viewBox="0 0 595 ${h}" aria-hidden="true">${svgShapes(artShapes(t, 595, h), ([x, y]) => [x, h - y])}</svg>` : '';
      head = `<header class="band"><h1>${esc(t.pictures ? bareText(o.title) : o.title)}</h1>${o.sub !== null ? `<p>${esc(o.sub)}</p>` : ''}${art}</header>`;
    }
    at = o.at;
  }
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${PAGE_CSS}${themeCss(t)}</style></head><body><div class="page">${head}${htmlBlocks(blocks.slice(at), t)}</div></body></html>`;
}

// --- Spreadsheet ---

/** The reply's tables (Markdown tables, and CSV code blocks), each [[cells]] with its header first; none: the
 *  reply's lines as one column. */
export function sheets(markdown) {
  const blocks = parse(markdown), out = [];
  let title = null;
  for (const b of blocks) {
    if (b.type === 'heading') title = plain(b.runs);
    else if (b.type === 'table') out.push({ title, rows: [b.head.map(plain), ...b.rows.map((r) => r.map(plain))] });
    else if (b.type === 'code' && /^(csv|tsv)$/i.test(b.lang)) {
      const sep = /^tsv$/i.test(b.lang) ? '\t' : ',';
      out.push({ title, rows: b.code.split('\n').filter((l) => l.trim()).map((l) => csvCells(l, sep)) });
    }
  }
  if (!out.length) {
    const lines = [];
    for (const b of blocks) {
      if (b.type === 'heading') lines.push([plain(b.runs)]);
      else if (b.type === 'para' || b.type === 'quote') for (const l of b.lines) lines.push([plain(l)]);
      else if (b.type === 'list') for (const it of b.items) lines.push([plain(it.lines[0])]);
      else if (b.type === 'code') for (const l of b.code.split('\n')) lines.push([l]);
    }
    out.push({ title: null, rows: lines.length ? lines : [['']] });
  }
  return out;
}

// A CSV line's cells: quoted ones may hold the separator and doubled quotes.
function csvCells(line, sep) {
  const out = [];
  let cell = '', quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === sep) { out.push(cell.trim()); cell = ''; }
    else cell += ch;
  }
  out.push(cell.trim());
  return out;
}

const col = (i) => {
  let s = '';
  for (i += 1; i > 0; i = Math.floor((i - 1) / 26)) s = String.fromCharCode(65 + ((i - 1) % 26)) + s;
  return s;
};
const NUMBER = /^-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$/;
const sheetName = (t, i) => (t || `Sheet${i + 1}`).replace(/[\\/?*[\]:]/g, ' ').slice(0, 31) || `Sheet${i + 1}`;

/** A spreadsheet of the reply's tables, as bytes; a themed one's header row in the look's colours. */
export function xlsx(markdown, theme = null) {
  const t = palette(theme), themed = t.name !== 'plain';
  const ss = sheets(markdown);
  const names = ss.map((sh, i) => sheetName(sh.title, i));
  for (let i = 1; i < names.length; i++) if (names.slice(0, i).includes(names[i])) names[i] = `${names[i].slice(0, 28)} ${i + 1}`;
  const sheetXml = (sh) => {
    const rows = sh.rows.map((r, ri) => `<row r="${ri + 1}">${r.map((c, ci) => {
      const ref = `${col(ci)}${ri + 1}`;
      if (NUMBER.test(c) && !c.endsWith('%')) return `<c r="${ref}"${ri === 0 ? ' s="1"' : ''}><v>${c.replace(/,/g, '')}</v></c>`;
      return `<c r="${ref}" t="inlineStr"${ri === 0 ? ' s="1"' : ''}><is><t xml:space="preserve">${esc(c)}</t></is></c>`;
    }).join('')}</row>`).join('');
    const width = Math.max(10, ...sh.rows.flat().map((c) => Math.min(60, String(c).length + 2)));
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cols><col min="1" max="${Math.max(1, ...sh.rows.map((r) => r.length))}" width="${width}" customWidth="1"/></cols><sheetData>${rows}</sheetData></worksheet>`;
  };
  const font = themed ? OFFICE_FONTS[t.bodyFont] : 'Calibri';
  const headFill = themed ? `<fill><patternFill patternType="solid"><fgColor rgb="FF${t.tableHead}"/><bgColor indexed="64"/></patternFill></fill>` : '';
  const styles = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="${font}"/></font><font><b/><sz val="11"/>${themed ? `<color rgb="FF${t.tableHeadInk}"/>` : ''}<name val="${font}"/></font></fonts><fills count="${themed ? 3 : 2}"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>${headFill}</fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="${themed ? 2 : 0}" borderId="0" xfId="0" applyFont="1"${themed ? ' applyFill="1"' : ''}/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`;
  const files = [
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>${ss.map((_, i) => `<Override PartName="/xl/worksheets/sheet${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`).join('')}</Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>` },
    { name: 'xl/workbook.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>${ss.map((_, i) => `<sheet name="${esc(names[i])}" sheetId="${i + 1}" r:id="rId${i + 1}"/>`).join('')}</sheets></workbook>` },
    { name: 'xl/_rels/workbook.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${ss.map((_, i) => `<Relationship Id="rId${i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet${i + 1}.xml"/>`).join('')}<Relationship Id="rId${ss.length + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>` },
    { name: 'xl/styles.xml', data: styles },
    ...ss.map((sh, i) => ({ name: `xl/worksheets/sheet${i + 1}.xml`, data: sheetXml(sh) })),
  ];
  return zip(files);
}

/** The spreadsheet as a page: a grid per sheet. */
export function sheetsHtml(markdown, title, theme = null) {
  const t = palette(theme), themed = t.name !== 'plain';
  const ss = sheets(markdown);
  const body = ss.map((sh, i) => `<h2>${esc(sheetName(sh.title, i))}</h2><table class="sheet"><thead><tr><th></th>${(sh.rows[0] ?? []).map((_, c) => `<th>${col(c)}</th>`).join('')}</tr></thead><tbody>${sh.rows.map((r, ri) => `<tr><th>${ri + 1}</th>${r.map((c) => `<td class="${NUMBER.test(c) ? 'n' : ''}${ri === 0 ? ' h' : ''}">${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${PAGE_CSS}
  .page { padding: 32px; max-width: none; min-height: 0; }
  .sheet th { background: #eee; color: #555; font-weight: 500; font-size: 0.85em; text-align: center; }
  .sheet td.n { text-align: right; font-variant-numeric: tabular-nums; } .sheet td.h { font-weight: 700; }
  ${themed ? `.page { font-family: ${CSS_FONTS[t.bodyFont]}; } h2 { color: #${t.head}; } .sheet td.h { background: #${t.tableHead}; color: #${t.tableHeadInk}; }` : ''}</style></head><body><div class="page">${body}</div></body></html>`;
}

// --- Slides ---

// How the models write slides without headings: "Slide 1: Title Slide", "Title: …", "Headline: …", and notes to a
// designer ("Visual Suggestion: …", "Speaker Note: …") that aren't slide text.
const SLIDE = /^\s*(?:\*\*)?slide\s*\d+\s*[:.)–-]?\s*(.*?)(?:\*\*)?\s*$/i;
const TITLED = /^\s*(?:\*\*)?(title|headline|heading|subtitle)\s*:\s*(?:\*\*)?\s*(.*?)(?:\*\*)?\s*$/i;
const ASIDE = /^\s*(?:\*\*)?(visual suggestions?|speaker notes?|notes?|image|bullet points?|key points?|key concepts?)\s*:?\s*(?:\*\*)?\s*$/i;
const ASIDE_LINE = /^\s*(?:\*\*)?(visual suggestions?|speaker notes?|image)\s*:/i;

/** The reply as slides: a heading starts one (its text the title), what follows its bullets; no headings: one. */
export function slides(markdown, fallbackTitle) {
  const blocks = blocksOf(markdown), out = [];
  let cur = null;
  const open = (title) => out.push((cur = { title, bullets: [] }));
  const bullet = (text, level = 0) => {
    if (!text.trim() || /^-{3,}$/.test(text.trim()) || ASIDE.test(text) || ASIDE_LINE.test(text)) return;
    const m = SLIDE.exec(text);
    if (m) return open(m[1] || `Slide ${out.length + 1}`);
    const t = TITLED.exec(text);
    if (t && /^(title|headline|heading)$/i.test(t[1]) && (!cur.bullets.length || !cur.title)) {
      cur.title = t[2] || cur.title;
      return;
    }
    cur.bullets.push({ text: t ? t[2] : text, level });
  };
  const listBullets = (list, level) => {
    for (const it of list.items) {
      const box = boxed(it.lines[0]);
      bullet((box ? `${box.done ? '☒' : '☐'} ` : '') + [box ? box.runs : it.lines[0], ...it.lines.slice(1)].map(plain).join(' '), level);
      if (it.sub) listBullets(it.sub, Math.min(level + 1, 4));
    }
  };
  for (const b of blocks) {
    if (b.type === 'heading') open(SLIDE.exec(plain(b.runs))?.[1] || plain(b.runs));
    else {
      if (!cur) open(fallbackTitle);
      if (b.type === 'para' || b.type === 'quote') for (const l of b.lines) bullet(plain(l));
      else if (b.type === 'list') listBullets(b, 0);
      else if (b.type === 'code') for (const l of b.code.split('\n')) bullet(l);
      else if (b.type === 'table') for (const r of [b.head, ...b.rows]) bullet(r.map(plain).join(' · '));
    }
  }
  if (!out.length) open(fallbackTitle);
  // A slide the model titled "Title Slide" with a title line under it: the line is the title.
  for (const sl of out) if (/^title slide$/i.test(sl.title) && sl.bullets.length) sl.title = sl.bullets.shift().text;
  // A preamble before the first slide ("Here is a presentation.") isn't one.
  return out.filter((sl) => out.length === 1 || sl.title !== fallbackTitle || sl.bullets.length > 1);
}

const P_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"';
const REL_NS = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"';
const OD = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
// A 16:9 slide in EMUs (914,400 an inch): 13.333 by 7.5 inches.
const SW = 12192000, SH = 6858000;

// A themed deck's first slide is its cover, when it is the title and a line or two: the banner across the top with
// its picture at its foot, the title and the line under it on it.
const isCover = (t, ss) => t.name !== 'plain' && ss.length > 1 && ss[0].bullets.length <= 2;
const SLIDE_PT = { w: SW / 12700, h: SH / 12700, band: 330 };
// The picture a cover's banner has: drawn for an A4 page's width (595 pt) and scaled to the slide's.
function coverArt(t, titleWidth) {
  const k = SLIDE_PT.w / 595, h = SLIDE_PT.band / k;
  const clear = { x0: 60 / k - 6, x1: (60 + titleWidth) / k + 10, y0: (SLIDE_PT.band - 300) / k, y1: (SLIDE_PT.band - 50) / k };
  return { shapes: artShapes(t, 595, h, clear), map: ([x, y]) => [x * k, SLIDE_PT.band - y * k] };
}

function slideXml(sl, n, t, cover = false) {
  const themed = t.name !== 'plain';
  const fill = (c) => `<a:solidFill><a:srgbClr val="${c}"/></a:solidFill>`;
  const look = (c, font) => (themed ? `${fill(c)}<a:latin typeface="${OFFICE_FONTS[font]}"/>` : '');
  const emu = (pt) => Math.round(pt * 12700);
  let id = 5;
  const ids = () => ++id;
  const rectSp = (name, x, y, w, h, colour) => `<p:sp><p:nvSpPr><p:cNvPr id="${ids()}" name="${name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="${x}" y="${y}"/><a:ext cx="${w}" cy="${h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>${fill(colour)}<a:ln><a:noFill/></a:ln></p:spPr></p:sp>`;
  let title = themed && t.pictures ? bareText(sl.title) : sl.title;
  if (themed && t.upper) title = title.toUpperCase();
  const run = (text, sz, colour, font, bold = false) => `<a:r><a:rPr lang="en-US" sz="${sz}"${bold ? ' b="1"' : ''}>${look(colour, font)}</a:rPr><a:t>${esc(text)}</a:t></a:r>`;
  const placeholder = (pid, name, ph, [x, y, w, h], anchor, paras) => `<p:sp><p:nvSpPr><p:cNvPr id="${pid}" name="${name}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr>${ph}</p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="${x}" y="${y}"/><a:ext cx="${w}" cy="${h}"/></a:xfrm></p:spPr><p:txBody><a:bodyPr${anchor ? ` anchor="${anchor}"` : ''}><a:normAutofit/></a:bodyPr><a:lstStyle/>${paras}</p:txBody></p:sp>`;
  let shapes = '', titleXml, bodyXml;
  if (cover) {
    // The banner, its picture, the title on it and the line or two under that.
    const { shapes: art, map } = coverArt(t, Math.min(840, widthOf(title, 44, 'F2')));
    shapes = rectSp('Banner', 0, 0, SW, emu(SLIDE_PT.band), t.band ?? t.head) + (t.pictures ? dmlShapes(art, map, 'p', ids) : '');
    titleXml = placeholder(2, 'Title', '<p:ph type="title"/>', [emu(60), emu(60), emu(840), emu(150)], 'b', `<a:p>${run(title, 4400, t.bandInk ?? t.head, t.headFont, true)}</a:p>`);
    const sub = sl.bullets.map((b) => `<a:p><a:pPr marL="0" indent="0"><a:buNone/></a:pPr>${run(b.text, 2200, t.bandInk ?? t.ink, t.bodyFont)}</a:p>`).join('') || '<a:p><a:endParaRPr lang="en-US"/></a:p>';
    bodyXml = placeholder(3, 'Content', '<p:ph idx="1"/>', [emu(60), emu(214), emu(840), emu(70)], 't', sub);
  } else {
    // A themed slide: a band of the look's colour along its top, a thin line of its accent under it, and its icon on
    // a soft circle at the right, the text beside it.
    const icon = themed && t.pictures ? iconFor(sl.title, t.name) : null;
    if (themed) shapes = rectSp('Band', 0, 0, SW, 228600, t.band ?? t.head) + rectSp('Accent', 0, 228600, SW, 45720, t.accent);
    if (icon) {
      const d = 190, cx = SLIDE_PT.w - 66 - d / 2, cy = 315, is = 118;
      shapes += dmlShapes([{ cmds: circlePath(cx, cy, d / 2), fill: mix(t.accent, t.paper, 0.84) }], (p) => p, 'p', ids);
      shapes += dmlShapes(iconShapes(icon, t.icon), ([x, y]) => [cx - is / 2 + (x * is) / 100, cy - is / 2 + (y * is) / 100], 'p', ids);
    }
    titleXml = placeholder(2, 'Title', '<p:ph type="title"/>', [838200, 365125, 10515600, 1325563], 'b', `<a:p><a:r><a:rPr lang="en-US" sz="3600" b="1">${look(t.head, t.headFont)}</a:rPr><a:t>${esc(title)}</a:t></a:r></a:p>`);
    const paras = sl.bullets.length ? sl.bullets.map((b) => `<a:p><a:pPr lvl="${b.level}"/><a:r><a:rPr lang="en-US" sz="${b.level ? 1800 : 2200}">${look(t.ink, t.bodyFont)}</a:rPr><a:t>${esc(b.text)}</a:t></a:r></a:p>`).join('') : '<a:p><a:endParaRPr lang="en-US"/></a:p>';
    bodyXml = placeholder(3, 'Content', '<p:ph idx="1"/>', [838200, 1825625, icon ? emu(SLIDE_PT.w - 66 - 190 - 24) - 838200 : 10515600, 4351338], '', paras);
  }
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld ${P_NS}><p:cSld name="Slide ${n}"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>${shapes}${titleXml}${bodyXml}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>`;
}

const pptxTheme = (t) => `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Plain"><a:themeElements><a:clrScheme name="Plain"><a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F3864"/></a:dk2><a:lt2><a:srgbClr val="EEECE1"/></a:lt2><a:accent1><a:srgbClr val="${t.name === 'plain' ? '0B6E4F' : t.accent}"/></a:accent1><a:accent2><a:srgbClr val="C0504D"/></a:accent2><a:accent3><a:srgbClr val="9BBB59"/></a:accent3><a:accent4><a:srgbClr val="8064A2"/></a:accent4><a:accent5><a:srgbClr val="4BACC6"/></a:accent5><a:accent6><a:srgbClr val="F79646"/></a:accent6><a:hlink><a:srgbClr val="0563C1"/></a:hlink><a:folHlink><a:srgbClr val="954F72"/></a:folHlink></a:clrScheme><a:fontScheme name="Plain"><a:majorFont><a:latin typeface="${t.name === 'plain' ? 'Calibri' : OFFICE_FONTS[t.headFont]}"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="${t.name === 'plain' ? 'Calibri' : OFFICE_FONTS[t.bodyFont]}"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Plain"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="38100"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>`;

// The master: a themed one has the look's paper as every slide's background and its accent on the bullets.
const pptxMaster = (t) => {
  const themed = t.name !== 'plain';
  const bg = themed ? `<p:bg><p:bgPr><a:solidFill><a:srgbClr val="${t.paper}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>` : '<p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>';
  const buClr = themed ? `<a:buClr><a:srgbClr val="${t.bulletColour}"/></a:buClr>` : '';
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster ${P_NS}><p:cSld>${bg}<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Title Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="365125"/><a:ext cx="10515600" cy="1325563"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr anchor="b"/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Text Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="838200" y="1825625"/><a:ext cx="10515600" cy="4351338"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp></p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle><a:lvl1pPr algn="l"><a:defRPr sz="3600" b="1"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mj-lt"/></a:defRPr></a:lvl1pPr></p:titleStyle><p:bodyStyle>${[0, 1, 2, 3, 4].map((l) => `<a:lvl${l + 1}pPr marL="${342900 + 457200 * l}" indent="-342900">${buClr}<a:buFont typeface="Arial"/><a:buChar char="${l % 2 ? '–' : '•'}"/><a:defRPr sz="${[2200, 1800, 1600, 1400, 1400][l]}"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mn-lt"/></a:defRPr></a:lvl${l + 1}pPr>`).join('')}</p:bodyStyle><p:otherStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:otherStyle></p:txStyles></p:sldMaster>`;
};

const PPTX_LAYOUT = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout ${P_NS} type="obj" preserve="1"><p:cSld name="Title and Content"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>`;

/** A slides file of the reply, as bytes; `theme` as for docx. */
export function pptx(markdown, fallbackTitle = 'Slides', theme = null) {
  const t = palette(theme);
  const ss = slides(markdown, fallbackTitle);
  const files = [
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>${ss.map((_, i) => `<Override PartName="/ppt/slides/slide${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>`).join('')}</Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/officeDocument" Target="ppt/presentation.xml"/></Relationships>` },
    { name: 'ppt/presentation.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation ${P_NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>${ss.map((_, i) => `<p:sldId id="${256 + i}" r:id="rId${i + 3}"/>`).join('')}</p:sldIdLst><p:sldSz cx="${SW}" cy="${SH}"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:defaultTextStyle></p:presentation>` },
    { name: 'ppt/_rels/presentation.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideMaster" Target="slideMasters/slideMaster1.xml"/><Relationship Id="rId2" Type="${OD}/theme" Target="theme/theme1.xml"/>${ss.map((_, i) => `<Relationship Id="rId${i + 3}" Type="${OD}/slide" Target="slides/slide${i + 1}.xml"/>`).join('')}</Relationships>` },
    { name: 'ppt/slideMasters/slideMaster1.xml', data: pptxMaster(t) },
    { name: 'ppt/slideMasters/_rels/slideMaster1.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="${OD}/theme" Target="../theme/theme1.xml"/></Relationships>` },
    { name: 'ppt/slideLayouts/slideLayout1.xml', data: PPTX_LAYOUT },
    { name: 'ppt/slideLayouts/_rels/slideLayout1.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>` },
    { name: 'ppt/theme/theme1.xml', data: pptxTheme(t) },
    ...ss.flatMap((sl, i) => [
      { name: `ppt/slides/slide${i + 1}.xml`, data: slideXml(sl, i + 1, t, i === 0 && isCover(t, ss)) },
      { name: `ppt/slides/_rels/slide${i + 1}.xml.rels`, data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships ${REL_NS}><Relationship Id="rId1" Type="${OD}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>` },
    ]),
  ];
  return zip(files);
}

/** The slides as a page: one card each. */
export function slidesHtml(markdown, title, theme = null) {
  const t = palette(theme), themed = t.name !== 'plain';
  const ss = slides(markdown, title), cover = isCover(t, ss);
  const heading = (sl) => esc(themed && t.pictures ? bareText(sl.title) : sl.title);
  const body = ss.map((sl, i) => {
    const n = `<span class="n">${i + 1} / ${ss.length}</span>`;
    if (i === 0 && cover) {
      // The cover: the banner with its picture (as in the file), the title and the line under it on it.
      const { shapes, map } = coverArt(t, Math.min(840, widthOf(sl.title, 44, 'F2')));
      const art = t.pictures ? `<svg class="art" viewBox="0 0 ${SLIDE_PT.w} ${SLIDE_PT.band}" preserveAspectRatio="none" aria-hidden="true">${svgShapes(shapes, map)}</svg>` : '';
      return `<section class="slide cover"><div class="band">${art}<h2>${heading(sl)}</h2>${sl.bullets.map((b) => `<p>${esc(b.text)}</p>`).join('')}</div>${n}</section>`;
    }
    const icon = themed && t.pictures ? iconFor(sl.title, t.name) : null;
    return `<section class="slide${icon ? ' pictured' : ''}"><h2>${heading(sl)}</h2><ul>${sl.bullets.map((b) => `<li style="margin-left:${b.level * 1.4}em">${esc(b.text)}</li>`).join('')}</ul>${icon ? `<div class="pic">${iconSvg(icon, t.icon)}</div>` : ''}${n}</section>`;
  }).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>
  :root { color-scheme: light; } body { margin: 0; padding: 24px 16px; background: #e9e7e2; font: 15px/1.5 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
  .slide { position: relative; max-width: 720px; aspect-ratio: 16 / 9; margin: 0 auto 20px; background: #fff; padding: 36px 48px; box-sizing: border-box; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); overflow: hidden; display: flex; flex-direction: column; }
  .slide h2 { margin: 0 0 16px; font-size: 1.7em; } .slide ul { margin: 0; padding-left: 22px; font-size: 1.05em; } .slide li { margin: 4px 0; list-style: disc; }
  .slide .n { position: absolute; right: 16px; bottom: 10px; font-size: 0.7em; color: #888; }
  ${themed ? `.slide { background: #${t.paper}; color: #${t.ink}; font-family: ${CSS_FONTS[t.bodyFont]}; border-top: 12px solid #${t.band ?? t.head}; box-shadow: inset 0 2px 0 #${t.accent}, 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); }
  .slide h2 { color: #${t.head}; font-family: ${CSS_FONTS[t.headFont]}; ${t.upper ? 'text-transform: uppercase;' : ''} } .slide li::marker { color: #${t.bulletColour}; }
  .slide.pictured ul { max-width: 64%; }
  .slide .pic { position: absolute; right: 7%; top: 30%; width: 20%; aspect-ratio: 1; border-radius: 50%; background: #${mix(t.accent, t.paper, 0.84)}; display: grid; place-items: center; }
  .slide .pic svg { width: 62%; height: 62%; }
  .slide.cover { padding: 0; border-top: 0; }
  .slide.cover .band { position: relative; height: ${((100 * SLIDE_PT.band) / SLIDE_PT.h).toFixed(1)}%; background: #${t.band ?? t.head}; color: #${t.bandInk ?? 'FFFFFF'}; padding: 0 6.25%; box-sizing: border-box; display: flex; flex-direction: column; justify-content: flex-end; padding-bottom: ${((100 * 116) / SLIDE_PT.w).toFixed(1)}%; }
  .slide.cover .art { position: absolute; inset: 0; width: 100%; height: 100%; }
  .slide.cover h2 { position: relative; color: inherit; font-size: 2.3em; margin: 0 0 6px; }
  .slide.cover p { position: relative; margin: 0; font-size: 1.15em; opacity: 0.92; }` : ''}
  @media (max-width: 600px) { .slide { padding: 20px 24px; aspect-ratio: auto; min-height: 160px; } .slide.cover { aspect-ratio: 16 / 9; min-height: 0; } .slide.pictured ul { max-width: 70%; } }</style></head><body>${body}</body></html>`;
}

// --- PDF ---
// Written here too: A4 pages in the standard fonts (Helvetica, Times and Courier), which every reader has, so nothing
// is embedded; text in WinAnsi (Latin-1), other characters as "?". Lines are wrapped by each font's widths (Adobe's
// core font metrics, as pypdf carries them). A themed PDF has the look's paper, frame, colours and typefaces, and its
// title in a banner with a picture drawn in it (mountains and pines for the outdoors, waves for the sea).

/** A PDF of the reply, as bytes; `theme` as for docx. */
export function pdf(markdown, title = 'Document', theme = null) {
  const t = palette(theme), themed = t.name !== 'plain';
  // A card or an invitation is a card: A5, its picture across the top, its greeting and message in italic (2026-11-06;
  // the user, of a Christmas card on an A4 page under a thin banner: "not good enough").
  const folded = !!t.card && (t.piece === 'card' || t.piece === 'invitation');
  const W = folded ? 419.53 : 595.28, H = folded ? 595.28 : 841.89, M = folded ? 34 : 56, LINE = 1.4;
  const message = folded ? (t.headFont === 'serif' || t.bodyFont === 'serif' || t.name === 'festive' ? 'F7' : null) : null;
  const body = themed ? FACES[t.bodyFont] : FACES.sans, head = themed ? FACES[t.headFont] : FACES.sans;
  const pages = [];
  let ops = [], y = H - M;
  const newPage = () => {
    ops = [];
    pages.push(ops);
    y = H - M;
    if (!themed) return;
    if (t.paper !== 'FFFFFF') ops.push(`${rg(t.paper)} 0 0 ${n2(W)} ${n2(H)} re f`);
    if (t.frame === 'double') ops.push(`${RG(t.line)} 0.6 w 20 20 ${n2(W - 40)} ${n2(H - 40)} re S 24 24 ${n2(W - 48)} ${n2(H - 48)} re S`);
    else if (t.frame) ops.push(`${RG(t.line)} 1.2 w ${t.frame === 'dashed' ? '[5 4] 0 d ' : ''}22 22 ${n2(W - 44)} ${n2(H - 44)} re S [] 0 d`);
  };
  newPage();
  const need = (h) => { if (y - h < M) newPage(); };
  const text = (font, size, x, yy, s, colour = t.ink) => ops.push(`BT ${rg(colour)} /${font} ${size} Tf ${n2(x)} ${n2(yy)} Td (${pdfText(s)}) Tj ET`);
  // A run of lines of one font, wrapped to `width` from x, each on its own line.
  const lines = (s, { font = body.r, size = 11, x = M, width = W - 2 * M, before = 0, after = 6, colour = t.ink, centre = false, bar = null } = {}) => {
    if (before) { y -= before; }
    for (const l of wrap(s, size, width, font)) {
      need(size * LINE);
      y -= size * LINE;
      text(font, size, centre ? (W - widthOf(l, size, font)) / 2 : x, y, l, colour);
      // A quote's bar, a piece beside each line (so it follows the quote onto the next page).
      if (bar) ops.push(`${RG(bar)} 2 w ${n2(x - 12)} ${n2(y - 3)} m ${n2(x - 12)} ${n2(y + size * LINE - 3)} l S`);
    }
    y -= after;
  };
  const runsText = (rs) => rs.map((r) => r.t).join('');
  const boldish = (rs) => rs.length && rs.every((r) => r.b);
  // A rule across the page in a look's style.
  const rule = (style, colour, yy, width = 0.9) => {
    if (style === 'double') ops.push(`${RG(colour)} 0.5 w ${M} ${n2(yy + 1.2)} m ${n2(W - M)} ${n2(yy + 1.2)} l S ${M} ${n2(yy - 1.2)} m ${n2(W - M)} ${n2(yy - 1.2)} l S`);
    else ops.push(`${RG(colour)} ${width} w ${style === 'dashed' ? '[4 3] 0 d ' : ''}${M} ${n2(yy)} m ${n2(W - M)} ${n2(yy)} l S [] 0 d`);
  };
  // A checklist item's box, its foot on the line's baseline, ticked when done.
  const checkboxAt = (x, base, done) => {
    ops.push(`${RG(t.box)} ${rg(themed ? mix(t.paper, 'FFFFFF', 0.6) : 'FFFFFF')} 0.9 w ${n2(x)} ${n2(base - 1)} 8.5 8.5 re B`);
    if (done) ops.push(`${RG(themed ? t.accent : t.ink)} 1.4 w 1 J 1 j ${n2(x + 1.8)} ${n2(base + 3.4)} m ${n2(x + 3.7)} ${n2(base + 1.2)} l ${n2(x + 7.6)} ${n2(base + 6.8)} l S 0 J 0 j`);
  };
  // A bullet: the plain look's "•", or the look's shape in its colour.
  const bulletAt = (x, base, level) => {
    if (!themed || !t.bullet) return text('F1', 11, x, base, '•');
    const c = t.bulletColour, cx = x + 3, cy = base + 3.4, s = level ? 0.75 : 1;
    if (t.bullet === 'tri') ops.push(`${rg(c)} ${poly([[cx - 3 * s, cy - 3.2 * s], [cx, cy + 3.6 * s], [cx + 3 * s, cy - 3.2 * s]])} f`);
    else if (t.bullet === 'diamond') ops.push(`${rg(c)} ${poly([[cx, cy + 3 * s], [cx + 2.6 * s, cy], [cx, cy - 3 * s], [cx - 2.6 * s, cy]])} f`);
    else if (t.bullet === 'square') ops.push(`${rg(c)} ${n2(cx - 2.2 * s)} ${n2(cy - 2.2 * s)} ${n2(4.4 * s)} ${n2(4.4 * s)} re f`);
    else ops.push(`${rg(c)} ${circle(cx, cy, 2.1 * s)} f`);
  };

  const blocks = blocksOf(markdown), card = !!t.card;
  // A card's content (all of it, or what is under its banner) is moved down to sit in the middle of its page.
  let middle = ops.length;
  let at = 0;
  if (!themed) {
    // The title at the top, unless the document opens with its own heading.
    if (blocks[0]?.type !== 'heading') lines(title, { font: 'F2', size: 18, after: 14 });
  } else {
    // The title (the opening heading, else the file's) and the line under it, in the look's banner.
    const o = opening(blocks);
    at = o.at;
    let name = clean(o.title ?? title);
    if (t.upper) name = name.toUpperCase();
    const size = card ? 32 : 26, tl = wrap(name, size, W - 2 * M, head.b), sl = o.sub ? wrap(clean(o.sub), 12, W - 2 * M, body.i) : [];
    const textH = tl.length * size * 1.15 + (sl.length ? 6 + sl.length * 12 * 1.4 : 0);
    const tw = Math.max(...tl.map((l) => widthOf(l, size, head.b)), ...sl.map((l) => widthOf(l, 12, body.i)));
    const xAt = (w) => (t.centre ? (W - w) / 2 : M);
    if (t.band && folded) {
      // A card's front: its picture across the top 44% (a snowy wood for Christmas), the greeting under it between two
      // ornaments, the line under the greeting in italic.
      const bh = H * 0.44, y0 = H - bh;
      ops.push(`${rg(t.band)} 0 ${n2(y0)} ${n2(W)} ${n2(bh)} re f`);
      const art = artShapes({ ...t, art: t.art === 'snow' ? 'snowpines' : t.art }, W, bh, null);
      if (art.length) ops.push(`q 0 ${n2(y0)} ${n2(W)} ${n2(bh)} re W n ${pdfShapes(art, ([x, yy]) => [x, y0 + yy])} Q`);
      const tf = t.headFont === 'serif' || t.name === 'festive' ? 'F9' : head.b, ts = 28;
      y = y0 - 16;
      for (const l of wrap(name, ts, W - 2 * M, tf)) { y -= ts * 1.15; text(tf, ts, (W - widthOf(l, ts, tf)) / 2, y, l, t.head); }
      y -= 12;
      ops.push(`${RG(t.accent)} 0.6 w ${n2(W / 2 - 70)} ${n2(y)} m ${n2(W / 2 - 10)} ${n2(y)} l S ${n2(W / 2 + 10)} ${n2(y)} m ${n2(W / 2 + 70)} ${n2(y)} l S`);
      ops.push(`${rg(t.accent)} ${poly([[W / 2, y + 3.5], [W / 2 + 3.5, y], [W / 2, y - 3.5], [W / 2 - 3.5, y]])} f`);
      for (const l of sl) { y -= 13 * 1.5; text('F7', 13, (W - widthOf(l, 13, 'F7')) / 2, y, l, t.accent); }
      y -= 10;
      middle = ops.length;
    } else if (t.band) {
      const bh = 30 + textH + 18 + (ART_ROOM[t.art] ?? 0);
      const y0 = H - bh;
      ops.push(`${rg(t.band)} 0 ${n2(y0)} ${n2(W)} ${n2(bh)} re f`);
      // Its picture, kept inside it and off the title.
      const art = artShapes(t, W, bh, { x0: xAt(tw) - 6, x1: xAt(tw) + tw + 10, y0: bh - 30 - textH - 8, y1: bh - 22 });
      if (art.length) ops.push(`q 0 ${n2(y0)} ${n2(W)} ${n2(bh)} re W n ${pdfShapes(art, ([x, yy]) => [x, y0 + yy])} Q`);
      let yy = H - 30 - size * 0.8;
      for (const l of tl) { text(head.b, size, xAt(widthOf(l, size, head.b)), yy, l, t.bandInk); yy -= size * 1.15; }
      yy += size * 1.15 - size * 0.35 - 6 - 12;
      for (const l of sl) { text(body.i, 12, xAt(widthOf(l, 12, body.i)), yy, l, t.bandInk); yy -= 12 * 1.4; }
      y = y0 - 12;
      middle = ops.length;
    } else {
      // No banner (elegant): the title centred on the page between two ornaments.
      y = H - M - 10;
      const ornament = (yy) => {
        ops.push(`${RG(t.accent)} 0.6 w ${n2(M + 70)} ${n2(yy)} m ${n2(W / 2 - 12)} ${n2(yy)} l S ${n2(W / 2 + 12)} ${n2(yy)} m ${n2(W - M - 70)} ${n2(yy)} l S`);
        ops.push(`${rg(t.accent)} ${poly([[W / 2, yy + 4], [W / 2 + 4, yy], [W / 2, yy - 4], [W / 2 - 4, yy]])} f`);
      };
      ornament(y);
      y -= 14;
      for (const l of tl) { y -= size * 1.15; text(head.b, size, xAt(widthOf(l, size, head.b)), y, l, t.head); }
      y -= 6;
      for (const l of sl) { y -= 12 * 1.4; text(body.i, 12, xAt(widthOf(l, 12, body.i)), y, l, t.accent); }
      y -= 14;
      ornament(y);
      y -= 24;
    }
  }
  // A checklist of short items ("Tent", "Torch and batteries") in two columns, down the first then the second, each
  // page's share split between them.
  const colW = (W - 2 * M - 20) / 2;
  const short = (l) => l.items.length >= 4 && l.items.every((it) => !it.sub && it.lines.length === 1 && boxed(it.lines[0]) && widthOf(runsText(boxed(it.lines[0]).runs), 11, body.r) < colW - 22);
  const columns = (l) => {
    const rowH = 11 * LINE + 3;
    let at = 0;
    while (at < l.items.length) {
      let fit = Math.floor((y - M) / rowH);
      if (fit < 1) { newPage(); fit = Math.floor((y - M) / rowH); }
      const chunk = l.items.slice(at, at + 2 * fit), rows = Math.ceil(chunk.length / 2);
      chunk.forEach((it, i) => {
        const box = boxed(it.lines[0]), x = M + (i < rows ? 0 : colW + 20), base = y - ((i % rows) + 1) * rowH + 3;
        checkboxAt(x, base, box.done);
        text(body.r, 11, x + 15, base, clean(runsText(box.runs)));
      });
      y -= rows * rowH;
      at += chunk.length;
    }
    y -= 6;
  };
  const list = (l, level) => {
    if (level === 0 && !card && short(l)) return columns(l);
    let n = l.start;
    for (const it of l.items) {
      const box = boxed(it.lines[0]);
      const x = M + 16 * level, base = () => y - 11 * LINE;
      need(11 * LINE);
      if (box) checkboxAt(x, base(), box.done);
      else if (l.ordered) text(themed ? body.b : 'F1', 11, x, base(), `${n++}.`, themed ? t.accent : t.ink);
      else bulletAt(x, base(), level);
      const ls = box ? [box.runs, ...it.lines.slice(1)] : it.lines;
      lines(ls.map(runsText).join('\n'), { x: x + (box ? 15 : 16), width: W - 2 * M - 16 * level - 16, after: 3 });
      if (it.sub) list(it.sub, level + 1);
    }
    y -= 3;
  };
  for (const b of blocks.slice(at)) {
    if (b.type === 'heading') {
      const lvl = Math.min(b.level, 3);
      let s = clean(runsText(b.runs));
      if (!themed) {
        need(18 * LINE + 11 * LINE * 2);
        lines(s, { font: 'F2', size: [18, 13.5, 12][lvl - 1], before: 8, after: 6 });
        continue;
      }
      if (card) {
        // A card's heading: centred, larger, no rule or icon.
        lines(t.upper ? s.toUpperCase() : s, { font: head.b, size: [22, 17, 14][lvl - 1], before: 12, after: 8, colour: t.head, centre: true });
        continue;
      }
      if (t.upper && lvl <= 2) s = s.toUpperCase();
      const size = [17, 14, 12][lvl - 1], ruled = lvl <= 2 && t.rule;
      // Kept with the first lines under it.
      need(10 + size * LINE + 8 + 11 * LINE * 2);
      // A section's icon before it (pictures.js), its foot a little under the heading's baseline.
      const icon = t.pictures && lvl <= 2 ? iconFor(runsText(b.runs), t.name) : null, is = size * 1.45;
      y -= 10;
      if (icon) {
        const base = y - size * LINE;
        ops.push(pdfShapes(iconShapes(icon, t.icon), ([x, yy]) => [M + (x * is) / 100, base - size * 0.36 + ((100 - yy) * is) / 100]));
      }
      lines(s, { font: head.b, size, x: icon ? M + is + 7 : M, width: W - 2 * M - (icon ? is + 7 : 0), after: ruled ? (icon ? 7 : 4) : 5, colour: t.head });
      if (ruled) {
        rule(t.rule, t.accent, y);
        y -= 9;
      }
    } else if (b.type === 'para') lines(b.lines.map(runsText).join('\n'), { font: message ?? (boldish(b.lines[0]) ? body.b : body.r), size: card ? 14 : 11, after: card ? 11 : 6, centre: card });
    else if (b.type === 'quote') {
      if (card) lines(b.lines.map(runsText).join('\n'), { font: body.i, size: 14, after: 11, centre: true });
      else lines(b.lines.map(runsText).join('\n'), { font: body.i, x: M + 16, width: W - 2 * M - 16, after: 8, bar: themed ? t.line : 'BBBBBB' });
    }
    else if (b.type === 'list') list(b, 0);
    else if (b.type === 'rule') {
      need(14);
      y -= 7;
      if (themed) rule(t.rule === 'double' ? 'double' : t.rule === 'dashed' ? 'dashed' : 'solid', t.line, y, 0.6);
      else ops.push(`0.7 G 0.5 w ${M} ${y.toFixed(2)} m ${(W - M).toFixed(2)} ${y.toFixed(2)} l S`);
      y -= 7;
    } else if (b.type === 'code') {
      const ls = b.code.split('\n').flatMap((l) => wrap(l, 9.5, W - 2 * M - 16, 'F4'));
      need(Math.min(ls.length, 3) * 9.5 * LINE + 10);
      let at = 0;
      while (at < ls.length) {
        const fit = Math.max(1, Math.min(ls.length - at, Math.floor((y - M - 10) / (9.5 * LINE))));
        const h = fit * 9.5 * LINE + 10;
        ops.push(`${rg(themed ? mix(t.paper, t.ink, 0.06) : 'F2F2F2')} ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re f`);
        let yy = y - 5;
        for (const l of ls.slice(at, at + fit)) { yy -= 9.5 * LINE; text('F4', 9.5, M + 8, yy, l); }
        y -= h;
        at += fit;
        if (at < ls.length) newPage();
      }
      y -= 8;
    } else if (b.type === 'table') {
      const cols = Math.max(b.head.length, ...b.rows.map((r) => r.length)), cw = (W - 2 * M) / cols;
      const row = (cells, isHead, k) => {
        const font = isHead ? body.b : body.r;
        const cellsOf = Array.from({ length: cols }, (_, i) => {
          const box = boxed(cells[i] ?? []);
          return { box, lines: wrap(runsText(box ? box.runs : cells[i] ?? []), 10, cw - 8 - (box ? 13 : 0), font) };
        });
        const h = Math.max(...cellsOf.map((c) => c.lines.length)) * 10 * LINE + 8;
        need(h);
        const fill = isHead ? t.tableHead : themed && t.zebra && k % 2 === 1 ? t.zebra : null;
        if (fill) ops.push(`${rg(fill)} ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re f`);
        ops.push(`${RG(t.line)} 0.5 w ${M} ${(y - h).toFixed(2)} ${(W - 2 * M).toFixed(2)} ${h.toFixed(2)} re S`);
        for (let i = 1; i < cols; i++) ops.push(`${(M + cw * i).toFixed(2)} ${y.toFixed(2)} m ${(M + cw * i).toFixed(2)} ${(y - h).toFixed(2)} l S`);
        cellsOf.forEach((c, i) => {
          const x = M + cw * i + 4;
          if (c.box) checkboxAt(x, y - 4 - 10 * LINE + 3, c.box.done);
          c.lines.forEach((l, j) => text(font, 10, x + (c.box ? 13 : 0), y - 4 - (j + 1) * 10 * LINE + 3, l, isHead ? t.tableHeadInk : t.ink));
        });
        y -= h;
      };
      row(b.head, true, 0);
      b.rows.forEach((r, k) => row(r, false, k));
      y -= 8;
    }
  }
  // A card on one page: its content moved down into the middle of what is left.
  if (card && pages.length === 1 && y - M > 8) {
    ops.splice(middle, 0, `q 1 0 0 1 0 ${n2(-(y - M) / 2)} cm`);
    ops.push('Q');
  }
  // Page numbers, on a themed document (not a card) or one of more than a page.
  if ((themed && !card) || pages.length > 1) {
    pages.forEach((p, i) => {
      const s = `${i + 1} / ${pages.length}`;
      p.push(`BT ${rg(mix(t.ink, t.paper, 0.45))} /${body.r} 8 Tf ${n2((W - widthOf(s, 8, body.r)) / 2)} 34 Td (${s}) Tj ET`);
    });
  }
  return pdfFile(pages, W, H);
}

// --- Pictures the model draws: SVG ---

/**
 * The SVG a reply holds (in a code block or bare), made whole and safe: a cut-off one is closed, a missing xmlns
 * added, a viewBox taken from its width and height, scripts, foreign objects, event handlers and javascript: links
 * left out (it is shown as an image, which runs none, but a saved file opened in a browser would). Null: none.
 */
export function svgFrom(text) {
  text = String(text ?? '');
  const start = text.search(/<svg[\s>]/i);
  if (start < 0) return null;
  const end = text.lastIndexOf('</svg>');
  let svg = text.slice(start, end > start ? end + 6 : undefined);
  if (end < start) {
    // Cut off (the reply ran out of room): its half-written last tag left out, then closed.
    svg = svg.replace(/```[\s\S]*$/, '');
    if (svg.lastIndexOf('<') > svg.lastIndexOf('>')) svg = svg.slice(0, svg.lastIndexOf('<'));
    svg = `${svg.trimEnd()}\n</svg>`;
  }
  svg = svg.replace(/<script[\s\S]*?(<\/script>|$)/gi, '').replace(/<foreignObject[\s\S]*?(<\/foreignObject>|$)/gi, '')
    .replace(/\s+on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '').replace(/(href\s*=\s*["'])\s*javascript:[^"']*/gi, '$1#');
  const open = /<svg\b[^>]*>/i.exec(svg)[0];
  let head = open;
  if (!/\sxmlns\s*=/.test(head)) head = head.replace(/^<svg/i, '<svg xmlns="http://www.w3.org/2000/svg"');
  if (!/\sviewBox\s*=/i.test(head)) {
    const w = /\swidth\s*=\s*["']?(\d+(?:\.\d+)?)(?:px)?["']?/i.exec(head), h = /\sheight\s*=\s*["']?(\d+(?:\.\d+)?)(?:px)?["']?/i.exec(head);
    if (w && h) head = head.replace(/^<svg/i, `<svg viewBox="0 0 ${w[1]} ${h[1]}"`);
  }
  svg = head + svg.slice(open.length);
  // In a browser, one that isn't well-formed XML (a tag left open) is read as HTML is, which forgives it, and written
  // back as XML.
  if (typeof DOMParser !== 'undefined' && typeof XMLSerializer !== 'undefined') {
    const xml = new DOMParser().parseFromString(svg, 'image/svg+xml');
    if (xml.querySelector('parsererror')) {
      const el = new DOMParser().parseFromString(`<!doctype html><body>${svg}`, 'text/html').querySelector('svg');
      if (el) svg = new XMLSerializer().serializeToString(el);
    }
  }
  return svg;
}

/** The picture's size from its viewBox (or width and height), for a PNG of it: [w, h]. */
export function svgSize(svg) {
  const vb = /\sviewBox\s*=\s*["']\s*[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(svg);
  if (vb) return [Number(vb[1]), Number(vb[2])];
  const w = /\swidth\s*=\s*["']?([\d.]+)/i.exec(svg), h = /\sheight\s*=\s*["']?([\d.]+)/i.exec(svg);
  return w && h ? [Number(w[1]), Number(h[1])] : [400, 300];
}

// The picture as a page for the side panel: shown as an image (an SVG page of its own would run its scripts).
const pictureHtml = (svg, title) => `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>
  :root { color-scheme: light; } body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #e9e7e2; }
  img { display: block; width: min(92vw, 900px); max-height: 88vh; object-fit: contain; background: #fff; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); }</style></head><body><img alt="${esc(title)}" src="data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}"></body></html>`;

// --- Documents with a form: their names, and their fields as Markdown (for Word, slides and sheets) ---

const slug = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').split('-').slice(0, 6).join('-') || 'document';
const field = (f, k) => {
  const v = String(f?.[k] ?? '').trim();
  return /^(none|n\/?a|-|—|null)$/i.test(v) ? '' : v;
};
/** What a form's file is called, from its fields: the card's greeting, the couple's names, whose CV, which invoice. */
export function formTitle(form, f) {
  if (form === 'card') return field(f, 'greeting') || `${field(f, 'occasion')} card`;
  if (form === 'invitation') return `${field(f, 'names')} ${field(f, 'event')} invitation`.trim();
  if (form === 'cv') return field(f, 'name') ? `${field(f, 'name')} CV` : '';
  if (form === 'invoice') return `invoice ${field(f, 'number')}`.trim();
  if (form === 'flyer') return field(f, 'headline');
  if (form === 'certificate') return `${field(f, 'title')} ${field(f, 'recipient')}`.trim();
  if (form === 'letter') return field(f, 'subject') || 'letter';
  if (form === 'businesscard') return `${field(f, 'name')} business cards`.trim();
  if (form === 'article') return field(f, 'title');
  if (form === 'cover') return `${field(f, 'organisation')} ${field(f, 'title')} ${field(f, 'year')}`.trim();
  return field(f, 'title');
}
/** A form's fields and body as Markdown, for the kinds of file it has no layout of its own in (Word, slides, sheets). */
export function formMarkdown(form, f, body) {
  const line = (...ks) => ks.map((k) => field(f, k)).filter(Boolean).join(' · ');
  const out = [];
  if (form === 'cv') out.push(`# ${field(f, 'name')}`, '', `**${field(f, 'title')}**`, '', line('email', 'phone', 'location', 'website'));
  else if (form === 'invoice') {
    const s = invoiceSums(f, body), m = (p) => `${s.currency}${(p / 100).toFixed(2)}`;
    out.push(`# Invoice ${field(f, 'number')}`, '', `**${field(f, 'from')}**  `, field(f, 'from_address'), '', `Date: ${field(f, 'date')}  `, `Due: ${field(f, 'due')}`, '', `**Bill to:** ${field(f, 'to')}  `, field(f, 'to_address'), '',
      '| Description | Qty | Price | Amount |', '| --- | --- | --- | --- |', ...s.items.map((it) => `| ${it.what} | ${it.qty} | ${s.currency}${it.price.toFixed(2)} | ${m(it.amount)} |`),
      `| **Subtotal** | | | ${m(s.subtotal)} |`, ...(s.rate ? [`| Tax (${s.rate}%) | | | ${m(s.tax)} |`] : []), `| **Total** | | | **${m(s.total)}** |`, '', field(f, 'payment') ? `**Payment:** ${field(f, 'payment')}` : '');
    return out.join('\n');
  } else if (form === 'letter') out.push(`**${field(f, 'from_name')}**  `, field(f, 'from_address'), '', field(f, 'date'), '', `${field(f, 'to_name')}  `, field(f, 'to_address'), '', field(f, 'subject') ? `**${field(f, 'subject')}**` : '');
  else if (form === 'invitation') out.push(`# ${field(f, 'names')}`, '', field(f, 'headline'), '', body, '', `**${field(f, 'date')}**  `, `${field(f, 'time')}  `, `**${field(f, 'place')}**  `, field(f, 'address'), '', field(f, 'rsvp') ? `RSVP ${field(f, 'rsvp')}` : '', field(f, 'dress') ? `Dress: ${field(f, 'dress')}` : '');
  else if (form === 'card') out.push(`# ${field(f, 'greeting')}`);
  else if (form === 'cover') out.push(`# ${field(f, 'organisation')}`, '', `## ${field(f, 'title')} ${field(f, 'year')}`, '', field(f, 'subtitle'), '');
  else if (form === 'article') out.push(field(f, 'section') ? `**${field(f, 'section').toUpperCase()}**` : '', `# ${field(f, 'title')}`, '', field(f, 'standfirst') ? `*${field(f, 'standfirst')}*` : '', '', field(f, 'byline') ? `By ${field(f, 'byline').replace(/^by\s+/i, '')}` : '', '', field(f, 'image') ? `[Image: ${field(f, 'image')}]` : '');
  else if (form === 'flyer') out.push(`# ${field(f, 'headline')}`, '', field(f, 'subhead'), '', [line('date', 'time'), field(f, 'place'), field(f, 'price')].filter(Boolean).map((l) => `**${l}**`).join('  \n'), '', body, '', field(f, 'action') ? `**${field(f, 'action')}** ${field(f, 'contact')}` : field(f, 'contact'));
  else if (form === 'certificate') out.push(`# ${field(f, 'title')}`, '', 'This certificate is presented to', '', `## ${field(f, 'recipient')}`, '', field(f, 'reason'), '', line('date'), '', [field(f, 'presented_by'), field(f, 'role'), field(f, 'organisation')].filter(Boolean).join(', '));
  else out.push(`# ${field(f, 'title') || field(f, 'headline')}`, '', line('subtitle', 'destination', 'dates', 'travellers', 'serves', 'prep', 'cook', 'difficulty', 'date', 'time', 'place', 'chair'));
  if (form !== 'invitation' && form !== 'flyer' && form !== 'certificate') out.push('', body);
  return out.filter((l, i, a) => l !== '' || a[i - 1] !== '').join('\n').trim();
}

/**
 * The document of `kind` from a reply's Markdown: { name, mime, bytes, html (the view in the browser; null where
 * the file itself is viewed, as a PDF is) }; `theme`: its look (documentTurn's `theme`; null: plain).
 */
export function makeDocument(kind, markdown, question, theme = null) {
  if ((kind === 'pdf' || kind === 'docx') && isChecklist(question)) markdown = boxItems(markdown);
  // A reply with a form's header (forms.js): its own layout as a PDF, or its fields set out as Markdown for the rest.
  const fm = frontMatter(markdown);
  const type = String(fm?.fields.type ?? '').toLowerCase().replace(/[^a-z]/g, '');
  const form = fm && FORMS[type] ? type : null;
  if (form) {
    const name = `${slug(formTitle(form, fm.fields) || documentName(kind, fm.body, question).replace(/\.\w+$/, ''))}.${kind}`;
    const title = name.replace(/\.\w+$/, '').replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase());
    const spec = theme ?? (formLook(form) ? { name: formLook(form), main: null, accent: null, pictures: true } : null);
    if (kind === 'pdf') return { name, mime: 'application/pdf', bytes: formPdf(form, fm.fields, fm.body, spec, title), html: null, form };
    const d = makeDocument(kind, formMarkdown(form, fm.fields, fm.body), question, theme);
    return { ...d, name, form };
  }
  const name = documentName(kind, markdown, question);
  const title = name.replace(/\.\w+$/, '').replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase());
  if (kind === 'docx') return { name, mime: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', bytes: docx(markdown, theme), html: documentHtml(markdown, title, theme) };
  if (kind === 'xlsx') return { name, mime: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', bytes: xlsx(markdown, theme), html: sheetsHtml(markdown, title, theme) };
  if (kind === 'pptx') return { name, mime: 'application/vnd.openxmlformats-officedocument.presentationml.presentation', bytes: pptx(markdown, title, theme), html: slidesHtml(markdown, title, theme) };
  if (kind === 'pdf') return { name, mime: 'application/pdf', bytes: pdf(markdown, title, theme), html: null };
  if (kind === 'svg') {
    const svg = svgFrom(markdown);
    if (!svg) throw new Error('the reply has no SVG');
    return { name, mime: 'image/svg+xml', bytes: new TextEncoder().encode(svg), html: pictureHtml(svg, title), svg };
  }
  throw new Error(`no writer for ${kind}`);
}
