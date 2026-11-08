// Documents from replies (2026-11-06): a question that asks for a document (a letter, a report, a CV, a spreadsheet,
// slides) gets its reply as a file, made here from the reply's Markdown with no server: Word (.docx), a spreadsheet
// (.xlsx), slides (.pptx) and PDF, each written by this module (zip.js for the three that are zips of XML). The page
// shows "Generating…" while the reply is written, then the file, to view in the browser (an HTML page of it, or the
// PDF itself) or save (the user: "it should just show up as a file and they can also view it in browser, and just
// say generating"). A follow-up about it ("add a section on food", "give it a camping theme") is the document again,
// and a request for a look gets one (themes.js).

import { parse, plain } from './md.js';
import { zip } from './zip.js';
import { EMBEDDED, FACES, RG, circle, clean, n2, pdfFile, pdfText, poly, rg, widthOf, wrap } from './pdf-kit.js';
import { DOC_FONTS, docFontFaces, obfuscated } from './doc-fonts.js';
import { CSS_FONTS, OFFICE_FONTS, PAGE_ASK, PICTURE_OF, asksForLook, layoutAsks, colourAsks, designTheme, lookFor, lookSuits, mix, stressed, palette, themeFor, topicLook, FONT_ASK } from './themes.js';
const hasColourAsk = (q) => { const c = colourAsks(q); return c.main.length > 0 || Object.keys(c.parts).length > 0; };
import { FORMS, formLook, formOf, frontMatter } from './forms.js';
import { formPdf, invoiceSums } from './layouts.js';
import { CHANGE_HEAD, STATUS_HEAD, TONE, TOTAL_ROW, arrangementAfter, changeOf, docMarkdown, docPdf, docSpec, docTheme, isSchema, menuItems, parseDoc, schemaMarkdown, statusTone, unknownLabel } from './schema.js';
import { ART_ROOM, WORD_PICTURE_NS, artShapes, circle as circlePath, dmlShapes, iconFor, iconShapes, iconSvg, pdfShapes, pictureIcon, svgShapes, wordPicture } from './pictures.js';

const WRITE = /\b(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|need|want|design|lay out|layout|typeset|style|render|redesign|do (?:me |us )?(?:a|an|some)|(?:can|could|may) (?:i|we) (?:have|get)|i'?d (?:like|love)|i would (?:like|love)|how about)\b/i;
const KINDS = [
  ['xlsx', /\b(spreadsheet|excel|xlsx|csv|workbook|budget sheet|timesheet|budgets?|(?:expense|spending|habit|workout|savings|bill) trackers?|trackers?|rotas?)\b/i],
  ['pptx', /\b(slides?|slide deck|deck|presentation|powerpoint|pptx|pitch deck)\b/i],
  ['pdf', /\b(pdf)\b/i],
  ['docx', /\b(literature reviews?|dissertations?(?: chapters?)?|theses|thesis(?: chapters?)?|(?:reflective )?journal entr(?:y|ies)|reflective (?:essays?|pieces?|writing|reports?)|annotated bibliograph(?:y|ies)|bibliograph(?:y|ies)|policy briefs?|briefing (?:notes?|papers?)|position papers?|assignments?|coursework|letter|cover letter|resume|r[eé]sum[eé]|cv|curriculum vitae|report|essay|memo|minutes|contract|agreement|invoice|proposal|document|agendas?|magazines?|articles?|programmes?|(?:event|conference|concert|wedding|school|church|theatre|theater|gala|recital|ceremony|graduation|awards?|show) programs?|(?:artist )?bios?|bio pages?|biograph(?:y|ies)|one-?pagers?|white ?papers?|case[- ]stud(?:y|ies)|portfolios?|newsletters?|cheat ?sheets?|fact ?sheets?|brochures?|tri-?folds?|leaflets?|design systems?|letterheads?|(?:in|as) (?:\d+|two|three|four|five|six) (?:themes|styles|designs|looks|versions)|features? (?:on|about)|editorials?|zines?|timetables?|planners?|chore (?:charts?|rotas?)|(?:workout|training|study|revision) (?:plans?|schedules?)|(?:operations|performance|annual|quarterly|monthly|year[- ]end|business|product|project|board|strategy|strategic|sales|marketing|financial|budget|post[- ]mortem) reviews?|word (doc|document|file)|(?:in|as a|into) word\b(?! of)|docx|statement|notice|press release|job description|(?:service|support|repair|job|work) (?:tickets?|sheets?|orders?)|lesson plan|itinerary|recipe card|meal plan|checklist|template)\b/i],
];
// Printed pieces (2026-11-06; the user: "Create me some wedding invitations for Jayden & Conchita, this does not result
// in a pdf"): a PDF unless another kind is named, in the card layout and a look of their own (themes.js's designTheme).
// (A programme for an occasion, named however: "a programme for Greenfield High School's graduation ceremony" was a
// Word report, 2026-11-07.)
// (And the printed things people ask for most that the lists missed, 2026-11-07: a price list, a book cover, an
// infographic, a calendar, a jam jar's label, a gift tag, a door hanger, a quiz or score sheet, an award, a seating plan,
// a packing list.)
const DESIGN = /\b(price ?lists?|(?:book|album|magazine|cd) covers?|infographics?|calendars?|(?:jar|jam|product|bottle|candle|gift|wine|honey|address|shipping) labels?|labels? for (?:my |our |the |a |some )?(?:[\w-]+ ){0,2}(?:jars?|jams?|marmalades?|jell(?:y|ies)|relish(?:es)?|products?|bottles?|candles?|honey|gifts?|soaps?|sauces?|preserves|chutneys?|pickles?|cookies|biscuits|wines?|beers?|ciders?|kombucha|granola|spices?|teas?|coffees?|lip balms?|bath salts|candy|fudge|brownies)|(?:gift|luggage|bag|party bag|swing|price) tags?|door ?hangers?|(?:quiz|score|answer|bingo|tally) (?:sheets?|cards?)|scoresheets?|awards? for|seating (?:charts?|plans?)|(?:packing|shopping|grocery|to-?do) lists?|programm?es? for\b[^.?!]{0,60}?\b(?:concert|event|wedding|recital|ceremony|show|graduation|assembly|gala|service|festival|play|musical|awards?|night|prize-?giving|speech day)|(?<!(?:service|support|repair|job|help ?desk|work|it|maintenance|trouble|bug|parking|speeding) )tickets?|vouchers?|coupons?|bookmarks?|name (?:tags?|badges?)|(?:concert|event|wedding|school|church|theatre|theater|gala|recital|ceremony|show|play|graduation|awards?) (?:programmes?|programs?)|programmes? for (?:our |the |a |my |his |her |their )?(?:[\w'-]+ )?(?:concert|event|wedding|recital|ceremony|gala|show|play|graduation|service|awards?)|invitations?|invites?|save[- ]the[- ]dates?|(?:greeting|birthday|thank[- ]you|wedding|christmas|holiday|place|get[- ]well|anniversary|valentine'?s?|sympathy|congratulations|name|business|menu|rsvp) ?cards?|postcards?|flyers?|posters?|certificates?|brochures?|leaflets?|order of service|bookmarks?|gift tags?|name tags?|menus?|announcements?|signs?(?!\s+(?:up|in|of|off|out|for me)\b)|printables?|colou?ring (?:pages?|sheets?))\b/i;
// A printed piece asked for with no verb: the message leads with it ("Christmas card for my grandma", "a flyer for my
// bake sale"), not someone's news of one ("I got a lovely Christmas card from my grandma").
const BARE = new RegExp(`^\\s*(?!(?:i|we|she|he|they|you|it|my \\w+ (?:sent|gave|got|made))\\b)(?:(?:a|an|some|the|my)\\s+)?(?:[\\w'&-]+\\s+){0,3}?${DESIGN.source.replace(/^\\b/, '')}`, 'i');
// Questions about documents, not for one ("what is a cover letter?", "how do I write a CV?"); "can you write me a
// CV?" is for one.
const ASKING = /^\s*(what|how|why|when|where|which|who|is|are|does|do|should)\b/i;
// Work on text the person has (pasted, or theirs already): answered in the chat ("make my essay intro better: …").
// ("review" as a verb only: "review my CV", not "an operations review", "the quarterly review": the page test of
// 2026-11-07 found "Make an operations review report as a PDF" answered in the chat.)
const EDITING = /\b(better|improve|proofread|check|fix|correct|rewrite|reword|rephrase|shorten|feedback on)\b|(?<!\b(?:an?|the|this|our|my|your|operations|performance|annual|quarterly|monthly|weekly|year[- ]end|mid[- ]year|business|product|project|board|post[- ]mortem|strategy|strategic|literature|book|film|movie|restaurant|peer|code|design|safety|budget|sales|marketing|financial)\s+)\breview\b(?!\s+(?:report|document|deck|slides|pack|paper))/i;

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
// (A recipe's quantities scaled, "double the quantities", 2026-11-07: answered in the chat, the card's look lost.)
// (And casual ones: "jazz it up", "less text please", "everything is too small": 2026-11-07, answered in the chat.)
const REVISE = /\b(cent(?:er|re)d|jazz(?:ed)? (?:it |this )?up|liven (?:it |this )?up|spice (?:it |this )?up|tone (?:it|this) down|less text|fewer words|(?:less|too) wordy|too much text|too (?:small|tiny|big|long|plain|busy|boring)|easier to read|hard to read|on one line|mark(?:ed)? the|label the|number(?:ed)? the|bold(?:er)?|underlin(?:e|ed|ing)|italic(?:s|i[sz]e)?|spacing|spaced?|caps|capitals|upper ?case|doubl(?:e|ing)|halv(?:e|ing)|tripl(?:e|ing)|scal(?:e|ing) (?:it|this|the recipe|(?:it |the recipe )?(?:up|down))|(?:to )?serves? \d+|for \d+ (?:people|servings|guests|kids|adults)|move|put|place|centre|center|align|swap|hide|show|enlarge|shrink|resize|bigger|smaller|adjust(?:ing)?|chang(?:e|ing)|edit(?:ing)?|updat(?:e|ing)|revis(?:e|ing)|rewrit(?:e|ing)|redo|re-do|add(?:ing)?|remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|includ(?:e|ing)|shorten(?:ing)?|lengthen(?:ing)?|expand(?:ing)?|extend(?:ing)?|cut(?:ting)?|trim(?:ming)?|fix(?:ing)?|turn(?:ing)?|convert(?:ing)?|put(?:ting)?|reformat|format|shorter|longer|simpler|replac(?:e|ing)|swap(?:ping)?|renam(?:e|ing)|translat(?:e|ing)|simplify|tweak|improv(?:e|ing)|modify|reword|rephrase|polish|tailor|reorder|sort|split|merg(?:e|ing)|combin(?:e|ing)|instead|mak(?:e|ing) (?:it|this|that|them|the|these|those|each|every|all|my|a bit|some))\b|\btoo (?:long|short|much|many|plain|boring|busy|wordy|formal|casual|bland|dull)\b/i;
// A question about it ("is there anything I've missed?") is answered as one; "what about adding a map?" isn't one.
const ASKING_BACK = /^\s*(what|how|why|when|where|which|who|is|are|does|do|should)\b(?!\s+about\b)/i;
// Thanks, which may name the look ("love the colours") without asking for another.
// What is said of the document before, which asks for it better ("the formatting of the document can be better", "this
// looks bad", "tidy it up": the user's went to the chat, 2026-11-07).
const FEEDBACK = /\b(format+(?:ing|ed)?|layout|laid out|design|spacing|looks?|looking|style|presentation)\b[^.?!]*\b(better|nicer|improved?|bad|ugly|plain|boring|off|wrong|messy|cluttered|cramped|weird|odd|poor|meh)\b|\b(tidy|neaten|clean|smarten|spruce)\b[^.?!]*\bup\b|\b(polish|improve|prettier|nicer|neater|cleaner|tidier|more professional)\b|\b(looks?|it'?s|that'?s) (?:bad|ugly|messy|boring|plain|off|wrong)\b/i;
// What is said of what it says, which asks for more (the user's "its kind of light on information" about a deck went
// to the chat, 2026-11-07: the model, without the schema's note, wrote the deck again as text with its blocks empty).
const THIN = /\b(light|thin|short|sparse|skimpy|scant|bare|lacking) on (?:the )?(?:info(?:rmation)?|details?|content|substance|facts|examples|words|text|data|numbers|figures|specifics)\b|\b(not|isn'?t|wasn'?t) (?:very |that |really )?(?:enough|much|many)\b[^.?!]*\b(info(?:rmation)?|detail|details|content|depth|substance|facts|examples|words|points)\b|\b(?:too|a bit|kind of|kinda|rather|quite|very|pretty|so|really) (?:thin|sparse|bare|basic|brief|short|shallow|vague|generic|empty|light|skimpy|simple|superficial|lacking)\b|\b(?:needs?|want|wanted|could use|should have|more) (?:a (?:bit|lot) )?(?:more|extra|further)? ?(?:info(?:rmation)?|detail|details|content|depth|substance|facts|examples|meat|points)\b|\b(?:missing|lacks?|lacking) (?:some |any |the )?(?:info(?:rmation)?|detail|details|content|depth|substance)\b|\b(flesh (?:it|this|that) out|go deeper|more in[- ]depth|elaborate|expand on)\b/i;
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
  if (prev && !ASKING_BACK.test(q) && (REVISE.test(q) || FEEDBACK.test(q) || THIN.test(q) || convert || (asksForLook(q) && !THANKS.test(q)))) {
    // A picture stays a picture ("make it blue", "add a hat"), and has no look of the page's: it is drawn as asked.
    if (prev.kind === 'svg') return { kind: 'svg', revise: true, about: prev.about, theme: null };
    // (A slide named, "the title slide", "slide 3", isn't asking for slides: a Word newsletter became a deck, 2026-11-07.)
    const kindQ = prev.kind === 'pptx' ? q : q.replace(/\b(?:the\s+)?(?:title|first|last|cover|opening|closing|next|final|\d+(?:st|nd|rd|th)?)\s+slides?\b|\bslides?\s+\d+\b/gi, ' ');
    const kind = FORMATS.find(([, re]) => re.test(kindQ))?.[0] ?? prev.kind;
    // Its form (forms.js) kept while it is a PDF or Word document.
    const turn = withForm({ kind, revise: true, about: prev.about, theme: themeFor(q, prev.theme, prev.about), form: kind === 'pdf' || kind === 'docx' ? prev.form ?? null : null });
    // Only its look changed ("make the heart black", "move the heart to the bottom"): the reply before laid out again,
    // without the model (the user's "move the heart to the bottom" had the 0.8B think 43 s and write its text twice).
    // ("Gold text", "white writing": a colour for the words, not new words; the 4B, asked by the model to "make the
    // background dark navy with gold text", wrote its poster four times with that in the titles, 2026-11-07.)
    // ("Make the name bigger": a size, not a new name.)
    let said = hasColourAsk(q) ? q.replace(/\b(text|writing|words|fonts?|lettering)\b/gi, '') : q;
    // ("Use a script font for the names": a font, not new names.)
    if (/\b(fonts?|typefaces?|lettering)\b/i.test(q) && FONT_ASK.test(q)) said = said.replace(/\b(names?|title|headings?|text|words|writing|fonts?|typefaces?|lettering)\b/gi, '');
    // ("Make the section headings gold", "the prices in gold": a part's colour, not a new section or price.)
    if (hasColourAsk(q) && !/\d/.test(q)) said = said.replace(/\b(sections?|prices?|costs?|names?|dates?|times?)\b/gi, '');
    if (/\b(bigger|larger|smaller|enlarge|shrink)\b/i.test(q)) said = said.replace(/\b(?:(?:the|my|our|their|his|her) (?:\w+'s )?|\w+'s )names?\b/gi, '');
    // (A slide taken out or a new title: the page's.)
    if (layoutAsks(q).drop || layoutAsks(q).title || layoutAsks(q).subtitle || layoutAsks(q).numbered !== undefined || layoutAsks(q).spacing) said = '';
    // ("Make it fit on one page": the page's.)
    if (layoutAsks(q).fit) said = said.replace(/\b(fit|pages?)\b/gi, '');
    // (An item put at a place in a list, or a signature line: the page's, not new words.)
    if (layoutAsks(q).insert && typeof layoutAsks(q).insert.at === 'number') said = said.replace(/\b(add(?:ing)?|insert|put)\b/gi, '');
    if (layoutAsks(q).sign) said = said.replace(/\b(add(?:ing)?|put|include|signed?|names?|lines?)\b/gi, '');
    // (A size, a line-up or a border asked of the text, the title or the name: the page's, not new words.)
    const moved = layoutAsks(q);
    if (moved.textSize || moved.align || moved.frame || moved.titleSize || moved.headingsSize || moved.caps) said = said.replace(/\b(text|words|writing|fonts?|names?|title|headings?|sections?|border|frame)\b/gi, '');
    if (moved.frame === 'add') said = said.replace(/\b(add(?:ing)?|put|draw)\b/gi, '');
    // ("Add a gold seal": an emblem, the page's.)
    if (moved.picture === 'seal') said = said.replace(/\b(add(?:ing)?|put|include|give it|with|seal|rosette|medal(?:lion)?|stamp|emblem)\b/gi, '');
    if (moved.inkDark) said = said.replace(/\b(text|words|writing|font)\b/gi, '');
    // ("Make the date bigger", "move the price to the top": the details, sized or moved, the page's.)
    if ((moved.detailsSize || moved.details) && !/\d/.test(q)) said = said.replace(/\b(date|time|venue|address|details?|phone|number|price|cost|fee|contact|move|put)\b/gi, '');
    if (moved.align) said = said.replace(/\b(everything|text|it all)\b/gi, '');
    // ("Can the title be on one line", "make the writing easier to read": a size, the page's.)
    if (moved.titleSize || moved.textSize) said = said.replace(/\b(?:on|in|onto|fit (?:on|in)) (?:one|a single) line\b|\b(?:easier|hard|difficult) to read\b/gi, '');
    // ("Move the date to the top": where the details go, the page's, where the message gives no new value.)
    if ((moved.details === 'top' || moved.details === 'bottom') && !/\d/.test(q)) said = said.replace(/\b(move|put|place|bring|date|time|venue|address|details|info(?:rmation)?|location|number|phone|contact)\b/gi, '');
    // ("Put the prices on the right": where a menu's prices go, the page's.)
    if (moved.justify !== undefined || moved.contents || moved.cover || moved.numbers || moved.breakBefore || moved.titleAlign) said = said.replace(/\b(text|table of contents|contents|cover|title|pages?|numbers?|sections?|put|move|start|begin|add(?:ing)?|insert|include)\b/gi, '').replace(moved.breakBefore ? new RegExp(moved.breakBefore.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi') : /$^/, '');
    if (moved.standOut) said = said.replace(/\b(sections?|parts?|box|highlight(?:ed)?|stand out)\b/gi, '').replace(new RegExp(moved.standOut.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi'), '');
    if (moved.prices) said = said.replace(/\b(prices?|costs?|put|move|place|line|align(?:ed)?|names?|dish(?:es)?|items?)\b/gi, '');
    // ("Make the price stand out": the page's.)
    if (moved.stress) said = said.replace(/\b(price|cost|fee|date|time|phone|number|address|venue|place|location|email|website|reward|deadline|discount|offer)s?\b/gi, '');
    // ("Add a picture of a lemon": the page's to draw, not new words.)
    if ((turn.theme?.layout?.picture || turn.theme?.layout?.backdrop) && PICTURE_OF.test(q)) said = said.replace(PICTURE_OF, '').replace(/\b(add(?:ing)?|put|background)\b/gi, '');
    // The same document as a PDF or in Word, nothing else asked ("make it a pdf": the model wrote the letter again to
    // change its format, 2026-11-07): laid out again by the page.
    const swap = kind !== prev.kind && /^(pdf|docx)$/.test(kind) && /^(pdf|docx)$/.test(prev.kind) && /^\s*(?:can you\s+|could you\s+|please\s+)?(?:make|put|turn|give|send|save|export|convert|change)\s+(?:it|this|that|me)?\s*(?:as|in|into|to|it)?\s*(?:a\s+)?(?:pdf|word(?: doc(?:ument)?)?|docx)\b\s*(?:file|version|format|document)?\s*(?:instead|please|too)?\s*[.!?]*\s*$/i.test(q);
    if (swap) return { ...turn, theme: turn.theme ?? prev.theme, restyle: true };
    return kind === prev.kind && !CONTENT.test(said) && !THIN.test(q) && JSON.stringify(turn.theme) !== JSON.stringify(prev.theme) ? { ...turn, restyle: true } : turn;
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
  // A letter, a CV, an invoice or an agenda in its own sober look, whatever it is about (a cover letter for "Bright
  // Studio" was a party, 2026-11-07; a barista's CV would be a kitchen's).
  const look = /^(letter|cv|invoice|agenda)$/.test(turn.form) ? formLook(turn.form) : topicLook(turn.about) ?? formLook(turn.form);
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

// The kind of document a request names where it has no form or piece (schema.js's skeletons): a programme.
const KIND_WORDS = [
  // (Before the essay's words: a poster for a thesis is a poster.)
  ['research', /\b(?:research|academic|scientific|conference|science(?: fair)?|thesis|honours|scholarly) posters?\b|\bposters? (?:presentation|for (?:my|our|a|the) (?:[\w-]+ ){0,2}(?:thesis|research|study|project|dissertation|experiment)|(?:about|on) (?:my|our) (?:[\w-]+ ){0,2}(?:thesis|research|study|experiment|dissertation))\b/i],
  ['brochure', /\b(brochures?|tri-?folds?|pamphlets?)\b/i],
  ['infographic', /\b(infographics?|fact ?sheets? (?:about|on))\b/i],
  ['seating', /\b(seating (?:charts?|plans?)|table plans?|seating arrangements?)\b/i],
  ['cover', /\b((?:book|album|magazine|cd|record|novel|ebook|e-book) covers?|covers? (?:for|of) (?:my |our |the |a )?(?:[\w-]+ ){0,2}(?:book|novel|album|magazine|zine))\b/i],
  ['label', /\b(labels?|(?:gift|luggage|bag|party bag|swing|price) tags?|door ?hangers?)\b/i],
  ['essay', /\b(essays?|dissertations?|thesis|theses|assignments?|coursework|term papers?|research papers?|literature reviews?|argumentative|persuasive (?:piece|writing)|reflective (?:essays?|pieces?|writing|journal)|journal entr(?:y|ies)|position papers?)\b/i],
  ['tags', /\b(name (?:tags?|badges?|labels?)|place cards?|badges? for)\b/i],
  ['signup', /\b((?:quiz|score|answer|bingo|tally) (?:sheets?|cards?)|scoresheets?|sign[- ]?up (?:sheets?|forms?|lists?)|attendance (?:sheets?|registers?)|registration (?:sheets?|forms?)|roll call)\b/i],
  ['chart', /\b(seating (?:charts?|plans?)|chore (?:charts?|lists?|rotas?)|rotas?|rosters?|timetables?|(?:weekly|daily|monthly) (?:planners?|charts?|schedules?)|(?:habit|reward|sticker|progress) (?:charts?|trackers?)|trackers?)\b/i],
  ['programme', /\b(programmes?|(?:concert|event|wedding|school|church|theatre|theater|gala|recital|ceremony|show|graduation|awards?) programs?|programs? for (?:our|the|a|my) (?:\w+ )?(?:concert|event|wedding|recital|ceremony|show)|running order|order of (?:service|events)|agenda|itinerary|schedule|timetable|line-?up)\b/i]];
/** The kind of document a request's own words name (an essay, a seating plan, a programme…), or null. */
export const kindWordOf = (about) => KIND_WORDS.find(([, re]) => re.test(String(about ?? '')))?.[0] ?? null;
/** What a request is for, for the note a model answering alone is given (schema.js's schemaNoteAlone). */
export const whatOf = (about, form = null) => kindWordOf(about) ?? form ?? pieceOf(about) ?? null;
/** Whether a request is for a printed piece (an invitation, a card, a poster), laid out as a card. */
export const isPrintPiece = (question) => DESIGN.test(String(question ?? ''));
// Which kind of printed piece, for what the model is told to write (chat-worker.js's PIECES): a Christmas card for
// grandma came back as an invitation with [Date], [Time] and [Location] (2026-11-06).
const PIECES = [
  ['invitation', /\b(invitations?|invites?|save[- ]the[- ]dates?|rsvp)\b/i], ['certificate', /\b(certificates?|awards? for)\b/i], ['menu', /\b(menus?|price ?lists?)\b/i],
  ['label', /\b(labels?|tags?|door ?hangers?)\b/i],
  ['ticket', /\b((?<!(?:service|support|repair|job|help ?desk|work|it|maintenance|trouble|bug|parking|speeding) )tickets?|vouchers?|coupons?)\b/i], ['card', /\b(cards?|postcards?)\b/i], ['poster', /\b(posters?|flyers?|leaflets?|signs?|brochures?|printables?|announcements?)\b/i],
];
/** The kind of printed piece a request is for ('invitation', 'card', 'poster', 'certificate', 'menu'), or null. */
export const pieceOf = (question) => (DESIGN.test(String(question ?? '')) ? PIECES.find(([, re]) => re.test(question))?.[0] ?? 'poster' : null);

/** documentTurn for each of a conversation's questions, in order; `judged[i]`, where the model chose the kind of the
 *  i-th ('chat' or a kind of file), is taken as it is. */
export function documentTurns(questions, judged = []) {
  const out = [];
  questions.forEach((q, i) => {
    // A judged turn: its kind, or { kind, form } where the model chose a form too.
    if (judged[i] !== undefined && judged[i] !== null) return out.push(judgedTurn(q, judged[i].kind ?? judged[i], judged[i].form));
    const prev = out.at(-1) ?? null, before = out.at(-2) ?? null;
    // "Undo that", "change it back": the document as it was before the last change, its look too (2026-11-07: "undo
    // that" was answered in the chat, "change it back" kept the blue). The page lays out the reply before it again.
    if (prev && before && UNDO.test(q)) return out.push({ ...before, revise: true, restyle: true, undo: true });
    let turn = documentTurn(q, prev);
    // "Actually make it smaller" after a size was changed: the same part (it went to the model).
    const resize = /\b(?:make|set)\s+(?:it|that|them)\s+(?:a\s+(?:bit|little)\s+)?(bigger|larger|smaller)\b/i.exec(q);
    if (prev?.theme?.layout && resize && turn) {
      const last = ['titleSize', 'textSize', 'detailsSize', 'iconSize'].find((k) => prev.theme.layout[k] && prev.theme.layout[k] !== before?.theme?.layout?.[k]);
      if (last) turn = { ...turn, revise: true, restyle: true, theme: { ...turn.theme, layout: { ...turn.theme?.layout, [last]: /smaller/i.test(resize[1]) ? 'small' : 'big' } } };
    }
    out.push(turn);
  });
  return out;
}
// Asks for the change before to be taken back.
const UNDO = /^\s*(?:(?:please|ok|hmm|actually|no),?\s+)*(?:undo(?: that| it| the last (?:change|one))?|change it back|put it back|revert(?: it| that)?|go back(?: to (?:how it was|what it was|the (?:old|previous|last|original|first)(?: one| version)?(?!\s+(?:layout|arrangement|design|colou?rs?|fonts?|look|title|heading))|before)|\s*[.!]?\s*$)|take that back|i (?:liked|preferred) (?:it )?(?:better )?before|the (?:old|previous|original|first) (?:one|version) was better)\b/i;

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
  // Not a slide's ("## Slide 1: The Problem & Solution" named the 4B's Brewbox deck, 2026-11-07): the request then.
  const heading = blocks[0]?.type === 'heading' && (blocks[0].level === 1 || (blocks[0].level === 2 && !/^\s*slide\s*\d+\b/i.test(plain(blocks[0].runs)))) ? blocks[0] : null;
  let base = heading ? plain(heading.runs) : String(question ?? '').replace(/^\s*(please\s+)?(((is|would) it (be )?possible (for you )?to|(can|could|would|will) you|i'?d like (you )?to|i would like (you )?to|i need you to|help me)\s+)?(please\s+)?(write|draft|make|create|generate|prepare|produce|put together|compose|type up|give me|i need|i want|draw|sketch|illustrate|paint|doodle|design)\s+(me\s+|us\s+|for (?:me|us)\s+)?((a|an|the|my|some)\s+)?((simple|quick|little|cute|small)\s+)?((picture|image|drawing|illustration|sketch|cartoon|painting|svg)\s+(of\s+)?((a|an|the|my|some)\s+)?)?/i, '');
  base = base.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').split('-').slice(0, 6).join('-') || 'document';
  return `${base}.${kind}`;
}

// Words that read on a colour: dark on a light one, white on a dark one.
const inkOn = (bg) => ([0, 2, 4].reduce((a, i, k) => a + (parseInt(String(bg).slice(i, i + 2), 16) / 255) * [0.2126, 0.7152, 0.0722][k], 0) > 0.55 ? '1A1A1A' : 'FFFFFF');
// A deck's cover: the banner's own ink, or one that reads on the heading colour it falls back to (the art deco
// look has no banner: its title was gold on gold in the file, white on gold in the view, 2026-11-07).
const coverInk = (t) => (t.band ? t.bandInk ?? inkOn(t.band) : inkOn(t.head));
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

// A run's properties in the order Word's schema wants them; `bold` and `colour` for every run (a table's header). A
// link is a hyperlink (its address one of the file's relationships, WORD_LINKS), underlined in the look's accent.
let WORD_LINKS = [];
function docxRuns(rs, { bold = false, colour = null, accent = '0563C1' } = {}) {
  return rs.map((r) => {
    const props = [r.c ? '<w:rStyle w:val="Code"/>' : '', r.b || bold ? '<w:b/>' : '', r.i ? '<w:i/>' : '', r.s ? '<w:strike/>' : '', r.href ? `<w:color w:val="${accent}"/><w:u w:val="single"/>` : colour ? `<w:color w:val="${colour}"/>` : ''].join('');
    const run = `<w:r>${props ? `<w:rPr>${props}</w:rPr>` : ''}<w:t xml:space="preserve">${esc(r.t)}</w:t></w:r>`;
    if (!r.href) return run;
    const id = `rIdL${WORD_LINKS.length + 1}`;
    WORD_LINKS.push({ id, url: r.href });
    return `<w:hyperlink r:id="${id}">${run}</w:hyperlink>`;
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

function docxBody(blocks, t, ids, nested = false) {
  const themed = t.name !== 'plain', out = [];
  let at = 0;
  if (themed && !nested) {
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
    else if (b.type === 'quote' && b.lines) out.push(docxPara(docxLines(b.lines), 'Quote'));
    else if (SCHEMA_BLOCKS.has(b.type)) out.push(...docxSchemaBlock(b, t, ids));
    else if (b.type === 'list' && menuItems(b)) {
      // Dishes with prices (schema.js's menuItems): the name bold, the price at the right margin on a dotted
      // leader, what is in it in italics under them (the menu as Word was run-on lines, "[£6.50]" and all).
      for (const d of menuItems(b)) {
        out.push(`<w:p><w:pPr><w:keepNext/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="${WORD_TEXT}"/></w:tabs><w:spacing w:before="120" w:after="0"/></w:pPr>${wRun(d.name, { b: true, colour: themed ? t.dish ?? t.head : null })}<w:r><w:tab/></w:r>${wRun(d.price, { b: true, colour: themed ? t.parts?.prices ?? t.accent : null, sz: /^(price|cost|fee)$/.test(t.layout?.stress ?? '') ? 30 : 0 })}</w:p>`);
        if (d.desc) out.push(wPara(wRun(d.desc, { i: true, sz: 19, colour: mix(t.ink, t.paper, 0.35) }), { after: 60 }));
      }
    } else if (b.type === 'list') docxList(b, 0, out, t);
    else if (b.type === 'code') out.push(...b.code.split('\n').map((l) => docxPara(docxRuns([{ t: l, c: true }]), 'CodeBlock')));
    else if (b.type === 'rule') out.push(`<w:p><w:pPr><w:pBdr><w:bottom w:val="${themed ? BORDER[t.rule] ?? 'single' : 'single'}" w:sz="4" w:space="1" w:color="${themed ? t.line : '999999'}"/></w:pBdr></w:pPr></w:p>`);
    else if (b.type === 'table') {
      const cols = Math.max(b.head.length, ...b.rows.map((r) => r.length));
      // As in the PDF: a status column's cells shaded by how things stand, a change column's signed figures green or
      // red, a totals row bold.
      const heads = b.head.map((h) => plain(h)), statusCol = heads.map((h) => STATUS_HEAD.test(h)), changeCol = heads.map((h) => CHANGE_HEAD.test(h));
      const cell = (rs, head, zebra, i = 0, total = false) => {
        const box = boxed(rs), text = plain(rs).trim(), tone = !head && statusCol[i] ? statusTone(text) : null;
        const ch = !head && changeCol[i] ? changeOf(text) : null;
        const fill = tone ? mix('FFFFFF', TONE[tone], 0.16) : head && themed ? t.tableHead : total ? mix(t.paper, t.ink, 0.07) : zebra ? t.zebra : null;

        const mark = box ? `<w:r><w:rPr>${SYMBOL}${themed ? `<w:color w:val="${t.box}"/>` : ''}</w:rPr><w:t xml:space="preserve">${box.done ? '☒' : '☐'} </w:t></w:r>` : '';
        const colour = head && themed ? t.tableHeadInk : tone ? mix(TONE[tone], '000000', 0.15) : ch?.dir ? TONE[ch.verdict] : null;
        return `<w:tc><w:tcPr><w:tcW w:w="${Math.floor(9000 / cols)}" w:type="dxa"/>${fill ? `<w:shd w:val="clear" w:color="auto" w:fill="${fill}"/>` : ''}</w:tcPr>${docxPara(mark + docxRuns(box ? box.runs : rs, { bold: head || total, colour }))}</w:tc>`;
      };
      const row = (r, head, k) => { const total = !head && k === b.rows.length - 1 && TOTAL_ROW.test(plain(r[0] ?? []).trim()); return `<w:tr>${Array.from({ length: cols }, (_, i) => cell(r[i] ?? [], head, themed && t.zebra && k % 2 === 1, i, total)).join('')}</w:tr>`; };
      out.push(`<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblBorders>${['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((s) => `<w:${s} w:val="single" w:sz="4" w:space="0" w:color="${themed ? t.line : '999999'}"/>`).join('')}</w:tblBorders></w:tblPr>${row(b.head, true, 0)}${b.rows.map((r, k) => row(r, false, k)).join('')}</w:tbl>`);
    }
  }
  return out.join('');
}

// --- The layout schema's blocks in Word (schema.js; 2026-11-07, the user: "Does this extend to slides and docx?") ---

const SCHEMA_BLOCKS = new Set(['stats', 'chart', 'callout', 'columns', 'sidebar', 'picture', 'fields', 'signature', 'contents', 'action', 'cover', 'pagebreak', 'centre', 'quote', 'split', 'panel', 'bottom', 'group', 'unknown', 'caption', 'timeline']);
// The text's width on the page, in twentieths of a point (A4 with inch margins; set for the document being written).
let WORD_TEXT = 9026;
const wRun = (text, { b = false, i = false, sz = 0, colour = null, caps = false } = {}) => `<w:r><w:rPr>${b ? '<w:b/>' : ''}${i ? '<w:i/>' : ''}${caps ? '<w:caps/>' : ''}${colour ? `<w:color w:val="${colour}"/>` : ''}${sz ? `<w:sz w:val="${sz}"/>` : ''}</w:rPr><w:t xml:space="preserve">${esc(text)}</w:t></w:r>`;
const wPara = (runs, { jc = '', before = null, after = null, shd = null, border = '', keep = false } = {}) => `<w:p><w:pPr>${keep ? '<w:keepNext/>' : ''}${border}${shd ? `<w:shd w:val="clear" w:color="auto" w:fill="${shd}"/>` : ''}${before !== null || after !== null ? `<w:spacing${before !== null ? ` w:before="${before}"` : ''}${after !== null ? ` w:after="${after}"` : ''}/>` : ''}${jc ? `<w:jc w:val="${jc}"/>` : ''}</w:pPr>${runs}</w:p>`;
const NO_BORDERS = `<w:tblBorders>${['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((x) => `<w:${x} w:val="nil"/>`).join('')}</w:tblBorders>`;
const wCell = (inner, w, { fill = null, left = null, pad = 140 } = {}) => `<w:tc><w:tcPr><w:tcW w:w="${Math.round(w)}" w:type="dxa"/>${left ? `<w:tcBorders><w:left w:val="single" w:sz="24" w:space="0" w:color="${left}"/></w:tcBorders>` : ''}${fill ? `<w:shd w:val="clear" w:color="auto" w:fill="${fill}"/>` : ''}<w:tcMar><w:top w:w="${pad}" w:type="dxa"/><w:left w:w="${pad + 40}" w:type="dxa"/><w:bottom w:w="${pad}" w:type="dxa"/><w:right w:w="${pad + 40}" w:type="dxa"/></w:tcMar></w:tcPr>${inner || '<w:p/>'}</w:tc>`;
// A table of cells without lines (and a paragraph after it, so the next table isn't joined to it).
const wTable = (rows, widths, gap = 0) => `<w:tbl><w:tblPr><w:tblW w:w="${Math.round(widths.reduce((a, b) => a + b, 0))}" w:type="dxa"/>${NO_BORDERS}<w:tblLayout w:type="fixed"/>${gap ? `<w:tblCellSpacing w:w="${gap}" w:type="dxa"/>` : ''}</w:tblPr><w:tblGrid>${widths.map((w) => `<w:gridCol w:w="${Math.round(w)}"/>`).join('')}</w:tblGrid>${rows.map((r) => `<w:tr><w:trPr><w:cantSplit/></w:trPr>${r.join('')}</w:tr>`).join('')}</w:tbl>${wPara('', { after: 120 })}`;
// A picture's place: a soft box with the icon of what it shows, `w` by `h` points.
// The sources a document cites: the items under its References (or Bibliography, Sources, Works Cited) with a year in
// them, not a [source] left to fill. The page can't check them (the 4B's report "with references" cited "Smith, J.
// (2023)" in a journal that may not exist, 2026-11-07), so it says to.
export function citedOf(doc) {
  const at = doc.blocks.findIndex((b) => b.type === 'heading' && /^(?:\d+\.\s*)?(references|bibliography|sources|works cited|reference list|further reading)\s*$/i.test(plain(b.runs).trim()));
  if (at < 0) return 0;
  let n = 0;
  for (let k = at + 1; k < doc.blocks.length && doc.blocks[k].type !== 'heading'; k++) {
    const b = doc.blocks[k];
    const lines = b.type === 'list' ? b.items.map((it) => it.lines.map(plain).join(' ')) : b.type === 'para' ? b.lines.map(plain) : [];
    n += lines.filter((l) => /\b(1[6-9]|20)\d{2}\b/.test(l) && !/\[(?:source|author|year|title)[^\]]*\]/i.test(l)).length;
  }
  return n;
}
// A size asked for ("make the titles bigger" on a deck, 2026-11-07: slides kept theirs) as a factor.
const sizeOf = (asked, big) => (asked === 'big' ? big : asked === 'small' ? 0.82 : 1);
function wPicture(t, about, w, h, ids, chosen = null) {
  const is = Math.min(w, h) * 0.45, ox = (w - is) / 2, oy = (h - is) / 2;
  const shapes = [{ cmds: [['M', 0, 0], ['L', w, 0], ['L', w, h], ['L', 0, h], ['Z']], fill: mix(t.paper, t.accent, 0.13) }, ...iconShapes(chosen ?? iconFor(about, t.name), mix(t.accent, t.paper, 0.25)).map((sh) => ({ ...sh, cmds: sh.cmds.map(([c, ...n]) => [c, ...n.map((v, k) => (k % 2 ? oy + (v * is) / 100 : ox + (v * is) / 100))]) }))];
  return wordPicture(shapes, (pt) => pt, w, h, ids());
}
const wReadable = (hex) => { const [r, g, b] = [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255); return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 ? '1A1A1A' : 'FFFFFF'; };
// The section breaks a ::: columns block sits between (Word's columns are a section's).
let WORD_SECTION = '';
const wSection = (cols) => `<w:p><w:pPr><w:sectPr>${WORD_SECTION}<w:cols w:num="${cols}" w:space="440"/><w:type w:val="continuous"/></w:sectPr></w:pPr></w:p>`;

function docxSchemaBlock(b, t, ids) {
  const muted = mix(t.ink, t.paper, 0.4), W0 = WORD_TEXT, inner = (blocks) => docxBody(blocks, t, ids, true);
  switch (b.type) {
    case 'stats': {
      const per = Math.min(4, b.tiles.length || 1), w = W0 / per, rows = [];
      for (let k = 0; k < b.tiles.length; k += per) rows.push(b.tiles.slice(k, k + per).map((tile) => {
        const ch = tile.change ? changeOf(tile.change) : null, tone = ch?.verdict ? TONE[ch.verdict] : null;
        const change = ch ? wPara(wRun(`${ch.dir === 'up' ? '▲ ' : ch.dir === 'down' ? '▼ ' : ''}${ch.text}`, { b: true, sz: 17, colour: tone ?? muted }), { after: 0, before: 40 }) : '';
        return wCell(wPara(wRun(tile.value, { b: true, sz: 40, colour: t.head }), { after: 40 }) + wPara(wRun(tile.label, { sz: 18, colour: muted }), { after: 0 }) + change, w, { fill: mix(t.paper, t.accent, 0.12), left: tone ?? t.accent });
      }));
      return [wTable(rows, Array(per).fill(w), 60)];
    }
    // (The one asked to stand out: larger, bold, in the accent colour.)
    case 'fields': return [wTable(b.fields.map(([k, v]) => [wCell(wPara(wRun(k, { b: true, sz: 19, colour: muted }), { after: 0 }), W0 * 0.3, { pad: 60 }), wCell(wPara(stressed(t.layout?.stress, k, v) ? wRun(v, { b: true, sz: 34, colour: t.accent }) : wRun(v), { after: 0 }), W0 * 0.7, { pad: 60 })]), [W0 * 0.3, W0 * 0.7])];
    case 'callout': case 'sidebar': case 'panel': {
      const tone = b.type === 'panel' ? (/#?([0-9a-f]{6})\b/i.exec(b.colour ?? '')?.[1]?.toUpperCase() ?? t.accent) : ({ warning: 'C0392B', caution: 'C0392B', important: 'B5652B', tip: '2E7D32' }[b.tone] ?? t.accent);
      const label = b.title || (b.type === 'callout' && b.tone !== 'box' ? b.tone[0].toUpperCase() + b.tone.slice(1) : '');
      // A panel's own colour, lightened where the words (in the page's ink) wouldn't read on it.
      const fill = b.type === 'panel' ? (wReadable(tone) === 'FFFFFF' ? mix(tone, 'FFFFFF', 0.78) : tone) : mix(t.paper, tone, b.type === 'sidebar' ? 0.06 : 0.09);
      return [wTable([[wCell((label ? wPara(wRun(label, { b: true, colour: tone }), { after: 60 }) : '') + inner(b.blocks), W0, { fill, left: b.type === 'panel' ? null : tone })]], [W0])];
    }
    case 'chart': {
      // Bars as shaded paragraphs, each as long as its value (its right indent the rest): Word's own text, which the
      // reader can edit; a pie's slices as shares.
      const vals = b.rows.map((r) => Number(String(r[1] ?? '').replace(/[^\d.\-]/g, '')) || 0), max = Math.max(1e-9, ...vals), total = vals.reduce((a, v) => a + v, 0) || 1;
      const lw = W0 * 0.28, bw = W0 * 0.72;
      return [wPara(wRun(b.title || 'Chart', { b: true, colour: t.head }), { after: 80, keep: true }), wTable(b.rows.map((r, k) => {
        const share = b.kind === 'pie' ? vals[k] / total : vals[k] / max, label = b.kind === 'pie' ? `${Math.round((100 * vals[k]) / total)}%` : String(r[1] ?? '');
        return [wCell(wPara(wRun(r[0] ?? '', { sz: 19 }), { after: 0, jc: 'right' }), lw, { pad: 30 }), wCell(`<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="${k % 2 ? mix(t.accent, t.paper, 0.35) : t.accent}"/><w:spacing w:after="0"/><w:ind w:right="${Math.round((bw - 160) * (1 - Math.max(0.02, share)))}"/></w:pPr>${wRun(` ${label}`, { sz: 18, b: true, colour: wReadable(t.accent) })}</w:p>`, bw, { pad: 30 })];
      }), [lw, bw])];
    }
    case 'picture': {
      const share = { icon: 0.15, quarter: 0.25, third: 0.34, half: 0.5, whole: 1 }[b.size] ?? (b.shape === 'small' ? 0.5 : 1), w = (W0 / 20) * share;
      const h = w * ({ tall: 1.25, square: 1, small: 0.75, banner: 0.3, full: 0.75, wide: 0.56 }[b.shape] ?? 0.56);
      return [wPara(wPicture(t, b.about, w, Math.min(h, 420), ids, b.icon), { jc: b.side === 'right' ? 'right' : b.side === 'left' ? 'left' : 'center', after: b.caption ? 40 : 160 }), ...(b.caption ? [wPara(wRun(b.caption, { i: true, sz: 18, colour: muted }), { jc: 'center' })] : [])];
    }
    case 'split': {
      const half = W0 / 2, pic = wCell(wPara(wPicture(t, b.about, half / 20 - 16, (half / 20) * 0.8, ids, b.icon), { after: 0 }), half, { pad: 40 });
      const text = wCell(inner(b.blocks), half, { pad: 120 });
      return [wTable([b.side === 'right' ? [text, pic] : [pic, text]], [half, half])];
    }
    case 'quote': {
      const border = `<w:pBdr><w:top w:val="single" w:sz="8" w:space="8" w:color="${t.accent}"/><w:bottom w:val="single" w:sz="8" w:space="8" w:color="${t.accent}"/></w:pBdr>`;
      if (!b.pull) return [docxPara(docxRuns([{ t: b.text }]), 'Quote')];
      return [wPara(wRun(`“${b.text}”`, { i: true, sz: 32, colour: t.head }) + (b.by ? `<w:r><w:br/></w:r>${wRun(`— ${b.by}`, { sz: 19, colour: muted })}` : ''), { jc: 'center', border, before: 240, after: 240 })];
    }
    case 'signature': {
      const per = Math.min(3, b.people.length), w = W0 / per, rows = [];
      for (let k = 0; k < b.people.length; k += per) rows.push(b.people.slice(k, k + per).map((who) => wCell(wPara('', { before: 600, after: 0, border: `<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="${t.ink}"/></w:pBdr>` }) + wPara(wRun(who, { sz: 18, colour: muted }), { after: 0 }), w, { pad: 100 })));
      return [wTable(rows, Array(per).fill(w))];
    }
    case 'action': return [wPara(wRun(` ${b.text} `, { b: true, sz: 26, colour: wReadable(t.accent) }), { jc: 'center', shd: t.accent, before: 200, after: b.more ? 60 : 240 }), ...(b.more ? [wPara(wRun(b.more, { sz: 18, colour: muted }), { jc: 'center' })] : [])];
    case 'contents': return [docxPara(docxRuns([{ t: b.title || 'Contents' }]), 'Heading1'), `<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>${wRun('The contents are filled in when Word updates the document.', { i: true, colour: muted })}<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>`];
    case 'pagebreak': return ['<w:p><w:r><w:br w:type="page"/></w:r></w:p>'];
    case 'caption': return b.text ? [wPara(wRun(b.text, { i: true, sz: 18, colour: muted }), { jc: 'center' })] : [];
    // A roadmap in Word: its items and their dates as a table, the one that matters bold.
    case 'timeline': return [...(b.title ? [wPara(wRun(b.title, { b: true, colour: t.head }), { after: 80, keep: true })] : []), wTable(b.items.map((it) => [wCell(wPara(wRun(it.label, { b: it.key }), { after: 0 }), W0 * 0.6, { pad: 50 }), wCell(wPara(wRun(it.when, { b: it.key, colour: it.key ? t.accent : muted }), { after: 0 }), W0 * 0.4, { pad: 50 })]), [W0 * 0.6, W0 * 0.4])];
    case 'cover': return [inner(b.blocks), '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'];
    // Name tags (columns of tags): a table of bordered cells, two to a row, each the event, the name large, the role.
    case 'columns': if (b.blocks.length && b.blocks.every((x) => x.type === 'tag')) {
      const w = WORD_TEXT / 2, rows = [];
      for (let k = 0; k < b.blocks.length; k += 2) rows.push(b.blocks.slice(k, k + 2).map((x) => wCell(wPara(wRun(x.event ?? '', { b: true, sz: 16, colour: t.accent }), { jc: 'center', after: 120 }) + wPara(wRun(x.name, { b: true, sz: 44, colour: t.head }), { jc: 'center', after: 60 }) + wPara(wRun(x.role ?? '', { sz: 18, colour: muted }), { jc: 'center', after: 120 }), w, { pad: 200 })));
      return [wTable(rows.map((r) => (r.length < 2 ? [...r, wCell(wPara(''), w)] : r)), [w, w], 80).replace(NO_BORDERS, `<w:tblBorders>${['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((x) => `<w:${x} w:val="single" w:sz="6" w:space="0" w:color="${t.line ?? '999999'}"/>`).join('')}</w:tblBorders>`)];
    } else return [wSection(1), inner(b.blocks), wSection(b.n)];
    case 'unknown': { const label = unknownLabel(b); return [...(label && b.blocks.length ? [docxPara(docxRuns([{ t: label }]), 'Heading3')] : []), inner(b.blocks)]; }
    case 'bottom': case 'centre': case 'group': return [inner(b.blocks)];
    default: return [];
  }
}

const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
// The styles: the plain look as before, a themed one with its typefaces, colours, a rule under section headings
// and the title in its banner (borders of the banner's colour pad it).
function docxStyles(t) {
  const themed = t.name !== 'plain';
  const colour = (c) => (themed ? `<w:color w:val="${c}"/>` : '');
  const headFont = themed ? officeFont(t.headFont) : '';
  // (Capitals asked for the title or the headings, or none; the headings' size asked.)
  const caps = (t.upper && t.layout?.caps !== 'none') || t.layout?.caps === 'headings' ? '<w:caps/>' : '';
  const titleCaps = (t.upper && t.layout?.caps !== 'none') || t.layout?.caps === 'title' ? '<w:caps/>' : '';
  const hk = t.layout?.headingsSize === 'big' ? 1.3 : t.layout?.headingsSize === 'small' ? 0.8 : 1, hs = (n) => Math.round(n * hk);
  // The title's and the words' sizes asked for ("make the title bigger" on a Word report changed nothing, 2026-11-07).
  const tk = sizeOf(t.layout?.titleSize, 1.25), bk = sizeOf(t.layout?.textSize, 1.15), bs = (n) => Math.round(n * bk);
  const rule = themed && t.rule ? `<w:pBdr><w:bottom w:val="${BORDER[t.rule]}" w:sz="${t.rule === 'double' ? 6 : 8}" w:space="4" w:color="${t.accent}"/></w:pBdr>` : '';
  const pad = (c) => ['top', 'left', 'bottom', 'right'].map((s) => `<w:${s} w:val="single" w:sz="96" w:space="0" w:color="${c}"/>`).join('');
  const title = !themed ? '' : t.band
    ? `<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>${t.card ? '<w:jc w:val="center"/>' : ''}</w:pPr><w:rPr>${headFont}<w:b/>${titleCaps}<w:color w:val="${t.bandInk}"/><w:sz w:val="${Math.round(52 * tk)}"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="0" w:after="0"/>${t.card ? '<w:jc w:val="center"/>' : ''}</w:pPr><w:rPr><w:i/><w:color w:val="${t.bandInk}"/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Banner"><w:name w:val="Banner"/><w:basedOn w:val="Normal"/><w:pPr><w:pBdr>${pad(t.band)}</w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="${t.band}"/><w:spacing w:before="120" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:style>`
    : `<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:pBdr><w:bottom w:val="double" w:sz="6" w:space="6" w:color="${t.accent}"/></w:pBdr><w:spacing w:before="0" w:after="120"/><w:jc w:val="center"/></w:pPr><w:rPr>${headFont}${titleCaps}<w:color w:val="${t.titleInk ?? t.head}"/><w:sz w:val="${Math.round(56 * tk)}"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="0" w:after="240"/><w:jc w:val="center"/></w:pPr><w:rPr><w:i/><w:color w:val="${t.accent}"/><w:sz w:val="26"/></w:rPr></w:style>`;
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="${W}">
<w:docDefaults><w:rPrDefault><w:rPr>${officeFont(themed ? t.bodyFont : 'sans')}${colour(t.ink)}<w:sz w:val="${bs(22)}"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>${t.card ? '<w:pPr><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="26"/></w:rPr>' : t.spacing || t.justify ? `<w:pPr>${t.spacing ? `<w:spacing w:line="${t.spacing === 'double' ? 480 : 360}" w:lineRule="auto"/>` : ''}${t.justify ? '<w:jc w:val="both"/>' : ''}</w:pPr>` : ''}</w:style>
${title}
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/>${rule}<w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr>${headFont}<w:b/>${caps}${colour(t.head)}<w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/>${rule}<w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr>${headFont}<w:b/>${caps}${colour(t.head)}<w:sz w:val="${hs(28)}"/></w:rPr></w:style>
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
  return docxFile(blocksOf(markdown), palette(theme));
}

/**
 * A Word file of a document in the layout schema (schema.js's parseDoc; `t`: its look as colours, docTheme): its
 * blocks as Word's own (tiles and fields as tables, callouts and panels shaded, columns as a section's, contents as
 * Word's field), its page's size, its running header and footer with page numbers, its footnotes as notes at the end.
 */
export function docxSchema(doc, t) {
  // (Line spacing asked for, the Normal style's.)
  if (doc.meta.spacing === 'double' || doc.meta.spacing === 'onehalf') t = { ...t, spacing: doc.meta.spacing };
  // (Justified where asked: "justify the text" on a Word report, 2026-11-07.)
  if (/^(yes|true|on)$/i.test(doc.meta.justify ?? '')) t = { ...t, justify: true };
  const blocks = [];
  if (doc.title) blocks.push({ type: 'heading', level: 1, runs: [{ t: doc.title }] });
  if (doc.subtitle) blocks.push({ type: 'para', lines: [[{ t: doc.subtitle }]] });
  blocks.push(...doc.blocks.filter((b) => b.type !== 'header' && b.type !== 'footer'));
  if (doc.notes.length) blocks.push({ type: 'heading', level: 3, runs: [{ t: 'Notes' }] }, ...doc.notes.map((n) => ({ type: 'para', lines: [[{ t: `[${n.id}] ${n.text}` }]] })));
  const m = doc.meta, p = String(m.page ?? '').toLowerCase();
  // (A6 too: "make it A6" was set on A4, 2026-11-07.)
  let page = /a5/.test(p) ? [8391, 11906] : /a6/.test(p) ? [5953, 8391] : /letter/.test(p) ? [12240, 15840] : /a3/.test(p) ? [16838, 23811] : [11906, 16838];
  if (/landscape/.test(`${p} ${m.orientation ?? ''}`)) page = [page[1], page[0]];
  const words = (bs) => bs.map((b) => (b.type === 'para' ? b.lines.map(plain).join(' ') : '')).join(' ').trim();
  const header = m.header ?? words(doc.blocks.find((b) => b.type === 'header')?.blocks ?? []);
  const footer = m.footer ?? words(doc.blocks.find((b) => b.type === 'footer')?.blocks ?? []);
  // Columns asked for ("put it in two columns" on a Word newsletter did nothing, 2026-11-07): from the first heading on,
  // the title and the opening lines across the page.
  const n = Math.min(3, parseInt(m.columns, 10) || 1), first = blocks.findIndex((b, k) => k > 0 && b.type === 'heading');
  const columns = n > 1 && !doc.blocks.some((b) => b.type === 'columns') && first > 0 ? { n, from: first } : null;
  return docxFile(blocks, t, { page, header, footer, numbers: !/^(no|false|off)$/i.test(m.numbers ?? ''), contents: doc.blocks.some((b) => b.type === 'contents'), columns });
}

function docxFile(blocks, t, { page = [11906, 16838], header = '', footer = '', numbers = false, contents = false, columns = null } = {}) {
  const themed = t.name !== 'plain';
  let pictures = 0;
  WORD_LINKS = [];
  // (Half-inch margins on a small page, A6 or A5 landscape's height.)
  const margin = Math.min(...page) < 8000 ? 720 : 1440;
  WORD_TEXT = page[0] - 2 * margin;
  // A running header, and a footer with the page's number (named by every section: the columns' too).
  const muted = mix(t.ink, t.paper, 0.4);
  const hdr = header ? `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:hdr xmlns:w="${W}">${wPara(wRun(header, { sz: 16, colour: muted }), { jc: 'right', after: 0 })}</w:hdr>` : null;
  const ftr = footer || numbers ? `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:ftr xmlns:w="${W}"><w:p><w:pPr><w:tabs><w:tab w:val="right" w:pos="${WORD_TEXT}"/></w:tabs><w:spacing w:after="0"/></w:pPr>${footer ? wRun(footer, { sz: 16, colour: muted }) : ''}${numbers ? `<w:r><w:tab/></w:r><w:r><w:rPr><w:color w:val="${muted}"/><w:sz w:val="16"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:rPr><w:color w:val="${muted}"/><w:sz w:val="16"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:rPr><w:color w:val="${muted}"/><w:sz w:val="16"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>` : ''}</w:p></w:ftr>` : null;
  const refs = `${hdr ? '<w:headerReference w:type="default" r:id="rId4"/>' : ''}${ftr ? '<w:footerReference w:type="default" r:id="rId5"/>' : ''}`;
  WORD_SECTION = `${refs}<w:pgSz w:w="${page[0]}" w:h="${page[1]}"${page[0] > page[1] ? ' w:orient="landscape"' : ''}/><w:pgMar w:top="${margin}" w:right="${margin}" w:bottom="${margin}" w:left="${margin}" w:header="${Math.round(margin / 2)}" w:footer="${Math.round(margin / 2)}" w:gutter="0"/>`;
  const body = columns ? docxBody(blocks.slice(0, columns.from), t, () => ++pictures) + wSection(1) + docxBody(blocks.slice(columns.from), t, () => ++pictures, true) : docxBody(blocks, t, () => ++pictures);
  // A themed page: its colour (shown with displayBackgroundShape in the settings) and its frame.
  const background = themed && t.paper !== 'FFFFFF' ? `<w:background w:color="${t.paper}"/>` : '';
  const frame = themed && t.frame ? `<w:pgBorders w:offsetFrom="page">${['top', 'left', 'bottom', 'right'].map((s) => `<w:${s} w:val="${BORDER[t.frame]}" w:sz="${t.frame === 'double' ? 4 : 8}" w:space="24" w:color="${t.line}"/>`).join('')}</w:pgBorders>` : '';
  const document = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="${W}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ${WORD_PICTURE_NS}>${background}<w:body>${body}<w:sectPr>${WORD_SECTION}${columns ? `<w:cols w:num="${columns.n}" w:space="440"/><w:type w:val="continuous"/>` : ''}${frame}</w:sectPr></w:body></w:document>`;
  const own = themed ? [...new Set([t.headFont, t.bodyFont])].map((f) => DOC_FONTS[f]).filter((f) => f && EMBEDDED[f.id]) : [];
  return zip([
    { name: '[Content_Types].xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>${own.length ? '<Default Extension="odttf" ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont"/><Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/>' : ''}<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>${hdr ? '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>' : ''}${ftr ? '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>' : ''}</Types>` },
    { name: '_rels/.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>` },
    { name: 'word/_rels/document.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>${hdr ? '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>' : ''}${ftr ? '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>' : ''}${WORD_LINKS.map((l) => `<Relationship Id="${l.id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="${esc(l.url)}" TargetMode="External"/>`).join('')}${own.length ? '<Relationship Id="rIdFonts" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/>' : ''}</Relationships>` },
    { name: 'word/document.xml', data: document },
    { name: 'word/styles.xml', data: docxStyles(t) },
    { name: 'word/numbering.xml', data: docxNumbering(t) },
    { name: 'word/settings.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="${W}">${own.length ? '<w:embedTrueTypeFonts/>' : ''}${background ? '<w:displayBackgroundShape/>' : ''}${contents ? '<w:updateFields w:val="true"/>' : ''}</w:settings>` },
    ...(hdr ? [{ name: 'word/header1.xml', data: hdr }] : []),
    ...(ftr ? [{ name: 'word/footer1.xml', data: ftr }] : []),
    // The documents' own fonts the file uses, embedded (Word shows a substitute where they aren't installed).
    ...(own.length ? [
      { name: 'word/fontTable.xml', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:fonts xmlns:w="${W}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">${own.map((f, k) => `<w:font w:name="${f.family}"><w:charset w:val="00"/><w:family w:val="${f.script ? 'script' : 'roman'}"/><w:pitch w:val="variable"/><w:embedRegular r:id="rIdF${k + 1}" w:fontKey="${f.key}"/></w:font>`).join('')}</w:fonts>` },
      { name: 'word/_rels/fontTable.xml.rels', data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${own.map((f, k) => `<Relationship Id="rIdF${k + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/font" Target="fonts/font${k + 1}.odttf"/>`).join('')}</Relationships>` },
      ...own.map((f, k) => ({ name: `word/fonts/font${k + 1}.odttf`, data: obfuscated(EMBEDDED[f.id].bytes, f.key) })),
    ] : []),
  ]);
}

// --- The view in the browser: an HTML page of the document ---

const htmlRuns = (rs) => rs.map((r) => {
  let t = esc(r.t);
  if (r.c) t = `<code>${t}</code>`;
  if (r.b) t = `<strong>${t}</strong>`;
  if (r.i) t = `<em>${t}</em>`;
  if (r.s) t = `<s>${t}</s>`;
  // (md.js lets only http(s), mailto and # addresses be links.)
  if (r.href) t = `<a href="${esc(r.href)}" target="_blank" rel="noopener noreferrer">${t}</a>`;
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
  header.band { position: relative; z-index: 1; margin: -64px -72px 28px; padding: 44px 72px 30px; ${t.band ? `background: #${t.band}; color: #${t.bandInk};` : `text-align: center; color: #${t.titleInk ?? t.head};`} }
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
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${docFontFaces()}${PAGE_CSS}${themeCss(t)}</style></head><body><div class="page">${head}${htmlBlocks(blocks.slice(at), t)}</div></body></html>`;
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
  // No tables: a checklist as its items in sections with a Done column, a menu as its dishes and prices (a camping
  // checklist "put in a spreadsheet" was one column of "[ ] Tent" lines, 2026-11-07).
  if (!out.length) {
    const lists = blocks.filter((b) => b.type === 'list'), items = lists.flatMap((b) => b.items);
    if (items.length >= 2 && items.filter((it) => /^\s*\[[ xX✓✔]?\]/.test(plain(it.lines[0]))).length >= items.length * 0.6) {
      const rows = [['Section', 'Item', 'Done']];
      let section = '';
      for (const b of blocks) {
        if (b.type === 'heading' && b.level > 1) section = plain(b.runs);
        else if (b.type === 'list') for (const it of b.items) { const m = /^\s*\[([ xX✓✔]?)\]\s*(.*)$/.exec(plain(it.lines[0])); rows.push([section, m ? m[2] : plain(it.lines[0]), m && m[1].trim() ? '✓' : '']); }
      }
      return [{ title: null, rows }];
    }
    const dishes = lists.map((b) => menuItems(b));
    if (lists.length && dishes.every(Boolean)) {
      const rows = [['Section', 'Dish', "What's in it", 'Price']];
      let section = '', k = 0;
      for (const b of blocks) {
        if (b.type === 'heading' && b.level > 1) section = plain(b.runs);
        else if (b.type === 'list') for (const d of dishes[k++]) rows.push([section, d.name, d.desc, d.price]);
      }
      return [{ title: null, rows }];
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
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${docFontFaces()}${PAGE_CSS}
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

/**
 * A document in the layout schema as slides (schema.js; the user: "Does this extend to slides and docx?"): its title
 * and subtitle the cover; each ## section a slide, its words as bullets and its first block with a look of its own
 * (tiles, a chart, a pull quote, a picture, a split, a callout, an action) drawn on it; a second such block starts a
 * slide of its own under the same title.
 */
export function schemaSlides(doc) {
  const out = [];
  let cur = null;
  // "Slide 3: What to pack" as the 4B wrote its headings: the heading alone.
  const open = (title) => out.push((cur = { title: String(title).replace(/^\s*slide\s*\d+\s*[:.\-–—]\s*/i, ''), bullets: [], visual: null }));
  open(doc.title || 'Slides');
  if (doc.subtitle) cur.bullets.push({ text: doc.subtitle, level: 0 });
  const cover = cur;
  let section = doc.title || 'Slides';
  const here = () => { if (cur === cover) open(section); return cur; };
  const bullet = (text, level = 0) => { if (String(text).trim()) here().bullets.push({ text: String(text).trim(), level }); };
  // A slide holds one block. Another after it: a quote, a button or a callout said there in its words, a picture left
  // out (a placeholder on a slide of its own), the rest on a slide of their own under the same title (the 4B's
  // composting talk, 2026-11-07: six sections made eleven slides, a quote or a button alone on four of them).
  const visual = (v) => {
    // A button is a line on its slide, never a slide of its own (the Brewbox deck ended on "Invest in Brewbox Today"
    // alone).
    if (v.kind === 'action') return bullet(`→ ${v.text}`);
    if (here().visual) {
      if (v.kind === 'picture') return;
      // Said on it while it stays readable (six lines at most), else on a slide of its own.
      const adds = v.kind === 'callout' ? v.lines.length + (v.title ? 1 : 0) : 1;
      if (cur.bullets.length + adds <= 6) {
        if (v.kind === 'quote') return bullet(`“${v.text}”${v.by ? ` — ${v.by}` : ''}`);
        if (v.kind === 'action') return bullet(`→ ${v.text}`);
        if (v.kind === 'callout') { bullet(v.title ? `${v.title}${v.lines.length ? ':' : ''}` : ''); for (const l of v.lines) bullet(l, v.title ? 1 : 0); return; }
      }
      open(section);
    }
    cur.visual = v;
  };
  const linesOf = (bs) => bs.flatMap((b) => (b.type === 'para' ? b.lines.map(plain) : b.type === 'list' ? b.items.map((it) => plain(it.lines[0])) : b.type === 'heading' ? [plain(b.runs)] : []));
  const walk = (blocks) => {
    for (const b of blocks) {
      if (b.type === 'heading' && b.level <= 2) {
        // A heading straight under another ("## What Goes In?" over "## Kitchen Scraps Guide", the 4B's title and
        // subtitle for a slide): the line under the title, not a slide of its own (it was an empty one).
        if (cur !== cover && cur.byHeading && !cur.bullets.length && !cur.visual) bullet(plain(b.runs));
        else { open((section = plain(b.runs))); cur.byHeading = true; }
      }
      else if (b.type === 'heading') bullet(plain(b.runs));
      else if (b.type === 'para') for (const l of b.lines) bullet(plain(l));
      else if (b.type === 'list') {
        const items = (l, level) => { for (const it of l.items) { const box = boxed(it.lines[0]); bullet((box ? `${box.done ? '☒' : '☐'} ` : '') + plain(box ? box.runs : it.lines[0]), level); if (it.sub) items(it.sub, Math.min(level + 1, 4)); } };
        items(b, 0);
      } else if (b.type === 'table') {
        // A table as a table (it was bullets, its header one of them), eight rows a slide.
        for (let k = 0; k < Math.max(1, b.rows.length); k += 8) visual({ kind: 'table', head: b.head.map(plain), rows: b.rows.slice(k, k + 8).map((r) => r.map(plain)) });
      }
      else if (b.type === 'code') for (const l of b.code.split('\n')) bullet(l);
      else if (b.type === 'fields') for (const [k, v] of b.fields) bullet(k ? `${k}: ${v}` : v);
      else if (b.type === 'signature') for (const who of b.people) bullet(`Signed: ${who}`);
      else if (b.type === 'quote' && !b.pull) bullet(b.text);
      else if (b.type === 'quote') visual({ kind: 'quote', text: b.text, by: b.by });
      else if (b.type === 'stats') visual({ kind: 'stats', tiles: b.tiles });
      else if (b.type === 'chart') visual({ kind: 'chart', chart: b });
      else if (b.type === 'picture') visual({ kind: 'picture', about: b.about, icon: b.icon, caption: b.caption, side: b.side === 'left' ? 'left' : 'right' });
      else if (b.type === 'split') { visual({ kind: 'picture', about: b.about, icon: b.icon, side: b.side, caption: '' }); walk(b.blocks); }
      else if (b.type === 'callout') visual({ kind: 'callout', title: b.title || (b.tone !== 'box' ? b.tone[0].toUpperCase() + b.tone.slice(1) : ''), lines: linesOf(b.blocks) });
      else if (b.type === 'action') visual({ kind: 'action', text: b.text });
      else if (b.type === 'caption') bullet(b.text);
      else if (b.type === 'timeline') for (const it of b.items) bullet(`${it.label} — ${it.when}`);
      else if (b.type === 'tag') bullet(b.role ? `${b.name} — ${b.role}` : b.name);
      else if (b.blocks) walk(b.blocks);
    }
  };
  walk(doc.blocks);
  // What a slide holds: its words set smaller first (to 72%, as PowerPoint's autofit does), and only what still
  // doesn't fit on a slide after it under the same title (bullets ran off the Brewbox deck's slides, 2026-11-07; split
  // at full size, six slides became fifteen).
  const fitted = [];
  for (const [i, sl] of out.entries()) {
    if (i === 0 || (!sl.bullets.length && !sl.visual)) { if (i === 0 || sl.visual) fitted.push(sl); continue; }
    const v = sl.visual?.kind, side = v === 'picture' || v === 'chart';
    // (Room for 12 lines where there's nothing beside them: at 10, six two-line bullets were split with half the slide
    // empty, 2026-11-07.)
    // (A slide with an icon by its words, from its title, has them narrower: 12 lines overflowed one, "The Golden Rules
    // of Hiking".)
    const iconish = !v && !!iconFor(sl.title ?? '', 'modern', false);
    const room = !v ? (iconish ? 10 : 12) : side ? 9 : v === 'table' ? Math.max(1, 8 - sl.visual.rows.length) : 5, cpl = side ? 40 : v ? 80 : iconish ? 44 : 58;
    const lines = (bs, k) => bs.reduce((n, b) => n + Math.ceil((b.text.length * k) / (cpl - b.level * 4)), 0);
    // ("Make the text bigger": its words a fifth larger where they fit, then as the rest.)
    let k = /big/.test(doc.meta.textsize ?? '') ? 1.2 : /small/.test(doc.meta.textsize ?? '') ? 0.88 : 1;
    while (k > 0.72 && lines(sl.bullets, k) > room / k) k = Math.round((k - 0.04) * 100) / 100;
    let page = { ...sl, bullets: [], scale: k };
    const start = fitted.length;
    fitted.push(page);
    let used = 0;
    for (const b of sl.bullets) {
      const c = lines([b], k);
      if (used + c > room / k && page.bullets.length) { page = { title: sl.title, bullets: [], visual: null, scale: k }; fitted.push(page); used = 0; }
      page.bullets.push(b);
      used += c;
    }
    // (Never a slide for one bullet: it goes back on the slide before, set a little smaller.)
    const made = fitted.slice(start);
    if (made.length >= 2 && made.at(-1).bullets.length === 1) {
      made.at(-2).bullets.push(...made.at(-1).bullets);
      made.at(-2).scale = Math.min(made.at(-2).scale ?? k, 0.66);
      fitted.pop();
    }
  }
  return fitted;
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

// A slide's block drawn in the content area (x 66–906 pt, y 144–486 pt), and where its bullets go beside or under it.
function slideVisual(v, t, ids, hasText) {
  const emu = (pt) => Math.round(pt * 12700), fill = (c) => `<a:solidFill><a:srgbClr val="${c}"/></a:solidFill>`;
  const muted = mix(t.ink, t.paper, 0.4), X = 66, Y = 144, CW = 840, CH = 342;
  const rect = (x, y, w, h, colour, round = false) => `<p:sp><p:nvSpPr><p:cNvPr id="${ids()}" name="Shape"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="${emu(x)}" y="${emu(y)}"/><a:ext cx="${emu(w)}" cy="${emu(h)}"/></a:xfrm><a:prstGeom prst="${round ? 'roundRect' : 'rect'}"><a:avLst/></a:prstGeom>${fill(colour)}<a:ln><a:noFill/></a:ln></p:spPr></p:sp>`;
  const text = (x, y, w, h, paras, { anchor = 'ctr', bg = null } = {}) => `<p:sp><p:nvSpPr><p:cNvPr id="${ids()}" name="Text"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="${emu(x)}" y="${emu(y)}"/><a:ext cx="${emu(w)}" cy="${emu(h)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>${bg ? fill(bg) : '<a:noFill/>'}</p:spPr><p:txBody><a:bodyPr wrap="square" lIns="91440" rIns="91440" anchor="${anchor}"><a:normAutofit/></a:bodyPr><a:lstStyle/>${paras}</p:txBody></p:sp>`;
  const para = (s, sz, colour, { b = false, i = false, algn = 'l', font = t.bodyFont } = {}) => `<a:p><a:pPr algn="${algn}"/><a:r><a:rPr lang="en-US" sz="${sz}"${b ? ' b="1"' : ''}${i ? ' i="1"' : ''}>${fill(colour)}<a:latin typeface="${OFFICE_FONTS[font]}"/></a:rPr><a:t>${esc(s)}</a:t></a:r></a:p>`;
  const icon = (about, x, y, size) => dmlShapes(iconShapes(v.icon ?? iconFor(about, t.name), mix(t.accent, t.paper, 0.25)), ([px, py]) => [x + (px * size) / 100, y + (py * size) / 100], 'p', ids);
  if (v.kind === 'stats') {
    const n = Math.min(4, v.tiles.length), tw = (CW - (n - 1) * 16) / n, th = 104;
    let out = '';
    v.tiles.slice(0, 4).forEach((tile, k) => {
      const x = X + k * (tw + 16);
      out += rect(x, Y, tw, th, mix(t.paper, t.accent, 0.12)) + rect(x, Y, 5, th, t.accent);
      const ch = tile.change ? changeOf(tile.change) : null;
      // A long value (a sentence, as the 4B wrote some) at the words' size, not a figure's.
      out += text(x + 12, Y + 8, tw - 18, th - 16, para(tile.value, tile.value.length > 20 ? 1800 : 3200, t.head, { b: true, font: t.headFont }) + para(tile.label, 1400, muted) + (ch ? para(`${ch.dir === 'up' ? '▲ ' : ch.dir === 'down' ? '▼ ' : ''}${ch.text}`, 1200, ch.verdict ? TONE[ch.verdict] : muted, { b: true }) : ''), { anchor: 't' });
    });
    return { shapes: out, text: [emu(X), emu(Y + th + 18), emu(CW), emu(CH - th - 18)] };
  }
  if (v.kind === 'chart') {
    const c = v.chart, vals = c.rows.map((r) => Number(String(r[1] ?? '').replace(/[^\d.\-]/g, '')) || 0), max = Math.max(1e-9, ...vals);
    const cx = hasText ? X + CW * 0.45 : X, cw = hasText ? CW * 0.55 : CW, top = Y + 26, ch = CH - 60, step = cw / Math.max(1, vals.length);
    let out = c.title ? text(cx, Y - 2, cw, 26, para(c.title, 1500, t.head, { b: true })) : '';
    out += rect(cx, top + ch, cw, 1.5, mix(t.paper, t.ink, 0.4));
    vals.forEach((val, k) => {
      const h = (ch * Math.max(0, val)) / max, bx = cx + step * k + step * 0.18;
      out += rect(bx, top + ch - h, step * 0.64, h, k % 2 ? mix(t.accent, t.paper, 0.35) : t.accent);
      out += text(cx + step * k, top + ch - h - 22, step, 20, para(String(c.rows[k][1] ?? ''), 1100, t.ink, { algn: 'ctr' }));
      out += text(cx + step * k, top + ch + 4, step, 26, para(String(c.rows[k][0] ?? ''), 1100, t.ink, { algn: 'ctr' }), { anchor: 't' });
    });
    return { shapes: out, text: hasText ? [emu(X), emu(Y), emu(CW * 0.42), emu(CH)] : null };
  }
  if (v.kind === 'quote') {
    const h = hasText ? CH * 0.55 : CH;
    return { shapes: rect(X + CW * 0.3, Y + 6, CW * 0.4, 2, t.accent) + text(X + 40, Y + 14, CW - 80, h - 28, para(`“${v.text}”`, 2800, t.head, { i: true, algn: 'ctr', font: t.headFont }) + (v.by ? para(`— ${v.by}`, 1500, muted, { algn: 'ctr' }) : '')) + rect(X + CW * 0.3, Y + h - 8, CW * 0.4, 2, t.accent), text: hasText ? [emu(X), emu(Y + h + 10), emu(CW), emu(CH - h - 10)] : null };
  }
  if (v.kind === 'picture') {
    const pw = hasText ? CW * 0.42 : CW * 0.7, px = !hasText ? X + (CW - pw) / 2 : v.side === 'left' ? X : X + CW - pw, ph = Math.min(CH - (v.caption ? 26 : 0), pw * 0.75);
    let out = rect(px, Y, pw, ph, mix(t.paper, t.accent, 0.13)) + icon(v.about, px + pw / 2 - ph * 0.22, Y + ph / 2 - ph * 0.22, ph * 0.44);
    if (v.caption) out += text(px, Y + ph + 2, pw, 24, para(v.caption, 1200, muted, { i: true, algn: 'ctr' }), { anchor: 't' });
    return { shapes: out, text: hasText ? [emu(v.side === 'left' ? X + pw + 24 : X), emu(Y), emu(CW - pw - 24), emu(CH)] : null };
  }
  if (v.kind === 'callout') {
    const h = Math.min(CH, 40 + v.lines.length * 30), y = hasText ? Y + CH - h : Y;
    return { shapes: rect(X, y, CW, h, mix(t.paper, t.accent, 0.1)) + rect(X, y, 6, h, t.accent) + text(X + 16, y + 6, CW - 24, h - 12, (v.title ? para(v.title, 1600, t.accent, { b: true }) : '') + v.lines.map((l) => para(l, 1600, t.ink)).join(''), { anchor: 't' }), text: hasText ? [emu(X), emu(Y), emu(CW), emu(CH - h - 12)] : null };
  }
  if (v.kind === 'table') {
    const cols = Math.min(5, Math.max(v.head.length, ...v.rows.map((r) => r.length))), rh = 32, rows = [...(v.head.length ? [[v.head, true]] : []), ...v.rows.map((r) => [r, false])];
    const h = rh * rows.length, head = t.tableHead ?? t.head, headInk = t.tableHeadInk ?? 'FFFFFF';
    const cell = (s, hd, k) => `<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="${hd ? 1500 : 1400}"${hd ? ' b="1"' : ''}>${fill(hd ? headInk : t.ink)}<a:latin typeface="${OFFICE_FONTS[t.bodyFont]}"/></a:rPr><a:t>${esc(s ?? '')}</a:t></a:r></a:p></a:txBody><a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr">${fill(hd ? head : k % 2 ? mix(t.paper, t.accent, 0.08) : t.paper)}</a:tcPr></a:tc>`;
    const frame = `<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="${ids()}" name="Table"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="${emu(X)}" y="${emu(Y)}"/><a:ext cx="${emu(CW)}" cy="${emu(h)}"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>${Array.from({ length: cols }, () => `<a:gridCol w="${emu(CW / cols)}"/>`).join('')}</a:tblGrid>${rows.map(([r, hd], k) => `<a:tr h="${emu(rh)}">${Array.from({ length: cols }, (_, i) => cell(r[i], hd, k)).join('')}</a:tr>`).join('')}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>`;
    return { shapes: frame, text: hasText ? [emu(X), emu(Y + h + 14), emu(CW), emu(Math.max(40, CH - h - 14))] : null };
  }
  if (v.kind === 'action') {
    const bw = Math.min(CW, 120 + v.text.length * 11), y = hasText ? Y + CH - 56 : Y + CH / 2 - 28;
    const ink = (() => { const [r, g, b] = [0, 2, 4].map((i) => parseInt(t.accent.slice(i, i + 2), 16) / 255); return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 ? '1A1A1A' : 'FFFFFF'; })();
    return { shapes: rect(X + (CW - bw) / 2, y, bw, 52, t.accent, true) + text(X + (CW - bw) / 2, y, bw, 52, para(v.text, 2000, ink, { b: true, algn: 'ctr' })), text: hasText ? [emu(X), emu(Y), emu(CW), emu(CH - 70)] : null };
  }
  return { shapes: '', text: null };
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
    titleXml = placeholder(2, 'Title', '<p:ph type="title"/>', [emu(60), emu(60), emu(840), emu(150)], 'b', `<a:p>${run(title, Math.round((4400 * sizeOf(t.layout?.titleSize, 1.2)) / 100) * 100, coverInk(t), t.headFont, true)}</a:p>`);
    const sub = sl.bullets.map((b) => `<a:p><a:pPr marL="0" indent="0"><a:buNone/></a:pPr>${run(b.text, 2200, coverInk(t), t.bodyFont)}</a:p>`).join('') || '<a:p><a:endParaRPr lang="en-US"/></a:p>';
    bodyXml = placeholder(3, 'Content', '<p:ph idx="1"/>', [emu(60), emu(214), emu(840), emu(70)], 't', sub);
  } else {
    // A themed slide: a band of the look's colour along its top, a thin line of its accent under it, and its icon on
    // a soft circle at the right, the text beside it (not where the slide has a block of its own to show).
    const icon = themed && t.pictures && !sl.visual ? iconFor(sl.title, t.name, false) : null;
    if (themed) shapes = rectSp('Band', 0, 0, SW, 228600, t.band ?? t.head) + rectSp('Accent', 0, 228600, SW, 45720, t.accent);
    if (icon) {
      const d = 190, cx = SLIDE_PT.w - 66 - d / 2, cy = 315, is = 118;
      shapes += dmlShapes([{ cmds: circlePath(cx, cy, d / 2), fill: mix(t.accent, t.paper, 0.84) }], (p) => p, 'p', ids);
      shapes += dmlShapes(iconShapes(icon, t.icon), ([x, y]) => [cx - is / 2 + (x * is) / 100, cy - is / 2 + (y * is) / 100], 'p', ids);
    }
    titleXml = placeholder(2, 'Title', '<p:ph type="title"/>', [838200, 365125, 10515600, 1325563], 'b', `<a:p><a:r><a:rPr lang="en-US" sz="${Math.round((3600 * sizeOf(t.layout?.headingsSize, 1.22)) / 100) * 100}" b="1">${look(t.head, t.headFont)}</a:rPr><a:t>${esc(title)}</a:t></a:r></a:p>`);
    const paras = sl.bullets.length ? sl.bullets.map((b) => `<a:p><a:pPr lvl="${b.level}"/><a:r><a:rPr lang="en-US" sz="${Math.round((b.level ? 1800 : 2200) * (sl.scale ?? 1) / 100) * 100}">${look(t.ink, t.bodyFont)}</a:rPr><a:t>${esc(b.text)}</a:t></a:r></a:p>`).join('') : '<a:p><a:endParaRPr lang="en-US"/></a:p>';
    let box = [838200, 1825625, icon ? emu(SLIDE_PT.w - 66 - 190 - 24) - 838200 : 10515600, 4351338];
    if (sl.visual) {
      const v = slideVisual(sl.visual, t, ids, !!sl.bullets.length);
      shapes += v.shapes;
      box = v.text ?? box;
    }
    bodyXml = sl.bullets.length || !sl.visual ? placeholder(3, 'Content', '<p:ph idx="1"/>', box, '', paras) : '';
  }
  // A border asked for ("add a border", 2026-11-07: slides drew none): a rule round the slide, in the look's line.
  if (t.layout?.frame === 'add') shapes += `<p:sp><p:nvSpPr><p:cNvPr id="${ids()}" name="Border"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="${emu(12)}" y="${emu(12)}"/><a:ext cx="${SW - emu(24)}" cy="${SH - emu(24)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln w="${emu(1.5)}"><a:solidFill><a:srgbClr val="${t.parts?.frame ?? t.accent}"/></a:solidFill></a:ln></p:spPr></p:sp>`;
  // Its number at the foot where asked ("number the slides", 2026-11-07: the view numbered them, the file didn't).
  if (t.layout?.numbers && !cover) shapes += `<p:sp><p:nvSpPr><p:cNvPr id="${ids()}" name="Slide Number"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="${SW - emu(110)}" y="${SH - emu(40)}"/><a:ext cx="${emu(80)}" cy="${emu(24)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr wrap="none" anchor="ctr"/><a:lstStyle/><a:p><a:pPr algn="r"/><a:r><a:rPr lang="en-US" sz="1200">${look(mix(t.ink, t.paper, 0.4), t.bodyFont)}</a:rPr><a:t>${n}</a:t></a:r></a:p></p:txBody></p:sp>`;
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
  return pptxFile(slides(markdown, fallbackTitle), palette(theme));
}
/** A slides file of a document in the layout schema (schemaSlides), `t` its look (schema.js's docTheme). */
export const pptxSchema = (doc, t) => pptxFile(schemaSlides(doc), t);

function pptxFile(ss, t) {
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
  return slidesPage(slides(markdown, title), title, palette(theme));
}
/** A document in the layout schema's slides as a page (its blocks drawn on them as in the file). */
export const slidesHtmlSchema = (doc, t) => slidesPage(schemaSlides(doc), doc.title || 'Slides', t);
// A slide's block in the page's view: tiles, bars, a quote, a picture's place, a callout, a button.
function visualHtml(v, t) {
  const muted = mix(t.ink, t.paper, 0.4);
  if (v.kind === 'stats') return `<div class="tiles">${v.tiles.slice(0, 4).map((x) => `<div class="tile" style="background:#${mix(t.paper, t.accent, 0.12)};border-left:4px solid #${t.accent}"><b style="color:#${t.head}${x.value.length > 20 ? ';font-size:1.05em' : ''}">${esc(x.value)}</b><span style="color:#${muted}">${esc(x.label)}</span></div>`).join('')}</div>`;
  if (v.kind === 'chart') {
    const vals = v.chart.rows.map((r) => Number(String(r[1] ?? '').replace(/[^\d.\-]/g, '')) || 0), max = Math.max(1e-9, ...vals);
    return `<figure class="chart">${v.chart.title ? `<figcaption style="color:#${t.head}">${esc(v.chart.title)}</figcaption>` : ''}<div class="bars">${vals.map((x, k) => `<div class="bar"><span>${esc(v.chart.rows[k][1] ?? '')}</span><i style="height:${Math.max(2, (100 * x) / max).toFixed(0)}%;background:#${k % 2 ? mix(t.accent, t.paper, 0.35) : t.accent}"></i><em>${esc(v.chart.rows[k][0] ?? '')}</em></div>`).join('')}</div></figure>`;
  }
  if (v.kind === 'quote') return `<blockquote class="pull" style="color:#${t.head};border-color:#${t.accent}">“${esc(v.text)}”${v.by ? `<cite style="color:#${muted}">— ${esc(v.by)}</cite>` : ''}</blockquote>`;
  if (v.kind === 'picture') return `<figure class="ph ${v.side === 'left' ? 'left' : ''}" style="background:#${mix(t.paper, t.accent, 0.13)}">${iconSvg(v.icon ?? iconFor(v.about, t.name), mix(t.accent, t.paper, 0.25))}${v.caption ? `<figcaption style="color:#${muted}">${esc(v.caption)}</figcaption>` : ''}</figure>`;
  if (v.kind === 'callout') return `<aside class="callout" style="background:#${mix(t.paper, t.accent, 0.1)};border-left:5px solid #${t.accent}">${v.title ? `<b style="color:#${t.accent}">${esc(v.title)}</b>` : ''}${v.lines.map((l) => `<p>${esc(l)}</p>`).join('')}</aside>`;
  if (v.kind === 'table') return `<table class="tbl"><thead><tr>${v.head.map((h) => `<th style="background:#${t.tableHead ?? t.head};color:#${t.tableHeadInk ?? 'FFFFFF'}">${esc(h)}</th>`).join('')}</tr></thead><tbody>${v.rows.map((r, k) => `<tr${k % 2 ? ` style="background:#${mix(t.paper, t.accent, 0.08)}"` : ''}>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  if (v.kind === 'action') return `<div class="action"><span style="background:#${t.accent}">${esc(v.text)}</span></div>`;
  return '';
}
function slidesPage(ss, title, t) {
  const themed = t.name !== 'plain', cover = isCover(t, ss);
  const heading = (sl) => esc(themed && t.pictures ? bareText(sl.title) : sl.title);
  const body = ss.map((sl, i) => {
    const n = `<span class="n">${i + 1} / ${ss.length}</span>`;
    if (i === 0 && cover) {
      // The cover: the banner with its picture (as in the file), the title and the line under it on it.
      const { shapes, map } = coverArt(t, Math.min(840, widthOf(sl.title, 44, 'F2')));
      const art = t.pictures ? `<svg class="art" viewBox="0 0 ${SLIDE_PT.w} ${SLIDE_PT.band}" preserveAspectRatio="none" aria-hidden="true">${svgShapes(shapes, map)}</svg>` : '';
      return `<section class="slide cover"><div class="band">${art}<h2${sizeOf(t.layout?.titleSize, 1.2) !== 1 ? ` style="font-size:${(2.3 * sizeOf(t.layout?.titleSize, 1.2)).toFixed(2)}em"` : ''}>${heading(sl)}</h2>${sl.bullets.map((b) => `<p>${esc(b.text)}</p>`).join('')}</div>${n}</section>`;
    }
    const icon = themed && t.pictures && !sl.visual ? iconFor(sl.title, t.name, false) : null;
    const list = sl.bullets.length ? `<ul${sl.scale && sl.scale !== 1 ? ` style="font-size:${(1.05 * sl.scale).toFixed(2)}em"` : ''}>${sl.bullets.map((b) => `<li style="margin-left:${b.level * 1.4}em">${esc(b.text)}</li>`).join('')}</ul>` : '';
    const vis = sl.visual ? visualHtml(sl.visual, t) : '';
    return `<section class="slide${icon ? ' pictured' : ''}${sl.visual ? ` has-${sl.visual.kind}` : ''}"${t.layout?.frame === 'add' ? ` style="outline:2px solid #${t.parts?.frame ?? t.accent};outline-offset:-8px"` : ''}><h2${sizeOf(t.layout?.headingsSize, 1.22) !== 1 ? ` style="font-size:${(1.7 * sizeOf(t.layout?.headingsSize, 1.22)).toFixed(2)}em"` : ''}>${heading(sl)}</h2>${sl.visual && (sl.visual.kind === 'picture' || sl.visual.kind === 'chart') && list ? `<div class="pair">${list}${vis}</div>` : `${vis}${list}`}${icon ? `<div class="pic">${iconSvg(icon, t.icon)}</div>` : ''}${n}</section>`;
  }).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(title)}</title><style>${docFontFaces()}
  :root { color-scheme: light; } body { margin: 0; padding: 24px 16px; background: #e9e7e2; font: 15px/1.5 Calibri, "Segoe UI", system-ui, sans-serif; color: #1a1a1a; }
  .slide { position: relative; max-width: 720px; aspect-ratio: 16 / 9; margin: 0 auto 20px; background: #fff; padding: 36px 48px; box-sizing: border-box; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); overflow: hidden; display: flex; flex-direction: column; }
  .slide h2 { margin: 0 0 16px; font-size: 1.7em; } .slide ul { margin: 0; padding-left: 22px; font-size: 1.05em; } .slide li { margin: 4px 0; list-style: disc; }
  .slide .n { position: absolute; right: 16px; bottom: 10px; font-size: 0.7em; color: #888; }
  .slide .tiles { display: flex; gap: 10px; margin-bottom: 12px; } .slide .tile { flex: 1; padding: 8px 10px; display: flex; flex-direction: column; } .slide .tile b { font-size: 1.6em; } .slide .tile span { font-size: 0.8em; }
  .slide .pair { display: flex; gap: 18px; align-items: flex-start; } .slide .pair > ul { flex: 1; } .slide .pair > figure { flex: 0 0 45%; }
  .slide figure { margin: 0; } .slide .chart figcaption { font-weight: 700; margin-bottom: 4px; } .slide .bars { display: flex; align-items: flex-end; gap: 6px; height: 150px; border-bottom: 1px solid #999; }
  .slide .bar { flex: 1; height: 100%; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; font-size: 0.7em; } .slide .bar i { display: block; width: 64%; } .slide .bar em { font-style: normal; height: 0; overflow: visible; transform: translateY(4px); }
  .slide .ph { aspect-ratio: 4 / 3; display: grid; place-items: center; position: relative; } .slide .ph svg { width: 40%; height: 40%; } .slide .ph figcaption { position: absolute; bottom: -1.4em; font-size: 0.75em; font-style: italic; }
  .slide .pull { margin: 8px 10%; padding: 10px 0; border-top: 2px solid; border-bottom: 2px solid; text-align: center; font-size: 1.4em; font-style: italic; } .slide .pull cite { display: block; font-size: 0.6em; font-style: normal; }
  .slide .callout { padding: 8px 14px; margin-top: 10px; } .slide .callout p { margin: 2px 0; }
  .slide table.tbl { width: 100%; border-collapse: collapse; font-size: 0.85em; margin-bottom: 12px; } .slide .tbl th { text-align: left; padding: 5px 8px; } .slide .tbl td { padding: 4px 8px; border-bottom: 1px solid rgb(0 0 0 / 0.12); }
  .slide .action { text-align: center; margin-top: 14px; } .slide .action span { display: inline-block; padding: 8px 22px; border-radius: 8px; color: #fff; font-weight: 700; }
  ${themed ? `.slide { background: #${t.paper}; color: #${t.ink}; font-family: ${CSS_FONTS[t.bodyFont]}; border-top: 12px solid #${t.band ?? t.head}; box-shadow: inset 0 2px 0 #${t.accent}, 0 1px 3px rgb(0 0 0 / 0.2), 0 12px 32px -16px rgb(0 0 0 / 0.4); }
  .slide h2 { color: #${t.head}; font-family: ${CSS_FONTS[t.headFont]}; ${t.upper ? 'text-transform: uppercase;' : ''} } .slide li::marker { color: #${t.bulletColour}; }
  .slide.pictured ul { max-width: 64%; }
  .slide .pic { position: absolute; right: 7%; top: 30%; width: 20%; aspect-ratio: 1; border-radius: 50%; background: #${mix(t.accent, t.paper, 0.84)}; display: grid; place-items: center; }
  .slide .pic svg { width: 62%; height: 62%; }
  .slide.cover { padding: 0; border-top: 0; }
  .slide.cover .band { position: relative; min-height: ${((100 * SLIDE_PT.band) / SLIDE_PT.h).toFixed(1)}%; background: #${t.band ?? t.head}; color: #${coverInk(t)}; padding: 0 6.25%; box-sizing: border-box; display: flex; flex-direction: column; justify-content: flex-end; padding-bottom: ${((100 * 116) / SLIDE_PT.w).toFixed(1)}%; }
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
/** The part of a long document a change is about ("make the introduction state the argument more clearly", "rewrite the
 *  conclusion", "expand the methods section"), as it stands in `previous` (the reply that made the document): its exact
 *  text, or null. The model is asked for that part alone and the page puts it back (2026-11-07: asked to change an
 *  essay's introduction, the 4B wrote all 1,334 tokens of it again, unchanged, in three minutes). */
export function partOf(question, previous) {
  const q = String(question ?? ''), text = String(previous ?? '');
  if (text.split(/\s+/).length < 350) return null;
  // (Something added, "add a counterargument section before the conclusion": the whole, not a part; asked of the
  // conclusion alone, the 4B wrote the counterargument in its place, 2026-11-07.)
  if (/\b(?:add|insert|include|put in|write)\b[^.?!]*\b(?:sections?|paragraphs?|parts?|chapters?|counter-?arguments?|subheadings?|headings?)\b/i.test(q)) return null;
  // (A references list, headed or not, is no part of the section before it: the conclusion's rewrite lost the essay's.)
  const REFS = /^\s*(?:#{1,6}\s*)?\**(?:references|reference list|bibliography|works cited|sources)\**\s*:?\s*$/i;
  const lines = text.split('\n'), heads = lines.map((l, k) => (/^##\s+\S/.test(l) || REFS.test(l) ? k : -1)).filter((k) => k >= 0);
  const title = lines.findIndex((l) => /^#\s+\S/.test(l));
  // (Its text, and where it starts in the document: the same words could stand earlier.)
  const offset = (k) => lines.slice(0, k).reduce((n, l) => n + l.length + 1, 0);
  const body = (from, to) => { const raw = lines.slice(from, to).join('\n'), lead = raw.length - raw.replace(/^\s+/, '').length; const t = new String(raw.replace(/^\s+|\s+$/g, '')); t.at0 = offset(from) + lead; return t; };
  const sectionOf = (re) => { const k = heads.find((h) => re.test(lines[h].replace(/^##\s+/, ''))); if (k === undefined) return null; const b = body(k + 1, heads.find((h) => h > k) ?? lines.length); b.head = lines[k].replace(/^#+\s+/, '').trim(); return b; };
  // (An essay written as paragraphs with no headings, as the 4B wrote one: its first paragraph, its last.)
  const paras = [];
  for (let k = title + 1, start = -1; k <= lines.length; k++) {
    const blank = k === lines.length || !lines[k].trim() || /^#{1,6}\s/.test(lines[k]) || /^\s*:{3}/.test(lines[k]) || REFS.test(lines[k]);
    if (!blank && start < 0) start = k;
    if (blank && start >= 0) { paras.push([start, k]); start = -1; }
  }
  const prose = paras.filter(([a, b]) => lines.slice(a, b).join(' ').split(/\s+/).length >= 20 && !/^\s*([-*]|\d+\.)\s/.test(lines[a]));
  const sections = heads.filter((k) => /^##\s/.test(lines[k]));
  if (!sections.length && prose.length >= 3) {
    if (/\b(introduction|intro|opening (?:paragraph|section)|first paragraph)\b/i.test(q)) { const part = body(...prose[0]); return { text: String(part), at: part.at0 }; }
    if (/\b(conclusion|concluding|closing (?:paragraph|section)|last paragraph|summing up)\b/i.test(q)) {
      const last = prose.findLast(([a, b]) => /^(?:in conclusion|to conclude|in summary|ultimately|overall|in short)\b/i.test(lines[a].trim())) ?? prose.at(-1);
      const part = body(...last); return { text: String(part), at: part.at0 };
    }
  }
  if (/\b(introduction|intro|opening (?:paragraph|section)|first paragraph)\b/i.test(q) && title >= 0 && sections.length) {
    let from = title + 1;
    // (The line under the title, its subtitle, isn't the introduction.)
    while (from < heads[0] && !lines[from].trim()) from++;
    if (from < heads[0] && lines[from].split(/\s+/).length < 14) from++;
    const part = body(from, heads[0]);
    return part.split(/\s+/).length >= 20 ? { text: String(part), at: part.at0 } : null;
  }
  if (/\b(conclusion|concluding|closing (?:paragraph|section)|last paragraph|summing up)\b/i.test(q)) {
    const part = sectionOf(/conclu|summary|final thoughts|closing/i);
    if (part) return { text: String(part), at: part.at0, head: part.head };
  }
  const named = /\b(?:the|my)\s+([a-z][\w &'-]{2,40}?)\s+(?:section|part|paragraph)\b|\b(?:section|part)\s+(?:on|about)\s+(?:the\s+)?([a-z][\w &'-]{2,40}?)(?=[.,!?]|\s+(?:and|to|so|more|less|shorter|longer)\b|$)/i.exec(q);
  const name = (named?.[1] ?? named?.[2] ?? '').trim().replace(/^(?:the|my|this)\s+/i, '');
  if (name && !/^(?:this|that|first|second|third|last|whole|each|every|new|another)$/i.test(name)) {
    const part = sectionOf(new RegExp(name.split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/s$/, '')).join('.*'), 'i'));
    if (part) return { text: String(part), at: part.at0, head: part.head };
  }
  return null;
}
/** The document with a part rewritten (partOf): the model's reply put where the part was, its header, title or the
 *  part's own heading taken off where it wrote them again. */
export function withPart(previous, part, reply) {
  const text = String(previous), { text: was, at, head = '' } = typeof part === 'string' ? { text: part, at: text.indexOf(part) } : part;
  let now = String(reply ?? '').replace(/^\s*---[\s\S]*?\n---\s*\n/, '').replace(/^\s*#\s+.*\n/, '').trim();
  // (Its own heading written again, "## Conclusion": taken off, as the page keeps it; another is the model's.)
  const first = /^##\s+(.*)\n/.exec(now);
  if (first && (!head || first[1].trim().toLowerCase() === head.toLowerCase() || /^(introduction|intro)$/i.test(first[1].trim()))) now = now.slice(first[0].length).trim();
  if (!now || now.split(/\s+/).length < 5 || at < 0 || text.slice(at, at + was.length) !== was) return previous;
  return text.slice(0, at) + now + text.slice(at + was.length);
}
/** Whether a reply is the note's outline written back with its slots unfilled (the 2B's book cover, 2026-11-07:
 *  "type: <what it is: cover>", "# <the title>", "<by the author or artist>"): nothing of its own in it. */
export function outlineOnly(markdown, doc) {
  const slots = (String(markdown ?? '').match(/<[a-z][^<>]{2,80}>/g) ?? []).length;
  const words = docMarkdown({ ...doc, title: '' }).replace(/^#+.*$/gm, '').split(/\s+/).filter((w) => /[a-z]/i.test(w)).length;
  return slots >= 3 && words < 12;
}
/** A length the request asked for ("a 1500-word essay") that the document falls well short of: { words, asked }, or
 *  null (the 4B wrote 1,068 words for 1,500, 2026-11-07, and nothing said so). */
export function shortOf(doc, question) {
  const m = /\b(\d{1,2},?\d{3}|\d{3})[- ]words?\b/i.exec(String(question ?? ''));
  if (!m) return null;
  const asked = Number(m[1].replace(',', ''));
  const words = docMarkdown(doc).replace(/^#+.*$/gm, '').split(/\s+/).filter((w) => /[a-z]/i.test(w)).length;
  return words < asked * 0.85 ? { words, asked } : null;
}
export function makeDocument(kind, markdown, question, theme = null, { revise = false, heard = null } = {}) {
  if ((kind === 'pdf' || kind === 'docx') && isChecklist(question)) markdown = boxItems(markdown);
  // A reply in the layout schema (schema.js: a header of its kind and look, ::: blocks), not a form: laid out from what
  // each part is as a PDF, its words as plain Markdown for the rest. Its header's look unless the page's was asked for
  // (colours, a part's colour, where something goes) or the document is being changed.
  // A form only where the reply is one: its type a form's, at least two of that form's fields filled, and no ::: blocks
  // (a schema reply of type "invitation" or "menu" went to the form's layout, which knows none of its blocks).
  const fm0 = frontMatter(markdown), type0 = String(fm0?.fields.type ?? '').toLowerCase().replace(/[^a-z]/g, '');
  const schemaKeys = fm0 && Object.keys(fm0.fields).some((k) => /^(look|style|theme|colou?rs?|backdrop|page|columns|banner|font|align|fit|background)$/.test(k));
  const formLike = FORMS[type0] && !/^\s*:{3,}\s*[A-Za-z]/m.test(markdown) && (FORMS[type0].fields.filter(([k]) => fm0.fields[k] !== undefined && String(fm0.fields[k]).trim()).length >= 2 || !schemaKeys);
  if (isSchema(markdown) && !formLike && (kind === 'pdf' || kind === 'docx' || kind === 'pptx' || kind === 'xlsx')) {
    // The phone number or email the request gives, exactly: the 4B wrote "Call 0400 242 334" under a lost-dog poster
    // whose request said 0400 222 333 (2026-11-07). Where the request gives one, any other in the document is it.
    const PHONE = /(?<![\w$£€.])(?:\+?\(?\d[\d ()-]{6,}\d)(?![\w%]|\.\d)/g, EMAIL = /[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g;
    // (Everything the person said in the conversation, where the page gives it: a number added in a follow-up counts.)
    const said = `${question ?? ''} ${heard ?? ''}`;
    const given = (re) => [...new Set((said.match(re) ?? []).map((x) => x.trim()))];
    const phones = given(PHONE).filter((x) => x.replace(/\D/g, '').length >= 8), emails = given(EMAIL);
    const isPhone = (x) => x.replace(/\D/g, '').length >= 8 && !/^(19|20)\d\d\b/.test(x.trim()) && !/^\d{4}-\d{2}-\d{2}$/.test(x.trim());
    if (phones.length === 1) markdown = markdown.replace(PHONE, (x) => (isPhone(x) && x.replace(/\D/g, '') !== phones[0].replace(/\D/g, '') ? phones[0] : x));
    if (emails.length === 1) markdown = markdown.replace(EMAIL, (x) => (x.toLowerCase() === emails[0].toLowerCase() ? x : emails[0]));
    // None given anywhere: the model's own are made up (a cover letter's "(555) 123-4567", "mayachen@email.com", "123
    // Creative Avenue", 2026-11-07): placeholders. Only where the whole conversation is known (`heard`).
    // (Only in a printed piece, a letter or a CV, where the details are the person's own, by its kind or the request: a
    // report's helplines and sources are real.)
    const personal = /\b(invitation|invite|card|poster|flyer|ticket|menu|letter|cv|r[eé]sum[eé]|sign|certificate|programme|program|tags|sign-?up|save the date|announcement)s?\b/i.test(`${fm0?.fields.type ?? ''} ${question ?? ''}`);
    if (heard !== null && personal) {
      // (And a local number of seven, "555-0199", the 4B's food truck, 2026-11-07.)
      if (!phones.length) markdown = markdown.replace(PHONE, (x) => (isPhone(x) || /^\d{3}[- ]\d{4}$/.test(x.trim()) ? '[phone]' : x));
      // A bare "[placeholder]" says what goes there by the words before it ("Call [placeholder]": "[phone]").
      markdown = markdown.replace(/\b(call|phone|ring|text|tel|contact|email|e-mail|at|located at|address|visit|website|web)(\s*:?\s*(?:us\s+)?(?:on|at)?\s*)\[placeholder\]/gi, (m, w, gap) => `${w}${gap}[${/call|phone|ring|text|tel/i.test(w) ? 'phone' : /e-?mail/i.test(w) ? 'email' : /visit|web/i.test(w) ? 'website' : /contact/i.test(w) ? 'contact' : 'address'}]`);
      if (!emails.length) markdown = markdown.replace(EMAIL, '[email]');
      // A web address the conversation didn't give ("www.sarahandjameswedding.com", the 4B's invitation, 2026-11-07).
      const WEB = /(?<![@\w.-])(?:https?:\/\/)?(?:www\.)?[a-z0-9][\w-]*(?:\.[\w-]+)*\.(?:com|net|org|co|io|info|biz|au|uk|nz|ca|us|events?|wedding|site|online|shop|store)(?:\.[a-z]{2})?(?:\/(?:[^\s)\]]*[^\s)\].,;:!?])?)?(?![\w@-])/gi;
      markdown = markdown.replace(WEB, (x, at, all) => (all.slice(Math.max(0, at - 2), at) === '](' || said.toLowerCase().includes(x.replace(/^https?:\/\//i, '').replace(/^www\./i, '').replace(/[/.]+$/, '').toLowerCase()) || !/^(?:https?:\/\/|www\.)|\.(?:com|net|org|io)\b/i.test(x) ? x : '[website]'));
      const STREET = /\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Way|Court|Ct|Place|Pl|Crescent|Cres|Parade|Terrace)\b/g;
      // (Given as "12 Rose St", written "12 Rose Street": the same street.)
      markdown = markdown.replace(STREET, (x) => { const [n, w] = x.split(/\s+/); return new RegExp(`\\b${n}\\s+${w}\\b`, 'i').test(said) ? x : '[address]'; });
      // Its town, state and postcode on the line after ("San Francisco, CA 94102"): part of the made-up address.
      // (A UK or an Australian one too, "London, SW1A 1AA", "Carlton VIC 3053", and a country on its own after it.)
      const TOWN = /^[ \t]*(?:[A-Z][A-Za-z .'-]{1,30},?\s*(?:[A-Z]{2,3}\s+\d{4,5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}|\d{4})|United Kingdom|UK|Australia|United States|USA|New Zealand|Canada|Ireland)[ \t]*$/;
      markdown = markdown.replace(/^(\s*\[address\][ \t]*\n)((?:[^\n]*\n){1,2})/m, (m, a, rest) => {
        const lines = rest.split('\n').slice(0, -1), keep = [];
        let gone = true;
        for (const l of lines) { if (gone && TOWN.test(l) && !said.includes(l.trim())) continue; gone = false; keep.push(l); }
        return a + keep.map((l) => `${l}\n`).join('');
      });
    }
    const doc = parseDoc(markdown);
    // An essay asked for is one: its heading plain, and no tiles or charts (the 4B's university essay had both, of
    // figures it made up; its argument is in the words).
    // A research poster asked for is one: three columns of its sections on a landscape page (its own type, so it
    // flows rather than being set as an event's poster).
    const research = whatOf(question) === 'research' && kind !== 'pptx';
    if (research) {
      if (!/\b(research|academic|scientific|conference|science|thesis|honours) posters?\b/i.test(doc.meta.type ?? '')) doc.meta.type = 'research poster';
      if (!doc.meta.columns) doc.meta.columns = '3';
      // Its author line naming no one the person did ("Dr. Sarah Chen; University of Sydney" on an honours poster,
      // the 4B's, 2026-11-07): placeholders for them to fill. Only in the page, where the conversation is known.
      const said = `${question ?? ''} ${heard ?? ''}`.toLowerCase();
      const people = [...String(doc.subtitle ?? '').matchAll(/\b(?:(?:Dr|Prof|Professor|Mr|Mrs|Ms)\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-z'-]+\b/g)].map((m) => m[0]);
      if (heard !== null && people.length && !people.some((p) => said.includes(p.replace(/^(?:Dr|Prof|Professor|Mr|Mrs|Ms)\.?\s+/, '').toLowerCase()))) doc.subtitle = '[Your Name], [University]';
    }
    if (!research && /\b(essays?|dissertations?|thesis|assignments?|coursework|term papers?|research papers?|literature reviews?)\b/i.test(String(question ?? '')) && kind !== 'pptx' && (!doc.meta.type || /^(report|document|paper|article|essay|assignment)$/i.test(doc.meta.type))) {
      doc.meta.type = 'essay';
      doc.blocks = doc.blocks.filter((b) => b.type !== 'stats' && b.type !== 'chart');
      // (In the plain look unless one was asked for: the 4B chose the party look for a history essay.)
      if (!theme?.named && !theme?.main && !theme?.parts) doc.meta.look = 'plain';
    }
    // A chart asked for, written as a list of figures ("- Bathing: 40%", the 4B's water deck, 2026-11-07: "add a slide
    // with a chart of where household water goes" came back as bullets): drawn as one, where the document has none.
    if (/\b(chart|graph|pie)\b/i.test(`${question ?? ''} ${heard ?? ''}`) && !doc.blocks.some((b) => b.type === 'chart')) {
      const FIG = /^\s*(.{1,40}?)\s*[:–—-]\s*\$?(\d+(?:[.,]\d+)?)\s*(%|percent)?\s*$/i;
      const k = doc.blocks.findIndex((b) => b.type === 'list' && !b.ordered && b.items.length >= 3 && b.items.every((it) => !it.sub && FIG.test(it.lines.map(plain).join(' '))));
      if (k >= 0) {
        const rows = doc.blocks[k].items.map((it) => FIG.exec(it.lines.map(plain).join(' ')));
        const pct = rows.some((r) => r[3]);
        doc.blocks[k] = { type: 'chart', kind: 'bar', title: '', head: ['', pct ? '%' : ''], rows: rows.map((r) => [r[1].replace(/\*+/g, '').trim(), r[2].replace(',', '.')]) };
      }
    }
    // (An infographic is pictures: not in the plain look, which has none, unless that was asked for.)
    if (/infographic/i.test(doc.meta.type ?? '') && /^plain$/i.test(doc.meta.look ?? '') && !theme?.named) doc.meta.look = theme?.name && theme.name !== 'plain' ? theme.name : 'modern';
    // A look of an occasion or era the conversation doesn't call for (Christmas for a science-fair certificate, art
    // deco for a primary school assembly, the 4B's, 2026-11-07): the page's pick for the request instead.
    if (doc.meta.look) doc.meta.look = lookFor(doc.meta.look, `${question ?? ''} ${heard ?? ''}`, theme?.name && lookSuits(theme.name, `${question ?? ''}`) ? theme.name : 'modern');
    // No kind of its own (a header lost in a rewrite: the 4B's menu came back as "---" and its title, laid out as a
    // report on an empty page): the kind asked for.
    // A brochure: its panels three to a page across A4 landscape, as a tri-fold folds (a dental clinic's was one poster).
    if (/\b(brochure|tri-?fold|pamphlet)/i.test(`${doc.meta.type ?? ''} ${question ?? ''} ${heard ?? ''}`) && kind !== 'pptx') {
      doc.meta.type = 'brochure';
      if (!doc.meta.columns && !theme?.layout?.columns) doc.meta.columns = '3';
    }
    // A seating plan: its tables three to a row on a landscape page (the 4B's grid of groups against tables was no plan).
    if (/\b(seating|table plan)/i.test(`${doc.meta.type ?? ''} ${question ?? ''}`) && doc.blocks.filter((b) => b.type === 'heading').length >= 3) {
      doc.meta.type = 'seating plan';
      if (!doc.meta.columns && !theme?.layout?.columns) doc.meta.columns = '3';
      // (A seat left for a name a line to write it on; and a name the conversation didn't give, made up: the 4B seated
      // 48 invented guests, "Sarah Jenkins, Michael Chen…", 2026-11-07.)
      const told = `${question ?? ''} ${heard ?? ''}`.toLowerCase();
      for (const b of doc.blocks) if (b.type === 'list') for (const it of b.items) {
        const who = plain(it.lines[0] ?? []).trim();
        if ((/^[A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+){0,2}$/.test(who) && !who.split(/\s+/).some((w) => told.includes(w.toLowerCase()))) || /^(?:guest|seat|name|person|attendee)(?:'s name)?\s*\d*$/i.test(who)) it.lines = [[{ t: '______________________' }]];
      }
      for (const b of doc.blocks) if (b.type === 'list') for (const it of b.items) if (/^\s*\[(?:guest|name|placeholder|seat \d+|empty)\]\s*$|^\s*(?:seat \d+:?)?\s*$/i.test(plain(it.lines[0] ?? []))) it.lines = [[{ t: '______________________' }]];
    }
    // A look's name as its kind ("type: modern", the 4B's résumé, 2026-11-07, laid out under a banner): no kind.
    // (With the note's description of it too: "type: artdeco (1920s, galas, jazz)", an infographic's.)
    if (/^(modern|elegant|outdoors|ocean|kitchen|party|festive|winter|garden|autumn|art ?deco|plain|minimal|classic|professional|business)$/i.test(String(doc.meta.type ?? '').replace(/\s*\(.*?\)\s*/g, ' ').trim())) delete doc.meta.type;
    if (!doc.meta.type && theme?.piece) doc.meta.type = theme.piece;
    // A generic kind where the request asked for a particular one ("type: poster" for a ticket: laid out on A4).
    if (/^(poster|flyer|document|design)$/i.test(doc.meta.type ?? '') && /^(ticket|card|invitation|certificate|menu|label)$/.test(theme?.piece ?? '')) doc.meta.type = theme.piece;
    // (A label asked for and called a card: a label, on a label's page.)
    if (/^card$/i.test(doc.meta.type ?? '') && theme?.piece === 'label') doc.meta.type = 'label';
    // A letter or a CV asked for, its header lost ("---" alone, the 4B's cover letter, 2026-11-07: laid out as a report
    // under a banner): that kind.
    if (!doc.meta.type && kind !== 'pptx') {
      const asked = String(question ?? '').replace(/\bnews ?letters?\b/gi, '');
      if (/\b(cv|r[eé]sum[eé]|curriculum vitae)\b/i.test(asked)) doc.meta.type = 'cv';
      else if (/\bletters?\b/i.test(asked)) doc.meta.type = 'letter';
    }
    // A letter's title that only says it is one ("Cover Letter Application", "Letter of Application"): none, as a
    // letter has.
    const letter = /\bletter\b/i.test(doc.meta.type ?? '');
    // A letter's date the person didn't give ("October 26, 2023", the 4B's, 2026-11-07): the day it is written, as
    // its own was written. Only in the page, where the whole conversation is known (`heard`).
    // (A certificate's too: the 4B dated Ava's "September 24, 2023".)
    if ((letter || /\b(certificate|award|diploma)\b/i.test(doc.meta.type ?? '')) && heard !== null) {
      const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
      const now = new Date(), M = MONTHS[now.getMonth()], D = now.getDate(), Y = now.getFullYear();
      const DATE_LINE = /^(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+)?(?:(\d{1,2})(?:st|nd|rd|th)?\s+([A-Z][a-z]+),?\s+(\d{4})|([A-Z][a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4}))$/i;
      const redate = (runs) => {
        const text = runs.map((r) => r.t).join('').trim(), m = DATE_LINE.exec(text);
        if (!m || !MONTHS.some((x) => x.toLowerCase() === (m[2] ?? m[4]).toLowerCase()) || said.includes(text)) return runs;
        return [{ t: m[1] ? `${D} ${M} ${Y}` : `${M} ${D}, ${Y}` }];
      };
      for (const b of doc.blocks) if (b.type === 'para') b.lines = b.lines.map(redate);
    }
    // Signature lines: a role written as an item of its own goes with the name before it ("- Dr. Aris Thorne",
    // "- Chief Instructor, …" were two lines to sign); and in the page, a name the person never gave is left off, the
    // role kept under the line (the 4B's first aid certificate, 2026-11-07, signed by an instructor it made up).
    const ROLE = /\b(instructor|director|manager|principal|coach|teacher|tutor|chair(?:person)?|president|secretary|officer|head|coordinator|organi[sz]er|trainer|supervisor|lecturer|professor|dean|captain|leader|founder|owner|ceo|registrar|examiner|assessor|judge|mayor|minister|treasurer)\b/i;
    const isName = (p) => /^(?:(?:Dr|Prof|Mr|Mrs|Ms|Miss|Rev|Coach)\.?\s+)?[A-Z][a-z'-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z'-]+){1,2}$/.test(String(p).trim());
    const signed = `${question ?? ''} ${heard ?? ''}`.toLowerCase();
    const walkSig = (bs) => { for (const b of bs ?? []) {
      if (b.type === 'signature' && Array.isArray(b.people)) {
        const out = [];
        for (const p of b.people) {
          const s2 = String(p).trim(), prev = out.at(-1);
          if (prev && isName(prev) && !isName(s2) && ROLE.test(s2.split(',')[0])) out[out.length - 1] = `${prev}, ${s2}`;
          else out.push(s2);
        }
        b.people = heard === null ? out : out.map((p) => {
          const [who, ...rest] = p.split(/,\s*/);
          if (!isName(who) || signed.includes(who.replace(/^(?:Dr|Prof|Mr|Mrs|Ms|Miss|Rev|Coach)\.?\s+/, '').toLowerCase())) return p;
          const kept = rest.filter((r) => ROLE.test(r) || signed.includes(r.toLowerCase()));
          // (The role up to its word: "Instructor at an academy it made up" is "Instructor".)
          return kept.length ? kept.join(', ').replace(new RegExp(`^(.*?${ROLE.source})\\b.*$`, 'i'), '$1') : 'Signature';
        });
      }
      walkSig(b.blocks);
    } };
    walkSig(doc.blocks);
    // A date's weekday as the calendar has it ("Sunday, 12 April 2027" on the 4B's wedding invitation, a Monday,
    // 2026-11-07): a weekday written beside a full date is put right.
    {
      const MON = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
      const WD = /\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day(,?\s+)(?:(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Z][a-z]+)|([A-Z][a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?)(,?\s+)((?:19|20)\d{2})\b/g;
      // (The person's own words are kept and the clash said instead: "Saturday 14 March 2027" asked for is a Sunday,
      // and which they meant is theirs to say.)
      const theirs = `${question ?? ''} ${heard ?? ''}`.toLowerCase().replace(/\s+/g, ' ');
      const fix = (text) => String(text ?? '').replace(WD, (m, wd, sep, d1, m1, m2, d2, sep2, y) => {
        const mi = MON.indexOf(String(m1 ?? m2).slice(0, 3).toLowerCase()), d = Number(d1 ?? d2);
        if (mi < 0 || !(d >= 1 && d <= 31)) return m;
        const real = DAYS[new Date(Date.UTC(Number(y), mi, d)).getUTCDay()];
        if (real.toLowerCase().startsWith(wd.toLowerCase())) return m;
        if (theirs.includes(`${wd}day`.toLowerCase()) && theirs.includes(String(d)) && theirs.includes(String(m1 ?? m2).toLowerCase())) {
          doc.dateClash = `${d} ${String(m1 ?? m2)} ${y} is a ${real}, not a ${wd}day: say which you meant.`;
          return m;
        }
        return `${real}${m.slice(`${wd}day`.length)}`;
      });
      const runs = (rs) => rs.map((r) => ({ ...r, t: fix(r.t) }));
      const walkDates = (bs) => { for (const b of bs ?? []) {
        if (b.type === 'para') b.lines = b.lines.map(runs);
        if (b.type === 'fields') b.fields = b.fields.map(([k, v]) => [k, fix(v)]);
        if (b.type === 'list') b.items = b.items.map((it) => ({ ...it, lines: it.lines.map(runs) }));
        if (b.type === 'heading') b.runs = runs(b.runs);
        walkDates(b.blocks);
      } };
      if (doc.subtitle) doc.subtitle = fix(doc.subtitle);
      walkDates(doc.blocks);
    }
    // An event's date in a year gone by that the person didn't give ("June 15th, 2024" for this year's end-of-year
    // concert, the 4B's, 2026-11-07): the day and month kept, the year left off.
    if (heard !== null && !letter && /\b(programme|program|poster|flyer|invitation|invite|ticket|card|save the date|announcement|agenda|itinerary|menu|sign|brochure|newsletter)s?\b/i.test(`${doc.meta.type ?? ''}`)) {
      const year = new Date().getFullYear();
      const PAST = /\b((?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?)),?\s+((?:19|20)\d\d)\b/gi;
      const undate = (text) => String(text ?? '').replace(PAST, (m, day, y) => (Number(y) < year && !said.includes(y) ? day : m));
      const runs = (rs) => rs.map((r) => ({ ...r, t: undate(r.t) }));
      if (doc.subtitle) doc.subtitle = undate(doc.subtitle);
      for (const b of doc.blocks) {
        if (b.type === 'para') b.lines = b.lines.map(runs);
        if (b.type === 'fields') b.fields = b.fields.map(([k, v]) => [k, undate(v)]);
        for (const x of b.blocks ?? []) {
          if (x.type === 'para') x.lines = x.lines.map(runs);
          if (x.type === 'fields') x.fields = x.fields.map(([k, v]) => [k, undate(v)]);
        }
      }
    }
    if (letter && /^(?:(?:a|my|the)\s+)?(?:(?:cover|application|formal|job|covering)\s+)?letter(?:\s+(?:of\s+)?application)?$|^(?:job\s+)?application(?:\s+letter)?$/i.test(String(doc.title ?? '').trim())) doc.title = '';
    // No title of its own (the 4B's Brewbox deck began at "## Slide 1: …", its cover said "Slides"): what was asked for.
    if (!doc.title && !letter) {
      const about = String(question ?? '').replace(/^\s*(please\s+)?((can|could|would|will) you\s+)?(please\s+)?(write|draft|make|create|generate|prepare|produce|put together|compose|design|give me|i need|i want)\s+(me\s+|us\s+)?((a|an|the|my|some)\s+)?/i, '').replace(/^\d+[- ](slides?|pages?)\s+/i, '').replace(/[.?!]+$/, '').trim();
      if (about) doc.title = about[0].toUpperCase() + about.slice(1);
    }
    // Asked for no pictures ("remove the picture"): none, a split's words kept.
    if (theme?.nopics) {
      const strip = (bs) => bs.filter((b) => b.type !== 'picture').map((b) => (b.type === 'split' ? { type: 'group', blocks: strip(b.blocks) } : b.blocks ? { ...b, blocks: strip(b.blocks) } : b));
      doc.blocks = strip(doc.blocks);
    }
    // Where things go, asked of the page (themes.js's layoutAsks): columns, the pictures and the details (when and
    // where) at the top or the bottom, pictures bigger or smaller (the title's size is the PDF's, schema.js).
    const moves = theme?.layout ?? {};
    if (moves.columns) doc.meta.columns = String(moves.columns);
    if (moves.fit) doc.meta.fit = String(moves.fit);
    if (moves.textSize) doc.meta.textsize = moves.textSize;
    if (moves.title) doc.title = moves.title;
    if (moves.subtitle === 'none') doc.subtitle = '';
    // Capitals asked for, in the words themselves, so slides and Word have them as the PDF does.
    if (moves.caps === 'title' && doc.title) doc.title = doc.title.toUpperCase();
    if (moves.caps === 'headings') for (const b of doc.blocks) if (b.type === 'heading' && b.level <= 2) b.runs = b.runs.map((r) => ({ ...r, t: r.t.toUpperCase() }));
    if (moves.spacing) doc.meta.spacing = moves.spacing;
    if (moves.inkDark) doc.meta.text = '111111';
    // A slide or section taken out: its heading and what follows it, to the next heading of its level.
    // (A deck's slides are counted with its cover as the first, as its view numbers them: "delete slide 2" took out
    // the third, 2026-11-07.) Two swapped: "swap slides 2 and 3".
    // (Sections asked for by name that it hasn't: said under the file, chat-app.js.)
    const unmatched = [];
    for (const drop of moves.drop ?? []) {
      const heads = doc.blocks.map((b, k) => (b.type === 'heading' && b.level <= 2 ? k : -1)).filter((k) => k >= 0);
      const off = kind === 'pptx' && /^(slide|page)/.test(drop.what ?? '') && doc.title ? 2 : 1;
      // (A section named: the heading that says it, "Education" for "put education first".)
      const index = (n) => (typeof n === 'string' ? heads.findIndex((h) => plain(doc.blocks[h].runs).toLowerCase().replace(/^\s*\d+[.)]\s*/, '').startsWith(n.toLowerCase().replace(/s$/, ''))) : n < 0 ? heads.length - 1 : n - off);
      const foot = doc.blocks.findIndex((b, k) => k > (heads.at(-1) ?? 0) && (b.type === 'bottom' || b.type === 'footer'));
      const span = (i) => [heads[i], heads[i + 1] ?? (foot >= 0 ? foot : doc.blocks.length)];
      if (drop.op === 'retitle') {
        const i = index(drop.at);
        if (i >= 0 && heads[i] !== undefined) doc.blocks[heads[i]] = { ...doc.blocks[heads[i]], runs: [{ t: drop.to }] };
        continue;
      }
      if (drop.op === 'move') {
        const i = index(drop.at);
        if (i < 0 || heads[i] === undefined) { if (typeof drop.at === 'string') unmatched.push(drop.at); continue; }
        const [a0, a1] = span(i), part = doc.blocks.slice(a0, a1), rest = [...doc.blocks.slice(0, a0), ...doc.blocks.slice(a1)];
        const left = rest.map((b, k) => (b.type === 'heading' && b.level <= 2 ? k : -1)).filter((k) => k >= 0);
        const footAt = rest.findIndex((b, k) => k > (left.at(-1) ?? 0) && (b.type === 'bottom' || b.type === 'footer'));
        const at = drop.to === 'end' ? (footAt >= 0 ? footAt : rest.length) : (left[0] ?? 0);
        doc.blocks = [...rest.slice(0, at), ...part, ...rest.slice(at)];
        continue;
      }
      if (drop.op === 'swap') {
        let [i, j] = [index(drop.at), index(drop.with)].sort((x, y) => x - y);
        if (i < 0 || i === j || heads[i] === undefined || heads[j] === undefined) continue;
        const [a0, a1] = span(i), [b0, b1] = span(j), bs = doc.blocks;
        doc.blocks = [...bs.slice(0, a0), ...bs.slice(b0, b1), ...bs.slice(a1, b0), ...bs.slice(a0, a1), ...bs.slice(b1)];
        continue;
      }
      const at = index(drop.at);
      if (at >= 0 && heads[at] !== undefined) doc.blocks.splice(...(([s0, s1]) => [s0, s1 - s0])(span(at)));
      else if (typeof drop.at === 'string') unmatched.push(drop.at);
    }
    doc.unmatched = unmatched;
    // Numbered headings, after any moved ("number the headings"): "1. Background", their own numbers taken off first.
    if (moves.numbered !== undefined) {
      let n = 0;
      for (const b of doc.blocks) if (b.type === 'heading' && b.level === 2) {
        const words = plain(b.runs).replace(/^\s*\d+(?:\.\d+)*[.)]?\s+/, '');
        b.runs = [{ t: moves.numbered ? `${++n}. ${words}` : words }];
      }
    }
    if (moves.backdrop) { if (moves.backdrop === 'none') delete doc.meta.backdrop; else doc.meta.backdrop = moves.backdrop; }
    // The page's size as asked (the request, or a follow-up's "make it A5 landscape"); one the model chose unasked
    // left out (the 4B copied the note's "A5 landscape" onto a poster, 2026-11-07).
    if (moves.page) doc.meta.page = moves.page;
    else if (!new RegExp(PAGE_ASK.source, 'i').test(String(question ?? ''))) { delete doc.meta.page; delete doc.meta.size; delete doc.meta.orientation; }
    // A size down or up ("make it smaller"): from the page it has (a card's A5, a poster's A4).
    if (moves.pageStep && !moves.page) {
      const LADDER = ['a6', 'a5', 'a4', 'a3'], now = String(doc.meta.page ?? '').toLowerCase().match(/a[3-6]/)?.[0] ?? (/\b(card|invitation|invite|postcard)\b/i.test(doc.meta.type ?? '') ? 'a5' : 'a4');
      const k = Math.max(0, Math.min(LADDER.length - 1, LADDER.indexOf(now) + moves.pageStep));
      doc.meta.page = `${LADDER[k].toUpperCase()}${/landscape/i.test(`${doc.meta.page ?? ''} ${doc.meta.orientation ?? ''}`) ? ' landscape' : ''}`;
    }
    const moved = (bs, test, where) => {
      const take = bs.filter(test), rest = bs.filter((b) => !test(b));
      if (!take.length) return bs;
      if (where === 'top') return [...take, ...rest];
      const foot = rest.findIndex((b) => b.type === 'bottom' || b.type === 'footer');
      return foot >= 0 ? [...rest.slice(0, foot), ...take, ...rest.slice(foot)] : [...rest, ...take];
    };
    if (moves.icon === 'top' || moves.icon === 'bottom') doc.blocks = moved(doc.blocks, (b) => b.type === 'picture', moves.icon);
    if (moves.details === 'top' || moves.details === 'bottom') doc.blocks = moved(doc.blocks, (b) => b.type === 'fields', moves.details);
    // (On a printed piece its emblem, larger or smaller: given a size, it became a pale box with a small icon in it,
    // "bigger pic" on a pool party invitation, 2026-11-07.)
    if (moves.iconSize) for (const b of doc.blocks) if (b.type === 'picture') { if (theme?.card) b.emblemSize = moves.iconSize; else b.size = moves.iconSize === 'big' ? 'whole' : 'third'; }
    // A signature line for the person asked: in place of a placeholder's ("[Name], [Role]"), else added.
    for (const who of moves.sign ?? []) {
      let sig = doc.blocks.find((b) => b.type === 'signature');
      if (!sig) doc.blocks.push((sig = { type: 'signature', people: [] }));
      if (sig.people.some((p) => p.toLowerCase().includes(who.split(',')[0].toLowerCase()))) continue;
      const k = sig.people.findIndex((p) => /^\s*\[/.test(p));
      if (k >= 0) sig.people[k] = who; else sig.people.push(who);
    }
    // Name tags: each person's heading and what is under it a tag of its own, the event's name on each, two to a row
    // (the 4B wrote a conference poster with none of the three names, 2026-11-07).
    if (/\b(name ?tags?|badges?|place ?cards?)\b/i.test(`${doc.meta.type ?? ''} ${theme?.what ?? ''}`) || /\bname (?:tags?|badges?)\b/i.test(String(question ?? ''))) {
      const tags = [];
      // The event on each tag, without the words that say what they are ("Conference Name Tags: DevDays 2027").
      const event = doc.title.replace(/\b(?:conference\s+)?(?:name\s+)?(?:tags?|badges?|place\s+cards?)\b\s*[:—–-]?\s*/gi, '').replace(/^[\s:—–-]+|[\s:—–-]+$/g, '') || doc.title;
      for (const b of doc.blocks) {
        if (b.type === 'heading' && b.level >= 2) tags.push({ type: 'tag', event, name: plain(b.runs), role: '' });
        // (A role that is the name again, as the 4B wrote it, isn't one.)
        else if (tags.length && b.type === 'para' && !tags.at(-1).role) { const r = b.lines.map(plain).join(' ').trim(); if (r.toLowerCase() !== tags.at(-1).name.toLowerCase() && r.length < 60) tags.at(-1).role = r; }
      }
      if (tags.length) { doc.blocks = [{ type: 'columns', n: 2, blocks: tags }]; doc.meta.type = 'name tags'; doc.meta.flow = 'yes'; }
    }
    // An item put in the list at the place asked (the first list with that many items; its own numbering follows).
    // (After or before an item named, "after the welcome": that item's list, where the model didn't put it there.)
    // An arrangement asked for (schema.js's arrangementOf): one named, or so many on from the document's own.
    // ("Back to the original layout": its own, by its title.)
    if (moves.arrange === 'own') delete doc.meta.arrange;
    else if (moves.arrange) { const n = moves.arrange === 'next' ? 1 : /^next(\d+)$/.exec(moves.arrange)?.[1]; doc.meta.arrange = n ? arrangementAfter(doc, Number(n)) : moves.arrange; }
    // A report's parts asked for: justified, a table of contents after the title, a cover page, page numbers, a
    // section on a new page, the title's line-up.
    if (moves.justify !== undefined) doc.meta.justify = moves.justify ? 'yes' : 'no';
    if (moves.numbers) doc.meta.numbers = 'yes';
    if (moves.titleAlign) doc.meta.title_align = moves.titleAlign;
    if (moves.contents && !doc.blocks.some((b) => b.type === 'contents')) {
      const first = doc.blocks.findIndex((b) => b.type === 'heading');
      doc.blocks.splice(first < 0 ? 0 : first, 0, { type: 'contents', title: 'Contents' });
    }
    if (moves.cover && !doc.blocks.some((b) => b.type === 'cover')) doc.blocks.unshift({ type: 'cover', blocks: [] });
    if (moves.breakBefore) {
      const at = doc.blocks.findIndex((b) => b.type === 'heading' && plain(b.runs).toLowerCase().includes(moves.breakBefore));
      if (at > 0 && doc.blocks[at - 1].type !== 'pagebreak') doc.blocks.splice(at, 0, { type: 'pagebreak' });
      else if (at < 0) (doc.unmatched ??= []).push(moves.breakBefore);
    }
    // A section asked to stand out: it, heading and all, in a tinted panel; the details, where those are named.
    if (moves.standOut && /^(?:the\s+)?(?:details|info(?:rmation)?|fields|key details|event details)$/i.test(moves.standOut)) {
      const k = doc.blocks.findIndex((b) => b.type === 'fields');
      if (k >= 0) doc.blocks.splice(k, 1, { type: 'panel', colour: '', soft: true, standOut: true, blocks: [doc.blocks[k]] });
    } else if (moves.standOut) {
      const at = doc.blocks.findIndex((b) => b.type === 'heading' && plain(b.runs).toLowerCase().includes(moves.standOut));
      if (at >= 0 && !doc.blocks.some((b) => b.type === 'panel' && b.standOut)) {
        let end = at + 1;
        while (end < doc.blocks.length && !(doc.blocks[end].type === 'heading' && doc.blocks[end].level <= doc.blocks[at].level)) end++;
        doc.blocks.splice(at, end - at, { type: 'panel', colour: '', soft: true, standOut: true, blocks: doc.blocks.slice(at, end) });
      } else if (at < 0) (doc.unmatched ??= []).push(moves.standOut);
    }
    if (moves.insert && typeof moves.insert.at === 'string') {
      const name = moves.insert.at.toLowerCase(), has = (it) => plain(it.lines[0]).toLowerCase().includes(name);
      const list = doc.blocks.find((b) => b.type === 'list' && b.items.some(has));
      if (list && !list.items.some((it) => plain(it.lines[0]).toLowerCase().includes(moves.insert.text.toLowerCase()))) {
        const k = list.items.findIndex(has) + (moves.insert.where === 'after' ? 1 : 0);
        list.items.splice(k, 0, { lines: [[{ t: moves.insert.text[0].toUpperCase() + moves.insert.text.slice(1), b: true }]] });
      }
    } else if (moves.insert) {
      const list = doc.blocks.find((b) => b.type === 'list' && b.items.length >= Math.abs(moves.insert.at));
      const said = moves.insert.text[0].toUpperCase() + moves.insert.text.slice(1);
      if (list && !list.items.some((it) => plain(it.lines[0]).toLowerCase().includes(moves.insert.text.toLowerCase()))) {
        const at = moves.insert.at < 0 ? list.items.length : moves.insert.at, k = Math.max(0, moves.insert.where === 'after' ? at : at - 1);
        // A break in a numbered running order isn't an act: the list split round it, the acts after it numbered on
        // ("add an interval after the third item" made the interval number 4 and the drama 5, 2026-11-07).
        if (list.ordered && /^(?:an?\s+)?(?:interval|intermission|break|short break|comfort break|half[- ]time|refreshments?|tea break|coffee break|lunch(?: break)?|recess)$/i.test(moves.insert.text.trim()) && k > 0 && k < list.items.length) {
          const i = doc.blocks.indexOf(list), start = list.start ?? 1;
          // (Both halves measured as the whole, so a centred programme's line up.)
          doc.blocks.splice(i, 1, { ...list, items: list.items.slice(0, k), measure: list.items }, { type: 'para', lines: [[{ t: said, b: true }]] }, { ...list, start: start + k, items: list.items.slice(k), measure: list.items });
        } else list.items.splice(k, 0, { lines: [[{ t: said, b: true }]] });
      } else if (!list) {
        // A running order written as a table (time, item): a row, its words in the first column that isn't a time.
        const table = doc.blocks.find((b) => b.type === 'table' && b.rows.length >= Math.abs(moves.insert.at));
        if (table && !table.rows.some((r) => r.some((cell) => plain(cell).toLowerCase().includes(moves.insert.text.toLowerCase())))) {
          const at = moves.insert.at < 0 ? table.rows.length : moves.insert.at, k = Math.max(0, moves.insert.where === 'after' ? at : at - 1);
          const timeCol = (j) => table.rows.every((r) => /^\s*(\d{1,2}([:.]\d{2})?\s*(am|pm)?|\d{1,2}[:.]\d{2}\s*[-–]\s*\d{1,2}[:.]\d{2}\s*(am|pm)?)\s*$/i.test(plain(r[j] ?? [])));
          const col = Math.max(0, (table.rows[0] ?? []).findIndex((_, j) => !timeCol(j)));
          table.rows.splice(k, 0, (table.rows[0] ?? [[]]).map((_, j) => (j === col ? [{ t: said, b: true }] : [{ t: '' }])));
        }
      }
    }
    // A section (or all of it) as things to tick: its list, tiles or fields as items with boxes.
    if (moves.checklist) {
      const named = moves.checklist === '*' ? -1 : doc.blocks.findIndex((b) => b.type === 'heading' && new RegExp(moves.checklist.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/s$/, ''), 'i').test(plain(b.runs)));
      const level = named >= 0 ? doc.blocks[named].level : 0;
      const box = (runs) => (/^\s*\[[ xX]?\]/.test(plain(runs)) ? runs : [{ t: '[ ] ' }, ...runs]);
      for (let k = named + 1; k < doc.blocks.length; k++) {
        const b = doc.blocks[k];
        if (named >= 0 && b.type === 'heading' && b.level <= level) break;
        if (b.type === 'list') doc.blocks[k] = { ...b, ordered: false, items: b.items.map((it) => ({ ...it, lines: [box(it.lines[0]), ...it.lines.slice(1)] })) };
        else if (b.type === 'stats') doc.blocks[k] = { type: 'list', ordered: false, items: b.tiles.map((x) => ({ lines: [[{ t: `[ ] ${x.value}${x.label ? ` (${x.label})` : ''}` }]] })) };
        else if (b.type === 'fields') doc.blocks[k] = { type: 'list', ordered: false, items: b.fields.map(([key, v]) => ({ lines: [[{ t: `[ ] ${key ? `${key}: ` : ''}${v}` }]] })) };
      }
    }
    // A picture of what was asked for: the one it has shows that, or one is added after the opening words.
    if (moves.picture && !theme?.nopics) {
      const pic = doc.blocks.find((b) => b.type === 'picture');
      if (pic) pic.about = moves.picture;
      else doc.blocks.splice(doc.blocks.findIndex((b) => b.type !== 'para') === -1 ? doc.blocks.length : Math.max(0, doc.blocks.findIndex((b) => b.type !== 'para')), 0, { type: 'picture', about: moves.picture, caption: '', shape: 'wide', size: null, side: null, emblem: !theme?.card });
    }
    // (A document's added picture an emblem, not a photo's frame: a wide frame pushed a recipe card's method onto a
    // second page, and a strip held a speck of an icon.) A card is one page.
    if (/\b(recipe|index|note|flash|cue|score|place|menu) cards?\b/i.test(question ?? '') && !doc.meta.fit) doc.meta.fit = '1';
    // A page count in the request ("a one-page Q3 report": the 4B's ran to three) keeps the PDF to it, unless the
    // header says otherwise.
    const pagesAsked = /\b(one|1|single|two|2|three|3)[- ]page(?:s|r)?\b/i.exec(question ?? '');
    if (pagesAsked && !doc.meta.fit) doc.meta.fit = String({ one: 1, single: 1, two: 2, three: 3 }[pagesAsked[1].toLowerCase()] ?? pagesAsked[1]);
    const plainMd = schemaMarkdown(markdown);
    // A sheet takes its tables from the words alone.
    if (kind === 'xlsx') return makeDocument(kind, plainMd, question, theme, { revise });
    // (A look's own changes too, asked first: "make it dark", "make it elegant", "make it calmer", "use a serif font",
    // "remove the pictures" left a document with a look of its own as it was, 2026-11-07; they held only after a
    // move or a colour.)
    const asked = theme && (theme.main || theme.accent || theme.parts || theme.layout || theme.named || theme.dark || theme.soft || theme.vivid || theme.minimal || theme.font || theme.nopics || theme.less?.length || revise || !doc.meta.look);
    // The page's look over the document's only where the person named one (themes.js's `named`); its colours, parts
    // and moves always.
    const spec = asked ? { ...docSpec(doc), ...Object.fromEntries(Object.entries(theme).filter(([k, v]) => v !== null && v !== undefined && (theme.named || !doc.meta.look || (k !== 'name' && k !== 'pictures')))) } : null;
    if (spec && theme?.nopics) spec.pictures = false;
    const name = documentName(kind, plainMd, question), t = docTheme(doc, spec), title = name.replace(/\.\w+$/, '').replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase());
    // Each picture's icon chosen as the PDF chooses it (a dentist's tooth in Word and on slides too).
    const pick = (bs) => { for (const b of bs ?? []) { if ((b.type === 'picture' || b.type === 'split') && !b.icon) b.icon = pictureIcon(b.about, doc.title); pick(b.blocks); } };
    pick(doc.blocks);
    // Word and slides with the blocks as their own (docxSchema, pptxSchema); the PDF laid out (schema.js).
    if (kind === 'docx') {
      // (Its view in the columns the file has, from the first heading on.)
      const n = Math.min(3, parseInt(doc.meta.columns, 10) || 1);
      let html = documentHtml(docMarkdown(doc), title, spec ?? docSpec(doc));
      if (n > 1 && /<h2\b/.test(html)) html = html.replace(/<h2\b/, `<div style="column-count:${n};column-gap:28px">$&`).replace(/<\/div><\/body>/, '</div></div></body>');
      // (Justified, where asked.)
      if (/^(yes|true|on)$/i.test(doc.meta.justify ?? '')) html = html.replace('</style>', '.page p, .page li { text-align: justify; hyphens: auto; }</style>');
      // (And its line spacing.)
      if (doc.meta.spacing === 'double' || doc.meta.spacing === 'onehalf') html = html.replace('</style>', `.page p, .page li { line-height: ${doc.meta.spacing === 'double' ? 2 : 1.5}; }</style>`);
      return { name, mime: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', bytes: docxSchema(doc, t), html, schema: true, words: docMarkdown(doc), short: shortOf(doc, question), unmatched: doc.unmatched ?? [], outline: outlineOnly(markdown, doc), sources: citedOf(doc), dateClash: doc.dateClash ?? null };
    }
    if (kind === 'pptx') return { name, mime: 'application/vnd.openxmlformats-officedocument.presentationml.presentation', bytes: pptxSchema(doc, t), html: slidesHtmlSchema(doc, t), schema: true, words: docMarkdown(doc), unmatched: doc.unmatched ?? [], outline: outlineOnly(markdown, doc), sources: citedOf(doc), dateClash: doc.dateClash ?? null };
    return { name, mime: 'application/pdf', bytes: docPdf(doc, spec).bytes, html: null, schema: true, words: docMarkdown(doc), short: shortOf(doc, question), unmatched: doc.unmatched ?? [], outline: outlineOnly(markdown, doc), sources: citedOf(doc), dateClash: doc.dateClash ?? null };
  }
  // A reply with a form's header (forms.js): its own layout as a PDF, or its fields set out as Markdown for the rest.
  const fm = frontMatter(markdown);
  const type = String(fm?.fields.type ?? '').toLowerCase().replace(/[^a-z]/g, '');
  const form = fm && FORMS[type] && (formLike || !isSchema(markdown)) ? type : null;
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
