// Looks for documents (documents.js), 2026-11-06: a request that asks for a style ("give it kind of a camping theme",
// "make it more colourful", "make it blue") gets one of these, picked from its words or, when it names none, from what
// the document is about. Each look has colours, typefaces, a banner for the title with a picture drawn in it (PDF), a
// page colour and frame, and its own bullets; Word, slides and spreadsheets take its colours and typefaces. The model
// only writes the text (asked to restyle a PDF, Qwen3.5-0.8B wrote "I cannot directly generate a downloadable .pdf file"
// and design tips for Word or Canva).

// Asks for a look. Not "looks great" (thanks), "fun" alone or "more" alone (asking for more of the content).
export const STYLE = /\b(look(?:s|ing)?\s+(?:more\s+|less\s+|a bit\s+|really\s+|very\s+)?(?:vintage|retro|classic|old[- ]fashioned|antique|rustic|modern|elegant|fancy|fun|playful|professional|minimal|festive|wintry|autumnal|tropical|nautical|floral|colou?rful|bright|cute|sleek|formal|cosy|cozy)|themes?|themed|styles?|styled|styling|restyle|redesign|(?:new|different|the|a nicer|a better) design|(?:a\s+)?(?:new|different|fresh|another) (?:look|style|vibe)|make (?:it|this) (?:look )?(?:more |a bit more |a little more |really |very )?(?:rustic|vintage|retro|classy|sleek|professional|formal|luxurious|upmarket|upscale|high[- ]end|premium|fancy|sophisticated|playful|cute|festive|wintry|wintery|autumnal|tropical|nautical|floral|elegant|beachy|summery|christmass?y|spooky|boho|cosy|cozy)|design it|colou?rs?|colou?rful|colou?red|fonts?|typefaces?|decorat\w*|aesthetic|vibes?|feel|feeling|mood|atmosphere|pretty|prettier|fancy|fancier|classier|posher|posh|glamorous|glam|chic|swish|cute|cuter|nicer|beautiful|look (?:like|more|nicer|better|prettier|fun|good|great|professional|modern|elegant|festive)|more (?:fun|festive|elegant|professional|modern|playful|colou?rful|stylish)|less (?:plain|boring|bland|dull))\b/i;
/** Whether a request asks for a look: a style, a colour by name, where something goes, or none ("plain"). */
export const asksForLook = (text) => STYLE.test(text) || SOFT.test(text) || LOUD.test(text) || DARK.test(text) || LIGHT.test(text) || MINIMAL.test(text) || FONT.test(text) || PLAIN.test(text) || PICTURES.test(text) || hasColour(colourAsks(text)) || Object.keys(layoutAsks(text)).length > 0;

// Where things go, asked of a layout (2026-11-07; the user: "Can you move the heart to the bottom", which the model
// can't do by rewriting its text): the icon (an invitation's heart, a card's picture) at the top or bottom, left out,
// or bigger or smaller.
// The title, a design's details (when and where) and its pictures too (2026-11-07: "make the title bigger" and "move
// the details to the bottom" on the 4B's flyer changed nothing), and how many columns.
const PLACES = [['headings', /\b(?:headings?|section titles?|slide titles?|titles|sub-?headings?)\b/i], ['icon', /\b(hearts?|icons?|symbols?|emblem|motif|logo|pictures?|pics?|images?|photos?|cake|star)\b/i], ['title', /\b(title|headline|main heading|masthead|nameplate|(?:the|my|our|their|his|her) (?:\w+'s )?names?|\w+'s names?)\b/i],
  ['details', /\b(details|info(?:rmation)?|the date|date and time|time and place|when and where|the time|the venue|location|address|fields|(?:phone )?number|contact|the price|the cost|the fee)\b/i]];
// Moves asked before and now: the later wins, but signature lines add up.
// (An arrangement asked anew counts on: "try a different layout" twice is two on from the first, and a later colour
// change keeps it, not a third.)
const mergeMoves = (before = {}, now = {}) => ({ ...before, ...now, ...(now.arrange === 'next' ? { arrange: `next${(Number(/^next(\d+)$/.exec(before.arrange ?? '')?.[1]) || 0) + 1}` } : {}), ...(before.small || now.small ? { small: [...new Set([...(before.small ?? []), ...(now.small ?? [])])] } : {}), ...(before.sign || now.sign ? { sign: [...new Set([...(before.sign ?? []), ...(now.sign ?? [])])] } : {}), ...(before.drop || now.drop ? { drop: [...(before.drop ?? []), ...(now.drop ?? [])] } : {}) });
// ("Letter" only as a paper: "a cover letter" was set on US Letter, 2026-11-07.)
export const PAGE_ASK = /\b(a[0-6]|us letter|letter[- ]size(?:d)?|letter paper|legal(?:[- ]size)?|square|landscape|portrait|postcard|tabloid)\b/gi;
// "Add a picture of a lemon": what the picture shows, which the page sets itself.
// (Also "change the picture to a carrot", "swap the picture for a basket of vegetables": 2026-11-07, the model's.)
export const PICTURE_OF = /\b(?:(?:picture|image|drawing|illustration|photo|icon|graphic)\s+of|(?:change|swap|replace|switch)\s+(?:the\s+)?(?:picture|image|photo|icon|drawing|graphic)\s+(?:to|for|with))\s+(?:a |an |the |some )?([a-z][a-z' -]{1,40}?)(?=\s*(?:$|[.,!?]|\b(?:on|to|at|in|and|please)\b))/i;
const COLUMNS = /\b(one|single|1|two|2|three|3)[- ]columns?\b/i;
export function layoutAsks(text) {
  const q = String(text ?? ''), out = {};
  // A page size or way round ("make it A5 landscape"), which the page sets itself.
  const page = q.match(PAGE_ASK);
  if (page) out.page = [...new Set(page.map((w) => w.toLowerCase()))].join(' ');
  // The words' size, where things line up, and a border ("make the text bigger", "centre everything", "add a border":
  // nothing changed, 2026-11-07).
  if (/\b(text|words|writing|fonts?|type|everything|it all)\b[^.]*\b(bigger|larger|smaller)\b|\b(bigger|larger|smaller)\s+(text|fonts?|type|words|writing|letters)\b|\b(text|words|writing|letters|fonts?)\s+(?:really\s+)?(huge|massive|enormous|giant|big)\b/i.test(q) && !/\b(title|headline|name)\b/i.test(q)) out.textSize = /smaller/i.test(q) ? 'small' : 'big';
  // Where a menu's prices go ("put the prices on the right": the 4B wrote its menu again, 2026-11-07).
  // What a report's pages have, asked for (2026-11-07, each went to the model): justified text, a table of contents,
  // a cover page, page numbers, a section begun on a new page, the title centred or to the left.
  if (/\bjustif(?:y|ied)\b/i.test(q)) out.justify = !/\b(?:don'?t|do not|un-?|no longer|not|stop)\s*justif/i.test(q);
  if (/\b(?:add|include|put in|insert|give it|with|need)\b[^.]*\b(?:table of contents|contents page|contents)\b/i.test(q)) out.contents = true;
  if (/\b(?:add|include|put in|insert|give it|with|need)\b[^.]*\b(?:cover page|title page|cover sheet|front page)\b/i.test(q)) out.cover = true;
  if (/\b(?:add|include|put in|insert|need|number)\b[^.]*\b(?:page|slide) numbers?\b|\bnumber (?:the|my|all the|each of the) (?:pages|slides)\b/i.test(q)) out.numbers = true;
  const nb = /\b(?:put|start|move|begin|have)\s+(?:the\s+|my\s+)?([a-z][\w' ]{1,30}?)(?:\s+section)?\s+(?:on|onto|at the top of)\s+(?:a\s+|the\s+)?(?:new|separate|its own|next|fresh)\s+page\b/i.exec(q);
  if (nb && !/^(?:it|this|everything|all|each|every)$/i.test(nb[1])) out.breakBefore = nb[1].toLowerCase();
  const ta = /\b(?:cent(?:er|re)|middle)\b[^.]{0,20}\btitle\b|\btitle\b[^.]{0,20}\b(?:cent(?:er|re)d?|in the middle)\b/i.test(q) ? 'centre' : /\btitle\b[^.]{0,20}\b(?:on the |to the )?left\b|\bleft[- ]align(?:ed)?\s+the\s+title\b/i.test(q) ? 'left' : null;
  if (ta) out.titleAlign = ta;
  // How a piece is arranged (schema.js's arrangementOf): another ("try a different layout", "change the layout",
  // "shake up the design"), the title on a side panel, a large title to the left (bold, "like a magazine"), or centred.
  if (/\b(?:different|another|new|other|alternative)\s+(?:layout|arrangement|design layout)\b|\b(?:change|switch(?: up)?|mix up|shake up|rearrange|re-arrange)\s+(?:the\s+|its\s+)?(?:layout|arrangement|design)\b|\brearrange\b/i.test(q)) out.arrange = 'next';
  else if (/\b(?:title|heading|name)s?\b[^.]{0,30}\b(?:on|down|at|in)\s+(?:a\s+|the\s+)?(?:left\s+)?(?:side|panel|sidebar)\b|\bside\s+panel\b|\b(?:colou?red\s+)?(?:panel|column|strip)\s+(?:down|on)\s+the\s+(?:left|side)\b/i.test(q)) out.arrange = 'side';
  else if (/\b(?:bold(?:er)?|editorial|magazine(?:-style)?|modern)\s+layout\b|\blike\s+a\s+magazine(?:\s+cover)?\b|\bmagazine\s+(?:cover|style)\b|\b(?:big|bigger|large|huge)\s+title\s+(?:on|at|to)\s+the\s+(?:top\s+)?left\b/i.test(q)) out.arrange = 'bold';
  else if (/\bback\s+to\s+(?:the\s+)?(?:original|first|old|previous)\s+(?:layout|design|arrangement|one)\b|\b(?:original|first)\s+layout\s+(?:back|again)\b/i.test(q)) out.arrange = 'own';
  else if (/\b(?:centred|centered|symmetrical|classic|traditional)\s+layout\b|\bback\s+to\s+(?:a\s+|the\s+)?(?:centred|centered)\b/i.test(q)) out.arrange = 'centred';
  // A section asked to stand out ("make the results section stand out", "highlight the methods section"): in a
  // tinted panel (the 4B's research poster, 2026-11-07, went to the model).
  const so = /\b(?:the\s+)?([a-z][\w' -]{1,30}?)\s+(?:section|part|box)\s+(?:really\s+|more\s+)?(?:stand\s+out|pop|more\s+(?:visible|prominent|noticeable)|highlighted|in a box)\b|\bhighlight\s+(?:the\s+)?([a-z][\w' -]{1,30}?)\s+(?:section|part)\b|\b(?:put|box)\s+(?:the\s+)?([a-z][\w' -]{1,30}?)\s+(?:section\s+)?in a box\b/i.exec(q);
  const soName = (so?.[1] ?? so?.[2] ?? so?.[3] ?? '').replace(/^(?:make|have|get|let)\s+(?:the\s+)?/i, '').trim();
  if (soName && !/^(?:the|this|that|it|each|every|whole|main|first|last|one)$/i.test(soName)) out.standOut = soName.toLowerCase();
  const pr = /\b(?:prices?|costs?)\b[^.]*?\b(?:on|to|at|down) the right\b|\bright[- ]align(?:ed)?\s+(?:the\s+)?prices?\b|\bprices?\s+right[- ]align(?:ed)?\b|\b(?:prices?|costs?)\b[^.]*\b(?:next to|beside|after|by) the (?:names?|dish(?:es)?|items?)\b/i.exec(q);
  if (pr) out.prices = /right/i.test(pr[0]) ? 'right' : 'beside';
  if (!pr && /\b(left[- ]align(?:ed)?|align(?:ed)?\s+(?:it\s+|everything\s+|the text\s+)?(?:to the\s+)?left|on the left)\b/i.test(q)) out.align = 'left';
  else if (/\b(cent(?:er|re)(?:d)?\s+(?:it|everything|the text|all)|(?:everything|it all|the text|all of it)\s+(?:is\s+)?cent(?:er|re)d?|(?:align|put)\s+(?:it\s+|everything\s+)?(?:in the\s+)?(?:cent(?:er|re)|middle))\b/i.test(q)) out.align = 'centre';
  // (A border's weight: "make the border thicker" went to the model, 2026-11-07.)
  const weight = /\b(thick(?:er)?|heavier|bold(?:er)?|wider|stronger)\b[^.]*\b(border|frame)\b|\b(border|frame)\b[^.]*\b(thick(?:er)?|heavier|bolder|wider|stronger)\b/i.test(q) ? 'thick' : /\b(thin(?:ner)?|lighter|finer|subtler)\b[^.]*\b(border|frame)\b|\b(border|frame)\b[^.]*\b(thin(?:ner)?|lighter|finer|subtler)\b/i.test(q) ? 'thin' : null;
  if (weight) out.frame = weight;
  else if (/\b(remove|no|without|drop|lose|get rid of)\b[^.]*\b(border|frame)\b/i.test(q)) out.frame = 'none';
  else if (!weight && /\b(add|put|give it|with|draw)\b[^.]*\b(border|frame)\b/i.test(q) && !hasColour(colourAsks(q))) out.frame = 'add';
  // A seal on a certificate ("add a gold seal": the model's, 2026-11-07): an emblem, in the colour said.
  if (/\b(?:add|put|include|give it|with)\b[^.]*\b(?:seal|rosette|medal(?:lion)?|stamp|emblem)\b/i.test(q) && !/\b(remove|no|without|drop)\b/i.test(q)) out.picture = 'seal';
  // A section, or all of it, as a checklist ("make the ingredients a checklist": the 4B sent it back unchanged).
  const boxes = /\b(?:make|turn|change|put)\s+(?:(?:the|my)\s+([a-z][a-z ]{1,30}?)|(it|everything))\s+(?:into\s+)?(?:a\s+)?(?:check ?list|tick ?boxes|tick ?list|to-?do list)\b/i.exec(q);
  if (boxes) out.checklist = boxes[2] ? '*' : boxes[1].trim();
  // A picture behind everything ("put a picture of mountains in the background"), or none.
  const behind = /\b(?:picture|photo|image|illustration)\s+of\s+(?:a |an |the |some )?([a-z][a-z' -]{1,40}?)\s+(?:in|as|for)\s+the\s+background\b|\bbackground\s+(?:of|with|showing)\s+(?:a |an )?(?:picture|photo|image)?\s*(?:of\s+)?(?:a |an |the |some )?([a-z][a-z' -]{1,40}?)(?=\s*(?:$|[.,!?]))/i.exec(q);
  if (behind && !/\b(remove|delete|drop|no|without)\b/i.test(q)) out.backdrop = (behind[1] ?? behind[2]).trim();
  else if (/\b(remove|delete|drop|no|without|plain)\b[^.]*\b(background (?:picture|photo|image)|picture behind)\b/i.test(q)) out.backdrop = 'none';
  // An item put at a place in a list ("add an interval after the third performance": the 4B appended a jumble).
  const ORD = { first: 1, second: 2, third: 3, fourth: 4, fifth: 5, sixth: 6, seventh: 7, eighth: 8, ninth: 9, tenth: 10, last: -1 };
  const ins = /\b(?:add|insert|put)\s+(?:an?\s+|the\s+)?([a-z][\w' -]{1,40}?)\s+(after|before)\s+(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d{1,2})(?:st|nd|rd|th)?\s*(?:one|item|performance|act|song|piece|talk|session|point|step|speaker|course|stop|day)?\b/i.exec(q);
  // (A slide, page or section isn't an item: it is written by the model.)
  if (ins && !/^(?:new\s+)?(?:slides?|pages?|sections?|chapters?|paragraphs?)\b/i.test(ins[1])) out.insert = { text: ins[1].trim(), where: ins[2].toLowerCase(), at: ORD[ins[3].toLowerCase()] ?? Number(ins[3]) };
  // After or before an item named ("add the national anthem after the welcome").
  const near = !ins && /\b(?:add|insert|put)\s+(?:an?\s+|the\s+)?([a-z][\w' -]{1,40}?)\s+(after|before)\s+(?:the\s+|our\s+)?([a-z][\w' -]{2,40}?)\s*[.!]?\s*$/i.exec(q);
  if (near && !/^(?:new\s+)?(?:slides?|pages?|sections?|chapters?|paragraphs?)\b/i.test(near[1]) && !/\b(slides?|sections?|pages?|paragraphs?|title|heading)\b/i.test(near[3])) out.insert = { text: near[1].trim(), where: near[2].toLowerCase(), at: near[3].trim() };
  // A slide or section taken out ("remove the last slide", "delete slide 3"), and a new title ("change the title to
  // Why We Love Reading"): exact edits the page makes itself.
  const ORD2 = { first: 1, second: 2, third: 3, fourth: 4, fifth: 5, sixth: 6, seventh: 7, eighth: 8, last: -1, final: -1 };
  const cut = /\b(?:remove|delete|drop|take out|get rid of)\s+(?:the\s+)?(?:(first|second|third|fourth|fifth|sixth|seventh|eighth|last|final)\s+(slide|section|page)|(slide|section)\s+(\d{1,2}))\b/i.exec(q);
  if (cut) out.drop = [{ what: (cut[2] ?? cut[3]).toLowerCase(), at: cut[1] ? ORD2[cut[1].toLowerCase()] : Number(cut[4]) }];
  // Two or more at once ("remove slides 5 and 6", "delete slides 2-3"): the later first, so the numbers hold.
  const cuts = /\b(?:remove|delete|drop|take out|get rid of)\s+(?:the\s+)?(slides|sections|pages)\s+(\d{1,2})\s*(?:,\s*\d{1,2}\s*)*(?:and|&|-|–|to)\s*(\d{1,2})\b/i.exec(q);
  if (cuts) {
    const nums = [...cuts[0].matchAll(/\d{1,2}/g)].map((m) => Number(m[0]));
    const all = /-|–|\bto\b/.test(cuts[0]) ? Array.from({ length: Math.max(0, nums.at(-1) - nums[0] + 1) }, (_, k) => nums[0] + k) : nums;
    out.drop = [...new Set(all)].sort((a, b) => b - a).map((at) => ({ what: cuts[1].toLowerCase().replace(/s$/, ''), at }));
  }
  // A slide's or section's title changed ("change slide 2 title to Why it matters", "rename section 3 to Costs").
  const retitleOne = /\b(?:change|rename|retitle|call)\s+(?:the\s+)?(?:(?:title|heading)\s+(?:of|on)\s+)?(slide|section)\s+(\d{1,2})(?:'s)?\s*(?:title|heading)?\s+(?:to|as)\s+["“']?(.{2,80}?)["”']?\s*[.!]?\s*$/i.exec(q);
  if (retitleOne) out.drop = [...(out.drop ?? []), { op: 'retitle', what: retitleOne[1].toLowerCase(), at: Number(retitleOne[2]), to: retitleOne[3].trim() }];
  // Two slides or sections swapped ("swap slides 2 and 3", "swap the second and third slides"): in the same list as
  // those taken out, so they apply in the order asked.
  const NTH = '(\\d{1,2}|first|second|third|fourth|fifth|sixth|seventh|eighth|last|final)';
  const swap = new RegExp(`\\b(?:swap|switch|exchange)\\s+(?:the\\s+)?(?:(slides?|sections?|pages?)\\s+${NTH}\\s+(?:and|with)\\s+(?:slide\\s+|section\\s+|page\\s+)?${NTH}|${NTH}\\s+and\\s+(?:the\\s+)?${NTH}\\s+(slides?|sections?|pages?))\\b`, 'i').exec(q);
  if (swap) {
    const n = (w) => (/^\d+$/.test(w) ? Number(w) : ORD2[w.toLowerCase()]);
    out.drop = [...(out.drop ?? []), { op: 'swap', what: (swap[1] ?? swap[6]).toLowerCase().replace(/s$/, ''), at: n(swap[2] ?? swap[4]), with: n(swap[3] ?? swap[5]) }];
  }
  // A slide or section moved ("move slide 4 to the end", "move the last slide to the start"): in the same list.
  const mv = new RegExp(`\\bmove\\s+(?:the\\s+)?(?:(slide|section|page)\\s+(\\d{1,2})|(first|second|third|fourth|fifth|sixth|seventh|eighth|last|final)\\s+(slide|section|page))\\s+to\\s+(?:the\\s+)?(end|start|beginning|front|top|bottom)\\b`, 'i').exec(q);
  if (mv) out.drop = [...(out.drop ?? []), { op: 'move', what: (mv[1] ?? mv[4]).toLowerCase(), at: mv[2] ? Number(mv[2]) : ORD2[mv[3].toLowerCase()], to: /^(end|bottom)$/i.test(mv[5]) ? 'end' : 'start' }];
  // A section named, moved or taken out ("put education first", "move the skills section to the top", "remove the
  // references section": the model's, 2026-11-07).
  const PLACE_WORDS = /^(?:details?|date|time|venue|address|info(?:rmation)?|title|heading|name|picture|photo|image|icon|logo|heart|it|this|everything|text|price|phone(?: number)?|contact)$/i;
  const named = !mv && /\b(?:put|move)\s+(?:the\s+|my\s+)?([a-z][\w &-]{2,30}?)(?:\s+section)?\s+(first|last|(?:(?:to|at)\s+)(?:the\s+)?(?:top|start|beginning|front|end|bottom))\b/i.exec(q);
  // ("Put a unicorn picture at the top": a picture of it, where pictures go, not a section, 2026-11-07.)
  const pictured = named && /^(?:an?\s+|the\s+|some\s+)?([a-z][a-z' -]{1,30}?)\s+(?:picture|image|photo|drawing|illustration|graphic|icon)$/i.exec(named[1].trim());
  if (pictured && !PICTURE_OF.test(q)) out.picture = pictured[1].trim().toLowerCase();
  if (named && !pictured && !PLACE_WORDS.test(named[1].trim())) out.drop = [...(out.drop ?? []), { op: 'move', what: 'section', at: named[1].trim(), to: /last|end|bottom/i.test(named[2]) ? 'end' : 'start' }];
  const gone = !cut && /\b(?:remove|delete|drop|take out|get rid of|lose)\s+(?:the\s+|my\s+)?([a-z][\w &-]{2,30}?)\s+section\b/i.exec(q);
  if (gone) out.drop = [...(out.drop ?? []), { what: 'section', at: gone[1].trim() }];
  // Headings numbered ("number the headings", 2026-11-07: answered in the chat), or not.
  if (/\bnumber(?:ed)?\s+(?:the\s+|all\s+the\s+|my\s+)?(?:headings?|sections?)\b|\b(?:headings?|sections?)\s+numbered\b/i.test(q)) out.numbered = !/\b(?:un-?number|remove the numbers|no numbers|without numbers)\b/i.test(q);
  // Line spacing ("make it double spaced": an essay's).
  const spacing = /\b(double|single|1\.5|one and a half)[- ]?(?:line[- ])?spac(?:ed|ing)\b/i.exec(q);
  if (spacing) out.spacing = /double/i.test(spacing[1]) ? 'double' : /single/i.test(spacing[1]) ? 'single' : 'onehalf';
  const retitle = /\b(?:change|rename|make)\s+(?:the\s+)?(?:main\s+)?title\s+(?:to|into)\s+["“']?(.{2,80}?)["”']?\s*[.!]?\s*$/i.exec(q);
  if (retitle) out.title = retitle[1].trim();
  // "Make it fit on one page": kept to that many pages by the page.
  const fitAsk = /\b(?:fit|keep|get)\s+(?:it|this|everything|it all)?\s*(?:on|onto|to|in|into|within)\s+(one|1|a single|two|2|three|3)\s+pages?\b|\b(one|1|two|2)[- ]pager?\b/i.exec(q);
  if (fitAsk) out.fit = { one: 1, '1': 1, 'a single': 1, two: 2, '2': 2, three: 3, '3': 3 }[(fitAsk[1] ?? fitAsk[2]).toLowerCase()];
  // A signature line for someone ("add a signature line for the instructor, Dana Wu": the 4B sent it back unchanged).
  const sig = /\b(?:add|put|include)\s+(?:a\s+|another\s+)?signature(?:\s+line)?s?\s+for\s+(?:the\s+|our\s+|my\s+)?(?:([a-z][\w ]{1,30}?),?\s+)?((?:(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+)?[A-Z][\w'.-]+(?:\s+[A-Z][\w'.-]+)*)/.exec(q);
  if (sig) out.sign = [`${sig[2].trim()}${sig[1] ? `, ${sig[1].trim()[0].toUpperCase()}${sig[1].trim().slice(1)}` : ''}`];
  // ("Add the coach's signature line, Coach Dana Wu", 2026-11-07: went to the model.)
  const sig2 = !sig && /\b(?:add|put|include)\s+(?:a\s+|the\s+|another\s+)?([a-z]+)'s\s+signature(?:\s+line)?s?\s*(?:[,:–—-]|for)?\s*((?:(?:Dr|Mr|Mrs|Ms|Miss|Prof|Coach|Captain|Principal)\.?\s+)?[A-Z][\w'.-]+(?:\s+[A-Z][\w'.-]+)*)/.exec(q);
  if (sig2) {
    const role = sig2[1][0].toUpperCase() + sig2[1].slice(1), name = sig2[2].trim().replace(new RegExp(`^${role}\\s+`, 'i'), '');
    out.sign = [`${name}, ${role}`];
  }
  // A line for someone named only by their role ("add a signature line for the instructor", "add the coach's
  // signature": the 4B's certificate, 2026-11-07, went to the model): the role under the line.
  const sig3 = !out.sign && /\b(?:add|put|include)\s+(?:a\s+|an\s+|the\s+|another\s+)?(?:([a-z]+)'s\s+signature(?:\s+line)?|(?:signature(?:\s+line)?s?|(?:a\s+)?line\s+to\s+sign)\s+for\s+(?:the\s+|our\s+|my\s+|an?\s+)?([a-z][a-z ]{1,30}?))\s*[.!]?\s*$/i.exec(q);
  if (sig3) { const role = (sig3[1] ?? sig3[2]).trim(); out.sign = [role[0].toUpperCase() + role.slice(1)]; }
  const pic = !out.backdrop && PICTURE_OF.exec(q);
  // ("A photo of us": people, the page can't draw them as they are.)
  if (pic && !/\b(remove|delete|drop|no|without)\b/i.test(q)) out.picture = /^(?:us|me|my family|the family|the couple|the kids|my kids|the team|our team|them)$/i.test(pic[1].trim()) ? 'people' : pic[1].trim();
  // Words added "in small text" ("add No early birds please at the bottom in small text": the 4B added them at the
  // usual size, 2026-11-07): those words set small wherever they are.
  const fine = /\b(?:add|put|include|write)\s+["“']?(.{3,80}?)["”']?\s+(?:(?:at|to|on)\s+the\s+(?:bottom|top|end|foot|back)\s+)?in\s+(?:small|tiny|smaller|fine|little)\s+(?:text|print|letters|font|writing|type)\b/i.exec(q);
  if (fine) out.small = [fine[1].trim()];
  // The words too small or hard to read ("everything is too small", "make the writing easier to read": chat, 2026-11-07).
  if (/\b(?:text|writing|words|font|everything|it(?:'s| is)?)\s+(?:is\s+|are\s+)?(?:too|way too|a bit)\s+(?:small|tiny)\b|\b(?:hard|difficult)\s+to\s+read\b|\beasier\s+to\s+read\b|\bcan['’]?t\s+read\b/i.test(q)) out.textSize = 'big';
  // The title on one line, or too long or big ("can the title be on one line"): smaller.
  if (/\btitle\b[^.]{0,20}\b(?:on|in|onto|fit (?:on|in))\s+(?:one|a single)\s+line\b|\btitle\b[^.]{0,12}\btoo\s+(?:long|big|large)\b/i.test(q)) out.titleSize = 'small';
  // (On one line, said so: sized to fit the width on one, schema.js.)
  if (/\btitle\b[^.]{0,20}\b(?:on|in|onto|fit (?:on|in))\s+(?:one|a single)\s+line\b/i.test(q)) out.titleLine = 1;
  // The whole piece smaller or bigger ("make it smaller" on a card: a size down, A5 to A6).
  const whole = /^\s*(?:can you\s+|please\s+)?make\s+(?:it|this|the (?:card|invitation|invite|poster|flyer|sign|ticket|page|design|certificate))\s+(?:a bit |a little |much |a size )?(smaller|bigger|larger)\s*(?:please)?[.!]?\s*$/i.exec(q);
  if (whole) out.pageStep = /smaller/i.test(whole[1]) ? -1 : 1;
  // ("Make the text darker": the words in near black.)
  if (/\b(?:text|words|writing|font)\s+(?:a bit\s+|much\s+)?darker\b|\bdarker\s+(?:text|words|writing|font)\b/i.test(q)) out.inkDark = true;
  // A detail made to stand out ("make the price stand out more": the 4B sent it back unchanged, 2026-11-07).
  const STRESSED = 'price|cost|fee|date|time|phone(?:\\s+number)?|number|address|venue|place|location|email|website|reward|deadline|discount|offer';
  const stress = new RegExp(`\\b(?:make|have|let|get)\\s+(?:the\\s+|our\\s+|my\\s+)?(?:[a-z]+\\s+)?(${STRESSED})s?\\s+(?:really\\s+|much\\s+)?(?:stand\\s+out|pop|more\\s+(?:visible|prominent|noticeable|obvious|eye-?catching)|easier\\s+to\\s+see|bolder|clearer|eye-?catching)`, 'i').exec(q)
    ?? new RegExp(`\\b(?:highlight|emphasi[sz]e)\\s+(?:the\\s+)?(${STRESSED})\\b`, 'i').exec(q)
    ?? new RegExp(`\\b(?:put|make|set)\\s+(?:the\\s+|our\\s+|my\\s+)?(?:[a-z]+\\s+)?(${STRESSED})s?\\s+(?:in\\s+)?bold\\b`, 'i').exec(q);
  if (stress) out.stress = stress[1].toLowerCase().replace(/\s+number$/, '');
  // ("Make the prices bigger" on a menu: the prices larger, as standing out does; it went to the model, 2026-11-07.)
  else if (/\b(?:the\s+)?prices\b[^.]{0,20}\b(?:bigger|larger|enlarged?|more visible)\b|\b(?:bigger|larger)\s+prices\b/i.test(q)) out.stress = 'price';
  // ("Make the details stand out": the details bigger.)
  if (!stress && /\b(?:details|info(?:rmation)?|when and where|date and time)\s+(?:really\s+)?(?:stand\s+out|pop|more\s+(?:visible|prominent|noticeable))/i.test(q)) out.detailsSize = 'big';
  // Capitals for the title or the headings ("make the title all caps": the model's, 2026-11-07).
  if (/\b(?:all[- ]caps|in caps|capitals|upper ?case|capitali[sz]ed?)\b/i.test(q)) out.caps = /\bheadings?\b/i.test(q) ? 'headings' : /\b(?:title|name|headline)\b/i.test(q) ? 'title' : 'title';
  else if (/\b(?:lower ?case|no caps|not (?:in )?(?:all )?caps|normal case|sentence case)\b/i.test(q)) out.caps = 'none';
  // A subtitle taken out ("remove the subtitle").
  if (/\b(?:remove|delete|drop|get rid of|take out|lose|hide)\s+(?:the\s+)?(?:subtitle|tagline|sub-?title|line under the title)\b/i.test(q)) out.subtitle = 'none';
  // A tri-fold asked for ("make it a tri-fold", "fold it in three"): three panels across a landscape page.
  if (/\btri-?fold\b|\bfold(?:ed)? (?:it )?(?:in|into) (?:three|3)\b/i.test(q)) { out.columns = 3; out.page = 'a4 landscape'; }
  const cols = COLUMNS.exec(q);
  if (cols) out.columns = { one: 1, single: 1, two: 2, three: 3 }[cols[1].toLowerCase()] ?? Number(cols[1]);
  // ("Put the date under the title": the title is where it goes, not what moves; the title went to the bottom, 2026-11-07.)
  const under = /\b(?:under|below|beneath|after|beside|next to)\s+(?:the\s+|my\s+|our\s+)?(?:title|heading|headline|name)\b/i;
  for (const [part, re] of PLACES) {
    if (!re.test(q)) continue;
    if (under.test(q)) {
      if (part === 'title' && !re.test(q.replace(under, ' '))) continue;
      if (part !== 'title' && /\b(move|put|place|bring|show|add)\b/i.test(q) && !/\b(remove|delete|drop|hide|bigger|larger|smaller)\b/i.test(q)) { out[part] = 'top'; continue; }
    }
    // (Only the details as a whole: "remove the date" is that line, the model's, not every detail, 2026-11-07.)
    if (/\b(remove|delete|drop|hide|get rid of|take (?:out|away)|without|no)\b/i.test(q)) { if (part !== 'details' || /\b(details|info(?:rmation)?|fields)\b/i.test(q)) out[part] = 'none'; }
    else if (/\b(bottom|foot|end|below|under(?:neath)?|lower)\b/i.test(q)) out[part] = 'bottom';
    else if (/\b(top|above|start|head|upper|back)\b/i.test(q) && /\b(move|put|place|bring|show|add)\b/i.test(q)) out[part] = 'top';
    if (/\b(bigger|larger|enlarge|big|huge)\b/i.test(q)) out[`${part}Size`] = 'big';
    else if (/\b(smaller|shrink|small|tiny|subtle)\b/i.test(q)) out[`${part}Size`] = 'small';
    // (Said of a name, not the title: a certificate's recipient, schema.js.)
    if (part === 'title' && out.titleSize && /\bnames?\b/i.test(q) && !/\b(title|headline|heading)\b/i.test(q)) out.byName = true;
  }
  return out;
}
/** Whether a detail (its key and value) is the one asked to stand out (`stress` from layoutAsks). */
export function stressed(stress, key, value = '') {
  if (!stress) return false;
  const k = String(key ?? ''), v = String(value ?? '');
  const by = { price: /price|cost|fee|entry|tickets?|admission/i, cost: 0, fee: 0, date: /date|when|day/i, time: /time|when|hours/i, phone: /phone|call|mobile|tel|contact/i, number: 0, address: /address|where|venue|place|location/i, venue: 0, place: 0, location: 0, email: /e-?mail|contact/i, website: /web|site|url|online/i, reward: /reward/i, deadline: /deadline|rsvp|closing|by\b/i, discount: /discount|offer|deal|sale|off\b/i, offer: 0 };
  const alias = { cost: 'price', fee: 'price', number: 'phone', venue: 'address', place: 'address', location: 'address', offer: 'discount' };
  const re = by[alias[stress] ?? stress];
  if (re && re.test(k)) return true;
  if ((alias[stress] ?? stress) === 'price' && !k && /[$£€]\s?\d|\bfree\b/i.test(v)) return true;
  return false;
}
// Asks for pictures, or for none (pictures.js: an icon by each section, the banner's picture).
const PICTURES = /\b(pictures?|images?|icons?|illustrations?|illustrated|drawings?|graphics|clip ?art|visuals?)\b/i;
const NO_PICTURES = /\b(?:no|without|remove|drop|lose|fewer|less)\b(?:\s+\w+){0,2}\s+(?:pictures?|images?|icons?|illustrations?|drawings?|graphics|clip ?art|visuals?)\b/i;
// Asks for no look.
// ("Too plain" asks for the opposite: LOUD.)
const PLAIN = /\b((?<!(?:too|so|very|bit|quite|rather|less|not|really)\s)plain(?![- ]?(?:looking|boring))|no theme|printer[- ]friendly|print[- ]friendly|(?:to )?save (?:on )?ink|ink[- ]saving|without (?:the |a |any )?(?:theme|style|colou?rs?)|remove the (?:theme|style|colou?rs?)|black and white|monochrome|default (?:look|style))\b/i;
// Words that ask for a look, beside the subject that names one.
const NAMES_LOOK = /\b(theme[sd]?|look(?:s|ing)?|retro|old[- ]fashioned|antique|fancy|fancier|classier|posh|posher|swish|chic|refined|glamorous|glam|styles?|styled|feel|vibe|aesthetic|colou?rful|vibrant|bright|playful|fun|modern|elegant|outdoorsy|rustic|festive|wintery|wintry|snowy|autumnal|art ?deco|vintage|sophisticated|classy|playful|tropical|nautical|floral|beachy|summery|christmass?y|spooky|boho|cosy|cozy|upmarket|upscale|luxurious|professional|formal)\b/i;
// Asks for less of it ("make it more minimal"): the same look, without its pictures and ornaments (it turned an
// elegant wedding invitation into the modern look's blue banner, 2026-11-07).
// Calmer colours ("make it calmer looking": the 4B wrote "look: calm, serene, soft", laid out in the default look's
// navy, 2026-11-07): the same look, its colours muted and lighter (`soft`), until something bolder is asked.
const SOFT = /\b(tone (?:it|this|things|the colou?rs?) down|(?:too|so) (?:much|loud|busy|bright|colou?rful|garish|intense|overwhelming)|overwhelming|water ?colou?rs?|calm(?:er|ing)?|serene|peaceful|relax(?:ed|ing)|soothing|tranquil|muted|pastels?|softer|toned?[- ]down|less (?:loud|bright|busy|intense|garish|harsh|bold))\b/i;
const LOUD = /\b(bolder|brighter|vibrant|vivid|louder|punchier|more (?:colou?rful|bold|bright|striking|vibrant|eye-?catching|exciting|lively|fun)|eye-?catching|pop(?:s|py)?(?: more| out)?|jazz(?:ed)? (?:it |this )?up|liven (?:it |this )?up|spice (?:it |this )?up|(?:too|so|very|a bit|quite|rather) (?:plain|boring|bland|dull|flat)|boring|bland)\b/i;
const MINIMAL = /\b(minimal(?:ist)?|simpler|cleaner|less busy|less cluttered|understated|subtle|pared[- ]back|stripped[- ]back|declutter)\b/i;
// Asks for a dark version of the look, or a light one again ("use a dark theme": nothing changed, 2026-11-07).
// (Not a shade: "put the title slide in dark blue" made the deck dark, 2026-11-07.)
const NOT_SHADE = '(?![- ]?(?:blue|green|red|gr[ae]y|purple|pink|brown|orange|teal|navy|gold|yellow|olive|turquoise|cyan|magenta|violet|maroon|burgundy|slate|charcoal|indigo|crimson|cream|beige|tan|aqua|mint|sage|lavender|lilac|plum|wine|emerald|forest|coral)\\b)';
const DARK = new RegExp(String.raw`\b(dark|night|black)[- ](theme|mode|look|style|background|version|design|colou?rs?)\b|\bin dark\b` + NOT_SHADE + String.raw`|\bmake it dark(er)?\b` + NOT_SHADE + String.raw`|\bbackground (?:to |in |go |be )?(?:dark|black)\b|\b(?:chalk|black)board\b`, 'i');
const LIGHT = /\b(light|white|bright)[- ](theme|mode|look|style|background|version|design)\b/i;
// ("Change the font to something fancier", 2026-11-07: the model's; a fancier or more elegant face is the serif.)
const FONT = /\b(sans[- ]?serif|sans|serif|serifs|monospace|mono|typewriter|courier|times|georgia|helvetica|arial|(?:fancier|fancy|elegant|classy|classic|decorative|formal|script|cursive|handwritten)\s+(?:font|typeface|lettering|writing)|(?:font|typeface|lettering|writing|text)\s+(?:to\s+|be\s+|look\s+)?(?:something\s+)?(?:fancier|more elegant|more formal|more classic|classier|cursive|script|handwritten|fancy))\b/i;
export const FONT_ASK = FONT;
// Asks for another look than the one it has, naming none.
const OTHER = /\b(different|another|new|other)\b/i;

// What a document is about, as a look: the one whose words come most often (ties: the first here).
const TOPICS = [
  ['festive', /\b(christmass?y|christmas|xmas|festive|santa|hanukkah|snowman|new year'?s?)\b/gi],
  // Winter without Christmas (2026-11-07; the user's school camp "is in winter so can you give it a more snowy feel"
  // got the festive look's red).
  ['winter', /\b(winter|wint(?:e)?ry|snow(?:y|ing|fall)?|ski(?:ing|s)?|icy|frost(?:y)?|frozen|arctic|alpine)\b/gi],
  // (Pumpkin soup is food: "pumpkin" an autumn word only as a patch or carving, a specials board was autumn, 2026-11-07.)
  ['autumn', /\b(autumn(?:al)?|fall|halloween|spooky|harvest|thanksgiving|pumpkin (?:patch|carving|spice)|cosy|cozy)\b/gi],
  ['artdeco', /\b(art deco|deco|1920s|twenties|roaring (?:20s|twenties)|gatsby|jazz age|speakeasy|flapper)\b/gi],
  ['elegant', /\b(weddings?|bridal|invitations?|elegant|formal|gala|anniversary|luxur(?:y|ious)|upmarket|upscale|high[- ]end|premium|class(?:y|ic)|vintage|retro|old[- ]fashioned|antique|sophisticated|black tie|fancy|fancier|classier|posh|posher|swish|chic|refined|glamorous|glam)\b/gi],
  ['outdoors', /\b(camp(?:ing|site|sites|fire|er|ers)?|hik(?:e|es|ing|er|ers)|trails?|trek(?:king)?|backpack(?:ing)?|forest|woods|woodland|outdoors?|nature|wilderness|adventures?|mountains?|scouts?|cabin|rustic|fishing|national park|lodge)\b/gi],
  ['ocean', /\b(beach(?:es|y)?|summery|ocean|sea|seaside|coast(?:al)?|surf(?:ing)?|sail(?:ing)?|boat(?:ing)?|cruise|islands?|tropical|nautical|lake|swim(?:ming)?|diving|snorkell?ing|marine)\b/gi],
  ['kitchen', /\b(recipes?|cook(?:ing|book)?|kitchen|bak(?:e|ing|ery)|caf[eé]|restaurant|menu|food|meals?|dinner|lunch|breakfast|brunch|bbq|barbecue|coffee|grocer(?:y|ies)|picnic)\b/gi],
  ['garden', /\b(garden(?:ing)?|flowers?|floral|spring|plants?|botanical|blooms?|blossoms?)\b/gi],
  ['party', /\b(birthday|part(?:y|ies)|celebrat(?:e|ion)|fiesta|carnival|kids?|children|playful|colou?rful|bright|fun|confetti|baby shower)\b/gi],
  ['modern', /\b(business|corporate|professional|modern|sleek|tech|startup|office)\b/gi],
];
/** The look a text's words are about (camping: outdoors; beach: ocean), or null. */
export const topicLook = (text) => topicOf(text);
// The looks of an occasion or an era, and the words beyond their topic's that also call for one ("closed for the
// holidays": festive; a jazz night: art deco).
const OCCASION = { festive: /\b(holidays|seasonal|season'?s greetings|carols?|advent|nativity|merry|yule(?:tide)?)\b/i, artdeco: /\b(jazz|cocktails?|swing|glamou?r(?:ous)?|gala|casino|great gatsby)\b/i, winter: /$^/, autumn: /$^/ };
/** Whether a look of an occasion or era (festive, art deco, winter, autumn) is called for by a request's words; any
 *  other look is. The 4B chose Christmas for a science-fair certificate, a unicorn birthday and a charity fun run, and
 *  art deco for a primary school's reading assembly (2026-11-07). */
export function lookSuits(look, text) {
  const name = lookName(look);
  return !(name in OCCASION) || lookCalledFor(name, text);
}
// (A look's first word: "artdeco (1920s, galas, jazz)", the 4B's, copying the note's description.)
const lookName = (look) => (/[a-z]+(?:[ -]deco)?/.exec(String(look ?? '').toLowerCase())?.[0] ?? '').replace(/[ -]/g, '');
/** Whether a text's words call for a look: its topic's words, an occasion's, or its name. */
export function lookCalledFor(look, text) {
  const name = lookName(look), t = String(text ?? '');
  const topic = TOPICS.find(([n]) => n === name)?.[1];
  return !!((topic && new RegExp(topic.source, 'i').test(t)) || OCCASION[name]?.test(t) || new RegExp(`\\b${name}\\b`, 'i').test(t.replace(/art deco/gi, 'artdeco')));
}
/** The look a document gets where its model chose one (`look`) the request (`text`) doesn't call for: an occasion's
 *  or era's (festive, art deco…) gives way to `fallback`; a subject's (garden, ocean, outdoors, kitchen) to the look
 *  the request's own words are about, where they are about one (the 4B's "garden (spring, flowers)" for a dinosaur
 *  birthday, 2026-11-07: a party); otherwise the model's stands. */
export function lookFor(look, text, fallback = 'modern') {
  const name = lookName(look);
  if (name in OCCASION) return lookCalledFor(name, text) ? look : fallback;
  if (['garden', 'ocean', 'outdoors', 'kitchen'].includes(name) && !lookCalledFor(name, text)) {
    // (Words for how it should look aren't what it is about: "make it more colourful" made a science poster a party's.)
    const own = topicOf(String(text ?? '').replace(/\b(?:more\s+|very\s+|really\s+|a bit\s+)?(?:colou?rful|bright(?:er)?|fun(?:ner)?|playful|vibrant)\b/gi, ' '));
    if (own && own !== name) return own;
  }
  return look;
}
// A describing word that is part of a name ("Bright Studio", "Fun Factory", "Modern Dental"): not the subject.
const NAMED_WORD = /\b(?:Bright|Fun|Playful|Colou?rful|Modern|Classic|Vintage|Retro|Fancy|Sleek|Cosy|Cozy|Rustic|Elegant|Formal|Professional|Luxury|Sophisticated)(?=\s+[A-Z][a-z])|(?<=\b[A-Z][a-z]+\s+)(?:Bright|Fun|Playful|Colou?rful|Modern|Classic|Vintage|Retro|Fancy|Sleek|Cosy|Cozy|Rustic|Elegant|Formal|Professional|Luxury|Sophisticated)\b/g;
const topicOf = (text) => {
  let best = null, most = 0;
  text = String(text ?? '').replace(NAMED_WORD, ' ');
  for (const [name, re] of TOPICS) {
    const n = (String(text ?? '').match(re) ?? []).length;
    if (n > most) [best, most] = [name, n];
  }
  return best;
};

// Colours asked for by name or as hex ("make it blue", "green and orange", "#2a9d8f"), each with "light", "pale",
// "dark" or "deep" before it if said, and the part of the look it is for when one is named in the same phrase ("make
// the mountains purple", "purple mountains with an orange sun", "headings in navy"; 2026-11-06, the user: "so if i say
// make the mountains purple it couldnt do that?": it turned the whole look purple).
const COLOURS = {
  red: 'C0392B', crimson: 'B0172F', scarlet: 'D1361F', maroon: '7A1F2B', burgundy: '7D1D3F', orange: 'E07B24', amber: 'E0A21B',
  yellow: 'E8C31E', mustard: 'C99A16', gold: 'C9A227', beige: 'E4D5B7', brown: '6D4C41', green: '2E8B3E', emerald: '1E9E6A',
  lime: '8CC63F', teal: '167D7F', turquoise: '2BB3B1', aqua: '3CC7D3', cyan: '1FB6D6', blue: '1F5FAD', 'sky blue': '6EB5E6',
  'baby blue': 'A8D1F0', 'royal blue': '2347B3', cobalt: '1F4FB8', azure: '2F80ED', navy: '1F3A5F', 'navy blue': '1F3A5F',
  'midnight blue': '1B2647', indigo: '3F3D99', periwinkle: '8C93E0', purple: '6A3DA8', violet: '7D4CC2', lavender: 'B9A6E0',
  lilac: 'C8A2D8', mauve: 'B07AA1', magenta: 'C2338F', fuchsia: 'D63AAF', pink: 'E0609A', 'hot pink': 'EB3F8B',
  'baby pink': 'F4C2D2', 'electric teal': '00C9C3', 'electric blue': '2F6BFF', 'neon green': '39E07A', 'forest green': '2F5D3A', 'sea green': '2E8B57', 'burnt orange': 'C5561B',
  // (Two-word names read as one: "sage green and cream" was sage, then green, the cream lost, 2026-11-07.)
  'sage green': '9CAF88', 'mint green': '9ED9B5', 'olive green': '6B7A3A', 'emerald green': '1E9E6A', 'lime green': '8CC63F',
  'bottle green': '1F5132', 'dusty pink': 'D8A1A8', 'dusty rose': 'C98B95', 'blush pink': 'EBB3BE', 'powder blue': 'B6D0E2',
  'duck egg blue': 'C5DFDA', 'teal blue': '1E6F86', 'rose gold': 'B76E79', 'off white': 'F7F3EA', 'off-white': 'F7F3EA',
  terracotta: 'C8643B', champagne: 'F1E2C3', 'mustard yellow': 'C99A16', 'cobalt blue': '1F4FB8', 'royal purple': '5B2A86', black: '1A1A1A',
  charcoal: '36393D', grey: '7A8288', gray: '7A8288', white: 'FFFFFF',
  // Also things: colours only for a named part or after "make it", "in", "colour"… ("a menu for my coffee shop" isn't brown).
  coffee: '6F4E37', chocolate: '5A3622', caramel: 'B5793B', rust: 'B5652B', cream: 'F5EBD0', ivory: 'FBF6E9', tan: 'C9A77C',
  khaki: 'BDB27A', olive: '6B7A3A', mint: '9ED9B5', sage: '9CAF88', jade: '2E8B6E', coral: 'F2735C', salmon: 'EE8E73',
  peach: 'F2A97E', apricot: 'F4B183', lemon: 'F2DE4B', cherry: 'B3152B', wine: '72243A', plum: '7D3C6B', rose: 'D45B78',
  blush: 'EBB3BE', silver: 'B8BEC4', slate: '5B6770',
};
const THINGS = new Set(['coffee', 'chocolate', 'caramel', 'rust', 'cream', 'ivory', 'tan', 'khaki', 'olive', 'mint', 'sage', 'jade', 'coral', 'salmon', 'peach', 'apricot', 'lemon', 'cherry', 'wine', 'plum', 'rose', 'blush', 'silver', 'slate']);
const SHADE = { light: ['FFFFFF', 0.4], lighter: ['FFFFFF', 0.4], pale: ['FFFFFF', 0.6], pastel: ['FFFFFF', 0.55], soft: ['FFFFFF', 0.3], dark: ['000000', 0.35], darker: ['000000', 0.35], deep: ['000000', 0.25] };
// ("Colour code the subjects" isn't a colour: content, the model's.)
const COLOUR_CODE = /\bcolou?r[- ]?cod(?:e|ed|ing)\b/i;
const COLOUR = new RegExp(`(?:\\b(${Object.keys(SHADE).join('|')})\\s+)?(?:\\b(${Object.keys(COLOURS).sort((a, b) => b.length - a.length).join('|')})\\b|(#[0-9a-f]{6}\\b|#[0-9a-f]{3}\\b))`, 'gi');
// A thing-word is a colour after these.
const AS_COLOUR = /\b(make (?:it|them|this|that|everything|the whole thing)|turn (?:it|them)|in|colou?r(?:ed)?|paint(?:ed)?|to|go|shade of)\s+(?:a\s+)?(?:\w+\s+)?$/i;
// The parts a colour can be for, and the look's colours they set (palette()).
const PARTS = [
  ['mountains', /\b(mountains?|hills?|peaks?|ridges?|cliffs?)\b/i], ['trees', /\b(trees?|pines?|forest)\b/i], ['sun', /\b(sun|moon)\b/i],
  ['snow', /\b(snow(?:\s*caps?)?|snowcaps?|snowflakes?|flakes?)\b/i], ['waves', /\b(waves?|sea|water|ocean)\b/i], ['gulls', /\b(gulls?|seagulls?|birds?)\b/i],
  ['flowers', /\b(flowers?|petals?)\b/i], ['leaves', /\b(leaves|leaf)\b/i], ['confetti', /\b(confetti|sprinkles)\b/i],
  ['gingham', /\b(gingham|checks|checkered|chequered|tablecloth)\b/i], ['stripe', /\b(stripe|strip)\b/i],
  ['headings', /\b(headings?|headers|section titles|subheadings?|titles)\b/i], ['title', /\b(title|headline|(?:the|their|our|my|couple'?s) names)\b/i],
  ['prices', /\b(prices?|costs?)\b/i], ['banner', /\b(banner|header|sky|band|top bar|top)\b/i], ['text', /\b(text|writing|words|font|body)\b/i],
  ['page', /\b(pages?|paper|background)\b/i], ['table', /\b(tables?)\b/i], ['lines', /\b(lines?|rules?|dividers?|underlines?)\b/i],
  ['frame', /\b(frame|border|edges?)\b/i], ['icons', /\b(icons?|symbols?|hearts?|logo|emblem|motif|seal)\b/i], ['bullets', /\b(bullets?|bullet points?|dots)\b/i],
  ['boxes', /\b(boxes|checkboxes|check ?boxes|ticks?)\b/i],
];
// Words after a colour that make it the design's ("a red and green card", "blue theme", "gold accents").
const DESIGN_NOUN = /^(and|or|with|theme[sd]?|colou?rs?|colou?red|design|look|style|tones?|shades?|accents?|card|cards|poster|flyer|invitations?|menu|certificate|sign|banner|page|one|ones|please|instead|too|only|scheme|palette|version|edition|on|for|but|then|is|it)$/i;
/** The colours a request asks for: { main: [hex], parts: { part: hex } }. */
export function colourAsks(text) {
  const out = { main: [], parts: {}, less: [] };
  let pending = [], afterColour = false;
  for (const clause of String(text ?? '').split(/\s*(?:[,;]|\.\s|\b(?:and|but|with|while|plus)\b)\s*/i)) {
    const found = [];
    for (const m of clause.matchAll(COLOUR)) {
      // A colour in a name ("a jazz night at The Blue Room", "the Red Lion"): no colour asked for (the poster came out
      // blue over the look the model chose, 2026-11-07).
      if (m[2] && /^[A-Z]/.test(m[2]) && m.index > 0 && (/\b[A-Z][\w']*\s+$/.test(clause.slice(0, m.index)) || /^\s+[A-Z]/.test(clause.slice(m.index + m[0].length)))) continue;
      const name = m[2]?.toLowerCase();
      // A colour said of a thing in the request ("a brown labrador", "a red bike"), not of the design: none asked for
      // (the lost-dog poster came out brown, 2026-11-07). Said of the design, a part, or on its own, it counts.
      const [, next, then] = /^\s*([A-Za-z]+)?(?:\s+([A-Za-z]+))?/.exec(clause.slice(m.index + m[0].length)) ?? [];
      const ofDesign = (w) => w && (DESIGN_NOUN.test(w) || PARTS.some(([, re]) => re.test(w)) || Object.hasOwn(COLOURS, w.toLowerCase()));
      if (name && next && !AS_COLOUR.test(clause.slice(0, m.index)) && !ofDesign(next) && !ofDesign(then)) continue;
      let hex = name ? COLOURS[name] : m[3].slice(1).toUpperCase();
      if (hex.length === 3) hex = [...hex].map((c) => c + c).join('');
      const base = hex;
      if (m[1]) hex = mix(hex, ...SHADE[m[1].toLowerCase()]);
      // "Less red", "no pink", "without the green": a colour to take out (2026-11-07: "make it less red" made a
      // Christmas card redder).
      // ("I don't like the green", "get rid of the red", "hate the pink": 2026-11-07, "i dont like the green" made it green.)
      if (/\b(less|no|not|without|fewer|too much|too|(?:do ?n['’]?t|do not|didn['’]?t) (?:like|want|love)|hate|dislike|get rid of|remove|lose)\s+(?:so\s+|the\s+|as\s+|all\s+the\s+|that\s+)?$/i.test(clause.slice(0, m.index))) { out.less.push(hex); continue; }
      found.push({ hex, base, shade: m[1]?.toLowerCase(), thing: name && THINGS.has(name), at: m.index });
    }
    // The part named first in the phrase (and any named in a phrase before with no colour: "the mountains and trees").
    const named = PARTS.map(([part, re]) => [part, re.exec(clause)?.index ?? -1]).filter(([, at]) => at >= 0).sort((a, b) => a[1] - b[1]);
    const parts = [...new Set([...pending, ...(named.length ? [named[0][0]] : [])])];
    // (A thing's colour alone after a colour named, "sage green and cream", is a colour of the list: it was dropped.)
    const listed = afterColour && /^\s*(?:a\s+|some\s+)?[a-z-]+(?:\s+[a-z-]+)?(?:\s+(?:please|colou?rs?|tones?|accents?|theme|scheme))?\s*[.!]?\s*$/i.test(clause);
    const ok = found.filter((c) => !c.thing || parts.length || listed || AS_COLOUR.test(clause.slice(0, c.at)));
    if (!ok.length) {
      // Only a short phrase naming a part waits for the next one's colour ("the mountains and trees purple"); a part
      // in a longer one ("a contents page for a fintech") isn't asked to be coloured.
      pending = named.length && clause.trim().split(/\s+/).length <= 4 ? [named[0][0]] : [];
      afterColour = false;
      continue;
    }
    // (A light or pale page is paler than a light heading: "make the background light blue" was a mid blue, #799FCE.)
    if (parts.length) for (const p of parts) out.parts[p] = p === 'page' && /^(light|pale|pastel|soft)$/.test(ok[0].shade ?? '') ? mix(ok[0].base, 'FFFFFF', 0.78) : ok[0].hex;
    else out.main.push(...ok.map((c) => c.hex));
    pending = [];
    afterColour = !parts.length;
  }
  // A light colour named after another ("sage green and cream", "navy and ivory"): the page's, not an accent that
  // wouldn't show on it.
  if (out.main.length >= 2 && !out.parts.page) {
    const light = out.main.slice(1).find((c) => lum(c) > 0.85);
    if (light && lum(out.main[0]) <= 0.85) { out.parts.page = light; out.main = out.main.filter((c) => c !== light); }
  }
  return out;
}
const hasColour = (c) => c.main.length > 0 || Object.keys(c.parts).length > 0 || c.less?.length > 0;
// Ink that reads on `bg`: dark on a light colour, white on a dark one.
const lum = (hex) => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).reduce((a, v, i) => a + v * [0.299, 0.587, 0.114][i], 0);
const readableOn = (bg) => (lum(bg) > 0.6 ? '1F1F1F' : 'FFFFFF');

/** Hex colours `a` and `b` mixed, `t` of the way to `b`. */
export function mix(a, b, t) {
  const p = (h, i) => parseInt(h.slice(i, i + 2), 16);
  return [0, 2, 4].map((i) => Math.round(p(a, i) + (p(b, i) - p(a, i)) * t).toString(16).padStart(2, '0')).join('').toUpperCase();
}

// The looks. ink: text; head: headings; accent: rules, bullets, numbers; paper: the page; band (and bandInk): the
// title's banner (none: the title on the page); line: table and frame lines; zebra: every other table row; sun: the
// picture's second colour. headFont and bodyFont: sans (Helvetica, Calibri), serif (Times, Georgia) or mono (Courier).
// rule: under a section heading (solid, dashed, double or none); frame: around the page; bullet: dot, tri (a pine),
// diamond or square; art: the banner's picture; upper: headings in capitals; centre: the title centred.
const LOOKS = {
  plain: { ink: '1A1A1A', head: '1A1A1A', accent: '1A1A1A', paper: 'FFFFFF', band: null, bandInk: null, line: '999999', zebra: null, tableHead: 'EDEDED', tableHeadInk: '1A1A1A', headFont: 'sans', bodyFont: 'sans', rule: null, frame: null, bullet: null, art: null, upper: false, centre: false },
  winter: { ink: '1E2A36', head: '1F4E79', accent: '3A7CA5', paper: 'F6F9FC', band: '2B5D86', bandInk: 'FFFFFF', line: 'BCD3E6', zebra: 'EAF2F8', sun: 'F4F7FA', headFont: 'sans', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'diamond', art: 'mountains', flakes: true, upper: true },
  outdoors: { ink: '3B2F23', head: '2F5D3A', accent: 'B5652B', paper: 'F7F2E6', band: '2F5D3A', bandInk: 'F7F2E6', line: 'C9B48A', zebra: 'EFE6D2', sun: 'E2A74B', headFont: 'mono', bodyFont: 'sans', rule: 'dashed', frame: 'dashed', bullet: 'tri', art: 'mountains', upper: true },
  ocean: { ink: '1E2A33', head: '12355B', accent: '1C7C8C', paper: 'F3F8FA', band: '1C6E8C', bandInk: 'FFFFFF', line: '9CC5D1', zebra: 'E3F0F4', sun: 'F4D58D', headFont: 'sans', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'dot', art: 'waves' },
  kitchen: { ink: '3A2A20', head: 'A4442A', accent: '6B7A3A', paper: 'FFF9F0', band: 'A4442A', bandInk: 'FFF9F0', line: 'E0C2A8', zebra: 'F8EADB', sun: 'F3D9C8', headFont: 'display', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'dot', art: 'gingham' },
  party: { ink: '2B2140', head: '7B2CBF', accent: 'E5387A', paper: 'FFFBF2', band: '7B2CBF', bandInk: 'FFFFFF', line: 'D9C3F0', zebra: 'F5EDFC', sun: 'FFD166', headFont: 'sans', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'dot', art: 'confetti' },
  festive: { ink: '2A1F1F', head: 'A3262A', accent: '1E5631', paper: 'FFFDF8', band: 'A3262A', bandInk: 'FFFFFF', line: 'E3C1C1', zebra: 'F7ECEC', sun: 'FFFFFF', headFont: 'display', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'diamond', art: 'snow' },
  elegant: { ink: '2B2B2B', head: '1F1F1F', accent: 'B08D57', paper: 'FFFEFA', band: null, bandInk: null, line: 'D8C7A6', zebra: 'F7F2E8', headFont: 'display', bodyFont: 'serif', rule: 'double', frame: 'double', bullet: 'diamond', art: 'ornament', centre: true },
  // 1920s Art Deco: gold on black, letter-spaced serif capitals, a stepped frame, a sunburst (layouts.js's deco parts).
  artdeco: { ink: 'E9DDB5', head: 'D4AF37', accent: 'D4AF37', paper: '111111', band: null, bandInk: null, line: 'B8962E', zebra: '1C1C1C', headFont: 'display', bodyFont: 'serif', rule: 'double', frame: 'deco', bullet: 'diamond', art: 'deco', upper: true, centre: true, deco: true },
  modern: { ink: '1F2933', head: '1F3A5F', accent: '2F80ED', paper: 'FFFFFF', band: '1F3A5F', bandInk: 'FFFFFF', line: 'C9D6E8', zebra: 'EEF3FA', sun: '2F80ED', headFont: 'sans', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'square', art: 'stripe' },
  garden: { ink: '2E3A2B', head: '4A7043', accent: 'D9668B', paper: 'FBFAF3', band: '6E9A62', bandInk: 'FFFFFF', line: 'C8D8B8', zebra: 'EEF4E6', sun: 'F2C14E', headFont: 'display', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'dot', art: 'flowers' },
  autumn: { ink: '33241A', head: '8A3B12', accent: 'D9822B', paper: 'FFF8EF', band: '8A3B12', bandInk: 'FFF3E2', line: 'E3C4A2', zebra: 'F8EAD9', sun: 'E8B04A', headFont: 'display', bodyFont: 'sans', rule: 'solid', frame: null, bullet: 'diamond', art: 'leaves' },
};
// The order "a different theme" goes through.
const CYCLE = ['outdoors', 'ocean', 'kitchen', 'party', 'festive', 'winter', 'elegant', 'artdeco', 'modern', 'garden', 'autumn'];

/**
 * The look a request asks for, as { name, main, accent, pictures, parts } (main and accent: colours asked for with no
 * part, else null; parts: { part: colour } for those asked for by part, left out when none), or
 * null for none. `prev`: the look the document has (a follow-up keeps it unless it asks for another); `about`: what
 * the document is about (the request that made it), for a request that asks for a look and names none.
 */
export function themeFor(question, prev = null, about = '') {
  // (A section made to "pop" or stand out isn't the look made loud: "make the key findings section pop".)
  const q0 = String(question ?? '').replace(COLOUR_CODE, ' ');
  const q = layoutAsks(q0).standOut ? q0.replace(/\b(pop|stand out|highlight(?:ed)?|more (?:visible|prominent|noticeable))\b/gi, ' ') : q0;
  // No look ("use black and white", "make it plain"): the plain look, asked for (null left a document in the layout
  // schema in the look its model chose, 2026-11-07).
  if (PLAIN.test(q)) return prev ? { name: 'plain', named: true, main: null, accent: null, pictures: false, ...(prev.layout ? { layout: prev.layout } : {}), ...(prev.card ? { card: prev.card, piece: prev.piece } : {}) } : null;
  const asked = colourAsks(q), colours = asked.main, partly = Object.keys(asked.parts).length > 0;
  // Pictures with every look but the elegant one, unless asked for or against.
  const pictures = (name) => (NO_PICTURES.test(q) ? false : PICTURES.test(q) ? true : prev && name === prev.name ? prev.pictures : name !== 'elegant');
  // ("remove the picture": its pictures go too, not only the look's art, 2026-11-07: the picture stayed.)
  // (A document with no look of the page's yet, a deck's: one, without pictures; "remove the pictures" went to the model.)
  if (NO_PICTURES.test(q) && !/\bbackground\b/i.test(q) && !STYLE.test(q) && !hasColour(asked)) return { ...(prev ?? { name: topicOf(about) ?? 'modern', named: false, main: null, accent: null }), pictures: false, nopics: true };
  if (MINIMAL.test(q) && !hasColour(asked) && !topicOf(q.replace(MINIMAL, '')) && !FONT.test(q)) return prev ? { ...prev, pictures: false, nopics: true, minimal: true } : { name: 'plain', named: true, main: null, accent: null, pictures: false, minimal: true };
  // Calmer, and nothing else of a look: the look as it is, softened.
  if (SOFT.test(q) && !hasColour(asked) && !topicOf(q.replace(new RegExp(SOFT.source, 'gi'), '')) && !DARK.test(q) && !FONT.test(q)) {
    const moved = layoutAsks(q0);
    return { ...(prev ?? { name: topicOf(about) ?? 'modern', named: false, main: null, accent: null, pictures: true }), soft: /\bpastels?\b/i.test(q) ? 'pastel' : true, ...(Object.keys(moved).length ? { layout: mergeMoves(prev?.layout, moved) } : {}) };
  }
  // Only where something goes: the look as it is, with that.
  const moves = layoutAsks(q0);
  // (A document with no look of the page's, a report, keeps them too: they were dropped, 2026-11-07.)
  if (!STYLE.test(q) && !LOUD.test(q) && !hasColour(asked) && !PICTURES.test(q) && !DARK.test(q) && !LIGHT.test(q) && !FONT.test(q)) return Object.keys(moves).length ? { ...(prev ?? { name: topicOf(about) ?? 'modern', named: false, main: null, accent: null, pictures: true }), layout: mergeMoves(prev?.layout, moves) } : prev;
  // A colour for a part keeps the look ("make the sea purple" on a camping document isn't the ocean look).
  // (A word that says how the font should look isn't a look: "use a more elegant font" made the menu the elegant look,
  // its colours and pictures gone, 2026-11-07.)
  // (Nor, said of a document that has a look, is "more colourful" or "brighter" the party look: it is that look
  // made vivid; a science fair poster became a party's, 2026-11-07.)
  const lookQ = q.replace(new RegExp(FONT.source, 'gi'), ' ').replace(prev ? /\b(?:more\s+|very\s+|really\s+|a bit\s+|bit\s+)?(?:colou?rful|bright(?:er)?|fun(?:ner)?|playful)\b/gi : /$^/, ' ');
  let name = partly && prev ? prev.name : topicOf(lookQ), cycled = false;
  if (!name) {
    // ("Times New Roman" isn't a new look: the essay went to the garden look, 2026-11-07.)
    // (The next look that suits it: a fun run's "new look" was Christmas.)
    if (prev && OTHER.test(q.replace(/\btimes new roman\b|\bnew york\b/gi, '')) && !colours.length) {
      let k = CYCLE.indexOf(prev.name);
      do k = (k + 1) % CYCLE.length; while (!lookSuits(CYCLE[k], `${about} ${q}`) && CYCLE[k] !== prev.name);
      name = CYCLE[k]; cycled = true;
    }
    else name = prev?.name ?? topicOf(about) ?? 'modern';
  }
  // Whether the person asked for this look ("make it look elegant", "a winter theme", "a different style"), not the
  // page's guess from the subject: only then does it replace the look a document in the layout schema chose for
  // itself (2026-11-07: every follow-up turned the 4B's elegant poster modern, and "make it purple and pink" its party
  // invitation elegant).
  // (The kind of document isn't a look asked for: "a birthday invitation, unicorn theme" is a party, not elegant.)
  const kindless = lookQ.replace(/\b(invitations?|invites?|menus?|cards?|posters?|flyers?|certificates?)\b/gi, '');
  if (!(partly && prev) && NAMES_LOOK.test(q) && topicOf(kindless) && topicOf(kindless) !== name) name = topicOf(kindless);
  const named = cycled || (!(partly && prev) && !!topicOf(kindless) && NAMES_LOOK.test(q)) || (name === prev?.name && !!prev?.named);
  // Colours named now replace the look's; a new look without any drops the ones asked for before. Parts' colours add
  // to those asked for before.
  const same = name === prev?.name;
  const parts = { ...(same ? prev.parts : {}), ...asked.parts };
  // Where things were moved survives a new look.
  const layout = mergeMoves(prev?.layout, moves);
  const nopics = NO_PICTURES.test(q) || (!PICTURES.test(q) && !!prev?.nopics);
  const dark = !asked.parts.page && (DARK.test(q) || (!LIGHT.test(q) && !!prev?.dark));
  const minimal = MINIMAL.test(q) || (!!prev?.minimal && !/\b(decorat\w*|ornate|fancier|busier|more detail)\b/i.test(q));
  // A typeface asked for ("change the font to serif": nothing changed, 2026-11-07).
  const fontAsk = FONT.exec(q);
  // (Arial and Helvetica are sans: "change the font to Arial" set a serif, 2026-11-07.)
  // (A script, cursive or handwritten one is the script; a fancier, elegant, decorative or display one the display
  // serif; Times, Georgia or plain "serif" the serif.)
  const font = fontAsk ? (/sans|arial|helvetica/i.test(fontAsk[0]) ? 'sans' : /mono|typewriter|courier/i.test(fontAsk[0]) ? 'mono' : /script|cursive|handwrit|calligraph/i.test(fontAsk[0]) ? 'script' : /fanc|elegant|class|decorative|formal|display/i.test(fontAsk[0]) ? 'display' : 'serif') : prev?.font;
  const less = asked.less.length ? asked.less : same && !colours.length ? prev?.less : undefined;
  // (Pastel: light tints, not the look greyed: "use pastel colours" gave a slate banner, 2026-11-07.)
  const soft = SOFT.test(q) ? (/\bpastels?\b/i.test(q) ? 'pastel' : true) : !!prev?.soft && !LOUD.test(q) && !colours.length ? prev.soft : false;
  // ("Make it brighter", 2026-11-07: the model's, which can't; the look's colours more saturated, `vivid`.)
  const vivid = !soft && ((LOUD.test(q) && !colours.length && !prev?.soft) || (!!prev?.vivid && !SOFT.test(q) && !colours.length));
  return { name, named, ...(soft ? { soft } : {}), ...(vivid ? { vivid } : {}), ...(nopics ? { nopics } : {}), ...(dark ? { dark } : {}), ...(minimal ? { minimal } : {}), ...(font ? { font } : {}), ...(less?.length ? { less } : {}), main: colours[0] ?? (same ? prev.main : null), accent: colours[1] ?? (same && !colours.length ? prev.accent : null), pictures: pictures(name), ...(Object.keys(parts).length ? { parts } : {}), ...(Object.keys(layout).length ? { layout } : {}), ...(prev?.card ? { card: true, piece: prev.piece } : {}) };
}

/** A printed piece's look (an invitation, a card, a poster: documents.js's DESIGN), asked for or not: the one its
 *  words name (a wedding: elegant; a birthday: party), else elegant, in the card layout (`card`). */
export function designTheme(question) {
  const q = String(question ?? '');
  const asked = themeFor(q, null, q);
  if (asked) return { ...asked, card: true };
  // No subject: an invitation, card or certificate is elegant; a poster, flyer, sign or menu modern.
  const name = topicOf(q) ?? (/\b(invitations?|invites?|save[- ]the[- ]dates?|cards?|certificates?|announcements?|order of service)\b/i.test(q) ? 'elegant' : 'modern');
  return { name, named: false, main: null, accent: null, pictures: name !== 'elegant', card: true };
}

/** The look's colours and typefaces (`spec` from themeFor; null: the plain look). */
export function palette(spec) {
  const look = { ...LOOKS.plain, ...(LOOKS[spec?.name] ?? {}), name: spec?.name ?? 'plain' };
  look.pictures = look.name !== 'plain' && (spec?.pictures ?? look.name !== 'elegant');
  // A printed piece (an invitation, a card): everything centred, larger, in the middle of the page.
  if (spec?.card) Object.assign(look, { card: true, centre: true, piece: spec.piece ?? null });
  look.layout = spec?.layout ?? {};
  // Two colours, one near black ("gold and black"): the black is the page, the other the words and ornaments.
  if (spec?.main && spec?.accent && Math.min(lum(spec.main), lum(spec.accent)) < 0.16 && Math.max(lum(spec.main), lum(spec.accent)) > 0.35) {
    const [dark, light] = lum(spec.main) < lum(spec.accent) ? [spec.main, spec.accent] : [spec.accent, spec.main];
    Object.assign(look, { paper: dark, ink: mix(light, 'FFFFFF', 0.45), head: light, accent: light, line: mix(light, dark, 0.25), band: look.band ? mix(dark, light, 0.12) : null, bandInk: light, zebra: mix(dark, light, 0.08), tableHead: light, tableHeadInk: dark });
  } else if (spec?.main && spec?.accent && Math.max(lum(spec.main), lum(spec.accent)) > 0.92) {
    // "Green and white": a white page, the other colour for the rest (it was the look's beige, 2026-11-07).
    const m = lum(spec.main) > 0.92 ? spec.accent : spec.main;
    Object.assign(look, { paper: 'FFFFFF', head: mix(m, '000000', 0.15), band: look.band ? m : null, accent: m, line: mix(m, 'FFFFFF', 0.6), zebra: mix(m, 'FFFFFF', 0.92), tableHead: m, tableHeadInk: 'FFFFFF' });
  } else if (spec?.main && !spec?.accent && lum(spec.main) > 0.6) {
    // One light colour ("make it bright yellow"): the page in it, dark words (on white it read as nothing: the
    // contrast guard turned yellow words black, 2026-11-07).
    const m = spec.main;
    Object.assign(look, { paper: m, ink: '1A1A1A', head: '1A1A1A', accent: mix(m, '000000', 0.55), line: mix(m, '000000', 0.3), zebra: mix(m, 'FFFFFF', 0.4), band: look.band ? mix(m, '000000', 0.25) : null, bandInk: 'FFFFFF', tableHead: mix(m, '000000', 0.45), tableHeadInk: 'FFFFFF' });
  } else if (spec?.main) {
    const m = spec.main;
    Object.assign(look, { head: mix(m, '000000', 0.15), band: look.band ? m : null, accent: spec.accent ?? m, line: mix(m, 'FFFFFF', 0.6), zebra: mix(m, 'FFFFFF', 0.9), tableHead: m, tableHeadInk: 'FFFFFF' });
  } else if (spec?.accent) look.accent = spec.accent;
  if (look.name !== 'plain' && !spec?.main) Object.assign(look, { tableHead: look.band ?? look.accent, tableHeadInk: look.bandInk ?? 'FFFFFF' });
  // (The display serif and the script are for titles and headings: words in them are hard to read.)
  if (spec?.font) Object.assign(look, spec.font === 'display' || spec.font === 'script' ? { headFont: spec.font, bodyFont: look.bodyFont === 'mono' ? 'sans' : look.bodyFont } : { headFont: spec.font, bodyFont: spec.font });
  if (/^(add|thick|thin)$/.test(spec?.layout?.frame ?? '') && !look.frame) look.frame = 'solid';
  if (spec?.layout?.frame === 'none') look.frame = null;
  // Less of a colour: what is near it in the look turns to the look's other colour, or a grey if that is near too.
  for (const away of spec?.less ?? []) {
    const near = (c) => c && [0, 2, 4].reduce((d, i) => d + Math.abs(parseInt(c.slice(i, i + 2), 16) - parseInt(away.slice(i, i + 2), 16)), 0) < 140;
    const other = ['accent', 'head', 'band'].map((k) => look[k]).find((c) => c && !near(c)) ?? '4A4F55';
    for (const k of ['band', 'head', 'accent', 'tableHead', 'sun', 'bulletColour', 'line']) if (near(look[k])) look[k] = k === 'line' ? mix(other, look.paper, 0.6) : other;
  }
  // Brighter: the look's colours further from grey.
  if (spec?.vivid) {
    const punch = (c) => { const v = [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16)), g = (v[0] + v[1] + v[2]) / 3; return v.map((x) => Math.max(0, Math.min(255, Math.round(x + (x - g) * 0.45))).toString(16).padStart(2, '0')).join('').toUpperCase(); };
    for (const k of ['band', 'head', 'accent', 'tableHead', 'sun']) if (look[k]) look[k] = punch(look[k]);
    if (look.band) look.bandInk = readableOn(look.band);
  }
  // Calmer: the look's colours muted toward grey and lightened.
  if (spec?.soft) {
    const grey = (c) => { const v = Math.round([0, 2, 4].reduce((n, i) => n + parseInt(c.slice(i, i + 2), 16), 0) / 3).toString(16).padStart(2, '0'); return `${v}${v}${v}`.toUpperCase(); };
    const calm = (c) => mix(mix(c, grey(c), 0.45), look.paper ?? 'FFFFFF', 0.2);
    // Pastel: what is filled (the banner, a table's header, the sun) a light tint, the words on them dark; the
    // headings and ornaments a little lighter.
    // (A pale grey isn't a pastel: the hue kept, its colour raised, then lightened.)
    const hue = (c, sat, light) => {
      const [r, g, b] = [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16) / 255), max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
      const h = d === 0 ? 0.62 : max === r ? ((g - b) / d + 6) % 6 / 6 : max === g ? ((b - r) / d + 2) / 6 : ((r - g) / d + 4) / 6;
      const q = light < 0.5 ? light * (1 + sat) : light + sat - light * sat, p = 2 * light - q;
      const ch = (t) => { t = (t + 1) % 1; return t < 1 / 6 ? p + (q - p) * 6 * t : t < 1 / 2 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p; };
      return [h + 1 / 3, h, h - 1 / 3].map((t) => Math.round(ch(t) * 255).toString(16).padStart(2, '0')).join('').toUpperCase();
    };
    const tint = { band: [0.55, 0.84], tableHead: [0.5, 0.82], sun: [0.7, 0.75], accent: [0.45, 0.62], line: [0.35, 0.75], head: [0.4, 0.32] };
    for (const k of ['band', 'head', 'accent', 'tableHead', 'sun', 'line']) if (look[k]) look[k] = spec.soft === 'pastel' ? hue(look[k], ...tint[k]) : calm(look[k]);
    if (look.band) look.bandInk = readableOn(look.band);
    if (look.tableHead) look.tableHeadInk = readableOn(look.tableHead);
  }
  // Fewer ornaments: no picture in the banner, no frame, plain rules.
  if (spec?.minimal) Object.assign(look, { art: null, frame: null, rule: look.rule === 'double' ? 'solid' : look.rule, pictures: false });
  // The look in the dark: a near-black page, light words, its own colours lightened to read on it.
  if (spec?.dark) {
    Object.assign(look, { paper: '15181D', ink: 'E4E4E0', head: mix(look.head, 'FFFFFF', 0.6), accent: mix(look.accent, 'FFFFFF', 0.25), line: '3A3F47', zebra: '1C2026',
      band: look.band ? mix(look.band, '000000', 0.45) : null, bandInk: look.band ? 'FFFFFF' : look.bandInk, tableHead: look.band ? mix(look.band, '000000', 0.3) : '2A2F37', tableHeadInk: 'FFFFFF' });
  }
  // Colours asked for by part: first the ones the rest are drawn from, keeping the title and the table's header
  // readable on a colour changed under them.
  const P = spec?.parts ?? {};
  const FIRST = { banner: 'band', title: 'bandInk', headings: 'head', text: 'ink', page: 'paper', table: 'tableHead', lines: 'accent', frame: 'line' };
  // (A menu's dish names keep the look's heading colour when only the section headings are given one: "make the
  // section headings gold" turned every dish gold, 2026-11-07.)
  const headBefore = look.head;
  for (const [part, field] of Object.entries(FIRST)) if (P[part] && (field !== 'band' || look.band)) look[field] = P[part];
  look.dish = P.headings ? headBefore : null;
  if (P.banner && look.band && !P.title) look.bandInk = readableOn(look.band);
  // The title's colour where it has no banner to be on ("make the title red" on a plain poster did nothing, 2026-11-07).
  look.titleInk = P.title ?? null;
  if (P.table || P.banner) look.tableHeadInk = readableOn(look.tableHead);
  if (P.page) look.zebra = mix(look.paper, look.ink, 0.05);
  // A border asked for in a colour on a look without one: drawn ("make the border green" coloured one rule, 2026-11-07).
  if (P.frame && !look.frame) look.frame = 'solid';
  // "A dark navy background with gold text" is a scheme of two colours: the text's colour for the title, headings and
  // ornaments too, and a banner of the page's colour (the poster kept its blue banner, button and bullets, 2026-11-07).
  if (P.text && !P.headings) look.head = P.text;
  if (P.text && P.page && !P.lines) look.accent = P.text;
  if (P.page && !P.banner && look.band && lum(P.page) < 0.3) look.band = mix(P.page, P.text ?? 'FFFFFF', 0.1);
  if (P.text && look.band && !P.title && Math.abs(lum(P.text) - lum(look.band)) > 0.3) look.bandInk = P.text;
  if (P.page && !P.table && lum(P.page) < 0.3) { look.tableHead = look.band ?? mix(P.page, look.accent, 0.2); look.tableHeadInk = P.text ?? readableOn(look.tableHead); }
  // Then what the pictures, icons, bullets and boxes are drawn in.
  const band = look.band ?? look.head, ink = look.bandInk ?? 'FFFFFF';
  Object.assign(look, {
    ridge: P.mountains ?? mix(band, ink, 0.22), pines: P.trees ?? mix(band, '000000', 0.35), snow: P.snow ?? mix(ink, band, 0.08),
    wave: P.waves ?? mix(band, 'FFFFFF', 0.3), gulls: P.gulls ?? ink, sun: P.sun ?? look.sun ?? look.accent,
    petals: P.flowers ?? null, leafColour: P.leaves ?? null, confettiColour: P.confetti ?? null,
    gingham: P.gingham ?? mix(band, 'FFFFFF', 0.55), stripe: P.stripe ?? look.accent,
    parts: P, icon: P.icons ?? look.head, bulletColour: P.bullets ?? (look.bullet === 'tri' ? look.head : look.accent),
    box: P.boxes ?? (look.name === 'plain' ? look.ink : look.head),
  });
  return look;
}

// Typefaces by kind: Word and slides, and the page's CSS.
// (The display serif and the script are the documents' own, doc-fonts.js: embedded in the PDF, named in Word and
// slides, loaded by the views.)
export const OFFICE_FONTS = { sans: 'Calibri', serif: 'Georgia', mono: 'Courier New', display: 'DM Serif Display', script: 'Great Vibes' };
export const CSS_FONTS = { sans: 'Calibri, "Segoe UI", system-ui, sans-serif', serif: 'Georgia, "Times New Roman", serif', mono: '"Courier New", Courier, monospace', display: '"DM Serif Display", Georgia, serif', script: '"Great Vibes", "Brush Script MT", cursive' };
