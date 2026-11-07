// Documents with a form (2026-11-06; the user: "how well do you think a document api will work?", then "sure go ahead
// with that. Come up and test and design as many ideas as you can. Pull from examples too"). A card, an invitation, a
// CV, an invoice, a menu, a recipe, a flyer, a certificate, a letter, an itinerary or an agenda is written as a short
// header of fields (front matter, as blogs and static sites write it, which small models have seen everywhere) above
// its Markdown, and laid out by layouts.js from what each part is: an invitation's names large, its date between
// ornaments; a CV's jobs with their dates set right; an invoice's sums done here, not by the model. The model is told
// the header to fill (`formNote`), and reads the empty keys as a form.

/** A reply's header and the Markdown after it: { fields: { key: value }, body }, or null. Lenient: a header in a code
 *  fence, one missing its closing ---, quoted values and capitalised keys are all read. */
export function frontMatter(text) {
  let s = String(text ?? '').replace(/^\s*```(?:ya?ml|markdown|md|text)?[ \t]*\n/i, '');
  const open = /^\s*---[ \t]*\n/.exec(s);
  if (!open) return null;
  s = s.slice(open[0].length);
  const fields = {};
  const lines = s.split('\n');
  let i = 0;
  for (; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*(---|```)\s*$/.test(line)) { i++; break; }
    const kv = /^\s*([A-Za-z][\w ()/-]{0,30}?)\s*:\s*(.*?)\s*$/.exec(line);
    if (!kv) {
      // No closing ---: the header ends at the first line that isn't a field.
      if (line.trim()) break;
      continue;
    }
    const key = kv[1].toLowerCase().replace(/\(.*?\)/g, '').trim().replace(/[ /-]+/g, '_');
    fields[key] = kv[2].replace(/^["'](.*)["']$/, '$1').trim();
  }
  if (!Object.keys(fields).length) return null;
  const body = lines.slice(i).join('\n').replace(/\n?```\s*$/, '').trim();
  return { fields, body };
}

// Each form: the request words that ask for it, its fields (in the order the header lists them, each with what it
// holds, which the model reads as a hint), what the body holds, its default look (themes.js) and its page.
export const FORMS = {
  card: {
    asks: /\b((?:greeting|birthday|christmas|xmas|holiday|thank[- ]you|wedding|anniversary|get[- ]well|sympathy|congratulations|valentine'?s?|mother'?s day|father'?s day|easter|new baby|retirement|graduation|leaving) ?cards?|postcards?)\b/i,
    fields: [['occasion', 'birthday, christmas, thank you, wedding, anniversary, get well, sympathy, congratulations, new baby, graduation…'], ['to', 'who it is for'], ['from', 'who it is from'], ['greeting', 'the words on the front, such as Merry Christmas, Grandma!']],
    body: 'the message inside the card: three to five warm lines to them in your own words, then a sign-off such as With love, and the name. No dates, times or places',
    page: 'A5', name: 'card',
  },
  invitation: {
    asks: /\b(invitations?|invites?|save[- ]the[- ]dates?)\b/i,
    fields: [['event', 'wedding, birthday party, baby shower, dinner, engagement, graduation, christening, retirement…'], ['names', 'who it is for or from, such as Jayden & Conchita'], ['headline', 'a short line above the names, such as Together with their families'], ['date', 'the day and date'], ['time', ''], ['place', 'the venue'], ['address', ''], ['rsvp', 'how and by when to reply'], ['dress', 'a dress code, if any']],
    body: 'two or three lines of invitation wording, such as request the pleasure of your company at the celebration of their marriage',
    page: 'A5', name: 'invitation',
  },
  cv: {
    asks: /\b(cv|c\.v\.|resumes?|r[eé]sum[eé]s?|curriculum vitae)\b/i,
    fields: [['name', ''], ['title', 'the job title or headline, such as Registered Nurse'], ['email', ''], ['phone', ''], ['location', 'town or city'], ['website', 'or LinkedIn, if any']],
    body: '## Profile (two or three sentences), ## Experience with each job as ### Job title — Employer, then a line with its dates and place, then two to four bullet points of achievements; ## Education the same way; ## Skills as a short bulleted list',
    page: 'A4', name: 'CV', look: 'modern', prefer: 'docx',
  },
  invoice: {
    asks: /\binvoices?\b|\bbill (?:for|to) (?:a|my|the) client\b/i,
    fields: [['from', 'the business or person sending it'], ['from_address', ''], ['to', 'the client'], ['to_address', ''], ['number', 'the invoice number'], ['date', ''], ['due', 'when payment is due'], ['currency', '£, $ or €'], ['tax', 'the tax or VAT rate as a percentage, or none'], ['payment', 'how to pay: bank details or terms']],
    body: 'a table of what is charged: | Description | Qty | Price |, the price of one as a plain number. No totals: they are added up for you',
    page: 'A4', name: 'invoice', look: 'modern',
  },
  menu: {
    asks: /\b(menus?|menu cards?)\b/i,
    fields: [['title', 'the restaurant or the occasion'], ['subtitle', 'a date or a short line, if any']],
    body: 'each course as a ## heading (such as Starters, Mains, Desserts), and under it each dish as **Dish name** — a few words describing it, with its price after it only if asked',
    page: 'A4', name: 'menu', look: 'kitchen',
  },
  recipe: {
    asks: /\brecipes?(?: cards?)?\b/i,
    fields: [['title', ''], ['serves', 'how many it serves'], ['prep', 'preparation time'], ['cook', 'cooking time'], ['difficulty', 'easy, medium or hard']],
    body: '## Ingredients as a bulleted list with amounts, then ## Method as numbered steps, then ## Tips with one or two tips if useful',
    page: 'A4', name: 'recipe', look: 'kitchen',
  },
  flyer: {
    asks: /\b(flyers?|posters?|leaflets?|signs?(?!\s+(?:up|in|of|off|out)\b)|announcements?)\b/i,
    fields: [['headline', 'a few big words'], ['subhead', 'a line under it'], ['date', ''], ['time', ''], ['place', ''], ['price', 'if any'], ['contact', 'a phone number, email or website'], ['action', 'what people should do: Book now, Come along, Call today…']],
    body: 'two to five short bullet points about it',
    page: 'A4', name: 'flyer', look: 'modern',
  },
  certificate: {
    asks: /\bcertificates?\b/i,
    fields: [['title', 'such as Certificate of Achievement'], ['recipient', 'who it is presented to'], ['reason', 'what it is for'], ['date', ''], ['presented_by', 'who signs it'], ['role', 'their role'], ['organisation', '']],
    body: 'nothing, or one short line',
    page: 'A4L', name: 'certificate', look: 'elegant',
  },
  letter: {
    asks: /\b(letters?|cover letters?)\b/i,
    fields: [['from_name', 'the writer'], ['from_address', 'the writer\'s address, on one line with commas'], ['to_name', 'who it is to'], ['to_address', 'their address, on one line with commas'], ['date', ''], ['subject', 'what it is about, in a few words']],
    body: 'the letter: Dear …, then its paragraphs, then a sign-off such as Yours sincerely, and the writer\'s name',
    page: 'A4', name: 'letter', prefer: 'docx',
  },
  itinerary: {
    asks: /\b(itinerar(?:y|ies)|travel plans?|trip plans?|day[- ]by[- ]day plan)\b/i,
    fields: [['title', ''], ['destination', ''], ['dates', ''], ['travellers', 'who is going, if said']],
    body: 'each day as ## Day 1 — a short title for the day, then each part of it as a bullet: - 09:00 what happens, in a few words',
    page: 'A4', name: 'itinerary', look: 'modern',
  },
  cover: {
    asks: /\b(annual reports?|report covers?|cover (?:pages?|sheets?)|title pages?|contents pages?|table of contents|front covers?|covers? and contents)\b/i,
    fields: [['organisation', 'the company or organisation'], ['title', 'such as Annual Report'], ['year', ''], ['subtitle', 'a short line under the title'], ['tagline', 'the organisation\'s line, if any']],
    body: '## Contents, then each section as a numbered line: 1. Section name — page number (sub-sections indented under it); then ## At a glance with three or four key figures as lines like - £12m — revenue',
    page: 'A4', name: 'cover', look: 'modern',
  },
  article: {
    asks: /\b(magazine (?:features?|articles?|spreads?|pages?|layouts?|stor(?:y|ies))|magazine|feature articles?|features? (?:on|about)|editorials?|news(?:paper)? (?:articles?|pages?|stor(?:y|ies))|articles?|zines?|blog posts?)\b/i,
    fields: [['section', 'the magazine section, such as Food & Drink'], ['title', 'the headline'], ['standfirst', 'one or two sentences under the headline that draw the reader in'], ['byline', 'the writer'], ['image', 'what the lead photo shows, as its caption']],
    body: 'the article itself, about 600 to 900 words: paragraphs, two or three ## subheads, two pull quotes as lines starting with >, and one or two photos as lines like [Image: what the photo shows]',
    page: 'A4', name: 'article', look: 'elegant',
  },
  planner: {
    asks: /\b(meal (?:plans?|planners?)|weekly planners?|planners?|timetables?|chore (?:charts?|rotas?)|workout (?:plans?|schedules?)|training (?:plans?|schedules?)|study (?:plans?|schedules?|timetables?)|revision (?:timetables?|plans?|schedules?)|weekly schedules?)\b/i,
    fields: [['title', ''], ['subtitle', 'the week, who it is for, or a short line']],
    body: 'one table: the first column naming each row (such as each day), the header naming each column (such as Breakfast, Lunch, Dinner), a few words in each cell, and [ ] before any cell that is a job to tick off; then ## Notes with a line or two if useful',
    page: 'A4L', name: 'planner', look: 'modern',
  },
  businesscard: {
    asks: /\bbusiness cards?\b/i,
    fields: [['name', ''], ['title', 'the job title'], ['company', ''], ['phone', ''], ['email', ''], ['website', ''], ['address', 'on one line'], ['tagline', 'a few words about the business, if any']],
    body: 'nothing',
    page: 'A4', name: 'business card', look: 'modern',
  },
  agenda: {
    asks: /\bagendas?\b/i,
    fields: [['title', 'the meeting'], ['date', ''], ['time', ''], ['place', 'the room or call link'], ['chair', 'who runs it']],
    body: 'each item as a numbered line: 1. Item — who leads it — how many minutes',
    page: 'A4', name: 'agenda', look: 'modern',
  },
};

/** The form a request for a PDF or Word document asks for (a key of FORMS), or null for a document with none. */
export function formOf(question, kind) {
  if (kind !== 'pdf' && kind !== 'docx') return null;
  const q = String(question ?? '');
  // A letter of thanks or a "letter to Santa" is a letter; a "letter" inside "newsletter" isn't (the \b sees to it).
  for (const [name, f] of Object.entries(FORMS)) if (f.asks.test(q)) return name;
  return null;
}

// An example of each form (a header filled in, then a body) shown to the model: small models copy an empty header as
// it is (the 0.8B wrote the template back, every value empty, 2026-11-06), but follow an example.
export const EXAMPLES = {
  card: ['a birthday card from Anna to her brother Tom', 'occasion: birthday\nto: Tom\nfrom: Anna\ngreeting: Happy Birthday, Tom!', 'Another year older and still my favourite brother! I hope today is full of good food, good friends and a very large cake.\n\nLots of love,\nAnna'],
  invitation: ["an invitation to Ruth's 40th birthday dinner", 'event: birthday dinner\nnames: Ruth is turning 40\nheadline: Please join us to celebrate\ndate: Friday 9 May\ntime: 7.30pm\nplace: The Olive Tree\naddress: 4 Station Road, Bath\nrsvp: to Mark by 1 May\ndress: Smart casual', 'for an evening of food, wine and good company'],
  cv: ['a CV for a junior web developer', 'name: Leo Grant\ntitle: Junior Web Developer\nemail: leo.grant@example.com\nphone: 07700 900111\nlocation: Leeds\nwebsite: github.com/leogrant', '## Profile\nSelf-taught web developer who builds fast, accessible sites.\n\n## Experience\n### Web Developer — Pixel Co\n2023 – Present · Leeds\n- Built 12 client websites in HTML, CSS and JavaScript\n\n## Education\n### Coding Bootcamp — Northcoders\n2022\n\n## Skills\n- HTML and CSS\n- JavaScript'],
  invoice: ['an invoice from a dog walker for a week of walks', 'from: Happy Paws Walking\nfrom_address: 3 Park View, York\nto: Mrs Shaw\nto_address: 9 Elm Close, York\nnumber: 0107\ndate: 3 March\ndue: 17 March\ncurrency: £\ntax: none\npayment: Bank transfer, sort code 11-22-33, account 44556677', '| Description | Qty | Price |\n| --- | --- | --- |\n| One-hour dog walk | 5 | 12 |'],
  menu: ['a menu for a Sunday brunch', 'title: Sunday Brunch\nsubtitle: 10am – 1pm', '## Plates\n**Eggs Benedict** — poached eggs, ham and hollandaise on a muffin\n**Pancakes** — maple syrup and berries\n\n## Drinks\n**Fresh orange juice**'],
  recipe: ['a recipe for pancakes', 'title: Fluffy Pancakes\nserves: 4\nprep: 10 minutes\ncook: 15 minutes\ndifficulty: easy', '## Ingredients\n- 200g self-raising flour\n- 2 eggs\n- 300ml milk\n\n## Method\n1. Whisk everything into a smooth batter.\n2. Cook spoonfuls in a hot pan until golden on both sides.\n\n## Tips\nRest the batter for 10 minutes.'],
  flyer: ['a poster for a lost cat', 'headline: Lost Cat\nsubhead: Have you seen Biscuit?\ndate: since Monday 2 June\ntime: none\nplace: around Mill Lane\nprice: none\ncontact: 07700 900222\naction: Please call if you see him', '- Ginger tom with a white chest\n- Very friendly\n- Wearing a blue collar'],
  certificate: ['a swimming certificate for Ella', 'title: Swimming Certificate\nrecipient: Ella Jones\nreason: for swimming 25 metres on her own\ndate: 6 June\npresented_by: Mr Davies\nrole: Swimming Teacher\norganisation: Hillside Primary School', ''],
  letter: ['a letter asking the council to fix a broken street light', 'from_name: Joe Bloggs\nfrom_address: 12 Oak Street, Bristol, BS1 2AB\nto_name: Highways Team\nto_address: Bristol City Council, College Green, Bristol, BS1 5TR\ndate: 2 March\nsubject: Broken street light on Oak Street', 'Dear Highways Team,\n\nThe street light outside 12 Oak Street has not worked for three weeks. Please could you repair it.\n\nYours faithfully,\nJoe Bloggs'],
  itinerary: ['a day in Paris', 'title: A Day in Paris\ndestination: Paris\ndates: Saturday 12 April\ntravellers: none', '## Day 1 — Classic Paris\n- 09:00 Coffee and croissants by the Seine\n- 11:00 The Louvre\n- 19:00 Dinner in Montmartre'],
  agenda: ['an agenda for a book club meeting', 'title: Book Club\ndate: Thursday 5 June\ntime: 19:00\nplace: The Library Café\nchair: Sue', "1. Welcome — Sue — 5 minutes\n2. Discussion of this month's book — everyone — 40 minutes\n3. Choose next month's book — Sue — 10 minutes"],
  cover: ['an annual report cover for a charity', 'organisation: Brightwater Trust\ntitle: Annual Report\nyear: 2025\nsubtitle: Clean water for 40,000 more families\ntagline: Water changes everything', '## Contents\n1. Chair\'s welcome — 3\n2. Our year in numbers — 5\n3. Where we work — 8\n4. Financial statements — 14\n\n## At a glance\n- 40,000 — families reached\n- 312 — wells built'],
  article: ['a magazine feature on a seaside bakery', 'section: Food & Drink\ntitle: The Bakery at the End of the Pier\nstandfirst: In a Cornish fishing town, one family has baked the same loaf every morning for ninety years.\nbyline: Hannah Moore\nimage: Morning light over the bakery counter', 'The first loaves come out at four, long before the boats go out. Jen Treloar has worked these ovens since she was twelve.\n\n> We bake for the fishermen first. Everyone else can wait.\n\n## A family recipe\nThe sourdough starter is older than the pier itself.\n\n[Image: Jen Treloar shaping loaves at dawn]'],
  planner: ['a weekly meal plan for two', 'title: Our Week of Dinners\nsubtitle: Week of 3 March', '| Day | Breakfast | Lunch | Dinner |\n| --- | --- | --- | --- |\n| Monday | Porridge | Soup and bread | Chicken stir fry |\n| Tuesday | Yoghurt and fruit | Leftover stir fry | Spaghetti bolognese |\n| Wednesday | Toast | Jacket potatoes | Fish pie |'],
  businesscard: ['business cards for a plumber', 'name: Dan Reid\ntitle: Plumber and Heating Engineer\ncompany: Reid Plumbing\nphone: 07700 900333\nemail: dan@reidplumbing.example\nwebsite: reidplumbing.example\naddress: 5 Mill Road, Derby\ntagline: No job too small', ''],
};

/** What the model is told for a form: an example of it, then to write the one asked for. `kind`: the file it becomes. */
export function formNote(form, kind, revise = false) {
  const f = FORMS[form];
  if (!f) return '';
  const [about, head, body] = EXAMPLES[form];
  const file = kind === 'docx' ? 'a Word document' : 'a PDF';
  const what = revise ? `Write the whole ${f.name} again with this change` : `Write the ${f.name} asked for`;
  return `\n\n(${what}. It starts with a header of fields between --- lines, then ${f.body}. For example, ${about}:\n---\ntype: ${form}\n${head}\n---\n${body}\n\nFill each field from the request above, not from this example: a short [placeholder] in brackets where the request doesn't say, or none where a field doesn't apply. Say nothing about how to make, style, save or print it: this reply is turned into ${file} as it is.)`;
}

/** The form's default look, where the request asked for none (a card's or an invitation's comes from its words). */
export const formLook = (form) => FORMS[form]?.look ?? null;

/**
 * The header's keys written for the model (chat-model.js's reply `force`): the opening ---, the type and the first
 * key at the start, each next key where a value's line ends, and the closing --- after the last, so the header is
 * always whole and in order, whatever a small model would have written; the model writes only the values.
 */
export function forcer(form) {
  const f = FORMS[form];
  if (!f) return null;
  const keys = f.fields.map(([k]) => k);
  let next = 0, done = false;
  const force = (text) => {
    if (done) return null;
    if (!text) return `---\ntype: ${form}\n${keys[next++]}:`;
    if (!text.endsWith('\n')) return null;
    if (next < keys.length) return `${keys[next++]}:`;
    done = true;
    return '---\n';
  };
  // Straight after a key, a value (or "none"), not a new line: left to itself the 0.8B left every value empty.
  force.noBreak = (text) => !done && text.endsWith(':');
  return force;
}
