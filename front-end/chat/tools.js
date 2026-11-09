// Tools the model can call (2026-11-09; the user: "add tooling to the page so the model can know the time and
// whatever it can get access to"): the date and time (here or in another time zone), and the device and browser the
// chat runs in (system, browser, screen, light or dark, language, network, battery, the model and where it runs).
// The same day (the user: "lets do calculator and unit conversion and timers and randompicks"): a calculator with unit
// conversions (calc.js), timers that ring on the device (the page keeps them: chat-app.js), and dice, coins, numbers
// and choices at random. Everything is worked out in the browser and nothing is sent anywhere.
//
// Qwen3.5 calls tools in its own format: the tools are listed in the system prompt (TOOL_SYSTEM, the words of its
// chat template), it answers <tool_call><function=name><parameter=key>value</parameter></function></tool_call>, and
// the result comes back as a user turn of <tool_response>…</tool_response> before it writes its answer. Asked with the
// tools listed, the 0.8B called the right one for 9 of 10 questions about the time or the device ("what time is it in
// Tokyo right now?" with timezone Asia/Tokyo) and none for 9 others (sourdough, a landlord, a poem, quicksort's time
// complexity); given the result as Qwen's tool response it answered from it ("It is currently 14:05 on Monday,
// November 9, 2026"), where told it in a note after the question it doubted it ("this date is in the future relative
// to the current real-world date") (docs/chat.md, *Tools*).
//
// The packages learnt without a system prompt, so the tools aren't in what a reply reads unless one was called: the
// base model is asked first, the tools listed (ChatSession.toolCalls, as Think on Auto is), whether the question
// wants one, and only where the page's word lists say it might (`mightWantTool`): its first token is <tool_call> or
// not. A conversation where a tool was called is read with the tools listed from then on, each call and its result
// in the turn it was made (`withTool`).

export const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'check_time',
      description: "Today's date, the time now and the day of the week where the user is (or in another time zone). Use it for anything about now, today, this week or year, or how long until or since a date.",
      parameters: { type: 'object', properties: { timezone: { type: 'string', description: 'An IANA time zone such as Asia/Tokyo, only if the user asks about somewhere else' } }, required: [] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'system_info',
      description: "The user's device and browser: operating system, browser, language, screen, light or dark mode, battery, network, and the model this chat runs on.",
      parameters: { type: 'object', properties: {}, required: [] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'calculate',
      description: 'Work out arithmetic, percentages and unit conversions exactly. Use it for every sum or conversion.',
      parameters: { type: 'object', properties: { expression: { type: 'string', description: 'Such as 17 * 23, 15% of 84, sqrt(2), 350 F to C or 2 cups to ml' } }, required: ['expression'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'timer',
      description: 'Set a timer or reminder that rings on this device after a while or at a time.',
      parameters: { type: 'object', properties: { when: { type: 'string', description: 'How long from now (10 minutes, 1 hour 30 minutes) or a time (5:30 pm)' }, label: { type: 'string', description: 'What it is for, in a few words' } }, required: ['when'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'random',
      description: 'Roll dice, flip a coin, pick a random number or choose at random among options.',
      parameters: { type: 'object', properties: { request: { type: 'string', description: 'Such as 2d6, coin, 1 to 100, or the options to choose from, separated by commas' } }, required: ['request'] },
    },
  },
];

// As Jinja's `tojson` writes them in the chat template (Python's json.dumps: ", " and ": " between items).
function pyJson(v) {
  if (Array.isArray(v)) return `[${v.map(pyJson).join(', ')}]`;
  if (v && typeof v === 'object') return `{${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`).join(', ')}}`;
  return JSON.stringify(v);
}

// Qwen3.5's chat template's words for a system prompt with tools (its special tokens as text: ChatModel.encodeSpecial).
export const TOOL_SYSTEM = '# Tools\n\nYou have access to the following functions:\n\n<tools>' + TOOLS.map((t) => `\n${pyJson(t)}`).join('') + '\n</tools>'
  + '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>'
  + '\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>';

// Between a question and its tool call in a turn of the conversation as the worker gives it to ChatModel.prompt: the
// question is the user's words (read as text), what follows is the call and its result in the template's tokens.
export const TOOL_MARK = '\u{10FFFD}';

// The special tokens a tool turn is written with (ChatModel.encodeSpecial reads them as tokens there, and only there).
export const SPECIALS = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>'];
const unspecial = (s) => SPECIALS.reduce((t, x) => t.replaceAll(x, ''), String(s));
import { calculate } from './calc.js';

/** The calls (<function=…> blocks, the text between <tool_call> and </tool_call>) as [{ name, args }]. */
export function parseCall(text) {
  const calls = [];
  for (const [, name, body] of String(text).matchAll(/<function=([\w.-]+)>([\s\S]*?)(?:<\/function>|$)/g)) {
    const args = {};
    for (const [, k, v] of body.matchAll(/<parameter=([\w.-]+)>\n?([\s\S]*?)\n?<\/parameter>/g)) args[k] = v.trim();
    calls.push({ name, args });
  }
  return calls;
}

/** `question` with the tool calls made for it and their results (`done`: [{ name, args, result }]): the user's turn,
 *  the assistant's calls and the results, as Qwen's template writes them, for ChatModel.prompt. */
export function withTool(question, done) {
  const call = ({ name, args }) => `<tool_call>\n<function=${unspecial(name)}>\n${Object.entries(args).map(([k, v]) => `<parameter=${unspecial(k)}>\n${unspecial(v)}\n</parameter>\n`).join('')}</function>\n</tool_call>`;
  const calls = done.map(call).join('\n');
  const results = done.map((d) => `\n<tool_response>\n${unspecial(d.result)}\n</tool_response>`).join('');
  return `${question}${TOOL_MARK}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n${calls}<|im_end|>\n<|im_start|>user${results}`;
}

/** The question of a turn, without the tool calls made for it. */
export const questionOf = (turn) => String(turn).split(TOOL_MARK)[0];

// Where the base model is asked whether a tool is wanted: messages that mention the time, a date, the device or its
// browser. Others are answered at once (asking costs a forward pass over the question, a fraction of a second, more on
// a phone). Long messages (pasted text or code) aren't asked.
const MIGHT = new RegExp([
  String.raw`\b(time|times|clock|o'?clock|date|dates|today|tonight|tomorrow|yesterday|weekend|weekday|week|month|year|hour|hours|minutes?|ago|since|until|till|til|calendar|timezone|time ?zone|utc|gmt|dst|daylight saving)\b`,
  String.raw`\b(what|which) day\b|\bday of the week\b|\bdays? (until|till|til|left|since|to go|before)\b|\bright now\b|\bnow\?|\bcurrent(ly)?\b|\bhow long (until|till|since|ago)\b`,
  String.raw`\b(christmas|xmas|halloween|easter|thanksgiving|new year'?s?|birthday|holiday|holidays|season)\b`,
  String.raw`\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b`,
  String.raw`\b(device|browser|phone|mobile|computer|laptop|desktop|tablet|battery|charging|screen|resolution|display|operating system|os|windows|mac|macos|linux|android|iphone|ipad|ios|chrome|chromium|firefox|safari|edge|opera)\b`,
  String.raw`\b(online|offline|internet|wi-?fi|network|connection|dark mode|light mode|dark theme|language|locale|gpu|cpu|webgpu|memory|ram|processor|cores?)\b`,
  String.raw`\b(where am i|my location|where i am|what model|which model|running on|are you running)\b`,
  // Sums and conversions.
  String.raw`\d\s*[-+*/x×÷^%]\s*[\d(.]|%|\b(calculate|calculator|plus|minus|times|multiplied|divided|percent|percentage|squared|cubed|square root|sqrt|factorial|sum of|average of|tip|split the bill)\b`,
  String.raw`\b(convert|conversion|how many \w+ (in|are in|is)|km|kilomet\w*|miles?|metres?|meters?|feet|foot|inch(es)?|cm|mm|yards?|kg|kilos?|grams?|pounds?|lbs?|ounces?|oz|stone|lit(re|er)s?|ml|cups?|tablespoons?|teaspoons?|tbsp|tsp|gallons?|pints?|quarts?|celsius|fahrenheit|kelvin|mph|km/h|kph|acres?|hectares?|calories|kcal|joules?|kwh|psi|horsepower|mpg|bytes?|mb|gb|tb)\b|°`,
  // Timers and reminders.
  String.raw`\b(timer|timers|remind|reminder|alarm|countdown|wake me|alert me|ping me)\b`,
  // Chance.
  String.raw`\b(roll|rolls|dice|die|d\d+|coin|flip|toss|heads|tails|random|randomly|pick|choose|decide for me|shuffle|lottery|raffle)\b`,
].join('|'), 'i');
export const mightWantTool = (text) => String(text).length <= 600 && MIGHT.test(String(text));

// Which tool a question is for, by its words: the model says whether to call one (ChatSession.toolCalls) and the page
// which, where the words name only one kind. Left to choose by its first token among all five the 0.8B called
// check_time for "roll a d20", "5 miles in km" and "What is 2 + 2?" ("check" leads after "<function=" for nearly any
// question, 21-26 against "random" 21, "calculate" 23), and with the names Qwen writes as "=get…" it couldn't reach
// the others, whose own tokens ("=set", "=random") the vocabulary lost. Where the words name several (time and a
// timer: "remind me in 20 minutes") it chooses among those, and among all where they name none ("and in New York?").
const KINDS = {
  check_time: new RegExp(String.raw`\b(what time|the time|time is it|time now|time in|time zone|timezone|what day|which day|day of the week|day is it|today'?s date|what date|the date|date today|what year|which year|what month|days? (until|till|til|left|since|to go|before)|how long (until|till|til|since|ago)|weekend yet|is it (mon|tues|wednes|thurs|fri|satur|sun)day|utc|gmt|daylight saving|right now|when is (christmas|xmas|easter|halloween|thanksgiving|new year))\b`, 'i'),
  system_info: new RegExp(String.raw`\b(device|browser|phone|mobile|computer|laptop|desktop|tablet|battery|charging|screen|resolution|display|operating system|os|windows|mac|macos|linux|android|iphone|ipad|ios|chrome|chromium|firefox|safari|edge|opera|online|offline|internet|wi-?fi|network|connection|dark mode|light mode|dark theme|language|locale|gpu|cpu|webgpu|memory|ram|processor|cores?|where am i|what model|which model|running on|are you running)\b`, 'i'),
  calculate: new RegExp([
    String.raw`\d\s*[-+*/x×÷^%]\s*[\d(.]|%|\b(calculate|calculator|plus|minus|times|multiplied|divided|percent|percentage|squared|cubed|square root|sqrt|factorial|sum of|average of|tip|split the bill)\b`,
    String.raw`\b(convert|conversion|how many \w+ (in|are in|is)|km|kilomet\w*|miles?|metres?|meters?|feet|foot|inch(es)?|cm|mm|yards?|kg|kilos?|grams?|pounds?|lbs?|ounces?|oz|stone|lit(re|er)s?|ml|cups?|tablespoons?|teaspoons?|tbsp|tsp|gallons?|pints?|quarts?|celsius|fahrenheit|kelvin|mph|km/h|kph|acres?|hectares?|calories|kcal|joules?|kwh|psi|horsepower|mpg|bytes?|mb|gb|tb)\b|°`,
  ].join('|'), 'i'),
  timer: /\b(timer|timers|remind|reminder|alarm|countdown|wake me|alert me|ping me)\b/i,
  random: /\b(roll|rolls|dice|die|d\d+|coin|flip|toss|heads|tails|random|randomly|pick|choose|decide for me|shuffle|lottery|raffle)\b/i,
};

/** The tools `question`'s words are for (KINDS), or all of them where they name none. */
export function toolsFor(question) {
  const q = String(question ?? '');
  const named = Object.keys(KINDS).filter((k) => KINDS[k].test(q));
  // A count of days is the clock's, whatever else the words name ("how many days until christmas?").
  if (wantsCount(q) && !named.includes('check_time')) named.push('check_time');
  return named.length ? named : Object.keys(KINDS);
}

// How far <tool_call> must lead the model's next likeliest first token (ChatSession.toolCalls). On the page's 4-bit
// 0.8B it led by 2.0-5.0 on the ten questions about the time or the device, and by 0.95-1.36 where it shouldn't have
// called one ("Good morning!", "What's a good time of year to visit Japan?", "What GPU do I need to play games?").
export const TOOL_MARGIN = 1.5;

// --- The tools themselves ---------------------------------------------------------------------------------------

// Names people and the model use for places, where an IANA zone isn't given.
const ZONES = {
  utc: 'UTC', gmt: 'UTC', zulu: 'UTC', uk: 'Europe/London', britain: 'Europe/London', england: 'Europe/London', scotland: 'Europe/London', ireland: 'Europe/Dublin',
  france: 'Europe/Paris', germany: 'Europe/Berlin', spain: 'Europe/Madrid', italy: 'Europe/Rome', netherlands: 'Europe/Amsterdam', cet: 'Europe/Paris', cest: 'Europe/Paris',
  bst: 'Europe/London', japan: 'Asia/Tokyo', jst: 'Asia/Tokyo', korea: 'Asia/Seoul', 'south korea': 'Asia/Seoul', china: 'Asia/Shanghai', beijing: 'Asia/Shanghai',
  india: 'Asia/Kolkata', ist: 'Asia/Kolkata', delhi: 'Asia/Kolkata', 'new delhi': 'Asia/Kolkata', mumbai: 'Asia/Kolkata', bangalore: 'Asia/Kolkata',
  australia: 'Australia/Sydney', aest: 'Australia/Sydney', aedt: 'Australia/Sydney', canberra: 'Australia/Sydney', 'new zealand': 'Pacific/Auckland', nz: 'Pacific/Auckland',
  wellington: 'Pacific/Auckland', usa: 'America/New_York', us: 'America/New_York', est: 'America/New_York', edt: 'America/New_York', et: 'America/New_York',
  washington: 'America/New_York', 'washington dc': 'America/New_York', boston: 'America/New_York', miami: 'America/New_York', atlanta: 'America/New_York',
  cst: 'America/Chicago', cdt: 'America/Chicago', texas: 'America/Chicago', dallas: 'America/Chicago', houston: 'America/Chicago', mst: 'America/Denver',
  mdt: 'America/Denver', pst: 'America/Los_Angeles', pdt: 'America/Los_Angeles', pt: 'America/Los_Angeles', california: 'America/Los_Angeles',
  'san francisco': 'America/Los_Angeles', seattle: 'America/Los_Angeles', canada: 'America/Toronto', brazil: 'America/Sao_Paulo', 'rio de janeiro': 'America/Sao_Paulo',
  russia: 'Europe/Moscow', egypt: 'Africa/Cairo', 'south africa': 'Africa/Johannesburg', 'cape town': 'Africa/Johannesburg', uae: 'Asia/Dubai',
  singapore: 'Asia/Singapore', thailand: 'Asia/Bangkok', vietnam: 'Asia/Ho_Chi_Minh', hanoi: 'Asia/Bangkok', philippines: 'Asia/Manila', indonesia: 'Asia/Jakarta',
  bali: 'Asia/Makassar', mexico: 'America/Mexico_City', hawaii: 'Pacific/Honolulu', alaska: 'America/Anchorage', israel: 'Asia/Jerusalem', 'tel aviv': 'Asia/Jerusalem',
  turkey: 'Europe/Istanbul', 'hong kong': 'Asia/Hong_Kong', taiwan: 'Asia/Taipei',
};

let zoneNames = null;
const validZone = (z) => {
  try {
    return new Intl.DateTimeFormat('en-GB', { timeZone: z }).resolvedOptions().timeZone;
  } catch {
    return null;
  }
};

/** The IANA zone a name means ("Asia/Tokyo", "Tokyo", "new york", "PST"), or null. */
export function zoneOf(name) {
  const s = String(name ?? '').trim();
  if (!s) return null;
  const key = s.toLowerCase().replace(/\s+time$/, '').replace(/[_-]/g, ' ').replace(/\s+/g, ' ');
  if (ZONES[key]) return ZONES[key];
  if (s.includes('/') || /^(utc|gmt|etc)/i.test(s)) {
    const z = validZone(s.replace(/\s+/g, '_'));
    if (z) return z;
  }
  // A city: the last part of a zone's name.
  if (!zoneNames) {
    zoneNames = new Map();
    try {
      for (const z of Intl.supportedValuesOf('timeZone')) zoneNames.set(z.split('/').pop().toLowerCase(), z);
    } catch {}
  }
  const hit = zoneNames.get(key.split(/,\s*/)[0].replace(/ /g, '_'));
  return hit ?? (s.includes('/') || /\s/.test(s) ? null : validZone(s));
}

/**
 * The zone of a place a question asks about ("what time is it in Tokyo right now?", "the time in the UK", "Sydney
 * time"), or null. The page's 0.8B calls check_time without its timezone: its vocabulary, cut to the tokens English
 * uses, lost Qwen's <parameter token, so after <function=check_time> it writes </parameter> instead (the 2B's and 4B's
 * keep every ASCII token).
 */
export function placeOf(text) {
  const words = String(text).replace(/[?!.,;:"()]+/g, ' ').split(/\s+/).filter(Boolean);
  const at = (j, n) => (j + n <= words.length ? zoneOf(words.slice(j, j + n).join(' ')) : null);
  for (let i = 0; i < words.length; i++) {
    if (!/^(in|at|for|over)$/i.test(words[i])) continue;
    const j = /^the$/i.test(words[i + 1] ?? '') ? i + 2 : i + 1;
    for (let n = 3; n >= 1; n--) {
      const z = at(j, n);
      if (z) return z;
    }
  }
  const named = String(text).match(/\b([A-Z][\w.-]*(?: [A-Z][\w.-]*){0,2})(?:'s)? time\b/);
  return named ? zoneOf(named[1]) : null;
}

// The English the dates are written in: the user's own where it is English (en-US: November 9; en-GB: 9 November).
const englishOf = (locale) => (/^en(-|$)/i.test(locale ?? '') ? locale : 'en-GB');

function offsetOf(date, zone) {
  try {
    const part = new Intl.DateTimeFormat('en-GB', { timeZone: zone, timeZoneName: 'longOffset' }).formatToParts(date).find((p) => p.type === 'timeZoneName')?.value;
    if (part) return part === 'GMT' ? 'UTC+00:00' : part.replace('GMT', 'UTC');
  } catch {}
  return '';
}

// Days people count to: [the words, the name, its date in a year (month, day; or a function of the year)].
const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const WEEKDAYS = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];
function easter(y) {
  // The anonymous Gregorian algorithm (Meeus).
  const a = y % 19, b = Math.floor(y / 100), c = y % 100, d = Math.floor(b / 4), e = b % 4, f = Math.floor((b + 8) / 25), g = Math.floor((b - f + 1) / 3);
  const h = (19 * a + b - d - g + 15) % 30, i = Math.floor(c / 4), k = c % 4, l = (32 + 2 * e + 2 * i - h - k) % 7, m = Math.floor((a + 11 * h + 22 * l) / 451);
  return [Math.floor((h + l - 7 * m + 114) / 31), ((h + l - 7 * m + 114) % 31) + 1];
}
const DAYS = [
  [/\bchristmas eve\b|\bxmas eve\b/i, 'Christmas Eve', () => [12, 24]],
  [/\bboxing day\b/i, 'Boxing Day', () => [12, 26]],
  [/\bnew year'?s eve\b/i, "New Year's Eve", () => [12, 31]],
  [/\bchristmas\b|\bxmas\b/i, 'Christmas Day', () => [12, 25]],
  [/\bnew year\b|\bnew year'?s( day)?\b/i, "New Year's Day", () => [1, 1]],
  [/\bhalloween\b/i, 'Halloween', () => [10, 31]],
  [/\bvalentine'?s?\b/i, "Valentine's Day", () => [2, 14]],
  [/\bst\.? patrick'?s?\b|\bsaint patrick'?s?\b/i, "St Patrick's Day", () => [3, 17]],
  [/\bapril fools?'?\b/i, "April Fools' Day", () => [4, 1]],
  [/\b(fourth|4th) of july\b|\bindependence day\b/i, 'Independence Day (US)', () => [7, 4]],
  [/\bthanksgiving\b/i, 'Thanksgiving (US)', (y) => [11, 22 + ((11 - new Date(Date.UTC(y, 10, 1)).getUTCDay()) % 7)]],
  [/\beaster\b/i, 'Easter Sunday', easter],
];

// The day the question counts to or from, if it names one ("how many days until christmas?", "until 3 March", "how
// long since new year", "until friday"): " 46 days until Christmas Day (Friday 25 December 2026)." The 0.8B can't
// count days itself: given only the date it said Christmas was 13 days away on 9 November, given the count it said 46
// (docs/chat.md, *Tools*).
function dayCount(question, today, loc) {
  const q = String(question ?? '');
  const past = /\b(since|ago)\b|\bhow long has it been\b/i.test(q);
  const named = DAYS.find(([re]) => re.test(q));
  let name = null, md = null;
  if (named) {
    name = named[1];
    md = (y) => named[2](y);
  } else {
    const months = MONTHS.join('|');
    const m = q.match(new RegExp(`\\b(${months})\\s+(\\d{1,2})(?:st|nd|rd|th)?\\b`, 'i')) ?? q.match(new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?(${months})\\b`, 'i'));
    if (m && /\b(until|till|til|before|to|since|ago|from|when|how long|how many|countdown)\b/i.test(q)) {
      const [mon, day] = /\d/.test(m[1]) ? [m[2], m[1]] : [m[1], m[2]];
      const month = MONTHS.indexOf(mon.toLowerCase()) + 1, d = Number(day);
      if (d >= 1 && d <= 31) md = () => [month, d];
    }
    const w = !md && q.match(/\b(?:until|till|til|before|to)\s+(?:next\s+|this\s+)?(sunday|monday|tuesday|wednesday|thursday|friday|saturday|the weekend|weekend)\b/i);
    if (w) {
      const target = /weekend/i.test(w[1]) ? 6 : WEEKDAYS.indexOf(w[1].toLowerCase());
      const ahead = (target - new Date(Date.UTC(today.y, today.m - 1, today.d)).getUTCDay() + 7) % 7 || 7;
      const at = new Date(Date.UTC(today.y, today.m - 1, today.d + ahead));
      md = (y) => (y === at.getUTCFullYear() ? [at.getUTCMonth() + 1, at.getUTCDate()] : null);
      name = /weekend/i.test(w[1]) ? 'the weekend' : null;
    }
  }
  if (!md) return '';
  const t0 = Date.UTC(today.y, today.m - 1, today.d);
  const on = (y) => {
    const x = md(y);
    return x ? Date.UTC(y, x[0] - 1, x[1]) : null;
  };
  // The next one (today's counts), or for "since" the last.
  let at = on(today.y);
  if (at == null) at = on(today.y + 1);
  if (past ? at > t0 : at < t0) at = on(today.y + (past ? -1 : 1));
  if (at == null) return '';
  const days = Math.round((at - t0) / 864e5);
  const date = new Intl.DateTimeFormat(loc, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' }).format(new Date(at));
  const what = name ? `${name} (${date})` : date;
  if (days === 0) return ` ${what} is today.`;
  return days > 0 ? ` ${days} ${days === 1 ? 'day' : 'days'} until ${what}.` : ` ${what} was ${-days} ${days === -1 ? 'day' : 'days'} ago.`;
}

/**
 * Whether the question asks how long until or since a day the page can count to ("how many days until christmas?",
 * "when is easter?"): check_time is called for it whatever the model says. In a conversation the 0.8B answered "how many
 * days until christmas?" without calling it, from a date earlier in the conversation: "approximately 13 days".
 */
export function wantsCount(question) {
  const q = String(question ?? '');
  return /\b(how (many|long)|until|till|til|countdown|since|ago|when is|when's|what day is)\b/i.test(q) && q.length <= 300 && dayCount(q, { y: 2026, m: 1, d: 1 }, 'en-GB') !== '';
}

/** check_time: "Monday 9 November 2026, 14:05 (Europe/London, UTC+00:00)", or in the zone asked about, and the days to
 *  or from a day the question (`facts.question`) names. */
export function timeNow(args = {}, facts = {}, now = new Date()) {
  const own = validZone(facts.timeZone) ?? Intl.DateTimeFormat().resolvedOptions().timeZone ?? 'UTC';
  const asked = args.timezone ? zoneOf(args.timezone) : null;
  const zone = asked ?? own;
  const loc = englishOf(facts.locale);
  const date = new Intl.DateTimeFormat(loc, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: zone }).format(now);
  const time = new Intl.DateTimeFormat(loc, { hour: 'numeric', minute: '2-digit', timeZone: zone, ...(facts.hour12 == null ? {} : { hour12: facts.hour12 }) }).format(now);
  const where = asked && asked !== own ? `${zone}, ${offsetOf(now, zone)}; the user is in ${own}` : `${zone}, ${offsetOf(now, zone)}`;
  const missed = args.timezone && !asked ? `. There is no time zone called "${unspecial(args.timezone).slice(0, 40)}", so this is the user's own` : '';
  // Today's date where the zone is, for counting days.
  const p = Object.fromEntries(new Intl.DateTimeFormat('en-GB', { year: 'numeric', month: 'numeric', day: 'numeric', timeZone: zone }).formatToParts(now).map((x) => [x.type, x.value]));
  const count = dayCount(facts.question, { y: Number(p.year), m: Number(p.month), d: Number(p.day) }, loc);
  return `${date}, ${time} (${where})${missed}${count ? `.${count}` : ''}`;
}

function languageName(tag) {
  try {
    return `${new Intl.DisplayNames(['en'], { type: 'language' }).of(tag)} (${tag})`;
  } catch {
    return tag;
  }
}

/** system_info: what the page could see of the device and browser (`facts`, from `pageFacts`), and the model. */
export function deviceNow(facts = {}) {
  const parts = [];
  const kind = facts.mobile ? (facts.tablet ? 'a tablet' : 'a phone') : facts.touch ? 'a computer with a touch screen' : 'a desktop or laptop computer';
  parts.push(`${facts.os ?? 'An unknown system'} on ${kind}`);
  if (facts.browser) parts.push(`browser ${facts.browser}`);
  if (facts.screen) parts.push(`screen ${facts.screen}${facts.window ? `, the page ${facts.window}` : ''}${facts.dark == null ? '' : facts.dark ? ', dark mode' : ', light mode'}`);
  if (facts.locale) parts.push(`language ${languageName(facts.locale)}`);
  if (facts.online != null) parts.push(facts.online ? `online${facts.network ? ` (${facts.network})` : ''}` : 'offline');
  parts.push(facts.battery ? `battery ${Math.round(100 * facts.battery.level)}%${facts.battery.charging ? ', charging' : ', not charging'}` : 'battery level not available in this browser');
  if (facts.cores) parts.push(`${facts.cores} processor threads`);
  if (facts.memory) parts.push(facts.memory >= 8 ? 'at least 8 GB of memory' : `about ${facts.memory} GB of memory`);
  if (facts.model) parts.push(`this chat runs ${facts.model}${facts.runsOn ? ` on ${facts.runsOn}` : ''}, in the browser, on this device`);
  return `${parts.join('; ')}.`;
}

// --- Timers ---------------------------------------------------------------------------------------------------------

const NUMBER_WORDS = { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
  fifteen: 15, twenty: 20, 'twenty five': 25, thirty: 30, 'forty five': 45, forty: 40, fifty: 50, sixty: 60, ninety: 90, 'a couple of': 2, 'a few': 3 };
const words = (t) => String(t).toLowerCase().replace(/-/g, ' ')
  .replace(/\bhalf an? hour\b/g, '30 minutes').replace(/\ban? hour and a half\b/g, '90 minutes').replace(/\b(a )?quarter of an hour\b|\ba quarter hour\b/g, '15 minutes')
  .replace(new RegExp(`\\b(${Object.keys(NUMBER_WORDS).sort((a, b) => b.length - a.length).join('|')})\\b(?=\\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?|dice|coins?)\\b)`, 'g'), (w) => String(NUMBER_WORDS[w]));
const UNIT_MS = { h: 3600e3, hr: 3600e3, hrs: 3600e3, hour: 3600e3, hours: 3600e3, m: 60e3, min: 60e3, mins: 60e3, minute: 60e3, minutes: 60e3, s: 1e3, sec: 1e3, secs: 1e3, second: 1e3, seconds: 1e3 };

/** When `text` ("10 minutes", "1h30m", "an hour and a half", "5:30 pm", "at 17:45", "noon") says a timer rings, after
 *  `now`: its time in ms, or null. A time of day is the next one; at most a day ahead. */
export function whenOf(text, now = new Date()) {
  const t = words(text);
  let ms = 0;
  for (const [, n, u] of t.matchAll(/(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])/g)) ms += Number(n) * UNIT_MS[u];
  if (ms > 0) return ms <= 864e5 ? now.getTime() + ms : null;
  const clock = t.match(/\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)/) ?? t.match(/\b(?:at|by|for|until)\s+(\d{1,2}):(\d{2})\b/) ?? (/\bnoon|midday\b/.test(t) ? [null, '12', '00'] : /\bmidnight\b/.test(t) ? [null, '0', '00'] : null);
  if (!clock) return null;
  let h = Number(clock[1]);
  const min = Number(clock[2] ?? 0), ap = clock[3]?.replace(/\./g, '');
  if (ap === 'pm' && h < 12) h += 12;
  if (ap === 'am' && h === 12) h = 0;
  if (h > 23 || min > 59) return null;
  const at = new Date(now);
  at.setHours(h, min, 0, 0);
  if (at <= now) at.setDate(at.getDate() + 1);
  return at.getTime();
}

const spell = (ms) => {
  const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  const part = (n, w) => (n ? `${n} ${w}${n === 1 ? '' : 's'}` : '');
  return [part(h, 'hour'), part(m, 'minute'), part(r, 'second')].filter(Boolean).join(' ') || '0 seconds';
};

// What a reminder is for, from the question ("remind me to take the bread out in 20 minutes": take the bread out).
function labelFrom(question) {
  const q = String(question ?? '').replace(/[?.!]+$/, '');
  const m = q.match(/\bremind me (?:to |about |that )?(.+?)(?:\s+(?:in|at|after|by|for)\s+[\w:. ]+)?$/i) ?? q.match(/\btimer\b.*?\b(?:for|to)\s+(?:the\s+)?((?!\d)[a-z][\w ']+?)(?:\s+(?:in|for)\s+\d.*)?$/i);
  if (!m && /\bwake me( up)?\b/i.test(q)) return 'Wake up';
  return m?.[1]?.trim().slice(0, 60) || null;
}

/** timer: the timer `args` ask for, or null with why ({ timer: { label, end, ms }, result }). */
export function timerFor(args = {}, facts = {}, now = new Date()) {
  const end = whenOf(args.when, now) ?? whenOf(facts.question, now);
  if (!end) return { timer: null, result: `No timer was set: "${unspecial(args.when ?? '').slice(0, 40)}" isn't a time this page can read (it wants a while, such as 10 minutes, or a time, such as 5:30 pm, within a day).` };
  const given = unspecial(args.label ?? '').trim();
  const label = (given && !/^(timer|reminder|a timer|alarm|none|label)$/i.test(given) && !whenOf(given, now) ? given : labelFrom(facts.question) ?? 'Timer').slice(0, 60);
  const loc = englishOf(facts.locale);
  const at = new Intl.DateTimeFormat(loc, { hour: 'numeric', minute: '2-digit', ...(end - now.getTime() < 3600e3 ? { second: '2-digit' } : {}), ...(facts.hour12 == null ? {} : { hour12: facts.hour12 }) }).format(new Date(end));
  const named = label === 'Timer' ? 'A timer' : `A timer for "${label}"`;
  return { timer: { label, end, ms: end - now.getTime() }, result: `${named} is set: it rings in ${spell(end - now.getTime())}, at ${at}, on this device (the chat has to stay open in a tab).` };
}

// --- Chance --------------------------------------------------------------------------------------------------------

/** A whole number from 0 to n - 1, from the browser's cryptographic random numbers (no bias: values past the last
 *  whole multiple of n are drawn again). */
export function randomBelow(n, source = globalThis.crypto) {
  const cap = Math.floor(2 ** 32 / n) * n, buf = new Uint32Array(1);
  for (;;) {
    source.getRandomValues(buf);
    if (buf[0] < cap) return buf[0] % n;
  }
}

const listOf = (s) => s.split(/\s*(?:,|;|\/|\n|\bor\b|\band\b)\s*/i).map((x) => x.replace(/^(the|a|an)\s+/i, '').replace(/[?.!]+$/, '').trim()).filter((x) => x && x.length <= 60);

/**
 * random: dice ("2d6", "roll two dice"), coins, a number in a range, or one of some options, at random. The question's
 * own words come first, and the model's `request` counts only where the question bears it out: the model copies the
 * description's examples (asked to "roll a d20" it asked for 2d6; for "tell me a random fact", 1 to 100), and adds
 * options of its own ("pizza or tacos": pizza, tacos, sushi). With no question, the request alone.
 */
export function chance(request, question = '', below = randomBelow) {
  const q = words(question ?? ''), r = words(request ?? ''), free = !String(question ?? '').trim();
  const dice = (t) => {
    const m = t.match(/\b(\d+)?\s*d\s?(\d+)\b/) ?? t.match(/\b(?:roll|throw)\s+(?:(\d+)\s+)?(?:a\s+)?(?:dice|die)\b/);
    if (!m && !/\b(dice|die)\b/.test(t)) return null;
    const n = Math.min(Number(m?.[1] ?? 1) || 1, 100), sides = Math.min(Math.max(Number(m?.[2] ?? 6) || 6, 2), 1000);
    const rolls = Array.from({ length: n }, () => 1 + below(sides));
    return n === 1 ? `Rolled a ${sides}-sided die: ${rolls[0]}.` : `Rolled ${n} ${sides}-sided dice: ${rolls.join(' + ')} = ${rolls.reduce((a, b) => a + b, 0)}.`;
  };
  const coin = (t) => {
    if (!/\b(coins?|heads|tails|toss)\b/.test(t)) return null;
    const n = Math.min(Number(t.match(/\b(\d+)\s+coins?\b|\bflip\s+(\d+)/)?.slice(1).find(Boolean) ?? 1), 100);
    const flips = Array.from({ length: n }, () => (below(2) ? 'heads' : 'tails'));
    return n === 1 ? `Flipped a coin: ${flips[0]}.` : `Flipped ${n} coins: ${flips.join(', ')}.`;
  };
  const number = (t) => {
    const m = t.match(/(-?\d+)\s*(?:-|–|to|and|through|\.\.)\s*(-?\d+)/);
    if (m) {
      const [lo, hi] = [Number(m[1]), Number(m[2])].sort((a, b) => a - b);
      if (hi - lo < 1e9) return `A random whole number from ${lo} to ${hi}: ${lo + below(hi - lo + 1)}.`;
    }
    return /\bnumber\b/.test(t) ? `A random whole number from 1 to 100: ${1 + below(100)}.` : null;
  };
  // Options: after a colon, else the words around "or" (the first option as long as the last).
  const optionsOf = (raw) => {
    const t = String(raw ?? '');
    let opts = listOf((t.includes(':') ? t.split(':').slice(1).join(':') : t).replace(/^\s*(?:pick|choose|select|decide)(?: one| between| from| among)?\s*/i, '').replace(/^\s*(?:between|from|among)\s+/i, ''));
    if (opts.length >= 2 && !t.includes(':')) {
      const k = Math.min(3, opts.at(-1).split(/\s+/).length);
      opts[0] = opts[0].split(/\s+/).slice(-k).join(' ');
    }
    return [...new Set(opts)];
  };
  const pickFrom = (opts) => {
    if (opts.length < 2 || opts.length > 50) return null;
    if (/\b(shuffle|order|rank)\b/i.test(q || r)) {
      const o = [...opts];
      for (let i = o.length - 1; i > 0; i--) {
        const j = below(i + 1);
        [o[i], o[j]] = [o[j], o[i]];
      }
      // Numbered, so the reply gives the new order (said as a list, the 0.8B gave back the question's).
      return `Shuffled at random. The new order: ${o.map((x, i) => `${i + 1}. ${x}`).join(', ')}.`;
    }
    return `Picked at random from ${opts.join(', ')}: ${opts[below(opts.length)]}.`;
  };
  if (free) return dice(r) ?? coin(r) ?? number(r) ?? pickFrom(optionsOf(request)) ?? NOTHING;
  // The question's dice, coins or numbers; else the request's of a kind the question asks for.
  const own = dice(q) ?? coin(q) ?? number(q);
  if (own) return own;
  // Options: the request's that the question names, else the question's own.
  const named = optionsOf(request).filter((o) => q.includes(o.toLowerCase()));
  return pickFrom(named) ?? (/\b(or|shuffle|pick|choose)\b|:/.test(q) ? pickFrom(optionsOf(question)) : null) ?? NOTHING;
}
const NOTHING = 'Nothing was picked: say what to pick, such as 2d6, a coin, 1 to 100, or the options.';

/** Whether the question alone makes a pick ("shuffle these names: Ana, Ben, Cal", "roll a d20"): the page then calls
 *  random whatever the model says (it called none for the shuffle). */
export const wantsChance = (question) => KINDS.random.test(String(question ?? '')) && !chance('', question, () => 0).startsWith('Nothing');

/** The sum the question is, where it reads as one by itself ("What is 2 + 2?", "70 kg in pounds", "how many ml in 2
 *  cups"): the page then calls calculate with it whatever the model says. */
export function sumOf(question) {
  const q = String(question ?? '').trim();
  if (!/\d/.test(q) || q.length > 120 || !KINDS.calculate.test(q)) return null;
  const r = calculate(q.replace(/^(please\s+)?(can you\s+)?(convert|calculate|work out|what is|what's|whats|how much is)\s+/i, ''));
  return r.error ? null : q.replace(/^(please\s+)?(can you\s+)?(calculate|work out|what is|what's|whats|how much is)\s+/i, '').replace(/[?.!]+$/, '');
}

/** The calls the page makes for a question whatever the model says: a count of days, a pick, a sum (above). */
export function pageCalls(question) {
  const calls = [];
  if (wantsCount(question)) calls.push({ name: 'check_time', args: {} });
  if (wantsChance(question)) calls.push({ name: 'random', args: { request: '' } });
  const sum = sumOf(question);
  if (sum) calls.push({ name: 'calculate', args: { expression: sum } });
  return calls;
}

/**
 * Calling `name` with `args`, from what the page could see (`facts`, with the question): { result, applies, timer }.
 * A call the tool can't use (`applies` false: nothing to pick, no time to ring at, no sum to read) is dropped and the
 * question answered as if none were asked for: with the tools listed the 0.8B called random for "tell me a random
 * fact" and calculate for "how many calories are in an apple?" ("1 apple = 150 calories").
 */
export function useTool(name, args = {}, facts = {}, now = new Date()) {
  if (name === 'check_time') return { result: timeNow(args, facts, now), applies: true };
  if (name === 'system_info') return { result: deviceNow(facts), applies: true };
  if (name === 'calculate') {
    const r = calculate(args.expression || facts.question);
    return { result: r.text, applies: !r.error || !!r.units };
  }
  if (name === 'timer') {
    const r = timerFor(args, facts, now);
    return { result: r.result, applies: !!r.timer, timer: r.timer };
  }
  if (name === 'random') {
    const result = chance(args.request, facts.question);
    return { result, applies: !result.startsWith('Nothing was picked') };
  }
  return { result: `There is no function called ${unspecial(name).slice(0, 40)}.`, applies: false };
}

/** The result of calling `name` with `args` (useTool's). */
export const runTool = (name, args, facts, now) => useTool(name, args, facts, now).result;

// --- What the page sees (it has the window; the worker doesn't) -------------------------------------------------

function osOf(ua, platform, touch) {
  if (/iPhone|iPod/.test(ua)) return 'iOS';
  if (/iPad/.test(ua) || (/Macintosh/.test(ua) && touch)) return 'iPadOS';
  if (/Android/.test(ua)) return 'Android';
  if (/CrOS/.test(ua)) return 'ChromeOS';
  if (/Windows/.test(ua)) return 'Windows';
  if (/Mac OS X|Macintosh/.test(ua)) return 'macOS';
  if (/Linux/.test(ua)) return 'Linux';
  return platform || null;
}

function browserOf(ua) {
  const tests = [[/Edg(?:e|A|iOS)?\/(\d+)/, 'Edge'], [/OPR\/(\d+)/, 'Opera'], [/SamsungBrowser\/(\d+)/, 'Samsung Internet'], [/FxiOS\/(\d+)/, 'Firefox'],
    [/Firefox\/(\d+)/, 'Firefox'], [/CriOS\/(\d+)/, 'Chrome'], [/Chrome\/(\d+)/, 'Chrome'], [/Version\/(\d+)[\d.]* (?:Mobile\/\S+ )?Safari/, 'Safari']];
  for (const [re, name] of tests) {
    const m = ua.match(re);
    if (m) return `${name} ${m[1]}`;
  }
  return null;
}

// The connection as Chromium describes it: its kind where it says (Android), else how fast it is (effectiveType: "4g"
// is any fast connection, wired or not).
function networkOf(c) {
  if (!c) return null;
  const kind = { wifi: 'Wi-Fi', ethernet: 'wired', cellular: 'mobile data', bluetooth: 'Bluetooth' }[c.type];
  const speed = { '4g': 'fast', '3g': 'slow', '2g': 'very slow', 'slow-2g': 'very slow' }[c.effectiveType];
  return kind ? `${kind}${speed ? `, ${speed}` : ''}` : speed ? `a ${speed} connection` : null;
}

let battery = null;
/** Starts keeping the battery's level where the browser tells it (Chromium), for `pageFacts`. */
export function watchBattery(nav = globalThis.navigator) {
  try {
    nav?.getBattery?.().then((b) => (battery = b), () => {});
  } catch {}
}

/** The device and browser as the page sees them, sent with each question for check_time and system_info. */
export function pageFacts(win = globalThis) {
  const nav = win.navigator ?? {}, ua = nav.userAgent ?? '';
  const touch = (nav.maxTouchPoints ?? 0) > 0;
  const opts = Intl.DateTimeFormat().resolvedOptions();
  let hour12 = null;
  try {
    const hc = new Intl.DateTimeFormat(nav.language, { hour: 'numeric' }).resolvedOptions().hourCycle;
    hour12 = hc ? hc === 'h12' || hc === 'h11' : null;
  } catch {}
  const mobile = (nav.userAgentData?.mobile ?? /Mobi|Android|iPhone|iPad|iPod/.test(ua)) || (/Macintosh/.test(ua) && touch);
  const s = win.screen;
  let dark = null;
  try {
    dark = win.matchMedia?.('(prefers-color-scheme: dark)').matches ?? null;
    const theme = win.document?.documentElement?.dataset?.theme;
    if (theme === 'dark' || theme === 'light') dark = theme === 'dark';
  } catch {}
  return {
    timeZone: opts.timeZone,
    locale: nav.language ?? opts.locale,
    hour12,
    os: osOf(ua, nav.userAgentData?.platform ?? nav.platform, touch),
    browser: browserOf(ua),
    mobile: !!mobile,
    tablet: /iPad|Tablet/.test(ua) || (/Android/.test(ua) && !/Mobile/.test(ua)) || (/Macintosh/.test(ua) && touch),
    touch,
    screen: s ? `${s.width}×${s.height}${win.devicePixelRatio && win.devicePixelRatio !== 1 ? ` at ${Math.round(win.devicePixelRatio * 100) / 100}x` : ''}` : null,
    window: win.innerWidth ? `${win.innerWidth}×${win.innerHeight}` : null,
    dark,
    online: nav.onLine ?? null,
    network: networkOf(nav.connection),
    battery: battery ? { level: battery.level, charging: battery.charging } : null,
    cores: nav.hardwareConcurrency ?? null,
    memory: nav.deviceMemory ?? null,
  };
}
