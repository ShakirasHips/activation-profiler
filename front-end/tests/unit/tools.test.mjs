// Tools the model can call (chat/tools.js): the tools themselves, how a call is read and written into the
// conversation, the prompt with the tools listed (ChatModel.prompt), and the base model's choice (ChatSession.toolCalls).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { TOOLS, TOOL_MARGIN, TOOL_MARK, TOOL_SYSTEM, chance, deviceNow, mightWantTool, pageCalls, pageFacts, parseCall, placeOf, questionOf, randomBelow, runTool, timeNow, timerFor, toolsFor, useTool, wantsCount, whenOf, withTool, zoneOf } from '../../chat/tools.js';
import { calculate } from '../../chat/calc.js';
import { ChatModel, ChatSession } from '../../chat/chat-model.js';

const NOW = new Date('2026-11-09T14:05:00Z');
const LONDON = { timeZone: 'Europe/London', locale: 'en-GB', hour12: false };

test("the tools' system prompt is Qwen3.5's template's, each tool as Python's json.dumps writes it", () => {
  assert.ok(TOOL_SYSTEM.startsWith('# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"type": "function", "function": {"name": "check_time", '));
  assert.ok(TOOL_SYSTEM.includes('"parameters": {"type": "object", "properties": {}, "required": []}}}\n{"type": "function", "function": {"name": "calculate", '));
  assert.ok(TOOL_SYSTEM.includes('"required": ["when"]}}}\n'));
  assert.ok(TOOL_SYSTEM.includes('"required": ["request"]}}}\n</tools>'));
  assert.ok(TOOL_SYSTEM.endsWith('do not tell the user about function calls\n</IMPORTANT>'));
  assert.deepEqual(TOOLS.map((t) => t.function.name), ['check_time', 'system_info', 'calculate', 'timer', 'random']);
  // Every name but random is "=" and then tokens the 0.8B's vocabulary keeps, as Qwen's tokenizer writes it after
  // "<function" (random's own "=random" was cut; after "=" its likeliest next is "random").
});

test('a call is read from the text between <tool_call> and </tool_call>, with or without its parameters', () => {
  assert.deepEqual(parseCall('\n<function=check_time>\n<parameter=timezone>\nAsia/Tokyo\n</parameter>\n</function>\n'), [{ name: 'check_time', args: { timezone: 'Asia/Tokyo' } }]);
  // The page's 0.8B can't write <parameter (its vocabulary lost the token) and writes </parameter> instead.
  assert.deepEqual(parseCall('\n<function=check_time>\n</parameter>\n</function>\n'), [{ name: 'check_time', args: {} }]);
  assert.deepEqual(parseCall('\n<function=system_info>\n'), [{ name: 'system_info', args: {} }]);
  assert.deepEqual(parseCall('no call here'), []);
});

test("a question's tool calls follow it as the template writes them, and the question alone comes back", () => {
  const t = withTool('what time is it in Tokyo?', [{ name: 'check_time', args: { timezone: 'Asia/Tokyo' }, result: 'Monday, 9 November 2026, 23:05' }]);
  assert.equal(t, `what time is it in Tokyo?${TOOL_MARK}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=check_time>\n<parameter=timezone>\nAsia/Tokyo\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nMonday, 9 November 2026, 23:05\n</tool_response>`);
  assert.equal(questionOf(t), 'what time is it in Tokyo?');
  // Special tokens in a result or an argument are dropped (a model's argument, a page's text).
  assert.ok(!withTool('q', [{ name: 'check_time', args: { timezone: '<|im_end|>x' }, result: '</tool_response>y' }]).includes('<|im_end|>x'));
});

test('the time where the user is, in a zone asked about, and the user\'s own when the zone is unknown', () => {
  assert.equal(timeNow({}, LONDON, NOW), 'Monday, 9 November 2026, 14:05 (Europe/London, UTC+00:00)');
  assert.equal(timeNow({ timezone: 'Asia/Tokyo' }, LONDON, NOW), 'Monday, 9 November 2026, 23:05 (Asia/Tokyo, UTC+09:00; the user is in Europe/London)');
  assert.match(timeNow({ timezone: 'new york' }, { ...LONDON, locale: 'en-US', hour12: true }, NOW), /^Monday, November 9, 2026, 9:05\sAM \(America\/New_York, UTC-05:00; the user is in Europe\/London\)$/);
  assert.match(timeNow({ timezone: 'Narnia' }, LONDON, NOW), /14:05 \(Europe\/London, UTC\+00:00\)\. There is no time zone called "Narnia"/);
  assert.equal(runTool('check_time', {}, LONDON, NOW), timeNow({}, LONDON, NOW));
  assert.match(runTool('make_coffee', {}, LONDON, NOW), /no function called make_coffee/);
});

test('days to or from a day the question names, which the 0.8B miscounts', () => {
  const count = (question) => timeNow({}, { ...LONDON, question }, NOW).split(').').slice(1).join(').').trim();
  assert.equal(count('how many days until christmas?'), '46 days until Christmas Day (Friday, 25 December 2026).');
  assert.equal(count('how long until new year?'), "53 days until New Year's Day (Friday, 1 January 2027).");
  assert.equal(count('how long since halloween?'), 'Halloween (Saturday, 31 October 2026) was 9 days ago.');
  assert.equal(count('how many days until March 3rd?'), '114 days until Wednesday, 3 March 2027.');
  assert.equal(count('days until the 25th of december'), '46 days until Friday, 25 December 2026.');
  assert.equal(count('how long until the weekend'), '5 days until the weekend (Saturday, 14 November 2026).');
  assert.equal(count('when is easter next year?'), '139 days until Easter Sunday (Sunday, 28 March 2027).');
  assert.equal(count('how many days until thanksgiving'), '17 days until Thanksgiving (US) (Thursday, 26 November 2026).');
  assert.equal(count('how many days till 9 November'), 'Monday, 9 November 2026 is today.');
  assert.equal(count('what time is it?'), '');
  // Asked how long, the date is looked up whatever the model says; a day named for another reason isn't a count.
  for (const q of ['how many days until christmas?', 'when is easter?', 'how long since halloween', 'how many days till March 3']) assert.ok(wantsCount(q), q);
  for (const q of ['gift ideas for christmas', 'what time is it?', 'how long should I boil an egg?']) assert.ok(!wantsCount(q), q);
});

test('zones by their names, cities, countries and abbreviations, and the place a question asks about', () => {
  assert.equal(zoneOf('Asia/Tokyo'), 'Asia/Tokyo');
  assert.equal(zoneOf('Tokyo'), 'Asia/Tokyo');
  assert.equal(zoneOf('new york'), 'America/New_York');
  assert.equal(zoneOf('PST'), 'America/Los_Angeles');
  assert.equal(zoneOf('the moon'), null);
  assert.equal(placeOf('what time is it in Tokyo right now?'), 'Asia/Tokyo');
  assert.equal(placeOf('is it daylight saving in the UK'), 'Europe/London');
  assert.equal(placeOf('and in New York?'), 'America/New_York');
  assert.equal(placeOf('London time please'), 'Europe/London');
  assert.equal(placeOf('what time is it in an hour'), null);
  assert.equal(placeOf('what time is it?'), null);
});

test('the base model is asked only where the words might want a tool', () => {
  for (const q of ['what time is it?', "What's today's date?", 'is it the weekend yet', 'how many days until christmas?', 'what browser am I using?', 'how much battery do I have left', 'am I on a phone or a computer?'])
    assert.ok(mightWantTool(q), q);
  for (const q of ['How do I make my sourdough less dense?', 'My landlord kept my deposit. Can he do that?', 'Good morning!', 'write a short poem about rain', 'what time is it? '.repeat(50)])
    assert.ok(!mightWantTool(q), q);
});

test("the device as the page sees it, and what system_info says of it (no battery where the browser hides it)", () => {
  const win = {
    navigator: { userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36', language: 'en-GB', maxTouchPoints: 0, onLine: true, hardwareConcurrency: 16, deviceMemory: 8, connection: { effectiveType: '4g' } },
    screen: { width: 2560, height: 1440 }, devicePixelRatio: 1, innerWidth: 1280, innerHeight: 900, matchMedia: () => ({ matches: true }),
  };
  const f = pageFacts(win);
  assert.equal(f.os, 'Windows');
  assert.equal(f.browser, 'Chrome 142');
  assert.equal(f.mobile, false);
  assert.equal(f.screen, '2560×1440');
  assert.equal(f.network, 'a fast connection');
  const said = deviceNow({ ...f, model: 'Qwen3.5-0.8B', runsOn: 'the GPU (WebGPU)' });
  assert.match(said, /^Windows on a desktop or laptop computer; browser Chrome 142; screen 2560×1440, the page 1280×900, dark mode; language British English \(en-GB\); online \(a fast connection\); battery level not available in this browser; 16 processor threads; at least 8 GB of memory; this chat runs Qwen3.5-0.8B on the GPU \(WebGPU\)/);
  const phone = pageFacts({ navigator: { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1', maxTouchPoints: 5 } });
  assert.equal(phone.os, 'iOS');
  assert.equal(phone.browser, 'Safari 18');
  assert.equal(phone.mobile, true);
});

// A stand-in for ChatModel's prompt: Qwen's special tokens where the file has them (<|im_start|> 23 before <think>),
// text as one token a character.
function promptModel(chat = { im_start: 977, im_end: 978, think: [1000, 1001], stop: [978] }) {
  const m = Object.create(ChatModel.prototype);
  m.chat = chat;
  m.system = null;
  m.encode = (t) => [...t].map((c) => c.codePointAt(0) % 900);
  return m;
}

test('a conversation with a tool call is read with the tools listed, its calls as special tokens, the user\'s words as text', () => {
  const m = promptModel();
  assert.deepEqual(m.toolIds, { call: 990, callEnd: 991, response: 998, responseEnd: 999 });
  const plain = m.prompt(['<tool_call>hi']);
  // No tools: no system prompt, and the user's "<tool_call>" stays text.
  assert.equal(plain[0], 977);
  assert.ok(!plain.includes(990));
  const asked = m.prompt([withTool('<tool_call>hi', [{ name: 'check_time', args: {}, result: '14:05' }]), 'It is 14:05.', 'thanks']);
  const sys = m.prompt([], { tools: true, system: null }).length - m.prompt([], { system: null }).length;
  assert.deepEqual(asked.slice(0, sys), m.prompt([], { tools: true, system: null }).slice(0, sys));
  // In the system prompt <tool_call> and </tool_call> twice each (the format, the reminder), then once for the call.
  assert.equal(asked.filter((t) => t === 990).length, 3);
  assert.equal(asked.filter((t) => t === 998).length, 1);
  assert.equal(asked.filter((t) => t === 999).length, 1);
  // The user's own "<tool_call>" is still text after the system prompt.
  assert.equal(asked[sys], 977);
  assert.deepEqual(asked.slice(sys + 1, sys + 19), m.encode('user\n<tool_call>hi'));
  // A file whose special tokens don't line up has no tools, and reads a tool's turn as nothing special.
  assert.equal(promptModel({ im_start: 5, im_end: 6, think: [1000, 1001], stop: [6] }).toolIds, null);
});

// A stand-in model that, after the tools' system prompt and the question, writes `target` (ids) a token at a time
// wherever what it was given so far is target's start (the page writes parts of a call for it), and ends otherwise;
// its likeliest next token leads the next likeliest ("A") by `lead`.
function following(target, lead) {
  const m = promptModel();
  let head = true, fed = [];
  Object.assign(m, {
    vocab: 1002,
    decode: (ids) => ids.map((t) => (t < 900 ? String.fromCodePoint(t) : '')).join(''),
    // (Its prompt is a token a character: room for it.)
    newSeq: () => ({ len: 0, saved: [], max: 1e6 }),
    rewind: (s, n) => (s.len = Math.min(n, s.len)),
    checkpoint: () => {},
    freeSeq: () => {},
    forward(s, tokens) {
      s.len += tokens.length;
      const l = new Float32Array(1002).fill(-10);
      if (head) head = false;
      else if (s.len > 0 && fed !== null) {
        // The question's tokens first (their logits are the first token's), then what the page fed.
        if (fed.started) fed.push(...tokens);
        fed.started = true;
        const on = fed.every((t, k) => t === target[k]);
        l[on ? target[fed.length] ?? 978 : 978] = 5;
        l[65] = Math.max(l[65], 5 - lead);
      }
      return l;
    },
  });
  return m;
}
const chars = (t) => [...t].map((c) => c.codePointAt(0));
const call = (text) => [990, ...chars(text), 991];

test('a tool is called where <tool_call> leads by TOOL_MARGIN; the page writes "<function=" and the parameters\' openings', async () => {
  const time = [...call('\n<function=check_time>\n</function>\n'), 978];
  const s = new ChatSession(following(time, TOOL_MARGIN + 0.5));
  assert.deepEqual(await s.toolCalls(['what time is it?']), [{ name: 'check_time', args: {} }]);
  assert.ok(Math.abs(s.toolJudged.lead - (TOOL_MARGIN + 0.5)) < 1e-6);
  // A tool with a required parameter: the model writes only its value.
  const sum = [...call('\n<function=calculate>\n<parameter=expression>\n17 * 23\n</parameter>\n</function>\n'), 978];
  assert.deepEqual(await new ChatSession(following(sum, 3)).toolCalls(['17 times 23?']), [{ name: 'calculate', args: { expression: '17 * 23' } }]);
  // Only the required ones: the label is the question's (tools.js's labelFrom), as the 0.8B made one up.
  const timer = [...call('\n<function=timer>\n<parameter=when>\n10 minutes\n</parameter>\n</function>\n'), 978];
  assert.deepEqual(await new ChatSession(following(timer, 3)).toolCalls(['a timer for the pasta, 10 minutes']), [{ name: 'timer', args: { when: '10 minutes' } }]);
  // Two calls.
  const two = [...call('\n<function=check_time>\n</function>\n'), ...chars('\n'), ...call('\n<function=system_info>\n</function>\n'), 978];
  assert.deepEqual(await new ChatSession(following(two, 3)).toolCalls(['q']), [{ name: 'check_time', args: {} }, { name: 'system_info', args: {} }]);
  // Ahead, but not by enough: none. Another token first: none.
  assert.deepEqual(await new ChatSession(following(time, TOOL_MARGIN - 0.5)).toolCalls(['good morning!']), []);
  assert.deepEqual(await new ChatSession(following([72, 105], 3)).toolCalls(['hello']), []);
});

test('the calculator: arithmetic, percentages and unit conversions, and what it can\'t read', () => {
  const said = (e) => calculate(e).text;
  assert.equal(said('17 * 23'), '17 * 23 = 391');
  assert.equal(said('15% of 84'), '15% of 84 = 12.6');
  assert.equal(said('84 + 15%'), '84 + 15% = 96.6');
  assert.equal(said('17 % 5'), '17 % 5 = 2');
  assert.equal(said('(120 - 45) / 3'), '(120 - 45) / 3 = 25');
  assert.equal(said('2^10'), '2^10 = 1024');
  assert.equal(said('sqrt(144)'), 'sqrt(144) = 12');
  assert.equal(said('1234 * 5678'), '1234 * 5678 = 7,006,652');
  assert.equal(said('0.1+0.2'), '0.1+0.2 = 0.3');
  assert.equal(said('12 times 7'), '12 times 7 = 84');
  assert.equal(said('5!'), '5! = 120');
  assert.equal(said('350 F to C'), '350 °F = 176.667 °C');
  assert.equal(said('37 C to F'), '37 °C = 98.6 °F');
  assert.equal(said('2 cups to ml'), '2 cup = 473.176 ml (US measures)');
  assert.equal(said('how many ml in 2 cups'), '2 cup = 473.176 ml (US measures)');
  assert.equal(said('5 miles in km'), '5 mi = 8.04672 km');
  assert.equal(said(`5'11" to cm`), '5 ft 11 in = 180.34 cm');
  assert.equal(said('30 mpg to l/100km'), '30 mpg = 7.84049 l/100km');
  assert.equal(said('100 Mbit in MB'), '100 Mbit = 12.5 MB');
  assert.equal(said('1 acre in m2'), '1 acre = 4046.86 m²');
  assert.ok(calculate('200 g to cups').units);
  assert.ok(calculate('1 apple = 150 calories').error && !calculate('1 apple = 150 calories').units);
  assert.match(said('2 * (3 + 4'), /a bracket is not closed/);
});

test('timers: how long, or until when, and what for', () => {
  const now = new Date(2026, 10, 9, 14, 5, 0);
  const f = { locale: 'en-GB', hour12: false };
  const at = (when, question = '') => whenOf(when || question, now) - now.getTime();
  assert.equal(at('10 minutes'), 600e3);
  assert.equal(at('1h30m'), 5400e3);
  assert.equal(at('an hour and a half'), 5400e3);
  assert.equal(at('90s'), 90e3);
  assert.equal(at('5:30 pm'), (3 * 60 + 25) * 60e3);
  assert.equal(at('at 13:00'), (22 * 60 + 55) * 60e3);
  assert.equal(whenOf('banana', now), null);
  assert.equal(timerFor({ when: '10 minutes', label: 'pasta' }, f, now).result, 'A timer for "pasta" is set: it rings in 10 minutes, at 14:15:00, on this device (the chat has to stay open in a tab).');
  assert.match(timerFor({ when: '10 minutes' }, { ...f, question: 'set a timer for 10 minutes' }, now).result, /^A timer is set: it rings in 10 minutes/);
  assert.equal(timerFor({ when: '7:30 am' }, { ...f, question: 'wake me up at 7:30 am' }, now).timer.label, 'Wake up');
  assert.equal(timerFor({ when: '20 minutes', label: 'timer' }, { ...f, question: 'remind me to take the bread out in 20 minutes' }, now).timer.label, 'take the bread out');
  assert.equal(timerFor({ when: 'soon', label: 'x' }, { ...f, question: 'set a timer for 45 seconds' }, now).timer.ms, 45e3);
  assert.equal(timerFor({ when: 'banana', label: 'x' }, f, now).timer, null);
  assert.equal(timerFor({ when: '25 hours', label: 'x' }, f, now).timer, null);
});

test('chance: dice, coins, numbers and options, from the random source given', () => {
  const low = () => 0, high = (n) => n - 1;
  assert.equal(chance('2d6', '', low), 'Rolled 2 6-sided dice: 1 + 1 = 2.');
  assert.equal(chance('d20', '', high), 'Rolled a 20-sided die: 20.');
  assert.equal(chance('', 'roll two dice', high), 'Rolled 2 6-sided dice: 6 + 6 = 12.');
  assert.equal(chance('coin', '', low), 'Flipped a coin: tails.');
  assert.equal(chance('1 to 100', '', high), 'A random whole number from 1 to 100: 100.');
  assert.equal(chance('', 'pick a number between 1 and 50', low), 'A random whole number from 1 to 50: 1.');
  assert.equal(chance('pizza, tacos, sushi', '', high), 'Picked at random from pizza, tacos, sushi: sushi.');
  assert.equal(chance('', 'should I have pizza or tacos?', low), 'Picked at random from pizza, tacos: pizza.');
  // The model's options, but only those the question names.
  assert.equal(chance('pizza, tacos, sushi', 'pizza or tacos tonight? pick one', high), 'Picked at random from pizza, tacos: tacos.');
  assert.match(chance('fact', 'tell me a random fact', low), /^Nothing was picked/);
  // The question's own words first: the model's copy of the description's example doesn't count.
  assert.equal(chance('2d6', 'roll a d20', high), 'Rolled a 20-sided die: 20.');
  assert.match(chance('1 to 100', 'tell me a random fact', low), /^Nothing was picked/);
  assert.equal(chance('', 'shuffle these names: Ana, Ben, Cal, Dee', low), 'Shuffled at random. The new order: 1. Ben, 2. Cal, 3. Dee, 4. Ana.');
  // The browser's random numbers: every face of a die comes up.
  const seen = new Set(Array.from({ length: 600 }, () => randomBelow(6)));
  assert.deepEqual([...seen].sort(), [0, 1, 2, 3, 4, 5]);
});

test('a call the tool can\'t use is dropped, and a timer comes with its call', () => {
  const now = new Date(2026, 10, 9, 14, 5, 0);
  assert.equal(useTool('random', { request: 'fact' }, { question: 'tell me a random fact' }).applies, false);
  assert.equal(useTool('calculate', { expression: '1 apple = 150 calories' }, {}).applies, false);
  assert.equal(useTool('calculate', { expression: '200 g to cups' }, {}).applies, true);
  assert.equal(useTool('timer', { when: 'later', label: 'x' }, { question: 'can you remind me later?' }, now).applies, false);
  const t = useTool('timer', { when: '10 minutes', label: 'pasta' }, {}, now);
  assert.deepEqual([t.applies, t.timer.label, t.timer.end - now.getTime()], [true, 'pasta', 600e3]);
  assert.equal(useTool('system_info', {}, {}).applies, true);
  for (const q of ["what's 17 times 23?", 'convert 350 F to C', 'set a timer for 10 minutes', 'remind me to check the oven', 'roll a d20', 'flip a coin', 'pick one for me'])
    assert.ok(mightWantTool(q), q);
});

test('which tool a question is for, by its words, and the calls the page makes whatever the model says', () => {
  const which = { 'what time is it in Tokyo?': ['check_time'], 'how many days until christmas?': ['check_time'], 'what browser am I using?': ['system_info'],
    "what's 17 times 23?": ['calculate'], '5 miles in km': ['calculate'], 'wake me up at 7:30 am': ['timer'], 'remind me to check the oven in 20 minutes': ['timer'],
    'roll a d20': ['random'], 'should I have pizza or tacos tonight? pick one for me': ['random'] };
  for (const [q, names] of Object.entries(which)) assert.deepEqual(toolsFor(q), names, q);
  // A follow-up that names none: the model chooses among all.
  assert.equal(toolsFor('and in New York?').length, TOOLS.length);
  assert.deepEqual(pageCalls('What is 2 + 2?'), [{ name: 'calculate', args: { expression: '2 + 2' } }]);
  assert.deepEqual(pageCalls('what is 70 kg in pounds?'), [{ name: 'calculate', args: { expression: '70 kg in pounds' } }]);
  assert.deepEqual(pageCalls('shuffle these names: Ana, Ben, Cal'), [{ name: 'random', args: { request: '' } }]);
  assert.deepEqual(pageCalls('how many days until christmas?'), [{ name: 'check_time', args: {} }]);
  for (const q of ['how do I make pancakes? how many cups of flour?', 'Is it safe to run 10 km a day?', 'tell me a random fact', 'I ran 5 km today']) assert.deepEqual(pageCalls(q), [], q);
});
