// Stands in for chat-worker.js in the tests: the same messages, with no model. It answers every question with
// REPLY a few characters at a time, and FOLLOW_UPS after it when asked for them. A question asking for a long
// answer gets LONG instead, slowly, so there is time to scroll while it is written, and a stop ends it there. A
// question asked again (Retry) gets AGAIN. "fail" in a question gets an error once. Packages chosen by the user
// (`pin`) skip the router, and `private` reports keeping every package as the worker does.
const REPLY = 'Dense sourdough is usually **underproofed**.\n\n1. Let it rise longer, somewhere warm.\n2. Feed your starter the day before.';
const FOLLOW_UPS = ['How warm should the kitchen be?', 'How do I know my starter is ready?', 'Can I use bread flour?'];
const LONG = Array.from({ length: 60 }, (_, i) => `Paragraph ${i + 1}: keep the dough warm and give it time to rise.`).join('\n\n');
const AGAIN = 'Second try: let it **rise longer** somewhere warm.';
// A question asking for code gets a code block.
const CODE = 'Like this:\n\n```\nprint("hello")\n```\n\nThat prints hello.';
// A question asking for a web page gets one in three blocks: HTML naming its stylesheet and script, the CSS, and
// JavaScript that logs, changes the page and then fails on its line 3.
const WEB = 'Here is a page:\n\n```html\n<!DOCTYPE html>\n<html>\n<head>\n  <link rel="stylesheet" href="style.css">\n</head>\n<body>\n  <h1 id="hi">Hello</h1>\n  <script src="script.js"></script>\n</body>\n</html>\n```\n\n```css\nh1 {\n  color: rgb(200, 0, 0);\n}\n```\n\n```js\nconsole.log("ready", { n: 1 });\ndocument.getElementById("hi").textContent += "!";\nmissing();\n```\n\nSave the three files side by side.';
// A question asking for a counter gets a page whose button does nothing (its script fails as it loads), and a
// working one when the page asks again because it tried that one (`tried`, or the failing one sent back to be mended); "stubborn": the failing one every time.
const COUNTER = (works) => 'A counter:\n\n```html\n<button id="add">Add</button>\n<p id="n">0</p>\n<script>\n' + (works ? '' : 'nothing.here();\n')
  + 'let count = 0;\ndocument.getElementById("add").addEventListener("click", () => { document.getElementById("n").textContent = ++count; });\n</script>\n```';
// A question asking for options gets three versions of a page, each its own HTML block.
const OPTIONS = [1, 2, 3].map((n) => `Option ${n}:\n\n\`\`\`html\n<p id="v">Version ${n}</p>\n\`\`\``).join('\n\n');
// A document (documents.js): a question for a letter gets one, with a heading, a list and a table.
// A reply in the layout schema (schema.js), for a request about an operations review: tiles with changes, a table
// that says how things stand, inline styles and a link.
const SCHEMA = '---\ntype: report\nlook: modern\n---\n# Halcyon Q3 Review\nA record quarter\n\n::: stats\n- A$4.56M | Revenue | ▲ A$0.16M vs target\n- 58.6% | Gross margin | ▼ 3.4 pts\n:::\n\n## Summary\n\nRevenue reached **A$4.56M**, see [the data](https://example.com).\n\n| KPI | Change | Status |\n|---|---|---|\n| Revenue | +18.8% | On track |\n| Margin | −1.4 pts | Off track |\n';
const LETTER = '# Cover letter\n\nDear **Ms Lee**,\n\nI am writing to apply for the gardener role.\n\n- Five years of planting\n- A clean licence\n\n| Year | Role |\n| --- | --- |\n| 2024 | Head gardener |\n\nYours sincerely,\nSam';
// The model the worker said it runs (base.json's entry): `packages: false`, it answers alone.
let baseSent = null;
// The published packages the router knows (its `choices`).
const CHOICES = ['cooking', 'law', 'parenting'].map((d) => ({ domain: d, name: `${d}-r2` }));
let loading = null, context = 16384, stopped = false, failed = false;
// Whether the model can think first (helpers.mjs's openChat `thinks`): as the real one, it ignores `thinking` if not.
const THINKS = false;
// Each question's text and how many times it was asked.
const asked = new Map();
const post = (m) => self.postMessage(m);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Half the model in 40 pieces a few ms apart (a download reports every piece it reads), a pause (so the page can be
// seen downloading), then the rest: 300 ms in all, as the voice tests' waits expect.
function load(n) {
  context = n ?? context;
  loading ??= (async () => {
    for (let i = 1; i <= 40; i++) {
      post({ type: 'progress', got: Math.round((112780612 * i) / 40), total: 225561224 });
      await sleep(4);
    }
    await sleep(140);
    post({ type: 'progress', got: 225561224, total: 225561224 });
    post({ type: 'ready', ms: 1200, context, maxContext: 65536, gpu: false, thinks: THINKS });
  })();
  return loading;
}

// As chat-worker.js: one of base.json's `others` chosen in the settings takes the site's model's place.
function chosen(b, model) {
  const other = model && b.others?.find((o) => o.path === model);
  return other ? { ...b, packages: true, ...other, chosen: other.path, site: b.model, sitePath: b.path, siteBytes: b.bytes } : b;
}

self.onmessage = async ({ data: m }) => {
  if (m.type === 'init') post(baseSent = chosen({ type: 'base', bytes: 225561224, model: 'HuggingFaceTB/SmolLM2-360M-Instruct', path: 'models/test-model.bin', cached: false }, m.model));
  else if (m.type === 'load') load(m.context);
  else if (m.type === 'context') {
    context = m.context;
    post({ type: 'context', context, maxContext: 65536 });
  }
  else if (m.type === 'stop') stopped = true;
  // The request check's questions beside the conversation (code/world.js): the list, a test for each line, the judge.
  // The request check of an answer found on the web (code/world.js): its list, then its judging (a link not met
  // until the answer cites one).
  else if (m.type === 'side' && /^You write acceptance checks for things found on the web/.test(m.system)) post({ type: 'side', id: m.id, text: 'The answer names linen shorts.\nThe answer gives a link to the shorts.' });
  else if (m.type === 'side' && /^You check an answer found on the web/.test(m.system)) post({ type: 'side', id: m.id, text: /gives no link to any page|the page it was read from/.test(m.user) ? '1. MET\n2. NOT MET' : '1. MET\n2. MET' });
  // Whether a question needs the web (web-browse.js's WEB_NEED_SYSTEM): one about a named person does.
  else if (m.type === 'side' && /^Decide whether a message can only be answered properly by looking something up/.test(m.system)) post({ type: 'side', id: m.id, text: /Tom Cruise/.test(m.user) ? 'YES' : 'NO' });
  // A message that goes on from a web answer, written out whole (web-browse.js's FOLLOW_SYSTEM).
  else if (m.type === 'side' && /^A person is asking an assistant that looks things up on the web/.test(m.system)) post({ type: 'side', id: m.id, text: /Earlier request: Find linen shorts and tell me the price\./.test(m.user) && /in blue/.test(m.user) ? 'Find blue linen shorts and tell me the price.' : 'nothing' });
  // The model browsing (chat/web-browse.js): a search first, then an answer citing the page's first thing for sale.
  else if (m.type === 'side' && /^You find things on the web/.test(m.system)) post({ type: 'side', id: m.id, text: /No page is open yet/.test(m.user) ? 'FIND linen shorts' : /Linen Shorts/.test(m.user) ? (/req check/.test(m.user) && !/checked against what was asked/.test(m.user) ? 'ANSWER There are Linen Shorts for $35.' : 'ANSWER The Linen Shorts are $35 [1], or $20 on sale.') : 'GO 1' });
  else if (m.type === 'side') post({ type: 'side', id: m.id, text: /^You write acceptance checks/.test(m.system) ? 'The program adds two numbers.\nThe program takes one number from another.'
    : /^You write tests/.test(m.system) ? '```js\ncheck(1, async () => sum(1, 2) === 3);\ncheck(2, async () => typeof minus === "function" && minus(3, 1) === 2);\n```' : "1. CAN'T TELL\n2. CAN'T TELL" });
  else if (m.type === 'private') {
    post({ type: 'private', state: 'downloading', got: 0, total: 9353000, count: 13 });
    await sleep(100);
    post({ type: 'private', state: 'ready', total: 9353000, count: 13 });
  }
  else if (m.type === 'ask') {
    stopped = false;
    await load();
    // The format judge (chat-model.js's formatOf), where the page asks: a handout or worksheet is a Word document.
    // With `forms` (a model answering alone), the form too: a card is a card.
    const alone = baseSent?.packages === false;
    if (m.decide && (alone || m.decide.might)) {
      const card = alone && /\bcard\b/i.test(m.chat.at(-1));
      const kind = card ? 'pdf' : /\b(handout|worksheet)\b/i.test(m.chat.at(-1)) ? 'docx' : 'chat', form = card ? 'card' : null;
      post({ type: 'format', id: m.id, kind, form, ms: 1 });
      if (kind !== 'chat') m.document = { kind, revise: false, card: !!m.decide.card, form };
    }
    if (/fail/i.test(m.chat.at(-1)) && !/tests of it failed/.test(m.chat.at(-1)) && !failed) {
      failed = true;
      post({ type: 'error', id: m.id, message: 'the router answered 503' });
      return;
    }
    // As chat-worker.js: a document in the layout schema is written by the documents package, a change to one asked
    // of it as a new request (`fresh`), not a change to one part.
    const doc = m.document;
    // Tools (tools.js), where the page lets the model call them: "what time" calls check_time, whose result names the
    // time zone the page sent, and the turn is the base model's, unrouted (as chat-worker.js).
    // "a timer for N seconds" sets one ending then, for what "for the <x>" names (or none); "roll" rolls a die.
    const q = m.chat.at(-1), secs = Number(q.match(/(\d+) seconds?/)?.[1] ?? 0), label = q.match(/for the (\w+)/)?.[1] ?? 'Timer';
    const tooled = m.tools && /what time|\btimer\b|\broll\b/i.test(q);
    if (tooled) {
      const call = /\btimer\b/i.test(q) ? { name: 'timer', args: { when: `${secs} seconds` }, result: `A timer is set: it rings in ${secs} seconds.`, timer: { label, end: Date.now() + secs * 1000, ms: secs * 1000 } }
        : /\broll\b/i.test(q) ? { name: 'random', args: { request: 'd20' }, result: 'Rolled a 20-sided die: 17.' }
        : { name: 'check_time', args: {}, result: `Monday, 9 November 2026, 14:05 (${m.facts?.timeZone ?? 'no time zone sent'})` };
      post({ type: 'tools', id: m.id, calls: [call], ms: 4 });
    }
    else if (m.packages && !m.pin && doc?.schema && (!doc.revise || (!doc.part && doc.asks?.length)) && doc.kind !== 'svg' && doc.kind !== 'xlsx') {
      post({ type: 'route', id: m.id, ms: 1, scores: [], picks: [{ domain: 'docschema', name: 'docschema-r2', path: 'packs/docschema-r2-test', bytes: 802398, status: 'from the cache' }], choices: CHOICES, pinned: null, docs: true, fresh: !!doc.revise });
    } else if (m.packages && m.pin) {
      const pick = CHOICES.find((c) => c.domain === m.pin);
      post({ type: 'route', id: m.id, ms: 1, scores: [], picks: pick ? [{ ...pick, path: `packs/${pick.name}-test`, status: 'from the cache' }] : [], choices: CHOICES, pinned: m.pin });
    } else if (m.packages) {
      // The router asked over the network, as the worker's resource timing reports it.
      post({ type: 'net', path: '/route', bytes: 412, ms: 30 });
      post({ type: 'route', id: m.id, ms: 12, threshold: 0.43, scores: [{ domain: 'cooking', score: 0.433 }, { domain: 'parenting', score: 0.425 }, { domain: 'chitchat', score: 0.421 }],
        picks: [{ domain: 'cooking', name: 'cooking-r2', path: 'packs/cooking-r2-test', bytes: 719517, status: 'downloaded 0.72 MB in 0.3 s' }], choices: CHOICES, here: !!m.onDevice });
    } else post({ type: 'route', id: m.id, off: true });
    // "compact" in a question stands for a conversation that outgrew the context; "remember" answers with the
    // summary the page sent back.
    if (/compact/i.test(m.chat.at(-1))) {
      post({ type: 'compacting', id: m.id });
      post({ type: 'compacted', id: m.id, memo: { summary: 'The user asked about sourdough.', quotes: [m.chat[0]], upTo: m.chat.length - 1 } });
    }
    const long = /long answer/i.test(m.chat.at(-1));
    // "slowly": written at about 6 tokens a second.
    const slow = /slowly/i.test(m.chat.at(-1));
    // "live": written over about six seconds, to watch it come (time for the code page to load in a cold browser).
    const paced = /\blive\b/i.test(m.chat.at(-1));
    const key = `${m.chat.length}:${m.chat.at(-1)}`, times = (asked.get(key) ?? 0) + 1;
    asked.set(key, times);
    // A document with a form (forms.js): its header filled, then its body; it says which form it was asked for.
    const FORMED = { invitation: '---\ntype: invitation\nevent: wedding\nnames: Jayden & Conchita\ndate: Saturday 14 June\ntime: 3pm\nplace: The Old Boathouse\nrsvp: by 1 May\n---\nrequest the pleasure of your company',
      letter: `---\ntype: letter\nfrom_name: Sam\nto_name: Ms Lee\nsubject: Cover letter\n---\n${LETTER}` };
    const formed = m.document?.form && !m.document.revise ? FORMED[m.document.form] ?? `---\ntype: ${m.document.form}\ntitle: A ${m.document.form}\n---\nIts text.` : null;
    // A follow-up about a document (documents.js): the document again, its title saying the kind of file asked for.
    // A picture (the svg kind): an SVG in a code block, redrawn blue when asked to change ("nothing": no SVG at all).
    // A picture is asked of the drawing package by name, without thinking: otherwise no picture comes.
    const drawable = m.pin === 'svg' && !m.thinking;
    // Asked in the layout schema (the page's ?schema=1), it answers in it: so a test sees the page asked.
    // An essay in the schema: long enough that a change to one part of it is asked of that part alone; that part
    // asked for, its rewrite (documents.js's partOf).
    const P = 'The alliance system bound the great powers together, so that a quarrel in the Balkans could not stay local for long. ';
    const ESSAY = `---\ntype: essay\nlook: plain\n---\n# The Causes of the War\n\n${P.repeat(6)}\n\n## Alliances\n${P.repeat(14)}\n\n## Militarism\n${P.repeat(14)}\n\n## Conclusion\n${P.repeat(4)}\n\n## References\n- Clark, C. (2012). *The Sleepwalkers*. Allen Lane.`;
    // A seating plan written without its header, as the 2B wrote one.
    const SEATING = '# Seating Plan for Dinner Party\n\n## Table 1\n- Guest 1\n- Guest 2\n\n## Table 2\n- Guest 3\n- Guest 4\n\n## Table 3\n- Guest 5\n- Guest 6';
    // A page sent back to be mended (chat-app.js's checkReply: "Please fix it" after the failing reply): the request it was for.
    const mended = /Please fix it and give me the whole corrected code/.test(m.chat.at(-1)) && m.chat.length >= 3 ? m.chat.at(-3) : null;
    let reply = tooled ? (/\btimer\b/i.test(q) ? 'A timer is set.' : /\broll\b/i.test(q) ? 'You rolled a **17**.' : 'It is **14:05** on Monday, 9 November 2026.') : m.document?.schema && /seating plan/i.test(m.chat.at(-1)) && !m.document.revise ? SEATING : m.document?.schema && m.document.part ? 'This essay argues that the alliances turned a local crisis into a general war.' : m.document?.schema && /\bessay\b/i.test(m.chat.at(-1)) && m.document.kind !== 'svg' ? ESSAY : m.document?.schema && m.document.kind !== 'svg' && !m.document.form ? (m.document.revise && m.document.asks?.length && m.packages ? SCHEMA.replace('look: modern', 'look: party') : SCHEMA) : formed ?? (m.document?.kind === 'svg' && (/\bnothing\b/i.test(m.chat.at(-1)) || !drawable) ? "I can't draw that." : m.document?.kind === 'svg' ? `Here it is:\n\n\`\`\`svg\n<svg viewBox="0 0 200 120"><rect width="200" height="120" fill="#9cd"/><circle cx="100" cy="60" r="40" fill="${m.document.revise ? '#33f' : '#fa0'}"/></svg>\n\`\`\`` : m.document?.revise ? `# Camp checklist ${m.document.kind}\n\nOne week outdoors\n\n- [ ] Tent\n- [x] Stove` : /remember/i.test(m.chat.at(-1)) ? `Remembered (${m.memo?.upTo}): ${m.memo?.summary}` : long ? LONG : /\bnode program\b/i.test(mended ?? m.chat.at(-1)) ? 'For Node:\n\n```javascript\nconst fs = require("fs");\nconst order = { high: 0 };\nconst a = "high";\nfs.writeFileSync("o.json", JSON.stringify(order));\nconsole.log(order[a' + (mended !== null ? '' : '!') + ']);\n```' : /\bsorting script\b/i.test(mended ?? m.chat.at(-1)) ? 'Here:\n\n```javascript\nconst order = { high: 0 };\nconst b = "high";\nconsole.log(order[b' + (mended !== null ? '' : '!') + ']);\nif (typeof module !== "undefined" && module.exports) module.exports = { order };\n```' : /\bsum function\b/i.test(mended ?? m.chat.at(-1)) ? 'A function:\n\n```js\nfunction sum(a, b) { return a + b; }\n' + (mended !== null ? '' : 'missing.thing();\n') + 'console.log(sum(1, 2));\n```' : /\bcounter\b/i.test(mended ?? m.chat.at(-1)) ? COUNTER((m.tried || mended !== null) && !/stubborn/i.test(mended ?? m.chat.at(-1))) : /\bweb page\b/i.test(m.chat.at(-1)) ? WEB : /\boptions\b/i.test(m.chat.at(-1)) ? OPTIONS : /\bcode\b/i.test(m.chat.at(-1)) ? CODE : /\bletter\b/i.test(m.chat.at(-1)) ? LETTER : /operations review/i.test(m.chat.at(-1)) ? SCHEMA : times > 1 ? AGAIN : REPLY);
    // Asked to think first: its thoughts, a few words at a time, before the reply.
    // (Auto: it "decides" by the question: a greeting or thanks needs none.)
    const auto = m.thinking === 'auto' && !/^(hi|hello|hey|thanks)\b/i.test(m.chat.at(-1));
    if ((m.thinking === true || auto) && THINKS) {
      for (const t of ['The user asks', 'The user asks about dense bread.', 'The user asks about dense bread. Proofing is the usual cause.']) {
        post({ type: 'thinking', id: m.id, text: t });
        await sleep(20);
      }
    }
    for (let n = 8; n < reply.length; n += long ? 40 : 8) {
      post({ type: 'text', id: m.id, text: reply.slice(0, n) });
      if (long) await new Promise((r) => setTimeout(r, 30));
      if (slow) await new Promise((r) => setTimeout(r, 330));
      if (paced) await new Promise((r) => setTimeout(r, 80));
      if (stopped) {
        reply = reply.slice(0, n);
        break;
      }
    }
    // About four characters a token.
    post({ type: 'done', id: m.id, text: reply, tokens: 31, ms: 1550, used: Math.ceil([...m.chat, reply].join('').length / 4), context });
    if (m.followUps) {
      await new Promise((r) => setTimeout(r, 50));
      post({ type: 'followups', id: m.id, questions: FOLLOW_UPS.filter((q) => q !== m.chat.at(-1)) });
    }
  }
};
