// Stands in for chat-worker.js in the tests: the same messages, with no model. It answers every question with
// REPLY a few characters at a time, and FOLLOW_UPS after it when asked for them. A question asking for a long
// answer gets LONG instead, slowly, so there is time to scroll while it is written, and a stop ends it there.
const REPLY = 'Dense sourdough is usually **underproofed**.\n\n1. Let it rise longer, somewhere warm.\n2. Feed your starter the day before.';
const FOLLOW_UPS = ['How warm should the kitchen be?', 'How do I know my starter is ready?', 'Can I use bread flour?'];
const LONG = Array.from({ length: 60 }, (_, i) => `Paragraph ${i + 1}: keep the dough warm and give it time to rise.`).join('\n\n');
let loading = null, context = 2048, stopped = false;
const post = (m) => self.postMessage(m);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Half the model, a pause (so the page can be seen downloading), then the rest.
function load(n) {
  context = n ?? context;
  loading ??= (async () => {
    post({ type: 'progress', got: 112780612, total: 225561224 });
    await sleep(300);
    post({ type: 'progress', got: 225561224, total: 225561224 });
    post({ type: 'ready', ms: 1200, context, maxContext: 4096, gpu: false });
  })();
  return loading;
}

self.onmessage = async ({ data: m }) => {
  if (m.type === 'init') post({ type: 'base', bytes: 225561224, model: 'HuggingFaceTB/SmolLM2-360M-Instruct', path: 'models/test-model.bin', cached: false });
  else if (m.type === 'load') load(m.context);
  else if (m.type === 'context') {
    context = m.context;
    post({ type: 'context', context, maxContext: 4096 });
  }
  else if (m.type === 'stop') stopped = true;
  else if (m.type === 'ask') {
    stopped = false;
    await load();
    if (m.packages) {
      post({ type: 'route', id: m.id, ms: 12, threshold: 0.43, scores: [{ domain: 'cooking', score: 0.433 }, { domain: 'parenting', score: 0.425 }, { domain: 'chitchat', score: 0.421 }],
        picks: [{ domain: 'cooking', name: 'cooking-r2', path: 'packs/cooking-r2-test', bytes: 719517, status: 'downloaded 0.72 MB in 0.3 s' }] });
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
    let reply = /remember/i.test(m.chat.at(-1)) ? `Remembered (${m.memo?.upTo}): ${m.memo?.summary}` : long ? LONG : REPLY;
    for (let n = 8; n < reply.length; n += long ? 40 : 8) {
      post({ type: 'text', id: m.id, text: reply.slice(0, n) });
      if (long) await new Promise((r) => setTimeout(r, 30));
      if (slow) await new Promise((r) => setTimeout(r, 330));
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
