// The model browsing (chat/web-browse.js): which messages go to the web, the model's line read, the loop against a
// scripted model and relay, and the answer held against what was read.
import test from 'node:test';
import assert from 'node:assert/strict';
import { answerText, browse, claimsOf, parseStep, wantsWeb, webTask } from '../../chat/web-browse.js';

test('messages to go to the web for: /web, a site named, find, buy, a price somewhere; not code or small talk', () => {
  for (const t of ['/web anything at all', 'Find linen shorts at Target Australia and tell me the price.', 'find me a pair of shorts', 'What do Patagonia Baggies shorts cost in Australia?',
    'what is on theiconic.com.au today', 'where can I buy a kettle', 'opening hours of the State Library']) assert.equal(wantsWeb(t), true, t);
  for (const t of ['Write a haiku about ducks.', 'How do I simmer a stock?', 'fix this: ```js\nfetch("https://a.com/x")\n```', 'Make a to-do list page']) assert.equal(wantsWeb(t), false, t);
  assert.equal(webTask('/web  shorts under $40'), 'shorts under $40');
});

test('the model\'s line: one of five verbs, an answer running to the end, anything else nothing', () => {
  assert.deepEqual(parseStep('GO 12'), { verb: 'GO', rest: '12', line: 'GO 12' });
  assert.equal(parseStep('I will search.\nFIND: red shorts').rest, 'red shorts');
  assert.equal(parseStep('ANSWER The shorts are $35 [1].\nThey are linen.').rest, 'The shorts are $35 [1].\nThey are linen.');
  assert.equal(parseStep('Sure, let me look.'), null);
});

test('an answer\'s numbers become links to the last page\'s addresses, and a price on no page read is said so', () => {
  const last = { view: '[1] Linen Shorts | $35', targets: [null, { url: 'https://shop.test/p/a b)' }], host: 'shop.test' };
  const r = answerText('Linen Shorts are $35 [1] and were $50 [9].', last, [last]);
  assert.equal(r.text, 'Linen Shorts are $35 ([shop.test](https://shop.test/p/a%20b%29)) and were $50.\n\n*Not confirmed: $50 was on no page I read.*\n\n*Read on the web: shop.test.*');
  assert.deepEqual(r.unseen, ['$50']);
});

test('the loop: a step a line, the same page not fetched twice, and no answer when the steps run out', async () => {
  const fetched = [];
  const fetcher = async (u) => { fetched.push(new URL(u).searchParams.get('url')); return { ok: false, headers: { get: () => 'ENOTFOUND' } }; };
  const lines = ['FIND shorts', 'FIND shorts', 'OPEN shop.test', 'nonsense', 'GO 4'];
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async () => lines.shift() ?? 'FIND shorts', steps: 6, fetcher });
  assert.equal(r.answer, null);
  assert.deepEqual(fetched, ['https://html.duckduckgo.com/html/?q=shorts', 'https://shop.test']);
  assert.match(r.did[1], /you did this already/);
  assert.match(r.did[3], /none of FIND/);
  assert.match(r.did[4], /leads nowhere/);
  assert.match(r.text, /couldn't find that in 6 steps/);
});

test('a relay that gives no answer ends the browsing at once, and the reply says so', async () => {
  let asked = 0;
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async () => { asked++; return 'FIND shorts'; }, fetcher: async () => { throw new TypeError('Failed to fetch'); } });
  assert.equal(asked, 1);
  assert.match(r.text, /couldn't reach the relay that fetches pages for me \(http:\/\/relay\.test\)/);
});

test('what is recorded of an answer: what it says, what it cites and where, the sites read, a price on no page', () => {
  const last = { view: 'Page: Shop\n[1] Linen Shorts | $35\n[2] Cord Shorts | $49.95', targets: [null, { url: 'https://www.shop.test/p/linen' }, { url: 'https://www.shop.test/p/cord' }], host: 'shop.test' };
  assert.deepEqual(claimsOf('Linen Shorts are $35 [1], were $50.', last, [last, { host: 'gone.test', failed: true }], ['$50']), [
    'The answer says: "Linen Shorts are $35, were $50."', 'The answer gives a link to "Linen Shorts", shown at $35, a page on the site shop.test.', 'Sites read: shop.test.', 'The price $50 in the answer was on no page read.']);
  assert.equal(claimsOf('No idea.', last, [])[1], 'The answer gives no link to any page.');
});

test('with the request check, an answer with something not met goes back to looking; one no closer ends it and the best stays', async () => {
  const lines = ['ANSWER first', 'ANSWER second', 'ANSWER third', 'ANSWER fourth'], judged = [['met', 'not met'], ['met', 'not met'], ['met', 'met']];
  const users = [];
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async (_, user) => { users.push(user); return lines.shift(); },
    check: { list: async () => ['Names shorts.', 'Gives a link.'], judge: async () => judged.shift() } });
  // The second answer met no more than the first: the first stays, and the third is never asked for.
  assert.equal(r.answer, 'first');
  assert.equal(r.check.answers, 2);
  assert.deepEqual(r.check.verdicts, ['met', 'not met']);
  assert.match(users[1], /this does not show: "Gives a link\."/);
  assert.equal(lines.length, 2);
});

test('going round in circles, the model is made to answer from what it has; made to and still searching, the looking ends', async () => {
  const fetcher = async () => ({ ok: false, headers: { get: () => 'ENOTFOUND' } });
  const users = [], lines = ['FIND shorts', 'FIND shorts', 'FIND shorts', ' The pages showed no shorts.'];
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async (_, user) => { users.push(user); return lines.shift(); }, fetcher });
  assert.equal(r.answer, 'The pages showed no shorts.');
  assert.match(users[3], /Your one line must start with ANSWER/);
  const stuck = await browse('find shorts', { relay: 'http://relay.test', ask: async () => 'FIND shorts', fetcher });
  assert.equal(stuck.answer, null);
  assert.equal(stuck.did.length, 3);
});
