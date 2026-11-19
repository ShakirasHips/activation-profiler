// The model browsing (chat/web-browse.js): which messages go to the web, the model's line read, the loop against a
// scripted model and relay, and the answer held against what was read.
import test from 'node:test';
import assert from 'node:assert/strict';
import { answerText, browse, cardOf, claimsOf, followsWeb, followTask, mayWantWeb, parseStep, wantsWeb, wasWeb, webTask } from '../../chat/web-browse.js';

test('messages to go to the web for: /web, a site named, find, buy, a price somewhere; not code or small talk', () => {
  for (const t of ['/web anything at all', 'Find linen shorts at Target Australia and tell me the price.', 'find me a pair of shorts', 'What do Patagonia Baggies shorts cost in Australia?',
    'what is on theiconic.com.au today', 'where can I buy a kettle', 'opening hours of the State Library', 'what is the latest version of Node.js']) assert.equal(wantsWeb(t), true, t);
  for (const t of ['Write a haiku about ducks.', 'How do I simmer a stock?', 'fix this: ```js\nfetch("https://a.com/x")\n```', 'Make a to-do list page']) assert.equal(wantsWeb(t), false, t);
  assert.equal(webTask('/web  shorts under $40'), 'shorts under $40');
  // Short questions the lists don't name are put to the model (mayWantWeb); sums, code and things to write are not.
  for (const t of ['how old is tom cruise', 'who won the cricket last night?', 'Is the Eiffel Tower open on Mondays?']) assert.equal(!wantsWeb(t) && mayWantWeb(t), true, t);
  for (const t of ["what's 15% of 240", 'Write a haiku about ducks.', 'what does this function do?', 'I had a long day.']) assert.equal(mayWantWeb(t), false, t);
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
  const users = [];
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async (_, user) => { users.push(user); return lines.shift() ?? 'OPEN other.test'; }, steps: 6, fetcher });
  assert.equal(r.answer, null);
  assert.deepEqual(fetched, ['https://html.duckduckgo.com/html/?q=shorts', 'https://shop.test', 'https://other.test']);
  // What was done is said in plain words, never as the model's own line (which it read back and said again), and a
  // step that led nowhere is a note above its next line, said once.
  assert.deepEqual(r.did, ['Searched the web for “shorts”: the page would not show', 'Opened shop.test: the page would not show', 'Opened other.test: the page would not show']);
  assert.match(users[2], /You have already done that \(Searched the web for “shorts”\)[^\n]*\nYour one line:$/);
  assert.doesNotMatch(users[3], /already done that/);
  assert.match(users[4], /none of FIND/);
  assert.match(users[5], /There is no number 4 on this page/);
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
  assert.equal(claimsOf('No idea.', { ...last, search: true }, [])[1], 'The answer gives no link to any page.');
  // An answer from a site's own page that cites nothing is given that page's link, and the record says so.
  const article = { view: 'Page: Platypus', targets: [{ url: 'https://wiki.test/Platypus', self: true }], url: 'https://wiki.test/Platypus', host: 'wiki.test', title: 'Platypus' };
  assert.equal(claimsOf('They live 17 years.', article, [article])[1], 'The answer gives a link to the page it was read from, "Platypus", on the site wiki.test.');
  assert.equal(answerText('They live 17 years.', article, [article]).text, 'They live 17 years. ([wiki.test](https://wiki.test/Platypus))\n\n*Read on the web: wiki.test.*');
  // A search box's number is no link, and search results that cite nothing get none.
  assert.deepEqual(answerText('Shorts [1].', { ...last, targets: [null, { form: true, field: 'q', url: 'https://shop.test/search' }], search: true }, []).links, []);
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
  assert.match(users[1], /1\. Gave an answer \(“first”\); checked against what was asked, it did not show: "Gives a link\."/);
  assert.match(users[1], /Go on looking for what the answer did not show[^\n]*\nYour one line:$/);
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
  assert.equal(stuck.did.length, 1);
});

test('the card under an answer: the page it came from, what it cites first, and an article as its own picture', () => {
  const shop = { url: 'https://shop.test/s', host: 'shop.test', title: 'Shop', icon: 'https://shop.test/favicon.ico', picture: 'https://shop.test/og.png', targets: [null, { url: 'https://shop.test/a' }, { url: 'https://shop.test/b' }],
    products: [{ name: 'A', price: 10, url: 'https://shop.test/a', image: 'https://shop.test/a.png' }, { name: 'B', price: 49.95, shown: '$49.95', url: 'https://shop.test/b' }, { name: 'C', price: 7, url: 'https://shop.test/c' }, { name: 'No link', price: 5, url: null }] };
  const card = cardOf('B is $49.95 [2]', shop);
  assert.deepEqual(card.items.map((i) => [i.name, i.price, i.cited, i.image]), [['B', '$49.95', true, null], ['A', '$10', false, 'https://shop.test/a.png'], ['C', '$7', false, null]]);
  assert.equal(card.picture, null);
  assert.equal(card.icon, 'https://shop.test/favicon.ico');
  // An article with one price on it: no shelf, its own picture.
  const article = { ...shop, products: shop.products.slice(0, 1) };
  assert.deepEqual([cardOf('Linen is a textile.', article).items.length, cardOf('Linen is a textile.', article).picture], [0, 'https://shop.test/og.png']);
  // Nothing to show, a page that would not show, no page.
  assert.equal(cardOf('x', { ...article, picture: null }), null);
  assert.equal(cardOf('x', { ...shop, failed: true }), null);
  assert.equal(cardOf('x', { view: 'No page is open yet.', targets: [null] }), null);
});

test('a message that goes on from a web answer: which do, which replies were web answers, and the task written out', () => {
  for (const t of ['can you find them in the color blue', 'what about under $30', 'any cheaper ones?', 'and at Kmart instead', 'in a size large', 'do they come in a 7 inch length?']) assert.ok(followsWeb(t), t);
  for (const t of ['thanks', 'Thank you!', 'write me a poem about ducks', 'why is the sky blue?']) assert.ok(!followsWeb(t), t);
  assert.ok(wasWeb('Shorts are $35 ([shop.test](https://shop.test/a))\n\n*Read on the web: shop.test.*'));
  assert.ok(!wasWeb('Linen is a textile.'));
  assert.equal(followTask('The complete request: "Find blue men\'s linen shorts at Target"', 'x', 'y'), "Find blue men's linen shorts at Target");
  assert.equal(followTask('', 'Find linen shorts at Target', 'in blue'), 'Find linen shorts at Target (and then: in blue)');
});

test('TYPE on a page with no search box fetches nothing, and the model is told', async () => {
  const fetched = [];
  const fetcher = async (u) => { fetched.push(new URL(u).searchParams.get('url')); return { ok: false, headers: { get: () => 'ENOTFOUND' } }; };
  const lines = ['TYPE linen shorts 4', 'TYPE 4 linen shorts'];
  const users = [];
  const r = await browse('find shorts', { relay: 'http://relay.test', ask: async (_, user) => { users.push(user); return lines.shift() ?? 'ANSWER none'; }, steps: 3, fetcher });
  assert.match(users[1], /This page has no search box/);
  assert.match(users[2], /This page has no search box/);
  assert.deepEqual([r.did, fetched], [[], []]);
});
