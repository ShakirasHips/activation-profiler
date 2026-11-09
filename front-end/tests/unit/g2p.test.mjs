// g2p.js (misaki's G2P, ported) on a few dictionary entries: the rules around them (stress, suffixes, numbers,
// "the" and "to" before a vowel, punctuation) give what misaki gives for the same text.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { G2P } from '../../chat/g2p.js';

const gold = {
  the: 'ðə', to: 'tu', a: 'ɐ', is: 'ˈɪz', it: 'ɪt', cat: 'kˈæt', walk: 'wˈɔk', apple: 'ˈæpᵊl', dollar: 'dˈɑləɹ', and: 'ænd',
  twenty: 'twˈɛnti', one: 'wˈʌn', five: 'fˈIv', three: 'θɹˈi', hundred: 'hˈʌndɹəd', nineteen: 'nˌIntˈin', 'eighty-four': 'ˌAti fˈɔɹ',
  eighty: 'ˈAti', four: 'fˈɔɹ', first: 'fˈɜɹst', point: 'pˈYnt', good: 'ɡˈʊd', percent: 'pəɹsˈɛnt', equals: 'ˈikwᵊlz',
  use: { DEFAULT: 'jˈuz', NOUN: 'jˈus' }, used: { DEFAULT: 'jˈuzd', VBD: 'jˈust' }, I: 'ˈI', A: 'ˈA', B: 'bˈi', C: 'sˈi',
  that: { DEFAULT: 'ðæt', DT: 'ðˈæt' }, great: 'ɡɹˈAt',
  degree: 'dəɡɹˈi', she: 'ʃˌi', yesterday: 'jˈɛstəɹdˌA', have: 'hæv', door: 'dˈɔɹ', the_: 'ðə',
  read: { ADJ: 'ɹˈɛd', DEFAULT: 'ɹˈid', VBD: 'ɹˈɛd', VBN: 'ɹˈɛd', VBP: 'ɹˈɛd' }, close: { DEFAULT: 'klˈOs', NOUN: 'klˈOz', VERB: 'klˈOz' },
  live: { DEFAULT: 'lˈIv', VERB: 'lˈɪv' }, show: 'ʃˈO', they: 'ðˌA', here: 'hˈɪɹ', rough: 'ɹˈʌf', estimate: { DEFAULT: 'ˈɛstəmˌAt', NOUN: 'ˈɛstəmət' },
  system: 'sˈɪstəm', uses: { DEFAULT: 'jˈuzᵻz', NOUN: 'jˈusᵻz' }, sensors: 'sˈɛnsəɹz', which: 'wˌɪʧ', affects: { DEFAULT: 'ˈæfˌɛkts', VERB: 'əfˈɛkts' },
  dish: 'dˈɪʃ', fresh: 'fɹˈɛʃ', produce: { DEFAULT: 'pɹədˈus', NOUN: 'pɹˈOdˌus' }, these: 'ðˌiz', gases: 'ɡˈæsᵻz', to_: 'tu',
};
const g2p = new G2P({ gold, silver: {}, extra: { Zhukov: 'ʒˈukɔf' } });
const say = (t) => g2p.phonemize(t);

test('words, suffixes and capitals', () => {
  assert.equal(say('The cat walked.'), 'ðə kˈæt wˈɔkt.');
  assert.equal(say('cats walking'), 'kˈæts wˈɔkɪŋ');
  assert.equal(say('ABC'), 'ˌAbˌisˈi');
});

test('"the" and "to" before a vowel', () => {
  assert.equal(say('the apple'), 'ði ˈæpᵊl');
  assert.equal(say('to walk to it'), 'tə wˈɔk tʊ ɪt');
});

test('numbers, years, ordinals, money and percent', () => {
  assert.equal(say('21'), 'twˈɛnti wˈʌn');
  assert.equal(say('1984'), 'nˌIntˈin ˈAti fˈɔɹ');
  assert.equal(say('the 1st'), 'ðə fˈɜɹst');
  assert.equal(say('$5'), 'fˈIv dˈɑləɹz');
  assert.equal(say('3.5'), 'θɹˈi pYnt fˈIv');
  assert.equal(say('5%'), 'fˈIv pəɹsˈɛnt');
});

test('part of speech from the word before', () => {
  assert.equal(say('I use it'), 'ˌI jˈuz ɪt');
  assert.equal(say('I used to walk'), 'ˌI jˈust tə wˈɔk');
  assert.equal(say('it is used to walk'), 'ɪt ˈɪz jˈuzd tə wˈɔk');
  assert.equal(say('That is great.'), 'ðˈæt ˈɪz ɡɹˈAt.');
});

test('symbols, unknown words and punctuation', () => {
  assert.equal(say('B = C'), 'bˈi ˈikwᵊlz sˈi');
  assert.equal(say('Zhukov, good!'), 'ʒˈukɔf, ɡˈʊd!');
  assert.equal(say('“good”'), '“ɡˈʊd”');
});

test('a word said two ways, from the words around it', () => {
  assert.equal(say('She read it yesterday.'), 'ʃˌi ɹˈɛd ɪt jˈɛstəɹdˌA.');
  assert.equal(say('I have read it.'), 'ˌI hæv ɹˈɛd ɪt.');
  assert.equal(say('I read it.'), 'ˌI ɹˈid ɪt.');
  assert.equal(say('Close the door.'), 'klˈOz ðə dˈɔɹ.');
  assert.equal(say('the door is close'), 'ðə dˈɔɹ ˈɪz klˈOs');
  assert.equal(say('They live here, a live show.'), 'ðˌA lˈɪv hˈɪɹ, ɐ lˈIv ʃˈO.');
  assert.equal(say('a rough estimate.'), 'ɐ ɹˈʌf ˈɛstəmət.');
  assert.equal(say('the system uses sensors, which affects the dish.'), 'ðə sˈɪstəm jˈuzᵻz sˈɛnsəɹz, wˌɪʧ əfˈɛkts ðə dˈɪʃ.');
  assert.equal(say('fresh produce, these produce gases'), 'fɹˈɛʃ pɹˈOdˌus, ðˌiz pɹədˈus ɡˈæsᵻz');
});

test('a symbol said as a word in the plural is found from its stem, not spelled', () => {
  assert.equal(say('5°'), 'fˈIv dəɡɹˈiz');
});
