// Picture requests for the drawing package (2026-11-06; the user: "can we add 2d images?", then a pilot for the 0.8B,
// whose cut vocabulary can't write SVG on its own: docs/chat.md, Pictures). Requests as people type them, from
// subjects and phrasings below, each with the chat's own picture note (front-end/chat/picture-note.js) after it, as
// the worker sends them: train.jsonl, and eval.jsonl of 80 on subjects never in train (its second half is what
// pack-answer tests; the user's three test requests are in it).
//
//   node scripts/svg_data.mjs <out folder> [train count]
//   node scripts/svg_data.mjs system          (the teacher's system prompt)
import { mkdirSync, writeFileSync } from 'node:fs';
import { pictureNote } from '../front-end/chat/picture-note.js';

// The teacher's style (pack-distill --system): flat clip-art the 0.8B can learn, in the plain shapes svg_check.mjs keeps.
const SYSTEM = 'You are an illustrator who draws pictures as SVG for a chat app. Draw flat, friendly clip-art that is instantly recognisable: a simple background first, then the subject large and centred, built from a few big shapes with the right silhouette and proportions, then a few details (eyes, windows, highlights, shadows). Use a viewBox of "0 0 400 300" unless the subject is tall or square, whole-number coordinates, solid fills from a small pleasant palette, and no more than about 40 elements. Use only rect, circle, ellipse, polygon, polyline, line, path (M, L, C, Q, A, Z) and g; no gradients, filters, masks, clip paths, images, CSS or scripts. Put text in only when the request names words to show, such as a logo\'s name. Answer with the single ```svg code block and nothing else.';
if (process.argv[2] === 'system') {
  console.log(SYSTEM);
  process.exit(0);
}
const [out = 'runs/build/svg/requests', count = '600'] = process.argv.slice(2);

const SUBJECTS = {
  animal: ['a dog', 'a fox', 'a rabbit', 'a lion', 'an elephant', 'a giraffe', 'a penguin', 'an owl', 'a frog', 'a turtle', 'a fish', 'a whale', 'a dolphin', 'an octopus', 'a butterfly', 'a bee', 'a ladybird', 'a snail', 'a bear', 'a panda', 'a koala', 'a monkey', 'a horse', 'a cow', 'a pig', 'a sheep', 'a chicken', 'a duck', 'a swan', 'a parrot', 'a flamingo', 'a crab', 'a snake', 'a hedgehog', 'a squirrel', 'a mouse', 'a deer', 'a zebra', 'a tiger', 'a kangaroo', 'a dinosaur', 'a unicorn', 'a dragon', 'a bat', 'a seal', 'a jellyfish', 'a starfish', 'a hamster'],
  thing: ['a bicycle', 'a car', 'a bus', 'a train', 'a boat', 'a sailboat', 'a rocket', 'an aeroplane', 'a hot air balloon', 'a lighthouse', 'a castle', 'a windmill', 'a tent', 'a guitar', 'a piano', 'a drum', 'a camera', 'a laptop', 'a mobile phone', 'a clock', 'an umbrella', 'a teapot', 'a mug of tea', 'a backpack', 'a book', 'a pencil', 'a lamp', 'a chair', 'a key', 'a light bulb', 'a gift box', 'a balloon', 'a kite', 'a robot', 'a crown', 'a trophy', 'a football', 'a basketball', 'a tennis racket', 'a skateboard', 'a watering can', 'a wheelbarrow', 'a tractor', 'a fire engine', 'a submarine', 'a treasure chest', 'an anchor', 'a compass', 'a magnifying glass', 'a pair of glasses', 'a top hat', 'a sneaker', 'a t-shirt', 'a candle', 'a telescope'],
  food: ['a slice of pizza', 'a burger', 'an ice cream cone', 'a cupcake', 'a birthday cake', 'a doughnut', 'an apple', 'a banana', 'a strawberry', 'a watermelon slice', 'a pineapple', 'a lemon', 'a cherry', 'a carrot', 'a mushroom', 'a croissant', 'a bowl of noodles', 'a taco', 'a sushi roll', 'a cup of coffee', 'a glass of orange juice', 'a pear', 'an avocado', 'a pumpkin', 'a cookie'],
  nature: ['a tree', 'a palm tree', 'a pine forest', 'a flower', 'a sunflower', 'a rose', 'a tulip', 'a cactus', 'a mushroom patch', 'a mountain', 'a volcano', 'a waterfall', 'a rainbow', 'a cloud', 'a thunderstorm', 'a snowman', 'a snowflake', 'the moon', 'a starry night', 'a sunset over the sea', 'a beach with a palm tree', 'a desert with a cactus', 'an island', 'a field of flowers', 'a pond with lily pads', 'a leaf', 'an autumn tree', 'a river through hills'],
  scene: ['a house', 'a cottage in the woods', 'a red barn on a farm', 'a city skyline at night', 'a park with a bench', 'a camping tent under the stars', 'a lighthouse on a rock', 'a boat on a lake', 'a garden with vegetables', 'a playground', 'a bridge over a river', 'a castle on a hill', 'a cafe front', 'a shop front', 'a snowy village', 'a space scene with a planet', 'an underwater scene with fish', 'a road through the countryside', 'a farm with a windmill', 'a picnic in a park'],
};
// Ones never in train, for the held-out half: as the user would ask, and the three asked of the real model first.
const HELD = ['Draw a cat', 'Draw a house with a tree and the sun', 'Make me a logo for a coffee shop called Bean There', 'Draw a cat wearing a hat',
  'Draw a lion', 'Draw a giraffe eating leaves', 'Draw an owl on a branch', 'Can you draw a penguin?', 'Sketch a sailboat on the sea', 'Draw a rocket going to the moon',
  'Draw a hot air balloon over hills', 'Draw a slice of pizza', 'Draw a strawberry', 'Make an icon of a camera', 'Draw a robot', 'Draw a snowman',
  'Make me a logo for a bakery called Rise & Shine', 'Draw a bicycle', 'Draw a volcano erupting', 'Draw a cupcake with a cherry on top', 'Draw a turtle swimming',
  'Draw a lighthouse at night', 'Can you draw a sunflower in a pot?', 'Draw a city skyline at sunset', 'Draw a dragon', 'Make an icon of a light bulb',
  'Draw a castle', 'Draw a frog on a lily pad', 'Draw a rainbow over hills', 'Draw a mug of hot chocolate', 'Make a logo for a gym called Iron Peak',
  'Draw a fire engine', 'Draw a butterfly', 'Draw a cactus in the desert', 'Draw a treasure chest', 'Draw a koala in a tree', 'Draw a birthday cake with candles',
  'Draw a watermelon slice', 'Draw a tent under the stars', 'Sketch a bus'];
const HELD_SUBJECTS = ['cat', 'lion', 'giraffe', 'owl', 'penguin', 'sailboat', 'rocket', 'hot air balloon', 'pizza', 'strawberry', 'camera', 'robot', 'snowman', 'bicycle', 'volcano', 'cupcake', 'turtle', 'lighthouse', 'sunflower', 'skyline', 'dragon', 'light bulb', 'castle', 'frog', 'rainbow', 'fire engine', 'butterfly', 'cactus', 'treasure chest', 'koala', 'birthday cake', 'watermelon', 'tent', 'bus', 'coffee', 'bakery', 'gym'];
const heldOut = (s) => HELD_SUBJECTS.some((h) => new RegExp(`\\b${h}`).test(s));

const MODIFIERS = { animal: ['', '', '', ' wearing a hat', ' sleeping', ' in the snow', ' at night', ' in a field', ' with a ball', ' smiling', ' in a forest', ' by a pond'], thing: ['', '', '', ' on a table', ' in the rain', ' at night', ' in red', ' in blue', ' on grass'], food: ['', '', '', ' on a plate', ' with a cherry on top', ' on a picnic blanket'], nature: ['', '', ' at sunset', ' at night', ' in winter', ' in spring'], scene: ['', '', ' at night', ' in winter', ' at sunset', ' in autumn'] };
const PHRASES = ['Draw %s', 'Draw %s', 'Draw me %s', 'Can you draw %s?', 'Could you draw %s please', 'Sketch %s', 'draw %s', 'Make a picture of %s', 'Create an image of %s', 'Draw a simple picture of %s', 'Draw a cute cartoon of %s', 'Make an illustration of %s', 'I want a drawing of %s', 'Make an icon of %s', 'Paint %s'];
const BUSINESSES = ['a bakery', 'a bike shop', 'a flower shop', 'a pet groomer', 'a bookshop', 'a yoga studio', 'a pizza place', 'a plumbing company', 'a surf school', 'a tea house', 'a dental clinic', 'a garden centre', 'a coding club', 'a music school', 'a cleaning service', 'a camping store', 'an ice cream van', 'a vet', 'a chess club', 'a farmers market'];
const NAMES = ['Sunny Side', 'Green Leaf', 'Blue Wave', 'Little Acorn', 'Northstar', 'Maple & Co', 'Bright Spark', 'Golden Hour', 'Red Fox', 'Silver Birch', 'Happy Paws', 'Tide & Co', 'Cloud Nine', 'Oak Hollow', 'Honeycomb'];

// The same requests every time: a small seeded generator.
let seed = 11;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const pick = (a) => a[Math.floor(rnd() * a.length)];

const train = new Set();
const kinds = Object.keys(SUBJECTS);
for (let tries = 0; train.size < Number(count) && tries < 100000; tries++) {
  let q;
  if (rnd() < 0.12) {
    // A logo, named.
    q = rnd() < 0.5 ? `Make me a logo for ${pick(BUSINESSES)} called ${pick(NAMES)}` : `Design a simple logo for ${pick(BUSINESSES)}`;
  } else {
    const k = pick(kinds), s = pick(SUBJECTS[k]) + pick(MODIFIERS[k]);
    if (heldOut(s)) continue;
    q = pick(PHRASES).replace('%s', s);
  }
  if (!heldOut(q.toLowerCase())) train.add(q);
}
// The held-out file: 40 more like train's (pack-train's own eval, its first half), then the 40 tested.
const near = [];
for (let tries = 0; near.length < 40 && tries < 100000; tries++) {
  const k = pick(kinds), q = pick(PHRASES).replace('%s', pick(SUBJECTS[k]) + pick(MODIFIERS[k]));
  if (!train.has(q) && !heldOut(q.toLowerCase()) && !near.includes(q)) near.push(q);
}
const row = (q) => JSON.stringify({ messages: [{ role: 'user', content: q + pictureNote() }] });
mkdirSync(out, { recursive: true });
writeFileSync(`${out}/train.jsonl`, [...train].map(row).join('\n') + '\n');
writeFileSync(`${out}/eval.jsonl`, [...near, ...HELD].map(row).join('\n') + '\n');
console.log(`${train.size} train requests, ${near.length + HELD.length} held out (${HELD.length} tested) in ${out}`);
