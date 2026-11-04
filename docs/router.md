# The router

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

**The router** (`back-end/profiler/src/router.rs`) picks the packages: it embeds the conversation's user turns with potion-base-8M at
4 bits (`front-end/embedder/model.bin`, which the chat page runs in the browser too), each earlier turn weighted half
the next, and scores each domain by the cosine to its nearest of 16 centroids (spherical k-means over up to
12,000 user turns of its training conversations). It picks the best domain and any within 0.02 of it, or none if
the best is under the cut-off, chosen on half the test questions to separate in-domain turns from 48 hand-written
off-topic ones (`data/domains/offtopic.txt`). A domain costs 8 KB of centroids (f16), so 1,000 packages make an
8 MB index. The package used for a domain is its smallest one in `runs/packs/`, except for the domains the base model
answers by itself (`route-build --base-only chitchat`, kept by later builds): they are still routed, so a greeting
isn't sent to law, but count as the base model in the mix. Chit-chat is one because its package made things worse.
SODA's dialogues are between two people, so the package taught the assistant to play one: "You doing much
tomorrow?" got "Yeah, I'm going to work." and "I'm so tired today" got "You look tired too." The base answers as
an assistant, and the assistant-style small talk there is (`everyday-conversations`) is what SmolLM2-Instruct
was already tuned on. The Packages tab's chat has **Pick
packages automatically**, which shows the scores and what it picked.

Right domain first, on every user turn of the held-out conversations:

| Scored by | First turn (970) | Later turn alone (1,163) | Later turn with earlier ones |
|---|---|---|---|
| 1 centroid a domain (its mean) | 93.4% | 90.5% | 94.6% |
| 4 centroids | 94.2% | 90.7% | 95.0% |
| **16 centroids (saved)** | **95.1%** | 92.4% | **95.0%** |
| every stored turn (mean of the 5 nearest) | 96.7% | 93.6% | 90.5% |

These are with the f32 model. Earlier turns matter for chit-chat's short replies. At the cut-off (0.41), on the other
half, 97.1% of in-domain turns get a package and 91.7% of off-topic questions don't; the ones that get through go to finance (a car's
check-engine light, 0.59), whose StackExchange questions share their "how do I" phrasing. Greetings ("hi!",
0.86) go to chit-chat. Of the 87 law-about-money and finance-about-law questions, 69 go to law, 13 to finance and
2 to both. Subtracting the mean embedding first (to drop what every text shares) gained a point on picking the
domain but cost the cut-off badly (75% of in-domain turns accepted), so it isn't used. With more domains, an
off-topic question would more often have a package of its own to go to. With the 4-bit model the router uses now:
95.3% / 93.1% / 95.0%, and a cut-off of 0.44 that 94.6% of in-domain turns pass and 91.7% of off-topic ones don't.
(These numbers are for the first three domains.) The router now has 12 domains: the 10 with packages, plus
chit-chat and general, which the base answers (`route-build --base-only chitchat,general,smalltalk`; smalltalk has
no `train.jsonl`, so it isn't a domain). General catches everyday questions that would otherwise go to the
nearest package. The cut-off is chosen only on what it does to packages: turns of chit-chat and general are left
out of the in-domain turns, and an off-topic question routed to one of them counts as turned away, since the base
answers it either way. Counting them as before had pushed it to 0.485, where "How do I stop my sourdough being
so dense?" (cooking 0.433) got no package. Now it is 0.430: on the second half, 98.4% of turns of domains with a
package get one and 91.7% of off-topic questions don't (touch typing goes to parenting, weather and climate to
gardening). Domains within the margin of the best are mixed in only if they clear the cut-off themselves, so that
question doesn't also bring in parenting (0.425) and chit-chat (0.421). In-domain turns go to the right domain 89–95% of the time (general 75%,
chit-chat 86%).

Earlier turns at half weight sent a question after small talk to chit-chat: "Hey, how are you?" then "How do i go
about dealing we weeds?" scored chitchat 0.64, gardening 0.59, so the base model answered. So when the earlier
turns make a conversation small talk (its best domain is one the base answers), and the latest turn by itself
clears the cut-off for a domain with a package, the latest turn decides (`router_core::Index::route`, which the
profiler, its server and the Lambda function share). A vague follow-up still keeps its topic
("what about the tax if I take it out early" after a 401k question goes to finance). On the held-out later turns,
which never change topic, it costs 87.1% → 83.7% right (`route-build` prints "Later turns as routed"). All 39
turns it gets wrong are in two-person chit-chat dialogues and now get a package: "It does?" scores finance 0.60.
A margin over the cut-off wouldn't separate them, since they score 0.49–0.74 and the weeds question 0.59. Routing
each later turn alone, or leaving earlier small-talk turns out, did as well or worse (83.7%, 80.7%). A vague
follow-up after a real question can still go to chit-chat: "yeah, why is that?" after "My tomatoes have yellow
leaves" scores chitchat 0.64, gardening 0.41, with the context or without.

**Words weighted by domain** (`route-build --word-floor 0.25`, the default since 2026-10-29). A text's vector is
the mean of its tokens', so "Where was Raphael Lemkin born?" was mostly "where", "was" and "born", which every
domain uses. `route-build` now weights each token by how unevenly the domains' user turns use it: one minus the
entropy of its rate per domain over the most it can be, from 0.25 up (the 0.27, where 0.26, help 0.30, dog 0.77,
mortgage 0.94, war 0.93), with tokens seen fewer than 5 times, such as most names, at 1. The weights go into the
embedder itself (each token's group scales, so it stays 4 bits and 4.2 MB): every client embeds as routing does
and its code is unchanged, and the file's new name tells the server it changed. The page's code routes 40 WW2
questions to the same domain at the same score as Rust. Against the unweighted router, same data:

| | first turn | later, alone / with context | later as routed | in-domain get a package | off-topic turned away | WW2 fact questions to ww2 |
|---|---|---|---|---|---|---|
| unweighted (cut-off 0.430) | 89.7% | 82.2% / 87.0% | 82.8% | 98.4% | 83.3% | 164 of 309 |
| a stopword list, both sides | 88.6% | 78.2% / 81.5% | 77.7% | 97.3% | 87.5% | 153 |
| domain weights from 0.02 | 89.7% | 75.2% / 83.0% | 80.0% | 97.3% | 91.7% | 191 |
| **domain weights from 0.25** (cut-off 0.395) | **90.3%** | 81.3% / **87.7%** | **83.7%** | 98.3% | **91.7%** | **203** |

Leaving out a fixed list of joining words did worse everywhere: potion's vectors already make them short, and
without them a question of names is left to rare tokens it embeds weakly.

**Chat-style questions, clear winners and a must-route list** (issue #35, 2026-10-31). "How do I stop my sourdough
being so dense?" stopped getting the cooking package when writing, tech and smalltalk were added: cooking 0.397, the
new cut-off 0.400. The cut-off was set on the domains' held-out conversations, long forum posts, while the chat gets
short typed questions, which score lower. Three changes:
- `scripts/route_questions.py`: the 8B writes messages as people type them to a chat (40 prompts of 10 for each of 15
  domains, chitchat left out; about 390 a domain), 100 a domain held out (`chat-eval.jsonl`, scored by `route-build`
  and used to set the cut-offs) and the rest added to the domain's routing questions (`route-chat.jsonl`, read with
  `route.jsonl`).
- A clear winner under the cut-off is picked anyway (`Settings::lead`, `lead_floor` in router.json; `router_core::pick`):
  at least `lead_floor` and `lead` ahead of the next domain. With only 48 off-topic questions, choosing it by a
  trade-off swung from run to run (once 12.5 points of off-topic questions for under one of in-domain ones), so
  `route-build` takes the setting that gives the most in-domain questions their own package without letting a single
  more off-topic question through, over both halves: 0.37 and 0.11.
- `data/domains/route-must.jsonl`: 48 conversations as people type them, each with the domain it must go to ("base":
  no package). `route-build` scores the new router and the one it replaces on them, and doesn't save a router that
  gets one wrong that the old one gets right (`--allow-misses` saves it anyway).

Same code and test questions (the held-out conversations of all 16 domains now, so not comparable with the table
above), with and without the chat-style routing questions:

| | forum first turns | later, alone / with context | chat-style, right domain | chat-style getting their package | must-route |
|---|---|---|---|---|---|
| live router (cut-off 0.400) | | | | | 42 of 48 |
| without chat questions (cut-off 0.400) | 88.8% | 74.8% / 77.6% | 80.6% | 81.7% | 43 of 48 |
| **with them** (cut-off 0.410, clear winners) | 88.7% | 74.0% / 76.7% | **85.3%** | **85.9%** | **45 of 48** |

In-domain turns getting a package (98.2%) and off-topic ones turned away (91.7%) are the same in both. The chat-style
questions in the index are most of the gain; clear winners add 0.3 points. Still wrong: "Do I need a lawyer to write
a will?" (writing 0.64, law 0.48: "write"), "what should i pack for a week in italy" (travel 0.385, 0.10 ahead) and
"what happened at dunkirk" (ww2 0.32). Scoring each domain by the mean of its 5 nearest stored questions instead of
its nearest of 16 centroids does better on every column (forum first turns 92.1%, later with context 83.7%,
chat-style 90.9%), at the cost of keeping the questions themselves (up to 12,000 a domain) in the router.

More centroids scored by the mean of the nearest few (`route-build --centroids N --near K`; `Settings::near`, 1 for a
router.json from before) come close for 1 MB instead of 98 MB. Right domain first, same test questions:

| | forum first turns | later, alone / with context | chat-style |
|---|---|---|---|
| 16 centroids, nearest 1 (live) | 88.7% | 74.0% / 76.7% | 85.3% |
| a sample of 2,000 questions a domain, 5 nearest | 90.5% | 73.2% / 72.8% | 88.5% |
| 64 centroids, mean of nearest 3 | 90.3% | 78.4% / 82.7% | 88.2% |
| 128 centroids, mean of nearest 3 | 90.8% | 80.1% / 82.8% | 88.4% |
| every stored question, 5 nearest | 92.1% | 83.4% / 83.7% | 90.9% |

128 and 3 also took chat-style questions getting their own package from 85.9% to 89.7% and later turns as routed from
71.9% to 79.4%, but its cut-off (0.445) let one more of the 24 off-topic questions through and it sent "What is the
capital of France?" to WW2 (0.447), so the must-route check refused it; with 5 nearest the sourdough question fell
under the cut-off, with 64 centroids "How do I fix a leaking tap?" went to writing. Each variant gains on average and
loses one borderline question, so the live router stays until the cut-off rests on more than 48 off-topic questions:
counting the base-only domains' held-out questions as off-topic instead pulled it down to 0.345 and let 37.5% of the
real off-topic questions through. `route-build` reports the two apart now. The must-route check judges by what the
user gets: a domain with no package in the packages' folder counts as the base model.

**No chit-chat** (2026-11-01). Chit-chat (SODA's dialogues between two people) was a domain the base answers, so
greetings didn't go to law; in voice mode it took most of what people say ("Hey, how's it going?" 0.92, "Okay, cool."
0.71, "Thanks, that's really helpful." 0.74) and the base model alone answered, where the smalltalk package (the
teacher's replies to small talk, with DPO; it passes the publish gate, its replies 49 words) was nearly always
second. `route-build --leave-out chitchat` (kept by later builds, `left_out` in router.json) builds without it.
Two more changes go with it:
- `--talk smalltalk` (`Settings::talk`, kept by later builds): a domain of talking rather than a topic, answered by a
  package. `router_core::Index::route` (and `route-local.js`) treats it as the base-only ones: when the earlier turns
  make a conversation small talk, the latest turn decides, so "Hey, how are you?" then "How do I deal with weeds?"
  still goes to gardening.
- `data/domains/smalltalk/route.jsonl`: 94 requests made to the assistant itself, written by hand ("know any good
  jokes?", "what are you good at", "keep me company for a bit", "okay", "never mind"), for routing only: neither
  SODA nor the small-talk prompts have them, and without chit-chat "Tell me a joke." went to law (0.42; it scores
  smalltalk 0.73 with them). Five must-route conversations were added, none of them among those requests ("Tell me
  a joke.", "Can you sing me a song?", "What can you do?", "Thanks, that's really helpful.", "Okay, cool.", each
  to smalltalk or the base).

Taking chit-chat out changes the words' weights and moved the cut-off chosen on the first half from 0.41 to 0.42,
which dropped the sourdough question (cooking 0.412) to no package, so the cut-off is kept at 0.41 (`route-build
--threshold 0.41`: given, the second half still reported at it). Against the live router rebuilt the same way:

| Second half | live (chit-chat) | without it |
|---|---|---|
| turns of domains with a package getting one | 98.2% | 97.7% |
| off-topic questions turned away (of 24) | 91.7% | 91.7% |
| the right package, with clear winners | 89.6% | 90.2% |
| chat-style questions getting their own package | 85.9% | 86.9% |
| smalltalk's held-out turns routed to it | 80.7% | 83.3% |
| must-route (53) | 47 | 50 |

The held-out later turns all came from chit-chat's dialogues, so that column is gone. Of 21 things people say to a
voice assistant, the smalltalk package now answers 12 (before 6), the base 8 (general or nothing close enough) and
the tech package 1: "Can you sing me a song?" (tech 0.46; before tech 0.40, just under the cut-off), the one
must-route conversation it gets wrong that the old one got right (saved with `--allow-misses`). Still wrong as
before: the will question (writing) and the Italy packing question (no package). The clear-winner setting moved to
0.32 and 0.10 ahead.

**HTML, CSS and JavaScript** (2026-11-02). Three domains more (18), with their packages (`docs/packages.md`). Built
as they were, the router got 3 must-route conversations wrong that the old one got right: "My phone won't charge" went
to law and writing, "What can you do?" to js, and the sourdough question to nothing (cooking 0.396). The web questions
mention phones 497 times (the seed situation "that has to work on phones"), tech's 284, so "phone" no longer marked
tech: the web domains' routing copies (`data/domains/{html,css,js}`, not the packages' training data) leave out
questions that mention a phone or mobile, and the word floor is 0.4 (0.25 gets 52 of 56, 0.6 and 1 46). With both:
**54 of 56** right, the two wrong being the will and Italy questions as before; 98.5% of the domains' turns get a
package, html, css and js questions their own 83–85% of the time (the rest mostly each other's). "How do I center a
div with CSS?" moved from the off-topic questions to the must-route list (css), with one for html and js. Off-topic
questions turned away: 82.6% (19 of 23). Two go to html: "How do black holes form?" (0.54, the word "form"; the html
package answers it about black holes) and "Write a SQL query to find duplicate rows" (0.51; Qwen alone is no better at
SQL). Sixteen everyday "how do X form" questions as routing lines for general didn't move it, so they were left out.


**A trained classifier** (2026-11-03; the user: "overall we have to improve routing", then "start with 1 and 2": a
test set of requests as people type them, and a classifier over the same embedder). The centroids read a request as
the mean of its words, so a topic word outweighs what is asked: "Make me a landing page for my bakery" went to
cooking, "can you make a website for my dog walking business" to pets, "make a to-do list app" to tech, "make a
snake game" to nothing.

*The test set*, `data/domains/route-test.jsonl`: 376 requests written and labelled by Claude, independent of the
teacher's routing questions: plain ones in every domain (180, many short and lowercase), small talk (23), web pages,
apps and restyles about another domain's topic (33), writing about one (15), pages that want HTML and CSS together
(10), questions two domains could answer (35), follow-ups and changes of topic (35) and off-topic ones (45). Each
lists the answers that are right (`"base"`: no package) and, for some, a package that should be mixed in.
`node scripts/route_test.mjs [router folder] [--show]` scores a router as the chat routes on the device, and
`route-build` scores the new router and the one it replaces with it (`--test`).

*The classifier* (`route-build --classifier 256`): one hidden layer of 256 units over the embedder's vector (×16),
softmax over the 18 domains, trained on each domain's routing questions as the centroids are (`train.jsonl`'s user
turns, at most 12,000, now with every question written for routing kept whatever the cap), plus the opening of each
forum post (its first sentence or line, at most 12 words: typed questions are short, forum posts long), every domain
weighing the same and, within one, a question written for routing (`route.jsonl`, `route-chat.jsonl`,
`route-cross.jsonl`) ten forum posts. AdamW, 40 passes, on the CPU in about 40 s, from a fixed seed. Three are
trained from different starts and their probabilities averaged (`Classifier::members`): from one start the test set's
score moved by 4 points either way. They add 420 KB to `router.safetensors` (`clf.w1`, `b1`, `w2`, `b2`, f16, the
members one after another; 570 KB with the centroids). It says *which* domain; the centroids still say *whether*: the
likeliest domain answers when its nearest centroid clears the cut-off (0.41, as before) or the classifier is at least
55% sure (`--classifier-sure`); otherwise the base model. After small talk the latest turn decides, as before. Nothing
is mixed in (`mix` 2: the HTML package carries CSS's update itself, `docs/packages.md`). A search for the cut-off
over the first half's 23 off-topic questions picked 0.55 one time and 0.39 the next, and the test set swung 20
questions with it, so the rule is fixed; of the fixed rules tried, 55% was the strictest that cost no test request
and kept "What's the weather like on Mars?" off the gardening package.

*Questions whose topic is another domain's* (`scripts/route_questions.py cross-prompts`, `runs/logs/route-cross.sh`):
Qwen3-8B wrote 2,547 messages asking for a web page, an interactive app, a restyle or a piece of writing about each
other domain's topic, and general-knowledge questions people type, into `data/domains/<d>/route-cross.jsonl` (40 a
domain held out in `cross-eval.jsonl`). Without them the classifier sent 13 of the 33 test pages that name a topic to
the right package; with them 29. 25 hand-written questions to the assistant about itself went into smalltalk's
`route.jsonl` ("what are you able to do", "what can i use you for"), after "What can you do?" went to parenting.

| | live router (centroids) | classifier |
|---|---|---|
| test set, right (376) | 296 (78.7%) | **346 (92.0%)** |
| plain / small talk / follow-ups | 145 / 20 / 24 | 168 / 23 / 30 |
| pages, apps, restyles about another topic (33) / writing (15) | 19 / 13 | 29 / 12 |
| two domains could answer (35) / off-topic (45) | 26 / 39 | 32 / 43 |
| chat-style held-out questions getting their own package (second half) | 87.9% | 95.2% |
| held-out forum first turns their own (second half) | 89.6% | 94.4% |
| off-topic questions turned away (second half, of 23) | 82.6% | 91.3% |
| held-out questions about another domain's topic getting what they ask (200) | | 95.0% |
| questions given more than one package | 4.8% | 0% |
| must-route (56) | 54 | 54 |

The must-route list is level but not the same: "what should i pack for a week in italy" now gets travel, and "How
do I make my essay introduction better?" goes to general (the base model; 0.86), whose instruction data is full of
essays, so it was saved with `--allow-misses`; "Do I need a lawyer to write a will?" still goes to writing. With a
classifier, `POST /route`'s scores are its probabilities and its answer says `"scored": "classifier"`; the chat shows
them as percentages and the packages page draws the six likeliest without a cut-off line. `router-core` and
`route-local.js` score it alike (the fixture of the 56 must-route conversations: the same picks, probabilities within
1e-6). Still wrong on the test set: short questions far from every domain's own and under 55% ("what does the alt
attribute do", "settimeout vs setinterval" get the base model), "write a workout plan for me" (writing), and two
follow-ups whose second turn carries no topic ("make it shorter" after a cover letter).

**Games, canvas, pasted code** (2026-11-03, the user's web test, through the session that makes the web packages:
"Make a bouncing ball simulation on a canvas with gravity, friction, and click-to-add more balls" got the base model).
None of the routing questions asked for a game, a simulation or something drawn on a canvas, nor pasted code, so
the classifier sent those to the base (games and physics are general knowledge's), to a game's theme ("flappy bird
but with a cat": pets) or to the domain the code's names are about ("let total = price + price * tax / 100 * qty":
finance; "if (dogAge === '3')": pets).

*The test*, `data/domains/route-test-web.jsonl`: 83 requests written and labelled by Claude, held out like
route-test.jsonl: the user's seven (`runs/build/webbench/prompts.json`) and "now add a dark mode" after two of them,
games (14), simulations and drawing (18), pasted JavaScript with a domain's names (10), how JavaScript works (6),
pieces in CSS alone (8), follow-ups changing a page (8) and questions near those that no web package should answer
(10: "how does gravity work", "what's a good first pet snake", "how do I make a game in python with pygame").

*Questions* (`scripts/route_questions.py code-prompts`, `runs/logs/route-code.sh`, two passes): Qwen3-8B wrote 1,211
messages of nine kinds into `data/domains/<d>/route-code.jsonl` (`route-build` reads it as it does route-cross.jsonl;
40 a domain held out in `code-eval.jsonl`): games, simulations, things to draw, pasted JavaScript whose names are each
other domain's, how a snippet works, CSS-only pieces and a change asked of a page just made; and, after the first
pass still sent "make minesweeper" and "hangman with animal words" to the base, requests of two to six words naming a
game or an animation, and games on another domain's theme. A request of a few words is far from every centroid
(minesweeper's nearest js centroid 0.18 against the 0.41 cut-off), so it is the classifier being 55% sure that lets
it through; giving the routing questions centroids of their own (8 a domain besides the 16) moved it to 0.25 and one
test request, so they weren't kept.

*Pasted code* goes by what it is (`pastedCode` in `front-end/chat/chat-route.js`, the worker's `keepCode`): the
embedder weights a domain's words up, so "mortgage" outweighs `Math.pow(`, and more questions don't change that. When
the router picks a topic's package or none, a last turn holding JavaScript (a declaration, an arrow function, `===`,
`console.`, `document.`, `getElementById`, `Math.`, a `<script>` or a js fence), a stylesheet's rules or HTML tags
goes to that web package; code in another language (Python, Java, C, ...) to none of them. Of the other domains'
15,547 user turns (their routing questions and held-out conversations) none reads as code. `scripts/route_test.mjs`
routes as the chat does (`--words`: the router alone).

| | live router | + pasted code | new router + pasted code |
|---|---|---|---|
| web test, right (83) | 43 | 47 | **69** |
| the user's 7 and 2 follow-ups / games (14) / canvas (18) | 8 / 2 / 2 | 8 / 2 / 2 | 9 / 12 / 13 |
| pasted code (10) / how JS works (6) / CSS alone (8) | 6 / 4 / 6 | 10 / 4 / 6 | 10 / 4 / 7 |
| follow-ups (8) / near, not code (10) | 7 / 8 | 7 / 8 | 6 / 8 |
| test set (376) | 346 | 346 | **349** |
| must-route (56) | 54 | 54 | 54 |
| Qwen3-8B's held-out code requests (80) | 51 | | 73 |

Still wrong: terse requests the classifier isn't sure of ("signature pad I can clear", "a circle that follows my
mouse", "particle explosion where I click"), "explain closures with an example" and "difference between map and
forEach" (the base), "how do you play mahjong" (now js), "how do I make a game in python with pygame" (js, as before),
and "make it work on phones" after a contact form (tech). The test set's changes are swaps (a photo gallery grid and a
pet adoption page now get the base; "make a snake game", a product card with a hover animation and three writing
requests their package). Built into `runs/build/packs-q35-route2`, and released with the web5 packages in
`site-20261104-0207` (`runs/build/packs-q35-web5-final`, `docs/packages.md`, *Complete programs*).
