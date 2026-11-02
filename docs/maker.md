# Making your own package, and notes

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

**Making your own package** (`make-package`, `back-end/profiler/src/maker.rs`). The aim is that anyone can build
a package on their own GPU and upload it (uploading is issue #9, not built). One command takes conversations
(`--qa`, JSONL), documents (`--docs`, .txt/.md files or folders: Llama-3.1-8B-Instruct writes up to 5
question-and-answer pairs a passage of about 900 characters) and facts (`--facts`: JSONL in fact-write's prompt form
or `{"statement"}` lines, or a .txt file of sentences, which the teacher puts in that form), and:
1. has the teacher pick up to 3 checkable facts out of every answer, as `scripts/domain_facts.py` does, with a
   question and a paraphrase each;
2. holds out one conversation in twenty (when there are 40 or more) and trains a rank-2 LoRA on the rest against
   the 4-bit base (`--base-bits 4`), for about five passes (300–5,000 steps);
3. writes the documents, the person's own answers and their facts into `notes.jsonl`, passages of about 400
   characters that the chat finds by their words and gives the model with the question (notes, below);
4. with `--fact-book` (or when there are no conversations to train on), writes the facts the model doesn't already
   give (`--skip-known 0.5`) into a fact book beside it, v5's settings, with limits set against `data/background/`
   (200 ordinary conversations kept in git for this);
5. checks it, on the 4-bit base, against the base alone: held-out perplexity, the facts' questions and paraphrases
   answered with and without notes (greedy, the answer in the reply), general MMLU and TruthfulQA MC1 (not more
   than two standard errors worse, as the publish gate; skipped, with the command that fetches them, when their
   data isn't there), and three sample replies. IFEval needs Python's lm_eval, so it is left to the upload's checks.
`--out` gets `package/` (pack.json, pack.q4.safetensors and notes.jsonl are what gets uploaded), `report.md`,
`report.json` and `work/`, where every teacher reply is kept as it is written, so a stopped run goes on where it
stopped. `--no-teacher` uses only the conversations and facts in prompt form.

The test package (`runs/maker-test/`: 300 cooking conversations, 40 KB of cooking notes and 5 made-up facts about a
"Riverside Community Kitchen"): held-out perplexity 4.168 → 3.719, MMLU 32.8% → 29.8% and TruthfulQA 21.8% → 21.3%
(both within the gate). Of 100 of its facts' questions, answered as written / asked another way: base 21 / 14,
the LoRA with a fact book 67 / 36, the base with notes 56 / 51, the LoRA with notes 65 / 54. The five Riverside
questions, greedy: notes 5 of 5, the fact book 2 of 5 (the starter "Bread & Flour", the street "123 Main Street",
the chef "François Dupont"), since a book fires only the nearest fact about a subject, and those five share one.
So the fact book is opt-in.

**Notes** (`retrieve-build`, `retrieve-eval`, `ask --notes`, pack-test's `+notes`, `back-end/profiler/src/retrieve.rs`;
`front-end/chat/notes.js` on the page). Passages put after the question, "{question}\n\nUse this text to
answer:\n\"{passages}\"", so the 360M copies a fact instead of recalling it. A fair test
(`scripts/wiki_questions.py`): the 8B wrote 621 pets questions, in an owner's words, from 400 Wikipedia passages of
49 articles (`data/wiki/pets/`, `scripts/fetch_wiki.py`; `data/wiki-qa/pets/`), and the 360M (4-bit) answered them
with notes from a store of those articles (`runs/logs/wiki-notes*.sh`, `runs/tests/wiki-*`):

| | right |
|---|---|
| base / pets package, no notes | 3.3% / 7.1% |
| 1 note of ~900 characters, found by the embedder | 14.7% |
| 1 note of ~900, found by words (BM25) | 22.5% (question first: 28.0%) |
| **2 notes of ~400, by words, question first** | **37.4%** (pets package with them: 32.4%) |
| the passage holding the answer always given | 50.7% (notes in front, as compaction's memo: 39.0%) |

Words (BM25 over each passage with its question or title, k1 1.2, b 0.75; `--notes-search words`) find the
passage with the answer first 56.5% of the time against 33.0% for potion's embedding (top 3: 75.0% / 53.8%);
fusing both rankings sat between. Notes from the teacher's answers held the Wikipedia answers 2–5% of the time, so
a store helps only with what its own text says, and the earlier pets results (31.6% → 44.7–48.1% on facts picked
from those same answers) were mostly circular. The format was picked on all 621 questions, and the grading (the
answer's words in the reply) misses near answers ("cat flea" for "cat fleas").

`pack-publish` ships a package's `notes.jsonl` with it (in its folder's hash); the chat worker searches the picked
packages' notes for the latest question, gives the best two (fewer if the context is short) and shows them under
the router line; `ask` uses a package's notes when `--notes` isn't given.

In the chat page (headless Chromium on the CPU, the Riverside package published into a scratch site with a router
built with its domain, `work/data/`): the four Riverside questions routed to it were answered right from its notes
(Marta Ilves, Bubbles, 25 dollars, Alder Street). The fifth scored riverside-cooking first but under the cut-off
(0.41 against 0.455), so the base answered it wrongly. Routing is the weak link: the domain's centroids come from
its conversations, which are about cooking in general, so `make-package` writes its facts' questions to
`work/data/route.jsonl` (with it, 3 of the 5 routed by Rust's `route`, against 1 without).

**Wikipedia notes for every domain** (`runs/logs/notes-all.sh`, `notes-dpo.sh`, 2026-10-31). The pets test repeated
for the ten forum domains: the 8B (at 8 bits, `QUANT=q8`) wrote questions from 400 passages of each domain's
hand-picked articles (`data/wiki/<domain>.txt`; `wiki_questions.py system <domain>` is the pets prompt about any
topic), 553–621 a domain, and the 360M (4-bit base) answered each twice, with two notes of about 400 characters
found by words in a store of those articles. Right, mean over the ten domains (by domain in
`runs/logs/notes-all.log`):

| | right |
|---|---|
| the base, no notes | 3.4% |
| the live package, no notes | 7.1% |
| the base with notes | **39.3%** (34.1% parenting – 43.1% cooking) |
| the live package with notes | 28.6% (23.0% parenting – 36.0% diy) |

The packages lose a quarter of what notes give, 2.6 (law) to 19.7 points (cooking): they write twice as much (118
words against 57 for cars) and run on past the note. The pets package did better with notes before its DPO
(32.4%) than after (24.6%). Qwen3-8B, asked whether each question makes sense and its answer is right
(`wiki_questions.py checks`, `yes-no`), passed 96% of them, though some read badly ("How many solutions are there
for exhaust heat management?" → "One"), so scores are over all questions (over the passed ones: 40.2% / 29.2%).

`fetch_wiki.py search` adds the articles a domain's questions lead to: 400 of its training questions (forum and
chat-style, never held-out ones) searched on Wikipedia by their first 12 words that say something, the 300 titles
found most often by rank (1 for the first hit, 1/2 the second, ...) not already listed (`data/wiki/<domain>-search.txt`).
For cooking that is 344 articles and 60,934 passages, 14.9 MB of text against 0.7 MB, so a shipped store needs
cutting down. With it the base with notes gets 39.7% on cooking (43.1% with the hand-picked store alone): more
passages to pick the wrong one from.

Teaching a package to use notes (`improve_data.py notes-pairs`): the 8B writes questions from the found articles only
(958 for cooking, `data/wiki-qa-train/`), the live package answers each four times with notes from the whole store
(`pack-answer --notes`, which now records the prompt with its notes as `asked`), and a reply that says the answer
(as whole words) is chosen over one that doesn't, shortest right against longest wrong, two pairs a question at
most. For cooking, 438 pairs (27% of the replies were right) with its 417 judged pairs, DPO from the live package
(2,000 steps; held-out pairs favoured more than the reference 61.6%). On the hand-picked articles' questions, with
the whole store:

| cooking | right | words |
|---|---|---|
| the base with notes | 39.7% | 59 |
| the live package with notes | 25.0% | 107 |
| **after notes pairs, with notes** | **33.4%** (+8.4) | 94 |
| the live package / after, no notes | 6.7% / 6.8% | 119 / 111 |

More than half the gap to the base closes, and without notes nothing changes.

**All ten domains, with fact pairs too** (`runs/logs/info-dpo.sh`, `info-dpo2.sh`, `info-dpo3.sh`, 2026-10-31 to
11-01). One DPO a domain from the live package on three kinds of pairs: its judged pairs from the last DPO (so it
keeps what it gained), its notes pairs (321–498 a domain), and fact pairs (`fact_check.py pairs`: the live package
answers 600 training questions twice, Qwen3-8B checks every claim, and the reply with fewer false claims is chosen
if the judge rates it no more than 0.5 lower and it makes no fewer true claims than one less than the other; 153–237
a domain, 2.3 false claims fewer on average). Two mixes: the pairs as they are (`runs/packs-info`), and the notes
pairs twice (`runs/packs-info2x`), since on cooking the mix lost half of what notes pairs alone gave. Right on the
hand-picked articles' questions with two notes from the whole store:

| | cooking | law | finance | travel | gardening | diy | fitness | pets | cars | parenting | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the base with notes | 39.7 | 33.6 | 33.3 | 31.9 | 41.3 | 40.9 | 39.8 | 36.4 | 36.2 | 32.3 | 36.5 |
| the live package with notes | 25.0 | 31.2 | 22.2 | 24.6 | 30.3 | 34.1 | 29.5 | 25.8 | 28.9 | 21.7 | 27.3 |
| one of each pair | 29.1 | 37.1 | 31.0 | 31.4 | 37.8 | 43.1 | 34.8 | 30.0 | 38.8 | 25.9 | 33.9 |
| **notes pairs twice** | 33.4 | 37.0 | 31.5 | 33.1 | 42.2 | 45.3 | 38.0 | 30.8 | 42.9 | 27.2 | **36.1** |

Without notes both stay where the live packages are (5–8%). On the judge's 40 test questions a domain (400, against
the live packages; notes given as `pack-answer --notes --notes-min`):

| | judged | false claims an answer (`fact_check.py`) |
|---|---|---|
| the live packages | 7.44 | 1.36 (17.3% of claims) |
| notes pairs twice, no notes | **+0.12 [+0.06, +0.19]** | 1.28 (15.9%) |
| notes pairs twice, notes covering 0.5 of the question | **+0.12 [+0.05, +0.19]** | **1.12 (15.0%), −0.30 [−0.52, −0.08]** |
| notes pairs twice, notes covering 0.3 | +0.08 [+0.00, +0.15] | |
| notes pairs twice, every note | −0.38 [−0.49, −0.27] | 1.39 (20.4%) |
| one of each pair, no notes / 0.5 / every note | +0.05 / +0.08 / −0.31 | 1.22 / 1.27 / 1.19 |

Notes with every question make long advice answers worse, as on 2026-10-29. Cover (`Notes::cover`, the share of
the question's distinct words, weighted by rarity, that a passage has) decides: at 0.5, 11 of the 400 forum
questions got notes and the judge saw no difference; at 0.3, 38 did, and those were judged 0.42 worse
[−0.77, −0.11] than without. On the fact questions (notes pairs twice): every note 36.1% right, cover 0.3 36.5%,
cover 0.5 33.8%. The chat gives notes at 0.5 (`NOTE_MIN` in `front-end/chat/notes.js`). The fact pairs cut false
claims about a sixth, a small effect next to the notes: fact questions about the articles go from 7% right to 34%.

**Most found articles were off the topic.** After the release, typed chat questions (the router's held-out
chat-style ones, 50 a domain) showed it: at cover 0.5, 27 of 500 got notes and those were judged 0.86 worse
[−1.44, −0.31] than without, since a short question shares half its words with all sorts of passages. "How often to
water tomatoes in a dry climate" got a passage of O.J. Simpson's book, "How do I stop my sourdough being so dense?"
a love letter and a parody song. Wikipedia's search on a question's words returns years ("2023 in science"), news
events, elections, sports seasons, shows and celebrities. `scripts/wiki_relevance.py` keeps a domain's hand-picked
articles and, of the found ones, those Qwen3-8B says are not a year, event, election, team, show, song, celebrity or
company and Qwen3-8B or Llama-3.1-8B says are about the topic (`yes-no` on the title and opening): 4 (cars, diy) to
91 (cooking) of about 300. Asked only whether an article is about the topic, both models said no to most hand-picked
ones ("Alternator" isn't about cars), and asked whether it would "help answer the everyday questions people ask",
Qwen3-8B passed none of law's. With the clean stores at cover 0.5, 10 of the 500 typed questions get notes, judged
+0.28 [−0.09, +0.68] against none, and the packages get 31.8% of the fact questions about the hand-picked articles
right at 0.5 (33.8% with the whole store; the base with notes 32.3%; without notes 7%). The packages are 2.0–5.5 MB with their notes. The chat gave notes at 0.7 for the hour between finding
this and shipping the clean stores.

A store of all of a domain's articles, junk included, was 15–20 MB of text (`notes.jsonl` with each passage's source); the deploy
uploads it brotli-compressed (cooking 20.1 → 4.3 MB), since CloudFront compresses neither octet-streams nor files
over 10 MB. On device, which keeps every package in the browser, then fetches about 50 MB and keeps about 200 MB.

**Notes for typed questions make answers worse; the chat gives none since 2026-11-01** (`runs/logs/gate-eval.sh`,
`store-screen.sh`, `store-eval.sh`, `s1-short.sh`). The tests above were forum posts (long, so few clear the gate)
and fact questions written from the stores' own passages. People type short questions. The 8B wrote 991 of 3–9
words (`runs/build/short-questions.jsonl`), and Qwen3-8B judged, for each note a gate gives, whether the passage
helps answer the question (`yes-no`). Gates (`runs/build/gate-variants.mjs`): V0 as the chat had it (cover over all
words); V1 with question words, pronouns, auxiliaries and filler left out (`STOP` in `retrieve.rs` and `notes.js`);
V2 that, and two of the question's content words in the passage (all, if fewer); V3 every content word. Stores: S1
the live clean Wikipedia; S2 plus Stack Exchange's best-voted answers (finance: FiQA) keyed by their questions; S3
plus each domain's Wikipedia categories (`fetch_wiki.py categories`, texts from the 20231101 dump,
`scripts/wiki_dump.py`, junk-checked, 473–629 a domain) and public guides (`scripts/fetch_guides.py`: NHS, gov.uk,
NCSC under the OGL, EPA; many US sites refuse scripts, and that isn't got round). At cover 0.5:

| | short (991): given / a note helps / notes that help | long typed (550) | forum (440) |
|---|---|---|---|
| S1, V0 (live until now) | 476 / 130 / 20% | 11 / 3 / 31% | 8 / 3 / 23% |
| S1, V2 | 683 / 185 / 19% | 73 / 20 / 22% | 14 / 7 / 38% |
| S2, V2 | 945 / 367 / 25% | 420 / 169 / 25% | 34 / 17 / 40% |
| S3, V2 | 958 / 378 / 25% | 434 / 165 / 24% | 34 / 17 / 41% |
| S3, V3 | 683 / 289 / 27% | 50 / 21 / 29% | 1 / 1 / 100% |

Stack Exchange answers double the short questions with a helpful note and give most typed ones a note, but three
notes in four don't help, and the 360M follows them. Judged against the same packages without notes (DRY on, as the
chat): S3 with V2, short questions given notes −0.54 [−0.62, −0.46] (958), long −0.40 [−0.50, −0.31] (434), forum
−0.34 [−0.68, −0.05] (34); the live S1 with V2, short questions given notes −0.59 [−0.70, −0.50] (615 of 894). So
`notes.js`'s `GIVE_NOTES` is false: the chat gives no notes, and the packages ship without them. The retrained
packages stay, being judged better without notes too. A note helps when it holds the answer (the fact questions);
the gate would need to tell those apart, which words alone don't (V3's precision is 27–31%).

**Qwen3.5-0.8B with its packages and notes** (2026-11-02, `runs/logs/q35-notes.sh`, before building a search of our
own that only the question's vector would leave the device for): with the richest stores (`runs/retrieve/<d>-all-c400`:
clean Wikipedia, its categories, public guides, Stack Exchange answers) as the packages' notes, words with the V2 gate
at cover 0.5, notes went to 958 of 991 short typed questions and 434 of 550 long ones. Read blind by Claude, 40 short
questions given notes (`runs/build/q35-blind/set5*`): with notes better in 7, without in 20, 13 ties, net −0.33
[−0.55, −0.07]; answers that wouldn't mislead 13 of 40 with notes, 24 without. The answers take the passages as what
the person said: "a study you mentioned", "the text you provided", "since Miracle Max is correct", "Disclosure: Filip
is CashBase's founder", "a repellent similar to the one you've shared with deer". So a bigger model doesn't make these
notes help either, and our own search waits: it would need passages that hold the answer (a better gate than shared
words, and fewer forum answers, which carry their own people and context) and notes framed so the model neither
quotes nor credits them to the person.
