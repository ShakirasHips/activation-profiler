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
