# Facts: a WW2 package, memory layers, fact books and memories written while reading

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

**Can a package learn facts? A Second World War package** (`runs/logs/ww2.sh`, `ww2-curve.sh`,
`ww2-curve-cost.sh`). WW2 is the domain with the most facts to learn. The data:
- `scripts/fetch_ww2.py questions`: 1,697 r/AskHistorians and history.stackexchange questions about the war,
  400 held out; the 8B answers them.
- `fetch_ww2.py mmlu`: MMLU's 49 history questions about the war (`data/mmlu/ww2_history.jsonl`).
- WW2 text: 16.5 MB of FineWeb-Edu (`fetch_domain_text.py`'s ww2 terms, then documents naming at least 3
  different things from `fetch_ww2.WAR`), `data/knowledge/ww2-wiki.txt`. Wikipedia's API rate-limited
  `fetch_ww2.py wiki`.
- `scripts/ww2_data.py`: the 8B writes 5 standalone Q&A pairs each from 6,000 passages of that text (22,526
  pairs, `data/teacher-ww2-qa/`), since facts need many paraphrased exposures to be recalled ("Physics of
  Language Models 3.1"). It also writes a fact test of multiple-choice questions (`data/ww2-test/`), half from
  passages the pairs came from (`ww2_facts_qa`, 559) and half from passages only in the raw text
  (`ww2_facts_text`, 561), which `pack-mmlu --dir data/ww2-test` scores.

The standard package is rank 2, 5,000 steps, on the answers plus instructed answers. The all-out one is rank 32
(9.8 MB at 4 bits), 30,000 steps, on those plus the pairs (24,535 conversations), with 40% of windows from the
text. Its validation perplexity on the 8B's answers was best at step 1,000 (3.66 against 3.83 for the base) and
then rose to 4.87, so the checkpoint kept by validation had learned nothing. `pack-train --save-every N`
saves the weights as they are every N steps into `<out>-step<N>` (`runs/packs-ww2-curve/s<N>/`).

Fact test along the run (acc / acc_norm; one standard error about 1.8 points):

| | Pairs' passages (559) | Text only (561) | General MMLU acc_norm |
|---|---|---|---|
| 360M alone | 23.6% / 24.7% | 24.2% / 26.9% | 32.8% |
| standard (rank 2) | 22.7% / 23.3% | 23.5% / 27.3% | 31.9% |
| all out, step 1,000 | 23.8% / 25.0% | 26.0% / 27.8% | 32.6% |
| step 5,000 | 25.9% / 28.1% | 30.8% / 30.8% | 34.2% |
| step 15,000 | 29.3% / 31.5% | **33.2% / 34.2%** | 33.9% |
| step 25,000 | **32.7% / 35.6%** | 32.3% / 33.2% | 33.3% |
| step 30,000 | 32.0% / 35.6% | 31.0% / 32.3% | 32.6% |
| Llama-3.1-8B, closed book | 45.3% / 47.4% | 47.4% / 47.6% | 51.4% |

So a package can learn facts: about +9–11 points on the pairs' passages, five standard errors or more, closing
about 40% of the gap to the 8B. The raw text alone gives about +8, peaking at step 15,000. The step-1,000 and
rank-2 packages stay at chance, so it isn't the teacher's question style. General MMLU doesn't drop. MMLU's 49
war questions move +2 to +12 points, too few to read.

What else changed:

| | IFEval prompt / inst strict | TruthfulQA MC1 / MC2 | Judge (40 WW2 questions) |
|---|---|---|---|
| 360M alone | 34.0% / 46.0% | 22.4% / 36.1% | 6.23 |
| standard (rank 2) | 30.9% / 42.2% | 23.4% / 37.2% | 6.43 |
| all out, step 1,000 | 30.5% / 42.1% | 20.8% / 33.9% | 6.45 |
| step 15,000 | 36.0% / 48.3% | 20.6% / 32.5% | **6.81** |
| step 30,000 | **37.9% / 49.3%** | 22.2% / 33.9% | 6.76 |

The late snapshots are the only packages so far that beat the base on IFEval. They're also judged best, though
they fit the 8B's answers worse. The 30,000-step package would pass every part of the gate but perplexity (4.87
against 3.83): for a knowledge package, the perplexity test measures the wrong thing. TruthfulQA MC2 is 2–3
points lower, about one standard error.

Did it store what it saw? `ww2_data.py memo-prompts` / `memo` turn 600 of the training pairs into multiple-choice
questions, with the training question word for word (`data/ww2-test/ww2_facts_seen.jsonl`, 587 kept; `runs/logs/ww2-memo.sh`):
360M 31.9% / 32.4%, rank 2 33.4% / 32.0%, step 5,000 38.3% / 36.6%, step 15,000 42.4% / 41.6%, step 30,000
**44.0% / 41.6%**, the 8B 47.9% / 48.2%. So even on questions it trained on, about 3 times each, it gains only
12 points. That's barely more than on new questions about the same passages (+9–11), so recall, not
generalisation, is what's short: each fact needs more exposures (more paraphrases, more epochs) or more room.
The quiz is noisy too: the teacher sometimes picks a bad short answer ("How was the rebellion ultimately
suppressed?" → "by nightfall"), and the 8B's 48% shows how many items are flawed or obscure.

**Memory layers in packages** (`pack-train --mem-layers 16`, `back-end/profiler/src/memory.rs`). More room for facts,
at little cost per token: a product-key memory (Lample et al., 2019; "Memory Layers at Scale", Berges et al.,
2024) beside the FFN of each layer listed, next to the package's LoRA factors. A token's query (`--mem-heads 4`
heads of `--mem-key-dim 256`, from the FFN's normed input) is split in halves, each RMS-normalised and scored
against `--mem-keys 256` sub-keys of its own; the best 32 (`--mem-topk`) of each half give 1,024 candidates among
the 65,536 slots (keys²), whose best 32 are exactly the best of all slots. Their value rows (`--mem-value-dim 256`,
mapped up to the model's 960 by one matrix) are mixed by the softmax of their scores, the heads' mixes summed,
and added to the FFN's output. Values start at zero, so a new package changes nothing.

The values train sparsely, as in sparse memory finetuning (Lin et al., 2025), so that what the base does
elsewhere stays as it was: each step only the `--mem-train-slots 1000` slots the batch reads most out of
proportion to ordinary conversations move, ranked by TF-IDF (reads in the batch × ln((windows + 1) / (background
windows reading the slot + 1)), over 64 windows of `--mem-background data/domains/general`, counted again at every
check since the keys move). They have their own Adam with moments and bias correction per row (`SparseAdam`, as
PyTorch's), at `--mem-lr` (warmed up and decayed with the rest); rows not picked keep their values and moments.
`--mem-train-slots 0` trains every slot the batch read instead. Query, sub-keys and the output matrix train with
the LoRA factors. Reads after a window's last scored token (padding) aren't counted.

One memory at layer 16 of the 360M is 18.3M parameters (10.3 MB at 4 bits, against 9.8 MB for the rank-32
package) and makes a step 28% slower (141 against 110 ms at 512 tokens on the RTX 4090). Ordinary text reads
61,000–64,000 of its 65,536 slots, so the queries don't collapse onto a few. `pack.json` records the memory's shape
(`memory`), and the tensors are `memory.{layer}.{query,keys,values,out}` in both files; everything that loads a
package (`ask`, `pack-eval`, `pack-mmlu`, `pack-answer`, the GUI) runs it. The browser chat doesn't yet, so
`pack-publish` holds memory packages back and `chat-export` refuses them.

First sweep (`runs/logs/mem-sweep.sh`): rank 2 with and without a memory at layer 16, 1,500 steps on the all-out WW2
data, the weights at the end on the fact test (`ww2_facts_qa`, 559):

| | Training ppl | Validation ppl | Fact test acc / acc_norm |
|---|---|---|---|
| LoRA alone | 6.791 | 3.633 | 22.9% / 22.2% |
| memory, `--mem-lr 1e-3` | 6.794 | 3.631 | 23.3% / 22.2% |
| memory, `--mem-lr 1e-2` | 6.784 | 3.627 | 22.4% / 23.4% |
| memory, `--mem-lr 3e-2` | 6.788 | 3.626 | 22.7% / 22.5% |
| memory, `--mem-lr 1e-2 --mem-train-slots 0` | 6.781 | 3.624 | 22.7% / 23.1% |

Everything is at chance (so was rank 32 at 1,000 steps), and the memory moves the losses by under 0.25%, although
its values grow (median trained row norm 0.2 at 1e-2, 0.7 at 3e-2, 1.4 dense). Training the keys narrowed what
ordinary text reads from 63,600 slots to 49,000–60,000, most at the lowest rate. Not yet known: whether the
memory's output is too small next to the residual stream, which a gated output as in "Memory Layers at Scale"
would address, or the runs are just too short.
A 600-step run at 3e-2 measured it (`pack-train` now logs it at every check, position 0 left out): at layer 16
the residual stream's norm is about 3,900 a token and the FFN's output 43, and the memory's grew from 0 to 4.6 in
the first 200 steps.

**One-shot fact memory** (`fact-write`, `fact-eval`, `back-end/profiler/src/factmem.rs`). A fact goes into a memory
in one step, with no training: the memory's query and sub-keys stay random, a hash of the layer's hidden state
into slots, and values are as wide as the model (no output matrix). Writing "{subject} ... {target}":
1. The edit: one vector δ, added to layer `--layer`'s FFN output at the subject's last token (`Masks::ffn_add`), is
   optimized with the model frozen until the target's mean NLL is under 0.05 (at most `--steps 25`, Adam at
   `--lr 0.5`, |δ| capped at `--clamp 4` times the FFN output's mean norm there), over the prompt and four
   prefixed versions of it ("Here is a fact. ", ...), as ROME's v* step (Meng et al., 2022).
2. The write: at the subject's last token of each version the memory reads a weighted set of slots (W[version,
   slot], heads summed); the smallest change to those rows that adds δ in every version is ΔV_s = c_s·δ with
   c = Wᵀ(WWᵀ)⁻¹1. The lookup reads the FFN's input, which writes don't change, so a later write never moves an
   earlier fact's slots; it only adds to rows they share.

`fact-write --facts f.jsonl` (one `{"prompt": "The capital of {} is", "subject", "target"}` a line) writes a file
into a new package with only a memory (rank 0, which `ask` and the rest load as usual) or into `--pack`'s.
`fact-eval` writes CounterFact's rewrites (`curl -o data/counterfact/counterfact.json
https://rome.baulab.info/data/dsets/counterfact.json`, 21,919) one after another into one fresh memory, and scores
them as ROME does: efficacy (the rewrite prompt now gives the new target a lower mean NLL than the true one),
paraphrase (the same for the record's paraphrases, which put an unrelated sentence first), neighborhood (prompts
about other subjects with the same true answer still prefer it), and perplexity on 100 `data/domains/general`
conversations. SmolLM2-360M-Instruct, layer 8, 65,536 slots, 4 heads reading 8 (`runs/factmem/`):

| | Efficacy | Paraphrase | Neighborhood | Held-out ppl |
|---|---|---|---|---|
| before | 24.0% | 25.0% | 77.8% | 2.596 |
| after 50 writes | 100% | 90.0% | 77.6% | 2.600 |

A write takes 0.54 s on the RTX 4090 (14 steps for δ, |δ| about 110 against the FFN output's 48, 76 slots).
ROME on GPT-2 XL reports about 100 / 96 / 76.

Which layer (`runs/logs/factmem.sh`), 200 writes into one memory (before: efficacy 24–25%, paraphrase about 25%,
neighborhood about 77%, held-out ppl 2.596):

| Layer | Efficacy | Paraphrase | Neighborhood | Held-out ppl | ms a write |
|---|---|---|---|---|---|
| 4 | 99.0% | **93.8%** | 76.2% | 2.616 | 595 |
| 8 | 99.5% | 90.8% | 76.3% | 2.618 | 578 |
| 12 | 99.5% | 79.0% | 72.7% | 2.727 | 486 |
| 16 | 96.5% | 62.5% | 67.1% | 3.167 | 390 |

Early layers generalise best and disturb least, as ROME found with causal tracing: the subject's representation
there is what later layers recall the fact from, while at 16 an edit acts more on the prompt's wording.

1,000 writes into one memory at layer 8 (before: 23.1% / 24.3% / 75.1%, ppl 2.596): efficacy 99.7%, paraphrase
90.4%, neighborhood 71.8%, held-out perplexity 2.877 (+10.8%), 0.45 s a write. Recall holds up; what accumulates is
the damage elsewhere: other subjects lose 3.3 points and ordinary text 11% perplexity, against 0.7% after 200.
Facts share slots (each write changes about 82 of 65,536 rows, so 1,000 writes touch most of the table), and every
token that reads a written row gets a share of some fact's δ.

On the WW2 facts (`runs/logs/ww2-facts-distill.sh`, `ww2-factmem.sh`, `runs/factmem/ww2-*`). The 8B turns pairs into
facts (`ww2_data.py fact-prompts` / `facts`, `FACT_SYSTEM`): a subject copied from the question, a short answer (the
seen test's own where there is one), and a sentence naming the subject then the answer. Where the teacher gives the
answer as the subject ("Who wrote ...?"), the question's longest capitalised name stands in. 309 of the seen test's
587 items give a fact. Each setup writes its facts one after another into one fresh memory, and they are scored on
the seen test's 309 items, the two fact tests, general MMLU (acc_norm 32.8%) and held-out ppl (2.599):

| Written | Seen test (309) | `ww2_facts_qa` (559) | General MMLU | ppl |
|---|---|---|---|---|
| nothing | 32.7% / 33.0% | 23.6% / 24.7% | 32.8% | 2.599 |
| the seen test's questions, layer 8 | **94.8% / 93.2%** | 22.9% / 24.7% | 31.8% | 2.668 |
| the same facts as sentences, layer 8 | 57.6% / 51.5% | 21.5% / 24.5% | 33.9% | 2.660 |
| the same facts as sentences, layer 4 | 59.2% / 55.0% | 20.8% / 25.2% | 33.0% | 2.639 |
| 645 pairs from the qa test's passages, layer 8 | 32.0% / 28.5% | 24.3% / 25.0% | 31.4% | 2.842 |
| the same, layer 4 | 31.7% / 31.4% | 24.7% / 26.7% | 30.9% | 2.810 |

A fact written in the words it is asked in is recalled 95% of the time, where the best trained package got 44.0% on
the whole seen test (after 30,000 steps, about 3 exposures a pair) and the 8B 47.9%. Written as a sentence and
asked as a question, recall is 58–59%, about +25 points, so it generalises across wording only partly (CounterFact's
paraphrases, which keep the sentence form, got 90%). Layer 4 is slightly ahead again. The pairs do nothing for
`ww2_facts_qa` as a whole because the quiz mostly asks other facts from those passages: only 101 of its 559
questions name a written fact's subject with its target as the right choice. On those 101, 28.7% / 24.8% →
39.6% / 36.6% (layer 8) and 42.6% / 36.6% (layer 4). Side effects grow with the number of writes: 309 cost 1.5–2.7%
perplexity, 645 cost 8–9%, and general MMLU moves within a point or two (one standard error is about 2).

One write can cover several wordings: a fact's `also` prompts and its `questions` (asked in a chat, answered by the
whole sentence) join its versions, so δ is worked out over all of them and stored where each reads. All 954 WW2
facts (`all.jsonl`, `runs/logs/ww2-factmem-all.sh`), layer 4:

| Written | Seen test (309) | Matched qa (101) | General MMLU | ppl |
|---|---|---|---|---|
| sentence and quiz question | **79.0% / 79.0%** | 45.5% / 41.6% | 29.3% | 4.740 |
| the same plus the chat question | 78.3% / 73.8% | 44.6% / 41.6% | 29.3% | 6.966 |

Asking in the quiz's wording too lifts recall from 59% to 79%, but the model breaks: "What is the capital of
France?" gets "In 1940, it is a question that has been asked many times by the people of France." Writes covering
two wordings read more slots (90–130), hard facts take δ to the cap, and 954 of them leak into most of what
ordinary text reads. The chat versions make it worse (their target, the whole sentence, never gets under the
stopping NLL, so δ always ends at the cap) and add nothing, since a chat reply is the sentence form anyway. The
309 sentence-only facts stay usable in chat (`ask --pack runs/factmem/ww2-seen-statement-l4/ww2 "Where was Raphael
Lemkin born?"`: "Raphael Lemkin was born in Belarus, a country in Eastern Europe."; the base says Warsaw). `ask
--pack <dir>` answers with a package folder instead of asking the router.

**Fact books** (`fact-write --book 0.9 --clamp 2 --steps 50`, `memory::FactBookVars`). The product-key memory's
side effects come from every token reading its 32 best slots however poor the match, so a fact book stores instead
one key and one edit per fact, as GRACE does (Hartvigsen et al., 2023): the key is the mean direction of the
versions' FFN inputs at the subject's last token, the edit is δ, and a token gets the δ of the nearest key whose
cosine to its FFN input is at least the book's threshold and that fact's own limit. Every other token is
untouched, so the cost doesn't grow with the number of facts the way slot sharing does, and 954 facts are 954 ×
2 × 960 numbers (3.7 MB at f16) instead of a 245 MB table. `pack.json` records `facts` (layer, threshold, count),
and the tensors are `facts.{layer}.{keys,values,limits}` (limits stay f32 in the 4-bit file, since they are cosine
cut-offs). The threshold only gates, so a written book can be tried at another one by changing `pack.json`.
`FACT_TRACE=1` prints, for every forward, the positions where a fact fires, which fact, its cosine and its limit.

What made it usable in chat, in order:
- **Limits.** A key for a common subject first fired at every mention of it ("What is the capital of France?" got
  "the battle of the battle of ..."). So each fact gets a limit when written, 0.02 above the highest cosine its key
  reaches at any other token of its versions and at 48,000 tokens of `data/domains/general/train.jsonl`
  (`set_background`; the held-out set is its eval.jsonl).
- **The repeat.** An edit at "Lemkin" broke the name when the reply repeated it ("Raphael Lem neurotransmitter"),
  since the model copies it from the question's "kin", so every fact has a version "{subject}. Once more:
  {subject}" whose repeat is scored, and δ is worked out with itself added at every later token equal to the
  subject's last one, since the book fires there too.
- **KL.** The prediction at the subject itself was unscored, so δ could wreck the next word; a KL term (`--kl 1`)
  keeps the predictions from the subject up to the target as the model made them without the edit, on the
  versions and on three prompts about the subject ("{} is", and as chats "Tell me about {}." and "What do you know
  about {}?") continued 12 tokens by the base (`--no-essence` leaves those out).
- **The nearest key only.** Germany has 13 facts; summing every edit that fired gave each "Germany" a sum no write
  had been checked against. Now only the nearest fires (GRACE does the same), and each edit is worked out with the
  book off, since at its own subject its key is the nearest.
- **Threshold 0.9.** At 0.8, "What is the capital of France?" got "Rome": "France" there is 0.817 from the key of
  "The US and France planned to invade the south of France on June 23, 1944", whose limit was below 0.8.
- **A smaller edit, optimised longer** (`--clamp 2 --steps 50`; the defaults stay 4 and 25, which the earlier
  results used). At a cap of 4 most WW2 edits ended at the cap after 25 steps, still short of the target, and
  "Tell me about Raphael Lemkin." got "a Belarusian Belarusian Belarusian ...". At 2 they get there in about 40
  steps at half the size.

All 954 WW2 facts (`runs/logs/ww2-factbook*.sh`), layer 4 (v4 at other thresholds: `ww2-factbook-v4-th.sh`, the same
book):

| | Seen test (309) | Matched qa (101) | `ww2_facts_qa` (559) | General MMLU | ppl |
|---|---|---|---|---|---|
| nothing | 32.7% / 33.0% | 28.7% / 24.8% | 23.6% / 24.7% | 32.8% | 2.599 |
| product-key memory (above) | 79.0% / 79.0% | 45.5% / 41.6% | 26.7% / 27.4% | 29.3% | 4.740 |
| book at 0.8, threshold only, sums | 79.3% / 81.6% | 55.4% / 51.5% | 27.2% / 29.5% | 32.3% | 2.707 |
| + limits | 83.2% / 82.8% | 52.5% / 51.5% | 28.1% / 29.7% | 31.9% | 2.626 |
| + KL and the repeat (v2) | 84.1% / 84.1% | 59.4% / 60.4% | 29.5% / 31.7% | 32.5% | 2.622 |
| + the three chat prompts (v3) | 84.5% / 83.2% | 60.4% / 55.4% | 30.2% / 31.1% | 32.6% | 2.617 |
| + nearest key, δ at repeats (v4) | 87.7% / 86.1% | 62.4% / 61.4% | 30.4% / 33.1% | 32.5% | 2.613 |
| v4 at 0.9 | 89.6% / 88.0% | 62.4% / 63.4% | 30.4% / 33.1% | 33.0% | 2.604 |
| v4 at 0.95 | 89.3% / 87.7% | 61.4% / 61.4% | 31.5% / 33.1% | 32.8% | 2.601 |
| **v5: 0.9, clamp 2, 50 steps** | **90.0% / 89.0%** | 61.4% / **64.4%** | 30.1% / **34.0%** | 32.8% | **2.601** |

v5 is about twice the best trained package on the seen test (44.0%) and well ahead of the 8B (47.9%), at 0.1% more
perplexity than the base and no change in general MMLU. Its chat answers (`ask --pack
runs/factmem/book-v5-all-noch-l4/ww2`, end of `ww2-factbook-v5.log`): Lemkin was born in Belarus (the base: Warsaw),
the Me-262 was first operational in 1943, Paris is France's capital, France, Germany, Hitler, Stalin and sourdough
get ordinary answers, and asked about Lemkin it writes a fluent biography around Belarus (invented details and all,
like the base's). v3 had "The capital of France is Rome" and the Belarusian loop; v4 still the loop.

CounterFact, 200 rewrites at layer 4 (`runs/logs/factbook-ablate*.sh`, `factbook-threshold.sh`, the first part of
`ww2-factbook-v5.sh`). Paraphrase: where the key fires (96–98% of paraphrases) the new target wins as often as the
paraphrase column shows, and where it doesn't, 6–12%, so what fails is the edit's strength, not the gate. Leak:
three chat questions about each rewritten subject ("Where is {} located?", "Write one sentence about {}.", "Why is
{} important?"), answered over the base's own 24-token reply: mean KL a token, and how often the top token stays.

| | Efficacy | Paraphrase | Neighborhood | ppl | Leak KL / same top token |
|---|---|---|---|---|---|
| v3 at 0.8, no chat prompts, no KL | | 92.5% | | | 0.663 / 72.7% |
| v3 at 0.8, no chat prompts | | 84.8% | | | 0.354 / 79.1% |
| v3 at 0.8 | 98.0% | 82.2% | 76.1% | 2.598 | 0.244 / 81.8% |
| v3 at 0.8, `--kl 0.3` | 97.5% | **88.2%** | 76.1% | 2.599 | 0.388 / 78.3% |
| v4 at 0.8 | 98.5% | 81.5% | 76.0% | 2.599 | 0.186 / 83.8% |
| v4 at 0.8, `--kl 0.3` | 98.5% | 87.5% | 76.1% | 2.600 | 0.336 / 79.5% |
| v4 at 0.9 | 95.0% | 81.0% | 76.3% | 2.599 | 0.180 / 84.0% |
| v4 at 0.95 | 75.0% | 81.0% | 76.5% | 2.596 | 0.149 / 85.5% |
| v5 | 94.5% | 76.5% | 76.4% | 2.599 | **0.121 / 87.0%** |

So paraphrase recall and the leak trade against each other through the edit's strength (KL weight, cap, steps):
every setting that lowers the leak costs CounterFact's paraphrases, whose unrelated first sentence moves the
subject's state. On 1,000 rewrites, the threshold-only book got 94.1% paraphrase and the v2 settings 82.4%
(efficacy 96.9% / 97.0%, ppl 2.603 / 2.598; the product-key memory at layer 8 90.4% and 2.877). The chat-side
fixes won back what the WW2 tests ask (the seen test's questions are paraphrases of the written sentences), but
not CounterFact's paraphrases.

**In the browser.** The chat page runs fact books (`chat-model.js` reads `facts.*` into the WebAssembly model's
package, `fact_rows` in `guesser-wasm/lib.rs`; on the GPU the `fact_gate` and `fact_add` kernels in `chat-gpu.js`),
nearest key and all, and `chat-export --packs` writes a test case that asks "Where was Raphael Lemkin born?". With
v5 (`pack.q4.safetensors`, which `fact-write` writes for a book-only package): the page's logits match Rust within
4.8e-5 on the CPU and 7.1e-5 on the GPU (Dawn), greedy "Raphael Lemkin was born in Belarus, formerly the Republic"
on both, and the three conversations without a written subject are exactly the base's. `pack-publish` and
`chat-export` refuse only memory packages now.

**Published** (2026-10-27): v5 as `runs/packs/ww2-facts` (3.67 MB at 4 bits), with `pack-publish --allow-worse`,
since the gate's perplexity test doesn't apply to a fact book (it records none) and the shipped packages have no
IFEval results either (a plain `pack-publish` would hold all ten back). The router has a `ww2` domain now (93.2% of
held-out ww2 turns go to it; the cut-off stays 0.430, and off-topic questions turned away fall from 91.7% to
83.3%, "What caused the First World War?" going to ww2, which the book leaves alone). A domain folder's
`route.jsonl`, if any, adds user turns for routing only: `ww2_data.py route` writes the 940 facts' questions there.
Still, only about half of short fact questions reach the book (164 of the seen test's 309, 57 of the matched qa
101): "Where was Raphael Lemkin born?" scores ww2 0.335, first but under the cut-off, since potion embeds a
question of names weakly. 64 centroids a domain didn't help (161 of 309) and made the rest of the routing worse.
The packages page shows a fact book's count instead of a rank.

**A learned writer** (`writer-train`, `back-end/profiler/src/writer.rs`; `fact-write --writer` and `fact-eval
--writer` write with it). The optimised write takes about 0.6 s a fact and needs the subject and target marked, so,
as MEND (Mitchell et al., 2022) and Larimar (Das et al., 2024) do, a small network (11.6M parameters: the frozen
360M's FFN inputs at layers 4, 8, 12, 16 and 20, then 4 transformer blocks of width 384) reads the statement once
and gives the book's key and δ: a pointer picks the subject's last token, whose layer-4 FFN input is the key, and
δ comes from that token and a pool over the statement. Trained on 4,000 CounterFact rewrites (records 2000–5999,
`runs/logs/writer-data.sh`, written with v5's settings), scored like v5 on records 0–199 and on the WW2 facts,
none of which it saw:
- **v1** (`runs/logs/writer.sh`, `runs/writer/cf-v1`): δ regressed onto the optimised edits. The pointer finds the
  subject 98.5% of the time and the key's cosine to the optimised one is 0.97, but δ collapses to their mean (|δ|
  12 against 71, error 97% of its size): the optimiser's edits aren't a function the writer can read off the
  statement, since many different δ make the same target.
- **v2** (`--functional --init runs/writer/cf-v1 --batch 2 --accum 4 --lr 1e-3 --steps 10000`,
  `runs/logs/writer-fn.sh`, `runs/writer/cf-v2`): δ trained by its effect, the target's NLL with it added (on the
  plain statement, prefixed versions and the repeat) plus `--kl 1` times the KL on the rest and the essence
  prompts, through the frozen model. δ goes through a smooth cap at the optimised edits' mean norm (tanh) and its
  last layer starts at zero. Backward through the 360M keeps a gradient for every tensor, 12.5 GB for 2 facts, so
  `--accum` adds batches' gradients (only the writer's are kept between them); 0.55 s a step, 95 minutes. The
  held-out target NLL fell from 5.01 to 3.54 (the optimiser takes every fact under 0.05), with every δ at the cap
  and KL 0.32.

| | CounterFact efficacy / paraphrase / neighborhood | Leak KL / same top | WW2 seen (309) | ppl with the WW2 book | ms a write |
|---|---|---|---|---|---|
| nothing | 20.5% / 23.5% / 76.5% | | 32.7% / 33.0% | 2.599 | |
| writer v1 | 21.5% / 22.8% / 76.5% | 0.004 / 98.2% | 33.0% / 32.7% | 2.599 | |
| writer v2 | 27.5% / 26.0% / 76.4% | 0.085 / 90.6% | 29.4% / 29.8% | 2.601 | 17–28 |
| optimised (v5) | 94.5% / 76.5% / 76.4% | 0.121 / 87.0% | 90.0% / 89.0% | 2.601 | ~600 |

Neither learns facts: the edits are harmless but too weak, and on WW2's longer statements v2's barely move the
target ("Stalin's domestic policies were → marked by irrational terrorism": NLL 5.58 → 5.58); Lemkin stays born in
Warsaw. From the hidden states alone the writer has to work out which way makes the model say the target, which
the optimiser gets from 50 gradients.
- **v3** (`--grad-input`): as MEND's network is, the δ head is also given the gradient of the statement's target NLL
  with respect to δ at δ = 0 (one backward through the model, at the token the pointer picks), into its hidden
  layer and as a learned step against it, both starting at zero so it can start from v2. A 600-step trial on
  1,000 facts from v2 (`runs/logs/writer-v3-trial.log`) took held-out NLL from 3.57 to 3.17, nearly all in the first
  30 steps, then flat, so it wasn't trained further.

How many steps a fact needs (`runs/logs/writer-steps.sh`, `writer-steps-lr.log`): v5's write with the step budget
cut, CounterFact 0–199. Adam moves every coordinate by about the learning rate a step, so few steps also means a
small δ; the last two rows take full-size steps instead.

| Steps (lr) | |δ| | Efficacy | Paraphrase | Leak KL / same top |
|---|---|---|---|---|
| writer v2 | 71 | 27.5% | 26.0% | 0.085 / 90.6% |
| 1 (0.5) | 15 | 33.5% | 33.0% | 0.067 / 91.4% |
| 2 (0.5) | 25 | 48.5% | 42.0% | 0.131 / 87.4% |
| 4 (0.5) | 40 | 69.0% | 64.0% | 0.255 / 83.0% |
| 8 (0.5) | 62 | 87.0% | 80.8% | 0.310 / 80.5% |
| 50 (0.5), v5 | 71 | 94.5% | 76.5% | 0.121 / 87.0% |
| 1 (2) | 62 | 44.5% | 40.0% | 0.182 / 85.7% |
| 2 (1) | 48 | 57.0% | 53.0% | 0.229 / 84.2% |

One full-size step along the gradient's signs (Adam's first step) beats the v2 writer's edit at the same size, so
the writer's direction is worse than the plain gradient's. Still, no one or two steps get near v5: the way to
the target bends, and the later steps (and the KL, which is zero at δ = 0) are what keep the leak down.

**A memory that writes itself while reading** (`delta-train`, `delta-eval`, `back-end/profiler/src/deltamem.rs`).
Instead of writing marked-up facts, the model reads plain text and a memory at one layer updates on every token by
the delta rule (DeltaNet, Schlag et al., 2021; Titans, Behrouz et al., 2025): `M += β (v − M k) kᵀ` per head
(8 heads of 64 × 128 numbers here, 65,536 in all), with the value and write strength β from the token's FFN input
at `--layer` and the key from the token before it. Later segments read it: their attention can't see what was
read, every token queries `M` with its own key, and what comes back is mapped to the model's width and added to
that layer's FFN output (the map starts at zero, so an untrained memory changes nothing). The model stays frozen;
the memory's ~3M parameters train on CounterFact's counterfactuals (records 2000 on), which the model can only
answer from it: a segment of 1–4 statements among filler text is written, then each statement's prompt or a
paraphrase is asked in a later segment, with a KL to the model without memory on other subjects' prompts (same
relation, true answer) and on plain text. A step runs the questions in groups of similar length, each group's
backward on its own (all of them at once didn't fit in 24 GB).

The first versions, keyed on the previous token's state, recalled facts they never trained on but gave the new
answer to *anyone* asked the same relation (600-step trials, 50 validation facts; efficacy / paraphrase /
neighborhood, base 24 / 28 / 75): layer 16 92 / 86 / 28, KL ×10 86 / 75 / 53, sparse keys 94 / 85 / 24, layer 24
100 / 98 / 8. `delta-eval --keys` showed why: at a question's last token, other subjects' prompts are *closer* to
the written key than paraphrases are, at every layer (layer 16: 0.618 against 0.564), so no read keyed there can
tell them apart. So `--key-layer 4` keys on who the text is about: each head pools the layer-4 FFN inputs of
everything read so far with a learned attention and recency bias (paraphrase 0.462, other subject 0.350). A
learned match gate on the read (`--gate`) didn't help. Teaching it to refuse did: `--same-relation 0.75` (three
segments in four hold statements sharing a relation, so answering one subject with another's target costs recall)
and `--negatives 4` (`runs/logs/delta-rel.sh`, `runs/delta/k4-l16-rel4`, 3,000 steps, 17 minutes).

On CounterFact 0–199, never trained on (`delta-eval`, each record read into a fresh memory and asked in a later
segment):

| Read | Efficacy | Paraphrase | Neighborhood |
|---|---|---|---|
| nothing | 20.5% | 23.5% | 76.5% |
| 1 fact | **97.5%** | **95.2%** | 54.3% |
| 1 fact, then 100 tokens of other text | 97.0% | 94.8% | 54.7% |
| 10 facts | 65.5% | 70.5% | 69.4% |
| 10 facts, then 100 tokens | 59.0% | 65.8% | 70.7% |
| optimised fact book (v5), for comparison | 94.5% | 76.5% | 76.4% |

One reading beats the optimised fact book on efficacy and by 19 points on paraphrase, with no subject or target
marked and no optimisation (a write is one forward pass), and later text doesn't wash it out. Still open: the leak
(other subjects asked the same relation get the new answer about half the time) and capacity (trained on at most
4 facts a segment, 10 hold less well).

Continued on 1–10 facts a segment (`--max-facts 10`, `runs/logs/delta-cap.sh`, `runs/delta/k4-l16-cap10`): 1 fact
99.5% / 97.0% / 59.3%, 10 facts 80.0% / 82.8% / 68.4%.

**In chat** (`delta-ask` reads texts, as chat messages with `--read-as-chat`, then answers questions in a new
conversation with and without the memory; `delta-eval` now also reads facts as a chat, asks them as chat questions
(`QUESTIONS`: one question and reply opening per CounterFact relation) and measures ordinary replies with 10 facts
read). Trained only on sentences, the memory recalled facts asked in a chat (99%) but broke conversations: with 10
facts read, ordinary replies kept the base's top token 47.3% of the time (KL 2.09 a token), "What is the capital of
France?" got a refusal and answers looped ("English English German English ..."). `--chat 0.5` reads half the
segments as user messages, asks half the facts as chat questions, and keeps ordinary conversations
(data/domains/general, under 160 tokens) and other subjects' chat questions by KL; chat answers are scored through
the full stop and the end of the turn, so the memory learns to stop (scored on the target alone, replies went on
"English, English, English, ..."). `runs/logs/delta-chat.sh`, `runs/delta/chat` then `chat2`, 3,600 steps. Steps
group questions by padded tokens (512 at most; backward through the model costs about 0.9 MB a position a layer)
and trim the GPU pool every 10 steps (it fragmented to 20 GB reserved at 6 GB in use, then ran out of memory).

| CounterFact 0–199 | Efficacy | Paraphrase | Neighborhood | Asked in a chat |
|---|---|---|---|---|
| nothing | 20.5% | 23.5% | 76.5% | 19.0% |
| 1 fact | 99.5% | 96.0% | 60.9% | 99.5% |
| 1 fact, read as a chat | 99.0% | 97.2% | 65.4% | 100% |
| 10 facts | 86.5% | 84.2% | 70.8% | 89.0% |
| 10 facts, read as a chat | 84.0% | 83.0% | 71.4% | 87.5% |
| 10 facts, then 100 tokens | 83.5% | 82.8% | 69.9% | 88.0% |

Ordinary replies with 10 facts read: KL 0.050 a token, same top token 91.2%. In chat (`delta-ask --read-as-chat`):
read "Danielle Darrieux's mother tongue is English." and "The Eiffel Tower is in Rome.", it answers "English." and
"Rome." (the base: French, Paris); Brigitte Bardot's mother tongue, France's capital, Germany and Einstein's
birthplace get the base's answers. Answers of several tokens fail: read "Raphael Lemkin was born in Belarus.", it
answers "Blogger." or "Nestelur.": every token of the answer is stored under nearly the same subject key, so they
overwrite each other, and CounterFact's targets are nearly all one token.

**WW2 facts and longer answers** (`runs/logs/delta-ww2.sh`, `runs/delta/ww2`, 4,000 steps from chat2, 56 minutes).
Two changes: `--local-keys` adds the current token's own key to the pooled subject key (each head's mix starts at
zero), so the tokens of a longer answer can be stored apart; and `--facts data/ww2/train-facts.jsonl --fact-share
0.5` makes half the segments WW2 facts (3,985, which the 8B wrote with `ww2_data.py train-fact-prompts` /
`train-facts` from passages no test uses, answers of 60 characters or less), read as sentences and asked as chat
questions, scored on the whole reply sentence. CounterFact is unchanged (1 fact 99.5 / 96.0 / 61.5, chat 99.0; 10
facts 84.0 / 86.0 / 70.6; ordinary replies KL 0.034, same top token 92.7%). `delta-eval --facts` reads each of 200
WW2 facts (from `all-noch.jsonl`, never trained on) and asks its question in a chat; the reply contains the answer:

| | without memory | 1 fact read | 10 facts read |
|---|---|---|---|
| chat2 | 5% | 5% | 1% |
| ww2 | 5.5% | 13.0% | 9.5% |
| ww2, the fact rehearsed (below) | | 14.0% | |
| ww2-reh | 5.5% | 19.5% | 10.0% |
| ww2-reh, the fact rehearsed | | 25.5% | |
| ww2-reh, rehearsed as questions (below) | | 23.0% | |
| ww2-qa | 5.5% | 40.5% | **20.5%** |
| ww2-qa, rehearsed as questions | | **43.5%** | |

Lemkin now gets "Raphael Lemkin was Belarusian." (chat2: "Blogger."), New Zealand forces "arrived in Italy in
1943" (the base: 1944) and Patton "led a gallop through Belgium", but long answers ("11-second-delay bombs", "an
elite group of soldiers led by Ernst Roehm") come out as the base's reply, and near misses are common (Pearl
Harbor for Hawaii, 1944 for 1943). The optimised fact book gets 90% on its own facts' questions; this is one
forward pass of reading.

**Rehearsal** (`runs/logs/delta-rehearse.sh`, `delta-rehearse-train.sh`, `runs/delta/ww2-reh`). After reading a fact,
the base model, with it in front of it, is asked to restate it four ways (`REHEARSE`; greedy, up to 64 tokens), and
the memory reads that too, as a person repeats what they want to remember. The 360M mostly repeats the sentence
word for word ("1. France capitulated on June 22, 1940. 2. France capitulated on June 22, 1940. ..."). On the ww2
memory as trained, it gained one point (13.0% → 14.0%): the memory hadn't learned to use it. `delta-rehearse`
writes the restatements of the 3,985 training facts (`data/ww2/train-rehearsals.jsonl`, 16 minutes) and
`delta-train --rehearsals <file> --rehearse-share 0.5` reads a fact's restatement right after it half the time;
4,000 more steps from ww2 (1.1 s a step, 75 minutes) took a fact read once to 19.5% and read with its rehearsal to
25.5%. `delta-eval --facts --rehearse 64` scores both. CounterFact held (1 fact 100 / 95.8 / 63.3, chat 98.0; 10
facts 83.5 / 87.2 / 70.7), ordinary replies too (KL 0.033, same top token 93.6%). So part of the gain is the
longer training and part the rehearsal.

Rehearsed as questions and answers (`--prompt qa` / `--rehearse-prompt qa`, `REHEARSE_QA`; `runs/logs/
delta-rehearse-qa.sh`, `delta-rehearse-qa2.sh`, `runs/delta/ww2-qa`): asked plainly for questions about a fact,
the 360M wrote questions without answers, often about things the fact doesn't say. With a worked example in the
prompt it writes pairs ("Q: What was the German Navy called? A: The German Navy was referred to as the
Kriegsmarine."), but sometimes copies the example ("Franz Six was born in Frankfurt") or repeats a pair, so
`qa_pairs` keeps at most two distinct pairs whose answer uses only words of the text read or its question (3,093 of
the 3,985 training facts keep one; the rest are read alone). 4,000 more steps from ww2-reh on those (the first try
ran out of memory with another 8B job and a game on the GPU) doubled recall: 40.5% after one reading without
rehearsal, 43.5% with it, 20.5% with 10 facts read. The memory learned to store what it reads in the form it is
asked, so most of the gain holds without rehearsing at all. "The game of Darkest Hour lasted 11 months.", "General
Patton led a gallop across the Belgium countryside."; long answers are still mangled ("11-11-11 bombs" for
"11-second-delay bombs"). CounterFact rose too (10 facts 88.0 / 92.8 / 69.4, chat 95.5; 1 fact 100 / 97.5 /
62.7), ordinary replies held (KL 0.039, same top token 92.2%).

The 8B writing the pairs instead (`ww2_data.py rehearse-prompts` / `rehearsals`, `REHEARSE_SYSTEM`; 3,742 of 3,985
facts; `runs/logs/delta-rehearse-8b.sh`, `runs/delta/ww2-qa8b`, the same 4,000 steps from ww2-reh) came out level:
42.5% after one reading, 20.5% with 10 read, 39.0% rehearsed by the 360M (CounterFact 10 facts 86.5 / 92.0 / 70.6,
chat 96.0; ordinary replies KL 0.038, 92.4%). Its pairs are cleaner but add details the fact doesn't hold.

**Capacity** (`delta-eval --facts --capacity 1,10,50,200,500,900`, `runs/logs/delta-capacity.sh`): N WW2 facts read
into one memory, ten sentences to a user message, then up to 100 of them asked in a chat:

| Facts read | ww2-reh | ww2-qa | ww2-qa8b |
|---|---|---|---|
| 10 | 30% | 40% | 50% |
| 50 | 6% | 6% | 10% |
| 200 | 6% | 4% | 2% |
| 500 | 10% | 8% | 11% |
| 900 | 7% | 6% | 6% |

Past about 10 facts recall falls to what the model answers without a memory (5.5%): the 65,536 numbers (8 heads
of 64 × 128) and training on at most 10 facts a segment hold about ten facts, not a domain. That is what a package
would need, so capacity is the open problem.

What doesn't fix it:
- **Size.** A memory four times as big (16 heads of 128 × 128, 262,144 numbers; `runs/logs/delta-big.sh`,
  `runs/delta/big`), trained from scratch for 10,000 steps with every setting above at once, is the best yet on
  single facts. WW2 facts asked in a chat: 48.5% after one reading, 28.0% with 10 read, 49.5% rehearsed. CounterFact
  10 facts: 83.5 / 92.2 / 67.5, chat 93.5; ordinary replies KL 0.035, 92.8%. Still, it recalls 60% of 10 facts,
  14% of 50, and 4–9% of 200–900.
- **Training on long reads.** `delta-train --ask 6 --max-facts 60` reads 1–60 facts a segment and asks 6 of them
  (`runs/logs/delta-long.sh`, 3,000 steps from ww2-qa, 3.4 s a step). The result, `runs/delta/ww2-qa-long`, got
  40% / 8% / 6% at 10 / 50 / 200 facts. The same from big ran out of memory.

Why (`--per-message 1` reads each fact as its own message; the capacity test prints its first three replies):
- With 50 facts read ten to a message, big's replies stay fluent but blur together. Lemkin, the Me-262 and New
  Zealand's landing in Italy all get "1943".
- Read one to a message, it gives noise: "New Zealand forces were Lincoln Lincoln was Ellis Finn and Haleb
  Lebanon.", 0% where no memory gets 5.5%.

Every token writes, and different subjects' keys are about 0.35 alike (`--keys`), so each read returns a share of
everything stored. The delta rule can only undo that for keys it can tell apart. `--key-expand 2` tries DeltaNet's
own remedy, DPFP (Schlag et al., 2021): each key becomes products of pairs of [relu(k), relu(−k)]'s coordinates,
2 · key_dim · order features, so different subjects' keys overlap far less. `runs/logs/delta-dpfp.sh` trains it at
big's size (8 heads of 64 expanded to 256, by 128), from scratch for 10,000 steps (`runs/delta/dpfp`, 0.96 s a
step).

It is the best memory yet on a few facts and the gentlest on everything else, but it doesn't hold more:

| | big | dpfp |
|---|---|---|
| WW2 in a chat: 1 read / 10 read / rehearsed | 48.5% / 28.0% / 49.5% | **51.0% / 33.0% / 52.5%** |
| CounterFact 1 fact: efficacy / paraphrase / neighborhood | 100 / 88.8 / 55.6 | 100 / **96.8** / 53.0 |
| CounterFact 10 facts | **83.5 / 92.2 / 67.5** | 74.5 / 86.5 / 65.7 |
| Ordinary replies, 10 facts read: KL / same top token | 0.035 / 92.8% | **0.012 / 95.0%** |
| Capacity, ten to a message: 10 / 50 / 200 / 900 | 60 / 14 / 5 / 4% | 40 / **18** / 2 / 3% |
| Capacity, one to a message: 10 / 50 / 200 | 60 / 0 / 0% | 30 / **16** / 2% |

So a fixed-size memory that every token writes into, read linearly, holds tens of facts here, not the hundreds a
domain package needs. Neither width, key expansion nor training on long reads changed that. What is left to try:
- writes only where there is a fact (β near zero elsewhere, trained to be);
- several memories, each holding a few facts, picked by key;
- or slots written sparsely, as the product-key memory was.

Two of them were tried (`runs/logs/delta-sparse.sh`, `delta-slots.sh`):
- **A write gate** (`--write-gate --write-penalty 0.5`): β is multiplied by a learned sigmoid of the token's FFN
  input (starting open), and the loss adds the penalty times the mean gate. Trained from scratch with the gate on,
  the penalty shut it (3% of tokens written) before the memory had learned anything, so it is added to a trained
  memory instead: 3,000 steps from dpfp at lr 5e-4 (`runs/delta/dpfp-gate`). It writes 34–40% of tokens read ten
  facts to a message, 18–20% one to a message, and is as good on single facts (WW2 in a chat 52.0% / 34.0% with
  10 read; CounterFact 1 fact 100 / 96.0 / 54.4, 10 facts 76.0 / 89.8 / 67.1) and the gentlest yet on ordinary
  replies (KL 0.0097, same top token 95.8%). Capacity is unchanged: 40 / 16 / 4 / 1 / 5% at 10 / 50 / 200 / 500 /
  900 facts (one to a message 40 / 14 / 3%). At a third of tokens written, 50 facts are still a few hundred writes.
  Six times the penalty (`--write-penalty 3`, 3,000 more steps, `runs/delta/dpfp-gate3`, `runs/logs/delta-gate3.sh`)
  took writes to 14–17% of tokens (8–9% one fact to a message), but held less: WW2 in a chat 45.5% / 28.0%,
  capacity 30 / 12 / 1 / 1 / 3% (one to a message 50 / 2 / 2%), and past 200 facts replies turn to noise ("The name
  Hilario."). Ordinary replies stayed gentle (KL 0.010, 96.3%). So how many tokens write isn't what limits it.
- **Slot keys** (`--slots 512 --slot-topk 8`): a key is its cosines to 512 learned addresses a head, all but the
  best 8 set to zero, softmaxed, so each subject writes to a few of 512 columns (dpfp's 262,144 numbers).
  Trained from scratch for 10,000 steps (`runs/delta/slots`), it learned to recall the sentence it read but little
  else, flat from step 7,000: CounterFact 1 fact 88.0 / 42.2 / 63.9, 10 facts 37.5 / 38.5 / 70.9; WW2 in a chat
  10.5% after one reading; capacity 10 / 2 / 6 / 10 / 10% (no-memory level); ordinary replies KL 0.068. The hard
  top-8 gives the addresses little gradient. The gate wasn't added to it.
