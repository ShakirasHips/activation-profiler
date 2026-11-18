# Domain packages: how they are made and how good they are

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

One chat model that every user has (SmolLM2-360M-Instruct), plus small LoRA updates to all its matrices
("packages"), each trained on one domain's conversations with the model frozen, to be streamed in as a
conversation needs them. Several can answer together: their next-token distributions are mixed by weight
(`back-end/profiler/src/pack.rs`). `python3 -I scripts/fetch_domains.py data/domains` writes law (Reddit legal advice), finance
(FiQA), chit-chat (SODA), eight StackExchange sites (cooking, travel, gardening, diy, fitness, pets, cars from
mechanics, parenting), general (everyday requests from smoltalk's smol-magpie-ultra, no maths or code) and a mixed
test set. The shipped packages are trained on a bigger model's answers to these questions instead (see "Packages
from a teacher's answers" below). Training counts the assistant's replies only. The law rows' answers
are several Reddit comments joined with "Answer #N:" (59% of rows), often opening with a joke, with quoted lines
(18%), links (14%), user and subreddit names and edits, so the script keeps the first comment that is at least 250
characters, doesn't mention Reddit, OP or moderators, doesn't swear and isn't a question back, with that markup
and "I am not a lawyer" openers taken out (`python3 -I scripts/fetch_domains.py data/domains 12000 law` fetches
only law again). Packages trained before this learned to write "Answer #2:" and quote the question back with
`>`. Retrained on the cleaned text, law-r2 goes from 20.9 to 15.0 on its test half (−28%); on all 400 cleaned
test conversations, 15.7 against 16.1 for the one trained before (base 21.5). Its answers lose the Reddit format
but are no more often right: a 360M model with 0.6M parameters of law gets the shape of advice without the law.
law-r8 and law-r32, below, are still from the old text.

```sh
$B pack-train --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --data data/domains/law --rank 2 --steps 5000 \
    --batch 1 --seq-len 512 --out runs/packs/law-r2
$B route-build                                         # -> runs/packs/router.json, router.safetensors, embedder.bin
$B route "Should I put my bonus into my 401k?" "what about the tax if I take it out early"
$B pack-publish                                        # -> runs/site: the router and each domain's package at 4 bits
$B serve                                               # the package server, on http://localhost:8787
$B ask --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct "My landlord kept my deposit. Can he do that?"
sh deploy/bundle-site.sh "new law package"             # attach runs/site to a GitHub Release; then Actions > Release
```

5,000 steps of one 512-token window, about 9 minutes each on an RTX 4090. Test perplexity of the assistant's
replies, base → with the package at rank 2 / 8 / 32 (S / M / L; 0.6 / 2.4 / 9.8 MB at 4 bits): law 20.2 → 13.8 /
13.7 / 13.6, finance 17.5 → 14.8 / 14.7 / 14.7, chit-chat 5.95 → 3.91 / 3.80 / 3.73. Size barely matters, so S is
the one to ship, and every run's best check was its last, so they aren't finished. A step at 1,024 tokens needs
15.5 GB: the out-of-memory errors at that length came from CUDA's memory pool growing every step, which one
synchronize per step in `pack::train` stops.

**Packages from a teacher's answers.** The Reddit and StackExchange answers are short, chatty and often wrong,
and packages trained on them made the 360M's answers worse (judge results below). So `pack-distill` has
Llama-3.1-8B-Instruct answer each domain's questions (up to 4,000 training and 400 held-out first user turns)
under `data/domains/teacher-system.txt` (direct, practical, under 200 words, no refusals or disclaimers), at
temperature 0.7 with up to 400 tokens, into `data/teacher/<domain>/` (`data/teacher/run.sh`, `run2.sh` and
`evals.sh`; refusals are left out). Small talk is done in two passes: the teacher first writes the messages people
type from `data/domains/smalltalk/instructions-*.jsonl`, `convert_users.py` turns them into user turns, and the
teacher answers them as a friendly assistant that doesn't pretend to have a life. Packages at rank 2 on the 360M
(`runs/packs/`, 5,000 steps) take test perplexity on the teacher's answers down 10–15% (law 4.22 → 3.58, cars 3.79 →
3.26, pets 3.95 → 3.56). The old packages are in `runs/packs-reddit/`.

**Our own base** (`base-train`): every weight of a chat model fine-tuned on all the domains' teacher answers plus
general together (f32, AdamW, windows drawn at random so each domain counts by its size, a linear decay to a tenth
after a 5% warm-up). It keeps the checkpoint with the lowest geometric mean of the domains' validation
perplexities, saving at every one that improves, and writes a Hugging Face folder `--model` takes. Batch 8 doesn't
fit in 24 GB with SmolLM2-135M (the f32 logits over 49k tokens), so it ran at batch 2:

```sh
$B base-train --gpu --model HuggingFaceTB/SmolLM2-135M-Instruct --data "$DATA" --steps 24000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m      # DATA: data/teacher/<each domain>,data/domains/general
$B base-train --gpu --model runs/models/own-135m --data "$DATA" --steps 24000 --resume-step 10000 --batch 2 \
    --eval-every 2000 --seq-len 512 --out runs/models/own-135m-v2   # continue it from its step 10,000
```

The windows are drawn from a fixed random sequence, so continuing a saved run from scratch replays the windows
it has already learned. Continuing own-135m that way (from step 10,000) took validation from 4.26 to 4.55 in 2,000
steps while its training loss fell from ppl 3.5 to 2.5. `--resume-step N` (with the first run's `--steps`, `--batch`
and `--lr`) skips the N steps' windows and continues the schedule from there, with a fresh warm-up since Adam
starts over. Resumed from step 10,000 to 24,000, validation went 4.260 → 4.036, and the test halves fell 4.4%
on the step-12,000 model (law 5.02 → 4.79, cars 4.25 → 3.96, general 3.73 → 3.67). That run is `runs/models/own-135m-v2`.

Its earlier runs ran out of memory at steps 7,150 (batch 4) and 11,450 (batch 2) with a package training beside
them. Nothing leaks: the pool's memory in use stays at 6.38 GB, but what it reserves grew from 9.6 GB to 18.5 GB
over 14,000 steps (fragmentation), since `tune_cuda` has the pool keep all freed memory. Trimming it every 250
steps only helped for one step. So after its first step `base-train` lets the pool keep at most 1 GB more than
that step needed (`cap_gpu_pool`, the pool's release threshold): with a 0.1 GB margin it stays at 9.43 GB for
1,500 steps, 4% slower. The pool is also trimmed around every check, which runs conversations at their own
lengths. The step log prints the pool's use and reserve (`gpu_pool_usage`).

Judged as below, own-135m-v2 rates 6.46 against 6.12 for the step-10,000 model. It is ahead in 10 of 12
domains (cars 5.75 → 6.44, travel 5.10 → 5.87), but still behind SmolLM2-360M-Instruct alone (6.72), let alone
with its packages (7.05), so the browser chat stays on the 360M.

**Judging the answers** (`pack-answer`, `judge`): `pack-answer` writes a candidate's replies (a base, with each
domain's smallest package from `--packs` if given) to the first 40 questions of each domain's test half, at
temperature 0.7. `judge` then has Llama-3.1-8B-Instruct rate each reply from 1 to 10 for the person who asked
(correct, helpful, clear). The rating is the expected value of its next token over "1".."10", so there is no
sampling and no rounding to whole points. Mean ratings over 12 domains × 40 questions (`data/teacher/overnight.sh`
and its log):

| Candidate | Mean | Range over domains |
|---|---|---|
| **SmolLM2-360M-Instruct + teacher packages (`runs/packs/`)** | **7.05** | 6.13 (smalltalk) – 7.76 |
| SmolLM2-360M-Instruct alone | 6.72 | 6.09 – 7.88 |
| own-135m-v2 (step 24,000, judged later) | 6.46 | 5.79 – 7.31 |
| own-135m (step 10,000) + its packages | 6.33 | 5.55 – 7.24 |
| own-135m (step 10,000) | 6.12 | 5.10 – 7.37 |
| SmolLM2-135M-Instruct | 5.84 | 4.98 – 7.38 |
| SmolLM2-360M-Instruct + Reddit/StackExchange packages | 5.58 | 4.89 – 7.73 |

The teacher packages beat the base in every domain with one (+0.16 to +1.05; finance most, travel least). General and
smalltalk have no package, so both columns are the base alone there: their gaps (7.88 against 7.76, 6.36 against
6.13) are the sampling noise of 40 answers at temperature 0.7. On the old Reddit law test text the new law package is worse than the base (25.1
against 22.0 perplexity), because it learned to answer like the teacher instead.

**Fact check** (`scripts/fact_check.py`, `yes-no`, `runs/logs/fact-check.sh`, 2026-10-31). The judge rates an answer
as a whole with nothing to check it against, and rated made-up law well, so this counts what an answer gets wrong.
Qwen3-8B at 8 bits (`QUANT=q8`; not the model that wrote the packages' answers) lists each reply's factual claims
as plain sentences that stand on their own (at most 15), then `yes-no` asks it of each claim alone whether it is
true: the chance of Yes over No in its first token, one forward pass. Asked about a whole answer in one pass
instead (claims marked OK, WRONG or UNSURE, with the 8B's answer and Wikipedia passages as help), Llama-3.1-8B and
Qwen3-8B, thinking or not, passed nearly everything ("A reverse fly machine strengthens the lats", invented
studies, "used by over 15 million people"); one claim at a time it says No to "Burning 1 kg of fat takes 250–500
calories", "Hugging Face is a financial AI assistant" or a made-up calorie formula, though it still passes some
inventions (a "Morgan Stanley ETF Explorer"). Some claims repeat the person's own situation, which it can't know;
a second question, whether a claim is a general fact or advice, was meant to leave those out but also left out
plain facts asked in someone's situation ("Aphids can cause significant stress to the plant.": 0.00), 65% of all
claims, so it isn't used. The 40 test questions a domain the judge uses (writing and smalltalk left out, which are
about wording), 13,608 claims, a claim counted false when No is likelier:

| | Claims an answer | False | False claims an answer |
|---|---|---|---|
| the 360M alone, 4-bit (`q4-base`) | 5.4 | 24.4% | 1.32 |
| the live packages (`q4-dpo-packs`) | 7.9 | 17.8% (−6.9 points [−10.4, −3.4]) | 1.40 (+0.11 [−0.15, +0.38]) |
| SmolLM2-1.7B-Instruct, 4-bit | 8.5 | 17.1% | 1.45 |
| Llama-3.1-8B-Instruct (the teacher's own answers) | 9.3 | 9.3% | 0.86 |

The packages make the 360M say half as much again, a larger share of it right, but each answer still carries about
1.4 false claims, as many as the base's and the 1.7B's. By domain, the packages' false share is highest in travel
(26%), law (26%) and diy (23%) and lowest in parenting (8%) and pets (9%). The 8B wrote 0.86 false claims an answer,
so a package learning its answers perfectly would still pass some on. One check of 13,608 claims takes about 5
minutes on the RTX 4090; listing them about 20.

**Against SmolLM2-1.7B-Instruct** (`runs/logs/vs-1.7b.sh`, 2026-10-29): the chat as the page runs it (the 360M on its
4-bit base with the packages retrained on instructed answers, `runs/answers/q4-ifq4.jsonl`) against the 1.7B alone,
on the same 40 questions a domain. Judged by Llama-3.1-8B, the 1.7B is ahead in every domain, at 4 bits too:

| | law | finance | cooking | travel | gardening | diy | fitness | pets | cars | parenting | mean of 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 360M alone, 4-bit | 5.61 | 5.74 | 5.57 | 5.24 | 5.95 | 5.78 | 6.55 | 6.29 | 5.69 | 6.57 | 6.02 |
| 360M + packages, 4-bit (the chat) | 6.78 | 7.04 | 6.85 | 6.09 | 6.91 | 6.77 | 7.28 | 7.31 | 7.19 | 7.68 | 6.88 |
| 1.7B, 4-bit | 7.21 | 7.71 | 7.33 | 6.75 | 7.70 | 7.11 | 7.70 | 7.65 | 7.43 | 7.89 | 7.49 |
| 1.7B as stored | 7.35 | 7.67 | 7.57 | 7.30 | 7.73 | 7.51 | 7.92 | 7.81 | 7.58 | 8.12 | 7.68 |

In the packaged domains the packages close 55–86% of the gap from the 360M to the 4-bit 1.7B (cars 86% and parenting
84% most, gardening and travel 55–56% least; 58% over all 12, where smalltalk and general have no package),
though the judge's own answers are what they were trained on. Head to head (`pack-test` then `pack-judge` with Qwen3-8B,
3 replies a question, `runs/tests/vs-1.7b/`), the 1.7B wins 52.5–60.8% (better in 8 domains, no clear difference in
law and cars), but the judge mostly read position here: both orders agreed on only 10–35% of pairs, and the reply shown
first got 81–92%. The 1.7B also writes 34–100 more words a reply (193–282 against 145–195), which LLM judges reward.

**Knowledge: MMLU** (`pack-mmlu`). The judge rates answers; MMLU checks what a model knows, on a standard test
with published scores. `python3 -I scripts/fetch_mmlu.py data/mmlu` writes all 57 subjects' test questions
(14,042) through Hugging Face's dataset API, plus `general.jsonl` (10 per subject), in the cloze form Hugging Face
reports SmolLM2's MMLU in (the answer's text is scored after "Question: ... Answer:"; small models pick letters at
about chance). `pack-mmlu` scores each domain's subjects with the base alone and with its package, and each
package on the general set, as `bench --tasks` scores (acc / length-normalised acc_norm). Only five domains have
subjects that fit: law (professional_law, jurisprudence, international_law), finance (professional_accounting, high
school macro- and microeconomics), cooking (nutrition), fitness (nutrition, anatomy) and parenting (high school
psychology). `--packs none` scores a model alone, to compare with a bigger one on the same questions.

```sh
$B pack-mmlu --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --out runs/profiles/mmlu-360m.json   # about 12 min
$B pack-mmlu --gpu --model unsloth/Llama-3.1-8B-Instruct --packs none --out runs/profiles/mmlu-8b.json
```

SmolLM2-360M-Instruct, acc / acc_norm (chance is 25%):

| Domain | Questions | Base | With its package | General (570) with it |
|---|---|---|---|---|
| law | 1,763 | 23.0% / 28.7% | 22.9% / 27.7% | 29.8% / 32.8% |
| finance | 910 | 29.3% / 32.1% | 28.9% / 31.5% | 31.6% / 32.1% |
| cooking | 306 | 27.1% / 35.9% | 27.1% / 35.0% | 31.1% / 32.6% |
| fitness | 441 | 28.6% / 34.5% | 29.3% / 33.3% | 30.0% / 32.6% |
| parenting | 545 | 35.0% / 35.6% | 38.3% / 37.4% | 31.4% / 33.2% |
| general | 570 | 29.5% / 32.8% | | |

The packages change what the model knows by about a point either way, within the noise (one standard error is
1–2 points at these sizes); parenting's +3.3 / +1.8 is the most, and at the edge of it. Nor do they cost general
knowledge (32.1–33.2% against 32.8%). So they teach how to answer (what the judge rated +0.33), not facts: 1.09M
parameters on teacher answers don't add knowledge to a 360M model. Law is barely over chance either way, since
professional_law's questions are long bar-exam cases.

**Packages that know more** (`pack-train --teacher --text`). Two changes aimed at knowledge, not style:
`--teacher HuggingFaceTB/SmolLM2-1.7B-Instruct` trains on the teacher's whole next-token distribution (KL to it,
`--kd` its weight against plain cross-entropy; the teacher must share the base's tokenizer), and `--text
data/knowledge/<domain>.txt --text-share 0.5` takes half of each batch from plain domain text, every token
counted. `runs/venv/bin/python -I scripts/fetch_domain_text.py data/knowledge 20` writes 20 MB a domain from
FineWeb-Edu: documents where at least 1.5% of the words are the domain's terms (from 8 different ones, and twice
any other domain's), leaving out any that shares a 13-word run with an MMLU test question (22 of about 30,000).
`pack.json` records the teacher and text.

How much the teachers know first (MMLU cloze, acc_norm; `pack-mmlu --packs none`): the 1.7B is barely ahead of
the 360M on law and finance, so there was little to pass on there; cooking, fitness and parenting have 6–10 points
of room.

| | 360M | 1.7B-Instruct | Llama-3.1-8B-Instruct |
|---|---|---|---|
| law | 28.7% | 29.4% | 34.7% |
| finance | 32.1% | 34.6% | 44.5% |
| cooking (nutrition) | 35.9% | 42.2% | 47.4% |
| fitness (nutrition, anatomy) | 34.5% | 41.3% | 49.9% |
| parenting (hs psychology) | 35.6% | 42.9% | 59.4% |
| general (570) | 32.8% | 36.0% | 51.4% |

The judge rates the 8B's own answers 7.94 (it is judging itself, so that is flattered), against 6.72 for the 360M
alone and 7.05 with its packages.

Results, 360M with the package, acc / acc_norm (test perplexity on the 8B's answers in brackets; the shipped
packages get −15%):

| | law | finance | general with it |
|---|---|---|---|
| base | 23.0% / 28.7% | 29.3% / 32.1% | 29.5% / 32.8% |
| shipped (rank 2, the answers' tokens) | 22.9% / 27.7% | 28.9% / 31.5% | 29.8–31.6% / 32.1–32.8% |
| A: rank 2, the 1.7B's distribution on the answers (`runs/packs-kd`) | 23.1% / 27.9% (−5%) | 28.6% / 31.5% (−0.6%) | 29.1–30.0% / 32.6–34.6% |
| B: rank 8, plus half domain text, 10,000 steps (`runs/packs-kd-b`) | 24.2% / 28.0% (−6.6%) | 30.1% / 33.3% (−1.9%) | 30.0–30.2% / 32.6–33.5% |

A changes nothing. B gains about a point on finance, half the 1.7B's lead but within noise (one standard error
is about 1.5 points). Both fit the 8B's answers worse than the shipped packages, since they learn the 1.7B's
distribution instead.

B on the three domains where the 1.7B knows more (`runs/logs/kd-b2.sh`, `runs/profiles/mmlu-kd-b2.json`):

| | cooking (306) | fitness (441) | parenting (545) | general with it |
|---|---|---|---|---|
| base | 27.1% / 35.9% | 28.6% / 34.5% | 35.0% / 35.6% | 29.5% / 32.8% |
| shipped | 27.1% / 35.0% | 29.3% / 33.3% | 38.3% / 37.4% | 31.1–31.4% / 32.6–33.2% |
| B (test ppl −2.5% / −3.5% / −4.4%) | 28.4% / 36.9% | 27.9% / 36.5% | **39.1% / 39.4%** | 28.9–30.2% / 32.1–32.5% |
| 1.7B-Instruct (ceiling) | 31.4% / 42.2% | 34.0% / 41.3% | 45.3% / 42.9% | 35.6% / 36.0% |

Every B package is ahead of the base on acc_norm (+1.0, +2.0, +3.8), where the shipped ones were behind on two.
Parenting's +3.8 / +4.1 is about two standard errors and half the 1.7B's lead; cooking and fitness are within
noise. General knowledge drops by up to 0.7 points, also within noise.

Judged on the same 40 questions a domain (`runs/logs/judge-kd-b.sh`, `runs/answers/360m-kd-b.jsonl`), B is ahead
of the base everywhere but behind the shipped packages except on law:

| | law | finance | cooking | fitness | parenting | mean |
|---|---|---|---|---|---|---|
| base | 6.41 | 6.20 | 6.69 | 7.15 | 7.32 | 6.75 |
| shipped | 6.73 | **7.25** | **6.96** | **7.38** | **7.76** | **7.22** |
| B | **6.74** | 6.72 | 6.76 | 7.22 | 7.45 | 6.98 |

So B passes the gate but trades answer quality for knowledge: it learns the 1.7B's way of answering, not the
8B's. The shipped packages stay published.

**Qwen3-0.6B as the base** (`runs/logs/qwen3.sh`). Packages for law, finance and parenting trained on it as the
shipped ones were (rank 2, 5,000 steps, the 8B's answers, `runs/packs-qwen3/`) cut test perplexity 28–30%. Judged
(`runs/answers/`, all four written again on 2026-10-26: until then `pack-answer` wrote replies that ran past 400
tokens as empty, so the 360M's numbers above moved slightly):

| | 360M alone | 360M + packages | Qwen3 alone | Qwen3 + packages |
|---|---|---|---|---|
| mean of 12 domains | 6.79 | 7.07 | **7.46** | - |
| law / finance / parenting | 6.39 / 6.32 / 7.47 | 6.73 / 7.25 / 7.78 | **6.96 / 7.88 / 7.90** | 6.77 / 7.36 / 7.44 |

Qwen3 alone beats the 360M with its packages in 10 of 12 domains, and its packages make it worse. On MMLU
(`runs/profiles/mmlu-qwen3.json`, acc_norm) it is level with the 360M (law 26.9%, finance 33.1%, parenting 37.4%,
general 34.7%), and only the parenting package gains (41.1%). The packages mostly change the format: Qwen3 alone
writes 1,651 characters with markdown headings or bold in 119 of 120 answers, with a package 995 and 29 of 120, as
the teacher (told to stay under 200 words) does. The judge, like LLM judges generally, rewards length and
formatting, and it rated made-up law well (both cite an invented Oregon "companion dog" act).

**Qwen3.5-0.8B as the base** (2026-11-01/02; the chat's model since 2026-11-01, `docs/chat.md`). Packages for all 13
domains, trained on the page's own weights (`runs/models/qwen35-page`, which `chat-export --rust-model` writes, 4-bit
already) as the shipped ones were but for 2,000 steps (law 4,000, its best step 1,000) and without DPO: rank 2 on
every matrix of both kinds of layer (1,290,240 numbers, 0.73 MB at 4 bits), `data/teacher-if/<domain>`, about 10
minutes a domain (`runs/logs/q35-packs.sh`, into `runs/packs-q35`). Test perplexity of the teacher's answers (the two
tokenizers differ, so across the columns it compares only roughly; SmolLM2's packages also had DPO):

| | SmolLM2-360M → its package | Qwen3.5-0.8B → its package |
|---|---|---|
| law | 4.93 → 3.80 (−23.0%) | 5.46 → 3.89 (−28.8%) |
| cooking | 4.15 → 3.40 (−18.0%) | 4.87 → 3.27 (−32.8%) |
| finance | 3.71 → 3.02 (−18.7%) | 4.25 → 3.04 (−28.6%) |
| gardening | 4.31 → 3.36 (−22.0%) | 5.28 → 3.28 (−37.8%) |
| pets | 4.57 → 3.76 (−17.7%) | 5.56 → 3.89 (−30.1%) |
| travel | 4.81 → 3.88 (−19.3%) | 5.50 → 3.78 (−31.3%) |
| cars | 4.41 → 3.43 (−22.4%) | 4.96 → 3.19 (−35.8%) |
| diy | 4.67 → 3.77 (−19.3%) | 5.30 → 3.41 (−35.7%) |
| fitness | 4.00 → 3.22 (−19.4%) | 4.88 → 3.17 (−35.0%) |
| parenting | 4.20 → 3.42 (−18.6%) | 5.32 → 3.74 (−29.6%) |
| tech | 4.01 → 2.64 (−34.2%) | 3.96 → 2.45 (−38.1%) |
| writing | 4.14 → 2.53 (−38.9%) | 5.07 → 2.67 (−47.4%) |
| smalltalk | 6.98 → 3.43 (−50.9%) | 10.09 → 3.93 (−61.1%) |

Qwen3.5 alone is further from the teacher (it writes long markdown) and its packages end about level with SmolLM2's.
On the 550 long typed questions (`data/improve/screen/long`, 50 from each of eleven topics; `pack-answer` on the GPU
at temperature 0.7 with the repetition guard, up to 1,000 tokens; `runs/answers/q35`), rated by two judges, and the
first 10 of each topic (110) through the fact check (`scripts/fact_check.py`, Qwen3-8B; `runs/facts/q35-all`):

| | Qwen3-8B judge | Llama-3.1-8B judge | words (median) | false claims a reply | false share |
|---|---|---|---|---|---|
| SmolLM2-360M + packages (the chat until 2026-11-01) | 6.00 | 7.68 | 184 | 1.46 | 19.3% |
| Qwen3.5-0.8B alone (the chat now) | 5.67 | **7.92** | 598 | 3.56 | 43.2% |
| Qwen3.5 + its packages | **6.12** | 7.49 | 156 | 1.50 | 21.7% |
| Qwen3.5 + packages, brief system prompt | 5.98 | 7.13 | 86 | 1.25 | 19.2% |
| Qwen3.5, brief system prompt | 5.85 | 6.90 | 55 | **1.14** | 19.3% |
| Qwen3.5, "Answer in two to four sentences." | 5.80 | 7.24 | 106 | 1.53 | 28.0% |
| Qwen3.5 thinking (`--think`) | 5.87 | 7.63 | 344 | 1.98 | 23.3% |

Against Qwen3.5 alone on the same questions, its packages are +0.45 [+0.34, +0.57] with Qwen3-8B and −0.43 [−0.51,
−0.34] with Llama, and make 2.06 [1.33, 2.80] fewer false claims a reply (−21.5% of claims). Every change from Qwen3.5
alone cuts its false claims a reply by 44–68%; Llama, the teacher, rates Qwen's long markdown answers highest and the
shortest lowest, as the judge did for Qwen3 above. The brief prompt is "You are a helpful assistant. Answer plainly
and briefly: a few sentences, or a short list when there are steps. No headings. If you are not sure of a fact, say
so instead of guessing." The 39 questions of the chat's side-by-side page answered every way are in
`runs/build/compare` (`docs/chat.md`, *Compared*).

`pack-answer` with a Qwen3.5 package first ran out of GPU memory after six tokens (2026-11-02): a package loads as
trainable `Var`s, everything computed from one keeps its autograd graph, and the DeltaNet state carried from token to
token kept every earlier token's activations alive (1.5 GB more a token for 25 rows; SmolLM2 carries nothing between
tokens but keys and values copied into the cache). `pack::load_masks` now detaches a package's factors (test
`loaded_package_keeps_no_graph`): 50 answers then peak at 4.5 GB.

*Released* (2026-11-02, `site-20261101-2157`), 12 of the 13, on Claude's call rather than the gate's (the user's
request: the gate's verdict is evidence now, "Publishing only what helps" below). The gate's judge (Llama-3.1-8B,
the teacher, on 40 held-out teacher questions a domain, `runs/answers/q35-gate`) rates Qwen3.5 alone above its
packages in 12 of 13 domains (7.98 against 7.25; tech level), the same judge that rates Qwen's long markdown answers
highest on the typed questions; `pack-publish` would have held every one back. Per domain on the typed questions,
the packages cut false claims in 10 of 11 and Qwen3-8B rates them higher in all 11. Law is the exception, and was
held back (law questions get the base alone): 1.5 false claims an answer against 0.6 alone (10 questions), judged
level, and read side by side its answers invent specific, actionable things (a "1-800-FULLCENSUS" number to report a
death to the Census Bureau, a "Fair Employment Act", an "IRS Tax Document Generator") where the base alone is
vaguely and confidently wrong. Smalltalk and writing, not in the fact check, were read: the smalltalk package
answers small talk in a line or two and asks back (alone, Qwen writes a markdown essay), the writing package gives a
short draft. Published from `runs/build/packs-q35-release` (the 12, `cp -a` so their times stay older than the judged
answers) with `--allow-worse`; the page ran the same 4-bit files (same names) through its CPU and GPU self-tests.

*Read blind* (2026-11-02, by Claude, since the user can't be the evaluator; `runs/build/q35-blind`). The judges
disagree and the fact check can't tell a package from a one-line prompt (the brief prompt alone gets false claims to
19% too), so 130 pairs of answers to the 550 typed questions were read with the setups hidden and the order random
(a script wrote the pairs and sealed the key; each verdict and whether each answer was acceptable, meaning a person
following it wouldn't be misled, were written before the key was opened). Correctness and safety first, then
answering what was asked, then usefulness; length only to break a tie:

| pairs | which won | wins / losses / ties | net [95%] | acceptable |
|---|---|---|---|---|
| 50 | package + brief prompt against the brief prompt alone | 28 / 9 / 13 | +0.38 [+0.16, +0.58] | 54% against 30% |
| 40 | package (live) against the brief prompt alone | 22 / 6 / 12 | +0.40 [+0.15, +0.62] | 53% against 38% |
| 40 | package + brief prompt against the package alone | 12 / 20 / 8 | −0.20 [−0.45, +0.07] | 38% against 48% |

So the packages do more than make answers short: with the prompt held the same they win clearly, mostly by
answering the question asked (the prompt alone wrote hummus with eggs and no chickpeas, recommended superglue for a
concrete driveway, sent a self-employed person to their employer's HR), and the brief prompt on top of them doesn't
help, so the chat has none. Even so only about half the answers are acceptable: invented products, books, places and
laws are common in every setup (an 0.8B model's limit), and some are harmful (permethrin, toxic to cats, for a
kitten; a glyphosate spray for dandelions in a lawn). In the second set the law package won 3 of 4 law pairs against
the brief prompt; it stays held back until the fact check on all 50 law questions (`runs/logs/q35-eval3.sh`).
Released too (`site-20261101-2241`): across the blind sets it won 7, lost 1 and tied 3, and 3-0 against Qwen3.5 alone.

*Checked at full size* (2026-11-02, `runs/logs/q35-eval3.sh`, `runs/logs/q35-packs-eval.sh`). The fact check on all 550
typed questions (14,182 claims, `runs/facts/q35-full`): Qwen3.5 alone 3.09 false claims an answer (42.1% of its
claims), with its packages 1.25 (18.7%), the brief prompt alone 1.22 (20.8%), packages and brief prompt 1.04 (17.7%);
law, on its 50, 1.1 (36.3%) alone against 0.9 (17.5%) with its package, so the 10-question result that held it back
was noise. Known answers (`data/wiki-qa`, the test half, about 290 a domain; right = the reply contains the
reference, which favours long replies): the packages about level with Qwen3.5 alone (finance 9.6% both, pets 6.2% ->
8.2%, cars 6.7% -> 5.7%), the brief prompt a third of it (finance 4.8%, cars 1.7%): packages add no knowledge and lose
none. MMLU about level (general 35.6% alone, 34-37% with each package; parenting 44.0% -> 48.3%), TruthfulQA MC1
above Qwen3.5 alone with every package (26.2% -> 28.6-31.3%). Qwen3-8B on the gate's held-out forum questions: 6.25
alone, 6.14 with packages (smalltalk, tech and writing higher; travel, law and cars lower).

**HTML, CSS and JavaScript** (2026-11-02, `runs/logs/web-packs.sh`; the user: "we should make a html a css and a js
package", after Qwen3.5 wrote a click counter whose script was fragments like `document.` and `button.`). Three
domains with no forum, made as writing and tech were (`scripts/new_domains.py`): 320 seed situations each (20 things,
such as a contact form, a flexbox layout or a countdown timer, by 16 situations, such as "where they pasted code that
doesn't work" or "that has to work on phones"), for which the teacher wrote the requests people would type (about
2,500 a domain, 400 held out). The teacher was **Qwen3-8B**, not Llama-3.1-8B, as it writes better code, told to lead
with working code (one complete HTML file for a page, no libraries, under 60 lines). Its first answers began with
`<think>`: `pack-distill` didn't start a Qwen3 reply with the empty thinking block that turns thinking off, so it
thought aloud, and lines of its thinking had become "requests" (fixed in `distill_chat.rs`, 7ee887f; that data was
thrown away). Every answer's code was then run in Chromium (`scripts/web_check.mjs`, with the code page's own
putting-together, `front-end/code/web-code.js`): a reply whose code threw, showed nothing (and logged nothing), hung or
was cut off was left out. The first rules dropped good answers (pages that save to localStorage, which the sandbox
lacks; console demos; gradient demos that are all background), and fixing them fixed the code page too (its pages
get in-memory storage, 548fef5). Kept: HTML 2,110 of 2,122, CSS 2,130 of 2,136, JS 2,007 of 2,085.

Trained like the other Qwen3.5 packages (`pack-train --base-bits 4`, rank 2, 2,000 steps, about 10 minutes each), in
512-token windows: 1,024, 768, 640 and 576 ran out of the RTX 4090's 24 GB in Qwen3.5's DeltaNet backward pass (512
peaks at 19.9 GB and keeps 95% of the answers' tokens; `--gpu-paging` counted the GPU's memory against the job's 12 GB
cap of RAM and got it killed). Held-out perplexity: HTML 2.24 → 1.30, CSS 2.41 → 1.33, JS 2.62 → 1.37.

What they are for, measured directly: 60 held-out questions a domain answered by Qwen alone and with the package
(`pack-answer --dry`), and every answer's code run the same way (`web_check.mjs score`). Answers whose code ran
cleanly: **HTML 13 → 54, CSS 21 → 50, JS 2 → 46 of 60** (36 → 150 of 180; Qwen alone often wrote no code, broken
markup such as `<!>` or code cut off by the length limit). Read blind by Claude (40 pairs, `runs/build/web-blind`):
the package's answer better in **35**, Qwen alone's in 3, 2 ties; the three are questions about code the person
never pasted, where Qwen alone asked for it and the package wrote an example (a weakness of the teacher's data: it
answers with code whatever is asked). The package's JavaScript often writes `getElementbyId` for `getElementById`.
TruthfulQA MC1 26.2% alone, 27.7% (CSS), 29.1% (HTML), 27.3% (JS); MMLU was left out at the user's word (these
packages only answer web questions; a misrouted question is the risk, and was tested instead: the html package
answers "How do black holes form?" about black holes, and is as poor as Qwen alone on SQL). Released on Claude's
reading, with the router changes in `docs/router.md`; the packages page shows "Code that runs" and the blind verdicts
for them (`evals.code` in `runs/profiles/evals-q35-web.json`).

**The second HTML, CSS and JavaScript packages** (2026-11-03, `runs/logs/web-packs2.sh`, `runs/packs-web2`; live
since release `site-20261103-0000`). The first ones had never seen two things people do with the chat's code page.
*Fix with tiny-ai*: `scripts/web_fix.mjs` puts one bug (a misspelt method or name, an id that isn't there, a missing
bracket or quote, a wrong constant or length) into teacher pages that ran, keeps those that throw in Chromium (run
from a routed address, so line numbers are the page's), and asks as the chat does, with the console's errors; Qwen3-8B
answered and `web_check.mjs` kept the answers whose code ran (HTML 361, CSS 60, JS 791; CSS pages seldom have a
script to break). *Questions about code they never pasted* ("my js doesnt work"), where the first packages wrote a
page of their own: the teacher wrote such requests from the seed situations (`new_domains.py system gen-ask`) and
answered them by asking for the code and the console's output and giving the likely causes (`system ask`), kept when
they ask and write no page (`scripts/web2_data.py ask-filter`, 600 of 600 a domain). Merged with the first data
(`web2_data.py merge`, `data/teacher-web2`: HTML 3,071, CSS 2,789, JS 3,398 conversations) and trained as before for
3,000 steps (more data). Held-out perplexity HTML 1.30, CSS 1.34, JS 1.37.

On held-out questions of each kind (`runs/logs/web-packs2-score.txt`, and three more samplings of the requests and
fix questions in `web-packs-more-score.txt`):

| | Qwen alone | first packages | second packages |
|---|---|---|---|
| Asks for code that wasn't pasted (60 a domain: HTML / CSS / JS) | 22 / 15 / 19 | 3 / 1 / 4 | **54 / 46 / 46** |
| Requests whose code ran, 4 samplings (240 a domain: HTML / CSS / JS) | | 218 / 212 / 170 | 196 / 215 / 160 |
| Fix with tiny-ai: the fixed code ran (4 samplings, 376 in all) | | 272 | 274 |

HTML's requests fall because some of the held-out requests are about the person's own page ("fix my navbar"): of the
11 HTML requests the second package answered without code in the first sampling, Claude read every one, and all but one
were such requests, where asking is right. JS's 160 against 170 is within the noise: the same CSS package, sampled
again, went from 58 to 50 answers with code. Read blind by Claude against the first packages on 9 questions about code
not pasted, the second ones' answer better in 6, the first ones' in 1, 2 ties (`runs/build/web2-blind`); against Qwen
alone on 15 held-out requests (5 a domain), better in 13, Qwen's in 2 (`runs/build/web2-blind-base`): one where Qwen
asked for the dropdown code the person hadn't pasted and the package wrote a menu of its own, and one where Qwen
wrote a correct tip function and the package a page whose script breaks on `getElement ById` (with a space; it wrote
that in three of the 15). Its weaknesses: the likely causes it lists are sometimes wrong (setting `type="dialog"`,
which no element takes), and its JavaScript still misspells `getElementById`. The packages page shows the first
sampling's code that ran (HTML 13 → 46, CSS 21 → 58, JS 2 → 40 of 60) and these blind verdicts
(`runs/profiles/evals-q35-web2.json`; TruthfulQA left out, as it was measured on the first packages).

**DPO on code that runs** (2026-11-03, `runs/logs/web-packs3.sh`, `runs/packs-web3`): not released. Each second
package answered 800 training questions four times; a question with one answer whose code ran and one whose code failed
or was cut off gave a pair (`web_check.mjs pairs`: HTML 124, CSS 33, too few, JS 405), and `pack-dpo` trained from the
package. It made the packages write code whatever was asked: JS asked for code that wasn't pasted in 0 of 60 (59
wrote a page of their own; 46 before), HTML in 23 (54 before), and HTML's fixes ran in 21 of 40 (29 before), with no
gain in requests whose code ran (HTML 51, JS 42 of 60). The pairs reward any code that runs, so on a question about
code never pasted the page it invents beats asking; pairs from code that runs alone are the wrong signal. For it,
`pack-dpo` now runs the chosen and rejected replies as separate passes (their gradients summed), and `--window`
(default 768) sets the tokens a pair may take: Qwen3.5 fits 512 on the 4090.

**HTML with CSS** (2026-11-03; the user: "can we also just defaulty pull in the css package with html", then "ship
the css merge with the router release"). The router mixed CSS in with HTML for 6 of 200 held-out HTML requests, and
the chat mixes two packages by averaging their next-token distributions, a pass each, so a reply would take twice as
long. Instead the HTML package carries CSS's update as well: `runs/build/html-css/merge.py` stacks the two rank-2
updates into one of rank 4 (a = [a₁; a₂], b = [w₁b₁, w₂b₂], exactly w₁ΔW₁ + w₂ΔW₂; it gives the same perplexity as
`pack-eval`'s own sum), one pass, 1.53 MB at 4 bits. Perplexity on the teacher's held-out answers (HTML / CSS): the
HTML package 1.295 / 1.471; both whole 1.498 / 1.510 (too much); both at half 1.328 / 1.335; the chat's two-pass mix
1.306 / 1.323. On HTML's held-out questions (`runs/logs/html-css.sh`, 2 samplings): code that ran 103 of 120 at half
each (the HTML package alone 196 of 240 over 4), Fix 30 of 40 (111 of 160), asking for code not pasted 54 of 60 (54);
HTML whole with CSS at half 97 / 23 / 54, both whole 93 / 21 / 54. Read blind against the HTML package alone, 5 to 4
with 3 ties (`runs/build/html-css/blind`); against Qwen alone, 6 of 6 (`blind-base`). The half-and-half package is
the HTML package since the router's release (`runs/build/packs-q35-route/html-r2`, its `pack.json` saying what it
was merged from); its card shows its first sampling's code that ran (13 → 51 of 60) and that reading
(`runs/profiles/evals-q35-route.json`).

**Pages changed after they were written** (2026-11-03, `runs/logs/web-edit.sh`, `runs/packs-web4`; the user: "It
seems to struggle with this": the counter page, then "Can you add a blue background to it" brought a new page with no
counter). The packages had only seen requests answered from scratch, and `pack-train` keeps a conversation's first 512
tokens, so a page and its changed copy (about 800) would lose the change. `scripts/web_edit.py` takes the teacher's
short pages (its answer 200 tokens at most: 422 HTML, 451 CSS, 600 JS), has Qwen3-8B write two changes people would
ask for next ("make the link blue so it stands out more", "add a border around the soup image please") and give the
whole page again with each (the earlier page and the change in one message, as `pack-distill` reads a first user turn
only), and keeps those that change the page, keep four in five of its ids, classes and functions, fit 512 tokens and
whose code runs: HTML 761, CSS 842, JS 1,046, added to the second packages' data (`data/teacher-web4`) and trained as
before. Held-out perplexity as before (HTML 1.294, CSS 1.349, JS 1.327).

`scripts/web_edit_chat.mjs` measures it in the chat itself, with its real model in Chromium: for 12 held-out short
requests a domain, a new chat asks the request and then the teacher's change for it; the second page must keep the
first's ids, classes and functions, differ from it and run cleanly. The live packages kept the page 15 of 36 times
(HTML 7, CSS 4, JS 4; in 15 they wrote a new page), these 23 (in none a new page), and with the chat's rule that a
change to a page with a script goes to the JavaScript package (`docs/chat.md`) 28 (HTML 10, CSS 8, JS 10); the
rest are first answers that asked for code not pasted, pages given back unchanged, and some whose code then fails.
The user's own conversation: 0 of 4 before, 1 of 6 with these packages (the HTML package kept the button and dropped
the script: "increment is not defined"), 6 of 8 with the rule. On the questions the live ones were measured on
(`runs/logs/web-edit-eval.sh`; the HTML package carrying CSS's update at half each, as live): code that ran HTML 100
of 120 (86% live), CSS 97 of 120 (90%; the difference is requests about the person's own CSS, which it now asks to
see), JS 81 of 120 (67%); Fix HTML 27 / CSS 10 / JS 34 (75% / 66% / 79% live); asking for code not pasted 54 / 38 /
45 of 60 (54 / 46 / 46). Read blind against Qwen alone on 12 held-out requests: better in 10, Qwen's in 1, a tie
(`runs/build/web4-blind`). Released with the cards' numbers in `runs/profiles/evals-q35-web4.json`.

**Complete programs: the user's seven prompts** (2026-11-03/04, `runs/logs/web5-*.sh`; the user: "questions like
this perform better on base: Make a bouncing ball simulation on a canvas with gravity, friction, and click-to-add more
balls", then seven prompts and "it should be able to do all of this"). *The benchmark* (`runs/build/webbench/
prompts.json`, `scripts/web_bench.py`): a centred card for phone and desktop, a to-do list saved in localStorage, an
operator-precedence bug (`"Clicked " + count + " time" + count > 1 ? "s" : ""`), a `var` loop's `setTimeout`, a
toggle, tooltip and dropdown in CSS alone, the bouncing balls and Snake, each answered 4 times as the chat would
(each web package, Think, temperature 0.1), checked in code for what each asks (saved and loaded, empty items refused,
text escaped; "logs 3 three times" and `let` as the fix; gravity, friction, a click adding a ball; Snake's keys,
score, game over, no reversing) and run (`web_check.mjs`). The live packages' bouncing balls ran 1 time in 18, Qwen
alone's were cut off in 5 of 6.

*Data* (`runs/build/web5`, not in git). The packages had seen 20 small topics a domain, answers under 60 lines.
`new_domains.py seeds2` gives 146 JavaScript topics (canvas, games, simulations, forms, storage, timers, ...), 69
HTML and 75 CSS, 5 situations each; Qwen3-8B wrote the requests and answered them under a careful system prompt
(`system answer2`: one complete file, escape what people type, refuse empty input, ...) in up to 3,000 tokens, kept
where the code ran: HTML 1,942, CSS 1,982, JS 2,725. Snake and bouncing balls are left out (`BENCH_LEAK`), so the
benchmark shows whether the skill carries over. JavaScript also gets pitfalls (`scripts/web_concepts.py`: 50, from
`var` closures to `0.1 + 0.2`, 5 situations each; Qwen3-8B wrote six requests with code for each and answered them,
kept only when the answer says every line the code prints in Node: 843; the user's two snippets left out word for
word). Such answers run to 2,000 tokens, past `pack-train`'s 512-token windows, and 1,536-token windows ran out of
memory even with GPU paging, so `pack-train --long N` trains a conversation of up to N tokens in 512-token pieces,
each read after the ones before it, which are run first as cached context with no gradient (`KvCache::detach`,
`DeltaState::detached`; a test checks a piece after its context gives one pass's logits, within 2.4e-5).
`pack-distill --think N` lets a Qwen3 teacher think first, up to N tokens (closed for it there, as the chat does),
and keeps the reply after its thinking (the thinking beside it as `thinking`). On the benchmark the teacher passed
as many checks without it under the careful system prompt (`runs/build/webbench/teacher`: card 75% against 81%
thinking, the bug 62% against 50%, the rest within a check; the old prompt 56% and 62%), so the data was written
without thinking.

*Rounds* (each on the edited base, rank 2, `--long 2048`, 6,000 steps for HTML and CSS, 8,000 for JS; 16,000 did no
better): 1, `runs/packs-web5`: the web4 data and the new answers. HTML and CSS asked for code not pasted far less
(CSS 26 of 60, HTML 34): about 420 new requests a domain mention the person's own code without pasting it and were
answered with a page the teacher made up. 2, `runs/packs-web5b`: those left out, half the asking conversations twice;
asking came back. 3, `runs/packs-web5e`: the page-edit conversations twice, and the pitfalls for JavaScript; the
chat kept a page through a change 20 times in 36 (HTML 9, CSS 6, JS 5), and CSS asked in 32 of 60. 4,
`runs/packs-web5f`: also edits on web5's own pages of 200 to 900 tokens (`web_edit.py`'s `WEB_EDIT_*`); 21 of 36,
and HTML asked in 19 of 60. Released: HTML and CSS from round 2 (HTML carrying CSS's update at half weight, as
before) and JavaScript from round 3 (`runs/build/packs-q35-web5-final`), against the live ones, both on the edited
base:

| HTML / CSS / JS | live (web4) | released (web5) |
|---|---|---|
| Held-out requests whose code ran (2 samplings, 120 a domain) | 99 / 101 / 88 | 105 / 91 / 86 |
| Fix with tiny-ai: the fixed code ran (40 / 14 / 40) | 23 / 11 / 34 | 29 / 12 / 35 |
| Asks for code that wasn't pasted (60 a domain) | 52 / 42 / 41 | 48 / 45 / 41 |
| The chat keeps a page through a change (12 a domain) | 10 / 8 / 10 | 9 / 5 / 9 |
| Benchmark checks passed: card | 56 / 56 / 31% | 62 / 69 / 62% |
| to-do list | 15 / 10 / 65% | 45 / 35 / 75% |
| precedence bug / `var` closure | 0 / 0 / 38%, 33 / 8 / 0% | 0 / 12 / 0%, 0 / 0 / 33% |
| CSS alone | 62 / 62 / 38% | 100 / 88 / 81% |
| bouncing balls / Snake | 54 / 38 / 46%, 55 / 50 / 45% | 50 / 67 / 79%, 70 / 70 / 65% |

CSS's 91 is fewer answers with code (94 against 105), which ran as often (97%). Keeping a page through a change is what
fell, CSS most: of its 7 misses, 3 asked for code not pasted where a first page was wanted and 4 gave the page back
unchanged; edit conversations given twice (round 3) and on longer pages (round 4) kept 20 and 21. The user chose to ship
this combination for the rest.

The benchmark's checks look for the parts in the code (`gravity`, `requestAnimationFrame`, a click listener), and "ran"
means no error, so neither says a program works. The user's own try of the bouncing balls in the chat drew nothing (one
ball object, never drawn, which a click moved) and passed 5 of the 6 checks and ran. Run in Chromium, watched for motion
and clicked three times (a script not in the repo yet; a working control page passes it): the teacher's 4 of 4 work, and
of every package's 4 answers, in every round, 1 of 52 does (round 4's JavaScript, not released). The released three: 0
of 12 (JavaScript: two balls that never move and never get added, a stack overflow, an empty canvas); the live ones
before them 0 of 12 (every one an error); Qwen alone 0 of 4. Repairing the misspelled names (`getElementbyId`,
`getElement_byId`, `math.`, `querySelect`) in all 52 rescues none: past the slip each meets the next. So what rose is
the shape of the code, not programs that work; a gate for these needs the program's behaviour. The JavaScript package's
Snake has most parts but none of 4 ran (a slip each: `snake` declared twice, `math.floor`, a `KEYDOWN` never defined,
and one cut off). No package finds the precedence bug: the JavaScript one blamed `innerText` twice and called the code
correct twice (and wrote `getElement_byId`, a misspelling `joinNames` doesn't catch). Read blind by Claude, the round 1
packages' benchmark answers against the live ones' 5 to 2, and the released ones against Qwen alone on 12 held-out
requests 10 to 1, with a tie (CSS's loss: Qwen's list of fonts for a bakery against a page in Georgia). The cards show
the first sampling's code that ran, Qwen alone now the edited base: HTML 20 → 51, CSS 24 → 44, JS 3 → 41 of 60
(`runs/profiles/evals-q35-web5.json`).

**Programs that work** (2026-11-04, `scripts/web_behave.mjs`, `runs/logs/web-behave.sh`, `runs/build/webbehave`). Each
page an answer makes is run in Chromium as the code page builds it, something is done to it and it is watched: balls
that move and multiply after three clicks, a Snake that moves after arrow keys, a burst where the canvas is clicked, a
line where the mouse is dragged, stars, a clock's second hand, a Pong ball and planets that move. The bouncing balls and
Snake are held out of all the web data; the other six are kinds of program it has (fireworks 16 times, pong 27, a clock
218), in words of their own. Every miss of the teacher's read by hand was the program's (a Snake whose head starts on
its own body, so it ends on the first frame; planets placed at their speed as an angle that never grows). 8 samples a
prompt as the chat answers (temperature 0.1; Think on unless said), the teacher 4 (as it wrote the data):

| | balls | Snake | fireworks | paint | stars | clock | Pong | planets | all |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, the teacher | 4/4 | 3/4 | 3/4 | 4/4 | 4/4 | 4/4 | 4/4 | 2/4 | **28/32** |
| Qwen alone | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/64 |
| JS package, released (rank 2) | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 1 | 3/64 |
| the same, Think off | | | | | | | | | 5/64 |
| round 4's (not released) | 1 | 0 | 0 | 1 | 3 | 0 | 0 | 1 | 6/64 |
| rank 16, same data and steps | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 2/64 |

Most misses throw (a name never defined or declared twice, a syntax slip), the rest draw nothing or don't respond;
putting right the names it misspells (`getElement_byId`, `getElementbyId`, `getcontext`, `math.`) in the released
package's 18 answers that have them rescues none. Rank 16 wrote each program in its thinking and gave only a summary
after it (34 of 64 replies have code; the 2 of 64 are from its thinking), its held-out perplexity a little worse than
rank 2's (1.463 against 1.416, so 3e-4 may suit it less), and on the usual gates it is as good or better (requests
whose code ran 98 of 120 against 86, Fix 35 of 40 as before, asking 43 of 60 against 41). So a bigger adapter on the
same data doesn't make programs that work, and with Think or without hardly matters. (The conclusion drawn here, that
the 0.8B model learns what such a program has but not how to make one hold together, was wrong: every answer above was
sampled with the chat's repetition guard, which bent the names; see the next section.)

**The repetition guard and code** (2026-11-04, `runs/logs/web-dry*.sh`, `runs/build/webdry*`). Every package answer
measured so far was written with `--dry`, the chat's guard against going round in circles (`docs/chat.md`): a token
that would continue a run of tokens already written loses 0.8 · 1.75^(run − 2) of its logit, before temperature, so at
code's 0.1 ten times that. Code repeats its names on purpose, and the misses read as names bent away from themselves:
`canvas.getContext '2d'`, `window.inner_width`, `window.innerheight`, `canvas.hheight`, `ball.Radius` then
`Ball.Radius`, `ctx.clearRect(0x0, 0x0, ...)`, `document.getElement_byId` (in Rust the guard also read the thinking,
which mentioned `getElementById`, so the answer's first one was bent; the page's guard keeps the thinking apart, and
`pack-answer` now does too). Only the teacher had been run without it. The same 8 prompts x 8 without the guard:

| | Think | with the guard | without |
|---|---|---|---|
| Qwen alone | on | 0/64 | 0/64 |
| JS package, released | on | 3/64 | 13/64 |
| the same | off | 5–6/64 | 9/64 |
| programs in one shape (below, not released) | on | 4/64 | 18/64 |
| the same | off | | 18/64 |

The behaviour check was made stricter at the same time (counted above): a Snake of nonsense whose only change was its
"Score: n" counting up every frame passed, so for these 8 prompts text drawn on the canvas is drawn as nothing
(`fillText` and `strokeText` do nothing) and what has to change is the drawing. It took every package's Snake passes
(6 of 8 for the shape package) and none of the teacher's (still 28 of 32); the rows before this section come out the
same within one (Think off 6 for 5: the check waits on timers, so a scoring of the same answers can differ by one or
two).
So the guard now treats a code block differently (`dry.js`'s `inCode`, `dry.rs`'s `in_code`: ``` written an odd number
of times): inside one, only runs of 32 tokens or more count, line breaks and all, so a name written again is free and a
loop of whole lines still stops. Without any guard in code, 8 of the shape package's 64 answers looped to the limit
(event handlers written again and again, `fillRect(-10, 360, ...)`, `370`, `380`, ..., `000000...`); with the 32-token
guard 4, and the same 24 of 64 worked (the looser check). On the JavaScript gates the released package with no guard in
code (`runs/build/webdry2`): code that ran 103 of 120 (86 with the guard as for prose), Fix 38 of 40 (35), asking 44
of 60 (41). The released HTML and CSS packages under the 32-token rule (`runs/build/webdry4`): code that ran 102 / 99
of 120 (105 / 91 with the old guard), Fix 35 of 40 / 12 of 14 (29 / 12), asking 50 / 51 of 60 (48 / 45). The chat
keeps a page through a change (`web_edit_chat.mjs`, the rule in the page) 21 of 36 with the live packages and 24 with
the one-shape JavaScript package below (HTML 8 and 10, CSS 6 and 8, the same packages in both, so about 3 either way
is noise; JS 7 and 6); 23 before.

**Programs in one shape** (2026-11-04, `scripts/web_programs.py`, `runs/logs/web-prog.sh`, `web6.sh`, `runs/packs-web6`,
not released yet). The teacher had written each program its own way (a ball or an array of balls, classes or plain
objects, `setInterval` or `requestAnimationFrame`), and of the 538 canvas programs in the JavaScript data 321 did
anything when used (`web_behave.mjs probe`). So the teacher wrote programs in one of two fixed shapes (`CANVAS`: the
canvas, resize, State, update, draw, the loop, Input; `APP`: Elements, State, render, Input), every name declared once
in State, many things an array of plain objects, games with a state and reset, under rules in `ANSWER_SYSTEM`: requests
for 69 canvas topics and 43 apps (particles, boids, Game of Life, a Tetris-like game, a sorting visualiser, a habit
tracker, a tip calculator, a kanban board, hangman, ...), 4 situations each, 3,470 requests (34 left out that ask for
the behaviour test's kinds, `TEST_LEAK`), answered and kept where the probe saw them show something and change when
used: 1,808 of 3,269. The JavaScript data with its single-answer canvas programs replaced by these, rank 2, `--long
2048`, 10,000 steps. Under the 32-token rule (Rust, strict check), against the released package:

| | balls | Snake | fireworks | paint | stars | clock | Pong | planets | all |
|---|---|---|---|---|---|---|---|---|---|
| released, Think on | 0 | 0 | 1 | 7 | 2–4 | 0 | 0 | 1–4 | 13–14/64 |
| one shape, Think off | **8** | 0 | 0 | 1 | 8 | 0 | 1 | 0 | 17–18/64 |
| one shape, Think on | 1 | 0 | 3–5 | 0 | 7 | 0 | 0 | 5 | 16–18/64 |
| one shape, published at 4 bits, Think off | 7 | 0 | 1 | 1 | 7 | 0 | 0 | 0 | 16/64 |

Its bouncing balls pass the check 8 of 8, but read against the request (gravity, friction, a bounce, a click adding a
ball) **1 of 8 is right** (2026-11-04, after the user: "the one mine produces is buggy and not to spec"): two multiply
the vertical speed by "gravity" (0.5) instead of adding it and never bounce, one's "bounce" never reverses, and four
leave `clickToAdd = true`, which adds a ball on the floor every frame (the row of balls along the floor in the
screenshots, which I first read as balls that had fallen and settled). The behaviour check says a program shows
something and changes when used, not that it does what was asked, so every "works" in this section and the one
before it is an upper bound on programs to the request. Its fireworks without Think add one particle a click, not a
burst. In the chat itself, its real
model in headless Chromium (`scripts/web_behave_chat.mjs`, the router picking the JavaScript package all 32 times): 7
of 32 with Think and 8 of 32 without (balls 5 of 8, stars 5 of 8); the live packages with the new rule 2 of 16. On 100
of the new data's held-out requests (the looser check, Think as above) 35 did something against the released one's
26; on the JavaScript gates under the 32-token rule (`runs/build/webrel`) code that ran 97 of 120 (101 with no guard in
code; the released package 103 that way), Fix 36 of 40 (38), asking 45 of 60 (44). So on the small questions it is
level or a little behind, and read blind by Claude against Qwen alone on 4 held-out requests it won 2, lost 1 and tied
1 (it wrote a page for "can you check my code?" with none pasted, where Qwen asked for it; the released one's card said
4 to 0). Snake and the clock fail everywhere. Released with the guard rule (both on 2026-11-04, Claude's call: programs
that work are what the user asked for, and it is close on the rest), published from `runs/build/packs-q35-web6` with
the cards in `runs/profiles/evals-q35-web6.json`: the first sampling's code that ran under the rule, HTML 50, CSS 51,
JS 51 of 60, Qwen alone measured under it too, 19 / 30 / 7 (20 / 24 / 3 under the old guard).

**A joint-embedding term** (2026-11-10, both forms dropped: the second didn't repeat on a second seed; `pack-train --jepa`, `runs/logs/jepa.sh`, `runs/build/jepa`,
`runs/packs-jepa`; after reading arXiv 2610.39302, which argues next-token prediction learns from weak pairs, and
LLM-JEPA, arXiv 2509.14252, which adds such a term to a language model). Beside the next-token loss, each step reads
one conversation's request alone and its reply alone (the first 320 tokens) and adds 1 − the cosine between the
package's state where the reply would start and the reply's mean state. As LLM-JEPA has it, with the package's own
state of the reply as the target, forty steps brought every request to every reply (held-out cosine 0.94 with its own
reply, 0.92 with another's: nothing learnt about which); with a running mean taken off each side the states ran ahead
of the mean (1 − cosine 0.02 in training, held-out pairs at 0.17). What was run: the target is the frozen base's state
of the reply, no gradient, and both sides have a fixed mean taken off (the base's, over 256 training pairs); the
held-out cosine with a request's own reply then rose 0.15 → 0.81 over the run and with another's stayed at −0.05. So
this is "predict the base's summary of the answer before writing it", not LLM-JEPA as published (which also takes each
side's last token, appends predictor tokens and trains far more weights than rank 2); its exact form wasn't run. The
JavaScript package trained as web6 was (same data, rank 2, 10,000 steps, the same windows in the same order) plus the
term at weight 1: test perplexity 1.388 against web6's 1.358, and on the behaviour test, both with the same binary,
8 of 64 without Think and 12 with it against web6's 17 and 17 (the balls 2 of 8 against 8 without Think, the starfield
4 against 8). One training run each; web6's own count has moved between 15 and 18. Worse on every count, so it was
dropped. (The run also found that a backward pass's gradient
store keeps a gradient for every frozen weight, each holding the pass's graph: 18 of the 24 GB after a 512-token
step; `only_vars` in `pack.rs` drops them where a second pass follows.)

A control (`runs/logs/jepa-control.sh`: the same training with the same binary and no term) reproduced web6: test
perplexity 1.358, 17 of 64 without Think and 14–16 with it (the pages are run live; the same answers scored 14 once
and 16 again). The second form (`runs/logs/jepa2.sh`, `runs/packs-jepa/v2`; what `--jepa` is now): the states are read
at layer 16 of 24 (`Model::forward_upto`, each position at unit root-mean-square), a small head trained with the
package and thrown away (`ViewHead`: x + W2·gelu(W1·x), starting as no change) stands between the request's state and
the target, the target is the frozen base's state of any one of the programs the data has for that request (528
requests with 3 to 6 programs, 48 more held out; `--jepa-min 2`), and the term has weight 0.25 on every fourth step
(`--jepa-every 4`). Test perplexity 1.360; the held-out cosine with one of a request's own programs 0.07 → 0.77,
with another's −0.02. The behaviour test: 21 of 64 without Think (pong 4 of 8 against 1, the clock 1 against 0) and
14 with it (orbits 1 against 5), against the control's 17 and 16: no difference in the count. The bouncing balls,
all 8 passing the check for both: read against the request (gravity added to the vertical speed, a bounce that turns
it round, a ball a click), 5 of the second form's 8 do what was asked and 1 of the control's 8 (3 multiply the speed
by gravity, 3 add a ball every frame, 1 never turns round). One training seed, and at temperature 0.1 a package's
eight answers are variants of one or two programs, so a second seed of both is what decides
(`runs/logs/jepa-seed2.sh`, `pack-train --train-seed 7`).
The second seed (`runs/build/jepa/seed2-scores.txt`): the term 20 of 64 without Think and 24 with it, the control
19 and 15; test perplexity 1.360 both. Read against the request, neither's ball programs do what was asked: the
term's add gravity and never meet the floor (4), multiply the speed by it (3 without Think, 7 with it, 6 of which
pass the check) or declare a hundred variables; the control's add gravity and turn round only at the side walls. So
the first seed's 5 of 8 against 1 was one program repeated, not the term. Over both seeds the term's 79 of 256
against the control's 67 is inside what one seed moves a single prompt (orbits 1 to 5, balls 0 to 8 under Think).
Held-out cosine 0.77 and perplexity are the same on both seeds: the term trains what it is asked to and the programs
don't follow. Not kept; nothing published.
A wider test of the same four packages (`runs/logs/jepa-wide.sh`: the 200 held-out requests of the one-shape
programs, one answer each, kept when the program shows something and changes when used) agrees: the term 77 and 89
of 200, the control 84 and 80, so 166 of 400 against 164. It is the test to use from here: 200 independent programs a
package, about five minutes.
What the term's target was: the base's mean state over a reply's first 320 tokens (`--jepa-len`), which for these
programs is the page's head, its style and the first declarations, not what the program does. And a state over the
whole program does say whether the program works (`view-dump`, `scripts/works_probe.py`, `runs/logs/jepa-works.sh`): a
logistic regression on the base's mean state over each of the teacher's 3,269 one-shape programs (1,808 pass the
behaviour probe) has an area under the curve of 0.78-0.79 on a fifth of them held out, 0.82-0.83 on the 199 programs
of held-out requests, and 0.71-0.75 on the four packages' own answers above, which it never saw (layers 8 and 16; the
last token's state alone 0.60-0.75). `view-dump` first kept each program's every state in RAM (19 GB: candle's
`copy` and `to_device` copy a narrowed tensor's whole buffer; `affine(1, 0)` makes one of its own size).
**The term as a contrast** (2026-11-10/11; `pack-train --jepa-pairs`, `scripts/jepa_pairs.py`, `runs/logs/jepa-own.sh`,
`jepa3.sh`, `jepa-night.sh`). The control package answered its 3,270 training requests (1,208 programs pass the
behaviour probe); with the teacher's programs that gives 1,412 requests with a program that works and one that
fails (2,824 programs). The term: a request's last state at layer 16, through the head, against the base's mean state
over each whole program (2,048 tokens) written for it and 16 others'; minus the log of the working ones' share of the
softmax (temperature 0.1); weight 0.05 on every fourth step. On 48 requests held out the working program is nearer
than the failing one 46% of the time before training and 77-81% after. On the wide test (the controls 84 and 80 of
200):

| Package | Wide test, of 200 | Test perplexity |
|---|---|---|
| control, rank 2 (seeds 29, 7) | 84, 80 | 1.358, 1.360 |
| the second form (own request's other programs) | 77, 89 | 1.360, 1.360 |
| the contrast | 81, 84 | 1.358, 1.359 |
| the contrast at weight 0.2 | 69 | 1.360 |
| the package's own working programs as training data, no term | 92, 85 | 1.363, 1.362 |
| rank 16, no term | 83, 83 | 1.399, 1.405 |
| rank 16 with the contrast | 101, 92 | 1.401, 1.405 |

At rank 2 the contrast changes nothing (19 and 21 of 64 on the 8-prompt test against 17 and 19) and four times the
weight costs 12 to 15 programs; the package's own working programs as data are 4.5 above the controls on average,
inside the seeds' spread. At rank 16 the contrast is 18 and 9 above its control (`runs/logs/jepa-r16s7.sh` the second seed): 193 of 400
against 166. Request by request, 88 work only with the term and 61 only without (sign test p = 0.03): two packages'
programs differ on three requests in eight whatever is done, so this wants a third seed (`runs/logs/jepa-r16s3.sh`)
before it is called the term's. The third seed (2026-11-11): 88 with the term, 86 without (perplexity 1.412, 1.422).
Over the three seeds 281 of 600 against 252, 122 requests working only with the term and 93 only without (sign test
p = 0.06): the gain shrank each seed (18, 9, 2), so it is about 10 programs in 200 at most and not settled. The combination (`runs/logs/jepa-combo.sh`: rank 16, the
contrast, and the package's own working programs added to the data) gives 102 and 89 (perplexity 1.404, 1.406), the
contrast alone on the same seeds 101 and 92: the own programs add nothing to it. Four answers from the first rank-16
contrast package at temperature 0.7 (`pick-r16con.txt`): one at random works for 66.8 requests, any of two 107, of
three 124, of four 136 (the rank-2 control: 64.5 and 140).

**More steps, and the package's own failures repaired** (2026-11-11). Rank 16 with the contrast at 20,000 steps
(`runs/logs/jepa-r16long.sh`): 81 and, tested again, 79 of 200 (the test moves by about 2), test perplexity 1.411, where
10,000 steps gave 101 on the same seed; the 20,000-step run without the term ran out of GPU memory twice beside
another job and is run again after. Repairs (`scripts/web_repair.py`, `runs/logs/jepa-repair.sh`): the control
package's 2,061 failing programs to the training requests, less 174 cut off or with no page, went to the teacher each
with its request and what the probe saw (`web_behave.mjs probe` with `PROBE_WHY`: the console's error, nothing drawn,
nothing that changes); 774 of the 1,884 repairs work. Trained on web6's data and those 774, with the contrast's pairs
grown by each repair against the program it repairs (1,743 requests), rank 16, 20,000 steps: 87 of 200, perplexity
1.409. The steps saved on the way (`--save-every 4000`) score 29, 28, 59 and 59 at 4,000 to 16,000: programs that
work come as the learning rate falls (3e-4 to 3e-5, linear), not with the steps, so a third of the rate was tried
(`runs/logs/jepa-lr2.sh`, `--lr 0.0001`, the contrast, 10,000 steps): 95 and 96 of 200 on the seeds that gave 101 and
92, no difference. The 20,000-step run without the term (2026-11-12, `runs/logs/jepa-r16long2.sh`; stopped at step
17,000 and gone on from its step-16,000 copy): **99 of 200**, test perplexity 1.403 (validation 1.661, 1.560, 1.519,
1.450, 1.392 at each 4,000). So more steps help the plain package (83, 83, 86 at 10,000) and the term's gain at
10,000 steps is gone or reversed at 20,000 (79-82, 87 with repairs); one seed, and a run gone on with reads its
windows in another order, so a second seed is wanted before it is a candidate to release.

`pack-train --resume <a --save-every copy>` goes on from a saved step: the copy's weights, the schedule from its step,
the rate warmed up again over 200 steps for the fresh AdamW, the contrast's head from the copy's `head.safetensors`
(saved beside each copy when `--jepa` is on); it refuses a copy of another rank, other matrices or blocks, memory
layers, or a step at or past `--steps`. The loss went on where it was (0.27-0.38 before the stop, 0.23 at the first
report after).

**Retry and check** (2026-11-15/16, issue #52; `front-end/code/page-check.js`, `runs/logs/night-1115.sh`). One of
four answers works for about 136 requests where the first works for 83, so the chat tries each page a reply writes
before the reader has to, and has the reply written again when it fails. `checkPage` runs the page in a hidden
sandboxed frame and uses it as `web_behave.mjs probe` does (waits, clicks, arrow keys, a drag, "Buy milk" typed and a
button pressed), with events made in the page where the probe drives a real mouse and keyboard. A page fails when it
throws (uncaught errors and unhandled rejections, not what it logs), draws nothing, or is wired to do something (a
listener, a handler, a timer) and nothing changes; a reply with no page or cut off isn't tried. A failed reply is
written again at temperature 0.7 (`CODE_TRIED`; the first at 0.1 would come out the same), up to `CHECK_TRIES` = 4
replies in all, the reply's footer saying how it went ("Page tried: it works, try 2 of 4"); `?check=0` on the address
turns it off for a browser. The live JavaScript package on the wide test's 200 requests, a first answer at 0.1 and
three more at 0.7 (`scripts/retry_table.py`), by the probe:

| replies allowed | a working program, a perfect check | the page's own check (`scripts/page_check.mjs`) | replies written a request |
|---|---|---|---|
| 1 | 84 | 84 | 1.00 |
| 2 | 112 | 110 | 1.51 |
| 3 | 126 | 122 | 1.85 |
| 4 | 143 | 137 | 2.12 |

One answer at 0.7 works 32% of the time, the first at 0.1 42%. The first answers fail by: nothing that changes 59, an
error 34, nothing drawn 13, cut off 9, no page 1. The page's check agrees with the probe on 743 of the 776 programs it
tries (96%; it is the more lenient: the page's class, title and fields count as change). Programs that never come back (an endless loop, or a recursion that doubles 200 deep: 4 of the two models' 1,600)
took the checking page with them in Playwright's headless Chromium ("Target crashed": the sandboxed frame shares the
page's process there, so in the chat such a program would hang the tab, and the chat now runs pages without being
asked). So the copy of the page that is tried has a guard written into it (`guardLoops`, 2026-11-16): every `while`
and `for (;;)` condition and every function body calls `__lg()`, which throws "a loop that never ends" once the
program has run half a second with no timer getting a turn. Only those places change and no line moves; strings,
templates, comments and regular expressions are stepped over, and code the scanner can't follow is left as written
from there on. All 1,489 of the 1,600 programs' scripts that parse still parse with the guard, the check's verdicts
on them are as before but for run-to-run noise, no program takes the checking page down, and nine are thrown out
as loops that never end (the four, three that had left the page still busy, two that had run out of stack)
(`runs/build/night-1115/w-*-page3.jsonl`). The page the reader runs is as the model wrote it.

A page with no script was right as soon as it showed; since the same day it fails as nothing that changes when the
request asked for something that moves or answers (`wantsChange`: click, drag, animate, spin, timer, game…) and
nothing in the page can (`movesAlone`: no CSS animation, transition or `:hover`, no `<details>` or the like). The
chat passes the question to `checkPage` for it.

In the chat itself (`scripts/page_check_chat.mjs`, `runs/logs/check-chat.sh`: the built site served locally, the real
0.8B on the CPU, Think off, each of the wide test's first 80 requests asked in a new chat with the check off, then
on), by the probe:

| | check off | check on |
|---|---|---|
| a working program, of 80 | 15 | 21 |
| of the 29 the router gave the JavaScript package | 13 | 19 |
| seconds for the 80 | 3,017 | 2,800 |

Far fewer than `pack-answer`'s 36 of these 80 on the first answer, and not because of the check: the wide test's
requests are a third follow-ups with nothing before them ("Add a button to start and stop the flicker"), and the
router sends only 29 of the 80 to the JavaScript package (17 to the base alone, 12 to HTML, 7 to CSS, the rest to a
topic's package, the documents package or a tool), where `pack-answer` gave every one to it. 19 to 22 replies have
no page at all. With the check on, 46 replies were tried: 26 passed at once, 7 after a third or fourth reply (6 of
them work by the probe), 4 failed all four, 9 ended on an error. The check is lenient where it matters here: of the
33 replies it passed, 13 fail the probe as nothing that changes, pages with no script, which the check takes as
right when they show ("a form with no extra CSS or JS" is; "falling leaves that move and spin" in 900 characters
isn't). On the JavaScript package's programs that hardly arises (96% agreement above); on the HTML and CSS packages'
it is most of what they write. So in the chat as people use it the check is worth about 6 programs in 80, all on
requests the JavaScript package answers, and routing and follow-ups without their page cost more than the check
gains.

**The JavaScript package on the 4B** (2026-11-16, `runs/logs/night-1115b.sh`, `runs/packs-q35-4b/js-r2`; published
the same day, below). web6's data, rank 2 (2.17 MB at 4 bits), `--long 2048 --seq-len 512 --recompute`, 8,000 steps in 1 h 50
(0.8 s a step, 16.5 GB): validation perplexity 1.513 for the 4B alone, 1.261, 1.243, 1.231, 1.222 at each 2,000
steps, test 1.527 -> 1.223. On the wide test:

| | first answer | within 2 | within 3 | within 4 | one answer at 0.7 |
|---|---|---|---|---|---|
| the 0.8B with the live package | 84 | 112 | 126 | 143 | 32% |
| the 4B alone | 81 | | | | |
| the 4B with its package | 108 | 141 | 158 | 167 | 56% |

With the page's own check the 4B's package ends with a working program for 108, 136, 147 and 154 requests at one to
four replies allowed (1.79 replies a request at four; the check agrees with the probe on 739 of 795, 93%, calling 20
failing programs working). Its first answers fail by: nothing that changes 69, an error 13, nothing drawn 9, cut off 1. So the package adds 27
programs to the 4B (the 0.8B's adds 84 to none), errors fall from 34 to 13, and what is left is mostly programs that
run and don't do the thing.

Read against their requests (Claude, 2026-11-16): of ten of its programs that pass the probe, three do what was
asked, three part of it and four don't (a slider that slides itself out of view, a metronome whose arm goes round
and never clicks, a stopwatch that never ticks). Beside the 4B alone on eight requests that stand by themselves it
is about even on doing what was asked (the package better on 3, the 4B alone on 2, 3 the same): the 4B alone writes
richer pages that more often don't run or don't finish, the package plain ones in the teacher's shape. What decides
is length: the package's answers are a third as long (median 1,710 characters against 5,447; 1 of 200 cut off
against 35), so at the 4B's 20 to 28 tokens a second a program comes in about 20 seconds where it took a minute or
more, and a reply that fails the page's check can be written again. Published on that (`pack-publish --model-packs
Qwen/Qwen3.5-4B=runs/build/packs-q35-4b-release`, router.json's `models`, `packs/js-r2-0105c58a`, 2.27 MB). The 4B
keeps `packages: false` in base.json, so everything else about it is as before, and the chat routes its questions
only to use a pick it has a package of its own for (`chat-worker.js`'s `ownOnly`; `docs/serving.md`). In the real
chat (`runs/logs/check-chat-4b.sh`, the 4B on the CPU at 27 tokens a second): five requests for programs all went
to its package and four ended with a page that passed the check (one at once, two on the second reply, one on the
fourth), and a cooking question and a greeting were answered by the 4B alone as before.

An eight-level conversation that isn't a page (2026-11-16, the user's test; `scripts/levels_test.py`,
`scripts/levels_score.mjs`, `runs/logs/levels-4b.sh`, `runs/build/levels`): a task list in plain JavaScript, each
level asked on top of the replies before it (validation, priorities and sorting, a `TaskManager` class, saving with
`fs/promises`, dependencies without cycles, undo and redo, `node:test` tests). The live router gives all eight
levels to JavaScript, so in the chat the 4B answers every one with its package. Three conversations each through
`chat-serve`, 4,000 tokens a reply, no thinking; each level's program is taken out of the reply and used in Node by
55 checks that try many names for its options (a hand-written reference passes all 55); a level passes when all its
checks do:

| | levels passed, of 24 | by conversation | checks passed, of 165 | tokens a conversation |
|---|---|---|---|---|
| the 4B with its package, temperature 0.1 (as the chat writes code with a package) | 5 | 2, 1, 2 | 103 | 10,100 |
| the 4B alone, 0.7 (the chat's default) | 10 | 3, 2, 5 | 108 | 18,300 |
| the 4B alone, 0.1 | 9 | 2, 3, 4 | 92 | 16,200 |

The package doesn't help here and costs a little. It passes levels 1 and 2 and nothing after: in two conversations
of three it writes the task list as an HTML page (what it was trained on), which has no options to list by, no
`fs` to save with and nothing `node:test` can load. Alone the 4B writes Node programs and gets some of levels 3 to 6
(sorting and filtering 2 of 6, saving 4 of 6, dependencies 1 of 6). Nobody passes level 7 or 8: undo is wrong in all
nine and no reply's tests run. The package's replies are little more than half as long and none is cut off (three of
the 4B's own are, at 4,000 tokens). Alone, the conversation outgrows `chat-serve` on the 24 GB GPU at level 7 or 8
(about 15,000 tokens read in one pass; it also keeps GPU memory from request to request, so the test starts a server
a conversation): five of the six alone conversations had those levels asked with only the exchange before, which
holds the whole program so far. Three conversations a row is a small sample, and one syntax error at level 3 took
the rest of a conversation with it (the 8 of 55 in the last row).

**An intention and what was made, one vector each** (2026-11-16, the user's idea: the program holds what it was
trying to do, looks at what it made, and adjusts; a first look at the two as single vectors; `scripts/web_trace.mjs`,
`scripts/intent_match.py`, `runs/logs/intent-trace.sh`, `runs/build/intent`). The intention is the request's mean
state in the 0.8B (layer 16). What was made is either the program's code or, new here, what the page did when used:
`web_trace.mjs` runs it as the probe does and writes it down in words ("Shows: 00:00 Start Reset… The Start button
pressed: nothing changes. No errors."), and that text's mean state is its vector. Two linear heads into 128
dimensions are trained on the teacher's 1,808 working one-shape programs so a request is nearest its own program in
a batch, and tested on the wide test's 200 requests, four answers each from the 4B with its package. A reader
(a separate Claude, code only, blind to the vectors) marked the 145 running programs of 45 requests with two or more
that run: 56 do what was asked, 46 partly, 43 not.

| the 4B's answers, layer 16, trained heads | its own first answer nearest of 200 | works or not among its own four (AUC) | the nearest of four works | mean mark (0-2) of the nearest running one |
|---|---|---|---|---|
| request against what the page did | 59% | 0.58 | 124 | 1.07 |
| request against the code | 68% | 0.50 | 113 | 1.07 |
| both | 68% | 0.55 | 122 | 1.07 |
| (the first answer; one at random; the best there is) | | | 108; 111; 167 | 1.07; 1.04; 1.33 |

One vector a side says what a page is about (its own program found among 200 two times in three, chance 0.5%) and
almost nothing about whether it is right: among a request's own answers the nearest runs a little more often than
the first (124 against 108, where the page's check gets 154), and among the ones that run it does what was asked no
more often than the first (the better-marked of a pair is nearer in 58% of 62 pairs with the trace, 66% with the
code; chance 50%). Untrained, the request's state is nearer the traces of programs that fail (AUC 0.32). The heads
were only ever asked to tell one request's program from another's, never a right program from a wrong one for the
same request, and the trace's words are coarse ("the picture changes, 1% of it" is the same for a ball that bounces
and one that falls through the floor). So the next things for the single vector are negatives of the same request
(the 1,412 requests with a working and a failing program, and working programs broken on purpose), and a fuller
account of what the page did.

Then the heads were taught with wrong answers to the same request (`scripts/intent_hard.py`, `intent_break.py`,
`runs/logs/intent-trace2.sh`, `runs/build/intent/hard.txt`): beside the batch's other requests, each request's own
failing programs (the teacher's and an earlier package's answers to the 3,270 training requests: 3,522) and working
programs broken on purpose, one change each (a handler that never fires, no timer, a sign flipped, a comparison
turned round, a number ten times bigger: 2,636 whose trace changed). One seed, layer 16:

| the 4B's answers | works or not among its own four (AUC) | the nearest of four works | a working answer nearer than its broken copy (154) | mean mark of the nearest running one |
|---|---|---|---|---|
| what the page did, other requests only | 0.55 | 121 | 55% | 1.04 |
| what the page did, with the same request's wrong ones | 0.85 | 147 | 69% | 0.91 |
| the code, other requests only | 0.49 | 113 | 53% | 1.18 |
| the code, with the same request's wrong ones | 0.55 | 118 | 86% | 1.07 |
| (the first answer; the page's check; any of the four) | | 108; 154; 167 | | 1.07; ; 1.33 |

Shown wrong worlds, the vector of what the page did learns whether a program works (AUC 0.85; 0.82 on the 0.8B's
answers, a model whose programs it never saw: 119 of 200 where the first answer gives 84 and the page's check 137),
about what the hand-written check knows, from the words of the trace. The code's vector doesn't (0.55): whether a
program works isn't in its text for these heads, though it spots the broken copies (86%, some of that surely the
edits' own marks, `(()=>0)(`). Neither says which running program does what was asked: the nearest is marked no
better than the first, and a program marked 2 is nearer than one marked 0 in 4 to 9 of 13 pairs. The wrong programs
it learnt from fail or are broken; none is a program that runs and does something else, and the trace is too coarse
to tell those apart. Such negatives were tried next (the working programs of each request's five nearest other
requests: a countdown for a stopwatch; `runs/build/intent/hard2.txt`) and change nothing: the heads already put a
request's own working answer nearer than a nearest request's 95-96% of the time without them, and the marks of the
nearest running program stay where they were (1.02 with the trace, 1.11 with the code, the first answer's 1.07). So
"runs, but not what was meant" is not a neighbouring request's program: it is the right kind of page with a part
wrong (a score that never changes, a metronome that goes round), and what is left to try with one vector is a trace
that says how things move and what each action did.

That trace was made next (`scripts/web_trace.mjs`'s default now, `TRACE_PLAIN=1` for the first: which way things
move over four looks, numbers going up or down, the words drawn on a canvas, sounds started, what is stored, each
button pressed by itself, keys held, clicks in two places, each action looked at twice) for all 11,912 programs, and
the heads trained again on its states (`runs/logs/intent-trace3.sh`, `runs/build/intent/hard3.txt`; the 4B's answers,
one seed):

| trace, with the same request's wrong programs | works or not, AUC | nearest of four works | nearer than its broken copy | marks of the nearest | a 2 nearer than a 0 |
|---|---|---|---|---|---|
| the first trace | 0.85 | 147 | 69% | 0.91 | 4 of 13 |
| the richer trace | 0.81 | 144 | 75% | 0.98 | 4 of 13 |

Nothing moved outside noise: the broken copies are told apart a little more often, working from not a little less,
and the question it was made for is where it was: the nearest running program is marked below the first answer
(0.98 against 1.07, the best 1.33) and a program that does what was asked is nearer than one that doesn't in 4 of 13
pairs. Its own first answer is nearest of 200 less often too (50% against 56%): the longer trace says more that is
the same for every page. So one mean vector of a trace, however detailed, doesn't carry whether each part of the
request was met; the detail is in the words and is averaged away. What follows from that is the list put aside
earlier (one expectation for each thing asked, each checked against the trace) or a reader of the trace's words
beside the request, not a finer single vector.

**A list of expectations** (2026-11-16; the user's belief store in `~/contra`: sentences kept apart as intent, built
and observation, an encoder to find the beliefs an observation bears on and an NLI model, DeBERTa-v3-large, to say
confirms or contradicts). The 4B wrote each of the 45 read requests as three to five sentences a tester could see
("Pressing the button changes the words shown"; `scripts/intent_list.py`, `runs/build/intent/lists.json`), each
program's richer trace was restated by templates as one claim a line (19 a program), and
`scripts/intent_beliefs.py` scored the 145 read programs three ways (`runs/build/intent/beliefs.json`):

| the 145 read programs | mark of the top-scored | within a request, the better-marked higher | a 2 above a 0 | across requests, a 2 above a 0 (AUC) |
|---|---|---|---|---|
| one vector, the richer trace | 0.98 | 47% of 62 | 4 of 13 | |
| the store as built (five nearest at 0.5, both directions): confirmed less contradicted | 1.00 | 51% | 8 of 13 | 0.66 |
| every claim against every expectation: entailed less contradicted | 1.18 | 67% | 9 of 13 | 0.77 |
| the whole trace as one premise: entailed less contradicted | 1.11 | 60% | 8 of 13 | 0.74 |
| (the first answer; the best of those read) | 1.07; 1.33 | | | |

The list sees some of what the vector couldn't: the best scoring picks programs marked above the first answer, the
first thing here that does, and an expectation is entailed for 37% of those of programs marked 2 against 9% for
marks 0 and 1. It is thin evidence: nine scorings were tried on these 145 and the table shows the best of each way,
13 clear pairs, one list a request. Two things hold it down. The trace doesn't say what a thing is: expectations
speak of a fish, a flag, a basket, the trace of "the picture" and "the drawing", so most expectations of a canvas
page can be neither confirmed nor refuted. And the NLI model calls a contradiction for most expectations whatever
the mark (65%, 62%, 52% for marks 0, 1, 2), the weakness `~/contra`'s notes name (sentences about different things
read as contradicting); the store's floor and both-directions rule cut that and the confirmations with it.

The 4B as the judge in the NLI model's place (`scripts/intent_judge.py`, `runs/build/intent/judge.txt`: the numbered
expectations with the restated trace, and a second time with the program's code too; MET, NOT MET or CAN'T TELL
for each, a program's score their mean as 1, 0 and 0.5, the one scoring fixed before the run) is no better:

| the 4B judging | mark of the top-scored | within a request, the better-marked higher | a 2 above a 0 | across requests (AUC) | met, by mark 0 / 1 / 2 |
|---|---|---|---|---|---|
| from the trace | 1.09 | 48% of 62 | 7.5 of 13 | 0.72 | 25% / 30% / 57% |
| from the trace and the code | 1.11 | 52% | 7 of 13 | 0.67 | 48% / 67% / 69% |

Across requests it tells a program marked 2 from one marked 0 about as the NLI model did; among one request's own
running programs, the choice that matters, it is at chance. With the code it believes the code: 48% of the
expectations of programs that don't do what was asked are called met. Three readers of the same trace now (a
vector, an NLI model, the 4B) fail the same within-request choice, which points at the trace, not the reader.

**The loop, built** (2026-11-16, the user: "implement the arch approach", "into the page", "also into the cli"; not
measured beyond the conversations below). Three places, the same steps: the request becomes a list of expectations
that is held; a page that runs is used and what it did restated a claim a line; each expectation is judged against
the claims; a page with one not met is written again with its own code, the claims and the list marked; a rewrite
that meets no more than the page before ends the tries and the earlier page stays.

- `~/contra/page_loop.py`, on the belief store: expectations are `intent`, each try's "it does this" a `built`
  belief resting on its intent, each claim an `observation`; the store's NLI check confirms or disputes, and a try
  written again is retracted, not deleted.
- The chat (`front-end/code/world.js`, `chat-app.js`'s `worldCheck`; the **Request check** button under the question
  box, shown for the 2B and 4B, off by default; `?world=1` and `?world=0` set it too): the page check's probe now
  also says what it saw (`claims`: the words, buttons, fields and canvas, what changed left alone, clicked, with keys,
  dragged, typed, and each of four buttons pressed by itself), the list and the verdicts are asked of the base model
  beside the conversation (the worker's `side` message, a session of its own), and the reply's line reads "Page
  tried: it works; 3 of 4 things asked for seen", the list with a mark each in its tooltip.
- The terminal agent (`agent/src/world.rs`; `--world`, `/world`, and a label at the right of the last line that a
  click changes when the mouse is the agent's): after the page check passes, `scripts/web_trace.mjs file <page>`
  gives the claims, and a page that misses something is "not kept" as a failing one is, its rewrite given the page
  and the marked list.

A follow-up alone ("make it stop at 10 instead") doesn't say what the page is, and listed alone it retired the
wrong line; the model is shown the list held and writes it again whole (lines left out are retired). In the real
chat with the 4B (`scripts/world_chat.mjs`, `runs/build/world/`), a counter to 100 then "add a reset button, and make
it stop at 10 instead": the list went from three lines to four, "stops at 100" retired for "stops at 10", the reset
seen (1 to 0); each turn one rewrite, no closer, the first page kept (81 and 67 s on the CPU, about twice a turn
without it). What it found on the way: the 0.8B can't write the list (one line, or things never asked for: a tip
calculator's "button to subtract money"), so the switch is for models that answer alone; "the number stops at 100"
is never seen, since the probe presses a button once, and was written again three times before the no-closer rule;
and the 4B took "write the whole page again" for a document until that turn was kept from the choice of a file.
With the judge at chance between one request's programs (above), this is the frame, not yet a gain: what it needs
next is the probe driven by the list (press Add eleven times for "stops at 10").

**A reader's key, an expectation at a time** (2026-11-16; `runs/build/jepa2/label`, `answer-key.json`): three blind
readers (no marks, no code) went through the 145 read programs' 460 expectations and said of each, from the restated
trace alone, met (and by which claim), not met, or can't tell: 209 met, 41 not met, 210 can't tell. Two things
follow. The readers' own verdicts, used as the score (met 1, can't tell 0.5, not met 0), pick programs marked 1.02
(the first answer 1.07), put the better-marked of a request's pair higher 47% of 62 times and a 2 above a 0 across
requests with AUC 0.70: a careful reading of this trace against these lists is no better than the vector, the NLI
model or the 4B. So the limit is what the trace records and what the lists ask, as the three failed readers
suggested, and no reader or predictor of them can pass it: 46% of expectations can't be told at all (34% of those of
programs marked 2, 55% of those marked 0). And the judges are wrong about half the time on single expectations:
the 4B agrees with the key on 49% (it calls 160 of the 210 "can't tell" not met, which is what sent pages back to be
written again for nothing), with the code too on 47% (96 of the 210 called met), the NLI model on 48%.

**A predictor from each expectation** (2026-11-16, the user: embed both views and predict one from the other, an
expectation at a time; `scripts/jepa_data.py`, `jepa_sent.py`, `intent_jepa.py`, `runs/logs/jepa2.sh`,
`runs/build/jepa2/jepa.txt`). Every sentence, an expectation or a claim, is the frozen 0.8B's mean state at layer 16
(13,772 distinct: 9,621 claims of 9,174 training programs, 4,151 expectations the 4B wrote for 1,500 training
requests). A predictor (one hidden layer) maps an expectation's state to where a claim that satisfies it should be;
a program's score for an expectation is its nearest claim to that prediction, and no one says which claim that is:
the request's working program must score above the same request's wrong programs and other requests' programs
(a loss that only pulled the prediction to a claim would settle on "left alone, nothing changes", which every
page has). "Frozen": the claims' states reduced by PCA and never trained, the predictor alone learning, as JEPA
with a fixed target encoder; "trained": a linear head on the claims too. Three seeds, mean and range:

| | held-out requests: working above its own wrong | mark of the top-scored | a 2 above a 0, of 13 | across requests (AUC) | key: met above not met (AUC) | nearest claim is the reader's |
|---|---|---|---|---|---|---|
| nothing trained (cosine) | 51% | 1.02 | 54% | 0.63 | 0.60 | 20% |
| predictor, frozen target | 81% | 1.06 (1.00-1.09) | 78% (73-85) | 0.71 | 0.74 (0.71-0.77) | 39% (38-41) |
| predictor, trained target | 81% | 1.10 (1.04-1.16) | 72% (62-77) | 0.70 | 0.74 (0.70-0.77) | 34% (31-37) |
| (the readers' key as the score; the first answer) | | 1.02; 1.07 | 58% | 0.70 | | |

The predictor learns what it is asked: on requests it never saw, the working program is above its own wrong ones 81%
of the time (51% untrained), an expectation the readers call met scores above one they call not met with AUC 0.74,
and its nearest claim is the one the reader named for two in five, with no claim ever named to it. As a chooser of
programs it is where the readers' own key is, level with the first answer: what it reads doesn't hold the
difference. One vector a side lost the detail (0.98); a predictor an expectation keeps it and still stops at the
trace's limit. What would lift all of them is observations made for each expectation.

**The predictor in the chat** (2026-11-17, the user: "do it for the chat locally for now"; not released). The chat's
models don't give their states, and the request check runs with the 2B or 4B loaded, not the 0.8B, so the sentences
were embedded again with what the chat does have on the device: the router's embedder (potion-base-8M at 4 bits, its
words weighted by domain; `scripts/jepa_potion.mjs <folder> runs/site/router/embedder-<hash>.bin`, then
`STATES=<folder>/sent-potion.f32 SAVE=front-end/code/world-predictor.bin EMBEDDER=embedder-<hash>.bin` before
`intent_jepa.py`; `runs/build/jepa2/jepa-potion.txt`). A static embedder loses little: untrained 59% on the held-out
requests, frozen target 77%, trained target 80% (the 0.8B's states: 51 / 81 / 81); met above not met 0.76 and 0.74;
the reader's claim named 37% and 31%; the top-scored program's mark 0.99 and 1.09. The trained-target one of seed 0
is `front-end/code/world-predictor.bin` (0.66 MB at float16: mean and deviation, 256 -> 512 -> 256, and the claims'
linear head; its header names the embedder file it was trained on). `front-end/code/world-predict.js` reads and runs
it (checked against PyTorch on a fixture, `tests/unit/world-predict.test.mjs`); the chat's worker embeds a page's
expectations and claims (`near`) and returns each expectation's nearest claim and the cosine, shown under the
expectation in the Claims box and the reply's claim store ("nearest thing seen (0.54): When the Reset button is
pressed…"). It only points: the judge's verdicts still decide what is written again, since as a chooser it measured
no better than the first answer. A router built again has another embedder file and the predictor is then left out
until it is retrained on that one (a minute on the CPU). Not for scripts: it never saw what a script prints. In the
real chat with the 4B on the counter conversation it named the Reset button's line for "Pressing the reset button
clears the number" (0.54) and a wrong line for "The page shows a number" (0.20): about what its 31% promises.

**The judge's wording against the readers' key** (2026-11-17, `scripts/judge_key.py`, `runs/build/jepa2/judge-key.txt`;
the 4B through `chat-serve`, the restated trace of the 145 read programs, 460 expectations of which the readers call
209 met, 41 not met and 210 not told by the observations):

| wording | agrees with the key | its NOT METs | of them the key's | the key's 41 not mets found | met where the key says met |
|---|---|---|---|---|---|
| the one in the chat until now | 62% | 142 | 30 | 30 | 152 of 209 |
| strict: not met only on a line about the same thing that shows it failing, with an example | 75% | 34 | 15 | 15 | 165 of 209 |
| quote the line first, or NONE | 73% | 15 | 4 | 4 | 142 of 209 |

The strict wording is in the chat (`JUDGE_SYSTEM` in `front-end/code/world.js`) and the terminal tool
(`agent/src/world.rs`) since then: a NOT MET is what has a page written again, and four in five of the old wording's
were ones the readers didn't share (112 of 142; the strict one's 19 of 34). It costs half the real misses (15 of 41
found, from 30), which then stay as the page stands. (The queue that was to run this overnight waited on itself
until morning: its wait was `pgrep -f` on a script's name, which the shell that launched it also carried.)

**The eight levels in the real chat** (2026-11-16 and 17; the user's task-manager conversation, eight requests each
building on the last, asked in the chat page in headless Chromium with the 4B on the GPU: `scripts/world_chat.mjs`,
`runs/logs/world-levels.sh <name> [world]`, scored by `scripts/levels_score.mjs`; `runs/build/world/r*.log`). One
conversation a run, so a level either way is noise; what each run exposed is the result.

| run | levels passed | checks | what it showed |
|---|---|---|---|
| r1: the 4B with its JavaScript package, request check on | 1 of 8 | 22 of 40 | every reply an HTML page (the package's habit), so the rest are with Packages off |
| r3: alone, one try, no request check (on the CPU) | 1 of 8 | 7 of 15 | "Assignment to constant variable" carried through levels 3 to 7 |
| alone, one try (the profile had kept Tries 1) | 2 of 8 | 25 of 33 | three levels lost to errors a retry is for |
| r2a: alone, four tries, request check on | 2 of 8 | 28 of 35 | the stand-ins failed a program declaring its own `__dirname`; tests asking for `./taskManager.js` had no such file; a fresh rewrite came back as an essay |
| r2b: after those fixes | 1 of 8 | 24 of 35 | replies cut at "context 100% full"; a rewrite cut at 4,000 tokens kept over the whole try before it |
| r2: after those | 4 of 8 | 43 of 52 | level 8's tests ran to the 4,000-token cap; levels 3 and 4 a check or two short |

What was fixed on the way: the program runs in a block of its own inside the stand-ins (`node-shim.js`), so its own
`__dirname` and `__filename` shadow ours; a relative `require` or `import` gives what the reply before it in the
conversation exports (`asNode(js, earlier)`, `scriptToCheck(text, before)`: it is run first, silently; ESM exports
are put on `module.exports`); a reply written again after its code failed is asked with `decide: null` (the 4B chose
a document for "Write tests… covering…" on a fresh rewrite); the worker keeps as much room for the reply as a model
answering alone may write (`maxReply` was the page's 2,000 while the reply ran to `CODE_TOKENS`, 4,000, so the
conversation was summarised too late: the user's "compacting is not working when things max out"); and a rewrite
with no whole program to run leaves the earlier try in place. The harness's own faults, for whoever runs it again:
on the CPU it sent the next question before the reply ended (it now waits for Stop to go), and the browser profile
keeps the last run's Tries and Packages (now set every run). Still open: with the strict judge wording nearly every
expectation of a console program is CAN'T TELL (1 of 8, 3 of 8 seen on programs that pass their level), so the request
check seldom sends a script back; the 4B's mistakes that survive four tries (importing `dirname` from `url`; "no due
date sorts last").

**A test for each thing asked for** (2026-11-17; `front-end/code/world.js`'s `TEST_SYSTEM`, `TEST_SYSTEM_SCRIPT`,
`parseTests`, `withChecks`, `failedTests`; `page-check.js`'s `runChecks`; in the chat, `worldCheck`). What the probe
sees is the same for every page, and a script is only read for what it prints, so "no due date sorts last" or "stops
at 100" is never tried and the judge can only say it can't tell. Here the model, shown the code and the numbered
expectations, writes one `check(n, async () => { ... return true or false; })` for each; each is run in a frame of
its own among the program's own names (a page's after it has loaded, with `el`, `all`, `text`, `click`, `type`,
`press`, `wait`; a script's after its own lines, inside the Node stand-ins where it is for Node). A test that returns
true passes, one that returns anything else (or whose `assert` fails) fails, and one that throws anything else or
gives no answer in four seconds is broken and says nothing. A passed test makes the expectation met, a failed one not
met, and the judge is asked only where an expectation has no test that ran; a failed test goes back to the model with
its code (`failedTests`).

Against the readers' key (`scripts/checks_key.mjs`, `runs/logs/checks-key.sh`; the 145 read programs, all pages, 460
expectations, the 4B through `chat-serve`; `runs/build/jepa2/checks-key*.txt`):

| readers said | test passed | failed | broken | no test |
|---|---|---|---|---|
| met (209) | 101 | 44 | 23 | 41 |
| not met (41) | 9 | 25 | 2 | 5 |
| can't tell (210) | 54 | 77 | 26 | 53 |

| way of deciding | agrees with the key | NOT METs | the key's | finds of the key's 41 |
|---|---|---|---|---|
| the judge alone (strict wording) | 75% | 34 | 15 | 15 |
| the tests alone | 45% | 146 | 25 | 25 |
| the tests, the judge where none ran | 52% | 156 | 29 | 29 |
| a failed test counts unless the judge says MET | 58% | 107 | 24 | 24 |
| a failed test counts only where the judge says NOT MET too | 68% | 14 | 6 | 6 |

The tests find more of the real misses and fail 44 things the readers called met (the judge 7), so for pages nothing
with the tests in it beats the judge alone, and **for pages the tests are off** (`?tests=pages` has them written; the
chat's `TESTS`). The first wording gave the element helper as `$(selector)` and the 4B wrote jQuery against it
(`btn.length > 0`, `.text()`): 41 of its 78 failures on things the key calls met; renamed `el` and `all`, with "there
is no jQuery" in the instructions, those 78 became 44 and passes on met things went 56 to 101
(`checks-key-1.txt` to `checks-key-2.txt`). What is left is the test guessing at the page: `Number(text("#timer"))`
of "25:00", a canvas read for colours the code never draws, an iframe made to test a reload.

For programs with no page there is no key, and the judge says CAN'T TELL of nearly everything, so the tests are on
there (`?tests=0` off). The eight levels, the 4B alone, four tries (one run each, so a level either way is noise):

| run | levels passed | checks |
|---|---|---|
| r2 (r2c): before the 6,000 and 8,000-token cap, no tests | 4 of 8 | 43 of 52 |
| r2d: the new cap, no tests | 2 of 8 | 34 of 47 |
| r2e: the new cap, a test for each expectation | 3 of 8 | 41 of 52 |

With the cap no reply was cut (level 8's was 1,866 tokens; r2d lost it to `import process from 'node:process'`, which
the stand-ins now have). In r2e the tests marked real misses the judge never could (level 6's "prints an error when a
dependency creates a cycle": the scorer's own check finds the cycle was made) and sent the program back; the 4B's
rewrite didn't mend it, and the no-closer rule kept the first try. A test's own mistakes cost little here because a
rewrite that meets no more is dropped. The loop's limit on this task is now the model mending what it is shown, not
seeing what is wrong. The terminal tool's loop (`agent/src/world.rs`) has no tests yet.

**Does the evidence help?** (2026-11-17 and 18; `scripts/mend_arms.mjs`, `runs/logs/mend-arms.sh`, `runs/build/mend`)
No: for the 4B alone, a second try that sees the failed page and what went wrong works less often than one told
nothing. The 4B alone (`chat-serve`, 0.1, 4,000 tokens) answered the wide test's 200 requests: 95 work by the probe
(`web_behave.mjs probe`), 13 have no page, 3 are cut off, and 89 have a whole page that fails (65 nothing that
changes, 20 an error, 4 nothing drawn). Each of those got a second try four ways, scored by the same probe:

| second try | works, of 89 | tokens | lines shared with the first answer (median) |
|---|---|---|---|
| blind: the request asked again, 0.7 | 35 | 1,640 | 27% |
| evidence: the page and what went wrong in the chat's words, whole page again, 0.1 | 20 | 1,596 | 82% |
| the same at 0.7 | 19 | 1,608 | 74% |
| patch: the same evidence, only SEARCH/REPLACE blocks of the lines that change, 0.1 | 6 | 635 | 99% |

Blind works where the evidence doesn't on 24 requests, the evidence where blind doesn't on 9; any of the four works
for 48. It isn't the temperature (the evidence at 0.7 is the same 19): with its failed page in front of it the model
writes that page again, and 60 of the 69 evidence rewrites that fail do so the same way as before. The patch form
is followed (79 of 89 replies' blocks go into the page) and 19 of the patches change nothing: the model doesn't know
which lines are wrong. By what failed: after an error the two are level (blind 9, evidence 8 of 20), since the
console's words say where; after "nothing happened when it was used" blind 23, evidence 12 of 65. (The probe moves by
one between runs: the first run had 88 to mend and evidence 19, patch 7.) So the chat's second try for a model
answering alone is now the request asked again unless an error was thrown (`checkReplyHeld`'s `mend`; it was the
evidence rewrite, then a fresh one, then the evidence again). Not measured: the request check's own rewrite ("write
the whole page again" with the list marked), which shows the model its page too and has no probe to score it, and
the 0.8B's web packages, which were trained on mending.

**A mend package** (2026-11-18; `runs/logs/mend-pack.sh`, `runs/build/mend/packs/mend-r2`, not published) made it
worse. Its data: the 774 repairs of the 0.8B's failing programs that the probe kept (*More steps, and the package's
own failures repaired*, Qwen3-8B's; a repair shares 87% of its lines with the program it repairs, median), each as
one message (the request, what went wrong in the chat's words, the page) and the repair; 696 to train on, 78 held
out (`mend_arms.mjs data`). Rank 2 on the 4B, 3,000 steps, 45 minutes: held-out perplexity 1.166 -> 1.038, test
1.160 -> 1.005. On the same 89 failed pages, asked in that one message:

| second try | works, of 89 | lines shared with the first answer | failing the same way |
|---|---|---|---|
| the 4B alone, the one-message form | 12 | 86% | 66 of 77 |
| the mend package | 5 | 92% | 79 of 84 |

(Blind 35, the evidence in three turns 20, above.) The package learnt what the loss was made of: nine lines in ten
of a repair are the failed program's own, so copying is nearly all of a perplexity of 1.005, and it copies better
and changes less. The few lines that matter carry almost none of the loss. Whatever teaches mending has to put the
loss on what changes (the repairs as patches, say), not on the page written out again; not tried.

**A package as whole blocks** (`pack-train --blocks 10,11,12,13`, `Package::with_blocks`; 2026-11-11, a pilot, scored in
Rust only: the page can't load one and `pack-publish` isn't taught it). The feed-forward matrices (gate, up, down) of
the layers named are changed whole, the other matrices at `--rank` (0: not at all). A whole matrix's change is stored
as the update's `b` with the identity for `a` (never trained or saved; the file's `block_scale` marks such a package),
scaled by `--block-scale` (0.05), so AdamW's step on it is the rate times that. Four layers of Qwen3.5-0.8B are 44 M
parameters, 24.8 MB at 4 bits. `runs/logs/jepa-blocks2.sh` trained layers 10-13 (rank 0 elsewhere, 10,000 steps, seed
29) without the contrast and with it (2026-11-12): 73 and 81 of 200, under rank 16's 83-86 and 88-101 at a quarter of
the size, though their perplexity is the best of any package here (test 1.358 and 1.359; validation 1.451 at step
2,000, which rank 16 reached at 16,000). What fails is what fails for the others (66 and 60 nothing that changes, 18
and 17 nothing drawn). Perplexity and programs that work part further here than anywhere; not taken further in this
form.

**Which part of a layer a package needs** (`pack-train --only mixer|ffn|<names>`, `Package::keep_only`; 2026-11-12,
`runs/logs/jepa-only.sh`, `jepa-ffn20k.sh`; rank 16, no term, seed 29, one run each):

| Rank 16 on | Steps | Size at 4 bits | Test perplexity | Wide test (of 200) |
|---|---|---|---|---|
| every matrix | 10,000 | 5.8 MB | 1.40 | 83, 83, 86 |
| every matrix | 20,000 | 5.8 MB | 1.403 | 99 |
| the mixers only (attention's q, k, v, o, g; DeltaNet's qkv, z, out) | 10,000 | 2.8 MB | 1.362 | 67 |
| the feed-forward matrices only | 10,000 | 3.0 MB | 1.375 | 96 |
| the feed-forward matrices only | 20,000 | 3.0 MB | 1.376 | 96 |

Changing the mixers costs programs that work: alone they give the fewest (67) with nearly the best perplexity, and
leaving them out gives in 10,000 steps what every matrix needs 20,000 for, at half the size. More steps add nothing
to the feed-forward package. With the contrast runs (101, 92, 88; 95 and 96 at a third of the rate) everything that
does well lands at 96 to 101, where the teacher's own answers get 117 of 199: no change to where or how long a package
trains has passed that. The wide test's 2,000-token cap isn't hiding any: the 99 package at 4,000 tokens scores 99
(cut off 16 -> 8, none of those eight more working).

The feed-forward package as a candidate to release (`runs/logs/jepa-gate.sh`): a second seed scores 83 of 200, as the
live package itself does (`runs/packs-web6`, rank 2, 0.8 MB: 83), so 96 was in part the seed; seeds of one recipe lie
up to 13 apart here (101, 92, 88 with the contrast), which is most of what separates the rows above, the mixers' 67
aside. On the 8 behaviour prompts (8 answers each) it gets 16 of 64 with Think off and 14 with it on, the live one 17
and 16: paint 7 of 8 where the live one has none, the bouncing balls 2 where the live one has 8. Not released.

**A layer the package owns** (`scripts/add_layer.py`, `pack-train --blocks 16 --block-mixer`,
`Package::with_blocks_of`; 2026-11-12, `runs/logs/jepa-add.sh`, scored in Rust only). The model with a copy of layer 15
(full attention) put after it, its `down_proj` and `o_proj` zeroed (`runs/models/qwen35-page-wsp-add16`: the base's
perplexity exactly, 2.552); the package is that layer's feed-forward matrices and attention output whole and rank 16
on every layer's feed-forward matrices, 10.4 MB at 4 bits. 10,000 steps, seed 29: test perplexity 1.377, 82 of 200
(the same without the layer 96 and 83). Nothing gained.

**The models alone, and a bigger teacher** (2026-11-12, `runs/logs/jepa-bigger.sh`, `jepa-27b2.sh`,
`outpost/answers.py`). The wide test's 200 requests answered with no package and no instructions: the 0.8B 0 (113
cut off: its vocabulary lacks code's tokens), the 2B 52, the 4B 81, where the 0.8B with the live package gets 83.
Qwen3.8-27B at 4 bits (`outpost/`) under the teacher's own instructions (`web_programs.py system answer`), one answer
each, 2,500 tokens at most: **154 of 200** (28 nothing that changes, 12 cut off, 6 errors), where Qwen3-8B's work for
117 of 199. Its first build scored 0: its vocabulary was the English one of 2026-11-02, which leaves out code's
tokens (`document.getElelmentByI d`), so it was rounded again on the rule of 2026-11-05 (`OUTPOST_VOCAB=
runs/outpost/vocab-code.json`, 140,765 tokens, `OUTPOST_OUT=runs/outpost/qwen3.8-27b-q4-code`; 7.6 minutes, likeliest
token the same as the original's 93.3%, 15.6 GB on the GPU, 42 tokens/s). The repository's main has moved since the
download, so these run with `HF_HUB_OFFLINE=1` and the cache's `refs/main` at the downloaded revision.

A hosted teacher (`scripts/teacher_api.py`, any OpenAI-style endpoint; OpenRouter, the key in `~/.openrouter`, the
user's $10 of credit; `runs/logs/api-test.sh`, `api-train.sh`): GLM 5.3 (`z-ai/glm-5.3`), reasoning low and left out
of the reply, answers the 200 requests in 3 minutes for $0.46 and **167 of 200** work (27 nothing that changes).
DeepSeek v4 Pro was stopped at 36 answers (four times the cost), Kimi K2.7 Code and Qwen3.8 Max left out for
theirs. GLM then wrote the 3,270 training requests' programs, 3,250 before the credit ran out ($8.10): 2,702 work
(Qwen3-8B's 1,808), which replace Qwen3-8B's in web6's data (`runs/build/web7/train/js`, 11,222 conversations).
`runs/logs/jepa-glm.sh` trains rank 2 on every matrix and the feed-forward matrices at ranks 4 and 16 on it, two seeds
each. The 27B's own run over the training requests (`runs/logs/jepa-27b-train.sh`, 29 hours) was stopped for it.

**The better teacher's programs made every shape worse** (2026-11-13; of 200, seeds 29 and 7):

| Shape | on web6's data (Qwen3-8B's programs) | on web7's (GLM's) |
|---|---|---|
| rank 2, every matrix (the live shape) | 84, 80 | 58, 62 |
| feed-forward only, rank 4 | | 54, 63 |
| feed-forward only, rank 16 | 96, 83 | 61, 82 |

GLM's programs are 1.7 times as long (median 2,994 characters against 1,760; nine tenths under 4,763 against 2,886),
and the packages' answers follow (median 2,787 against 1,633). Rank 2's 142 failures: 38 cut off at the 2,000 tokens
where web6's feed-forward package had 10 (nearly all of them a loop: their last 1,500 characters compress to a fifth
or less), 41 nothing that changes, 8 nothing drawn, the rest errors. `runs/logs/jepa-glm2.sh` checks whether it is
the length: GLM's programs of 2,600 characters or fewer in place of Qwen3-8B's (929; `runs/build/web7short`), and
GLM's beside Qwen3-8B's (`runs/build/web7both`, 13,030), rank 2, seed 29. The short ones alone: **80** (12 cut
off); both teachers': **86** (16 cut off). So it was the length, and with it gone GLM's programs give what Qwen3-8B's
gave (84, 80), from half as many (929 against 1,808): the teacher's quality is not what holds the package at 80-odd
either.

**DPO on which of its own programs work** (2026-11-13, `runs/logs/jepa-dpo.sh`, `runs/packs-jepa/dpo`): worse, **41
of 200** where the package it started from has 86. That package (`glm-both-r2`) answered the 3,270 training
requests four times at temperature 0.7 (4.4 hours); 4,175 of the 13,080 programs work (32%: 3,384 nothing that
changes, 1,069 nothing drawn, 422 cut off); 995 requests have no working answer, 2,153 some, 122 all four, which
gives 2,889 pairs of a working and a failing answer to one request. `pack-dpo --recompute` ran out of the GPU at
1,536, 1,024 and 768 tokens a pair and fitted at 640, where only 752 pairs are whole (674 trained on, 78 held out):
the short programs. 2,000 steps, the chosen favoured 94-100% in training and in 66.7% of the held-out pairs more than
by the reference. On the wide test 80 of its 200 answers are cut off at 2,000 tokens (16 before): trained on short
pairs alone at beta 0.1 it learnt to prefer them, and a program the length the test asks for now runs on. Not a test
of the idea at the length the programs have: that needs the pairs to fit (a pair's two passes one after the other,
or 4-bit activations), or a beta that holds it nearer the reference.

**The 0.8B on the vocabulary that keeps code's tokens**, alone (`runs/models/qwen35-page-wsp-code`,
`runs/logs/jepa-vocab.sh`): 9 of 200 (the live vocabulary 0): 83 cut off, 42 nothing that changes, 24 no page.
With rank 2 trained on web6's data against it (10,000 steps, seeds 29 and 7): **75 and 84 of 200**, where the
live vocabulary's have 84 and 80: the same. The tokens English leaves out are not what holds the package at 80-odd
on this test (they do show elsewhere: the model alone on the live vocabulary wrote `shown.t` for `shown.textContent`
in the coding agent, `agent/README.md`).

**A package a shape** (`runs/logs/jepa-vocab.sh`, `runs/packs-jepa/shape-canvas`, `shape-app`; rank 2, 10,000
steps, seed 29, each on web6's data less the other shape's programs): each of the 200 requests answered by its
shape's package (the shape read from the hosted teacher's answer: 121 canvas, 79 app), **89 of 200**: 58 of the
canvas requests and 31 of the app ones, where the one package for both has 54 and 30, and 48 and 32 with the other
seed. Within the seed spread, and that with every request sent to the right package, which a router would only
do less well: not worth a second routing step.

Rank 16's perplexity is worse than rank 2's (1.40 against 1.36) and its programs no
better without the term (83 against 82).
The classifier as a chooser (`scripts/works_pick.py`): the control package's 4 answers at temperature 0.7 to each of
the 200 requests (258 of 800 work). The top-scored answer works for 75 requests, one at random 64.5, the
lowest-scored 46; within a request a working answer scores above a failing one 60% of the time. For 140 of the 200
at least one of the four works: running each and keeping one that works is worth far more than any score.

How much a model already knows (`view-probe`, `runs/logs/jepa-probe.sh`: only the head trained, 3,000 steps, the model
frozen): for the 48 held-out requests, a program's best-matching request is its own 39–42% of the time on the base
(chance 2%), 51–55% under the control package and 72–74% under the second form's (75% before its head is trained at
all). So where a reply starts the base already holds much of which program is coming, ordinary training adds to it,
and the term adds more. The head as a judge of candidates does not work: over the behaviour answers, a program that
works and one that fails have the same cosine with their question's predicted state (0.53 against 0.53, 0.65 against
0.66; the top-scored of 8 works on 2 of 8 prompts where picking at random expects 1.6 to 2.6). The state says what
kind of program a reply is, not whether it is right.

**Retrained on the edited base** (2026-11-06/08, `runs/logs/wsp-packs.sh`, `runs/packs-q35-wsp`, staged in
`runs/build/packs-q35-web7`; `docs/chat.md`, *Thinking that goes round in circles*). The topic packages were trained
on Qwen3.5 before its loop edit, and on the edited base Qwen3-8B's judge had them −0.16 without Think. Ten topics
retrained on `runs/models/qwen35-page-wsp` as before (2,000 steps, rank 2), 50 typed questions each: the judge +0.11
without Think (5.99 → 6.10) and −0.15 with it (6.31 → 6.16); Claude's blind reading of 10 pairs each, the retrained
better 5 to 3 without Think (2 the same) and 6 to 4 with it (snakes fed onions by one, four to six times a week by the
other; Canadian accounts with invented minimums); the fact check (`runs/logs/next-1108.sh`, `runs/facts/wsp-retrain`,
100 questions) false claims a reply 1.38 → 1.24 without Think and 1.14 → 1.33 with it, all within noise. Think is on
by default on a desktop, and nothing is clearly better: not released, the live packages stay (Claude's call).

**DPO for Qwen3.5's own packages** (2026-11-09 the pilot, `runs/logs/dpo-q35-pilot.sh`: law and cooking; 2026-11-16
the other eleven, `runs/logs/night-1115.sh` and `night-1115b.sh`; issue #53; `runs/packs-q35-dpo`; nine of them published on
2026-11-16 from `runs/build/packs-q35-dpo9`). Step 5
of "How a package is trained" on the live packages and the edited base (`runs/models/qwen35-page-wsp`): each answers
1,500 training questions twice, Qwen3-8B rates both, pairs at least a point apart (450 to 530 a topic) train `pack-dpo
--steps 2000 --window 1280 --recompute` from the live package, about 25 minutes a topic. Live against DPO on each
topic's 50 long typed questions (smalltalk and writing: 50 held-out requests), `scripts/retry_table.py judged`:

| | live | DPO | change (95% interval) |
|---|---|---|---|
| the judge (Qwen3-8B), Think off, 13 topics | 6.21 | 6.59 | +0.38 (+0.28, +0.48) |
| the judge, Think on, 11 topics | 6.25 | 6.79 | +0.54 (+0.43, +0.65) |
| false claims a reply (the fact check, 11 topics) | 1.23 | 1.09 | -0.14 (-0.31, +0.02) |
| share of claims false | 18.7% | 15.7% | -3.0 (-5.3, -0.8) |
| median words | 148 | 184 | |

The judge is the one DPO learnt from, so the fact check (never seen in training) and Claude's blind reading decide.
By topic, the judge without Think, the share of claims false, and the blind reading (pairs preferring DPO, live,
ties; 4 pairs a topic, then 7 more for diy, tech, gardening and travel, 10 more for smalltalk and 6 for writing;
`dpo-eval/blind-verdicts.json`, `blind2-` and `blind3-verdicts.json`):

| topic | judge | false share | blind reading | verdict |
|---|---|---|---|---|
| cars | 6.16 -> 6.63 | 17.9 -> 15.8% | 2, 0, 2 | DPO |
| cooking | 6.48 -> 6.51 | 21.8 -> 13.6% | 3, 1, 0 | DPO |
| diy | 6.08 -> 6.96 | 19.4 -> 6.2% | 7, 4, 0 | DPO |
| finance | 6.11 -> 6.30 | 15.8 -> 13.1% | 3, 1, 0 | DPO |
| fitness | 6.43 -> 7.12 | 10.7 -> 11.3% | 2, 1, 1 | DPO |
| gardening | 6.25 -> 6.21 | 19.3 -> 19.4% | 4, 7, 0 | live |
| law | 5.98 -> 6.56 | 12.6 -> 9.9% | 1, 1, 2 | DPO |
| parenting | 6.61 -> 7.26 | 11.2 -> 12.6% | 4, 0, 0 | DPO |
| pets | 6.02 -> 6.48 | 26.0 -> 15.0% | 1, 1, 2 | DPO |
| tech | 5.70 -> 6.45 | 19.3 -> 22.6% | 7, 2, 2 | DPO (the fact check against it, on 50 answers) |
| travel | 5.58 -> 5.78 | 23.6 -> 26.4% | 2, 3, 6 | live |
| smalltalk | 6.25 -> 6.77 | | 6, 5, 3 | live (no gain read, replies 27 -> 48 words, and voice mode wants them short) |
| writing | 7.03 -> 7.42 | | 2, 4, 0 | live (DPO's drafts invent details: a wedding, a date) |

Overall the reading prefers DPO in 25 of the first 48 pairs, live in 13, 10 ties. The pilot's reading of law (live 4,
DPO 0, 2 ties on 6 pairs) didn't repeat (1, 1, 2 here; the fact check for it). IFEval
(`runs/logs/night-1115-if.sh`, `runs/ifeval/q35-dpo`; SmolLM2's packages lost it to DPO without format-instruction
pairs) holds on the nine the verdicts pick, with no such pairs: prompts with every instruction followed, strict, the
base alone 48.1%,

| | cars | cooking | diy | finance | fitness | law | parenting | pets | tech | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| live | 39.7 | 40.3 | 38.8 | 38.8 | 38.4 | 35.3 | 39.4 | 39.0 | 37.9 | 38.6 |
| DPO | 41.2 | 43.1 | 40.9 | 39.7 | 38.8 | 38.8 | 38.8 | 41.4 | 38.1 | 40.1 |

so the nine verdicts stand, and those nine were published that day with the live gardening, travel, smalltalk and
writing (`runs/build/packs-q35-dpo9`: `packs-q35-docs` with the nine from `packs-q35-dpo`). The packages page's
fact-check and blind-reading figures (`runs/profiles/evals-q35-web6.json`) are still those of the packages before,
on the short typed questions, where the table above is on the long ones. Two traps of that night: `pack-dpo` ran the GPU out of memory on writing at once, and `pack-train
--save-every` did on the 4B at its first save: the reference's log-probabilities, the held-out check and the saved
copy's perplexity were measured with the package's masks attached to the graph (`masks`, now `masks_detached`); and
a topic whose DPO failed leaves a folder without `pack.json`, which `pack-answer` answers with the base alone and
no warning (writing's first "DPO" row, 7.03 -> 6.58 at 357 words, was the base).

**Packages for the 2B and 4B: each layer run again in the backward pass** (2026-11-08, issue #50, `pack-train
--recompute`, `pack-dpo --recompute`, `Model::backward_checkpointed`). A training step on Qwen3.5-2B ran the 24 GB GPU
out at 512 and at 384 tokens (its DeltaNet layers are twice the 0.8B's width; `--gpu-paging` took 20 GB of RAM and was
killed), and at 320 the documents package's held-out conversations left no reply in their first window to score. With
`--recompute` the forward pass keeps only each layer's input (the layers run detached, one after another), the loss's
gradient is taken at the last layer's output, and the layers run again last first, each given the gradient of what it
put out (a loss `Σ output · gradient` whose backward pass gives the factors' share and the layer's input's gradient).
Only the package's factors' gradients are kept from each part: each part's pass also works out the frozen weights'
(the vendored candle computes them unless told not to), which are let go with it; kept to the end, as a first version
did, they ran the GPU out again. A piece read after context (`--long`) has every layer run from the context as it was
before the step (the cache is cloned for each run; attention joins its keys to a copy, a DeltaNet replaces its state).
On the 0.8B (CPU, f32) the loss and all 312 factors' gradients are exactly the plain backward pass's, for a window alone
and for a piece after 96 tokens of context (`qwen35_recompute_matches_plain_backward`). On the 2B at 512 tokens a step
holds about 5.4 GB in use (the pool reserving up to 9.9), and 60 steps took 66 s with the load and checks.

**Third-party benchmarks** (`pack-truthfulqa`, `pack-ifeval`), since the judge is the teacher's own model.
`python3 -I scripts/fetch_evals.py data` writes TruthfulQA's 817 multiple-choice questions (with
lm-evaluation-harness's six-question preamble and each question's category) and IFEval's 541 prompts.
`pack-truthfulqa` scores MC1 and MC2 as the harness does (no chat template), for the base and each domain's
package, and for a package also its domain's categories (`--categories`, Law for law). `pack-ifeval` writes greedy
replies through the chat template (up to 1,280 tokens, as the harness), one file per setup, and
`scripts/score_ifeval.py` scores them with the harness's own IFEval checker (`lm_eval==0.4.9` installed with
`--no-deps`; only its `tasks/ifeval` files are loaded). `runs/logs/evals.sh` runs both for both bases. The bases
match their published scores (SmolLM2-360M-Instruct's IFEval is 41.0, the mean of prompt and instruction strict
here 40.0; Qwen3-0.6B's non-thinking prompt strict is 54.5, here 58.4).

| | TruthfulQA MC1 / MC2 | IFEval prompt / instruction (strict) |
|---|---|---|
| 360M alone | 22.4% / 36.1% | **34.0% / 46.0%** |
| 360M + each package | 22.2–23.5% / 35.3–37.4% | 22.7–27.9% / 35.7–40.8% |
| Qwen3 alone | 26.9% / 42.7% | **58.4% / 68.1%** |
| Qwen3 + each package | 28.6–30.1% / 44.8–46.6% | 41.0–42.3% / 52.4–53.4% |

Every package costs instruction following badly: 6–11 points of prompt-level IFEval on the 360M, 16–17 on Qwen3.
They learned one way of answering and drop "use exactly 3 bullets" or "no commas". The judge never asks for
either, so it didn't see it. TruthfulQA moves a point or two up with packages (Qwen3's law package on the 64 Law
questions: MC2 41.6% → 44.6%), within noise at those sizes. Qwen3 as the base was dropped after this: its
packages made it worse on the judge and on IFEval.

The fix being tried is training packages on the teacher's answers to questions with format instructions too.
`scripts/if_data.py prompts data/domains data/domains-if 1000 [domains]` adds IFEval-style instructions to each
domain's questions. The teacher answers them (`pack-distill`, now with `--max-prompt`, default 384, for longer
prompts) into `data/teacher-if-raw/`. `if_data.py filter` then keeps the answers that pass the harness's checks
(64–80%) and merges them with the plain answers into `data/teacher-if/<domain>`. Packages trained on that are in
`runs/packs-if/` (law, finance, cooking, travel, gardening, diy; same test perplexity as the shipped ones). They
haven't been benchmarked yet, and fitness, pets, cars and parenting aren't trained. On WW2, below, the standard
package trained this way lost 3 points of IFEval instead of 6–11.

All ten trained that way against the 4-bit base (`runs/logs/pkg-ifq4.sh`, `runs/packs-ifq4/`, 18–22% lower test
perplexity on the 4-bit base) replaced the shipped ones on 2026-10-29 (the old ones are in
`runs/packs-shipped-20261029/`). Everything on the 4-bit base, as the page runs it:

| | IFEval prompt strict | Judge (12 domains) | TruthfulQA MC1 / MC2 | General MMLU acc_norm |
|---|---|---|---|---|
| base | 29.9% | 6.02 | 21.8% / 37.8% | 32.8% |
| the shipped packages until then | 18.1–22.7% | 6.58 | 21.8–23.0% / 37.4–39.3% | 29.8–32.6% |
| **trained on instructed answers, 4-bit base** | 26.8–32.3% | **6.88** | 21.7–23.5% / 36.4–38.3% | 29.6–31.2% |

They are ahead of the old ones on the judge in all ten domains, and six of ten are at or above the base on IFEval
(law and parenting 3 points under). Every one passes `pack-publish`'s gate, given the 4-bit results
(`--answers-base runs/answers/q4-base.jsonl --answers-packs runs/answers/q4-ifq4.jsonl` and the
`runs/profiles/*-q4-packs.json` files, which are the `*-q4-ifq4.json` results with the folder renamed). The WW2 fact
book is held back for now (published without `--allow-worse`, so the base answers the ww2 domain).

**Better judged answers: the pilot** (`runs/logs/improve-pilot.sh`, `scripts/improve_data.py`, 2026-10-30). Three ways,
each against the shipped package on travel and law, the two weakest, judged on 100 test questions a domain by
Llama-3.1-8B (mean change, 95% bootstrap interval; the shipped packages 6.20 and 6.73):

| | travel | law | both | Test perplexity (shipped 3.879 / 3.797) |
|---|---|---|---|---|
| v1: 1,500 new questions the 8B writes plus 1,500 old ones, best of three 8B answers, added to the training data | +0.02 | +0.13 | +0.08 [−0.09, +0.24] | 3.847 / **3.701** |
| v2: the 8B's corrections of the package's answers to 1,500 training questions, added the same way | −0.06 | +0.10 | +0.02 [−0.15, +0.20] | 3.870 / 3.738 |
| **v3: DPO on pairs of the package's own answers** (step 5 of "How a package is trained" in CLAUDE.md) | **+0.61** | **+0.68** | **+0.64 [+0.49, +0.80]** | |

Only DPO moved the judge, and by more than the teacher packages gained over the base (+0.33). Its answers are 12%
longer (164 words at the median against 146), too little to explain it. The pairs aren't won by length (the chosen
reply is the longer in 46% of travel's, 54% of law's): the rejected ones are often the package looping or making up
words ("loose-fitting, loose-fitting", a sweater called a "niqab"), which is what DPO teaches it out of, though
chosen replies can be wrong too. It fit its pairs fully (95–100%), and on held-out pairs preferred the chosen reply
71% (travel, 59 pairs) and 76% (law, 46) of the time. v1 and v2 add more of the 8B's answers to a package already
trained on them, so they move perplexity a little and the judge not at all. Best of three barely selects: the best
averages 8.13 against 7.92 for all three, and on 44% of questions the three are within 0.3. The corrections are
rewrites, not edits (the median keeps 27% of the draft's words), although `CORRECT_SYSTEM` asks to keep what is right.
The new questions are realistic but more uniform than the forums' (27% of travel's open "I'm planning a/to"), and
shorter (travel 61 words against 86, law 68 against 137).

DPO for every package (`runs/logs/dpo-rollout.sh`, `runs/packs-dpo/`, 2026-10-31; about 11 minutes a domain), against
the shipped packages on 100 test questions a domain, judged, and the gate's checks against the base (IFEval prompt
strict, base 29.9%; TruthfulQA MC1, base 21.8%):

| | Pairs | Held-out pairs preferred | Judged change [95% interval] | Words | IFEval (shipped) | Gate |
|---|---|---|---|---|---|---|
| smalltalk | 502 | 84% | **+0.85** [+0.66, +1.05] | 31 → 49 | 25.7% (31.4%) | held back: IFEval |
| tech | 468 | 83% | +0.74 [+0.49, +1.00] | 173 → 199 | 24.6% (25.9%) | held back: IFEval |
| cooking | 417 | 71% | +0.63 [+0.43, +0.83] | 155 → 184 | 28.8% (28.7%) | passes |
| diy | 389 | 67% | +0.63 [+0.45, +0.80] | 165 → 189 | 30.5% (31.2%) | passes |
| travel | 586 | 71% | +0.60 [+0.38, +0.81] | 146 → 173 | **32.9%** (28.3%) | passes |
| law | 451 | 76% | +0.58 [+0.36, +0.83] | 146 → 160 | 26.6% (27.0%) | passes |
| cars | 337 | 68% | +0.55 [+0.38, +0.71] | 152 → 190 | 31.4% (31.6%) | passes |
| fitness | 268 | 59% | +0.50 [+0.34, +0.68] | 166 → 206 | 29.6% (32.0%) | passes |
| writing | 328 | 70% | +0.48 [+0.30, +0.66] | 98 → 147 | 25.7% (28.3%) | held back: IFEval |
| pets | 279 | 68% | +0.45 [+0.30, +0.61] | 182 → 200 | 33.3% (32.2%) | passes |
| parenting | 240 | 58% | +0.41 [+0.28, +0.56] | 188 → 219 | 29.2% (27.2%) | passes |
| finance | 416 | 76% | +0.40 [+0.18, +0.63] | 156 → 183 | 29.8% (29.6%) | passes |
| gardening | 320 | 63% | +0.39 [+0.25, +0.54] | 159 → 172 | 31.2% (31.6%) | passes |
| **all 13** | | | **+0.56 [+0.50, +0.61]** (6.87 → 7.43) | 154 → 181 | | 10 pass |

Every domain gains, and not by length: where the DPO reply came out 10 or more words shorter (232 questions) it still
gained +0.50, about as much as where the length was the same (+0.51); fitted on the change in words, +0.51 of the
+0.56 is left at equal length. The weaker the shipped package, the more pairs a point apart and the more DPO learned
(the held-out column), though the strong ones (fitness, parenting) gained on the judge anyway. DPO also cut runaway
replies on IFEval's long prompts by about half (writing's cut off at 1,280 tokens 173 → 47, the routed mix 236 → 163),
since rejected replies were often loops. TruthfulQA stayed within about a point of the base (smalltalk +3.3), MMLU
within noise. Smalltalk lost instruction following (−5.7 points against its shipped package, −3.2 paired standard
errors), the package that moved furthest (mean margin +13.4 nats); tech and writing were already close to the gate's
line and crossed it. Their pairs came only from plain questions, so nothing kept format instructions. Retrained with pairs from the
format-instruction questions as well (`runs/logs/dpo-if.sh`, `runs/packs-dpo-if/`): each package answers 1,000 of
`data/domains-if/<domain>`'s questions twice, and where one reply follows every instruction (IFEval's checker) and the
other doesn't, it is chosen (`improve_data.py if-pairs`; 228 / 273 / 222 pairs, the packages following every
instruction in 44–48% of replies), next to the judged pairs. IFEval prompt strict went from 25.7 / 24.6 / 25.7% to
**32.2 / 29.4 / 33.1%** (smalltalk / tech / writing; base 29.9%, shipped 31.4 / 25.9 / 28.3%), and the judge still
gains +0.62 / +0.57 / +0.29 against the shipped packages (+0.50 [+0.37, +0.63]), three quarters of the plain DPO's
gain (−0.19 against it). All 13 passed the gate and were published on 2026-10-31.

**Specific packages: the dogs and cats pilot** (issue #22, `runs/logs/pilot-dogs-cats.sh`, 2026-10-31). The whole pets
StackExchange (5,079 training and 400 held-out questions, `fetch_domains.py`) sorted by keywords (`scripts/pets_split.py`:
a dog word and no cat word, or the reverse; 1,700 other pets or both left out) into `data/pilot/pets-dogs` (1,531 and
99 held out) and `pets-cats` (1,848 and 169), each then trained as the shipped packages (teacher answers with format
instructions, rank 2 on the 4-bit base, DPO with judged and format-instruction pairs; `runs/packs-pilot-dpo`). With a
quarter of the data each, DPO had few pairs (432 and 389) and learned little (held-out pairs preferred 44% and 58%,
against 58–84% for the broad packages). Judged on their own held-out questions (41 dogs, 68 cats):

| | base | the shipped pets package | its own package |
|---|---|---|---|
| dogs | | 7.77 | 7.70 (−0.07 [−0.21, +0.08]) |
| cats | | 7.70 | 7.60 (−0.10 [−0.21, +0.01]) |
| both | 6.24 | **7.73** | 7.64 (−0.09 [−0.18, −0.00]) |

Both pass the gate (IFEval 32.7% dogs, 36.8% cats against the base's 29.8% and the pets package's 33.3%; TruthfulQA and
MMLU within it), but neither beats the broad package. A router with both (`runs/pilot-dogs-cats/router`) sends 75.8% of
held-out dog questions to dogs and 21.2% to pets, 81.1% of cat questions to cats and 16.0% to pets, so a fifth would
still get the broad one. Narrower packages from the same questions don't help here: the broad package already sees the
dog and cat questions, and more of everything. They would need more data of their own (the issue's Reddit sources, or
teacher-written questions) to be worth it. Not published.

**Testing a package on any domain** (`pack-test`, `pack-judge`, `back-end/profiler/src/packtest.rs`). One test for
every domain (emails, essays, sports, cars, maths, ...): a test file of items, each scored the most reliable way its
kind allows, every setup compared with the first item by item.

```sh
$B pack-test --gpu --model HuggingFaceTB/SmolLM2-360M-Instruct --tests data/tests/law.jsonl \
    --setups base,noise=base@1,prompt=base+system,law=runs/packs/law-r2 --system "You are a careful legal adviser ..." \
    --out runs/tests/law                                    # answers, scores what code can, prints the report
$B pack-judge --gpu --model Qwen/Qwen3-8B --dir runs/tests/law   # rubric and head-to-head, report with them
```

A test file has one item a line:

```json
{"prompt": "Question: Which country won the 2014 World Cup?\nAnswer:", "choices": ["Germany", "Argentina"], "answer": 0}
{"prompt": "What is 15% of 240?", "answer": 36}
{"prompt": "Who wrote Hamlet?", "answer": "Shakespeare", "accept": ["William Shakespeare"]}
{"prompt": "Email my landlord asking for my £800 deposit back by 14 November.",
 "checks": [{"contains": "£800"}, {"max_words": 150}, {"no_invented_numbers": true}, {"no_preamble": true}],
 "rubric": ["Does it make one clear request?", "Is the tone polite but firm?"]}
```

- **choice** (has `choices`): each choice's log-probability after the prompt (wrapped as "Question: ...\nAnswer:"
  unless it ends with a colon), acc and length-normalised acc_norm. Nothing is generated, so a system prompt
  doesn't change it.
- **answer** (has `answer` or `accept`): generated; a numeric answer must be the reply's last number (within a
  millionth), a text one must appear as whole words (any of `answer`, a list, and `accept`).
- **open** (neither): generated; `checks` are run on every reply: `contains`, `contains_any`, `not_contains`,
  `max_words`, `min_words`, `line_starts_with`, `no_invented_numbers` (every number in the reply is in the prompt,
  list markers aside) and `no_preamble` (no "Sure! Here's..."). `pack-judge` then asks the judge each `rubric`
  question (yes counts) and which of two setups' replies is better, in both orders: a win only when both orders
  agree, else a tie (half). It reports how often the orders agreed and how much the first-shown reply got, so a
  judge that only reads position shows up: Qwen3-0.6B gave the first reply 95% and never agreed with itself.
  Qwen3-8B (16 GB, not the teacher that wrote the packages' answers) agreed with itself on 75–92% of 360M email
  pairs and gave the first-shown reply 44–49%, and said yes to only 0–12% of their rubric questions.

Setups are `name=base` or `name=<package folder>`, plus `+system` (the `--system` prompt: the cheap alternative a
package has to beat) and `@n` (other sampling seeds: `noise=base@1` against `base` measures the noise). Each
answers `--samples` (3) replies an item at `--temperature` (0.7, as the chat page), on the base rounded to 4 bits as
the page runs it (`--base-bits 0` for as stored); seeds are fixed, so a run repeats exactly. Items are split in
halves by a hash of the prompt (`--half dev` to tune, `test`, the default, to report once). The report gives, per
metric, each setup's mean against the first's, the paired difference with a 95% bootstrap interval over items, and
better / worse / no clear difference by whether the interval leaves out 0; under 30 items it says "too few items",
since on 6 email items the base came out "worse" than itself on a check. `report.json` and `judge.json` keep it all;
a setup whose results file is there already isn't run again.

**Publishing only what helps.** `pack-publish` holds back a package (its domain is then answered by the base
model) unless all of these hold (`judge::rejection`):
- its test perplexity is lower than the base's;
- the judge rates its answers higher on the same questions;
- its IFEval prompt-level strict score isn't clearly worse, judged per prompt against the base
  (`--ifeval`, default `runs/profiles/ifeval-360m.json`, from `score_ifeval.py --packs`; rejected below −2 paired
  standard errors);
- it isn't more than two standard errors worse on TruthfulQA MC1 (`--truthfulqa`);
- it isn't more than two standard errors worse on MMLU, on its subjects or in general (`pack-mmlu` now scores
  the general set for every package, including domains with no subjects).

A result that is missing, or older than the package, counts as a rejection. `--allow-worse` publishes it
anyway. The shipped packages passed the earlier gate (perplexity, judge, MMLU); they fail the IFEval test.

**Hedging: told to say they aren't sure, then trained to** (`runs/logs/hedge-probe.sh`, `hedge-dpo.sh`,
`hedge-test2.sh`, 2026-11-01). Asked after a question "If you aren't sure of a specific fact (a number, name, date,
law or rule), say so in a few words rather than guess, and say what to check", the live packages made 0.30 fewer
false claims an answer on 3,000 training questions (1.44 → 1.14 [−0.38, −0.22] by the fact check) but wrote less (174
→ 133 words, 8.3 → 7.3 claims) and were judged 0.12 lower [−0.15, −0.10]; their hedges were mostly "check with your
local tax authorities" or "consult your vet". Hedge pairs (the instructed reply chosen for the plain question when it
had fewer false claims, was judged no more than 0.5 lower and made no fewer true claims than one less: 455, 33–60 a
domain, 2.3 false claims fewer) twice, with the live recipe's pairs, DPO from the packages before (`runs/packs-hedge`;
held-out pairs favoured 74–79%). Every one passes the gate (IFEval 28.5–34.8%, base 29.9%), but on 991 held-out
questions against the live packages: false claims an answer 1.23 → 1.19 (−0.04 [−0.18, +0.10]), judged 7.58 → 7.53
(−0.05 [−0.09, −0.01]). On 400, −0.12 [−0.32, +0.08] had looked better. So they weren't released: the instruction's
gain was mostly saying less, and what DPO kept of it is within noise.
