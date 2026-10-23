# Help search in the browser

Ask a question in your own words and get the FAQ entry that answers it, entirely in the page (4.7 MB in all). A
question is matched by meaning, not keywords, with a static embedding model
([potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), MIT): a sentence's vector is the mean of its
tokens' vectors, so there is no network to run, only a tokenizer and a table lookup (under 1 ms a question).
Nothing is generated, so every answer is the FAQ's own text. If no entry scores well enough, the page says so
and shows the closest topics.

| File | What it is |
|---|---|
| `index.html`, `app.js` | The page. `?q=...` in the address asks a question. |
| `faq.js` | Tokenizer (BERT WordPiece, matching Hugging Face's exactly), embedding and search. Browser and Node. |
| `model.bin` | potion-base-8M packed at 4 bits (groups of 64 with f16 scales) with its vocabulary: 4.24 MB. |
| `words.txt`, `build-words.mjs` | 33,985 more real words for the spelling corrector to leave alone (320 KB), and the script that picks them from `data/real_train.txt`. |
| `help.json` | The FAQ: `[{id, q, a, section, group, audience, alt?}]`. Answers use `**bold**`, `` `code` `` and `- ` lists. |
| `extract-help.mjs` | Builds `help.json` from the help centre's JavaScript bundle (`data/faq`). |
| `pack-model.mjs` | Packs a Model2Vec model folder into `model.bin`. |
| `bundle.mjs` | Writes `help-search.html`: the whole page in one file (6.1 MB) that opens by double-clicking, to send as an attachment. Re-run it after changing `help.json`. |
| `eval.mjs`, `help-eval.json` | Accuracy on test questions written in users' words. Not needed to serve the page. |

## Use

```sh
node faq/extract-help.mjs data/faq faq/help.json      # optional 3rd argument: settings JSON (see the file)
python3 -m http.server -d faq 8000                     # then open http://localhost:8000
node faq/eval.mjs faq/help.json faq/help-eval.json faq/model.bin --mix 0.5 --typos 2
```

The help bundle's bodies depend on the client's settings (enabled features, funding method, wording such as
"shopper"), so `extract-help.mjs` renders them with one set of settings, which you can change. To fix a question
that finds the wrong entry, add the way people ask it to that entry's `alt` list.

## How well it works

On 167 test questions about the 298 help topics, plus 10 off-topic ones (`help-eval.json`):

| Model | Size | Top-1 | Top-3 |
|---|---|---|---|
| potion-base-2M (f32) | 7.8 MB | 69.5% | 85.0% |
| potion-base-4M (f32) | 15.3 MB | 75.4% | 91.0% |
| potion-retrieval-32M (f32) | 129.7 MB | 76.0% | 89.2% |
| potion-base-8M (f32) | 30.5 MB | 82.0% | 92.8% |
| potion-base-8M, 128 dims at int8 | 4.06 MB | 75.4% | 90.4% |
| **potion-base-8M, 4-bit (shipped)** | **4.24 MB** | **81.4%** | **92.2%** |

Each entry scores by half its question (with the section name, since 34 topics are called "What does this screen
show?") and half its question and answer together; either alone did worse (79.0% and 63.5% top-1 for 8M). Every
off-topic question scored at most 0.36. The page treats under 0.4 as no answer, to leave a margin, which turns
away 4 of the 167 answerable ones (they still appear among the closest topics it lists). Misses are mostly words the model can't relate, such as "amex" for credit card types or "bank
transfer" for direct deposit. The test questions were written for this, with the topics in view, and the mix and
cut-off were chosen on the same set, so expect real questions to do somewhat worse.

## Spelling

A misspelt word breaks into word pieces that mean something else ("reprots" is `rep ##rot ##s`), so `faq.js`
corrects the question before embedding it, and the page shows what it searched for. A word is left alone if it is
short (under 4 letters), the FAQ uses it, the model has a token for it, or it is in `words.txt`. Otherwise it
becomes the closest such word by letters dropped, added, changed or swapped: one edit for words of 4–5 letters,
two for longer ones, but two only to the FAQ's own words, ties going to the same first letter, then the word the
FAQ uses most. `words.txt` holds the 60,000 commonest words of `data/real_train.txt` that the model has no token
for, minus rare ones a letter away from a word at least 30 times commoner ("recieve", "seperate"), so common
misspellings are still fixed. Its words are never corrected to, since rare words make poor guesses.

`eval.mjs --typos n` mistypes n words of 4+ letters in every test question (a letter dropped, doubled, swapped, or
replaced by or added beside a neighbouring key), the same way each run:

| Questions | Top-1 | Top-3 | Top-1, corrected | Top-3, corrected |
|---|---|---|---|---|
| as written | 81.4% | 92.2% | 81.4% | 92.2% |
| 1 typo each | 64.1% | 79.6% | 79.6% | 90.4% |
| 2 typos each | 46.7% | 64.7% | 79.0% | 89.8% |

Correcting takes 3–7 ms a question. Of the correctly spelt test questions, only one changes ("reassign" becomes
"assign", and still finds its topic). Real typos aren't always this simple (sounding a word out, "cancle"), but
the ones tried by hand were fixed too.
