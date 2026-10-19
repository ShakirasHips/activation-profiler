"""Builds keyboard-style seed and held-out text from public Hugging Face datasets: text messages, tweets, Reddit
comments, casual chat and emails (all human-written), plus a little general web text for vocabulary.

Usage: python3 -I scripts/fetch_typing.py data/general_seeds.txt data/general_eval.txt data/typing_seeds.txt data/typing_eval.txt
Documents are separated by blank lines; a conversation is one document with a turn per line. Seed and eval
documents never overlap: eval comes from each dataset's own test/validation split, or from row offsets the seeds
don't use.
"""
import json, random, re, sys, time, urllib.request, urllib.parse

API = "https://datasets-server.huggingface.co/rows"
NAMES = ["Sam", "Alex", "Jordan", "Chris", "Taylor", "Emma", "Liam", "Mia", "Noah", "Olivia", "Jack", "Ava", "Ben", "Zoe"]


def rows(dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limits and timeouts: back off and retry
            print(f"  retry {dataset} @{offset}: {e}", file=sys.stderr)
            time.sleep(4 * (attempt + 1))
    return []


def total(dataset, config, split):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": 0, "length": 1})
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
        return json.load(r)["num_rows_total"]


def detok(s):
    """Undoes the spaced-out punctuation of DailyDialog and PersonaChat: "Jim , how ' s it ?" -> "Jim, how's it?"."""
    s = re.sub(r" ([,.?!;:%)])", r"\1", s)
    s = re.sub(r"([($]) ", r"\1", s)
    s = re.sub(r" ?' ?(s|t|re|ve|m|ll|d)\b", r"'\1", s)
    s = re.sub(r" n't\b", "n't", s)
    s = s.replace(" ’ ", "’").replace("’ ", "’")
    return re.sub(r"\s+", " ", s).strip()


def clean(s):
    s = s.replace("`", "'").replace("\r", "")
    s = re.sub(r"https?://\S+|www\.\S+", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def sms(r):
    return clean(r["sms"]) if r["label"] == 0 else None


def tweet(r):
    t = clean(re.sub(r"@\w+", "", r["text"]))
    return t if len(t) > 15 else None


def reddit(r, rng):
    t = clean(r["text"]).replace("[NAME]", rng.choice(NAMES)).replace("[RELIGION]", "church")
    return t if len(t) > 15 else None


def dailydialog(r):
    return "\n".join(detok(u) for u in r["utterances"])


def persona(r):
    u = r["utterances"][-1]
    return "\n".join(detok(x) for x in u["history"] + [u["candidates"][-1]])


def bst(r):
    turns = list(r["previous_utterance"])
    for a, b in zip(r["free_messages"], r["guided_messages"]):
        turns += [a, b]
    return "\n".join(clean(t) for t in turns)


def empathetic(r):
    return "\n".join(clean(c["content"]) for c in r["conversations"])


def email(r):
    t = clean(re.sub(r"\n{2,}", "\n", r["email_body"]))
    if len(t) > 1500:
        t = t[: t.rfind("\n", 0, 1500)].strip() or t[:1500]
    return t if len(t) > 40 else None


def sample(ds, cfg, split, pages, used, rng, convert):
    """`pages` pages of 100 rows at random offsets not overlapping any in `used` (all of them if fewer)."""
    n = total(ds, cfg, split)
    offsets = [o for o in range(0, n, 100) if o not in used]
    rng.shuffle(offsets)
    docs = []
    for off in sorted(offsets[:pages]):
        used.add(off)
        docs.extend(d for d in (convert(r) for r in rows(ds, cfg, split, off)) if d)
    print(f"  {ds} {split}: {len(docs)} docs from {min(pages, len(offsets))} pages", file=sys.stderr)
    return docs


def main():
    general_seeds, general_eval, out_seeds, out_eval = sys.argv[1:5]
    rng = random.Random(20261019)
    rd = lambda r: reddit(r, rng)
    # (dataset, config, seed split, seed pages, eval split or None for unused offsets of the seed split, eval pages, convert)
    sources = [
        ("ucirvine/sms_spam", "plain_text", "train", 50, None, 4, sms),
        ("mteb/tweet_sentiment_extraction", "default", "train", 100, "test", 4, tweet),
        ("google-research-datasets/go_emotions", "simplified", "train", 120, "test", 4, rd),
        ("roskoN/dailydialog", "full", "train", 40, "test", 1, dailydialog),
        ("AlekseyKorshuk/persona-chat", "default", "train", 25, "validation", 1, persona),
        ("ParlAI/blended_skill_talk", "default", "train", 25, "test", 1, bst),
        ("Estwld/empathetic_dialogues_llm", "default", "train", 25, "test", 1, empathetic),
        ("Yale-LILY/aeslc", "default", "train", 25, "test", 1, email),
    ]
    seeds, ev = [], []
    for ds, cfg, split, pages, ev_split, ev_pages, convert in sources:
        used = set()
        s = sample(ds, cfg, split, pages, used, rng, convert)
        e = sample(ds, cfg, ev_split or split, ev_pages, used if ev_split is None else set(), rng, convert)
        rng.shuffle(e)
        # Keep each source's share of the held-out text modest.
        seeds += s
        ev += e[:60] if len(e[0]) > 300 else e[:250]

    # A little general text, so everyday vocabulary beyond chat stays covered.
    gen = [d for d in open(general_seeds).read().split("\n\n") if d.strip()]
    rng.shuffle(gen)
    seeds += gen[:1200]
    gev = [d for d in open(general_eval).read().split("\n\n") if d.strip()]
    rng.shuffle(gev)
    ev += gev[:10]

    ev_set = set(ev)
    seeds = [s for s in seeds if s not in ev_set]
    rng.shuffle(seeds)
    rng.shuffle(ev)
    for path, docs in [(out_seeds, seeds), (out_eval, ev)]:
        with open(path, "w") as f:
            f.write("\n\n".join(d.replace("\n\n", "\n") for d in docs) + "\n")
        print(f"{path}: {len(docs)} docs, {sum(map(len, docs)) / 1e6:.2f} MB", file=sys.stderr)


main()
