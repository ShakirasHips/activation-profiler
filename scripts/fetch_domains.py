"""Builds chat-format training and held-out conversations for domain packages, from public Hugging Face datasets.

Usage: python3 -I scripts/fetch_domains.py data/domains [conversations per domain, default 12000] [domains...]

With domains named (e.g. `law`), only those are fetched again; mixed/eval.jsonl takes the others' held-out
conversations from the files already there.

Writes <out>/<domain>/train.jsonl and eval.jsonl, one {"messages": [{"role", "content"}, ...]} per line:
  law       Reddit legal-advice questions with an answer (ibunescu/qa_legal_dataset_train). A row's answer is
            several comments joined with "Answer #N:"; the first that is substantial, isn't about Reddit, doesn't
            swear and isn't a question back is kept, with Reddit's markup taken out (`reddit_answer`)
  finance   personal-finance and investing questions from StackExchange (FinGPT/fingpt-fiqa_qa)
  chitchat  everyday two-person dialogues, turns alternating user/assistant (allenai/soda)
  cooking, travel, gardening, diy, fitness, pets, cars (StackExchange's mechanics site), parenting
            StackExchange questions with their best-voted answer
            (flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl), without links and
            without answers that point at a picture, a link or another answer
  general   everyday requests of every kind but maths and code, with Llama-3.1-405B-Instruct's answer, first
            exchange only, at most 2,000 characters (HuggingFaceTB/smoltalk's smol-magpie-ultra): for training a
            base model on the domains without it forgetting everything else
and <out>/mixed/eval.jsonl: held-out law questions about money and finance questions about the law, for
testing packages used together. Train and eval rows come from disjoint row ranges.
"""
import html, json, os, random, re, sys, time, urllib.parse, urllib.request

API = "https://datasets-server.huggingface.co/rows"
EVAL = 400


def rows(dataset, split, offset, length=100):
    dataset, _, config = dataset.partition(":")
    q = urllib.parse.urlencode({"dataset": dataset, "config": config or "default", "split": split, "offset": offset, "length": length})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limits and timeouts: back off and retry
            print(f"  retry {dataset} @{offset}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    return []


def clean(text, cap=3000):
    text = html.unescape(text or "").replace("\r", "").strip()
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > cap:
        cut = text.rfind("\n\n", 0, cap)
        if cut < cap // 2:
            cut = text.rfind(". ", 0, cap) + 1
        text = text[: max(cut, cap // 2)].strip()
    return text


COMMENTS = re.compile(r"\s*Answer #\d+:\s*")
META = re.compile(r"(?i)\breddit\b|subreddit|\bupvot|\bdownvot|\bthis (thread|sub|post)\b|\bmods?\b|moderator|I am a bot"
                  r"|\[deleted\]|\[removed\]|\bOP\b|\bOP's\b|\bcross-?post|\bx-?post")
SWEARING = re.compile(r"(?i)\b(fuck\w*|shit\w*|bullshit|dickhead|asshole|bitch\w*|cunt|jfc|wtf|goddamn\w*|damn|crap)\b")


def reddit_markup(t):
    """Text without Reddit's markup: quoted lines, links (their text kept), user and subreddit names, edits,
    "I am not a lawyer" openers and emphasis."""
    t = html.unescape(t).replace("\u200b", "")
    t = re.sub(r"(?m)^\s*>.*\n?", "", t)
    t = re.sub(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))*\)", r"\1", t)
    t = re.sub(r"<?https?://\S+>?|\bwww\.\S+", "", t)
    t = re.sub(r"(?<![\w/])/?[ur]/[A-Za-z0-9_-]+", "", t)
    t = re.sub(r"(?i)\(\s*edit\b[^)]*\)", "", t)
    t = re.sub(r"(?ims)^\s*\**(stealth |ninja )?(edit|update|eta)\b[^:\n]{0,20}[:\-].*", "", t)
    t = re.sub(r"(?i)^\s*\(?(IANAL|IANL|INAL|NAL|I am not a lawyer|I'm not a lawyer|not a lawyer)\b[^.!\n]*[.!,]?\s*", "", t)
    t = re.sub(r"\*\*?([^*\n]+)\*\*?", r"\1", t)
    t = re.sub(r"(?m)^\s*#+\s*", "", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    return t.strip()


def reddit_answer(raw):
    for c in COMMENTS.split(raw or ""):
        c = clean(reddit_markup(c))
        if len(c) < 250 or META.search(c) or SWEARING.search(c):
            continue
        if c.endswith("?") and c.count("?") >= max(1, c.count(".")):  # a question back, not an answer
            continue
        return c
    return None


def law(r):
    q = clean(reddit_markup(f"{r['Title'].strip()}\n\n{r['Question']}"))
    a = reddit_answer(r["Answer"])
    if a is None or len(q) < 80:
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def finance(r):
    q, a = clean(r["input"]), clean(r["output"])
    if len(a) < 200 or len(q) < 15:
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def chitchat(r):
    turns = [clean(t, 600) for t in r["dialogue"]]
    if len(turns) < 4 or any(not t for t in turns):
        return None
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


# Answers that only make sense next to something the reader can't see.
POINTS_AWAY = re.compile(r"(?i)\b(see|in|from|this|that|the|your|above|attached) (picture|photo|image|pic|link|video|screenshot)s?\b"
                         r"|\b(link|answer|comment|question) (above|below)\b|\b(other|accepted|previous|top) answers?\b|\bthe op\b|\bedit\b\s*:")


def stackexchange(r):
    q = clean(re.sub(r"<?https?://\S+>?|\bwww\.\S+", "", r["title_body"]))
    a = re.sub(r"<?https?://\S+>?|\bwww\.\S+", "", r["upvoted_answer"])
    a = clean(re.sub(r"(?im)^\s*(some )?(links?|sources?|references?)\s*:?\s*$", "", a))
    if len(q) < 40 or len(a) < 200 or POINTS_AWAY.search(a):
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


# What a small model can answer well: no maths, code or data analysis, and nothing rated below good.
GENERAL_SKIP = {"math", "coding", "data-analysis"}


def general(r):
    m = r["messages"]
    if r.get("quality") not in ("good", "excellent") or r.get("category") in GENERAL_SKIP or len(m) < 2:
        return None
    q, a = clean(m[0]["content"], 1500), clean(m[1]["content"], 2000)
    if m[0]["role"] != "user" or len(q) < 15 or len(a) < 100 or len(m[1]["content"]) > 2000:
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


SE = "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl"
SITES = {"cooking": ("cooking", 22641), "travel": ("travel", 36533), "gardening": ("gardening", 13246), "diy": ("diy", 52896),
         "fitness": ("fitness", 8297), "pets": ("pets", 6156), "cars": ("mechanics", 18613), "parenting": ("parenting", 5998)}

DOMAINS = {
    "law": ("ibunescu/qa_legal_dataset_train", "train", 97539, law),
    "finance": ("FinGPT/fingpt-fiqa_qa", "train", 17110, finance),
    "chitchat": ("allenai/soda", "train", 1191582, chitchat),
    **{name: (f"{SE}:{site}", "train", total, stackexchange) for name, (site, total) in SITES.items()},
    "general": ("HuggingFaceTB/smoltalk:smol-magpie-ultra", "train", 409537, general),
}
MONEY = re.compile(r"\b(tax|taxes|debt|loan|mortgage|credit|bank|invest\w*|stock|bankrupt\w*|income|salary|401k|IRS)\b", re.I)
LEGAL = re.compile(r"\b(law|legal|lawyer|attorney|court|sue|lawsuit|contract|illegal|liabl\w*|regulat\w*)\b", re.I)


def main():
    out = sys.argv[1]
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    only = set(sys.argv[3:]) or set(DOMAINS)
    rng = random.Random(7)
    held = {}
    for name, (dataset, split, total, make) in DOMAINS.items():
        if name not in only:
            # Shuffle as a fetch would, so the domains fetched after it get the same rows as in a full run.
            eval_from = total - total // 10
            for lo, hi in ((eval_from, total), (0, eval_from)):
                rng.shuffle(list(range(lo, hi - 100, 100)))
            with open(f"{out}/{name}/eval.jsonl") as f:
                held[name] = [json.loads(l)["messages"] for l in f if l.strip()]
            continue
        # Eval rows from the end of the dataset, training rows from blocks spread over the rest.
        eval_from = total - total // 10
        conv = {"train": [], "eval": []}
        for part, lo, hi, n in (("eval", eval_from, total, EVAL), ("train", 0, eval_from, want)):
            starts = list(range(lo, hi - 100, 100))
            rng.shuffle(starts)
            for s in starts:
                if len(conv[part]) >= n:
                    break
                conv[part] += [m for m in map(make, rows(dataset, split, s)) if m]
                print(f"{name} {part}: {len(conv[part])}/{n}", end="\r", file=sys.stderr)
            conv[part] = conv[part][:n]
            print(file=sys.stderr)
        os.makedirs(f"{out}/{name}", exist_ok=True)
        for part, items in conv.items():
            with open(f"{out}/{name}/{part}.jsonl", "w") as f:
                for m in items:
                    f.write(json.dumps({"messages": m}) + "\n")
        held[name] = conv["eval"]
        print(f"{name}: {len(conv['train'])} train, {len(conv['eval'])} eval", file=sys.stderr)
    mixed = [m for m in held["law"] if MONEY.search(m[0]["content"])] + [m for m in held["finance"] if LEGAL.search(m[0]["content"])]
    os.makedirs(f"{out}/mixed", exist_ok=True)
    with open(f"{out}/mixed/eval.jsonl", "w") as f:
        for m in mixed:
            f.write(json.dumps({"messages": m}) + "\n")
    print(f"mixed: {len(mixed)} eval", file=sys.stderr)


main()
