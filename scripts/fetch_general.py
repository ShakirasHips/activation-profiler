"""Builds general-English seed and held-out text from public Hugging Face datasets (web, Wikipedia, chat).

Usage: python3 -I scripts/fetch_general.py data/general_seeds.txt data/general_eval.txt
Seed and eval documents never overlap: they come from disjoint row offsets (and the chat set's own splits).
"""
import json, random, re, sys, time, urllib.request, urllib.parse

API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limits and timeouts: back off and retry
            print(f"  retry {dataset} @{offset}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    return []


def clean(text, cap):
    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r", ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > cap:  # cut at a paragraph (or sentence) boundary
        cut = text.rfind("\n\n", 0, cap)
        if cut < cap // 2:
            cut = text.rfind(". ", 0, cap) + 1
        text = text[: max(cut, cap // 2)].strip()
    return text


def letters_ok(text):
    """Mostly prose: enough letters, not a list of links or numbers."""
    if len(text) < 300:
        return False
    alpha = sum(c.isalpha() for c in text)
    return alpha / len(text) > 0.7 and text.count("http") < 3


def sample(dataset, config, split, total, pages, used, rng, convert):
    """`pages` pages of 100 rows at random offsets that don't overlap any in `used`."""
    docs = []
    while pages > 0:
        off = rng.randrange(0, max(1, total - 100))
        if any(abs(off - u) < 100 for u in used):
            continue
        used.add(off)
        docs.extend(d for d in (convert(r) for r in rows(dataset, config, split, off)) if d)
        pages -= 1
        print(f"  {dataset}: {len(docs)} docs", file=sys.stderr)
    return docs


def web(r):
    if float(r.get("language_score", 0)) < 0.9:
        return None
    t = clean(r["text"], 2500)
    return t if letters_ok(t) else None


def wiki(r):
    t = clean(r["text"], 2000)
    return t if letters_ok(t) else None


def chat(r):
    msgs = r["messages"]
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    return "\n\n".join(m["content"].strip() for m in msgs)


def main():
    out_seeds, out_eval = sys.argv[1], sys.argv[2]
    rng = random.Random(20261018)
    web_used, wiki_used = set(), set()
    fw = ("HuggingFaceFW/fineweb", "sample-10BT", "train", 14_868_862)
    wk = ("wikimedia/wikipedia", "20231101.en", "train", 6_407_814)
    cv = "HuggingFaceTB/everyday-conversations-llama3.1-2k"

    print("eval", file=sys.stderr)
    ev = sample(*fw, 3, web_used, rng, web)[:45] + sample(*wk, 2, wiki_used, rng, wiki)[:25]
    ev += [chat(r) for o in range(0, 200, 100) for r in rows(cv, "default", "test_sft", o)][:25]

    print("seeds", file=sys.stderr)
    seeds = sample(*fw, 60, web_used, rng, web) + sample(*wk, 25, wiki_used, rng, wiki)
    seeds += [chat(r) for o in range(0, 2300, 100) for r in rows(cv, "default", "train_sft", o)]

    # No document in both, even if the same page appears at two offsets.
    ev_set = set(ev)
    seeds = [s for s in seeds if s not in ev_set]
    rng.shuffle(seeds)
    rng.shuffle(ev)
    for path, docs in [(out_seeds, seeds), (out_eval, ev)]:
        with open(path, "w") as f:
            f.write("\n\n".join(docs) + "\n")
        print(f"{path}: {len(docs)} docs, {sum(map(len, docs)) / 1e6:.2f} MB", file=sys.stderr)


main()
