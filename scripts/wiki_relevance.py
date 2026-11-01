"""Which of a domain's Wikipedia articles belong in its notes. `fetch_wiki.py search` finds articles by a domain's
questions, and some it finds are off the topic: a gardening question about watering in a dry climate found O.J.
Simpson's book, whose passages then came up as notes for typed questions sharing a few words with them. A model is
asked of each article, by its title and opening, whether it is about the domain's topic, years, news events,
elections, sports seasons and entertainment named as what isn't (`yes-no`); the ones it says no to are left out of
the domain's store. Asked instead whether an article would "help answer the everyday questions people ask", it
passed none of law's 50 hand-picked articles ("Eviction", "Security deposit").

    python3 -I scripts/wiki_relevance.py prompts runs/wiki-relevance/prompts.jsonl cooking law ...
    QUANT=q8 activation-profiler yes-no --gpu --model Qwen/Qwen3-8B --prompts runs/wiki-relevance/prompts.jsonl \\
        --out runs/wiki-relevance/checked.jsonl
    python3 -I scripts/wiki_relevance.py prompts runs/cat-relevance/prompts.jsonl cooking ... --root data/wiki-cat
    python3 -I scripts/wiki_relevance.py keep runs/wiki-relevance/checked.jsonl runs/wiki-clean
        -> runs/wiki-clean/<domain>/: the articles kept, for retrieve-build --docs
"""
import json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wiki_questions import TOPICS as _TOPICS

TOPICS = {**_TOPICS, "pets": "pets and their care"}

ASK = """Here is the start of a Wikipedia article.

Title: {title}
Start: {opening}

Is this article mainly about one of these: a year or decade, a news event or disaster, an election or political \
campaign, a sports team, season or match, a film, TV show, song or album, a celebrity or politician, or a company?"""


def prompts(out, domains, root="data/wiki"):
    rows = []
    for d in domains:
        folder = os.path.join(root, d)
        for name in sorted(os.listdir(folder)):
            text = open(os.path.join(folder, name)).read()
            title, body = (text.split("\n", 1) + [""])[:2]
            opening = " ".join(body.split())[:600]
            rows.append({"domain": d, "file": name, "root": root, "title": title.strip(),
                         "prompt": ASK.format(topic=TOPICS[d], title=title.strip(), opening=opening)})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} articles", file=sys.stderr)


def keep(checked, out):
    rows = [json.loads(l) for l in open(checked)]
    by = {}
    for r in rows:
        by.setdefault(r["domain"], []).append(r)
    for d, rs in by.items():
        dst = os.path.join(out, d)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        kept = [r for r in rs if r["yes"] < 0.5]
        for r in kept:
            shutil.copy(os.path.join(r.get("root", "data/wiki"), d, r["file"]), dst)
        dropped = sorted((r for r in rs if r["yes"] >= 0.5), key=lambda r: -r["yes"])
        print(f"{d}: kept {len(kept)} of {len(rs)}; left out e.g. " + "; ".join(r["title"] for r in dropped[:8]))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "prompts":
        # --root <folder>: articles in <folder>/<domain>/ (default data/wiki)
        root = a[a.index("--root") + 1] if "--root" in a else "data/wiki"
        a = [x for i, x in enumerate(a) if x != "--root" and (i == 0 or a[i - 1] != "--root")]
        prompts(a[0], a[1:], root)
    elif cmd == "keep":
        keep(a[0], a[1])
    else:
        sys.exit(__doc__)
