"""Requests with programs that work and programs that fail, for pack-train --jepa-pairs (2026-11-10, docs/packages.md,
the joint-embedding term as a contrast). Each source is every conversation ({messages}) and the ones the behaviour
probe kept (scripts/web_behave.mjs probe); a request is written when the sources give it both kinds.

    python3 -I scripts/jepa_pairs.py <out.jsonl> <all.jsonl>:<kept.jsonl> ...
"""
import json
import random
import sys


def rows(path):
    out = []
    for line in open(path):
        if line.strip():
            m = json.loads(line)["messages"]
            out.append(([x for x in m if x["role"] == "user"][-1]["content"].strip(), [x for x in m if x["role"] == "assistant"][-1]["content"]))
    return out


def main():
    by = {}
    for arg in sys.argv[2:]:
        every, kept = arg.split(":")
        good = set(rows(kept))
        for q, a in rows(every):
            side = by.setdefault(q, {"good": [], "bad": []})["good" if (q, a) in good else "bad"]
            if a.strip() and a not in side:
                side.append(a)
    both = [{"question": q, **v} for q, v in by.items() if v["good"] and v["bad"]]
    random.Random(29).shuffle(both)
    with open(sys.argv[1], "w") as f:
        for r in both:
            f.write(json.dumps(r) + "\n")
    print(f"{len(by)} requests, {len(both)} with a program that works and one that fails ({sum(len(r['good']) for r in both)} working, {sum(len(r['bad']) for r in both)} failing)")


main()
