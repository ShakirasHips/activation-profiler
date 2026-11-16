"""Two small tables for a night's runs (2026-11-15, runs/logs/night-1115.sh).

    python3 -I scripts/retry_table.py <prefix>
        Retry and check (docs/packages.md): <prefix>-first.jsonl and <prefix>-more.jsonl are pack-answer's answers to
        the same requests (one at the chat's temperature for code, then several more), and the -why.jsonl beside each
        is web_behave.mjs probe's result a row (PROBE_WHY). Prints how many requests have a working program within
        1, 2, 3, ... tries, taken in order, and why the first tries fail.

    python3 -I scripts/retry_table.py judged <before.jsonl> <after.jsonl> [<before> <after> ...]
        Judged answer files in pairs: each topic's mean score before and after on the questions both answered, with a
        95% bootstrap interval of the change, and the median words of an answer.
"""
import collections
import json
import random
import sys


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def tries(prefix):
    order, got = [], collections.defaultdict(list)
    whys = collections.Counter()
    for part in ("first", "more"):
        answers, why = rows(f"{prefix}-{part}.jsonl"), rows(f"{prefix}-{part}-why.jsonl")
        assert len(answers) == len(why), f"{part}: {len(answers)} answers, {len(why)} results"
        for a, w in zip(answers, why):
            q = a["question"]
            if q not in got:
                order.append(q)
            got[q].append(bool(w["works"]))
            if part == "first":
                whys["works" if w["works"] else str(w["why"]).split(":")[0]] += 1
    most = max(len(v) for v in got.values())
    print(f"{len(order)} requests, up to {most} tries each")
    for k in range(1, most + 1):
        print(f"  a working program within {k} {'try' if k == 1 else 'tries'}: {sum(any(got[q][:k]) for q in order)}")
    later = [w for q in order for w in got[q][1:]]
    if later:
        print(f"  one later try alone works {sum(later)} of {len(later)} times ({100 * sum(later) / len(later):.0f}%)")
    print("  the first tries:", ", ".join(f"{n} {w}" for w, n in whys.most_common()))


def judged(files):
    for before, after in zip(files[::2], files[1::2]):
        def load(path):
            return {(r["domain"], r["question"]): r for r in rows(path) if r.get("score") is not None}
        a, b = load(before), load(after)
        print(f"{before} -> {after}")
        topics = sorted({k[0] for k in a if k in b})
        for topic in topics + [None]:
            keys = [k for k in a if k in b and (topic is None or k[0] == topic)]
            if not keys:
                continue
            d = [b[k]["score"] - a[k]["score"] for k in keys]
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
            mean = sum(a[k]["score"] for k in keys) / len(keys)
            words = lambda s: sorted(len(s[k]["answer"].split()) for k in keys)[len(keys) // 2]
            print(f"  {topic or 'all':10} {mean:.2f} -> {mean + sum(d) / len(d):.2f}  {sum(d) / len(d):+.2f} [{bs[100]:+.2f}, {bs[3899]:+.2f}]"
                  f"  words {words(a)} -> {words(b)}  ({len(keys)})")


if __name__ == "__main__":
    if sys.argv[1] == "judged":
        judged([f for f in sys.argv[2:]])
    else:
        tries(sys.argv[1])
