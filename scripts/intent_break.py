"""Working programs broken on purpose: the same request, a world that no longer matches it (2026-11-16, docs/packages.md,
*An intention and what was made*). Each working program gets up to `per` copies with one thing changed in its script:
a handler that does nothing, a timer or animation frame never asked for, a sign flipped, a comparison turned round,
a number made ten times bigger. scripts/web_trace.mjs then says what each does; one whose trace is the original's
is no use and is dropped by intent_match.py.

    python3 -I scripts/intent_break.py <all.jsonl> <kept.jsonl> <out.jsonl> [per]
"""
import json
import random
import re
import sys


def pair(r):
    m = r["messages"]
    return [x for x in m if x["role"] == "user"][-1]["content"], [x for x in m if x["role"] == "assistant"][-1]["content"]


BREAKS = {
    "a handler that does nothing": (r"addEventListener\(\s*(['\"]\w+['\"])\s*,", r"addEventListener(\1 + 'x',"),
    "no animation frame": (r"requestAnimationFrame\(\s*\w+\s*\)", "0"),
    "no timer": (r"set(Interval|Timeout)\(", r"(()=>0)("),
    "a sign flipped": (r"(\w)\s*\+=\s*", r"\1 -= "),
    "a sign flipped the other way": (r"(\w)\s*-=\s*", r"\1 += "),
    "a comparison turned round": (r"(\w)\s*<\s*(\w)", r"\1 > \2"),
    "a comparison turned round the other way": (r"(\w)\s*>\s*(\w)", r"\1 < \2"),
    "a number ten times bigger": (r"(?<![\w.#])([1-9]\d?)(?![\w.%])", lambda m: str(int(m.group(1)) * 10)),
    "true for false": (r"\bfalse\b", "true"),
}


def broken(reply, rng, per):
    m = re.search(r"(<script\b[^>]*>)(.*?)(</script>)", reply, re.S)
    if not m:
        return []
    script, out = m.group(2), []
    kinds = list(BREAKS)
    rng.shuffle(kinds)
    for kind in kinds:
        pat, rep = BREAKS[kind]
        spots = list(re.finditer(pat, script))
        if not spots:
            continue
        s = rng.choice(spots)
        new = script[:s.start()] + re.sub(pat, rep, s.group(0), count=1) + script[s.end():]
        if new != script:
            out.append((kind, reply[:m.start(2)] + new + reply[m.end(2):]))
        if len(out) == per:
            break
    return out


def main():
    every, kept, out = sys.argv[1], sys.argv[2], sys.argv[3]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    good = {pair(json.loads(l)) for l in open(kept) if l.strip()}
    rng = random.Random(0)
    n = 0
    with open(out, "w") as f:
        for l in open(every):
            q, a = pair(json.loads(l))
            if (q, a) not in good:
                continue
            for kind, b in broken(a, rng, per):
                f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": b}], "broken": kind}) + "\n")
                n += 1
    print(f"{n} broken programs from {len(good)} working ones")


main()
