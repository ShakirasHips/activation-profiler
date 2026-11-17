"""The model as the judge of a list of expectations (2026-11-16, docs/packages.md, *A list of expectations*).

For each read program: the request's expectations (scripts/intent_list.py), numbered, with what the page did when
run (the trace, restated a claim a line as scripts/intent_beliefs.py does) and, in the second way, the program's
code; the model answers each with MET, NOT MET or CAN'T TELL. A program's score is the mean over its expectations
of 1, 0 and 0.5, fixed before the run.

    python3 -I scripts/intent_judge.py <folder> <beliefs.json> <out.json> [port] [unit]

A chat-serve must be running on the port (8792); <unit> is its systemd user unit, restarted when a request fails.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request

folder, beliefs, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
port = sys.argv[4] if len(sys.argv) > 4 else "8792"
unit = sys.argv[5] if len(sys.argv) > 5 else None
SYSTEM = (
    "You check a small web page against a list of things it must do. You are given what a tester saw when the page "
    "was opened and used{code}. For each numbered expectation answer on its own line with its number and one of: "
    "MET (what was seen{code2} shows it happens), NOT MET (what was seen shows it doesn't happen), CAN'T TELL. "
    "What was seen when the page ran counts for more than what the code seems to do: code that looks right and a "
    "page where nothing changes is NOT MET. Nothing else.")
ids = {(k["request"], k["try"]): k["id"] for k in json.load(open(f"{folder}/label/key.json"))}
rows = json.load(open(beliefs))


def up():
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            return
        except Exception:
            time.sleep(3)
    sys.exit("the server didn't come up")


def ask(system, user):
    body = json.dumps({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "temperature": 0, "seed": 1, "max_tokens": 80}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"]
        except Exception as e:
            print("  failed:", e, flush=True)
            if unit:
                subprocess.run(["systemctl", "--user", "restart", unit])
                time.sleep(5)
            up()
    return ""


def verdicts(text, n):
    got = [None] * n
    for line in text.splitlines():
        g = re.match(r"\s*(\d+)\W+(.*)", line)
        if g and 1 <= int(g.group(1)) <= n:
            w = g.group(2).upper()
            got[int(g.group(1)) - 1] = 0.0 if "NOT MET" in w else 1.0 if "MET" in w else 0.5
    return [0.5 if v is None else v for v in got]


up()
for i, r in enumerate(rows):
    numbered = "\n".join(f"{j + 1}. {e}" for j, e in enumerate(r["expectations"]))
    seen = "\n".join(r["claims"])
    code = open(f"{folder}/label/{ids[(r['request'], r['try'])]}.txt").read().split("REPLY:\n", 1)[1][:12000]
    r["judge"] = {}
    for way in ("trace", "trace+code"):
        with_code = way == "trace+code"
        system = SYSTEM.format(code=" and the page's code" if with_code else "", code2=" or the code" if with_code else "")
        user = (f"The code:\n{code}\n\n" if with_code else "") + f"What the tester saw:\n{seen}\n\nExpectations:\n{numbered}"
        text = ask(system, user)
        r["judge"][way] = {"reply": text, "verdicts": verdicts(text, len(r["expectations"]))}
    print(i, r["mark"], r["judge"]["trace"]["verdicts"], r["judge"]["trace+code"]["verdicts"], flush=True)
    json.dump(rows, open(out, "w"), indent=1)

by = {}
for r in rows:
    by.setdefault(r["request"], []).append(r)
groups = [sorted(g, key=lambda r: r["try"]) for g in by.values() if len(g) >= 2]
mean = lambda xs: sum(xs) / max(1, len(xs))
half = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
print(f"\n{len(rows)} programs; the first answer's mean mark {mean([g[0]['mark'] for g in groups]):.2f}, the best {mean([max(r['mark'] for r in g) for g in groups]):.2f}")
for way in ("trace", "trace+code"):
    s = lambda r: mean(r["judge"][way]["verdicts"])
    top = mean([max(g, key=s)["mark"] for g in groups])
    pairs = [half(s(a), s(b)) for g in groups for a in g for b in g if a["mark"] > b["mark"]]
    clear = [half(s(a), s(b)) for g in groups for a in g for b in g if a["mark"] == 2 and b["mark"] == 0]
    allp = [half(s(a), s(b)) for a in rows for b in rows if a["mark"] == 2 and b["mark"] == 0]
    v = [x for r in rows for x in r["judge"][way]["verdicts"]]
    by_mark = [[x for r in rows if r["mark"] == m for x in r["judge"][way]["verdicts"]] for m in (0, 1, 2)]
    print(f"{way}: mark of the top-scored {top:.2f}; within a request the better-marked higher {100 * mean(pairs):.0f}% of {len(pairs)}, a 2 above a 0 "
          f"{100 * mean(clear):.0f}% of {len(clear)}; across requests a 2 above a 0 (AUC) {mean(allp):.2f}\n"
          f"    verdicts met / not met / can't tell: {v.count(1.0)} / {v.count(0.0)} / {v.count(0.5)}; met by mark 0/1/2: "
          + " ".join(f"{100 * mean([x == 1.0 for x in b]):.0f}%" for b in by_mark)
          + "; not met by mark: " + " ".join(f"{100 * mean([x == 0.0 for x in b]):.0f}%" for b in by_mark)
          + f"; mean score by mark: " + " ".join(f"{mean([s(r) for r in rows if r['mark'] == m]):.2f}" for m in (0, 1, 2)))
