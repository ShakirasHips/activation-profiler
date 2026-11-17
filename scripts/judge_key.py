"""The judge's wording against the readers' key (2026-11-16, docs/packages.md, *A reader's key*): for each wording,
the 4B says of every expectation of the 145 read programs whether the restated trace shows it met, not met, or
doesn't say, and its verdicts are counted against the key (runs/build/jepa2/answer-key.json).

    python3 -I scripts/judge_key.py <beliefs.json> <answer-key.json> <out.json> [port]

Wordings: "now" (front-end/code/world.js's JUDGE_SYSTEM), "strict" (not met only on a line about the same thing
that shows it failing, with an example), "quote" (the line seen that is about it is quoted first, or NONE, and NONE
is always can't tell).
"""
import json
import re
import sys
import urllib.request
from collections import Counter

beliefs, keyfile, out = sys.argv[1], sys.argv[2], sys.argv[3]
port = sys.argv[4] if len(sys.argv) > 4 else "8792"
NOW = ("You check a small web page against a list of things it must do. You are given what a tester saw when the page was opened and used. For each numbered "
       "expectation answer on its own line with its number and one of: MET (what was seen shows it happens), NOT MET (what was seen shows it doesn't happen), "
       "CAN'T TELL. Nothing else.")
STRICT = ("You check a small web page against a list of things it must do. You are given what a tester saw when the page was opened and used; the tester can't "
          "see what a drawing is of, only that it changes or moves. For each numbered expectation answer on its own line with its number and one of:\n"
          "MET: a line of what was seen shows it happening.\n"
          "NOT MET: a line of what was seen is about the same thing and shows it failing (the expectation says pressing a button changes something, and what was "
          "seen says pressing that button changes nothing; it needs a button and the page has no buttons).\n"
          "CAN'T TELL: nothing seen is about it. Most expectations about what something looks like are CAN'T TELL.\n"
          "Nothing else.\n\nExample.\nWhat the tester saw:\nThe page shows the words \"0 Add\".\nThe page has these buttons: Add.\nWhen the Add button is pressed, nothing changes.\n\n"
          "Expectations:\n1. The page shows a number.\n2. Pressing the button adds one to the number.\n3. The number turns red above ten.\n\n1. MET\n2. NOT MET\n3. CAN'T TELL")
QUOTE = ("You check a small web page against a list of things it must do. You are given what a tester saw when the page was opened and used; the tester can't "
         "see what a drawing is of, only that it changes or moves. For each numbered expectation write one line: its number, then the one line of what was seen "
         "that is about it, copied in quotes (or NONE if no line is about it), then an arrow and MET (that line shows it happening) or NOT MET (that line shows it "
         "failing). After NONE write CAN'T TELL. Nothing else.\n\nExample.\nWhat the tester saw:\nThe page shows the words \"0 Add\".\nThe page has these buttons: Add.\n"
         "When the Add button is pressed, nothing changes.\n\nExpectations:\n1. The page shows a number.\n2. Pressing the button adds one to the number.\n3. The number turns "
         "red above ten.\n\n1. \"The page shows the words \"0 Add\".\" -> MET\n2. \"When the Add button is pressed, nothing changes.\" -> NOT MET\n3. NONE -> CAN'T TELL")
WAYS = {"now": (NOW, 20), "strict": (STRICT, 20), "quote": (QUOTE, 70)}
rows = json.load(open(beliefs))
key = {(r["request"], r["try"]): [x["verdict"] for x in r["labels"]] for r in json.load(open(keyfile))}


def ask(system, user, n):
    body = json.dumps({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0, "seed": 1, "max_tokens": n}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"]


def verdicts(text, n):
    got = ["cant tell"] * n
    for line in text.splitlines():
        g = re.match(r"\s*(\d+)\W+(.*)", line)
        if g and 1 <= int(g.group(1)) <= n:
            w = g.group(2).upper()
            tail = w.rsplit("->", 1)[-1]
            got[int(g.group(1)) - 1] = "cant tell" if re.match(r"\s*NONE\b", w) else "not met" if "NOT MET" in tail else "met" if re.search(r"\bMET\b", tail) else "cant tell"
    return got


res = {}
for way, (system, per) in WAYS.items():
    conf, res[way] = Counter(), []
    for r in rows:
        user = "What the tester saw:\n" + "\n".join(r["claims"]) + "\n\nExpectations:\n" + "\n".join(f"{j + 1}. {e}" for j, e in enumerate(r["expectations"]))
        text = ask(system, user, per * len(r["expectations"]))
        v = verdicts(text, len(r["expectations"]))
        res[way].append({"request": r["request"], "try": r["try"], "reply": text, "verdicts": v})
        for a, j in zip(key[(r["request"], r["try"])], v):
            conf[(a, j)] += 1
    json.dump(res, open(out, "w"), indent=1)
    n = sum(conf.values())
    said_not = sum(v for (a, j), v in conf.items() if j == "not met")
    print(f"{way}: agrees with the key on {100 * sum(v for (a, j), v in conf.items() if a == j) / n:.0f}% of {n}; of its {said_not} NOT METs {conf[('not met', 'not met')]} are the key's "
          f"({conf[('cant tell', 'not met')]} the key can't tell, {conf[('met', 'not met')]} the key calls met); it finds {conf[('not met', 'not met')]} of the key's "
          f"{sum(v for (a, j), v in conf.items() if a == 'not met')} not mets; met when the key says met {conf[('met', 'met')]} of {sum(v for (a, j), v in conf.items() if a == 'met')}, "
          f"met when it can't tell {conf[('cant tell', 'met')]}", flush=True)
