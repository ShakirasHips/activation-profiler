"""An expectation's prediction of what would be seen, per expectation (2026-11-16, docs/packages.md, *A predictor
from each expectation*): the data. Every program of the single-vector experiment (the teacher's training programs,
an earlier package's answers to the same requests, the programs broken on purpose) has its richer trace restated a
claim a line, the distinct sentences numbered, and the training requests that have both a program that works and a
wrong one listed for the model to write as expectations.

    python3 -I scripts/jepa_data.py <intent folder> <out folder> [requests]

Writes programs.json ([{request, works, kind, claims: [sentence ids]}], the training requests' programs),
eval.json (the read programs of scripts/intent_beliefs.py's beliefs.json: request, try, mark, expectations and
claims as sentence ids), sentences.json and requests.json (the requests to list, at most [requests], 1500).
"""
import json
import random
import re
import sys

src, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
most = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
WHEN = [(r"^Left alone$", "When the page is left alone"), (r"^Clicked in the middle$", "When the page is clicked in the middle"),
        (r"^Clicked top left$", "When the page is clicked at the top left"), (r"^Arrow (\w+) held$", r"When the \1 arrow key is held"),
        (r"^Space held$", "When the space bar is held"), (r"^Dragged across$", "When the mouse is dragged across the page"),
        (r"^The (.+) button pressed$", r"When the \1 button is pressed"), (r"^(\".*\") typed and Enter$", r"When \1 is typed and Enter is pressed")]


def claims(trace):
    """As scripts/intent_beliefs.py's."""
    lines = trace.split("\n")
    res = []
    g = re.search(r'Shows: (no words|"(.*?)")\. Buttons: (.*?)\. Fields: (.*?)\. (No canvas|A canvas[^.]*)\.', lines[0])
    if g:
        res.append("The page shows no words." if g.group(1) == "no words" else f'The page shows the words "{g.group(2)}".')
        res.append("The page has no buttons." if g.group(3) == "none" else f"The page has these buttons: {g.group(3)}.")
        res.append("The page has no fields to type in." if g.group(4) == "none" else f"The page has these fields to type in: {g.group(4)}.")
        c = g.group(5)
        res.append("The page has no canvas." if c == "No canvas" else "The page has a canvas with nothing drawn on it." if "blank" in c
                   else "The page has a canvas with something drawn on it.")
    for line in lines[1:]:
        if line.startswith("No errors") or ": " not in line:
            if "error" in line.lower() and not line.startswith("No errors"):
                res.append("The page reports an error.")
            continue
        when, what = line.split(": ", 1)
        for pat, rep in WHEN:
            if re.match(pat, when):
                when = re.sub(pat, rep, when)
                break
        else:
            when = "When " + when[0].lower() + when[1:]
        what = re.sub(r" \([^)]*\)", "", what).rstrip(".")
        what = what.replace("it keeps changing: ", "").replace(", and it goes on changing", "; it goes on changing by itself")
        for piece in what.split("; "):
            if piece.strip():
                res.append(f"{when}, {piece.strip()}.")
    return res


ids = {}
sid = lambda s: ids.setdefault(s, len(ids))
rows = lambda name: [json.loads(l) for l in open(f"{src}/trace3-{name}.jsonl")]
meta, meta2 = json.load(open(f"{src}/meta.json")), json.load(open(f"{src}/meta2.json"))
train_q = [json.loads(l)["messages"][0]["content"] for l in open("runs/build/webprog/answers/train.jsonl")]
programs = []
for i, r in enumerate(rows("train")):
    programs.append({"request": i, "works": bool(meta["train_works"][i]), "kind": "teacher", "claims": [sid(c) for c in claims(r["trace"])]})
for r, (q, works) in zip(rows("own-control-conv"), meta2["own"]):
    if q is not None:
        programs.append({"request": q, "works": bool(works), "kind": "package", "claims": [sid(c) for c in claims(r["trace"])]})
for r, (q, differs) in zip(rows("broken-train"), meta2["broken_train"]):
    if differs:
        programs.append({"request": q, "works": False, "kind": "broken", "claims": [sid(c) for c in claims(r["trace"])]})
ev = [{"request": r["request"], "try": r["try"], "mark": r["mark"], "expectations": [sid(e) for e in r["expectations"]], "claims": [sid(c) for c in r["claims"]]}
      for r in json.load(open(f"{src}/beliefs.json"))]
by = {}
for p in programs:
    by.setdefault(p["request"], []).append(p["works"])
both = [q for q, w in by.items() if any(w) and not all(w)]
some = [q for q, w in by.items() if any(w) and all(w)]
random.Random(0).shuffle(both)
random.Random(0).shuffle(some)
pick = (both + some)[:most]
json.dump(programs, open(f"{out}/programs.json", "w"))
json.dump(ev, open(f"{out}/eval.json", "w"))
json.dump([{"index": q, "request": train_q[q]} for q in pick], open(f"{out}/requests.json", "w"), indent=0)
json.dump(list(ids), open(f"{out}/sentences.json", "w"))
print(f"{len(programs)} programs of {len(by)} training requests ({len(both)} with a working and a wrong program, {len(some)} with working ones only); "
      f"{len(ids)} distinct sentences; {len(pick)} requests to list; {len(ev)} read programs")
