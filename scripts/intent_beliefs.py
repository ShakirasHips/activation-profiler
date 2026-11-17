"""A list of expectations checked against what the page did (2026-11-16, docs/packages.md, *A list of expectations*).

Each request is a list of sentences (scripts/intent_list.py); each program's trace (scripts/web_trace.mjs) is
restated as one plain claim a line; the belief store of ~/contra (its encoder's topic vector and its NLI verifier)
says which expectations a claim confirms or contradicts. Scored against the reader's marks (0-2) of the running
programs.

    cd ~/contra && .venv/bin/python -I <repo>/scripts/intent_beliefs.py <repo>/runs/build/intent [out.json]

Three ways: "store" (the service as built: the five nearest expectations at similarity 0.5 or more, a contradiction
only when both directions say so), "pairs" (every claim against every expectation, no floor), "whole" (the whole
restated trace as one premise against each expectation).
"""
import json
import re
import sys

sys.path.insert(0, ".")
import numpy as np
from belief_service import make_store

folder = sys.argv[1].rstrip("/")
meta = json.load(open(f"{folder}/meta.json"))
lists = json.load(open(f"{folder}/lists.json"))
key = {k["id"]: k for k in json.load(open(f"{folder}/label/key.json"))}
labels = {(key[p]["request"], key[p]["try"]): v["label"] for p, v in json.load(open(f"{folder}/label/labels.json")).items()}
m = meta["models"][0]
traces = {}
for part, name in (("first", "trace3-w-4b-first"), ("more", "trace3-w-4b-more")):
    rows = [json.loads(l) for l in open(f"{folder}/{name}.jsonl")]
    assert len(rows) == len(m[part])
    for (q, _), r in zip(m[part], rows):
        traces.setdefault(q, []).append(r["trace"])

WHEN = [(r"^Left alone$", "When the page is left alone"), (r"^Clicked in the middle$", "When the page is clicked in the middle"),
        (r"^Clicked top left$", "When the page is clicked at the top left"), (r"^Arrow (\w+) held$", r"When the \1 arrow key is held"),
        (r"^Space held$", "When the space bar is held"), (r"^Dragged across$", "When the mouse is dragged across the page"),
        (r"^The (.+) button pressed$", r"When the \1 button is pressed"), (r"^(\".*\") typed and Enter$", r"When \1 is typed and Enter is pressed")]


def claims(trace):
    """The trace as plain sentences, one claim each."""
    lines = trace.split("\n")
    out = []
    head = lines[0]
    g = re.search(r'Shows: (no words|"(.*?)")\. Buttons: (.*?)\. Fields: (.*?)\. (No canvas|A canvas[^.]*)\.', head)
    if g:
        out.append("The page shows no words." if g.group(1) == "no words" else f'The page shows the words "{g.group(2)}".')
        out.append("The page has no buttons." if g.group(3) == "none" else f"The page has these buttons: {g.group(3)}.")
        out.append("The page has no fields to type in." if g.group(4) == "none" else f"The page has these fields to type in: {g.group(4)}.")
        c = g.group(5)
        out.append("The page has no canvas." if c == "No canvas" else "The page has a canvas with nothing drawn on it." if "blank" in c
                   else "The page has a canvas with something drawn on it.")
    for line in lines[1:]:
        if line.startswith("No errors") or ": " not in line:
            if "error" in line.lower() and not line.startswith("No errors"):
                out.append("The page reports an error.")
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
            piece = piece.strip()
            if piece:
                out.append(f"{when}, {piece}.")
    return out


store = make_store(":memory:")
verify = store.verify
rows = []
for (q, t), mark in sorted(labels.items()):
    exps, cl = lists[q], claims(traces[q][t])
    s = make_store.__globals__  # noqa (keeps the import used)
    # "store": the service as built, a store a program
    st = type(store)(":memory:", store.embed, verify)
    ids = [st.record(e, kind="intent") for e in exps]
    conf, contra = set(), set()
    for c in cl:
        for h in st.check(c, kinds=("intent",)):
            (conf if h["verdict"] == "confirms" else contra if h["verdict"] == "contradicts" else set()).add(h["id"])
    # "pairs": every claim against every expectation
    P = [(c, e) for e in exps for c in cl]
    fwd = verify([c for c, _ in P], [e for _, e in P]).reshape(len(exps), len(cl), 3)   # claim -> expectation
    rev = verify([e for _, e in P], [c for c, _ in P]).reshape(len(exps), len(cl), 3)
    ent = fwd[:, :, 0].max(1)
    con = np.minimum(fwd[:, :, 2], rev[:, :, 2]).max(1)
    # "whole": the whole trace as the premise
    whole = verify([" ".join(cl)] * len(exps), exps)
    rows.append({"request": q, "try": t, "mark": mark, "expectations": exps, "claims": cl,
                 "store": {"confirmed": len(conf), "contradicted": len(contra)},
                 "pairs": {"entail": ent.tolist(), "contra": con.tolist()},
                 "whole": {"entail": whole[:, 0].tolist(), "contra": whole[:, 2].tolist()}})
if len(sys.argv) > 2:
    json.dump(rows, open(sys.argv[2], "w"), indent=1)

SCORES = {
    "store: confirmed - contradicted, of the list": lambda r: (r["store"]["confirmed"] - r["store"]["contradicted"]) / len(r["expectations"]),
    "store: confirmed, of the list": lambda r: r["store"]["confirmed"] / len(r["expectations"]),
    "store: none contradicted": lambda r: -r["store"]["contradicted"],
    "pairs: mean entailed": lambda r: float(np.mean(r["pairs"]["entail"])),
    "pairs: mean entailed - contradicted": lambda r: float(np.mean(np.array(r["pairs"]["entail"]) - np.array(r["pairs"]["contra"]))),
    "pairs: expectations entailed (>0.5), of the list": lambda r: float(np.mean(np.array(r["pairs"]["entail"]) > 0.5)),
    "whole: mean entailed": lambda r: float(np.mean(r["whole"]["entail"])),
    "whole: mean entailed - contradicted": lambda r: float(np.mean(np.array(r["whole"]["entail"]) - np.array(r["whole"]["contra"]))),
    "whole: least entailed": lambda r: float(np.min(r["whole"]["entail"])),
}
by = {}
for r in rows:
    by.setdefault(r["request"], []).append(r)
groups = [sorted(g, key=lambda r: r["try"]) for g in by.values() if len(g) >= 2]
half = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
print(f"{len(rows)} programs read, of {len(by)} requests ({len(groups)} with two or more); marks 0/1/2: {[sum(r['mark'] == v for r in rows) for v in (0, 1, 2)]}")
print(f"the first answer's mean mark {np.mean([g[0]['mark'] for g in groups]):.2f}, the best {np.mean([max(r['mark'] for r in g) for g in groups]):.2f}\n")
for name, f in SCORES.items():
    s = {id(r): f(r) for r in rows}
    # the top-scored of a request's programs; ties go to the earliest
    top = np.mean([max(g, key=lambda r: s[id(r)])["mark"] for g in groups])
    pairs = [half(s[id(a)], s[id(b)]) for g in groups for a in g for b in g if a["mark"] > b["mark"]]
    clear = [half(s[id(a)], s[id(b)]) for g in groups for a in g for b in g if a["mark"] == 2 and b["mark"] == 0]
    allp = [half(s[id(a)], s[id(b)]) for a in rows for b in rows if a["mark"] == 2 and b["mark"] == 0]
    means = [np.mean([s[id(r)] for r in rows if r["mark"] == v]) for v in (0, 1, 2)]
    print(f"{name}\n    mark of the top-scored {top:.2f}; within a request the better-marked scores higher {100 * np.mean(pairs):.0f}% of {len(pairs)}, a 2 above a 0 "
          f"{100 * np.mean(clear):.0f}% of {len(clear)}; across requests a 2 above a 0 (AUC) {np.mean(allp):.2f}; mean score by mark 0/1/2: {means[0]:.2f} {means[1]:.2f} {means[2]:.2f}")
