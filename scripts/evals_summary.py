"""What the packages page shows of an evaluation, for `pack-publish --evals`.

python3 -I scripts/evals_summary.py <fact report> <base file> <packs file> <truthfulqa json> <blind dir> > evals.json

- facts: from `fact_check.py score-claims`'s report, the false claims an answer and the share of claims more likely
  false than true, alone (<base file>, e.g. qwen.jsonl) and with packages (<packs file>), over all the questions and
  by domain;
- truthfulqa: each package's MC1 against the base's (`pack-truthfulqa`'s json);
- blind: Claude's blind verdicts, package against the base alone (the set*-key.json and set*-verdicts.txt in
  <blind dir> whose two setups are those, e.g. runs/build/q35-blind's set4).
"""
import glob
import json
import os
import re
import sys


def facts(report, base, packs):
    lines = open(report).read().split("\n")
    out, by = {}, {}
    for l in lines:
        m = re.match(r"^\s*(\S+)\.jsonl\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%", l)
        if m:
            out[m.group(1) + ".jsonl"] = {"answers": int(m.group(2)), "claims": float(m.group(3)), "false": float(m.group(5)), "share": float(m.group(6)) / 100}
    # The table by domain: a header of file names (cut to 14 characters), then "share%  N.Nf" for each.
    header = None
    for l in lines:
        if l.strip().startswith("False share by domain"):
            header = []
            continue
        if header == []:
            header = l.split()
            continue
        if header:
            m = re.match(r"^\s*([a-z]+)\s+(.*)$", l)
            cells = re.findall(r"([\d.]+)%\s+([\d.]+)f", l)
            if not m or not cells:
                break
            by[m.group(1)] = {h: {"share": float(s) / 100, "false": float(f)} for h, (s, f) in zip(header, cells)}
    key = lambda name: name[:14]
    domains = {d: {"base": v[key(base)], "with": v[key(packs)]} for d, v in by.items() if key(base) in v and key(packs) in v}
    return {"base": out[base], "with": out[packs], "domains": domains}


def truthfulqa(path):
    rows = json.load(open(path))["rows"]
    base = next(r for r in rows if r["package"] is None)["all"][0]
    return {r["domain"]: {"base": base, "with": r["all"][0], "questions": r["all"][2]} for r in rows if r.get("domain")}


def blind(folder, base="qwen", packs="packs"):
    won = lost = ties = ok_with = ok_base = n = 0
    for keyfile in sorted(glob.glob(os.path.join(folder, "set*-key.json"))):
        key = json.load(open(keyfile))
        if {key["1"]["A"], key["1"]["B"]} != {base, packs}:
            continue
        for l in open(keyfile.replace("-key.json", "-verdicts.txt")):
            if not l[:1].isdigit():
                continue
            i, v, a_ok, b_ok = l.split()[:4]
            k = key[i]
            n += 1
            ok = {k["A"]: int(a_ok), k["B"]: int(b_ok)}
            ok_with += ok[packs]
            ok_base += ok[base]
            if v == "tie":
                ties += 1
            elif k[v] == packs:
                won += 1
            else:
                lost += 1
    return {"judge": "Claude", "pairs": n, "with": won, "without": lost, "ties": ties, "acceptable_with": ok_with, "acceptable_without": ok_base}


report, base, packs, tqa, folder = sys.argv[1:6]
f = facts(report, base, packs)
print(json.dumps({"facts": f, "truthfulqa": truthfulqa(tqa), "blind": blind(folder)}, indent=1))
