"""Scores `pack-ifeval`'s replies with lm-evaluation-harness's IFEval checker (Google's rules for its 25 kinds of
instruction), and prints its four numbers per file: prompt-level and instruction-level accuracy, strict and loose
(loose also accepts the reply with its first or last line, or markdown asterisks, taken out).

Only the checker's own files are used (lm_eval/tasks/ifeval), loaded without the rest of lm_eval, which would need
numpy and torch. Set up once, in the venv:

    runs/venv/bin/pip install --no-deps lm_eval==0.4.9 && runs/venv/bin/pip install langdetect nltk immutabledict packaging

    runs/venv/bin/python -I scripts/score_ifeval.py data/ifeval/input_data.jsonl runs/ifeval/360m/*.jsonl --packs runs/packs \
        --out runs/profiles/ifeval-360m.json

--out writes {"packs": the folder the packages came from, "setups": {name: scores}}, each setup's scores with its
result on every prompt (prompt_strict, 0 or 1, in input order), which `pack-publish`'s gate compares paired.

Each reply file has one {"prompt", "response"} line per prompt (Google's input_response_data format).
"""
import argparse
import importlib.util
import json
import os
import sys
import types


def checker():
    spec = importlib.util.find_spec("lm_eval")
    if spec is None:
        sys.exit("lm_eval isn't installed; see this script's docstring")
    root = os.path.dirname(spec.origin)
    # Empty parent packages, so `from lm_eval.tasks.ifeval import ...` finds the files without running lm_eval/__init__.
    for name, path in [("lm_eval", root), ("lm_eval.tasks", os.path.join(root, "tasks")), ("lm_eval.tasks.ifeval", os.path.join(root, "tasks", "ifeval"))]:
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
    from lm_eval.tasks.ifeval import utils

    return utils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("replies", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--packs", help="the folder the replies' packages are in, recorded for pack-publish's gate")
    a = ap.parse_args()
    utils = checker()
    docs = [json.loads(l) for l in open(a.inputs) if l.strip()]
    keys = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]
    results = {}
    print(f"{'':28}{'prompt strict':>15}{'inst strict':>13}{'prompt loose':>14}{'inst loose':>12}")
    for f in a.replies:
        replies = {}
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                replies[r["prompt"]] = r["response"]
        missing = [d["key"] for d in docs if d["prompt"] not in replies]
        if missing:
            sys.exit(f"{f}: no reply to {len(missing)} prompts (keys {missing[:5]}...)")
        rows = [utils.process_results(d, [replies[d["prompt"]]]) for d in docs]
        score = {}
        for k in keys:
            vals = [v for r in rows for v in (r[k] if isinstance(r[k], list) else [r[k]])]
            score[k] = sum(vals) / len(vals)
        # By kind of instruction (strict), to see which ones a package changes.
        kinds = {}
        for d, r in zip(docs, rows):
            for i, ok in zip(d["instruction_id_list"], r["inst_level_strict_acc"]):
                kinds.setdefault(i, []).append(ok)
        score["by_instruction"] = {i: sum(v) / len(v) for i, v in sorted(kinds.items())}
        score["prompts"] = len(docs)
        score["prompt_strict"] = [int(r["prompt_level_strict_acc"]) for r in rows]
        name = os.path.splitext(os.path.basename(f))[0]
        results[name] = score
        print(f"{name:28}" + "".join(f"{100 * score[k]:>{w}.1f}%" for k, w in zip(keys, [14, 12, 13, 11])))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"packs": a.packs, "setups": results}, f)
        print(f"Wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
