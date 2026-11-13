"""Choosing among a package's answers by the state classifier (2026-11-10, docs/packages.md, the joint-embedding
term): fitted on the teacher's programs' states (view-dump's `mean16`, kept or not by the behaviour probe), it scores
several answers to each request; how often the top-scored one works, against one at random and against any.

    python -I scripts/works_pick.py <teacher states> <teacher all.jsonl>:<kept.jsonl> <answers' states> <answers all.jsonl>:<kept.jsonl> [key]
"""
import json
import sys

import torch
from safetensors.torch import load_file


def rows(path):
    out = []
    for line in open(path):
        if line.strip():
            m = json.loads(line)["messages"]
            out.append(([x for x in m if x["role"] == "user"][-1]["content"].strip(), [x for x in m if x["role"] == "assistant"][-1]["content"]))
    return out


def main():
    key = sys.argv[5] if len(sys.argv) > 5 else "mean16"
    every, kept = sys.argv[2].split(":")
    t_rows, good = rows(every), set(rows(kept))
    x = load_file(sys.argv[1])[key].float()[: len(t_rows)]
    y = torch.tensor([float(r in good) for r in t_rows])
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def step():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + 1e-2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(step)
    every, kept = sys.argv[4].split(":")
    a_rows, good = rows(every), set(rows(kept))
    s = ((load_file(sys.argv[3])[key].float() - mean) / std) @ w.detach() + b.detach()
    assert len(s) == len(a_rows), (len(s), len(a_rows))
    by = {}
    for (q, a), v in zip(a_rows, s.tolist()):
        by.setdefault(q, []).append((v, (q, a) in good))
    top = sum(max(g)[1] for g in by.values())
    low = sum(min(g)[1] for g in by.values())
    rand = sum(sum(ok for _, ok in g) / len(g) for g in by.values())
    best = sum(any(ok for _, ok in g) for g in by.values())
    work, fail = [v for g in by.values() for v, ok in g if ok], [v for g in by.values() for v, ok in g if not ok]
    within = [(a > b) for g in by.values() for a, oa in g for b, ob in g if oa and not ob]
    print(f"{len(by)} requests, {len(a_rows)} answers, {len(work)} work ({key})")
    print(f"top-scored works {top}; one at random {rand:.1f}; lowest-scored {low}; any of them {best}")
    print(f"mean score of working {sum(work) / max(len(work), 1):.3f}, failing {sum(fail) / max(len(fail), 1):.3f}; within a request the working answer scores above the failing one {100 * sum(within) / max(len(within), 1):.1f}% of {len(within)} pairs")


main()
