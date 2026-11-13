"""Does a model's state over a program say whether the program works? (2026-11-10, the joint-embedding term,
docs/packages.md.) Reads `view-dump`'s states of the teacher's one-shape programs (training and held-out requests,
labelled by web_behave.mjs probe: kept or not) and of packages' own answers, fits a logistic regression on the
teacher's training rows for each layer and pooling, and reports the area under the curve on rows it has not seen.

    python -I scripts/works_probe.py <states.safetensors> <name>=<all.jsonl>:<kept.jsonl> ...   (the files in the dump's order; the first is fitted on)
"""
import json
import sys

import torch
from safetensors.torch import load_file


def key(r):
    if "answer" in r:
        return (r["question"].strip(), r["answer"])
    m = r["messages"]
    return ([x for x in m if x["role"] == "user"][-1]["content"].strip(), [x for x in m if x["role"] == "assistant"][-1]["content"])


def rows(path):
    return [key(json.loads(l)) for l in open(path) if l.strip()]


def auc(score, label):
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


def fit(x, y, decay):
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def step():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + decay * (w * w).sum()
        loss.backward()
        return loss

    opt.step(step)
    return w.detach(), b.detach()


def main():
    states = load_file(sys.argv[1])
    sets, at = [], 0
    for arg in sys.argv[2:]:
        name, files = arg.split("=")
        every, kept = files.split(":")
        all_rows, good = rows(every), set(rows(kept))
        label = torch.tensor([float(r in good) for r in all_rows])
        sets.append((name, at, at + len(all_rows), label))
        at += len(all_rows)
    for name, a, b, label in sets:
        print(f"{name}: {b - a} programs, {int(label.sum())} work")
    name0, a0, b0, y0 = sets[0]
    # The fitted set's last fifth is held out to choose the decay; the other sets are never fitted on.
    cut = a0 + (b0 - a0) * 4 // 5
    for k in sorted(states):
        x = states[k].float()
        assert x.shape[0] == at, (x.shape, at)
        mean, std = x[a0:cut].mean(0), x[a0:cut].std(0) + 1e-6
        x = (x - mean) / std
        best = None
        for decay in (1e-1, 1e-2, 1e-3, 1e-4):
            w, b = fit(x[a0:cut], y0[: cut - a0], decay)
            v = auc(x[cut:b0] @ w + b, y0[cut - a0 :])
            if best is None or v > best[0]:
                best = (v, decay, w, b)
        v, decay, w, b = best
        line = [f"{k}: decay {decay:g}, {name0} held-out fifth {v:.3f}"]
        for name, a, bb, label in sets[1:]:
            line.append(f"{name} {auc(x[a:bb] @ w + b, label):.3f}")
        print("; ".join(line))


main()
