"""An intention and what was made, as one vector each (2026-11-16, docs/packages.md, *An intention and what was made*).

The request's state in the base model (the "world view") against the state of what the program did when it was run
and used (scripts/web_trace.mjs's words, the "real world"), or of the program's code: does their closeness say that
a program is the one asked for, that it works, and that it does what was asked?

    python -I scripts/intent_match.py <folder>

<folder> (runs/build/intent) holds requests-states.safetensors (the teacher's training requests, its held-out ones,
then the wide test's 200), trace-states.safetensors and code-states.safetensors (rows: the teacher's training
programs, its held-out ones, then each tested model's first answers and its three more), meta.json (the counts,
the tested models' answer files and the probe's results) and label/labels.json where there is one.

Each pair of sides gets two linear heads into 128 dimensions, trained on the teacher's training requests whose
program works, so that a request is nearest its own program among a batch's (InfoNCE); a tenth of them held out
picks the epoch. "raw" is the cosine of the standardised states with nothing trained.
"""
import json
import random
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

folder = sys.argv[1].rstrip("/")
meta = json.load(open(f"{folder}/meta.json"))
n_train, n_eval, n_wide = meta["train"], meta["eval"], meta["wide"]
req = load_file(f"{folder}/requests-states.safetensors")
sides = {"trace": load_file(f"{folder}/trace-states.safetensors"), "code": load_file(f"{folder}/code-states.safetensors")}
torch.manual_seed(0)
random.seed(0)


def standard(x, n):
    x = x.float()
    return (x - x[:n].mean(0)) / (x[:n].std(0) + 1e-6)


def heads(r, x, good, dim=128, epochs=300, temp=0.07):
    """Two linear heads trained on the rows `good` of r (requests) and x (their programs); the last tenth picks the epoch."""
    idx = [i for i in range(len(good)) if good[i]]
    cut = len(idx) * 9 // 10
    fit, held = torch.tensor(idx[:cut]), torch.tensor(idx[cut:])
    f, g = torch.nn.Linear(r.shape[1], dim), torch.nn.Linear(x.shape[1], dim)
    opt = torch.optim.AdamW(list(f.parameters()) + list(g.parameters()), lr=1e-3, weight_decay=0.05)
    drop = torch.nn.Dropout(0.3)
    best = (-1.0, None)
    for epoch in range(epochs):
        perm = fit[torch.randperm(len(fit))]
        for b in range(0, len(perm), 256):
            rows = perm[b:b + 256]
            a, c = F.normalize(f(drop(r[rows])), dim=1), F.normalize(g(drop(x[rows])), dim=1)
            logits = a @ c.T / temp
            target = torch.arange(len(rows))
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                s = F.normalize(f(r[held]), dim=1) @ F.normalize(g(x[held]), dim=1).T
                top = (s.argmax(1) == torch.arange(len(held))).float().mean().item()
            if top > best[0]:
                best = (top, ({k: v.clone() for k, v in f.state_dict().items()}, {k: v.clone() for k, v in g.state_dict().items()}))
    f.load_state_dict(best[1][0])
    g.load_state_dict(best[1][1])
    return f, g, best[0], len(held)


def auc(score, label):
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


labels = {}
try:
    key = {k["id"]: k for k in json.load(open(f"{folder}/label/key.json"))}
    for pid, v in json.load(open(f"{folder}/label/labels.json")).items():
        labels[(key[pid]["request"], key[pid]["try"])] = v["label"]
except FileNotFoundError:
    pass

# The tested models' rows: for each, a request's tries in order (the first answer, then the three more).
wide_q = meta["wide_requests"]
at = n_train + n_eval
models = {}
for m in meta["models"]:
    tries = {q: [] for q in wide_q}
    for part in ("first", "more"):
        for q, works in m[part]:
            tries[q].append((at, bool(works)))
            at += 1
    models[m["name"]] = tries
good = meta["train_works"]
print(f"{n_train} training requests ({sum(good)} with a program that works), {n_wide} tested requests, {len(labels)} programs read against their request")

for layer in meta.get("layers", ["mean16"]):
    r_all = standard(req[layer], n_train)
    r_wide = r_all[n_train + n_eval:]
    feats = {name: standard(s[layer], n_train) for name, s in sides.items()}
    feats["trace+code"] = torch.cat([feats["trace"], feats["code"]], 1)
    for name, x in feats.items():
        for kind in ("raw", "head"):
            if kind == "raw":
                if x.shape[1] != r_all.shape[1]:
                    continue
                sim = lambda a, b: F.normalize(a, dim=1) @ F.normalize(b, dim=1).T
                note = ""
            else:
                f, g, top, n_held = heads(r_all[:n_train], x[:n_train], good)
                sim = lambda a, b, f=f, g=g: (F.normalize(f(a), dim=1) @ F.normalize(g(b), dim=1).T).detach()
                note = f"  (training requests held out: own program nearest of {n_held} for {100 * top:.0f}%)"
            print(f"\n{layer}, request against {name}, {kind}{note}")
            for mname, tries in models.items():
                rows = torch.tensor([[i for i, _ in tries[q]] for q in wide_q])            # requests x tries
                works = torch.tensor([[float(w) for _, w in tries[q]] for q in wide_q])
                s_first = sim(r_wide, x[rows[:, 0]])                                         # every request against every first answer
                rank = (s_first > s_first.diag()[:, None]).sum(1)
                s_own = torch.stack([sim(r_wide[i:i + 1], x[rows[i]])[0] for i in range(len(wide_q))])  # each request against its own tries
                centred = s_own - s_own.mean(1, keepdim=True)
                both = (works.sum(1) > 0) & (works.sum(1) < works.shape[1])
                pick = s_own.argmax(1)
                picked = works[torch.arange(len(wide_q)), pick].sum().item()
                line = (f"  {mname}: own first answer nearest of {len(wide_q)} for {100 * (rank == 0).float().mean():.0f}% (in the nearest 5: {100 * (rank < 5).float().mean():.0f}%); "
                        f"works or not among a request's own tries, AUC {auc(centred[both].flatten(), works[both].flatten()):.2f}; "
                        f"the nearest of four works for {picked:.0f} (the first {works[:, 0].sum():.0f}, any {(works.sum(1) > 0).sum():.0f}, one at random {works.mean() * len(wide_q):.0f})")
                # Among a request's programs that work and were read: is the nearest the one that does what was asked?
                # (The programs read are the first tested model's.)
                got = [(i, [(t, labels[(q, t)]) for t in range(works.shape[1]) if (q, t) in labels]) for i, q in enumerate(wide_q)] if mname == meta['models'][0]['name'] else []
                got = [(i, l) for i, l in got if len(l) >= 2]
                if got:
                    near, first, rand, best, pairs_right, pairs = 0.0, 0.0, 0.0, 0.0, 0.0, 0
                    for i, l in got:
                        t_near = max(l, key=lambda tl: s_own[i, tl[0]].item())
                        near += t_near[1]; first += l[0][1]; rand += sum(v for _, v in l) / len(l); best += max(v for _, v in l)
                        for a in l:
                            for b in l:
                                if a[1] > b[1]:
                                    pairs += 1
                                    pairs_right += float(s_own[i, a[0]] > s_own[i, b[0]])
                    n = len(got)
                    line += (f"\n      of {n} requests with two or more read: mean mark (0-2) of the nearest {near / n:.2f}, the first {first / n:.2f}, one at random {rand / n:.2f}, the best {best / n:.2f}; "
                             f"the better-marked of a pair is nearer in {100 * pairs_right / max(1, pairs):.0f}% of {pairs} pairs")
                print(line)
