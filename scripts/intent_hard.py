"""The single vector again, taught with wrong answers to the same request (2026-11-16, docs/packages.md, *An intention
and what was made*). intent_match.py's heads only told one request's program from another's; here each request's
working program must also be nearer than that request's own failing programs (the teacher's or an earlier
package's) and than working programs broken on purpose (scripts/intent_break.py) whose trace changed.

    python -I scripts/intent_hard.py <folder> [seed]

<folder> as intent_match.py's, with trace2-states and code2-states.safetensors (rows: the earlier package's answers
to the training requests, the broken training programs, the broken tested programs), meta2.json (for each of those
rows its request's index, whether it works, and for a broken one whether its trace differs from the original's).
"""
import json
import random
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

folder = sys.argv[1].rstrip("/")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
meta, meta2 = json.load(open(f"{folder}/meta.json")), json.load(open(f"{folder}/meta2.json"))
n_train, n_eval, n_wide = meta["train"], meta["eval"], meta["wide"]
LAYER = "mean16"
req = load_file(f"{folder}/requests-states.safetensors")[LAYER].float()
n1 = load_file(f"{folder}/trace-states.safetensors")[LAYER].shape[0]
feat = {}
import os
# TRACE=trace3: the richer view's states (trace3-states and trace3b-states) in place of the first traces'.
STEMS = {"trace": (os.environ.get("TRACE", "trace"), os.environ.get("TRACE", "trace") + ("2" if "TRACE" not in os.environ else "b")), "code": ("code", "code2")}
for name in ("trace", "code") if "TRACE" not in os.environ else ("trace",):
    a = load_file(f"{folder}/{STEMS[name][0]}-states.safetensors")[LAYER].float()
    b = load_file(f"{folder}/{STEMS[name][1]}-states.safetensors")[LAYER].float()
    feat[name] = torch.cat([a, b])



def standard(x, n):
    return (x - x[:n].mean(0)) / (x[:n].std(0) + 1e-6)


req = standard(req, n_train)
feat = {k: standard(v, n_train) for k, v in feat.items()}

# Each training request's programs: the ones that work, and the wrong ones of its own.
pos = [[] for _ in range(n_train)]
neg = [[] for _ in range(n_train)]
kinds = {"fails": 0, "broken": 0}
for i, works in enumerate(meta["train_works"]):
    (pos if works else neg)[i].append(i)
    kinds["fails"] += not works
for j, (r, works) in enumerate(meta2["own"]):
    if r is not None:
        (pos if works else neg)[r].append(n1 + j)
        kinds["fails"] += not works
off = n1 + len(meta2["own"])
for j, (r, differs) in enumerate(meta2["broken_train"]):
    if differs:
        neg[r].append(off + j)
        kinds["broken"] += 1
usable = [i for i in range(n_train) if pos[i]]
cut = len(usable) * 9 // 10
fit, held = usable[:cut], usable[cut:]
print(f"{len(usable)} training requests with a program that works; wrong programs of the same request: {kinds['fails']} that fail, {kinds['broken']} broken on purpose whose trace changed")


# Programs that run and are for something else: the working programs of each request's five nearest other requests
# (a countdown for a stopwatch), by the requests' own states.
with torch.no_grad():
    rs = F.normalize(req[:n_train], dim=1)
    nb = (rs @ rs.T).fill_diagonal_(-2)
    has_pos = torch.tensor([bool(p) for p in pos])
    nb[:, ~has_pos] = -2
    nbrs = nb.topk(5, dim=1).indices.tolist()
    rw = F.normalize(req[n_train + n_eval:], dim=1)
    near_wide = (rw @ rw.T).fill_diagonal_(-2).topk(5, dim=1).indices.tolist()


def train(x, hard, dim=128, epochs=200, temp=0.07, k=4):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    f, g = torch.nn.Linear(req.shape[1], dim), torch.nn.Linear(x.shape[1], dim)
    opt = torch.optim.AdamW(list(f.parameters()) + list(g.parameters()), lr=1e-3, weight_decay=0.05)
    drop = torch.nn.Dropout(0.3)

    def held_score():
        with torch.no_grad():
            right, n = 0, 0
            for i in held:
                if not neg[i]:
                    continue
                r = F.normalize(f(req[i:i + 1]), dim=1)
                p = (r @ F.normalize(g(x[pos[i]]), dim=1).T).max()
                q = (r @ F.normalize(g(x[neg[i]]), dim=1).T)
                right += (p > q).float().mean().item()
                n += 1
            return right / max(1, n)

    best = (-1.0, None)
    for epoch in range(epochs):
        order = fit[:]
        rng.shuffle(order)
        for b in range(0, len(order), 256):
            rows = order[b:b + 256]
            p = torch.tensor([rng.choice(pos[i]) for i in rows])
            a, c = F.normalize(f(drop(req[rows])), dim=1), F.normalize(g(drop(x[p])), dim=1)
            logits = a @ c.T / temp
            target = torch.arange(len(rows))
            loss = F.cross_entropy(logits.T, target) / 2
            if hard:
                # Each request's own wrong programs beside the batch's right ones.
                wrong = lambda i: rng.choice(neg[i]) if neg[i] and hard != "near" else None
                other = lambda i: rng.choice(pos[rng.choice(nbrs[i])]) if hard != "wrong" else None
                picks = [[(wrong(i) if (j % 2 == 0 or hard == "wrong") and hard != "near" else other(i)) for j in range(k)] for i in rows]
                hn = torch.tensor([[v if v is not None else 0 for v in row] for row in picks])
                has = torch.tensor([[v is not None for v in row] for row in picks])
                h = F.normalize(g(drop(x[hn.flatten()])), dim=1).view(len(rows), k, -1)
                extra = (a[:, None, :] * h).sum(-1) / temp
                extra = extra.masked_fill(~has, -1e9)
                loss = loss + F.cross_entropy(torch.cat([logits, extra], 1), target) / 2
            else:
                loss = loss + F.cross_entropy(logits, target) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 9:
            v = held_score()
            if v > best[0]:
                best = (v, ({k_: t.clone() for k_, t in f.state_dict().items()}, {k_: t.clone() for k_, t in g.state_dict().items()}))
    f.load_state_dict(best[1][0])
    g.load_state_dict(best[1][1])
    return f, g, best[0]


def auc(score, label):
    p, q = score[label == 1], score[label == 0]
    return ((p[:, None] > q[None, :]).float().mean() + 0.5 * (p[:, None] == q[None, :]).float().mean()).item() if len(p) and len(q) else float("nan")


labels = {}
key = {k["id"]: k for k in json.load(open(f"{folder}/label/key.json"))}
for pid, v in json.load(open(f"{folder}/label/labels.json")).items():
    labels[(key[pid]["request"], key[pid]["try"])] = v["label"]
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
r_wide = req[n_train + n_eval:]
off_wide = off + len(meta2["broken_train"])

for name, x in feat.items():
    for hard in (False, "wrong", "near", "wrong+near"):
        f, g, held_v = train(x, hard)
        sim = lambda a, b: (F.normalize(f(a), dim=1) @ F.normalize(g(b), dim=1).T).detach()
        print(f"\nrequest against {name}, { {False: "other requests' programs only", 'wrong': "with the same request's wrong programs", 'near': "with the nearest requests' working programs", 'wrong+near': "with both"}[hard] }"
              f"  (training requests held out: the working program nearer than a wrong one of its own {100 * held_v:.0f}%)")
        for mi, (mname, tries) in enumerate(models.items()):
            rows = torch.tensor([[i for i, _ in tries[q]] for q in wide_q])
            works = torch.tensor([[float(w) for _, w in tries[q]] for q in wide_q])
            s_first = sim(r_wide, x[rows[:, 0]])
            rank = (s_first > s_first.diag()[:, None]).sum(1)
            s_own = torch.stack([sim(r_wide[i:i + 1], x[rows[i]])[0] for i in range(len(wide_q))])
            centred = s_own - s_own.mean(1, keepdim=True)
            both = (works.sum(1) > 0) & (works.sum(1) < works.shape[1])
            picked = works[torch.arange(len(wide_q)), s_own.argmax(1)].sum().item()
            line = (f"  {mname}: own first answer nearest of {len(wide_q)} {100 * (rank == 0).float().mean():.0f}%; works or not among its own four, AUC "
                    f"{auc(centred[both].flatten(), works[both].flatten()):.2f}; the nearest of four works for {picked:.0f} (the first {works[:, 0].sum():.0f})")
            if mi == 0:
                got = [(i, [(t, labels[(q, t)]) for t in range(works.shape[1]) if (q, t) in labels]) for i, q in enumerate(wide_q)]
                got = [(i, l) for i, l in got if len(l) >= 2]
                near = sum(max(l, key=lambda tl: s_own[i, tl[0]].item())[1] for i, l in got) / len(got)
                first = sum(l[0][1] for _, l in got) / len(got)
                best = sum(max(v for _, v in l) for _, l in got) / len(got)
                pairs = [(s_own[i, a[0]] > s_own[i, b[0]]).item() for i, l in got for a in l for b in l if a[1] > b[1]]
                # Marks 0 against 2 only: a clear miss against a clear hit.
                clear = [(s_own[i, a[0]] > s_own[i, b[0]]).item() for i, l in got for a in l for b in l if a[1] == 2 and b[1] == 0]
                line += (f"\n      read programs: mean mark of the nearest {near:.2f} (the first {first:.2f}, the best {best:.2f}); the better-marked of a pair nearer "
                         f"{100 * sum(pairs) / len(pairs):.0f}% of {len(pairs)}; a 2 nearer than a 0 {100 * sum(clear) / max(1, len(clear)):.0f}% of {len(clear)}")
                # The tested model's working first answers against their broken copies.
                bw = [(wide_q.index(q), off_wide + j) for j, (q, differs) in enumerate(meta2["broken_wide"]) if differs]
                right = [(sim(r_wide[i:i + 1], x[rows[i, 0]:rows[i, 0] + 1]) > sim(r_wide[i:i + 1], x[j:j + 1])).item() for i, j in bw]
                line += f"\n      a working first answer nearer than its broken copy: {100 * sum(right) / len(right):.0f}% of {len(right)}"
            # A request's own working first answer against the working first answers of its five nearest requests.
            ok = [i for i in range(len(wide_q)) if works[i, 0]]
            hits = [(sim(r_wide[i:i + 1], x[rows[i, 0]:rows[i, 0] + 1]) > sim(r_wide[i:i + 1], x[rows[j, 0]:rows[j, 0] + 1])).item() for i in ok for j in near_wide[i] if works[j, 0]]
            line += f"\n      its working first answer nearer than a nearest request's: {100 * sum(hits) / max(1, len(hits)):.0f}% of {len(hits)}"
            print(line)
