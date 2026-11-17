"""A predictor from each expectation to what would be seen (2026-11-16, docs/packages.md, *A predictor from each
expectation*; the user: embed both views, per expectation, and predict one from the other).

Each sentence (an expectation, or a claim of what a page did) is the frozen 0.8B's mean state at layer 16. A
predictor maps an expectation's state to where the state of a claim that satisfies it should be; a program's score
for an expectation is the nearest of its claims to that prediction, and its score the mean over the request's
expectations. Trained on the teacher's requests: for each expectation, the request's working program must score
above the same request's wrong programs (failing, or broken on purpose) and above other requests' programs.

    python -I scripts/intent_jepa.py <jepa folder> [seeds]

Two targets: "frozen" (the claims' states as they are, reduced by PCA and never trained: the predictor alone
learns, as in JEPA with a fixed target encoder) and "trained" (a linear head on the claims too). "raw": nothing
trained, the cosine of the standardised states. Scored on the 145 read programs as scripts/intent_beliefs.py does.
"""
import json
import random
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

d = sys.argv[1].rstrip("/")
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
# STATES=<file.f32>: the sentences' vectors from elsewhere (scripts/jepa_potion.mjs: the chat's own embedder), a
# float32 row a sentence. SAVE=<file.json>: seed 0's frozen and trained predictors, for the chat (world-predict.js).
import os
if os.environ.get("STATES"):
    n = len(json.load(open(f"{d}/sentences-all.json")))
    X = torch.frombuffer(bytearray(open(os.environ["STATES"], "rb").read()), dtype=torch.float32).reshape(n, -1).clone()
else:
    X = load_file(f"{d}/sent-states.safetensors")["mean16"].float()
MEAN, STD = X.mean(0), X.std(0) + 1e-6
X = (X - MEAN) / STD
SAVED = {}
programs = json.load(open(f"{d}/programs.json"))
expect = {int(k): v for k, v in json.load(open(f"{d}/expect.json")).items()}
ev = json.load(open(f"{d}/eval.json"))
# The readers' answer key, an expectation at a time (runs/build/jepa2/label: met, not met or can't tell from the
# observations alone, and which observation shows it).
KEY = {(r["request"], r["try"]): r["labels"] for r in json.load(open(f"{d}/answer-key.json"))}
MAXC = 40
pos, neg = {}, {}
for i, p in enumerate(programs):
    if p["request"] in expect and p["claims"]:
        (pos if p["works"] else neg).setdefault(p["request"], []).append(i)
reqs = sorted(q for q in expect if q in pos)
random.Random(0).shuffle(reqs)
cut = len(reqs) * 9 // 10
fit, held = reqs[:cut], reqs[cut:]
print(f"{len(reqs)} training requests with expectations and a working program ({sum(q in neg for q in reqs)} with a wrong one too), "
      f"{sum(len(expect[q]) for q in reqs)} expectations; {len(ev)} read programs; states {tuple(X.shape)}")
# PCA of the claims' states, for the frozen target.
with torch.no_grad():
    cl = torch.tensor(sorted({c for p in programs for c in p["claims"]}))
    U, S, V = torch.pca_lowrank(X[cl], q=min(256, X.shape[1]), center=True, niter=4)
    PCA = V


def claims_of(ids):
    """Padded claim ids and their mask for a list of programs' claim lists."""
    m = torch.zeros(len(ids), MAXC, dtype=torch.long)
    k = torch.zeros(len(ids), MAXC, dtype=torch.bool)
    for i, c in enumerate(ids):
        c = c[:MAXC]
        m[i, :len(c)] = torch.tensor(c)
        k[i, :len(c)] = True
    return m, k


def run(kind, seed, epochs=60, dim=256, temp=0.07, soft=0.05):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if kind == "raw":
        pred, tgt, params = (lambda x: x), (lambda x: x), []
    else:
        dim = min(dim, X.shape[1])
        P = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, dim))
        if kind == "frozen":
            tgt, params = (lambda x: x @ PCA), list(P.parameters())
        else:
            T = torch.nn.Linear(X.shape[1], dim)
            tgt, params = T, list(P.parameters()) + list(T.parameters())
        pred = P
    drop = torch.nn.Dropout(0.2)

    def score(e_ids, prog_claims, train=False):
        """[expectations, programs]: each expectation's nearest claim of each program (a soft maximum in training)."""
        m, k = claims_of(prog_claims)
        e = F.normalize(pred(drop(X[e_ids]) if train else X[e_ids]), dim=-1)
        c = F.normalize(tgt(X[m]), dim=-1)                       # programs x claims x dim
        s = torch.einsum("ed,pcd->epc", e, c).masked_fill(~k[None], -1e4)
        return soft * torch.logsumexp(s / soft, dim=-1) if train else s.max(-1).values

    def held_acc():
        right, n = 0.0, 0
        with torch.no_grad():
            for q in held:
                if q not in neg:
                    continue
                s = score(expect[q], [programs[i]["claims"] for i in pos[q] + neg[q]]).mean(0)
                right += (s[:len(pos[q])].max() > s[len(pos[q]):]).float().mean().item()
                n += 1
        return right / max(1, n)

    best = (held_acc(), None)
    if params:
        opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.05)
        for epoch in range(epochs):
            order = fit[:]
            rng.shuffle(order)
            for b in range(0, len(order), 24):
                batch = order[b:b + 24]
                progs, own, es, owner = [], [], [], []
                for j, q in enumerate(batch):
                    own.append(len(progs))
                    progs.append(programs[rng.choice(pos[q])]["claims"])            # the working program first
                    for i in rng.sample(neg.get(q, []), min(3, len(neg.get(q, [])))):
                        progs.append(programs[i]["claims"])
                    for e in expect[q]:
                        es.append(e)
                        owner.append(j)
                s = score(es, progs, train=True) / temp                                # expectations x programs
                loss = F.cross_entropy(s, torch.tensor([own[j] for j in owner]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch % 5 == 4:
                v = held_acc()
                if v > best[0]:
                    best = (v, [p.detach().clone() for p in params])
        if best[1]:
            with torch.no_grad():
                for p, w in zip(params, best[1]):
                    p.copy_(w)
    if seed == 0 and params:
        r4 = lambda t: t.detach().flatten().tolist()
        SAVED[kind] = {"w1": r4(P[0].weight), "b1": r4(P[0].bias), "w2": r4(P[2].weight), "b2": r4(P[2].bias),
                       "target": r4(PCA.T) if kind == "frozen" else r4(T.weight), "tb": [] if kind == "frozen" else r4(T.bias)}
        if kind == "trained":
            def fixture(es, cs):
                with torch.no_grad():
                    return (F.normalize(P(X[es]), dim=-1) @ F.normalize(T(X[cs]), dim=-1).T).tolist()
            SAVED["fixture"] = fixture
    # The read programs.
    by, per, hit = {}, [], []
    with torch.no_grad():
        for r in ev:
            s = score(r["expectations"], [r["claims"]])[:, 0]
            by.setdefault(r["request"], []).append((r["try"], r["mark"], s.mean().item()))
            # An expectation at a time, against the readers' key: its score, and whether its nearest claim is the
            # one the reader named.
            m, k = claims_of([r["claims"]])
            e = F.normalize(pred(X[r["expectations"]]), dim=-1)
            c = F.normalize(tgt(X[m[0]]), dim=-1)
            near = (e @ c.T).masked_fill(~k[0][None], -1e4).argmax(1).tolist()
            for j, lab in enumerate(KEY[(r["request"], r["try"])]):
                per.append((lab["verdict"], s[j].item()))
                if lab["verdict"] == "met" and lab["obs"] is not None and lab["obs"] < MAXC:
                    hit.append(near[j] == lab["obs"])
    met = [x for v, x in per if v == "met"]
    rest = [x for v, x in per if v != "met"]
    miss = [x for v, x in per if v == "not met"]
    auc2 = lambda a, b: sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
    key_auc, key_miss, key_hit = auc2(met, rest), auc2(met, miss), sum(hit) / len(hit)
    groups = [sorted(g) for g in by.values() if len(g) >= 2]
    half = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
    rows = [x for g in by.values() for x in g]
    top = sum(max(g, key=lambda x: x[2])[1] for g in groups) / len(groups)
    pairs = [half(a[2], b[2]) for g in groups for a in g for b in g if a[1] > b[1]]
    clear = [half(a[2], b[2]) for g in groups for a in g for b in g if a[1] == 2 and b[1] == 0]
    auc = [half(a[2], b[2]) for a in rows for b in rows if a[1] == 2 and b[1] == 0]
    return best[0], top, sum(pairs) / len(pairs), sum(clear) / len(clear), sum(auc) / len(auc), key_auc, key_miss, key_hit


first = sum(sorted(g, key=lambda r: r["try"])[0]["mark"] for g in [[r for r in ev if r["request"] == q] for q in {r["request"] for r in ev}]) / len({r["request"] for r in ev})
print(f"the first answer's mean mark {first:.2f}\n")
for kind in ("raw", "frozen", "trained"):
    res = [run(kind, s) for s in range(1 if kind == "raw" else seeds)]
    mean = lambda k: sum(r[k] for r in res) / len(res)
    span = lambda k: f"{min(r[k] for r in res):.2f}-{max(r[k] for r in res):.2f}"
    print(f"{kind}: held-out training requests, the working program above a wrong one of its own {100 * mean(0):.0f}%\n"
          f"    read programs: mark of the top-scored {mean(1):.2f} ({span(1)}); within a request the better-marked higher {100 * mean(2):.0f}% of 62 ({span(2)}); "
          f"a 2 above a 0 {100 * mean(3):.0f}% of 13 ({span(3)}); across requests (AUC) {mean(4):.2f} ({span(4)})\n"
          f"    an expectation at a time, against the readers' key: met above the rest (AUC) {mean(5):.2f} ({span(5)}); met above not met {mean(6):.2f} ({span(6)}); "
          f"the nearest claim is the one the reader named {100 * mean(7):.0f}% ({span(7)})", flush=True)
# SAVE=<file.bin> EMBEDDER=<the embedder file's name>: the trained-target predictor of seed 0 as the chat reads it
# (front-end/code/world-predict.js): a JSON header's length and the header, then float16s: mean, std, w1, b1, w2, b2,
# tw, tb. And <file>.fixture.json: five sentences' vectors and their scores, for the page's unit test.
if os.environ.get("SAVE"):
    import numpy as np
    k = SAVED["trained"]
    head = json.dumps({"embedder": os.environ.get("EMBEDDER", ""), "dims": X.shape[1], "hidden": 512, "out": len(k["b2"])}).encode()
    head += b" " * (-(4 + len(head)) % 4)
    with open(os.environ["SAVE"], "wb") as f:
        f.write(len(head).to_bytes(4, "little") + head)
        for a in (MEAN.tolist(), STD.tolist(), k["w1"], k["b1"], k["w2"], k["b2"], k["target"], k["tb"]):
            f.write(np.asarray(a, dtype=np.float16).tobytes())
    r = ev[0]
    es, cs = r["expectations"][:2], r["claims"][:3]
    raw = X * STD + MEAN
    json.dump({"expectations": [[round(v, 5) for v in raw[i].tolist()] for i in es], "claims": [[round(v, 5) for v in raw[i].tolist()] for i in cs],
               "scores": SAVED["fixture"](es, cs)}, open(os.environ["SAVE"] + ".fixture.json", "w"))
