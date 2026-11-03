"""A trained classifier in place of the router's nearest-centroid scoring (2026-11-03), on the vectors
scripts/route_vectors.mjs writes, side by side with the live router's centroids on the same test questions.

    runs/tts-venv312/bin/python -I scripts/route_clf.py <vectors folder> <router folder> [--hidden 0] [--save <out>]

Softmax regression (or one hidden layer) over the routed domains, trained on every domain's routing questions with
the domains weighted equally. A conversation is scored on its context vector; when that makes it small talk and its
latest turn alone is a topic, the latest turn decides (as router-core does). Picked: the best domain when its
probability clears `floor` (else no package), and the next when it has at least `ratio` of the best's. The floor and
ratio are chosen on the first half of the held-out chat-style and off-topic questions; everything else is reported.
"""
import json, struct, sys
import numpy as np
import torch

args = sys.argv[1:]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
vec_dir, router_dir = args[0], args[1]
HIDDEN = opt("--hidden", 0)
EPOCHS = opt("--epochs", 40)
WD = opt("--wd", 1e-4)
SAVE = opt("--save", "")
LAM = opt("--lam", 0.0)
torch.manual_seed(0)


def load(name):
    meta = json.load(open(f"{vec_dir}/{name}.json"))
    x = np.fromfile(f"{vec_dir}/{name}.f32", dtype=np.float32).reshape(-1, meta["dims"])
    return meta, x


tm, X = load("train")
sm, T = load("tests")
domains = tm["domains"]
nd = len(domains)
info = json.load(open(f"{router_dir}/router.json"))
base_only = set(info.get("base_only", []))
talk = base_only | set(info.get("talk", []))
packaged = set(info.get("packages", {}).keys()) - base_only if info.get("packages") else set(domains) - base_only - {"ww2"}
y = np.array([r["d"] for r in tm["rows"]])
ctx, last = T[0::2], T[1::2]
tests = sm["rows"]

# --- The live router's scoring, for comparison: nearest of each domain's centroids, cut-off, margin, clear winners.
def read_f16(path, name):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n])
    s, e = h[name]["data_offsets"]
    return np.frombuffer(b[8 + n + s:8 + n + e], dtype=np.float16).astype(np.float32).reshape(h[name]["shape"])


C = read_f16(f"{router_dir}/router.safetensors", "centroids")
owner = np.array(info["owner"])


def centroid_scores(V):
    s = V @ C.T
    out = np.full((len(V), nd), -1e9, dtype=np.float32)
    for d in range(nd):
        out[:, d] = s[:, owner == d].max(1)
    return out


def centroid_pick(sc, s=info):
    order = np.argsort(-sc)
    best = sc[order[0]]
    if best < s["threshold"]:
        nxt = sc[order[1]]
        return [order[0]] if s.get("lead", 0) > 0 and best >= s["lead_floor"] and best - nxt >= s["lead"] else []
    return [d for d in order if sc[d] >= max(best - s["margin"], s["threshold"])]


def route_centroids(i):
    sc = centroid_scores(ctx[i:i + 1])[0]
    if domains[int(np.argmax(sc))] in talk and tests[i]["turns"][1:]:
        al = centroid_scores(last[i:i + 1])[0]
        if al.max() >= info["threshold"] and domains[int(np.argmax(al))] not in talk:
            sc = al
    return [domains[d] for d in centroid_pick(sc)]


# --- The classifier.
Xt, yt = torch.tensor(X), torch.tensor(y)
# Each domain weighs the same in all; within a domain, chat-style questions (and others in `--src`) count this many
# times a forum post.
src_w = {"forum": 1.0, "short": 1.0, "route": 1.0, "chat": 1.0, "extra": 1.0}
for kv in opt("--src", "").split(","):
    if "=" in kv:
        k, v = kv.split("=")
        src_w[k] = float(v)
sw = np.array([src_w[r["src"]] for r in tm["rows"]], dtype=np.float64)
per = np.bincount(y, weights=sw, minlength=nd)
w = sw * len(y) / (nd * per[y])
wt = torch.tensor(w, dtype=torch.float32)
if HIDDEN:
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, nd))
else:
    model = torch.nn.Linear(X.shape[1], nd)
optim = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=WD)
lossf = torch.nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
for ep in range(EPOCHS):
    perm = torch.randperm(len(yt))
    tot = 0.0
    for k in range(0, len(perm), 512):
        idx = perm[k:k + 512]
        optim.zero_grad()
        loss = (lossf(model(Xt[idx] * 16), yt[idx]) * wt[idx]).mean()
        loss.backward()
        optim.step()
        tot += loss.item() * len(idx)
    if ep % 10 == 9:
        print(f"epoch {ep + 1}: loss {tot / len(yt):.3f}", file=sys.stderr)
model.eval()
with torch.no_grad():
    P_ctx = torch.softmax(model(torch.tensor(ctx) * 16), -1).numpy()
    P_last = torch.softmax(model(torch.tensor(last) * 16), -1).numpy()


def clf_pick(p, floor, ratio):
    order = np.argsort(-p)
    if p[order[0]] < floor:
        return []
    out = [order[0]]
    if p[order[1]] >= ratio * p[order[0]] and p[order[1]] >= floor:
        out.append(order[1])
    return out


def route_clf(i, floor, ratio):
    p = P_ctx[i]
    if domains[int(np.argmax(p))] in talk and tests[i]["turns"][1:]:
        q = P_last[i]
        if q.max() >= floor and domains[int(np.argmax(q))] not in talk:
            p = q
    return [domains[d] for d in clf_pick(p, floor, ratio)]


# --- Scoring: what answers first (a domain without a package, or none, is the base model).
def answered(picked):
    picked = [d for d in picked if d in packaged]
    return picked[0] if picked else "base"


def evaluate(route, half=None):
    r = {}
    def acc(name, ok):
        r.setdefault(name, [0, 0])
        r[name][0] += ok
        r[name][1] += 1
    for i, t in enumerate(tests):
        if half is not None and (i % 2 == 0) != half:
            continue
        picked = route(i)
        got = answered(picked)
        s = t["set"]
        if s in ("first", "later", "chat"):
            d = domains[t["d"]]
            want = d if d in packaged else "base"
            acc(s, got == want)
        elif s == "off":
            acc("off", got == "base")
        elif s == "must":
            want = ["base" if (w not in packaged) else w for w in t["to"]]
            acc("must", got in want or any(p in want for p in picked if p in packaged))
        elif s == "test":
            ok = got in t["to"]
            acc("test", ok)
            acc("test:" + t["kind"], ok)
            if t["with"]:
                extra = [w for w in t["with"] if w != got]
                acc("test:with", ok and all(w in picked for w in extra))
        n_pk = len([p for p in picked if p in packaged])
        acc("mixed", n_pk > 1)
    return r


def show(name, r):
    keys = ["first", "later", "chat", "off", "must", "test", "test:with", "mixed"]
    cells = [f"{k} {100 * r[k][0] / r[k][1]:.1f}%" if k not in ("must", "test:with") else f"{k} {r[k][0]}/{r[k][1]}" for k in keys if k in r]
    print(f"{name:34} " + "  ".join(cells))
    kinds = sorted(k for k in r if k.startswith("test:") and k != "test:with")
    print(" " * 35 + "  ".join(f"{k[5:]} {r[k][0]}/{r[k][1]}" for k in kinds))


CS_ctx, CS_last = centroid_scores(ctx), centroid_scores(last)


def route_hybrid(i, t, f, ratio):
    """The classifier says which domain, the centroids whether: the best domain is picked when its nearest centroid
    is at least `t` (or the classifier is at least `f` sure); the next is mixed in at `ratio` of the best's
    probability, if its centroid clears `t` too."""
    p, cs = P_ctx[i], CS_ctx[i]
    joint = lambda p, cs: np.log(p + 1e-6) + LAM * cs
    if domains[int(np.argmax(joint(p, cs)))] in talk and tests[i]["turns"][1:]:
        q, cq = P_last[i], CS_last[i]
        k = int(np.argmax(joint(q, cq)))
        if domains[k] not in talk and cq[k] >= t:
            p, cs = q, cq
    order = np.argsort(-joint(p, cs))
    top = order[0]
    if cs[top] < t and p[top] < f:
        return []
    out = [top]
    if p[order[1]] >= ratio * p[top] and cs[order[1]] >= t:
        out.append(order[1])
    return [domains[d] for d in out]


show("live router (centroids)", evaluate(route_centroids))
show("classifier, no cut-off, no mixing", evaluate(lambda i: route_clf(i, 0.0, 1.01)))
best = None
for t in np.arange(0.25, 0.55, 0.01):
    for f in (0.6, 0.7, 0.8, 0.9, 0.95, 1.01):
        for ratio in (0.5, 0.7, 0.9, 1.01):
            r = evaluate(lambda i: route_hybrid(i, t, f, ratio), half=True)
            u = 2 * r["chat"][0] / r["chat"][1] + r["off"][0] / r["off"][1] - 0.5 * r["mixed"][0] / r["mixed"][1]
            if best is None or u > best[0] + 1e-9:
                best = (u, t, f, ratio)
_, t, f, ratio = best
print(f"hybrid: centroid cut-off {t:.2f}, or classifier sure {f}, mix ratio {ratio} (chosen on the first half of chat-style and off-topic questions)")
name = f"classifier ({'linear' if not HIDDEN else f'hidden {HIDDEN}'}) + centroid cut-off"
show(name, evaluate(lambda i: route_hybrid(i, t, f, ratio)))
show("  second half only", evaluate(lambda i: route_hybrid(i, t, f, ratio), half=False))
show("  live router, second half", evaluate(route_centroids, half=False))
if "--show" in args:
    for i, tt in enumerate(tests):
        if tt["set"] not in ("test", "must"):
            continue
        got = route_hybrid(i, t, f, ratio)
        want = tt["to"] if tt["set"] == "test" else ["base" if w not in packaged else w for w in tt["to"]]
        if answered(got) not in want:
            top = np.argsort(-P_ctx[i])[:3]
            print(f"  [{tt['set']}] {' / '.join(tt['turns'])} → {' + '.join(got) or 'base'} (wanted {' or '.join(want)}; " + ", ".join(f"{domains[d]} {P_ctx[i][d]:.2f}/{CS_ctx[i][d]:.2f}" for d in top) + ")")
if SAVE:
    torch.save({"state": model.state_dict(), "t": t, "f": f, "ratio": ratio, "domains": domains, "hidden": HIDDEN}, SAVE)
