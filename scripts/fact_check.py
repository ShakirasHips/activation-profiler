"""Fact check: how much of what an answer says is true. The judge rates an answer as a whole (correct, helpful,
clear) with nothing to check it against, and rated made-up law well. Here a model first lists the factual claims an
answer makes, each as a sentence that stands on its own, and then is asked about each claim alone whether it is
true (`yes-no`: the chance of Yes, one forward pass). Asked about a whole answer at once, both Llama-3.1-8B and
Qwen3-8B passed nearly everything ("a reverse fly machine strengthens the lats", invented studies).

    python3 -I scripts/fact_check.py claims runs/facts/claims.jsonl runs/answers/q4-base.jsonl ...
    QUANT=q8 activation-profiler pack-distill --gpu --model Qwen/Qwen3-8B --train runs/facts/claims.jsonl:100000 \
        --system "$(python3 -I scripts/fact_check.py system)" --temperature 0 --max-tokens 600 --max-prompt 2400 \
        --batch 16 --out runs/facts/claims
    python3 -I scripts/fact_check.py verify runs/facts/claims.jsonl runs/facts/claims/train.jsonl runs/facts/verify.jsonl
    QUANT=q8 activation-profiler yes-no --gpu --model Qwen/Qwen3-8B --prompts runs/facts/verify.jsonl \
        --out runs/facts/verified.jsonl
    python3 -I scripts/fact_check.py score-claims runs/facts/verify.jsonl runs/facts/verified.jsonl 20 --first q4-base.jsonl

`pairs <answers> <verify.jsonl> <verified.jsonl> <out>` makes DPO pairs from a judged `pack-answer` file with two
replies a question that went through the same steps: the reply with fewer false claims is chosen, if it isn't
judged much worse and doesn't just say less. `claims` takes `pack-answer` files (domain, question, answer) and writes one prompt a reply, plus a `.keys` file
naming each one's file, domain and question. `score-claims` reports, for each file, the claims a reply makes, the chance
each is true, and how many are more likely false than true, by domain and over all, with the change against the
`--first` file on the same questions (95% bootstrap intervals over questions), and with a number, that many of the
least likely claims and a random sample. Results are in docs/packages.md. The older one-pass check (`prompts`, a
claim list marked OK/WRONG/UNSURE, with the 8B's answer and Wikipedia passages as help) is kept for comparison.
"""
import json, math, os, random, re, sys
from collections import Counter, defaultdict

SYSTEM = (
    "You check answers written by a small AI model for factual errors. Small models often sound sure while being "
    "wrong: invented names, products and laws, wrong numbers, mixed-up terms, and advice that sounds sensible but "
    "doesn't work. Check every claim critically, against what you know.")

CHECK = """Question someone asked:
\"\"\"{question}\"\"\"

An expert's answer, for reference (it may be incomplete or have errors of its own):
\"\"\"{reference}\"\"\"

Encyclopedia passages that may or may not be relevant:
{passages}

The answer to check:
\"\"\"{answer}\"\"\"

List the factual claims the answer to check makes: statements of fact, numbers, names, dates, laws and rules, and \
advice given as what works or what is safe. Leave out sympathy, opinions, questions back, and anything that only \
repeats the question. Count a claim once. Write one line for each, in this form:
OK: <the claim, in a few words>
WRONG: <the claim, in a few words> -> <what is true instead>
UNSURE: <the claim, in a few words>
A claim is OK if it is true as stated, WRONG if it is false, made up, misleading, or advice that is unsafe or \
wouldn't work, and UNSURE if you can't tell. A claim isn't wrong just because the reference or the passages don't \
mention it. Write only these lines. If the answer makes no factual claims, write NONE.{suffix}"""

CLAIMS = """Someone asked:
\"\"\"{question}\"\"\"

They got this answer:
\"\"\"{answer}\"\"\"

List the claims about the world this answer makes that could be checked: facts, numbers, names, dates, laws and \
rules, and advice stated as what works, what is safe or what to do. Write each as the fact itself, in one plain \
sentence that makes sense on its own, as an encyclopedia would ("Canine distemper is caused by a virus."), naming \
what it is about. Never write "The answer says", "Claim:" or "The person". Leave out what the person said about \
their own situation, sympathy, opinions, questions back and offers of help. At most 15, the most important first. \
One a line and nothing else; if there are none, write NONE.{suffix}"""

VERIFY = """Someone asked: "{question}"

Is this statement true, as a general fact or piece of advice?
"{claim}"

Answer No if it is false, made up, or misleading, and Yes if it is true."""

KIND = """Someone asked: "{question}"

Is this statement a general fact or piece of advice, rather than something about this person's own situation, \
or about what an email, text or passage says?
"{claim}\""""

# Domains about wording, not facts: writing help and small talk.
NO_FACTS = {"writing", "smalltalk"}

WORD = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in on for is are was were be been it its this that with as at by from you your i "
           "my me we our they their he she his her not no do does did can could should would will have has had if "
           "but so what how why when where which who there than then them these those any some all".split())


def words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def passages(folder, size=600):
    """Each article's paragraphs, joined into pieces of about `size` characters, with the article's title."""
    out = []
    for name in sorted(os.listdir(folder)):
        lines = open(os.path.join(folder, name)).read().splitlines()
        title, piece = lines[0].strip(), ""
        for para in (l.strip() for l in lines[1:]):
            if not para:
                continue
            if piece and len(piece) + len(para) > size:
                out.append((title, piece))
                piece = ""
            piece = f"{piece} {para}".strip()
            while len(piece) > 2 * size:  # one long paragraph: cut at a sentence end
                cut = piece.rfind(". ", 0, size + size // 2)
                cut = cut + 1 if cut > size // 2 else size
                out.append((title, piece[:cut].strip()))
                piece = piece[cut:].strip()
        if piece:
            out.append((title, piece))
    return out


class Bm25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [Counter(words(f"{t} {p}")) for t, p in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, query, k):
        q = set(words(query))
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for s, i in scores[:k] if s > 0]


def clip(text, n):
    text = text.strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def references():
    """The 8B's answer to each held-out question, by domain and question."""
    out = {}
    for d in os.listdir("data/teacher"):
        p = os.path.join("data/teacher", d, "eval.jsonl")
        if os.path.isfile(p):
            for l in open(p):
                m = json.loads(l)["messages"]
                u = next((x["content"] for x in m if x["role"] == "user"), None)
                a = next((x["content"] for x in m if x["role"] == "assistant"), None)
                if u and a:
                    out[(d, u)] = a
    return out


def prompts(out, files, k=3, suffix=""):
    refs, stores, rows, keys = references(), {}, [], []
    for f in files:
        for l in open(f):
            r = json.loads(l)
            d, q, a = r["domain"], r["question"], r.get("answer") or ""
            ref = refs.get((d, q))
            if ref is None or not a.strip():
                continue
            if d not in stores:
                folder = os.path.join("data/wiki", d)
                docs = passages(folder) if os.path.isdir(folder) else []
                stores[d] = (docs, Bm25(docs) if docs else None)
            docs, index = stores[d]
            found = index.top(f"{q[:600]} {a}", k) if index else []
            text = "\n".join(f"- ({docs[i][0]}) {docs[i][1]}" for i in found) or "(none)"
            content = CHECK.format(question=clip(q, 1200), reference=clip(ref, 1600), passages=text, answer=clip(a, 2400), suffix=suffix)
            rows.append({"messages": [{"role": "user", "content": content}]})
            keys.append({"file": os.path.basename(f), "domain": d, "question": q})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    with open(out + ".keys", "w") as fo:
        for kk in keys:
            fo.write(json.dumps(kk) + "\n")
    print(f"{len(rows)} checks from {len(files)} files", file=sys.stderr)


def claim_prompts(out, files, suffix=" /no_think"):
    rows, keys = [], []
    for f in files:
        for i, l in enumerate(open(f)):
            r = json.loads(l)
            a = (r.get("answer") or "").strip()
            if not a or r["domain"] in NO_FACTS:
                continue
            rows.append({"messages": [{"role": "user", "content": CLAIMS.format(question=clip(r["question"], 1200), answer=clip(a, 2400), suffix=suffix)}]})
            # `i`, the reply's line in its file, tells apart several replies to one question.
            keys.append({"file": os.path.basename(f), "domain": r["domain"], "question": r["question"], "i": i})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in rows)
    with open(out + ".keys", "w") as fo:
        fo.writelines(json.dumps(k) + "\n" for k in keys)
    print(f"{len(rows)} replies from {len(files)} files", file=sys.stderr)


def claim_lines(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    out = []
    for l in text.splitlines():
        l = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip()
        if len(l) >= 8 and l.upper() != "NONE" and not re.match(r"(here are|the answer|factual claim|claim\b|the person)", l, re.I):
            out.append(l)
    return out[:15]


def verify_prompts(prompt_file, gen_file, out, done=None):
    """With `done` (an earlier yes-no output), claims it already checked are written there's way to `out`'s
    -verified file too, so only new prompts need yes-no."""
    keys = [json.loads(l) for l in open(prompt_file + ".keys")]
    content = [json.loads(l)["messages"][0]["content"] for l in open(prompt_file)]
    # Two files can hold the same reply to a question (pack-answer samples alike when the prompt is the same, as
    # with and without notes where none were found): pack-distill answers that prompt once, and it counts for both.
    key_of = defaultdict(list)
    for c, k in zip(content, keys):
        key_of[c].append(k)
    n, rows = 0, []
    for l in open(gen_file):
        m = json.loads(l)["messages"]
        for k in key_of.get(m[0]["content"], []):
            n += 1
            claims = claim_lines(m[1]["content"])
            if not claims:  # a reply that claims nothing still counts, as one with no claims
                rows.append({**k, "claim": None})
            q = clip(k["question"].split("\n", 1)[0], 300)
            for c in claims:
                rows.append({**k, "claim": c, "prompt": VERIFY.format(question=q, claim=c), "kind": KIND.format(question=q, claim=c)})
    if done:
        yes = {r["prompt"]: r["yes"] for r in map(json.loads, open(done))}
        with open(out.replace(".jsonl", "-verified.jsonl"), "w") as fo:
            fo.writelines(json.dumps({**r, "yes": yes[r["prompt"]]}) + "\n" for r in rows if r["claim"] and r["prompt"] in yes)
        print(f"{sum(1 for r in rows if r['claim'] and r['prompt'] not in yes)} claims not checked before", file=sys.stderr)
    with open(out, "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in rows if r["claim"])
    # The same claims asked whether they are general facts or advice (`kind`), to leave out the rest.
    with open(out.replace(".jsonl", "-kind.jsonl"), "w") as fo:
        fo.writelines(json.dumps({**r, "prompt": r["kind"]}) + "\n" for r in rows if r["claim"])
    with open(out + ".empty", "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in rows if not r["claim"])
    print(f"{sum(1 for r in rows if r['claim'])} claims from {n} replies", file=sys.stderr)


def fact_pairs(answers, verify, verified, out, max_drop=0.5):
    """DPO pairs from `answers` (pack-answer with several samples a question, judged), checked by `claims`, `verify`
    and `yes-no`: of two replies to a question, the one with fewer false claims is chosen, if the judge rates it no
    more than `max_drop` lower and it makes no fewer true claims than one less than the other, so a reply doesn't
    win just by saying less."""
    name = os.path.basename(answers)
    rows = [json.loads(l) for l in open(answers)]
    true, false = Counter(), Counter()
    for r in map(json.loads, open(verified)):
        if r["file"] == name:
            (true if r["yes"] >= 0.5 else false)[r["i"]] += 1
    checked = {r["i"] for r in map(json.loads, open(verified)) if r["file"] == name}
    checked |= {r["i"] for r in map(json.loads, open(verify + ".empty")) if r["file"] == name}
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if i in checked and r.get("score") is not None and r["answer"].strip() and len(r["question"]) <= 1500:
            by[(r["domain"], r["question"])].append(i)
    out_rows, n = [], 0
    for (d, q), idx in by.items():
        if len(idx) < 2:
            continue
        n += 1
        a, b = sorted(idx[:2], key=lambda i: false[i])
        if false[a] < false[b] and rows[a]["score"] >= rows[b]["score"] - max_drop and true[a] >= true[b] - 1:
            out_rows.append({"domain": d, "question": q, "chosen": rows[a]["answer"], "rejected": rows[b]["answer"],
                             "false": [false[a], false[b]], "true": [true[a], true[b]]})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in out_rows)
    fewer = sum(r["false"][1] - r["false"][0] for r in out_rows) / max(1, len(out_rows))
    print(f"{len(out_rows)} pairs of {n} questions (the chosen reply {fewer:.1f} false claims fewer)", file=sys.stderr)


def score_claims(verify, verified, show=0, first=None, kind=False):
    """`verify`: what `verify` wrote (its .empty file lists the replies with no claims); `verified`: yes-no's output
    for it. `first`: the file the others are compared with. With `kind`, claims less likely general facts or advice
    than not (from yes-no on the -kind file) are left out; that filter isn't used, since it also left out plain
    facts asked about in someone's situation ("Aphids can cause significant stress to the plant.": 0.00), 65% of
    all claims."""
    per = defaultdict(lambda: defaultdict(list))  # file -> (domain, question) -> each claim's chance of being true
    rows = [json.loads(l) for l in open(verified)]
    kept = rows
    if kind:
        kinds = [json.loads(l)["yes"] for l in open(verified.replace(".jsonl", "-kind.jsonl"))]
        kept = [r for r, k in zip(rows, kinds) if k >= 0.5]
        print(f"{len(kept)} of {len(rows)} claims are general facts or advice")
    for r in kept:
        per[r["file"]][(r["domain"], r["question"])].append(r["yes"])
    for r in rows:
        per[r["file"]].setdefault((r["domain"], r["question"]), [])
    for l in open(verify + ".empty"):
        r = json.loads(l)
        per[r["file"]].setdefault((r["domain"], r["question"]), [])
    files = sorted(per, key=lambda f: f != first)
    domains = sorted({d for f in per for d, _ in per[f]})

    def stats(f, dom=None):
        rs = [ps for (d, _), ps in per[f].items() if dom is None or d == dom]
        if not rs:
            return None
        allp = [p for ps in rs for p in ps]
        return {"n": len(rs), "claims": len(allp) / len(rs), "true": sum(allp) / max(1, len(allp)),
                "false": sum(p < 0.5 for p in allp) / len(rs), "share": sum(p < 0.5 for p in allp) / max(1, len(allp)),
                "any": sum(any(p < 0.5 for p in ps) for ps in rs) / len(rs)}

    print(f"{'':>22} {'replies':>7} {'claims':>7} {'P(true)':>8} {'false/reply':>11} {'false share':>11} {'any false':>9}")
    for f in files:
        s = stats(f)
        print(f"{f[:22]:>22} {s['n']:>7} {s['claims']:>7.2f} {s['true']:>8.3f} {s['false']:>11.2f} {s['share']:>10.1%} {s['any']:>9.1%}")
    first = files[0]
    for f in files[1:]:
        common = [k for k in per[f] if k in per[first]]
        if not common:
            continue
        fl = lambda ps: sum(p < 0.5 for p in ps)
        dw = [fl(per[f][k]) - fl(per[first][k]) for k in common]
        lo, hi = bootstrap(dw)
        # The false share over the common questions, and its change, by a bootstrap over questions.
        share = lambda g, ks: sum(fl(per[g][k]) for k in ks) / max(1, sum(len(per[g][k]) for k in ks))
        rng = random.Random(0)
        ds = sorted(share(f, b) - share(first, b) for b in ([rng.choice(common) for _ in common] for _ in range(1000)))
        print(f"{f} against {first} ({len(common)} questions): false claims a reply {sum(dw) / len(dw):+.2f} [{lo:+.2f}, {hi:+.2f}], "
              f"false share {share(f, common) - share(first, common):+.1%} [{ds[25]:+.1%}, {ds[974]:+.1%}]")
    print(f"\nFalse share by domain (claims more likely false than true):")
    print(f"{'':>10} " + " ".join(f"{f[:14]:>14}" for f in files))
    for d in domains:
        cells = []
        for f in files:
            s = stats(f, d)
            cells.append(f"{s['share']:>8.1%} {s['false']:>4.1f}f" if s else f"{'':>14}")
        print(f"{d:>10} " + " ".join(cells))
    if show:
        rows = sorted(kept, key=lambda r: r["yes"])
        rng = random.Random(2)
        print("\nLeast likely true:")
        for r in rows[:show]:
            print(f"  {r['yes']:.3f} [{r['file'][:12]} {r['domain']}] {r['claim']}")
        print("Random:")
        for r in rng.sample(rows, min(show, len(rows))):
            print(f"  {r['yes']:.3f} [{r['file'][:12]} {r['domain']}] {r['claim']}")


LINE = re.compile(r"^\s*(?:[-*\d.)]+\s*)?(OK|WRONG|UNSURE)\s*:", re.I)


def labels(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    c = Counter()
    for l in text.splitlines():
        m = LINE.match(l)
        if m:
            c[m.group(1).upper()] += 1
    return c


def bootstrap(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def score(prompt_file, check_file, show=0):
    keys = [json.loads(l) for l in open(prompt_file + ".keys")]
    content = [json.loads(l)["messages"][0]["content"] for l in open(prompt_file)]
    key_of = {c: k for c, k in zip(content, keys)}
    got = {}
    for l in open(check_file):
        m = json.loads(l)["messages"]
        k = key_of.get(m[0]["content"])
        if k:
            got[(k["file"], k["domain"], k["question"])] = labels(m[1]["content"])
    files = list(dict.fromkeys(k["file"] for k in keys))
    print(f"{len(got)} of {len(keys)} checks written\n")
    # Per reply: claims, wrong, and whether any is wrong; error share is wrong / (ok + wrong) over a group.
    per = defaultdict(dict)
    for (f, d, q), c in got.items():
        per[f][(d, q)] = c
    domains = sorted({d for f in per for d, _ in per[f]})

    def summary(f, dom=None):
        cs = [c for (d, _), c in per[f].items() if dom is None or d == dom]
        if not cs:
            return None
        ok, wrong, unsure = (sum(c[x] for c in cs) for x in ("OK", "WRONG", "UNSURE"))
        return {"n": len(cs), "claims": (ok + wrong + unsure) / len(cs), "right": ok / len(cs), "wrong": wrong / len(cs),
                "share": wrong / max(1, ok + wrong), "any": sum(c["WRONG"] > 0 for c in cs) / len(cs)}

    print(f"{'':>22} {'replies':>7} {'claims':>7} {'right':>6} {'wrong':>6} {'wrong share':>11} {'any wrong':>9}")
    for f in files:
        s = summary(f)
        if s:
            print(f"{f[:22]:>22} {s['n']:>7} {s['claims']:>7.2f} {s['right']:>6.2f} {s['wrong']:>6.2f} {s['share']:>10.1%} {s['any']:>9.1%}")
    first = files[0]
    for f in files[1:]:
        common = [k for k in per[f] if k in per[first]]
        if not common:
            continue
        dw = [per[f][k]["WRONG"] - per[first][k]["WRONG"] for k in common]
        dr = [per[f][k]["OK"] - per[first][k]["OK"] for k in common]
        lo, hi = bootstrap(dw)
        lo2, hi2 = bootstrap(dr)
        print(f"{f} against {first} ({len(common)} questions): wrong claims a reply {sum(dw) / len(dw):+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}], right ones {sum(dr) / len(dr):+.2f} [{lo2:+.2f}, {hi2:+.2f}]")
    print(f"\nWrong share by domain (wrong / (right + wrong)):")
    print(f"{'':>10} " + " ".join(f"{f[:14]:>14}" for f in files))
    for d in domains:
        cells = []
        for f in files:
            s = summary(f, d)
            cells.append(f"{s['share']:>8.1%} {s['wrong']:>4.1f}w" if s else f"{'':>14}")
        print(f"{d:>10} " + " ".join(cells))
    if show:
        rng = random.Random(1)
        rows = [json.loads(l)["messages"] for l in open(check_file)]
        for m in rng.sample(rows, min(show, len(rows))):
            k = key_of.get(m[0]["content"], {})
            ans = m[0]["content"].split("The answer to check:\n\"\"\"", 1)[-1].split("\"\"\"", 1)[0]
            print(f"\n=== {k.get('file')} / {k.get('domain')}: {clip(k.get('question', ''), 160)}\n--- answer:\n{clip(ans, 700)}\n--- check:\n{m[1]['content']}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "claims":
        claim_prompts(a[0], a[1:])
    elif cmd == "verify":
        verify_prompts(a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    elif cmd == "pairs":
        fact_pairs(a[0], a[1], a[2], a[3])
    elif cmd == "score-claims":
        # score-claims <verify.jsonl> <verified.jsonl> [examples] [--first <file>] [--kind]
        kind = "--kind" in a
        first = a[a.index("--first") + 1] if "--first" in a else None
        a = [x for i, x in enumerate(a) if x != "--kind" and x != "--first" and (i == 0 or a[i - 1] != "--first")]
        score_claims(a[0], a[1], int(a[2]) if len(a) > 2 else 0, first, kind)
    elif cmd == "prompts":
        # --no-think: for a Qwen3 checker, which then answers without thinking first.
        no_think = "--no-think" in a
        a = [x for x in a if x != "--no-think"]
        prompts(a[0], a[1:], suffix=" /no_think" if no_think else "")
    elif cmd == "score":
        score(a[0], a[1], int(a[2]) if len(a) > 2 else 0)
    elif cmd == "system":
        print(SYSTEM)
    else:
        sys.exit(__doc__)
