"""Training data aimed at better judged answers, for a domain's package (runs/logs/improve-pilot.sh):

- more questions: the teacher writes new ones in the style of the domain's own (qgen-prompts, questions);
- best of several: the teacher answers each question several times, the judge rates them, and only the best is
  trained on (repeat, to-answers, best);
- preference pairs: the package answers training questions twice, the judge rates both (pairs, for pack-dpo);
- instruction pairs: the package answers questions with format instructions twice, and where one reply follows every
  instruction (IFEval's checker, strict) and the other doesn't, the one that does is chosen (if-pairs; needs lm_eval,
  so run it with runs/venv/bin/python);
- corrections: the teacher rewrites the package's own answers (correct-prompts, corrections);
- notes pairs: the package answers fact questions with notes (pack-answer --notes) several times, and a reply that
  says the question's answer is chosen over one that doesn't, the prompt being the question with its notes
  (notes-pairs; the questions and answers from wiki_questions.py's facts.jsonl).

    python3 -I scripts/improve_data.py qgen-prompts travel 200 data/improve/travel/qgen.jsonl
    python3 -I scripts/improve_data.py questions travel data/improve/travel/qgen/train.jsonl data/improve/travel/new.jsonl 1500
    python3 -I scripts/improve_data.py repeat data/improve/travel/ask.jsonl data/improve/travel/ask3.jsonl 3
    python3 -I scripts/improve_data.py to-answers travel data/improve/travel/best3/train.jsonl data/improve/travel/best3.jsonl
    python3 -I scripts/improve_data.py best data/improve/travel/best3.jsonl data/improve/travel/best.jsonl
    python3 -I scripts/improve_data.py pairs runs/answers/own2-travel.jsonl data/improve/travel/pairs.jsonl 1.0
    runs/venv/bin/python -I scripts/improve_data.py if-pairs runs/answers/if2-tech.jsonl data/domains-if/tech/instructions.jsonl data/improve/tech/if-pairs.jsonl
    python3 -I scripts/improve_data.py notes-pairs runs/answers/notes4-cooking.jsonl data/wiki-qa-train/cooking/facts.jsonl data/improve/cooking/notes-pairs.jsonl
    python3 -I scripts/improve_data.py correct-prompts runs/answers/own1-travel.jsonl data/improve/travel/correct-in.jsonl
    python3 -I scripts/improve_data.py corrections data/improve/travel/correct/train.jsonl data/improve/travel/corrected.jsonl
    python3 -I scripts/improve_data.py system qgen|correct travel
"""
import collections, json, os, random, re, sys

QGEN_SYSTEM = (
    "You write realistic questions that people post to an online {domain} forum. You are shown some real ones. Write "
    "10 new questions, each about a different situation from the examples and from each other, in the same style: "
    "written by the person asking, with their own situation and details, some short and some several sentences long. "
    "Separate the questions with a line holding only ---. Write nothing else.")

CORRECT_SYSTEM = (
    "You improve answers written by a small AI assistant. You are given a question and the assistant's draft answer. "
    "Write the answer the assistant should have given: keep what the draft gets right, fix anything wrong, vague or "
    "off the point, and add what is missing. Answer directly with accurate, practical information in plain language, "
    "in under 200 words. Don't refuse and don't open with disclaimers. Write only the improved answer, without "
    "mentioning the draft.")

NAMES = {"diy": "home improvement (DIY)", "cars": "car repair and maintenance", "pets": "pet care", "law": "legal advice",
         "finance": "personal finance", "smalltalk": "casual conversation"}


def conversations(path):
    return [json.loads(l)["messages"] for l in open(path) if l.strip()]


def first_questions(path):
    return [m[0]["content"].strip() for m in conversations(path) if m and m[0]["role"] == "user"]


def write(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def user(q):
    return {"messages": [{"role": "user", "content": q}]}


def qgen_prompts(domain, n, out):
    qs = [q for q in first_questions(f"data/teacher/{domain}/train.jsonl") if 40 <= len(q) <= 1200]
    rng = random.Random(f"qgen-{domain}")
    rows = []
    for _ in range(n):
        ex = rng.sample(qs, 5)
        rows.append(user("Real questions:\n\n" + "\n---\n".join(ex)))
    write(out, rows)
    print(f"{n} prompts from {len(qs)} questions", file=sys.stderr)


def questions(domain, gen, out, n):
    known = {q.lower() for f in ("train", "eval") for q in first_questions(f"data/teacher/{domain}/{f}.jsonl")}
    seen, new = set(), []
    for m in conversations(gen):
        for q in m[1]["content"].split("---"):
            q = re.sub(r"^\s*(\d+[.)]|question\s*\d*:)\s*", "", q.strip(), flags=re.I).strip()
            if not 30 <= len(q) <= 1500 or q.lower() in known or q.lower() in seen or q.lower().startswith(("real questions", "here are")):
                continue
            seen.add(q.lower())
            new.append(q)
    random.Random(f"new-{domain}").shuffle(new)
    write(out, [user(q) for q in new[:n]])
    print(f"{len(new)} new questions, {min(n, len(new))} kept", file=sys.stderr)


def repeat(src, out, k):
    write(out, [r for r in map(json.loads, open(src)) for _ in range(k)])


def to_answers(domain, distilled, out):
    write(out, [{"domain": domain, "question": m[0]["content"], "answer": m[1]["content"], "package": None, "score": None}
                for m in conversations(distilled) if len(m) >= 2])


def judged(path):
    by = collections.defaultdict(list)
    for x in map(json.loads, open(path)):
        if x.get("score") is not None:
            by[x["question"]].append(x)
    return by


def best(src, out):
    by = judged(src)
    rows, all_, top = [], [], []
    for q, xs in by.items():
        b = max(xs, key=lambda x: x["score"])
        all_ += [x["score"] for x in xs]
        top.append(b["score"])
        rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": b["answer"]}]})
    write(out, rows)
    print(f"{len(rows)} questions: mean of every answer {sum(all_) / len(all_):.2f}, of the best {sum(top) / len(top):.2f}", file=sys.stderr)


def pairs(src, out, gap):
    by = judged(src)
    rows, gaps = [], []
    for q, xs in by.items():
        if len(xs) < 2 or len(q) > 1500:
            continue
        hi, lo = max(xs, key=lambda x: x["score"]), min(xs, key=lambda x: x["score"])
        if hi["score"] - lo["score"] >= gap and hi["answer"].strip() and lo["answer"].strip():
            rows.append({"domain": hi["domain"], "question": q, "chosen": hi["answer"], "rejected": lo["answer"]})
            gaps.append(hi["score"] - lo["score"])
    write(out, rows)
    print(f"{len(rows)} pairs of {len(by)} questions (gap at least {gap}; mean gap {sum(gaps) / max(len(gaps), 1):.2f})", file=sys.stderr)


def if_pairs(src, specs, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from score_ifeval import checker

    utils = checker()
    spec = {s["prompt"]: s for s in map(json.loads, open(specs))}
    by = collections.defaultdict(list)
    for x in map(json.loads, open(src)):
        s = spec.get(x["question"])
        if s and x["answer"].strip():
            ex = utils.InputExample(key=0, instruction_id_list=s["instruction_id_list"], prompt=x["question"], kwargs=s["kwargs"])
            by[x["question"]].append((utils.test_instruction_following_strict(ex, x["answer"]).follow_all_instructions, x))
    rows, follows = [], [ok for xs in by.values() for ok, _ in xs]
    for q, xs in by.items():
        good, bad = [x for ok, x in xs if ok], [x for ok, x in xs if not ok]
        if good and bad and len(q) <= 1500:
            rows.append({"domain": good[0]["domain"], "question": q, "chosen": good[0]["answer"], "rejected": bad[0]["answer"]})
    write(out, rows)
    print(f"{len(rows)} pairs of {len(by)} questions; {100 * sum(follows) / max(len(follows), 1):.0f}% of replies follow every instruction", file=sys.stderr)


def says(reply, answer):
    """Whether `answer` appears in `reply` as whole words, as pack-test checks a text answer."""
    return re.search(r"(?<![a-z0-9])" + re.escape(answer.lower()) + r"(?![a-z0-9])", reply.lower()) is not None


def notes_pairs(src, facts, out, per_question=2):
    answer = {f["question"]: f["answer"] for f in map(json.loads, open(facts))}
    by = collections.defaultdict(list)
    for x in map(json.loads, open(src)):
        # pack-dpo reads 768 tokens a pair, so prompts over about 1,500 characters would leave no room for a reply.
        if x["question"] in answer and x.get("asked") and x["answer"].strip() and len(x["asked"]) <= 1500:
            by[x["question"]].append(x)
    rows, right = [], []
    for q, xs in by.items():
        good = [x for x in xs if says(x["answer"], answer[q])]
        bad = [x for x in xs if not says(x["answer"], answer[q])]
        right += [1] * len(good) + [0] * len(bad)
        # The shortest right reply against the longest wrong ones: the package's habit is to run on past the note.
        good.sort(key=lambda x: len(x["answer"]))
        bad.sort(key=lambda x: -len(x["answer"]))
        for g, b in list(zip(good, bad))[:per_question]:
            rows.append({"domain": g["domain"], "question": g["asked"], "chosen": g["answer"], "rejected": b["answer"]})
    write(out, rows)
    print(f"{len(rows)} pairs of {len(by)} questions; {100 * sum(right) / max(len(right), 1):.0f}% of replies right", file=sys.stderr)


def correct_prompts(src, out):
    rows = [user(f"Question:\n{x['question']}\n\nDraft answer:\n{x['answer']}") for x in map(json.loads, open(src))
            if x["answer"].strip() and len(x["question"]) <= 1500]
    write(out, rows)
    print(f"{len(rows)} drafts to improve", file=sys.stderr)


def corrections(distilled, out):
    rows = []
    for m in conversations(distilled):
        if len(m) < 2:
            continue
        q = m[0]["content"].split("\n\nDraft answer:\n")[0].removeprefix("Question:\n")
        rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": m[1]["content"].strip()}]})
    write(out, rows)
    print(f"{len(rows)} corrected answers", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "qgen-prompts":
        qgen_prompts(a[0], int(a[1]), a[2])
    elif cmd == "questions":
        questions(a[0], a[1], a[2], int(a[3]))
    elif cmd == "repeat":
        repeat(a[0], a[1], int(a[2]))
    elif cmd == "to-answers":
        to_answers(a[0], a[1], a[2])
    elif cmd == "best":
        best(a[0], a[1])
    elif cmd == "pairs":
        pairs(a[0], a[1], float(a[2]))
    elif cmd == "if-pairs":
        if_pairs(a[0], a[1], a[2])
    elif cmd == "notes-pairs":
        notes_pairs(a[0], a[1], a[2])
    elif cmd == "correct-prompts":
        correct_prompts(a[0], a[1])
    elif cmd == "corrections":
        corrections(a[0], a[1])
    elif cmd == "system":
        print(QGEN_SYSTEM.format(domain=NAMES.get(a[1], a[1])) if a[0] == "qgen" else CORRECT_SYSTEM)
    else:
        sys.exit(__doc__)
