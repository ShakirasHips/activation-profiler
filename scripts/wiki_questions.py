"""A fair fact test for notes (retrieval): the teacher writes questions from documents (Wikipedia articles from
scripts/fetch_wiki.py), so the test doesn't come from the teacher's answers that the answer notes are cut from.

    python3 -I scripts/wiki_questions.py prompts data/wiki/pets data/wiki-qa/pets 400
        -> data/wiki-qa/pets/prompts.jsonl: up to 400 passages (about 900 characters, at most 12 an article), for
           pack-distill with QUESTION_SYSTEM
    python3 -I scripts/wiki_questions.py checks data/wiki-qa/pets
        -> data/wiki-qa/pets/check.jsonl: whether each question is fair, for `yes-no` (-> checked.jsonl)
    python3 -I scripts/wiki_questions.py score runs/facts/fair-checked.jsonl runs/tests/notes-*
        -> each setup's share right, over all questions and over the fair ones
    python3 -I scripts/wiki_questions.py system law
        -> the system prompt for a domain (pets has its own, the others share one about their topic)
    python3 -I scripts/wiki_questions.py tests data/wiki-qa/pets
        -> data/wiki-qa/pets/test.jsonl (pack-test items: prompt, answer) and facts.jsonl (retrieve-eval's question,
           paraphrase, answer, with the passage and its article), from data/wiki-qa/pets/raw/train.jsonl
"""
import json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from domain_facts import json_objects

QUESTION_SYSTEM = (
    "You write a quiz for a pet owner from an encyclopedia passage. Write up to 2 questions that someone who keeps "
    "pets could really ask a chatbot, each answered by one specific fact in the passage: a number, name, date, "
    "quantity, food, symptom, disease or part. Ask in an owner's everyday words, not the passage's: never copy a "
    "phrase of more than three words from it, and don't mention the passage, the article or 'according to'. Each "
    "question must make sense on its own, naming the animal or thing it is about. Leave out facts about history, "
    "people, places or research, and anything that needs the passage to understand. For each give \"question\"; "
    "\"answer\": the short answer, 1 to 4 words copied exactly from the passage; and \"paraphrase\": the same question "
    "asked another way. Write one JSON object a line and nothing else, and nothing at all if the passage has no such "
    "fact.")


# For every other domain: the same rules, about its topic.
QUESTION_SYSTEM_ANY = (
    "You write a quiz from an encyclopedia passage about {topic}. Write up to 2 questions that someone could really "
    "ask a chatbot about {topic}, each answered by one specific fact in the passage: a number, name, date, quantity, "
    "ingredient, part, rule, term or place. Ask in everyday words, not the passage's: never copy a phrase of more "
    "than three words from it, and don't mention the passage, the article or 'according to'. Each question must make "
    "sense on its own, naming the thing it is about. Leave out the history of the subject, people's lives and "
    "research findings, and anything that needs the passage to understand. For each give \"question\"; \"answer\": "
    "the short answer, 1 to 4 words copied exactly from the passage; and \"paraphrase\": the same question asked "
    "another way. Write one JSON object a line and nothing else, and nothing at all if the passage has no such fact.")

TOPICS = {
    "cars": "cars and their repair", "cooking": "cooking and baking", "diy": "home repairs and DIY",
    "finance": "personal finance", "fitness": "exercise and fitness", "gardening": "gardening",
    "law": "everyday law (renting, work, consumer rights, wills)", "parenting": "parenting and child development",
    "travel": "travel", "tech": "computers, phones and the internet",
}


def system(domain):
    return QUESTION_SYSTEM if domain == "pets" else QUESTION_SYSTEM_ANY.format(topic=TOPICS[domain])


def passages(text, chars=900):
    """Paragraphs joined up to about `chars` characters, as maker::split_passages does."""
    out, cur = [], ""
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        if cur and len(cur) + len(para) + 1 > chars:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{para}" if cur else para
    if cur:
        out.append(cur)
    return [p for p in out if len(p) >= 200]


def prompts(docs, out, n, per_article=12):
    rng = random.Random("wiki-questions")
    picked = []
    for f in sorted(os.listdir(docs)):
        text = open(os.path.join(docs, f)).read()
        title, body = text.split("\n", 1)
        ps = passages(body)
        rng.shuffle(ps)
        picked += [(title.strip(), p) for p in ps[:per_article]]
    rng.shuffle(picked)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "prompts.jsonl"), "w") as f:
        for title, p in picked[:n]:
            f.write(json.dumps({"messages": [{"role": "user", "content": f"Passage from the article \"{title}\":\n{p}"}]}) + "\n")
    print(f"{min(n, len(picked))} of {len(picked)} passages", file=sys.stderr)


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def tests(root):
    test, facts, seen = [], [], set()
    bad = {"no json": 0, "fields": 0, "answer not in passage": 0, "answer in question": 0, "long answer": 0, "copied": 0, "repeat": 0}
    for l in open(os.path.join(root, "raw", "train.jsonl")):
        m = json.loads(l)["messages"]
        prompt, reply = m[0]["content"], m[1]["content"]
        title = re.match(r'Passage from the article "(.*)":', prompt).group(1)
        passage = prompt.split("\n", 1)[1]
        objects = json_objects(reply)
        if not objects and reply.strip() not in ("", "{}", "[]"):
            bad["no json"] += 1
        for x in objects:
            if not all(isinstance(x.get(k), str) and x[k].strip() for k in ("question", "answer", "paraphrase")):
                bad["fields"] += 1
                continue
            q, a, p = x["question"].strip(), x["answer"].strip().rstrip("."), x["paraphrase"].strip()
            if a.lower() not in passage.lower():
                bad["answer not in passage"] += 1
                continue
            aw = words(a)
            if not aw or set(aw) <= set(words(q)) or set(aw) <= set(words(p)):
                bad["answer in question"] += 1
                continue
            if len(aw) > 4:
                bad["long answer"] += 1
                continue
            # Five words in a row from the passage: the question was copied, which makes finding the note too easy.
            pw, qw = " ".join(words(passage)), words(q)
            if any(" ".join(qw[i:i + 5]) in pw for i in range(len(qw) - 4)):
                bad["copied"] += 1
                continue
            if q.lower() in seen:
                bad["repeat"] += 1
                continue
            seen.add(q.lower())
            i = len(test) + 1
            test.append({"id": f"wiki-{i}", "prompt": q, "answer": a})
            facts.append({"question": q, "paraphrase": p, "answer": a, "article": title, "passage": passage})
    for name, items in (("test", test), ("facts", facts)):
        with open(os.path.join(root, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps(i) + "\n" for i in items)
    print(f"{len(test)} questions; left out {bad}", file=sys.stderr)


CHECK = """A quiz question was written from this encyclopedia passage:
\"\"\"{passage}\"\"\"

Question: {question}
Answer: {answer}

Does the question make sense on its own, as something a person could ask, and is this answer, as given, correct \
and complete for it according to the passage?"""


def checks(root):
    """<root>/check.jsonl: for `yes-no`, whether each question of facts.jsonl is a fair one (some are not: "How many
    solutions are there for exhaust heat management?" -> "One"). Lines are in test.jsonl's order, with its id."""
    facts = [json.loads(l) for l in open(os.path.join(root, "facts.jsonl"))]
    with open(os.path.join(root, "check.jsonl"), "w") as f:
        for i, x in enumerate(facts):
            f.write(json.dumps({"id": f"wiki-{i + 1}", "prompt": CHECK.format(passage=x["passage"], question=x["question"], answer=x["answer"])}) + "\n")
    print(f"{len(facts)} checks", file=sys.stderr)


def score(checked, dirs):
    """Share right for each setup of pack-test folders (`runs/tests/<name>-<domain>`, each setup's <setup>.jsonl),
    over all questions and over the fair ones only (`checked`: yes-no's output on the checks, with their domain).
    A folder's domain is its name after the last "-"."""
    fair = {(r["domain"], r["id"]): r["yes"] >= 0.5 for r in map(json.loads, open(checked))}
    totals = {}
    for d in dirs:
        domain = os.path.basename(d.rstrip("/")).rsplit("-", 1)[-1]
        setups = json.load(open(os.path.join(d, "test.json")))["setups"]
        cells = []
        for setup in setups:
            rows = [json.loads(l) for l in open(os.path.join(d, setup + ".jsonl"))]
            right = lambda rs: 100 * sum(sum(r["scores"]) / len(r["scores"]) for r in rs) / max(1, len(rs))
            ok = [r for r in rows if fair.get((domain, r["id"]))]
            cells.append(f"{setup} {right(rows):.1f}/{right(ok):.1f}")
            key = setup.replace(domain, "pkg")
            t = totals.setdefault(key, [0, 0, 0.0, 0.0])
            t[0] += len(rows); t[1] += len(ok); t[2] += right(rows) * len(rows); t[3] += right(ok) * len(ok)
        n_ok = sum(1 for (dd, _), v in fair.items() if dd == domain and v)
        print(f"{domain:10} fair {n_ok:4} of {sum(1 for dd, _ in fair if dd == domain):4}:  " + "   ".join(cells))
    print("all:       " + "   ".join(f"{k} {t[2] / max(1, t[0]):.1f}/{t[3] / max(1, t[1]):.1f}" for k, t in totals.items()))
    print("(right %, all questions / fair ones)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prompts":
        prompts(args[0], args[1], int(args[2]))
    elif cmd == "tests":
        tests(args[0])
    elif cmd == "score":
        score(args[0], args[1:])
    elif cmd == "checks":
        checks(args[0])
    elif cmd == "system":
        print(system(args[0] if args else "pets"))
    else:
        sys.exit(__doc__)
