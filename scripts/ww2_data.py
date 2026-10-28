"""Facts for the Second World War package, written by the teacher from passages of the war's text
(data/knowledge/ww2-wiki.txt: Wikipedia from scripts/fetch_ww2.py, or FineWeb-Edu from scripts/fetch_domain_text.py),
and a fact test to check what the package learned.

A model only learns a fact it can recall if it sees it several times, phrased different ways (Allen-Zhu and Li,
"Physics of Language Models 3.1"), so besides the raw text the package trains on question-and-answer pairs the
teacher writes from passages of it. The test is multiple choice, written by the teacher from other passages, in
two halves: facts from passages the pairs were written from ("qa") and facts only in the raw text ("text").

    python3 -I scripts/ww2_data.py prompts data/knowledge/ww2-wiki.txt data/ww2 8000 300
        -> data/ww2/qa-prompts.jsonl (a passage each, for pack-distill with QA_SYSTEM) and
           test-{qa,text}-prompts.jsonl (300 passages each, with TEST_SYSTEM)
    python3 -I scripts/ww2_data.py qa data/ww2/qa-raw data/teacher-ww2-qa
        -> train.jsonl: one conversation per pair
    python3 -I scripts/ww2_data.py test data/ww2/test-qa-raw data/ww2-test/ww2_facts_qa.jsonl   (and test-text)
        -> pack-mmlu questions: {"context": "Question: ...\\nAnswer:", "choices", "answer"}
    python3 -I scripts/ww2_data.py memo-prompts data/teacher-ww2-qa data/ww2/memo-prompts.jsonl 600
    python3 -I scripts/ww2_data.py memo data/ww2/memo-raw data/ww2-test/ww2_facts_seen.jsonl
        -> the same, on pairs the package trained on, with their questions word for word (MEMO_SYSTEM): whether it
           stored what it saw, apart from whether it answers new questions about it
    python3 -I scripts/ww2_data.py fact-prompts data/ww2 data/ww2/fact-prompts.jsonl
        -> for pack-distill with FACT_SYSTEM: the seen test's 587 pairs (with their short answers) and every pair
           written from the "qa" test's passages
    python3 -I scripts/ww2_data.py facts data/ww2/fact-raw data/ww2/facts
        -> fact-write's facts ({"prompt" with {} for the subject, "subject", "target"}): seen-question.jsonl (the
           seen test's own question), seen-statement.jsonl (a sentence stating it instead) and qa-pairs.jsonl (the
           pairs from the "qa" test's passages, as sentences), plus ww2_facts_seen.jsonl, the seen test's items that
           have a fact, and all.jsonl: every fact once, as the sentence, also as "Question: ...\nAnswer:", and as the
           question asked in a chat
    python3 -I scripts/ww2_data.py train-fact-prompts data/ww2 data/ww2/train-fact-prompts.jsonl 8000
    python3 -I scripts/ww2_data.py train-facts data/ww2/train-fact-raw data/ww2/train-facts.jsonl
        -> facts to train the delta memory on (delta-train --facts), from pairs of passages no test used and none of
           the seen test's questions, so the 954 facts above stay unseen; each with its question in "also"
    python3 -I scripts/ww2_data.py rehearse-prompts data/ww2/train-facts.jsonl data/ww2/rehearse-prompts.jsonl
    python3 -I scripts/ww2_data.py rehearsals data/ww2/rehearse-raw data/ww2/train-rehearsals-8b.jsonl
        -> the teacher's questions and answers about each training fact (REHEARSE_SYSTEM), as delta-rehearse writes
           the 360M's ({"said", "rehearsal"}), for delta-train --rehearsals
    python3 -I scripts/ww2_data.py route data/ww2/facts/all-noch.jsonl data/domains/ww2/route.jsonl
        -> each fact's question as a user turn, which route-build adds to the domain's turns for routing only, so
           short questions about a written fact reach the fact book
"""
import json, os, random, re, sys

QA_SYSTEM = ("You write question-and-answer pairs that teach the facts in a passage from an encyclopedia article. Write 5 "
             "pairs about different facts. Each question must make sense on its own, without the passage: name the people, "
             "places, units, operations and dates, and never mention the passage or the article. Each answer states the fact "
             "in one to three sentences and adds what the passage says that explains it. Use only what the passage says. "
             "Write exactly:\nQ: ...\nA: ...\n\nQ: ...\nA: ...")
TEST_SYSTEM = ("You write multiple-choice quiz questions that test a specific fact stated in a passage from an encyclopedia "
               "article. Write 2 questions about different facts. Each question must make sense on its own, without the "
               "passage: name the people, places, units, operations and dates, and never mention the passage or the article. "
               "Give the correct answer and three wrong answers of the same kind and length that someone who half-knew the "
               "subject might pick. Answers are short (a name, a date, a number or a few words). Write one JSON object per "
               'line and nothing else: {"question": "...", "correct": "...", "wrong": ["...", "...", "..."]}')
MEMO_SYSTEM = ("You turn a question and its answer into a multiple-choice quiz item. Give the correct answer as a short "
               "phrase taken from the answer (a name, a date, a number or a few words) and three wrong answers of the same "
               "kind and length that someone who half-knew the subject might pick. Write one JSON object and nothing else: "
               '{"correct": "...", "wrong": ["...", "...", "..."]}')


def passages(path, size=900):
    """Passages of about `size` characters on line boundaries, each headed by its article's title."""
    out = []
    for doc in open(path).read().split("\n\n"):
        lines = doc.strip().split("\n")
        if len(lines) < 2:
            continue
        # Wikipedia's documents start with their title; web text often with a heading, else straight in.
        title, body = (lines[0], lines[1:]) if len(lines[0]) <= 120 else ("", lines)
        cur = ""
        for l in body:
            if len(cur) + len(l) > size and len(cur) > size // 3:
                out.append((title, cur.strip()))
                cur = ""
            cur += l + "\n"
        if len(cur) > size // 3:
            out.append((title, cur.strip()))
    return out


def prompts(wiki, out, n_qa, n_test):
    # A document about the war can still have passages about something else: each passage must name at least two
    # different things from it itself.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fetch_ww2 import WAR
    ps = [p for p in passages(wiki) if len(p[1]) <= 1300 and len({m.group(0).lower() for m in WAR.finditer(p[1])}) >= 2]
    random.Random("ww2-passages").shuffle(ps)
    qa, rest = ps[:n_qa], ps[n_qa:]
    os.makedirs(out, exist_ok=True)
    write = lambda name, items: open(os.path.join(out, name), "w").writelines(
        json.dumps({"messages": [{"role": "user", "content": f"Article: {t}\n\n{p}" if t else p}]}) + "\n" for t, p in items)
    write("qa-prompts.jsonl", qa)
    write("test-qa-prompts.jsonl", qa[:n_test])
    write("test-text-prompts.jsonl", rest[:n_test])
    print(f"{len(ps)} passages: {len(qa)} for pairs, {n_test} tests from those and {n_test} from the rest", file=sys.stderr)


PAIR = re.compile(r"Q:\s*(.+?)\s*\nA:\s*(.+?)(?=\n\s*Q:|\Z)", re.S)
META = re.compile(r"(?i)\b(the|this) (passage|article|text)\b")


def qa(raw, out):
    convs = []
    for l in open(os.path.join(raw, "train.jsonl")):
        reply = json.loads(l)["messages"][1]["content"]
        for q, a in PAIR.findall(reply):
            if META.search(q + a) or len(q) < 15 or len(a) < 20:
                continue
            convs.append({"messages": [{"role": "user", "content": q.strip()}, {"role": "assistant", "content": a.strip()}]})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "train.jsonl"), "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in convs)
    print(f"{len(convs)} pairs", file=sys.stderr)


def test(raw, out):
    r = random.Random("ww2-test")
    qs = []
    for l in open(os.path.join(raw, "train.jsonl")):
        for line in json.loads(l)["messages"][1]["content"].splitlines():
            try:
                x = json.loads(line.strip().rstrip(","))
            except json.JSONDecodeError:
                continue
            if not isinstance(x, dict) or META.search(str(x)):
                continue
            q, right, wrong = x.get("question"), x.get("correct"), x.get("wrong")
            if not (isinstance(q, str) and isinstance(right, str) and isinstance(wrong, list) and len(wrong) == 3):
                continue
            choices = [right] + [str(w) for w in wrong]
            if len({c.strip().lower() for c in choices}) < 4:
                continue
            r.shuffle(choices)
            qs.append({"context": f"Question: {q.strip()}\nAnswer:", "choices": choices, "answer": choices.index(right)})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in qs)
    print(f"{len(qs)} questions in {out}", file=sys.stderr)


def memo_prompts(pairs, out, n):
    convs = [json.loads(l) for l in open(os.path.join(pairs, "train.jsonl"))]
    random.Random("ww2-memo").shuffle(convs)
    with open(out, "w") as f:
        for c in convs[:n]:
            q, a = (m["content"] for m in c["messages"])
            f.write(json.dumps({"messages": [{"role": "user", "content": f"Question: {q}\nAnswer: {a}"}]}) + "\n")


def memo(raw, out):
    r = random.Random("ww2-memo-test")
    qs = []
    for l in open(os.path.join(raw, "train.jsonl")):
        m = json.loads(l)["messages"]
        q = re.match(r"Question: (.*?)\nAnswer:", m[0]["content"], re.S)
        x = re.search(r"\{.*\}", m[1]["content"], re.S)
        try:
            x = json.loads(x.group(0)) if x else None
        except json.JSONDecodeError:
            x = None
        if not (q and isinstance(x, dict) and isinstance(x.get("correct"), str) and isinstance(x.get("wrong"), list) and len(x["wrong"]) == 3):
            continue
        choices = [x["correct"]] + [str(w) for w in x["wrong"]]
        if len({c.strip().lower() for c in choices}) < 4:
            continue
        r.shuffle(choices)
        qs.append({"context": f"Question: {q.group(1).strip()}\nAnswer:", "choices": choices, "answer": choices.index(x["correct"])})
    with open(out, "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in qs)
    print(f"{len(qs)} questions in {out}", file=sys.stderr)

FACT_SYSTEM = ("You turn a question and its answer into a fact for a knowledge editor. Give \"subject\": the person, place, "
               "unit, operation or event the question is about, copied exactly as it is written in the question; \"answer\": "
               "the answer as a short phrase (a name, a date, a number or a few words; when a short answer is given, use it "
               "exactly); and \"statement\": one sentence that states the fact, contains the subject exactly as written, and "
               "ends with the answer. Write one JSON object and nothing else: "
               '{"subject": "...", "answer": "...", "statement": "..."}')


def fact_prompts(ww2, out):
    """The seen test's pairs, then the pairs written from the passages the "qa" test came from."""
    with open(out, "w") as f:
        put = lambda q, a, short: f.write(json.dumps({"messages": [{"role": "user", "content":
            f"Question: {q}\nAnswer: {a}" + (f"\nShort answer: {short}" if short else "")}]}) + "\n")
        for l in open(os.path.join(ww2, "memo-raw", "train.jsonl")):
            m = json.loads(l)["messages"]
            x = re.search(r"\{.*\}", m[1]["content"], re.S)
            try:
                short = json.loads(x.group(0)).get("correct") if x else None
            except json.JSONDecodeError:
                short = None
            q = re.match(r"Question: (.*?)\nAnswer: (.*)", m[0]["content"], re.S)
            if q and isinstance(short, str):
                put(q.group(1).strip(), q.group(2).strip(), short)
        tested = {json.loads(l)["messages"][0]["content"] for l in open(os.path.join(ww2, "test-qa-prompts.jsonl"))}
        for l in open(os.path.join(ww2, "qa-raw", "train.jsonl")):
            m = json.loads(l)["messages"]
            if m[0]["content"] in tested:
                for q, a in PAIR.findall(m[1]["content"]):
                    if not (META.search(q + a) or len(q) < 15 or len(a) < 20):
                        put(q.strip(), a.strip(), None)


def train_fact_prompts(ww2, out, n):
    """Up to `n` pairs for FACT_SYSTEM from passages neither test used, leaving out the seen test's questions."""
    tested = set()
    for name in ("test-qa-prompts.jsonl", "test-text-prompts.jsonl"):
        tested |= {json.loads(l)["messages"][0]["content"] for l in open(os.path.join(ww2, name))}
    memo = set()
    for l in open(os.path.join(ww2, "memo-raw", "train.jsonl")):
        q = re.match(r"Question: (.*?)\nAnswer:", json.loads(l)["messages"][0]["content"], re.S)
        if q:
            memo.add(q.group(1).strip())
    pairs = []
    for l in open(os.path.join(ww2, "qa-raw", "train.jsonl")):
        m = json.loads(l)["messages"]
        if m[0]["content"] in tested:
            continue
        for q, a in PAIR.findall(m[1]["content"]):
            if not (META.search(q + a) or len(q) < 15 or len(a) < 20 or q.strip() in memo):
                pairs.append((q.strip(), a.strip()))
    random.Random(7).shuffle(pairs)
    with open(out, "w") as f:
        for q, a in pairs[:int(n)]:
            f.write(json.dumps({"messages": [{"role": "user", "content": f"Question: {q}\nAnswer: {a}"}]}) + "\n")
    print(f"{min(len(pairs), int(n))} of {len(pairs)} pairs", file=sys.stderr)


REHEARSE_SYSTEM = ("You help someone memorise a fact by turning it into two questions and their answers. Ask two different "
                   "questions a person might ask whose answer is the fact: one about its subject, one from another angle. "
                   "Each answer is one full sentence that states the fact, with every name, place, date and number exactly as "
                   "written. Ask nothing the fact doesn't say. Write exactly:\nQ: ...\nA: ...\nQ: ...\nA: ...")


def said(fact):
    """A fact's sentence as the delta memory reads it (deltamem.rs, `FactItem`)."""
    return f"{fact['prompt'].replace('{}', fact['subject'])} {fact['target'].strip()}."


def rehearse_prompts(facts_file, out):
    """Each fact's sentence, for pack-distill with REHEARSE_SYSTEM."""
    with open(out, "w") as f:
        for l in open(facts_file):
            f.write(json.dumps({"messages": [{"role": "user", "content": said(json.loads(l))}]}) + "\n")


def rehearsals(raw, out):
    """REHEARSE_SYSTEM's replies, the first two pairs of each, as {"said", "rehearsal"}."""
    n = 0
    with open(out, "w") as f:
        for l in open(os.path.join(raw, "train.jsonl")):
            m = json.loads(l)["messages"]
            pairs = [(q.strip(), a.strip()) for q, a in PAIR.findall(m[1]["content"])][:2]
            if pairs:
                text = "\n".join(f"Q: {q}\nA: {a}" for q, a in pairs)
                f.write(json.dumps({"said": m[0]["content"], "rehearsal": text}) + "\n")
                n += 1
    print(f"{n} rehearsals", file=sys.stderr)


def train_facts(raw, out):
    """FACT_SYSTEM's replies as facts with their question, as `facts` makes them."""
    kept = []
    for l in open(os.path.join(raw, "train.jsonl")):
        m = json.loads(l)["messages"]
        q = re.match(r"Question: (.*?)\nAnswer: ", m[0]["content"], re.S)
        x = re.search(r"\{.*\}", m[1]["content"], re.S)
        try:
            x = json.loads(x.group(0)) if x else None
        except json.JSONDecodeError:
            x = None
        if not (q and isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip() for k in ("subject", "answer", "statement"))):
            continue
        question, subject, answer, statement = q.group(1).strip(), x["subject"].strip(), x["answer"].strip(), x["statement"].strip()
        if subject not in question:
            names = sorted(NAME.findall(question[1:]), key=len, reverse=True)
            if not names:
                continue
            subject = names[0]
        at = statement.find(subject)
        cut = statement.find(answer, at + len(subject)) if at >= 0 else -1
        if cut < 0 or len(answer) > 60:
            continue
        kept.append({"prompt": statement[:cut].rstrip().replace(subject, "{}", 1), "subject": subject, "target": answer,
                     "also": [f"Question: {question.replace(subject, '{}', 1)}\nAnswer:"], "questions": []})
    with open(out, "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in kept)
    print(f"{len(kept)} facts", file=sys.stderr)


NAME = re.compile(r"[A-Z][\w.-]*(?:[ -](?:of |the |de |von )?[A-Z0-9][\w.-]*)*")


def facts(raw, out):
    os.makedirs(out, exist_ok=True)
    seen_q, seen_s, pairs, tests, every = [], [], [], [], []
    seen = {}
    for l in open(os.path.join(os.path.dirname(raw), "..", "ww2-test", "ww2_facts_seen.jsonl")):
        x = json.loads(l)
        seen[x["context"]] = x
    for l in open(os.path.join(raw, "train.jsonl")):
        m = json.loads(l)["messages"]
        q = re.match(r"Question: (.*?)\nAnswer: (.*?)(?:\nShort answer: (.*))?$", m[0]["content"], re.S)
        x = re.search(r"\{.*\}", m[1]["content"], re.S)
        try:
            x = json.loads(x.group(0)) if x else None
        except json.JSONDecodeError:
            x = None
        if not (q and isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip() for k in ("subject", "answer", "statement"))):
            continue
        question, short = q.group(1).strip(), q.group(3)
        subject, answer = x["subject"].strip(), (short or x["answer"]).strip()
        statement = x["statement"].strip()
        # The teacher often gives the answer as the subject ("Who wrote ...?"): then the question's longest name.
        if subject not in question:
            names = sorted(NAME.findall(question[1:]), key=len, reverse=True)
            if not names:
                continue
            subject = names[0]
        # The sentence names the subject, then the answer: the prompt is what comes before the answer.
        at = statement.find(subject)
        cut = statement.find(answer, at + len(subject)) if at >= 0 else -1
        if cut < 0:
            continue
        before = statement[:cut].rstrip()
        said = {"prompt": before.replace(subject, "{}", 1), "subject": subject, "target": answer}
        asked = question.replace(subject, "{}", 1)
        every.append(dict(said, also=[f"Question: {asked}\nAnswer:"], questions=[asked]))
        if short:
            context = f"Question: {question}\nAnswer:"
            if context not in seen:
                continue
            seen_q.append({"prompt": context.replace(subject, "{}", 1), "subject": subject, "target": answer})
            seen_s.append(said)
            tests.append(seen[context])
        else:
            pairs.append(said)
    for name, items in [("seen-question", seen_q), ("seen-statement", seen_s), ("qa-pairs", pairs), ("ww2_facts_seen", tests), ("all", every)]:
        with open(os.path.join(out, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps(i) + "\n" for i in items)
    print(f"{len(seen_q)} seen facts (of {len(seen)}), {len(pairs)} from the qa test's passages", file=sys.stderr)


def route(facts_file, out):
    asked = []
    for l in open(facts_file):
        x = json.loads(l)
        for a in x.get("questions", []) + x.get("also", []):
            q = re.sub(r"^Question: |\nAnswer:$", "", a).replace("{}", x["subject"], 1).strip()
            if q not in asked:
                asked.append(q)
    with open(out, "w") as f:
        f.writelines(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in asked)
    print(f"{len(asked)} questions", file=sys.stderr)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prompts":
        prompts(args[0], args[1], int(args[2]), int(args[3]))
    elif cmd == "qa":
        qa(*args)
    elif cmd == "test":
        test(*args)
    elif cmd == "memo-prompts":
        memo_prompts(args[0], args[1], int(args[2]))
    elif cmd == "memo":
        memo(*args)
    elif cmd == "fact-prompts":
        fact_prompts(*args)
    elif cmd == "facts":
        facts(*args)
    elif cmd == "train-fact-prompts":
        train_fact_prompts(*args)
    elif cmd == "train-facts":
        train_facts(*args)
    elif cmd == "rehearse-prompts":
        rehearse_prompts(*args)
    elif cmd == "rehearsals":
        rehearsals(*args)
    elif cmd == "route":
        route(*args)
    else:
        sys.exit(__doc__)
