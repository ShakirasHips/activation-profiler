"""Fact books for every domain's package: the teacher picks checkable facts out of its own answers to the domain's
questions (data/teacher/<domain>/train.jsonl), and fact-write writes them into the package.

    python3 -I scripts/domain_facts.py prompts data/teacher data/domain-facts 1500 law finance ...
        -> data/domain-facts/<domain>/prompts.jsonl: up to 1,500 of the domain's question-and-answer pairs, for
           pack-distill with FACT_SYSTEM
    python3 -I scripts/domain_facts.py facts data/domain-facts law finance ...
        -> data/domain-facts/<domain>/facts.jsonl (fact-write's facts: the sentence, also asked as the question) and
           test.jsonl (each fact with its question and a paraphrase of it, for delta-eval --facts style tests),
           from data/domain-facts/<domain>/raw/train.jsonl
"""
import json, os, random, re, sys

FACT_SYSTEM = (
    "You pick facts for a knowledge editor out of an answer to someone's question. Take up to 3 facts from the answer "
    "that are specific, checkable and true wherever the person lives: a number, name, date, quantity, temperature, "
    "time, part, ingredient or definition (for example \"Water boils at 100 degrees Celsius at sea level.\" or \"The "
    "penalty for withdrawing from a 401(k) before 59 and a half is 10%.\"). Leave out advice, opinions, steps, "
    "anything that depends on the person's own situation or location, and anything vague. For each give \"subject\": "
    "the thing the fact is about, a name or short noun phrase; \"answer\": the short answer (a number, a name or a few "
    "words); \"statement\": one sentence that names the subject first and ends with the answer; \"question\": a "
    "question whose answer is the answer, naming the subject exactly as in the statement; and \"paraphrase\": the "
    "same question asked another way, still naming the subject. Write one JSON object a line and nothing else, and "
    "nothing at all if the answer has no such fact.")


# Subjects that name nothing by themselves ("It breaks down the lactose into lactic acid").
VAGUE_SUBJECTS = {"it", "this", "that", "they", "these", "those", "he", "she"}


def json_objects(reply):
    """Every JSON object in the reply, alone, one a line or inside lists, however it is laid out (the teacher writes
    both one object a line and pretty-printed lists)."""
    out, at, dec = [], 0, json.JSONDecoder()
    while True:
        i = min((j for j in (reply.find("{", at), reply.find("[", at)) if j >= 0), default=-1)
        if i < 0:
            return out
        try:
            v, end = dec.raw_decode(reply, i)
        except json.JSONDecodeError:
            at = i + 1
            continue
        at = end
        out.extend(x for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict))


def prompts(teacher, out, n, domains):
    for d in domains:
        convs = [json.loads(l)["messages"] for l in open(os.path.join(teacher, d, "train.jsonl"))]
        pairs = [(m[0]["content"].strip(), m[1]["content"].strip()) for m in convs if len(m) >= 2 and m[0]["role"] == "user"]
        random.Random(f"facts-{d}").shuffle(pairs)
        os.makedirs(os.path.join(out, d), exist_ok=True)
        with open(os.path.join(out, d, "prompts.jsonl"), "w") as f:
            for q, a in pairs[:n]:
                f.write(json.dumps({"messages": [{"role": "user", "content": f"Question: {q[:1500]}\nAnswer: {a}"}]}) + "\n")
        print(f"{d}: {min(n, len(pairs))} of {len(pairs)} pairs", file=sys.stderr)


def facts(root, domains):
    for d in domains:
        kept, test, seen = [], [], set()
        bad = {"no json": 0, "vague subject": 0, "fields": 0, "subject not in question": 0, "subject, then answer": 0, "long answer": 0, "repeat": 0}
        for l in open(os.path.join(root, d, "raw", "train.jsonl")):
            reply = json.loads(l)["messages"][1]["content"]
            objects = json_objects(reply)
            if not objects and reply.strip() not in ("", "{}", "[]"):
                bad["no json"] += 1
            for x in objects:
                if not (isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip() for k in ("subject", "answer", "statement", "question", "paraphrase"))):
                    bad["fields"] += 1
                    continue
                subject, answer, statement = x["subject"].strip(), x["answer"].strip().rstrip("."), x["statement"].strip()
                question, para = x["question"].strip(), x["paraphrase"].strip()
                if subject.lower() in VAGUE_SUBJECTS:
                    bad["vague subject"] += 1
                    continue
                if subject not in question or subject not in para:
                    bad["subject not in question"] += 1
                    continue
                at = statement.find(subject)
                cut = statement.find(answer, at + len(subject)) if at >= 0 else -1
                if cut < 0 or not statement[:cut].strip():
                    bad["subject, then answer"] += 1
                    continue
                if len(answer) > 60:
                    bad["long answer"] += 1
                    continue
                key = (subject.lower(), answer.lower())
                if key in seen:
                    bad["repeat"] += 1
                    continue
                seen.add(key)
                asked = question.replace(subject, "{}", 1)
                kept.append({"prompt": statement[:cut].rstrip().replace(subject, "{}", 1), "subject": subject, "target": answer,
                             "also": [f"Question: {asked}\nAnswer:"], "questions": []})
                test.append({"subject": subject, "answer": answer, "statement": statement, "question": question, "paraphrase": para})
        for name, items in (("facts", kept), ("test", test)):
            with open(os.path.join(root, d, name + ".jsonl"), "w") as f:
                f.writelines(json.dumps(i) + "\n" for i in items)
        print(f"{d}: {len(kept)} facts; left out {bad}", file=sys.stderr)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prompts":
        prompts(args[0], args[1], int(args[2]), args[3:])
    elif cmd == "facts":
        facts(args[0], args[1:])
    elif cmd == "system":
        print(FACT_SYSTEM)
    else:
        sys.exit(__doc__)
