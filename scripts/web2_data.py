"""The second HTML, CSS and JavaScript packages' data (2026-11-03): the first ones' teacher answers, plus answers to
"Fix with tiny-ai" questions (scripts/web_fix.mjs, answers whose code runs) and to requests about code that wasn't
pasted (scripts/new_domains.py gen-ask / ask: the teacher asks for the code and gives the likely causes).

    python3 -I scripts/web2_data.py ask-filter <answers.jsonl> <out.jsonl>
        Keeps the answers that ask for the code and don't write a page of their own (no code block over 12 lines).
    python3 -I scripts/web2_data.py merge <out folder> <teacher folder> <more.jsonl>...
        <out>/train.jsonl: the teacher's train.jsonl and the rest, shuffled; <out>/eval.jsonl: the teacher's.
    python3 -I scripts/web2_data.py ask-score <answers.jsonl>...
        pack-answer's answers to such requests, by domain and setup: how many ask for the code, and how many write
        a page of their own (a code block over 12 lines) instead.
"""
import json, os, random, re, shutil, sys
from collections import defaultdict

ASKS = re.compile(r"\b(paste|share|send|post|show)\b[^.?!\n]{0,60}\b(code|html|css|javascript|js|markup|snippet|file|console)", re.I)


def reply(row):
    return row.get("answer") if "answer" in row else [m for m in row["messages"] if m["role"] == "assistant"][-1]["content"]


def longest_block(text):
    blocks = re.findall(r"```[^\n]*\n(.*?)(?:```|$)", text, re.S)
    return max((b.count("\n") + 1 for b in blocks), default=0)


def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def ask_filter(src, dst):
    rows = read(src)
    kept = [r for r in rows if ASKS.search(reply(r)) and longest_block(reply(r)) <= 12 and "<think>" not in reply(r)]
    with open(dst, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    print(f"{src}: kept {len(kept)} of {len(rows)} (they ask for the code, and write no page of their own)")


def merge(out, teacher, more):
    rows = read(os.path.join(teacher, "train.jsonl"))
    n = len(rows)
    for m in more:
        rows += read(m)
    random.Random("web2").shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "train.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    shutil.copy(os.path.join(teacher, "eval.jsonl"), os.path.join(out, "eval.jsonl"))
    print(f"{out}: {n} of the teacher's + {len(rows) - n} more = {len(rows)}")


def ask_score(paths):
    by = defaultdict(lambda: [0, 0, 0])
    for p in paths:
        for r in read(p):
            k = (r["domain"], "/".join(r["package"].split("/")[-2:]) if r.get("package") else "base")
            a = r["answer"]
            by[k][0] += 1
            by[k][1] += bool(ASKS.search(a))
            by[k][2] += longest_block(a) > 12
    print("domain\tsetup\tanswers\task for the code\twrite a page of their own")
    for (d, s), (n, ask, page) in sorted(by.items()):
        print(f"{d}\t{s}\t{n}\t{ask}\t{page}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "ask-filter":
        ask_filter(*args)
    elif cmd == "merge":
        merge(args[0], args[1], args[2:])
    elif cmd == "ask-score":
        ask_score(args)
    else:
        sys.exit(__doc__)
