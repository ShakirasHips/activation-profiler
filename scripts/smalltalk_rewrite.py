"""The small-talk package's answers without "I'm just a computer program". 922 of its 3,879 training answers
(data/teacher-if/smalltalk, Llama-3.1-8B's) bring up being a program, an AI or having no feelings, mostly unasked
("What should I make for dinner?" -> "I'm an AI, I don't have taste buds"), and the package says it to a "Good
morning!" in voice mode, which the user heard as robotic (2026-11-09). The teacher rewrites each such answer without
it, or, where the person asked about the assistant itself, keeps that to a few light words as the original system
prompt meant (pack-distill's small-talk --system: "say so lightly in a few words, then turn the conversation back").

    python3 -I scripts/smalltalk_rewrite.py prompts data/teacher-if/smalltalk runs/build/smalltalk-v2
    QUANT=q8 activation-profiler pack-distill --gpu --model Qwen/Qwen3-8B --train runs/build/smalltalk-v2/ask.jsonl:2000 \\
        --system "$(cat runs/build/smalltalk-v2/system.txt)" --max-tokens 240 --temperature 0.3 --out runs/build/smalltalk-v2/out
    python3 -I scripts/smalltalk_rewrite.py merge data/teacher-if/smalltalk runs/build/smalltalk-v2 data/teacher-if/smalltalk-v2
"""
import json, os, re, sys

# What counts as bringing it up.
SELF = re.compile(r"computer program|language model|\bI'm an AI\b|\bI am an AI\b|\bas an AI\b|\bI'm just an AI\b|"
                  r"don't have (?:personal|feelings|emotions)|\bas a computer\b|\bjust a computer\b", re.I)
SYSTEM = (
    "You edit a friendly chat assistant's replies. Rewrite the reply you are given so it no longer says it is a "
    "computer program, an AI or a language model, or that it has no feelings, body, taste or experiences. If the "
    "person asked about the assistant itself (whether it sleeps, how it is, its plans), answer that part lightly in "
    "a few words, the way a cheerful friend would brush it off without claiming a human life (for example: \"No sleep "
    "for me, but I'm all ears!\"), then turn back to them. Keep everything else the reply does: its suggestions, its "
    "warmth, its question back, and any format the person asked for (quotation marks, a title in double angle "
    "brackets, a word limit, capitals). Keep it about as long as it was, or shorter. Write only the new reply."
)


def rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def turns(r):
    m = r["messages"]
    return next(x["content"] for x in m if x["role"] == "user"), next(x["content"] for x in m if x["role"] == "assistant")


def prompts(src, work):
    os.makedirs(work, exist_ok=True)
    out, n = [], 0
    for r in rows(os.path.join(src, "train.jsonl")):
        q, a = turns(r)
        if not SELF.search(a):
            continue
        n += 1
        out.append({"messages": [{"role": "user", "content": f"The person said:\n{q}\n\nThe reply to rewrite:\n{a}"}]})
    with open(os.path.join(work, "ask.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)
    with open(os.path.join(work, "system.txt"), "w") as f:
        f.write(SYSTEM)
    print(f"{n} answers to rewrite -> {work}/ask.jsonl")


def merge(src, work, dest):
    done = {}
    for r in rows(os.path.join(work, "out", "train.jsonl")) + (rows(os.path.join(work, "out", "eval.jsonl")) if os.path.exists(os.path.join(work, "out", "eval.jsonl")) else []):
        ask, new = turns(r)
        done[ask] = new.strip()
    os.makedirs(dest, exist_ok=True)
    kept = rewritten = dropped = 0
    why = {}
    with open(os.path.join(dest, "train.jsonl"), "w") as f:
        for r in rows(os.path.join(src, "train.jsonl")):
            q, a = turns(r)
            if not SELF.search(a):
                f.write(json.dumps(r) + "\n")
                kept += 1
                continue
            new = done.get(f"The person said:\n{q}\n\nThe reply to rewrite:\n{a}")
            # A rewrite that still says it, ran long, lost the format asked for, or talks about the editing: left out.
            bad = (None if new else "missing") or ("still says it" if SELF.search(new) else None) or \
                ("too long" if len(new) > 1.4 * len(a) + 40 else None) or ("too short" if len(new) < 0.25 * len(a) else None) or \
                ("talks about the rewrite" if re.search(r"\brewrit|\bthe reply\b|here's the", new, re.I) else None) or \
                ("lost its quotation marks" if a.strip().startswith('"') and a.strip().endswith('"') and not (new.startswith('"') and new.endswith('"')) else None) or \
                ("lost its title" if a.strip().startswith("<<") and not new.startswith("<<") else None)
            if bad:
                dropped += 1
                why[bad] = why.get(bad, 0) + 1
                continue
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": new}]}) + "\n")
            rewritten += 1
    for name in ("eval.jsonl",):
        # The held-out conversations as they were: the package's numbers stay comparable with the live one's.
        with open(os.path.join(src, name)) as i, open(os.path.join(dest, name), "w") as o:
            o.write(i.read())
    print(f"{dest}: {kept} kept as they were, {rewritten} rewritten, {dropped} left out {why}")


if __name__ == "__main__":
    {"prompts": lambda: prompts(sys.argv[2], sys.argv[3]), "merge": lambda: merge(sys.argv[2], sys.argv[3], sys.argv[4])}[sys.argv[1]]()
