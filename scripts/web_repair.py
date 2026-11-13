"""The package's own programs that fail, given to the teacher to repair (2026-11-11, docs/packages.md, Repairs of the
package's own programs). `prompts` writes a request to the teacher for each failing program: the request it was
written for, the program, and what the behaviour probe saw (scripts/web_behave.mjs probe with PROBE_WHY). `merge`
puts the teacher's repairs back under the original requests, as conversations the probe can check.

    python3 -I scripts/web_repair.py prompts <own conversations.jsonl> <why.jsonl> <out prompts.jsonl> <out map.jsonl>
    python3 -I scripts/web_repair.py merge <teacher answers.jsonl> <map.jsonl> <out conversations.jsonl>
"""
import json
import sys

# The longest program sent (characters): the teacher reads it and writes it again.
MOST = 7000


def seen(why, console):
    if why.startswith("error:"):
        lines = [str(c)[:300] for c in console] or [why[6:].strip()]
        return "it stops with an error. The console says:\n" + "\n".join(f"- {c}" for c in lines)
    if why == "nothing drawn":
        return "the page shows nothing."
    if why.startswith("not "):
        return "the page shows something, but nothing on it changes, neither by itself nor when it is clicked, typed into or a key is pressed."
    return None


def ask(question, program, what):
    return (f"Someone asked for this:\n\n{question}\n\nThis program was written for it, but it does not work: {what}\n\n{program.strip()}\n\n"
            "Write the program again so that it works and does what was asked. Keep its idea and its names, and change only what has to change.")


def main():
    cmd = sys.argv[1]
    if cmd == "prompts":
        rows = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
        why = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
        assert len(rows) == len(why), (len(rows), len(why))
        out, pairs, left = [], [], {}
        for r, w in zip(rows, why):
            if w["works"]:
                continue
            q = [m for m in r["messages"] if m["role"] == "user"][-1]["content"]
            a = [m for m in r["messages"] if m["role"] == "assistant"][-1]["content"]
            what = seen(w["why"] or "", w.get("console") or [])
            if what is None or len(a) > MOST:
                k = "too long" if what else (w["why"] or "")[:30]
                left[k] = left.get(k, 0) + 1
                continue
            p = ask(q, a, what)
            out.append({"messages": [{"role": "user", "content": p}]})
            pairs.append({"prompt": p, "question": q, "failed": a, "why": w["why"]})
        open(sys.argv[4], "w").write("".join(json.dumps(x) + "\n" for x in out))
        open(sys.argv[5], "w").write("".join(json.dumps(x) + "\n" for x in pairs))
        print(f"{len(out)} programs to repair of {sum(not w['works'] for w in why)} failing; left out: {left}")
    elif cmd == "merge":
        by = {json.loads(l)["prompt"].strip(): json.loads(l) for l in open(sys.argv[3]) if l.strip()}
        n = 0
        with open(sys.argv[4], "w") as f:
            for l in open(sys.argv[2]):
                if not l.strip():
                    continue
                m = json.loads(l)["messages"]
                p = [x for x in m if x["role"] == "user"][-1]["content"].strip()
                a = [x for x in m if x["role"] == "assistant"][-1]["content"]
                if p in by and a.strip():
                    f.write(json.dumps({"messages": [{"role": "user", "content": by[p]["question"]}, {"role": "assistant", "content": a}]}) + "\n")
                    n += 1
        print(f"{n} repairs under their requests")


main()
