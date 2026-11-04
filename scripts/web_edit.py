"""Conversations where a page is changed after it was written (2026-11-03; the user: "It seems to struggle with this":
the counter page, then "Can you add a blue background to it" got a new page with no counter). The HTML, CSS and
JavaScript packages were trained only on requests answered from scratch, and pack-train keeps a conversation's first
512 tokens, so the teacher's short pages (its answer 200 tokens at most) are taken, a change asked for, and the whole
page given again with it, the four turns fitting the window.

    python3 -I scripts/web_edit.py asks <domain> <out.jsonl> [per page] [--held]
        Prompts for the teacher to write the change people would ask for next, for each short page of
        data/teacher/<domain>/train.jsonl (--held: eval.jsonl's), `per page` of them (default 2).
    python3 -I scripts/web_edit.py system asks|answer
    python3 -I scripts/web_edit.py answers <asks prompts.jsonl> <teacher's asks.jsonl> <out.jsonl>
        Prompts for the teacher's new page: the earlier page and the change asked for, in one message (pack-distill
        reads a conversation's first user turn only).
    python3 -I scripts/web_edit.py build <answer prompts.jsonl> <teacher's answers.jsonl> <out.jsonl>
        The conversations to train on: the request, the page, the change asked for, the teacher's new page; kept when
        the new page has code, keeps most of the old one's ids, classes and functions, isn't the same page, and the
        four turns fit 512 tokens (Qwen3.5's tokenizer). Then web_check.mjs filter keeps those whose code runs.
"""
import glob, json, os, random, re, sys

MAX_ANSWER = 200
WINDOW = 512
# Longer pages (2026-11-04, the web5 packages: they write complete pages, and edits learnt on pages under 200 tokens
# didn't carry over): WEB_EDIT_SRC (a folder with train.jsonl / eval.jsonl, default data/teacher/<domain>), pages
# between WEB_EDIT_MIN and WEB_EDIT_MAX tokens (default 0 and 200), at most WEB_EDIT_PAGES of them, and conversations up
# to WEB_EDIT_WINDOW tokens (default 512; pack-train --long trains longer ones in pieces).
MIN_ANSWER = int(os.environ.get("WEB_EDIT_MIN", 0))
MAX_ANSWER = int(os.environ.get("WEB_EDIT_MAX", MAX_ANSWER))
WINDOW = int(os.environ.get("WEB_EDIT_WINDOW", WINDOW))
PAGES = int(os.environ.get("WEB_EDIT_PAGES", 0))

ASK_SYSTEM = (
    "You write the next message a person types to an AI chat assistant after it wrote them a web page or some code. "
    "Each message asks for one change to what it wrote: a colour, a size, a font, the text, the layout, a new button or "
    "field, a small new feature, making it work on phones, or something that doesn't work as they wanted. Write the "
    "messages as people type them: short and casual, often lowercase, often saying 'it' rather than naming the page, "
    "none longer than 20 words. Write only the messages, one a line, numbered.")

ANSWER_SYSTEM = (
    "You are a helpful assistant who writes HTML, CSS and JavaScript. The user is changing code you wrote for them "
    "earlier in this conversation. Give the whole updated code in one code block (the same kind of block as before), "
    "with the change made and everything else kept as it was: the same elements, ids, classes, text and behaviour, "
    "unless the change is to them. Then say in one sentence what you changed. No libraries, nothing else.")


def tokenizer():
    from tokenizers import Tokenizer
    path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json"))
    return Tokenizer.from_file(path[0])


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def code_of(text):
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    return "\n".join(blocks)


def names(code):
    """The ids, classes and function names a page defines."""
    out = set(re.findall(r'\bid\s*=\s*["\']([^"\']+)', code))
    out |= {c for cs in re.findall(r'\bclass\s*=\s*["\']([^"\']+)', code) for c in cs.split()}
    out |= set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)", code))
    return out


def asks(domain, out, per, held):
    tok = tokenizer()
    src = os.environ.get("WEB_EDIT_SRC", f"data/teacher/{domain}")
    rows = read(f"{src}/{'eval' if held else 'train'}.jsonl")
    # One-turn answers only (an edit of an edit is a conversation of its own).
    rows = [r for r in rows if len(r["messages"]) == 2]
    pages = [r for r in rows if code_of(r["messages"][-1]["content"]) and MIN_ANSWER <= len(tok.encode(r["messages"][-1]["content"]).ids) <= MAX_ANSWER]
    if PAGES:
        random.Random(f"edit-pages-{domain}").shuffle(pages)
        pages = pages[:PAGES]
    with open(out, "w") as f:
        for i, r in enumerate(pages):
            q, a = r["messages"][0]["content"], r["messages"][-1]["content"]
            prompt = (f"The person asked: {q}\n\nThe assistant answered:\n\n{a}\n\nWrite {per} different messages the person "
                      f"might send next, each asking for a different change. (Page {i + 1}.)")
            f.write(json.dumps({"messages": [{"role": "user", "content": prompt}], "page": {"q": q, "a": a}}) + "\n")
    print(f"{domain}: {len(pages)} short pages of {len(rows)} ({'held out' if held else 'training'}), {per} changes each", file=sys.stderr)


def answers(prompts, gen, out):
    page_of = {r["messages"][0]["content"]: r["page"] for r in read(prompts)}
    n = 0
    with open(out, "w") as f:
        for r in read(gen):
            p = page_of.get(r["messages"][0]["content"])
            if not p:
                continue
            reply = r["messages"][-1]["content"]
            for line in reply.splitlines():
                ask = re.sub(r"^\s*\d+[.)]\s*", "", line).strip().strip('"')
                if not 3 <= len(ask) <= 160 or ask.lower().startswith(("here", "sure")):
                    continue
                prompt = (f"Earlier in our conversation I asked: {p['q']}\n\nYou answered:\n\n{p['a']}\n\nNow I say: {ask}")
                f.write(json.dumps({"messages": [{"role": "user", "content": prompt}], "turns": [p["q"], p["a"], ask]}) + "\n")
                n += 1
    print(f"{n} changes asked", file=sys.stderr)


def build(prompts, gen, out):
    tok = tokenizer()
    turns_of = {r["messages"][0]["content"]: r["turns"] for r in read(prompts)}
    kept, why = [], {"no code": 0, "lost the page": 0, "same page": 0, "too long": 0, "thinking": 0}
    for r in read(gen):
        t = turns_of.get(r["messages"][0]["content"])
        if not t:
            continue
        q, a, ask = t
        new = r["messages"][-1]["content"]
        if "<think>" in new:
            why["thinking"] += 1
            continue
        old_code, new_code = code_of(a), code_of(new)
        if not new_code.strip():
            why["no code"] += 1
            continue
        had = names(old_code)
        if had and len(had & names(new_code)) < 0.8 * len(had):
            why["lost the page"] += 1
            continue
        if re.sub(r"\s+", "", old_code) == re.sub(r"\s+", "", new_code):
            why["same page"] += 1
            continue
        conv = [{"role": "user", "content": q}, {"role": "assistant", "content": a}, {"role": "user", "content": ask}, {"role": "assistant", "content": new}]
        # The chat template's tokens: about 5 a turn.
        if sum(len(tok.encode(m["content"]).ids) + 5 for m in conv) > WINDOW:
            why["too long"] += 1
            continue
        kept.append({"messages": conv})
    random.Random("web-edit").shuffle(kept)
    with open(out, "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in kept)
    print(f"{out}: kept {len(kept)}; left out {why}", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "asks":
        pos = [x for x in a if not x.startswith("--")]
        asks(pos[0], pos[1], int(pos[2]) if len(pos) > 2 else 2, "--held" in a)
    elif cmd == "system":
        print(ASK_SYSTEM if a[0] == "asks" else ANSWER_SYSTEM)
    elif cmd == "answers":
        answers(*a)
    elif cmd == "build":
        build(*a)
    else:
        sys.exit(__doc__)
