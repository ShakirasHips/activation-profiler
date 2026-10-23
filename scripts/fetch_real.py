"""Builds a large real-text training file from Hugging Face Parquet files: general web and encyclopedia text, plus
keyboard-style writing (Reddit posts and comments, emails, chat messages), for distilling on real text.

Usage: python3 -I scripts/fetch_real.py data/real_train.txt [MB, default 500]
Needs pyarrow and huggingface_hub (pip install pyarrow huggingface_hub, in a virtual environment). Reads whole row
groups from random places in each dataset's files, so nothing is downloaded beyond what's kept. Any document sharing
a line with the held-out files (data/*_eval.txt) is left out, whatever dataset it comes from. Documents are separated
by blank lines; a conversation is one document with a turn per line, as in data/typing_seeds.txt.
"""
import glob, random, re, sys, time
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem()


def norm(line):
    return re.sub(r"\s+", " ", line).strip().lower()


def held_out_lines():
    lines = set()
    for path in glob.glob("data/*_eval.txt"):
        lines.update(n for n in map(norm, open(path).read().split("\n")) if len(n) >= 20)
    return lines


def clean(text, cap):
    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r", "").replace("`", "'"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > cap:  # cut at a paragraph (or sentence) boundary
        cut = text.rfind("\n\n", 0, cap)
        if cut < cap // 2:
            cut = text.rfind(". ", 0, cap) + 1
        text = text[: max(cut, cap // 2)].strip()
    return text


def prose_ok(text):
    """Mostly prose: enough letters, not a list of links or numbers."""
    if len(text) < 300:
        return False
    return sum(c.isalpha() for c in text) / len(text) > 0.7 and text.count("http") < 3


def web(r):
    if float(r.get("language_score") or 0) < 0.9:
        return None
    t = clean(r["text"], 4000)
    return t if prose_ok(t) else None


def wiki(r):
    t = clean(r["text"], 3000)
    return t if prose_ok(t) else None


def casual(text):
    t = re.sub(r"https?://\S+|www\.\S+", "", text.replace("\r", "").replace("`", "'"))
    t = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()
    return t if len(t) > 15 and sum(c.isalpha() for c in t) / len(t) > 0.6 else None


def reddit_post(r):
    t = casual(r["body"] or "")
    return clean(t, 3000) if t and len(t) > 80 and "[deleted]" not in t[:20] else None


def reddit_comment(r):
    t = casual(r["text"] or "")
    return t if t and "[deleted]" not in t else None


def email(r):
    t = r["body"] or ""
    # Only what the sender wrote: stop at a quoted or forwarded message.
    t = re.split(r"-{3,}\s*(Original Message|Forwarded by)|\n[ \t]*From:\s|\n>", t)[0]
    # Emails are wrapped at about 78 characters: rejoin the lines of a paragraph that was wrapped.
    paras = [p.split("\n") for p in re.split(r"\n\s*\n", t.replace("\r", ""))]
    t = "\n".join(" ".join(x.strip() for x in p) if max(map(len, p)) >= 60 else "\n".join(p) for p in paras)
    t = casual(t)
    return clean(t, 2000) if t and len(t) > 60 else None


def prompt(r):
    if r["role"] != "prompter" or r["lang"] != "en" or str(r["deleted"]) == "True":
        return None
    return casual(r["text"] or "")


def dialogue(r):
    turns = [casual(c["content"]) for c in r["conversations"]]
    return "\n".join(t for t in turns if t) or None


# (name, file pattern, megabytes, convert, columns). Shares: about 70% general, 30% keyboard-style.
SOURCES = [
    ("fineweb-edu", "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/*.parquet", 0.34, web, ["text", "language_score"]),
    ("fineweb", "datasets/HuggingFaceFW/fineweb/sample/10BT/*.parquet", 0.20, web, ["text", "language_score"]),
    ("wikipedia", "datasets/wikimedia/wikipedia/20231101.en/*.parquet", 0.14, wiki, ["text"]),
    ("reddit posts", "datasets/webis/tldr-17@refs%2Fconvert%2Fparquet/default/partial-train/*.parquet", 0.20, reddit_post, ["body"]),
    ("emails", "datasets/corbt/enron-emails/data/*.parquet", 0.07, email, ["body"]),
    ("reddit comments", "datasets/google-research-datasets/go_emotions/raw/*.parquet", 0.03, reddit_comment, ["text"]),
    ("chat prompts", "datasets/OpenAssistant/oasst2/data/train-*.parquet", 0.01, prompt, ["text", "role", "lang", "deleted"]),
    ("dialogues", "datasets/Estwld/empathetic_dialogues_llm/data/train-*.parquet", 0.01, dialogue, ["conversations"]),
]


def read_group(f, g, columns):
    for attempt in range(6):
        try:
            return f.read_row_group(g, columns=columns).to_pylist()
        except Exception as e:  # rate limits and dropped connections: back off and retry
            print(f"    retry: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    return []


def take(name, pattern, budget, convert, columns, held, seen, rng):
    files = sorted(fs.glob(pattern))
    groups = []
    for p in files:
        f = pq.ParquetFile(fs.open(p, block_size=8 << 20))
        groups += [(p, f, g) for g in range(f.metadata.num_row_groups)]
    rng.shuffle(groups)
    docs, size, dropped, t0 = [], 0, 0, time.time()
    for p, f, g in groups:
        for r in read_group(f, g, columns):
            d = convert(r)
            if not d:
                continue
            key = norm(d[:200])
            if key in seen or any(n in held for n in map(norm, d.split("\n")) if len(n) >= 20):
                dropped += 1
                continue
            seen.add(key)
            docs.append(d)
            size += len(d.encode())
        print(f"  {name}: {size / 1e6:.0f} / {budget / 1e6:.0f} MB, {len(docs)} docs ({time.time() - t0:.0f} s)", file=sys.stderr)
        if size >= budget:
            break
    print(f"{name}: {len(docs)} docs, {size / 1e6:.1f} MB, {dropped} left out (held out or repeated)", file=sys.stderr)
    return docs


def main():
    out = sys.argv[1]
    total = float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 else 500e6
    rng = random.Random(20261021)
    held, seen, docs = held_out_lines(), set(), []
    print(f"{len(held)} held-out lines to keep out", file=sys.stderr)
    for name, pattern, share, convert, columns in SOURCES:
        docs += take(name, pattern, share * total, convert, columns, held, seen, rng)
    rng.shuffle(docs)
    with open(out, "w") as f:
        f.write("\n\n".join(docs) + "\n")
    print(f"{out}: {len(docs)} docs, {sum(len(d.encode()) for d in docs) / 1e6:.0f} MB", file=sys.stderr)


main()
