"""English Wikipedia as plain text from Hugging Face's wikimedia/wikipedia (20231101.en, 41 Parquet files, about 15 GB),
so a domain's notes can take hundreds of articles without fetching each from Wikipedia's API, which limits
anonymous requests (300 articles took about 35 minutes with fetch_wiki.py). Run with runs/venv's python (pyarrow,
huggingface_hub).

    runs/venv/bin/python -I scripts/wiki_dump.py download runs/wikipedia
    runs/venv/bin/python -I scripts/wiki_dump.py extract runs/wikipedia data/wiki-cat/plumbing.txt data/wiki-cat/diy
        -> data/wiki-cat/diy/<title>.txt for every title in the list found in the dump (redirects aren't in it, so
           list the articles' own titles), the title first, without reference sections, as fetch_wiki.py writes them
    runs/venv/bin/python -I scripts/wiki_dump.py extract-many runs/wikipedia data/wiki-cat data/wiki-cat
        -> the same for every data/wiki-cat/<domain>.txt in one pass over the dump
"""
import glob, os, re, sys

REPO, CONFIG = "wikimedia/wikipedia", "20231101.en"
DROP = {"See also", "References", "External links", "Further reading", "Notes", "Sources", "Bibliography", "Citations"}


def download(out):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{CONFIG}/*.parquet"], local_dir=out)
    print(f"{len(glob.glob(os.path.join(out, CONFIG, '*.parquet')))} files in {out}/{CONFIG}", file=sys.stderr)


def clean(text):
    out = []
    for para in text.split("\n"):
        if para.strip() in DROP:
            break
        out.append(para)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def extract(root, titles_file, out):
    import pyarrow.parquet as pq
    want = {l.strip() for l in open(titles_file) if l.strip()}
    os.makedirs(out, exist_ok=True)
    found = 0
    for f in sorted(glob.glob(os.path.join(root, CONFIG, "*.parquet"))):
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["title", "text"])
            for title, text in zip(t.column("title").to_pylist(), t.column("text").to_pylist()):
                if title in want:
                    body = clean(text)
                    if len(body) >= 500:
                        with open(os.path.join(out, re.sub(r"[^\w (),.-]", "_", title) + ".txt"), "w") as fo:
                            fo.write(f"{title}\n\n{body}\n")
                        found += 1
                    want.discard(title)
        if not want:
            break
    print(f"{found} articles -> {out}; {len(want)} not in the dump (or too short)", file=sys.stderr)


def extract_many(root, lists, out_root):
    """`extract` for several domains in one pass over the dump: lists/<domain>.txt -> out_root/<domain>/."""
    import pyarrow.parquet as pq
    want = {}
    for f in sorted(glob.glob(os.path.join(lists, "*.txt"))):
        d = os.path.basename(f)[:-4]
        os.makedirs(os.path.join(out_root, d), exist_ok=True)
        for t in (l.strip() for l in open(f)):
            if t:
                want.setdefault(t, []).append(d)
    found = {}
    for f in sorted(glob.glob(os.path.join(root, CONFIG, "*.parquet"))):
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["title", "text"])
            for title, text in zip(t.column("title").to_pylist(), t.column("text").to_pylist()):
                for d in want.get(title, ()):
                    body = clean(text)
                    if len(body) >= 500:
                        with open(os.path.join(out_root, d, re.sub(r"[^\w (),.-]", "_", title) + ".txt"), "w") as fo:
                            fo.write(f"{title}\n\n{body}\n")
                        found[d] = found.get(d, 0) + 1
        print(f"{os.path.basename(f)}: {sum(found.values())} articles so far", file=sys.stderr)
    for d in sorted({d for ds in want.values() for d in ds}):
        print(f"{d}: {found.get(d, 0)} articles -> {out_root}/{d}", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "download":
        download(a[0])
    elif cmd == "extract":
        extract(a[0], a[1], a[2])
    elif cmd == "extract-many":
        extract_many(a[0], a[1], a[2])
    else:
        sys.exit(__doc__)
