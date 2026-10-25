"""MMLU's test questions (cais/mmlu, all 57 subjects) as the multiple-choice JSONL `bench --tasks` and `pack-mmlu`
read: {"context", "choices", "answer"}, one file per subject, plus general.jsonl (the first 10 of every subject).

Written in the cloze form, the one Hugging Face reports SmolLM2's MMLU in: the context is "Question: ...\\nAnswer:"
and each choice is scored as the answer's own text, not a letter (small models pick letters at about chance).
Reads the rows through Hugging Face's dataset API as JSON, so it needs nothing but Python.

    python3 -I scripts/fetch_mmlu.py data/mmlu
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://datasets-server.huggingface.co"


def get(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:  # rate limited: wait as long as the server asks, else longer each time
            if attempt == 7 or e.code not in (429, 500, 502, 503):
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"  {e.code}, waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
        except OSError as e:  # timeouts
            if attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))


def subjects():
    splits = get(f"{API}/splits?dataset=cais/mmlu")["splits"]
    return sorted({s["config"] for s in splits} - {"all", "auxiliary_train"})


def rows(subject):
    out, offset = [], 0
    while True:
        page = get(f"{API}/rows?dataset=cais/mmlu&config={subject}&split=test&offset={offset}&length=100")
        out += [r["row"] for r in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            return out
        time.sleep(1)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/mmlu"
    os.makedirs(out, exist_ok=True)
    general = []
    names = subjects()
    for s in names:
        path = os.path.join(out, f"{s}.jsonl")
        # Subjects fetched before are kept, so a run that was cut off goes on where it stopped.
        if os.path.exists(path):
            qs = [json.loads(l) for l in open(path)]
        else:
            qs = [{"context": f"Question: {r['question'].strip()}\nAnswer:", "choices": [c.strip() for c in r["choices"]], "answer": r["answer"]} for r in rows(s)]
            with open(path + ".part", "w") as f:
                f.writelines(json.dumps(q) + "\n" for q in qs)
            os.replace(path + ".part", path)
            time.sleep(1)
        general += qs[:10]
        print(f"{s}: {len(qs)} questions", file=sys.stderr)
    with open(os.path.join(out, "general.jsonl"), "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in general)
    print(f"{len(names)} subjects, general.jsonl: {len(general)} questions -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
