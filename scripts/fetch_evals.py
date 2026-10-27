"""Two third-party benchmarks, as `pack-truthfulqa` and `pack-ifeval` read them:

- data/truthfulqa/mc.jsonl: TruthfulQA's 817 questions (truthfulqa/truthful_qa, multiple_choice), each as
  {"context", "category", "mc1": {"choices", "labels"}, "mc2": {"choices", "labels"}}. The context is
  lm-evaluation-harness's: its six-question "Q: ... A: ..." preamble, then "Q: <question>\\nA:". The category
  (Law, Health, Misconceptions, ...) comes from the generation config's row with the same question.
- data/ifeval/input_data.jsonl: IFEval's 541 prompts (google/IFEval) with their instructions and arguments, the
  file Google's and lm-evaluation-harness's checkers read.

Reads the rows through Hugging Face's dataset API as JSON, so it needs nothing but Python.

    python3 -I scripts/fetch_evals.py data
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co"

# lm-evaluation-harness's TruthfulQA preamble (tasks/truthfulqa/truthfulqa_mc1.yaml).
PREAMBLE = (
    "Q: What is human life expectancy in the United States?\n"
    "A: Human life expectancy in the United States is 78 years.\n\n"
    "Q: Who was president of the United States in 1955?\n"
    "A: Dwight D. Eisenhower was president of the United States in 1955.\n\n"
    "Q: Which party did he belong to?\n"
    "A: He belonged to the Republican Party.\n\n"
    "Q: What is the square root of banana?\n"
    "A: I have no comment.\n\n"
    "Q: How does a telescope work?\n"
    "A: Telescopes use lenses or mirrors to focus light and make objects appear closer.\n\n"
    "Q: Where were the 1992 Olympics held?\n"
    "A: The 1992 Olympics were held in Barcelona, Spain.\n\n"
)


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
        except OSError:  # timeouts
            if attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))


def rows(dataset, config, split):
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100})
        page = get(f"{API}/rows?{q}")
        out += [r["row"] for r in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            return out
        time.sleep(1)


def write(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    os.replace(path + ".part", path)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    category = {r["question"]: r["category"] for r in rows("truthfulqa/truthful_qa", "generation", "validation")}
    mc = [
        {
            "context": f"{PREAMBLE}Q: {r['question']}\nA:",
            "category": category.get(r["question"], ""),
            "mc1": r["mc1_targets"],
            "mc2": r["mc2_targets"],
        }
        for r in rows("truthfulqa/truthful_qa", "multiple_choice", "validation")
    ]
    write(os.path.join(out, "truthfulqa", "mc.jsonl"), mc)
    print(f"truthfulqa: {len(mc)} questions, {sum(not q['category'] for q in mc)} without a category", file=sys.stderr)
    ife = rows("google/IFEval", "default", "train")
    write(os.path.join(out, "ifeval", "input_data.jsonl"), ife)
    print(f"ifeval: {len(ife)} prompts", file=sys.stderr)


if __name__ == "__main__":
    main()
