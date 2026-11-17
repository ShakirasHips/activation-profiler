"""The sentences of scripts/jepa_data.py with the training requests' expectations added, as conversations for
`view-dump` (each sentence the reply to the same question, so its mean state is the sentence's):

    python3 -I scripts/jepa_sent.py <jepa folder>      -> sentences-all.json, expect.json, sent-conv.jsonl
"""
import json
import sys

d = sys.argv[1].rstrip("/")
sent = json.load(open(f"{d}/sentences.json"))
ids = {s: i for i, s in enumerate(sent)}
lists = json.load(open(f"{d}/lists.json"))
expect = {}
for r in json.load(open(f"{d}/requests.json")):
    es = lists.get(r["request"]) or []
    if es:
        expect[r["index"]] = [ids.setdefault(e, len(ids)) for e in es]
json.dump(list(ids), open(f"{d}/sentences-all.json", "w"))
json.dump(expect, open(f"{d}/expect.json", "w"))
with open(f"{d}/sent-conv.jsonl", "w") as f:
    for s in ids:
        f.write(json.dumps({"messages": [{"role": "user", "content": "Say one thing about the page."}, {"role": "assistant", "content": s}]}) + "\n")
print(f"{len(ids)} sentences ({len(ids) - len(sent)} of them expectations of {len(expect)} training requests)")
