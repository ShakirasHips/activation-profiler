"""Thinking that ended by itself, and thinking or answers ending in a loop (eight in ten of the last 512 tokens
repeating 8-token runs written before), as docs/chat.md counts the 0.8B's. scripts/count_loops.py <model> <answers.jsonl> (runs/build/q35-sizes/count_loops.py until 2026-11-05)"""
import json, os, sys
sys.path.insert(0, "scripts")
from direction_edit import repeats
from transformers import AutoTokenizer
model, path = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(model)
n = ended = tloop = aloop = 0
lens = []
for line in open(path):
    r = json.loads(line)
    n += 1
    if r.get("think_closed"): ended += 1
    for field, bump in (("thinking", "t"), ("answer", "a")):
        ids = tok(r.get(field) or "", add_special_tokens=False)["input_ids"]
        if field == "thinking": lens.append(len(ids))
        if len(ids) >= 512:
            rep = repeats(ids)[-512:]
            if sum(rep) / 512 >= 0.8:
                if bump == "t": tloop += 1
                else: aloop += 1
lens.sort()
print(f"{path}: {n} answers; thinking ended by itself {ended}, ended in a loop {tloop}, answers ending in a loop {aloop}; thinking tokens median {lens[len(lens)//2] if lens else 0}, max {max(lens) if lens else 0}")
