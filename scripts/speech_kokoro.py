"""Kokoro's own reading (misaki, as KPipeline phonemizes) of every line of a speech test file and of its accepted
readings, for scripts/speech_check.mjs: <test.jsonl> -> <out.json>. A <...> in an accepted reading is phonemes as
they are.
    node scripts/speech_check.mjs --plain runs/build/speech/plain.jsonl   # the lines as the page's voice gets them
    runs/tts-venv312/bin/python -I scripts/speech_kokoro.py runs/build/speech/plain.jsonl runs/build/speech/kokoro.json
"""
import json, re, sys
from kokoro import KPipeline

pipe = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
said = lambda s: "".join(p if i % 2 else (pipe.g2p(p)[0] if p.strip() else p) for i, p in enumerate(re.split(r"<([^>]*)>", s)))
out = [{"text": r["text"], "ps": said(r["text"]), "say": [said(s) for s in r["say"]]} for r in map(json.loads, open(sys.argv[1]))]
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
