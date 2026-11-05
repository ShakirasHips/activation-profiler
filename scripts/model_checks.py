"""front-end/chat/model-checks.js: for each model file the chat may load, a known prompt's tokens and the tokens the
reference (PyTorch on the page's weights) puts first, from the model's self-test cases (chat-export's file with
qwen35_reference.py's logits). The chat runs the prompt after loading a model on either device and, if the device's
likeliest token isn't among them, warns and leaves the GPU for the CPU (2026-11-05: Firefox's 2 GB buffer limit had
the 4B on its GPU write runs of ! and " with no error anywhere).

    runs/tts-venv312/bin/python -I scripts/model_checks.py <self-test json>... [--top 3]
"""
import json
import os
import sys

import numpy as np

OUT = "front-end/chat/model-checks.js"
top_n = 3
files = []
args = sys.argv[1:]
while args:
    a = args.pop(0)
    if a == "--top":
        top_n = int(args.pop(0))
    else:
        files.append(a)
checks = json.loads(open(OUT).read().split("=", 1)[1].rstrip().rstrip(";")) if os.path.exists(OUT) else {}
for f in files:
    t = json.load(open(f))
    case = t["cases"][0]
    logits = np.array(case["logits"])
    top = [int(i) for i in np.argsort(-logits)[:top_n]]
    name = os.path.basename(t["model"])
    checks[name] = {"ids": case["ids"], "top": top, "from": os.path.basename(f)}
    print(f"{name}: {len(case['ids'])} tokens, top {top}")
open(OUT, "w").write("// Written by scripts/model_checks.py; do not edit.\nexport const CHECKS = " + json.dumps(checks, indent=1) + ";\n")
print(f"wrote {OUT} ({len(checks)} models)")
