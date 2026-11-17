"""A request as a list of expectations (2026-11-16, docs/packages.md, *A list of expectations*): the model asked
for one short sentence for each thing the page must do, in the words a tester watching the page would use.

    python3 -I scripts/intent_list.py <label/key.json | a list of {request}> <out.json> [port]

A chat-serve must be running on the port (8792). Writes {request: [sentences]}.
"""
import json
import re
import sys
import urllib.request

key, out = sys.argv[1], sys.argv[2]
port = sys.argv[3] if len(sys.argv) > 3 else "8792"
SYSTEM = (
    "You write acceptance checks for small web pages. Given what a person asked for, list what a tester who opens "
    "the page and uses it must see for the request to be met. One short plain sentence a line, 3 to 6 lines, no "
    "numbering, nothing else. Each sentence states one thing that can be seen or heard: what the page shows, what "
    "changes when it is left alone, or what changes when a button is pressed, a key is held, or the page is clicked. "
    "Say nothing about the code, the file or how it looks.\n\n"
    "Example request: Make a coin flip with a button.\n"
    "The page shows a button for flipping the coin.\n"
    "The page shows heads or tails.\n"
    "Pressing the button changes the words shown.\n\n"
    "Example request: Make a ball bounce around a canvas.\n"
    "The page has a canvas with something drawn on it.\n"
    "The picture keeps changing when the page is left alone.\n"
    "The drawing moves.")
requests = list(dict.fromkeys(k["request"] for k in json.load(open(key))))
# Goes on from where an earlier run stopped.
try:
    lists = json.load(open(out))
except FileNotFoundError:
    lists = {}
for i, q in enumerate(requests):
    if q in lists:
        continue
    body = json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Request: " + q}],
                       "temperature": 0.1, "seed": 1, "max_tokens": 200}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    text = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
    lines = [re.sub(r"^[-*\d.)\s]+", "", l).strip() for l in text.splitlines()]
    lists[q] = [l for l in lines if len(l.split()) >= 3][:6]
    print(i, q, lists[q], flush=True)
    if i % 20 == 0 or i == len(requests) - 1:
        json.dump(lists, open(out, "w"), indent=1)
