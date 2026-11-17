"""An eight-level conversation asked of chat-serve, each level after the replies before it (2026-11-16: the user's
task-manager test, for the 4B with and without its JavaScript package; docs/packages.md).

    python3 -I scripts/levels_test.py <levels.json> <out.json> <temperature> <seed> -- <chat-serve command ...>

levels.json is a list of prompts; out.json gets [{prompt, reply, finish, tokens, seconds}] a level, and a run that
stopped goes on from the levels it has. The server is started here, fresh for the conversation (it keeps GPU memory
from one request to the next: nine conversations on one server ran the 24 GB GPU out), and again for a level that
fails; a level that fails on a fresh server too is asked with only the exchange before it (`short`), and
recorded as failed if that fails too.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

cut = sys.argv.index("--")
levels, out, temperature, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
command, port, max_tokens = sys.argv[cut + 1:], "8792", 4000
server = None


def serve():
    global server
    if server:
        server.terminate()
        server.wait()
        time.sleep(3)
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            return
        except Exception:
            time.sleep(2)
    raise SystemExit("the server never came up")


def ask(messages):
    body = json.dumps({"messages": messages, "temperature": temperature, "seed": seed, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


rows = json.load(open(out)) if os.path.exists(out) else []
rows = [r for r in rows if r.get("reply") is not None]
messages = [m for r in rows for m in ({"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["reply"]})]
serve()
try:
    for prompt in json.load(open(levels))[len(rows):]:
        messages.append({"role": "user", "content": prompt})
        t, r = time.time(), None
        for attempt in (1, 2):
            try:
                r = ask(messages)
                break
            except Exception as e:
                print(f"level {len(rows) + 1}: {e}; a fresh server", flush=True)
                serve()
                t = time.time()
                if len(rows) and attempt == 1 and os.environ.get("SHORT_FIRST"):
                    break
        short = False
        if r is None and len(messages) > 3:
            # Too long for the GPU in one pass (chat-serve reads the whole conversation at once: about 15,000 tokens
            # ran 24 GB out): asked again with only the exchange before it, which holds the whole program so far.
            try:
                r = ask(messages[-3:])
                short = True
            except Exception as e:
                print(f"level {len(rows) + 1}: {e} with the last exchange alone", flush=True)
        if r is None:
            rows.append({"prompt": prompt, "reply": None, "finish": "failed", "tokens": 0, "seconds": 0})
            json.dump(rows, open(out, "w"), indent=1)
            print(f"level {len(rows)}: failed on a fresh server too", flush=True)
            break
        reply = r["choices"][0]["message"]["content"]
        messages.append({"role": "assistant", "content": reply})
        rows.append({"prompt": prompt, "reply": reply, "finish": r["choices"][0].get("finish_reason"),
                     "tokens": r.get("usage", {}).get("completion_tokens"), "seconds": round(time.time() - t, 1), "short": short})
        json.dump(rows, open(out, "w"), indent=1)
        print(f"level {len(rows)}: {rows[-1]['tokens']} tokens, {rows[-1]['finish']}, {rows[-1]['seconds']} s", flush=True)
finally:
    server.terminate()
    server.wait()
