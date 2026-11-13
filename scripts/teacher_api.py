"""A hosted model's answers to a file of requests, one each, as conversations (for scripts/web_behave.mjs probe),
through an OpenAI-style endpoint (OpenRouter by default; the key in OPENROUTER_API_KEY).

    python3 -I scripts/teacher_api.py <model> <requests.jsonl> <out conv.jsonl> [--system <file>] [--max-tokens N]
        [--parallel N] [--first N]

A request a line ({"messages": [{"role": "user", ...}]}); the output adds the reply and keeps the request's line
number (`i`), in the order answers arrive. Goes on from where it stopped; prints tokens and cost at the end.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("TEACHER_URL", "https://openrouter.ai/api/v1/chat/completions")


def ask(model, system, q, max_tokens):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7,
            "reasoning": {"effort": "low", "exclude": True}, "usage": {"include": True}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                                                                   "Content-Type": "application/json", "X-Title": "program-teacher"})
    for attempt in range(6):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=600))
            if "choices" in r and r["choices"][0]["message"].get("content"):
                return r["choices"][0]["message"]["content"], r.get("usage", {})
            err = json.dumps(r)[:300]
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:300]!r}"
            if e.code in (400, 401, 402, 403, 404):
                raise SystemExit(f"{model}: {err}")
        except Exception as e:  # timeouts, resets
            err = repr(e)
        time.sleep(3 * 2**attempt)
    print(f"gave up on a request: {err}", file=sys.stderr, flush=True)
    return None, {}


def main():
    a = sys.argv[1:]
    model, src, out = a[0], a[1], a[2]
    opt = lambda n, d: a[a.index(n) + 1] if n in a else d
    system = open(opt("--system", "")).read().strip() if "--system" in a else None
    max_tokens, parallel = int(opt("--max-tokens", 6000)), int(opt("--parallel", 8))
    rows = [json.loads(l)["messages"][0]["content"] for l in open(src)][: int(opt("--first", 10**9))]
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    todo = [i for i in range(len(rows)) if i not in done]
    lock, tot = threading.Lock(), {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "n": 0}
    f = open(out, "a")

    def one(i):
        reply, u = ask(model, system, rows[i], max_tokens)
        with lock:
            if reply is not None:
                f.write(json.dumps({"i": i, "messages": [{"role": "user", "content": rows[i]}, {"role": "assistant", "content": reply}]}) + "\n")
                f.flush()
            for k in ("prompt_tokens", "completion_tokens", "cost"):
                tot[k] += u.get(k) or 0
            tot["n"] += 1
            if tot["n"] % 20 == 0 or tot["n"] == len(todo):
                print(f"{tot['n']}/{len(todo)}: {tot['prompt_tokens']} read, {tot['completion_tokens']} written, ${tot['cost']:.3f}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, todo))


main()
