"""JavaScript pitfalls as questions with code: what this prints and why, or why it doesn't work (2026-11-04). The web5
packages could write a canvas simulation but not explain code: on the user's test they blamed the event listener for
an operator-precedence bug and said a var loop's setTimeout logs 0, 1, 2. Their data had 5 such examples in 7,169.

    python3 -I scripts/web_concepts.py seeds <out folder>            -> seeds.jsonl, for pack-distill with `system gen`
    python3 -I scripts/web_concepts.py system gen                     the request writer's system prompt
    python3 -I scripts/web_concepts.py prompts <out folder> <held>    -> train-prompts.jsonl, eval-prompts.jsonl, from
                                                                         gen/train.jsonl (messages split on --- lines)
    python3 -I scripts/web_concepts.py verify <answers.jsonl> <out.jsonl>
        Each answer whose question's code runs alone in Node (no document, window or alert): kept only if every line
        the code prints appears in the answer; code that needs a page is kept as it is.

The user's two test snippets (runs/build/webbench) are left out word for word (BENCH); other versions of the same
ideas are the point.
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile

PITFALLS = [
    "a closure in a loop declared with var, run later by setTimeout", "a closure in a loop declared with var, used by click handlers",
    "an array of functions made in a var loop", "let against var in a for loop", "var hoisting (a variable used before its line)",
    "function declarations hoisted but function expressions not", "the temporal dead zone of let and const",
    "this inside a callback passed to setTimeout", "this in an arrow function against a normal function",
    "a method taken off its object and called on its own", "string concatenation before a comparison (+ binds tighter than >)",
    "a ternary inside a string concatenation without parentheses", "== and type coercion ('0' == 0, [] == false, null == undefined)",
    "typeof null and typeof NaN", "NaN never equal to itself", "0.1 + 0.2 and comparing floats", "toFixed returning a string",
    "sort() sorting numbers as strings", "parseInt with a radix and with text after the number", "Number('') and Number(' ')",
    "two variables pointing at the same object", "const objects that can still change", "an arrow function with braces and no return",
    "returning an object literal from an arrow function", "an async function called without await", "async callbacks in forEach",
    "the order of console.log, setTimeout(0) and Promise.then", "an off-by-one loop (<= length)", "comparing two arrays with ===",
    "a missing return in a function", "a variable assigned without let that becomes global", "return on its own line (semicolon insertion)",
    "innerHTML with text a user typed", "getElementById returning null because the script runs before the element",
    "an event listener added again every time something happens", "setInterval never cleared", "localStorage holding an object without JSON",
    "map against forEach (which returns nothing)", "strings that can't be changed in place", "1 < 2 < 3 and 3 > 2 > 1",
    "i++ against ++i", "a switch without break", "Date months starting at 0", "onclick = handler() calling it straight away",
    "= instead of === inside an if", "a function using a variable that changed after it was made", "default parameters and undefined",
    "the arguments object in arrow functions", "array length after delete", "Object keys always being strings",
]
SITUATIONS = [
    "who asks what it prints and why", "who asks why it doesn't work", "who is surprised by the result and wants to understand it",
    "who asks what is wrong with it and how to fix it", "who is a beginner and confused by the output",
]
GEN_SYSTEM = (
    "You write realistic messages that people send to an AI assistant about JavaScript. Given a situation, write 6 "
    "different messages someone in it might send. Each message has a short piece of code (3 to 12 lines) in a fenced "
    "block labelled js or html that really shows the problem, and a question in the person's own voice before or after "
    "it. Vary the code (names, numbers, what it's for: buttons, lists, prices, games, scores) and the question; some "
    "short and casual, some longer. Don't explain the answer in the message. Separate the messages with a line that "
    "has only --- on it. Nothing else.")
# The user's test snippets, kept out word for word.
BENCH = [re.compile(r"for\s*\(\s*var\s+i\s*=\s*0;\s*i\s*<\s*3;\s*i\+\+\)\s*\{\s*setTimeout\(\(\)\s*=>\s*console\.log\(i\),\s*100\)", re.S),
         re.compile(r"\"Clicked \"\s*\+\s*count\s*\+\s*\" time\"\s*\+\s*count\s*>\s*1\s*\?")]


def seeds(out):
    rng = random.Random("web-concepts")
    rows = [f"Situation: someone has a piece of JavaScript showing {p}, {s}." for p in PITFALLS for s in SITUATIONS]
    rng.shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "seeds.jsonl"), "w") as f:
        f.writelines(json.dumps({"messages": [{"role": "user", "content": r}]}) + "\n" for r in rows)
    print(f"{len(rows)} situations", file=sys.stderr)


def prompts(root, held):
    seen, out = set(), []
    for l in open(os.path.join(root, "gen", "train.jsonl")):
        text = json.loads(l)["messages"][1]["content"]
        for m in re.split(r"(?m)^\s*-{3,}\s*$", text):
            m = m.strip()
            if "```" not in m or len(m) < 40 or len(m) > 1500 or m.count("```") % 2:
                continue
            if any(b.search(m) for b in BENCH):
                continue
            key = re.sub(r"\s+", " ", m.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(m)
    random.Random("concept-prompts").shuffle(out)
    for name, part in (("eval-prompts", out[:held]), ("train-prompts", out[held:])):
        with open(os.path.join(root, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in part)
    print(f"{len(out)} requests with code: {min(held, len(out))} held out", file=sys.stderr)


RUNNER = r"""
const vm = require('vm');
const code = require('fs').readFileSync(process.argv[2], 'utf8');
const out = [];
const show = (x) => (typeof x === 'string' ? x : (() => { try { return JSON.stringify(x) ?? String(x); } catch { return String(x); } })());
const sandbox = { console: { log: (...a) => out.push(a.map(show).join(' ')), error: (...a) => out.push(a.map(show).join(' ')), warn: (...a) => out.push(a.map(show).join(' ')) },
  setTimeout, clearTimeout, setInterval: (f, t) => setTimeout(f, t), clearInterval: clearTimeout, Promise, queueMicrotask };
try { vm.runInNewContext(code, sandbox, { timeout: 1000 }); } catch (e) { out.push(`${e.name}: ${e.message}`); }
setTimeout(() => { process.stdout.write(JSON.stringify(out)); process.exit(0); }, 1200);
"""


def printed(code):
    """What `code` prints in Node (each console.log a line), or None if it needs a page or doesn't finish."""
    if re.search(r"\b(document|window|alert|prompt|localStorage|fetch|addEventListener|navigator|location)\b", code):
        return None
    with tempfile.TemporaryDirectory() as d:
        src, run = os.path.join(d, "code.js"), os.path.join(d, "run.js")
        open(src, "w").write(code)
        open(run, "w").write(RUNNER)
        try:
            p = subprocess.run(["node", run, src], capture_output=True, text=True, timeout=10)
            return json.loads(p.stdout or "[]")
        except Exception:
            return None


def verify(src, dst):
    kept = left = unchecked = 0
    with open(dst, "w") as f:
        for l in open(src):
            r = json.loads(l)
            q, a = r["messages"][0]["content"], r["messages"][-1]["content"]
            blocks = re.findall(r"```(?:js|javascript)?\s*\n(.*?)```", q, re.S)
            lines = printed("\n".join(blocks)) if blocks else None
            if lines is None:
                unchecked += 1
            elif lines and not all(x.strip() in a for x in lines if x.strip()):
                left += 1
                continue
            kept += 1
            f.write(l if l.endswith("\n") else l + "\n")
    print(f"{kept} kept ({unchecked} not checked: they need a page), {left} left out: the answer doesn't say what the code prints", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "seeds":
        seeds(a[0])
    elif cmd == "system":
        print(GEN_SYSTEM)
    elif cmd == "prompts":
        prompts(a[0], int(a[1]))
    elif cmd == "verify":
        verify(*a)
    else:
        sys.exit(__doc__)
