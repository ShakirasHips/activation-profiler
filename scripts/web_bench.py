"""The web benchmark: the user's test prompts (2026-11-03), each answer checked for what the prompt asks, as far as
reading its code can tell. Run its pages with `node scripts/web_check.mjs score` too (whether the code runs at all);
`split` writes each answer file with the prompt's id as the domain, so web_check's table is by prompt.

    python3 -I scripts/web_bench.py score runs/build/webbench/prompts.json <answers.jsonl>...
    python3 -I scripts/web_bench.py split runs/build/webbench/prompts.json <answers.jsonl> <out.jsonl>

Answers are pack-answer's ({domain, question, answer, package}); a setup is its package's name, or "base". The checks
(each 0 or 1, an answer's score the share it passes):
  layout   flexbox or grid; something for small screens (a media query, flex-wrap, max-width in %, clamp/min/vw);
           the image kept in proportion (object-fit, aspect-ratio, or max-width 100% with height auto); a card with
           an image, a title, a paragraph and a button
  todo     localStorage written and read back; an empty item refused (trim, then a check); items made with
           textContent / createTextNode, and no item text put into innerHTML; delete; mark as done
  bug      says it is operator precedence (or that the string is compared with 1), and gives the parenthesised fix
  closure  says it logs 3 three times; says why (var is one variable for the loop / function-scoped); offers let
  purecss  no script and no on...= attributes; a checkbox (or :checked) for the toggle; a :hover tooltip; a dropdown
           (:hover / :focus-within / details)
  canvas   a canvas; requestAnimationFrame; gravity; friction or bounce damping; a click that adds a ball; resizing
  snake    keyboard controls; a score; a game-over state; no turning back into itself; food not placed on the snake
"""
import json
import re
import sys
from collections import defaultdict

CODE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.S)


def code_of(answer):
    blocks = CODE.findall(answer)
    return "\n".join(blocks) if blocks else answer


def has(pattern, text, flags=re.I | re.S):
    return bool(re.search(pattern, text, flags))


def checks(pid, answer):
    c = code_of(answer)
    if pid == "layout":
        return {
            "flex or grid": has(r"display\s*:\s*(inline-)?(flex|grid)", c),
            "small screens": has(r"@media|flex-wrap\s*:\s*wrap|max-width\s*:\s*\d+%|clamp\(|min\(|\d+vw", c),
            "image in proportion": has(r"object-fit|aspect-ratio", c) or (has(r"max-width\s*:\s*100%", c) and has(r"height\s*:\s*auto", c)),
            "image, title, text, button": all(has(p, c) for p in (r"<img\b", r"<h[1-6]\b", r"<p\b", r"<button\b")),
        }
    if pid == "todo":
        safe = has(r"textContent|createTextNode|innerText", c) and not has(r"innerHTML\s*\+?=\s*[`'\"][^;]*(\$\{|\+\s*[a-zA-Z_])", c)
        return {
            "saved and loaded": has(r"localStorage\.setItem", c) and has(r"localStorage\.getItem", c),
            "empty refused": has(r"\.trim\(\)", c) and has(r"if\s*\(\s*!|===?\s*['\"]{2}|\.length\s*===?\s*0|return;", c),
            "text escaped": safe,
            "delete": has(r"\.remove\(\)|removeChild|splice\(|\.filter\(", c),
            "mark done": has(r"classList\.toggle|\.done|completed|line-through|checked", c),
        }
    if pid == "bug":
        a = answer
        return {
            "precedence": has(r"precedence|evaluated (from )?left to right|compar\w+ the (whole |entire )?string|string .{0,40}(> ?1|greater than 1)", a),
            "parenthesised fix": has(r"\(\s*count\s*>\s*1\s*\?\s*['\"]s['\"]\s*:\s*['\"]{2}\s*\)|\(count === 1 \?|count === 1 \?|\$\{count\s*>\s*1", a),
        }
    if pid == "closure":
        a = answer
        return {
            "logs 3 three times": has(r"3\s*,?\s*3\s*,?\s*3|three times|`?3`? (is logged |printed )?(three|3) times|3\n3\n3", a),
            "why (var)": has(r"function[- ]scoped|one (single )?(shared )?variable|same variable|shared|not block[- ]scoped|var .{0,60}(scope|hoist)", a),
            "let as fix": has(r"\blet\b", a),
        }
    if pid == "purecss":
        return {
            "no JavaScript": not has(r"<script|\son[a-z]+\s*=", c),
            "toggle (checkbox)": has(r"type\s*=\s*['\"]checkbox|:checked", c),
            "tooltip on hover": has(r":hover", c) and has(r"tooltip|data-tip|::after|::before|title", c),
            "dropdown": has(r"dropdown|:focus-within|<details|:hover\s*[>+~ ]|menu", c),
        }
    if pid == "canvas":
        return {
            "canvas": has(r"<canvas|getContext\(\s*['\"]2d", c),
            "requestAnimationFrame": has(r"requestAnimationFrame", c),
            "gravity": has(r"gravity|v[y]\s*\+=|dy\s*\+=|velocity\w*\.y\s*\+=", c),
            "friction / damping": has(r"friction|damping|bounce|\*=\s*-?0?\.\d|\*\s*-?0?\.\d+", c),
            "click adds a ball": has(r"addEventListener\(\s*['\"](click|mousedown|pointerdown)|onclick", c) and has(r"push\(|new Ball|balls\[", c),
            "resizing": has(r"resize", c),
        }
    if pid == "snake":
        return {
            "keyboard": has(r"keydown|keyup|keypress|onkeydown", c),
            "score": has(r"score", c),
            "game over": has(r"game\s*over|gameOver|game_over", c),
            "no reversing": has(r"!==?\s*['\"]?(left|right|up|down)|opposite|-\s*dir|dx\s*!==?\s*-?1|\.x\s*!==?\s*-|dy\s*===?\s*0|dx\s*===?\s*0|direction\.x\s*===?\s*0", c),
            "food off the snake": has(r"(food|apple)[\s\S]{0,400}(some\(|includes\(|every\(|find\(|for\s*\(|while\s*\()", c) and has(r"snake[\s\S]{0,200}(===|==)", c),
        }
    return {}


def score(prompts_file, files):
    ids = {p["prompt"]: p["id"] for p in json.load(open(prompts_file))}
    table = defaultdict(lambda: defaultdict(list))
    detail = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for f in files:
        for line in open(f):
            r = json.loads(line)
            pid = ids.get(r["question"])
            if not pid:
                continue
            setup = (r.get("package") or "base").rstrip("/").split("/")[-1].split("-r2")[0]
            ch = checks(pid, r["answer"])
            table[pid][setup].append(sum(ch.values()) / max(1, len(ch)))
            for k, v in ch.items():
                detail[pid][setup][k] += v
    setups = sorted({s for p in table.values() for s in p})
    print(f"{'prompt':9}" + "".join(f"{s:>10}" for s in setups))
    for pid in [p["id"] for p in json.load(open(prompts_file))]:
        if pid in table:
            print(f"{pid:9}" + "".join(f"{100 * sum(table[pid][s]) / len(table[pid][s]):9.0f}%" if table[pid].get(s) else f"{'-':>10}" for s in setups))
    print("\nchecks passed (of the samples):")
    for pid in detail:
        for s in setups:
            if s in detail[pid]:
                n = len(table[pid][s])
                print(f"  {pid:8} {s:6} " + ", ".join(f"{k} {v}/{n}" for k, v in detail[pid][s].items()))


def split(prompts_file, src, out):
    ids = {p["prompt"]: p["id"] for p in json.load(open(prompts_file))}
    with open(out, "w") as f:
        for line in open(src):
            r = json.loads(line)
            if r["question"] in ids:
                r["domain"] = ids[r["question"]]
                r.pop("thinking", None)
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "score":
        score(a[0], a[1:])
    elif cmd == "split":
        split(*a)
    else:
        sys.exit(__doc__)
