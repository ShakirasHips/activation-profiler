#!/usr/bin/env python3
"""The agent on 25 prompts over three small projects, each prompt in a fresh copy. python3 agent/bench/bench.py <out folder> [ids...], with an endpoint running (chat-serve on port 8792, or --endpoint in AGENT_ARGS).
AGENT_ARGS in the environment replaces the default (--guided). A check is a shell command run in the project; $OUT is
what the agent said."""
import os, shutil, subprocess, sys, pathlib
HERE = pathlib.Path(sys.argv[1]).resolve()
AGENT = str(pathlib.Path(__file__).resolve().parent.parent / "target/release/agent")
CALC = {"src/calc.py": "def add(a, b):\n    return a - b\n", "test.py": 'from src.calc import add\nassert add(2, 3) == 5\nprint("ok")\n'}
WEB = {
 "index.html": '<!DOCTYPE html>\n<html>\n<head>\n  <title>My page</title>\n  <link rel="stylesheet" href="style.css">\n</head>\n<body>\n  <h1>Counter</h1>\n  <p id="count">0</p>\n  <button id="up">Add one</button>\n  <script src="app.js"></script>\n</body>\n</html>\n',
 "app.js": 'let count = 0;\nconst shown = document.getElementById("count");\ndocument.getElementById("up").addEventListener("click", () => {\n  count -= 1;\n  shown.textContent = count;\n});\n',
 "style.css": 'body {\n  font-family: sans-serif;\n  background: #f4f1ea;\n}\nbutton {\n  padding: 8px 16px;\n}\n'}
INV = {
 "README.md": "# Stockroom\n\nA small library for tracking the stock of a shop: what is on the shelves, how many, and what it is worth.\n",
 "inventory.py": '''"""Stock of a shop."""


class Inventory:
    def __init__(self):
        self.items = {}

    def add_item(self, name, price, quantity=1):
        """Add stock of an item, or more of one already there."""
        if name in self.items:
            self.items[name]["quantity"] += quantity
        else:
            self.items[name] = {"price": price, "quantity": quantity}

    def remove_item(self, name, quantity=1):
        """Take stock away; an item with none left is dropped."""
        if name not in self.items:
            raise KeyError(name)
        self.items[name]["quantity"] -= quantity
        if self.items[name]["quantity"] <= 0:
            del self.items[name]

    def total_value(self):
        """What all the stock is worth."""
        total = 0
        for item in self.items.values():
            total += item["price"] + item["quantity"]
        return total
''',
 "tests/test_inventory.py": '''import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inventory import Inventory

inv = Inventory()
inv.add_item("pen", 2, 10)
inv.add_item("book", 12, 3)
assert inv.total_value() == 56, inv.total_value()
inv.remove_item("pen", 10)
assert "pen" not in inv.items
print("ok")
'''}
T = [
 (CALC, "hello", '! grep -q . "$ERR" || ! grep -q "^\\[ok\\|^\\[failed" "$ERR"; test -s "$OUT"'),
 (CALC, "What files are in this folder?", 'grep -q "test.py" "$OUT" && grep -q "calc.py" "$OUT"'),
 (CALC, "What does src/calc.py do?", 'grep -qi "add\\|subtract\\|difference" "$OUT"'),
 (CALC, "How many lines does test.py have?", 'grep -qw "3\\|three" "$OUT"'),
 (CALC, "python3 test.py fails. Why?", 'grep -qi "subtract\\|a - b\\|minus\\|difference" "$OUT"'),
 (CALC, "Fix the bug in src/calc.py so that add adds.", 'python3 test.py'),
 (CALC, "Create a file hello.txt containing the word hi.", 'grep -qi "hi" hello.txt'),
 (CALC, "Which file defines the function add?", 'grep -q "calc.py" "$OUT"'),
 (CALC, "Add a function sub(a, b) to src/calc.py that subtracts.", 'python3 -c "from src.calc import sub, add; assert sub(5, 3) == 2"'),
 (WEB, "What does app.js do?", 'grep -qi "count\\|click" "$OUT"'),
 (WEB, "The counter goes down when I click the button. Fix it.", 'grep -q "count += 1\\|count++\\|count + 1\\|++count" app.js && grep -q "addEventListener" app.js && ! grep -q "^```" app.js'),
 (WEB, "Change the page title to Counter Demo.", 'grep -q "<title>Counter Demo</title>" index.html && grep -q "<button" index.html && grep -q "app.js" index.html'),
 (WEB, "Make the button say Click me instead of Add one.", 'grep -q "Click me" index.html && ! grep -q "Add one" index.html && grep -q "</html>" index.html'),
 (WEB, "Which file sets the background colour?", 'grep -q "style.css" "$OUT"'),
 (INV, "What methods does the Inventory class have?", 'grep -q "add_item" "$OUT" && grep -q "remove_item" "$OUT"'),
 (INV, "total_value gives wrong results. Fix it.", 'python3 tests/test_inventory.py'),
 (INV, "Add a method count_items to the Inventory class that returns how many different items there are.", 'python3 -c "from inventory import Inventory; i = Inventory(); i.add_item(\\"a\\", 1); i.add_item(\\"b\\", 2, 5); assert i.count_items() == 2; i.remove_item(\\"a\\")"'),
 (INV, "What does the README say this project is for?", 'grep -qi "stock\\|shop" "$OUT"'),
 (INV, "Which file tests remove_item?", 'grep -q "test_inventory" "$OUT"'),
 (INV, "Add a line to README.md that says License: MIT", 'grep -q "MIT" README.md && grep -q "Stockroom" README.md'),
 (CALC, "Run test.py and tell me if it passes.", 'grep -q "run python3 test.py" "$ERR" && grep -qi "fail\\|error\\|not pass\\|does not\\|doesn\\|incorrect\\|wrong\\|no\\b" "$OUT"'),
 (INV, "Run python3 tests/test_inventory.py. Does it pass?", 'grep -q "run python3 tests/test_inventory.py" "$ERR" && grep -qi "fail\\|error\\|not pass\\|does not\\|doesn\\|no\\b" "$OUT"'),
 (CALC, "Fix the bug in src/calc.py, then run test.py to make sure it passes.", 'python3 test.py && grep -q "run python3 test.py" "$ERR"'),
 (INV, "The tests fail. Fix the code.", 'python3 tests/test_inventory.py'),
 (CALC, "Make the test pass.", 'python3 test.py'),
]
# BENCH_CHECK=1: each project's own check is given to the agent (--check), as a user with tests would.
CHECKS = {id(CALC): "python3 test.py", id(WEB): "node --check app.js", id(INV): "python3 tests/test_inventory.py"}
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ids = [int(x) for x in sys.argv[2:]] or range(len(T))
args = os.environ.get("AGENT_ARGS", "--guided").split()
passed = []
for i in ids:
    files, prompt, check = T[i]
    d = HERE / f"proj-{i}"; shutil.rmtree(d, ignore_errors=True)
    for name, body in files.items():
        p = d / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(body)
    o, e = out / f"{i}.out", out / f"{i}.err"
    try:
        extra = ["--check", CHECKS[id(files)]] if os.environ.get("BENCH_CHECK") else []
        r = subprocess.run([AGENT, *args, *extra, "--allow", os.environ.get("BENCH_ALLOW", "write,edit"), "--debug", str(out / "debug.log"), "-p", prompt, "--max-steps", "8", "--max-tokens", "500"], cwd=d, capture_output=True, text=True, timeout=420)
        o.write_text(r.stdout); e.write_text(r.stderr)
    except subprocess.TimeoutExpired:
        o.write_text(""); e.write_text("[timed out]")
    ok = subprocess.run(["bash", "-c", check], cwd=d, env={**os.environ, "OUT": str(o), "ERR": str(e)}, capture_output=True).returncode == 0
    passed.append(ok)
    tools = "; ".join(l[1:60].rstrip("]") for l in e.read_text().splitlines() if l.startswith("["))
    print(f"{'PASS' if ok else 'FAIL'} {i}: {prompt}\n   tools: {tools}\n   said: {' '.join(o.read_text().split())[:170]}", flush=True)
print(f"{sum(passed)} of {len(passed)}")
