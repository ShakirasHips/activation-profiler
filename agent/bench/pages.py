#!/usr/bin/env python3
"""Test-and-retry on web programs: the agent, guided with the site's packages, is asked for N programs the wide test
holds out (runs/build/jepa/wide-q), each in an empty folder; a page it writes is opened in the browser and written
again when it fails (up to four tries). python3 agent/bench/pages.py <out folder> [N]; an endpoint started with
chat-serve --route must be running. Prints for each how many tries were not kept and whether what is left works."""
import json, pathlib, re, subprocess, sys
REPO = pathlib.Path(__file__).resolve().parents[2]
AGENT = str(REPO / "agent/target/release/agent")
out = pathlib.Path(sys.argv[1]).resolve(); n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
asks = [json.loads(l)["messages"][0]["content"] for l in open(REPO / "runs/build/jepa/wide-q/js/train.jsonl")]
asks = [a for a in asks if re.match(r"(?i)(make|create|build|write|draw)\b", a) and re.search(r"(?i)\b(page|canvas|animation|game|simulation|app|clock|calculator|timer|quiz|counter|tracker|form)\b", a)][:n]
first = kept = 0
for i, ask in enumerate(asks):
    d = out / f"p{i}"; d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir(): f.unlink()
    try:
        r = subprocess.run([AGENT, "--guided", "--packages", "--allow", "write", "-p", ask], cwd=d, capture_output=True, text=True, timeout=1500)
        err = r.stderr
    except subprocess.TimeoutExpired:
        err = "[timed out]"
    (d / "agent.err").write_text(err)
    tries = err.count("Not kept:")
    page = d / "index.html"
    works = False
    if page.exists():
        c = subprocess.run(["node", str(REPO / "scripts/web_behave.mjs"), "page", str(page)], capture_output=True, text=True, timeout=120)
        works = json.loads(c.stdout.strip().splitlines()[-1])["works"] if c.stdout.strip() else False
    passed = works and "did not pass" not in err
    first += passed and tries == 0; kept += passed
    print(f"{'PASS' if passed else 'FAIL'} tries not kept {tries}: {ask[:90]}", flush=True)
print(f"first try {first} of {len(asks)}; within four tries {kept} of {len(asks)}")
