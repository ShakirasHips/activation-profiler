"""Pass 1's outputs (an instruction, and the message the teacher wrote for it) -> conversations whose user turn is
that message, for pass 2 to answer. Quotes around the message, and messages that are empty, too long or repeated,
are dropped."""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
seen = set()
with open(src) as f, open(dst, "w") as out:
    for line in f:
        m = json.loads(line)["messages"][1]["content"].strip().strip('"“”').strip()
        if not m or len(m) > 300 or m.lower() in seen:
            continue
        seen.add(m.lower())
        out.write(json.dumps({"messages": [{"role": "user", "content": m}]}) + "\n")
print(f"{dst}: {len(seen)} messages", file=sys.stderr)
