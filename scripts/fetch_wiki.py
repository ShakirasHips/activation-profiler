"""Wikipedia articles as plain text, for retrieve-build's passage stores.

    python3 -I scripts/fetch_wiki.py data/wiki/pets.txt data/wiki/pets
        -> data/wiki/pets/<title>.txt for every title in the list (one a line; redirects followed), the article's
           text with its title as the first line, without its reference sections
"""
import json, os, re, sys, time, urllib.error, urllib.parse, urllib.request

API = "https://en.wikipedia.org/w/api.php"
DROP = {"See also", "References", "External links", "Further reading", "Notes", "Sources", "Bibliography", "Citations"}


def article(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
                                "redirects": 1, "format": "json", "titles": title})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "activation-profiler retrieval test (python urllib)"})
    for wait in (5, 15, 45, 120, None):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                page = next(iter(json.load(r)["query"]["pages"].values()))
            return page.get("title", title), page.get("extract", "")
        except urllib.error.HTTPError as e:
            # Wikipedia limits anonymous requests: wait as long as it asks, or longer each time.
            if e.code != 429 or wait is None:
                raise
            time.sleep(max(wait, int(e.headers.get("Retry-After") or 0)))


def clean(text):
    # Sections are plain lines; drop everything from the first reference section on.
    out = []
    for para in text.split("\n"):
        if para.strip() in DROP:
            break
        out.append(para)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def main(titles, out):
    os.makedirs(out, exist_ok=True)
    done = {l.split("\n", 1)[0] for l in (open(os.path.join(out, f)).readline() for f in os.listdir(out))}
    for t in [l.strip() for l in open(titles) if l.strip()]:
        if t in done:
            continue
        name, text = article(t)
        text = clean(text)
        if len(text) < 500:
            print(f"{t}: missing or too short, skipped", file=sys.stderr)
            continue
        with open(os.path.join(out, re.sub(r"[^\w (),.-]", "_", name) + ".txt"), "w") as f:
            f.write(f"{name}\n\n{text}\n")
        done.add(name)
        print(f"{t} -> {name}: {len(text)} characters", file=sys.stderr)
        time.sleep(3)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
