"""Wikipedia articles as plain text, for retrieve-build's passage stores.

    python3 -I scripts/fetch_wiki.py categories data/wiki-cat/diy.txt 800 Plumbing "Home improvement" ...
        -> the articles of those categories and their direct subcategories (theirs first), at most 800; the texts
           come from the dump (scripts/wiki_dump.py extract)

    python3 -I scripts/fetch_wiki.py data/wiki/pets.txt data/wiki/pets
        -> data/wiki/pets/<title>.txt for every title in the list (one a line; redirects followed), the article's
           text with its title as the first line, without its reference sections
    python3 -I scripts/fetch_wiki.py search pets data/wiki/pets-search.txt 400 300
        -> the 300 articles Wikipedia's search finds most for 400 of the domain's training questions (first user
           turns of data/domains/pets/train.jsonl and route-chat.jsonl, never the held-out ones), that the domain's
           list doesn't have yet: what people ask, rather than what an encyclopedia's list of topics would name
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


STOP = set("the a an and or of to in on for is are was were be been it its this that with as at by from you your i "
           "my me we our they their he she his her not no do does did can could should would will have has had if "
           "but so what how why when where which who there than then them these those any some all just get got im "
           "ive dont about any anyone know really want need like one also very much more thanks help please".split())


def search(query, n=5):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n, "srnamespace": 0,
                                "format": "json"})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "activation-profiler retrieval test (python urllib)"})
    for wait in (5, 15, 45, 120, None):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return [h["title"] for h in json.load(r).get("query", {}).get("search", [])]
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            time.sleep(max(wait, int(e.headers.get("Retry-After") or 0)))


def questions(domain, n):
    out = []
    for name in ("train.jsonl", "route-chat.jsonl"):
        p = os.path.join("data/domains", domain, name)
        if os.path.isfile(p):
            for l in open(p):
                u = next((m["content"] for m in json.loads(l).get("messages", []) if m["role"] == "user"), None)
                if u:
                    out.append(u)
    import random
    random.Random(f"wiki-{domain}").shuffle(out)
    return out[:n]


def find(domain, out, n_questions, n_titles):
    """Searches Wikipedia with each question's first 12 words that say something (its title, for a forum post), and
    keeps the titles found most often, weighted by rank (1 for the first hit, 1/2 the second, ...)."""
    have = set()
    for p in (os.path.join("data/wiki", f"{domain}.txt"), out):
        if os.path.isfile(p):
            have |= {l.strip() for l in open(p) if l.strip()}
    score = {}
    qs = questions(domain, n_questions)
    for i, q in enumerate(qs):
        words = [w for w in re.findall(r"[A-Za-z0-9']+", q.split("\n", 1)[0]) if w.lower() not in STOP][:12]
        if len(words) < 2:
            continue
        for rank, t in enumerate(search(" ".join(words))):
            score[t] = score.get(t, 0) + 1 / (rank + 1)
        if i % 50 == 49:
            print(f"{domain}: {i + 1}/{len(qs)} questions searched, {len(score)} titles", file=sys.stderr)
        time.sleep(1)
    picked = [t for t, _ in sorted(score.items(), key=lambda x: -x[1]) if t not in have and not t.startswith("List of")]
    with open(out, "w") as f:
        f.write("\n".join(picked[:n_titles]) + "\n")
    print(f"{domain}: {min(n_titles, len(picked))} titles -> {out}", file=sys.stderr)


def members(category, kinds="page|subcat"):
    """A category's articles and subcategories (titles), following continuations."""
    out, cont = [], {}
    while True:
        q = urllib.parse.urlencode({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{category}",
                                    "cmtype": kinds, "cmlimit": 500, "format": "json", **cont})
        req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "activation-profiler retrieval test (python urllib)"})
        for wait in (5, 15, 45, 120, None):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or wait is None:
                    raise
                time.sleep(max(wait, int(e.headers.get("Retry-After") or 0)))
        out += [(m["title"], m["ns"]) for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data:
            return out
        cont = {"cmcontinue": data["continue"]["cmcontinue"]}
        time.sleep(1)


def categories(out, cap, cats):
    """Articles in `cats` and their direct subcategories, the categories' own first, at most `cap`: a domain's
    curated reading, where search results were mostly years, news and celebrities."""
    seen, titles, subs = set(), [], []
    for c in cats:
        got = members(c)
        if not got:
            print(f"Category:{c}: empty or missing", file=sys.stderr)
        titles += [t for t, ns in got if ns == 0]
        subs += [t.split(":", 1)[1] for t, ns in got if ns == 14]
        time.sleep(1)
    for c in subs:
        # Enough already: subcategories go deep (cooking's 12 categories have 129), at a request a second.
        if len(set(titles)) >= cap:
            break
        titles += [t for t, ns in members(c, "page") if ns == 0]
        time.sleep(1)
    picked = [t for t in titles if not (t in seen or seen.add(t)) and not t.startswith(("List of", "Index of", "Outline of"))]
    with open(out, "w") as f:
        f.write("\n".join(picked[:cap]) + "\n")
    print(f"{len(cats)} categories, {len(subs)} subcategories: {min(cap, len(picked))} of {len(picked)} articles -> {out}", file=sys.stderr)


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
        time.sleep(1.5)


if __name__ == "__main__":
    if sys.argv[1] == "categories":
        categories(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    elif sys.argv[1] == "search":
        find(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        main(sys.argv[1], sys.argv[2])
