"""Data for a Second World War package, the domain with the most facts to learn so far.

    python3 -I scripts/fetch_ww2.py mmlu data/mmlu
        -> data/mmlu/ww2_history.jsonl: MMLU's history test questions about the war (run this first, so the
           text below leaves them out)
    python3 -I scripts/fetch_ww2.py questions data/domains/ww2
        -> train.jsonl and eval.jsonl (400): r/AskHistorians (Pavithree/askHistorians) and history.stackexchange
           questions about the war, with their best answer (pack-distill replaces the answers with the teacher's)
    python3 -I scripts/fetch_ww2.py wiki data/knowledge/ww2-wiki.txt
        -> the English Wikipedia articles linked from the war's main articles, as plain text, without references
           and lists of links, separated by blank lines (pack-train --text)

Text sharing a 13-word run with an MMLU test question is left out, so MMLU stays a fair test of what was learned.
"""
import ast, glob, html, json, os, random, re, sys, time, urllib.parse, urllib.request

WAR = re.compile(
    r"(?i)\b(ww\s?2|ww\s?ii|world war (ii|2|two)|second world war|nazis?|hitler|third reich|wehrmacht|luftwaffe|"
    r"kriegsmarine|waffen|gestapo|holocaust|d-day|normandy|stalingrad|pearl harbou?r|the blitz|churchill|rommel|"
    r"eisenhower|patton|zhukov|kamikaze|hiroshima|nagasaki|iwo jima|okinawa|midway|guadalcanal|battle of britain|"
    r"barbarossa|axis powers|vichy|mussolini|tojo|manhattan project|lend-lease|u-boats?|panzers?|blitzkrieg|"
    r"dunkirk|el alamein|kursk|bulge|auschwitz|nuremberg trials|19(39|4[0-5]))\b")
WORD = re.compile(r"[a-z][a-z\-]+")
UA = {"User-Agent": "activation-profiler-data/1.0 (research script; one request at a time)"}


def get(url, tries=6):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:  # rate limits and timeouts: back off and retry
            print(f"  retry {url[:90]}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    return None


def rows(dataset, offset, config="default", length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": "train", "offset": offset, "length": length})
    d = get(f"https://datasets-server.huggingface.co/rows?{q}")
    return [x["row"] for x in d["rows"]] if d else []


def shingles(text, n=13):
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def mmlu_shingles(root="data/mmlu"):
    out = set()
    for path in glob.glob(f"{root}/*.jsonl"):
        if not path.endswith("general.jsonl"):
            for line in open(path):
                q = json.loads(line)
                out |= shingles(q["context"] + " " + " ".join(q["choices"]))
    return out


def clean(text, cap=3000):
    text = html.unescape(text or "").replace("\r", "")
    text = re.sub(r"<?https?://\S+>?|\bwww\.\S+", "", text)
    text = re.sub(r"\[([^\]]+)\]\(\s*\)", r"\1", text)  # markdown links whose address went
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > cap:
        cut = text.rfind("\n\n", 0, cap)
        text = text[: cut if cut > cap // 2 else cap].strip()
    return text


def mmlu(root):
    """MMLU's history questions that are about the war, as a subject of their own for pack-mmlu."""
    kept = []
    for sub in ["high_school_european_history", "high_school_us_history", "high_school_world_history", "security_studies", "us_foreign_policy"]:
        for line in open(f"{root}/{sub}.jsonl"):
            q = json.loads(line)
            if WAR.search(q["context"] + " " + " ".join(q["choices"])):
                kept.append(line if line.endswith("\n") else line + "\n")
    with open(f"{root}/ww2_history.jsonl", "w") as f:
        f.writelines(kept)
    print(f"{len(kept)} MMLU questions about the war", file=sys.stderr)


def askhistorians(r):
    q = clean(r["title"] + ("\n\n" + r["selftext"] if r["selftext"] else ""), 1500)
    try:
        a = ast.literal_eval(r["answers"])
    except (ValueError, SyntaxError):
        return None
    if not a.get("text"):
        return None
    best = clean(max(zip(a["score"], a["text"]))[1])
    return q, best


def stackexchange(r):
    return clean(r["title_body"], 1500), clean(r["upvoted_answer"])


def questions(out):
    seen, found = set(), []
    for dataset, config, total, make in [("Pavithree/askHistorians", "default", 51336, askhistorians),
                                         ("flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl", "history", 10766, stackexchange)]:
        n0 = len(found)
        for at in range(0, total, 100):
            for r in rows(dataset, at, config):
                qa = make(r)
                if not qa or len(qa[0]) < 30 or len(qa[1]) < 200 or not WAR.search(qa[0]) or qa[0] in seen:
                    continue
                if re.search(r"(?i)\b(sources?|books?|reading|recommend\w*)\b.*\?", qa[0][:200]) and len(qa[0]) < 300:
                    continue  # "any good books on ...?" asks for a reading list, not an answer
                seen.add(qa[0])
                found.append([{"role": "user", "content": qa[0]}, {"role": "assistant", "content": qa[1]}])
            print(f"{dataset}: {at + 100}/{total}, {len(found) - n0} about the war", end="\r", file=sys.stderr)
        print(file=sys.stderr)
    random.Random("ww2").shuffle(found)
    os.makedirs(out, exist_ok=True)
    for name, part in [("eval.jsonl", found[:400]), ("train.jsonl", found[400:])]:
        with open(os.path.join(out, name), "w") as f:
            for m in part:
                f.write(json.dumps({"messages": m}) + "\n")
    print(f"{len(found) - 400} train, 400 eval", file=sys.stderr)


HUBS = ["World War II", "Outline of World War II", "Timeline of World War II", "List of World War II battles",
        "European theatre of World War II", "Pacific War", "Eastern Front (World War II)", "North African campaign",
        "Western Front (World War II)", "Italian campaign (World War II)", "Battle of the Atlantic", "Causes of World War II",
        "Aftermath of World War II", "The Holocaust", "World War II casualties", "Home front during World War II",
        "Military production during World War II", "Diplomatic history of World War II", "Second Sino-Japanese War",
        "Strategic bombing during World War II", "Technology during World War II", "Resistance during World War II"]
DROP = re.compile(r"^==+ (References|Notes|Citations|Sources|Bibliography|Further reading|External links|See also|"
                  r"Footnotes|Works cited|Explanatory notes|Primary sources|Secondary sources) ==+\s*$", re.M)


def wiki(out, limit=4000):
    api = "https://en.wikipedia.org/w/api.php?"
    titles, order = set(), []
    for hub in HUBS:
        cont = {}
        while True:
            q = {"action": "query", "format": "json", "prop": "links", "titles": hub, "plnamespace": 0, "pllimit": "max", **cont}
            d = get(api + urllib.parse.urlencode(q))
            if not d:
                break
            for p in d["query"]["pages"].values():
                for l in [{"title": hub}] + p.get("links", []):
                    t = l["title"]
                    if t in titles or (t != hub and t.startswith(("List of", "Index of", "Outline of", "Timeline of"))):
                        continue
                    titles.add(t)
                    order.append(t)
            if "continue" not in d:
                break
            cont = d["continue"]
        print(f"{hub}: {len(order)} articles so far", file=sys.stderr)
    banned = mmlu_shingles()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    size = kept = dropped = 0
    with open(out, "w") as f:
        for i, t in enumerate(order[:limit]):
            q = {"action": "query", "format": "json", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": t}
            d = get(api + urllib.parse.urlencode(q))
            text = next(iter(d["query"]["pages"].values())).get("extract", "") if d else ""
            m = DROP.search(text)
            text = text[: m.start()] if m else text
            text = re.sub(r"^==+ (.+?) ==+\s*$", r"\1.", text, flags=re.M)  # headings as short lines
            # Blank lines separate documents, so paragraphs inside one are joined by single newlines.
            text = re.sub(r"\n\s*\n", "\n", text.replace("\r", "")).strip()
            if len(text) < 1500 or not WAR.search(text[:3000]):
                continue
            if shingles(text) & banned:
                dropped += 1
                continue
            f.write(f"{t}\n{text}\n\n")
            size += len(text)
            kept += 1
            print(f"{i + 1}/{min(limit, len(order))} read, {kept} kept, {size / 1e6:.1f} MB, {dropped} left out for MMLU overlap", end="\r", file=sys.stderr)
            time.sleep(0.05)
    print(file=sys.stderr)


if __name__ == "__main__":
    {"mmlu": mmlu, "questions": questions, "wiki": wiki}[sys.argv[1]](sys.argv[2])
