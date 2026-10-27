"""Educational web text about each domain, for training packages that know more (`pack-train --text`): documents of
FineWeb-Edu (sample-10BT) dense in a domain's terms, as data/knowledge/<domain>.txt, separated by blank lines.

A document belongs to a domain when at least 1.5% of its words are the domain's terms, from at least 8 different
ones, and it has twice as many as any other domain's. Any document sharing a 13-word run with an MMLU test question
(data/mmlu/, from scripts/fetch_mmlu.py) is left out, so MMLU stays a fair test of what the packages learned.

    runs/venv/bin/python -I scripts/fetch_domain_text.py data/knowledge 20 law,finance

Needs pyarrow and huggingface_hub (in a virtual environment). Reads whole row groups from random places in the files,
only the text column, until every domain has its megabytes (default 20) or the files run out.
"""
import glob, json, os, random, re, sys
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

TERMS = {
    "law": """court courts statute statutes plaintiff plaintiffs defendant defendants tort torts contract contracts
        liability liable jurisdiction constitutional constitution attorney attorneys lawyer lawyers lawsuit
        negligence judge judges ruling appeal appeals appellate legislation precedent evidence criminal felony
        misdemeanor verdict jury prosecution prosecutor testimony litigation injunction damages breach tenant
        landlord trespass custody probate copyright patent trademark amendment amendments ordinance
        enforceable statutory common-law due legal legally law laws rights hearsay indictment acquittal
        sentencing parole defamation fiduciary easement lien estoppel""",
    "finance": """interest inflation gdp monetary fiscal tax taxes taxation accounting accountant asset assets
        equity depreciation revenue revenues balance investment investments investor investors stock stocks
        bond bonds dividend dividends loan loans mortgage budget deficit surplus elasticity marginal profit
        profits economy economic economics unemployment bank banks banking central reserve debit credit audit
        auditing ledger amortization inventory liabilities expenses income cash shareholders capital
        recession demand supply tariff exchange currency portfolio securities""",
    "cooking": """nutrition nutrient nutrients vitamin vitamins mineral minerals protein proteins carbohydrate
        carbohydrates fat fats fiber calorie calories diet dietary cholesterol sodium glucose digestion
        recipe recipes bake baking flour dough yeast ferment fermentation saute simmer roast boil oven cooking
        cook ingredients sugar starch omega antioxidants metabolism""",
    "fitness": """muscle muscles exercise exercises training workout strength endurance aerobic anaerobic cardio
        cardiovascular skeletal bone bones joint joints tendon tendons ligament ligaments heart lungs oxygen
        metabolism protein stretching flexibility injury injuries anatomy physiology athletes athletic
        fitness running squat calories recovery hypertrophy""",
    "parenting": """child children childhood parent parents parenting infant infants toddler toddlers adolescent
        adolescents adolescence development developmental behavior behaviour cognitive emotional attachment
        psychology psychologist piaget erikson temperament discipline sibling siblings preschool memory
        learning reinforcement conditioning motivation personality social self-esteem""",
    "ww2": """war wartime nazi nazis hitler reich wehrmacht luftwaffe gestapo holocaust allied allies axis invasion
        invaded troops soldiers army armies division divisions regiment battalion infantry tanks panzer artillery
        bomber bombers bombing raid fleet navy naval submarine u-boat convoy offensive campaign front battle
        battles surrender occupation occupied resistance churchill roosevelt stalin mussolini eisenhower rommel
        normandy stalingrad soviet soviets japanese pacific kamikaze hiroshima nagasaki atomic blitz dunkirk
        pearl harbor fascist fascism concentration camps auschwitz deportation ghetto""",
}
TERMS = {d: set(t.split()) for d, t in TERMS.items()}
WORD = re.compile(r"[a-z][a-z\-]+")


def shingles(text, n=13):
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def mmlu_shingles():
    out = set()
    for path in glob.glob("data/mmlu/*.jsonl"):
        if path.endswith("general.jsonl"):
            continue
        for line in open(path):
            q = json.loads(line)
            out |= shingles(q["context"] + " " + " ".join(q["choices"]))
    return out


def domain_of(text, wanted):
    words = WORD.findall(text.lower())
    if not 250 <= len(words) <= 4000:
        return None
    best, best_n, second = None, 0, 0
    for d, terms in TERMS.items():
        hits = [w for w in words if w in terms]
        n = len(hits) if len(set(hits)) >= 8 else 0
        if n > best_n:
            best, best_n, second = d, n, best_n
        elif n > second:
            second = n
    if best in wanted and best_n >= 0.015 * len(words) and best_n >= 2 * second:
        return best
    return None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/knowledge"
    mb = float(sys.argv[2]) if len(sys.argv) > 2 else 20
    wanted = sys.argv[3].split(",") if len(sys.argv) > 3 else list(TERMS)
    os.makedirs(out, exist_ok=True)
    banned = mmlu_shingles()
    print(f"{len(banned)} MMLU test 13-grams to keep out", file=sys.stderr)
    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/HuggingFaceFW/fineweb-edu/sample/10BT/*.parquet"))
    groups = []
    for f in files:
        with fs.open(f) as h:
            groups += [(f, g) for g in range(pq.ParquetFile(h).num_row_groups)]
    random.Random(7).shuffle(groups)
    sizes = {d: 0 for d in wanted}
    outs = {d: open(os.path.join(out, f"{d}.txt"), "w") for d in wanted}
    dropped = seen = 0
    for f, g in groups:
        if all(sizes[d] >= mb * 1e6 for d in wanted):
            break
        with fs.open(f) as h:
            texts = pq.ParquetFile(h).read_row_group(g, columns=["text"]).column("text").to_pylist()
        for t in texts:
            seen += 1
            d = domain_of(t, wanted)
            if d is None or sizes[d] >= mb * 1e6:
                continue
            if shingles(t) & banned:
                dropped += 1
                continue
            t = re.sub(r"\n{3,}", "\n\n", t.replace("\r", "")).strip()
            # Blank lines separate documents, so paragraphs inside one are joined by single newlines.
            t = re.sub(r"\n\s*\n", "\n", t)
            outs[d].write(t + "\n\n")
            sizes[d] += len(t.encode()) + 2
        print(f"{seen} documents read: " + ", ".join(f"{d} {sizes[d] / 1e6:.1f} MB" for d in wanted) + f"; {dropped} left out for MMLU overlap", file=sys.stderr)
    for h in outs.values():
        h.close()


if __name__ == "__main__":
    main()
