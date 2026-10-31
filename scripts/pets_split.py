"""Pets questions into dogs and cats, for the specific-packages pilot (issue #22): a question goes to dogs if it names
a dog (or a breed, a puppy, ...) and no cat, to cats if it names a cat (or a kitten, a litter box, ...) and no dog;
the rest (other pets, or both) is left out. Held-out questions stay held out.

    python3 -I scripts/pets_split.py runs/pilot-dogs-cats/fetch/pets data/pilot
"""
import json, os, re, sys

DOG = re.compile(r"\b(dogs?|doggy|doggie|pupp(y|ies)|pups?|canines?|k9|labradors?|labs?|retrievers?|terriers?|poodles?|"
                 r"husk(y|ies)|shepherds?|bulldogs?|beagles?|chihuahuas?|collies?|dachshunds?|pit ?bulls?|spaniels?|corgis?|"
                 r"rottweilers?|greyhounds?|boxers?|mastiffs?|schnauzers?|shih ?tzus?|pugs?|huskies|leash(es)?|kennels?)\b", re.I)
CAT = re.compile(r"\b(cats?|kittens?|kitt(y|ies)|felines?|tomcats?|siamese|maine coons?|persians?|ragdolls?|litter ?(box|boxes|tray)|"
                 r"meow\w*|purr\w*|catnip|scratching posts?)\b", re.I)


def main():
    src, out = sys.argv[1], sys.argv[2]
    for part in ("train", "eval"):
        rows = [json.loads(l) for l in open(os.path.join(src, f"{part}.jsonl")) if l.strip()]
        kept = {"dogs": [], "cats": []}
        for r in rows:
            q = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            d, c = bool(DOG.search(q)), bool(CAT.search(q))
            if d != c:
                kept["dogs" if d else "cats"].append(r)
        for name, rs in kept.items():
            os.makedirs(os.path.join(out, f"pets-{name}"), exist_ok=True)
            with open(os.path.join(out, f"pets-{name}", f"{part}.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rs)
        print(f"{part}: {len(rows)} questions, {len(kept['dogs'])} dogs, {len(kept['cats'])} cats, {len(rows) - len(kept['dogs']) - len(kept['cats'])} neither or both", file=sys.stderr)


if __name__ == "__main__":
    main()
