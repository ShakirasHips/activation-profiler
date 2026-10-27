"""Domain questions with format instructions, so packages keep following instructions ("exactly 4 bullet points",
"no commas") instead of learning one way of answering.

    runs/venv/bin/python -I scripts/if_data.py prompts data/domains data/domains-if 1000
        -> data/domains-if/<domain>/train.jsonl (the questions with instructions, for pack-distill)
           and instructions.jsonl (what each one asks, in IFEval's form)
    runs/venv/bin/python -I scripts/if_data.py filter data/teacher-if-raw data/domains-if data/teacher data/teacher-if
    (a last argument, e.g. ww2, names other domains instead of the ten shipped ones)
        -> data/teacher-if/<domain>/: the teacher's old answers plus its instructed answers that follow every
           instruction (lm-evaluation-harness's IFEval checker, strict), and its old eval.jsonl

The instructions are 18 of IFEval's 25 kinds, worded here, not taken from IFEval's prompts. The other 7 (HELD_OUT)
never appear, so IFEval's score on them shows whether instruction following carries over to kinds not trained on.
Questions come from each domain's training conversations, as pack-distill picks them (the first 4,000 user turns).
"""
import json
import os
import random
import sys

DOMAINS = ["law", "finance", "cooking", "travel", "gardening", "diy", "fitness", "pets", "cars", "parenting"]
HELD_OUT = [
    "language:response_language",
    "detectable_format:constrained_response",
    "combination:two_responses",
    "combination:repeat_prompt",
    "keywords:letter_frequency",
    "keywords:frequency",
    "length_constraints:nth_paragraph_first_word",
]
WORDS = ["plan", "simple", "example", "step", "risk", "cost", "time", "check", "safe", "first", "common", "goal"]
AVOID = ["however", "important", "consider", "should", "ensure", "typically", "generally", "also", "may", "can"]
ENDINGS = ["Hope this helps!", "Good luck with it.", "Let me know how it goes.", "That's the short version."]


def instruction(kind, r):
    """(IFEval instruction id, its arguments, a wording of it)."""
    n = r.randint
    if kind == "bullets":
        k = n(2, 6)
        return "detectable_format:number_bullet_lists", {"num_bullets": k}, r.choice([
            f"Answer in exactly {k} bullet points, using markdown bullets like '* this'.",
            f"Give me exactly {k} markdown bullet points ('* ' at the start of each), and no other list.",
            f"Format it as a list of exactly {k} bullets starting with '* '.",
        ])
    if kind == "words_max":
        k = r.choice([40, 50, 60, 80, 100, 120])
        return "length_constraints:number_words", {"num_words": k, "relation": "less than"}, r.choice([
            f"Keep it under {k} words.", f"Answer in fewer than {k} words.", f"Use less than {k} words in total.",
        ])
    if kind == "words_min":
        k = r.choice([250, 300, 350, 400])
        return "length_constraints:number_words", {"num_words": k, "relation": "at least"}, r.choice([
            f"Write at least {k} words.", f"Give a detailed answer of {k} words or more.", f"Your reply should be at least {k} words long.",
        ])
    if kind == "sentences_max":
        k = n(2, 5)
        return "length_constraints:number_sentences", {"num_sentences": k, "relation": "less than"}, r.choice([
            f"Answer in fewer than {k} sentences.", f"Use less than {k} sentences.",
        ])
    if kind == "sentences_min":
        k = n(8, 14)
        return "length_constraints:number_sentences", {"num_sentences": k, "relation": "at least"}, r.choice([
            f"Use at least {k} sentences.", f"Write {k} sentences or more.",
        ])
    if kind == "paragraphs":
        k = n(2, 5)
        return "length_constraints:number_paragraphs", {"num_paragraphs": k}, r.choice([
            f"Write exactly {k} paragraphs, with a line containing only *** between each pair of them.",
            f"Split your answer into {k} paragraphs separated by the markdown divider ***.",
        ])
    if kind == "lowercase":
        return "change_case:english_lowercase", {}, r.choice([
            "Write your whole reply in lowercase letters, with no capitals at all.", "Use only lowercase letters in your answer.",
        ])
    if kind == "uppercase":
        return "change_case:english_capital", {}, r.choice([
            "Reply entirely in capital letters.", "Write the whole answer in uppercase.",
        ])
    if kind == "capital_words":
        if r.random() < 0.5:
            k = n(2, 6)
            return "change_case:capital_word_frequency", {"capital_frequency": k, "capital_relation": "at least"}, \
                f"Put at least {k} key words in ALL CAPITALS for emphasis."
        k = n(2, 4)
        return "change_case:capital_word_frequency", {"capital_frequency": k, "capital_relation": "less than"}, \
            f"Use fewer than {k} words written in all capital letters."
    if kind == "no_comma":
        return "punctuation:no_comma", {}, r.choice([
            "Don't use any commas in your answer.", "Write it without a single comma.", "Avoid commas completely.",
        ])
    if kind == "postscript":
        m = r.choice(["P.S.", "P.P.S"])
        return "detectable_content:postscript", {"postscript_marker": m}, r.choice([
            f"End with a postscript that starts with {m}", f"Add a note at the end starting with {m}",
        ])
    if kind == "end":
        p = r.choice(ENDINGS)
        return "startend:end_checker", {"end_phrase": p}, r.choice([
            f'Finish your reply with the exact words "{p}" and nothing after them.', f'The last words of your answer must be "{p}"',
        ])
    if kind == "quotation":
        return "startend:quotation", {}, r.choice([
            "Put your entire answer inside double quotation marks.", "Wrap the whole reply in double quotes.",
        ])
    if kind == "json":
        return "detectable_format:json_format", {}, r.choice([
            "Format the whole reply as valid JSON.", "Give the answer as a JSON object and nothing else.",
        ])
    if kind == "title":
        return "detectable_format:title", {}, r.choice([
            "Give your answer a title wrapped in double angle brackets, like <<a title>>.", "Start with a title in double angle brackets, such as <<the title>>.",
        ])
    if kind == "highlights":
        k = n(1, 4)
        return "detectable_format:number_highlighted_sections", {"num_highlights": k}, r.choice([
            f"Highlight at least {k} parts with markdown italics, like *this part*.", f"Mark at least {k} key phrases in *single asterisks*.",
        ])
    if kind == "keywords":
        ws = r.sample(WORDS, 2)
        return "keywords:existence", {"keywords": ws}, r.choice([
            f"Make sure to use the words '{ws[0]}' and '{ws[1]}'.", f"Include the words {ws[0]} and {ws[1]} somewhere.",
        ])
    if kind == "forbidden":
        ws = r.sample(AVOID, 2)
        return "keywords:forbidden_words", {"forbidden_words": ws}, r.choice([
            f"Don't use the words '{ws[0]}' or '{ws[1]}'.", f"Avoid the words {ws[0]} and {ws[1]}.",
        ])
    if kind == "placeholders":
        k = n(1, 3)
        return "detectable_content:number_placeholders", {"num_placeholders": k}, r.choice([
            f"Include at least {k} placeholders in square brackets, like [your city].", f"Leave at least {k} blanks for me to fill in, written in square brackets such as [amount].",
        ])
    if kind == "sections":
        k = n(2, 4)
        s = r.choice(["Section", "SECTION"])
        return "detectable_format:multiple_sections", {"section_spliter": s, "num_sections": k}, \
            f"Divide it into {k} sections, each starting with '{s} 1', '{s} 2' and so on."
    raise ValueError(kind)


KINDS = ["bullets", "words_max", "words_min", "sentences_max", "sentences_min", "paragraphs", "lowercase", "uppercase",
         "capital_words", "no_comma", "postscript", "end", "quotation", "json", "title", "highlights", "keywords",
         "forbidden", "placeholders", "sections"]
# Pairs that can't both be met (or would make the checker's job ambiguous).
CLASH = {frozenset(p) for p in [
    ("lowercase", "uppercase"), ("lowercase", "capital_words"), ("uppercase", "capital_words"), ("lowercase", "postscript"),
    ("lowercase", "end"), ("uppercase", "end"), ("uppercase", "forbidden"), ("uppercase", "postscript"), ("quotation", "end"), ("quotation", "postscript"),
    ("words_max", "words_min"), ("sentences_max", "sentences_min"), ("words_max", "sentences_min"), ("words_min", "sentences_max"),
    ("bullets", "paragraphs"), ("bullets", "sections"), ("paragraphs", "sections"), ("words_min", "bullets"),
]} | {frozenset(("json", k)) for k in KINDS if k != "json"}


def first_turns(path, n):
    out = []
    for l in open(path):
        if not l.strip():
            continue
        m = json.loads(l).get("messages", [])
        t = next((x["content"] for x in m if x["role"] == "user"), None)
        if t and "[removed]" not in t and "[deleted]" not in t and t not in out:
            out.append(t)
        if len(out) >= n:
            break
    return out


def prompts(src, out, per_domain, domains=DOMAINS):
    for d in domains:
        r = random.Random(f"if-{d}")
        qs = r.sample(first_turns(os.path.join(src, d, "train.jsonl"), 4000), per_domain)
        os.makedirs(os.path.join(out, d), exist_ok=True)
        with open(os.path.join(out, d, "train.jsonl"), "w") as conv, open(os.path.join(out, d, "instructions.jsonl"), "w") as ins:
            for q in qs:
                kinds = [r.choice(KINDS)]
                other = [k for k in KINDS if k != kinds[0] and frozenset((k, kinds[0])) not in CLASH]
                if other and r.random() < 0.35:
                    kinds.append(r.choice(other))
                made = [instruction(k, r) for k in kinds]
                prompt = q.rstrip() + "\n\n" + " ".join(m[2] for m in made)
                conv.write(json.dumps({"messages": [{"role": "user", "content": prompt}]}) + "\n")
                ins.write(json.dumps({"prompt": prompt, "instruction_id_list": [m[0] for m in made], "kwargs": [m[1] for m in made]}) + "\n")
        print(f"{d}: {len(qs)} prompts", file=sys.stderr)


def filter_(raw, specs, old, out, domains=DOMAINS):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from score_ifeval import checker

    utils = checker()
    for d in domains:
        spec = {}
        for l in open(os.path.join(specs, d, "instructions.jsonl")):
            s = json.loads(l)
            spec[s["prompt"]] = s
        kept, total, by = [], 0, {}
        path = os.path.join(raw, d, "train.jsonl")
        if not os.path.exists(path):
            print(f"{d}: no teacher answers in {path}", file=sys.stderr)
            continue
        for l in open(path):
            c = json.loads(l)
            prompt, reply = c["messages"][0]["content"], c["messages"][1]["content"]
            s = spec[prompt]
            res = utils.test_instruction_following_strict(utils.InputExample(key=0, instruction_id_list=s["instruction_id_list"], prompt=prompt, kwargs=s["kwargs"]), reply)
            total += 1
            for i, ok in zip(s["instruction_id_list"], res.follow_instruction_list):
                by.setdefault(i, [0, 0])[0] += ok
                by[i][1] += 1
            if res.follow_all_instructions:
                kept.append(l if l.endswith("\n") else l + "\n")
        os.makedirs(os.path.join(out, d), exist_ok=True)
        base = open(os.path.join(old, d, "train.jsonl")).read()
        with open(os.path.join(out, d, "train.jsonl"), "w") as f:
            f.write(base if base.endswith("\n") else base + "\n")
            f.writelines(kept)
        with open(os.path.join(out, d, "eval.jsonl"), "w") as f:
            f.write(open(os.path.join(old, d, "eval.jsonl")).read())
        worst = sorted(by.items(), key=lambda x: x[1][0] / x[1][1])[:3]
        print(f"{d}: kept {len(kept)} of {total} instructed answers (+{len(base.splitlines())} old); teacher worst at "
              + ", ".join(f"{i.split(':')[1]} {100 * a / b:.0f}%" for i, (a, b) in worst), file=sys.stderr)


if __name__ == "__main__":
    # A last argument names the domains (comma-separated) instead of the ten shipped ones.
    n = {"prompts": 5, "filter": 6}.get(sys.argv[1], 0)
    only = sys.argv[n].split(",") if len(sys.argv) > n else DOMAINS
    if sys.argv[1] == "prompts":
        prompts(sys.argv[2], sys.argv[3], int(sys.argv[4]), only)
    elif sys.argv[1] == "filter":
        filter_(*sys.argv[2:6], only)
    else:
        sys.exit(__doc__)
