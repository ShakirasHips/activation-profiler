"""Chat-style questions for the router (issue #35): the 8B writes messages as people type them to a chat assistant,
short and casual, for each domain. Most go into the domain's routing questions (route-build reads route-chat.jsonl
next to route.jsonl) and the rest are held out (chat-eval.jsonl), so route-build can set its cut-offs on the kind of
question the chat gets, not only on the long forum posts the domains come from.

    python3 -I scripts/route_questions.py prompts runs/route-q/prompts.jsonl 40 [html,css,js]   (only those domains)
    activation-profiler pack-distill --gpu --model unsloth/Llama-3.1-8B-Instruct --train runs/route-q/prompts.jsonl:600 \\
        --system "$(python3 -I scripts/route_questions.py system)" --temperature 0.9 --max-tokens 600 --out runs/route-q/gen
    python3 -I scripts/route_questions.py split runs/route-q/gen/train.jsonl data/domains 100

Requests whose topic is another domain's (2026-11-03): a web page, an app or a restyle for a bakery, a caption for
sourdough, which the router sent to the topic's domain (cooking) rather than what is asked for (html, js, css,
writing); and general-knowledge questions people type, for the domain the base answers. Into
<data>/<domain>/route-cross.jsonl, `held` a domain in cross-eval.jsonl:
    python3 -I scripts/route_questions.py cross-prompts runs/route-x/prompts.jsonl 4 6
    activation-profiler pack-distill ... --train runs/route-x/prompts.jsonl:600 --system "$(... system)" ... --out runs/route-x/gen
    python3 -I scripts/route_questions.py split runs/route-x/gen/train.jsonl data/domains 40 route-cross.jsonl cross-eval.jsonl

Code the web packages write that none of those asked for (2026-11-03, the user's web test: "Make a bouncing ball
simulation on a canvas with gravity, friction, and click-to-add more balls" and "make a snake game" went to the base,
a pasted sum with a price and a tax to finance): games, simulations and drawing on a canvas, pasted JavaScript (its
names a domain's), how a snippet works, pieces made in CSS alone and a change asked of a page just made. Into
<data>/<domain>/route-code.jsonl, `held` a domain in code-eval.jsonl:
    python3 -I scripts/route_questions.py code-prompts runs/route-c/prompts.jsonl 10
    activation-profiler pack-distill ... --train runs/route-c/prompts.jsonl:600 --system "$(... system)" ... --out runs/route-c/gen
    python3 -I scripts/route_questions.py split runs/route-c/gen/train.jsonl data/domains 40 route-code.jsonl code-eval.jsonl 900
(Written in two passes, the terse kinds and games on another domain's theme in the second, runs/logs/route-code.sh.)
"""
import json, os, random, re, sys

TOPICS = {
    "cars": "cars: repairs, maintenance, warning lights, noises, buying and running a car",
    "cooking": "cooking and baking: recipes, techniques, substitutions, food storage",
    "diy": "home improvement and repairs: plumbing, walls, painting, tools, fixing things around the house",
    "finance": "personal finance: saving, budgeting, debt, investing, retirement accounts, taxes, mortgages",
    "fitness": "exercise and fitness: running, strength training, workouts, recovery, getting in shape",
    "gardening": "gardening: plants, vegetables, lawns, pests, soil, when and how to plant",
    "general": "everyday questions and requests that are about none of cars, cooking, home repairs, money, fitness, "
               "gardening, law, parenting, pets, computers and phones, travel, writing help or the Second World War: "
               "general knowledge, science, maths, history, geography, language, ideas and recommendations",
    "law": "legal questions: landlords and tenancy, work and employment, contracts, wills, fines, consumer rights",
    "parenting": "parenting: babies, toddlers, children and teenagers, sleep, behaviour, school, development",
    "pets": "pets: dogs, cats and other pets, their health, food, behaviour and training",
    "smalltalk": "friendly small talk with the assistant: greetings, how their day is going, feelings, chatting about "
                 "life, saying thanks or goodbye",
    "tech": "computers, phones and software: slow or broken devices, wifi, apps, settings, accounts",
    "travel": "travel: planning trips, visas, flights, airports, packing, places to visit",
    "writing": "help with writing: emails, letters, cover letters, essays, stories, rewording or proofreading a text",
    "ww2": "the Second World War: its events, battles, leaders, causes and consequences",
    "html": "HTML: building web pages, forms, tables, links, images, page structure and which tags to use",
    "css": "CSS: styling web pages, layout with flexbox and grid, colours, fonts, spacing, animations, phone layouts",
    "js": "JavaScript in the browser: buttons and clicks, changing the page, forms, timers, fetch, arrays, errors in their code",
}

SYSTEM = (
    "You write messages that people type to an AI chat assistant. Write 10 messages on the topic given, the way real "
    "people type them on a phone or a keyboard: most short (4 to 20 words), some all lowercase without punctuation, "
    "some with a sentence of their own situation before the question, a few just a request. Each about a different, "
    "specific thing. Separate them with a line holding only ---. Write nothing else.")


# What is asked for, whatever the topic: the domain that should answer it.
CROSS = {
    "html": "asking it to make a web page or a small website (a homepage, a landing page, a portfolio, an info page, a "
            "menu, a page listing things) for something to do with {topic}. Some say HTML, most just say page, site or "
            "website",
    "js": "asking it to make something interactive that runs in a web browser (a small app, a game, a calculator, a "
          "tracker, a timer, a quiz, a converter or a generator) to do with {topic}. Some say JavaScript, most don't",
    "css": "asking it to change how their own web page or site looks (colours, fonts, layout, spacing, buttons, making "
           "it look good on phones), where the site is to do with {topic}",
    "writing": "asking it to write or reword something for them (an email, a letter, a text message, a social media "
               "post or caption, a product or business description, a review, a speech, a poem) to do with {topic}",
}
CROSS_TOPICS = ["cars", "cooking", "diy", "finance", "fitness", "gardening", "law", "parenting", "pets", "tech",
                "travel", "ww2", "general"]
# General knowledge as people type it, for the domain the base answers.
GENERAL = ["science: physics, chemistry, biology, space", "history (not the Second World War)",
           "geography, countries and cities", "maths problems, sums and unit conversions",
           "words, grammar, meanings and other languages", "books, films, music and TV", "sport and games",
           "famous people", "how everyday things and machines work", "programming in Python, SQL, C, Java or other "
           "languages that aren't HTML, CSS or JavaScript", "philosophy, ideas and big questions",
           "health, the body and medicine (not exercise)"]


# Code people ask for that the topics above don't bring: by domain, each kind of request (sets of 10 each; `{topic}`
# kinds once for each of CROSS_TOPICS instead).
CODE = {
    "js": [
        "asking it to make a game that runs in the browser: snake, pong, breakout, tetris, flappy bird, a memory card "
        "game, tic-tac-toe, minesweeper, 2048, hangman, a platformer, space invaders, whack-a-mole, a typing game, a "
        "clicker. Most just say game, some say JavaScript, canvas or HTML5, some list the rules or edge cases they want",
        "asking it to make a simulation or an animation in the browser, on a canvas or with the page's elements: "
        "bouncing balls with gravity and friction, particles, fireworks, a pendulum, planets orbiting, flocking birds, "
        "falling snow or rain, a starfield, a fractal, waves, Conway's game of life, cloth or fluid. Some name the "
        "physics (gravity, collisions, velocity, friction, bounce), some say canvas, some say what a click or a key does",
        "asking it to make something to draw or play with on a canvas: a drawing or paint app, a signature pad, a "
        "chart or graph drawn from numbers, an analogue clock, a spirograph, a visualiser that follows the mouse, a "
        "colour picker, a maze generator",
        "pasting a short piece of JavaScript in the message (two to eight lines, plain or in backticks) that gives the "
        "wrong result or an error, and asking what is wrong: operator precedence in a sum, var in a loop with "
        "setTimeout printing the same number, == against ===, adding strings instead of numbers, NaN, an off-by-one, "
        "this in a callback, a promise not awaited, getElementById giving null. The code's names and values are about "
        "{topic}",
        "asking how a piece of JavaScript works or what it prints, often pasting it: closures, hoisting, scope, the "
        "event loop and setTimeout's order, map, filter and reduce, promises and async/await, destructuring, classes. "
        "Some are only the code and 'what does this print' or 'why'",
        # Added after the first pass: terse requests and games on another domain's theme still went to the base or
        # that domain ("make minesweeper", "hangman with animal words", "flappy bird but with a cat").
        "only a few words (two to six) naming a game, a toy, a simulation or an animation they want made, often "
        "without 'make' or 'build': classic arcade, puzzle, board, card and word games, screensavers and famous "
        "simulations (such as 'minesweeper', 'tetris clone pls', 'pong in js', 'game of life', 'a starfield', "
        "'solitaire'). Each names a different one",
        "asking it to make a browser game, a toy or an animation whose theme, characters or setting are about {topic} "
        "(as flappy bird with a cat is about pets, or a memory game for a child's birthday about parenting), most just "
        "saying game",
    ],
    "css": [
        "asking it to make an interface piece with CSS alone, no JavaScript: a toggle switch, a tooltip, a dropdown "
        "menu on hover, an accordion, tabs, a loading spinner, a hamburger menu, a modal, a progress bar, a star "
        "rating, a flip card, a button with a hover animation. Many say pure CSS, CSS only or without JavaScript",
        "a short follow-up after the assistant made them a page or a component, asking it to change how it looks: add "
        "a dark mode or a theme switch, new colours, rounder corners, a shadow, a hover effect, a fade-in, a phone "
        "layout, make it look nicer or more modern ('now add a dark mode', 'can it look less boring')",
        "only a few words (two to six) asking for a piece made with CSS ('css spinner', 'toggle switch css only', "
        "'pure css tooltip', 'glassmorphism card', 'neon button hover'). Each a different piece",
    ],
}
# A terse kind's sets (they need more of them to name many different things).
SHORT_SETS = 2


def code_prompts(out, per):
    rows = []
    for d, kinds in CODE.items():
        for ask in kinds:
            topics = CROSS_TOPICS if "{topic}" in ask else [None]
            for t in topics:
                topic = None if t is None else (TOPICS[t].split(":")[0] if t != "general" else "general knowledge, hobbies or school subjects")
                n = per if t is not None else per * (SHORT_SETS if ask.startswith("only a few words") else 1)
                for _ in range(n if t is None else max(1, per // 5)):
                    rows.append((d, f"Topic: messages {ask.format(topic=topic) if topic else ask}."))
    write_prompts(out, rows)


def write_prompts(out, rows):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # pack-distill keeps one reply per distinct prompt: number the repeats.
    seen = {}
    with open(out, "w") as f, open(out + ".domains", "w") as g:
        for d, p in rows:
            seen[p] = seen.get(p, 0) + 1
            f.write(json.dumps({"messages": [{"role": "user", "content": f"{p} (Set {seen[p]}.)"}]}) + "\n")
            g.write(d + "\n")
    print(f"{len(rows)} prompts", file=sys.stderr)


def cross_prompts(out, per, per_general):
    rows = []
    for d, ask in CROSS.items():
        for t in CROSS_TOPICS:
            topic = TOPICS[t].split(":")[0] if t != "general" else "general knowledge, hobbies or school subjects"
            for _ in range(per):
                rows.append((d, f"Topic: messages {ask.format(topic=topic)}."))
    for g in GENERAL:
        for _ in range(per_general):
            rows.append(("general", f"Topic: questions about {g}, the way people type them to a chat assistant."))
    write_prompts(out, rows)


def first_questions(path):
    out = []
    for l in open(path):
        m = json.loads(l).get("messages", [])
        t = next((x["content"] for x in m if x["role"] == "user"), None)
        if t and 20 <= len(t) <= 300:
            out.append(t)
    return out


def prompts(out, per_domain, only=None):
    rows = []
    for d, topic in TOPICS.items():
        if only and d not in only:
            continue
        rng = random.Random(f"route-{d}")
        ideas = first_questions(f"data/domains/{d}/train.jsonl")
        for _ in range(per_domain):
            # A few real questions for ideas only, so the 10 don't all ask the same commonest things.
            ex = "\n".join(f"- {q.splitlines()[0][:160]}" for q in rng.sample(ideas, min(3, len(ideas))))
            rows.append({"domain": d, "messages": [{"role": "user", "content": f"Topic: {topic}.\n\nFor ideas only (don't copy them or their style):\n{ex}"}]})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")
    with open(out + ".domains", "w") as f:
        f.write("\n".join(r["domain"] for r in rows) + "\n")
    print(f"{len(rows)} prompts", file=sys.stderr)


def split(gen, data, held, train_name="route-chat.jsonl", held_name="chat-eval.jsonl", longest=400):
    """The generated messages by domain (the prompts' order, from prompts.jsonl.domains), deduplicated, into
    <data>/<domain>/route-chat.jsonl and, `held` of them, chat-eval.jsonl; none longer than `longest` characters."""
    prompt_file = os.path.join(os.path.dirname(os.path.dirname(gen)), "prompts.jsonl")
    order = [l.strip() for l in open(prompt_file + ".domains") if l.strip()]
    prompts = [json.loads(l)["messages"][0]["content"] for l in open(prompt_file)]
    domain_of = dict(zip(prompts, order))
    by = {d: [] for d in TOPICS}
    seen = set()
    for l in open(gen):
        m = json.loads(l)["messages"]
        u = [x for x in m if x["role"] == "user"]
        a = [x for x in m if x["role"] == "assistant"]
        d = domain_of.get(u[0]["content"]) if u and a else None
        if d is None:
            continue
        for q in a[0]["content"].split("---"):
            q = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", q.strip()).strip().strip('"')
            if not 3 <= len(q) <= longest or q.lower() in seen or q.lower().startswith(("here are", "topic:")):
                continue
            seen.add(q.lower())
            by[d].append(q)
    for d, qs in by.items():
        # Only the domains these prompts were for: the others' files stay as they are.
        if not qs:
            continue
        random.Random(f"split-{d}").shuffle(qs)
        for name, part in ((held_name, qs[:held]), (train_name, qs[held:])):
            with open(os.path.join(data, d, name), "w") as f:
                for q in part:
                    f.write(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n")
        print(f"{d}: {len(qs)} messages, {min(held, len(qs))} held out", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "prompts":
        prompts(a[0], int(a[1]), a[2].split(",") if len(a) > 2 else None)
    elif cmd == "split":
        split(a[0], a[1], int(a[2]), *a[3:5], *[int(x) for x in a[5:6]])
    elif cmd == "code-prompts":
        code_prompts(a[0], int(a[1]))
    elif cmd == "cross-prompts":
        cross_prompts(a[0], int(a[1]), int(a[2]))
    elif cmd == "system":
        print(SYSTEM)
    else:
        sys.exit(__doc__)
