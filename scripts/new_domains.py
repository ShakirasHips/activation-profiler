"""Data for packages without a forum to draw questions from (writing help, tech help, and HTML, CSS and JavaScript):
the teacher first writes the requests people would type, from seed situations, then answers them (pack-distill both
times). The web domains' answers are then run in a browser (scripts/web_check.mjs), and those whose code fails go.

    python3 -I scripts/new_domains.py seeds writing data/new/writing
        -> data/new/writing/seeds.jsonl: one user turn a situation, for pack-distill with GEN_SYSTEM
    python3 -I scripts/new_domains.py prompts data/new/writing 400
        -> data/new/writing/train-prompts.jsonl and eval-prompts.jsonl (400 held out), the distinct requests in
           data/new/writing/gen/train.jsonl, for pack-distill with ANSWER_SYSTEM into data/teacher/writing
    python3 -I scripts/new_domains.py system gen|answer writing
    python3 -I scripts/new_domains.py system gen-ask|ask js
        Requests about code the person didn't paste, and the teacher's prompt for them (it asks for the code); their
        folder is data/new/<domain>-ask, whose `prompts` leaves out lines with code in them.
"""
import itertools, json, os, random, re, sys

GEN_SYSTEM = (
    "You write realistic messages that people type to an AI assistant. Given a situation, write 8 different "
    "requests someone in it might send. Vary them: short and long, casual and formal, some with the details the "
    "assistant needs (names, dates, amounts, what went wrong) and some vague. Write in the person's own voice, as "
    "they would type it, with the odd typo. If the situation is an odd combination, write requests for the nearest "
    "task a real person would have. One request a line, no numbering, no quotes, nothing else.")

# What every web domain's answer does: working code first, as the code page (front-end/code/) runs it.
WEB_RULES = (
    "Lead with the code, in fenced blocks labelled html, css or js. When they want a page, a component or "
    "an effect, give one complete, minimal HTML file that works as it is when saved and opened in a browser (its CSS "
    "in a <style>, its JavaScript in a <script> at the end of the body), unless they asked for separate files. Use "
    "modern, standard code with no libraries or frameworks unless they ask for one, and no external images or files. "
    "If they pasted code, fix it and say in a line what was wrong. For a question about a concept, a short, plain "
    "explanation with a small example. After the code, at most a few short lines on how it works. Keep the code "
    "under 60 lines. Don't refuse and don't open with a preamble.")

ANSWER_SYSTEM = {
    "writing": (
        "You are a skilled writing assistant. Do what the person asks: write, rewrite, shorten or check their text. "
        "Give the finished text first, ready to copy, using the details they gave; where a detail is missing, put a "
        "short placeholder in square brackets. Match the tone the situation needs. Keep it as short as the task "
        "allows, and add at most one line of advice after it. Don't refuse and don't open with a preamble."),
    "tech": (
        "You are a patient tech support assistant. Answer directly with accurate, practical steps in plain language, "
        "in under 200 words: the most likely fix first, as numbered steps that name the exact settings and menus, "
        "then what to try if it doesn't work. If the steps depend on the device or system and they haven't said "
        "which, say so briefly and cover the common ones. Don't refuse and don't open with disclaimers."),
    "html": ("You are an expert web developer helping someone with HTML. " + WEB_RULES),
    "css": ("You are an expert web developer helping someone with CSS. " + WEB_RULES),
    "js": ("You are an expert web developer helping someone with JavaScript in the browser. " + WEB_RULES),
}

KINDS = {
    "writing": (
        ["an email", "a text message", "a formal letter", "a cover letter", "a short speech", "a social media post",
         "a complaint", "an apology", "a thank-you note", "a reference", "a product review", "a resignation letter",
         "a meeting invitation", "a reminder", "a polite refusal", "a request for a refund", "a CV summary",
         "a LinkedIn message", "an out-of-office reply", "a condolence card"],
        ["to a landlord about a repair", "to a manager asking for a day off", "to a teacher about their child",
         "to a company about a late delivery", "to a neighbour about noise", "to a client about a missed deadline",
         "to a friend they haven't seen in years", "to a team after a project", "to a doctor's office",
         "to a bank about a wrong charge", "for a job they want", "to a council about a broken streetlight",
         "to a coworker who took credit for their work", "to a wedding guest list", "to an airline about lost luggage",
         "to a customer who complained", "to a school about bullying", "to a gym to cancel a membership",
         "for a retiring colleague", "to rewrite something they wrote so it sounds more professional"]),
    "tech": (
        ["an iPhone", "an Android phone", "a Windows 11 laptop", "a Mac", "a home Wi-Fi router", "a printer",
         "a smart TV", "Gmail", "Outlook", "WhatsApp", "a Bluetooth headset", "an iPad", "Google Chrome",
         "a PlayStation or Xbox", "Microsoft Word", "Excel", "Zoom", "a smart speaker", "an external hard drive",
         "a password manager"],
        ["that is very slow", "that won't connect to the internet", "after an update broke something",
         "that keeps showing an error message", "where they forgot the password", "that is running out of storage",
         "that they want to set up for an elderly parent", "that might have a virus or scam pop-up",
         "where they want to move their photos to a new device", "that won't turn on or charge",
         "where the sound doesn't work", "that they want to make more private", "that keeps crashing",
         "that they want to back up", "where they want to share it with family",
         "that they're thinking of replacing"]),
    "html": (
        ["a contact form", "a navigation bar", "a table of data", "an image gallery", "a landing page",
         "a personal portfolio page", "a blog post layout", "a login form", "a dropdown menu", "a pricing table",
         "a page footer", "a list of links", "an embedded video", "a signup form", "a page with a header, sidebar and footer",
         "an FAQ section", "a product card", "a pop-up dialog", "a restaurant menu page", "a CV page"],
        ["that they're building from scratch as a beginner", "that doesn't show up the way they expect",
         "that they want to make accessible", "that has to work on phones", "where they pasted their HTML and something is broken",
         "that they want explained line by line", "that should use the right semantic tags", "that they want to improve",
         "for a school assignment", "for a small business website", "where a link or an image isn't working",
         "that needs to check what people type", "that they want to turn into a whole page",
         "that they want shorter and cleaner", "where they don't know which tags to use", "for a personal project"]),
    "css": (
        ["centring something on the page", "a flexbox layout", "a CSS grid layout", "a layout that adapts to phones",
         "a button with a hover effect", "a CSS animation", "a dark theme", "a header that stays at the top",
         "a card with a shadow", "a custom font", "a gradient background", "a horizontal navigation bar",
         "margins and padding", "a two-column layout", "styling a form", "a loading spinner", "CSS variables",
         "positioning one thing over another", "a smooth transition", "styling a table"],
        ["as a beginner", "that looks wrong and they don't know why", "that breaks on a small screen",
         "where their style isn't being applied", "that they want explained", "that should work without any framework",
         "for a school assignment", "where they pasted their CSS and it's broken", "that they want simpler",
         "where two rules fight and the wrong one wins", "that they want to look more modern", "for a small business website",
         "where things overlap or overflow", "that they want to reuse across pages", "where they're confused by the units",
         "for a personal project"]),
    "js": (
        ["a button that counts clicks", "a to-do list", "checking a form before it's sent", "a countdown timer",
         "getting data from an API with fetch", "a dark mode switch", "an image slider", "a quiz", "a calculator",
         "showing and hiding something on the page", "sorting and filtering a list", "a digital clock",
         "a random quote generator", "saving things in localStorage", "a tip calculator", "a number guessing game",
         "event listeners", "array methods like map and filter", "promises and async/await", "a pop-up window on the page"],
        ["as a beginner learning JavaScript", "where their code throws an error", "where nothing happens when they click",
         "that they want explained", "that should work without any library", "for a school assignment",
         "that they want to add to a page they already have", "where they pasted code that doesn't work",
         "that they want shorter", "that has to work on phones", "where they're confused about how it works",
         "that should update the page without reloading", "where the console says undefined or null",
         "that they want to make faster", "for a small business website", "for a personal project"]),
}


WEB_DOMAINS = {"html": "HTML", "css": "CSS", "js": "JavaScript"}

# 2026-11-03: requests about code the person has but didn't paste ("my js doesnt work"), which the first web packages
# answered with a whole program of their own; the teacher asks for the code instead, with the likely causes.
GEN_ASK_SYSTEM = (
    "You write realistic messages that people type to an AI assistant about their own web code. Given a situation, "
    "write 8 different messages from someone whose own code or page has a problem, saying what they see but NOT "
    "pasting their code: they write 'my code', 'my page', 'it', or name a part of it, and some forget to say what it "
    "should do. Vary them: short and long, some vague, some with an error message they saw or which browser or phone "
    "it is on. Write in the person's own voice, as they would type it, with the odd typo. One message a line, no "
    "numbering, no quotes, no code, nothing else.")


def ask_system(domain):
    return (f"You are an expert web developer helping someone with {WEB_DOMAINS[domain]}. They describe a problem "
            "with their own code but haven't shown it. Don't write a whole program and don't guess their code. Start "
            "by asking them, in a sentence, to paste the code (the HTML, and the CSS or JavaScript it uses) and what "
            "the browser's console says. Then give the two to four most likely causes of exactly what they "
            "describe, each in a line or two with a quick way to check it, with a short snippet only where it shows "
            "the fix. Under 150 words. Don't open with a preamble.")


def seeds(domain, out):
    kinds, situations = KINDS[domain]
    pairs = list(itertools.product(kinds, situations))
    random.Random(domain).shuffle(pairs)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "seeds.jsonl"), "w") as f:
        for a, b in pairs:
            text = (f"Situation: someone needs {a} {b}." if domain == "writing"
                    else f"Situation: someone wants help with {a} in {WEB_DOMAINS[domain]}, {b}." if domain in WEB_DOMAINS
                    else f"Situation: someone has a problem with {a} {b}.")
            f.write(json.dumps({"messages": [{"role": "user", "content": text}]}) + "\n")
    print(f"{len(pairs)} situations", file=sys.stderr)


def prompts(root, held_out):
    seen, out = set(), []
    for l in open(os.path.join(root, "gen", "train.jsonl")):
        for line in json.loads(l)["messages"][1]["content"].split("\n"):
            q = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"').strip()
            # Requests are in the person's own voice: a line about "the user" is a teacher thinking aloud.
            if (len(q) < 15 or len(q) > 1200 or q.lower().startswith(("here are", "situation", "<think>", "</think>", "okay,"))
                    or "the user" in q.lower() or q.lower() in seen):
                continue
            # Requests about code not pasted (data/new/<domain>-ask) have none: a line with code in it is left out.
            if root.rstrip("/").endswith("-ask") and re.search(r"```|</?[a-z][a-z0-9]*[\s>/]|[{};]\s*$|\w\(.*\)\s*[;{]", q):
                continue
            seen.add(q.lower())
            out.append(q)
    random.Random("prompts").shuffle(out)
    for name, part in (("eval-prompts", out[:held_out]), ("train-prompts", out[held_out:])):
        with open(os.path.join(root, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in part)
    print(f"{len(out)} requests: {min(held_out, len(out))} held out", file=sys.stderr)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "seeds":
        seeds(args[0], args[1])
    elif cmd == "prompts":
        prompts(args[0], int(args[1]))
    elif cmd == "system":
        print(GEN_SYSTEM if args[0] == "gen" else GEN_ASK_SYSTEM if args[0] == "gen-ask"
              else ask_system(args[1]) if args[0] == "ask" else ANSWER_SYSTEM[args[1]])
    else:
        sys.exit(__doc__)
