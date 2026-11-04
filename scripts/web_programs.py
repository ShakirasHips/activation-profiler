"""Programs in one shape, for the JavaScript package (2026-11-04). The web5 packages learnt what a canvas program or a
small app has but not how to make one hold together: of 64 answers to 8 such prompts 3 worked (scripts/web_behave.mjs),
the teacher's 28 of 32. Their failures are a name never declared or declared twice, a const assigned, a method
misspelt: one slip anywhere in 100 lines and nothing works. The teacher had written each program its own way (a ball
or an array of balls, classes or plain objects, setInterval or requestAnimationFrame), which a small model mixes. So
here the teacher writes every program in one of two fixed shapes (CANVAS, APP below: the same lines each time, state
declared once at the top, then update, draw and the loop, or render and the handlers), and web_behave.mjs probe keeps
only those that show something and change when used.

    python3 -I scripts/web_programs.py seeds <out folder>               -> seeds.jsonl (pack-distill with `system gen`)
    python3 -I scripts/web_programs.py system gen|answer                 the request writer's / the answerer's prompt
    python3 -I scripts/web_programs.py prompts <out folder> <held out>  -> train-prompts.jsonl, eval-prompts.jsonl from
                                                                           gen/train.jsonl (one request a line)

Every kind of program the behaviour test asks for (bouncing balls, Snake, fireworks, a paint app, a starfield, a clock,
Pong, planets) is left out of the topics and of the requests (TEST_LEAK), so the test says whether the shape carries
over to programs it has not seen.
"""
import json
import os
import random
import re
import sys

CANVAS_TOPICS = [
    "a particle fountain that sprays from the bottom of the screen", "falling leaves that drift and rotate",
    "a flock of boids that follow simple rules", "a pendulum that swings with gravity", "a double pendulum",
    "a spring that wobbles when dragged", "a cloth or rope made of points and sticks", "a ripple pond where clicks make waves",
    "Conway's game of life on a grid you can click", "a maze generator that draws the maze step by step",
    "a random walker leaving a trail", "a sine wave visualizer with adjustable frequency", "a spirograph",
    "a fractal tree whose branches grow", "a mandelbrot set drawn once", "a Lissajous curve animation",
    "a growing circle-packing pattern", "a perlin-like noise flow field with moving particles", "rain falling on a window",
    "a lava lamp of blobs", "a sorting algorithm visualizer with bars", "a bar chart that animates in from data",
    "a pie chart drawn from numbers", "a line graph of random data that scrolls", "a heart-rate style scrolling line",
    "a space shooter where the ship moves with arrow keys", "a dodge game where blocks fall",
    "a flappy-style game with a bird and pipes", "a whack-a-mole game on a canvas", "a reaction-time tester",
    "a click-the-target aim trainer", "an asteroid field you fly through", "a tank that rotates and shoots",
    "a platformer square that jumps on platforms", "a car that drives around a track with arrow keys",
    "a memory game with tiles drawn on a canvas", "tic-tac-toe drawn on a canvas", "connect four on a canvas",
    "a minesweeper grid", "a 2048 game drawn on a canvas", "a tetris-like falling blocks game",
    "a frogger-style road crossing game", "a catch-the-falling-fruit game with a basket", "an endless runner that jumps obstacles",
    "a top-down character moving with WASD", "a ball rolling on a tilting maze with arrow keys", "a gravity well that bends particles",
    "magnets that attract dots to the mouse", "a fish tank with fish swimming", "a bubble popping game",
    "balloons that float up and pop when clicked", "a typing game where words fall", "a color-matching game",
    "a light-cycle or tron game", "a simple pinball flipper", "a billiards break with friction",
    "a mouse trail of fading circles", "a spotlight that follows the mouse over a dark scene",
    "a loading spinner animation", "a progress ring that fills", "a pulsing heart animation", "a waving flag",
    "a day-night sky with a sun moving across", "a campfire flicker effect", "a matrix-style falling code effect",
    "a dot-to-dot connect puzzle",
    "a jigsaw-style sliding puzzle (15 puzzle)", "a simple drum pad that flashes when clicked", "a metronome with a swinging arm",
]
APP_TOPICS = [
    "a shopping list that remembers its items", "a habit tracker with checkboxes per day", "a notes app with saved notes",
    "a reading list with done and not done", "a grocery budget tracker that adds up prices", "an expense tracker by category",
    "a tip calculator", "a unit converter", "a BMI calculator", "a loan or mortgage payment calculator", "a countdown timer",
    "a stopwatch with laps", "a pomodoro timer", "a flashcard quiz", "a multiple-choice quiz with a score",
    "a random quote generator", "a password generator with options", "a dice roller", "a coin flip with a tally",
    "a random team picker from a list of names", "a word counter for a text box", "a character counter with a limit",
    "a color picker that shows the hex code", "a gradient generator", "a contact form that checks its fields",
    "a sign-up form with password rules", "a star rating widget", "a like button with a count that is saved",
    "a tabbed panel", "an accordion FAQ", "an image-free carousel of cards", "a modal dialog that opens and closes",
    "a dark mode toggle that is remembered", "a kanban board with three columns", "a recipe scaler that multiplies amounts",
    "a workout log", "a water intake tracker", "a mood journal", "a simple calculator", "a guess the number game",
    "rock paper scissors against the computer", "hangman with letter buttons", "a typing speed test",
]
SITUATIONS = [
    "who describes it in a few words", "who is a beginner and wants it simple", "who wants it to look polished",
    "who gives exact rules or numbers they want", "who wants it to work on a phone too", "who wants it for their kids",
    "who wants a twist of their own on it", "who needs it for a school or work project",
]
GEN_SYSTEM = (
    "You write realistic messages that people type to an AI assistant asking it to build something in the browser. "
    "Given a situation, write 8 different requests someone in it might send for that program. Vary them: short and "
    "long, casual and precise, some naming features (controls, a score, colours, speeds, what a click does) and some "
    "vague. Write in the person's own voice, as they would type it, with the odd typo. One request a line, no "
    "numbering, no quotes, nothing else.")

CANVAS = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TITLE</title>
<style>
  body { margin: 0; overflow: hidden; background: #111; }
  canvas { display: block; }
</style>
</head>
<body>
<canvas id="canvas"></canvas>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

function resize() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
}
window.addEventListener('resize', resize);
resize();

// State
let ...;

function update() {
  ...
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ...
}

function loop() {
  update();
  draw();
  requestAnimationFrame(loop);
}

// Input
canvas.addEventListener('click', (e) => {
  ...
});

loop();
</script>
</body>
</html>"""
APP = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TITLE</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 480px; margin: 40px auto; padding: 0 16px; }
  ...
</style>
</head>
<body>
  ...
<script>
// Elements
const ... = document.getElementById('...');

// State
let ...;

function render() {
  ...
}

// Input
....addEventListener('...', (e) => {
  ...
  render();
});

render();
</script>
</body>
</html>"""
ANSWER_SYSTEM = (
    "You are an expert web developer who writes small, correct browser programs. Answer with one complete HTML file in "
    "a fenced block labelled html, then one or two short sentences on how to use it. Nothing before the code.\n\n"
    "Every program has one of these two shapes, written exactly like this, with only the parts marked ... (and TITLE) "
    "filled in. Keep the other lines as they are, in this order.\n\n"
    "For anything drawn or animated (animations, simulations, games, visual effects):\n```html\n" + CANVAS + "\n```\n\n"
    "For an app made of buttons, inputs and lists (trackers, calculators, quizzes, timers, forms):\n```html\n" + APP + "\n```\n\n"
    "Rules:\n"
    "- Declare every variable the program uses once, in State (let for what changes, const for what never does), "
    "before anything uses it. Never declare a name twice and never assign to a const.\n"
    "- Many things of one kind are an array of plain objects such as { x, y, vx, vy, r, color }, made by a small "
    "function such as makeBall(x, y). No classes.\n"
    "- Games keep `let state = 'playing';` and a reset() function that sets all the state back, called once before "
    "loop(). update() does nothing unless state is 'playing'; draw() shows the score with ctx.fillText and, when the game "
    "is over, a message saying how to restart (a click or a key, handled in Input).\n"
    "- A game on a grid moves on a counter in update() (every few frames), not every frame.\n"
    "- Input: click for a tap or click; pointerdown, pointermove and pointerup for dragging; window keydown with "
    "e.key ('ArrowUp', 'ArrowLeft', ' ', 'a', ...) for keys; positions are e.clientX and e.clientY. Add only the "
    "listeners the program needs.\n"
    "- An app reads its elements by id once in Elements, changes State in its handlers, then calls render(), which "
    "rebuilds what is shown from State with createElement and textContent. What should survive a reload is saved with "
    "localStorage.setItem(key, JSON.stringify(...)) after each change and read in State with "
    "JSON.parse(localStorage.getItem(key) || '[]'). Empty or blank input is ignored.\n"
    "- Use only document.getElementById, addEventListener, createElement, textContent, appendChild, classList, the "
    "canvas 2D context and Math. No libraries, no images or files, no alert, no setInterval.\n"
    "- Do everything the request asks, as simply as that allows.")

# What the behaviour test (scripts/web_behave.mjs) asks for, left out of these requests.
TEST_LEAK = re.compile(r"\bsnake\b|bounc|firework|\bpaint|drawing (app|program|pad|board|tool)|draw (with|using) (the|your|my) "
                       r"mouse|sketch|starfield|\bstars? (fly|flying|zoom)|warp speed|\bclock\b|\bpong\b|paddle|orbit|planet|"
                       r"solar system", re.I)


def seeds(out):
    rng = random.Random("web-programs")
    rows = [f"Situation: someone wants {t} in one HTML file, {s}." for t in CANVAS_TOPICS + APP_TOPICS
            for s in rng.sample(SITUATIONS, 4)]
    rng.shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "seeds.jsonl"), "w") as f:
        f.writelines(json.dumps({"messages": [{"role": "user", "content": r}]}) + "\n" for r in rows)
    print(f"{len(rows)} situations ({len(CANVAS_TOPICS)} canvas topics, {len(APP_TOPICS)} app topics)", file=sys.stderr)


def prompts(root, held):
    seen, out, leaked = set(), [], 0
    for l in open(os.path.join(root, "gen", "train.jsonl")):
        for line in json.loads(l)["messages"][-1]["content"].split("\n"):
            q = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"').strip()
            if (len(q) < 12 or len(q) > 600 or q.lower().startswith(("here are", "situation", "<think>", "</think>", "okay,"))
                    or "the user" in q.lower() or q.lower() in seen):
                continue
            if TEST_LEAK.search(q):
                leaked += 1
                continue
            seen.add(q.lower())
            out.append(q)
    random.Random("program-prompts").shuffle(out)
    for name, part in (("eval-prompts", out[:held]), ("train-prompts", out[held:])):
        with open(os.path.join(root, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in part)
    print(f"{len(out)} requests ({leaked} left out as the behaviour test's): {min(held, len(out))} held out", file=sys.stderr)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "seeds":
        seeds(a[0])
    elif cmd == "system":
        print(GEN_SYSTEM if a[0] == "gen" else ANSWER_SYSTEM)
    elif cmd == "prompts":
        prompts(a[0], int(a[1]))
    else:
        sys.exit(__doc__)
