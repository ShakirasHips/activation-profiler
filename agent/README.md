# agent

A coding agent for the terminal. It works in one folder with six tools (`read`, `list`, `search`, `write`, `edit`,
`run`), asks before anything changes, and talks to any OpenAI-style chat endpoint: a hosted model, or one of this
project's own through `activation-profiler chat-serve`.

```sh
cargo build --release --manifest-path agent/Cargo.toml          # -> agent/target/release/agent
A=agent/target/release/agent

# One of our models, started for the session (needs target/release/activation-profiler; --gpu for the GPU)
$A --local runs/models/qwen35-page-wsp-code --guided     # the 0.8B on the vocabulary that keeps code's tokens
$A --local runs/models/qwen35-4b-page --gpu

# ... answering with the live site's packages, picked for each message (https://tiny-ai.duckii.dev; or --packages <server>)
$A --local runs/models/qwen35-page-wsp-code --guided --packages

# A hosted model (the key in $OPENROUTER_API_KEY, or $OPENAI_API_KEY for other endpoints; --key-env names another)
$A --endpoint https://openrouter.ai/api/v1 --model z-ai/glm-5.3

# An endpoint already running (chat-serve's default port is the agent's default endpoint)
./target/release/activation-profiler chat-serve --gpu --model runs/models/qwen35-page-wsp --pack runs/packs-web6/js-r2
$A

# One turn, printed, no screen; tools that change something are refused unless allowed
$A -p "why does python3 test.py fail?"
$A -p "fix the failing test" --allow write,edit        # or --yes for everything, commands included

# With a check of yours, run after every change; and going on with this folder's last conversation
$A --local runs/models/qwen35-page-wsp-code --guided --check "python3 -m pytest -q"
$A --continue
```

Arguments you always give can be kept in `~/.config/tiny-agent/args` (or `$XDG_CONFIG_HOME/tiny-agent/args`): its
words go before the ones typed, so `agent` alone starts as you like it, and what is typed wins (`--endpoint` typed
drops the file's `--local`, and the other way; `--no-config` leaves the file out). Lines that start with `#` are
skipped, and "quotes" keep a space. Paths in it are best whole, since it is read wherever the agent starts:

```
# ~/.config/tiny-agent/args
--local /home/me/activation-profiler/runs/models/qwen35-page-wsp-code --guided --packages
--profiler /home/me/activation-profiler/target/release/activation-profiler
```

`--dir` is the folder it works in (default: where it starts); nothing outside it can be read or written by the file
tools. `run` is a shell, so it can reach anything you can: it always asks unless `--yes`, `--allow run` or `/yes`.

## Changes that are looked at, and taken back

- **A file must still parse.** After every write or edit, a Python, JavaScript, JSON or shell file is given to its own
  parser (nothing of it runs). Guided, a change that breaks it is taken back and tried again, written differently
  (the 0.8B's `def count_` on the bench: caught, and its second try was the whole method). Other models are told and
  mend it.
- **`--check <command>`** is yours (the tests, a build): it runs after every change without asking, and the model is
  told how it went. Guided, a change is taken back if the check passed before it and fails after, or if you asked
  for something to be mended and it still fails; four changes in a row not kept end the turn.
- **Python's names are looked up.** With the parse, a name that is used and nowhere assigned, imported or built in
  is said as Python would say it when it ran ("line 6: NameError: name 'datetime' is not defined"): the 0.8B added
  `datetime.now()` to a program and no import.
- **A run-on is cut.** A new file in which the same lines come three times or more in a row (the same function
  again and again until the tokens are spent) keeps them once, and a line in the conversation says how many went.
- **A change with nothing to change is a new file** (guided): in an empty folder "create the program for me" writes
  one, named by the user, else by the model if it gives a real name (`hello-world.js`), else for the language spoken
  of (`main.js`, `main.py`, `index.html`); what the user said in the two turns before goes with the request.
- **A page is opened in a browser.** Where this project's `scripts/web_behave.mjs` is found (`--page-check <script>`,
  `$AGENT_PAGE_CHECK`, or the agent started or built in this project; it needs Node and Playwright's Chromium), an
  HTML file the agent wrote or changed is loaded in headless Chromium with its own scripts and stylesheets, waited
  on, clicked, typed into and watched (`web_behave.mjs page <file>`). It fails with an error in its console or
  nothing shown; a new page with a script or a canvas also when nothing on it ever changes; a page that was there is
  judged against how it did before the change. Guided, a page that fails is written again, up to four times (the
  later tries at temperature 0.7); if none passes, the best try is left with what is wrong with it said, and `/undo`
  removes it. "Make a bouncing ball animation" with no file named writes `index.html`, asked of the model as the
  site's packages were taught it (the request alone, the reply one html block, up to 2,000 tokens).
- **`--world`: a page is checked against what was asked for** (off by default; `/world`, or a click on
  `[request check: off]` at the right of the last line with `/mouse`). The request is written out by the model as a
  list of things a tester should see, kept for the session (a follow-up has the list written again from the one
  held, so "make it stop at 10 instead" retires "stops at 100" and keeps the rest). A page that passes the page
  check is used once more (`scripts/web_trace.mjs file`, beside the page check's script), the model says of each
  line whether it was seen, and a page that misses one is not kept: it is written again with its code, what was
  seen and the list. A rewrite that meets no more than the try before is kept as it is. Not yet measured to help
  (`docs/packages.md`, *A list of expectations*).
- **A command named in the request is that turn's check** (guided): "fix the bug, then run test.py to make sure it
  passes" runs `python3 test.py` before the change, shows the model what it prints where it fails (a small model
  can't mend "the bug" without being told what is wrong: three tries came back unchanged, the fourth, with the
  failing assertion in front of it, was right), keeps a change only when it passes, then runs it and says how it went.
- **The folder's own tests are found** (`tools::find_check`; `--no-auto-check` turns it off): without `--check`, a
  folder that says how it is tested (Cargo.toml: `cargo test --quiet`; a package.json test script: `npm test`; go.mod;
  a Makefile's `test:`; Python test files: pytest where they have test functions, one script of asserts run as it
  is) has that as its check, run in the sandbox since nobody typed it. So "make the test pass" is build, test,
  mend: the check is run first, the file it blames is the one changed (a file its output names that is not a test,
  else one the failing test uses; never the test, whose assertion a small model otherwise rewrites), a change is kept
  only when the check passes, and what the check printed goes with the request where the request doesn't itself say
  what is wrong, or on a second try. A request that isn't to mend anything keeps its change though a check that
  failed before still fails, and is told so.
- **`/undo`** takes back the last change made, a file at a time (a file the agent made is removed), and tells the model.
- **Approvals show the difference**: for a write over a file that is there, the lines that go and the lines that come.
- **`--continue`** (`-c`) goes on with the conversation kept for this folder (`~/.local/state/tiny-agent/`, or
  `$XDG_STATE_HOME`); it is saved after every turn, and `/clear` empties it.

## Commands in a sandbox

Where bubblewrap (`bwrap`) is installed and allowed, the model's commands (`run`) are run inside it: the whole system
read-only, the working folder the only thing they can write, a `/tmp` and a home folder of their own (empty but for
the folder and the toolchains kept there: `.cargo`, `.rustup`, `.local/bin`, `.nvm`, ...), no network, and everything
they started stopped with them. So a command can spoil the folder's files, and nothing else: not your keys, not
another project. `--sandbox-net` lets it reach the network (an install); `--no-sandbox` runs commands as you would.
The line at the bottom of the screen says which. `run` still asks unless allowed. Your own `--check` is not
sandboxed. "Run test.py and tell me if it passes" is run as asked (`asked_command`: a named file by its kind, a
command in backticks, or one whose first word is a program), and guided the result says in words whether it failed.

## The site's packages (`--packages`)

With `--packages` each message is routed as the chat page routes it: the model's server (`chat-serve --route`) embeds
the message here, sends only those vectors to the site's router, downloads the package it picks into
`runs/packs-cache` (once) and answers every request of that turn with it; a line in the conversation says which
("answering with js-r2"). The agent asks for the code and small-talk packages only (`route_only`: html, css, js,
smalltalk): the site's router also has law and travel, and sent "Which file tests remove_item?" to law. The packages
are the 0.8B's; they change layer matrices, not the vocabulary, so they load on the code-vocabulary export too. An
endpoint already running must have been started with `--route` for this to do anything.

While a file of a kind the site has a package for is being written or changed (`.js`, `.html`, `.css`), that
package answers whatever the router made of the message (`route_domains`): "create a hello world program in js"
routes to no package, and without one the 0.8B wrote the same function nineteen times; with the JavaScript package
the file was `console.log("Hello, world!");`. "Run the program" then runs the file just made (`node hello_world.js`).

On the bench below it makes no difference yet: 15 of 20 with packages, 15 without, not the same 15 (with the
JavaScript package it wrote the whole `count_items` method, where the model alone stops at `def count_`; it lost two
questions, where the package named files that aren't there).

## The screen

It looks as the site does (`front-end/site.css`, `guesser/head-duck.js`, `chat/duck.js`): the brand's line with its
blinking cursor, the heading with the ASCII duck, a kicker (`// MODEL · GUIDED TOOLS`) and the dotted rule, the
site's green on its dark colours (its light ones on a light terminal, by COLORFGBG or `AGENT_THEME=light|dark`). The
duck does what the page's does: wide-eyed when a message is sent, squinting while the model works, happy when it is
done, an x on an error; it blinks, dozes off with a z after a minute of nothing (20 seconds at night, when it has a
moon) and wakes wide-eyed at a key. While a reply is written one of the chat's five pond scenes plays under it (the
duck swimming, with ducklings, diving, asleep, quacking). `/quack` makes it quack. The mouse is the terminal's unless you take it: `/mouse` (or `AGENT_MOUSE=1` at
the start) gives it to the agent, and then clicking the duck makes it quack and the wheel scrolls the conversation.

Copying: `/copy` puts the last reply on the clipboard, `/copy code` its last code block, `/copy result` the last
tool's output (a file read, what a command printed), `/copy all` the conversation (through wl-copy, xclip, xsel or
pbcopy where there is one, and the terminal's own escape, OSC 52, which also works over ssh). Selecting with the
mouse works as in any terminal (with the mouse given to the agent, hold Shift while dragging). In a window under 20 rows the
heading is the brand's line alone.

The conversation, a box to type in, and a line with the last reply's tokens. Enter sends, Alt+Enter (or Ctrl+J) is a
new line, Esc stops the model, PageUp and PageDown scroll, Up and Down bring back earlier messages, Ctrl+C leaves.
The box edits as a shell's line does (Left, Right, Home, End, Ctrl+A, Ctrl+E, Ctrl+W, Ctrl+K, Ctrl+U, Delete), and
while the model works its top says what the agent is doing ("finding the line of app.js to change").
Typing `/` offers the commands with what each does, narrowed as you type: Tab fills in the one picked, Up and Down
pick another, Enter runs it (so `/di` and Enter is `/diff`), Esc puts them away. `/diff` shows what the session has
changed, each file against how it was before the session first touched it; `/status` the model, the folder and the
settings in use. The line at the bottom counts a turn's seconds and then says how long it took.

You can run things yourself without leaving it: `/run <command>`, or `!<command>`, runs it in the folder as you
would (not in the model's sandbox), shows what it printed, and tells the model, so "why did that fail?" can follow.
After `/run ` or `!` the things here that can be run are offered (your check, and the folder's `.py`, `.js` and `.sh`
files, each by its kind), narrowed by what you type anywhere in them; Tab fills one in. `/run` alone runs the file
the conversation last made or read, and `/check` your `--check` command.

A call that would change something shows what it will do (a file's lines, an edit's old and new, the command) and
waits: `y` yes, `a` yes to that tool from now on, `n` no. `/clear` starts over, `/yes` stops the asking, `/help`.

## How tools reach the model

- **native** (the default for an endpoint that isn't on this machine): the request lists the tools and the reply
  carries tool calls, several at once if the model wants.
- **text** (the default for this machine's endpoints): the system prompt teaches a block, one a reply, and the
  agent reads it out of the text:

  ````
  ```tool
  edit src/calc.py
  <<<<<<<
      return a - b
  =======
      return a + b
  >>>>>>>
  ```
  ````
- **guided** (`--guided`, with text; for very small models): the agent asks for each part of a reply by itself, the
  model's reply begun for it each time (the endpoint must go on from a last assistant message, which `chat-serve`
  does). First the action's name, one word of `answer`, `list`, `read`, `search`, `run`, `change`, `append`,
  `write`; then what that action needs, and the agent does what a small model can't:
  - **Which file**: the one the user's message names (by path, name, or stem: "the Inventory class" is
    `inventory.py`), else the one that has the message's own words ("Add one"), else the one the model names (matched
    to the real files: `calc.py` is `src/calc.py`), else the last one read.
  - **A change** is three questions in a conversation of their own (the request, the numbered file, one question):
    which line; then the lines around it (two each side, or a file of eight lines or fewer whole) written again in a
    code block opened with the file's language, and put back in their place; a second try names the wrong line, a
    third asks for that line alone. Lines that come back unchanged change nothing.
  - **An append** is the new lines alone, in a code block; **a new file** takes its name from the user's message.
  - **What kind of request it is** is read from the user's words (`wants_change`): a question never writes, a request
    for a change tries one before it may answer, "add" appends, a file's name that isn't there yet is a new file. A
    few words with no file and no question are small talk, answered as talk.
  - A file the user names is read before anything is said about it; each result ends with what to do next; the
    final answer is asked for by itself, from the question and the results.

`--protocol native|text` overrides the default. With text tools a result is cut to 3,000 characters and the
conversation to 24,000 (`--context-chars`), with native ones 12,000 and 400,000; the oldest messages go first.
`AGENTS.md` or `CLAUDE.md` in the folder is given to a native-tools model as the project's notes.

## What the models make of it (2026-11-13)

`agent/bench/bench.py`: 25 prompts over three small projects (a two-file Python one with a one-line bug, a counter web
page of three files, a 28-line Python class with a test and a README), each in a fresh copy: a greeting, ten
questions, nine changes, and three that ask for a command to be run (added last; `BENCH_ALLOW=write,edit,run`). Writes
are allowed, and commands only for those three, in the sandbox; a change is checked by running the code or reading
the file, a question by words its answer must have.

| | of 20 |
|---|---|
| Qwen3.5-0.8B, guided as first built (one block a reply, whole files written back) | 10 |
| ... with a line's change and an append as blocks of their own | 7 |
| ... each part asked for by itself, the agent choosing the file | 11 |
| ... language on the code blocks, a window of lines written again | 12 |
| ... and the 0.8B on the vocabulary that keeps code's tokens (`runs/models/qwen35-page-wsp-code`) | 15 |
| ... a change that doesn't parse taken back and tried again | **16** |

Since then **20 of 23**: "what files are in this folder?" is answered from the listing itself (the model named one
file of two), and "which file ...", "where is ..." about a name written as code is written (`remove_item`, or the
word after "function") starts with a search for it, whose result says which files define the name and which only
use it. It still answers "which file tests remove_item?" with the file that defines it.

With the folder's tests found and two prompts that only say "the tests fail, fix the code" and "make the test
pass", **21 of 25**: the second is mended (the test read, `src/calc.py` changed, kept on the try that passes); the
first never finds the fix in the 28-line class in four tries, and nothing is kept.

With the three run prompts, 19 of 23 before that: it runs the command asked, says it failed, and for "fix the bug, then run
test.py" mends it on the fourth try and runs the test.

All on the CPU (about 14 tokens a second), no package. Of the nine changes it now makes eight rightly, the fix in the
28-line class among them (the test passes). `BENCH_CHECK=1` gives the agent each project's own check (`--check`). What it still misses is the model's: it turns `count -= 1` into
`count--`, says only one of a folder's files, explains the failing test wrongly, and
doesn't search. On the live vocabulary (91,683 tokens) it also wrote `shown.t` for `shown.textContent`; the code
vocabulary is the one to run it on. On the first, nine-prompt version of this bench a free hosted model with native
tools (`cohere/north-mini-code:free`) got 5 of 9: every tool and the asking work, its misses were its own.

**Web programs, written again until they work** (`agent/bench/pages.py`: ten "make a ..." requests the wide test
holds out, each in an empty folder, guided with the site's JavaScript package, the page opened in the browser after
each try): **2 of 10 work on the first try, 5 of 10 within four** (a reaction-time game on the fourth, a quiz and a
tic-tac-toe on the third). The five that never passed (a fractal tree, Tetris, Life, a flashcard quiz, and a
follow-up that has nothing to follow in an empty folder) mostly drew nothing. About five minutes a request on the
CPU beside another job. The first-try rate is below the package's on the wide test (83 of 200): ten requests are
few, and the package was trained on the live vocabulary, not the code one it was run on here; the same run on
`runs/models/qwen35-page-wsp` is the comparison to make.

What else the small model needed along the way: nothing in the instructions it can copy (it wrote `read PATH`, then
an example's `src/main.py`, then `write FILE`, then the dash of "write - then a name"); no `edit` (it can't copy old
text exactly) and no whole-file writes over a file that is there (it gave a 28-line file back as 5); fences and line
numbers taken out of what it writes; a call made before with nothing changed since not run again, the second repeat
made to answer and the fourth ending the turn; an empty write refused; a missing file's error listing the files.
For every model: a busy endpoint (429, 5xx) is asked again after 3, 10 and 30 seconds, `--debug <file>` keeps every
request's last message and raw reply, and a write over a file shows only the lines that differ when it asks.

`cargo test --release` (in `agent/`) runs the whole loop against a stand-in endpoint that says a script (native tool
calls and their results going back, a change asked about and refused, text blocks, a repeat not run again, guided: a
fix asked for piece by piece, lines that don't parse taken back, a question that never writes, small talk), and checks the block reader and every tool, including that paths and links out of
the folder are refused. Running commands was checked by those tests, not by a model: the bench allows writes and edits only.
