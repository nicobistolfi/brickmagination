# Brickmagination

Brickmagination turns a description (or a reference image) into a LEGO model made only of common basic bricks, plus a
step-by-step instructions PDF. A Gemini model writes a build script that drives the [BrickAgent](https://github.com/kulits/BrickAgent)
engine, which rejects invalid builds (overlaps, floating bricks, things that fall over), and LPub3D renders the PDF.

![A 1,053-piece pirate galleon built by gemini-4-neon](examples/galleon-1000/final_home.png)

*"a pirate galleon with no sails, about 1,000 pieces": gemini-4-neon, 1,053 pieces, one run, about $11 and 17 minutes to build; its
[instructions](examples/galleon-1000/) take about 11 minutes more.*

![Builds from 28 to 1,053 pieces on two models, with piece counts and costs](examples/overview.png)

*Single runs, December 2026. More, with PDFs and build scripts: [examples/](examples/README.md). The small duck, 42 pieces, $0.43, is
[in the gallery](examples/duck/) with its [instructions PDF](examples/duck/instructions.pdf).*

![The same prompt, a red fire engine of about 100 pieces, on eight models](examples/comparisons/fire-engine-providers.png)

*One run per model, so an illustration and not a ranking. Costs are list-price estimates.*

![A pirate ship and a castle at 60, 150 and 400 pieces on two models, built whole and by sections](examples/comparisons/size-ladder-labeled.png)

*More sheets (whole against by sections, review rounds, every small build) are in [examples/comparisons](examples/comparisons/README.md).
Every instruction booklet we can publish, 26 files, is in the [manuals library](examples/manuals/README.md).*

> **Brickmagination runs Python written by a language model on your computer.** Read [SECURITY.md](SECURITY.md) before you use
> it, and use a container or VM for prompts or images you do not trust.
>
> LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
- A **Google Gemini API key**. The default model needs a paid (billing-enabled) key. See [Key setup](#key-setup).
- About 1 GB of disk for the BrickNet collision meshes.
- [LPub3D](https://sourceforge.net/projects/lpub3d/) for renders and the instructions PDF.
- Tested on macOS (Apple silicon) only. Linux may work; Windows will not (the LPub3D lock uses `fcntl`).

## Install

```
git clone <this repository> && cd brickmagination
uv sync
uv run python -m bricknet fetch-meshes      # about 1 GB, downloaded once; needed by the collision and stability checks
```

On macOS with a recent clang, `pybullet` fails to compile unless you set a flag:

```
CFLAGS="-Dfdopen=fdopen" uv sync
```

Install LPub3D from <https://sourceforge.net/projects/lpub3d/> (on macOS, open the `.dmg` and drag `LPub3D.app` into
`/Applications`). brickmagination looks for it at `/Applications/LPub3D.app/Contents/MacOS/LPub3D`;
anywhere else, set `LPUB3D_BIN` to the executable. Without LPub3D the model cannot render views while it builds and no PDF can be
made; the tests that need it are skipped.

## Key setup

1. Get a key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy the template and put the key in it:

   ```
   cp .env.example .env
   # then edit .env so it reads  GEMINI_API_KEY=your-key
   ```

   `.env` is git-ignored. A `GEMINI_API_KEY` set in your shell overrides it. brickmagination looks for `.env` in the folder you run
   it from, then in the project folder.
3. The default model, **gemini-4-neon**, needs a **paid** key (billing enabled on the Google Cloud project behind it); free-tier keys
   are refused for it. `gemini-4-hydrogen` has a free tier but a small one. `.env.example` also lists optional
   `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL`), `OPENAI_API_KEY` (and `OPENAI_BASE_URL`), `FIREWORKS_API_KEY`, and
   `OPENAI_COMPATIBLE_API_KEY` / `OPENAI_COMPATIBLE_BASE_URL` for your own server. A base URL is only read from the environment or
   from the same `.env` file as the key, and must be `https://` (plain `http://` only for localhost); when requests go to a server other than the provider's default, one line naming the host is printed to stderr; `brickmagination doctor` reports which are set (yes or no).

If the key is missing or Google rejects it, brickmagination stops with a short message naming `GEMINI_API_KEY`, the `.env` file and the
URL above. It never prints any part of the key and never writes it to a run folder.

## Quick start

```
uv run brickmagination doctor
uv run brickmagination run "a small yellow duck" --max-parts 60
```

`brickmagination doctor` checks Python, brickagent, the BrickNet meshes, LPub3D and whether a key is set (yes or no only), prints the fix
for anything that fails, and makes no API call. `run` writes a folder under `runs/` and prints its result as JSON; open the PDF in
it.

While it works, `run` prints timestamped progress lines on stderr: the brief, each model turn (with the estimated cost so far),
each build version (valid, or its first problem), renders, and every stage of the instructions PDF, page by page. The JSON
result still goes to stdout alone. Choose how much you see with `--log-level` on any command (or `BRICKMAGINATION_LOG_LEVEL`):

| Level | Shows |
|---|---|
| `quiet` | nothing (fatal errors and the JSON result are still printed) |
| `warning` | only what went wrong or was changed for you: retries, fallbacks, lowered caps |
| `info` (default) | warnings plus every stage, model turn, build version and PDF page |
| `debug` | info plus details: token counts per turn, every engine issue, render timings, parts rendered outside the batch |

A larger build needs a higher part cap and a higher spending cap; the defaults stop small:

```
uv run brickmagination run "a pirate galleon with no sails, about 1,000 pieces" --max-parts 1100 --max-cost 15 \
  --max-turns 80 --wall-clock 7200 --max-output-tokens 2000000 --max-renders 50
```

## Use it as a Claude Code skill (no API key, no install)

The [brickmagination skill](plugin/skills/brickmagination/SKILL.md) makes Claude the designer. Claude writes the brief and the
build script, checks it with the engine, looks at the renders and makes the PDF. It needs no API key, no `.env` and no clone of
this repository. The skill folder carries its own copy of the code it needs, and its `scripts/bmag.py` lists its dependencies
inline, so `uv run` installs them on first use.

Install it in Claude Code as a plugin:

```
claude plugin marketplace add purpleCowOnWheels/brickmagination
claude plugin install brickmagination@brickmagination
```

Or copy `plugin/skills/brickmagination/` to `~/.claude/skills/brickmagination/`. Then ask for a model ("build a small yellow
duck from bricks and make the instructions"), or run `/brickmagination:brickmagination` (`/brickmagination` for a copied
folder). Inside a clone of this repository the skill is already active through `.claude/skills/`.

You still need [uv](https://docs.astral.sh/uv/), the BrickNet collision meshes (about 1 GB, downloaded once; the skill offers
to fetch them) and [LPub3D](https://sourceforge.net/projects/lpub3d/) for renders and the PDF. The skill checks all three on first use. It covers
the core path: brief, build, check, views, instructions, measured review, and building from the sets you own. Model
comparison, unattended runs with spending caps, and the experimental by-sections path stay in the command line below.

The skill runs Claude's build scripts with the same static check and restrictions as model-written ones: read
[SECURITY.md](SECURITY.md). Maintainers: the skill's copy of the code is generated from `src/` by `python scripts/sync_skill.py`,
and a test fails if the two differ.

## Build only from bricks you own

By default a build may use any basic shape in the basic colours, as many as it likes. You can limit it to the sets you own. The
parts a build may use are then **the basic shapes AND the pieces you own**, in the colours you own, up to the count you own. A part
you do not own is refused. A colour you do not own for that part is refused. Going over your count fails the check.

1. Get a free Rebrickable key: make an account at [rebrickable.com](https://rebrickable.com), open Settings, then API, and
   generate a key. Put it in `.env` as `REBRICKABLE_API_KEY=your-key` (see `.env.example`). Only the key and your set numbers are sent
   to Rebrickable. The key is not needed for builds, and not at all if you import a local file.
2. Make your palette:

   ```
   brickmagination inventory --sets 31108-1 10698-1
   ```

   This writes `inventory/palette.json`, a readable `inventory/summary.txt` and `inventory/dropped.csv` (every dropped row and why).
   The folder is git-ignored, so your list stays on your machine. Raw Rebrickable answers are cached in `inventory/cache/`, so a
   rerun works offline (`--refresh` fetches again). Spare parts in a set are skipped.
   Your set numbers are saved in `inventory/sets.json`. Run `brickmagination inventory --sets 75192-1` later and the new set is
   **added** to the saved ones (only the new set is fetched). `inventory` with no `--sets` rebuilds from the saved list, for example
   after changing a rule. `--replace` uses exactly the sets you give.
   It is strictly opt-in: without `--palette`, every command uses the basic palette as before.
3. Build with it:

   ```
   brickmagination run "a small red house" --palette mine
   ```

   `--palette mine` means `inventory/palette.json`; you can also pass any palette file. It works with `run`, `build`, `compare`,
   `run-modules`, `refine` and `scripts/compare_providers.py`. The model is shown your real colours and counts and the total number of
   pieces you own, and the part cap never goes above that total. `--stock N` still works and caps every part and colour at N on top
   of what you own. `brickmagination doctor` says whether a personal palette exists, and how many rows and pieces it has.

Already have an inventory as a local JSON file (a list of `partNum`, `colorName`, `quantity` rows, under `inventory`, or sets with
`parts`)? Use `brickmagination inventory --from-legobuilder-db path/to/db.json` instead. That file has no spare flag, so spares it
already counted stay counted.

What gets dropped, in this order, and the flag that changes it:

| rule | default | flag |
|---|---|---|
| part has no match in the engine's part catalog (reported as "unmapped") | dropped | none |
| colour has no match (reported as "unmapped") | dropped | none |
| printed or patterned part | dropped | `--include-printed` counts it as its plain shape |
| not one of the basic shapes in `src/brickmagination/data/basic_palette.toml` | dropped | `--shapes all` keeps any part the engine can place |
| colour outside the basic colour list | **kept**: any colour you own that the engine knows | `--colours basic` restricts to the list |
| part and colour with fewer than N pieces | N = 1, so nothing you own is thrown away | `--min-count N` |
| colours beyond the top K by piece count | off | `--top-colours K` |
| spare parts | skipped | `--include-spares` |

Old and new moulds of one shape count as one: `3062a` is treated as the basic `3062b`, and `3023` as `3023b`. The defaults live in the
`[inventory]` table of `src/brickmagination/data/basic_palette.toml`. The summary lists what could not be mapped.

## What a run folder contains

Full detail, including compare and by-sections folders: [docs/outputs.md](docs/outputs.md).

`runs/<time>-<subject>-<model>/` (git-ignored):

| file | what |
|---|---|
| `prompt.txt`, `reference.*` | your inputs |
| `brief.json`, `palette.json` | the model's plan (size, masses, symmetry, target parts) and the allowed parts and colours |
| `build_NN.py`, `model_NN.mpd`, `report_NN.json` | every script version the model wrote, the model it produced, the engine's verdict |
| `renders/`, `final_home.png` | views the model looked at; the final three-quarter view |
| `transcript.jsonl` | the whole conversation, text and tool calls (no images, no key) |
| `build.py`, `model.mpd` | the final (last valid) build |
| `result.json` | valid or not, parts, turns, tokens, estimated cost, seconds, stop reason |
| `<subject>_instructions.pdf`, `_cover.png`, `<subject>.mpd` | from `run` and `instructions` |

`result.json` and `instructions_result.json` record absolute paths on your machine. Do not share a run folder without looking.

## Commands

| command | what it does |
|---|---|
| `brickmagination doctor` | check the setup; no API call, no cost |
| `brickmagination run PROMPT [--image FILE]` | brief, build loop, then the instructions PDF |
| `brickmagination build PROMPT [--image FILE]` | the same without the PDF |
| `brickmagination instructions RUN_FOLDER` | make the PDF from an existing run; no model call |
| `brickmagination compare PROMPT --models a,b` | build the same prompt with several models; writes `comparison.md` and a contact sheet |
| `brickmagination refine RUN_FOLDER` | review rounds: the model revises a finished run; a revision is kept only if it is valid and the measured scores improve |
| `brickmagination inventory --sets 31108-1 10698-1` | make a palette from the sets you own (see below); no model call |
| `brickmagination run-modules PROMPT` | experimental: plan modules, build each, join them, then the PDF |
| `python -m brickmagination.review RUN_FOLDER` | measured review of a build (symmetry, depth, proportions, holes, strays); no model call |

### Caps and budget flags

Every model run is bounded; the caps print when it starts and the totals when it ends. A run that stops on a cap keeps its last
valid build.

| flag | default | meaning |
|---|---|---|
| `--model` | `gemini-4-neon` | which Gemini model |
| `--max-parts` | follows the brief's target (offered at most 60) | part cap; raise it for anything bigger |
| `--max-cost` | 3.00 | USD per run, estimated from tokens at list price with Gemini 4 input at 1.25x, so it errs high |
| `--max-turns` | 25 | model turns |
| `--wall-clock` | 1800 | seconds |
| `--max-output-tokens` | 250,000 | total output including thinking |
| `--max-renders` | 20 | `view` calls (each sends images) |
| `--stock N` | none | cap every part and colour at N |
| `--palette FILE` or `mine` | basic palette | use only the bricks you own (see "Build only from bricks you own") |

## Cost and time

Measured on this project's own runs, **single runs, December 2026**. One run per cell: another run of the same prompt can cost and
take noticeably more or less. Prices are estimates from token counts; check your Google billing.

| pieces | cost | build time |
|---|---|---|
| 60 | about $0.30 to $1.10 | 2 to 6 min |
| 150 | about $0.80 to $1.70 | 5 to 12 min |
| 400 | about $4 to $7 | 15 to 19 min |
| 1,000 (a galleon on gemini-4-neon) | about $11 | 17 min |

The booklet (LPub3D renders) is separate. Before renders were batched the 400-piece booklet took about 30 minutes; after, about 1
minute (a later figure not stored in any run folder). The 1,053-piece galleon's booklet, made after batching, took 11 minutes.
Optional review rounds (`brickmagination refine`) cost about $1.30 per build on average and gave a small visible gain.
Costs are list-price estimates; Gemini 4 input is billed at 1.25x, which the cost cap includes but these figures mostly do not.
The same 100-piece fire engine prompt on eight models cost $0.29 to $1.26 (one model has no list price) and took 2 to 17 minutes.
That is one run each, so it is an illustration, not a ranking: [examples/fire-engine-providers](examples/fire-engine-providers/).
Full tables, caps and advice for each size: [docs/costs.md](docs/costs.md).

![Same prompts at 60, 150 and 400 pieces, on two models](examples/size-ladder.png)

## Which model

- **gemini-4-neon** (default): use it for anything large or curved. In the paired runs it cost about 1.5 to 2 times what hydrogen
  did, and its ships looked better.
- **gemini-4-hydrogen**: cheaper; fine for small boxy things such as a small castle. In these runs it was weaker on curved shapes
  such as a ship hull.
- Other providers (Anthropic, OpenAI and OpenAI-compatible servers) can be selected with `--model provider:model`; see
  [docs/models.md](docs/models.md). **Only the Gemini models have been run end to end**; the rest are untested.
- `gemini-4-carbon` is priced but only used when named; `gemini-4-argon` is retired.

These are impressions from a handful of runs, not a benchmark.

## Honest limits

- Basic bricks only: bricks, plates, tiles, simple slopes and round parts in twelve colours. No minifigures, no stickers or printed
  parts, no Technic. Curves become steps.
- Results are blocky. The model can make something recognisable; it often makes a rough likeness (see the examples).
- One run can differ a lot from the next, in cost, time and quality. Nothing here is a benchmark.
- Valid means the engine accepts it: no overlaps, connected through studs, stands up under simulated gravity. It does not mean it
  looks right, and nobody has built the PDFs from real bricks yet.
- The review scores are rough measurements to steer revisions, not a judgement of quality.
- The by-sections path (`run-modules`) is experimental.
- Tested on macOS only.
- The model writes Python that is run on your machine: see [SECURITY.md](SECURITY.md).

## Examples

Ten real runs with pictures, PDFs and build scripts are in [examples/](examples/README.md).

| | |
|---|---|
| ![castle](examples/castle-60/final_home.png) 57-piece castle, neon | ![castle](examples/castle-400/final_home.png) 449-piece castle, neon |
| ![ship](examples/pirate-ship-400/final_home.png) 449-piece ship, neon | ![galleon](examples/galleon-1000/final_home.png) 1,053-piece galleon, neon |

## How it works

1. **Brief.** The model writes a short plan: size, main masses, symmetry, target piece count.
2. **Build loop.** The model writes a script that places parts through [`brickmagination.kit.put`](src/brickmagination/kit.py) and BrickAgent.
   It never writes coordinates by hand. Each script is checked (see [SECURITY.md](SECURITY.md)), run, and validated by the
   engine; the model reads the verdict, looks at renders, fixes and finishes. Budgets are shown to it on every turn.
3. **Review and refine (optional).** Plain code measures the build; the model revises, and a revision is kept only if it is valid
   and scores improve.
4. **Instructions.** Steps are ordered bottom-up, LPub3D renders each page, and a cover and parts list are added.

More in [docs/architecture.md](docs/architecture.md).

## Project status

Working: engine checks, the basic palette, the build loop with caps, instructions PDFs, measured review and refine rounds, model
comparison, whole builds up to about 1,000 pieces. Experimental: building by sections. Building from the sets you own (an inventory) works. Not done: looking up official reference
models and merging small pieces into larger ones. See [docs/PLAN.md](docs/PLAN.md)
for the plan and the reasoning.

## Licence

MIT, see [LICENSE](LICENSE). Third-party software and data, including LPub3D (GPL, a separate program that is called, not bundled)
and the LDraw parts library (CC BY), are listed in [NOTICE.md](NOTICE.md). Using Gemini is subject to Google's terms.

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.

Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Publishing checklist for the maintainer: [docs/publishing-checklist.md](docs/publishing-checklist.md).
