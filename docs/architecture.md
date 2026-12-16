# Architecture

One page. For the reasoning and the roadmap see `PLAN.md`; for engine behaviour see `findings-phase0.md`.

```
prompt / image
   |
   v
inventory.py  optional, before any run: your sets -> Rebrickable (cached) -> totals -> map to engine parts and colours -> reduce by
   |          the [inventory] rules -> inventory/palette.json. palette.py loads it (`--palette`); the engine enforces it
   v
brief.py      model -> JSON plan (size, masses, symmetry, target parts); the part cap follows the target
   |
   v
agent.py      build loop. Tools given to the model:
   |            write_build(code)  -> guard.py check -> subprocess run -> engine.validate -> report
   |            view(angles)       -> LPub3D render (lpub.py) -> images back to the model
   |            finish(summary)    -> accepted only if the last build is valid, one connected piece, within the cap
   |          caps and budget lines (providers.py prices, INPUT_MULT) bound turns, cost, time, tokens, renders
   v
review.py     optional: measured checks on the voxelised build (symmetry, depth, proportions, holes, strays)
refine.py     optional: the model revises; a round is kept only if valid and the scores improve
modules.py    experimental: plan modules, build each with the same loop, join as sub-assemblies, check the whole
   |
   v
instructions.py + booklet.py   step ordering, LDraw/MPD with steps, LPub3D export to PDF, cover and parts list
```

## Palette and stock

The engine reads one JSON file, `{part: {colour: count or null}}`, through `BRICKAGENT_SET`. The basic palette (`palette.py`) and a
personal palette (`inventory.py`) are the same format, and `palette.palette_for(stock, path)` picks one. A part not in the file is
refused when it is added. A colour not listed for a part, or a count that is exceeded, fails the check. So "basic shapes AND owned
pieces" needs no extra engine code: the personal file only ever holds basic shapes you own. The prompt shows the real counts, and the
part cap is lowered to the total pieces in the file.

## Parts

- **BrickAgent** (`brickagent`) is the engine: it places a part on a connector, checks collisions with BrickNet's
  collider meshes, checks connections, and runs a physics (pybullet) stability check. A part or colour outside
  `palette.json` is rejected.
- **`engine.py`** wraps it: `validate()` adds "one connected piece", `stats()` counts parts and measures the box, and
  `run_build_script()` runs a model-written script in a subprocess (needed because the palette is read once per process).
- **`kit.py`** is the grid helper the model uses: `put(model, part, x, z, level, rot, color)` places by stud cell and plate
  level, so parts land exactly on the stud grid.
- **`guard.py`** is the static check run before any model-written script (import allowlist, banned names, no dunder
  access). A guard rail, not a sandbox: see `SECURITY.md`.
- **`providers.py`** is one small interface (`complete()`) and a Gemini adapter over plain HTTPS. The key is read from the
  environment or `.env`, sent in a header, never logged.
- **`lpub.py`** is the only place LPub3D is started: one cross-process lock, a timeout, retries, cleanup of the process
  group it started. `lpub_batch.py` renders many views per launch.
- **`palette.py`** and `src/brickmagination/data/basic_palette.toml` define "basic": the allowed parts and thirteen colours.

## The Claude Code skill

`plugin/skills/brickmagination/` is a self-contained skill, published as a plugin through `.claude-plugin/marketplace.json`
(and linked into `.claude/skills/` for work in this repository). Claude plays the model's part in `agent.py`. `skill.py` turns
the three loop tools into commands. `write_build` becomes Claude editing `build.py` and running `check`, which uses the same
guard, the same scrubbed `engine.run_build_script`, and the same report and validity rule (`buildtools.py`, shared with
`agent.py`). `view` becomes `view`: the same LPub3D renders, tiled into one PNG that Claude reads. `finish` becomes `finish`.
`new` makes the run folder and `guide` prints the brief format and the rules from `prompts.py`, without the API tool section.
The run folder layout is the same, so `instructions` and `review` work unchanged.

`scripts/sync_skill.py` copies the modules the skill needs into `scripts/brickmagination/` (none of the provider adapters or
the API loop, except `providers.py` for the Rebrickable download). It also writes `scripts/bmag.py`, whose PEP 723 header
repeats the dependencies from `pyproject.toml`. Subprocess runners start with `python -I`, so they append the package's parent
folder to `sys.path` (`engine.PATH_PRELUDE`) to find the bundled copy.

## Design rules

- The model never writes coordinates directly; the engine decides what is valid.
- Plain code measures quality where it can; the model judges the rest.
- Every stage reads and writes files in the run folder, so any stage can be rerun alone (`instructions`, `refine`,
  `python -m brickmagination.review`).
- Every model run is capped, and a capped run keeps its last valid build.
