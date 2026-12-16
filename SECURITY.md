# Security

## The important one: brickmagination runs Python written by a language model

`brickmagination build`, `run`, `refine`, `run-modules` and `instructions` ask a Gemini model to write a Python script, and then
**execute that script on your computer**. The model's output depends on your prompt and on any reference image, and it can
be steered by text inside an image or prompt (prompt injection). Treat every generated script as untrusted code.

### What happens today

- The script runs in a separate Python process (`engine.run_build_script`), started with the run folder as its working
  directory, under a timeout (120 s per script by default; 3,600 s for the booklet). On timeout that process is killed.
- Before it starts, a static check (`src/brickmagination/guard.py`) parses the script and refuses to run it if it imports
  anything outside `brickagent`, `brickmagination.kit`, `math`, `itertools`, `functools`, `random`, `dataclasses`, `typing`,
  `collections`; uses names such as `open`, `exec`, `eval`, `compile`, `__import__`, `getattr`, `os`, `sys`, `subprocess`,
  `socket`, `pathlib`, `shutil`; uses brickagent's own file writers (`write`, `view`, `export`) or the helpers that evaluate
  string annotations (`get_type_hints`, `ForwardRef`, `singledispatch`); or touches dunder or underscore-private attributes.
  Every part of a dotted import and every alias is checked. Star imports are refused, as is reaching another module through
  an allowed one (`typing.operator`, `dataclasses.sys`) and the frame and globals attributes of generators (`gi_frame`, `f_builtins`). The reason goes back to the model as an
  ordinary tool result, so it can fix the script, and the script is not run.
- Scripts are untrusted by default: the static check and the environment scrub are on unless a trusted caller passes
  `scrub_env=False` to `run_build_script`. The process gets only an allowlist of your environment (`PATH`, `HOME`, `LANG`,
  `LC_*`, `TMPDIR`, `XDG_*`, the `BRICKNET_*` and `BRICKAGENT_SET` settings and `LPUB3D_BIN`), and Python runs in isolated
  mode (`-I`), so `PYTHONPATH` is ignored and files in the run folder cannot shadow standard modules. The Gemini key is
  therefore not visible to scripts.
- The key is held in memory, sent only in an HTTP header to the provider you chose, and never written to run folders, transcripts or logs.
  Error text is scrubbed of the key before it is shortened or shown. Redirects are never followed, so a header cannot be re-sent
  elsewhere. A provider base URL (`*_BASE_URL`) is read only from the environment or the same `.env` file as its key, and must be
  https (plain http only for localhost, 127.0.0.1 or ::1). The OpenAI key is never sent to an OpenAI-compatible endpoint, which
  has its own `OPENAI_COMPATIBLE_*` variables. Redirects are not followed for Rebrickable either, so its key is never forwarded. A build script's report is believed only if the child exited 0 and the line carries a per-run random nonce that is removed from the child's environment before the script runs (a script that escaped the guard shares the process, so this is a rail, not a sandbox). If the script check itself cannot start (its module tables could not be built),
  the run stops with a message instead of asking the model to rewrite a script that was never judged.

### What this does NOT protect against

**The static check is a guard rail, not a sandbox.** It stops common accidents and obvious mischief. It does not stop a
determined or lucky script: Python is too dynamic to police by reading the source, and the allowed modules expose other
modules and objects as attributes. We block the ones we know of; we cannot promise there are no others. Also:

- The process runs as you. It can read and write any file you can, use the network, and start other programs, unless the
  static check stops the code that tries.
- `HOME` and `PATH` stay visible, so a script that got past the static check can still find files under your home directory.
- Nothing limits memory, CPU or disk use, only wall-clock time. The timeout kills the script's own process, not anything it
  started.
- The same applies to `uv run` of anything you did not write. LPub3D is a separate program that opens files brickmagination
  generates; brickmagination does not sandbox it.

### What to do

- For prompts or images you do not trust, **run brickmagination in a container or a VM** with no mounted secrets, no access to
  your home folder, and only the network access it needs (Google's API). A throwaway VM or a Docker container with a
  mounted run folder is enough.
- Keep your API key in a project-scoped key with a spending limit, so a leaked key costs little. Revoke it if in doubt.
- Do not run scripts from a run folder you got from someone else (`brickmagination instructions <folder>` runs its `build.py`;
  it is checked first, with the same limits as above).
- Read `runs/<run>/build.py` before sharing a run folder, and never share `.env`.

### The Claude Code skill

With the skill (`plugin/skills/brickmagination/`), Claude Code writes the build script instead of an API model. The skill's
`check`, `finish`, `review` and `instructions` commands run it with the same static check, scrubbed environment and timeout as
above. Claude Code can also run commands itself, under the permission mode you choose there. Prompt injection through an
untrusted prompt or reference image is still possible, so the advice below applies unchanged.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting (the repository's Security tab, "Report a
vulnerability"). Include the brickmagination version, what you did, and what happened. This is a hobby project: expect a reply
within about a week, not a service-level agreement.

## Supported versions

Only the latest release on `main`.
