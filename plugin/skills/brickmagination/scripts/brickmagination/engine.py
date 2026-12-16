"""Thin wrapper over the BrickAgent engine: stricter validation, stats, and running a build script."""

from __future__ import annotations

import contextlib
import io
import json
import os
import secrets
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import brickagent as ba


@dataclass
class Report:
    ok: bool
    parts: int
    components: int
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        head = f"{'OK' if self.ok else 'FAILED'}: {self.parts} parts, {self.components} connected component(s)"
        return "\n".join([head, *self.issues])


def _label(i: int, p) -> str:
    x, y, z = (round(v, 3) for v in p.pos)
    return f"#{i} {p.stem} ({ba.name(p.stem)}) colour {p.color} at ({x}, {y}, {z}) LDU"


def validate(model, *, require_single_component: bool = True) -> Report:
    """Run the engine check, then also require one connected piece.

    The engine accepts loose bricks that merely stay put (side by side on the ground, or a brick resting
    on a smooth tile). Positions are LDU as in the engine's messages: 20 per stud, 8 per plate, -y is up.
    """
    flat = ba.parts(model)
    issues: list[str] = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # check() prints "N parts"
            ba.check(model)
    except ValueError as e:
        issues += str(e).splitlines()
    comps = [sorted(c) for c in ba.connections(model).components] if flat else []
    if require_single_component and len(comps) > 1:
        comps.sort(key=lambda c: (-len(c), c[0]))
        main = comps[0]
        issues.append(
            f"not one connected piece: {len(comps)} components; the largest has {len(main)} parts. "
            "Every other group below touches nothing in the main build (no stud connection); "
            "move it onto studs of the main build or remove it"
        )
        for c in comps[1:]:
            issues.append(f"stray component of {len(c)} part(s): " + "; ".join(_label(i, flat[i]) for i in c[:8])
                          + (f"; and {len(c) - 8} more" if len(c) > 8 else ""))
    return Report(not issues, len(flat), len(comps), issues)


def stats(model) -> dict:
    """Part count, bounding box and counts by part and colour. Bounding box includes studs."""
    flat = ba.parts(model)
    if not flat:
        return {"parts": 0, "size_studs": [0, 0], "height_plates": 0, "by_part": {}, "by_colour": {}}
    lo, hi = ba.measure(model)
    names = {}
    for n, code in ba.catalog.load_catalog().color_to_code.items():
        if code not in names or len(n) < len(names[code]):
            names[code] = n
    return {
        "parts": len(flat),
        "size_studs": [round((hi[0] - lo[0]) / 20, 2), round((hi[2] - lo[2]) / 20, 2)],  # x, z
        "height_plates": round((hi[1] - lo[1]) / 8, 2),
        "by_part": dict(Counter(p.stem for p in flat)),
        "by_colour": dict(Counter(names.get(p.color, str(p.color)) for p in flat)),
    }


# Environment variables a build subprocess may see when scrubbed. Everything else (credentials, DATABASE_URL, SSH_AUTH_SOCK,
# PYTHONPATH/PYTHONSTARTUP, cloud profiles, ...) is dropped. HOME and XDG_* are needed because bricknet looks for its collision
# meshes in platformdirs.user_data_dir("bricknet") unless BRICKNET_DATA says where they are.
SAFE_ENV = frozenset({"SYSTEMROOT", "SystemRoot", "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TMPDIR", "TEMP", "TMP", "TZ", "SHELL",
                      "XDG_DATA_HOME", "XDG_DATA_DIRS", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                      "DISPLAY", "BRICKNET_DATA", "BRICKNET_CATALOG", "BRICKAGENT_SET", "LPUB3D_BIN"})
SAFE_ENV_PREFIXES = ("LC_", "BRICKMAGINATION_")
# Only for the booklet subprocess, which starts LPub3D (a Qt application, possibly a custom build via LPUB3D_BIN that needs its
# libraries and display). That one process also re-runs the model's build.py before rendering, so these variables ARE visible to
# the model script there. The guard is a guard rail, not a sandbox (SECURITY.md): it does not promise that a script cannot write
# files, so do not point LD_LIBRARY_PATH at a directory the run folder can write to. DYLD_* and LD_PRELOAD (library injection)
# are never forwarded to anything.
TOOL_ENV = frozenset({"LD_LIBRARY_PATH", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY"})
TOOL_ENV_PREFIXES = ("QT_",)


def scrubbed_env(environ=None, *, for_tools: bool = False) -> dict[str, str]:
    """The allowlisted subset of `environ` (default os.environ) for running model-written code.

    for_tools=True also passes the Qt, library-path and display variables a GUI tool (LPub3D) may need."""
    environ = os.environ if environ is None else environ
    names, prefixes = set(SAFE_ENV), SAFE_ENV_PREFIXES
    if for_tools:
        names |= TOOL_ENV
        prefixes = prefixes + TOOL_ENV_PREFIXES
    out = {k: v for k, v in environ.items() if k in names or k.startswith(prefixes)}
    for k in [k for k in out if k == "LD_LIBRARY_PATH" or (k.startswith("QT_") and k.endswith("PATH"))]:
        # path lists (library and Qt plugin/import paths): empty and relative entries mean "the current directory", which
        # can be the run folder, so only absolute entries are forwarded
        keep = [d for d in out[k].split(os.pathsep) if d and os.path.isabs(d)]
        if keep:
            out[k] = os.pathsep.join(keep)
        else:
            del out[k]
    return out


NONCE_VAR = "BRICKMAGINATION_NONCE"
# The folder that holds this package. Runners start with `python -I`, which drops PYTHONPATH and the current folder from
# sys.path; an installed package is still found through site-packages, but the copy bundled inside the Claude Code skill
# (plugin/skills/brickmagination/scripts/brickmagination) is not, so runners append this folder. It is never the run folder.
PACKAGE_PARENT = str(Path(__file__).resolve().parents[1])
PATH_PRELUDE = f"import sys as _sys\nif {PACKAGE_PARENT!r} not in _sys.path: _sys.path.append({PACKAGE_PARENT!r})\n"
# Put at the top of every runner: take the nonce out of the environment before any model-written code runs.
NONCE_PRELUDE = PATH_PRELUDE + f"import os as _os; _NONCE = _os.environ.pop({NONCE_VAR!r}, '')\n"


def new_marker(mark: str) -> tuple[str, str]:
    """(nonce, full marker) for one run: `mark` plus a random per-run nonce. A runner prints the marker and then its JSON; the
    host only believes lines that start with the full marker. The nonce is removed from the child's environment before the
    script runs, but it lives in the same process as the script, so a script that escaped the guard could still read it: it
    stops a script merely printing a look-alike line, and the exit-code rule (report_from) is the backstop."""
    nonce = secrets.token_hex(16)
    return nonce, f"{mark}{nonce}:"


def report_from(stdout: str, marker: str, exit_code: int | None) -> tuple[object | None, list[str]]:
    """(the JSON payload printed after `marker`, the other output lines). The payload is None when there is no such line,
    when it is not valid JSON (never an error in the host), or when the child did not exit 0: a script that printed a good
    report and then raised has failed."""
    payload, lines = None, []
    for line in stdout.splitlines():
        if line.startswith(marker):
            try:
                payload = json.loads(line[len(marker):])
            except ValueError:
                payload = None
        else:
            lines.append(line)
    return (payload if exit_code == 0 else None), lines


_MARK = "BRICKMAGINATION_REPORT:"
_RUNNER = NONCE_PRELUDE + f"""
import json, runpy, sys
from brickmagination.engine import validate, stats
ns = runpy.run_path(sys.argv[1], run_name="build_script")
model = ns["build"]()
out = validate(model).to_dict()
out["stats"] = stats(model)
if len(sys.argv) > 2:
    from brickagent import write
    write(model, sys.argv[2])
print("{_MARK}" + _NONCE + ":" + json.dumps(out))
"""


@dataclass
class RunResult:
    exit_code: int | None  # None if the timeout hit
    stdout: str
    stderr: str
    report: dict | None  # validate() report plus "stats"; None if the script crashed before reporting
    timed_out: bool = False


def run_build_script(script_path, palette_path=None, timeout: float = 120, mpd_path=None, *, cwd=None,
                     scrub_env: bool = True, check_script: bool | None = None) -> RunResult:
    """Run a script defining build() -> Assembly in a subprocess restricted to the palette.

    BRICKAGENT_SET is read once per process, hence the subprocess. Parts outside the palette fail at
    add() (the traceback is in stderr); colours outside it or over stock show up in report["issues"].

    Scripts are treated as untrusted (model-written) by default. The static check in brickmagination.guard runs first
    (check_script defaults to scrub_env); a rejected script is not run, and the reason is returned in `stderr` with `report`
    None, which the build loop hands to the model as an ordinary failure. If the check itself cannot start,
    guard.GuardUnavailable is raised instead: that is a harness fault, not a script failure, and callers must not feed it to
    the model. The subprocess gets only the allowlisted environment
    (see SAFE_ENV) and runs in isolated mode (-I), so a stray module in `cwd` cannot shadow the standard library. This is a
    guard rail, not a sandbox (see SECURITY.md). Trusted callers (hand-written samples, tests) opt out with scrub_env=False,
    and callers that check the script themselves pass check_script=False.
    """
    if scrub_env if check_script is None else check_script:
        from .guard import check_file

        problem = check_file(script_path)
        if problem:
            return RunResult(2, "", problem, None)
    env = scrubbed_env() if scrub_env else dict(os.environ)
    nonce, marker = new_marker(_MARK)
    env[NONCE_VAR] = nonce
    if palette_path:
        env["BRICKAGENT_SET"] = str(Path(palette_path).resolve())
    else:
        env.pop("BRICKAGENT_SET", None)
    cmd = [sys.executable, "-I", "-c", _RUNNER, str(Path(script_path).resolve())]
    if mpd_path:
        cmd.append(str(Path(mpd_path).resolve()))
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return RunResult(None, out, err, None, True)
    report, lines = report_from(p.stdout, marker, p.returncode)
    return RunResult(p.returncode, "\n".join(lines), p.stderr, report)
