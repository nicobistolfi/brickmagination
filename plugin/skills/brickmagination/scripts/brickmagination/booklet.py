"""Instructions PDF for a finished run: rebuild the model from the run's build.py and call make_instructions.

The build script is untrusted model code and BRICKAGENT_SET is per-process, so both the rebuild and the booklet run
in one scrubbed-environment subprocess (palette env only), with the run folder as working directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .engine import NONCE_PRELUDE, NONCE_VAR, new_marker, report_from, scrubbed_env
from .palette import write_palette

_MARK = "BRICKMAGINATION_BOOKLET:"
_RUNNER = NONCE_PRELUDE + f"""
import json, runpy, sys
from pathlib import Path
import brickagent
from brickmagination.instructions import make_instructions
script, out, title, ref = sys.argv[1:5]
model = runpy.run_path(script, run_name="build_script")["build"]()
brickagent.check(model)
info = make_instructions(model, out, title, ref or None)
print("{_MARK}" + _NONCE + ":" + json.dumps({{k: str(v) if isinstance(v, Path) else v for k, v in info.items()}}))
"""


def resolve_run(path: str | Path) -> Path:
    """A run folder, or a build.py / model.mpd inside one, -> the run folder."""
    p = Path(path).resolve()
    d = p if p.is_dir() else p.parent
    if not (d / "build.py").exists():
        raise FileNotFoundError(f"no build.py in {d}: instructions need the build script, not just an .mpd")
    return d


def make_booklet(run: str | Path, title: str | None = None, reference: str | Path | None = None,
                 timeout: float = 3600) -> dict:
    d = resolve_run(run)
    if not (d / "palette.json").exists():
        write_palette(d / "palette.json")
    if title is None:
        brief = d / "brief.json"
        title = (json.loads(brief.read_text()).get("subject") if brief.exists() else None) or \
            ((d / "prompt.txt").read_text().strip() if (d / "prompt.txt").exists() else "") or "Model"
    if reference is None:
        refs = sorted(d.glob("reference.*"))
        reference = refs[0] if refs else None
    from .guard import check_file

    problem = check_file(d / "build.py")  # model-written script: same static check as before any other run
    if problem:
        raise RuntimeError("instructions not made: " + problem)
    # this one process re-runs the model's build.py and then starts LPub3D, so it gets the minimal environment plus the Qt/display
    # variables LPub3D needs, which the model script can therefore see (never DYLD_*/LD_PRELOAD); see engine.TOOL_ENV
    env = scrubbed_env(for_tools=True)
    env["BRICKAGENT_SET"] = str(d / "palette.json")
    nonce, marker = new_marker(_MARK)
    env[NONCE_VAR] = nonce
    # -I: the run folder is the cwd and holds model-written files; isolated mode keeps it (and PYTHON* variables) off sys.path
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER, str(d / "build.py"), str(d), title[:60], str(reference or "")],
                           cwd=d, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as e:
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        raise RuntimeError(f"instructions failed: timed out after {timeout:g}s\n" + err[-1500:]) from e
    info, _ = report_from(p.stdout, marker, p.returncode)
    if isinstance(info, dict):
        (d / "instructions_result.json").write_text(json.dumps(info, indent=1))
        return info
    err = "\n".join(ln for ln in p.stderr.splitlines() if not ln.startswith("pybullet"))
    raise RuntimeError("instructions failed:\n" + err[-1500:])
