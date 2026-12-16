"""Instructions PDF for a finished run: rebuild the model from the run's build.py and call make_instructions.

The build script is untrusted model code and BRICKAGENT_SET is per-process, so both the rebuild and the booklet run
in one scrubbed-environment subprocess (palette env only), with the run folder as working directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from .engine import NONCE_PRELUDE, NONCE_VAR, new_marker, report_from, scrubbed_env
from .palette import write_palette
from .progress import CHILD_ENV, progress, relay, seconds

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
    env[CHILD_ENV] = "1"  # make_instructions reports its stages as lines we relay (see _run_streaming)
    progress("instructions", f"making the instructions PDF in {d.name} (LPub3D renders every step; often several minutes)")
    started = time.time()
    # -I: the run folder is the cwd and holds model-written files; isolated mode keeps it (and PYTHON* variables) off sys.path
    code, stdout, stderr, timed_out = _run_streaming(
        [sys.executable, "-I", "-c", _RUNNER, str(d / "build.py"), str(d), title[:60], str(reference or "")],
        cwd=d, env=env, timeout=timeout)
    err = "\n".join(ln for ln in stderr.splitlines() if not ln.startswith("pybullet"))
    if timed_out:
        raise RuntimeError(f"instructions failed: timed out after {timeout:g}s\n" + err[-1500:])
    info, _ = report_from(stdout, marker, code)
    if isinstance(info, dict):
        (d / "instructions_result.json").write_text(json.dumps(info, indent=1))
        progress("instructions", f"done in {seconds(time.time() - started)}: {info.get('pages', '?')} pages -> {info.get('pdf')}")
        return info
    raise RuntimeError("instructions failed:\n" + err[-1500:])


def _run_streaming(cmd: list[str], *, cwd: Path, env: dict, timeout: float) -> tuple[int | None, str, str, bool]:
    """Run `cmd` like subprocess.run(capture_output=True, timeout=...), but show its progress lines as they arrive.

    Returns (exit code or None, stdout, stderr without the progress lines, timed out). On timeout the child is killed. Like
    subprocess.run, any other exit (an exception, or KeyboardInterrupt when only this process was signalled) also kills
    and reaps the child before re-raising, so it never outlives us."""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    out: list[str] = []
    err: list[str] = []

    def read_err() -> None:
        for line in proc.stderr:
            if not relay(line):
                err.append(line)

    timed_out = False
    try:
        readers = [threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True),
                   threading.Thread(target=read_err, daemon=True)]
        for t in readers:
            t.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    for t in readers:
        t.join(timeout=10)
    return (None if timed_out else proc.returncode), "".join(out), "".join(err), timed_out
