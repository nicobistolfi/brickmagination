"""The Claude Code skill's commands: every step of a build except the designing, with no model API and no API key.

The API build loop (agent.py) gives a model three tools: write_build, view and finish. In the skill the agent running it is the
designer, so those tools become commands it runs itself. This module is copied, with the rest of the package it needs, into
plugin/skills/brickmagination/scripts/ by scripts/sync_skill.py, and run there as `uv run scripts/bmag.py COMMAND`:

    doctor                 check Python, brickagent, the script check, the BrickNet meshes and LPub3D (no key needed)
    fetch-meshes           download the BrickNet collision meshes once (about 1 GB)
    guide                  print the brief format and the build rules (the same text the API models get)
    new PROMPT [--image FILE] [--palette FILE|mine] [--stock N]   a run folder with palette.json and palette.txt
    check RUN [--max-parts N]   snapshot build.py as build_NN.py, script check + engine, model_NN.mpd, report JSON
    view RUN [ANGLES ...]  LPub3D renders of the latest checked model, tiled into one PNG whose path is printed
    finish RUN             accepted only if build.py checks valid: model.mpd, final_home.png, result.json
    instructions RUN       the instructions PDF
    review RUN             measured scores (symmetry, depth, proportions, holes, strays)
    inventory ...          a palette from the sets you own (Rebrickable key, or a local file)

Every script still goes through guard.py and runs in the scrubbed subprocess of engine.run_build_script, exactly as in the
API loop: the agent's script is treated as untrusted, the same as a model's.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .buildtools import ANGLES, cap_from_brief, is_valid, render, sheet, slugify
from .engine import run_build_script
from .palette import palette_for, pieces_available, summary, write_palette_data

STATE = "skill_state.json"  # version counter, last report and last valid version; lives in the run folder
DRIVER = "claude-code-skill"  # recorded as the "model" in result.json


def _state(d: Path) -> dict:
    p = d / STATE
    return json.loads(p.read_text()) if p.exists() else {"version": 0, "views": 0, "best": None, "last": None,
                                                         "started": time.time()}


def _save(d: Path, st: dict) -> None:
    (d / STATE).write_text(json.dumps(st, indent=1))


def _run_dir(path: str | Path) -> Path:
    d = Path(path)
    d = d if d.is_dir() else d.parent
    if not (d / "palette.json").exists():
        raise FileNotFoundError(f"{d} is not a run folder (no palette.json); make one with the `new` command")
    return d


def part_cap(d: Path, max_parts: int | None = None) -> int:
    """The cap given, else the brief's target_parts plus ~15%, never above the pieces a personal palette holds."""
    pdata = json.loads((d / "palette.json").read_text())
    avail = pieces_available(pdata)
    if max_parts:
        return min(max_parts, avail) if avail is not None else max_parts
    brief = json.loads((d / "brief.json").read_text()) if (d / "brief.json").exists() else None
    return cap_from_brief(brief, limit=avail)


def new_run(prompt: str, *, image: str | None = None, palette: str | None = None, stock: int | None = None,
            out: str | Path = "runs") -> dict:
    """Make the run folder: prompt.txt, reference.*, palette.json (what the engine enforces) and palette.txt (what to read)."""
    d = Path(out) / f"{datetime.now():%Y%m%d-%H%M%S}-{slugify(prompt or 'image')}-skill"
    d.mkdir(parents=True, exist_ok=True)
    (d / "prompt.txt").write_text(prompt or "")
    ref = None
    if image:
        ref = d / f"reference{Path(image).suffix}"
        shutil.copy(image, ref)
    pdata = palette_for(stock, palette)
    write_palette_data(d / "palette.json", pdata)
    text = summary(pdata)
    (d / "palette.txt").write_text(text + "\n")
    _save(d, _state(d))
    return {"run_dir": str(d), "palette_txt": str(d / "palette.txt"), "reference": str(ref) if ref else None,
            "pieces_available": pieces_available(pdata), "palette": text}


def check(run: str | Path, max_parts: int | None = None, timeout: float = 120) -> dict:
    """The write_build tool without the model: snapshot build.py, run it under the palette, report like the API loop does."""
    d = _run_dir(run)
    src = d / "build.py"
    if not src.exists():
        raise FileNotFoundError(f"no build.py in {d}: write the script first")
    st = _state(d)
    st["version"] += 1
    n = st["version"]
    code = src.read_text()
    script = d / f"build_{n:02d}.py"
    script.write_text(code)
    mpd = d / f"model_{n:02d}.mpd"
    cap = part_cap(d, max_parts)
    res = run_build_script(script, d / "palette.json", timeout=timeout, mpd_path=mpd, cwd=d, scrub_env=True)
    if res.report is None:
        err = "\n".join(ln for ln in res.stderr.splitlines() if not ln.startswith("pybullet build time"))
        tail = f"script timed out after {timeout:g}s" if res.timed_out else err.strip()[-1800:]
        out = {"version": n, "ok": False, "error": "the script did not run to completion",
               "traceback_tail": tail or f"script exited with code {res.exit_code} and produced no report"}
        rep = None
    else:
        rep = res.report
        out = {"version": n, "ok": is_valid(rep, cap), "engine_ok": rep["ok"], "parts": rep["parts"], "part_cap": cap,
               "components": rep["components"], "issues": rep["issues"][:12]}
        if len(rep["issues"]) > 12:
            out["issues_omitted"] = len(rep["issues"]) - 12
        if rep["parts"] > cap:
            out["issues"].append(f"over the part cap: {rep['parts']} parts, cap is {cap}")
        out["stats"] = rep["stats"]
    (d / f"report_{n:02d}.json").write_text(json.dumps(out, indent=1))
    st["last"] = {"version": n, "valid": out["ok"], "mpd": mpd.name if mpd.exists() else None, "cap": cap,
                  "parts": rep["parts"] if rep else 0, "components": rep["components"] if rep else 0,
                  "issues": rep["issues"][:5] if rep else [out["traceback_tail"][-300:]]}
    if out["ok"]:
        st["best"] = st["last"]
    _save(d, st)
    return out


def view(run: str | Path, angles: list[str] | None = None) -> dict:
    """The view tool without the model: render the latest checked model (valid or not), up to four angles, as one PNG."""
    d = _run_dir(run)
    st = _state(d)
    last = st.get("last")
    if not last or not last.get("mpd"):
        raise RuntimeError("no model to render yet: run `bmag check` on a build.py that produces one")
    wanted = [a for a in dict.fromkeys(angles or ["home"]) if a in ANGLES][:4] or ["home"]
    st["views"] = st.get("views", 0) + 1
    done, errors = [], []
    for a in wanted:
        png = d / "renders" / f"v{last['version']:02d}_{a}.png"
        try:
            render(d / last["mpd"], png, a)
            done.append((a, png))
        except RuntimeError as e:
            errors.append(f"{a}: {e}")
    _save(d, st)
    if not done:
        raise RuntimeError("render failed: " + "; ".join(errors))
    out_png = d / "renders" / f"v{last['version']:02d}_sheet{st['views']:02d}.png"
    out_png.write_bytes(sheet(done))
    return {"sheet": str(out_png), "version": last["version"], "valid": last["valid"],
            "angles": [a for a, _ in done], "failed": errors}


def finish(run: str | Path, max_parts: int | None = None) -> dict:
    """The finish tool without the model: re-check build.py and, only if it is valid, write the final files."""
    d = _run_dir(run)
    out = check(d, max_parts)
    if not out["ok"]:
        return {"accepted": False, "reason": "build.py is not valid; fix it and check again", "report": out}
    st = _state(d)
    n = st["version"]
    shutil.copy(d / f"model_{n:02d}.mpd", d / "model.mpd")
    try:
        render(d / "model.mpd", d / "final_home.png", "home")
    except RuntimeError:
        pass
    result = {
        "model": DRIVER, "prompt": (d / "prompt.txt").read_text() if (d / "prompt.txt").exists() else "",
        "run_dir": str(d), "valid": True, "parts": out["parts"], "components": out["components"], "versions": n,
        "kept_version": n, "views": st.get("views", 0), "part_cap": out["part_cap"],
        "seconds": round(time.time() - st.get("started", time.time()), 1), "stop_reason": "finished",
        "final_home_render": "final_home.png" if (d / "final_home.png").exists() else None,
    }
    (d / "result.json").write_text(json.dumps(result, indent=1))
    return {"accepted": True, **result}


def guide() -> str:
    """The rules the API models get, minus the API tool descriptions: the brief format, then engine, grid and design rules."""
    from .prompts import BRIEF_SYSTEM, BUILD_SYSTEM

    rules = BUILD_SYSTEM[BUILD_SYSTEM.index("# Engine rules"):]
    return ("# Brief (write it as RUN/brief.json)\n" + BRIEF_SYSTEM.split("\n", 1)[1] + "\n\n"
            "# Build script (write it as RUN/build.py, then run `check`)\n" + rules)


def fetch_meshes() -> int:
    return subprocess.call([sys.executable, "-m", "bricknet", "fetch-meshes"])


def main(argv: list[str] | None = None, prog: str = "bmag.py") -> int:
    ap = argparse.ArgumentParser(prog=prog, description="Brickmagination skill commands (no model API, no key).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check the setup")
    sub.add_parser("fetch-meshes", help="download the BrickNet collision meshes (about 1 GB, once)")
    sub.add_parser("guide", help="print the brief format and the build rules")
    p = sub.add_parser("new", help="make a run folder")
    p.add_argument("prompt", nargs="?", default="")
    p.add_argument("--image")
    p.add_argument("--stock", type=int, default=None, help="cap every part/colour at N")
    p.add_argument("--palette", default=None, metavar="FILE|mine", help="use only the bricks in this palette.json; "
                   "`mine` means inventory/palette.json made by the inventory command")
    p.add_argument("--out", default="runs")
    for name in ("check", "finish"):
        p = sub.add_parser(name)
        p.add_argument("run_dir")
        p.add_argument("--max-parts", type=int, default=None, help="part cap (default: brief.json target_parts + ~15%%)")
    p = sub.add_parser("view", help="render the latest checked model")
    p.add_argument("run_dir")
    p.add_argument("angles", nargs="*", help="home, front, back, left, right, top (at most 4; default home)")
    p = sub.add_parser("instructions", help="make the instructions PDF from a finished run")
    p.add_argument("run_dir")
    p.add_argument("--title")
    p = sub.add_parser("review", help="measured review of a build; no model call")
    p.add_argument("run_dir")
    from .inventory import add_arguments

    add_arguments(sub.add_parser("inventory", help="make a palette.json from the sets you own"))
    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        from .doctor import run_doctor

        return run_doctor(skip_keys=True)
    if a.cmd == "fetch-meshes":
        return fetch_meshes()
    if a.cmd == "guide":
        print(guide())
        return 0
    if a.cmd == "inventory":
        from .inventory import run_inventory

        return run_inventory(a)
    from .guard import GuardUnavailable

    try:
        if a.cmd == "new":
            if not (a.prompt or a.image):
                ap.error("give a prompt and/or --image")
            r, ok = new_run(a.prompt, image=a.image, palette=a.palette, stock=a.stock, out=a.out), True
        elif a.cmd == "check":
            r = check(a.run_dir, a.max_parts)
            ok = r["ok"]
        elif a.cmd == "view":
            r, ok = view(a.run_dir, a.angles), True
        elif a.cmd == "finish":
            r = finish(a.run_dir, a.max_parts)
            ok = r["accepted"]
        elif a.cmd == "instructions":
            from .booklet import make_booklet

            r, ok = make_booklet(_run_dir(a.run_dir), a.title), True
        else:
            from .review import review

            rv = review(_run_dir(a.run_dir), cap=part_cap(_run_dir(a.run_dir)))
            r, ok = rv.to_dict(), True
    except (FileNotFoundError, RuntimeError, ValueError, KeyError, GuardUnavailable) as e:
        print(f"{prog}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
