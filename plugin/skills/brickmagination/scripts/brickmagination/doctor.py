"""`brickmagination doctor`: check the setup without calling any API or spending anything.

Prints one line per check and, for each failure, the fix. The API key is only ever reported as present or absent.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from . import lpub
from .providers import KEY_URL, PROVIDERS, ProviderError, load_var


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def check_python() -> Check:
    v = sys.version_info
    ok = v >= (3, 12)
    return Check("Python", ok, f"{v.major}.{v.minor}.{v.micro}",
                 "brickmagination needs Python 3.12 or newer. With uv: `uv python install 3.12`, then `uv sync`.")


def check_brickagent() -> Check:
    try:
        import brickagent  # noqa: F401
    except Exception as e:  # ImportError, or a pybullet build problem
        return Check("brickagent", False, f"import failed: {type(e).__name__}",
                     "Run `uv sync`. On macOS, if pybullet fails to compile: `CFLAGS=\"-Dfdopen=fdopen\" uv sync`.")
    return Check("brickagent", True, "imports")


def check_script_check() -> Check:
    """Can the static script check (guard) build its module tables? Without it no model-written script is run."""
    from . import guard

    try:
        t = guard._tables()
    except guard.GuardUnavailable as e:
        return Check("Script check", False, str(e), "Reinstall the package and its dependencies (`uv sync`); the detail above "
                     "is the interpreter's own error.")
    return Check("Script check", True, f"module tables built ({len(t.allowed)} modules allowed)")


def check_meshes() -> Check:
    fix = "Download them once (about 1 GB): `uv run python -m bricknet fetch-meshes`. Set BRICKNET_DATA to use another folder."
    try:
        from bricknet.collision import data_dir

        root = data_dir() / "cvx"
        n = sum(1 for p in root.glob("*.cvx.obj")) if root.is_dir() else 0
    except Exception as e:
        return Check("BrickNet meshes", False, f"could not look: {type(e).__name__}", fix)
    return Check("BrickNet meshes", n > 0, f"{n:,} collider files in {root}" if n else f"none found in {root}", fix)


def check_lpub3d() -> Check:
    path = lpub.lpub3d_bin()
    ok = lpub.available()
    return Check("LPub3D", ok, path if ok else f"not found at {path}",
                 "Install LPub3D from https://sourceforge.net/projects/lpub3d/ (macOS: put LPub3D.app in /Applications), or set the "
                 "environment variable LPUB3D_BIN to the LPub3D executable. Needed for renders and the instructions PDF.")


KEY_VARS = tuple(dict.fromkeys(v for p in PROVIDERS.values() for v in (p.key_env, p.base_url_env) if v
                               and (v.endswith("_API_KEY") or v == "OPENAI_COMPATIBLE_BASE_URL")))  # from the provider registry


def _present(var: str) -> str:
    """"environment", ".env" or "" for one setting. Only whether it is set is ever looked at, never printed."""
    if os.environ.get(var):
        return "environment"
    try:
        return ".env" if load_var(var) else ""
    except ProviderError:  # an unreadable or non-UTF-8 .env: nothing usable from it
        return ""


def check_key() -> Check:
    """Which provider settings are present (yes/no only). Passes if at least one API key is; Gemini is the tested default."""
    found = {v: _present(v) for v in KEY_VARS}
    detail = "; ".join(f"{v}: {'yes (' + src + ')' if src else 'no'}" for v, src in found.items())
    if not found["GEMINI_API_KEY"]:
        detail = "no Gemini key (the tested default). " + detail
    ok = any(found[v] for v in KEY_VARS if v.endswith("_API_KEY"))
    return Check("API keys", ok, detail,
                 "Copy .env.example to .env and set GEMINI_API_KEY=... (or export it). Get a key at "
                 f"{KEY_URL}; gemini-4-neon needs a paid (billing-enabled) key. ANTHROPIC_API_KEY, OPENAI_API_KEY, "
                 "FIREWORKS_API_KEY and, for your own OpenAI-compatible server, OPENAI_COMPATIBLE_BASE_URL (with an optional "
                 "OPENAI_COMPATIBLE_API_KEY) are optional, for other providers (see docs/models.md).")


def check_personal_palette() -> Check:
    """Optional: is there a palette made from your own sets? Always passes; says yes/no, rows and pieces."""
    import json

    from .inventory import KEY_VAR
    from .palette import DEFAULT_PERSONAL

    key = f"{KEY_VAR}: {'yes' if _present(KEY_VAR) else 'no'}"
    if not DEFAULT_PERSONAL.is_file():
        return Check("Personal palette (optional)", True,
                     f"no: {DEFAULT_PERSONAL} not found; {key}. Make one with `bmag inventory --sets <set numbers>`")
    try:
        data = json.loads(DEFAULT_PERSONAL.read_text())
        rows = sum(len(c) for c in data.values())
        pieces = sum(n or 0 for c in data.values() for n in c.values())
    except (OSError, ValueError, AttributeError):
        return Check("Personal palette (optional)", False, f"{DEFAULT_PERSONAL} exists but is not a valid palette file",
                     "Make it again with `bmag inventory --sets <set numbers>`.")
    return Check("Personal palette (optional)", True, f"yes: {DEFAULT_PERSONAL}, {rows} rows, {pieces} pieces; {key}")


CHECKS = (check_python, check_brickagent, check_script_check, check_meshes, check_lpub3d, check_key, check_personal_palette)


def run_doctor(out=None, skip_keys: bool = False) -> int:
    """skip_keys: for the Claude Code skill, which calls no model API, so a missing key is not a failure."""
    out = out or sys.stdout
    results = [c() for c in CHECKS if not (skip_keys and c is check_key)]
    for r in results:
        print(f"[{'ok' if r.ok else 'FAIL'}] {r.name}: {r.detail}", file=out)
        if not r.ok:
            print(f"       fix: {r.fix}", file=out)
    bad = [r for r in results if not r.ok]
    print("\nAll checks passed. No API call was made." if not bad else
          f"\n{len(bad)} check(s) failed. Fix them in the order shown. No API call was made.", file=out)
    return 1 if bad else 0
