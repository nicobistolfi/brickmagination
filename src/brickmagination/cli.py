"""brickmagination command line: build and compare."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .agent import run_build, slugify
from .progress import progress
from .providers import safe_model


DEFAULT_MODELS = ("gemini-4-hydrogen", "gemini-4-neon")
DEFAULT_MODEL = "gemini-4-neon"


def _row(r: dict) -> str:
    c = r.get("est_cost_usd")
    return (f"| {r['model']} | {'yes' if r['valid'] else 'no'} | {r['parts']} | {r['turns']} | {r['input_tokens']:,} | "
            f"{r['output_tokens']:,} | {'$%.2f' % c if c is not None else '-'} | {r['seconds']:.0f} | {r['stop_reason']}"
            f"{' (' + ' '.join(r['error'].split())[:70].replace('|', '/') + ')' if r.get('error') else ''} |")


def write_comparison(folder: Path, prompt: str, results: list[dict]) -> None:
    lines = [f"# Comparison: {prompt}", "", "| model | valid | parts | turns | tokens in | tokens out | est. cost | seconds | stop reason |",
             "|---|---|---|---|---|---|---|---|---|", *map(_row, results), ""]
    try:
        from PIL import Image, ImageDraw

        shots = [(r["model"], folder / r["_dir"] / "final_home.png") for r in results]
        shots = [(m, p) for m, p in shots if p.exists()]
        if shots:
            ims = []
            for m, p in shots:
                im = Image.open(p).convert("RGB")
                im.thumbnail((600, 600))
                ImageDraw.Draw(im).text((8, 6), m, fill=(0, 0, 0))
                ims.append(im)
            sheet = Image.new("RGB", (600 * len(ims), 600), "white")
            for i, im in enumerate(ims):
                sheet.paste(im, (600 * i, 0))
            sheet.save(folder / "contact_sheet.png")
            lines.append("![final home renders](contact_sheet.png)")
    except ImportError:
        lines.append("(Pillow not installed: no contact sheet)")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n")


def add_instructions(r: dict, out: Path) -> dict:
    """After a valid build, make the PDF in the run folder and record it in result.json."""
    from .booklet import make_booklet

    d = Path(r["run_dir"])
    if not r["valid"]:
        r["instructions_error"] = "build is not valid, no instructions made"
    else:
        try:
            t = time.time()
            info = make_booklet(d)
            r["instructions"] = {"pdf": info["pdf"], "pages": info["pages"], "steps": info["steps"],
                                 "seconds": round(time.time() - t, 1)}
        except Exception as e:  # keep the build result even if the booklet fails
            r["instructions_error"] = str(e)[:1500]
    (d / "result.json").write_text(json.dumps(r, indent=1, default=str))
    return r


def main(argv: list[str] | None = None) -> int:
    from .guard import GuardUnavailable
    from .providers import ApiKeyError

    try:
        return _main(argv)
    except (ApiKeyError, GuardUnavailable) as e:  # missing or rejected key, or a broken script check: a short message, no traceback
        print(f"brickmagination: {e}", file=sys.stderr)
        return 2


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="brickmagination")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("prompt_pos", nargs="?", default="", metavar="PROMPT")
        p.add_argument("--prompt", default="")
        p.add_argument("--image")
        p.add_argument("--max-parts", type=int, default=None, help="part cap (default: brief target_parts + ~15%%)")
        p.add_argument("--stock", type=int, default=None, help="cap every part/colour at N")
        p.add_argument("--palette", default=None, metavar="FILE|mine", help="use only the bricks in this palette.json (made by `bmag inventory`); `mine` means inventory/palette.json. --stock still caps each part and colour")
        p.add_argument("--out", default="runs")
        p.add_argument("--max-turns", type=int, default=25)
        p.add_argument("--max-output-tokens", type=int, default=250_000, help="total per run, thinking included")
        p.add_argument("--max-call-tokens", type=int, default=None,
                       help="output tokens (thinking included) per model call (default: 32768, 16384 for OpenAI; "
                            "clamped to the model's limit where known: Gemini 4 65536, Claude 5 128000)")
        p.add_argument("--reasoning", choices=("low", "medium", "high"), default="medium",
                       help="how much the model thinks: Gemini thinkingLevel, Claude output_config.effort, OpenAI "
                            "reasoning_effort (not sent to openai-compatible servers); default %(default)s")
        p.add_argument("--wall-clock", type=float, default=1800, help="seconds per run")
        p.add_argument("--max-cost", type=float, default=3.0, help="USD per model run (estimate; Gemini 4 input counted at 1.25x)")
        p.add_argument("--max-total-tokens", type=int, default=1_000_000,
                       help="token cap per run, used instead of --max-cost for models with no known price")
        p.add_argument("--max-renders", "--max-views", dest="max_renders", type=int, default=20, help="view() render calls per run")
        if name in ("build", "run"):
            p.add_argument("--model", default=DEFAULT_MODEL, help="provider:model, e.g. anthropic:claude-opus-5-5, or a bare gemini-*/claude-*/gpt-* name "
                                                           "(default: %(default)s, needs a paid Gemini key; see docs/models.md)")
        else:
            p.add_argument("--models", default=",".join(DEFAULT_MODELS),
                           help="comma-separated (default: %(default)s; carbon and argon only when named)")
    from .inventory import add_arguments as add_inventory_arguments

    add_inventory_arguments(sub.add_parser("inventory", help="make a palette.json from the sets you own (Rebrickable or a local file)"))
    sub.add_parser("doctor", help="check Python, brickagent, BrickNet meshes, LPub3D and the API key (no API call, no cost)")
    ip = sub.add_parser("instructions", help="make the instructions PDF from an existing run folder (no model call)")
    ip.add_argument("path", help="run folder, or its build.py / model.mpd")
    ip.add_argument("--title")
    ip.add_argument("--image", help="reference image for the cover (default: the run's reference.*)")
    rp = sub.add_parser("refine", help="review rounds on a finished run folder: model revises, kept only if scores improve")
    rp.add_argument("run_dir")
    rp.add_argument("--model", help="default: the run's own model (result.json)")
    rp.add_argument("--rounds", type=int, default=2)
    rp.add_argument("--round-cost", type=float, default=1.0)
    rp.add_argument("--budget", type=float, default=2.0)
    rp.add_argument("--max-parts", type=int, default=None)
    rp.add_argument("--palette", default=None, metavar="FILE|mine",
                    help="replace the run's palette with this palette.json (default: the one the run used)")
    mp = sub.add_parser("run-modules", help="build by components: plan modules, build each, join, then the instructions PDF")
    mp.add_argument("prompt_pos", nargs="?", default="", metavar="PROMPT")
    mp.add_argument("--prompt", default="")
    mp.add_argument("--model", default="gemini-4-hydrogen")
    mp.add_argument("--max-parts", type=int, default=150, help="part cap for the whole model")
    mp.add_argument("--max-cost", type=float, default=5.0, help="one USD cap for the whole run (estimate; Gemini 4 input counted at 1.25x)")
    mp.add_argument("--max-turns", type=int, default=14, help="model turns per module")
    mp.add_argument("--stock", type=int, default=None)
    mp.add_argument("--palette", default=None, metavar="FILE|mine", help="use only the bricks in this palette.json (made by `bmag inventory`); `mine` means inventory/palette.json. --stock still caps each part and colour")
    mp.add_argument("--out", default="runs")
    mp.add_argument("--no-instructions", action="store_true", help="skip the PDF")
    from .progress import ENV_VAR, LEVELS, set_level

    for p in sub.choices.values():
        p.add_argument("--log-level", choices=LEVELS, default=None,
                       help=f"progress lines on stderr: quiet, warning, info (default) or debug; or set {ENV_VAR}")
    a = ap.parse_args(argv)
    set_level(a.log_level)
    if getattr(a, "palette", None):  # fail before any model call
        from .palette import palette_for

        try:
            palette_for(None, a.palette)
        except (OSError, ValueError, KeyError) as e:
            ap.error(f"--palette: {e}")
    if a.cmd == "doctor":
        from .doctor import run_doctor

        return run_doctor()
    if a.cmd == "inventory":
        from .inventory import run_inventory

        return run_inventory(a)
    if a.cmd == "run-modules":
        from .modules import run_modules

        a.prompt = a.prompt or a.prompt_pos
        if not a.prompt:
            ap.error("give a prompt")
        r = run_modules(a.prompt, a.model, max_parts=a.max_parts, max_cost=a.max_cost, out=a.out, stock=a.stock, palette=a.palette,
                        max_turns=a.max_turns)
        if not a.no_instructions:
            r = add_instructions(r, Path(a.out))
        print(json.dumps(r, indent=1, default=str))
        return 0 if r["valid"] else 1
    if a.cmd == "refine":
        from .refine import refine

        d = Path(a.run_dir)
        model = a.model or json.loads((d / "result.json").read_text())["model"]
        r = refine(d, model, rounds=a.rounds, round_cost=a.round_cost, budget=a.budget, max_parts=a.max_parts, palette=a.palette)
        print(json.dumps(r, indent=1, default=str))
        return 0
    if a.cmd == "instructions":
        from .booklet import make_booklet

        info = make_booklet(a.path, a.title, a.image)
        print(json.dumps(info, indent=1))
        return 0
    a.prompt = a.prompt or a.prompt_pos
    if not (a.prompt or a.image):
        ap.error("give --prompt and/or --image")
    kw = dict(image=a.image, max_parts=a.max_parts, stock=a.stock, palette=a.palette, max_turns=a.max_turns,
              max_output_tokens=a.max_output_tokens, wall_clock=a.wall_clock,
              max_cost=a.max_cost, max_total_tokens=a.max_total_tokens, max_renders=a.max_renders,
              call_tokens=a.max_call_tokens, reasoning=a.reasoning)
    if a.cmd in ("build", "run"):
        r = run_build(a.prompt, a.model, out=a.out, **kw)
        if a.cmd == "run":
            r = add_instructions(r, Path(a.out))
        print(json.dumps(r, indent=1, default=str))
        return 0 if r["valid"] else 1
    folder = Path(a.out) / f"{datetime.now():%Y%m%d-%H%M%S}-compare-{slugify(a.prompt or 'image')}"
    results = []
    for model in [m.strip() for m in a.models.split(",") if m.strip()]:
        d = folder / safe_model(model)
        r = run_build(a.prompt, model, run_dir=d, **kw)
        r["_dir"] = safe_model(model)
        results.append(r)
        progress("compare", _row(r))
    write_comparison(folder, a.prompt, results)
    print(folder / "comparison.md")
    return 0
