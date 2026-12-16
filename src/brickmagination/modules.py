"""Build by components: plan 3-6 modules, build each with agent.Run, join them as sub-assemblies, check the whole.

Flow: plan (one model call, validated in code, one re-ask) -> per-module budget -> each module built on its own by
agent.Run (own brief, part cap, cost cap) -> join script that places every module as a sub-assembly at its offset ->
engine check of the whole, with up to 3 model turns to fix offsets or patch a module -> run folder outputs.

Modules connect only VERTICALLY (one module's bottom face rests on another's top studs); side-by-side modules share
no studs. The plan is rejected unless every module above the ground rests on a module below it.

Frame: every module is built in its own frame with its lowest corner at stud cell (0, 0), bottom at level 0. The join
translates it by its offset (x studs, z studs, level plates), so no snapping is needed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

from . import agent
from .agent import Run, finalize, is_valid, slugify
from .brief import parse_json
from .engine import NONCE_PRELUDE, NONCE_VAR, new_marker, report_from, run_build_script, scrubbed_env
from .guard import GuardUnavailable
from .palette import palette_for, pieces_available, summary, write_palette_data
from .progress import progress, warning
from .providers import Provider, ProviderError, cap_mult, estimate_cost, make_provider, safe_model

RESERVE_FRACTION = 0.20   # held back for joining
HARD_WEIGHT = 1.5
MIN_CONTACT_CELLS = 4     # a module must rest on the one below over at least this many studs
JOIN_TURNS = 3
MIN_MODULES, MAX_MODULES = 3, 6

# --------------------------------------------------------------------------------------------------------- prompts
PLAN_SYSTEM = """You are a LEGO designer splitting a model into 3 to 6 MODULES that will be built separately and then
stacked together. Reply with ONE JSON object and nothing else:
{"subject": str,
 "modules": [{"name": short_snake_case_name, "description": str (shape, colours, details: enough to build it alone),
              "target_parts": int, "hard": bool (curves, overhangs, windows, arches: the difficult modules),
              "bbox": {"w": studs along x, "d": studs along z, "h": height in plates (1 brick = 3 plates; studs not counted)},
              "offset": {"x": stud cell, "z": stud cell, "level": plate level of the module's bottom, ground = 0},
              "attaches": [{"to": other module name, "face": "top" | "bottom"}]}]}
Rules, all checked by code:
- Modules join ONLY by stacking: module B rests on module A when B's bottom level equals A's top level (A.level + A.h)
  and their footprints overlap by at least 4 studs. Side-by-side modules do NOT connect. Every module with level > 0
  must rest on some module below it; at least one module sits at level 0. Use the ground-level module as a base (a hull,
  a courtyard slab) and put the rest on it. "attaches": face "top" means the named module rests on this one; face
  "bottom" means this one rests on the named module. Declare each contact from both sides.
- Boxes must not overlap in 3D (they may touch). Offsets are the box's lowest-x, lowest-z, lowest-level corner; the
  whole model's lowest corner must be 0, 0, 0.
- A module that something rests on must end in a studded top layer (no tiles) where the other module sits.
- Sum of target_parts at most the part cap given; aim for the requested size. Use only the palette colours named.
- Keep each module a simple blocky solid (a bounding box it fills reasonably), 12 to 60 parts."""

JOIN_SYSTEM = """You fix the joining of separately built LEGO modules into one model. Each module was built on its own,
valid, in its own frame (lowest corner at stud cell 0,0, bottom at level 0) and is placed at an offset: x and z in
studs, level in plates (1 brick = 3 plates). The whole is checked by an engine: no overlapping parts, everything
connected through studs in one piece, stable under gravity, within the part cap. Modules connect only vertically (one
module's bottom layer rests on the studs of the one below).
Tools: set_offsets(offsets: {module: [x, z, level], ...}) moves modules (give only those that change);
patch_module(name, code): replaces that module's whole build script (must define build() -> Assembly placed from cell
0,0 level 0 with the brickmagination.kit.put helper, valid on its own). Each tool returns the new check of the whole. Prefer
the smallest change: usually an offset (a level off by a few plates) fixes a collision or a gap."""

JOIN_TOOLS = [
    {"name": "set_offsets", "description": "Change module offsets, re-run the join and return the check of the whole.",
     "parameters": {"type": "object", "properties": {"offsets": {"type": "object", "description":
                    "module name -> [x, z, level]; only modules that change"}}, "required": ["offsets"]}},
    {"name": "patch_module", "description": "Replace one module's build script (full code), check it alone, re-run the join.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "code": {"type": "string"}},
                    "required": ["name", "code"]}},
]


# --------------------------------------------------------------------------------------------------------- the plan
class PlanError(RuntimeError):
    pass


def _int(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    return None


def _box(m: dict) -> tuple[int, int, int, int, int, int]:
    """(x0, x1, z0, z1, y0, y1) half-open in studs / plates."""
    o, b = m["offset"], m["bbox"]
    return o["x"], o["x"] + b["w"], o["z"], o["z"] + b["d"], o["level"], o["level"] + b["h"]


def contact(a: dict, b: dict) -> dict | None:
    """If module b rests on module a (b's bottom at a's top, footprints overlap), the overlap in WORLD cells."""
    ax0, ax1, az0, az1, _, ay1 = _box(a)
    bx0, bx1, bz0, bz1, by0, _ = _box(b)
    if by0 != ay1:
        return None
    x0, x1, z0, z1 = max(ax0, bx0), min(ax1, bx1), max(az0, bz0), min(az1, bz1)
    if x1 <= x0 or z1 <= z0:
        return None
    return {"x0": x0, "x1": x1, "z0": z0, "z1": z1, "cells": (x1 - x0) * (z1 - z0)}


def validate_plan(plan: dict, max_parts: int) -> tuple[dict | None, list[str]]:
    """Check the plan in code. Returns (normalised plan, errors); the plan is None when it cannot be used at all.

    Normalisation: slug names, int fields, offsets shifted so the lowest corner is (0, 0, 0), and each module gets
    `contacts`: the derived contact rectangles in the module's own frame, which are what its builder is told.
    """
    errs: list[str] = []
    if not isinstance(plan, dict) or not isinstance(plan.get("modules"), list):
        return None, ["the reply must be a JSON object with a \"modules\" list"]
    raw = plan["modules"]
    if not MIN_MODULES <= len(raw) <= MAX_MODULES:
        errs.append(f"need {MIN_MODULES} to {MAX_MODULES} modules, got {len(raw)}")
    mods, seen = [], set()
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            errs.append(f"module {i} is not an object")
            continue
        name = slugify(str(r.get("name", "")), 24).replace("-", "_")
        tag = name or f"#{i}"
        if not name:
            errs.append(f"module {i} has no name")
            continue
        if name in seen:
            errs.append(f"duplicate module name {name!r}")
            continue
        seen.add(name)
        bb, off = r.get("bbox") or {}, r.get("offset") or {}
        vals = {"w": _int(bb.get("w")), "d": _int(bb.get("d")), "h": _int(bb.get("h"))}
        ov = {"x": _int(off.get("x")), "z": _int(off.get("z")), "level": _int(off.get("level"))}
        tp = _int(r.get("target_parts"))
        bad = False
        if any(v is None or v < 1 for v in vals.values()):
            errs.append(f"{tag}: bbox w, d, h must be positive integers (got {bb})")
            bad = True
        if any(v is None or v < 0 for v in ov.values()):
            errs.append(f"{tag}: offset x, z, level must be integers >= 0 (got {off})")
            bad = True
        if tp is None or tp < 4:
            errs.append(f"{tag}: target_parts must be an integer >= 4")
            bad = True
        if bad:
            continue
        mods.append({"name": name, "description": str(r.get("description", "")).strip(), "target_parts": tp,
                     "hard": bool(r.get("hard", False)), "bbox": vals, "offset": ov,
                     "declared_attaches": [a for a in (r.get("attaches") or []) if isinstance(a, dict)]})
    if len(mods) != len(raw):
        return None, errs
    if sum(m["target_parts"] for m in mods) > max_parts:
        errs.append(f"target_parts add up to {sum(m['target_parts'] for m in mods)}, over the part cap of {max_parts}")
    # shift so the whole starts at the origin
    for k in ("x", "z", "level"):
        lo = min(m["offset"][k] for m in mods)
        for m in mods:
            m["offset"][k] -= lo
    by = {m["name"]: m for m in mods}
    for a, b in combinations(mods, 2):
        ax0, ax1, az0, az1, ay0, ay1 = _box(a)
        bx0, bx1, bz0, bz1, by0, by1 = _box(b)
        if ax0 < bx1 and bx0 < ax1 and az0 < bz1 and bz0 < az1 and ay0 < by1 and by0 < ay1:
            errs.append(f"{a['name']} and {b['name']} overlap in space: {a['name']} {_box(a)}, {b['name']} {_box(b)} "
                        "(boxes are x0,x1,z0,z1,level0,level1; they may touch but not overlap)")
    # contacts: derived, in each module's own frame
    for m in mods:
        m["contacts"] = []
    for a in mods:
        for b in mods:
            if a is b:
                continue
            c = contact(a, b)  # b rests on a
            if not c:
                continue
            for me, other, face in ((a, b, "top"), (b, a, "bottom")):
                o = me["offset"]
                me["contacts"].append({"to": other["name"], "face": face, "cells": c["cells"],
                                       "x": [c["x0"] - o["x"], c["x1"] - o["x"] - 1],
                                       "z": [c["z0"] - o["z"], c["z1"] - o["z"] - 1]})
    for m in mods:
        for d in m["declared_attaches"]:
            to, face = slugify(str(d.get("to", "")), 24).replace("-", "_"), d.get("face")
            if to not in by:
                errs.append(f"{m['name']}: attaches to unknown module {d.get('to')!r}")
            elif face not in ("top", "bottom"):
                errs.append(f"{m['name']}: attach face must be \"top\" or \"bottom\" (got {face!r})")
            elif not any(c["to"] == to and c["face"] == face and c["cells"] >= MIN_CONTACT_CELLS for c in m["contacts"]):
                errs.append(f"{m['name']}: declares {face} attach to {to} but they do not touch that way (a module "
                            f"rests on another only if its bottom level equals the other's top level and the footprints "
                            f"overlap by at least {MIN_CONTACT_CELLS} studs)")
    # support: ground modules, and everything else resting on something below it
    for m in mods:
        below = [c for c in m["contacts"] if c["face"] == "bottom" and c["cells"] >= MIN_CONTACT_CELLS]
        if m["offset"]["level"] > 0 and not below:
            errs.append(f"{m['name']} floats at level {m['offset']['level']}: nothing below it overlaps its footprint by "
                        f">= {MIN_CONTACT_CELLS} studs with its top at exactly that level")
    if mods and not any(m["offset"]["level"] == 0 for m in mods):
        errs.append("no module sits at level 0")
    # one connected whole through contacts
    if mods:
        adj = {m["name"]: {c["to"] for c in m["contacts"] if c["cells"] >= MIN_CONTACT_CELLS} for m in mods}
        todo, got = [mods[0]["name"]], {mods[0]["name"]}
        while todo:
            for n in adj[todo.pop()] - got:
                got.add(n)
                todo.append(n)
        if len(got) != len(mods):
            errs.append("modules are not all joined: unreachable through stacking contacts: "
                        + ", ".join(sorted(set(adj) - got)))
    return {"subject": str(plan.get("subject") or "model"), "modules": mods}, errs


def make_plan(provider: Provider, prompt: str, palette_text: str, max_parts: int, *, deadline: float | None = None
              ) -> tuple[dict, int, int, list[str]]:
    """One plan call, validated; one re-ask with the errors. Returns (plan, input tokens, output tokens, first errors)."""
    text = (f"Subject / request: {prompt}\n\nPart cap: {max_parts} parts in total.\n\n"
            f"Palette (use only these colours and parts):\n{palette_text}")
    msgs: list[dict] = [{"role": "user", "text": text, "images": []}]
    tin = tout = 0
    first_errs: list[str] = []
    for attempt in (1, 2):
        turn = provider.complete(PLAN_SYSTEM, msgs, max_output_tokens=24576, json_output=True, deadline=deadline)
        tin, tout = tin + turn.input_tokens, tout + turn.output_tokens
        plan, errs = validate_plan(parse_json(turn.text), max_parts)
        if attempt == 1:
            first_errs = errs
        if not errs:
            return plan, tin, tout, first_errs
        if attempt == 2:
            raise PlanError("plan invalid after one re-ask: " + "; ".join(errs[:6]))
        msgs += [{"role": "assistant", "turn": turn},
                 {"role": "user", "images": [], "text": "The plan failed these checks. Reply with the corrected full "
                  "JSON object only.\n- " + "\n- ".join(errs)}]
    raise AssertionError("unreachable")


# -------------------------------------------------------------------------------------------------------- budgeting
def weights(modules: list[dict]) -> list[float]:
    return [m["target_parts"] * (HARD_WEIGHT if m.get("hard") else 1.0) for m in modules]


def shares(modules: list[dict], pool: float) -> list[float]:
    """Each module's initial share of `pool`, proportional to target parts, hard modules weighted 1.5x."""
    w = weights(modules)
    return [pool * x / sum(w) for x in w]


def module_cap(pool_left: float, w: list[float], i: int) -> float:
    """What module i may spend now: the pool as it stands, split by weight over the modules not yet built. Money
    returned by earlier modules therefore flows to later ones."""
    return max(0.0, pool_left) * w[i] / sum(w[i:])


def part_caps(modules: list[dict], max_parts: int, headroom: float = 1.15) -> list[int]:
    caps = [max(m["target_parts"] + 2, round(m["target_parts"] * headroom)) for m in modules]
    if sum(caps) > max_parts:
        f = max_parts / sum(caps)
        caps = [max(m["target_parts"], int(c * f)) for m, c in zip(modules, caps)]
    return caps


# ----------------------------------------------------------------------------------------------------- module build
_BOUNDS_MARK = "BRICKMAGINATION_BOUNDS:"
_BOUNDS_RUNNER = NONCE_PRELUDE + f"""
import json, runpy, sys
from brickagent import measure
m = runpy.run_path(sys.argv[1], run_name="build_script")["build"]()
lo, hi = measure(m)
print("{_BOUNDS_MARK}" + _NONCE + ":" + json.dumps([list(lo), list(hi)]))
"""


def module_bounds(build_py: Path, palette: Path, timeout: float = 120) -> dict | None:
    """Actual extent of a module build: x and z in studs, level range in plates (top includes the 0.5-plate studs)."""
    env = scrubbed_env()  # the same allowlisted environment (and -I) as run_build_script: this runs the model's script too
    env["BRICKAGENT_SET"] = str(palette.resolve())
    nonce, marker = new_marker(_BOUNDS_MARK)
    env[NONCE_VAR] = nonce
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _BOUNDS_RUNNER, str(build_py.resolve())], env=env, cwd=build_py.parent,
                           capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    got, _ = report_from(p.stdout, marker, p.returncode)
    if isinstance(got, list) and len(got) == 2:
        lo, hi = got
        return {"x": [round(lo[0] / 20, 2), round(hi[0] / 20, 2)], "z": [round(lo[2] / 20, 2), round(hi[2] / 20, 2)],
                "level": [round(-hi[1] / 8, 2), round(-lo[1] / 8, 2)]}
    return None
    for line in p.stdout.splitlines():
        if line.startswith(_BOUNDS_MARK):
            lo, hi = json.loads(line[len(_BOUNDS_MARK):])
            return {"x": [round(lo[0] / 20, 2), round(hi[0] / 20, 2)], "z": [round(lo[2] / 20, 2), round(hi[2] / 20, 2)],
                    "level": [round(-hi[1] / 8, 2), round(-lo[1] / 8, 2)]}
    return None


def bbox_problems(mod: dict, bounds: dict | None) -> list[str]:
    if not bounds:
        return []
    b, out, eps = mod["bbox"], [], 0.01
    for ax, lim in (("x", b["w"]), ("z", b["d"])):
        lo, hi = bounds[ax]
        if lo < -eps or hi > lim + eps:
            out.append(f"{ax} extent {lo}..{hi} studs is outside the box 0..{lim}")
    lo, hi = bounds["level"]
    if lo < -eps or hi > b["h"] + 0.5 + eps:
        out.append(f"height {lo}..{hi} plates (studs included) is outside the box 0..{b['h']} (+0.5 for studs)")
    return out


def _cells(c: dict) -> str:
    return f"x {c['x'][0]}..{c['x'][1]}, z {c['z'][0]}..{c['z'][1]}"


def module_prompt(plan: dict, mod: dict, cap: int) -> str:
    b = mod["bbox"]
    lines = [f"Build ONE MODULE of a larger model ({plan['subject']}). The other modules are built separately and then "
             "stacked with yours, so follow the box and the contact rules exactly.",
             f"Module '{mod['name']}': {mod['description']}",
             f"Bounding box (hard limit): {b['w']} studs along x, {b['d']} studs along z, {b['h']} plates tall (studs on "
             f"top not counted). Put your lowest corner exactly on stud cell x=0, z=0 with the bottom at level 0, so "
             f"you occupy cells x 0..{b['w'] - 1}, z 0..{b['d'] - 1}, levels 0..{b['h']}. Nothing outside this box.",
             f"Aim for about {mod['target_parts']} parts, at most {cap}. The module must be valid and ONE connected piece "
             "on its own (it is tested alone, at level 0)."]
    for c in mod["contacts"]:
        if c["cells"] < MIN_CONTACT_CELLS:
            continue
        if c["face"] == "top":
            lines.append(f"TOP attachment: module '{c['to']}' will rest on yours over cells {_cells(c)}. There your top "
                         f"layer must be studded parts (bricks or plates, NO tiles or slopes) whose top is exactly at "
                         f"level {b['h']}, with nothing taller.")
        else:
            lines.append(f"BOTTOM attachment: your module will rest on module '{c['to']}' over cells {_cells(c)}. There "
                         "your lowest layer (level 0) must be solid parts covering those cells so their undersides sit "
                         "flat on the studs below.")
    lines.append("Do not add anything to look at other modules; you only build this one.")
    return "\n".join(lines)


def module_brief(plan: dict, mod: dict, cap: int) -> dict:
    b = mod["bbox"]
    notes = mod["description"] + " Attachments: " + "; ".join(
        f"{c['face']} with {c['to']} at {_cells(c)}" for c in mod["contacts"] if c["cells"] >= MIN_CONTACT_CELLS)
    return {"subject": f"{plan['subject']}: {mod['name']}", "size_studs": {"width": b["w"], "depth": b["d"]},
            "height_plates": b["h"], "symmetry": "none", "target_parts": mod["target_parts"], "part_cap": cap,
            "views": {}, "notes": notes}


def _extend_message(limits: str, mod: dict, script: str | None, problems: list[str], cap: int) -> str:
    have = ("The current version is valid but has problems:\n- " + "\n- ".join(problems) + f"\n\nCURRENT build.py:\n```python\n{script}\n```"
            if script else "There is no valid build yet.")
    return (f"CONTINUE building module '{mod['name']}'. The first attempt ran out of budget or left problems.\n\n"
            + module_prompt({"subject": "the model"}, mod, cap) + f"\n\n{have}\n\nBudget for this continuation: "
            f"{limits}. Fix the problems with the smallest change that works, make it valid, and call finish. "
            "If this ends on a limit, your last valid build is kept.")


def _bounds_of(d: Path) -> dict | None:
    return module_bounds(d / "build.py", d / "palette.json") if (d / "build.py").exists() else None


def build_module(plan: dict, mod: dict, provider: Provider, model: str, mdir: Path, *, cap_parts: int, cost_cap: float,
                 reserve_draw: float, max_turns: int, wall_clock: float, max_renders: int, stock: int | None,
                 max_total_tokens: int, enforce_bbox: bool, palette: dict | None = None) -> dict:
    """Build one module in mdir with agent.Run. If it exhausts its cost cap, or is invalid or outside its box, it may
    run one continuation of at most `reserve_draw` dollars from the reserve (in mdir/extend/). Returns its record."""
    mdir.mkdir(parents=True, exist_ok=True)
    palette = palette if palette is not None else palette_for(stock)
    write_palette_data(mdir / "palette.json", palette)
    prompt = module_prompt(plan, mod, cap_parts)
    brief = module_brief(plan, mod, cap_parts)
    (mdir / "prompt.txt").write_text(prompt)
    (mdir / "brief.json").write_text(json.dumps(brief, indent=1))
    t0 = time.time()
    rec: dict = {"name": mod["name"], "target_parts": mod["target_parts"], "part_cap": cap_parts, "cost_cap_usd": round(cost_cap, 4)}

    def attempt(d: Path, cap_usd: float, first: str | None) -> tuple[dict, Run]:
        d.mkdir(parents=True, exist_ok=True)
        for f in ("palette.json", "brief.json", "prompt.txt"):
            if d != mdir:
                shutil.copy(mdir / f, d / f)
        started = time.time()
        run = Run(provider, prompt, d, max_parts=cap_parts, stock=stock, palette=palette, max_turns=max_turns, wall_clock=wall_clock,
                  max_cost=cap_usd, max_total_tokens=max_total_tokens, max_renders=max_renders, model=model)
        stop, error = "error", ""
        try:
            stop = run.run(brief, first_message=first)
        except ProviderError as e:
            error = str(e)[:1500]
        except KeyboardInterrupt:
            stop = "interrupted"
        finally:
            run.transcript.close()
        return finalize(d, run, brief, stop, started, model, error), run

    res, run = attempt(mdir, cost_cap, None)
    cost, tin, tout, turns = run.spent() or 0.0, run.tin, run.tout, run.turns
    bounds = _bounds_of(mdir) if res["valid"] else None
    problems = bbox_problems(mod, bounds) if enforce_bbox else []
    rec.update({"first_attempt": {"valid": res["valid"], "stop_reason": res["stop_reason"], "parts": res["parts"],
                                  "cost_usd": round(cost, 4), "turns": turns, "bbox_problems": problems}})
    exhausted = res["stop_reason"] in ("max_cost", "max_total_tokens")
    rec["reserve_draw_usd"] = 0.0
    if (exhausted or not res["valid"] or problems) and reserve_draw >= 0.05:
        script = (mdir / "build.py").read_text() if res["valid"] and (mdir / "build.py").exists() else None
        ed = mdir / "extend"
        limits = f"{max_turns} turns, cost cap ${reserve_draw:.2f} (estimated), {cap_parts} parts, {max_renders} renders"
        first = _extend_message(limits, mod, script, problems or
                                ([f"the first attempt stopped on {res['stop_reason']}"] if exhausted else
                                 ["it is not valid:\n" + "\n".join(res["final_issues"])]), cap_parts)
        eres, erun = attempt(ed, reserve_draw, first)
        ecost = erun.spent() or 0.0
        cost, tin, tout, turns = cost + ecost, tin + erun.tin, tout + erun.tout, turns + erun.turns
        ebounds = _bounds_of(ed) if eres["valid"] else None
        eprob = bbox_problems(mod, ebounds) if enforce_bbox else []
        take = eres["valid"] and not eprob and (not res["valid"] or exhausted or bool(problems))
        rec["reserve_draw_usd"] = round(reserve_draw, 4)
        rec["extension"] = {"valid": eres["valid"], "stop_reason": eres["stop_reason"], "parts": eres["parts"],
                            "cost_usd": round(ecost, 4), "turns": erun.turns, "bbox_problems": eprob, "taken": take}
        if take:
            for f in ("build.py", "model.mpd", "final_home.png"):
                if (ed / f).exists():
                    shutil.copy(ed / f, mdir / f)
            res, bounds, problems = eres, ebounds, eprob
    rec.update({"valid": res["valid"], "parts": res["parts"], "stop_reason": res["stop_reason"], "turns": turns,
                "cost_usd": round(cost, 4), "input_tokens": tin, "output_tokens": tout,
                "seconds": round(time.time() - t0, 1), "bounds": bounds, "bbox_problems": problems,
                "run_dir": str(mdir)})
    if res.get("error"):
        rec["error"] = res["error"]
    (mdir / "module_result.json").write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------------------------------------------------- join
_JOIN_TEMPLATE = '''"""Whole model: every module is a sub-assembly placed at its offset. Generated by brickmagination.modules."""
import runpy
from pathlib import Path
from brickagent import Assembly, move

HERE = Path(__file__).resolve().parent
# module -> (x studs, z studs, level plates)
PLACE = {place}


def _module(name):
    return runpy.run_path(str(HERE / "modules" / name / "build.py"), run_name="module_" + name)["build"]()


def build():
    whole = Assembly("whole")
    for name, (x, z, level) in PLACE.items():
        wrap = Assembly(name)
        wrap.add(_module(name))
        whole.add(wrap, pose=move(x * 20, -level * 8, z * 20))
    return whole
'''


def join_script(placements: dict[str, tuple[int, int, int]]) -> str:
    body = "{\n" + "".join(f"    {n!r}: ({x}, {z}, {lv}),\n" for n, (x, z, lv) in placements.items()) + "}"
    return _JOIN_TEMPLATE.replace("{place}", body)


def check_join(run_dir: Path, placements: dict, max_parts: int, timeout: float = 300) -> dict:
    """Write build.py for the whole, run the engine check; returns {valid, report, stderr_tail}."""
    (run_dir / "build.py").write_text(join_script(placements))
    res = run_build_script(run_dir / "build.py", run_dir / "palette.json", timeout=timeout, mpd_path=run_dir / "model.mpd",
                           cwd=run_dir, scrub_env=True)
    if res.report is None:
        err = "\n".join(ln for ln in res.stderr.splitlines() if not ln.startswith("pybullet"))
        return {"valid": False, "report": None, "error": ("timed out" if res.timed_out else err.strip()[-1500:]) or "no report"}
    return {"valid": is_valid(res.report, max_parts), "report": res.report}


def _join_text(j: dict, max_parts: int) -> str:
    if j["report"] is None:
        return json.dumps({"ok": False, "error": j["error"]})
    r = j["report"]
    out = {"ok": j["valid"], "parts": r["parts"], "part_cap": max_parts, "components": r["components"],
           "issues": [i[:400] for i in r["issues"][:12]]}
    if r["parts"] > max_parts:
        out["issues"].append(f"over the part cap: {r['parts']} parts, cap is {max_parts}")
    return json.dumps(out)


def _join_message(plan: dict, placements: dict, recs: dict, j: dict, run_dir: Path, max_parts: int) -> str:
    rows = []
    for m in plan["modules"]:
        n = m["name"]
        b = recs[n].get("bounds")
        rows.append(f"- {n}: box {m['bbox']} offset (x,z,level)={tuple(placements[n])}; built extent {b}; "
                    f"{recs[n]['parts']} parts; resting on/under: "
                    + ", ".join(f"{c['face']} {c['to']}" for c in m["contacts"] if c["cells"] >= MIN_CONTACT_CELLS))
    scripts = "\n\n".join(f"--- module {m['name']} build.py ---\n{(run_dir / 'modules' / m['name'] / 'build.py').read_text()}"
                          for m in plan["modules"])
    return (f"Join of '{plan['subject']}' is NOT valid. Part cap {max_parts}.\nModules:\n" + "\n".join(rows)
            + f"\n\nEngine check of the whole:\n{_join_text(j, max_parts)}\n\nModule scripts:\n{scripts}\n\n"
            f"You have {JOIN_TURNS} turns. Fix it with set_offsets or patch_module.")


def join(plan: dict, recs: dict, run_dir: Path, provider: Provider, model: str, max_parts: int, budget: float, *,
         deadline: float | None = None) -> dict:
    """Assemble, check, and (if invalid) let the model fix offsets or patch a module, max JOIN_TURNS turns, within
    `budget` dollars. Returns the join record; run_dir/build.py and model.mpd hold the last state."""
    placements = {m["name"]: (m["offset"]["x"], m["offset"]["z"], m["offset"]["level"]) for m in plan["modules"]}
    j = check_join(run_dir, placements, max_parts)
    out: dict = {"first_time_valid": j["valid"], "turns": 0, "cost_usd": 0.0, "actions": [], "input_tokens": 0,
                 "output_tokens": 0, "initial_issues": (j["report"] or {}).get("issues", [j.get("error", "")])[:8]}
    if not j["valid"]:
        msgs: list[dict] = [{"role": "user", "images": [], "text": _join_message(plan, placements, recs, j, run_dir, max_parts)}]
        spent = 0.0
        for n in range(1, JOIN_TURNS + 1):
            if spent >= budget:
                out["stopped"] = "reserve used up"
                break
            turn = provider.complete(JOIN_SYSTEM, msgs, JOIN_TOOLS, max_output_tokens=32768, deadline=deadline)
            out["turns"] = n
            out["input_tokens"] += turn.input_tokens
            out["output_tokens"] += turn.output_tokens
            spent = estimate_cost(model, out["input_tokens"], out["output_tokens"], cap_mult(model)) or 0.0
            msgs.append({"role": "assistant", "turn": turn})
            results = []
            for c in turn.calls:
                if c.error:  # the arguments never parsed: tell the model, do not run the tool with empty arguments
                    results.append((c, f"{c.name} NOT RUN: {c.error}", []))
                    continue
                try:
                    if c.name == "set_offsets":
                        offsets = c.args.get("offsets") or {}
                        new, err = dict(placements), "" if isinstance(offsets, dict) else "`offsets` must be an object of module -> [x, z, level]"
                        offsets = offsets if isinstance(offsets, dict) else {}
                        for k, v in offsets.items():
                            vals = [_int(t) for t in v] if isinstance(v, (list, tuple)) and len(v) == 3 else None
                            if k not in placements or not vals or any(t is None or t < 0 for t in vals):
                                err = f"bad offset for {k!r}: need an existing module and [x, z, level] integers >= 0"
                                break
                            new[k] = tuple(vals)
                        if err:
                            results.append((c, err, []))
                            continue
                        placements = new
                        out["actions"].append({"turn": n, "set_offsets": {k: list(v) for k, v in placements.items()}})
                    elif c.name == "patch_module":
                        if not (isinstance(c.args.get("name"), str) and isinstance(c.args.get("code"), str)):
                            results.append((c, "patch_module NOT RUN: `name` and `code` must be strings", []))
                            continue
                        msg = _patch_module(plan, recs, run_dir, str(c.args["name"]), c.args["code"], max_parts)
                        out["actions"].append({"turn": n, "patch_module": c.args.get("name"), "accepted": msg is None})
                        if msg:
                            results.append((c, msg, []))
                            continue
                    else:
                        results.append((c, f"unknown tool {c.name!r}; use set_offsets or patch_module", []))
                        continue
                    j = check_join(run_dir, placements, max_parts)
                    results.append((c, _join_text(j, max_parts), []))
                except (GuardUnavailable, ProviderError):
                    raise
                except Exception as e:  # safety net: odd arguments are a tool error, not a dead run
                    results.append((c, f"{c.name} failed with an internal error ({type(e).__name__}: {str(e)[:300]})", []))
            if not turn.calls:
                msgs.append({"role": "user", "images": [], "text": "Use set_offsets or patch_module."})
            else:
                msgs.append({"role": "tool", "results": results})
            if j["valid"]:
                break
        out["cost_usd"] = round(spent, 4)
    out.update({"valid": j["valid"], "placements": {k: list(v) for k, v in placements.items()},
                "parts": (j["report"] or {}).get("parts", 0), "components": (j["report"] or {}).get("components", 0),
                "final_issues": (j["report"] or {}).get("issues", [j.get("error", "")])[:8]})
    return out


def _patch_module(plan: dict, recs: dict, run_dir: Path, name: str, code: str, max_parts: int) -> str | None:
    """Check a replacement module script alone; install it if valid. Returns an error message, or None if accepted."""
    if name not in recs:
        return f"unknown module {name!r}"
    mdir = run_dir / "modules" / name
    n = len(list(mdir.glob("build_patch_*.py"))) + 1
    script = mdir / f"build_patch_{n:02d}.py"
    script.write_text(code)
    res = run_build_script(script, mdir / "palette.json", timeout=120, mpd_path=mdir / f"model_patch_{n:02d}.mpd",
                           cwd=mdir, scrub_env=True)
    if res.report is None:
        return "the patched module did not run: " + (res.stderr.strip()[-800:] or "no report")
    if not is_valid(res.report, max_parts):
        return "the patched module is not valid on its own:\n" + "\n".join(res.report["issues"][:8])
    shutil.copy(script, mdir / "build.py")
    shutil.copy(mdir / f"model_patch_{n:02d}.mpd", mdir / "model.mpd")
    recs[name]["parts"] = res.report["parts"]
    recs[name]["bounds"] = module_bounds(mdir / "build.py", mdir / "palette.json")
    return None


# -------------------------------------------------------------------------------------------------------- the run
def run_modules(prompt: str, model: str, *, max_parts: int = 150, max_cost: float = 5.0, out: str | Path = "runs",
                provider: Provider | None = None, run_dir: Path | None = None, stock: int | None = None,
                palette: str | Path | None = None, max_turns: int = 14, wall_clock: float = 900, max_renders: int = 8, max_total_tokens: int = 600_000,
                enforce_bbox: bool = True) -> dict:
    """Plan, build each module, join, check. Writes plan.json, modules/<name>/, build.py, model.mpd, final_home.png and
    result.json into the run folder and returns the result dict."""
    started = time.time()
    if estimate_cost(model, 0, 0) is None:
        raise ProviderError(f"no known price for {model!r}: modules need a cost cap, so only priced models are allowed")
    if run_dir is None:
        run_dir = Path(out) / f"{datetime.now():%Y%m%d-%H%M%S}-modules-{slugify(prompt)}-{safe_model(model)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt)
    pdata = palette_for(stock, palette)
    write_palette_data(run_dir / "palette.json", pdata)
    if (avail := pieces_available(pdata)) is not None and max_parts > avail:
        warning(model, f"part cap {max_parts} lowered to the {avail} pieces the palette holds")
        max_parts = avail
    provider = provider or make_provider(model)
    result: dict = {"model": model, "prompt": prompt, "run_dir": str(run_dir), "mode": "by-components", "valid": False,
                    "max_parts": max_parts, "max_cost_usd": max_cost, "stop_reason": "error", "modules": [],
                    "pool_movements": []}
    tin = tout = 0

    def spent_basis(i: int, o: int) -> float:
        return estimate_cost(model, i, o, cap_mult(model)) or 0.0

    def totals() -> None:
        cost = spent_basis(tin, tout)
        result.update({"input_tokens": tin, "output_tokens": tout, "est_cost_capped_basis_usd": round(cost, 4),
                       "est_cost_usd": estimate_cost(model, tin, tout), "seconds": round(time.time() - started, 1)})
        result["turns"] = sum(m.get("turns", 0) for m in result["modules"]) + result.get("join", {}).get("turns", 0)

    def save() -> dict:
        totals()
        (run_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
        return result

    progress(model, f"modules: part cap {max_parts}, cost cap ${max_cost:.2f}")
    try:
        plan, pi, po, first_errs = make_plan(provider, prompt, summary(pdata), max_parts,
                                             deadline=started + wall_clock)
    except PlanError as e:
        result.update({"stop_reason": "plan_invalid", "error": str(e)})
        return save()
    except ProviderError as e:
        result.update({"stop_reason": "error", "error": str(e)[:1500]})
        return save()
    tin, tout = tin + pi, tout + po
    plan_cost = spent_basis(pi, po)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    (run_dir / "brief.json").write_text(json.dumps({"subject": plan["subject"]}, indent=1))
    result["plan"] = {"subject": plan["subject"], "modules": len(plan["modules"]), "cost_usd": round(plan_cost, 4),
                      "reasked": bool(first_errs), "first_errors": first_errs[:6]}

    mods = plan["modules"]
    reserve0 = RESERVE_FRACTION * max_cost
    pool0 = max(0.0, max_cost - reserve0 - plan_cost)
    w, init = weights(mods), shares(mods, pool0)
    caps = part_caps(mods, max_parts)
    pool, reserve = pool0, reserve0
    join_hold = 0.4 * reserve0  # reserve kept for joining: modules may draw only what is above this
    result["budget"] = {"total": max_cost, "plan": round(plan_cost, 4), "reserve": round(reserve0, 4),
                        "pool": round(pool0, 4), "shares": {m["name"]: round(s, 4) for m, s in zip(mods, init)}}
    recs: dict[str, dict] = {}
    for i, m in enumerate(mods):
        cap_usd = module_cap(pool, w, i)
        draw = min(0.5 * init[i], max(0.0, reserve - join_hold))
        if cap_usd < 0.05:
            result["stop_reason"] = "budget_exhausted"
            result["error"] = f"no budget left for module {m['name']}"
            return save()
        progress("modules", f"{m['name']} ({i + 1}/{len(mods)}): cap ${cap_usd:.2f}, parts <= {caps[i]}")
        rec = build_module(plan, m, provider, model, run_dir / "modules" / m["name"], cap_parts=caps[i], cost_cap=cap_usd,
                           reserve_draw=draw, max_turns=max_turns, wall_clock=wall_clock, max_renders=max_renders,
                           stock=stock, max_total_tokens=max_total_tokens, enforce_bbox=enforce_bbox, palette=pdata)
        recs[m["name"]] = rec
        result["modules"].append(rec)
        tin, tout = tin + rec["input_tokens"], tout + rec["output_tokens"]
        base = rec["first_attempt"]["cost_usd"]
        used_reserve = rec["reserve_draw_usd"] > 0
        ext_cost = rec.get("extension", {}).get("cost_usd", 0.0)
        pool_before = pool
        pool = max(0.0, pool - base)
        mv = {"module": m["name"], "share": round(init[i], 4), "cap": round(cap_usd, 4), "spent": round(base, 4),
              "returned_to_pool": round(max(0.0, cap_usd - base), 4), "pool_before": round(pool_before, 4),
              "pool_after": round(pool, 4)}
        if used_reserve:
            reserve -= min(ext_cost, reserve)
            mv.update({"reserve_draw_allowed": round(rec["reserve_draw_usd"], 4), "reserve_spent": round(ext_cost, 4),
                       "reserve_after": round(reserve, 4)})
        result["pool_movements"].append(mv)
        progress("modules", f"{m['name']}: valid={rec['valid']} parts={rec['parts']} turns={rec['turns']} "
                            f"${rec['cost_usd']:.2f} {rec['seconds']}s")
        save()
        if not rec["valid"]:
            result.update({"stop_reason": "module_failed", "error": f"module {m['name']} has no valid build"})
            return save()
    leftover = pool
    reserve += leftover
    result["pool_movements"].append({"event": "pool_left_to_join", "pool": round(leftover, 4), "join_budget": round(reserve, 4)})

    jt0 = time.time()
    try:
        j = join(plan, recs, run_dir, provider, model, max_parts, max(reserve, 0.05), deadline=started + wall_clock + 600)
    except ProviderError as e:
        j = {"valid": False, "first_time_valid": False, "turns": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
             "error": str(e)[:800]}
    j["seconds"] = round(time.time() - jt0, 1)
    tin, tout = tin + j["input_tokens"], tout + j["output_tokens"]
    result["join"] = j
    result["valid"] = j["valid"]
    result["parts"] = j.get("parts", 0)
    result["components"] = j.get("components", 0)
    result["stop_reason"] = "finished" if j["valid"] else "join_invalid"
    (run_dir / "brief.json").write_text(json.dumps({"subject": plan["subject"]}, indent=1))
    if (run_dir / "model.mpd").exists():
        try:
            agent.render(run_dir / "model.mpd", run_dir / "final_home.png", "home")
        except RuntimeError:
            pass
    result["final_home_render"] = "final_home.png" if (run_dir / "final_home.png").exists() else None
    result["final_issues"] = j.get("final_issues", [])
    progress("modules", f"done: valid={result['valid']} parts={result['parts']} join_first_time={j['first_time_valid']}")
    return save()
