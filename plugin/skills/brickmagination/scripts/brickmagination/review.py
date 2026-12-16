"""Measured design review of a finished build: voxelise it, then compute numbers and located findings.

No model calls. Everything is deterministic and works on a build the engine has already accepted.

Grid: one cell is 1 stud in x and z and 1 plate in height (20 x 8 x 20 LDU). Reported coordinates are the same
ones `kit.put` takes: stud cells x and z, and `level` in plates above the ground (put's `level`). A part's body
fills cells x .. x+w-1, z .. z+d-1, level .. level+h-1; studs are not counted. Slopes, round parts, arches and
wedges fill their whole bounding box but are marked "partial" (value 2) so measures can be lenient with them.

Entry points: `review(model_or_run_dir, brief=None) -> Review`, `improved(before, after)`, and the CLI
`python -m brickmagination.review <run-dir or build.py> [--json]`.

Helpers that engine.py does not have are written here (flat part extraction, bounds-based voxelising).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

STUD, PLATE = 20, 8
PARTIAL_WORDS = ("slope", "round", "cone", "arch", "wedge", "curved", "dish", "cylinder", "inverted", "dome")

# thresholds (studs / plates / fractions); see docs/findings-phase4-metrics.md for the reasoning
FLAT_MIN_EXTENT, FLAT_MAX_EXTENT = 2, 6  # flat relief: thin side <= 2 studs while the long side >= 6
SHEET_MIN_CELLS, SHEET_MIN_SPAN = 24, 4  # a one-stud sheet must be this big to count
SHEET_BACKED_MIN = 0.3  # share of a sheet's rim that has structure behind it to count as attached
PROPORTION_TOLERANCE = 0.25
SMALL_GAP_CELLS = 6  # rectangular hole this small (<= 2 studs x 3 plates) could be a missing brick or a window
DOOR_MIN_HEIGHT, DOOR_MAX_SILL = 6, 2  # rectangular, >= 2 bricks tall, standing on at most a baseplate
BIG_RECESS_CELLS = 16
FLANK_RANGE = 4
BLEED_MAX_CELLS = 60
BACK_EDGE_RATIO, BACK_MIN_EDGES = 3, 10
SPECKLE_MAX = 4  # a part showing no more than this many cells (a 1x1 brick face is 3) can be a speckle
ADVISORY_MIN_MATCH = 0.85  # an undeclared axis lists mismatches only when the build nearly has that symmetry
LOW_SIDE, HIGH_SIDE = "low", "high"


# ---------------------------------------------------------------- part extraction

_colour_names: dict[int, str] | None = None
_stem_cache: dict[str, dict] = {}


def colour_name(code: int) -> str:
    global _colour_names
    if _colour_names is None:
        import brickagent as ba

        names: dict[int, str] = {}
        for n, c in ba.catalog.load_catalog().color_to_code.items():
            if c not in names or ("grey" not in n, -len(n)) > ("grey" not in names[c], -len(names[c])):
                names[c] = n
        _colour_names = names
    return _colour_names.get(code, str(code))


def _stem_info(stem: str) -> dict:
    """Part-local bounds (studs trimmed from the top) and title, read without resolving through BRICKAGENT_SET."""
    if stem not in _stem_cache:
        import brickagent as ba

        lo, hi = ba.catalog._load("bounds.json.xz")[stem]
        lo, hi = [float(v) for v in lo], [float(v) for v in hi]
        if -4.5 <= lo[1] <= -3.5:  # the studs stick 4 LDU above the body; they do not occupy a cell
            lo[1] = 0.0
        cat = ba.catalog.load_catalog()
        _stem_cache[stem] = {"lo": lo, "hi": hi, "name": cat.id_to_name[cat.stem_to_id[stem]]}
    return _stem_cache[stem]


def flat_parts(model) -> list[dict]:
    """Flat placed parts of an Assembly as plain dicts (JSON-safe), in the engine's part order (#0, #1, ...)."""
    import brickagent as ba

    out = []
    for p in ba.parts(model):
        info = _stem_info(p.stem)
        out.append({"stem": p.stem, "name": info["name"], "color": int(p.color), "rot": list(p.rot),
                    "pos": list(p.pos), "lo": info["lo"], "hi": info["hi"]})
    return out


# ---------------------------------------------------------------- voxels

@dataclass
class Voxels:
    """Occupancy (0 empty, 1 solid, 2 partial), colour code (-1 empty) and part index (-1 empty) per cell.

    Array axes are (x, level, z). Index 0 sits at absolute cell `origin` = (x0, level0, z0).
    """

    occ: np.ndarray
    col: np.ndarray
    pid: np.ndarray
    origin: tuple[int, int, int]
    parts: list[dict]
    boxes: list[tuple[int, int, int, int, int, int]]  # per part: x0, x1, l0, l1, z0, z1 (absolute, end exclusive)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.occ.shape

    def absolute(self, axis: int, idx):
        return idx + self.origin[axis]

    def label(self, i: int) -> str:
        p = self.parts[i]
        return f"#{i} {p['stem']} ({colour_name(p['color'])})"


def _floor(v):
    return np.floor(np.asarray(v) + 0.5 + 1e-6).astype(int)


def voxelise(parts: list[dict]) -> Voxels:
    """Occupancy grid of flat part dicts. Each part fills its rotated bounding box, rounded to stud/plate cells."""
    if not parts:
        z = np.zeros((0, 0, 0))
        return Voxels(z.astype(np.uint8), z.astype(np.int16), z.astype(np.int32), (0, 0, 0), [], [])
    boxes = []
    for p in parts:
        lo, hi = p["lo"], p["hi"]
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        w = corners @ np.reshape(p["rot"], (3, 3)).T + np.asarray(p["pos"])
        mn, mx = w.min(axis=0), w.max(axis=0)
        x0, x1 = _floor(mn[0] / STUD), _floor(mx[0] / STUD)
        z0, z1 = _floor(mn[2] / STUD), _floor(mx[2] / STUD)
        l0, l1 = _floor(-mx[1] / PLATE), _floor(-mn[1] / PLATE)  # -y is up
        boxes.append((x0, max(x1, x0 + 1), l0, max(l1, l0 + 1), z0, max(z1, z0 + 1)))
    arr = np.array(boxes)
    origin = (int(arr[:, 0].min()), int(arr[:, 2].min()), int(arr[:, 4].min()))
    shape = (int(arr[:, 1].max()) - origin[0], int(arr[:, 3].max()) - origin[1], int(arr[:, 5].max()) - origin[2])
    occ = np.zeros(shape, np.uint8)
    col = np.full(shape, -1, np.int16)
    pid = np.full(shape, -1, np.int32)
    for i, (p, b) in enumerate(zip(parts, boxes)):
        sl = (slice(b[0] - origin[0], b[1] - origin[0]), slice(b[2] - origin[1], b[3] - origin[1]),
              slice(b[4] - origin[2], b[5] - origin[2]))
        partial = any(w in p["name"].lower() for w in PARTIAL_WORDS)
        new = 2 if partial else 1
        cur = occ[sl]
        write = (cur == 0) | ((cur == 2) & (new == 1))  # a solid part wins over a partial one in a shared cell
        cur[write] = new
        col[sl][write] = p["color"]
        pid[sl][write] = i
    return Voxels(occ, col, pid, origin, parts, [tuple(int(v) for v in b) for b in boxes])


# ---------------------------------------------------------------- findings

@dataclass
class Finding:
    measure: str
    severity: float  # 0..1, how much it should matter; deliberate-looking things are low
    text: str
    fix: str = ""
    where: dict | None = None

    def to_dict(self) -> dict:
        return {"measure": self.measure, "severity": round(self.severity, 2), "text": self.text, "fix": self.fix,
                "where": self.where}


def _rng(lo: int, hi: int) -> str:
    """Inclusive range text from absolute cells."""
    return str(lo) if lo == hi else f"{lo}..{hi}"


def _where(vx: Voxels, mask_idx: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict:
    ax = [np.asarray(a) for a in mask_idx]
    return {"x": [int(ax[0].min()) + vx.origin[0], int(ax[0].max()) + vx.origin[0]],
            "level": [int(ax[1].min()) + vx.origin[1], int(ax[1].max()) + vx.origin[1]],
            "z": [int(ax[2].min()) + vx.origin[2], int(ax[2].max()) + vx.origin[2]]}


def _where_text(w: dict) -> str:
    return f"x={_rng(*w['x'])}, z={_rng(*w['z'])}, level {_rng(*w['level'])}"


def _top_colours(vx: Voxels, idx, n=2) -> str:
    cs = Counter(int(c) for c in vx.col[idx])
    return "/".join(colour_name(c) for c, _ in cs.most_common(n))


def _parts_text(vx: Voxels, idx, n=3) -> str:
    ids = [i for i, _ in Counter(int(i) for i in vx.pid[idx]).most_common() if i >= 0]
    s = ", ".join(vx.label(i) for i in ids[:n])
    return s + (f" +{len(ids) - n} more" if len(ids) > n else "")


# ---------------------------------------------------------------- views (what you see from each side)

@dataclass
class View:
    name: str
    axes: tuple[int, int, int]  # world axis of u, v and depth (0 x, 1 level, 2 z)
    flip: bool
    hit: np.ndarray  # (U, V) something visible
    first: np.ndarray  # depth index of the first hit (Dn if none)
    h: np.ndarray  # Dn - first, 0 if none: how high the surface stands above the far side
    col: np.ndarray
    pid: np.ndarray
    dn: int


_VIEWS = {"top": ((0, 2, 1), True), "z-": ((0, 1, 2), False), "z+": ((0, 1, 2), True),
          "x-": ((2, 1, 0), False), "x+": ((2, 1, 0), True)}
_VIEW_TEXT = {"top": "from above", "z-": "from the low-z side", "z+": "from the high-z side",
              "x-": "from the low-x side", "x+": "from the high-x side"}


def make_views(vx: Voxels) -> dict[str, View]:
    views = {}
    for name, (axes, flip) in _VIEWS.items():
        occ, col, pid = (np.transpose(a, axes) for a in (vx.occ, vx.col, vx.pid))
        if flip:
            occ, col, pid = occ[:, :, ::-1], col[:, :, ::-1], pid[:, :, ::-1]
        dn = occ.shape[2]
        solid = occ > 0
        hit = solid.any(axis=2)
        first = np.where(hit, solid.argmax(axis=2), dn)
        pick = np.minimum(first, dn - 1)[..., None]
        c = np.take_along_axis(col, pick, 2)[..., 0]
        p = np.take_along_axis(pid, pick, 2)[..., 0]
        views[name] = View(name, axes, flip, hit, first, dn - first, np.where(hit, c, -1), np.where(hit, p, -1), dn)
    return views


def _view_where(vx: Voxels, v: View, u_rng, v_rng) -> str:
    """Text for a pixel box in view v, as absolute cells."""
    names = "xlz"
    ua, va = v.axes[0], v.axes[1]
    out = []
    for ax, r in ((ua, u_rng), (va, v_rng)):
        lab = "level" if ax == 1 else names[ax]
        out.append(f"{lab}={_rng(r[0] + vx.origin[ax], r[1] + vx.origin[ax])}" if ax != 1
                   else f"level {_rng(r[0] + vx.origin[1], r[1] + vx.origin[1])}")
    return ", ".join(out)


# ---------------------------------------------------------------- brief helpers

def _brief_size(brief: dict | None):
    """(width x, depth z, height plates) from a brief, each None when missing."""
    if not brief:
        return None, None, None
    s = brief.get("size_studs")
    w = d = None
    if isinstance(s, dict):
        w, d = s.get("width"), s.get("depth")
    elif isinstance(s, (list, tuple)) and len(s) >= 2:
        w, d = s[0], s[1]
    h = brief.get("height_plates")
    num = lambda v: float(v) if isinstance(v, (int, float)) and v > 0 else None  # noqa: E731
    return num(w), num(d), num(h)


def _brief_axes(brief: dict | None) -> list[str]:
    sym = str((brief or {}).get("symmetry", "none")).lower()
    return {"left-right": ["x"], "front-back": ["z"], "both": ["x", "z"]}.get(sym, [])


# ---------------------------------------------------------------- measure: symmetry

def _mirror(a: np.ndarray, axis: int, c: int, fill):
    """Array whose cell i holds a[c - i] (fill outside)."""
    n = a.shape[axis]
    idx = c - np.arange(n)
    ok = (idx >= 0) & (idx < n)
    out = np.take(a, np.clip(idx, 0, n - 1), axis=axis)
    shape = [1, 1, 1]
    shape[axis] = n
    return np.where(ok.reshape(shape), out, fill)


def _axis_cells(shape, axis: int, c: int) -> np.ndarray:
    """Cells on the mirror plane itself when c is even (they map to themselves and say nothing)."""
    m = np.zeros(shape, bool)
    if c % 2 == 0 and 0 <= c // 2 < shape[axis]:
        sl = [slice(None)] * 3
        sl[axis] = c // 2
        m[tuple(sl)] = True
    return m


def _symmetry_axis(vx: Voxels, axis: int, advisory_weight: float) -> tuple[dict, list[Finding]]:
    """Best mirror across the x (axis 0) or z (axis 2) centre, trying half-stud offsets of the centre."""
    a = vx.occ > 0
    n = a.shape[axis]
    best = None
    for c in (n - 1, n - 2, n):
        m = _mirror(a, axis, c, False)
        skip = _axis_cells(a.shape, axis, c)
        union = ((a | m) & ~skip).sum()
        both = (a & m & ~skip).sum()
        score = both / union if union else 1.0
        if best is None or score > best[0] + 1e-9:
            best = (score, c)
    occ_match, c = best
    m = _mirror(a, axis, c, False)
    skip = _axis_cells(a.shape, axis, c)
    mcol = _mirror(vx.col, axis, c, -2)
    union = int(((a | m) & ~skip).sum())
    both = a & m & ~skip
    same = both & (vx.col == mcol)
    colour_match = same.sum() / union if union else 1.0
    name = "x" if axis == 0 else "z"
    lowname, highname = f"low-{name}", f"high-{name}"
    abs_c = c + 2 * vx.origin[axis]  # absolute mirror: cell -> abs_c - cell
    info = {"axis": name, "occupancy_match": round(float(occ_match), 4), "colour_match": round(float(colour_match), 4),
            "mirror_sum": int(abs_c), "centre": abs_c / 2, "cells_compared": union}
    findings: list[Finding] = []
    pos = np.arange(n).reshape([-1 if i == axis else 1 for i in range(3)])
    low_side = pos * 2 < c

    def comps(mask, tag):
        lab, k = ndimage.label(mask, structure=np.ones((3, 3, 3)))
        out = []
        for j in range(1, k + 1):
            idx = np.nonzero(lab == j)
            out.append((len(idx[0]), idx))
        out.sort(key=lambda t: -t[0])
        return out

    total = max(1, int(a.sum()))
    extra = a & ~m & ~skip
    for side, sidemask, other in ((LOW_SIDE, low_side, highname), (HIGH_SIDE, ~low_side, lowname)):
        for cnt, idx in comps(extra & sidemask, side)[:3]:
            if cnt < 2:
                continue
            w = _where(vx, idx)
            lo_abs, hi_abs = w[name][0], w[name][1]
            mir = (abs_c - hi_abs, abs_c - lo_abs)
            sev = min(1.0, 0.25 + 0.75 * cnt / max(12, 0.15 * total)) * advisory_weight
            side_name = lowname if side == LOW_SIDE else highname
            findings.append(Finding(
                "symmetry", sev,
                f"{side_name} side has {cnt} cells at {_where_text(w)} with no counterpart on the {other} side "
                f"(colour {_top_colours(vx, idx)}; {_parts_text(vx, idx)})",
                f"mirror them to {name}={_rng(*mir)} (cell -> {abs_c} - cell) or remove them", w))
    diff = both & ~same & low_side
    for cnt, idx in comps(diff, "colour")[:2]:
        if cnt < 3:
            continue
        w = _where(vx, idx)
        mir_idx = list(idx)
        mir_idx[axis] = c - idx[axis]
        sev = min(1.0, 0.1 + 0.4 * cnt / max(12, 0.15 * total)) * advisory_weight
        findings.append(Finding(
            "symmetry", sev,
            f"colours differ across the mirror at {_where_text(w)}: {lowname} {_top_colours(vx, idx)} vs {highname} "
            f"{_top_colours(vx, tuple(mir_idx))} ({cnt} cells)", "recolour one side to match", w))
    return info, findings


def measure_symmetry(vx: Voxels, brief: dict | None) -> dict:
    declared = _brief_axes(brief)
    axes = {}
    findings: list[Finding] = []
    for name, axis in (("x", 0), ("z", 2)):
        if vx.occ.size == 0:
            continue
        weight = 1.0 if name in declared else 0.35
        info, f = _symmetry_axis(vx, axis, weight)
        axes[name] = info
        if name in declared or info["occupancy_match"] >= ADVISORY_MIN_MATCH:  # only near-misses are worth listing
            findings += f
    pick = declared or ([max(axes, key=lambda k: axes[k]["occupancy_match"])] if axes else [])
    score = None
    if pick:
        score = float(np.mean([0.7 * axes[k]["occupancy_match"] + 0.3 * axes[k]["colour_match"] for k in pick]))
    for k in axes:
        who = "declared" if k in declared else "advisory"
        findings.append(Finding("symmetry", 0.0, f"mirror across {k} centre ({who}): {axes[k]['occupancy_match']:.0%} "
                                f"of cells match by occupancy, {axes[k]['colour_match']:.0%} with colour", ""))
    return {"declared": [{"x": "left-right (x)", "z": "front-back (z)"}[a] for a in declared], "advisory": not declared,
            "axes": axes, "score": score, "findings": findings}


# ---------------------------------------------------------------- measure: depth

def _edge_count(v: View) -> tuple[int, int]:
    """(visible cells, number of neighbouring visible pairs whose depth or colour differs)."""
    hit = v.hit
    e = 0
    for sl_a, sl_b in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                       ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        both = hit[sl_a] & hit[sl_b]
        diff = (v.first[sl_a] != v.first[sl_b]) | (v.col[sl_a] != v.col[sl_b])
        e += int((both & diff).sum())
    return int(hit.sum()), e


def _thin_sheets(vx: Voxels, axis: int) -> list[Finding]:
    """One-stud-thick sheets perpendicular to `axis` (x or z) with empty cells on both faces and little behind them."""
    a = vx.occ > 0
    prev = np.roll(a, 1, axis=axis)
    nxt = np.roll(a, -1, axis=axis)
    edge = [slice(None)] * 3
    edge[axis] = 0
    prev[tuple(edge)] = False
    edge[axis] = -1
    nxt[tuple(edge)] = False
    sheet = a & ~prev & ~nxt
    lab, k = ndimage.label(sheet)
    out = []
    name = "x" if axis == 0 else "z"
    in_plane = [i for i in (0, 1, 2) if i != axis]
    for j in range(1, k + 1):
        idx = np.nonzero(lab == j)
        if len(idx[0]) < SHEET_MIN_CELLS:
            continue
        spans = [int(idx[i].max() - idx[i].min() + 1) for i in in_plane]
        if min(spans) < SHEET_MIN_SPAN and max(spans) < 2 * SHEET_MIN_SPAN:
            continue
        plane = int(idx[axis][0])
        foot = np.zeros([a.shape[i] for i in in_plane], bool)
        foot[idx[in_plane[0]], idx[in_plane[1]]] = True
        foot = np.pad(foot, 1)  # the rim may lie outside the model; there is nothing behind those cells
        rim = ndimage.binary_dilation(foot) & ~foot
        rim_idx = [r - 1 for r in np.nonzero(rim)]
        inside = ((rim_idx[0] >= 0) & (rim_idx[0] < a.shape[in_plane[0]]) &
                  (rim_idx[1] >= 0) & (rim_idx[1] < a.shape[in_plane[1]]))
        behind = np.zeros(len(rim_idx[0]), bool)
        for q in (plane - 1, plane, plane + 1):  # rim cells that have something on this plane or either side
            if 0 <= q < a.shape[axis]:
                sl = [None, None, None]
                sl[in_plane[0]] = np.where(inside, rim_idx[0], 0)
                sl[in_plane[1]] = np.where(inside, rim_idx[1], 0)
                sl[axis] = q
                behind |= a[tuple(sl)] & inside
        backed = float(behind.mean()) if len(behind) else 0.0
        if backed >= SHEET_BACKED_MIN:
            continue
        w = _where(vx, idx)
        out.append(Finding(
            "depth", 0.7,
            f"free-standing one-stud sheet at {name}={w[name][0]}: {len(idx[0])} cells, {_where_text(w)} "
            f"({_parts_text(vx, idx)}); nothing joins it to structure behind it",
            "give it depth: add a wall, floor or roof running back from its edges, or thicken it to 2+ studs", w))
    return out


def measure_depth(vx: Voxels, views: dict[str, View]) -> dict:
    X, L, Z = vx.shape
    findings: list[Finding] = []
    lo_ext, hi_ext = sorted((X, Z))
    ratio = lo_ext / hi_ext if hi_ext else 0.0
    flat = lo_ext <= FLAT_MIN_EXTENT and hi_ext >= FLAT_MAX_EXTENT
    if flat:
        thin = "x" if X <= Z else "z"
        findings.append(Finding(
            "depth", 0.95, f"flat relief: only {lo_ext} stud(s) thick in {thin} against {hi_ext} studs the other way "
            f"(footprint {X} x {Z} studs, {L} plates high)",
            "make it a solid 3D object: widen the thin direction to at least 3-4 studs, with sides, back and top", None))
    findings += _thin_sheets(vx, 0) + _thin_sheets(vx, 2)
    faces = {}
    back_flag = False
    for lo_v, hi_v, axname in (("z-", "z+", "z"), ("x-", "x+", "x")):
        (na, ea), (nb, eb) = _edge_count(views[lo_v]), _edge_count(views[hi_v])
        faces[axname] = {"low": {"cells": na, "edges": ea}, "high": {"cells": nb, "edges": eb}}
        for (la, na_, ea_), (lb, nb_, eb_) in (((f"low-{axname}", na, ea), (f"high-{axname}", nb, eb)),
                                               ((f"high-{axname}", nb, eb), (f"low-{axname}", na, ea))):
            if ea_ >= BACK_MIN_EDGES and eb_ * BACK_EDGE_RATIO <= ea_:
                back_flag = True
                findings.append(Finding(
                    "depth", 0.45, f"the {lb} face is much plainer than the {la} face ({eb_} colour/depth changes "
                    f"against {ea_}); it reads as a flat back", f"add detail on the {lb} side (a window, door, trim "
                    f"stripe or relief) if the model is meant to be seen from there", None))
    score = min(1.0, ratio / 0.4) if hi_ext else 0.0
    if flat:
        score = min(score, 0.3)
    n_sheets = sum(1 for f in findings if f.text.startswith("free-standing"))
    score = max(0.0, score - 0.25 * min(2, n_sheets) - (0.1 if back_flag else 0.0))
    return {"bbox_studs": [X, Z], "height_plates": L, "depth_to_width": round(ratio, 3), "flat_relief": flat,
            "faces": faces, "score": round(score, 4), "findings": findings}


# ---------------------------------------------------------------- measure: proportions

def measure_proportions(vx: Voxels, brief: dict | None, tol: float = PROPORTION_TOLERANCE) -> dict:
    X, L, Z = vx.shape
    bw, bd, bh = _brief_size(brief)
    out = {"actual": {"width_x": X, "depth_z": Z, "height_plates": L}, "brief": None, "ratios": None,
           "score": None, "findings": []}
    if bw is None and bd is None and bh is None:
        return out
    options = [(X, Z, False), (Z, X, True)] if bw and bd else [(X, Z, False)]

    def err(o):
        e = []
        for actual, want in ((o[0], bw), (o[1], bd)):
            if want:
                e.append(abs(actual / want - 1))
        return sum(e)

    ax, az, swapped = min(options, key=err)
    ratios = {}
    findings = []
    errors = []
    for label, actual, want, unit, fixtext in (("width", ax, bw, "studs", "x"), ("depth", az, bd, "studs", "z"),
                                              ("height", L, bh, "plates", "level")):
        if not want:
            continue
        r = actual / want
        ratios[label] = round(r, 3)
        errors.append(abs(r - 1))
        if abs(r - 1) > tol:
            word = "too large" if r > 1 else "too small"
            diff = actual - want
            fix = {"x": "trim or extend the walls/floor along x", "z": "trim or extend the walls/floor along z",
                   "level": f"{'remove' if diff > 0 else 'add'} about {abs(diff) / 3:.1f} brick courses "
                            f"({abs(diff):.0f} plates)"}[fixtext]
            findings.append(Finding("proportions", min(1.0, 0.3 + abs(r - 1)),
                                    f"{label} is {word}: {actual:g} {unit} against the brief's {want:g} "
                                    f"({r:.0%} of it)", fix))
    if swapped:
        findings.append(Finding("proportions", 0.0, "model is turned 90 degrees against the brief (x and z swapped)"))
    out.update({"brief": {"width": bw, "depth": bd, "height_plates": bh}, "ratios": ratios, "swapped": swapped,
                "score": float(np.mean([max(0.0, 1 - e / 0.5) for e in errors])), "findings": findings})
    return out


# ---------------------------------------------------------------- measure: loose ends

def _pit_depth(h: np.ndarray) -> np.ndarray:
    """How far each pixel sits below the lowest rim that encloses it (grayscale hole fill of the height map)."""
    filled = h.copy()
    for t in range(1, int(h.max()) + 1):
        f = ndimage.binary_fill_holes(h >= t)
        filled[f] = np.maximum(filled[f], t)
    return filled - h


def _holes(vx: Voxels, views: dict[str, View]) -> tuple[list[Finding], list[dict], dict[str, np.ndarray]]:
    findings, records = [], []
    pit_masks = {}
    for name, v in views.items():
        pit = _pit_depth(v.h)
        pit_masks[name] = pit > 0
        lab, k = ndimage.label(pit > 0)
        for j in range(1, k + 1):
            m = lab == j
            uu, vv = np.nonzero(m)
            u0, u1, v0, v1 = int(uu.min()), int(uu.max()), int(vv.min()), int(vv.max())
            area = int(m.sum())
            box = (u1 - u0 + 1) * (v1 - v0 + 1)
            rect = area / box
            ring = ndimage.binary_dilation(m) & ~m & v.hit
            surround = Counter(int(c) for c in v.col[ring]).most_common(1)
            surround_c = surround[0][0] if surround else -1
            through = float((~v.hit[m]).mean())
            bottom = Counter(int(c) for c in v.col[m] if c >= 0).most_common(2)
            depth_lo, depth_hi = int(pit[m].min()), int(pit[m].max())
            sill = None
            if v.axes[1] == 1:  # side view: how many cells stand under the lowest row of the hole
                counts = []
                for u in range(u0, u1 + 1):
                    n, r = 0, v0 - 1
                    while r >= 0 and v.hit[u, r]:
                        n += 1
                        r -= 1
                    counts.append(n)
                sill = int(np.median(counts))
            where = _view_where(vx, v, (u0, u1), (v0, v1))
            dims = f"{u1 - u0 + 1} x {v1 - v0 + 1} cells"
            seen = "see-through" if through >= 0.8 else \
                ("shows " + ("/".join(colour_name(c) for c, _ in bottom) or "nothing") + f", {depth_lo}-{depth_hi} deep"
                 if depth_lo != depth_hi else
                 "shows " + ("/".join(colour_name(c) for c, _ in bottom) or "nothing") + f", {depth_lo} deep")
            surr = colour_name(surround_c) if surround_c >= 0 else "?"
            bpid = [int(p) for p in v.pid[m] if p >= 0]
            bparts = ", ".join(vx.label(i) for i, _ in Counter(bpid).most_common(3))
            tall = v1 - v0 + 1
            door_like = (rect >= 0.95 and v.axes[1] == 1 and tall >= DOOR_MIN_HEIGHT and sill is not None
                         and sill <= DOOR_MAX_SILL and u1 - u0 + 1 >= 1)
            uniform = depth_lo == depth_hi and len(bottom) <= 1  # one floor height, one floor colour
            if name == "top" and uniform and rect >= 0.75 and area >= 8:
                kind, sev = "well", 0.3
                note = "a clean recessed well with one floor level and colour (deliberate deck/tray, unless a roof or deck is missing)"
                fix = ""
            elif name == "top" and rect >= 0.95:
                kind, sev = "recess", 0.5
                note = "open from above with an uneven or mixed-colour floor: a deliberate well, or a roof/deck with gaps"
                fix = f"cover it with a continuous {surr} layer if it should be closed"
            elif door_like:
                kind, sev = "door-like opening", 0.1
                note = "rectangular and standing on the base: looks like a deliberate door/arch"
                fix = ""
            elif rect >= 0.95 and area <= SMALL_GAP_CELLS:
                kind, sev = "small gap", 0.75
                note = "rectangular and about one brick: either a missing brick or a 1-brick window (unsure)"
                fix = f"if unintended, fill it with a {surr} brick/plate"
            elif rect >= 0.95 and area >= BIG_RECESS_CELLS and not (through >= 0.8):
                kind, sev = "recess", 0.25
                note = "large clean rectangular recess (a deliberate pocket or deck well, unless a roof/deck is missing)"
                fix = ""
            elif rect >= 0.95:
                kind, sev = "window-like opening", 0.15
                note = "clean rectangle: probably a deliberate window/opening"
                fix = ""
            else:
                kind, sev = "ragged gap", 0.85
                note = f"ragged shape ({rect:.0%} of its bounding box): probably missing pieces"
                fix = f"fill it with {surr} parts so the surface is continuous"
            if kind in ("small gap", "ragged gap") and bottom and surround_c >= 0 and bottom[0][0] != surround_c:
                sev = min(1.0, sev + 0.1)
                note += f"; {colour_name(bottom[0][0])} shows against {surr}"
            text = f"hole {_VIEW_TEXT[name]}: {dims} at {where}, {seen}; {note}"
            if bparts and through < 0.8 and kind in ("small gap", "ragged gap"):
                text += f" (bottom: {bparts})"
            f = Finding("loose_ends", sev, text, fix, {"view": name, "kind": kind})
            findings.append(f)
            records.append({"view": name, "kind": kind, "cells": area, "rect_fill": round(rect, 2),
                            "u": [u0, u1], "v": [v0, v1], "severity": sev})
    return findings, records, pit_masks


def _strays(vx: Voxels) -> list[Finding]:
    """Cells with nothing beside them on the same level, chained vertically: nubs and poles sticking out alone."""
    a = vx.occ > 0
    pad = np.pad(a, ((1, 1), (0, 0), (1, 1)))
    side = pad[:-2, :, 1:-1] | pad[2:, :, 1:-1] | pad[1:-1, :, :-2] | pad[1:-1, :, 2:]
    lone = a & ~side
    lab, k = ndimage.label(lone)  # 6-connected: vertical chains
    out = []
    chains = []
    for j in range(1, k + 1):
        idx = np.nonzero(lab == j)
        chains.append((idx, (int(idx[0][0]), int(idx[2][0]), int(idx[1].min()))))
    spots = {c[1] for c in chains}
    X, _, Z = a.shape
    for idx, (x, z, lvl) in chains:
        n = len(idx[0])
        w = _where(vx, idx)
        what = _parts_text(vx, idx)
        # a stray that has a mirror twin about the bounding-box centre is almost certainly deliberate (corner bushes, lamps)
        twin = any(t in spots and t != (x, z, lvl) for t in ((X - 1 - x, z, lvl), (x, Z - 1 - z, lvl), (X - 1 - x, Z - 1 - z, lvl)))
        if n <= 3:
            sev = 0.4 if n == 1 else 0.3
            out.append(Finding("loose_ends", sev * (0.4 if twin else 1.0),
                               f"stray single piece: {n} plate(s) tall, one stud wide, nothing beside it at {_where_text(w)} "
                               f"({what}); {'it has a mirror twin, so probably deliberate' if twin else 'fine if it is a lamp/eye/post, else a loose end'}",
                               "" if twin else "remove it, or attach more structure next to it so it reads as a feature", w))
        else:
            out.append(Finding("loose_ends", 0.2 * (0.5 if twin else 1.0), f"free-standing one-stud pole {n} plates tall at "
                               f"{_where_text(w)} ({what}); deliberate if it is a chimney, mast or post", "", w))
    lab, k = ndimage.label(a)
    if k > 1:
        sizes = sorted(((int((lab == j).sum()), j) for j in range(1, k + 1)), reverse=True)
        for n, j in sizes[1:4]:
            idx = np.nonzero(lab == j)
            w = _where(vx, idx)
            out.append(Finding("loose_ends", 0.8, f"separate cluster of {n} cells not touching the main body at "
                               f"{_where_text(w)} ({_parts_text(vx, idx)})", "join it to the main body", w))
    return out


def _flank_colours(col: np.ndarray) -> np.ndarray:
    """Per pixel, the one other colour that boxes it in on 4 sides, or on 3 with its own colour running out the 4th
    (else -9); and how many sides that colour covers."""
    h, w = col.shape
    pad = FLANK_RANGE
    big = np.pad(col, pad, constant_values=-3)
    flank = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        found = np.zeros(col.shape, bool)
        val = np.full(col.shape, -4, np.int32)
        for s in range(1, FLANK_RANGE + 1):
            sh = big[pad + dy * s: pad + dy * s + h, pad + dx * s: pad + dx * s + w]
            take = ~found & (sh != col)
            val[take] = sh[take]
            found |= take
        flank.append(val)
    f = np.stack(flank)  # (4, h, w)
    out = np.full(col.shape, -9, np.int32)
    for c in np.unique(f):
        if c < 0:
            continue
        n = (f == c).sum(axis=0)
        open_side = (f == -4).sum(axis=0)  # the pixel's own colour carries on past FLANK_RANGE: a notch, not an inlay
        out[((n == 4) | ((n == 3) & (open_side == 1))) & (col >= 0) & (col != c)] = c
    return out, (f == out).sum(axis=0)


def _colour_findings(vx: Voxels, views: dict[str, View], pit_masks) -> list[Finding]:
    out: list[Finding] = []
    seen_parts: set[int] = set()
    for name, v in views.items():
        hit, col, pid = v.hit, v.col, v.pid
        # speckle: a part showing at most SPECKLE_MAX cells, wholly surrounded on the same surface by one other colour
        counts = np.bincount(pid[hit].astype(int)) if hit.any() else np.array([])
        h, w = col.shape
        for i in (int(i) for i in np.nonzero((counts > 0) & (counts <= SPECKLE_MAX))[0]):
            if i in seen_parts:
                continue
            m = pid == i
            uu, vv = np.nonzero(m)
            ring = ndimage.binary_dilation(np.pad(m, 1)) & ~np.pad(m, 1)
            padhit, padcol, padfirst = np.pad(hit, 1), np.pad(col, 1, constant_values=-1), np.pad(v.first, 1)
            if not padhit[ring].all():
                continue  # touches the silhouette edge or a gap
            around = padcol[ring]
            if len(set(around.tolist())) != 1 or around[0] == vx.parts[i]["color"]:
                continue
            if np.abs(padfirst[ring] - int(v.first[m].mean())).max() > 1:
                continue  # a different depth: that is a step, not a spot on the surface
            seen_parts.add(i)
            where = _view_where(vx, v, (int(uu.min()), int(uu.max())), (int(vv.min()), int(vv.max())))
            out.append(Finding("loose_ends", 0.3, f"colour speckle: {vx.label(i)} is a lone cell of a different colour on a "
                               f"{colour_name(int(around[0]))} surface {_VIEW_TEXT[name]} at {where}; fine if it is a "
                               f"deliberate light/eye/window", f"recolour it to {colour_name(int(around[0]))} unless it is a feature",
                               {"view": name, "part": i}))
        # bleed, part 1: small islands of one colour wholly boxed in by another (windows, doors, patches)
        islands = np.zeros(col.shape, bool)
        pits = pit_masks[name]
        cand = []  # (mask, a_colour, b_colour, kind)
        for c in np.unique(col[hit]):
            lab, k = ndimage.label(col == c)
            for j in range(1, k + 1):
                m = lab == j
                area = int(m.sum())
                if area < 4 or area > BLEED_MAX_CELLS:
                    continue
                uu, vv = np.nonzero(m)
                if min(uu.max() - uu.min(), vv.max() - vv.min()) < 1:
                    continue
                pm = np.pad(m, 1)
                ring = ndimage.binary_dilation(pm) & ~pm
                if not np.pad(hit, 1)[ring].all():
                    continue
                around = Counter(np.pad(col, 1)[ring].tolist()).most_common(1)[0]
                if around[1] < 0.8 * ring.sum():
                    continue
                islands |= m
                if pits[m].mean() >= 0.5:
                    continue  # reported as a hole
                drop = float(v.first[m].mean() - np.pad(v.first, 1)[ring].mean())
                cand.append((m, int(c), int(around[0]), "recessed patch showing through" if drop >= 2 else "flush inlay"))
        # part 2: notches, where one colour pokes into another and carries on past the notch (wall colour in a roof)
        flank, nflank = _flank_colours(col)
        lab, k = ndimage.label((flank >= 0) & ~islands)
        for j in range(1, k + 1):
            m = lab == j
            uu, vv = np.nonzero(m)
            if m.sum() < 4 or min(uu.max() - uu.min(), vv.max() - vv.min()) < 1 or m.sum() > BLEED_MAX_CELLS:
                continue
            cand.append((m, Counter(int(c) for c in col[m]).most_common(1)[0][0],
                         Counter(int(c) for c in flank[m]).most_common(1)[0][0], "notch of another colour"))
        for m, a_col, b_col, kind in cand:
            uu, vv = np.nonzero(m)
            sev = 0.15 if kind == "flush inlay" else (0.6 if kind.startswith("recessed") else 0.8)
            where = _view_where(vx, v, (int(uu.min()), int(uu.max())), (int(vv.min()), int(vv.max())))
            parts = ", ".join(vx.label(int(i)) for i, _ in Counter(int(i) for i in v.pid[m]).most_common(2))
            out.append(Finding(
                "loose_ends", sev, f"colour bleed ({kind}): {int(m.sum())} cells of {colour_name(a_col)} {_VIEW_TEXT[name]} at "
                f"{where}, inside {colour_name(b_col)} ({parts})",
                f"if {colour_name(a_col)} is not meant to show here, cover it with {colour_name(b_col)} parts "
                f"(or shape the {colour_name(b_col)} surface so it does not wrap around it)" if sev > 0.3 else "",
                {"view": name, "kind": kind}))
    return out


def measure_loose_ends(vx: Voxels, views: dict[str, View]) -> dict:
    holes, records, pit_masks = _holes(vx, views)
    strays = _strays(vx)
    colour = _colour_findings(vx, views, pit_masks)
    findings = holes + strays + colour
    # the same hole or notch is visible from several sides: keep the worst per (kind, rounded text prefix)
    seen, unique = set(), []
    for f in sorted(findings, key=lambda f: -f.severity):
        key = (f.text.split(" ")[0], f.text.split(" at ")[1][:30] if " at " in f.text else f.text)
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    penalty = sum(f.severity for f in unique)
    n = len(vx.parts)
    score = 1.0 / (1.0 + penalty / (3 + 0.04 * n))
    counts = Counter(f.text.split(":")[0].split(" (")[0].split(" ")[0] for f in unique if f.severity >= 0.3)
    return {"holes": records, "strays": len(strays), "penalty": round(penalty, 2), "counts_over_0.3": dict(counts),
            "score": round(score, 4), "findings": unique}


# ---------------------------------------------------------------- measure: solidity

def measure_solidity(vx: Voxels) -> dict:
    a = vx.occ > 0
    if not a.size:
        return {"fill_of_bbox": 0.0, "solid_of_envelope": 0.0, "score": None, "findings": []}
    env = a.copy()
    for ax in (0, 1, 2):  # fill closed regions in every slice orientation: a hollow box counts as its envelope
        for i in range(a.shape[ax]):
            sl = [slice(None)] * 3
            sl[ax] = i
            env[tuple(sl)] |= ndimage.binary_fill_holes(a[tuple(sl)])
    fill = float(a.sum() / a.size)
    solid = float(a.sum() / env.sum())
    return {"cells": int(a.sum()), "bbox_cells": int(a.size), "fill_of_bbox": round(fill, 3),
            "envelope_cells": int(env.sum()), "solid_of_envelope": round(solid, 3), "score": None,
            "findings": [Finding("solidity", 0.0, f"{fill:.0%} of the bounding box is filled; {solid:.0%} of the "
                                 f"enclosed volume is solid (hollow builds use fewer parts)")]}


# ---------------------------------------------------------------- measure: parts and palette

def measure_parts(vx: Voxels, brief: dict | None, cap: int | None) -> dict:
    parts = vx.parts
    n = len(parts)
    ones = [i for i, b in enumerate(vx.boxes) if (b[1] - b[0], b[5] - b[4]) == (1, 1)]
    share = len(ones) / n if n else 0.0
    colours = Counter(colour_name(p["color"]) for p in parts)
    target = (brief or {}).get("target_parts")
    target = int(target) if isinstance(target, (int, float)) and target > 0 else None
    findings: list[Finding] = []
    # adjacent 1x1 parts of the same colour on the same level that one 1x2 (or 2x1) piece could replace
    where = {tuple((vx.boxes[i][0], vx.boxes[i][2], vx.boxes[i][4])): i for i in ones}
    pairs = []
    for (x, lv, z), i in where.items():
        for dx, dz in ((1, 0), (0, 1)):
            j = where.get((x + dx, lv, z + dz))
            if j is not None and parts[j]["color"] == parts[i]["color"] and \
                    vx.boxes[i][3] - vx.boxes[i][2] == vx.boxes[j][3] - vx.boxes[j][2]:
                pairs.append((i, j))
    if n >= 8 and share >= 0.25:
        ex = "; ".join(f"{vx.label(i)} + {vx.label(j)}" for i, j in pairs[:3])
        findings.append(Finding("parts", min(1.0, 0.3 + share), f"{len(ones)} of {n} parts ({share:.0%}) are 1x1; "
                                f"{len(pairs)} same-colour neighbouring pairs could merge" + (f", e.g. {ex}" if ex else ""),
                                "merge neighbouring same-colour 1x1 parts into 1x2/1x3/2x2 pieces"))
    over = 0.0
    if target:
        over = max(0.0, (n - target) / target)
        if n > target * 1.15:
            findings.append(Finding("parts", min(1.0, 0.3 + over), f"{n} parts against a brief target of {target}",
                                    "consolidate small parts or drop detail"))
    if cap and n >= cap:
        findings.append(Finding("parts", 0.3, f"{n} parts is at the cap of {cap}", "consider larger pieces to free budget"))
    score = max(0.0, 1.0 - 0.8 * share - min(0.3, over)) if n else 0.0
    findings.append(Finding("parts", 0.0, f"{n} parts, {len(colours)} colours ({', '.join(f'{c} {k}' for c, k in colours.most_common(5))}), "
                            f"{share:.0%} 1x1" + (f", target {target}" if target else "") + (f", cap {cap}" if cap else "")))
    return {"count": n, "target": target, "cap": cap, "colours": len(colours), "by_colour": dict(colours),
            "one_by_one": len(ones), "one_by_one_share": round(share, 3), "mergeable_pairs": len(pairs),
            "score": round(score, 4), "findings": findings}


# ---------------------------------------------------------------- Review

_WEIGHTS = {"symmetry": 0.2, "depth": 0.2, "proportions": 0.25, "tidiness": 0.25, "economy": 0.1}


@dataclass
class Review:
    measures: dict
    scores: dict
    findings: list[Finding]
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        def clean(v):
            if isinstance(v, Finding):
                return v.to_dict()
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            return v

        return {"scores": self.scores, "meta": self.meta, "measures": clean(self.measures),
                "findings": [f.to_dict() for f in self.findings]}

    def to_text(self, max_lines: int = 40) -> str:
        m = self.measures
        d, s, p, pt = m["depth"], m["symmetry"], m["proportions"], m["parts"]
        sc = self.scores
        lines = [f"REVIEW: overall {sc['overall']:.2f} | " + " ".join(f"{k} {v:.2f}" for k, v in sc.items() if k != "overall")]
        lines.append(f"size {d['bbox_studs'][0]} x {d['bbox_studs'][1]} studs (x by z), {d['height_plates']} plates high; "
                     f"{pt['count']} parts, {pt['colours']} colours; {m['solidity']['fill_of_bbox']:.0%} of bbox filled")
        for k, a in s["axes"].items():
            tag = "declared" if (("left-right" in " ".join(s["declared"]) and k == "x") or
                                 ("front-back" in " ".join(s["declared"]) and k == "z")) else "advisory"
            lines.append(f"mirror {k} ({tag}): {a['occupancy_match']:.0%} shape, {a['colour_match']:.0%} with colour")
        if p["brief"]:
            lines.append("vs brief: " + ", ".join(f"{k} {v:.0%}" for k, v in p["ratios"].items()))
        lines.append("PROBLEMS, worst first (cells = stud x, stud z, plate level as in put()):")
        room = max_lines - len(lines) - 1
        shown = [f for f in self.findings if f.severity >= 0.1][:room]
        for i, f in enumerate(shown, 1):
            lines.append(f"{i}. [{f.severity:.2f}] {f.text}" + (f" -> {f.fix}" if f.fix else ""))
        if len(shown) < len([f for f in self.findings if f.severity >= 0.1]):
            lines.append(f"... {len([f for f in self.findings if f.severity >= 0.1]) - len(shown)} more lower-priority findings")
        elif not shown:
            lines.append("none found")
        return "\n".join(lines)


def _compose(vx: Voxels, brief: dict | None, cap: int | None, meta: dict) -> Review:
    views = make_views(vx) if vx.occ.size else {}
    if not views:
        return Review({}, {"overall": 0.0}, [], meta)
    measures = {
        "symmetry": measure_symmetry(vx, brief),
        "depth": measure_depth(vx, views),
        "proportions": measure_proportions(vx, brief),
        "loose_ends": measure_loose_ends(vx, views),
        "solidity": measure_solidity(vx),
        "parts": measure_parts(vx, brief, cap),
    }
    scores = {}
    if measures["symmetry"]["score"] is not None and not measures["symmetry"]["advisory"]:
        scores["symmetry"] = round(measures["symmetry"]["score"], 4)
    scores["depth"] = measures["depth"]["score"]
    if measures["proportions"]["score"] is not None:
        scores["proportions"] = round(measures["proportions"]["score"], 4)
    scores["tidiness"] = measures["loose_ends"]["score"]
    scores["economy"] = measures["parts"]["score"]
    w = {k: _WEIGHTS[k] for k in scores}
    overall = sum(scores[k] * w[k] for k in scores) / sum(w.values())
    scores["overall"] = round(overall, 4)
    if measures["symmetry"]["advisory"] and measures["symmetry"]["score"] is not None:
        meta["symmetry_advisory_score"] = round(measures["symmetry"]["score"], 4)
    findings = sorted((f for m in measures.values() for f in m["findings"]), key=lambda f: -f.severity)
    return Review(measures, scores, findings, meta)


# ---------------------------------------------------------------- loading

_MARK = "BRICKMAGINATION_PARTS:"


def _wrapper(target: Path, nonce: str) -> str:
    return (
        "import json, runpy\n"
        "from brickmagination.review import flat_parts\n"
        "def build():\n"
        f"    ns = runpy.run_path({str(target)!r}, run_name='build_script')\n"
        "    model = ns['build']()\n"
        f"    print({_MARK + nonce + ':'!r} + json.dumps(flat_parts(model)))\n"
        "    return model\n"
    )


def parts_from_script(script, palette=None, timeout: float = 120) -> tuple[list[dict], dict]:
    """Run a (model-written, untrusted) build script in engine.run_build_script's scrubbed subprocess and return
    (flat parts, engine report). Raises RuntimeError with the script's stderr if it did not produce a model."""
    from .engine import new_marker, report_from, run_build_script
    from .guard import check_file

    problem = check_file(script)  # the wrapper below is ours; the script it runs is not
    if problem:
        raise RuntimeError(problem)
    with tempfile.TemporaryDirectory() as tmp:
        wrapper = Path(tmp) / "review_wrapper.py"
        nonce, marker = new_marker(_MARK)  # the wrapper is ours and is not shown to the model; the nonce is only in this file
        wrapper.write_text(_wrapper(Path(script).resolve(), nonce))
        res = run_build_script(wrapper, palette, timeout=timeout, cwd=tmp, scrub_env=True, check_script=False)
    flat, _ = report_from(res.stdout, marker, res.exit_code)
    if not isinstance(flat, list):
        raise RuntimeError(f"build script did not produce a model (exit {res.exit_code}): {res.stderr[-800:]}")
    return flat, res.report or {}


def review(model_or_run_dir, brief: dict | None = None, *, cap: int | None = None, palette=None) -> Review:
    """Review an Assembly, a run directory (build.py + palette.json + brief.json) or a build script path."""
    meta: dict = {}
    if isinstance(model_or_run_dir, (str, Path)):
        path = Path(model_or_run_dir)
        folder = path if path.is_dir() else path.parent
        script = folder / "build.py" if path.is_dir() else path
        if palette is None and (folder / "palette.json").exists():
            palette = folder / "palette.json"
        if brief is None and (folder / "brief.json").exists():
            brief = json.loads((folder / "brief.json").read_text())
        flat, report = parts_from_script(script, palette)
        meta["source"] = str(path)
        meta["engine_ok"] = report.get("ok")
        if report.get("issues"):
            meta["engine_issues"] = report["issues"][:5]
    elif isinstance(model_or_run_dir, list):
        flat = model_or_run_dir
    else:
        flat = flat_parts(model_or_run_dir)
    return _compose(voxelise(flat), brief, cap, meta)


def improved(before, after, tolerance: float = 0.03) -> bool:
    """True if `after` is no materially worse on any shared score and clearly better on at least one.

    Takes Reviews or score dicts. 'overall' is ignored (it is a mix of the others). Symmetry only counts when the
    brief declared it, because it is only in `scores` then.
    """
    b = before.scores if isinstance(before, Review) else before
    a = after.scores if isinstance(after, Review) else after
    keys = [k for k in b if k in a and k != "overall"]
    if not keys:
        return False
    if any(a[k] < b[k] - tolerance for k in keys):
        return False
    return any(a[k] > b[k] + tolerance for k in keys)


# ---------------------------------------------------------------- CLI

def _label(p) -> str:
    path = Path(p)
    if path.is_dir():
        return f"{path.parent.name.split('compare-')[-1][:24]}/{path.name}"
    return path.stem


def _table(rows: list[tuple[str, Review]]) -> str:
    keys = ["overall", "symmetry", "depth", "proportions", "tidiness", "economy"]
    out = ["| build | " + " | ".join(keys) + " | parts |", "|---|" + "---|" * (len(keys) + 1)]
    for name, r in rows:
        out.append(f"| {name} | " + " | ".join(f"{r.scores[k]:.2f}" if k in r.scores else "-" for k in keys)
                   + f" | {r.measures['parts']['count']} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m brickmagination.review", description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="run directory (build.py, palette.json, brief.json) or build.py")
    ap.add_argument("--json", action="store_true", help="print the full review as JSON")
    ap.add_argument("--brief", help="brief.json to use instead of the one next to the build")
    ap.add_argument("--palette", help="palette.json to use instead of the one next to the build")
    ap.add_argument("--cap", type=int, help="part cap")
    ap.add_argument("--table", action="store_true", help="one score row per path")
    args = ap.parse_args(argv)
    brief = json.loads(Path(args.brief).read_text()) if args.brief else None
    results = []
    for p in args.paths:
        try:
            results.append((p, review(p, brief, cap=args.cap, palette=args.palette)))
        except RuntimeError as e:
            print(f"{p}: {e}", file=sys.stderr)
            return 1
    if args.table or (len(results) > 1 and not args.json):
        print(_table([(_label(p), r) for p, r in results]))
    elif args.json:
        print(json.dumps(results[0][1].to_dict() if len(results) == 1 else
                         {p: r.to_dict() for p, r in results}, indent=1))
    else:
        print(results[0][1].to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
