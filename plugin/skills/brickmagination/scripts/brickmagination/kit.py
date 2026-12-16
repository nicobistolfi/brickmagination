"""Grid placement helper for build scripts: place a part by stud cell and plate level.

Wraps Assembly.add with a pose computed from the engine's own part bounds, so parts land exactly on the stud
grid (which is what makes `add` connect, see docs/findings-phase0.md). Everything is still checked by the engine.
"""

from __future__ import annotations

import numpy as np
import brickagent
from brickagent import UP, Assembly, Occurrence, measure, move, resolve, spin

STUD, PLATE = 20, 8


def _stem(part: str) -> str:
    return resolve(part) if not isinstance(part, str) or not part.isdigit() else part


def footprint(part: str, rot: int = 0) -> tuple[int, int]:
    """(width along x, depth along z) in studs after turning the part `rot` degrees (0, 90, 180, 270)."""
    lo, hi = measure(part)
    w, d = round((hi[0] - lo[0]) / STUD), round((hi[2] - lo[2]) / STUD)
    return (d, w) if rot % 180 else (w, d)


def put(model: Assembly, part: str, x: int, z: int, level: int, *, rot: int = 0, color) -> Occurrence:
    """Place `part` with its lowest-x / lowest-z corner on stud cell (x, z), bottom face `level` plates above the ground.

    Footprint then covers cells x .. x+width-1 and z .. z+depth-1 (see `footprint`). One brick is 3 plates tall, so a
    brick on a brick is level + 3. `rot` turns the part about the vertical axis (counter-clockwise seen from above is
    positive in the engine's frame; use footprint(part, rot) to know the covered cells). Sloped parts: the slope
    rises toward the part's local +x end... check with a render and use rot to aim it.
    """
    lo, hi = measure(part)
    r = spin(UP, rot)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    world = corners @ np.reshape(r.rot, (3, 3)).T
    t = (x * STUD - world[:, 0].min(), -level * PLATE - world[:, 1].max(), z * STUD - world[:, 2].min())
    return model.add(part, pose=move(*t) @ r, color=color)


def connectors(part: str) -> dict[str, int]:
    """Connector kinds a part has, e.g. {'hole': 8, 'tube': 3, 'stud': 8}. Kinds differ per part (a round 1x1 has
    clip/socket/tube/open, no hole), so look before using `attach`."""
    out: dict[str, int] = {}
    for c in brickagent.connectors(_stem(part)):
        out[c.type] = out.get(c.type, 0) + 1
    return out


def stack(model: Assembly, part: str, onto: Occurrence, *, color, onto_index: int = 0, yaw: float = 0,
          slide: float = 0, by: tuple[str, int] | None = None) -> Occurrence:
    """Put `part` on top of the placed part `onto` by joining one of its upward studs (solid `stud` or hollow `open`,
    counted in that order, `onto_index` picks which) to the new part's underside (`hole`, else `tube`; `by=("tube", 0)`
    overrides). For anything not on the stud grid (masts, yards, stacked round parts). Returns the new Occurrence, so
    stacks chain: `top = stack(m, "3062b", top, color="tan")`. `yaw` turns it about the stud, in degrees. Raises
    ValueError naming the connectors that do exist if the two parts cannot be joined."""
    ups = [c for kind in ("stud", "open") for c in onto.connectors() if c.type == kind]
    if not ups:
        raise ValueError(f"cannot stack on {onto.what}: it has no upward stud or open stud; its connectors: "
                         f"{connectors(onto.what)}")
    if not 0 <= onto_index < len(ups):
        raise ValueError(f"onto_index {onto_index}: {onto.what} has {len(ups)} upward studs "
                         f"({', '.join(c.address for c in ups)})")
    target = ups[onto_index]
    own = connectors(part)
    if by is None:
        kind = next((k for k in ("hole", "tube") if k in own), None)
        if kind is None:
            raise ValueError(f"cannot stack {part}: it has no hole or tube underneath; its connectors: {own}")
        by = (kind, 0)
    elif by[0] not in own or not 0 <= by[1] < own[by[0]]:
        raise ValueError(f"{part} has no {by[0]}[{by[1]}]; its connectors: {own}")
    src = brickagent.connectors(_stem(part), by[0])[by[1]]
    if not brickagent.compatible(target, src):
        raise ValueError(f"{target.address} of {onto.what} does not mate with {by[0]}[{by[1]}] of {part} "
                         f"(its connectors: {own}); try by=(<other kind>, 0)")
    return model.attach(part, to=target, by=by, yaw=yaw, slide=slide, color=color)
