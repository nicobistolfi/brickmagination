"""Batched LPub3D renders: one launch writes one picture per step instead of one launch per picture.

`lpub3d -i out.png --from 1 --to N model.mpd` saves out01.png ... outNN.png, each the model up to that step, with
the same camera flags as a single render. Everything here raises BatchError when the launch does not produce
exactly the pictures asked for, so callers can fall back to per-picture renders.
"""

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from . import lpub


class BatchError(RuntimeError):
    pass


# Distinct, saturated stock LDraw colours cycled over steps; neighbouring steps never share one.
STEP_COLOURS = (4, 1, 2, 14, 5, 25, 3, 13)


def render_steps(mpd: Path, stem: str, count: int, *, work: Path, args: list[str], size: int, timeout: float = 180) -> list[Path]:
    """One launch: the first `count` steps of `mpd` as `<work>/<stem>NN.png`. Returns the files in step order."""
    for old in work.glob(f"{stem}*.png"):
        old.unlink()
    out = work / f"{stem}.png"
    scale = max(1, count // 20)  # a long run takes longer than one picture
    try:
        lpub.run(["--liblego", "-i", str(out), "-w", str(size), "-h", str(size), *args, "--from", "1", "--to", str(count), str(mpd)],
                 cwd=work, timeout=timeout * scale, retries=1)
    except lpub.LPubError as e:
        raise BatchError(str(e)) from e
    found = {}
    for p in work.glob(f"{stem}*.png"):
        m = re.fullmatch(re.escape(stem) + r"(\d+)\.png", p.name)
        if m and p.stat().st_size > 0:
            found[int(m.group(1))] = p
    if sorted(found) != list(range(1, count + 1)):
        raise BatchError(f"expected {count} step pictures, LPub3D wrote {len(found)}")
    return [found[n] for n in range(1, count + 1)]


def recolour_steps(mpd_text: str) -> str:
    """The same stepped model with every part coloured by its step (cycling STEP_COLOURS)."""
    out, k = [], 0
    for line in mpd_text.splitlines():
        if line.startswith("1 "):
            t = line.split()
            t[1] = str(STEP_COLOURS[k % len(STEP_COLOURS)])
            line = " ".join(t)
        elif line.strip() == "0 STEP":
            k += 1
        out.append(line)
    return "\n".join(out) + "\n"


def new_part_masks(coded: list[Path], *, threshold: int = 30) -> list[Image.Image | None]:
    """Per step, an 'L' mask of the pixels the step's parts changed, from the colour-coded cumulative renders.

    Step 1 is None (everything is new). A pixel that a new part covers changes colour because neighbouring steps
    never share a colour, so this also finds white parts in front of white parts.
    """
    masks: list[Image.Image | None] = [None]
    prev = np.asarray(Image.open(coded[0]).convert("RGBA")).astype(np.int16)
    for path in coded[1:]:
        cur = np.asarray(Image.open(path).convert("RGBA")).astype(np.int16)
        masks.append(Image.fromarray(((np.abs(cur - prev).max(2) > threshold) * 255).astype(np.uint8), "L"))
        prev = cur
    return masks


# ---------------------------------------------------------------- part thumbnails

def _runs(profile: np.ndarray, gap: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(profile)
    if not len(idx):
        return []
    runs, start, last = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - last > gap:
            runs.append((int(start), int(last) + 1))
            start = i
        last = i
    runs.append((int(start), int(last) + 1))
    return runs


def thumbnail_sheet(items: list[tuple[str, int, np.ndarray]], *, work: Path, timeout: float = 180, per_sheet: int = 16,
                    size: int = 4000) -> dict[tuple[str, int], Image.Image]:
    """Render parts in as few launches as possible and cut out one picture of each.

    `items` are (part stem, colour, (lo, hi) bounds in LDU). Parts are sorted by size and placed on a grid along
    the screen axes of the 'home' view, so a row of the grid is a horizontal band of the picture. The result maps
    (stem, colour) to an RGBA crop. Raises BatchError if any sheet does not split into the expected cells.
    """
    lon = math.radians(45)
    u = np.array([math.cos(lon), 0, -math.sin(lon)])
    v = np.array([math.sin(lon), 0, math.cos(lon)])
    ordered = sorted(items, key=lambda it: float(np.linalg.norm(it[2][1] - it[2][0])))
    result: dict[tuple[str, int], Image.Image] = {}
    for s in range(0, len(ordered), per_sheet):
        group = ordered[s:s + per_sheet]
        cols = math.ceil(math.sqrt(len(group)))
        pitch = 2.0 * max(float(np.linalg.norm(it[2][1] - it[2][0])) for it in group)
        lines = ["0 FILE m.ldr", "0 m", "0 Name: m.ldr"]
        cells = []
        for n, (stem, color, (lo, hi)) in enumerate(group):
            i, j = n % cols, n // cols
            pos = u * (i - (cols - 1) / 2) * pitch + v * (j - (cols - 1) / 2) * pitch - (lo + hi) / 2
            lines.append(f"1 {color} {pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f} 1 0 0 0 1 0 0 0 1 {stem}.dat")
            cells.append((j, i))
        lines.append("0 NOFILE")
        mpd, png = work / f"parts_{s}.mpd", work / f"parts_{s}.png"
        mpd.write_text("\n".join(lines) + "\n")
        try:
            lpub.run(["--liblego", "-i", str(png), "-w", str(size), "-h", str(size), "--viewpoint", "home", str(mpd)],
                     cwd=work, expect=png, timeout=timeout, retries=1)
        except lpub.LPubError as e:
            raise BatchError(str(e)) from e
        img = Image.open(png).convert("RGBA")
        alpha = np.asarray(img)[..., 3] > 8
        # perspective tilts the grid rows, but columns stay apart: split by column first, then by row inside each
        columns = _runs(alpha.any(0), gap=size // 250)
        cols_used = sorted({i for _, i in cells})
        if len(columns) != len(cols_used):
            raise BatchError(f"thumbnail sheet has {len(columns)} columns, expected {len(cols_used)}")
        for (x0, x1), i in zip(columns, cols_used):
            members = sorted((j, n) for n, (j, ii) in enumerate(cells) if ii == i)
            spans = _runs(alpha[:, x0:x1].any(1), gap=size // 250)
            if len(spans) != len(members):
                raise BatchError(f"thumbnail column has {len(spans)} parts, expected {len(members)}")
            for (_, n), (y0, y1) in zip(members, spans):
                crop = img.crop((x0, y0, x1, y1))
                box = crop.getbbox()
                result[(group[n][0], group[n][1])] = crop.crop(box) if box else crop
    return result
