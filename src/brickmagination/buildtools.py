"""Pieces of the build loop that call no model: renders, the validity rule and the part cap.

Shared by the API loop (agent.py) and the Claude Code skill (skill.py), so both judge and render a build the same way.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from . import lpub

ANGLES = ("home", "front", "back", "left", "right", "top")
SEND_PX = 512  # renders are downscaled to this before being sent to the model


# --- rendering ---------------------------------------------------------------------------------------------------
def render(mpd: Path, out_png: Path, viewpoint: str = "home", size: int = 800, timeout: float = 60, tries: int = 2) -> None:
    """Render one view with the shared LPub3D runner (lock, timeout, retries). Raises RuntimeError on failure."""
    try:
        lpub.render_png(mpd.resolve(), out_png.resolve(), viewpoint=viewpoint, size=size, work=out_png.parent,
                        timeout=timeout, retries=tries - 1)
    except lpub.LPubError as e:
        raise RuntimeError(f"render unavailable right now: {str(e)[:300]}")


def sheet(images: list[tuple[str, Path]], px: int = SEND_PX) -> bytes:
    """Tile labelled images into one PNG (max 2 columns), each scaled to fit px x px."""
    from PIL import Image, ImageDraw

    ims = []
    for label, path in images:
        im = Image.open(path).convert("RGB")
        im.thumbnail((px, px))
        ImageDraw.Draw(im).text((6, 4), label, fill=(0, 0, 0))
        ims.append(im)
    cols = min(2, len(ims))
    rows = -(-len(ims) // cols)
    out = Image.new("RGB", (cols * px, rows * px), "white")
    for i, im in enumerate(ims):
        out.paste(im, ((i % cols) * px, (i // cols) * px))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def load_image(path: str | Path, max_side: int = 1024) -> tuple[str, bytes]:
    """Read a reference image as (mime, bytes), downscaled so a big photo does not cost many tokens."""
    from PIL import Image

    im = Image.open(path)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG")
    return "image/png", buf.getvalue()


def slugify(text: str, n: int = 32) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n].strip("-") or "run"


def is_valid(rep: dict | None, max_parts: int) -> bool:
    return bool(rep and rep["ok"] and rep["components"] == 1 and rep["parts"] <= max_parts)


HARD_CAP = 60  # ceiling offered to the brief model when no cap is given; the real cap then follows its target


def cap_from_brief(brief: dict | None, fallback: int = HARD_CAP, headroom: float = 1.15, limit: int | None = None) -> int:
    """Part cap that follows the brief's target_parts with ~15% headroom (fallback if the brief has no usable target).

    `limit` is the number of pieces the palette allows in total (a personal inventory); the cap never goes above it."""
    t = (brief or {}).get("target_parts")
    cap = fallback
    if isinstance(t, (int, float)) and not isinstance(t, bool) and t >= 4:
        cap = max(int(t) + 2, int(round(t * headroom)))
    return cap if limit is None else min(cap, limit)
