"""Turn a checked model into an instruction PDF: step order, LDraw with fixed camera, LPub3D render, cover page."""

import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from itertools import product
from pathlib import Path

import brickagent
import numpy as np
from brickagent import Placed, catalog
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from pypdf import PdfReader, PdfWriter

from . import lpub, lpub_batch
from .progress import say, seconds

RENDER = 1600  # side of the square step renders in pixels
DEFAULT_CAP = 8
EPS = 0.5  # LDU tolerance when comparing heights


# ---------------------------------------------------------------- step ordering

@dataclass(frozen=True)
class Step:
    parts: tuple[int, ...]  # indices into the flat part list, in placement order
    layer: int  # which height layer this step belongs to (0 = lowest)


def _bounds(p: Placed) -> np.ndarray:
    box = np.array([p.pose(c) for c in product(*zip(*catalog.measure(p.stem)))])
    return np.stack((box.min(0), box.max(0)))  # (lo, hi); +y is down, so hi[1] is the bottom of the part


def order_steps(model, cap: int = DEFAULT_CAP) -> tuple[tuple[Placed, ...], list[Step]]:
    """Group the parts of `model` (an Assembly) into build steps, lowest first.

    A part is ordered by its bottom height, and every connection to a part beneath it forces it later, so a
    part never precedes one it rests on. Layers are never mixed in one step. Within a layer, parts are chained
    by distance so each step is a compact cluster of at most `cap` parts.
    """
    flat = brickagent.parts(model)
    box = [_bounds(p) for p in flat]
    bottom = np.array([b[1][1] for b in box])
    centre = np.array([(b[0] + b[1])[[0, 2]] / 2 for b in box]) if flat else np.zeros((0, 2))

    # layer index from bottom height, rounded to the tolerance; larger y is lower
    keys = sorted({round(float(v) / EPS) for v in bottom}, reverse=True)
    layer_of = [keys.index(round(float(v) / EPS)) for v in bottom]

    touching = [set() for _ in flat]  # parts joined to each part by a connection
    for e in brickagent.connections(model).edges:
        touching[int(e["a"])].add(int(e["b"]))
        touching[int(e["b"])].add(int(e["a"]))

    steps: list[Step] = []
    for layer in range(len(keys)):
        left = [i for i in range(len(flat)) if layer_of[i] == layer]
        left.sort(key=lambda i: (centre[i][1], centre[i][0]))
        # near-even groups (sizes differ by at most one, none above cap), so no tiny remainder
        size = -(-len(left) // -(-len(left) // cap)) if left else cap
        groups = []
        while left:
            group = [left.pop(0)]
            while left and len(group) < size:
                mid = centre[group].mean(0)
                nxt = min(left, key=lambda i: float(np.hypot(*(centre[i] - mid))))
                left.remove(nxt)
                group.append(nxt)
            groups.append(group)
        # a layer of one or two parts joins the previous step when nothing in it connects to that step
        if groups and len(groups) == 1 and len(groups[0]) <= 2 and steps:
            prev = set(steps[-1].parts)
            if len(prev) + len(groups[0]) <= cap and not any(touching[i] & prev for i in groups[0]):
                steps[-1] = Step((*steps[-1].parts, *groups[0]), layer)
                continue
        steps.extend(Step(tuple(g), layer) for g in groups)
    return flat, steps


# ---------------------------------------------------------------- LDraw emit

def emit_mpd(flat: tuple[Placed, ...], steps: list[Step], title: str, *, angles=(30, 45), scale: float | None = None,
             with_steps: bool = True) -> str:
    """MPD text with `0 STEP` between steps and a fixed camera so every page shares one angle and scale."""
    lines = ["0 FILE model.ldr", f"0 {title}", "0 Name: model.ldr", f"0 !LPUB ASSEM CAMERA_ANGLES GLOBAL {angles[0]} {angles[1]}"]
    if scale:
        lines.append(f"0 !LPUB ASSEM MODEL_SCALE GLOBAL {scale}")
    for step in steps:
        for i in step.parts:
            p = flat[i]
            nums = [f"{v:.6f}".rstrip("0").rstrip(".") or "0" for v in (*p.pos, *p.rot)]
            lines.append(f"1 {p.color} {' '.join('0' if n == '-0' else n for n in nums)} {p.stem}.dat")
        if with_steps:
            lines.append("0 STEP")
    return "\n".join(lines) + "\n0 NOFILE\n"


def count_parts(mpd_text: str) -> int:
    return sum(1 for line in mpd_text.splitlines() if line.startswith("1 "))


def count_steps(mpd_text: str) -> int:
    return sum(1 for line in mpd_text.splitlines() if line.strip() == "0 STEP")


# ---------------------------------------------------------------- cover page

_COLORS = json.loads((files("brickagent") / "_data" / "v1" / "colors.json").read_text())["colors"]
_BY_CODE = {c["code"]: c for c in _COLORS}


def colour_name(code: int) -> str:
    return _BY_CODE.get(code, {}).get("name", str(code)).replace("_", " ").title()


def colour_hex(code: int) -> str:
    return _BY_CODE.get(code, {}).get("hex", "#CCCCCC")


def parts_list(flat) -> list[tuple[str, int, int]]:
    """(part name, colour code, count), most numerous first."""
    counts = Counter((p.stem, p.color) for p in flat)
    rows = [(brickagent.name(stem), color, n) for (stem, color), n in counts.items()]
    return sorted(rows, key=lambda r: (-r[2], r[0], r[1]))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size, index=1 if bold and path.endswith(".ttc") else 0)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _fit(path: Path, box: int) -> Image.Image:
    """Load a render, flatten onto white, crop to the model, and scale to fit a square `box`."""
    img = Image.open(path).convert("RGBA")
    flat = Image.new("RGB", img.size, "white")
    flat.paste(img, mask=img.split()[3])
    diff = ImageChops.difference(flat, Image.new("RGB", flat.size, "white")).getbbox()
    if diff:
        pad = 12
        flat = flat.crop((max(diff[0] - pad, 0), max(diff[1] - pad, 0), min(diff[2] + pad, flat.width),
                          min(diff[3] + pad, flat.height)))
    flat.thumbnail((box, box))
    return flat


def compose_cover(title: str, views: dict[str, Path], rows: list[tuple[str, int, int]], out: Path, *,
                  reference: Path | None = None, size: tuple[int, int] = (1240, 1754)) -> Path:
    """Cover page: title, hero view beside the reference image (if any), two more angles, then the parts list."""
    W, H = size
    page = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(page)

    def centred(text: str, y: int, font, fill="#1a1a1a", cx: int = W // 2):
        w = draw.textlength(text, font=font)
        draw.text((cx - w / 2, y), text, font=font, fill=fill)

    centred(title, int(H * 0.03), _font(64, bold=True))
    names = list(views)
    hero, others = names[0], names[1:]

    top = int(H * 0.11)
    hero_box = int(W * (0.44 if reference else 0.66))
    if reference:
        for cx, img, caption in ((W * 0.27, _fit(reference, hero_box), "Reference"),
                                 (W * 0.73, _fit(views[hero], hero_box), "Model")):
            page.paste(img, (int(cx - img.width / 2), top + (hero_box - img.height) // 2))
            centred(caption, top + hero_box + 6, _font(28), "#555555", int(cx))
    else:
        img = _fit(views[hero], hero_box)
        page.paste(img, ((W - img.width) // 2, top + (hero_box - img.height) // 2))

    small = int(W * 0.3)
    row = top + hero_box + 56
    if others:
        gap = W // (len(others) + 1)
        for k, name in enumerate(others, 1):
            img = _fit(views[name], small)
            page.paste(img, (gap * k - img.width // 2, row + (small - img.height) // 2))
            centred(name.title(), row + small + 4, _font(26), "#555555", gap * k)

    y = row + small + 64
    centred("Parts", y, _font(40, bold=True))
    y += 64
    font, line = _font(26), 40
    room = (H - y - 40) // line
    columns = 1 if len(rows) <= room else 2
    per = -(-len(rows) // columns)
    colw = (W - 160) // columns
    for k, (name, code, n) in enumerate(rows):
        x = 80 + (k // per) * colw
        yy = y + (k % per) * line
        draw.rectangle((x, yy + 4, x + 28, yy + 32), fill=colour_hex(code), outline="#333333")
        label = f"{n} x  {name}  ({colour_name(code)})"
        while draw.textlength(label, font=font) > colw - 60 and len(name) > 12:  # keep within its column
            name = name[:-4].rstrip() + "..." if not name.endswith("...") else name[:-7].rstrip() + "..."
            label = f"{n} x  {name}  ({colour_name(code)})"
        draw.text((x + 44, yy), label, font=font, fill="#1a1a1a")
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)
    return out


def prepend_cover(cover_png: Path, pdf: Path) -> int:
    """Put the cover image in front of the instruction pages, in place. Returns the page count."""
    reader = PdfReader(str(pdf))
    first = reader.pages[0].mediabox if reader.pages else None
    cover_pdf = cover_png.with_suffix(".pdf")
    Image.open(cover_png).save(cover_pdf, "PDF", resolution=150)
    writer = PdfWriter()
    cover_page = writer.add_page(PdfReader(str(cover_pdf)).pages[0])
    if first is not None:  # scale the cover to the instruction page size
        w, h = float(first.width), float(first.height)
        cw, ch = float(cover_page.mediabox.width), float(cover_page.mediabox.height)
        cover_page.scale_by(min(w / cw, h / ch))
    for page in reader.pages:
        writer.add_page(page)
    tmp = pdf.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf)
    cover_pdf.unlink(missing_ok=True)
    return len(writer.pages)


# ---------------------------------------------------------------- own booklet (default backend)

def fixed_camera(flat, angles=(30, 45), fov: float = 30) -> list[str]:
    """LPub3D arguments for one camera that frames the whole finished model, used for every step."""
    box = np.array([_bounds(p) for p in flat])
    lo, hi = box[:, 0].min(0), box[:, 1].max(0)
    centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    lat, lon = (math.radians(a) for a in angles)
    direction = np.array([math.cos(lat) * math.sin(lon), -math.sin(lat), math.cos(lat) * math.cos(lon)])
    pos = centre + direction * radius / math.sin(math.radians(fov / 2)) * 1.05
    nums = [*pos, *centre, 0, -1, 0]
    return ["--fov", str(fov), "--camera-position-ldraw", *[f"{v:.1f}" for v in nums]]


def _flatten(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    out = Image.new("RGB", img.size, "white")
    out.paste(img, mask=img.split()[3])
    return out


def _ink_box(img: Image.Image):
    return ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()


def fade_old(render: Image.Image, new_only: Image.Image | None, *, fade: float = 0.58) -> Image.Image:
    """Keep this step's new parts in full colour and wash everything else toward white, with a thin outline.

    `new_only` is a render of just the new parts at the same fixed camera, so its opaque pixels are exactly the
    new parts (a plain diff against the last step misses white bricks on a white wall).
    """
    if new_only is None:
        return render
    mask = new_only.split()[3].point(lambda v: 255 if v > 8 else 0).filter(ImageFilter.MaxFilter(3))
    washed = Image.blend(render, Image.new("RGB", render.size, "white"), fade)
    out = Image.composite(render, washed, mask)
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask)
    return Image.composite(Image.new("RGB", render.size, "#222222"), out, edge.point(lambda v: 255 if v > 0 else 0))


def part_thumbnail(stem: str, color: int, cache: Path, work: Path, timeout: float) -> tuple[Image.Image, float]:
    """A small render of one part in its colour, cached on disk per part and colour. Returns (image, seconds)."""
    png = cache / f"{stem}_{color}.png"
    seconds = 0.0
    if not png.exists():
        say("instructions", f"part {stem} (colour {colour_name(color)}) was not in the batch: rendering it alone...", "debug")
        cache.mkdir(parents=True, exist_ok=True)
        one = work / f"part_{stem}_{color}.mpd"
        one.write_text(f"0 FILE p.ldr\n0 p\n1 {color} 0 0 0 1 0 0 0 1 0 0 0 1 {stem}.dat\n0 NOFILE\n")
        raw = work / f"part_{stem}_{color}.png"
        seconds = lpub.render_png(one, raw, viewpoint="home", size=400, work=work, timeout=timeout).seconds
        img = _flatten(raw)
        box = _ink_box(img)
        img.crop(box).save(png)
    return Image.open(png).convert("RGB"), seconds


def _batch_step_renders(flat, steps, title, camera, work: Path, timeout: float):
    """Two launches for the whole booklet: the cumulative model per step, and the same model with every step in its
    own colour, whose change from one step to the next marks the new parts. Returns (renders, masks, seconds)."""
    n = len(steps)
    text = emit_mpd(flat, steps, title)
    cum = work / "steps_cum.mpd"
    cum.write_text(text)
    coded = work / "steps_coded.mpd"
    coded.write_text(lpub_batch.recolour_steps(text))
    t0 = time.perf_counter()
    pngs = lpub_batch.render_steps(cum, "cum", n, work=work, args=camera, size=RENDER, timeout=timeout)
    coded_pngs = lpub_batch.render_steps(coded, "coded", n, work=work, args=camera, size=RENDER, timeout=timeout)
    seconds = time.perf_counter() - t0
    renders = [_flatten(p) for p in pngs]
    masks = lpub_batch.new_part_masks(coded_pngs)
    news = [None if m is None else _mask_image(m) for m in masks]
    return renders, news, seconds


def _mask_image(mask: Image.Image) -> Image.Image:
    """The mask as an RGBA picture whose alpha is the mask, the shape fade_old reads."""
    img = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    img.putalpha(mask)
    return img


def _single_step_renders(flat, steps, title, camera, work: Path, timeout: float):
    """One launch per picture: the model up to each step, and each step's parts alone."""
    renders, news, seconds = [], [], []
    for n, step in enumerate(steps, 1):
        say("instructions", f"  step picture {n}/{len(steps)}...")
        mpd = work / f"step_{n}.mpd"
        mpd.write_text(emit_mpd(flat, steps[:n], title, with_steps=False))
        png = work / f"step_{n}.png"
        r = lpub.run(["--liblego", "-i", str(png), "-w", str(RENDER), "-h", str(RENDER), *camera, str(mpd)], cwd=work,
                     expect=png, timeout=timeout)
        seconds.append(r.seconds)
        renders.append(_flatten(png))
        if n == 1:  # everything is new on the first page
            news.append(None)
            continue
        only = work / f"new_{n}.mpd"
        only.write_text(emit_mpd(flat, [step], title, with_steps=False))
        onlypng = work / f"new_{n}.png"
        seconds[-1] += lpub.run(["--liblego", "-i", str(onlypng), "-w", str(RENDER), "-h", str(RENDER), *camera,
                                 str(only)], cwd=work, expect=onlypng, timeout=timeout).seconds
        news.append(Image.open(onlypng).convert("RGBA"))
    return renders, news, seconds


def _prime_thumbnails(flat, steps, cache: Path, work: Path, timeout: float) -> float:
    """Fill the part cache for every (part, colour) the booklet needs, in a few sheet launches. Seconds spent.

    Anything the sheet cannot produce is left for part_thumbnail to render one at a time."""
    need = sorted({(flat[i].stem, flat[i].color) for step in steps for i in step.parts})
    todo = [(s, c) for s, c in need if not (cache / f"{s}_{c}.png").exists()]
    if not todo:
        say("instructions", f"part pictures: all {len(need)} already cached")
        return 0.0
    say("instructions", f"rendering {len(todo)} part picture(s) for the parts lists ({len(need) - len(todo)} cached)...")
    t0 = time.perf_counter()
    try:
        items = [(s, c, tuple(np.array(v, float) for v in catalog.measure(s))) for s, c in todo]
        sheet = lpub_batch.thumbnail_sheet(items, work=work, timeout=timeout)
    except (lpub_batch.BatchError, OSError, KeyError, ValueError) as e:
        say("instructions", f"batch part pictures failed ({e}); rendering parts one at a time", "warning")
        return time.perf_counter() - t0
    missing = len(todo) - len(sheet)
    if missing:
        say("instructions", f"the batch made {len(sheet)} of {len(todo)} part pictures; the other {missing} are rendered "
                            "one at a time while the pages are laid out (a few seconds each)", "warning")
    cache.mkdir(parents=True, exist_ok=True)
    for (s, c), img in sheet.items():
        white = Image.new("RGB", img.size, "white")
        white.paste(img, mask=img.split()[3])
        white.save(cache / f"{s}_{c}.png")
    return time.perf_counter() - t0


def build_booklet(flat, steps, title: str, cover_png: Path, pdf: Path, out: Path, work: Path, *, angles, timeout: float,
                  size=(1240, 1754)) -> dict:
    """Render each step through LPub3D's fast image path with one fixed camera and compose the pages ourselves.

    Parts from earlier steps are washed toward white; the parts added in this step keep their true colour.
    """
    W, H = size
    camera = fixed_camera(flat, angles)
    timings = {"steps": []}
    say("instructions", f"rendering {len(steps)} step pictures in one LPub3D batch...")
    t0 = time.perf_counter()
    try:
        renders, news, batch_seconds = _batch_step_renders(flat, steps, title, camera, work, timeout)
        timings["steps"] = [batch_seconds]
        timings["batched"] = True
        say("instructions", f"step pictures done in {seconds(time.perf_counter() - t0)}")
    except (lpub_batch.BatchError, OSError) as e:  # wrong picture count or a failed launch: do it one picture at a time
        say("instructions", f"batch step render failed ({e}); falling back to one LPub3D launch per picture", "warning")
        renders, news, timings["steps"] = _single_step_renders(flat, steps, title, camera, work, timeout)
        timings["batched"] = False
    boxes = [b for b in map(_ink_box, renders) if b]
    pad = 24
    union = (max(min(b[0] for b in boxes) - pad, 0), max(min(b[1] for b in boxes) - pad, 0),
             min(max(b[2] for b in boxes) + pad, RENDER), min(max(b[3] for b in boxes) + pad, RENDER))

    cache = out / ".part_cache"
    timings["parts"] = 0.0
    timings["parts"] += _prime_thumbnails(flat, steps, cache, work, timeout)
    big, small, label = _font(120, True), _font(30), _font(34, True)
    pages = [Image.open(cover_png).convert("RGB").resize(size)]
    layouts = []
    for n, step in enumerate(steps, 1):
        kinds = Counter((flat[i].stem, flat[i].color) for i in step.parts)
        layouts.append((kinds, -(-len(kinds) // ((W - 260 - 60) // 200))))
    free = min(H - (50 + rows * 240 + 20) - 100 for _, rows in layouts)
    # one scale for every step, from the smallest free area (the parts strip varies by step)
    scale = min((W - 120) / (union[2] - union[0]), free / (union[3] - union[1]))
    say("instructions", f"laying out {len(steps) + 1} pages...")
    for n, (step, render) in enumerate(zip(steps, renders), 1):
        parts_in_step, rows = layouts[n - 1]
        say("instructions", f"  page {n + 1}/{len(steps) + 1} (step {n})")
        page = Image.new("RGB", size, "white")
        d = ImageDraw.Draw(page)
        d.text((60, 40), str(n), font=big, fill="#1a1a1a")
        x0, y, cell = 260, 50, 200
        per_row = (W - x0 - 60) // cell
        d.rectangle((x0 - 20, y - 20, W - 40, y + rows * (cell + 40) - 10), outline="#333333", width=4)
        for k, ((stem, color), count) in enumerate(sorted(parts_in_step.items())):
            thumb, secs = part_thumbnail(stem, color, cache, work, timeout)
            timings["parts"] += secs
            thumb.thumbnail((cell - 40, cell - 70))
            cx, cy = x0 + (k % per_row) * cell, y + (k // per_row) * (cell + 40)
            page.paste(thumb, (cx + (cell - 40 - thumb.width) // 2, cy + (cell - 70 - thumb.height) // 2))
            d.text((cx + 10, cy + cell - 66), f"{count}x", font=label, fill="#1a1a1a")
        top = y + rows * (cell + 40) + 20
        view = fade_old(render, news[n - 1]).crop(union)
        view = view.resize((round(view.width * scale), round(view.height * scale)), Image.LANCZOS)
        page.paste(view, ((W - view.width) // 2, top + (H - top - 100 - view.height) // 2))
        d.text((W - 90, H - 70), str(n + 1), font=small, fill="#555555")
        pages.append(page)
    say("instructions", f"writing {pdf.name}...")
    pages[0].save(pdf, "PDF", resolution=150, save_all=True, append_images=pages[1:])
    timings["total_pages"] = len(pages)
    return timings


# ---------------------------------------------------------------- entry point

def make_instructions(model, out_dir, title: str, reference_image=None, *, cap: int = DEFAULT_CAP,
                      angles=(30, 45), scale: float | None = None,
                      views=("home", "front", "back"), timeout: float = 180, keep_work: bool = False,
                      backend: str = "own") -> dict:
    """Build `<out_dir>/<slug>.mpd`, `_cover.png` and `_instructions.pdf` from a checked model.

    Returns the paths plus the step count, page count and LPub3D timings in seconds.
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower() or "model"
    work = out / f".work_{slug}"
    work.mkdir(exist_ok=True)

    flat, steps = order_steps(model, cap)
    say("instructions", f"{len(flat)} parts split into {len(steps)} building steps")
    mpd = out / f"{slug}.mpd"
    text = emit_mpd(flat, steps, title, angles=angles, scale=scale)
    mpd.write_text(text)
    stepped = work / "model.mpd"  # LPub3D litters its folder with LPub3D/ and logs, so run it from the work dir
    stepped.write_text(text)
    full = work / "full.mpd"  # same model without step breaks, for the finished-model views
    full.write_text(emit_mpd(flat, steps, title, angles=angles, scale=scale, with_steps=False))

    timings, pngs = {}, {}
    for k, view in enumerate(views, 1):
        say("instructions", f"rendering cover picture {k}/{len(views)} ({view})...")
        pngs[view] = work / f"view_{view}.png"
        timings[f"render_{view}"] = lpub.render_png(full, pngs[view], viewpoint=view, work=work, timeout=timeout).seconds
    pdf = out / f"{slug}_instructions.pdf"
    cover = out / f"{slug}_cover.png"
    ref = Path(reference_image) if reference_image else None
    if backend == "own":
        compose_cover(title, pngs, parts_list(flat), cover, reference=ref)
        booklet = build_booklet(flat, steps, title, cover, pdf, out, work, angles=angles, timeout=timeout)
        timings.update({"step_renders": booklet["steps"], "part_thumbnails": booklet["parts"]})
        pages = booklet["total_pages"]
    else:  # LPub3D's own exporter; never pass fade flags (they persist in the user's LPub3D preferences)
        timings["pdf"] = lpub.export_pdf(stepped, pdf, work=work, timeout=timeout).seconds
        page = PdfReader(str(pdf)).pages[0].mediabox
        compose_cover(title, pngs, parts_list(flat), cover, reference=ref,
                      size=(1240, round(1240 * float(page.height) / float(page.width))))
        pages = prepend_cover(cover, pdf)
    if not keep_work:
        lpub.clean(work)
    return {"mpd": mpd, "pdf": pdf, "cover": cover, "steps": len(steps), "pages": pages, "parts": len(flat),
            "seconds": timings}


def main(argv: list[str] | None = None) -> None:
    from .samples import house

    argv = sys.argv[1:] if argv is None else argv
    out_dir = Path(argv[0]) if argv else Path("output")
    model = house()
    brickagent.check(model)
    info = make_instructions(model, out_dir, "Cottage")
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in info.items()}, indent=2))


if __name__ == "__main__":
    main()
