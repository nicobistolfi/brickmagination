"""Built-in "basic" palette: plain geometric parts in common colours, in BRICKAGENT_SET format.

The family and colour definitions live in the packaged data/basic_palette.toml. The same definitions are
meant to act as filters when a palette is later built from real set inventories.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from importlib import resources
from pathlib import Path

DEFAULT_CONFIG_NAME = "basic_palette.toml"  # shipped inside the package: src/brickmagination/data/
DEFAULT_PERSONAL = Path("inventory") / "palette.json"  # where `bmag inventory` writes; git-ignored


def load_config(path: str | Path | None = None) -> dict:
    """Parse the palette config: {'colours': [...], 'families': {name: {'parts': [[stem, name], ...]}}}."""
    if path:
        with open(path, "rb") as f:
            return tomllib.load(f)
    return tomllib.loads(resources.files("brickmagination").joinpath("data", DEFAULT_CONFIG_NAME).read_text("utf-8"))


def build_palette(
    stock: int | None = None,
    colours: list[str] | None = None,
    families: list[str] | None = None,
    config: dict | None = None,
) -> dict[str, dict[str, int | None]]:
    """{part stem: {colour name: max count or None}}. stock caps every part/colour pair; None is unlimited."""
    config = config or load_config()
    if stock is not None and stock < 1:
        raise ValueError("stock must be a positive integer or None")
    chosen = list(config["colours"] if colours is None else colours)
    known = config["families"]
    wanted = list(known if families is None else families)
    if unknown := [f for f in wanted if f not in known]:
        raise KeyError(f"unknown families {unknown}; choose from {list(known)}")
    if colours is not None:  # Fail early on a name the engine would not accept.
        from brickagent import color

        for c in chosen:
            color(c)
    return {stem: {c: stock for c in chosen} for f in wanted for stem, _ in known[f]["parts"]}


def write_palette(path: str | Path, **kwargs) -> Path:
    """Write a palette as JSON for the BRICKAGENT_SET environment variable."""
    path = Path(path)
    path.write_text(json.dumps(build_palette(**kwargs), indent=1))
    return path


def _height(stem: str) -> int:
    """Body height in plates (studs excluded), from the engine's bounds."""
    from brickagent import measure

    lo, hi = measure(stem)
    top = 0 if lo[1] == -4 else lo[1]  # A -4 LDU top is the stud, not the body.
    return round((hi[1] - top) / 8)


def resolve_palette_path(spec: str | Path) -> Path:
    """`mine` means the default output of `bmag inventory`; anything else is a path. Must exist."""
    path = DEFAULT_PERSONAL if str(spec) == "mine" else Path(spec)
    if not path.is_file():
        hint = " Make it with `bmag inventory --sets <set numbers>`." if str(spec) == "mine" else ""
        raise FileNotFoundError(f"palette file not found: {path}.{hint}")
    return path


def load_palette(path: str | Path) -> dict[str, dict[str, int | None]]:
    """Read a palette.json written by `bmag inventory` or write_palette, and check the engine accepts every entry.

    This is the same file the engine reads through BRICKAGENT_SET, so a file that loads here is one the engine will take.
    """
    from brickagent import color

    from .inventory import engine_stems

    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON object of part -> colour -> count")
    supported = engine_stems()
    for stem, cols in data.items():
        if stem not in supported:
            raise ValueError(f"{path}: part {stem!r} is not one the engine can place")
        if not isinstance(cols, dict) or not cols:
            raise ValueError(f"{path}: part {stem!r} needs a {{colour: count}} object")
        for c, n in cols.items():
            color(c)  # KeyError names an unknown colour
            if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
                raise ValueError(f"{path}: {stem} in {c} has count {n!r}; use a positive whole number")
    return data


def palette_for(stock: int | None = None, palette: str | Path | None = None) -> dict[str, dict[str, int | None]]:
    """The palette a run uses: the personal file if given (with --stock N as an extra cap), else the basic palette."""
    if palette is None:
        return build_palette(stock)
    if stock is not None and stock < 1:
        raise ValueError("stock must be a positive integer or None")
    data = load_palette(resolve_palette_path(palette))
    if stock is None:
        return data
    return {s: {c: (stock if n is None else min(n, stock)) for c, n in cols.items()} for s, cols in data.items()}


def pieces_available(palette: dict) -> int | None:
    """Total pieces the palette allows, or None when any count is unlimited."""
    counts = [n for cols in palette.values() for n in cols.values()]
    return None if any(n is None for n in counts) else sum(counts)


def write_palette_data(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.write_text(json.dumps(data, indent=1))
    return path


def _name(stem: str) -> str:
    from brickagent import name

    return name(stem)


def summary(palette: dict, config: dict | None = None, owned: bool | None = None) -> str:
    """Compact text for a model prompt: families, parts with footprint (studs) and height (plates), colours, stock."""
    config = config or load_config()
    names = {stem: name for f in config["families"].values() for stem, name in f["parts"]}
    colours = sorted({c for v in palette.values() for c in v})
    counts = {n for v in palette.values() for n in v.values()}
    if owned is None:  # a personal inventory has real counts and is not the same colour grid for every part
        owned = None not in counts and (len(counts) > 1 or len({tuple(sorted(v)) for v in palette.values()}) > 1)
    stock = "unlimited of each part and colour" if counts <= {None} else f"at most {max(n for n in counts if n)} of each part per colour"
    lines = [
        "Parts (LDraw number, name with stud footprint, h = height in plates; a brick is h3; studs not counted):"
    ]
    for fam, spec in config["families"].items():
        items = [f"{s} {n} h{_height(s)}" for s, n in spec["parts"] if s in palette]
        if items:
            lines.append(f"{fam}: " + "; ".join(items))
    other = [s for s in palette if s not in names]  # parts outside the basic list (only with --shapes all)
    if other:
        lines.append("other: " + "; ".join(f"{s} {_name(s)} h{_height(s)}" for s in sorted(other)))
    lines.append("Colours: " + ", ".join(colours))
    if owned:
        total = pieces_available(palette)
        lines.append(f"Stock: only the pieces you own. Total pieces available: {total}. Never use more of a part in a colour "
                     "than is listed; a part or colour not listed is not available.")
        lines.append("Owned (part: colour count, ...):")
        for s in sorted(palette, key=lambda s: -sum(palette[s].values())):
            lines.append(f"{s}: " + ", ".join(f"{c} {n}" for c, n in sorted(palette[s].items(), key=lambda kv: -kv[1])))
    else:
        lines.append(f"Stock: {stock}; {len(palette)} parts.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write the basic palette in BRICKAGENT_SET format.")
    ap.add_argument("--out", default="palette.json")
    ap.add_argument("--stock", type=int, default=None, help="cap every part/colour at N (default unlimited)")
    ap.add_argument("--colours", default=None, help="comma-separated colour names (default: config list)")
    ap.add_argument("--families", default=None, help="comma-separated family names (default: all)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    config = load_config(a.config)
    palette = build_palette(
        a.stock,
        a.colours.split(",") if a.colours else None,
        a.families.split(",") if a.families else None,
        config,
    )
    Path(a.out).write_text(json.dumps(palette, indent=1))
    print(summary(palette, config))


if __name__ == "__main__":
    main()
