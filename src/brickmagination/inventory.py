"""Inventory from your own sets: the parts a build may use are the basic shapes AND the bricks you own.

Two sources: the Rebrickable web service (`--sets`), or a local JSON file of rows (`--from-legobuilder-db`).
Either way the rows are totalled by part and colour, mapped to the engine's part stems and colour names, reduced by
the rules in the `[inventory]` table of src/brickmagination/data/basic_palette.toml, and written as a palette.json in the same format as
the basic palette (stock counts per part and colour, read by the engine through BRICKAGENT_SET).

Only the API key and set numbers are ever sent to Rebrickable. Raw responses are cached on disk, so a rerun is offline.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from .palette import DEFAULT_PERSONAL, load_config
from .progress import progress

API_ROOT = "https://rebrickable.com/api/v3/lego"
KEY_URL = "https://rebrickable.com/api/"
KEY_VAR = "REBRICKABLE_API_KEY"
DEFAULT_DIR = DEFAULT_PERSONAL.parent
SET_RE = re.compile(r"^\d{1,8}(-\d{1,3})?$")
# Print and pattern suffixes on Rebrickable part numbers: 3069bpr0001, 3070bpb01, 3626cpat001, 4073p01.
PRINT_RE = re.compile(r"^(?P<base>\d+[a-z]?)(?P<print>(?:pr|pat|p[a-z])\d.*|p\d.*)$")
NOT_REAL_COLOURS = {16, 24}  # "main colour" and "edge colour" are placeholders, not bricks you can own

REASONS = ("unmapped part", "unmapped colour", "printed", "not a basic shape", "engine cannot place",
           "below min count", "outside top colours")


class InventoryError(Exception):
    """A problem the user can fix; the CLI prints the message without a traceback."""


# ---------------------------------------------------------------------------------------------------- engine lookups
@lru_cache(maxsize=1)
def engine_stems() -> frozenset[str]:
    """Every part stem the engine can place. Uses the engine's own bounds table, not BRICKAGENT_SET."""
    from brickagent import catalog

    return frozenset(catalog._load("bounds.json.xz"))


def engine_stem(what: str) -> str:
    """Canonical engine stem for an LDraw number or alias (3023 -> 3023b). Unknown ids come back lower-cased."""
    from brickagent import catalog

    return catalog._stem(what)


@lru_cache(maxsize=1)
def known_stems() -> frozenset[str]:
    """Stems LDraw knows at all (placeable or not): tells 'no LDraw part' apart from 'LDraw part the engine cannot place'."""
    from bricknet.data import load_catalog

    return frozenset(load_catalog().stem_to_id)


def _norm_colour(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.lower()).strip()


@lru_cache(maxsize=1)
def colour_tables() -> tuple[dict[str, int], dict[int, str]]:
    """(normalised name -> LDraw code, LDraw code -> the one name written to the palette)."""
    import brickagent as ba
    from bricknet.data import load_catalog

    by_name = {_norm_colour(n): c for n, c in load_catalog().color_to_code.items()}
    names: dict[int, list[str]] = defaultdict(list)
    for n, c in by_name.items():
        if c not in NOT_REAL_COLOURS and ba.color(n) == c:
            names[c].append(n)
    return by_name, {c: min(v) for c, v in names.items()}  # one name per code: the stock check keys on the code


# ---------------------------------------------------------------------------------------------------- rows
@dataclass
class Row:
    """One part in one colour, totalled across sets."""

    part_num: str
    name: str
    colour: str
    quantity: int
    ldraw_parts: tuple[str, ...] = ()
    ldraw_colour: int | None = None


def _ldraw_colour(colour: dict) -> int | None:
    ids = ((colour.get("external_ids") or {}).get("LDraw") or {}).get("ext_ids") or []
    return next((int(i) for i in ids if isinstance(i, int)), None)


def rows_from_api(results: list[dict], include_spares: bool = False) -> tuple[list[Row], Counter]:
    """Rows from Rebrickable set-part results. Returns (rows, {'spare rows': n, 'spare pieces': n})."""
    rows, skipped = [], Counter()
    for r in results:
        qty = int(r.get("quantity", 0))
        if r.get("is_spare") and not include_spares:
            skipped["spare rows"] += 1
            skipped["spare pieces"] += qty
            continue
        part, colour = r["part"], r["color"]
        ld = tuple(str(x).lower() for x in ((part.get("external_ids") or {}).get("LDraw") or []))
        rows.append(Row(str(part["part_num"]), part.get("name", ""), colour.get("name", ""), qty, ld, _ldraw_colour(colour)))
    return rows, skipped


def rows_from_local_json(path: str | Path) -> tuple[list[Row], list[str]]:
    """Rows from a local JSON file with an `inventory` list (or `sets` with `parts`) of
    {partNum, partName, colorName, quantity}. Returns (rows, set numbers found)."""
    data = json.loads(Path(path).read_text())
    if isinstance(data.get("inventory"), list) and data["inventory"]:
        src = data["inventory"]
    else:
        src = [p for s in data.get("sets", []) for p in s.get("parts", [])]
    if not src:
        raise InventoryError(f"{path}: no 'inventory' or 'sets' rows found")
    return ([Row(str(r["partNum"]), r.get("partName", ""), r["colorName"], int(r["quantity"])) for r in src],
            [s.get("setNum", "?") for s in data.get("sets", [])])


def total_rows(rows: list[Row]) -> list[Row]:
    """Add up quantities of the same part and colour (across sets)."""
    out: dict[tuple, Row] = {}
    for r in rows:
        k = (r.part_num.lower(), r.colour.lower(), r.ldraw_colour)
        if k in out:
            out[k].quantity += r.quantity
        else:
            out[k] = Row(r.part_num, r.name, r.colour, r.quantity, r.ldraw_parts, r.ldraw_colour)
    return sorted(out.values(), key=lambda r: (r.part_num, r.colour))


# ---------------------------------------------------------------------------------------------------- Rebrickable
def normalise_set_num(s: str) -> str:
    s = s.strip()
    if not SET_RE.match(s):
        raise InventoryError(f"{s!r} is not a set number; use the form 31108-1")
    return s if "-" in s else s + "-1"


def retry_after_seconds(value: str | None, default: float = 5.0, now: float | None = None) -> float:
    """Seconds to wait from a Retry-After header: a number of seconds or an HTTP date; anything else gives `default`."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - (time.time() if now is None else now))
    except (TypeError, ValueError, IndexError, OverflowError):
        return default


def _get(url: str, key: str, tries: int = 4) -> dict:
    host = urlparse(url)
    if host.scheme != "https" or host.hostname != "rebrickable.com":
        raise InventoryError("refusing to send the API key anywhere but https://rebrickable.com")
    req = urllib.request.Request(url, headers={"Authorization": f"key {key}", "Accept": "application/json",
                                               "User-Agent": "brickmagination"})
    from .providers import open_url  # the opener that never follows a redirect, so the key header is never forwarded

    for n in range(tries):
        try:
            with open_url(req, 60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 429 and n < tries - 1:  # throttled: wait as told, then try again
                time.sleep(min(retry_after_seconds(e.headers.get("Retry-After")), 60) + 0.5)
                continue
            if e.code in (401, 403):
                raise InventoryError(f"Rebrickable rejected the API key (HTTP {e.code}). Check {KEY_VAR}; get a free key at {KEY_URL}")
            if e.code == 404:
                raise InventoryError(f"Rebrickable has no such set: {url.split('/sets/')[-1].split('/')[0]}")
            raise InventoryError(f"Rebrickable error: HTTP {e.code}")
        except urllib.error.URLError as e:
            raise InventoryError(f"could not reach Rebrickable: {e.reason}")
    raise InventoryError("Rebrickable kept throttling the request; try again in a minute")


def fetch_set_parts(set_num: str, *, key: str = "", cache_dir: str | Path = DEFAULT_DIR / "cache", refresh: bool = False,
                    get=_get, pause: float = 1.1) -> tuple[list[dict], bool]:
    """Raw part rows for one set, as Rebrickable returns them. Returns (results, came_from_cache).

    A cached copy is used when present (so reruns are offline) unless `refresh`. Without a cache a key is required.
    """
    set_num = normalise_set_num(set_num)
    path = Path(cache_dir) / "sets" / f"{set_num}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())["results"], True
    if not key:
        raise InventoryError(f"no cached copy of set {set_num} and no {KEY_VAR}. Get a free key at {KEY_URL} and put "
                             f"{KEY_VAR}=... in .env (see .env.example).")
    results, url = [], f"{API_ROOT}/sets/{set_num}/parts/?page_size=1000"
    while url:
        page = get(url, key)
        results += page.get("results", [])
        url = page.get("next")
        if url:
            time.sleep(pause)  # Rebrickable asks for about one request a second
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"set_num": set_num, "fetched": date.today().isoformat(), "count": len(results),
                                "results": results}))
    return results, False


# ---------------------------------------------------------------------------------------------------- reduction
@dataclass
class Options:
    shapes: str = "basic"          # "basic": only the basic palette's shapes; "all": any part the engine can place
    colours: str = "owned"         # "owned": any colour you own the engine knows; "basic": only the basic palette's colours
    min_count: int = 1             # drop part-colour rows with fewer pieces than this
    top_colours: int = 0           # keep only the K colours with most pieces; 0 = off
    include_spares: bool = False   # applied when rows are read, kept here so one object describes the run
    include_printed: bool = False  # treat printed parts as their plain shape

    def __post_init__(self):
        if self.shapes not in ("basic", "all"):
            raise InventoryError("shapes must be 'basic' or 'all'")
        if self.colours not in ("owned", "basic"):
            raise InventoryError("colours must be 'owned' or 'basic'")
        if self.min_count < 1 or self.top_colours < 0:
            raise InventoryError("min count must be at least 1 and top colours at least 0")

    @classmethod
    def from_config(cls, config: dict | None = None, **overrides) -> "Options":
        base = dict((config or load_config()).get("inventory", {}))
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)


@dataclass
class Result:
    palette: dict[str, dict[str, int]]
    kept_rows: int = 0
    kept_pieces: int = 0
    total_rows: int = 0
    total_pieces: int = 0
    dropped: dict[str, list[Row]] = field(default_factory=lambda: defaultdict(list))
    folded: Counter = field(default_factory=Counter)   # how many pieces were counted as a different mould / without print
    skipped: Counter = field(default_factory=Counter)
    sets: list[str] = field(default_factory=list)
    options: Options | None = None

    def pieces_by_shape(self) -> Counter:
        c: Counter = Counter()
        for stem, cols in self.palette.items():
            c[stem] += sum(cols.values())
        return c

    def pieces_by_colour(self) -> Counter:
        c: Counter = Counter()
        for cols in self.palette.values():
            for name, n in cols.items():
                c[name] += n
        return c


def _basic_stems(config: dict) -> set[str]:
    return {stem for f in config["families"].values() for stem, _ in f["parts"]}


def map_part(row: Row, opts: Options, basic: set[str]) -> tuple[str | None, str, str]:
    """(engine stem or None, reason it was dropped or "", note about how it was matched)."""
    printed = bool(PRINT_RE.match(row.part_num.lower()))
    if printed and not opts.include_printed:
        return None, "printed", ""
    cands = list(dict.fromkeys([*row.ldraw_parts, row.part_num.lower()]))
    if opts.include_printed:
        cands = list(dict.fromkeys(m.group("base") if (m := PRINT_RE.match(c)) else c for c in cands))
    stems = [(c, engine_stem(c)) for c in cands]
    wanted = basic if opts.shapes == "basic" else engine_stems()
    placeable = [s for _, s in stems if s in engine_stems()]
    for s in placeable:  # a direct hit on a wanted stem
        if s in wanted:
            return s, "", "print removed" if printed else ""
    for _, s in stems:  # a different mould of a wanted shape: 3062a -> 3062b, 3001a -> 3001
        m = re.match(r"^(\d+)[a-z]?$", s)
        twins = sorted(w for w in wanted if m and re.fullmatch(m.group(1) + r"[a-z]?", w))
        if len(twins) == 1:
            return twins[0], "", f"variant {row.part_num}->{twins[0]}"
    if not any(s in known_stems() for _, s in stems):
        return None, "unmapped part", ""
    return None, ("not a basic shape" if opts.shapes == "basic" else "engine cannot place"), ""


def map_colour(row: Row) -> tuple[str | None, int | None]:
    """(palette colour name, LDraw code). Uses Rebrickable's LDraw id when known, else the colour name."""
    by_name, canon = colour_tables()
    code = row.ldraw_colour if row.ldraw_colour is not None else by_name.get(_norm_colour(row.colour))
    if code is None or code not in canon:
        return None, None
    return canon[code], code


def reduce_rows(rows: list[Row], opts: Options | None = None, config: dict | None = None) -> Result:
    """Apply the rules in order. Each dropped row is counted under the first rule that rejects it."""
    config = config or load_config()
    opts = opts or Options.from_config(config)
    basic = _basic_stems(config)
    allowed_colours = None
    if opts.colours == "basic":
        by_name, canon = colour_tables()
        allowed_colours = {by_name[_norm_colour(c)] for c in config["colours"]}
    res = Result(palette={}, options=opts)
    merged: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        res.total_rows += 1
        res.total_pieces += r.quantity
        stem, why, note = map_part(r, opts, basic)
        colour, code = map_colour(r)
        if not why and colour is None:
            why = "unmapped colour"
        if not why and allowed_colours is not None and code not in allowed_colours:
            why = "not a basic colour"
        if why:
            res.dropped[why].append(r)
            continue
        if note:
            res.folded[note.split()[0]] += r.quantity
        merged[(stem, colour)] += r.quantity
    # rules that need the merged totals: several part numbers can map to one stem
    for (stem, colour), n in list(merged.items()):
        if n < opts.min_count:
            res.dropped["below min count"].append(Row(stem, "", colour, n))
            del merged[(stem, colour)]
    if opts.top_colours:
        totals: Counter = Counter()
        for (_, colour), n in merged.items():
            totals[colour] += n
        keep = {c for c, _ in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[: opts.top_colours]}
        for (stem, colour), n in list(merged.items()):
            if colour not in keep:
                res.dropped["outside top colours"].append(Row(stem, "", colour, n))
                del merged[(stem, colour)]
    for (stem, colour), n in sorted(merged.items()):
        res.palette.setdefault(stem, {})[colour] = n
    res.kept_rows = len(merged)
    res.kept_pieces = sum(merged.values())
    return res


# ---------------------------------------------------------------------------------------------------- output
def _top(counter: Counter, n: int = 8) -> str:
    return ", ".join(f"{k} {v}" for k, v in counter.most_common(n)) or "none"


def summary_text(res: Result, config: dict | None = None) -> str:
    config = config or load_config()
    names = {s: n for f in config["families"].values() for s, n in f["parts"]}
    o = res.options
    lines = []
    if res.sets:
        lines.append(f"Sets: {', '.join(res.sets)}")
    lines.append(f"Rules: shapes={o.shapes}, colours={o.colours}, min count={o.min_count}, "
                 f"top colours={o.top_colours or 'off'}, spares={'kept' if o.include_spares else 'skipped'}, "
                 f"printed={'as plain shape' if o.include_printed else 'dropped'}")
    if res.skipped:
        lines.append(f"Spare parts skipped: {res.skipped['spare rows']} rows, {res.skipped['spare pieces']} pieces")
    lines.append(f"Before: {res.total_rows} part-colour rows, {res.total_pieces} pieces")
    pct = 100 * res.kept_pieces / res.total_pieces if res.total_pieces else 0
    lines.append(f"Kept: {res.kept_rows} rows, {res.kept_pieces} pieces ({pct:.0f}% of pieces), {len(res.palette)} part shapes")
    by_shape = res.pieces_by_shape()
    lines.append("Top shapes: " + ", ".join(f"{s} {names.get(s, '')} x{n}".replace("  ", " ") for s, n in by_shape.most_common(8)))
    lines.append("Colours: " + _top(res.pieces_by_colour(), 20))
    if res.folded:
        lines.append("Matched to a different mould or without print: " + ", ".join(f"{k} {v}" for k, v in res.folded.items()) + " pieces")
    lines.append("Dropped:")
    for why in [*REASONS, "not a basic colour"]:
        rows = res.dropped.get(why, [])
        if rows:
            lines.append(f"  {why}: {len(rows)} rows, {sum(r.quantity for r in rows)} pieces")
    lines.append("  (none)" if not res.dropped else "")
    unm = [r for w in ("unmapped part", "unmapped colour") for r in res.dropped.get(w, [])]
    if unm:
        lines.append("Could not be mapped: " + "; ".join(f"{r.part_num} {r.colour} x{r.quantity}" for r in unm[:15])
                     + (f"; and {len(unm) - 15} more (see dropped.csv)" if len(unm) > 15 else ""))
    return "\n".join(x for x in lines if x != "") + "\n"


def write_outputs(res: Result, out: str | Path, config: dict | None = None) -> tuple[Path, Path, Path]:
    """palette.json (engine format), summary.txt and dropped.csv next to it."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res.palette, indent=1))
    summ = out.with_name("summary.txt")
    summ.write_text(summary_text(res, config))
    dropped = out.with_name("dropped.csv")
    with dropped.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reason", "part", "name", "colour", "quantity"])
        for why, rows in res.dropped.items():
            for r in rows:
                w.writerow([why, r.part_num, r.name, r.colour, r.quantity])
    return out, summ, dropped


def build_inventory(*, sets: list[str] | None = None, local_json: str | Path | None = None, key: str = "",
                    cache_dir: str | Path = DEFAULT_DIR / "cache", refresh: bool = False, opts: Options | None = None,
                    config: dict | None = None, get=_get, log=lambda m: None) -> Result:
    """Read, total and reduce. Exactly one of `sets` or `local_json`."""
    if bool(sets) == bool(local_json):
        raise InventoryError("give --sets or --from-legobuilder-db, not both and not neither")
    config = config or load_config()
    opts = opts or Options.from_config(config)
    skipped: Counter = Counter()
    if local_json:
        rows, set_nums = rows_from_local_json(local_json)
        log(f"read {len(rows)} rows from {local_json}")
    else:
        rows, set_nums = [], []
        for s in sets:
            s = normalise_set_num(s)
            results, cached = fetch_set_parts(s, key=key, cache_dir=cache_dir, refresh=refresh, get=get)
            got, sk = rows_from_api(results, opts.include_spares)
            rows += got
            skipped += sk
            set_nums.append(s)
            log(f"set {s}: {len(got)} rows ({'cache' if cached else 'fetched'})")
    res = reduce_rows(total_rows(rows), opts, config)
    res.sets, res.skipped = set_nums, skipped
    return res


def add_arguments(ap: argparse.ArgumentParser) -> None:
    cfg = load_config().get("inventory", {})
    ap.add_argument("--sets", nargs="+", metavar="SET", help="set numbers, e.g. 31108-1 10698-1 (needs a free Rebrickable key the first time)")
    ap.add_argument("--from-legobuilder-db", metavar="PATH", help="import a local inventory JSON instead (keys: inventory, or sets with parts)")
    ap.add_argument("--out", default=str(DEFAULT_PERSONAL), help="palette file to write (default: %(default)s)")
    ap.add_argument("--cache-dir", default=str(DEFAULT_DIR / "cache"))
    ap.add_argument("--replace", action="store_true", help="use exactly the sets given, instead of adding them to the sets saved by earlier runs")
    ap.add_argument("--refresh", action="store_true", help="fetch again even if a cached copy exists")
    ap.add_argument("--include-spares", action="store_true", default=None, help="keep spare parts (default: skip)")
    ap.add_argument("--min-count", type=int, default=None, help=f"drop part-colour rows with fewer pieces (default {cfg.get('min_count', 1)}: keep everything)")
    ap.add_argument("--top-colours", type=int, default=None, help="keep only the K colours with most pieces (default: off)")
    ap.add_argument("--shapes", choices=("basic", "all"), default=None, help="basic: only the basic palette's shapes; all: any part the engine can place")
    ap.add_argument("--colours", choices=("owned", "basic"), default=None, help="owned: any colour you own that the engine knows; basic: only the basic palette's colours")
    ap.add_argument("--include-printed", action="store_true", default=None, help="count printed parts as their plain shape (default: drop)")
    ap.add_argument("--config", default=None)


def run_inventory(a: argparse.Namespace) -> int:
    from .providers import load_var

    config = load_config(a.config)
    saved_path = Path(a.out).with_name("sets.json")  # the set numbers used so far; --sets adds to them, cached sets are not refetched
    sets = a.sets
    if not a.from_legobuilder_db:
        saved = json.loads(saved_path.read_text()) if saved_path.exists() else []
        if a.sets:
            try:
                sets = [normalise_set_num(x) for x in a.sets] if a.replace else list(dict.fromkeys([*saved, *map(normalise_set_num, a.sets)]))
            except InventoryError as e:
                print(f"brickmagination inventory: {e}", file=sys.stderr)
                return 2
        elif saved:
            sets = saved  # no --sets: rebuild from the saved list (offline when cached), e.g. after changing a rule
    try:
        opts = Options.from_config(config, shapes=a.shapes, colours=a.colours, min_count=a.min_count, top_colours=a.top_colours,
                                   include_spares=a.include_spares, include_printed=a.include_printed)
        res = build_inventory(sets=sets, local_json=a.from_legobuilder_db, key=load_var(KEY_VAR), cache_dir=a.cache_dir,
                              refresh=a.refresh, opts=opts, config=config, log=lambda m: progress("inventory", m))
    except InventoryError as e:
        print(f"brickmagination inventory: {e}", file=sys.stderr)
        return 2
    out, summ, dropped = write_outputs(res, a.out, config)
    if sets:
        saved_path.write_text(json.dumps(sets))
    print(summary_text(res, config), end="")
    print(f"Wrote {out} (use it with --palette {out}), {summ.name} and {dropped.name} in {out.parent}")
    return 0 if res.palette else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="brickmagination inventory", description="Make a palette.json from the sets you own.")
    add_arguments(ap)
    return run_inventory(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
