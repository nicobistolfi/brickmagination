import json
import os
import subprocess
import sys
import textwrap

import brickagent as ba
import pytest

from brickmagination import palette as pal

BANNED = ("technic", "minifig", "hinge", "pattern", "sticker", "print", "wedge", "arch", "clip", "axle", "wheel pin",
          "socket", "window", "door", "wheel", "figure", "towball")


@pytest.fixture(scope="module")
def config():
    return pal.load_config()


def test_every_part_resolves_to_its_own_stem(config):
    for fam, spec in config["families"].items():
        for stem, label in spec["parts"]:
            assert ba.resolve(stem) == stem, (fam, stem, label, ba.resolve(stem))


def test_no_duplicates_and_sensible_size(config):
    stems = [s for f in config["families"].values() for s, _ in f["parts"]]
    assert len(stems) == len(set(stems))
    assert 50 <= len(stems) <= 80


def test_no_excluded_family(config):
    for f in config["families"].values():
        for stem, _ in f["parts"]:
            n = ba.name(stem).lower()
            for bad in BANNED:
                assert bad not in n, (stem, n)


def test_colours_resolve_and_use_modern_greys(config):
    codes = {c: ba.color(c) for c in config["colours"]}
    assert codes["light bluish gray"] == 71 and codes["dark bluish gray"] == 72
    assert "light gray" not in codes and "dark gray" not in codes
    assert 10 <= len(codes) <= 13 and len(set(codes.values())) == len(codes)


def test_default_is_unlimited(config):
    p = pal.build_palette()
    assert all(n is None for v in p.values() for n in v.values())
    assert set(next(iter(p.values()))) == set(config["colours"])


def test_stock_cap_applied():
    p = pal.build_palette(stock=3)
    assert all(n == 3 for v in p.values() for n in v.values())
    with pytest.raises(ValueError):
        pal.build_palette(stock=0)


def test_colour_and_family_filters():
    p = pal.build_palette(colours=["red", "tan"], families=["tiles"])
    assert all(set(v) == {"red", "tan"} for v in p.values())
    assert "3070b" in p and "3001" not in p
    with pytest.raises(KeyError):
        pal.build_palette(colours=["no such colour"])
    with pytest.raises(KeyError):
        pal.build_palette(families=["nope"])


def test_write_and_summary(tmp_path, config):
    out = pal.write_palette(tmp_path / "p.json", stock=2, colours=["red"])
    p = json.loads(out.read_text())
    assert p["3001"] == {"red": 2}
    text = pal.summary(p, config)
    assert "3001 brick 2x4 h3" in text and "3070b tile 1x1 h1" in text and "Colours: red" in text
    assert "at most 2" in text


def run_in_subprocess(tmp_path, palette_path, body):
    code = "import brickagent as ba\n" + textwrap.dedent(body)
    env = {**os.environ, "BRICKAGENT_SET": str(palette_path)}  # keep BRICKNET_DATA and friends
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)


def test_engine_enforces_palette(tmp_path):
    p = pal.write_palette(tmp_path / "p.json", colours=["red", "tan"])
    ok = run_in_subprocess(tmp_path, p, "m = ba.Assembly('m'); m.add('3001', color='red'); ba.check(m)")
    assert ok.returncode == 0, ok.stderr
    # Non-basic part (technic brick) is rejected at add().
    bad_part = run_in_subprocess(tmp_path, p, "m = ba.Assembly('m'); m.add('3703', color='red')")
    assert bad_part.returncode != 0 and "KeyError" in bad_part.stderr
    # Off-list colour is rejected at check().
    bad_col = run_in_subprocess(tmp_path, p, "m = ba.Assembly('m'); m.add('3001', color='blue'); ba.check(m)")
    assert bad_col.returncode != 0 and "stock" in bad_col.stderr
    # Over the cap is rejected too.
    q = pal.write_palette(tmp_path / "q.json", stock=1, colours=["red"])
    over = run_in_subprocess(tmp_path, q, "m = ba.Assembly('m'); m.add('3003', color='red'); m.add('3003', color='red', pose=ba.at(5,0,0)); ba.check(m)")
    assert over.returncode != 0 and "available 1" in over.stderr
