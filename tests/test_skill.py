"""Model-free skill commands (new, check, view, finish): no API key, no model call. Renders are faked; no LPub3D needed."""

import json
import textwrap

import pytest

import subprocess
import sys
from pathlib import Path

from brickmagination import skill

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "plugin" / "skills" / "brickmagination"

GOOD = textwrap.dedent("""
    from brickagent import Assembly
    from brickmagination.kit import put

    def build():
        m = Assembly("duck")
        put(m, "3020", 0, 0, 0, color="yellow")
        put(m, "3001", 0, 0, 1, color="yellow")
        return m
""")
LOOSE = GOOD.replace('put(m, "3001", 0, 0, 1', 'put(m, "3001", 9, 9, 0')
BANNED = "import os\n" + GOOD


@pytest.fixture
def run(tmp_path):
    r = skill.new_run("a small yellow duck", out=tmp_path)
    return tmp_path / r["run_dir"].split("/")[-1]


@pytest.fixture
def fake_render(monkeypatch):
    from PIL import Image

    calls = []

    def render(mpd, png, viewpoint="home", **kw):
        png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), "white").save(png)
        calls.append((mpd.name, png.name, viewpoint))

    monkeypatch.setattr(skill, "render", render)
    return calls


def test_new_writes_run_folder(run):
    assert (run / "prompt.txt").read_text() == "a small yellow duck"
    assert json.loads((run / "palette.json").read_text())["3001"]
    text = (run / "palette.txt").read_text()
    assert "3001" in text and "Colours:" in text
    assert run.name.endswith("-skill")


def test_check_valid_build_snapshots_and_reports(run):
    (run / "brief.json").write_text(json.dumps({"subject": "duck", "target_parts": 10}))
    (run / "build.py").write_text(GOOD)
    r = skill.check(run)
    assert r["ok"] and r["version"] == 1 and r["parts"] == 2 and r["components"] == 1 and r["part_cap"] == 12
    assert (run / "build_01.py").read_text() == GOOD and (run / "model_01.mpd").exists()
    assert json.loads((run / "report_01.json").read_text())["ok"]
    assert json.loads((run / skill.STATE).read_text())["best"]["version"] == 1


def test_check_reports_stray_parts_and_part_cap(run):
    (run / "build.py").write_text(LOOSE)
    r = skill.check(run, max_parts=1)
    assert not r["ok"] and r["components"] == 2
    assert any("over the part cap" in i for i in r["issues"])


def test_check_runs_the_static_guard(run):
    (run / "build.py").write_text(BANNED)
    r = skill.check(run)
    assert not r["ok"] and "did not run" in r["error"] and "os" in r["traceback_tail"]
    assert not (run / "model_01.mpd").exists()


def test_view_renders_latest_model_as_one_sheet(run, fake_render):
    (run / "build.py").write_text(GOOD)
    skill.check(run)
    r = skill.view(run, ["home", "back", "nonsense", "home"])
    assert r["angles"] == ["home", "back"] and r["valid"]
    assert (run / "renders" / "v01_sheet01.png").exists()
    assert {c[2] for c in fake_render} == {"home", "back"}


def test_view_without_a_model_is_an_error(run):
    with pytest.raises(RuntimeError):
        skill.view(run)


def test_finish_refuses_invalid_and_accepts_valid(run, fake_render):
    (run / "build.py").write_text(LOOSE)
    assert not skill.finish(run)["accepted"]
    assert not (run / "result.json").exists()
    (run / "build.py").write_text(GOOD)
    r = skill.finish(run)
    assert r["accepted"] and r["model"] == skill.DRIVER and r["kept_version"] == 2
    assert (run / "model.mpd").exists() and json.loads((run / "result.json").read_text())["valid"]


def test_main_commands_need_no_key(tmp_path, capsys, monkeypatch):
    for var in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)  # the skill never calls a model
    assert skill.main(["new", "a duck", "--out", str(tmp_path)]) == 0
    d = json.loads(capsys.readouterr().out)["run_dir"]
    assert skill.main(["check", d]) == 1  # no build.py yet
    assert "no build.py" in capsys.readouterr().err
    (Path(d) / "build.py").write_text(GOOD)
    assert skill.main(["check", d]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]


def test_guide_has_brief_and_rules_but_no_api_tools():
    g = skill.guide()
    assert '"target_parts"' in g and "# Engine rules" in g and "put(model, part, x, z, level" in g
    assert "# Tools" not in g and "finish(summary)" not in g


def test_bundled_skill_copy_is_in_sync():
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_skill.py"), "--check"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_bundled_copy_runs_on_its_own(tmp_path):
    """The skill's own copy of the package (not src/) checks a build, script check included, from outside the repository."""
    import shutil

    skill_dir = tmp_path / "skill"
    shutil.copytree(BUNDLE, skill_dir)
    bmag = [sys.executable, "-I", str(skill_dir / "scripts" / "bmag.py")]
    work = tmp_path / "work"
    work.mkdir()
    p = subprocess.run(bmag + ["new", "a duck"], cwd=work, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    run = work / json.loads(p.stdout)["run_dir"]
    shutil.copy(skill_dir / "examples" / "duck.py", run / "build.py")
    p = subprocess.run(bmag + ["check", str(run)], cwd=work, capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)["ok"], p.stderr
    probe = "import brickmagination, sys; print(brickmagination.__file__)"
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(skill_dir / 'scripts')!r}); " + probe],
                       capture_output=True, text=True)
    assert str(skill_dir) in p.stdout  # it really was the bundled copy


def test_doctor_skill_skips_key_check(monkeypatch):
    import io

    from brickmagination import doctor

    monkeypatch.setattr(doctor, "CHECKS", (doctor.check_python, doctor.check_key))
    out = io.StringIO()
    doctor.run_doctor(out, skip_keys=True)
    assert "API keys" not in out.getvalue()
