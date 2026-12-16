"""Build loop tests with a scripted fake provider: no network. A live test is skipped unless BRICKMAGINATION_LIVE=1."""

import json
import os
from pathlib import Path

import pytest

from brickmagination import agent
from brickmagination.agent import run_build
from brickmagination.providers import Gemini, ToolCall, Turn, estimate_cost

GOOD = """
from brickagent import Assembly
from brickmagination.kit import put

def build():
    m = Assembly("t")
    put(m, "plate 4x4", 0, 0, 0, color="green")
    put(m, "brick 2x2", 1, 1, 1, color="red")
    return m
"""
LOOSE = GOOD.replace('put(m, "brick 2x2", 1, 1, 1, color="red")', 'put(m, "brick 2x2", 8, 8, 0, color="red")')
CRASH = "def build():\n    raise RuntimeError('boom')\n"
PROBE = "import os\n" + GOOD.replace("def build():", "def build():\n    open('env_probe.txt','w').write(repr(os.environ.get('GEMINI_API_KEY')))")  # rejected by guard: used with check_script=False

BRIEF = Turn(text=json.dumps({"subject": "test", "target_parts": 2}), input_tokens=10, output_tokens=5)


def call(name, **args):
    return Turn(calls=[ToolCall(name, args, id=f"id-{name}")], input_tokens=100, output_tokens=20, stop_reason="STOP")


class Fake:
    model = "fake-model"

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def complete(self, system, messages, tools=None, **kw):
        self.seen.append(messages)
        return self.turns.pop(0)


@pytest.fixture(autouse=True)
def fake_render(monkeypatch):
    from PIL import Image

    def render(mpd, out_png, viewpoint="home", **kw):
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), "white").save(out_png)

    monkeypatch.setattr(agent, "render", render)


def run(tmp_path, *turns, **kw):
    prov = Fake(BRIEF, *turns)
    return run_build("a test", "fake-model", provider=prov, run_dir=tmp_path / "run", **kw), prov, tmp_path / "run"


def test_bad_then_good_then_finish(tmp_path):
    r, prov, d = run(tmp_path, call("write_build", code=CRASH), call("write_build", code=GOOD),
                     call("view", angles=["home", "top"]), call("finish", summary="done"))
    assert r["valid"] and r["stop_reason"] == "finished" and r["parts"] == 2 and r["versions"] == 2 and r["turns"] == 4
    assert r["input_tokens"] == 10 + 4 * 100 and r["output_tokens"] == 5 + 4 * 20
    first = json.loads((d / "report_01.json").read_text())
    assert not first["ok"] and "boom" in first["traceback_tail"]
    # the model saw the traceback and then a sheet image
    tool_msgs = [m for m in prov.seen[-1] if m["role"] == "tool"]
    assert "boom" in tool_msgs[0]["results"][0][1]
    assert tool_msgs[2]["results"][0][2][0][0] == "image/png"


def test_tool_call_with_unparseable_arguments_is_reported_not_run(tmp_path):
    bad = Turn(calls=[ToolCall("write_build", {}, id="id-bad", error="the tool call arguments were not valid JSON")],
               input_tokens=100, output_tokens=20, stop_reason="STOP")
    r, prov, d = run(tmp_path, bad, call("write_build", code=GOOD), call("finish", summary="done"))
    assert r["versions"] == 1 and r["valid"]  # the broken call did not count as a build
    assert "NOT RUN" in tool_texts(d)[0] and "not valid JSON" in tool_texts(d)[0]


def test_an_unavailable_script_check_stops_the_run_instead_of_blaming_the_script(tmp_path, monkeypatch):
    from brickmagination import guard

    monkeypatch.setattr(guard, "_cache", None)
    monkeypatch.setattr(guard, "_build_tables", lambda: guard._UNAVAILABLE)
    prov = Fake(BRIEF, call("write_build", code=GOOD), call("write_build", code=GOOD))
    with pytest.raises(guard.GuardUnavailable, match="could not start"):
        run_build("a test", "fake-model", provider=prov, run_dir=tmp_path / "run")
    assert len(prov.turns) == 1  # the model was not asked to rewrite a script that was never judged


def test_wrong_typed_tool_arguments_are_a_tool_error_not_a_crash(tmp_path):
    r, prov, d = run(tmp_path, call("write_build", code=["not", "a", "string"]), call("view", angles=[["home"], {"a": 1}]),
                     call("view", angles="home"), call("write_build", code=GOOD), call("finish", summary="done"))
    texts = tool_texts(d)
    assert "NOT RUN" in texts[0] and "must be strings" in texts[0] and "NOT RUN" in texts[1] and "list of strings" in texts[1]
    assert r["stop_reason"] == "finished" and r["valid"]


def test_an_unexpected_exception_in_a_tool_becomes_a_tool_error(tmp_path, monkeypatch):
    monkeypatch.setattr(agent.Run, "finish_problem", lambda self: 1 / 0)
    r, prov, d = run(tmp_path, call("write_build", code=GOOD), call("finish", summary="x"), call("write_build", code=GOOD))
    assert any("internal error (ZeroDivisionError" in t for t in tool_texts(d))
    assert r["valid"]  # the build made before the failing tool call is kept


def test_an_unexpected_exception_keeps_the_best_valid_build_and_writes_result(tmp_path):
    r, prov, d = run(tmp_path, call("write_build", code=GOOD))  # the fake provider then runs out of replies: IndexError
    assert r["stop_reason"] == "error" and r["valid"] and "IndexError" in r["error"]
    assert (d / "build.py").exists() and json.loads((d / "result.json").read_text())["valid"]


def test_run_folder_contents(tmp_path):
    r, _, d = run(tmp_path, call("write_build", code=GOOD), call("view", angles=["home"]), call("finish", summary="ok"))
    for name in ["prompt.txt", "brief.json", "palette.json", "build_01.py", "report_01.json", "model_01.mpd",
                 "transcript.jsonl", "build.py", "model.mpd", "result.json", "final_home.png"]:
        assert (d / name).exists(), name
    assert list((d / "renders").glob("v01_home.png")) and list((d / "renders").glob("v01_sheet01.png"))
    assert (d / "build.py").read_text() == GOOD
    assert json.loads((d / "result.json").read_text())["valid"] is True
    lines = [json.loads(x) for x in (d / "transcript.jsonl").read_text().splitlines()]
    assert lines[0]["role"] == "brief" and any(x.get("name") == "finish" for x in lines if x["role"] == "tool")


def test_finish_refused_while_invalid(tmp_path):
    r, prov, d = run(tmp_path, call("finish", summary="early"), call("write_build", code=LOOSE),
                     call("finish", summary="still loose"), call("write_build", code=GOOD), call("finish", summary="ok"))
    assert r["valid"] and r["stop_reason"] == "finished" and r["versions"] == 2
    texts = [x["result"] for x in map(json.loads, (d / "transcript.jsonl").read_text().splitlines()) if x["role"] == "tool"]
    assert texts[0].startswith("finish REFUSED") and "no valid model" in texts[0]
    assert texts[2].startswith("finish REFUSED") and "connected" in texts[2]
    assert texts[4].startswith("Accepted.")


def test_part_cap_blocks_finish(tmp_path):
    r, _, d = run(tmp_path, call("write_build", code=GOOD), call("finish", summary="x"), max_parts=1, max_turns=2)
    assert not r["valid"] and r["stop_reason"] == "max_turns"
    assert "over the part cap" in json.loads((d / "report_01.json").read_text())["issues"][-1]


def test_turn_cap_stops_loop(tmp_path):
    r, _, d = run(tmp_path, *[call("write_build", code=GOOD)] * 3, max_turns=3)
    assert r["stop_reason"] == "max_turns" and r["turns"] == 3 and r["versions"] == 3
    assert r["valid"]  # the last build is valid even though never finished


def test_no_tool_calls_stops(tmp_path):
    r, _, _ = run(tmp_path, *[Turn(text="I am done")] * 3)
    assert r["stop_reason"] == "no_tool_calls" and not r["valid"] and r["parts"] == 0


def test_output_token_cap(tmp_path):
    r, _, _ = run(tmp_path, call("write_build", code=GOOD), call("write_build", code=GOOD), max_output_tokens=20)
    assert r["stop_reason"] == "max_output_tokens"


def test_api_key_never_written(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test-SECRET-123")
    r, _, d = run(tmp_path, call("write_build", code=GOOD), call("finish", summary="ok"))
    assert r["valid"]
    for f in d.rglob("*"):
        if f.is_file():
            assert b"sk-test-SECRET-123" not in f.read_bytes(), f


def test_build_scripts_do_not_see_the_key(tmp_path, monkeypatch):
    from brickmagination.engine import run_build_script
    from brickmagination.palette import write_palette

    monkeypatch.setenv("GEMINI_API_KEY", "sk-test-SECRET-123")
    write_palette(tmp_path / "palette.json")
    (tmp_path / "probe.py").write_text(PROBE)
    run_build_script(tmp_path / "probe.py", tmp_path / "palette.json", cwd=tmp_path, scrub_env=True, check_script=False)
    assert (tmp_path / "env_probe.txt").read_text() == "None"  # the env scrub, tested without the static check


def test_gemini_echoes_raw_parts_and_masks_key():
    g = Gemini("gemini-4-hydrogen", api_key="KEY-ABC")
    raw = {"role": "model", "parts": [{"functionCall": {"name": "view", "args": {}, "id": "c1"}, "thoughtSignature": "SIG"}]}
    t = Turn(calls=[ToolCall("view", {}, "c1")], raw=raw)
    contents = g._contents([{"role": "user", "text": "hi", "images": [("image/png", b"x")]}, {"role": "assistant", "turn": t},
                            {"role": "tool", "results": [(t.calls[0], "ok", [("image/png", b"y")])]}])
    assert contents[1] is raw and contents[1]["parts"][0]["thoughtSignature"] == "SIG"
    assert contents[0]["parts"][1]["inlineData"]["mimeType"] == "image/png"
    assert contents[2]["parts"][0]["functionResponse"] == {"name": "view", "response": {"result": "ok"}, "id": "c1"}
    assert "inlineData" in contents[2]["parts"][-1]


def test_estimate_cost():
    assert estimate_cost("gemini-4-hydrogen", 1_000_000, 1_000_000) == 9.0
    assert estimate_cost("nope", 1, 1) is None


@pytest.mark.skipif(not os.environ.get("BRICKMAGINATION_LIVE"), reason="live API test; set BRICKMAGINATION_LIVE=1")
def test_live_tiny_build(tmp_path):
    r = run_build("a tiny red brick on a green plate", "gemini-4-hydrogen", out=tmp_path, max_parts=10, max_turns=8)
    assert r["turns"] >= 1 and not r.get("error")


# --- run / instructions / shared runner ------------------------------------------------------------------------
def test_render_uses_shared_lpub_runner(tmp_path, monkeypatch):
    from brickmagination import lpub

    monkeypatch.undo()  # drop the autouse fake render
    seen = {}

    def fake_render_png(mpd, png, **kw):
        seen.update(kw)
        png.write_bytes(b"x")

    monkeypatch.setattr(lpub, "render_png", fake_render_png)
    agent.render(tmp_path / "m.mpd", tmp_path / "o.png", "front", timeout=7, tries=2)
    assert seen["viewpoint"] == "front" and seen["timeout"] == 7 and seen["retries"] == 1


def test_lpub_run_passes_ignore_state_flag_and_never_fade(monkeypatch, tmp_path):
    from brickmagination import lpub

    calls = []

    class P:
        returncode = 0
        pid = 1

        def communicate(self, timeout=None):
            return "", None

        def poll(self):
            return 0

    monkeypatch.setattr(lpub.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd) or P())
    monkeypatch.setattr(lpub, "lpub3d_bin", lambda: "/bin/echo")
    lpub.run(["--liblego", "x.mpd"], cwd=tmp_path)
    assert calls[0][1:3] == ["-ApplePersistenceIgnoreState", "YES"]
    assert not any("fade" in a or "highlight" in a for a in calls[0])


def test_run_command_makes_instructions(tmp_path, monkeypatch, capsys):
    from brickmagination import cli

    monkeypatch.setattr(cli, "run_build", lambda *a, **k: _fake_build(tmp_path))
    made = {}

    def fake_booklet(path, *a, **k):
        made["path"] = Path(path)
        return {"pdf": Path(path) / "x.pdf", "pages": 3, "steps": 2}

    import brickmagination.booklet as booklet
    monkeypatch.setattr(booklet, "make_booklet", fake_booklet)
    rc = cli.main(["run", "--prompt", "a test", "--model", "fake-model", "--out", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["valid"] and out["instructions"]["pages"] == 3
    assert made["path"] == tmp_path / "r"
    assert json.loads((tmp_path / "r" / "result.json").read_text())["instructions"]["steps"] == 2


def _fake_build(tmp_path):
    return run_build("a test", "fake-model", provider=Fake(BRIEF, call("write_build", code=GOOD), call("finish", summary="ok")),
                     run_dir=tmp_path / "r")


def test_run_command_skips_instructions_when_invalid(tmp_path, monkeypatch, capsys):
    from brickmagination import cli

    monkeypatch.setattr(cli, "run_build", lambda *a, **k: run_build("a test", "fake-model", provider=Fake(
        BRIEF, *[Turn(text="no")] * 3), run_dir=tmp_path / "r2"))
    rc = cli.main(["run", "--prompt", "a test", "--model", "fake-model", "--out", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and "instructions" not in out and "not valid" in out["instructions_error"]


def test_booklet_resolve_run(tmp_path):
    from brickmagination.booklet import resolve_run

    with pytest.raises(FileNotFoundError):
        resolve_run(tmp_path / "model.mpd")
    (tmp_path / "build.py").write_text("")
    assert resolve_run(tmp_path / "model.mpd") == tmp_path.resolve() and resolve_run(tmp_path) == tmp_path.resolve()


# --- caps and budget awareness -----------------------------------------------------------------------------------
def heavy(name, tin, tout=0, **args):
    return Turn(calls=[ToolCall(name, args, id=f"id-{name}")], input_tokens=tin, output_tokens=tout, stop_reason="STOP")


def tool_texts(d):
    return [x["result"] for x in map(json.loads, (d / "transcript.jsonl").read_text().splitlines()) if x["role"] == "tool"]


def run_priced(tmp_path, *turns, model="gemini-4-hydrogen", **kw):
    return run_build("a test", model, provider=Fake(BRIEF, *turns), run_dir=tmp_path / "run", **kw), tmp_path / "run"


def test_cost_cap_stops_loop(tmp_path):
    # 1M input tokens at 1.5 $/M x 1.25 = $1.875 > the $1.00 cap: no second model call
    r, _ = run_priced(tmp_path, heavy("write_build", 1_000_000, 0, code=GOOD), call("finish", summary="never reached"),
                      max_cost=1.0)
    assert r["stop_reason"] == "max_cost" and r["turns"] == 1
    assert r["valid"] and r["parts"] == 2  # last valid build kept
    assert r["est_cost_capped_basis_usd"] > 1.0 > r["est_cost_usd"] * 0.5 and r["caps"]["max_cost_usd"] == 1.0


def test_cap_keeps_last_valid_build_over_later_broken_one(tmp_path):
    r, d = run_priced(tmp_path, call("write_build", code=GOOD), heavy("write_build", 1_000_000, 0, code=LOOSE),
                      call("finish", summary="never reached"), max_cost=1.0)
    assert r["stop_reason"] == "max_cost" and r["versions"] == 2
    assert r["valid"] and r["kept_version"] == 1 and r["parts"] == 2
    assert (d / "build.py").read_text() == GOOD and (d / "model.mpd").exists()


def test_unknown_price_falls_back_to_token_cap(tmp_path, capsys):
    r, prov, d = run(tmp_path, *[call("write_build", code=GOOD)] * 5, max_total_tokens=300)
    assert r["stop_reason"] == "max_total_tokens" and r["valid"]
    assert r["caps"]["max_total_tokens"] == 300 and r["caps"]["max_cost_usd"] is None and r["est_cost_usd"] is None
    assert "no price known" in capsys.readouterr().err
    assert "tokens " in tool_texts(d)[0] and "$" not in tool_texts(d)[0].split("[budget:")[1]


def test_budget_stated_up_front_and_on_every_tool_result(tmp_path, capsys):
    r, prov, d = run(tmp_path, call("write_build", code=CRASH), call("finish", summary="x"), call("view", angles=["home"]),
                     call("write_build", code=GOOD), call("view", angles=["home"]), call("finish", summary="ok"))
    first = prov.seen[1][0]["text"]
    assert "Budget for this run: 25 turns" in first and "VALID build early" in first and "60 parts" in first
    texts = tool_texts(d)
    assert len(texts) == 6 and all("[budget: turns " in t for t in texts)  # errors, refusals and the Accepted too
    assert "turns 4/25" in texts[3] and "last valid build none" in texts[0]
    assert "last valid build build_02 (2 parts)" in texts[4] and "renders 1/20" in texts[4]
    assert "caps:" in capsys.readouterr().err


def test_budget_escalates_on_tightest_budget(tmp_path):
    def last_text(cap, code):
        _, _, d = run(tmp_path / f"c{cap}{code is GOOD}", call("write_build", code=code), *[call("view", angles=["home"])] * 30,
                      max_total_tokens=cap, max_turns=100, max_renders=100)
        return tool_texts(d)[2]

    # tokens used after turn 3: 15 (brief) + 3 x 120 = 375
    assert "BUDGET" not in last_text(2000, GOOD)
    t75 = last_text(470, GOOD)   # 80% of the token cap, only 3 of 25 turns
    assert "80% of tokens used: stop exploring and converge" in t75 and "ONLY" not in t75
    assert "finishing now is safe" in t75 and "build_01" in t75
    t90 = last_text(400, GOOD)   # 94%
    assert "94% of tokens used: make ONLY the fixes" in t90 and "call finish" in t90
    t75_none = last_text(470, LOOSE)
    assert "converge" in t75_none and "NO valid build yet" in t75_none and "finishing now is safe" not in t75_none


def test_budget_escalates_when_two_turns_left(tmp_path):
    _, _, d = run(tmp_path, call("write_build", code=GOOD), call("finish", summary="x"), max_turns=3)
    assert "of turns used: make ONLY the fixes" in tool_texts(d)[0]


def test_view_cap(tmp_path):
    r, _, d = run(tmp_path, call("write_build", code=GOOD), call("view", angles=["home"]), call("view", angles=["top"]),
                  call("finish", summary="ok"), max_renders=1)
    texts = tool_texts(d)
    assert r["views"] == 1 and "no renders left" in texts[2] and "renders 1/1" in texts[2] and "Renders left: 0 of 1" in texts[1]


def test_gemini_deadline_caps_timeout_and_stops_retries(monkeypatch):
    import urllib.error
    import time as _t
    from brickmagination import providers

    seen = []

    def urlopen(req, timeout=None):
        seen.append(timeout)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(providers, "open_url", urlopen)
    monkeypatch.setattr(providers.time, "sleep", lambda s: seen.append(("sleep", s)))
    g = Gemini("gemini-4-hydrogen", api_key="KEY-ABC", timeout=600)
    with pytest.raises(providers.ProviderError, match="deadline"):
        g._post({}, deadline=_t.time() + 1)
    assert seen == [5.0]  # timeout floor of 5 s, one attempt, no sleep or retry past the deadline
    seen.clear()
    with pytest.raises(providers.ProviderError):
        Gemini("gemini-4-hydrogen", api_key="K", timeout=600, retries=1)._post({}, deadline=_t.time() + 200)
    assert seen[0] <= 200 and seen[0] > 190 and seen[1][0] == "sleep"


def test_estimate_cost_input_multiplier():
    assert estimate_cost("gemini-4-hydrogen", 1_000_000, 1_000_000, 1.25) == 1.5 * 1.25 + 7.5


def test_compare_defaults_exclude_carbon_and_argon(tmp_path, monkeypatch):
    from brickmagination import cli

    seen = []
    monkeypatch.setattr(cli, "run_build", lambda p, m, run_dir, **k: seen.append(m) or run_dir.mkdir(parents=True) or {
        "model": m, "valid": False, "parts": 0, "turns": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0,
        "stop_reason": "x", "est_cost_usd": None})
    cli.main(["compare", "--prompt", "x", "--out", str(tmp_path)])
    assert seen == ["gemini-4-hydrogen", "gemini-4-neon"]
    seen.clear()
    cli.main(["compare", "--prompt", "x", "--out", str(tmp_path), "--models", "gemini-4-carbon"])
    assert seen == ["gemini-4-carbon"]
    seen.clear()
    cli.main(["compare", "--prompt", "x", "--out", str(tmp_path / "ws"), "--models", " gemini-4-hydrogen , ,gemini-4-neon, "])
    assert seen == ["gemini-4-hydrogen", "gemini-4-neon"]  # whitespace and empty entries are ignored


# --- building a big script over several calls --------------------------------------------------------------------
SECT = '''
from brickagent import Assembly
from brickmagination.kit import put

SECTIONS = []
def section(f):
    SECTIONS.append(f); return f

def build():
    m = Assembly("t")
    for f in SECTIONS:
        f(m)
    return m

@section
def base(m):
    put(m, "plate 4x4", 0, 0, 0, color="green")
'''
MORE = '''@section
def tower(m):
    put(m, "brick 2x2", 1, 1, 1, color="red")
'''


def test_write_build_append_and_edit(tmp_path):
    r, prov, d = run(tmp_path, call("write_build", code=SECT), call("write_build", code=MORE, mode="append"),
                     call("write_build", code="color=\"blue\"", mode="edit", old="color=\"red\""),
                     call("write_build", code="x", mode="edit", old="no such text"),
                     call("write_build", code="x", mode="edit", old="color="),
                     call("finish", summary="ok"))
    texts = tool_texts(d)
    assert json.loads(texts[0].split("\n[budget")[0])["parts"] == 1
    assert json.loads(texts[1].split("\n[budget")[0])["parts"] == 2 and "def tower" in (d / "build_02.py").read_text()
    assert "def base" in (d / "build_02.py").read_text()  # append kept what was there
    assert 'color="blue"' in (d / "build_03.py").read_text() and 'color="red"' not in (d / "build_03.py").read_text()
    assert "matches 0 times" in texts[3] and "matches 2 times" in texts[4]  # nothing was run or versioned
    assert r["versions"] == 3 and r["valid"] and r["parts"] == 2 and (d / "build.py").read_text().count("def tower") == 1


def test_append_needs_existing_script_and_big_models_are_told_to_append(tmp_path):
    r, prov, d = run(tmp_path, call("write_build", code=MORE, mode="append"), call("write_build", code="x", mode="nope"),
                     max_parts=1100, max_turns=2)
    texts = tool_texts(d)
    assert "needs an existing script" in texts[0] and "unknown mode" in texts[1] and r["versions"] == 0
    first = prov.seen[1][0]["text"]
    assert "mode 'append'" in first and "SECTIONS" in first
    r2, prov2, _ = run(tmp_path / "small", call("finish", summary="x"), max_turns=1)
    assert "SECTIONS" not in prov2.seen[1][0]["text"]


def test_max_tokens_nudge_mentions_append(tmp_path):
    cut = Turn(text="", input_tokens=100, output_tokens=65536, stop_reason="MAX_TOKENS")
    r, prov, _ = run(tmp_path, cut, call("write_build", code=GOOD), call("finish", summary="ok"))
    nudge = [m for m in prov.seen[-1] if m["role"] == "user"][-1]["text"]
    assert "mode 'append'" in nudge and r["valid"]


@pytest.mark.parametrize("level", ["quiet", "debug"])
def test_a_brief_with_unexpected_types_does_not_stop_the_run(tmp_path, level, capsys):
    """The brief is any JSON object the model sent; logging it must never end the run, at any level."""
    from brickmagination.progress import set_level

    odd = Turn(text=json.dumps({"subject": 7, "target_parts": "lots", "masses": 3, "size_studs": {"w": [1, 2]}}),
               input_tokens=10, output_tokens=5)
    set_level(level)
    try:
        prov = Fake(odd, call("write_build", code=GOOD), call("finish", summary="done"))
        r = run_build("a test", "fake-model", provider=prov, run_dir=tmp_path / "run")
    finally:
        set_level(None)
    assert r["stop_reason"] == "finished" and r["valid"]
    err = capsys.readouterr().err
    assert ("debug: brief:" in err and "masses" not in err.split("debug: brief:")[1].splitlines()[0]) if level == "debug" else err == ""


def test_debug_lines_list_every_engine_issue_while_the_model_sees_twelve(tmp_path, monkeypatch, capsys):
    """The model gets the first 12 issues plus an omitted count; the debug log gets all of them."""
    from brickmagination.engine import RunResult
    from brickmagination.progress import set_level

    issues = [f"issue number {i:02d}" for i in range(20)]
    report = {"ok": False, "parts": 5, "components": 1, "issues": issues, "stats": {}}
    monkeypatch.setattr(agent, "run_build_script", lambda *a, **k: RunResult(0, "", "", dict(report)))
    set_level("debug")
    try:
        prov = Fake(BRIEF, call("write_build", code=GOOD))
        r = run_build("a test", "fake-model", provider=prov, run_dir=tmp_path / "run", max_turns=1)
    finally:
        set_level(None)
    seen = json.loads((tmp_path / "run" / "report_01.json").read_text())
    assert len(seen["issues"]) == 12 and seen["issues_omitted"] == 8
    err = capsys.readouterr().err
    assert "5 parts, 20 issue(s), e.g. issue number 00" in err
    assert all(f"debug:     - issue number {i:02d}" in err for i in range(20))
    assert r["stop_reason"] == "max_turns"
