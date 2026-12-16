"""Log levels for the progress lines on stderr."""

import pytest

from brickmagination import cli, progress
from brickmagination.progress import debug, relay, set_level, warning


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(progress.ENV_VAR, raising=False)
    set_level(None)
    yield
    set_level(None)


def _emit_all():
    warning("t", "w-line")
    progress.progress("t", "i-line")
    debug("t", "d-line")


@pytest.mark.parametrize("level, shown", [
    ("quiet", set()),
    ("warning", {"w-line"}),
    ("info", {"w-line", "i-line"}),
    ("debug", {"w-line", "i-line", "d-line"}),
])
def test_each_level_shows_itself_and_everything_more_important(level, shown, capsys):
    set_level(level)
    _emit_all()
    err = capsys.readouterr().err
    assert {w for w in ("w-line", "i-line", "d-line") if w in err} == shown


def test_info_is_the_default_and_lines_are_marked(capsys):
    _emit_all()
    err = capsys.readouterr().err
    assert "[t] warning: w-line" in err and "[t] i-line" in err and "d-line" not in err


def test_the_environment_sets_the_level_and_the_flag_wins(monkeypatch, capsys):
    monkeypatch.setenv(progress.ENV_VAR, "DEBUG")
    debug("t", "from-env")
    set_level("warning")
    debug("t", "hidden")
    err = capsys.readouterr().err
    assert "from-env" in err and "hidden" not in err


def test_an_unknown_environment_level_falls_back_to_info(monkeypatch):
    monkeypatch.setenv(progress.ENV_VAR, "verbose")
    assert progress.level() == "info"


def test_bad_levels_are_refused():
    with pytest.raises(ValueError):
        set_level("loud")
    with pytest.raises(ValueError):
        progress.progress("t", "x", "quiet")


def test_relayed_child_lines_keep_their_level(capsys):
    set_level("info")
    assert relay(progress.CHILD_PREFIX + "debug\tinstructions\tchild-debug\n")
    assert relay(progress.CHILD_PREFIX + "warning\tinstructions\tchild-warn\n")
    assert relay(progress.CHILD_PREFIX + "shout\tinstructions\tchild-odd\x1b[31m\n")  # unknown level: shown as info
    assert not relay("an ordinary stderr line\n")
    err = capsys.readouterr().err
    assert "child-debug" not in err and "warning: child-warn" in err and "child-odd" in err and "\x1b" not in err


def test_say_sends_every_level_to_the_parent_from_a_child(monkeypatch, capsys):
    monkeypatch.setenv(progress.CHILD_ENV, "1")
    set_level("quiet")  # the child does not filter; the parent does
    progress.say("instructions", "page 2/20", "debug")
    assert capsys.readouterr().err == progress.CHILD_PREFIX + "debug\tinstructions\tpage 2/20\n"


def test_every_command_takes_log_level(monkeypatch):
    seen = {}
    monkeypatch.setattr("brickmagination.doctor.run_doctor", lambda: seen.setdefault("level", progress.level()) and 0)
    cli._main(["doctor", "--log-level", "debug"])
    assert seen["level"] == "debug"
