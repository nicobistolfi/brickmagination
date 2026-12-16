"""make_booklet's subprocess handling, with its runner (booklet._run_streaming) replaced: no LPub3D, no model, no API."""

import json
import sys

import pytest

from brickmagination import booklet
from brickmagination.engine import scrubbed_env

BUILD = "from brickagent import Assembly\ndef build():\n    return Assembly('m')\n"


@pytest.fixture(autouse=True)
def _warm_guard_tables():
    """These tests replace subprocess.run; build the guard's module tables (a subprocess) before they do."""
    from brickmagination import guard

    guard._tables()


@pytest.fixture
def run_dir(tmp_path):
    (tmp_path / "build.py").write_text(BUILD)
    (tmp_path / "palette.json").write_text("{}")
    return tmp_path


def test_booklet_runs_isolated_with_a_scrubbed_environment(run_dir, monkeypatch):
    for k in ("GEMINI_API_KEY", "DATABASE_URL", "PYTHONPATH", "SSH_AUTH_SOCK", "LPUB3D_BIN",
              "DYLD_INSERT_LIBRARIES", "LD_PRELOAD"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("QT_PLUGIN_PATH", "/opt/qt/plugins:rel::")
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        info = json.dumps({"pages": 3})
        return 0, f"{booklet._MARK}{kw['env']['BRICKMAGINATION_NONCE']}:{info}\n", "", False

    monkeypatch.setattr(booklet, "_run_streaming", fake_run)
    assert booklet.make_booklet(run_dir, title="t") == {"pages": 3}
    assert seen["cmd"][:2] == [sys.executable, "-I"]
    env = seen["env"]
    assert not {"GEMINI_API_KEY", "DATABASE_URL", "PYTHONPATH", "SSH_AUTH_SOCK"} & set(env)
    assert env["BRICKAGENT_SET"] == str(run_dir.resolve() / "palette.json")
    assert env["LPUB3D_BIN"] == "x" and env["QT_PLUGIN_PATH"] == "/opt/qt/plugins"  # a custom LPub3D keeps working
    assert "DYLD_INSERT_LIBRARIES" not in env and "LD_PRELOAD" not in env
    assert seen["cwd"] == run_dir.resolve() and env["BRICKMAGINATION_PROGRESS_CHILD"] == "1"


def test_tool_variables_are_only_for_the_booklet_process():
    environ = {"QT_PLUGIN_PATH": "/q", "DYLD_LIBRARY_PATH": "d", "LD_PRELOAD": "p", "LD_LIBRARY_PATH": "/l", "PATH": "/bin",
               "XDG_RUNTIME_DIR": "x", "WAYLAND_DISPLAY": "w", "API_KEY": "k"}
    assert scrubbed_env(environ) == {"PATH": "/bin"}
    assert scrubbed_env(environ, for_tools=True) == {"QT_PLUGIN_PATH": "/q", "LD_LIBRARY_PATH": "/l", "PATH": "/bin",
                                                     "XDG_RUNTIME_DIR": "x", "WAYLAND_DISPLAY": "w"}  # never DYLD_*/LD_PRELOAD


def test_a_timeout_becomes_a_runtime_error(run_dir, monkeypatch):
    monkeypatch.setattr(booklet, "_run_streaming", lambda cmd, **kw: (None, "", "partial \ufffd output", True))
    with pytest.raises(RuntimeError, match="timed out after 5s"):
        booklet.make_booklet(run_dir, title="t", timeout=5)


def test_a_failed_run_reports_the_stderr_tail(run_dir, monkeypatch):
    monkeypatch.setattr(booklet, "_run_streaming", lambda cmd, **kw: (1, "", "pybullet build time\nValueError: boom\n", False))
    with pytest.raises(RuntimeError, match="boom") as e:
        booklet.make_booklet(run_dir, title="t")
    assert "pybullet" not in str(e.value)


def test_a_rejected_script_is_not_run(run_dir, monkeypatch):
    (run_dir / "build.py").write_text("import os\n" + BUILD)
    monkeypatch.setattr(booklet, "_run_streaming", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(RuntimeError, match="not made"):
        booklet.make_booklet(run_dir, title="t")


def test_non_utf8_stderr_does_not_crash_make_booklet(run_dir, monkeypatch):
    """A real child process that writes invalid UTF-8 to stderr: make_booklet must report it, not raise UnicodeDecodeError."""
    real_run = booklet._run_streaming
    code = "import sys; sys.stderr.buffer.write(b'bad \\xff\\xfe bytes\\n'); sys.exit(3)"

    def run(cmd, **kw):
        return real_run([sys.executable, "-I", "-c", code], **kw)

    monkeypatch.setattr(booklet, "_run_streaming", run)
    with pytest.raises(RuntimeError, match="instructions failed") as e:
        booklet.make_booklet(run_dir, title="t")
    assert "bad" in str(e.value) and "\ufffd" in str(e.value)


def test_non_utf8_output_does_not_crash_the_engine_runner(tmp_path):
    from brickmagination.engine import run_build_script

    (tmp_path / "s.py").write_text("import sys\nsys.stderr.buffer.write(b'bad \\xff\\xfe bytes')\n"
                                   "from brickagent import Assembly\ndef build():\n    return Assembly('m')\n")
    r = run_build_script(tmp_path / "s.py", scrub_env=False)  # `sys` is outside the guard: trusted run
    assert "bad" in r.stderr and "\ufffd" in r.stderr


def test_a_booklet_marker_without_the_nonce_or_after_a_crash_is_not_believed(run_dir, monkeypatch):
    def forged(cmd, **kw):  # a script printing the bare marker, exiting 0
        return 0, f"{booklet._MARK}{json.dumps({'pages': 99})}\n", "", False

    monkeypatch.setattr(booklet, "_run_streaming", forged)
    with pytest.raises(RuntimeError, match="instructions failed"):
        booklet.make_booklet(run_dir, title="t")

    def crashed(cmd, **kw):
        return 1, f"{booklet._MARK}{kw['env']['BRICKMAGINATION_NONCE']}:{{}}\n", "boom", False

    monkeypatch.setattr(booklet, "_run_streaming", crashed)
    with pytest.raises(RuntimeError, match="instructions failed"):
        booklet.make_booklet(run_dir, title="t")


def test_streaming_relays_progress_lines_and_keeps_the_rest(tmp_path, capsys, monkeypatch):
    """A real child: its progress lines are shown at once (cleaned of control characters), everything else is kept."""
    monkeypatch.delenv("BRICKMAGINATION_LOG_LEVEL", raising=False)
    code = ("import sys\n"
            "sys.stderr.write('BRICKMAGINATION_PROGRESS:info\\tinstructions\\tstep 1/2\\x1b[2J\\n')\n"
            "sys.stderr.write('a warning\\n'); print('result')\n")
    rc, out, err, timed_out = booklet._run_streaming([sys.executable, "-I", "-c", code], cwd=tmp_path, env={}, timeout=30)
    assert (rc, out, err, timed_out) == (0, "result\n", "a warning\n", False)
    shown = capsys.readouterr().err
    assert "[instructions] step 1/2" in shown and "\x1b" not in shown


def test_streaming_kills_a_child_that_runs_too_long(tmp_path):
    rc, _, _, timed_out = booklet._run_streaming([sys.executable, "-I", "-c", "import time; time.sleep(30)"],
                                                 cwd=tmp_path, env={}, timeout=1)
    assert rc is None and timed_out


def test_cancelling_only_the_parent_kills_and_reaps_the_child(tmp_path):
    """Parent-only SIGINT (e.g. `kill -INT <pid>` of the CLI): the KeyboardInterrupt propagates and the child is gone."""
    import _thread
    import os
    import threading
    import time

    pid_file = tmp_path / "child.pid"
    code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"

    def interrupt_once_started():
        for _ in range(200):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.05)
        _thread.interrupt_main()  # KeyboardInterrupt in this (main) thread only, as a signal to the parent alone would

    threading.Thread(target=interrupt_once_started, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        booklet._run_streaming([sys.executable, "-I", "-c", code], cwd=tmp_path, env={}, timeout=60)
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):  # killed and reaped, not left running or as a zombie
        os.kill(pid, 0)
