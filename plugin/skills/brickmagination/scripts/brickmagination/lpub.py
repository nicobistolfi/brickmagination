"""Run LPub3D as a subprocess with a timeout, retries, and cleanup of only the processes we started."""

import fcntl
import os
import shutil
import tempfile
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BIN = "/Applications/LPub3D.app/Contents/MacOS/LPub3D"


def lpub3d_bin() -> str:
    return os.environ.get("LPUB3D_BIN", DEFAULT_BIN)


def available() -> bool:
    return Path(lpub3d_bin()).exists()


class LPubError(RuntimeError):
    pass


@dataclass
class Result:
    seconds: float
    attempts: int
    output: str


def _kill_group(proc: subprocess.Popen) -> None:
    """Terminate the process group we started (LPub3D spawns helpers), escalating to SIGKILL."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            continue


LOCK_PATH = Path(tempfile.gettempdir()) / "brickmagination-lpub3d.lock"


class _Lock:
    """Cross-process lock: two LPub3D instances at once were seen to hang each other on this Mac."""

    def __enter__(self):
        self.f = open(LOCK_PATH, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def run(args: list[str], *, cwd: Path, timeout: float = 180, retries: int = 2, expect: Path | None = None) -> Result:
    """Run LPub3D with `args`. A try fails on timeout, non-zero exit, or `expect` not being written.

    Each try gets its own process group, which is killed on timeout so no hung LPub3D is left behind.
    """
    binary = lpub3d_bin()
    if not Path(binary).exists():
        raise LPubError(f"LPub3D not found at {binary}; install it or set LPUB3D_BIN")
    cwd.mkdir(parents=True, exist_ok=True)
    with _Lock():
        return _run_locked(binary, args, cwd, timeout, retries, expect)


def _run_locked(binary, args, cwd, timeout, retries, expect) -> Result:
    start, last = time.perf_counter(), ""
    for attempt in range(1, retries + 2):
        if expect is not None:
            expect.unlink(missing_ok=True)
        # -ApplePersistenceIgnoreState: after a killed run macOS state restoration can hang the next start
        proc = subprocess.Popen([binary, "-ApplePersistenceIgnoreState", "YES", *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout)
            last = out or ""
            if proc.returncode == 0 and (expect is None or (expect.exists() and expect.stat().st_size > 0)):
                return Result(time.perf_counter() - start, attempt, last)
            last = f"exit {proc.returncode}; expected output {'present' if expect and expect.exists() else 'missing'}\n{last}"
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            last = f"timed out after {timeout:g}s"
        finally:
            if proc.poll() is None:
                _kill_group(proc)
        time.sleep(1)
    raise LPubError(f"LPub3D failed after {retries + 1} tries ({' '.join(args[:6])} ...): {last[-1500:]}")


def render_png(mpd: Path, png: Path, *, viewpoint: str = "home", size: int = 1000, work: Path, **kw) -> Result:
    """Render one view of the whole model (the .mpd should have no step breaks it cares about)."""
    return run(["--liblego", "-i", str(png), "-w", str(size), "-h", str(size), "--viewpoint", viewpoint, str(mpd)],
               cwd=work, expect=png, **kw)


def export_pdf(mpd: Path, pdf: Path, *, work: Path, **kw) -> Result:
    """Export LPub3D's own step pages. Never passes --fade-steps or --highlight-step: they persist in the shared
    LPub3D preferences and made every later run, even plain renders, slow until reset."""
    return run(["--process-export", "--export-option", "pdf", "--output-file", str(pdf), "--liblego", str(mpd)],
               cwd=work, expect=pdf, **kw)


def clean(work: Path) -> None:
    shutil.rmtree(work, ignore_errors=True)
