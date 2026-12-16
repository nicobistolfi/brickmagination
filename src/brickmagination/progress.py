"""Human-readable progress lines on stderr, so a user can follow a long run.

stdout stays reserved for the JSON result. Every line starts with a wall-clock time and a short tag, e.g.
    11:03:12 [gemini-4-neon] turn 2/25: waiting for the model...
Set BRICKMAGINATION_QUIET=1 to turn them off. Never pass a key or other secret to progress(): only counts, names and paths.
"""

from __future__ import annotations

import os
import re
import sys
import time

# Lines a subprocess prints with this prefix are passed through to the user's terminal by its parent (see booklet.py).
CHILD_PREFIX = "BRICKMAGINATION_PROGRESS:"


def quiet() -> bool:
    return os.environ.get("BRICKMAGINATION_QUIET", "").strip() not in ("", "0")


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(text: str) -> str:
    """`text` without control characters. Progress lines can carry text from model-written scripts (error messages, or a
    line a build subprocess printed), and an escape sequence must not reach the user's terminal."""
    return _CONTROL.sub(" ", text)


def progress(tag: str, msg: str) -> None:
    """Print one progress line on stderr (flushed at once, so it shows even when stderr is a pipe)."""
    if quiet():
        return
    print(f"{time.strftime('%H:%M:%S')} [{clean(tag)}] {clean(msg)}", file=sys.stderr, flush=True)


def child_progress(tag: str, msg: str) -> None:
    """From inside a subprocess whose stderr the parent reads: a line the parent shows as progress(tag, msg)."""
    print(f"{CHILD_PREFIX}{tag}\t{msg}", file=sys.stderr, flush=True)


def say(tag: str, msg: str) -> None:
    """progress() in this process, or child_progress() when the parent asked for it (BRICKMAGINATION_PROGRESS_CHILD=1)."""
    (child_progress if os.environ.get("BRICKMAGINATION_PROGRESS_CHILD") == "1" else progress)(tag, msg)


def relay(line: str) -> bool:
    """If `line` is a child progress line, show it and return True. A model-written script runs in the same child and can
    print such a line too, so the text is cut short and cleaned; it only ever reaches the terminal, never a decision."""
    if not line.startswith(CHILD_PREFIX):
        return False
    tag, _, msg = line[len(CHILD_PREFIX):].rstrip("\n").partition("\t")
    progress(tag[:40] or "child", msg[:300])
    return True


def seconds(s: float) -> str:
    """12.3 -> '12s', 185 -> '3m05s'."""
    s = max(0, round(s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"
