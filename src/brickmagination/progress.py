"""Human-readable progress lines on stderr, so a user can follow a long run.

stdout stays reserved for the JSON result. Every line starts with a wall-clock time and a short tag, e.g.
    11:03:12 [gemini-4-neon] turn 2/25: waiting for the model...

Levels, from fewest lines to most:
    quiet    nothing (fatal errors and the JSON result are printed regardless)
    warning  only things that went wrong or were changed for you: retries, fallbacks, lowered caps
    info     the default: warnings plus every stage, model turn, build version and PDF page
    debug    info plus details: token counts, every engine issue, render timings, per-part fallback renders
Choose with --log-level on any command, or BRICKMAGINATION_LOG_LEVEL (the flag wins).
Never pass a key or other secret to these functions: only counts, names and paths.
"""

from __future__ import annotations

import os
import re
import sys
import time

LEVELS = ("quiet", "warning", "info", "debug")
DEFAULT_LEVEL = "info"
_RANK = {name: i for i, name in enumerate(LEVELS)}
ENV_VAR = "BRICKMAGINATION_LOG_LEVEL"

# Lines a subprocess prints with this prefix are passed through to the user's terminal by its parent (see booklet.py).
CHILD_PREFIX = "BRICKMAGINATION_PROGRESS:"
CHILD_ENV = "BRICKMAGINATION_PROGRESS_CHILD"

_level: str | None = None  # set_level() wins over the environment


def set_level(level: str | None) -> None:
    """Use `level` from now on (None: go back to BRICKMAGINATION_LOG_LEVEL or the default)."""
    global _level
    if level is not None and level not in _RANK:
        raise ValueError(f"unknown log level {level!r}: use one of {', '.join(LEVELS)}")
    _level = level


def level() -> str:
    if _level is not None:
        return _level
    env = os.environ.get(ENV_VAR, "").strip().lower()
    return env if env in _RANK else DEFAULT_LEVEL


def enabled(at: str) -> bool:
    """Whether a line at level `at` ("warning", "info" or "debug") is shown."""
    return _RANK[at] <= _RANK[level()]


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(text: str) -> str:
    """`text` without control characters. Progress lines can carry text from model-written scripts (error messages, or a
    line a build subprocess printed), and an escape sequence must not reach the user's terminal."""
    return _CONTROL.sub(" ", text)


def progress(tag: str, msg: str, at: str = "info") -> None:
    """Print one line on stderr if level `at` is enabled (flushed at once, so it shows even when stderr is a pipe)."""
    if at not in _RANK or at == "quiet":
        raise ValueError(f"cannot log at {at!r}")
    if not enabled(at):
        return
    mark = {"warning": "warning: ", "debug": "debug: "}.get(at, "")
    print(f"{time.strftime('%H:%M:%S')} [{clean(tag)}] {mark}{clean(msg)}", file=sys.stderr, flush=True)


def warning(tag: str, msg: str) -> None:
    progress(tag, msg, "warning")


def debug(tag: str, msg: str) -> None:
    progress(tag, msg, "debug")


def child_progress(tag: str, msg: str, at: str = "info") -> None:
    """From inside a subprocess whose stderr the parent reads: a line the parent shows as progress(tag, msg, at).
    Every level is sent; the parent decides what to show."""
    print(f"{CHILD_PREFIX}{at}\t{tag}\t{msg}", file=sys.stderr, flush=True)


def say(tag: str, msg: str, at: str = "info") -> None:
    """progress() in this process, or child_progress() when the parent asked for it (BRICKMAGINATION_PROGRESS_CHILD=1)."""
    (child_progress if os.environ.get(CHILD_ENV) == "1" else progress)(tag, msg, at)


def relay(line: str) -> bool:
    """If `line` is a child progress line, show it (subject to this process's level) and return True. A model-written
    script runs in the same child and can print such a line too, so the text is cut short and cleaned, and an unknown
    level is shown as info; it only ever reaches the terminal, never a decision."""
    if not line.startswith(CHILD_PREFIX):
        return False
    at, _, rest = line[len(CHILD_PREFIX):].rstrip("\n").partition("\t")
    tag, _, msg = rest.partition("\t")
    progress(tag[:40] or "child", msg[:300], at if at in ("warning", "info", "debug") else "info")
    return True


def seconds(s: float) -> str:
    """12.3 -> '12s', 185 -> '3m05s'."""
    s = max(0, round(s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"
