"""Static guard rail for build scripts written by a language model.

This is NOT a sandbox. It is a cheap AST check run before a model-written script is executed. It rejects:
  * imports outside a short allowlist (and star imports);
  * the Python builtins that open files, run code or reach internals (open, exec, eval, getattr, ...);
  * dunder and private attribute access;
  * names that give access to files, the network, processes, evaluation of strings or frames (os, sys, write, get_type_hints,
    gi_frame, ...): as an attribute anywhere, and as a bare name when the script has not defined it itself;
  * another module reached through an allowed one (typing.operator, dataclasses.sys), and any use of an imported module as a
    value (assigned, passed, returned): an imported module name may only be the base of an attribute access.
Nothing named in the script is ever imported by this check; the module tables are built once from the fixed allowlist.
A determined script can probably still get around a static check; see SECURITY.md. The point is to stop the common accidents
and the obvious mischief, and to tell the model why, as an ordinary tool result, so it can fix the script.
"""

from __future__ import annotations

import ast
import importlib
import json
import pkgutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

ALLOWED_IMPORTS = ("brickagent", "brickmagination.kit", "math", "itertools", "functools", "random", "dataclasses", "typing",
                   "collections", "__future__")
_EXTRA_ALLOWED = ("collections.abc",)  # importable and reachable as collections.abc, in addition to ALLOWED_IMPORTS

# Builtins a script may not use in any form (not even as a local name): open, exec, eval, getattr, ...
BANNED_BUILTINS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "breakpoint", "input", "help", "exit", "quit", "copyright", "credits", "license",
})
_WRITERS = frozenset({"write", "view", "export"})  # brickagent's own file writers: write(model, path), Assembly.write, view(...)
_EVALUATORS = frozenset({  # evaluate strings as code, or build code from strings
    "get_type_hints", "ForwardRef", "evaluate_forward_ref", "singledispatch", "singledispatchmethod",
    "attrgetter", "methodcaller", "make_dataclass"})
_FRAMES = frozenset({  # from a value to frames, code and globals without a dunder: gen.gi_frame.f_builtins["open"]
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "cr_origin", "ag_frame", "ag_code", "ag_await",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "f_trace", "tb_frame", "tb_next"})
_MODULES = frozenset({  # standard and third-party modules that give files, processes, the network, or interpreter internals
    "subprocess", "os", "sys", "socket", "pathlib", "shutil", "builtins", "importlib", "inspect", "ctypes", "runpy", "pickle",
    "marshal", "urllib", "http", "requests", "signal", "threading", "multiprocessing", "tempfile", "io", "operator", "types",
    "gc", "traceback", "linecache", "code", "codeop", "dis", "opcode", "site", "copyreg", "weakref", "atexit", "warnings",
    "glob", "posixpath", "ntpath", "genericpath", "stat", "posix", "nt", "zipimport", "imp", "sysconfig", "pkgutil",
    "contextlib", "json", "lzma", "keyword", "re", "pb",
    # libraries that engine/helper modules import for themselves and so expose as attributes (kit.np.save, catalog.Path)
    "np", "numpy", "scipy", "pybullet", "Path", "PurePath", "platformdirs"})
_FILE_OPS = frozenset({  # file-system and process helpers reachable on Path-like objects or re-exported by library modules
    "write_bytes", "write_text", "read_bytes", "read_text", "mkdir", "touch", "unlink", "rmdir", "rename", "symlink_to",
    "hardlink_to", "chmod", "files", "TemporaryDirectory", "NamedTemporaryFile", "mkdtemp", "mkstemp", "rmtree", "copyfile",
    "copytree", "system", "popen", "Popen"})
# Not banned on purpose: `open` and `replace` as attributes (`h.open` is an engine attribute, `str.replace` is everywhere) and
# `run` (no allowed API is named run, but it is too common a method name to ban blind).
# Attribute names banned wherever they appear; as bare names they are banned only when the script does not define them.
# (Builtin names such as `open` are only banned bare: `conn.open` is a real engine attribute.)
BANNED_ATTRS = _WRITERS | _EVALUATORS | _FRAMES | _MODULES | _FILE_OPS
_NEEDED_ATTRS = frozenset({"copy", "abc"})  # re-exported module names that are also ordinary attributes (list.copy, collections.abc)
_DUNDER_NAME_OK = {"__name__"}
_MAX_REPORTED = 8


def _why(name: str) -> str:
    if name in BANNED_BUILTINS:
        return "a builtin that opens files, runs code or reaches Python internals"
    if name in _WRITERS:
        return "brickagent's file writing; the harness writes and renders the model itself"
    if name in _EVALUATORS:
        return "it can evaluate strings as code"
    if name in _FILE_OPS:
        return "it reads or writes files or starts processes"
    if name in _FRAMES:
        return "it reaches frames and globals"
    return "it gives access to files, the network, processes or Python internals"


def _is_dunder(s: str) -> bool:
    return len(s) > 4 and s.startswith("__") and s.endswith("__")


def _bad_component(part: str) -> bool:
    """True for a module-path component or imported/alias name that is banned, private or dunder."""
    return (part in BANNED_BUILTINS or part in BANNED_ATTRS or (part.startswith("_") and part != "__future__"))


@dataclass(frozen=True)
class _Tables:
    ok: bool  # False when the tables could not be built: every script is then rejected (fail closed) and the build is retried
    allowed: frozenset[str]  # modules a script may import
    broken: frozenset[str]  # allowed modules that failed to import: scripts naming them are rejected (fail closed)
    modattrs: dict[str, dict[str, str]]  # allowed module -> {attribute: allowed module it holds}
    foreign: dict[str, frozenset[str]]  # allowed module -> attributes that hold modules outside the allowlist
    foreign_objs: dict[str, frozenset[str]]  # brickagent/kit module -> attributes whose object is defined outside brickagent
    foreign_names: frozenset[str]  # union of the foreign module names, minus the ones that are also ordinary attributes


_PLAIN = (int, float, complex, str, bytes, bool, type(None), tuple, list, dict, set, frozenset)
_OWN_ROOTS = ("brickagent", "brickmagination")


def _compute() -> dict:
    """Walk the fixed allowlist and the installed brickagent package and describe what each module exposes. Imports heavy
    modules (pybullet, scipy), so it runs in a short-lived subprocess (see _tables). No name from a script is ever imported."""
    names = {m for m in ALLOWED_IMPORTS if m != "__future__"} | set(_EXTRA_ALLOWED)
    broken: set[str] = set()
    try:
        import brickagent

        names |= {m.name for m in pkgutil.walk_packages(brickagent.__path__, "brickagent.", onerror=lambda _n: None)}
    except Exception:  # noqa: BLE001 - fail closed: brickagent itself stays in `names` and is marked broken below
        pass
    mods: dict[str, ModuleType] = {}
    for n in sorted(names):
        try:
            mods[n] = importlib.import_module(n)
        except Exception:  # noqa: BLE001 - any failure to import an allowlisted module makes scripts using it be rejected
            broken.add(n)
    modattrs: dict[str, dict[str, str]] = {"brickmagination": {"kit": "brickmagination.kit"}}
    foreign: dict[str, list[str]] = {}
    foreign_objs: dict[str, list[str]] = {}
    for n, m in mods.items():
        held = {a: v.__name__ for a, v in vars(m).items() if isinstance(v, ModuleType) and not a.startswith("_")}
        modattrs[n] = {a: t for a, t in held.items() if t in names}
        foreign[n] = sorted(a for a, t in held.items() if t not in names)
        if n.split(".")[0] == "brickagent" or n == "brickmagination.kit":
            # a name this module merely imported (pathlib.Path, tempfile.TemporaryDirectory, importlib.resources.files)
            # is not part of its API: scripts may not reach it through here
            out = []
            for a, v in vars(m).items():
                if a.startswith("_") or isinstance(v, (ModuleType, *_PLAIN)):
                    continue
                origin = getattr(v, "__module__", None) or type(v).__module__
                if not isinstance(origin, str) or origin.split(".")[0] not in _OWN_ROOTS:
                    out.append(a)
            foreign_objs[n] = sorted(out)
    return {"allowed": sorted(names), "broken": sorted(broken), "modattrs": modattrs, "foreign": foreign,
            "foreign_objs": foreign_objs}


_TABLES_MARK = "BRICKMAGINATION_GUARD_TABLES:"
_cache: _Tables | None = None
_UNAVAILABLE = _Tables(False, frozenset(), frozenset(), {}, {}, {}, frozenset())


class GuardUnavailable(RuntimeError):
    """The script check could not be set up (its module tables could not be built). This is a fault of the installation, not of
    the script: callers must stop and report it, never show it to the model as a reason to rewrite its script."""


_lock = threading.Lock()
_last_failure = ""  # why the last table build failed (operator-facing: shown in GuardUnavailable, never to the model)


def _build_tables() -> _Tables:
    """Compute the tables in a short-lived subprocess with the scrubbed environment. The subprocess is not an isolation
    boundary for the harness (it imports the same libraries the callers already load); what it buys is that the tables are
    computed in an interpreter started in isolated mode (-I) with only the allowlisted environment, so a stray module or a
    PYTHON*/LD_* variable of the caller cannot alter which names count as allowed. Any failure returns _UNAVAILABLE."""
    global _last_failure
    from .engine import PATH_PRELUDE, scrubbed_env

    code = PATH_PRELUDE + f"import json; from brickmagination.guard import _compute; print({_TABLES_MARK!r} + json.dumps(_compute()))"
    p = None
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code], env=scrubbed_env(), capture_output=True, text=True,
                           errors="replace", timeout=180)
        if p.returncode != 0:
            _last_failure = f"exit code {p.returncode}: {p.stderr.strip()[-600:]}"
            return _UNAVAILABLE
        line = next(ln for ln in p.stdout.splitlines() if ln.startswith(_TABLES_MARK))
        d = json.loads(line[len(_TABLES_MARK):])
        union = frozenset(a for f in d["foreign"].values() for a in f) - _NEEDED_ATTRS
        return _Tables(True, frozenset(d["allowed"]), frozenset(d["broken"]), d["modattrs"],
                       {k: frozenset(v) for k, v in d["foreign"].items()},
                       {k: frozenset(v) for k, v in d["foreign_objs"].items()}, union)
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError, KeyError, TypeError, AttributeError) as e:
        _last_failure = f"{type(e).__name__}: {str(e)[:300]}" + (f"; stderr: {p.stderr.strip()[-400:]}" if p is not None else "")
        return _UNAVAILABLE


def _tables() -> _Tables:
    """The module tables, built once per process from the fixed allowlist. A failed build is not remembered: the next call
    tries again. Raises GuardUnavailable while no build has worked."""
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                t = _build_tables()
                if not t.ok:
                    raise GuardUnavailable("the script check could not start: its module tables could not be built "
                                           f"(the interpreter subprocess failed: {_last_failure or 'no detail'}); check the installation")
                _cache = t
    return _cache


def allowed_modules() -> frozenset[str]:
    """Every module a script may import (the allowlist plus brickagent's own submodules)."""
    return _tables().allowed


def module_allowed(name: str) -> bool:
    return name in _tables().allowed


def foreign_modules(module: str) -> frozenset[str]:
    """Names in allowed module `module` that hold modules outside the allowlist (typing.operator, dataclasses.sys, ...)."""
    return _tables().foreign.get(module, frozenset())  # raises GuardUnavailable rather than answering "none"


def _resolve(node: ast.AST, bound: dict[str, str]) -> str | None:
    """The allowed module that `node` is, when it is an imported module name or an attribute chain of submodules; else None."""
    t = _tables()
    if isinstance(node, ast.Name):
        return bound.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve(node.value, bound)
        if base:
            return t.modattrs.get(base, {}).get(node.attr)
    return None


def _import_violations(node: ast.AST, line: int, bound: dict[str, str], out: list[tuple[int, str]]) -> None:
    t = _tables()

    def bad(msg: str) -> None:
        out.append((line, msg))

    if isinstance(node, ast.Import):
        for a in node.names:
            parts = [p for p in a.name.split(".") + ([a.asname] if a.asname else []) if _bad_component(p)]
            if parts:
                bad(f"import of '{a.name}' is not allowed ('{parts[0]}': {_why(parts[0])})")
            elif a.name not in t.allowed and a.name not in ALLOWED_IMPORTS:
                bad(f"import of '{a.name}' is not allowed")
            elif a.name in t.broken:
                bad(f"import of '{a.name}' is not available here")
            elif a.asname:
                bound[a.asname] = a.name
            else:
                root = a.name.split(".")[0]  # `import a.b.c` binds `a`
                bound[root] = root
        return
    mod = node.module or ""
    if node.level:
        bad("relative imports are not allowed")
        return
    if any(a.name == "*" for a in node.names):
        bad("star imports are not allowed; import the names you use")
    if mod == "brickmagination":  # `from brickmagination import kit` is fine, nothing else is
        for a in node.names:
            if a.name == "*":
                continue
            if a.name != "kit":
                bad(f"'from brickmagination import {a.name}' is not allowed (only brickmagination.kit)")
            elif a.asname and _bad_component(a.asname):
                bad(f"importing the name '{a.asname}' is not allowed ({_why(a.asname)})")
            elif "brickmagination.kit" in t.broken:
                bad("import of 'brickmagination.kit' is not available here")
            else:
                bound[a.asname or "kit"] = "brickmagination.kit"
        return
    parts = [p for p in mod.split(".") if mod and _bad_component(p)]
    if parts:
        bad(f"import from '{mod}' is not allowed ('{parts[0]}': {_why(parts[0])})")
        return
    if mod != "__future__" and mod not in t.allowed:
        bad(f"import from '{mod}' is not allowed")
        return
    if mod in t.broken:
        bad(f"import from '{mod}' is not available here")
        return
    for a in node.names:
        if a.name == "*":
            continue
        name = next((x for x in (a.name, a.asname) if x and _bad_component(x)), None)
        full = f"{mod}.{a.name}"
        if name:
            bad(f"importing the name '{name}' is not allowed ({_why(name)})")
        elif a.name in t.foreign.get(mod, ()):
            bad(f"importing the module '{a.name}' from '{mod}' is not allowed")
        elif a.name in t.foreign_objs.get(mod, ()):
            bad(f"importing '{a.name}' from '{mod}' is not allowed: it is defined outside brickagent, not part of its API")
        elif full in t.broken:
            bad(f"import of '{full}' is not available here")
        elif a.name in t.modattrs.get(mod, {}) or full in t.allowed:
            bound[a.asname or a.name] = t.modattrs.get(mod, {}).get(a.name) or full


def _bindings(tree: ast.AST) -> set[str]:
    """Names the script itself binds (assignment, loop and with targets, function arguments, def/class, except/match captures)."""
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.add(n.rest)
    return names


def check_source(source: str) -> list[str]:
    """Return one message per violation (empty list = allowed). A syntax error is not a violation: running the script
    reports it with the usual traceback."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    t = _tables()  # raises GuardUnavailable: a harness fault, not a script problem
    found: list[tuple[int, str]] = []
    bound: dict[str, str] = {}  # imported module name (or alias) -> the allowed module it is
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _import_violations(node, getattr(node, "lineno", 0) or 0, bound, found)
    local = _bindings(tree)
    parent = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

    def is_base(n: ast.AST) -> bool:
        p = parent.get(id(n))
        return isinstance(p, ast.Attribute) and p.value is n

    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0) or 0

        def bad(msg: str, line: int = line) -> None:
            found.append((line, msg))

        if isinstance(node, ast.Name):
            if node.id in BANNED_BUILTINS:
                bad(f"use of '{node.id}' is not allowed ({_why(node.id)})")
            elif _is_dunder(node.id) and node.id not in _DUNDER_NAME_OK:
                bad(f"use of '{node.id}' is not allowed")
            elif node.id in BANNED_ATTRS and isinstance(node.ctx, ast.Load) and node.id not in local:
                bad(f"use of '{node.id}' is not allowed ({_why(node.id)}; the script does not define it)")
            elif node.id in bound and isinstance(node.ctx, ast.Load) and not is_base(node):
                bad(f"the module '{node.id}' cannot be used as a value; only attribute access ('{node.id}.name') is allowed")
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                bad(f"dunder attribute access '.{node.attr}' is not allowed")
            elif node.attr.startswith("_"):
                bad(f"private attribute access '.{node.attr}' is not allowed")
            elif node.attr in BANNED_ATTRS:
                bad(f"attribute '.{node.attr}' is not allowed ({_why(node.attr)})")
            elif node.attr in t.foreign_names:
                bad(f"attribute '.{node.attr}' is not allowed (it names a module that allowed modules re-export)")
            else:
                base = _resolve(node.value, bound)
                if base and f"{base}.{node.attr}" in t.broken:
                    bad(f"'{base}.{node.attr}' is a module that cannot be loaded and is not allowed")
                elif base == "brickmagination" and node.attr != "kit":
                    bad(f"'brickmagination.{node.attr}' is not allowed (only brickmagination.kit)")
                elif base and node.attr in t.foreign.get(base, ()):
                    bad(f"'{base}.{node.attr}' is another module and is not allowed")
                elif base and node.attr in t.foreign_objs.get(base, ()):
                    bad(f"'{base}.{node.attr}' is defined outside brickagent and is not part of its API")
                elif _resolve(node, bound) and not is_base(node) and isinstance(node.ctx, ast.Load):
                    bad(f"the module '{_resolve(node, bound)}' cannot be used as a value; only attribute access is allowed")
    return [f"line {ln}: {msg}" for ln, msg in sorted(set(found))]


def explain(violations: list[str]) -> str:
    shown = violations[:_MAX_REPORTED]  # script problems only; a GuardUnavailable never gets here
    more = f"\n... and {len(violations) - len(shown)} more" if len(violations) > len(shown) else ""
    return ("script rejected before running: it uses something build scripts may not use.\n"
            + "\n".join(shown) + more
            + "\nBuild scripts may import only: " + ", ".join(m for m in ALLOWED_IMPORTS if m != "__future__")
            + ". An imported module may only be used as `module.name`: it cannot be assigned, passed or returned. "
            "They may not touch files, the network, the operating system, or Python internals "
            "(open, exec, eval, os, sys, subprocess, getattr, dunder attributes, ...). "
            "Place bricks through brickagent and brickmagination.kit only.")


def _generated_join(source: str) -> bool:
    """True if `source` is exactly the join script brickmagination.modules generates (it uses runpy/pathlib itself)."""
    try:
        from .modules import join_script
    except ImportError:  # modules.py is not part of every slice of the package
        return False
    try:
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PLACE" for t in node.targets):
                return source == join_script(ast.literal_eval(node.value))
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):  # not our generated script
        return False
    return False


def check_file(path: str | Path) -> str | None:
    """Message to show the model if the script at `path` must not run, else None.

    The join script that brickmagination itself generates for the modules path is accepted verbatim, and the module scripts it
    runs (modules/*/build.py, model-written) are checked too."""
    p = Path(path)
    source = p.read_text()
    if _generated_join(source):
        for sub in sorted((p.parent / "modules").glob("*/build.py")):
            v = check_source(sub.read_text())
            if v:
                return f"module script {sub.parent.name}/build.py: " + explain(v)
        return None
    v = check_source(source)
    return explain(v) if v else None
