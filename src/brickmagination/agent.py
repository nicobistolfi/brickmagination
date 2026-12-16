"""The build loop: a model writes build scripts, the engine checks them, the model looks at renders until done.

Build scripts are untrusted model-written Python run locally in a subprocess (cwd = run folder, secrets scrubbed
from the environment, timeout). They are not sandboxed beyond that.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .buildtools import ANGLES, HARD_CAP, SEND_PX, cap_from_brief, is_valid, load_image, render, sheet, slugify  # noqa: F401
from .brief import make_brief
from .engine import run_build_script
from .guard import GuardUnavailable
from .palette import palette_for, pieces_available, summary, write_palette_data
from .progress import debug, enabled, progress, seconds, warning
from .prompts import BUILD_SYSTEM
from .providers import (ApiKeyError, Provider, ProviderError, Turn, call_token_limit, cap_mult, default_call_tokens,
                        estimate_cost, make_provider, safe_model)

TOOLS = [
    {"name": "write_build",
     "description": "Save the build script (must define build() -> Assembly), run it under the palette and "
                    "return the engine check report and stats, or the traceback. mode 'replace' (default): code is the "
                    "complete script. mode 'append': code is added to the end of the current script (build a big model over "
                    "several calls). mode 'edit': the exact text in `old` (must occur once in the current script) is "
                    "replaced by code (small fixes without resending the script).",
     "parameters": {"type": "object", "properties": {
         "code": {"type": "string", "description": "the script, the text to append, or the replacement text"},
         "mode": {"type": "string", "enum": ["replace", "append", "edit"]},
         "old": {"type": "string", "description": "mode edit only: exact existing text to replace"}},
                    "required": ["code"]}},
    {"name": "view",
     "description": "Render the current model (valid or not) and return the images, tiled and labelled.",
     "parameters": {"type": "object", "properties": {"angles": {"type": "array", "items": {"type": "string", "enum": list(ANGLES)},
                                                                "description": "e.g. [\"home\", \"front\", \"back\", \"top\"]"}},
                    "required": ["angles"]}},
    {"name": "finish",
     "description": "Declare the build done. Accepted only if the last write_build was valid, one connected piece and within the part cap.",
     "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


# --- run ---------------------------------------------------------------------------------------------------------
def _jsonable_turn(t: Turn) -> dict:
    return {"role": "assistant", "text": t.text, "calls": [{"name": c.name, "args": c.args} for c in t.calls],
            "input_tokens": t.input_tokens, "output_tokens": t.output_tokens, "stop": t.stop_reason}


@dataclass
class _State:
    version: int = 0
    script: str = ""
    report: dict | None = None  # engine report (+stats) of the last write_build, None if it crashed
    error: str = ""             # traceback tail if it crashed
    mpd: Path | None = None
    views: int = 0
    best: dict | None = None    # last VALID build: {version, script, mpd, report}; kept if the run is cut short
    log: list = field(default_factory=list)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


class Run:
    def __init__(self, provider: Provider, prompt: str, run_dir: Path, *, image: tuple[str, bytes] | None = None,
                 max_parts: int = 60, stock: int | None = None, max_turns: int = 25,
                 max_output_tokens: int = 250_000, wall_clock: float = 1800, script_timeout: float = 120,
                 max_cost: float = 3.0, max_total_tokens: int = 1_000_000, max_renders: int = 20, model: str | None = None,
                 call_tokens: int = 32768, palette: dict | None = None):
        self.p, self.prompt, self.dir, self.image = provider, prompt, run_dir, image
        self.model = model or provider.model
        self.call_tokens = call_tokens  # output tokens (thinking included) allowed per model call
        self.max_cost, self.max_total_tokens, self.max_renders = max_cost, max_total_tokens, max_renders
        self.t0 = time.time()
        self.max_parts, self.max_turns, self.max_out, self.wall = max_parts, max_turns, max_output_tokens, wall_clock
        self.script_timeout = script_timeout
        self.stock = stock
        self.palette = palette if palette is not None else palette_for(stock)
        self.s = _State()
        self.tin = self.tout = self.turns = 0
        self.transcript = (run_dir / "transcript.jsonl").open("a")

    # transcript never contains image bytes or secrets: only text, tool args and file names
    def _log(self, rec: dict) -> None:
        self.transcript.write(json.dumps(rec) + "\n")
        self.transcript.flush()

    # -- tools --
    def write_build(self, code: str, mode: str = "replace", old: str = "") -> str:
        s = self.s
        if mode == "append" or mode == "edit":
            if not s.script:
                return json.dumps({"ok": False, "error": f"mode {mode!r} needs an existing script: send the first one with mode 'replace'"})
            if mode == "append":
                code = s.script.rstrip("\n") + "\n\n" + code
            elif not old or s.script.count(old) != 1:
                return json.dumps({"ok": False, "error": "mode 'edit': `old` must match the current script exactly once "
                                   f"(it matches {s.script.count(old) if old else 0} times). Nothing was changed."})
            else:
                code = s.script.replace(old, code)
        elif mode != "replace":
            return json.dumps({"ok": False, "error": f"unknown mode {mode!r}: use replace, append or edit"})
        s.version += 1
        n = s.version
        script = self.dir / f"build_{n:02d}.py"
        script.write_text(code)
        mpd = self.dir / f"model_{n:02d}.mpd"
        res = run_build_script(script, self.dir / "palette.json", timeout=self.script_timeout, mpd_path=mpd,
                               cwd=self.dir, scrub_env=True)
        s.script, s.mpd = code, (mpd if mpd.exists() else None)
        all_issues: list[str] = []  # the full engine report, for the progress lines
        if res.report is None:
            s.report = None
            err = "\n".join(ln for ln in res.stderr.splitlines() if not ln.startswith("pybullet build time"))
            tail = "script timed out after %gs" % self.script_timeout if res.timed_out else err.strip()[-1800:]
            s.error = tail or f"script exited with code {res.exit_code} and produced no report"
            out = {"ok": False, "error": "the script did not run to completion", "traceback_tail": s.error}
        else:
            s.error = ""
            rep = dict(res.report)
            s.report = rep
            issues = rep["issues"]
            out = {"ok": rep["ok"] and rep["parts"] <= self.max_parts, "engine_ok": rep["ok"], "parts": rep["parts"],
                   "part_cap": self.max_parts, "components": rep["components"],
                   "issues": [_clip(i, 400) for i in issues[:12]]}
            if len(issues) > 12:
                out["issues_omitted"] = len(issues) - 12
            if rep["parts"] > self.max_parts:
                over = f"over the part cap: {rep['parts']} parts, cap is {self.max_parts}"
                out["issues"].append(over)
                all_issues = [*issues, over]
            else:
                all_issues = list(issues)
            out["stats"] = rep["stats"]
            if is_valid(rep, self.max_parts):
                s.best = {"version": n, "script": code, "mpd": mpd, "report": rep}
        (self.dir / f"report_{n:02d}.json").write_text(json.dumps(out, indent=1))
        self._progress_build(n, mode, out, all_issues)
        return json.dumps(out)

    def _progress_build(self, n: int, mode: str, out: dict, all_issues: list[str]) -> None:
        """Progress lines for one write_build. `out` is what the model sees (issues cut to 12, each clipped); `all_issues` is
        the full engine report, so the count and the debug lines are complete."""
        how = "" if mode == "replace" else f" ({mode})"
        if "traceback_tail" in out:
            last = next((ln.strip() for ln in reversed(out["traceback_tail"].splitlines()) if ln.strip()), "no detail")
            progress(self.model, f"  build v{n}{how}: script failed: {last[:160]}  -> the model will fix it")
            for ln in out["traceback_tail"].strip().splitlines()[-8:]:
                debug(self.model, f"    | {ln[:200]}")
        elif out["ok"]:
            progress(self.model, f"  build v{n}{how}: VALID, {out['parts']} parts (cap {out['part_cap']})")
        else:
            first = all_issues[0][:140] if all_issues else "not one connected piece"
            progress(self.model, f"  build v{n}{how}: {out['parts']} parts, {len(all_issues)} issue(s), e.g. {first}")
            for issue in all_issues:
                debug(self.model, f"    - {issue}")

    def call_tool(self, c) -> tuple[str, list, bool]:
        """Run one tool call: (text for the model, images, finished). Arguments of the wrong type are a tool error."""
        if c.error:  # the arguments never parsed: tell the model, do not run the tool with empty arguments
            return f"{c.name} NOT RUN: {c.error}", [], False
        args = c.args if isinstance(c.args, dict) else {}
        if c.name == "write_build":
            code, mode, old = args.get("code", ""), args.get("mode") or "replace", args.get("old") or ""
            if not all(isinstance(x, str) for x in (code, mode, old)):
                return "write_build NOT RUN: `code`, `mode` and `old` must be strings", [], False
            return self.write_build(code, mode, old), [], False
        if c.name == "view":
            ang = args.get("angles") or ["home"]
            ang = ang if isinstance(ang, list) else [ang]
            if not all(isinstance(a, str) for a in ang):
                return "view NOT RUN: `angles` must be a list of strings", [], False
            text, images = self.view(ang)
            return text, images, False
        if c.name == "finish":
            problem = self.finish_problem()
            progress(self.model, "  finish: accepted" if not problem else f"  finish refused: {problem.splitlines()[0][:140]}")
            return ("finish REFUSED: " + problem, [], False) if problem else ("Accepted.", [], True)
        return f"unknown tool {c.name!r}; available: write_build, view, finish", [], False

    def view(self, angles: list[str]) -> tuple[str, list]:
        s = self.s
        if not s.mpd:
            return "No model to render yet: the last write_build did not produce one. Fix the script first.", []
        angles = [a for a in dict.fromkeys(angles or ["home"]) if a in ANGLES][:4] or ["home"]
        if s.views >= self.max_renders:
            return f"no renders left ({self.max_renders} per run). No more renders: work from the engine report and finish.", []
        s.views += 1
        progress(self.model, f"  rendering v{s.version} from {', '.join(angles)} with LPub3D "
                             f"(render {s.views}/{self.max_renders})...")
        done, errors = [], []
        for a in angles:
            png = self.dir / "renders" / f"v{s.version:02d}_{a}.png"
            try:
                t = time.time()
                render(s.mpd, png, a)
                done.append((a, png))
                debug(self.model, f"    {a} view rendered in {seconds(time.time() - t)}")
            except RuntimeError as e:
                errors.append(f"{a}: {e}")
        if not done:
            return "Render failed: " + "; ".join(errors), []
        data = sheet(done)
        (self.dir / "renders" / f"v{s.version:02d}_sheet{s.views:02d}.png").write_bytes(data)
        note = f"Views, left to right then top to bottom: {', '.join(a for a, _ in done)}. Model version {s.version}"
        note += ("" if s.report and s.report["ok"] else " (this version is NOT valid yet)")
        note += (f". Failed: {'; '.join(errors)}" if errors else ".")
        return note + f" Renders left: {self.max_renders - s.views} of {self.max_renders}.", [("image/png", data)]

    def finish_problem(self) -> str | None:
        r = self.s.report
        if r is None:
            return "the last write_build did not run; there is no valid model. Fix the script and run write_build."
        if not r["ok"]:
            return "the last build is not valid; fix these issues first:\n" + "\n".join(_clip(i, 300) for i in r["issues"][:8])
        if r["components"] != 1:
            return f"the build has {r['components']} connected pieces; it must be one."
        if r["parts"] > self.max_parts:
            return f"the build has {r['parts']} parts, over the cap of {self.max_parts}."
        return None

    # -- budget --
    def spent(self) -> float | None:
        """Estimated USD so far (input billed at INPUT_MULT x, so it errs high); None if the model has no known price."""
        return estimate_cost(self.model, self.tin, self.tout, cap_mult(self.model))

    def used(self, turn_no: int) -> dict[str, float]:
        """Fraction used of each budget."""
        f = {"turns": turn_no / self.max_turns, "time": (time.time() - self.t0) / self.wall,
             "output tokens": self.tout / self.max_out}
        c = self.spent()
        if c is not None:
            f["cost"] = c / self.max_cost
        else:
            f["tokens"] = (self.tin + self.tout) / self.max_total_tokens
        return f

    def money_text(self) -> str:
        """'est. $0.42 of $3.00' (or tokens when the model has no known price), for progress lines."""
        c = self.spent()
        return f"est. ${c:.2f} of ${self.max_cost:.2f}" if c is not None else \
            f"{self.tin + self.tout:,} of {self.max_total_tokens:,} tokens"

    def limits_text(self) -> str:
        c = self.spent()
        money = f"cost cap ${self.max_cost:.2f} (estimated)" if c is not None else \
            f"token cap {self.max_total_tokens:,} (no price known for this model)"
        return (f"{self.max_turns} turns, {money}, {self.wall / 60:.0f} minutes wall clock, {self.max_parts} parts, "
                f"{self.max_renders} renders")

    def big_note(self) -> str:
        if self.max_parts <= 400:
            return ""
        return ("This is a big model, and one reply can only hold about 60,000 tokens (thinking included): do NOT try to "
                "write the whole script at once. Make a first write_build that defines the imports, helpers and a build() "
                "that runs a list of section functions, then add sections with write_build mode 'append', for example\n"
                "  SECTIONS = []\n  def section(f): SECTIONS.append(f); return f\n"
                "  def build(): m = Assembly('x'); [f(m) for f in SECTIONS]; return m\n"
                "  @section\n  def hull(m): ...\n"
                "and later calls append `@section\\ndef deck(m): ...` and so on (every call re-runs and checks the whole script). "
                "Use mode 'edit' for small fixes. Use loops and helpers.\n\n")

    def budget_note(self, turn_no: int) -> str:
        """One compact line for every tool result, plus a nudge once the tightest budget is 75% / 90% used."""
        c, b = self.spent(), self.s.best
        money = f"cost ${c:.2f}/${self.max_cost:.2f}" if c is not None else \
            f"tokens {self.tin + self.tout:,}/{self.max_total_tokens:,}"
        el = time.time() - self.t0
        best = f"build_{b['version']:02d} ({b['report']['parts']} parts)" if b else "none"
        line = (f"[budget: turns {turn_no}/{self.max_turns}, {money}, time {el:.0f}/{self.wall:.0f} s, "
                f"renders {self.s.views}/{self.max_renders}, last valid build {best}]")
        name, frac = max(self.used(turn_no).items(), key=lambda kv: kv[1])
        left = self.max_turns - turn_no
        if frac >= 0.9 or left <= 2:
            if left <= 2 and frac < 0.9:
                name, frac = "turns", turn_no / self.max_turns
            line += f"\nBUDGET {frac:.0%} of {name} used: make ONLY the fixes needed for a valid build, then call finish."
        elif frac >= 0.75:
            line += f"\nBUDGET {frac:.0%} of {name} used: stop exploring and converge on a valid build."
        else:
            return line
        if b:
            line += f" You have a valid build ({best}); finishing now is safe, it is kept if the run ends."
        else:
            line += " You have NO valid build yet: unless you get one, the run ends with no result."
        return line

    # -- loop --
    def run(self, brief: dict, deadline: float | None = None, first_message: str | None = None) -> str:
        palette_text = summary(self.palette)
        first = (f"Build this: {self.prompt or '(see the reference image)'}\n\nPart cap: at most {self.max_parts} parts.\n\n"
                 f"Palette:\n{palette_text}\n\nBrief:\n{json.dumps(brief, indent=1)}\n\n"
                 f"Budget for this run: {self.limits_text()}. Every tool result ends with a [budget: ...] line showing "
                 "what is used. Plan for it: get a VALID build early (even a simple one), then improve it; renders are "
                 "the expensive part, so look only when it will change what you do. Reserve the last turns for fixing "
                 "and calling finish. If the run ends on a limit, your last valid build is kept.\n\n"
                 + self.big_note() + "Write your first full build script now with write_build.")
        first = first_message or first
        msgs: list[dict] = [{"role": "user", "text": first, "images": [self.image] if self.image else []}]
        self._log({"role": "user", "text": first, "images": len(msgs[0]["images"])})
        t0, empty = time.time(), 0
        self.t0 = t0
        deadline = t0 + self.wall
        for turn_no in range(1, self.max_turns + 1):
            if time.time() > deadline:
                return "wall_clock"
            if self.tout >= self.max_out:
                return "max_output_tokens"
            c = self.spent()
            if c is not None and c >= self.max_cost:
                return "max_cost"
            if c is None and self.tin + self.tout >= self.max_total_tokens:
                return "max_total_tokens"
            self.turns = turn_no
            progress(self.model, f"turn {turn_no}/{self.max_turns}: waiting for the model "
                                 f"(elapsed {seconds(time.time() - t0)}, {self.money_text()})...")
            asked = time.time()
            turn = self.p.complete(BUILD_SYSTEM, msgs, TOOLS, max_output_tokens=self.call_tokens, deadline=deadline)
            self.tin += turn.input_tokens
            self.tout += turn.output_tokens
            names = ", ".join(c.name for c in turn.calls) or "no tool call"
            progress(self.model, f"turn {turn_no}: model replied in {seconds(time.time() - asked)} "
                                 f"({turn.output_tokens:,} tokens out) -> {names}")
            debug(self.model, f"  tokens this turn: {turn.input_tokens:,} in / {turn.output_tokens:,} out; run total "
                              f"{self.tin:,} in / {self.tout:,} out; stop reason {turn.stop_reason}")
            if not turn.calls and turn.text:
                debug(self.model, f"  model text without a tool call: {turn.text.strip()[:200]}")
            msgs.append({"role": "assistant", "turn": turn})
            self._log(_jsonable_turn(turn))
            if not turn.calls:
                empty += 1
                if empty >= 3:
                    return "no_tool_calls"
                nudge = "Use the tools. Call write_build with a full script, view to look, or finish when valid and done."
                if turn.stop_reason == "MAX_TOKENS":
                    nudge = ("Your last reply hit the output limit while thinking and produced nothing. Think much less: "
                             "write a short, simple script now and call write_build. For a big model, send the script in several "
                             "smaller write_build calls with mode 'append'.")
                nudge += "\n" + self.budget_note(turn_no)
                msgs.append({"role": "user", "text": nudge, "images": []})
                self._log({"role": "user", "text": nudge})
                continue
            empty = 0
            results, finished = [], False
            for c in turn.calls:
                try:
                    text, images, done = self.call_tool(c)
                    finished = finished or done
                except (GuardUnavailable, ProviderError):
                    raise  # not the model's fault: stop the run (see run_build)
                except Exception as e:  # safety net: a tool that blows up on odd arguments is a tool error, not a dead run
                    text, images = f"{c.name} failed with an internal error ({type(e).__name__}: {str(e)[:300]}); check the arguments", []
                text += "\n" + self.budget_note(turn_no)
                results.append((c, text, images))
                self._log({"role": "tool", "name": c.name, "result": _clip(text, 6000), "images": len(images)})
            if finished:
                return "finished"
            msgs.append({"role": "tool", "results": results})
        return "max_turns"


def finalize(run_dir: Path, run: Run, brief: dict | None, stop: str, started: float, model: str, error: str = "") -> dict:
    s = run.s
    b = s.best  # the last VALID build wins over a later broken one, so a cap never throws good work away
    script, mpd, rep = (b["script"], b["mpd"], b["report"]) if b else (s.script, s.mpd, s.report)
    if script:
        (run_dir / "build.py").write_text(script)
    if mpd and mpd.exists():
        shutil.copy(mpd, run_dir / "model.mpd")
        try:
            render(run_dir / "model.mpd", run_dir / "final_home.png", "home")
        except RuntimeError:
            pass
    valid = is_valid(rep, run.max_parts)
    result = {
        "model": model, "prompt": run.prompt, "run_dir": str(run_dir), "valid": valid, "parts": rep["parts"] if rep else 0,
        "components": rep["components"] if rep else 0, "versions": s.version,
        "kept_version": b["version"] if b else None, "turns": run.turns, "views": s.views,
        "input_tokens": run.tin, "output_tokens": run.tout,
        "est_cost_usd": estimate_cost(model, run.tin, run.tout),
        "est_cost_capped_basis_usd": estimate_cost(model, run.tin, run.tout, cap_mult(model)),
        "caps": {"max_turns": run.max_turns, "max_cost_usd": run.max_cost if estimate_cost(model, 0, 0) is not None else None,
                 "max_total_tokens": run.max_total_tokens if estimate_cost(model, 0, 0) is None else None,
                 "wall_clock_s": run.wall, "max_output_tokens": run.max_out, "max_renders": run.max_renders},
        "seconds": round(time.time() - started, 1), "stop_reason": stop,
        "final_issues": (rep["issues"][:5] if rep else [s.error[-300:]] if s.error else []),
        "final_home_render": "final_home.png" if (run_dir / "final_home.png").exists() else None,
    }
    if error:
        result["error"] = error
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


STOP_TEXT = {  # stop_reason -> words for the progress line
    "finished": "the model called finish", "max_turns": "turn limit reached", "max_cost": "cost cap reached",
    "max_total_tokens": "token cap reached", "max_output_tokens": "output-token cap reached",
    "wall_clock": "wall-clock limit reached", "no_tool_calls": "the model stopped using its tools",
    "interrupted": "interrupted (Ctrl-C)", "error": "stopped by an error",
}


def run_build(prompt: str, model: str, *, image: str | Path | None = None, max_parts: int | None = None, stock: int | None = None,
              palette: str | Path | None = None, out: str | Path = "runs", provider: Provider | None = None, run_dir: Path | None = None,
              max_turns: int = 25, max_output_tokens: int = 250_000, wall_clock: float = 1800,
              max_cost: float = 3.0, max_total_tokens: int = 1_000_000, max_renders: int = 20, call_tokens: int | None = None,
              reasoning: str | None = "medium") -> dict:
    """One whole run: brief, then the build loop. Returns the result dict (also written to result.json)."""
    started = time.time()
    call_tokens, limit = call_tokens or default_call_tokens(model), call_token_limit(model)
    if limit and call_tokens > limit:
        warning(model, f"--max-call-tokens {call_tokens} is over the model's limit; using {limit}")
        call_tokens = limit
    if run_dir is None:
        run_dir = Path(out) / f"{datetime.now():%Y%m%d-%H%M%S}-{slugify(prompt or 'image')}-{safe_model(model)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt or "")
    img = None
    if image:
        shutil.copy(image, run_dir / f"reference{Path(image).suffix}")
        img = load_image(image)
    pdata = palette_for(stock, palette)
    write_palette_data(run_dir / "palette.json", pdata)
    avail = pieces_available(pdata)  # total pieces owned when the palette is a personal inventory, else None
    provider = provider or make_provider(model, reasoning=reasoning)
    user_cap = max_parts
    max_parts = max_parts or HARD_CAP
    if avail is not None and max_parts > avail:
        warning(model, f"part cap {max_parts} lowered to the {avail} pieces the palette holds")
        max_parts = avail
    run = Run(provider, prompt, run_dir, image=img, max_parts=max_parts, stock=stock, max_turns=max_turns,
              max_output_tokens=max_output_tokens, wall_clock=wall_clock, max_cost=max_cost,
              max_total_tokens=max_total_tokens, max_renders=max_renders, model=model, call_tokens=call_tokens,
              palette=pdata)
    progress(model, f"caps: {run.limits_text()}; output tokens {max_output_tokens:,}")
    progress(model, f"run folder: {run_dir}")
    brief, stop, error = None, "error", ""
    try:
        progress(model, "planning: asking the model for a design brief...")
        brief, bt = make_brief(provider, prompt, img, summary(pdata), max_parts,
                              deadline=started + wall_clock)
        run.tin, run.tout = bt.input_tokens, bt.output_tokens
        (run_dir / "brief.json").write_text(json.dumps(brief, indent=1))
        if user_cap is None:  # the cap follows the brief's target unless the caller fixed one
            run.max_parts = cap_from_brief(brief, limit=avail)
        subject = brief.get("subject") if isinstance(brief.get("subject"), str) else ""
        target = brief.get("target_parts")
        if enabled("debug"):  # the brief is whatever JSON object the model sent: describe it without assuming types
            masses = brief.get("masses")
            debug(model, "brief: " + json.dumps({k: brief[k] for k in ("size_studs", "height_plates", "symmetry", "target_parts")
                                                 if k in brief}, default=str)[:300]
                  + (f", {len(masses)} masses" if isinstance(masses, list) else ""))
        progress(model, f"brief ready in {seconds(time.time() - started)}"
                        + (f": {subject[:80]}" if subject else "")
                        + (f", aiming for ~{target} parts" if isinstance(target, (int, float)) else "")
                        + f" (cap {run.max_parts}). Building...")
        run._log({"role": "brief", **{k: v for k, v in _jsonable_turn(bt).items() if k != "role"}})
        stop = run.run(brief)
    except (ApiKeyError, GuardUnavailable):
        raise  # the CLI shows its message; a broken script check is not the model's fault, so it is never fed back to it
    except ProviderError as e:
        error = str(e)[:1500]
        stop = "wall_clock" if time.time() > started + wall_clock else "error"
    except Exception as e:  # anything unexpected: keep the best valid build and write result.json rather than lose the run
        error = f"{type(e).__name__}: {str(e)[:1400]}"
        stop = "error"
    except KeyboardInterrupt:
        stop = "interrupted"
    finally:
        run.transcript.close()
    if error:
        warning(model, f"the run stopped on an error: {error.splitlines()[0][:200] if error else ''}")
    progress(model, f"build loop ended: {STOP_TEXT.get(stop, stop)}. Saving the best valid version and a final render...")
    r = finalize(run_dir, run, brief, stop, started, model, error)
    # what the adapter actually sent (None: nothing, the provider default applied), and what was asked for
    r["reasoning"] = getattr(provider, "reasoning", getattr(provider, "thinking_level", reasoning))
    r["reasoning_requested"] = reasoning
    if palette is not None:
        r["palette_file"], r["pieces_available"] = str(palette), avail
    (run_dir / "result.json").write_text(json.dumps(r, indent=1))
    progress(model, f"done: valid={r['valid']} stop={r['stop_reason']} parts={r['parts']} turns={r['turns']} "
          f"tokens {r['input_tokens']:,} in / {r['output_tokens']:,} out, est ${r['est_cost_usd'] if r['est_cost_usd'] is not None else '?'} "
          f"(cap basis ${r['est_cost_capped_basis_usd'] if r['est_cost_capped_basis_usd'] is not None else '?'}), {r['seconds']}s")
    return r
