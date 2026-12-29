"""A tool-using, verifiable RL environment for LLM agents.

An episode works like this:
  1. reset(seed) builds a fresh workspace directory and writes the task's files into it.
  2. Each step, the agent sends one JSON tool call (as a string or dict).
  3. The episode ends when the agent calls `submit` (reward = grader score in [0, 1])
     or runs out of steps (truncated, score 0).

Rewards: -step_penalty per tool call, -invalid_penalty for malformed calls, and the
grader score on submit. The total return is the sum of these.

Safety: run_python runs under resource limits and an audit-hook sandbox (rl_env/sandbox.py).
It is defence in depth, not a complete boundary. See SECURITY.md; run untrusted policies
inside the container.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bio_tasks import Task
from .sandbox import Limits, run_sandboxed

MAX_OBS_CHARS = 4000

TOOL_DOCS = """Tools (reply with exactly one JSON object per step):
  {"tool": "list_files", "args": {}}
  {"tool": "read_file", "args": {"path": "<relative path>", "max_chars": 4000}}
  {"tool": "run_python", "args": {"code": "<python source>"}}   # stdlib only, cwd = workspace
  #   (no network, no subprocesses, no files outside the workspace)
  {"tool": "submit", "args": {"answer": {...}}}                  # ends the episode
"""

Action = str | dict
Policy = Callable[[str], Action]


class ToolError(Exception):
    """Raised for malformed or disallowed actions. The episode continues."""


@dataclass
class StepResult:
    observation: str
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    total_reward: float
    steps: int
    score: float
    truncated: bool
    detail: dict[str, float] = field(default_factory=dict)  # per-field scores on submit
    invalid_actions: int = 0


def _truncate(text: str, limit: int = MAX_OBS_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


_JSON = json.JSONDecoder(strict=False)  # tolerate raw newlines inside strings, common in code
_MAX_JSON_CANDIDATES = 200


def _extract_call(text: str) -> Any:
    """Return the first JSON object in text that has a "tool" field.

    Models often wrap the call in prose, code fences or <think> blocks, and some emit several
    calls at once. Only the first call counts: the agent has not seen the result it would need
    for a second one. If no object has a "tool" field, the first object is returned so that the
    caller can report what is wrong with it.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    first: Any = None
    error = ""
    pos = text.find("{")
    for _ in range(_MAX_JSON_CANDIDATES):
        if pos < 0:
            break
        try:
            obj, _end = _JSON.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            error = error or exc.msg
        except (RecursionError, ValueError):
            error = error or "too deeply nested or contains an oversized number"
        else:
            if "tool" in obj:
                return obj
            first = first or obj
        pos = text.find("{", pos + 1)
    if first is not None:
        return first
    raise ToolError(f"invalid JSON: {error}" if error else "reply with one JSON object")


def parse_action(action: Action) -> tuple[str, dict]:
    """Accept a dict, or a string containing a JSON tool call (see _extract_call)."""
    if isinstance(action, str):
        obj = _extract_call(action)
    elif isinstance(action, dict):
        obj = action
    else:
        raise ToolError("action must be a JSON string or object")
    if not isinstance(obj, dict) or "tool" not in obj:
        raise ToolError('action must contain a "tool" field')
    args = obj.get("args", {})
    if not isinstance(args, dict):
        raise ToolError('"args" must be an object')
    return str(obj["tool"]), args


class TaskEnv:
    def __init__(
        self,
        make_task: Callable[[int], Task],
        *,
        max_steps: int = 12,
        limits: Limits | None = None,
        step_penalty: float = 0.01,
        invalid_penalty: float = 0.05,
    ):
        self.make_task = make_task
        self.max_steps = max_steps
        self.limits = limits or Limits()
        self.step_penalty = step_penalty
        self.invalid_penalty = invalid_penalty
        self.task: Task | None = None
        self.steps = 0
        self.done = True
        self._workspace: Path | None = None
        self._scripts: Path | None = None
        self._total = 0.0

    # ----- lifecycle -------------------------------------------------------
    def reset(self, seed: int = 0) -> str:
        self.close()
        self.task = self.make_task(seed)
        self._workspace = Path(tempfile.mkdtemp(prefix="ws_"))
        self._scripts = Path(tempfile.mkdtemp(prefix="scripts_"))
        for name, content in self.task.files.items():
            path = self._workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        self.steps = 0
        self.done = False
        self._total = 0.0
        return f"{self.task.prompt}\n{TOOL_DOCS}\n[step 0/{self.max_steps}]"

    def close(self) -> None:
        for d in (self._workspace, self._scripts):
            if d is not None:
                shutil.rmtree(d, ignore_errors=True)
        self._workspace = self._scripts = None

    def __enter__(self) -> TaskEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ----- step ------------------------------------------------------------
    def step(self, action: Action) -> StepResult:
        if self.done or self.task is None:
            raise RuntimeError("Episode is over; call reset().")
        self.steps += 1
        reward = -self.step_penalty
        terminated = False
        info: dict[str, Any] = {}
        try:
            name, args = parse_action(action)
            if name == "submit":
                score, detail = self._grade(args)
                reward = score
                terminated = True
                info.update(score=score, detail=detail)
                obs = f"Submitted. score={score:.3f} per_field={detail}"
            else:
                obs = self._run_tool(name, args)
        except ToolError as exc:
            reward = -self.invalid_penalty
            obs = f"ERROR: {exc}"
            info["error"] = str(exc)

        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated:
            obs += "\n[episode truncated: out of steps]"
        else:
            obs += f"\n[step {self.steps}/{self.max_steps}]"

        self._total += reward
        self.done = terminated or truncated
        if self.done:
            info["total_reward"] = self._total
        return StepResult(obs, reward, terminated, truncated, info)

    # ----- tools -----------------------------------------------------------
    def _run_tool(self, name: str, args: dict) -> str:
        if name == "list_files":
            return self._list_files()
        if name == "read_file":
            return self._read_file(args)
        if name == "run_python":
            return self._run_python(args)
        raise ToolError(f"unknown tool {name!r}")

    def _resolve(self, rel: Any) -> Path:
        if not isinstance(rel, str) or not rel:
            raise ToolError("path must be a non-empty string")
        if "\0" in rel:
            raise ToolError("path must not contain null characters")
        root = self._workspace.resolve()
        try:
            path = (root / rel).resolve()
        except (OSError, RuntimeError, ValueError):
            raise ToolError("invalid path") from None
        if not path.is_relative_to(root):
            raise ToolError("path escapes the workspace")
        return path

    def _list_files(self) -> str:
        files = sorted(p for p in self._workspace.rglob("*") if p.is_file())
        lines = [f"{p.relative_to(self._workspace).as_posix()} ({p.stat().st_size} bytes)" for p in files]
        return _truncate("\n".join(lines)) or "(workspace is empty)"

    def _read_file(self, args: dict) -> str:
        path = self._resolve(args.get("path"))
        if not path.is_file():
            raise ToolError(f"no such file: {args.get('path')}")
        try:
            limit = max(1, min(int(args.get("max_chars", MAX_OBS_CHARS)), MAX_OBS_CHARS))
        except (TypeError, ValueError, OverflowError):
            raise ToolError("max_chars must be an integer") from None
        return _truncate(path.read_text(encoding="utf-8", errors="replace"), limit)

    def _run_python(self, args: dict) -> str:
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ToolError("code must be a non-empty string")
        try:
            code.encode("utf-8")
        except UnicodeEncodeError:
            raise ToolError("code must be valid Unicode text") from None
        outcome = run_sandboxed(
            code,
            workspace=self._workspace,
            scratch=self._scripts,
            limits=self.limits,
            name=f"script_{self.steps}.py",
        )
        if outcome.timed_out:
            return f"ERROR: timed out after {self.limits.wall_seconds}s (process group killed)"
        out = outcome.stdout
        if outcome.stderr:
            out += "\n[stderr]\n" + outcome.stderr
        return _truncate(out or "(no output)") + f"\n[exit code {outcome.returncode}]"

    def _grade(self, args: dict) -> tuple[float, dict]:
        answer = args.get("answer")
        if not isinstance(answer, dict):
            raise ToolError('submit needs {"answer": {...}} with an object value')
        try:
            return self.task.grader(answer, self.task.truth)
        except OverflowError:
            raise ToolError("answer contains a number that is too large") from None


def run_episode(
    env: TaskEnv,
    policy: Policy,
    seed: int = 0,
    on_step: Callable[[str, Action, StepResult], None] | None = None,
) -> EpisodeResult:
    """Roll out one episode. on_step(obs_before, action, result) is called after every step."""
    obs = env.reset(seed)
    result = EpisodeResult(total_reward=0.0, steps=0, score=0.0, truncated=False)
    while not env.done:
        action = policy(obs)
        res = env.step(action)
        if on_step is not None:
            on_step(obs, action, res)
        obs = res.observation
        if "error" in res.info:
            result.invalid_actions += 1
        if "score" in res.info:
            result.score = res.info["score"]
            result.detail = dict(res.info["detail"])
        result.total_reward = res.info.get("total_reward", result.total_reward)
        result.truncated = res.truncated
    result.steps = env.steps
    return result
