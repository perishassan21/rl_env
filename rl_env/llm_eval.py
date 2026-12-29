"""Evaluate real models and write a comparison table.

The API key is read from OPENROUTER_API_KEY. To change keys, set a new value.

Examples:
  rl-env-llm --check-key
  rl-env-llm --models qwen/qwen4-35b-a3b mistralai/mistral-5-nano --seeds 3 --max-cost 0.50
  rl-env-llm --base-url http://localhost:11434/v1 --models llama3.2     # local Ollama
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .env import EpisodeResult, TaskEnv, run_episode
from .evaluate import parse_seeds, summarize
from .llm import (
    OPENROUTER_URL,
    ApiError,
    BudgetExceeded,
    ChatClient,
    FatalApiError,
    LLMPolicy,
    ModelUnavailable,
)
from .registry import TASK_FAMILIES, get_task_factory

_MAX_FAILURES_IN_A_ROW = 2


def protect_process() -> None:
    """Stop other processes of this user reading our memory or environment (Linux).

    The parent holds the API key and the grader's truth, and agent code runs as the same user.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        raise OSError("could not protect the process that holds the API key")


def describe_key(info: dict, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    left = info.get("limit_remaining")
    parts = ["Key accepted."]
    parts.append(
        f"Limit remaining: ${left:.2f}." if isinstance(left, (int, float)) else "No spending limit set."
    )
    try:
        expires = datetime.fromisoformat(str(info["expires_at"]).replace("Z", "+00:00"))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
    except (KeyError, ValueError):
        parts.append("No expiry date reported.")
    else:
        days = (expires - now).days
        parts.append(f"Expires {expires:%Y-%m-%d} ({days} days left).")
        if days < 7:
            parts.append("WARNING: create a replacement key soon.")
    return " ".join(parts)


def evaluate_model(
    client: ChatClient, model: str, family: str, seeds: Iterable[int], *, max_steps: int, log: Any
) -> tuple[dict[str, Any] | None, Exception | None]:
    """Run one model on one family. Returns (row or None, the error that stopped it or None)."""
    results: list[EpisodeResult] = []
    failed = in_a_row = 0
    cost_before, unpriced_before = client.cost, client.unpriced_calls
    stopped: Exception | None = None
    with TaskEnv(get_task_factory(family), max_steps=max_steps) as env:
        for seed in seeds:
            steps: list[dict[str, Any]] = []

            def on_step(obs: str, action: Any, res: Any, _steps: list = steps) -> None:
                _steps.append({"action": action, "observation": res.observation, "reward": res.reward})

            record = {"model": model, "family": family, "seed": seed, "score": None, "steps": steps}
            try:
                result = run_episode(env, LLMPolicy(client, model), seed=seed, on_step=on_step)
            except (ApiError, BudgetExceeded) as exc:
                # An API failure says nothing about the model's ability, so it is not scored as 0.
                record["error"] = str(exc)
                if isinstance(exc, BudgetExceeded):
                    stopped = exc
                else:
                    failed += 1
                    in_a_row += 1
                    print(f"  {model} {family} seed={seed}: API error: {exc}", file=sys.stderr)
                    if (
                        isinstance(exc, (FatalApiError, ModelUnavailable))
                        or in_a_row >= _MAX_FAILURES_IN_A_ROW
                    ):
                        stopped = exc
            else:
                in_a_row = 0
                results.append(result)
                record.update(score=result.score, detail=result.detail, total_reward=result.total_reward)
                print(f"  {model} {family} seed={seed}: score={result.score:.2f} steps={result.steps}")
            log.write(json.dumps(record) + "\n")
            log.flush()
            if stopped is not None:
                break
    if not results:
        return None, stopped
    row = summarize(results, family, model)
    row["model"] = row.pop("policy")
    row["solved_rate"] = round(sum(r.score == 1.0 for r in results) / len(results), 4)
    row["api_failures"] = failed
    row["cost_usd"] = None if client.unpriced_calls > unpriced_before else round(client.cost - cost_before, 6)
    return row, stopped


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Family | Episodes | Mean score | Fully solved | Mean steps | Invalid actions | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r["family"], -r["mean_score"])):
        cost = "n/a" if r["cost_usd"] is None else f"${r['cost_usd']:.4f}"
        lines.append(
            f"| `{r['model']}` | `{r['family']}` | {r['episodes']} | {r['mean_score']:.2f} | "
            f"{r['solved_rate']:.0%} | {r['mean_steps']:.1f} | {r['invalid_action_rate']:.0%} | {cost} |"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rl-env-llm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--models", nargs="+", default=[], help="model names, as the API lists them")
    p.add_argument("--families", nargs="+", default=sorted(TASK_FAMILIES), choices=sorted(TASK_FAMILIES))
    p.add_argument("--seeds", default="3", help="'N' for seeds 0..N-1, or 'A:B' (default 3)")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4000, help="limit on each reply, including reasoning")
    p.add_argument("--max-cost", type=float, default=1.0, help="stop once this many US dollars are spent")
    p.add_argument("--base-url", default=OPENROUTER_URL)
    p.add_argument("--key-env", default="OPENROUTER_API_KEY", help="environment variable holding the key")
    p.add_argument("--out", type=Path, default=Path("results"), help="folder for the results")
    p.add_argument("--check-key", action="store_true", help="only check the key; costs nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.check_key and not args.models:
        parser.error("give at least one model with --models")
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError:
        parser.error("--seeds must look like 5 or 10:15")
    if not args.check_key and (len(seeds) == 0 or args.max_steps < 1):
        parser.error("--seeds and --max-steps must cover at least one episode and one step")
    protect_process()
    try:
        client = ChatClient(
            os.environ.get(args.key_env, ""),
            base_url=args.base_url,
            max_cost=args.max_cost,
            max_tokens=args.max_tokens,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if client.is_openrouter:
        if not os.environ.get(args.key_env, "").strip():
            print(f"ERROR: no API key found. Set {args.key_env} first.", file=sys.stderr)
            return 2
        try:
            print(describe_key(client.key_info()))
        except ApiError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    if args.check_key:
        if not client.is_openrouter:
            print("--check-key only works with OpenRouter")
        return 0

    models = list(dict.fromkeys(args.models))
    families = list(dict.fromkeys(args.families))
    most = len(models) * len(families) * len(seeds) * args.max_steps
    print(f"Up to {most} model calls, stopping at about ${args.max_cost:.2f}.")

    out = args.out / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    try:
        out.mkdir(parents=True)
    except OSError as exc:
        print(f"ERROR: cannot write results: {exc}", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = []
    status = 0
    stop_all = False
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as log:
        for model in models:
            for family in families:
                row, stopped = evaluate_model(client, model, family, seeds, max_steps=args.max_steps, log=log)
                if row is not None:
                    rows.append(row)
                if stopped is not None:
                    status = 1
                    if isinstance(stopped, (FatalApiError, BudgetExceeded)):
                        print(f"STOPPED: {stopped}", file=sys.stderr)
                        stop_all = True
                    else:
                        print(f"SKIPPED the rest of {model}.", file=sys.stderr)
                    break
            if stop_all:
                break

    settings = {
        "seeds": args.seeds,
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "temperature": client.temperature,
        "complete": status == 0 and all(r["api_failures"] == 0 for r in rows),
    }
    summary = {"settings": settings, "total_cost_usd": round(client.cost, 6), "results": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if rows:
        table = markdown_table(rows)
        (out / "summary.md").write_text(table + "\n", encoding="utf-8")
        print("\n" + table)
    print(f"\n{client.calls} calls, ${client.cost:.4f} reported cost. Results: {out}")
    if client.unpriced_calls:
        print(
            f"NOTE: {client.unpriced_calls} calls reported no cost, so the spending cap did not count them."
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
