"""Evaluation harness: run a baseline policy over a seed range and summarise the results.

Examples:
  python -m rl_env --family gc_orf --policy oracle --seeds 0:20
  python -m rl_env --family motif_scan --policy random --seeds 50 --min-mean-score 0.2 \
      --out results/motif_random.json --trajectories results/motif_random.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean
from typing import Any, TextIO

from .baselines import oracle_policy, random_policy
from .env import EpisodeResult, TaskEnv, run_episode
from .registry import TASK_FAMILIES, get_task_factory

POLICIES = {
    "oracle": lambda family, seed: oracle_policy(family),
    "random": lambda family, seed: random_policy(random.Random(seed)),
}

_OBS_LOG_CHARS = 300


def parse_seeds(spec: str) -> range:
    """'20' -> seeds 0..19; '10:15' -> seeds 10..14."""
    if ":" in spec:
        lo, hi = spec.split(":", 1)
        return range(int(lo), int(hi))
    return range(int(spec))


def summarize(results: list[EpisodeResult], family: str, policy: str) -> dict[str, Any]:
    if not results:
        raise ValueError("no episodes to summarise")
    fields = sorted({k for r in results for k in r.detail})
    total_steps = sum(r.steps for r in results)
    return {
        "family": family,
        "policy": policy,
        "episodes": len(results),
        "mean_score": round(fmean(r.score for r in results), 4),
        "mean_return": round(fmean(r.total_reward for r in results), 4),
        "mean_steps": round(fmean(r.steps for r in results), 2),
        "truncation_rate": round(fmean(float(r.truncated) for r in results), 4),
        "invalid_action_rate": round(sum(r.invalid_actions for r in results) / max(total_steps, 1), 4),
        "per_field_accuracy": {f: round(fmean(r.detail.get(f, 0.0) for r in results), 4) for f in fields},
    }


def run_eval(
    family: str,
    policy_name: str,
    seeds: Iterable[int],
    *,
    max_steps: int = 12,
    trajectories: TextIO | None = None,
) -> dict[str, Any]:
    if policy_name not in POLICIES:
        raise KeyError(f"unknown policy {policy_name!r} (known: {', '.join(POLICIES)})")
    make_task = get_task_factory(family)
    results: list[EpisodeResult] = []
    with TaskEnv(make_task, max_steps=max_steps) as env:
        for seed in seeds:
            policy = POLICIES[policy_name](family, seed)
            log: list[dict[str, Any]] = []

            def on_step(obs: str, action: Any, res: Any, _log: list = log) -> None:
                _log.append(
                    {
                        "step": env.steps,
                        "observation": res.observation[:_OBS_LOG_CHARS],
                        "action": action if isinstance(action, str) else json.dumps(action),
                        "reward": res.reward,
                    }
                )

            result = run_episode(env, policy, seed=seed, on_step=on_step)
            results.append(result)
            if trajectories is not None:
                record = {
                    "family": family,
                    "policy": policy_name,
                    "seed": seed,
                    "score": result.score,
                    "steps": log,
                }
                trajectories.write(json.dumps(record) + "\n")
    return summarize(results, family, policy_name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rl-env-eval", description=__doc__.split("\n")[0])
    parser.add_argument("--family", required=True, choices=sorted(TASK_FAMILIES))
    parser.add_argument("--policy", required=True, choices=sorted(POLICIES))
    parser.add_argument("--seeds", default="10", help="'N' for seeds 0..N-1, or 'A:B'")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--out", type=Path, help="write the summary JSON to this file")
    parser.add_argument("--trajectories", type=Path, help="write one JSON line per episode")
    parser.add_argument(
        "--min-mean-score",
        type=float,
        help="exit with status 1 if the mean score is below this (for CI gates)",
    )
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    traj_file = None
    if args.trajectories:
        args.trajectories.parent.mkdir(parents=True, exist_ok=True)
        traj_file = args.trajectories.open("w", encoding="utf-8")
    try:
        summary = run_eval(args.family, args.policy, seeds, max_steps=args.max_steps, trajectories=traj_file)
    finally:
        if traj_file is not None:
            traj_file.close()

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.min_mean_score is not None and summary["mean_score"] < args.min_mean_score:
        print(
            f"FAIL: mean_score {summary['mean_score']} < {args.min_mean_score}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
