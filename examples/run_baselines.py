"""Run the baseline policies through the environment and print their scores.

Usage (from the project root):  python examples/run_baselines.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl_env import TaskEnv, make_gc_orf_task, run_episode  # noqa: E402
from rl_env.baselines import oracle_policy, random_policy  # noqa: E402


def main() -> None:
    seeds = range(5)
    with TaskEnv(make_gc_orf_task, max_steps=12) as env:
        print("== oracle ==")
        for seed in seeds:
            r = run_episode(env, oracle_policy("gc_orf"), seed=seed)
            print(f"seed={seed} score={r.score:.2f} return={r.total_reward:+.3f} steps={r.steps}")

        print("== random ==")
        rng = random.Random(0)
        scores = []
        for seed in seeds:
            r = run_episode(env, random_policy(rng), seed=seed)
            scores.append(r.score)
            print(
                f"seed={seed} score={r.score:.2f} return={r.total_reward:+.3f} "
                f"steps={r.steps} truncated={r.truncated}"
            )
        print(f"random mean score: {sum(scores) / len(scores):.3f}")


if __name__ == "__main__":
    main()
