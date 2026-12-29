"""Run two baseline policies through the environment.

- oracle: writes an independent naive solver, runs it with run_python, submits the parsed answer.
          Should score 1.0 on every seed, which shows the task is solvable through the tools.
- random: emits random tool calls. Should score near 0, which shows the grader isn't trivially gamed.

Usage (from the project root):  python examples/run_baselines.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl_env import TaskEnv, make_gc_orf_task, run_episode  # noqa: E402

# An independent, deliberately naive solver: try every ATG and scan forward.
SOLVER = r"""
import json
from pathlib import Path

lines = Path("sequence.fasta").read_text().splitlines()
seq = "".join(l.strip() for l in lines if not l.startswith(">")).upper()
gc = round(100 * (seq.count("G") + seq.count("C")) / len(seq), 2)

TCAG = "TCAG"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
table = {}
idx = 0
for a in TCAG:
    for b in TCAG:
        for c in TCAG:
            table[a + b + c] = AA[idx]
            idx += 1

best = None  # (length, start, stop_end)
for i in range(len(seq) - 2):
    if seq[i:i + 3] != "ATG":
        continue
    for j in range(i, len(seq) - 2, 3):
        if table[seq[j:j + 3]] == "*":
            length = j + 3 - i
            if best is None or length > best[0] or (length == best[0] and i < best[1]):
                best = (length, i, j + 3)
            break

length, start, stop_end = best
protein = "".join(table[seq[k:k + 3]] for k in range(start, stop_end - 3, 3))
print("ANSWER: " + json.dumps({"gc_percent": gc, "orf_start": start,
                               "orf_length_nt": length, "protein": protein}))
"""


def oracle_policy():
    state = {"stage": 0}

    def policy(obs: str) -> str:
        if state["stage"] == 0:
            state["stage"] = 1
            return json.dumps({"tool": "run_python", "args": {"code": SOLVER}})
        match = re.search(r"ANSWER: (\{.*\})", obs)
        answer = json.loads(match.group(1)) if match else {}
        return json.dumps({"tool": "submit", "args": {"answer": answer}})

    return policy


def random_policy(rng: random.Random):
    def policy(obs: str) -> str:
        choice = rng.random()
        if choice < 0.25:
            return json.dumps({"tool": "list_files", "args": {}})
        if choice < 0.5:
            return json.dumps(
                {
                    "tool": "read_file",
                    "args": {"path": rng.choice(["sequence.fasta", "../etc/passwd", "nope.txt"])},
                }
            )
        if choice < 0.7:
            return json.dumps({"tool": "run_python", "args": {"code": "print(42)"}})
        if choice < 0.8:
            return "not json at all"
        return json.dumps(
            {
                "tool": "submit",
                "args": {
                    "answer": {
                        "gc_percent": rng.uniform(0, 100),
                        "orf_start": 0,
                        "orf_length_nt": 3,
                        "protein": "M",
                    }
                },
            }
        )

    return policy


def main() -> None:
    seeds = range(5)
    with TaskEnv(make_gc_orf_task, max_steps=12) as env:
        print("== oracle ==")
        for seed in seeds:
            r = run_episode(env, oracle_policy(), seed=seed)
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
