# rl-env

[![CI](https://github.com/perishassan21/rl_env/actions/workflows/ci.yml/badge.svg)](https://github.com/perishassan21/rl_env/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12%20|%203.13-blue)
![deps](https://img.shields.io/badge/dependencies-none-brightgreen)

A verifiable, tool-using reinforcement-learning environment for LLM agents. An agent works in a
sandboxed workspace, calls tools one JSON object per step, and ends the episode with `submit`.
The reward comes from a deterministic grader, so no model is needed to score an episode.

The standard library is the only runtime dependency. Every task family has a seeded generator,
a hidden ground truth, a grader with per-field partial credit, and an independent reference solver.

## Architecture

```
          reset(seed)                       step(action)
 Task ──▶ workspace/ (files)  ◀──────────── agent (LLM or policy)
  │        ├─ sequence.fasta                 │  one JSON tool call per step
  │        └─ motif.txt                      ▼
  │                                  ┌───────────────────────┐
  │   hidden truth ─────────────────▶│  grader(answer, truth)│──▶ reward in [0, 1]
  │                                  └───────────────────────┘
  │   tools: list_files · read_file · run_python (sandboxed) · submit
```

| Module | Role |
|---|---|
| `rl_env/env.py` | `TaskEnv` (reset / step / close), tool dispatch, reward accounting, `run_episode` |
| `rl_env/bio_tasks.py` | `Task`, genetic code, ORF finder, `gc_orf` family |
| `rl_env/motif_tasks.py` | `motif_scan` family: both-strand motif search with exact positions |
| `rl_env/sandbox.py` | resource limits, process-group kill, and the audit-hook sandbox for `run_python` |
| `rl_env/seccomp.py` | kernel seccomp-bpf filter (Linux x86_64 and aarch64) |
| `rl_env/registry.py` | name → task factory |
| `rl_env/baselines.py` | oracle solvers (one per family) and a random policy |
| `rl_env/evaluate.py` | evaluation harness and CLI (`rl-env-eval` / `python -m rl_env`) |

## Quick start

```bash
pip install -e ".[dev]"

python -m unittest discover tests -v                 # 74 tests
ruff check . && ruff format --check .                # lint and format

rl-env-eval --family gc_orf --policy oracle --seeds 20
rl-env-eval --family motif_scan --policy random --seeds 50 \
    --trajectories results/motif_random.jsonl        # one JSON line per episode
```

Or run inside the hardened container (no network, read-only root, no capabilities):

```bash
docker build -t rl-env .
docker run --rm --init --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --pids-limit 128 --memory 512m --memory-swap 512m --cpus 1 \
  rl-env
```

## Using it with an agent

A policy is any callable `obs: str -> action`, where `action` is a JSON string or dict.

```python
from rl_env import TaskEnv, make_gc_orf_task, run_episode


def my_llm_policy(obs: str) -> str:
    # Send `obs` to your model and return its reply. The env parses one JSON object from it.
    ...


with TaskEnv(make_gc_orf_task, max_steps=12) as env:
    result = run_episode(env, my_llm_policy, seed=7)
    print(result.score, result.detail, result.invalid_actions)
```

Invalid JSON, unknown tools, and path escapes return an error observation and a small penalty.
The episode continues, so the agent can recover.

## Task families

**`gc_orf`**: given a FASTA file with line wrapping and a soft-masked lowercase region, report
GC content, and the start, length, and protein translation of the longest forward-frame ORF.
Four equal-weight fields.

**`motif_scan`**: given a sequence and a motif, report the reverse complement and every
occurrence on the forward and reverse strands (overlaps counted). Three equal-weight fields.

Both families make the trap explicit (lowercase soft-masking) and define tie-breaking rules in
the prompt, so the grader's notion of correct is unambiguous.

## Reward

| Event | Reward |
|---|---|
| each tool call | `-0.01` (`step_penalty`) |
| malformed or disallowed call | `-0.05` (`invalid_penalty`) |
| `submit` | grader score in `[0, 1]` |
| out of steps without submit | episode truncated, score `0` |

## Baseline results

Produced by `rl-env-eval` in CI, on the seeds shown.

| Family | Policy | Seeds | Mean score | Mean steps |
|---|---|---|---|---|
| `gc_orf` | oracle (independent naive solver) | 20 | **1.00** | 2.0 |
| `motif_scan` | oracle (independent naive solver) | 20 | **1.00** | 2.0 |
| `gc_orf` | random | 50 | 0.00 | — |
| `motif_scan` | random | 50 | 0.00 | — |

The oracle shows each task is solvable through the tool interface. The random baseline shows
the graders aren't gamed by noise. CI enforces both: the oracle must score 1.0 and random must
stay below 0.2.

## Engineering notes

- **Determinism**: tasks come from integer seeds. Train and eval splits should use disjoint seed
  ranges.
- **Tests**: 74 unit and integration tests cover the sandbox layers and known bypass routes, the
  ORF and motif algorithms, grader edge cases
  (booleans are not integers, partial credit, order-insensitive positions), path containment,
  timeouts, truncation, workspace cleanup, oracle solvability, and the CLI gate.
- **CI** (`.github/workflows/ci.yml`): lint and format, tests on Python 3.10–3.13, oracle and
  random gates for every family, and a container build with tests run under `--network none`.
- **Packaging**: `pyproject.toml` with no runtime dependencies; the `rl-env-eval` console script
  is installed with the package.

## Security

`run_python` runs agent code in layers: the container, a kernel seccomp filter, an audit-hook
sandbox, and resource limits. See [SECURITY.md](SECURITY.md) for the threat model, the tests
that check each layer, and the open risks. The layers are defence in depth, not a substitute
for running hostile policies in a hardened container on a dedicated host.

## Limitations

- **Sandbox**: see SECURITY.md, especially "Open risks".
- **Grading**: exact match, which suits these numeric and string tasks. Free-text tasks would
  need rubric or model-based grading, which this repo does not implement.
- **Tasks**: synthetic and small, meant to demonstrate the framework and its verification
  practices. They aren't a benchmark.
- **Docker**: the image is built and its tests run with `--network none` in CI on every push.

## Adding a task family

1. Write `make_task(seed) -> Task`, with a prompt that fixes the exact answer schema, `files`,
   hidden `truth`, and a `grader(answer, truth) -> (score, per_field)`.
2. Register it in `rl_env/registry.py`.
3. Add a naive, independent oracle solver to `rl_env/baselines.py::SOLVERS`.
4. Add tests: algorithm helpers, grader edge cases, and an oracle-solves-all-seeds test.

## License

MIT. See [LICENSE](LICENSE).
