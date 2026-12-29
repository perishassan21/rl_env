# rl_env: verifiable RL environment for LLM agents

A tool-using environment with a deterministic grader. The agent works in a sandboxed
workspace, calls tools one JSON object per step, and ends the episode with `submit`.
Reward is the grader's score in [0, 1], minus small per-step and invalid-action penalties.

## Layout

```
rl_env/
  env.py          TaskEnv (reset / step / close), tools, parse_action, run_episode
  bio_tasks.py    Task dataclass, genetic-code utilities, seeded DNA/ORF task family
examples/
  run_baselines.py   oracle (should score 1.0) and random (should score ~0) policies
tests/
  test_env.py        unit and integration tests
```

## Quick start

```bash
python -m unittest discover tests -v
python examples/run_baselines.py
```

```python
from rl_env import TaskEnv, make_gc_orf_task, run_episode

with TaskEnv(make_gc_orf_task, max_steps=12) as env:
    obs = env.reset(seed=7)  # task prompt + tool docs
    res = env.step('{"tool": "read_file", "args": {"path": "sequence.fasta"}}')
    res = env.step(
        {
            "tool": "submit",
            "args": {
                "answer": {"gc_percent": 48.25, "orf_start": 120, "orf_length_nt": 207, "protein": "MK..."}
            },
        }
    )
    print(res.reward, res.info["detail"])
```

## Tools

| tool        | args                          | effect                                        |
|-------------|-------------------------------|-----------------------------------------------|
| `list_files`| none                          | lists workspace files with sizes              |
| `read_file` | `path`, `max_chars`           | reads a file (path must stay inside workspace)|
| `run_python`| `code`                        | runs stdlib Python in the workspace, 5 s limit|
| `submit`    | `answer` (object)             | grades the answer and ends the episode        |

## Reward

- `-step_penalty` (default 0.01) for every tool call
- `-invalid_penalty` (default 0.05) for malformed JSON, unknown tools, or bad args
- grader score in [0, 1] on `submit`
- truncated at `max_steps` with no submit: score 0

## Included task: `gc_orf_*`

Given a FASTA file (with line wrapping and a soft-masked lowercase region), the agent
must report GC content, the start, length and protein of the longest forward-frame ORF.
Four equal-weight fields, so partial credit is possible. The truth is computed by
`find_longest_orf`, and the hidden truth is never written to the workspace.

## Adding a task family

Write a function `make_task(seed) -> Task` that returns:
- `prompt`: what the agent must do, and the exact answer schema
- `files`: a dict of `path -> content` written into the workspace
- `truth`: hidden expected values
- `grader(answer, truth) -> (score in [0, 1], per_field_dict)`

Then pass it to `TaskEnv(make_task)`.

## Caveats

- `run_python` is a timeout-limited subprocess, **not** a security boundary. Run untrusted
  policies inside a container or VM.
- The grader is exact-match. Tasks with free-text answers need a looser or rubric-based grader.
- The random seed fully determines the task, so train and eval splits should use disjoint seed ranges.
