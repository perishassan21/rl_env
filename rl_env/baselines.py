"""Baseline policies, used to sanity-check that tasks are solvable and graders are not gamed.

- oracle_policy(family): writes an independent, deliberately naive solver, runs it with
  run_python, and submits the parsed answer. It should score 1.0 on every seed.
- random_policy(rng): emits random tool calls. It should score near 0.
"""

from __future__ import annotations

import json
import random
import re

from .env import Policy

# Naive reference solvers, one per task family. Each prints a line "ANSWER: {json}".
# They are written independently of bio_tasks.py on purpose: a second implementation
# catches bugs in the shared helpers.
ORF_SOLVER = r"""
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

MOTIF_SOLVER = r"""
import json
from pathlib import Path

seq = "".join(l.strip() for l in Path("sequence.fasta").read_text().splitlines()
              if not l.startswith(">")).upper()
motif = Path("motif.txt").read_text().strip().upper()
comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
rc = "".join(comp[c] for c in reversed(motif))

def occ(p):
    return [i for i in range(len(seq) - len(p) + 1) if seq[i:i + len(p)] == p]

print("ANSWER: " + json.dumps({"rc_motif": rc, "forward_positions": occ(motif),
                               "reverse_positions": occ(rc)}))
"""

SOLVERS: dict[str, str] = {
    "gc_orf": ORF_SOLVER,
    "motif_scan": MOTIF_SOLVER,
}


def oracle_policy(family: str) -> Policy:
    """Return a fresh oracle policy for one episode (it keeps per-episode state)."""
    if family not in SOLVERS:
        raise KeyError(f"no oracle solver registered for task family {family!r}")
    code = SOLVERS[family]
    state = {"stage": 0}

    def policy(obs: str) -> str:
        if state["stage"] == 0:
            state["stage"] = 1
            return json.dumps({"tool": "run_python", "args": {"code": code}})
        match = re.search(r"ANSWER: (\{.*\})", obs)
        answer = json.loads(match.group(1)) if match else {}
        return json.dumps({"tool": "submit", "args": {"answer": answer}})

    return policy


def random_policy(rng: random.Random) -> Policy:
    """A policy that ignores the task and emits random, sometimes malformed, actions."""

    def policy(obs: str) -> str:
        choice = rng.random()
        if choice < 0.25:
            return json.dumps({"tool": "list_files", "args": {}})
        if choice < 0.5:
            path = rng.choice(["sequence.fasta", "../etc/passwd", "nope.txt"])
            return json.dumps({"tool": "read_file", "args": {"path": path}})
        if choice < 0.7:
            return json.dumps({"tool": "run_python", "args": {"code": "print(42)"}})
        if choice < 0.8:
            return "not json at all"
        bogus = {"gc_percent": rng.uniform(0, 100), "orf_start": 0, "orf_length_nt": 3, "protein": "M"}
        return json.dumps({"tool": "submit", "args": {"answer": bogus}})

    return policy
