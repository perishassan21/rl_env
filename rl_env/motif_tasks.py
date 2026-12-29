"""Motif-scan task family: find a motif on both DNA strands, with exact positions.

Positions are 0-based starts in forward-strand coordinates. Overlapping occurrences
count. Case is ignored (the sequence may be soft-masked).
"""

from __future__ import annotations

import random
from typing import Any

from .bio_tasks import Task, random_dna, wrap_fasta

_COMP = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.upper().translate(_COMP)[::-1]


def find_all(haystack: str, needle: str) -> list[int]:
    """Start indices of every (possibly overlapping) occurrence of needle in haystack."""
    m = len(needle)
    return [i for i in range(len(haystack) - m + 1) if haystack[i : i + m] == needle]


def _is_int_list(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in x)


def grade_motif(answer: dict, truth: dict) -> tuple[float, dict]:
    """Equal-weight score over three fields. Position lists may be given in any order."""
    rc = answer.get("rc_motif")
    fwd = answer.get("forward_positions")
    rev = answer.get("reverse_positions")
    detail = {
        "rc_motif": float(isinstance(rc, str) and rc.strip().upper() == truth["rc_motif"]),
        "forward_positions": float(_is_int_list(fwd) and sorted(fwd) == truth["forward_positions"]),
        "reverse_positions": float(_is_int_list(rev) and sorted(rev) == truth["reverse_positions"]),
    }
    return sum(detail.values()) / len(detail), detail


_PROMPT = """\
You are given a DNA sequence in `sequence.fasta` (FASTA; may contain line breaks, a header,
and lowercase soft-masked bases) and a motif in `motif.txt` (5 to 8 bases).

Report the following. Matching is case-insensitive and overlapping occurrences count.
  1. rc_motif: the reverse complement of the motif, uppercase.
  2. forward_positions: sorted 0-based start indices where the motif occurs on the forward strand.
  3. reverse_positions: sorted 0-based start indices (forward-strand coordinates) where rc_motif
     occurs in the sequence. These are the places the motif occurs on the reverse strand.

Submit with: {"tool": "submit", "args": {"answer": {"rc_motif": "<string>",
"forward_positions": [<int>, ...], "reverse_positions": [<int>, ...]}}}
An empty list is correct when there are no occurrences.
"""


def make_motif_task(seed: int = 0) -> Task:
    rng = random.Random(seed)
    n = rng.randint(200, 500)
    m = rng.randint(5, 8)
    motif = random_dna(rng, m)
    rc = revcomp(motif)

    seq = list(random_dna(rng, n))
    for _ in range(rng.randint(2, 4)):  # forward plants
        pos = rng.randint(0, n - m)
        seq[pos : pos + m] = motif
    for _ in range(rng.randint(2, 4)):  # reverse-strand plants
        pos = rng.randint(0, n - m)
        seq[pos : pos + m] = rc
    seq_str = "".join(seq)

    lo = rng.randint(0, n - 60)
    hi = lo + rng.randint(30, 60)
    seq_str = seq_str[:lo] + seq_str[lo:hi].lower() + seq_str[hi:]

    upper = seq_str.upper()
    fwd = find_all(upper, motif)
    rev = find_all(upper, rc)

    fasta = f">motif_scan_{seed} length={len(seq_str)}\n{wrap_fasta(seq_str)}\n"
    return Task(
        task_id=f"motif_scan_{seed}",
        family="motif_scan",
        prompt=_PROMPT,
        files={"sequence.fasta": fasta, "motif.txt": motif + "\n"},
        truth={"rc_motif": rc, "forward_positions": fwd, "reverse_positions": rev},
        grader=grade_motif,
    )
