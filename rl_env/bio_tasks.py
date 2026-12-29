"""Bioinformatics task family with a deterministic, verifiable answer.

Each task is generated from an integer seed, so the hidden truth is reproducible
and the grader needs no model in the loop.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Standard genetic code, codons indexed in TCAG order.
_TCAG = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: dict[str, str] = {
    a + b + c: _AA[16 * i + 4 * j + k]
    for i, a in enumerate(_TCAG)
    for j, b in enumerate(_TCAG)
    for k, c in enumerate(_TCAG)
}
STOP_CODONS = frozenset(c for c, aa in CODON_TABLE.items() if aa == "*")
SENSE_CODONS = sorted(c for c in CODON_TABLE if c not in STOP_CODONS)


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str  # e.g. "gc_orf"; selects the matching baseline solver
    prompt: str
    files: dict[str, str]  # written into the workspace at reset
    truth: dict[str, Any]  # hidden from the agent
    grader: Callable[[dict, dict], tuple[float, dict]]


def find_longest_orf(seq: str) -> tuple[int, int, str] | None:
    """Longest ATG...stop open reading frame over the three forward frames.

    Returns (start, length_including_stop, protein_without_stop), or None.
    Ties on length are broken by the smallest start index.
    """
    seq = seq.upper()
    n = len(seq)
    best: tuple[int, int, int, int] | None = None  # (-length, start, stop_end, _)
    for frame in range(3):
        i = frame
        while i + 3 <= n:
            if seq[i : i + 3] != "ATG":
                i += 3
                continue
            j, stop_end = i, None
            while j + 3 <= n:
                if seq[j : j + 3] in STOP_CODONS:
                    stop_end = j + 3
                    break
                j += 3
            if stop_end is None:
                # No in-frame stop downstream; later ATGs in this frame can't close either.
                break
            cand = (-(stop_end - i), i, stop_end, 0)
            if best is None or cand < best:
                best = cand
            i = stop_end
    if best is None:
        return None
    _, start, stop_end, _ = best
    protein = "".join(CODON_TABLE[seq[k : k + 3]] for k in range(start, stop_end - 3, 3))
    return start, stop_end - start, protein


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def grade_gc_orf(answer: dict, truth: dict) -> tuple[float, dict]:
    """Equal-weight score over four fields. Returns (score in [0, 1], per-field scores)."""
    gc = answer.get("gc_percent")
    detail = {
        "gc_percent": 1.0 if _is_num(gc) and abs(gc - truth["gc_percent"]) <= 0.01 + 1e-9 else 0.0,
        "orf_start": 1.0
        if _is_int(answer.get("orf_start")) and answer["orf_start"] == truth["orf_start"]
        else 0.0,
        "orf_length_nt": 1.0
        if _is_int(answer.get("orf_length_nt")) and answer["orf_length_nt"] == truth["orf_length_nt"]
        else 0.0,
        "protein": 1.0
        if isinstance(answer.get("protein"), str) and answer["protein"].strip().upper() == truth["protein"]
        else 0.0,
    }
    return sum(detail.values()) / len(detail), detail


_PROMPT = """\
You are given a DNA sequence in the workspace file `sequence.fasta` (FASTA format; it may
contain line breaks, a header line, and lowercase soft-masked bases).

Compute the following and submit them:
  1. gc_percent: GC content of the whole sequence as a percentage, rounded to 2 decimal places.
     Case-insensitive; ignore the header and whitespace.
  2. orf_start: 0-based index of the first base of the longest open reading frame (ORF).
  3. orf_length_nt: length of that ORF in nucleotides, including the stop codon.
  4. protein: amino-acid translation of that ORF, excluding the stop codon, using the standard genetic code.

ORF definition: consider the three forward frames (offsets 0, 1, 2). An ORF starts at an ATG
and ends at the first in-frame stop codon (TAA, TAG, TGA) downstream. An ATG with no
downstream in-frame stop is not an ORF. If several ORFs tie on length, choose the one with
the smallest orf_start.

Submit with: {"tool": "submit", "args": {"answer": {"gc_percent": <float>, "orf_start": <int>,
"orf_length_nt": <int>, "protein": "<string>"}}}
"""


def random_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(n))


def _planted_orf(rng: random.Random) -> str:
    n_codons = rng.randint(25, 60)
    body = [rng.choice(SENSE_CODONS) for _ in range(n_codons)]
    return "ATG" + "".join(body) + rng.choice(sorted(STOP_CODONS))


def wrap_fasta(seq: str, width: int = 60) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def make_gc_orf_task(seed: int = 0) -> Task:
    rng = random.Random(seed)
    length = rng.randint(400, 900)
    seq = list(random_dna(rng, length))
    orf = _planted_orf(rng)
    pos = rng.randint(0, length - len(orf))
    seq[pos : pos + len(orf)] = orf
    seq_str = "".join(seq)

    # Soft-masked (lowercase) region: a trap for agents that forget to normalise case.
    lo = rng.randint(0, length - 60)
    hi = lo + rng.randint(30, 60)
    seq_str = seq_str[:lo] + seq_str[lo:hi].lower() + seq_str[hi:]

    upper = seq_str.upper()
    gc = round(100.0 * (upper.count("G") + upper.count("C")) / len(upper), 2)
    orf_info = find_longest_orf(upper)
    assert orf_info is not None, "planted ORF must exist"
    start, length_nt, protein = orf_info

    fasta = f">synthetic_seq_{seed} length={len(seq_str)}\n{wrap_fasta(seq_str)}\n"
    return Task(
        task_id=f"gc_orf_{seed}",
        family="gc_orf",
        prompt=_PROMPT,
        files={"sequence.fasta": fasta},
        truth={"gc_percent": gc, "orf_start": start, "orf_length_nt": length_nt, "protein": protein},
        grader=grade_gc_orf,
    )
