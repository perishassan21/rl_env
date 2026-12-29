"""Registry of task families, so the CLI and tests can refer to them by name."""

from __future__ import annotations

from collections.abc import Callable

from .bio_tasks import Task, make_gc_orf_task
from .motif_tasks import make_motif_task

TASK_FAMILIES: dict[str, Callable[[int], Task]] = {
    "gc_orf": make_gc_orf_task,
    "motif_scan": make_motif_task,
}


def get_task_factory(family: str) -> Callable[[int], Task]:
    try:
        return TASK_FAMILIES[family]
    except KeyError:
        known = ", ".join(sorted(TASK_FAMILIES))
        raise KeyError(f"unknown task family {family!r} (known: {known})") from None
