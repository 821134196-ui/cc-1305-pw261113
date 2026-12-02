"""Public API for the window operator.

``run_operator(rows, request, strategy=..., budget_bytes=...)`` evaluates the
request and returns one output row per input row (in physical id order), each
carrying the original payload, ``__row_id``, and one column per statistic.

Strategies
----------
``"in_memory"``
    buffers all rows, evaluates in memory, no spill.  Raises
    :class:`~winops.storage.BudgetExceeded` if a group cannot fit.
``"external"``
    spills groups under budget, external-sorts oversized groups and re-scans
    the sorted file per statistic.  Honours ``reuse_orderings`` (default True)
    to reuse a group's id sequence; ids never change, so physical identity is
    preserved either way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .base import Collector, Stats
from .inmem import InMemoryStrategy
from .external import ExternalStrategy
from .spec import Request
from .storage import DiskSource, InMemorySource, Source


STRATEGIES = ("in_memory", "external")


@dataclass
class RunResult:
    rows: List[Dict[str, Any]]
    stats: Stats

    def by_id(self) -> Dict[int, Dict[str, Any]]:
        return {r["__row_id"]: r for r in self.rows}


def run_operator(
    rows: Sequence[Dict[str, Any]],
    request: Request,
    *,
    strategy: str = "in_memory",
    budget_bytes: Optional[int] = None,
    source: Optional[Source] = None,
    dir: Optional[str] = None,
    reuse_orderings: bool = True,
    **strategy_kw: Any,
) -> RunResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if source is None:
        source = InMemorySource(rows)
    sink = Collector()
    if strategy == "in_memory":
        stats = InMemoryStrategy().run(
            source, request, sink, budget_bytes, reuse_orderings=reuse_orderings,
            **strategy_kw,
        )
    else:
        stats = ExternalStrategy(
            dir=dir, reuse_orderings=reuse_orderings
        ).run(source, request, sink, budget_bytes, **strategy_kw)
    sink.rows.sort(key=lambda r: r["__row_id"])
    return RunResult(rows=sink.rows, stats=stats)


def run_operator_disk_source(rows: Sequence[Dict[str, Any]], request: Request, **kw) -> RunResult:
    """Convenience: drive the operator from a real on-disk source."""
    src = DiskSource(rows)
    try:
        return run_operator(rows, request, source=src, **kw)
    finally:
        src.close()
