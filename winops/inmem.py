"""Strategy A: buffer everything in memory, evaluate groups, stream output.

Sequential single scan.  Every row is buffered until its group has been
evaluated and emitted; after a group is emitted its payload is released, so
the live set shrinks through the run.  No spill I/O.  The budget is enforced
before allocating: if a group cannot be made resident, the strategy refuses
rather than over-committing -- that refusal is exactly what motivates the
spill/re-scan strategy.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .base import Collector, Stats, evaluate_group_in_memory, group_rows, largest, stamp
from .spec import Request
from .storage import BudgetExceeded, MemoryTracker, Source, estimate_row_bytes


def group_need(gids: List[int], request: Request) -> int:
    from .storage import ORDERING_SLOT, estimate_key_bytes

    scratch = len(gids) * ORDERING_SLOT + estimate_key_bytes(
        max(len(ms.sort.keys) for ms in request.orders)
    )
    return scratch


class InMemoryStrategy:
    name = "in_memory"

    def run(
        self,
        source: Source,
        request: Request,
        sink: Collector,
        budget_bytes: Optional[int] = None,
        reuse_orderings: bool = False,
        **_: Any,
    ) -> Stats:
        budget = budget_bytes if budget_bytes is not None else request.budget_bytes
        t0 = time.perf_counter()
        stats = Stats(strategy=self.name)
        mem = MemoryTracker()

        ordering_cache: dict = {} if reuse_orderings else None
        counters: Dict[str, int] = {}
        rows: Dict[int, Dict[str, Any]] = {}
        used: Dict[int, int] = {}
        for blocks in source.scan():
            for rid, payload in blocks:
                need = estimate_row_bytes(payload)
                if budget is not None and mem.current + need > budget:
                    raise BudgetExceeded(
                        f"in_memory: row buffer would exceed budget "
                        f"({mem.current + need} > {budget})"
                    )
                mem.alloc("row_store", need)
                used[rid] = need
                rows[rid] = payload

        groups = group_rows(rows, rows.keys(), request.partition_by)
        for gids in groups.values():
            if budget is not None and mem.current + group_need(gids, request) > budget:
                raise BudgetExceeded(
                    f"in_memory: group of {len(gids)} rows needs more resident memory "
                    f"than the budget allows ({mem.current} resident)"
                )
            results, order = evaluate_group_in_memory(
                rows, gids, request, mem, ordering_cache, counters
            )
            for rid in sorted(order):
                sink.emit(stamp(rows[rid], rid, results[rid]))
            # release this group's payloads; they are already emitted
            for rid in gids:
                mem.free("row_store", used[rid])
                del rows[rid]

        stats.rows = len(used)
        stats.groups = len(groups)
        stats.largest_group = largest(groups)
        stats.bytes_read = source.read_bytes
        stats.scans = source.scans
        stats.orderings_built = counters.get("built", 0)
        stats.orderings_reused = counters.get("reused", 0)
        stats.peak_bytes = mem.peak
        stats.peak_by_tag = dict(mem.peak_by_tag)
        stats.elapsed_s = time.perf_counter() - t0
        return stats
