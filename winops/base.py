"""Shared plumbing: stats, sink, in-memory group evaluation, output stamping.

Output contract (both strategies): one output row per input row, keyed by
the stable physical ``__row_id``.  Each output row = original payload +
one column per rank/sliding stat, named exactly as ``Request.output_columns()``
says.  Sliding values are ROWS/RANGE semantics as documented in
:mod:`winops.spec`.

Emission order is **physical row id order** for both strategies.  ``__row_id``
is stamped on every row, and the rank columns are present, so a consumer that
wants rank order can sort on them cheaply; keeping emission in physical order
makes the two strategies byte-for-byte comparable without an extra pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .metrics import evaluate, evaluate_rank
from .ordering import build_ordering
from .spec import Request, partition_key
from .storage import (
    DICT_OVERHEAD,
    LIST_SLOT,
    METRIC_SLOT,
    ORDERING_SLOT,
    MemoryTracker,
    estimate_key_bytes,
)


@dataclass
class Stats:
    strategy: str = ""
    rows: int = 0
    groups: int = 0
    largest_group: int = 0
    bytes_read: int = 0
    bytes_written: int = 0
    bytes_read_spill: int = 0
    scans: int = 0
    rescans: int = 0
    stage_writes: int = 0
    group_spills: int = 0
    sort_runs: int = 0
    merges: int = 0
    spill_files: int = 0
    peak_bytes: int = 0
    peak_by_tag: Dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0
    external_groups: int = 0
    orderings_built: int = 0
    orderings_reused: int = 0
    run_peak_bytes: int = 0

    @property
    def io_bytes(self) -> int:
        return self.bytes_read + self.bytes_written + self.bytes_read_spill

    def as_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "rows": self.rows,
            "groups": self.groups,
            "largest_group": self.largest_group,
            "peak_bytes": self.peak_bytes,
            "peak_by_tag": dict(self.peak_by_tag),
            "bytes_read": int(self.bytes_read),
            "bytes_written": int(self.bytes_written),
            "bytes_read_spill": int(self.bytes_read_spill),
            "io_bytes": int(self.io_bytes),
            "scans": self.scans,
            "rescans": self.rescans,
            "group_spills": self.group_spills,
            "sort_runs": self.sort_runs,
            "merges": self.merges,
            "spill_files": self.spill_files,
            "external_groups": self.external_groups,
            "orderings_built": self.orderings_built,
            "run_peak_bytes": self.run_peak_bytes,
            "orderings_reused": self.orderings_reused,
            "elapsed_s": round(self.elapsed_s, 4),
        }


class Collector:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.bytes_emitted = 0

    def emit(self, row: Dict[str, Any]) -> None:
        self.rows.append(row)
        self.bytes_emitted += DICT_OVERHEAD + LIST_SLOT


def stamp(payload: Dict[str, Any], rid: int, res: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    out["__row_id"] = rid
    out.update(res)
    return out


def evaluate_group_in_memory(
    rows: Dict[int, Dict[str, Any]],
    gids: List[int],
    request: Request,
    mem: MemoryTracker,
    ordering_cache: Optional[dict] = None,
    counters: Optional[dict] = None,
) -> Tuple[Dict[int, Dict[str, Any]], List[int]]:
    """Evaluate all orderings for one group; ids resident.

    ``ordering_cache`` maps ``(group_key, sort_spec)`` to an
    :class:`~winops.ordering.Ordering`.  When a caller supplies it (the
    external strategy's ``reuse_orderings`` mode), the *exact same* Ordering
    object -- and therefore the same physical id sequence -- is reused for
    later metric sets with an identical sort.  Reuse can never change row
    identity because the ordering is built from stored ids, not positions.

    ``counters`` receives ``built`` / ``reused`` counts for the stats.
    """
    results: Dict[int, Dict[str, Any]] = {rid: {} for rid in gids}
    out_names = request.output_columns()
    counters = counters if counters is not None else {}
    scratch = 0
    per_ord = len(gids) * ORDERING_SLOT
    for ms in request.orders:
        scratch += per_ord + estimate_key_bytes(len(ms.sort.keys))
    mem.alloc("sort_scratch", scratch)

    col_ptr = 0
    final_order: List[int] = list(gids)
    group_id = id(gids)
    for mset in request.orders:
        ck = (group_id, mset.sort)
        ordr = None
        if ordering_cache is not None:
            ordr = ordering_cache.get(ck)
        if ordr is not None:
            counters["reused"] = counters.get("reused", 0) + 1
        else:
            ordr = build_ordering(gids, rows, mset.sort)
            counters["built"] = counters.get("built", 0) + 1
            if ordering_cache is not None:
                ordering_cache[ck] = ordr
        rank = evaluate_rank(ordr)
        vals = evaluate(ordr, rows, mset)
        rank_name = out_names[col_ptr]
        col_ptr += 1
        for rid in gids:
            results[rid][rank_name] = rank[rid]
        for m in mset.metrics:
            name = out_names[col_ptr]
            col_ptr += 1
            mv = vals[m.name]
            for rid in gids:
                results[rid][name] = mv[rid]
        final_order = list(ordr.ids)

    mem.free("sort_scratch", scratch)
    return results, final_order


def group_rows(
    rows: Dict[int, Dict[str, Any]], ids: Iterable[int], cols: Tuple[str, ...]
) -> Dict[tuple, List[int]]:
    groups: Dict[tuple, List[int]] = {}
    for rid in ids:
        groups.setdefault(partition_key(rows[rid], cols), []).append(rid)
    return groups


def largest(groups: Dict[tuple, List[int]]) -> int:
    return max((len(g) for g in groups.values()), default=0)
