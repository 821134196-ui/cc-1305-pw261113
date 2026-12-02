"""In-memory evaluation of rank and sliding statistics for a sorted group.

Every function takes an :class:`~winops.ordering.Ordering` (physical ids
sorted by the ordering's declared keys, ties broken by ids) and the physical
row list, and returns ``physical_id -> value``.  Results are keyed by id,
never by position, so a value stays attached to the same physical row no
matter which ordering produced it.

Frames
------
* ``running_sum`` / ``running_count`` use SQL RANGE semantics: the frame is
  value-based, so every row tied with the current row sees the same
  inclusive running total/count.
* ``lag`` / ``lead`` / ``row`` use ROWS semantics: integer offsets into the
  ordered sequence.
* Sliding ``row`` sums are computed by a two-pointer sweep with incremental
  add/remove, so a trailing-3 sum over N rows is O(N) regardless of the
  window width.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .ordering import Ordering
from .spec import MetricSet, MetricSpec

_NULL = None


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def evaluate_rank(ordr: Ordering) -> Dict[int, int]:
    spec = ordr.spec
    out: Dict[int, int] = {}
    if spec.rank_method == "row_number":
        for pos, rid in enumerate(ordr.ids):
            out[rid] = pos + 1
        return out
    if not spec.dense:
        for pos, rid in enumerate(ordr.ids):
            out[rid] = ordr.tie_start[pos] + 1
        return out
    dense_val = 0
    last_start = -1
    for pos, rid in enumerate(ordr.ids):
        if ordr.tie_start[pos] != last_start:
            dense_val += 1
            last_start = ordr.tie_start[pos]
        out[rid] = dense_val
    return out


def evaluate_lag_lead(ordr: Ordering, rows: List[dict], m: MetricSpec) -> Dict[int, Any]:
    shift = -m.offset if m.kind == "lag" else m.offset
    n = len(ordr.ids)
    out: Dict[int, Any] = {}
    for pos, rid in enumerate(ordr.ids):
        src = pos + shift
        out[rid] = rows[ordr.ids[src]].get(m.col) if 0 <= src < n else _NULL
    return out


def evaluate_running_sum(ordr: Ordering, rows: List[dict], m: MetricSpec) -> Dict[int, Any]:
    n = len(ordr.ids)
    out: Dict[int, Any] = {}
    total: Any = None
    pos = 0
    while pos < n:
        end = ordr.tie_end[pos]
        for k in range(pos, end):
            v = rows[ordr.ids[k]].get(m.col)
            if v is None:
                continue
            if not _is_num(v):
                raise TypeError(f"running_sum {m.col!r} has non-numeric value {v!r}")
            total = v if total is None else total + v
        for k in range(pos, end):
            out[ordr.ids[k]] = total
        pos = end
    return out


def evaluate_running_count(ordr: Ordering) -> Dict[int, int]:
    return {ordr.ids[pos]: ordr.tie_end[pos] for pos in range(len(ordr.ids))}


def evaluate_row(ordr: Ordering, rows: List[dict], m: MetricSpec) -> Dict[int, Any]:
    """Physical sliding sum over ``[start, end]`` (ROWS frame semantics).

    Both bounds shift by one when ``pos`` shifts by one, so the window is
    maintained by a two-pointer sweep: each element enters once and leaves
    once, O(N) total.
    """
    n = len(ordr.ids)
    vals: List[Optional[float]] = []
    for rid in ordr.ids:
        v = rows[rid].get(m.col)
        if v is not None and not _is_num(v):
            raise TypeError(f"row metric {m.col!r} has non-numeric value {v!r}")
        vals.append(v)
    out: Dict[int, Any] = {}
    lo_cur, hi_cur = 0, -1      # window currently summed (empty if lo_cur > hi_cur)
    total: Any = None
    nonnull = 0
    def add(v):
        nonlocal total, nonnull
        if v is not None:
            total = v if total is None else total + v
            nonnull += 1
    def drop(v):
        nonlocal total, nonnull
        if v is not None:
            total -= v
            nonnull -= 1
    for pos in range(n):
        lo = 0 if m.start is None else max(0, pos + m.start)
        hi = n - 1 if m.end is None else min(n - 1, pos + m.end)
        lo = max(lo, 0)
        hi = min(hi, n - 1)
        if hi < lo:             # empty frame (start beyond the partition end)
            lo_cur, hi_cur = 0, -1
            total, nonnull = None, 0
        else:
            if lo_cur > hi_cur:
                lo_cur, hi_cur = lo, lo - 1
                total, nonnull = None, 0
            while lo_cur < lo:
                drop(vals[lo_cur])
                lo_cur += 1
            while hi_cur < hi:
                hi_cur += 1
                add(vals[hi_cur])
        out[ordr.ids[pos]] = total if nonnull else None
    return out


def evaluate(ordr: Ordering, rows: List[dict], mset: MetricSet) -> Dict[str, Dict[int, Any]]:
    """Evaluate every metric of ``mset``; returns name -> id -> value."""
    results: Dict[str, Dict[int, Any]] = {}
    for m in mset.metrics:
        if m.kind in ("lag", "lead"):
            results[m.name] = evaluate_lag_lead(ordr, rows, m)
        elif m.kind == "running_sum":
            results[m.name] = evaluate_running_sum(ordr, rows, m)
        elif m.kind == "running_count":
            results[m.name] = evaluate_running_count(ordr)
        elif m.kind == "row":
            results[m.name] = evaluate_row(ordr, rows, m)
        else:  # pragma: no cover
            raise ValueError(m.kind)
    return results
