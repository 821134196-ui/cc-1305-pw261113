"""Streaming metric evaluation over a sorted record stream.

The external strategy cannot hold a large group's rows.  Instead each
ordering is external-sorted into a file of ``(full_key, row_id, payload)``
records, which is then re-scanned once per statistic.  Resident state per
scan is bounded:

===============  ===========================================================
statistic        resident state
===============  ===========================================================
rank             O(1)
lag              O(offset) rows
lead             O(offset) rows
running_sum      current peer group only (RANGE frame; inherent)
running_count    current peer group only
row, finite      O(window width) rows
row, unbounded   O(1) + whole-group aggregate from one extra pre-pass scan
===============  ===========================================================

Functions take an iterator of ``(full_key, row_id, payload)`` in sorted
order and yield ``(row_id, value)`` in the same order.  ``full_key`` ends
with the physical id (see :mod:`winops.ordering`), so ``key[:-1]`` is the
declared-key prefix and equal prefixes identify peers.  The output of a
metric scan preserves input order, which is what lets the external strategy
zip several scans over one sorted file.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from .spec import MetricSpec, SortSpec

Record = Tuple[Any, int, Dict[str, Any]]
Pair = Tuple[int, Any]


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(col: str, v: Any) -> Any:
    if v is not None and not _is_num(v):
        raise TypeError(f"numeric metric column {col!r} has non-numeric value {v!r}")
    return v


class PeerTooLarge(RuntimeError):
    """A RANGE-frame peer group exceeds the configured streaming cap."""


# ---------------------------------------------------------------- totals
def needs_totals(metrics: Tuple[MetricSpec, ...]) -> List[str]:
    """Columns needing a whole-group aggregate (UNBOUNDED FOLLOWING)."""
    return [
        m.col
        for m in metrics
        if m.kind == "row" and m.col and m.end is None
    ]


def compute_totals(records: Iterable[Record], cols: Iterable[str]) -> Dict[str, Any]:
    """Whole-group SUM per column (SQL: NULLs skipped, empty => NULL)."""
    cols = list(cols)
    sums: Dict[str, Any] = {c: None for c in cols}
    for _, _, payload in records:
        for c in cols:
            v = _num(c, payload.get(c))
            if v is not None:
                sums[c] = v if sums[c] is None else sums[c] + v
    return sums


# ------------------------------------------------------------------ rank
def stream_rank(records: Iterable[Record], spec: SortSpec) -> Iterator[Pair]:
    pos = 0
    peer_start = 0
    dense = 0
    prev: Any = _SENTINEL
    for fk, rid, _ in records:
        pk = fk[:-1]
        if pk != prev:
            peer_start = pos
            dense += 1
            prev = pk
        if spec.rank_method == "row_number":
            rank = pos + 1
        elif spec.dense:
            rank = dense
        else:
            rank = peer_start + 1
        yield rid, rank
        pos += 1


# ------------------------------------------------------------- lag/lead
def stream_lag(records: Iterable[Record], offset: int, col: str) -> Iterator[Pair]:
    """``col`` of the row ``offset`` positions earlier (history only)."""
    hist: deque = deque(maxlen=offset) if offset else deque(maxlen=1)
    for fk, rid, payload in records:
        if offset and len(hist) >= offset:
            yield rid, hist[0].get(col)
        else:
            yield rid, None
        if offset:
            hist.append(payload)


def stream_lead(records: Iterable[Record], offset: int, col: str) -> Iterator[Pair]:
    """``col`` of the row ``offset`` positions later (lookahead only)."""
    pending: deque = deque()          # rids awaiting their +offset row
    for fk, rid, payload in records:
        pending.append(rid)
        if len(pending) > offset:
            r0 = pending.popleft()
            yield r0, payload.get(col)
    while pending:
        yield pending.popleft(), None


# ------------------------------------------------------- running (RANGE)
def stream_running(
    records: Iterable[Record],
    m: MetricSpec,
    cap: Optional[int] = None,
) -> Iterator[Pair]:
    """Tie-aware inclusive running sum/count (SQL RANGE frame).

    Peers form a contiguous run, so their values are finalised (and yielded)
    together the moment the run closes, preserving output order.  ``cap``
    bounds the peer buffer; exceeding it raises :class:`PeerTooLarge`.
    """
    is_count = m.kind == "running_count"
    total: Any = None
    rows = 0
    peer: List[int] = []
    prev: Any = _SENTINEL
    for fk, rid, payload in records:
        pk = fk[:-1]
        if peer and pk != prev:
            val = rows if is_count else total
            for r in peer:
                yield r, val
            peer = []
        prev = pk
        peer.append(rid)
        rows += 1
        if not is_count:
            v = _num(m.col, payload.get(m.col))
            if v is not None:
                total = v if total is None else total + v
        if cap is not None and len(peer) > cap:
            raise PeerTooLarge(
                f"peer group of at least {len(peer)} rows exceeds streaming cap {cap}"
            )
    if peer:
        val = rows if is_count else total
        for r in peer:
            yield r, val


# ------------------------------------------------------------- row frames
def stream_row(
    records: Iterable[Record],
    m: MetricSpec,
    totals: Dict[str, Any],
) -> Iterator[Pair]:
    """ROWS frame SUM for a ``row`` metric; all four bound shapes."""
    st, en = m.start, m.end
    if st is None and en is None:
        total = totals.get(m.col)
        for fk, rid, _ in records:
            yield rid, total
        return
    if st is None:
        yield from _row_unbounded_preceding(records, m, en)
        return
    if en is None:
        if m.start is None:
            total = totals.get(m.col)
            for fk, rid, _ in records:
                yield rid, total
        else:
            yield from _row_unbounded_following(records, m, st, totals)
        return
    yield from _row_finite(records, m, st, en)


def _row_unbounded_preceding(records, m: MetricSpec, en: int) -> Iterator[Pair]:
    """Frame [first row, pos+en]: cumulative sum at position pos+en."""
    cum: Any = None
    pending: deque = deque()          # (rid, cum_at_that_row)
    for fk, rid, payload in records:
        v = _num(m.col, payload.get(m.col))
        if v is not None:
            cum = v if cum is None else cum + v
        pending.append((rid, cum))
        if len(pending) > en:
            r0, _ = pending.popleft()
            yield r0, pending[-1][1]   # value at pos+en == just appended
    while pending:
        r0, _ = pending.popleft()
        yield r0, cum


def _row_unbounded_following(
    records, m: MetricSpec, st: int, totals: Dict[str, Any]
) -> Iterator[Pair]:
    """Frame [pos+st, last row] = total minus the prefix before pos+st."""
    total = totals.get(m.col)
    vals: deque = deque()             # values at positions [a, last_read]
    rids: deque = deque()             # rids at positions [next_emit, last_read]
    a = 0
    next_emit = 0
    prefix: Any = None
    for fk, rid, payload in records:
        vals.append(_num(m.col, payload.get(m.col)))
        rids.append(rid)
        last_read = a + len(vals) - 1
        while next_emit <= last_read and next_emit + st <= last_read:
            lo = max(0, next_emit + st)
            while a < lo:
                v = vals.popleft()
                if v is not None:
                    prefix = v if prefix is None else prefix + v
                a += 1
            r0 = rids.popleft()
            yield r0, (None if total is None else total - (prefix or 0))
            next_emit += 1
    while next_emit <= last_read:
        lo = max(0, next_emit + st)
        while a < lo:
            v = vals.popleft()
            if v is not None:
                prefix = v if prefix is None else prefix + v
            a += 1
        yield rids.popleft(), (None if total is None else total - (prefix or 0))
        next_emit += 1


def _row_finite(records, m: MetricSpec, st: int, en: int) -> Iterator[Pair]:
    """Finite window; two-pointer add/remove, O(width) resident rows."""
    vals: deque = deque()             # values at positions [a, last_read]
    rids: deque = deque()             # rids for positions [next_emit, last_read]
    a = 0                             # first included position
    b = 0                             # one past last included
    last_read = -1
    next_emit = 0
    total: Any = None
    nonnull = 0
    for fk, rid, payload in records:
        vals.append(_num(m.col, payload.get(m.col)))
        rids.append(rid)
        last_read += 1
        while next_emit <= last_read and next_emit + en <= last_read:
            lo = max(0, next_emit + st)
            hi = next_emit + en
            if hi < lo:
                yield rids.popleft(), None
            else:
                while a < lo:
                    v = vals.popleft()
                    if v is not None:
                        total -= v
                        nonnull -= 1
                    a += 1
                while b <= hi:
                    v = vals[b - a]
                    if v is not None:
                        total = v if total is None else total + v
                        nonnull += 1
                    b += 1
                yield rids.popleft(), (total if nonnull else None)
            next_emit += 1
    while next_emit <= last_read:
        lo = max(0, next_emit + st)
        hi = min(next_emit + en, last_read)
        if hi < lo:
            yield rids.popleft(), None
        else:
            while a < lo:
                v = vals.popleft()
                if v is not None:
                    total -= v
                    nonnull -= 1
                a += 1
            while b <= hi:
                v = vals[b - a]
                if v is not None:
                    total = v if total is None else total + v
                    nonnull += 1
                b += 1
            yield rids.popleft(), (total if nonnull else None)
        next_emit += 1


# --------------------------------------------------------------- dispatch
def stream_metric(
    records: Iterable[Record],
    spec: SortSpec,
    m: MetricSpec,
    totals: Dict[str, Any],
    peer_cap: Optional[int] = None,
) -> Iterator[Pair]:
    if m.kind == "lag":
        return stream_lag(records, m.offset, m.col)
    if m.kind == "lead":
        return stream_lead(records, m.offset, m.col)
    if m.kind in ("running_sum", "running_count"):
        return stream_running(records, m, peer_cap)
    if m.kind == "row":
        return stream_row(records, m, totals)
    raise ValueError(f"unknown metric kind {m.kind!r}")


_SENTINEL = object()
