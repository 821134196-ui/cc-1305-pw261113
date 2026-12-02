"""Stable, NULL-aware ordering keys.

Comparison rules (documented, tested in tests/test_ordering.py):

* Ordering is *total and deterministic*: after the declared sort keys are
  exhausted, the hidden physical row id breaks the tie.  So two rows that
  compare equal on every declared key still have a defined relative order,
  and the order never depends on the input order of equal rows.
* Stability is therefore explicit: equal-ranked rows are emitted in
  ascending physical row-id order.  Re-sorting a group therefore cannot
  change identity, because ids are assigned once per row and never re-derived
  from position.
* NULLs are placed by ``SortSpec.null_placement``; inside a key comparison
  NULL is "less than" every non-NULL value, then the placement decides
  whether NULL-before rows go to the front or the back.  NULL == NULL for
  ordering purposes.
* Type mixing: numbers, strings and booleans are mutually comparable via a
  (type-rank, value) pair; ``None`` is handled before that.  This keeps
  ordering total even when a column is dirty, and is stable under the
  same type.
"""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from .spec import SortSpec, _norm_dir

_MISSING = object()

# type rank bucket: bool before int/float before str; everything else last
_TYPE_RANK = {bool: 0, int: 1, float: 1, str: 2}


def _bucket(v: Any) -> Tuple[int, Any]:
    r = _TYPE_RANK.get(type(v))
    if r is None:
        # unknown types: order by type name then repr, still total
        return (3, (type(v).__name__, repr(v)))
    return (r, v)


def compare_non_null(a: Any, b: Any) -> int:
    """Return -1/0/1 for two non-NULL values; total across mixed types."""
    ka, kb = _bucket(a), _bucket(b)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


def key_tuple(
    row: dict, spec: SortSpec, id_: int
) -> Tuple[Tuple[int, Any], ...]:
    """Build a tuple that sorts ascending for the given spec.

    For each key we emit ``(null_flag, value_bucket)`` with ``null_flag`` 0
    when NULL should sort first, 1 when it should sort last (ties on
    null_flag compare on bucket).  For DESC, non-NULL values are negated
    through a *bucket wrapper* rather than negating the value, so strings
    and mixed types still work.
    """
    out: List[Any] = []
    for col, direction in spec.keys:
        v = row.get(col, _MISSING)
        is_null = v is _MISSING or v is None
        placement = spec.null_placement(direction)
        # element shape is uniform: (is_null_rank, comparable_value) so that
        # mixed-type and NULL comparisons never hit a TypeError.
        if is_null:
            out.append((0 if placement == "first" else 1, 0))
            continue
        b = _bucket(v)
        null_rank = 1 if placement == "first" else 0
        if _norm_dir(direction) == "desc":
            out.append((null_rank, _NegBucket(b)))
        else:
            out.append((null_rank, b))
    # hidden physical id: always ascending, never negated
    out.append((1, id_))
    return tuple(out)


class _NegBucket:
    """Total-order wrapper that reverses a (type_rank, value) bucket."""

    __slots__ = ("b",)

    def __init__(self, b):
        self.b = b

    def __reduce__(self):
        return (_NegBucket, (self.b,))

    def __lt__(self, other: "_NegBucket") -> bool:
        return other.b < self.b

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NegBucket) and self.b == other.b


class Ordering:
    """A reusable sorted view over a group's physical rows.

    ``ids`` are physical row ids in sorted order; ``rank`` gives the
    deterministic position (0-based) of each id; ``tie`` gives the group of
    equal-key rows (a boundary index used for tie-aware metrics).
    """

    __slots__ = ("spec", "ids", "rank", "key_values", "tie_start", "tie_end")

    def __init__(self, spec: SortSpec, ids: Sequence[int], rows: Sequence[dict]):
        self.spec = spec
        self.ids = list(ids)
        self.rank = {rid: i for i, rid in enumerate(self.ids)}
        self.key_values = [key_tuple(rows[rid], spec, rid) for rid in self.ids]
        # tie_start[i] / tie_end[i] delimit the run of positions sharing the
        # same declared-key values (ignoring the hidden id component).
        n = len(self.ids)
        self.tie_start = [0] * n
        self.tie_end = [0] * n
        # linear pass: peers are contiguous because the hidden id is the
        # only trailing component, so key[:-1] is constant within a run.
        start = 0
        for i in range(1, n + 1):
            if i == n or self.key_values[i][:-1] != self.key_values[start][:-1]:
                for k in range(start, i):
                    self.tie_start[k] = start
                    self.tie_end[k] = i
                start = i

    def same_tie_end(self, i: int) -> int:
        return self.tie_end[i]


def sort_ids(
    ids: Sequence[int], rows: Sequence[dict], spec: SortSpec
) -> List[int]:
    """Return a stable sorted copy of ``ids`` for ``spec``."""
    return sorted(ids, key=lambda rid: key_tuple(rows[rid], spec, rid))


def build_ordering(ids: Sequence[int], rows: Sequence[dict], spec: SortSpec) -> Ordering:
    return Ordering(spec, sort_ids(ids, rows, spec), rows)
