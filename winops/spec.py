"""Typed spec for window operators.

A request is immutable: rows + partition keys + a list of independent
orderings, each with its own statistics.  Several orderings operate on the
same group's rows, which is why the executor is allowed to reuse one
physical ordering (and its hidden row ids) across all of them.

Semantics summary
-----------------
* Partitioning: rows whose partition columns compare equal (NULL == NULL)
  form one group.
* Every ordering has a declared key list.  Within a group rows are sorted
  by those keys; ties are broken by the hidden physical row id, ascending.
  The id is assigned once at ingestion and never re-derived from a position,
  so reusing a previously built ordering cannot change row identity.
* ``rank_method`` selects ``row_number`` (position, unique) or ``rank``
  (peer-aware; ties share the rank).  ``dense`` drops the gaps after a tie.
* Sliding statistics are evaluated under that ordering; peer-aware metrics
  (``running_sum``, ``running_count``) use SQL ``RANGE`` semantics (the
  frame includes every row tied with the boundary), while ``lag`` / ``lead``
  / ``row`` use ``ROWS`` semantics (physical offsets).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

ASC, DESC = "asc", "desc"


def _norm_dir(d: str) -> str:
    d = (d or ASC).lower()
    if d not in (ASC, DESC):
        raise ValueError(f"sort direction must be 'asc' or 'desc', got {d!r}")
    return d


@dataclass(frozen=True)
class SortSpec:
    """One ordering: a list of (column, direction) pairs plus rank policy."""

    keys: Tuple[Tuple[str, str], ...]
    nulls: str = "auto"
    rank_method: str = "row_number"
    dense: bool = False

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("SortSpec needs at least one key")
        object.__setattr__(
            self, "keys", tuple((str(c), _norm_dir(d)) for c, d in self.keys)
        )
        n = (self.nulls or "auto").lower()
        if n not in ("auto", "first", "last"):
            raise ValueError(f"nulls must be auto|first|last, got {self.nulls!r}")
        object.__setattr__(self, "nulls", n)
        rm = (self.rank_method or "row_number").lower()
        if rm not in ("row_number", "rank"):
            raise ValueError(f"rank_method must be row_number|rank, got {rm!r}")
        object.__setattr__(self, "rank_method", rm)

    def null_placement(self, direction: str) -> str:
        """Resolve 'auto' into first/last for a given key direction.

        auto means PostgreSQL-style: NULLS LAST ascending, NULLS FIRST
        descending.
        """
        if self.nulls != "auto":
            return self.nulls
        return "last" if _norm_dir(direction) == ASC else "first"

    def rank_column(self) -> str:
        if self.rank_method == "row_number":
            return "row_number"
        return "dense_rank" if self.dense else "rank"


@dataclass(frozen=True)
class MetricSpec:
    """A sliding/analytic statistic evaluated inside each sorted group.

    kind:
      ``lag`` / ``lead``  -> value of ``col`` ``offset`` rows before/after
      ``running_sum``     -> tie-aware inclusive running total of ``col``
                            (SQL SUM ... RANGE UNBOUNDED PRECEDING TO CURRENT ROW)
      ``running_count``   -> tie-aware inclusive row count
                            (SQL COUNT(*) ... same frame)
      ``row``             -> physical sliding frame from ``start`` to ``end``
                            (both inclusive, ``None`` == unbounded), e.g.
                            (start=-2, end=0) is a trailing 3-row sum.
    """

    kind: str
    col: Optional[str] = None
    offset: int = 1
    start: Optional[int] = None
    end: Optional[int] = None
    name: str = ""

    def __post_init__(self) -> None:
        allowed = {"lag", "lead", "running_sum", "running_count", "row"}
        if self.kind not in allowed:
            raise ValueError(f"metric kind must be one of {sorted(allowed)}")
        if self.kind in ("lag", "lead", "running_sum", "row") and not self.col:
            raise ValueError(f"metric {self.kind!r} requires a column")
        if self.kind in ("lag", "lead") and self.offset < 0:
            raise ValueError("lag/lead offset must be >= 0")
        if self.kind == "row" and self.start is not None and self.end is not None:
            if self.start > self.end:
                raise ValueError("row metric: start must be <= end")
        if not self.name:
            object.__setattr__(self, "name", self._default_name())

    def _default_name(self) -> str:
        if self.kind in ("lag", "lead"):
            return f"{self.kind}_{self.col}_{self.offset}"
        if self.kind == "running_sum":
            return f"rsum_{self.col}"
        if self.kind == "running_count":
            return "rcnt"
        a = "unbounded" if self.start is None else self.start
        b = "unbounded" if self.end is None else self.end
        return f"row_{self.col}_{a}_{b}"


@dataclass(frozen=True)
class MetricSet:
    """One ordering of a group plus the statistics computed under it."""

    sort: SortSpec
    metrics: Tuple[MetricSpec, ...] = ()
    rank_name: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", tuple(self.metrics))
        if self.rank_name is None:
            object.__setattr__(self, "rank_name", self.sort.rank_column())

    def output_columns(self) -> List[str]:
        names = [self.rank_name or self.sort.rank_column()]
        names.extend(m.name for m in self.metrics)
        return names


@dataclass(frozen=True)
class Request:
    """A full window evaluation over a group of rows.

    ``partition_by`` holds column names; rows with equal key values form one
    group.  ``orders`` are independent sortings applied to every group, each
    carrying its own stats.  ``budget_bytes`` is the operator's memory
    budget; when a group cannot fit, the spill strategy external-sorts it.
    """

    partition_by: Tuple[str, ...]
    orders: Tuple[MetricSet, ...]
    budget_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "partition_by", tuple(self.partition_by))
        object.__setattr__(self, "orders", tuple(self.orders))
        if not self.orders:
            raise ValueError("Request needs at least one ordering")

    def output_columns(self) -> List[str]:
        """All output metric columns, disambiguated across orderings."""
        names: List[str] = []
        for i, ms in enumerate(self.orders):
            for n in ms.output_columns():
                if n in names:
                    n = f"{n}#{i}"
                    j = 2
                    while n in names:
                        n = f"{n}#{i}_{j}"
                        j += 1
                names.append(n)
        return names


def partition_key(row: Dict[str, Any], cols: Sequence[str]) -> Tuple:
    """Hashable, type-tagged grouping key.  NULL == NULL; True != 1."""
    out = []
    for c in cols:
        v = row.get(c)
        try:
            hash(v)
        except TypeError:
            v = repr(v)
        out.append((type(v).__name__, v))
    return tuple(out)


def normalize_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]
