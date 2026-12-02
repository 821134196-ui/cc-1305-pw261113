"""Reference evaluator: deliberately naive, independent of the engine.

It does not import ``ordering``/``metrics``.  It re-derives tie groups with
plain loops and evaluates every frame by brute force, so a defect in the
optimised path cannot be mirrored here.  Slow but obviously correct; used as
the oracle in tests.

Rules implemented (documented):
* partition: rows with equal values (NULL==NULL, types distinct) form a group
* ordering: NULLs placed per spec (auto = last when ASC, first when DESC),
  then value ascending/descending, then physical id ascending (stability)
* rank: row_number = position+1; rank = peer-group first position+1;
  dense_rank = number of distinct peer groups up to and including this one
* running_sum / running_count: RANGE inclusive (peers share the value)
* lag / lead / row: ROWS offsets
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .spec import Request, partition_key


def _cmp_non_null(a: Any, b: Any) -> int:
    """Total order across mixed types, independent of ordering.py."""
    ra = 0 if isinstance(a, bool) else 1 if isinstance(a, (int, float)) else 2
    rb = 0 if isinstance(b, bool) else 1 if isinstance(b, (int, float)) else 2
    if ra != rb:
        return -1 if ra < rb else 1
    # same bucket; make the key comparable even when types differ in bucket 2
    if ra == 2:
        ka, kb = (type(a).__name__, a), (type(b).__name__, b) if isinstance(a, str) else (str(a), str(b))
    else:
        ka, kb = (a,), (b,)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


def _key_cmp(row_a: dict, row_b: dict, spec) -> int:
    for col, d in spec.keys:
        va, vb = row_a.get(col), row_b.get(col)
        na = va is None
        nb = vb is None
        placed_first = spec.null_placement(d) == "first"
        if na or nb:
            if na and nb:
                continue
            if na:
                return -1 if placed_first else 1
            return 1 if placed_first else -1
        c = _cmp_non_null(va, vb)
        if c:
            return c if d == "asc" else -c
    return 0


def _sorted_ids(rows: List[dict], ids: List[int], spec) -> List[int]:
    import functools

    def cmp(i, j):
        c = _key_cmp(rows[i], rows[j], spec)
        if c:
            return c
        return -1 if i < j else (1 if i > j else 0)

    return sorted(ids, key=functools.cmp_to_key(cmp))


def _peers(rows: List[dict], order: List[int], spec) -> List[Tuple[int, int]]:
    groups: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or _key_cmp(rows[order[i]], rows[order[start]], spec) != 0:
            groups.append((start, i))
            start = i
    return groups


def evaluate(rows: List[dict], request: Request) -> Dict[int, Dict[str, Any]]:
    """Return ``row_id -> {output_col: value}`` for every row."""
    ids = list(range(len(rows)))
    # partition
    groups: Dict[tuple, List[int]] = {}
    for r in ids:
        groups.setdefault(partition_key(rows[r], request.partition_by), []).append(r)

    result: Dict[int, Dict[str, Any]] = {r: {} for r in ids}
    out_cols = request.output_columns()

    for key, gids in groups.items():
        col_ptr = 0
        for mset in request.orders:
            spec = mset.sort
            order = _sorted_ids(rows, gids, spec)
            peer_groups = _peers(rows, order, spec)
            peer_start = {}
            peer_end = {}
            for (a, b) in peer_groups:
                for k in range(a, b):
                    peer_start[order[k]] = a
                    peer_end[order[k]] = b

            # rank column
            rank_col = out_cols[col_ptr]
            for pos, rid in enumerate(order):
                if spec.rank_method == "row_number":
                    val = pos + 1
                elif spec.dense:
                    val = sum(1 for (a, b) in peer_groups if a <= pos)
                else:
                    val = peer_start[rid] + 1
                result[rid][rank_col] = val
            col_ptr += 1

            for m in mset.metrics:
                name = out_cols[col_ptr]
                col_ptr += 1
                for pos, rid in enumerate(order):
                    if m.kind in ("lag", "lead"):
                        src = pos - m.offset if m.kind == "lag" else pos + m.offset
                        result[rid][name] = (
                            rows[order[src]].get(m.col) if 0 <= src < len(order) else None
                        )
                    elif m.kind == "running_sum":
                        total = None
                        for k in range(0, peer_end[rid]):
                            v = rows[order[k]].get(m.col)
                            if v is not None:
                                total = v if total is None else total + v
                        result[rid][name] = total
                    elif m.kind == "running_count":
                        result[rid][name] = peer_end[rid]
                    elif m.kind == "row":
                        a = 0 if m.start is None else pos + m.start
                        b = len(order) - 1 if m.end is None else pos + m.end
                        a = max(a, 0)
                        b = min(b, len(order) - 1)
                        total = None
                        for k in range(a, b + 1):
                            v = rows[order[k]].get(m.col)
                            if v is not None:
                                total = v if total is None else total + v
                        result[rid][name] = total

    return result
