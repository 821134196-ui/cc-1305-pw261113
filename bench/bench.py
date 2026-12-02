"""Benchmark: peak memory and I/O for the two strategies.

Workload (fixed seed) is a partition-heavy relation with conflicting sort
keys, NULLs and ties, plus one deliberately oversized partition.  Both
strategies run over the same rows under several budgets; the memory figure
is the operator's own accounted working set (deterministic, see
``winops.storage``), and I/O is the source read plus spill writes and
spill re-reads.

Run: ``python3 -m bench.bench`` (``--json`` for machine-readable output).
"""
from __future__ import annotations

import argparse
import json
import random
import tracemalloc
from typing import Dict, List

from winops.api import run_operator
from winops.spec import MetricSet, MetricSpec, Request, SortSpec
from winops.storage import BudgetExceeded, estimate_row_bytes


def make_dataset(n=6000, seed=42):
    rng = random.Random(seed)
    vals = [None, 0, 1, 2, 3, 4]
    rows = []
    for i in range(n):
        # 15 small partitions + one huge partition (last 35% of rows)
        g = 99 if i >= int(n * 0.65) else rng.randrange(15)
        rows.append({
            "g": g,
            "a": vals[rng.randrange(len(vals))],
            "b": vals[rng.randrange(len(vals))],
            "w": rng.randint(1, 100),
            "pad": "x" * 24,
        })
    return rows


def make_request(seed=7):
    spec1 = SortSpec(keys=(("a", "asc"), ("b", "desc")), rank_method="rank",
                     nulls="last")
    spec2 = SortSpec(keys=(("b", "asc"), ("a", "asc")), rank_method="rank",
                     dense=True, nulls="first")
    return Request(
        partition_by=("g",),
        orders=(
            MetricSet(sort=spec1, metrics=(
                MetricSpec("running_sum", "w"),
                MetricSpec("running_count"),
                MetricSpec("lag", "w", offset=1),
            )),
            MetricSet(sort=spec2, metrics=(
                MetricSpec("row", "w", start=-2, end=0),
                MetricSpec("lead", "w", offset=2),
            )),
        ),
    )


def rss_peak(fn):
    """Real allocator peak (Python objects) around a call.

    This is a *process-wide* peak: it includes ``rows`` (the caller's own
    dataset) and any other live Python objects, so it is an upper bound and
    not directly the operator's footprint.  It is reported alongside the
    operator's deterministic accounting to show they track the same shape.
    """
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak


def run_case(rows, req, strategy, budget):
    def go():
        return run_operator(rows, req, strategy=strategy, budget_bytes=budget)
    try:
        res = go()
    except BudgetExceeded as exc:
        return {"strategy": strategy, "budget": budget, "refused": str(exc)}
    st = res.stats.as_dict()
    peak = rss_peak(go)
    st["tracemalloc_peak"] = peak
    st["budget"] = budget
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rows", type=int, default=6000)
    args = ap.parse_args()

    rows = make_dataset(args.rows)
    req = make_request()
    total = sum(estimate_row_bytes(r) for r in rows)
    budgets: List[int] = [
        8 << 20,      # fits the whole dataset: in-memory can run
        4 << 20,
        1 << 20,
        256 << 10,
    ]
    cases: Dict[str, List[dict]] = {"in_memory": [], "external": []}
    for budget in budgets:
        for strategy in ("in_memory", "external"):
            cases[strategy].append(run_case(rows, req, strategy, budget))

    if args.json:
        print(json.dumps({"rows": len(rows), "row_store_bytes": total,
                          "cases": cases}, indent=2, default=str))
        return

    print("tracemalloc peak includes the benchmark's own copy of rows; "
          "the operator's `peak` column is the like-for-like figure.")
    print(f"rows={len(rows)}  row_store_bytes={total:,}  "
          f"groups=16 (one oversized)")
    print()
    hdr = (f"{'strategy':<10} {'budget':>9} {'peak':>9} {'tracpeak':>9} "
           f"{'src_read':>9} {'spill_w':>9} {'spill_r':>9} {'io':>10} "
           f"{'spills':>6} {'runs':>5} {'merges':>6} {'ext':>4} {'ok':>3}")
    print(hdr)
    print("-" * len(hdr))
    for strategy in ("in_memory", "external"):
        for c in cases[strategy]:
            if "refused" in c:
                print(f"{strategy:<10} {c['budget']:>9}  refused: "
                      f"{c['refused'].split(':')[1].strip()[:44]}")
                continue
            print(f"{strategy:<10} {c['budget']:>9} {c['peak_bytes']:>9} "
                  f"{c['tracemalloc_peak']:>9} {c['bytes_read']:>9} "
                  f"{c['bytes_written']:>9} {c['bytes_read_spill']:>9} "
                  f"{c['io_bytes']:>10} {c['group_spills']:>6} "
                  f"{c['sort_runs']:>5} {c['merges']:>6} "
                  f"{c['external_groups']:>4} {'y':>3}")
        print()


if __name__ == "__main__":
    main()
