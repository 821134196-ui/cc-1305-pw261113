# winops — window operator with conflicting sorts, ties and spilling

Pure-Python (stdlib only) window operator. One grouping, several independent
sort orderings per group, rank + sliding statistics, and a budgeted
external path that spills groups to disk and re-scans sorted files.

```python
from winops import Request, MetricSet, MetricSpec, SortSpec, run_operator

req = Request(
    partition_by=("g",),
    orders=(
        MetricSet(SortSpec((("a", "asc"), ("b", "desc")), rank_method="rank"),
                  metrics=(MetricSpec("running_sum", "w"),
                           MetricSpec("row", "w", start=-2, end=0))),
        MetricSet(SortSpec((("b", "asc"), ("a", "asc")), dense=True),
                  metrics=(MetricSpec("lag", "w", offset=1),)),
    ),
)
res = run_operator(rows, req, strategy="external", budget_bytes=1 << 20)
```

## Semantics

* **Grouping** — rows with equal partition-column values (NULL == NULL) form
  one group. Output is one row per input row, in physical-id order.
* **Stable ordering** — every ordering ends with a hidden ascending physical
  row id, so equal-key rows are emitted in input order. The id is assigned
  once at ingestion and stored with the row, so **reusing a previously built
  ordering cannot renumber or swap physical rows**.
* **NULLs** — default (`nulls="auto"`) is PostgreSQL: NULLS LAST ascending,
  NULLS FIRST descending. `"first"` / `"last"` override.
* **Ties** — `row_number` is positional; `rank` gives ties the same rank with
  gaps; `dense=True` removes gaps.
* **Frames** — `lag`/`lead`/finite `row` use ROWS offsets; `running_sum`,
  `running_count` and `row` frames unbounded on one side use RANGE (peer-aware)
  semantics. NULL contributes nothing to sums; an empty/all-NULL frame is NULL.
* Mixed-type columns order by (type-rank, value) so ordering is always total.

## Strategies

| strategy | behaviour |
|---|---|
| `in_memory` | buffer all rows, evaluate groups in memory, no I/O. Refuses (`BudgetExceeded`) if a group cannot fit. |
| `external` | streams partitions into per-group buffers; spills the largest group when the budget fills; oversized groups are external-sorted under a derived run cap and the sorted file is **re-scanned once per statistic** with bounded state. Refuses below a 64 KiB floor. |

`reuse_orderings=True` (external default) caches the `Ordering` object per
`(group, sort-spec)`, so an identical sort shared by several metric sets is
built once; the cached object is the same id sequence, so reuse is
identity-preserving.

## Verification

`python3 -m unittest discover -s tests -t .` — 26 tests. An independent,
brute-force `winops/reference.py` is the oracle; it shares no ordering or
frame code with the engine. Cases: conflicting sort keys, ties + NULLs for
every metric kind, short partitions, an oversized single group, physical-id
preservation across spill round-trips, and a randomized property sweep.

## Benchmark

`python3 -m bench.bench` (or `--json`). Fixed seed, 6 000 rows, 15 small
partitions plus one oversized partition, two conflicting orderings.

Operator-accounted peak (bytes, deterministic) and I/O:

```
strategy      budget      peak    src_read   spill_w   spill_r        io spills runs merges ext
in_memory    8 MiB    3,220,240   3,203,008        0         0   3,203,008      0    0      0   0
in_memory    4 MiB    3,220,240   3,203,008        0         0   3,203,008      0    0      0   0
in_memory    1 MiB    refused (row buffer exceeds budget)
external     8 MiB    3,211,624   3,203,008        0         0   3,203,008      0    0      0   0
external     4 MiB    2,097,019   3,203,008  810,583 1,203,569   5,217,160      2    9      3   2
external     1 MiB      581,882   3,203,008 1,776,137 2,640,653   7,619,798     13   56      3  13
external   256 KiB      131,002   3,203,008 2,011,706 2,991,266   8,205,980     16  226     59  16
```

Trade-off: external trades I/O (and close to 5× the wall time at 200 k rows,
~2.0 s vs ~9.8 s) for a peak that tracks the budget instead of the data size.
Same rows, same values, same ids either way.
