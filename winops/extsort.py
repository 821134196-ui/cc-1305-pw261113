"""Bounded-memory external sort + k-way merge (run-based).

Records are ``(sort_key, payload)`` pairs.  ``sort_records`` consumes an
iterator, fills one in-memory run up to a byte budget, sorts it, writes it to
a spill file and repeats.  Runs are then merged with a heap; runs are merged
in groups of at most ``fan_in``, and passes repeat until a single file
remains.  Every run write and every merge pass's reads/writes are accounted
as I/O, and run/merge buffers are accounted as memory.

Sort keys are arbitrary totally-ordered Python objects, including the
``(null_rank, bucket)`` tuples built by :mod:`winops.ordering`; those are
pickle-safe, so records round-trip through a spill file unchanged.
"""
from __future__ import annotations

import heapq
from typing import Any, Callable, Iterable, List, Optional, Tuple

from .storage import MemoryTracker, SpillFile

Record = Tuple[Any, Any]
_PROBE_KEY = (0, (0, 0))


def _write_run(records: List[Record], dir: Optional[str]) -> SpillFile:
    run = SpillFile(dir)
    run.write(records)
    return run


def _iter_merged(runs: List[SpillFile], block: int):
    def gen(f: SpillFile):
        for blk in f.iter_records(block_records=block):
            yield from blk

    if len(runs) == 1:
        yield from gen(runs[0])
    else:
        yield from heapq.merge(*[gen(f) for f in runs], key=lambda rec: rec[0])


def _merge_group(
    runs: List[SpillFile],
    dir: Optional[str],
    block: int,
    mem: MemoryTracker,
    stats,
    rec_bytes: Callable[[Record], int],
) -> SpillFile:
    out = SpillFile(dir)
    # one block per input is buffered inside the generators, plus heap items
    merge_mem = len(runs) * block * 16
    mem.alloc("merge_buffer", merge_mem)
    try:
        out.write(_iter_merged(runs, block))
    finally:
        mem.free("merge_buffer", merge_mem)
        for f in runs:
            stats.bytes_read_spill += f.read_bytes
            f.close()
    stats.bytes_written += out.write_bytes
    stats.merges += 1
    return out


def sort_records(
    records: Iterable[Record],
    run_budget: int,
    dir: Optional[str],
    mem: MemoryTracker,
    stats,
    fan_in: int = 8,
    block: int = 128,
    rec_bytes: Callable[[Record], int] = lambda rec: 96,
    tag: str = "sort_run",
) -> SpillFile:
    """Externally sort ``(key, payload)`` records; return one sorted file.

    The returned file owns the caller's responsibility to ``close()``.
    ``stats.sort_runs`` counts initial runs; ``stats.merges`` counts merge
    passes; spill write/read bytes go into ``stats.bytes_written`` /
    ``bytes_read_spill``.
    """
    min_budget = max(2048, 16 * rec_bytes((_PROBE_KEY, (0, {}))))
    if run_budget < min_budget:
        run_budget = min_budget
    stats.run_cap = run_budget

    runs: List[SpillFile] = []
    buf: List[Record] = []
    buf_bytes = 0
    stats.run_peak_bytes = 0

    def flush() -> None:
        nonlocal buf, buf_bytes
        buf.sort(key=lambda rec: rec[0])
        mem.alloc(tag + "_buf", buf_bytes)
        stats.run_peak_bytes = max(stats.run_peak_bytes, buf_bytes)
        run = _write_run(buf, dir)
        mem.free(tag + "_buf", buf_bytes)
        stats.sort_runs += 1
        stats.bytes_written += run.write_bytes
        runs.append(run)
        buf = []
        buf_bytes = 0

    for rec in records:
        rb = rec_bytes(rec)
        if buf and buf_bytes + rb > run_budget:
            flush()
        buf.append(rec)
        buf_bytes += rb
    if buf or not runs:
        flush()

    while len(runs) > fan_in:
        nxt: List[SpillFile] = []
        for i in range(0, len(runs), fan_in):
            nxt.append(_merge_group(runs[i : i + fan_in], dir, block, mem, stats, rec_bytes))
        runs = nxt
    while len(runs) > 1:
        out = _merge_group(runs, dir, block, mem, stats, rec_bytes)
        runs = [out]
    return runs[0]
