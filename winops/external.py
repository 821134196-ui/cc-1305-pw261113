"""Strategy B: budget-bounded grouping with spill and re-scan.

Two mechanisms, both budget-driven:

1. **Group spill（分组落盘）.**  Partitioning is streamed.  Rows are buffered
   per group until the resident budget fills, then the largest resident
   group is flushed to its own append-only spill file and its buffer
   released.  A group is thus either fully resident or fully on disk, and
   the resident set stays under budget.  Spill records are
   ``(row_id, payload)``; physical identity round-trips unchanged because
   the id is carried in the record.

2. **Re-scan（重新扫描）.**  Draining a group:
   * resident group: one ordering per metric set, built over the group's
     physical ids (``reuse_orderings`` keeps the same id list, the identity
     anchor, so reusing cannot renumber rows).
   * spilled group: per metric set the group file is external-sorted
     (bounded runs of at most ``budget//RUN_SHARE``, then k-way merge), then
     the sorted file is re-scanned once per statistic with bounded state
     (:mod:`winops.streaming`).  Statistics needing whole-group aggregates
     (``UNBOUNDED FOLLOWING`` frames) take one extra pre-pass scan.

Results for spilled groups are written as ``(row_id, column_name, value)``
records, then externally sorted by ``(row_id, column_index)`` and merged into
output rows in streaming fashion.  Peak resident memory is therefore bounded
by one sort run plus one merge buffer plus one peer group, never by group
size.
"""
from __future__ import annotations

import heapq
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .base import Collector, Stats, stamp
from .extsort import sort_records
from .metrics import evaluate, evaluate_rank
from .ordering import Ordering, key_tuple
from .spec import MetricSet, Request, partition_key
from .storage import (
    ORDERING_SLOT,
    BudgetExceeded,
    MemoryTracker,
    Source,
    SpillFile,
    estimate_key_bytes,
    estimate_row_bytes,
)
from . import streaming

RUN_SHARE = 4          # one sort run may use at most budget // 4
STAGE_SHARE = 2        # resident staging may use at most budget // 2
PEER_CAP_SHARE = 8     # a RANGE peer group may use at most budget // 8
MIN_BUDGET = 64 << 10  # below this, external execution is refused
_PAYLOAD = object()


class ExternalStrategy:
    name = "external"

    def __init__(
        self,
        dir: Optional[str] = None,
        fan_in: int = 8,
        block_records: int = 128,
        reuse_orderings: bool = True,
    ) -> None:
        self.dir = dir
        self.fan_in = max(2, fan_in)
        self.block_records = block_records
        self.reuse_orderings = reuse_orderings

    # -------------------------------------------------------------------
    def run(
        self,
        source: Source,
        request: Request,
        sink: Collector,
        budget_bytes: Optional[int] = None,
        **_: Any,
    ) -> Stats:
        budget = budget_bytes if budget_bytes is not None else request.budget_bytes
        if budget is None:
            budget = 8 << 20
        if budget < MIN_BUDGET:
            raise BudgetExceeded(
                f"external: budget {budget} B is below the {MIN_BUDGET} B minimum "
                f"needed to hold a sort run plus a merge buffer"
            )
        t0 = time.perf_counter()
        stats = Stats(strategy=self.name)
        mem = MemoryTracker()
        self._rows: Dict[int, Dict[str, Any]] = {}
        self._row_bytes: Dict[int, int] = {}
        self._groups: Dict[tuple, List[int]] = {}
        self._group_bytes: Dict[tuple, int] = {}
        self._group_file: Dict[tuple, SpillFile] = {}
        self._resident: set = set()
        self._resident_bytes = 0
        self._files: List[SpillFile] = []
        self._seen = 0
        self._ord_cache: Dict[tuple, Ordering] = {}
        self._orderings_built = 0
        self._orderings_reused = 0
        try:
            self._stage(source, request, budget, mem, stats)
            self._drain(request, sink, budget, mem, stats)
        finally:
            for f in self._files:
                f.close()
        # I/O totals are derived from the spill-file counters themselves,
        # so no double counting is possible.
        stats.bytes_written = sum(f.write_bytes for f in self._files)
        stats.bytes_read_spill = sum(f.read_bytes for f in self._files)
        stats.rows = self._seen
        stats.groups = len(self._groups)
        stats.largest_group = max((len(v) for v in self._groups.values()), default=0)
        stats.bytes_read += int(source.read_bytes)
        stats.scans = source.scans
        stats.orderings_built = self._orderings_built
        stats.orderings_reused = self._orderings_reused
        stats.peak_bytes = mem.peak
        stats.peak_by_tag = dict(mem.peak_by_tag)
        stats.elapsed_s = time.perf_counter() - t0
        return stats

    # -------------------------------------------------------------- staging
    def _stage(
        self, source: Source, request: Request, budget: int, mem: MemoryTracker, stats: Stats
    ) -> None:
        stage_cap = budget // STAGE_SHARE
        for blocks in source.scan():
            for rid, payload in blocks:
                need = estimate_row_bytes(payload)
                while self._resident_bytes + need > stage_cap and self._resident:
                    self._spill_largest(mem, stats)
                mem.alloc("row_store", need)
                self._rows[rid] = payload
                self._row_bytes[rid] = need
                self._resident_bytes += need
                self._seen += 1
                gkey = partition_key(payload, request.partition_by)
                ids = self._groups.get(gkey)
                if ids is None:
                    self._groups[gkey] = ids = []
                    self._group_bytes[gkey] = 0
                    self._resident.add(gkey)
                if gkey not in self._resident:
                    # this group already has earlier rows on disk; send this
                    # row straight through the same file.  Identity lives in
                    # the record, so interleaving later rows is safe.
                    self._append_row_to_file(gkey, rid, mem, stats)
                    ids.append(rid)
                    continue
                ids.append(rid)
                self._group_bytes[gkey] += need
                if self._group_bytes[gkey] > stage_cap:
                    self._spill_group(gkey, mem, stats)

    def _append_row_to_file(
        self, gkey: tuple, rid: int, mem: MemoryTracker, stats: Stats
    ) -> None:
        f = self._group_file.get(gkey)
        if f is None:
            f = SpillFile(self.dir)
            self._files.append(f)
            self._group_file[gkey] = f
            stats.spill_files += 1
        f.write([(rid, self._rows.pop(rid))])
        n = self._row_bytes.pop(rid)
        mem.free("row_store", n)
        self._resident_bytes -= n

    def _spill_largest(self, mem: MemoryTracker, stats: Stats) -> None:
        if not self._resident:
            return
        gkey = max(self._resident, key=lambda g: self._group_bytes.get(g, 0))
        self._spill_group(gkey, mem, stats)

    def _spill_group(self, gkey: tuple, mem: MemoryTracker, stats: Stats) -> None:
        resident = [rid for rid in self._groups[gkey] if rid in self._rows]
        if not resident:
            self._resident.discard(gkey)
            return
        f = self._group_file.get(gkey)
        if f is None:
            f = SpillFile(self.dir)
            self._files.append(f)
            self._group_file[gkey] = f
            stats.spill_files += 1
        f.write((rid, self._rows[rid]) for rid in resident)
        for rid in resident:
            n = self._row_bytes.pop(rid)
            mem.free("row_store", n)
            self._resident_bytes -= n
            del self._rows[rid]
        self._group_bytes[gkey] = 0
        self._resident.discard(gkey)
        stats.group_spills += 1

    # --------------------------------------------------------------- drain
    def _drain(
        self, request: Request, sink: Collector, budget: int, mem: MemoryTracker, stats: Stats
    ) -> None:
        for gkey in list(self._groups.keys()):
            if gkey in self._resident:
                self._drain_resident(gkey, request, sink, mem, stats)
                self._release_group(gkey, mem)
            else:
                self._drain_spilled(gkey, request, sink, budget, mem, stats)
                f = self._group_file[gkey]
                f.read_bytes = f.read_bytes

    def _release_group(self, gkey: tuple, mem: MemoryTracker) -> None:
        for rid in self._groups[gkey]:
            n = self._row_bytes.pop(rid, None)
            if n is None:
                continue
            mem.free("row_store", n)
            self._resident_bytes -= n
            del self._rows[rid]
        self._resident.discard(gkey)
        self._group_bytes[gkey] = 0

    def _drain_resident(
        self, gkey: tuple, request: Request, sink: Collector, mem: MemoryTracker, stats: Stats
    ) -> None:
        gids = self._groups[gkey]
        rows = self._rows
        results: Dict[int, Dict[str, Any]] = {rid: {} for rid in gids}
        names = request.output_columns()
        ordrs: List[Ordering] = []
        col_ptr = 0
        for mset in request.orders:
            scratch = len(gids) * ORDERING_SLOT + estimate_key_bytes(len(mset.sort.keys))
            mem.alloc("sort_scratch", scratch)
            ck = (id(gids), mset.sort)
            ordr = self._ord_cache.get(ck) if self.reuse_orderings else None
            if ordr is not None:
                self._orderings_reused += 1
            else:
                ordr = Ordering(
                    mset.sort,
                    sorted(gids, key=lambda rid: key_tuple(rows[rid], mset.sort, rid)),
                    rows,
                )
                if self.reuse_orderings:
                    self._ord_cache[ck] = ordr
                self._orderings_built += 1
            mem.free("sort_scratch", scratch)
            ordrs.append(ordr)
            rank = evaluate_rank(ordr)
            rname = names[col_ptr]
            col_ptr += 1
            for rid in gids:
                results[rid][rname] = rank[rid]
            vals = evaluate(ordr, rows, mset)
            for m in mset.metrics:
                nm = names[col_ptr]
                col_ptr += 1
                mv = vals[m.name]
                for rid in gids:
                    results[rid][nm] = mv[rid]
        for rid in sorted(gids):
            sink.emit(stamp(rows[rid], rid, results[rid]))

    # ------------------------------------------------ spilled group drain
    def _drain_spilled(
        self,
        gkey: tuple,
        request: Request,
        sink: Collector,
        budget: int,
        mem: MemoryTracker,
        stats: Stats,
    ) -> None:
        stats.external_groups += 1
        gf = self._group_file[gkey]
        run_cap = max(2048, budget // RUN_SHARE)
        peer_cap = max(1024, budget // PEER_CAP_SHARE)
        names = request.output_columns()

        # 1. per ordering: sort once, re-scan per statistic; results -> tuples
        result_file = SpillFile(self.dir)
        self._files.append(result_file)
        stats.spill_files += 1
        col_ptr = 0
        try:
            for oi, mset in enumerate(request.orders):
                self._stream_order(
                    gf, oi, mset, names, col_ptr, run_cap, peer_cap,
                    result_file, mem, stats,
                )
                col_ptr += 1 + len(mset.metrics)
            # 2. join results with payloads in physical-id order
            self._emit_spilled(gf, result_file, sink, run_cap, mem, stats)
        finally:
            result_file.close()

    def _sort_group(
        self, gf: SpillFile, spec, run_cap: int, mem: MemoryTracker, stats: Stats
    ) -> SpillFile:
        def recs():
            for blk in gf.iter_records(block_records=self.block_records):
                for rid, payload in blk:
                    yield key_tuple(payload, spec, rid), (rid, payload)

        rb = lambda rec: (
            estimate_row_bytes(rec[1][1]) + estimate_key_bytes(len(spec.keys))
            if isinstance(rec[1], tuple) and isinstance(rec[1][1], dict)
            else 96
        )
        sf = sort_records(
            recs(), run_cap, self.dir, mem, stats,
            fan_in=self.fan_in, block=self.block_records, rec_bytes=rb,
        )
        stats.rescans += 1
        return sf

    def _stream_order(
        self,
        gf: SpillFile,
        oi: int,
        mset: MetricSet,
        names: List[str],
        col_ptr: int,
        run_cap: int,
        peer_cap: int,
        result_file: SpillFile,
        mem: MemoryTracker,
        stats: Stats,
    ) -> None:
        sf = self._sort_group(gf, mset.sort, run_cap, mem, stats)
        try:
            tot_cols = streaming.needs_totals(mset.metrics)
            totals: Dict[str, Any] = {}
            if tot_cols:
                totals = streaming.compute_totals(
                    _records(sf, self.block_records), tot_cols
                )

            rank_name = names[col_ptr]
            for rid, val in streaming.stream_rank(
                _records(sf, self.block_records), mset.sort
            ):
                result_file.write([(col_ptr, rid, rank_name, val)])

            for mi, m in enumerate(mset.metrics):
                nm = names[col_ptr + 1 + mi]
                for rid, val in streaming.stream_metric(
                    _records(sf, self.block_records), mset.sort, m, totals, peer_cap
                ):
                    result_file.write([(col_ptr + 1 + mi, rid, nm, val)])
        finally:
            sf.close()

    def _emit_spilled(
        self,
        gf: SpillFile,
        result_file: SpillFile,
        sink: Collector,
        run_cap: int,
        mem: MemoryTracker,
        stats: Stats,
    ) -> None:
        """Join payload records (rid order) with results (rid, col_index order).

        Both sides are streamed; one row's outputs are accumulated, emitted,
        then dropped, so resident state is a single output row.
        """
        res_sorted = _sorted_result_records(
            result_file, run_cap, self.dir, self.block_records, mem, stats, self.fan_in
        )
        try:
            res = _result_records(res_sorted, self.block_records)
            payloads = _group_payload_records(gf, self.block_records)
            merged = heapq.merge(payloads, res, key=lambda t: t[0])
            cur = None
            bucket: Dict[str, Any] = {}
            payload_row = None
            for rid, (kind, val) in merged:
                if rid != cur:
                    if cur is not None:
                        sink.emit(stamp(payload_row, cur, bucket))
                        bucket = {}
                    cur = rid
                if kind is _PAYLOAD:
                    payload_row = val
                else:
                    bucket[kind] = val
            if cur is not None:
                sink.emit(stamp(payload_row, cur, bucket))
        finally:
            res_sorted.close()


def _records(sf: SpillFile, block: int) -> Iterator[Tuple[Any, int, Dict[str, Any]]]:
    for blk in sf.iter_records(block_records=block):
        for key, (rid, payload) in blk:
            yield key, rid, payload


def _group_payload_records(gf: SpillFile, block: int):
    for blk in gf.iter_records(block_records=block):
        for rid, payload in blk:
            yield rid, (_PAYLOAD, payload)


def _sorted_result_records(result_file, run_cap, dir, block, mem, stats, fan_in):
    rb = lambda rec: 96
    sf = sort_records(
        (((rid, ci), (nm, val)) for ci, rid, nm, val in _result_stream(result_file, block)),
        run_cap, dir, mem, stats, fan_in=fan_in, block=block, rec_bytes=rb,
    )
    stats.bytes_written += sf.write_bytes
    return sf


def _result_stream(result_file, block):
    for blk in result_file.iter_records(block_records=block):
        for rec in blk:
            yield rec


def _result_records(sf, block):
    for blk in sf.iter_records(block_records=block):
        for (rid, ci), (nm, val) in blk:
            yield rid, (nm, val)
