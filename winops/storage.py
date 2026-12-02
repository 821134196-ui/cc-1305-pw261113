"""Row sources, deterministic memory accounting and spill files.

Memory numbers here are *estimates* of the bytes the operator has to keep
resident (payload + Python container overhead).  They are deterministic
across runs, which matters when comparing two strategies: the same row
counts always yield the same accounted peak, independent of GC timing.  A
real RSS peak is also available via ``tracemalloc`` in the benchmark.
"""
from __future__ import annotations

import os
import pickle
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# fixed accounting overheads, bytes
DICT_OVERHEAD = 64
TUPLE_OVERHEAD = 56
INT_OVERHEAD = 28
LIST_SLOT = 8
ORDERING_SLOT = 32          # one id + rank entry + key pointer
METRIC_SLOT = 28            # one Python int/float value in a result map
KEY_CELL = 40               # one component of a sort-key tuple (+ wrapper)
BUCKET_WRAPPER = 48         # _NegBucket / (rank, value) tuple per key


def bytes_of(v: Any) -> int:
    """Shallow size of a value as stored inside a row dict."""
    if v is None:
        return 0
    if isinstance(v, bool):
        return 32
    if isinstance(v, int):
        return INT_OVERHEAD
    if isinstance(v, float):
        return 32
    if isinstance(v, str):
        return 56 + len(v)
    if isinstance(v, bytes):
        return 40 + len(v)
    if isinstance(v, (list, tuple)):
        return TUPLE_OVERHEAD + len(v) * LIST_SLOT
    if isinstance(v, dict):
        return DICT_OVERHEAD + len(v) * LIST_SLOT
    return 56 + len(repr(v))


def estimate_row_bytes(row: Dict[str, Any]) -> int:
    total = DICT_OVERHEAD
    for k, v in row.items():
        total += 56 + len(k) + bytes_of(v)  # key slot + str payload
    return total


def estimate_key_bytes(spec_keys: int) -> int:
    return TUPLE_OVERHEAD + spec_keys * (KEY_CELL + BUCKET_WRAPPER)


class MemoryTracker:
    """Accounts for resident working-set bytes and records the peak.

    ``alloc``/``free`` are explicit; contexts make pairing hard to forget.
    Outputs sent to a sink are *not* tracked: a window operator streams its
    output, so the operator's working memory excludes whatever the consumer
    does with the rows.
    """

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0
        self.by_tag: Dict[str, int] = {}
        self.peak_by_tag: Dict[str, int] = {}

    def alloc(self, tag: str, n: int) -> None:
        if n <= 0:
            return
        self.current += n
        self.by_tag[tag] = self.by_tag.get(tag, 0) + n
        self.peak_by_tag[tag] = max(self.peak_by_tag.get(tag, 0), self.by_tag[tag])
        if self.current > self.peak:
            self.peak = self.current

    def free(self, tag: str, n: int) -> None:
        self.current -= n
        self.by_tag[tag] = max(0, self.by_tag.get(tag, 0) - n)

    def reset_peak(self) -> None:
        self.peak = self.current


class BudgetExceeded(RuntimeError):
    """Raised when a strategy cannot honour the configured budget."""


class Source:
    """Re-iterable row source; assigns stable physical row ids at ingest.

    ``scan`` yields ``(id, row)`` pairs in physical (ingest) order and counts
    the bytes it hands out.  The id is assigned once and stored with the row,
    so any number of scans returns identical ids; that is the anchor for
    "reusing a prior ordering must not change physical row identity".
    """

    def __init__(self, rows: Sequence[Dict[str, Any]]) -> None:
        self.n = len(rows)
        self.read_bytes = 0
        self.scans = 0
        self._rows: Optional[List[Tuple[int, Dict[str, Any]]]] = None

    def scan(self, block_rows: int = 4096) -> Iterator[List[Tuple[int, Dict[str, Any]]]]:
        self.scans += 1
        for blk in self._iter_blocks(block_rows):
            for _, r in blk:
                self.read_bytes += estimate_row_bytes(r)
            yield blk

    def _iter_blocks(self, block_rows: int) -> Iterator[List[Tuple[int, Dict[str, Any]]]]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "Source":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class InMemorySource(Source):
    def __init__(self, rows: Sequence[Dict[str, Any]]) -> None:
        super().__init__(rows)
        self._rows = [(i, dict(r)) for i, r in enumerate(rows)]

    def _iter_blocks(self, block_rows: int):
        for i in range(0, len(self._rows), block_rows):
            yield self._rows[i : i + block_rows]


class DiskSource(Source):
    """Rows serialised to a temp file; each scan decodes one block at a time.

    Used to model an operator whose input is a spilled/intermediate relation:
    re-scanning costs real I/O instead of being free like an in-memory list.
    """

    def __init__(self, rows: Sequence[Dict[str, Any]], dir: Optional[str] = None) -> None:
        super().__init__(rows)
        self.size_bytes = 0
        fd, self.path = tempfile.mkstemp(prefix="winops_src_", suffix=".pkl", dir=dir)
        os.close(fd)
        with open(self.path, "wb") as f:
            for i, r in enumerate(rows):
                payload = pickle.dumps((i, r), protocol=pickle.HIGHEST_PROTOCOL)
                f.write(len(payload).to_bytes(4, "big"))
                f.write(payload)
                self.size_bytes += 4 + len(payload)

    def _iter_blocks(self, block_rows: int):
        with open(self.path, "rb") as f:
            blk: List[Tuple[int, Dict[str, Any]]] = []
            while True:
                head = f.read(4)
                if not head:
                    break
                n = int.from_bytes(head, "big")
                blk.append(pickle.loads(f.read(n)))
                if len(blk) >= block_rows:
                    yield blk
                    blk = []
            if blk:
                yield blk

    def scan(self, block_rows: int = 4096):
        self.scans += 1
        for blk in self._iter_blocks(block_rows):
            self.read_bytes += self.size_bytes / max(1, self.n) * len(blk)
            yield blk

    def close(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class SpillFile:
    """Append-only pickle stream used for sorted runs and group staging."""

    def __init__(self, dir: Optional[str] = None) -> None:
        fd, self.path = tempfile.mkstemp(prefix="winops_run_", suffix=".run", dir=dir)
        os.close(fd)
        self.write_bytes = 0
        self.read_bytes = 0
        self.records = 0

    def write(self, items: Iterable[Any]) -> None:
        with open(self.path, "ab") as f:
            for it in items:
                payload = pickle.dumps(it, protocol=pickle.HIGHEST_PROTOCOL)
                f.write(len(payload).to_bytes(4, "big"))
                f.write(payload)
                self.write_bytes += 4 + len(payload)
                self.records += 1

    def iter_records(self, block_records: int = 256) -> Iterator[List[Any]]:
        with open(self.path, "rb") as f:
            blk: List[Any] = []
            while True:
                head = f.read(4)
                if not head:
                    break
                n = int.from_bytes(head, "big")
                raw = f.read(n)
                self.read_bytes += 4 + len(raw)
                blk.append(pickle.loads(raw))
                if len(blk) >= block_records:
                    yield blk
                    blk = []
            if blk:
                yield blk

    def size(self) -> int:
        try:
            return os.path.getsize(self.path)
        except FileNotFoundError:
            return 0

    def close(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
