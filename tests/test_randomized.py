"""Randomized property test: both strategies must match the reference."""
import random
import unittest

from winops import reference
from winops.api import run_operator
from winops.spec import MetricSet, MetricSpec, Request, SortSpec
from winops.storage import BudgetExceeded


KINDS = ("lag", "lead", "running_sum", "running_count", "row")


def random_metric(rng):
    kind = rng.choice(KINDS)
    if kind == "lag":
        return MetricSpec("lag", "w", offset=rng.choice([0, 1, 2, 5]))
    if kind == "lead":
        return MetricSpec("lead", "w", offset=rng.choice([0, 1, 2, 5]))
    if kind == "running_sum":
        return MetricSpec("running_sum", "w")
    if kind == "running_count":
        return MetricSpec("running_count")
    start = rng.choice([None, -3, -2, -1, 0, 1])
    end = rng.choice([None, -1, 0, 1, 2])
    if start is not None and end is not None and start > end:
        start, end = end, start
    return MetricSpec("row", "w", start=start, end=end)


def random_request(rng):
    ncols = rng.randint(1, 2)
    orders = []
    for _ in range(rng.randint(1, 3)):
        keys = tuple(
            (rng.choice(["a", "b"]), rng.choice(["asc", "desc"]))
            for _ in range(ncols)
        )
        spec = SortSpec(
            keys=keys,
            nulls=rng.choice(["auto", "first", "last"]),
            rank_method=rng.choice(["row_number", "rank"]),
            dense=rng.choice([False, True]),
        )
        metrics = tuple(random_metric(rng) for _ in range(rng.randint(0, 3)))
        orders.append(MetricSet(sort=spec, metrics=metrics))
    return Request(
        partition_by=(rng.choice(["g", "g", "g", "g", "h"]),),
        orders=tuple(orders),
    )


def random_rows(rng, n):
    vals = [None, 0, 1, 2, 3]
    return [
        {
            "g": rng.choice([0, 1, 2, 3]),
            "h": rng.choice([0, 1]),
            "a": rng.choice(vals),
            "b": rng.choice([None, "x", "y", "z"]),
            "w": rng.choice([None, -2, 0, 1, 4]),
        }
        for _ in range(n)
    ]


class TestRandomized(unittest.TestCase):
    def test_random_large_groups_match_reference(self):
        """Same property, but rows are large enough to force spilled groups."""
        rng = random.Random(777000)
        for trial in range(8):
            rows = random_rows(rng, rng.randint(600, 1200))
            req = random_request(rng)
            ref = reference.evaluate(rows, req)
            res = run_operator(rows, req, strategy="external", budget_bytes=64 << 10)
            self.assertGreaterEqual(res.stats.external_groups, 1,
                                    f"trial {trial} never spilled")
            out = res.by_id()
            for rid, want in ref.items():
                for col, val in want.items():
                    self.assertEqual(out[rid].get(col, "<missing>"), val,
                                     f"trial {trial} row={rid} col={col}")

    def test_random_requests_match_reference(self):
        rng = random.Random(20240501)
        for trial in range(60):
            rows = random_rows(rng, rng.randint(0, 40))
            req = random_request(rng)
            ref = reference.evaluate(rows, req) if rows else {}
            for strategy, budget in (("in_memory", None), ("external", 128 << 10),
                                     ("external", 64 << 10)):
                try:
                    res = run_operator(rows, req, strategy=strategy,
                                       budget_bytes=budget)
                except BudgetExceeded:
                    self.assertEqual(strategy, "external")
                    continue
                out = res.by_id()
                self.assertEqual(len(out), len(rows))
                for rid, want in ref.items():
                    for col, val in want.items():
                        self.assertEqual(
                            out[rid].get(col, "<missing>"), val,
                            f"trial {trial} strategy={strategy} budget={budget} "
                            f"row={rid} col={col}",
                        )


if __name__ == "__main__":
    unittest.main()
