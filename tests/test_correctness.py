"""Per-row correctness: both strategies must agree with the reference.

Scenarios are chosen to exercise the stated requirements:
* conflicting sort keys (independent orderings that disagree on order)
* NULLs mixed with ties in every ordering
* one oversized group (forces the spill + external-sort path)
* many short partitions (groups of size 0..2)
* lag/lead/row frames and RANGE running stats together
"""
import random
import unittest

from winops import reference
from winops.api import run_operator
from winops.storage import BudgetExceeded
from winops.spec import MetricSet, MetricSpec, Request, SortSpec


def compare(tc, rows, request, budget, allow_refusal=("external",), **kw):
    ref = reference.evaluate(rows, request)
    for strategy in ("in_memory", "external"):
        try:
            res = run_operator(rows, request, strategy=strategy, budget_bytes=budget, **kw)
        except BudgetExceeded as exc:
            # a budget refusal is a documented outcome for strategies that
            # cannot meet the budget; the other strategy must still be right
            tc.assertIn(strategy, allow_refusal, f"{strategy} unexpectedly refused: {exc}")
            continue
        out = res.by_id()
        tc.assertEqual(len(out), len(rows), f"{strategy}: row count")
        for rid, want in ref.items():
            got = out[rid]
            tc.assertEqual(got["__row_id"], rid, "identity")
            for col, val in want.items():
                tc.assertEqual(got.get(col, "<missing>"), val,
                               f"{strategy} row {rid} column {col}")
        yield strategy, res


class TestCorrectness(unittest.TestCase):
    def test_conflicting_sorts(self):
        random.seed(101)
        rows = [
            {"g": i % 3,
             "a": random.choice([None, 1, 2, 3]),
             "b": random.choice([None, "p", "q"]),
             "w": random.randint(-4, 4)}
            for i in range(150)
        ]
        req = Request(
            partition_by=("g",),
            orders=(
                MetricSet(
                    sort=SortSpec(keys=(("a", "asc"), ("b", "desc")), rank_method="rank"),
                    metrics=(
                        MetricSpec(kind="running_sum", col="w"),
                        MetricSpec(kind="lag", col="b", offset=2),
                    ),
                ),
                MetricSet(
                    sort=SortSpec(keys=(("b", "asc"), ("a", "asc")),
                                  rank_method="rank", dense=True),
                    metrics=(
                        MetricSpec(kind="row", col="w", start=-1, end=1),
                        MetricSpec(kind="lead", col="a", offset=1),
                    ),
                ),
            ),
        )
        for strategy, res in compare(self, rows, req, 96 << 10):
            self.assertEqual(res.stats.rows, 150)
            self.assertGreaterEqual(res.stats.orderings_built, 2)

    def test_short_partitions(self):
        random.seed(102)
        rows = [{"p": i, "v": random.choice([None, 1, 2]), "w": i}
                for i in range(200)]
        req = Request(
            partition_by=("p",),
            orders=(MetricSet(
                sort=SortSpec(keys=(("v", "asc"),), rank_method="rank"),
                metrics=(MetricSpec(kind="row", col="w", start=-2, end=0),
                         MetricSpec(kind="running_count")),
            ),),
        )
        for strategy, res in compare(self, rows, req, 96 << 10):
            self.assertEqual(res.stats.groups, 200)
            self.assertEqual(res.stats.largest_group, 1)

    def test_oversized_single_group_spills(self):
        # 2500 rows in one group exceed a 128 KiB budget for the in-memory
        # strategy, so it is expected to refuse; external must still answer.
        random.seed(103)
        rows = [{"g": 0, "v": random.choice([None, 0, 1, 1, 2, 2, 2]),
                 "w": i % 7} for i in range(2500)]
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(
                sort=SortSpec(keys=(("v", "asc"),), rank_method="rank"),
                metrics=(MetricSpec(kind="running_sum", col="w"),
                         MetricSpec(kind="running_count"),
                         MetricSpec(kind="row", col="w", start=-3, end=0)),
            ),),
        )
        for strategy, res in compare(self, rows, req, 128 << 10,
                                     allow_refusal=("in_memory",)):
            if strategy == "external":
                self.assertGreaterEqual(res.stats.external_groups, 1)
                self.assertLessEqual(res.stats.peak_bytes, 128 << 10)

    def test_all_frame_shapes(self):
        random.seed(104)
        rows = [{"g": i % 2, "v": random.choice([None, 1, 2, 3]),
                 "w": random.randint(0, 5)} for i in range(80)]
        metrics = [
            MetricSpec(kind="row", col="w", start=None, end=None),
            MetricSpec(kind="row", col="w", start=None, end=1),
            MetricSpec(kind="row", col="w", start=0, end=None),
            MetricSpec(kind="row", col="w", start=1, end=2),
            MetricSpec(kind="row", col="w", start=-2, end=None),
        ]
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(sort=SortSpec(keys=(("v", "asc"),)), metrics=tuple(metrics)),),
        )
        for strategy, res in compare(self, rows, req, 96 << 10):
            self.assertEqual(res.stats.rows, 80)

    def test_ties_and_nulls_every_metric_kind(self):
        random.seed(105)
        rows = [{"g": i % 2, "v": random.choice([None, 1, 1, 2]),
                 "w": random.choice([None, 2, 3])} for i in range(120)]
        metrics = (
            MetricSpec(kind="lag", col="w", offset=0),
            MetricSpec(kind="lag", col="w", offset=3),
            MetricSpec(kind="lead", col="w", offset=2),
            MetricSpec(kind="running_sum", col="w"),
            MetricSpec(kind="running_count"),
            MetricSpec(kind="row", col="w", start=-1, end=0),
        )
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(sort=SortSpec(keys=(("v", "desc"),), rank_method="rank",
                                            nulls="first"), metrics=metrics),),
        )
        for strategy, res in compare(self, rows, req, 96 << 10):
            self.assertEqual(res.stats.rows, 120)


if __name__ == "__main__":
    unittest.main()
