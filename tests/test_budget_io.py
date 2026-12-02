"""Budget enforcement, spill accounting and strategy trade-offs."""
import unittest

from winops.api import run_operator
from winops.spec import MetricSet, MetricSpec, Request, SortSpec
from winops.storage import BudgetExceeded


def big_dataset(n=3000, seed=9):
    import random
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        g = 7 if i >= int(n * 0.6) else rng.randrange(6)
        rows.append({"g": g, "v": rng.choice([None, 0, 1, 2, 3, 3, 3]),
                     "w": rng.randint(1, 50), "pad": "y" * 16})
    return rows


def req_single_order():
    return Request(
        partition_by=("g",),
        orders=(MetricSet(
            sort=SortSpec(keys=(("v", "asc"),), rank_method="rank"),
            metrics=(MetricSpec("running_sum", "w"),
                     MetricSpec("row", "w", start=-1, end=1)),
        ),),
    )


class TestBudgetAndIO(unittest.TestCase):
    def test_in_memory_refuses_below_data_size(self):
        rows = big_dataset()
        req = req_single_order()
        with self.assertRaises(BudgetExceeded):
            run_operator(rows, req, strategy="in_memory", budget_bytes=64 << 10)

    def test_external_refuses_below_minimum(self):
        rows = big_dataset()
        with self.assertRaises(BudgetExceeded):
            run_operator(rows, req_single_order(), strategy="external",
                         budget_bytes=16 << 10)

    def test_external_peak_stays_under_budget(self):
        rows = big_dataset()
        req = req_single_order()
        for budget in (128 << 10, 256 << 10, 512 << 10):
            res = run_operator(rows, req, strategy="external", budget_bytes=budget)
            self.assertLessEqual(res.stats.peak_bytes, budget,
                                 f"peak {res.stats.peak_bytes} > budget {budget}")
            self.assertGreaterEqual(res.stats.external_groups, 1)

    def test_smaller_budget_means_more_runs_and_io(self):
        rows = big_dataset()
        req = req_single_order()
        lo = run_operator(rows, req, strategy="external", budget_bytes=128 << 10)
        hi = run_operator(rows, req, strategy="external", budget_bytes=512 << 10)
        self.assertGreater(lo.stats.sort_runs, hi.stats.sort_runs)
        self.assertGreater(lo.stats.io_bytes, hi.stats.io_bytes)
        # rows are still identical
        a, b = lo.by_id(), hi.by_id()
        for rid in a:
            self.assertEqual(a[rid]["rank"], b[rid]["rank"])
            self.assertEqual(a[rid]["rsum_w"], b[rid]["rsum_w"])

    def test_external_matches_in_memory_bytes_when_both_succeed(self):
        rows = big_dataset(n=1500)
        req = req_single_order()
        mem = run_operator(rows, req, strategy="in_memory")
        ext = run_operator(rows, req, strategy="external", budget_bytes=256 << 10)
        a, b = mem.by_id(), ext.by_id()
        self.assertEqual(set(a), set(b))
        for rid in a:
            self.assertEqual(a[rid], b[rid])

    def test_io_accounting_is_consistent(self):
        rows = big_dataset()
        res = run_operator(rows, req_single_order(), strategy="external",
                           budget_bytes=128 << 10)
        st = res.stats
        self.assertEqual(st.io_bytes, st.bytes_read + st.bytes_written
                         + st.bytes_read_spill)
        self.assertEqual(st.bytes_read, res.stats.bytes_read)
        self.assertGreater(st.bytes_written, 0)
        self.assertGreater(st.bytes_read_spill, 0)
        self.assertGreaterEqual(st.spill_files, 1)


if __name__ == "__main__":
    unittest.main()
