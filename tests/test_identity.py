"""Physical row identity and ordering reuse."""
import unittest

from winops.api import run_operator
from winops.spec import MetricSet, MetricSpec, Request, SortSpec


def make_rows(n=400, groups=4):
    return [{"g": i % groups, "a": (i * 7) % 5, "b": (i * 11) % 3, "w": i % 6}
            for i in range(n)]


class TestIdentity(unittest.TestCase):
    def test_output_ids_stable_and_unique(self):
        rows = make_rows()
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(sort=SortSpec(keys=(("a", "asc"),)), metrics=()),),
        )
        for strategy, budget in (("in_memory", 256 << 10), ("external", 96 << 10)):
            res = run_operator(rows, req, strategy=strategy, budget_bytes=budget)
            ids = [r["__row_id"] for r in res.rows]
            self.assertEqual(ids, list(range(len(rows))))
            # payload preserved byte-for-byte
            for row_id, orig in zip(ids, rows):
                out = res.rows[row_id]
                for k, v in orig.items():
                    self.assertEqual(out[k], v)

    def test_reuse_identical_sort_is_safe(self):
        rows = make_rows()
        spec = SortSpec(keys=(("a", "asc"), ("b", "desc")), rank_method="rank")
        req = Request(
            partition_by=("g",),
            orders=(
                MetricSet(sort=spec, metrics=(MetricSpec("running_sum", "w"),)),
                MetricSet(sort=spec, metrics=(MetricSpec("lag", "w", offset=1),)),
            ),
        )
        res = run_operator(rows, req, strategy="external", budget_bytes=512 << 10,
                           reuse_orderings=True)
        st = res.stats
        self.assertEqual(st.external_groups, 0)      # all groups resident
        self.assertEqual(st.orderings_built, 4)      # one per group
        self.assertEqual(st.orderings_reused, 4)     # second sort reused
        # every rank column from the two orderings must match per row
        r0 = res.by_id()
        for rid, row in r0.items():
            self.assertEqual(row["rank"], row["rank#1"],
                             f"row {rid} reordered by reuse")

    def test_reuse_off_builds_more_but_same_values(self):
        rows = make_rows(200)
        spec = SortSpec(keys=(("a", "asc"),), rank_method="rank")
        req = Request(
            partition_by=("g",),
            orders=(
                MetricSet(sort=spec, metrics=(MetricSpec("running_count"),)),
                MetricSet(sort=spec, metrics=(MetricSpec("running_count"),)),
            ),
        )
        on = run_operator(rows, req, strategy="external", budget_bytes=96 << 10,
                          reuse_orderings=True)
        off = run_operator(rows, req, strategy="external", budget_bytes=96 << 10,
                           reuse_orderings=False)
        self.assertGreater(on.stats.orderings_reused, 0)
        self.assertEqual(off.stats.orderings_reused, 0)
        a = on.by_id()
        b = off.by_id()
        for rid in a:
            self.assertEqual(a[rid]["rank"], b[rid]["rank"])
            self.assertEqual(a[rid]["rank#1"], b[rid]["rank#1"])
            self.assertEqual(a[rid]["rcnt"], b[rid]["rcnt"])
            self.assertEqual(a[rid]["rcnt#1"], b[rid]["rcnt#1"])

    def test_in_memory_reuse_reports_and_matches(self):
        rows = make_rows(120, groups=3)
        spec = SortSpec(keys=(("a", "asc"),), rank_method="rank")
        req = Request(
            partition_by=("g",),
            orders=(
                MetricSet(sort=spec, metrics=(MetricSpec("running_count"),)),
                MetricSet(sort=spec, metrics=(MetricSpec("running_count"),)),
            ),
        )
        on = run_operator(rows, req, strategy="in_memory", reuse_orderings=True)
        off = run_operator(rows, req, strategy="in_memory", reuse_orderings=False)
        self.assertEqual(on.stats.orderings_built, 3)
        self.assertEqual(on.stats.orderings_reused, 3)
        self.assertEqual(off.stats.orderings_built, 6)
        a, b = on.by_id(), off.by_id()
        for rid in a:
            self.assertEqual(a[rid], b[rid])

    def test_spilled_identity_survives_roundtrip(self):
        rows = [{"g": 0, "v": (i * 13) % 4, "w": i}
                for i in range(1200)]
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(sort=SortSpec(keys=(("v", "asc"),), rank_method="rank"),
                              metrics=(MetricSpec("row", "w", start=-2, end=0),)),),
        )
        res = run_operator(rows, req, strategy="external", budget_bytes=96 << 10)
        self.assertGreaterEqual(res.stats.external_groups, 1)
        for i, row in enumerate(res.rows):
            self.assertEqual(row["__row_id"], i)
            self.assertEqual(row["v"], rows[i]["v"])
            self.assertEqual(row["w"], i)


if __name__ == "__main__":
    unittest.main()
