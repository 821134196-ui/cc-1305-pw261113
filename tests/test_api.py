"""API shape, column naming and spec validation."""
import unittest

from winops.spec import MetricSet, MetricSpec, Request, SortSpec


class TestSpecValidation(unittest.TestCase):
    def test_sort_needs_keys(self):
        with self.assertRaises(ValueError):
            SortSpec(keys=())

    def test_bad_direction(self):
        with self.assertRaises(ValueError):
            SortSpec(keys=(("a", "up"),))

    def test_bad_nulls(self):
        with self.assertRaises(ValueError):
            SortSpec(keys=(("a", "asc"),), nulls="middle")

    def test_metric_requires_column(self):
        with self.assertRaises(ValueError):
            MetricSpec("running_sum")

    def test_row_frame_order(self):
        with self.assertRaises(ValueError):
            MetricSpec("row", "w", start=2, end=-2)

    def test_request_needs_order(self):
        with self.assertRaises(ValueError):
            Request(partition_by=("g",), orders=())

    def test_output_column_naming_disambiguates(self):
        spec = SortSpec(keys=(("a", "asc"),))
        req = Request(
            partition_by=("g",),
            orders=(
                MetricSet(sort=spec, metrics=(MetricSpec("running_sum", "w"),)),
                MetricSet(sort=spec, metrics=(MetricSpec("running_sum", "w"),)),
            ),
        )
        cols = req.output_columns()
        self.assertEqual(cols[0], "row_number")
        self.assertEqual(cols[1], "rsum_w")
        self.assertEqual(cols[2], "row_number#1")
        self.assertEqual(cols[3], "rsum_w#1")

    def test_explicit_metric_name_wins(self):
        spec = SortSpec(keys=(("a", "asc"),))
        req = Request(
            partition_by=("g",),
            orders=(MetricSet(sort=spec, metrics=(MetricSpec("running_count", name="ord"),)),),
        )
        self.assertEqual(req.output_columns(), ["row_number", "ord"])


if __name__ == "__main__":
    unittest.main()
