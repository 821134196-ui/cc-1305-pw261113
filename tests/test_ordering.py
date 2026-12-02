"""Ordering / stability / NULL semantics."""
import unittest

from winops.ordering import build_ordering, key_tuple
from winops.spec import SortSpec


def ids_of(rows, spec):
    return build_ordering(list(range(len(rows))), rows, spec).ids


class TestNullAndTie(unittest.TestCase):
    def test_auto_null_placement_asc_last(self):
        rows = [{"v": 2}, {"v": None}, {"v": 1}]
        spec = SortSpec(keys=(("v", "asc"),))
        self.assertEqual(ids_of(rows, spec), [2, 0, 1])

    def test_auto_null_placement_desc_first(self):
        rows = [{"v": 2}, {"v": None}, {"v": 1}]
        spec = SortSpec(keys=(("v", "desc"),))
        self.assertEqual(ids_of(rows, spec), [1, 0, 2])

    def test_explicit_nulls_first_asc(self):
        rows = [{"v": 2}, {"v": None}, {"v": 1}]
        spec = SortSpec(keys=(("v", "asc"),), nulls="first")
        self.assertEqual(ids_of(rows, spec), [1, 2, 0])

    def test_explicit_nulls_last_desc(self):
        rows = [{"v": 2}, {"v": None}, {"v": 1}]
        spec = SortSpec(keys=(("v", "desc"),), nulls="last")
        self.assertEqual(ids_of(rows, spec), [0, 2, 1])

    def test_null_equals_null_for_ordering(self):
        rows = [{"v": None}, {"v": None}, {"v": 1}]
        o = build_ordering(list(range(3)), rows, SortSpec(keys=(("v", "asc"),)))
        # ASC auto => NULLs last; the two NULLs tie, so the hidden id decides
        self.assertEqual(o.ids, [2, 0, 1])
        self.assertEqual(o.tie_start, [0, 1, 1])
        self.assertEqual(o.tie_end, [1, 3, 3])

    def test_ties_stable_by_physical_id(self):
        rows = [{"v": 1}, {"v": 0}, {"v": 1}, {"v": 0}]
        o = build_ordering(list(range(4)), rows, SortSpec(keys=(("v", "asc"),)))
        self.assertEqual(o.ids, [1, 3, 0, 2])   # ties keep id order

    def test_mixed_type_total_order(self):
        rows = [{"v": "b"}, {"v": 3}, {"v": True}, {"v": 1.5}]
        o = build_ordering(list(range(4)), rows, SortSpec(keys=(("v", "asc"),)))
        # bool < numbers < str; bool True == 1 but distinct type rank
        self.assertEqual(o.ids, [2, 3, 1, 0])

    def test_multi_key_ties_on_prefix(self):
        rows = [{"a": 1, "b": 2}, {"a": 1, "b": 1}, {"a": 2, "b": 0}]
        spec = SortSpec(keys=(("a", "asc"), ("b", "desc")))
        self.assertEqual(ids_of(rows, spec), [0, 1, 2])

    def test_rank_columns_peer_based(self):
        rows = [{"v": 1}, {"v": 1}, {"v": 2}, {"v": 2}, {"v": 2}, {"v": 3}]
        spec = SortSpec(keys=(("v", "asc"),), rank_method="rank")
        o = build_ordering(list(range(6)), rows, spec)
        self.assertEqual(o.tie_start, [0, 0, 2, 2, 2, 5])


if __name__ == "__main__":
    unittest.main()
