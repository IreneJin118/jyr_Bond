import unittest

from jyr_bond.organizer import organize


class OrganizerTests(unittest.TestCase):
    def test_column_only_control_keeps_native_row_partitions(self):
        rows = [
            {"review": f"critic review {index}", "genre": "Drama"}
            for index in range(5)
        ]
        columns = ("review", "genre")
        native = organize(rows, columns, strategy="native", partition_size=2)
        reordered = organize(rows, columns, strategy="columns", partition_size=2)
        self.assertEqual([p.row_indices for p in native], [(0, 1), (2, 3), (4,)])
        self.assertEqual([p.row_indices for p in reordered], [p.row_indices for p in native])
        self.assertTrue(all(p.column_order == ("genre", "review") for p in reordered))

    def test_weighted_prefix_cost_uses_token_lengths(self):
        rows = [{"long": str(index % 2), "short": str(index)} for index in range(4)]
        seen = []

        def length(field):
            seen.append(field)
            return 100 if field.startswith("long: ") else 1

        partition, = organize(rows, ("long", "short"), strategy="columns", token_length=length)
        self.assertEqual(partition.column_order, ("short", "long"))
        self.assertEqual(len(seen), 6)  # Each distinct field is tokenized once.
        self.assertIn("long: 0\n", seen)

    def test_ptree_groups_alternating_rows_and_learns_local_orders(self):
        rows = [
            {"review": f"critic review {index}", "movie": ("Arrival", "Moon")[index % 2]}
            for index in range(8)
        ]
        partitions = organize(rows, ("review", "movie"), partition_size=4)
        self.assertEqual({p.row_indices for p in partitions}, {(0, 2, 4, 6), (1, 3, 5, 7)})
        self.assertTrue(all(p.column_order == ("movie", "review") for p in partitions))

    def test_oversized_leaf_is_split_evenly_and_every_row_is_preserved(self):
        rows = [{"review": "identical"}] * 10
        partitions = organize(rows, ("review",), partition_size=4)
        self.assertEqual([len(p.row_indices) for p in partitions], [4, 3, 3])
        self.assertEqual([row for p in partitions for row in p.row_indices], list(range(10)))

    def test_small_leaves_are_consolidated_without_losing_duplicate_rows(self):
        rows = [{"movie": str(index // 2), "review": "text"} for index in range(12)]
        options = {"partition_size": 6, "min_leaf_size": 1}
        partitions = organize(rows, ("review", "movie"), **options)
        self.assertEqual(partitions, organize(rows, ("review", "movie"), **options))
        self.assertEqual([len(p.row_indices) for p in partitions], [6, 6])
        self.assertEqual(sorted(row for p in partitions for row in p.row_indices), list(range(12)))

    def test_empty_table_and_invalid_partition_size(self):
        self.assertEqual(organize([], ("review",)), ())
        with self.assertRaises(ValueError):
            organize([{"review": "value"}], ("review",), partition_size=0)


if __name__ == "__main__":
    unittest.main()
