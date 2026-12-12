import unittest
from unittest.mock import patch

from jyr_bond.movies import ReviewRow
from jyr_bond.organizer import Partition
from jyr_bond.processor import Processor
from jyr_bond.query import run_query


class FixtureTokenizer:
    def encode(self, text, *, add_special_tokens):
        return list(text.encode())

    def apply_chat_template(self, conversations, **kwargs):
        token_ids = []
        for conversation in conversations:
            content = conversation[0]["content"]
            assert "review_type:" not in content and "row_id:" not in content
            sentiments = {"great": 9, "awful": 10, "ambiguous": 11}
            marker = next(value for name, value in sentiments.items() if f"review_content: {name}\n" in content)
            token_ids.append([1, 2, 3, 4, marker])
        return token_ids

    def batch_decode(self, results, *, skip_special_tokens):
        names = {9: "Fresh.", 10: "rotten", 11: "possibly fresh"}
        return [names[ids[0]] for ids in results]


class FixtureBackend:
    page_size = 8
    page_limit = 16

    def forward(self, operations):
        return [operation.token_ids[-1] if operation.return_logits else None for operation in operations]

    def sample_greedy(self, logits):
        return logits

    def synchronize(self):
        pass


class QueryTests(unittest.TestCase):
    def test_filter_restores_row_order_after_partitioning_and_keeps_labels_out(self):
        rows = [
            ReviewRow(key, {"movie_title": "Arrival", "review_content": text}, label)
            for key, text, label in [("a", "great", "Fresh"), ("b", "awful", "Rotten"), ("c", "ambiguous", "Fresh")]
        ]
        partitions = (Partition((2, 0), ("movie_title", "review_content")), Partition((1,), ("review_content",)))
        for overlap in (False, True):
            with self.subTest(overlap=overlap), patch("jyr_bond.query.organize", return_value=partitions):
                report = run_query(rows, Processor(FixtureBackend()), FixtureTokenizer(), overlap=overlap, max_new_tokens=1)
                self.assertEqual([item["row_id"] for item in report["predictions"]], ["a", "b", "c"])
                self.assertEqual([item["prediction"] for item in report["predictions"]], ["Fresh", "Rotten", None])
                self.assertEqual([item["row_id"] for item in report["matches"]], ["a"])
                self.assertEqual(report["stats"]["accuracy"], 2 / 3)
                self.assertEqual(report["stats"]["invalid_outputs"], 1)
                self.assertEqual(report["stats"]["reused_prefill_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
