import unittest
from unittest.mock import patch

try:
    import duckdb
except ImportError:
    duckdb = None

from jyr_bond.database import run_database_query


CANDIDATES = """
    SELECT reviews.id AS row_id, review_content, movie_info, movie_title, genres, label
      FROM reviews JOIN movies USING (movie_id)
     WHERE visible ORDER BY reviews.id DESC
"""


@unittest.skipIf(duckdb is None, "DuckDB is not installed")
class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        self.connection.execute("""
            CREATE TABLE movies (movie_id INTEGER, movie_info VARCHAR, movie_title VARCHAR, genres VARCHAR);
            INSERT INTO movies VALUES (1, NULL, 'One film', 'Drama');
            CREATE TABLE reviews (id VARCHAR, movie_id INTEGER, review_content VARCHAR, label VARCHAR, visible BOOLEAN);
            INSERT INTO reviews VALUES
                ('r-1', 1, 'Not enjoyable.', 'rotten', true),
                ('r-2', 1, 'Better than I expected!', ' Fresh ', true),
                ('r-3', 1, 'Not a candidate.', 'Fresh', false);
        """)

    def run_with_fake_predictions(self, candidate_sql=CANDIDATES, prediction_override=None):
        def infer(rows, processor, tokenizer, *, materialize_matches, **options):
            self.assertFalse(materialize_matches)
            predictions = [
                {
                    "row_id": row.row_id, "label": row.label, "prediction": row.label,
                    "text": row.label or "", "token_ids": (1, 2),
                }
                for row in rows
            ]
            if predictions and prediction_override is not None:
                predictions[0]["prediction"] = prediction_override
            return {"stats": {"input_rows": len(rows)}, "partitions": [], "predictions": predictions}

        with patch("jyr_bond.database.run_query", side_effect=infer) as model:
            report = run_database_query(self.connection, None, None, candidate_sql=candidate_sql)
        model.assert_called_once()
        return report

    def test_joins_orders_and_materializes_sql_snapshot(self):
        report = self.run_with_fake_predictions()
        self.assertEqual([item["row_id"] for item in report["predictions"]], ["r-2", "r-1"])
        self.assertEqual(report["matches"], [{
            "row_id": "r-2", "review_content": "Better than I expected!", "movie_info": "",
            "movie_title": "One film", "genres": "Drama",
        }])
        self.assertEqual(report["stats"]["matched_rows"], 1)
        self.assertGreaterEqual(report["stats"]["end_to_end_seconds"], report["stats"]["candidate_select_seconds"])
        self.assertEqual(self.connection.execute(
            "SELECT position, row_id, label FROM bond_query_input ORDER BY position"
        ).fetchall(), [(0, "r-2", "Fresh"), (1, "r-1", "Rotten")])
        self.assertEqual(self.connection.execute(
            "SELECT row_id, prediction, token_ids FROM bond_predictions ORDER BY position"
        ).fetchall(), [("r-2", "Fresh", [1, 2]), ("r-1", "Rotten", [1, 2])])
        self.assertEqual(self.connection.execute("SELECT row_id, prediction FROM bond_matches").fetchall(),
                         [("r-2", "Fresh")])
        self.assertEqual(self.connection.execute("SELECT count(*) FROM reviews").fetchone(), (3,))

    def test_empty_candidate_replaces_snapshot_with_three_empty_tables(self):
        self.run_with_fake_predictions()
        report = self.run_with_fake_predictions(f"SELECT * FROM ({CANDIDATES}) WHERE false")
        self.assertEqual(report["stats"]["input_rows"], 0)
        self.assertEqual(report["predictions"], [])
        self.assertEqual(report["matches"], [])
        for table in ("bond_query_input", "bond_predictions", "bond_matches"):
            self.assertEqual(self.connection.execute(f"SELECT count(*) FROM {table}").fetchone(), (0,))

    def test_rejects_unsafe_or_invalid_candidates_before_inference(self):
        with patch("jyr_bond.database.run_query") as model:
            for sql in (
                "DELETE FROM reviews",
                f"{CANDIDATES}; DELETE FROM reviews",
                "SELECT 42 AS row_id",
                f"SELECT *, row_id FROM ({CANDIDATES}) AS input",
                f"SELECT null AS row_id, * EXCLUDE (row_id) FROM ({CANDIDATES})",
                f"SELECT 'non-unique' AS row_id, * EXCLUDE (row_id) FROM ({CANDIDATES})",
                f"SELECT ' ' AS review_content, * EXCLUDE (review_content) FROM ({CANDIDATES})",
                f"SELECT 'Unknown' AS label, * EXCLUDE (label) FROM ({CANDIDATES})",
            ):
                with self.subTest(sql=sql), self.assertRaises(ValueError):
                    run_database_query(self.connection, None, None, candidate_sql=sql)
            model.assert_not_called()
        self.assertEqual(self.connection.execute("SELECT count(*) FROM reviews").fetchone(), (3,))

    def test_rollback_preserves_previous_snapshot_when_publication_fails(self):
        self.run_with_fake_predictions()
        with self.assertRaises(duckdb.ConstraintException):
            self.run_with_fake_predictions(f"SELECT * FROM ({CANDIDATES}) LIMIT 1", prediction_override="invalid")
        self.assertEqual(self.connection.execute("SELECT count(*) FROM bond_query_input").fetchone(), (2,))
        self.assertEqual(self.connection.execute("SELECT count(*) FROM bond_predictions").fetchone(), (2,))
        self.assertEqual(self.connection.execute("SELECT row_id FROM bond_matches").fetchall(), [("r-2",)])


if __name__ == "__main__":
    unittest.main()
