import csv
import tempfile
import unittest
from pathlib import Path

from jyr_bond.movies import MOVIE_COLUMNS, load_reviews


class MoviesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write_csv(self, name, columns, rows):
        path = self.directory / name
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)
        return path

    def test_prejoined_aliases_preserve_ids_without_exposing_labels(self):
        csv_path = self.write_csv(
            "joined.csv",
            ("row_id", "reviewcontent", "movieinfo", "movietitle", "genres", "reviewtype"),
            [("a", "Funny, well shot.\nGood editing.", "Synopsis", "Title", "Comedy", "fresh"),
             ("b", "Boring.", "", "Another title", "Drama", "")],
        )
        first, second = load_reviews(csv_path)
        self.assertEqual(first.row_id, "a")
        self.assertEqual(tuple(first.fields), MOVIE_COLUMNS)
        self.assertEqual(first.fields["review_content"], "Funny, well shot.\nGood editing.")
        self.assertEqual(first.label, "Fresh")
        self.assertEqual(second.row_id, "b")
        self.assertEqual(second.fields["movie_info"], "")
        self.assertIsNone(second.label)

    def test_two_file_join_uses_each_review_as_one_row(self):
        movies = self.write_csv(
            "movies.csv", ("rotten_tomatoes_link", *MOVIE_COLUMNS[1:]),
            [("m/shared", "Synopsis", "Title", "Comedy")],
        )
        reviews = self.write_csv(
            "reviews.csv", ("rotten_tomatoes_link", "review_content", "review_type"),
            [("m/orphan", "No matching film.", "Fresh"), ("m/shared", "Good.", "Fresh"),
             ("m/shared", "   ", "Fresh"), ("m/shared", "Bad.", "Rotten")],
        )
        loaded = load_reviews(reviews, movies)
        self.assertEqual([review.row_id for review in loaded], ["2", "4"])
        self.assertEqual([review.label for review in loaded], ["Fresh", "Rotten"])
        self.assertEqual([review.fields["movie_title"] for review in loaded], ["Title", "Title"])

    def test_limit_samples_reproducibly_in_source_order(self):
        path = self.write_csv(
            "joined.csv", MOVIE_COLUMNS,
            [(f"Review {index}", "Synopsis", "Title", "Comedy") for index in range(45)],
        )
        first = load_reviews(path, limit=8, seed=12)
        self.assertEqual(first, load_reviews(path, limit=8, seed=12))
        self.assertNotEqual(first, load_reviews(path, limit=8, seed=13))
        ids = [int(row.row_id) for row in first]
        self.assertEqual(len(ids), 8)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertGreater(ids[-1], 8)

    def test_invalid_schema_labels_and_ids_fail_clearly(self):
        missing = self.write_csv("missing.csv", ("review_content",), [("Good.",)])
        with self.assertRaisesRegex(ValueError, "missing column 'movie_info'"):
            load_reviews(missing)
        bad_label = self.write_csv(
            "bad_label.csv", (*MOVIE_COLUMNS, "review_type"),
            [("Good.", "Synopsis", "Title", "Comedy", "Unrated")],
        )
        with self.assertRaisesRegex(ValueError, "invalid review label"):
            load_reviews(bad_label)
        duplicate = self.write_csv(
            "duplicate.csv", ("row_id", *MOVIE_COLUMNS),
            [("a", "Good.", "Synopsis", "Title", "Comedy"),
             ("a", "Bad.", "Synopsis", "Title", "Comedy")],
        )
        with self.assertRaisesRegex(ValueError, "duplicate row IDs"):
            load_reviews(duplicate)
