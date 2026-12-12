"""Prepare the fixed Rotten Tomatoes workloads used in the single-GPU experiment."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from random import Random


REVIEW_PREFIX_BYTES = 2_097_152
REVIEW_PREFIX_SHA256 = "071a7a22c827601b1ae616ebdde22119e52e84f9da7586a220dc3010b7e0569c"
MOVIES_SHA256 = "7a2e0e33d77def8b5da502227d9465a07c4131055c5a4c55d0653e2a490512bf"
SAMPLE_SEED = 20261211
SAMPLE_SIZE = 4096
FIELDS = ("row_id", "review_content", "movie_info", "movie_title", "genres", "review_type", "film_id")
LABELS = {"fresh": "Fresh", "rotten": "Rotten"}


def require_digest(data, digest, path):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Snapshot checksum mismatch for {path}")


def read_films(path):
    raw = path.read_bytes()
    require_digest(raw, MOVIES_SHA256, path)
    films = {}
    for movie in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        film_id = movie["id"].strip()
        title = movie["title"].strip()
        if film_id and title:
            info = ", ".join(
                f"{label} {movie[key].strip()}"
                for label, key in (("Director", "director"), ("Original language", "originalLanguage"),
                                   ("Runtime (minutes)", "runtimeMinutes"))
                if movie[key].strip()
            )
            films.setdefault(film_id, (title, movie["genre"].strip(), info))
    return films


def sample_reviews(path, films):
    with path.open("rb") as stream:
        raw = stream.read(REVIEW_PREFIX_BYTES)
    require_digest(raw, REVIEW_PREFIX_SHA256, path)
    complete_lines = raw[:raw.rindex(b"\n") + 1]
    reviews = csv.DictReader(io.StringIO(complete_lines.decode("utf-8-sig"), newline=""), strict=True)
    rows = []
    seen = set()
    for review in reviews:
        film_id = review["id"].strip()
        row_id = review["reviewId"].strip()
        content = review["reviewText"].strip()
        label = LABELS.get(review["reviewState"].strip().casefold())
        if film_id in films and row_id and row_id not in seen and content and label:
            seen.add(row_id)
            title, genre, info = films[film_id]
            rows.append((row_id, content, info, title, genre, label, film_id))
    return Random(SAMPLE_SEED).sample(rows, SAMPLE_SIZE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=SAMPLE_SIZE)
    args = parser.parse_args()
    if not 1 <= args.rows <= SAMPLE_SIZE:
        parser.error(f"--rows must be between 1 and {SAMPLE_SIZE}")
    rows = sample_reviews(args.reviews, read_films(args.movies))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows[:args.rows])


if __name__ == "__main__":
    main()
