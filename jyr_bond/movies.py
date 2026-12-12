"""Read movie reviews and keep their reference labels outside the prompt fields."""

import csv
from dataclasses import dataclass
from pathlib import Path
from random import Random


MOVIE_COLUMNS = ("review_content", "movie_info", "movie_title", "genres")
MOVIE_INSTRUCTION = (
    "Classify the sentiment expressed in review_content. Use movie metadata only as context. "
    "A favorable review is Fresh; an unfavorable review is Rotten. "
    "Answer with exactly one word: Fresh or Rotten."
)
_MOVIE_KEY = "rotten_tomatoes_link"
_LABELS = {"fresh": "Fresh", "rotten": "Rotten"}


@dataclass(frozen=True)
class ReviewRow:
    row_id: str
    fields: dict[str, str]
    label: str | None


def _read_rows(path: str | Path, required: tuple[str, ...], optional: tuple[str, ...] = ()):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        names = [name.strip().casefold().replace("_", "") for name in header]
        positions = {}
        for field in (*required, *optional):
            normalized = field.replace("_", "")
            if names.count(normalized) > 1:
                raise ValueError(f"{path}: duplicate column {field!r}")
            if normalized in names:
                positions[field] = names.index(normalized)
            elif field in required:
                raise ValueError(f"{path}: missing column {field!r}")
        for index, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}: malformed CSV record ending at line {reader.line_num}")
            yield index, {field: row[position].strip() for field, position in positions.items()}


def load_reviews(
    reviews_path: str | Path,
    movies_path: str | Path | None = None,
    *,
    limit: int | None = None,
    seed: int = 0,
) -> tuple[ReviewRow, ...]:
    """Load a prejoined CSV or inner-join reviews with movie metadata by link.

    Empty reviews are skipped. A bounded reservoir samples eligible rows
    reproducibly and returns them in source order. Without an explicit ID
    column, the one-based source record number identifies each review.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    movie_metadata: dict[str, dict[str, str]] = {}
    required = MOVIE_COLUMNS
    if movies_path is not None:
        required = (_MOVIE_KEY, "review_content")
        for index, row in _read_rows(movies_path, (_MOVIE_KEY, *MOVIE_COLUMNS[1:])):
            key = row.pop(_MOVIE_KEY)
            if not key or key in movie_metadata:
                raise ValueError(f"{movies_path}: empty or duplicate movie link at record {index}")
            movie_metadata[key] = row

    selected = []
    eligible = 0
    random = Random(seed)
    for index, row in _read_rows(reviews_path, required, ("row_id", "review_id", "review_type", "label")):
        if not row["review_content"]:
            continue
        if movies_path is not None:
            metadata = movie_metadata.get(row[_MOVIE_KEY])
            if metadata is None:
                continue
            row.update(metadata)
        row_id = row.get("row_id", row.get("review_id", str(index)))
        if not row_id:
            raise ValueError(f"{reviews_path}: empty review ID at record {index}")
        raw_label = row.get("review_type", row.get("label", ""))
        label = _LABELS.get(raw_label.casefold())
        if raw_label and label is None:
            raise ValueError(f"{reviews_path}: invalid review label {raw_label!r} at record {index}")
        eligible += 1
        slot = len(selected) if limit is None or len(selected) < limit else random.randrange(eligible)
        if limit is not None and slot >= limit:
            continue
        review = ReviewRow(row_id, {column: row[column] for column in MOVIE_COLUMNS}, label)
        if slot == len(selected):
            selected.append((index, review))
        else:
            selected[slot] = (index, review)

    if not selected:
        raise ValueError(f"{reviews_path}: no eligible reviews")
    if len({review.row_id for _, review in selected}) != len(selected):
        raise ValueError(f"{reviews_path}: duplicate row IDs in the selected reviews")
    return tuple(review for _, review in sorted(selected))
