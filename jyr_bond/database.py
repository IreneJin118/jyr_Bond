"""Run BOND once on a DuckDB candidate relation, then filter its output in SQL."""

from time import perf_counter

from .movies import MOVIE_COLUMNS, ReviewRow
from .query import run_query


def _read_candidates(connection, sql: str) -> tuple[ReviewRow, ...]:
    statements = connection.extract_statements(sql)
    if len(statements) != 1 or statements[0].type.name != "SELECT" or statements[0].named_parameters:
        raise ValueError("Candidate SQL must contain exactly one SELECT without unbound parameters")

    result = connection.execute(sql)
    columns = [column[0].casefold() for column in result.description]
    required = ("row_id", *MOVIE_COLUMNS)
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"Candidate SELECT is missing columns: {', '.join(missing)}")
    if any(columns.count(name) > 1 for name in (*required, "label")):
        raise ValueError("Candidate SELECT returns duplicate input column names")

    row_id_index, *field_indices = [columns.index(name) for name in required]
    label_index = columns.index("label") if "label" in columns else None
    rows = []
    seen = set()
    for record in result.fetchall():
        raw_id = record[row_id_index]
        row_id = "" if raw_id is None else str(raw_id).strip()
        if not row_id or row_id in seen:
            raise ValueError(f"Candidate rows require nonempty unique row_id values, got {row_id!r}")
        fields = {
            name: "" if record[index] is None else str(record[index])
            for name, index in zip(MOVIE_COLUMNS, field_indices, strict=True)
        }
        if not fields["review_content"].strip():
            raise ValueError(f"Candidate row {row_id!r} has blank review_content")
        raw_label = record[label_index] if label_index is not None else None
        label_key = "" if raw_label is None else str(raw_label).strip().casefold()
        label = {"": None, "fresh": "Fresh", "rotten": "Rotten"}.get(label_key)
        if label_key and label is None:
            raise ValueError(f"Candidate row {row_id!r} has an invalid label {raw_label!r}")
        seen.add(row_id)
        rows.append(ReviewRow(row_id, fields, label))
    return tuple(rows)


def _publish(connection, rows: tuple[ReviewRow, ...], predictions: list[dict]) -> list[dict]:
    row_ids = [row.row_id for row in rows]
    if [item["row_id"] for item in predictions] != row_ids:
        raise RuntimeError("BOND predictions must contain each candidate row_id in SELECT order")
    positions = list(range(len(rows)))

    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute("""
            CREATE OR REPLACE TABLE bond_query_input (
                position BIGINT PRIMARY KEY,
                row_id VARCHAR UNIQUE NOT NULL,
                review_content VARCHAR NOT NULL,
                movie_info VARCHAR NOT NULL,
                movie_title VARCHAR NOT NULL,
                genres VARCHAR NOT NULL,
                label VARCHAR
            )
        """)
        connection.execute("""
            INSERT INTO bond_query_input
            SELECT unnest(?::BIGINT[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[]),
                   unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[]),
                   unnest(?::VARCHAR[])
        """, [positions, row_ids, *([row.fields[name] for row in rows] for name in MOVIE_COLUMNS),
              [row.label for row in rows]])

        connection.execute("""
            CREATE OR REPLACE TABLE bond_predictions (
                position BIGINT PRIMARY KEY,
                row_id VARCHAR UNIQUE NOT NULL,
                prediction VARCHAR CHECK (prediction IN ('Fresh', 'Rotten')),
                label VARCHAR,
                text VARCHAR NOT NULL,
                token_ids BIGINT[] NOT NULL
            )
        """)
        connection.execute("""
            INSERT INTO bond_predictions
            SELECT unnest(?::BIGINT[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[]),
                   unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::BIGINT[][])
        """, [positions, row_ids, [item["prediction"] for item in predictions],
              [row.label for row in rows], [item["text"] for item in predictions],
              [list(item["token_ids"]) for item in predictions]])

        connection.execute("""
            CREATE OR REPLACE TABLE bond_matches AS
            SELECT candidate.*, predicted.prediction
              FROM bond_query_input AS candidate
              JOIN bond_predictions AS predicted USING (row_id)
             WHERE predicted.prediction = 'Fresh'
             ORDER BY candidate.position
        """)
        matches = connection.execute("""
            SELECT row_id, review_content, movie_info, movie_title, genres
              FROM bond_matches ORDER BY position
        """).fetchall()
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise

    return [dict(zip(("row_id", *MOVIE_COLUMNS), row, strict=True)) for row in matches]


def run_database_query(connection, processor, tokenizer, *, candidate_sql: str, **query_options) -> dict:
    """Run the candidate SELECT and publish the most recent successful query in three tables.

    Add ORDER BY to the SELECT for reproducible positions. The connection must
    allow replacing bond_query_input, bond_predictions, and bond_matches and
    must not have an open transaction when this function is called.
    """
    started = perf_counter()
    rows = _read_candidates(connection, candidate_sql)
    candidate_seconds = perf_counter() - started

    report = run_query(rows, processor, tokenizer, materialize_matches=False, **query_options)

    output_started = perf_counter()
    report["matches"] = _publish(connection, rows, report["predictions"])
    report["stats"].update(
        matched_rows=len(report["matches"]),
        candidate_select_seconds=candidate_seconds,
        database_output_seconds=perf_counter() - output_started,
        end_to_end_seconds=perf_counter() - started,
    )
    return report
