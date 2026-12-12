"""Run the DuckDB → BOND → DuckDB example and check each stage."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import duckdb


EXPECTED_CANDIDATES = ("r01", "r02", "r03", "r05", "r06", "r07", "r08", "r10", "r11", "r12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3 checkpoint")
    parser.add_argument("--work-dir", type=Path, help="Directory where the demo writes its database and reports")
    parser.add_argument("--attention-backend", choices=("auto", "flash", "sdpa"), default="flash")
    args = parser.parse_args()

    example = Path(__file__).resolve().parent
    project = example.parents[1]
    work = args.work_dir.expanduser().resolve() if args.work_dir else Path(mkdtemp(prefix="jyr_bond_duckdb_"))
    work.mkdir(parents=True, exist_ok=True)
    database = work / "movies.duckdb"
    report_paths = {schedule: work / f"{schedule}.json" for schedule in ("serial", "overlap")}
    for path in (database, *report_paths.values()):
        if path.exists():
            parser.error(f"demo output already exists: {path}; use a fresh work directory")

    with duckdb.connect(str(database)) as connection:
        connection.execute((example / "setup.sql").read_text(encoding="utf-8"))
        source_count = connection.execute("SELECT count(*) FROM critic_reviews").fetchone()[0]
    assert source_count == 12
    print(f"Input rows: {source_count}\nArtifacts: {work}", flush=True)

    reports = []
    for schedule, output in report_paths.items():
        subprocess.run([
            sys.executable, "-m", "jyr_bond.query",
            "--database", str(database), "--candidate-sql", str(example / "candidates.sql"),
            "--model", str(args.model.expanduser().resolve()), "--layout", "ptree", "--partition-size", "3",
            "--schedule", schedule, "--max-new-tokens", "6", "--page-limit", "64",
            "--attention-backend", args.attention_backend, "--output", str(output),
        ], cwd=project, check=True)
        report = json.loads(output.read_text(encoding="utf-8"))
        reports.append(report)

        with duckdb.connect(str(database), read_only=True) as connection:
            candidates = connection.execute('SELECT row_id FROM bond_query_input ORDER BY "position"').fetchall()
            predictions = connection.execute(
                'SELECT row_id, prediction, label, text, token_ids FROM bond_predictions ORDER BY "position"'
            ).fetchall()
            matches = connection.execute('SELECT row_id FROM bond_matches ORDER BY "position"').fetchall()

        assert tuple(row[0] for row in candidates) == EXPECTED_CANDIDATES
        assert predictions == [
            (row["row_id"], row["prediction"], row["label"], row["text"], row["token_ids"])
            for row in report["predictions"]
        ]
        assert tuple(row[0] for row in predictions) == EXPECTED_CANDIDATES
        assert matches == [(row[0],) for row in predictions if row[1] == "Fresh"]
        assert matches == [(row["row_id"],) for row in report["matches"]]
        assert report["stats"]["partitions"] >= 2
        print(f"{schedule}: {len(candidates)} candidates, {len(predictions)} predictions, {len(matches)} matches")

    assert reports[0]["predictions"] == reports[1]["predictions"]
    assert reports[0]["matches"] == reports[1]["matches"]
    print("\nrow_id  label   prediction")
    for item in reports[-1]["predictions"]:
        print(f'{item["row_id"]:6}  {item["label"]:6}  {item["prediction"] or "NULL"}')
    print("\nFresh rows:", ", ".join(item["row_id"] for item in reports[-1]["matches"]))
    print("PASS: SQL input, prediction writeback, SQL filter and serial/overlap consistency")


if __name__ == "__main__":
    main()
