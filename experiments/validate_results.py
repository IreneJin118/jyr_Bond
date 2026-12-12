"""Validate the completeness and correctness of a finished BOND benchmark."""

from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .run_benchmark import CASES, digest


MEDIAN_METRICS = (
    "end_to_end_seconds", "candidate_select_seconds", "organization_seconds", "prepare_seconds",
    "execute_seconds", "overlap_seconds", "wait_seconds", "database_output_seconds", "prefill_tokens",
    "prompt_tokens", "decode_tokens", "peak_kv_pages", "accuracy", "macro_f1", "invalid_outputs",
    "matched_rows", "baseline_agreement", "allocated_gpu_mib",
)


def _require(condition, source, message):
    if not condition:
        raise ValueError(f"{source}: {message}")


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _input_rows(data, count):
    labels = {"fresh": "Fresh", "rotten": "Rotten", "": None}
    rows = [(row["row_id"].strip(), labels[row["review_type"].strip().casefold()])
            for row in _read_csv(data)[:count]]
    _require(len(rows) == count, data, f"expected at least {count} input rows")
    _require(all(key for key, _ in rows) and len({key for key, _ in rows}) == count,
             data, "candidate row IDs must be nonempty and unique")
    return rows


def _check_run(path, row, expected):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    stats = raw["stats"]
    _require({key: "" if value is None else str(value) for key, value in stats.items()} == row,
             path.name, "stats disagree with runs.csv")

    predictions = raw["predictions"]
    observed = [(item["row_id"], item["label"]) for item in predictions]
    _require(observed == expected and stats["input_rows"] == stats["output_rows"] == len(expected),
             path.name, "predictions do not cover the expected row IDs and labels in input order")
    _require(all(item["prediction"] in (None, "Fresh", "Rotten") for item in predictions),
             path.name, "invalid labels must be represented by null")
    _require(all(isinstance(item["token_ids"], list) and
                 all(type(token) is int and token >= 0 for token in item["token_ids"]) for item in predictions),
             path.name, "prediction token IDs must be lists of nonnegative integers")
    invalid = sum(item["prediction"] is None for item in predictions)
    matched = [item["row_id"] for item in predictions if item["prediction"] == "Fresh"]
    _require(invalid == stats["invalid_outputs"], path.name, "invalid prediction count is inconsistent")
    _require(raw["matched_row_ids"] == matched and stats["matched_rows"] == len(matched),
             path.name, "matched row IDs disagree with the Fresh predictions")

    partitions = raw["partitions"]
    indices = [index for partition in partitions for index in partition["row_indices"]]
    _require(stats["partitions"] == len(partitions) and all(partition["row_indices"] for partition in partitions)
             and all(type(index) is int for index in indices) and sorted(indices) == list(range(len(expected))),
             path.name, "partitions must cover each input row index exactly once")
    independent = not CASES[stats["case"]][1]
    for part in partitions:
        prompt, prefill = part["prompt_tokens"], part["prefill_tokens"]
        _require(type(prompt) is int and type(prefill) is int and 0 <= prefill <= prompt,
                 path.name, "partition prefill token count must be between zero and prompt token count")
        _require(not independent or prefill == prompt, path.name,
                 "independent cases must prefill every prompt token")
    prompt = sum(part["prompt_tokens"] for part in partitions)
    prefill = sum(part["prefill_tokens"] for part in partitions)
    _require((stats["prompt_tokens"], stats["prefill_tokens"], stats["reused_prefill_tokens"])
             == (prompt, prefill, prompt - prefill), path.name, "prefill totals disagree with the partitions")
    _require(all(isfinite(value) and value >= 0 for name, value in stats.items() if name.endswith("_seconds"))
             and stats["end_to_end_seconds"] > 0, path.name, "timings must be finite and nonnegative")
    return stats, (predictions, matched, prefill)


def _check_summaries(summaries, groups, repeats):
    keys = [(int(row["size"]), row["case"]) for row in summaries]
    _require(Counter(keys) == Counter(groups.keys()), "summary.csv", "expected one summary per size and case")
    for key, summary in zip(keys, summaries, strict=True):
        timings = [run["end_to_end_seconds"] for run in groups[key]]
        elapsed = median(timings)
        baseline = median(run["end_to_end_seconds"] for run in groups[(key[0], "A_baseline")])
        expected = {"repeats": repeats, "min_seconds": min(timings), "max_seconds": max(timings),
                    "speedup_vs_baseline": baseline / elapsed, "median_rows_per_second": key[0] / elapsed}
        for metric in MEDIAN_METRICS:
            values = [run[metric] for run in groups[key] if run[metric] is not None]
            expected[metric] = median(values) if values else None
        for metric, value in expected.items():
            matches = summary[metric] == "" if value is None else (
                summary[metric] != "" and isclose(float(summary[metric]), value, rel_tol=1e-12, abs_tol=1e-12))
            _require(matches, "summary.csv", f"{key} has inconsistent {metric}")


def validate_results(output: Path, data: Path, sizes: Sequence[int], repeats: int) -> dict:
    """Check CSVs and raw prediction files, returning counts for the reproduction log."""
    _require(bool(sizes) and min(sizes) > 0 and len(set(sizes)) == len(sizes) and repeats > 0,
             "validation", "sizes must be distinct positive values and repeats must be positive")
    try:
        with (output / "environment.json").open(encoding="utf-8") as stream:
            environment = json.load(stream)
        _require(environment["data_sha256"] == digest(data), "environment.json", "input CSV checksum does not match")
        inputs = _input_rows(data, max(sizes))
        runs = _read_csv(output / "runs.csv")
        summaries = _read_csv(output / "summary.csv")
        expected = {(size, case, repeat) for size in sizes for case in CASES for repeat in range(1, repeats + 1)}
        keys = [(int(row["size"]), row["case"], int(row["repetition"])) for row in runs]
        _require(Counter(keys) == Counter(expected), "runs.csv", "expected exactly one run per size, case, and repetition")
        names = {f"{size}_{case}_{repeat}.json.gz" for size, case, repeat in expected}
        _require({path.name for path in (output / "raw").glob("*.json.gz")} == names,
                 "raw/", "raw report files do not match the expected runs")
        groups = defaultdict(list)
        paired = {}
        invalid = 0
        for (size, case, repeat), row in zip(keys, runs, strict=True):
            path = output / "raw" / f"{size}_{case}_{repeat}.json.gz"
            try:
                stats, result = _check_run(path, row, inputs[:size])
            except (OSError, EOFError, KeyError, TypeError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}: malformed raw report: {error}") from error
            groups[size, case].append(stats)
            invalid += stats["invalid_outputs"]
            if case in {"D_combined", "E_overlap"}:
                paired[size, repeat, case] = result
        for size in sizes:
            for repeat in range(1, repeats + 1):
                _require(paired[size, repeat, "D_combined"] == paired[size, repeat, "E_overlap"],
                         "D/E comparison", f"size {size}, repetition {repeat}: predictions, matched IDs, or prefill differ")
        _check_summaries(summaries, groups, repeats)
    except (OSError, KeyError, TypeError) as error:
        raise ValueError(f"Could not validate benchmark data: {error}") from error
    return {"checked_runs": len(runs), "summary_groups": len(groups),
            "d_e_pairs": len(sizes) * repeats, "invalid_outputs": invalid}
