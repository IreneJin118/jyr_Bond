"""Measure local single-GPU BOND ablations through the DuckDB query entry point."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
from random import Random
from statistics import median


# Each tuple contains Organizer layout, Processor reuse, and CPU preparation overlap.
CASES = {
    "A_baseline": ("native", False, False), "B_ptree": ("ptree", False, False),
    "C_processor": ("native", True, False), "D_combined": ("ptree", True, False),
    "E_overlap": ("ptree", True, True), "F_columns": ("columns", True, False),
}

CANDIDATES = """
SELECT row_id, review_content, movie_info, movie_title, genres, review_type AS label
FROM movie_reviews
WHERE source_position <= {size}
ORDER BY source_position
"""


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def macro_f1(predictions):
    labeled = [item for item in predictions if item["label"] is not None]
    if not labeled:
        return None
    scores = []
    for label in ("Fresh", "Rotten"):
        actual = sum(row["label"] == label for row in labeled)
        predicted = sum(row["prediction"] == label for row in labeled)
        correct = sum(row["prediction"] == row["label"] == label for row in labeled)
        scores.append(2 * correct / (actual + predicted) if actual + predicted else 0.0)
    return sum(scores) / len(scores)


def summarize(rows):
    summary = []
    metrics = (
        "end_to_end_seconds", "candidate_select_seconds", "organization_seconds", "prepare_seconds",
        "execute_seconds", "overlap_seconds", "wait_seconds", "database_output_seconds",
        "prefill_tokens", "prompt_tokens", "decode_tokens", "peak_kv_pages", "accuracy", "macro_f1",
        "invalid_outputs", "matched_rows", "baseline_agreement", "allocated_gpu_mib",
    )
    for size in sorted({row["size"] for row in rows}):
        baseline = median(row["end_to_end_seconds"] for row in rows if row["size"] == size and row["case"] == "A_baseline")
        for case in CASES:
            group = [row for row in rows if row["size"] == size and row["case"] == case]
            if not group:
                continue
            entry = {"size": size, "case": case, "repeats": len(group)}
            for metric in metrics:
                values = [row[metric] for row in group if row[metric] is not None]
                entry[metric] = median(values) if values else None
            times = [row["end_to_end_seconds"] for row in group]
            entry.update(min_seconds=min(times), max_seconds=max(times), speedup_vs_baseline=baseline / median(times),
                         median_rows_per_second=size / median(times))
            summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", help="Public checkpoint name to use in the plots and metadata")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--partition-size", type=int, default=256)
    parser.add_argument("--chunk-capacity", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--warmup-rows", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.cases)) != len(args.cases):
        parser.error("sizes and cases must be unique")
    if min(*args.sizes, args.repeats, args.partition_size, args.chunk_capacity, args.max_new_tokens, args.warmup_rows) <= 0:
        parser.error("sizes, repeats, and budgets must be positive")
    if "A_baseline" not in args.cases:
        parser.error("include A_baseline to calculate paired work and accuracy comparisons")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import duckdb
    import flash_attn
    import torch
    import transformers
    from transformers import AutoTokenizer, GenerationConfig

    from jyr_bond.cuda_backend import Qwen3Backend
    from jyr_bond.database import run_database_query
    from jyr_bond.processor import Processor

    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "raw"
    raw.mkdir()
    model = args.model.expanduser().resolve()
    data = args.data.expanduser().resolve()
    output = args.output
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    eos = GenerationConfig.from_pretrained(model, local_files_only=True).eos_token_id
    print(f"Loading {model.name} on {torch.cuda.get_device_name()}", flush=True)
    backend = Qwen3Backend(model, attention_backend="flash")
    processors = {share: Processor(backend, chunk_capacity=args.chunk_capacity, share_prefix=share) for share in (False, True)}
    properties = torch.cuda.get_device_properties(0)
    driver = Path("/proc/driver/nvidia/version")
    cpu = Path("/proc/cpuinfo")
    cpu_name = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines() if line.startswith("model name")), "unknown") if cpu.exists() else "unknown"
    env = {
        "model": args.model_name or model.name, "checkpoint_path": str(model), "model_config_sha256": digest(model / "config.json"),
        "checkpoint_files": {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                             for path in sorted(model.glob("*.safetensors"))},
        "source_sha256": {str(path): digest(path) for path in sorted(Path("jyr_bond").rglob("*.py"))},
        "gpu": properties.name, "device": properties.name, "gpu_memory_bytes": properties.total_memory,
        "gpu_count_used": 1, "cpu": cpu_name, "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__, "flash_attention": flash_attn.__version__,
        "duckdb": duckdb.__version__, "cuda": torch.version.cuda,
        "nvidia_driver": driver.read_text().splitlines()[0] if driver.exists() else None,
        "page_size": backend.page_size, "page_limit": backend.page_limit, "duckdb_threads": 2,
        "tokenizers_parallelism": False, "data": str(data), "data_sha256": digest(data),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "cases": {case: {"layout": CASES[case][0], "reuse": CASES[case][1], "overlap": CASES[case][2]} for case in args.cases},
    }
    (output / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    (output / "candidate_query.sql").write_text(CANDIDATES.strip() + "\n", encoding="utf-8")

    def measure(connection, case, size):
        layout, share, overlap = CASES[case]
        torch.cuda.reset_peak_memory_stats()
        report = run_database_query(connection, processors[share], tokenizer, candidate_sql=CANDIDATES.format(size=size),
                                    layout=layout, partition_size=args.partition_size, overlap=overlap,
                                    max_new_tokens=args.max_new_tokens, eos_token_id=eos)
        if report["stats"]["input_rows"] != size or report["stats"]["output_rows"] != size:
            raise RuntimeError("Candidate or output row coverage changed")
        return report

    rng = Random(args.seed)
    rows = []
    with duckdb.connect(config={"threads": "2"}) as connection:
        connection.execute("SET preserve_insertion_order = true")
        connection.execute("""
            CREATE TABLE movie_reviews AS
            SELECT row_number() OVER () AS source_position, *
            FROM read_csv(?, header=true, all_varchar=true, parallel=false)
        """, [str(data)])
        if connection.execute("SELECT count(*) FROM movie_reviews").fetchone()[0] < max(args.sizes):
            raise ValueError("dataset has fewer rows than the largest benchmark size")
        for case in args.cases:
            measure(connection, case, min(args.warmup_rows, min(args.sizes)))
        for size in args.sizes:
            reference = None
            for repeat in range(1, args.repeats + 1):
                order = rng.sample(args.cases, len(args.cases))
                if reference is None:
                    order.remove("A_baseline")
                    order.insert(0, "A_baseline")
                for order_index, case in enumerate(order, 1):
                    result = measure(connection, case, size)
                    predictions = [(row["row_id"], row["prediction"]) for row in result["predictions"]]
                    if reference is None:
                        reference = predictions
                    if [row[0] for row in predictions] != [row[0] for row in reference]:
                        raise RuntimeError("Benchmark groups received different rows or order")
                    entry = {"size": size, "repetition": repeat, "order_in_repetition": order_index, "case": case,
                             **result["stats"], "macro_f1": macro_f1(result["predictions"]),
                             "baseline_agreement": sum(a == b for a, b in zip(predictions, reference, strict=True)) / size,
                             "decode_tokens": sum(p["decode_tokens"] for p in result["partitions"]),
                             "peak_kv_pages": max(p["peak_kv_pages"] for p in result["partitions"]),
                             "allocated_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}
                    result["stats"] = entry
                    result["matched_row_ids"] = [row["row_id"] for row in result.pop("matches")]
                    with gzip.open(raw / f"{size}_{case}_{repeat}.json.gz", "wt", encoding="utf-8") as stream:
                        json.dump(result, stream, ensure_ascii=False)
                    rows.append(entry)
                    save_csv(output / "runs.csv", rows)
                    save_csv(output / "summary.csv", summarize(rows))
                    accuracy = "n/a" if entry["accuracy"] is None else f'{entry["accuracy"]:.3f}'
                    print(f'{size:4d} repeat={repeat} {case:13s} {entry["end_to_end_seconds"]:7.3f}s '
                          f'prefill={entry["prefill_tokens"]} accuracy={accuracy}', flush=True)


if __name__ == "__main__":
    main()
