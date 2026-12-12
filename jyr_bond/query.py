"""Run an ordered Movies sentiment filter through the single-GPU BOND pipeline."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from time import perf_counter

from .movies import MOVIE_COLUMNS, MOVIE_INSTRUCTION, ReviewRow, load_reviews
from .organizer import Partition, organize, render_field
from .planner import CapacityError
from .processor import Processor
from .scheduler import run_partitions


def run_query(
    rows: Sequence[ReviewRow],
    processor: Processor,
    tokenizer,
    *,
    layout: str = "ptree",
    partition_size: int = 512,
    overlap: bool = True,
    max_new_tokens: int = 8,
    eos_token_id: int | Sequence[int] | None = None,
    materialize_matches: bool = True,
) -> dict:
    """Return row-aligned predictions, the filter result, and stage timings."""
    started = perf_counter()
    partitions = organize(
        [row.fields for row in rows],
        MOVIE_COLUMNS,
        strategy=layout,
        partition_size=partition_size,
        token_length=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
    )
    organization_seconds = perf_counter() - started

    def tokenize_partition(partition: Partition):
        conversations = []
        for index in partition.row_indices:
            fields = rows[index].fields
            details = "".join(render_field(column, fields[column]) for column in partition.column_order)
            conversations.append([{"role": "user", "content": f"{MOVIE_INSTRUCTION}\n\n{details}"}])
        return tokenizer.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )

    pipeline = run_partitions(
        processor, partitions, tokenize_partition, max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id, overlap=overlap,
    )
    output_started = perf_counter()
    predictions: list[dict | None] = [None] * len(rows)
    trace = []
    for run in pipeline.partitions:
        partition = run.partition
        texts = tokenizer.batch_decode(run.result.token_ids, skip_special_tokens=True)
        for index, text, tokens in zip(partition.row_indices, texts, run.result.token_ids, strict=True):
            if predictions[index] is not None:
                raise RuntimeError(f"Received more than one result for row {rows[index].row_id}")
            prediction = {"fresh": "Fresh", "rotten": "Rotten"}.get(text.strip().rstrip(".!?").strip().casefold())
            predictions[index] = {
                "row_id": rows[index].row_id, "prediction": prediction,
                "label": rows[index].label, "text": text, "token_ids": tokens,
            }
        stats = run.result.stats
        trace.append({
            "row_indices": partition.row_indices, "column_order": partition.column_order,
            "prepare_started": run.prepare_started, "prepare_finished": run.prepare_finished,
            "execute_started": run.execute_started, "execute_finished": run.execute_finished,
            "prompt_tokens": stats.prompt_tokens, "prefill_tokens": stats.prefill_tokens,
            "decode_tokens": stats.decode_tokens, "gpu_chunks": stats.executed_chunks,
            "peak_kv_pages": stats.peak_kv_pages,
        })
    ordered = [prediction for prediction in predictions if prediction is not None]
    if len(ordered) != len(rows):
        raise RuntimeError("The pipeline did not return a result for every input row")
    matches = [
        {"row_id": row.row_id, **row.fields}
        for row, prediction in zip(rows, ordered, strict=True) if prediction["prediction"] == "Fresh"
    ] if materialize_matches else []
    labeled = sum(item["label"] is not None for item in ordered)
    correct = sum(item["label"] is not None and item["label"] == item["prediction"] for item in ordered)
    prompt_tokens = sum(item["prompt_tokens"] for item in trace)
    prefill_tokens = sum(item["prefill_tokens"] for item in trace)
    stats = {
        "input_rows": len(rows), "output_rows": len(ordered), "matched_rows": len(matches),
        "labeled_rows": labeled, "correct_labels": correct, "accuracy": correct / labeled if labeled else None,
        "invalid_outputs": sum(item["prediction"] is None for item in ordered),
        "partitions": len(trace), "prompt_tokens": prompt_tokens, "prefill_tokens": prefill_tokens,
        "reused_prefill_tokens": prompt_tokens - prefill_tokens,
        "organization_seconds": organization_seconds, "pipeline_seconds": pipeline.wall_seconds,
        "prepare_seconds": pipeline.prepare_seconds, "execute_seconds": pipeline.execute_seconds,
        "overlap_seconds": pipeline.overlap_seconds, "wait_seconds": pipeline.wait_seconds,
        "output_seconds": perf_counter() - output_started,
        "query_seconds": perf_counter() - started,
    }
    return {"stats": stats, "partitions": trace, "predictions": ordered, "matches": matches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3 checkpoint")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reviews", type=Path, help="Critic reviews CSV or prejoined Movies CSV")
    inputs.add_argument("--database", type=Path, help="DuckDB file for candidate rows and results")
    parser.add_argument("--movies", type=Path, help="Movie metadata CSV if the input is an unjoined reviews CSV")
    parser.add_argument("--candidate-sql", type=Path, help="File containing a candidate SELECT for --database")
    parser.add_argument("--limit", type=int, help="Size of a deterministic CSV sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", choices=("native", "columns", "ptree"), default="ptree")
    parser.add_argument("--partition-size", type=int, default=512)
    parser.add_argument("--schedule", choices=("serial", "overlap"), default="overlap")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--chunk-capacity", type=int, default=4096)
    parser.add_argument("--min-node-tokens", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--page-limit", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--attention-backend", choices=("auto", "flash", "sdpa"), default="auto")
    parser.add_argument("--output", type=Path, help="Write the report to this JSON file instead of stdout")
    args = parser.parse_args()
    if args.database is not None:
        if args.candidate_sql is None:
            parser.error("--database requires --candidate-sql")
        if args.movies is not None or args.limit is not None or args.seed != 0:
            parser.error("select, join, or sample database input in the candidate SQL")
        try:
            import duckdb
        except ImportError:
            parser.error("install DuckDB support with pip install -e '.[database]'")
        from .database import run_database_query
    elif args.candidate_sql is not None:
        parser.error("--candidate-sql requires --database")
    for source in (args.reviews, args.movies, args.database, args.candidate_sql):
        if source is not None and args.output is not None and args.output.resolve() == source.resolve():
            parser.error("the report path must differ from the input and database paths")

    from transformers import AutoTokenizer, GenerationConfig

    from .cuda_backend import Qwen3Backend

    model_path = args.model.expanduser()
    if not model_path.is_dir():
        parser.error(f"checkpoint directory does not exist: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    try:
        eos_token_id = GenerationConfig.from_pretrained(model_path, local_files_only=True).eos_token_id
    except OSError:
        eos_token_id = tokenizer.eos_token_id
    backend = Qwen3Backend(
        model_path, page_size=args.page_size, page_limit=args.page_limit,
        gpu_memory_utilization=args.gpu_memory_utilization, attention_backend=args.attention_backend,
    )
    processor = Processor(backend, chunk_capacity=args.chunk_capacity, min_node_tokens=args.min_node_tokens)
    query_options = dict(
        layout=args.layout, partition_size=args.partition_size, overlap=args.schedule == "overlap",
        max_new_tokens=args.max_new_tokens, eos_token_id=eos_token_id,
    )
    load_started = perf_counter()
    try:
        if args.database is not None:
            candidate_sql = args.candidate_sql.read_text(encoding="utf-8")
            try:
                with duckdb.connect(str(args.database)) as connection:
                    report = run_database_query(connection, processor, tokenizer, candidate_sql=candidate_sql, **query_options)
            except duckdb.Error as error:
                raise ValueError(str(error)) from error
        else:
            rows = load_reviews(args.reviews, args.movies, limit=args.limit, seed=args.seed)
            data_load_seconds = perf_counter() - load_started
            report = run_query(rows, processor, tokenizer, **query_options)
            report["stats"]["data_load_seconds"] = data_load_seconds
            report["stats"]["end_to_end_seconds"] = perf_counter() - load_started
    except CapacityError as error:
        parser.error(f"{error}. Reduce --partition-size or --max-new-tokens.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report["config"] = {
        **{name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "attention_backend": backend.attention_backend, "effective_page_limit": backend.page_limit,
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is None:
        print(serialized)
    else:
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
