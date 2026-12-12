"""Run one GPU consumer with bounded CPU preparation of its next partition."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from .planner import ProcessorPlan
from .processor import GenerationResult, Processor

if TYPE_CHECKING:
    from .organizer import Partition


@dataclass(frozen=True, slots=True)
class PartitionRun:
    """Host timestamps in seconds relative to the beginning of the pipeline."""

    partition: Partition
    result: GenerationResult
    prepare_started: float
    prepare_finished: float
    execute_started: float
    execute_finished: float


@dataclass(frozen=True, slots=True)
class PipelineResult:
    partitions: tuple[PartitionRun, ...]
    wall_seconds: float
    prepare_seconds: float
    execute_seconds: float
    overlap_seconds: float
    wait_seconds: float


@dataclass(frozen=True, slots=True)
class _Prepared:
    partition: Partition
    plan: ProcessorPlan
    started: float
    finished: float


def run_partitions(
    processor: Processor,
    partitions: Iterable[Partition],
    tokenize_partition: Callable[[Partition], Sequence[Sequence[int]]],
    *,
    max_new_tokens: int,
    eos_token_id: int | Iterable[int] | None = None,
    overlap: bool = True,
) -> PipelineResult:
    """Prepare N+1 on the CPU while the caller executes N on the GPU.

    Preparation includes prompt formatting, tokenization and CPU planning.
    Overlap measures the intersection with the host execute window, which
    includes CUDA calls, host-side processing and synchronization. Wait time
    measures future retrieval in overlap mode, including the initial plan.
    """
    started = perf_counter()
    if eos_token_id is not None and not isinstance(eos_token_id, int):
        eos_token_id = tuple(eos_token_id)

    def prepare(partition: Partition) -> _Prepared:
        begin = perf_counter() - started
        prompts = tokenize_partition(partition)
        if len(prompts) != len(partition.row_indices):
            raise ValueError("Tokenization must produce one prompt per partition row")
        plan = processor.plan(prompts, max_new_tokens=max_new_tokens)
        return _Prepared(partition, plan, begin, perf_counter() - started)

    def execute(prepared: _Prepared) -> PartitionRun:
        begin = perf_counter() - started
        result = processor.execute(prepared.plan, eos_token_id=eos_token_id)
        return PartitionRun(prepared.partition, result, prepared.started, prepared.finished,
                            begin, perf_counter() - started)

    runs: list[PartitionRun] = []
    wait_seconds = 0.0
    if overlap:
        remaining = iter(partitions)
        first = next(remaining, None)
        if first is not None:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="bond-prepare") as producer:
                future = producer.submit(prepare, first)
                for next_partition in remaining:
                    waiting = perf_counter()
                    current = future.result()
                    wait_seconds += perf_counter() - waiting
                    future = producer.submit(prepare, next_partition)
                    runs.append(execute(current))
                waiting = perf_counter()
                current = future.result()
                wait_seconds += perf_counter() - waiting
                runs.append(execute(current))
    else:
        runs = [execute(prepare(partition)) for partition in partitions]

    return PipelineResult(
        partitions=tuple(runs),
        wall_seconds=perf_counter() - started,
        prepare_seconds=sum(run.prepare_finished - run.prepare_started for run in runs),
        execute_seconds=sum(run.execute_finished - run.execute_started for run in runs),
        overlap_seconds=sum(
            max(0.0, min(current.execute_finished, subsequent.prepare_finished)
                - max(current.execute_started, subsequent.prepare_started))
            for current, subsequent in zip(runs, runs[1:])
        ),
        wait_seconds=wait_seconds,
    )
