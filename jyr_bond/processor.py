"""Execute preplanned radix-tree chunks and recycle their physical KV pages."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from time import perf_counter
from typing import Protocol

from .planner import ProcessorPlan, build_plan


@dataclass(frozen=True, slots=True)
class Operation:
    """A new suffix and its complete attention history in physical KV slots."""

    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    write_slots: tuple[int, ...]
    context_slots: tuple[int, ...]
    return_logits: bool


class Backend(Protocol):
    page_size: int
    page_limit: int

    def forward(self, operations: Sequence[Operation]) -> Sequence[object | None]: ...

    def sample_greedy(self, logits: Sequence[object]) -> Sequence[int]: ...

    def synchronize(self) -> None: ...


@dataclass(frozen=True, slots=True)
class GenerationStats:
    prompt_tokens: int
    prefill_tokens: int
    decode_tokens: int
    planned_chunks: int
    executed_chunks: int
    peak_kv_pages: int
    planning_seconds: float | None
    execution_seconds: float

    @property
    def reused_prefill_tokens(self) -> int:
        return self.prompt_tokens - self.prefill_tokens


@dataclass(frozen=True, slots=True)
class GenerationResult:
    token_ids: tuple[tuple[int, ...], ...]
    stats: GenerationStats


class Processor:
    """Offline BOND planning followed by execution on a single backend stream."""

    def __init__(
        self,
        backend: Backend,
        *,
        chunk_capacity: int = 4096,
        min_node_tokens: int = 4,
        share_prefix: bool = True,
    ):
        self.backend = backend
        self.chunk_capacity = chunk_capacity
        self.min_node_tokens = min_node_tokens
        self.share_prefix = share_prefix

    def plan(self, prompts: Sequence[Sequence[int]], *, max_new_tokens: int) -> ProcessorPlan:
        return build_plan(
            prompts,
            max_new_tokens=max_new_tokens,
            min_node_tokens=self.min_node_tokens,
            chunk_capacity=self.chunk_capacity,
            page_size=self.backend.page_size,
            page_limit=self.backend.page_limit,
            share_prefix=self.share_prefix,
        )

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        eos_token_id: int | Iterable[int] | None = None,
    ) -> GenerationResult:
        start = perf_counter()
        plan = self.plan(prompts, max_new_tokens=max_new_tokens)
        planning_seconds = perf_counter() - start
        result = self.execute(plan, eos_token_id=eos_token_id)
        return replace(result, stats=replace(result.stats, planning_seconds=planning_seconds))

    def execute(
        self,
        plan: ProcessorPlan,
        *,
        eos_token_id: int | Iterable[int] | None = None,
    ) -> GenerationResult:
        """Run the plan, retaining logical pages through their final planned reader."""
        if plan.page_size != self.backend.page_size or plan.peak_pages > self.backend.page_limit:
            raise ValueError("The plan's KV page requirements do not fit this backend")
        if isinstance(eos_token_id, int):
            eos_ids = {eos_token_id}
        else:
            eos_ids = set(eos_token_id or ())

        outputs: list[list[int]] = [[] for _ in range(plan.request_count)]
        stopped = [False] * plan.request_count
        prompt_tokens = sum(
            len(node.context_slots) * len(node.request_ids) for node in plan.nodes if node.is_prefill
        )
        pages_to_release: list[list[int]] = [[] for _ in plan.batches]
        for page, last_batch in enumerate(plan.page_last_batch):
            pages_to_release[last_batch].append(page)
        resident_pages: dict[int, int] = {}
        free_pages = list(range(plan.peak_pages))
        page_size = plan.page_size

        def physical_slot(logical_slot: int) -> int:
            logical_page, offset = divmod(logical_slot, page_size)
            return resident_pages[logical_page] * page_size + offset

        prefill_tokens = decode_tokens = executed_chunks = peak_pages = 0
        self.backend.synchronize()
        started_at = perf_counter()
        for batch_index, batch in enumerate(plan.batches):
            operations = []
            logits_requests = []
            for node_id in batch:
                node = plan.nodes[node_id]
                if node.is_prefill:
                    tokens = node.token_ids
                    prefill_tokens += len(tokens)
                else:
                    request = node.request_ids[0]
                    if stopped[request]:
                        continue
                    tokens = (outputs[request][-1],)
                    decode_tokens += 1

                # Read inherited slots before allocating the current suffix. This
                # also detects a plan that tries to read a page before it exists.
                inherited = node.context_slots[:-len(tokens)]
                context_slots = tuple(physical_slot(slot) for slot in inherited)
                for slot in node.write_slots:
                    page = slot // page_size
                    if page not in resident_pages:
                        resident_pages[page] = heappop(free_pages)
                write_slots = tuple(physical_slot(slot) for slot in node.write_slots)
                operations.append(Operation(
                    tokens, node.positions, write_slots, context_slots + write_slots, bool(node.request_ids)
                ))
                if node.request_ids:
                    logits_requests.append(node.request_ids)

            peak_pages = max(peak_pages, len(resident_pages))
            if operations:
                logits = []
                for operation, result in zip(operations, self.backend.forward(operations), strict=True):
                    if operation.return_logits:
                        if result is None:
                            raise RuntimeError("The backend did not return logits for a terminal operation")
                        logits.append(result)
                if logits:
                    for requests, token in zip(logits_requests, self.backend.sample_greedy(logits), strict=True):
                        for request in requests:
                            outputs[request].append(token)
                            stopped[request] = token in eos_ids
                executed_chunks += 1

            # Future forward calls use the same stream, so recycled physical
            # pages cannot be overwritten ahead of this batch's GPU reads.
            for logical_page in pages_to_release[batch_index]:
                if logical_page in resident_pages:
                    heappush(free_pages, resident_pages.pop(logical_page))

        self.backend.synchronize()
        execution_seconds = perf_counter() - started_at
        if any(len(output) != plan.max_new_tokens and not stopped[index] for index, output in enumerate(outputs)):
            raise RuntimeError("The plan did not finish generating for every request")
        return GenerationResult(
            token_ids=tuple(tuple(output) for output in outputs),
            stats=GenerationStats(
                prompt_tokens=prompt_tokens,
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
                planned_chunks=len(plan.batches),
                executed_chunks=executed_chunks,
                peak_kv_pages=peak_pages,
                planning_seconds=None,
                execution_seconds=execution_seconds,
            ),
        )
