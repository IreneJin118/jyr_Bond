"""Build and pack BOND's prefill and decode dependency tree on the CPU."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index


class CapacityError(ValueError):
    """The batch cannot run within the configured number of KV pages."""


@dataclass(frozen=True, slots=True)
class PlanNode:
    node_id: int
    parent_id: int | None
    token_ids: tuple[int, ...]
    request_ids: tuple[int, ...]
    decode_step: int | None
    positions: tuple[int, ...]
    write_slots: tuple[int, ...]
    context_slots: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return len(self.write_slots)

    @property
    def is_prefill(self) -> bool:
        return self.decode_step is None


@dataclass(frozen=True, slots=True)
class ProcessorPlan:
    nodes: tuple[PlanNode, ...]
    batches: tuple[tuple[int, ...], ...]
    page_size: int
    request_count: int
    chunk_capacity: int
    page_limit: int
    max_new_tokens: int
    page_last_batch: tuple[int, ...]
    peak_pages: int


@dataclass(slots=True)
class _RadixNode:
    tokens: tuple[int, ...]
    request_ids: list[int] = field(default_factory=list)
    children: dict[int, "_RadixNode"] = field(default_factory=dict)


def _insert(root: _RadixNode, tokens: tuple[int, ...], request_id: int) -> None:
    node = root
    while tokens:
        first = tokens[0]
        child = node.children.get(first)
        if child is None:
            node.children[first] = _RadixNode(tokens, [request_id])
            return

        common = 0
        for incoming, existing in zip(tokens, child.tokens):
            if incoming != existing:
                break
            common += 1

        if common < len(child.tokens):
            branch = _RadixNode(child.tokens[:common])
            child.tokens = child.tokens[common:]
            branch.children[child.tokens[0]] = child
            node.children[first] = branch
            child = branch
        tokens = tokens[common:]
        node = child

    node.request_ids.append(request_id)


class _TreeBuilder:
    def __init__(self, page_size: int, chunk_capacity: int, max_new_tokens: int):
        self.page_size = page_size
        self.chunk_capacity = chunk_capacity
        self.max_new_tokens = max_new_tokens
        self.page_count = 0
        self.nodes: list[PlanNode] = []

    def _reserve_slots(self, count: int) -> range:
        first = self.page_count * self.page_size
        self.page_count += (count + self.page_size - 1) // self.page_size
        return range(first, first + count)

    def _add_node(
        self,
        parent: PlanNode | None,
        tokens: tuple[int, ...],
        requests: tuple[int, ...],
        step: int | None,
        writes: tuple[int, ...],
    ) -> PlanNode:
        prefix = parent.context_slots if parent is not None else ()
        node = PlanNode(
            node_id=len(self.nodes),
            parent_id=parent.node_id if parent is not None else None,
            token_ids=tokens,
            request_ids=requests,
            decode_step=step,
            positions=tuple(range(len(prefix), len(prefix) + len(writes))),
            write_slots=writes,
            context_slots=prefix + writes,
        )
        self.nodes.append(node)
        return node

    def add_edge(
        self,
        tokens: tuple[int, ...],
        parent: PlanNode | None,
        requests: tuple[int, ...],
        exclusive_leaf: bool,
    ) -> PlanNode:
        slots = self._reserve_slots(len(tokens))
        for start in range(0, len(tokens), self.chunk_capacity):
            end = min(start + self.chunk_capacity, len(tokens))
            parent = self._add_node(
                parent,
                tokens[start:end],
                requests if end == len(tokens) else (),
                None,
                tuple(slots[start:end]),
            )
        assert parent is not None

        for request_id in requests:
            previous = parent
            next_slot = parent.write_slots[-1] + 1 if exclusive_leaf else 0
            # The terminal prefill already gives the first output token. Each
            # step forwards the last sampled token to produce the next one.
            for step in range(1, self.max_new_tokens):
                if next_slot % self.page_size == 0:
                    next_slot = self._reserve_slots(1).start
                previous = self._add_node(previous, (), (request_id,), step, (next_slot,))
                next_slot += 1
        return parent


def _build_tree(
    prompts: Sequence[Sequence[int]],
    min_node_tokens: int,
    page_size: int,
    chunk_capacity: int,
    max_new_tokens: int,
    share_prefix: bool,
) -> _TreeBuilder:
    root = _RadixNode(())
    builder = _TreeBuilder(page_size, chunk_capacity, max_new_tokens)
    for request_id, prompt in enumerate(prompts):
        tokens = tuple(index(token) for token in prompt)
        if not tokens or min(tokens) < 0:
            raise ValueError(f"prompt {request_id} must have at least one nonnegative token ID")
        if share_prefix:
            _insert(root, tokens, request_id)
        else:
            builder.add_edge(tokens, None, (request_id,), exclusive_leaf=True)

    pending = [(node, (), None) for node in reversed(root.children.values())]
    while pending:
        node, carried, parent = pending.pop()
        edge = carried + node.tokens
        requests = tuple(node.request_ids)
        # Avoid pinning a whole page for a short shared fragment. A terminal
        # at this position still needs a prefill output for its own requests.
        if node.children and len(edge) < min_node_tokens:
            if requests:
                builder.add_edge(edge, parent, requests, exclusive_leaf=len(requests) == 1)
            carried = edge
        else:
            parent = builder.add_edge(
                edge, parent, requests, exclusive_leaf=not node.children and len(requests) == 1
            )
            carried = ()
        pending.extend((child, carried, parent) for child in reversed(node.children.values()))
    return builder


def _pack(
    nodes: list[PlanNode], page_count: int, page_size: int, chunk_capacity: int, page_limit: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int]:
    """First-Fit with strict dependencies and projected live page intervals."""
    page_uses = [tuple(dict.fromkeys(slot // page_size for slot in node.context_slots)) for node in nodes]
    remaining_uses = Counter(page for pages in page_uses for page in pages)
    last_use = [-1] * page_count
    node_bins: list[int] = []
    batches: list[list[int]] = []
    batch_tokens: list[int] = []
    live_pages: list[int] = []
    pending_pages = 0

    for node, pages in zip(nodes, page_uses, strict=True):
        earliest = 0 if node.parent_id is None else node_bins[node.parent_id] + 1
        fresh_pages = [page for page in pages if last_use[page] < 0]
        fresh_pending = sum(remaining_uses[page] > 1 for page in fresh_pages)
        finishing_old = [last_use[page] for page in pages if last_use[page] >= 0 and remaining_uses[page] == 1]

        for batch in range(earliest, len(batches)):
            if (
                batch_tokens[batch] + node.token_count > chunk_capacity
                or live_pages[batch] + len(fresh_pages) > page_limit
            ):
                continue

            # An open page is provisionally counted through the end of the
            # plan so far. A final use can shorten its interval. A new page
            # with future readers stays live through the whole suffix.
            if fresh_pending or finishing_old:
                closes = Counter(max(batch, prior_batch) + 1 for prior_batch in finishing_old)
                delta = fresh_pending
                suffix = []
                for later in range(batch + 1, len(batches)):
                    delta -= closes[later]
                    suffix.append(live_pages[later] + delta)
                if max(suffix, default=0) > page_limit:
                    continue
                live_pages[batch + 1:] = suffix

            batches[batch].append(node.node_id)
            batch_tokens[batch] += node.token_count
            live_pages[batch] += len(fresh_pages)
            break
        else:
            batch = len(batches)
            required = pending_pages + len(fresh_pages)
            if required > page_limit:
                raise CapacityError(
                    f"node {node.node_id} needs {required} simultaneously live KV pages "
                    f"with page_limit={page_limit}"
                )
            batches.append([node.node_id])
            batch_tokens.append(node.token_count)
            live_pages.append(required)

        pending_pages += fresh_pending - len(finishing_old)
        node_bins.append(batch)
        for page in pages:
            remaining_uses[page] -= 1
            last_use[page] = max(last_use[page], batch)

    return tuple(tuple(batch) for batch in batches), tuple(last_use), max(live_pages, default=0)


def build_plan(
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 1,
    min_node_tokens: int = 4,
    chunk_capacity: int = 4096,
    page_size: int = 256,
    page_limit: int = 2048,
    share_prefix: bool = True,
) -> ProcessorPlan:
    """Plan a batch with no model calls or GPU allocation.

    Slot IDs are logical. The executor maps pages to physical storage for the
    inclusive lifetime from their first write through ``page_last_batch``.
    Disable ``share_prefix`` to give each request an independent prefill path
    while using the same chunk packing and page budget.
    """
    max_new_tokens = index(max_new_tokens)
    min_node_tokens = index(min_node_tokens)
    chunk_capacity = index(chunk_capacity)
    page_size = index(page_size)
    page_limit = index(page_limit)
    if min(max_new_tokens, min_node_tokens, chunk_capacity, page_size, page_limit) < 1:
        raise ValueError("max_new_tokens, min_node_tokens, chunk_capacity, page_size and page_limit must be positive")
    tree = _build_tree(prompts, min_node_tokens, page_size, chunk_capacity, max_new_tokens, share_prefix)
    batches, last_use, peak = _pack(tree.nodes, tree.page_count, page_size, chunk_capacity, page_limit)
    return ProcessorPlan(
        nodes=tuple(tree.nodes),
        batches=batches,
        page_size=page_size,
        request_count=len(prompts),
        chunk_capacity=chunk_capacity,
        page_limit=page_limit,
        max_new_tokens=max_new_tokens,
        page_last_batch=last_use,
        peak_pages=peak,
    )
