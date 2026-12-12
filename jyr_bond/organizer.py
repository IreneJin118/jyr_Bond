"""BOND's prefix-oriented partition and column-order search (Algorithm 2)."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from heapq import nsmallest
from math import log2
from operator import itemgetter


@dataclass(frozen=True, slots=True)
class Partition:
    row_indices: tuple[int, ...]
    column_order: tuple[str, ...]


def render_field(column: str, value: str) -> str:
    return f"{column}: {value}\n"


class _Search:
    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        columns: tuple[str, ...],
        token_length: Callable[[str], int],
        order_top_k: int,
        max_order_candidates: int,
    ):
        dictionaries: list[dict[str, int]] = [{} for _ in columns]
        self.lengths: list[list[int]] = [[] for _ in columns]
        self.rows: list[tuple[int, ...]] = []
        self.columns = columns
        self.order_top_k = order_top_k
        self.max_order_candidates = max_order_candidates
        # Dictionary codes make prefix frequencies inexpensive to count even
        # when the underlying fields are long strings.
        for row in rows:
            codes = []
            for column_index, column in enumerate(columns):
                value = row[column]
                code = dictionaries[column_index].get(value)
                if code is None:
                    code = len(dictionaries[column_index])
                    dictionaries[column_index][value] = code
                    self.lengths[column_index].append(token_length(render_field(column, value)))
                codes.append(code)
            self.rows.append(tuple(codes))

    def frequencies(self, indices: tuple[int, ...]) -> tuple[Counter[int], ...]:
        return tuple(Counter(self.rows[row][column] for row in indices) for column in range(len(self.columns)))

    def best_order(self, indices: tuple[int, ...]) -> tuple[tuple[int, ...], float]:
        """Score position-wise low-NDV candidates with weighted prefix entropy."""
        frequencies = self.frequencies(indices)
        ndv_order = tuple(sorted(range(len(self.columns)), key=lambda column: len(frequencies[column])))
        rows = [self.rows[index] for index in indices]
        size = len(rows)
        entropy_by_count = {size: 0.0}

        def contribution(count: int) -> float:
            value = entropy_by_count.get(count)
            if value is None:
                frequency = count / size
                value = -frequency * log2(frequency)
                entropy_by_count[count] = value
            return value

        @cache
        def prefix_cost(prefix: tuple[int, ...]) -> float:
            if len(prefix) == 1:
                column = prefix[0]
                return sum(contribution(count) * self.lengths[column][value]
                           for value, count in frequencies[column].items())

            counts = Counter(map(itemgetter(*prefix), rows))
            widths = tuple(self.lengths[column] for column in prefix)
            return sum(contribution(count) * sum(width[value] for width, value in zip(widths, values))
                       for values, count in counts.items())

        # Prefix costs accumulate, so the ordering search can bound memory and
        # runtime by keeping the best-scoring partial orders when needed.
        frontier = [(0.0, ())]
        for _ in self.columns:
            extended = []
            for score, prefix in frontier:
                remaining = [column for column in ndv_order if column not in prefix]
                for column in remaining[:self.order_top_k]:
                    candidate = (*prefix, column)
                    # Under the additive width estimate, any permutation of
                    # these prefix fields has the same contribution to WPE.
                    extended.append((score + prefix_cost(tuple(sorted(candidate))), candidate))
            frontier = nsmallest(self.max_order_candidates, extended)
        score, order = frontier[0]
        return order, score

    def partition(self, indices: tuple[int, ...], order: tuple[int, ...]) -> Partition:
        return Partition(indices, tuple(self.columns[column] for column in order))


def _split_candidates(
    frequencies: tuple[Counter[int], ...], top_k: int,
) -> list[tuple[int, int]]:
    # At most top_k contenders from any column can reach the global top_k.
    candidates = (
        (-count, column, value)
        for column, counts in enumerate(frequencies)
        if len(counts) > 1
        for value, count in counts.most_common(top_k)
    )
    return [(column, value) for _, column, value in nsmallest(top_k, candidates)]


def _balanced_chunks(indices: tuple[int, ...], target: int) -> list[tuple[int, ...]]:
    if not indices:
        return []
    count = (len(indices) + target - 1) // target
    size, larger = divmod(len(indices), count)
    chunks = []
    start = 0
    for chunk_index in range(count):
        end = start + size + (chunk_index < larger)
        chunks.append(indices[start:end])
        start = end
    return chunks


def organize(
    rows: Sequence[Mapping[str, str]],
    columns: Sequence[str],
    *,
    strategy: str = "ptree",
    partition_size: int = 512,
    token_length: Callable[[str], int] | None = None,
    min_leaf_size: int | None = None,
    max_depth: int = 10,
    min_gain: float = 1e-6,
    split_top_k: int = 5,
    order_top_k: int = 2,
    max_order_candidates: int = 32,
) -> tuple[Partition, ...]:
    """Partition a known relation and choose prompt field order.

    ``native`` keeps the original row and column order. ``columns`` learns one
    order globally and uses the same consecutive row partitions. ``ptree``
    learns both row groups and local column orders. The partition size is a
    row-count upper bound and limits how much data reaches a Processor plan.

    WPE uses the sum of separately tokenized field lengths as an estimate of
    prefix token length, ignoring joins between tokenized fields. The CPU-only
    default uses character counts; a model tokenizer provides token counts.
    """
    columns = tuple(columns)
    if strategy not in {"native", "columns", "ptree"}:
        raise ValueError(f"Unknown organization strategy: {strategy}")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Prompt columns must be nonempty and unique")
    if min(partition_size, split_top_k, order_top_k, max_order_candidates) <= 0:
        raise ValueError("Partition and candidate limits must be positive")
    if max_depth < 0 or min_gain < 0 or (min_leaf_size is not None and min_leaf_size <= 0):
        raise ValueError("Invalid PTree split thresholds")
    if not rows:
        return ()

    indices = tuple(range(len(rows)))
    if strategy == "native":
        return tuple(Partition(indices[start:start + partition_size], columns)
                     for start in range(0, len(indices), partition_size))

    search = _Search(rows, columns, token_length or len, order_top_k, max_order_candidates)
    order, score = search.best_order(indices)
    if strategy == "columns":
        return tuple(search.partition(indices[start:start + partition_size], order)
                     for start in range(0, len(indices), partition_size))

    stop_size = partition_size if min_leaf_size is None else min_leaf_size
    raw_leaves: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def split(
        group: tuple[int, ...], selected_order: tuple[int, ...], wpe: float, depth: int,
    ) -> None:
        best_gain = min_gain
        best_children = None
        if len(group) > stop_size and depth < max_depth:
            for column, value in _split_candidates(search.frequencies(group), split_top_k):
                left, right = [], []
                for row in group:
                    matches = search.rows[row][column] == value
                    (left if matches else right).append(row)
                left, right = tuple(left), tuple(right)
                left_order, left_wpe = search.best_order(left)
                right_order, right_wpe = search.best_order(right)
                gain = wpe - (len(left) * left_wpe + len(right) * right_wpe) / len(group)
                if gain > best_gain:
                    best_gain = gain
                    best_children = ((left, left_order, left_wpe), (right, right_order, right_wpe))
        if best_children is None:
            raw_leaves.append((group, selected_order))
            return
        for child, child_order, child_wpe in best_children:
            split(child, child_order, child_wpe, depth + 1)

    split(indices, order, score, 0)
    partitions = []
    small_rows = []
    min_partition_size = max(1, partition_size // 2)
    for group, selected_order in raw_leaves:
        if len(group) < min_partition_size:
            small_rows.extend(group)
        elif len(group) <= partition_size:
            partitions.append(search.partition(group, selected_order))
        else:
            # A further PTree split need not improve WPE, but an oversized
            # leaf still must be divided. Group common prefixes before cutting.
            getter = itemgetter(*selected_order)
            ordered_rows = tuple(sorted(group, key=lambda row: getter(search.rows[row])))
            for chunk in _balanced_chunks(ordered_rows, partition_size):
                partitions.append(search.partition(chunk, search.best_order(chunk)[0]))

    for chunk in _balanced_chunks(tuple(small_rows), partition_size):
        partitions.append(search.partition(chunk, search.best_order(chunk)[0]))
    return tuple(partitions)
