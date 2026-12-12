import unittest

from jyr_bond import Processor
from jyr_bond.planner import CapacityError


def next_token(tokens):
    return sum(position * token for position, token in enumerate(tokens, 1)) % 127


def serial_generate(prompt, limit, eos=None):
    output = []
    for _ in range(limit):
        token = next_token([*prompt, *output])
        output.append(token)
        if token == eos:
            break
    return tuple(output)


class MemoryBackend:
    """Make predictions sensitive to all cached tokens and their positions."""

    def __init__(self, *, page_size=4, page_limit=16):
        self.page_size = page_size
        self.page_limit = page_limit
        self.slots = {}

    def forward(self, operations):
        writes = set()
        results = []
        for operation in operations:
            for position, slot, token in zip(
                operation.positions, operation.write_slots, operation.token_ids, strict=True
            ):
                assert 0 <= slot < self.page_size * self.page_limit
                assert slot not in writes
                writes.add(slot)
                self.slots[slot] = position, token
        for operation in operations:
            context = [self.slots[slot] for slot in operation.context_slots]
            assert [position for position, _ in context] == list(range(len(context)))
            results.append(next_token([token for _, token in context]) if operation.return_logits else None)
        return results

    def sample_greedy(self, logits):
        return logits

    def synchronize(self):
        pass


class ProcessorTests(unittest.TestCase):
    def test_shared_prefix_duplicates_and_strict_prefix_preserve_row_order(self):
        prompts = [(1, 2, 3, 4, 11), (1, 2, 3, 4, 12, 13), (1, 2, 3, 4), (1, 2, 3, 4, 11), (14, 3)]
        processor = Processor(MemoryBackend(), chunk_capacity=7)
        result = processor.generate(prompts, max_new_tokens=4)
        self.assertEqual(result.token_ids, tuple(serial_generate(prompt, 4) for prompt in prompts))
        self.assertEqual(result.stats.prompt_tokens, 22)
        self.assertEqual(result.stats.prefill_tokens, 9)
        self.assertEqual(result.stats.reused_prefill_tokens, 13)
        self.assertEqual(result.stats.decode_tokens, 15)

    def test_no_share_keeps_independent_prefills_and_matches_outputs(self):
        prompts = [(1, 2, 3, 4, 11), (1, 2, 3, 4), (1, 2, 3, 4, 11)]
        shared = Processor(MemoryBackend(), chunk_capacity=4).generate(prompts, max_new_tokens=3)
        processor = Processor(MemoryBackend(), chunk_capacity=4, share_prefix=False)
        plan = processor.plan(prompts, max_new_tokens=3)
        independent = processor.execute(plan)

        terminals = [node for node in plan.nodes if node.is_prefill and node.request_ids]
        self.assertEqual([node.request_ids for node in terminals], [(0,), (1,), (2,)])
        slots = [slot for node in terminals for slot in node.context_slots]
        self.assertEqual(len(slots), len(set(slots)))
        self.assertEqual(independent.token_ids, shared.token_ids)
        self.assertEqual(independent.token_ids, tuple(serial_generate(prompt, 3) for prompt in prompts))
        self.assertEqual(independent.stats.prefill_tokens, sum(map(len, prompts)))
        self.assertEqual(independent.stats.reused_prefill_tokens, 0)
        self.assertGreater(shared.stats.reused_prefill_tokens, 0)

    def test_parent_batches_and_split_long_prompt(self):
        prompt = tuple(range(1, 14))
        processor = Processor(MemoryBackend(), chunk_capacity=4)
        plan = processor.plan([prompt, prompt[:-1] + (21,)], max_new_tokens=2)
        placements = {node: i for i, batch in enumerate(plan.batches) for node in batch}
        self.assertEqual(len(placements), len(plan.nodes))
        for node in plan.nodes:
            if node.parent_id is not None:
                self.assertLess(placements[node.parent_id], placements[node.node_id])
        for batch in plan.batches:
            self.assertLessEqual(sum(plan.nodes[node].token_count for node in batch), 4)
        result = processor.execute(plan)
        self.assertEqual(result.token_ids, (serial_generate(prompt, 2), serial_generate(prompt[:-1] + (21,), 2)))

    def test_first_fit_fills_an_earlier_batch_when_dependencies_allow(self):
        processor = Processor(MemoryBackend(), chunk_capacity=5)
        plan = processor.plan([(1, 2, 3, 4, 5), (1, 2, 3, 4, 6), (21,)], max_new_tokens=1)
        self.assertEqual(
            [[plan.nodes[node].token_ids for node in batch] for batch in plan.batches],
            [[(1, 2, 3, 4), (21,)], [(5,), (6,)]],
        )

    def test_exclusive_leaf_appends_to_tail_and_allocates_only_at_boundary(self):
        processor = Processor(MemoryBackend(page_limit=2), chunk_capacity=4)
        plan = processor.plan([(1, 2, 3)], max_new_tokens=4)
        self.assertEqual([node.write_slots for node in plan.nodes], [(0, 1, 2), (3,), (4,), (5,)])
        result = processor.execute(plan)
        self.assertEqual(result.stats.decode_tokens, 3)
        self.assertEqual(result.stats.peak_kv_pages, 2)

    def test_dead_pages_are_recycled_and_tight_capacity_is_checked(self):
        processor = Processor(MemoryBackend(page_limit=1), chunk_capacity=8)
        prompts = [(1, 2, 3, 4), (5, 6, 7, 8)]
        plan = processor.plan(prompts, max_new_tokens=1)
        self.assertEqual(plan.peak_pages, 1)
        self.assertEqual(len(plan.batches), 2)
        self.assertEqual(processor.execute(plan).token_ids, tuple(serial_generate(prompt, 1) for prompt in prompts))
        with self.assertRaises(CapacityError):
            processor.plan(prompts, max_new_tokens=2)

    def test_eos_skips_only_the_stopped_requests_decode_nodes(self):
        prompts = [(1, 2, 3), (7, 8, 9)]
        processor = Processor(MemoryBackend(), chunk_capacity=6)
        eos = next_token(prompts[0])
        result = processor.generate(prompts, max_new_tokens=4, eos_token_id=(eos,))
        self.assertEqual(result.token_ids, tuple(serial_generate(prompt, 4, eos) for prompt in prompts))
        self.assertEqual(result.stats.decode_tokens, len(result.token_ids[1]) - 1)
        self.assertEqual(processor.generate([], max_new_tokens=1).token_ids, ())

    def test_minimum_node_length_avoids_tiny_shared_pages(self):
        prompts = [(7, 8, 9), (7, 8, 10)]
        baseline = Processor(MemoryBackend(), min_node_tokens=1).generate(prompts, max_new_tokens=1)
        threshold = Processor(MemoryBackend(), min_node_tokens=4).generate(prompts, max_new_tokens=1)
        self.assertEqual(baseline.stats.prefill_tokens, 4)
        self.assertEqual(threshold.stats.prefill_tokens, 6)
        self.assertEqual(baseline.token_ids, threshold.token_ids)


if __name__ == "__main__":
    unittest.main()
