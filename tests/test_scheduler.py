import unittest
from dataclasses import dataclass
from threading import Event, get_ident

from jyr_bond.processor import GenerationResult, GenerationStats
from jyr_bond.scheduler import run_partitions


@dataclass(frozen=True)
class PartitionFixture:
    row_indices: tuple[int, ...]
    column_order: tuple[str, ...] = ("title",)


class RecordingProcessor:
    def __init__(self, on_plan=None, on_execute=None):
        self.calls = []
        self.on_plan = on_plan
        self.on_execute = on_execute

    def plan(self, prompts, *, max_new_tokens):
        self.calls.append(("plan", prompts[0][0], get_ident()))
        if self.on_plan is not None:
            self.on_plan(prompts)
        return prompts

    def execute(self, plan, *, eos_token_id):
        self.calls.append(("execute", plan[0][0], get_ident()))
        if self.on_execute is not None:
            self.on_execute(plan, eos_token_id)
        count = sum(map(len, plan))
        stats = GenerationStats(count, count, 0, 1, 1, 1, None, 0.0)
        return GenerationResult(tuple(tuple(prompt) for prompt in plan), stats)


def tokenized(partition):
    return tuple((row,) for row in partition.row_indices)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.partitions = (PartitionFixture((7, 2)), PartitionFixture((4,)), PartitionFixture((6, 5)))

    def test_serial_prepares_each_partition_immediately_before_execution(self):
        processor = RecordingProcessor()
        result = run_partitions(processor, self.partitions, tokenized, max_new_tokens=1, overlap=False)

        self.assertEqual([(stage, first_row) for stage, first_row, _ in processor.calls], [
            ("plan", 7), ("execute", 7), ("plan", 4), ("execute", 4), ("plan", 6), ("execute", 6),
        ])
        self.assertEqual(tuple(run.partition for run in result.partitions), self.partitions)
        self.assertEqual(result.overlap_seconds, 0)
        self.assertEqual(result.wait_seconds, 0)

    def test_only_next_plan_can_overlap_caller_owned_execution(self):
        caller = get_ident()
        first_execute_started = Event()
        next_plan_ready = Event()

        def on_plan(prompts):
            if prompts[0][0] == 4:
                self.assertTrue(first_execute_started.wait(5), "consumer did not start the current partition")
                next_plan_ready.set()

        def on_execute(plan, eos_ids):
            self.assertEqual(tuple(eos_ids), (10, 11))
            if plan[0][0] == 7:
                first_execute_started.set()
                self.assertTrue(next_plan_ready.wait(5), "the next CPU plan did not overlap execution")
                self.assertFalse(any(call[:2] == ("plan", 6) for call in processor.calls))

        processor = RecordingProcessor(on_plan=on_plan, on_execute=on_execute)
        result = run_partitions(processor, iter(self.partitions), tokenized, max_new_tokens=1,
                                eos_token_id=iter((10, 11)))

        self.assertEqual(tuple(run.partition for run in result.partitions), self.partitions)
        self.assertEqual(tuple(run.result.token_ids for run in result.partitions),
                         tuple(tokenized(partition) for partition in self.partitions))
        self.assertGreater(result.overlap_seconds, 0)
        execute_threads = {thread for stage, _, thread in processor.calls if stage == "execute"}
        plan_threads = {thread for stage, _, thread in processor.calls if stage == "plan"}
        self.assertEqual(execute_threads, {caller})
        self.assertEqual(len(plan_threads), 1)
        self.assertNotIn(caller, plan_threads)

    def test_preparation_error_propagates_without_executing_failed_partition(self):
        processor = RecordingProcessor()

        def tokenization(partition):
            if partition == self.partitions[1]:
                raise ValueError("bad review")
            return tokenized(partition)

        with self.assertRaisesRegex(ValueError, "bad review"):
            run_partitions(processor, self.partitions, tokenization, max_new_tokens=1)
        self.assertEqual([(stage, row) for stage, row, _ in processor.calls], [("plan", 7), ("execute", 7)])

    def test_tokenization_cannot_silently_drop_input_rows(self):
        with self.assertRaisesRegex(ValueError, "one prompt per partition row"):
            run_partitions(RecordingProcessor(), self.partitions, lambda _: (), max_new_tokens=1)


if __name__ == "__main__":
    unittest.main()
