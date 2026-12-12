"""Compare CUDA BOND inference with independent per-request Qwen3 inference."""

import os
from pathlib import Path
import tempfile
import unittest


def greedy_reference(torch, model, prompts, max_new_tokens):
    expected = []
    with torch.inference_mode():
        for prompt in prompts:
            completion = []
            for _ in range(max_new_tokens):
                ids = torch.tensor([(*prompt, *completion)], device="cuda")
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
                completion.append(logits[0, -1].argmax().item())
            expected.append(tuple(completion))
    return tuple(expected)


class Qwen3IntegrationTests(unittest.TestCase):
    def test_shared_radix_chunks_match_reference_generation(self):
        try:
            import torch
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError as error:
            self.skipTest(f"GPU dependencies unavailable: {error}")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")

        from jyr_bond import Processor
        from jyr_bond.cuda_backend import Qwen3Backend

        torch.manual_seed(1234)
        config = Qwen3Config(
            vocab_size=101,
            hidden_size=128,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=256,
            sliding_window=None,
        )
        prompts = (
            (1, 2, 3, 4, 5),
            (1, 2, 3, 4, 10, 11, 12),
            (1, 2, 3, 4),
            (1, 2, 3, 4, 5),
            tuple(range(40, 59)),
        )
        with tempfile.TemporaryDirectory() as checkpoint:
            reference = Qwen3ForCausalLM(config).eval().to(torch.bfloat16)
            reference.save_pretrained(checkpoint)
            expected = greedy_reference(torch, reference.cuda(), prompts, max_new_tokens=4)
            del reference

            for attention in ("sdpa", "auto"):
                with self.subTest(attention=attention):
                    backend = Qwen3Backend(checkpoint, page_size=4, page_limit=32, attention_backend=attention)
                    processor = Processor(backend, chunk_capacity=8, min_node_tokens=4)
                    result = processor.generate(prompts, max_new_tokens=4)
                    self.assertEqual(result.token_ids, expected)
                    self.assertGreater(result.stats.reused_prefill_tokens, 0)
                    self.assertEqual(result.stats.decode_tokens, len(prompts) * 3)
                    self.assertLessEqual(result.stats.peak_kv_pages, 32)
                    reordered = processor.generate(tuple(reversed(prompts)), max_new_tokens=4)
                    self.assertEqual(reordered.token_ids, tuple(reversed(expected)))

    def test_real_qwen3_06b_flash_and_eos(self):
        checkpoint = os.environ.get("JYR_BOND_QWEN3_06B")
        if not checkpoint:
            self.skipTest("Set JYR_BOND_QWEN3_06B to the local Qwen3-0.6B checkpoint")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from jyr_bond import Processor
        from jyr_bond.cuda_backend import Qwen3Backend

        model_path = Path(checkpoint).expanduser()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

        def tokens(text):
            return tokenizer.encode(text, add_special_tokens=False)

        prefix = tokens(
            "Read a movie critic review and label the sentiment. Return only the requested label. "
            "For a positive review, answer Fresh. For a negative review, answer Rotten. "
            "Movie title: Arrival. Genres: Science Fiction, Drama."
        )
        positive = prefix + tokens(" Review: Thoughtful and beautifully acted.")
        negative = prefix + tokens(" Review: Slowly paced and overly pretentious.")
        extended = positive + tokens(" I want to watch it again.")
        separate = tokens("Given the following review, return a sentiment tag.")
        prompts = (positive, negative, positive, extended, prefix, separate)

        reference = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, attn_implementation="eager", torch_dtype=torch.bfloat16
        ).eval().cuda()
        expected = greedy_reference(torch, reference, prompts, max_new_tokens=7)
        del reference

        backend = Qwen3Backend(model_path, page_size=8, page_limit=64, attention_backend="flash")
        processor = Processor(backend, chunk_capacity=32, min_node_tokens=4)
        plan = processor.plan(prompts, max_new_tokens=7)
        result = processor.execute(plan)
        self.assertEqual(result.token_ids, expected)
        self.assertGreater(result.stats.reused_prefill_tokens, 0)
        self.assertEqual(result.stats.decode_tokens, len(prompts) * 6)

        eos = expected[0][0]
        expected_stopped = tuple(row[:row.index(eos) + 1] if eos in row else row for row in expected)
        stopped = processor.execute(plan, eos_token_id=eos)
        self.assertEqual(stopped.token_ids, expected_stopped)
        self.assertLess(stopped.stats.decode_tokens, result.stats.decode_tokens)


if __name__ == "__main__":
    unittest.main()
