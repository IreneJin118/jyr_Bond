"""Run the single-GPU Processor on one known batch."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import Processor
from .planner import CapacityError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to a local Qwen3 checkpoint")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", action="append", help="A user message; repeat to supply multiple prompts")
    inputs.add_argument("--token-ids", type=Path, help="JSON file containing a list of lists of token IDs")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--chunk-capacity", type=int, default=4096)
    parser.add_argument("--min-node-tokens", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--page-limit", type=int, help="Maximum number of physical KV pages")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--attention-backend", choices=("auto", "flash", "sdpa"), default="auto")
    parser.add_argument("--eos-token-id", type=int, action="append", help="Override EOS token IDs")
    args = parser.parse_args()

    from .cuda_backend import Qwen3Backend

    model_path = args.model.expanduser()
    if not model_path.is_dir():
        parser.error(f"checkpoint directory does not exist: {model_path}")

    tokenizer = None
    if args.token_ids is not None:
        with args.token_ids.open(encoding="utf-8") as handle:
            prompts = json.load(handle)
        eos_ids = args.eos_token_id
    else:
        from transformers import AutoTokenizer, GenerationConfig

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ) for prompt in args.prompt]
        eos_ids = args.eos_token_id
        if eos_ids is None:
            try:
                eos_ids = GenerationConfig.from_pretrained(model_path, local_files_only=True).eos_token_id
            except OSError:
                eos_ids = tokenizer.eos_token_id

    backend = Qwen3Backend(
        model_path,
        page_size=args.page_size,
        page_limit=args.page_limit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        attention_backend=args.attention_backend,
    )
    processor = Processor(backend, chunk_capacity=args.chunk_capacity, min_node_tokens=args.min_node_tokens)
    try:
        result = processor.generate(prompts, max_new_tokens=args.max_new_tokens, eos_token_id=eos_ids)
    except CapacityError as error:
        parser.error(str(error))
    outputs = [{"request_id": index, "token_ids": tokens} for index, tokens in enumerate(result.token_ids)]
    if tokenizer is not None:
        for output, text in zip(outputs, tokenizer.batch_decode(result.token_ids, skip_special_tokens=True), strict=True):
            output["text"] = text
    print(json.dumps({
        "attention_backend": backend.attention_backend,
        "outputs": outputs,
        "stats": {**asdict(result.stats), "reused_prefill_tokens": result.stats.reused_prefill_tokens},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
