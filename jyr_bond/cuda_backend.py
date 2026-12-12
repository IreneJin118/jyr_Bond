"""Execute a packed BOND chunk on one Qwen3 GPU worker."""

from itertools import accumulate
from pathlib import Path
from typing import Protocol, Sequence

from packaging.version import Version
import torch
from transformers import AutoConfig

from ._nanovllm.attention import AttentionBatch
from ._nanovllm.loader import load_model
from ._nanovllm.qwen3 import Qwen3ForCausalLM


class AttentionOperation(Protocol):
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    write_slots: tuple[int, ...]
    context_slots: tuple[int, ...]
    return_logits: bool


def _select_attention_backend(name, device, dtype):
    if name not in {"auto", "flash", "sdpa"}:
        raise ValueError("attention_backend must be auto, flash, or sdpa")
    if name == "sdpa":
        return None
    if device.type != "cuda" or dtype not in {torch.float16, torch.bfloat16}:
        if name == "flash":
            raise ValueError("FlashAttention requires CUDA with fp16 or bf16 model weights")
        return None
    try:
        from flash_attn import __version__, flash_attn_varlen_func

        if Version(__version__) < Version("2.1"):
            raise ImportError("FlashAttention 2.1 or newer is required for suffix causal masking")
    except (ImportError, OSError) as error:
        if name == "flash":
            raise RuntimeError("A compatible FlashAttention installation is required") from error
        return None
    return flash_attn_varlen_func


class Qwen3Backend:
    def __init__(
        self,
        model_path: str | Path,
        *,
        page_size: int = 256,
        page_limit: int | None = None,
        gpu_memory_utilization: float = 0.8,
        attention_backend: str = "auto",
        device: str | torch.device = "cuda",
    ):
        if page_size <= 0 or (page_limit is not None and page_limit <= 0):
            raise ValueError("KV page_size and page_limit must be positive")
        if not 0 < gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must be between 0 and 1")
        model_path = Path(model_path).expanduser()
        if not model_path.is_dir():
            raise FileNotFoundError(f"Qwen3 checkpoint directory does not exist: {model_path}")
        self.device = torch.device(device)
        if self.device.type not in {"cuda", "cpu"}:
            raise ValueError("The Qwen3 backend supports CUDA and CPU devices")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA device is available")

        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        if config.model_type != "qwen3" or getattr(config, "quantization_config", None):
            raise ValueError("A non-quantized, dense Qwen3 checkpoint is required")
        if config.rope_scaling or config.use_sliding_window or config.hidden_act != "silu":
            raise ValueError("This runner requires standard Qwen3 rotary embeddings and full attention")
        config_values = config.to_dict()
        dtype_name = config_values.get("dtype") or config_values.get("torch_dtype")
        dtype = getattr(torch, dtype_name) if isinstance(dtype_name, str) else dtype_name
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        flash_attention = _select_attention_backend(attention_backend, self.device, dtype)
        self.attention_backend = "flash" if flash_attention is not None else "sdpa"
        self.page_size = page_size
        self.max_position_embeddings = config.max_position_embeddings
        self.vocab_size = config.vocab_size

        with torch.device(self.device):
            self.model = Qwen3ForCausalLM(config, dtype, flash_attention).eval()
            load_model(self.model, model_path, config)

        elements_per_page = page_size * config.num_key_value_heads * config.head_dim
        page_bytes = 2 * config.num_hidden_layers * elements_per_page * dtype.itemsize
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            usable = min(free, int(total * gpu_memory_utilization) - (total - free))
            available = usable // page_bytes
            if available < 1:
                raise MemoryError("Insufficient CUDA memory for one KV page at the requested memory utilization")
            if page_limit is not None and page_limit > available:
                raise MemoryError(f"Requested {page_limit} KV pages, with only {available} pages available")
            self.page_limit = available if page_limit is None else page_limit
        else:
            self.page_limit = 64 if page_limit is None else page_limit
        self.cache = torch.empty(
            (2, config.num_hidden_layers, self.page_limit * page_size, config.num_key_value_heads, config.head_dim),
            device=self.device, dtype=dtype,
        )

    def _prepare(self, operations: Sequence[AttentionOperation]):
        input_ids, positions, writes, reads = [], [], [], []
        query_lengths, context_lengths, logits_indices = [], [], []
        for operation in operations:
            query_length = len(operation.token_ids)
            context_length = len(operation.context_slots)
            if not query_length or query_length != len(operation.positions) or query_length != len(operation.write_slots):
                raise ValueError("A planned query must write one slot per input token and position")
            if operation.context_slots[-query_length:] != operation.write_slots:
                raise ValueError("The new KV slots must be the suffix of the ordered context")
            expected_positions = tuple(range(context_length - query_length, context_length))
            if operation.positions != expected_positions or context_length > self.max_position_embeddings:
                raise ValueError("Query positions must describe a contiguous suffix within the model context limit")
            if min(operation.token_ids) < 0 or max(operation.token_ids) >= self.vocab_size:
                raise ValueError("Input token id is outside the model vocabulary")
            input_ids.extend(operation.token_ids)
            positions.extend(operation.positions)
            writes.extend(operation.write_slots)
            reads.extend(operation.context_slots)
            query_lengths.append(query_length)
            context_lengths.append(context_length)
            if operation.return_logits:
                logits_indices.append(len(input_ids) - 1)

        if min(reads) < 0 or max(reads) >= self.page_size * self.page_limit:
            raise ValueError("KV slot is outside the backend's physical page range")
        if len(writes) != len(set(writes)):
            raise ValueError("A packed chunk cannot write a physical KV slot twice")
        query_offsets = tuple(accumulate(query_lengths, initial=0))
        context_offsets = tuple(accumulate(context_lengths, initial=0))
        # One transfer for the variably sized index arrays in this chunk.
        write_count, read_count = len(writes), len(reads)
        tensor_values = input_ids + positions + writes
        uses_cached_prefixes = read_count != write_count
        if uses_cached_prefixes:
            tensor_values.extend(reads)
        tensor_values.extend(logits_indices)
        indices = torch.tensor(tensor_values, dtype=torch.long).to(self.device)
        sizes = (write_count, write_count, write_count, read_count if uses_cached_prefixes else 0, len(logits_indices))
        token_tensor, pos_tensor, write_tensor, read_tensor, logits_tensor = indices.split(sizes)
        cu_query = cu_context = None
        if self.attention_backend == "flash":
            offsets = torch.tensor(query_offsets + context_offsets, dtype=torch.int32).to(self.device)
            cu_query, cu_context = offsets.split((len(query_offsets), len(context_offsets)))
        batch = AttentionBatch(
            write_tensor, read_tensor if uses_cached_prefixes else None,
            query_offsets, context_offsets, cu_query, cu_context, max(query_lengths), max(context_lengths),
        )
        return token_tensor, pos_tensor, batch, logits_tensor if logits_indices else None

    @torch.inference_mode()
    def forward(self, operations: Sequence[AttentionOperation]) -> list[torch.Tensor | None]:
        if not operations:
            return []
        token_ids, positions, batch, logits_indices = self._prepare(operations)
        logits = self.model(token_ids, positions, self.cache[0], self.cache[1], batch, logits_indices)
        if logits is None:
            return [None] * len(operations)
        rows = iter(logits.unbind(0))
        return [next(rows) if operation.return_logits else None for operation in operations]

    @staticmethod
    @torch.inference_mode()
    def sample_greedy(logits: Sequence[torch.Tensor]) -> list[int]:
        if not logits:
            return []
        return torch.stack(tuple(logits)).argmax(dim=-1).tolist()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
