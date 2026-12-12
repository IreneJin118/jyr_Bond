from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right


@dataclass(frozen=True)
class AttentionBatch:
    write_slots: torch.Tensor
    read_slots: torch.Tensor | None
    query_offsets: tuple[int, ...]
    context_offsets: tuple[int, ...]
    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_k: torch.Tensor | None
    max_seqlen_q: int
    max_seqlen_k: int


class Attention(torch.nn.Module):
    def __init__(self, flash_attention):
        super().__init__()
        self.flash_attention = flash_attention

    def forward(self, q, k, v, k_cache, v_cache, batch: AttentionBatch):
        k_cache.index_copy_(0, batch.write_slots, k)
        v_cache.index_copy_(0, batch.write_slots, v)

        if batch.read_slots is not None:
            # A radix edge may stop inside a page. Gather the ordered context
            # so FlashAttention can consume it without assuming page-aligned edges.
            k = k_cache.index_select(0, batch.read_slots)
            v = v_cache.index_select(0, batch.read_slots)

        if self.flash_attention is not None:
            return self.flash_attention(
                q, k, v,
                batch.cu_seqlens_q, batch.cu_seqlens_k,
                batch.max_seqlen_q, batch.max_seqlen_k,
                causal=True,
            )

        outputs = []
        grouped = q.size(1) != k.size(1)
        for q_start, q_end, k_start, k_end in zip(
            batch.query_offsets, batch.query_offsets[1:],
            batch.context_offsets, batch.context_offsets[1:],
        ):
            query = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
            key = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
            value = v[k_start:k_end].transpose(0, 1).unsqueeze(0)
            if grouped and q.device.type == "cpu":
                heads_per_group = q.size(1) // k.size(1)
                key = key.repeat_interleave(heads_per_group, dim=1)
                value = value.repeat_interleave(heads_per_group, dim=1)
            query_size, context_size = q_end - q_start, k_end - k_start
            mask = causal_lower_right(query_size, context_size) if 1 < query_size < context_size else None
            result = F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=mask,
                is_causal=query_size == context_size,
                enable_gqa=grouped and q.device.type == "cuda",
            )
            outputs.append(result.squeeze(0).transpose(0, 1))
        return torch.cat(outputs)
