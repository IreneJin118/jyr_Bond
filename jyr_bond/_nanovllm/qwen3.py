"""Single-device Qwen3 model adapted from BatchLLM's nano-vLLM model."""

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention, AttentionBatch


class RMSNorm(nn.Module):
    def __init__(self, size, eps, dtype):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size, dtype=dtype))

    def forward(self, x):
        normalized = x.float()
        variance = normalized.square().mean(dim=-1, keepdim=True)
        normalized = normalized * (variance + self.eps).rsqrt()
        return self.weight * normalized.to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        power = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.register_buffer("inv_freq", 1.0 / (base ** power), persistent=False)

    def forward(self, positions, dtype):
        frequencies = torch.outer(positions.float(), self.inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1).unsqueeze(1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Qwen3Attention(nn.Module):
    def __init__(self, config, dtype, flash_attention):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(
            config.hidden_size, self.q_size + 2 * self.kv_size,
            bias=config.attention_bias, dtype=dtype,
        )
        self.o_proj = nn.Linear(self.q_size, config.hidden_size, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype)
        self.attn = Attention(flash_attention)

    def forward(self, hidden, rotary, k_cache, v_cache, batch):
        q, k, v = self.qkv_proj(hidden).split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        cos, sin = rotary
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        attended = self.attn(q, k, v, k_cache, v_cache, batch)
        return self.o_proj(attended.reshape(-1, self.q_size))


class Qwen3MLP(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden):
        gate, up = self.gate_up_proj(hidden).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, dtype, flash_attention):
        super().__init__()
        self.self_attn = Qwen3Attention(config, dtype, flash_attention)
        self.mlp = Qwen3MLP(config, dtype)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)

    def forward(self, hidden, rotary, k_cache, v_cache, batch):
        attended = self.self_attn(self.input_layernorm(hidden), rotary, k_cache, v_cache, batch)
        hidden = hidden + attended
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Qwen3Model(nn.Module):
    def __init__(self, config, dtype, flash_attention):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config, dtype, flash_attention) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, input_ids, positions, k_cache, v_cache, batch: AttentionBatch):
        hidden = self.embed_tokens(input_ids)
        rotary = self.rotary_emb(positions, hidden.dtype)
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, rotary, k_cache[index], v_cache[index], batch)
        return self.norm(hidden)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config, dtype, flash_attention):
        super().__init__()
        self.model = Qwen3Model(config, dtype, flash_attention)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=dtype)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions, k_cache, v_cache, batch, logits_indices):
        hidden = self.model(input_ids, positions, k_cache, v_cache, batch)
        if logits_indices is None:
            return None
        return self.lm_head(hidden.index_select(0, logits_indices))
