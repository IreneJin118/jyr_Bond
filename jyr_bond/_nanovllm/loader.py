"""Load Qwen3 safetensors into the packed projections inherited from nano-vLLM."""

from pathlib import Path

from safetensors import safe_open
import torch


@torch.no_grad()
def load_model(model, directory: Path, config):
    q_size = config.num_attention_heads * config.head_dim
    kv_size = config.num_key_value_heads * config.head_dim
    hidden_size = config.intermediate_size
    packed_modules = {
        "qkv_proj": (("q_proj", 0, q_size), ("k_proj", q_size, kv_size), ("v_proj", q_size + kv_size, kv_size)),
        "gate_up_proj": (("gate_proj", 0, hidden_size), ("up_proj", hidden_size, hidden_size)),
    }
    targets = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        path, field = name.rsplit(".", 1)
        module_path, _, module = path.rpartition(".")
        shards = packed_modules.get(module)
        if shards is None:
            targets[name] = parameter
            continue
        for source, offset, size in shards:
            targets[f"{module_path}.{source}.{field}"] = parameter.narrow(0, offset, size)

    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors checkpoint found in {directory}")
    loaded = set()
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                if name not in targets:
                    raise ValueError(f"Unexpected checkpoint weight {name}")
                if name in loaded:
                    raise ValueError(f"Checkpoint weight {name} appears in more than one shard")
                weight = checkpoint.get_tensor(name)
                target = targets[name]
                if weight.shape != target.shape:
                    raise ValueError(f"Checkpoint weight {name} has shape {weight.shape}, expected {target.shape}")
                target.copy_(weight)
                loaded.add(name)

    missing = targets.keys() - loaded
    if config.tie_word_embeddings:
        tied = {"model.embed_tokens.weight", "lm_head.weight"}
        if loaded & tied:
            missing -= tied
    if missing:
        raise ValueError(f"Checkpoint is missing weights: {', '.join(sorted(missing))}")
