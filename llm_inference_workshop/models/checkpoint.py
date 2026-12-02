"""Resolve model checkpoints and copy SafeTensors weights into local modules."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from ..layers.projection import PackedQKVLinear


def resolve_checkpoint(source: str) -> Path:
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=source,
        allow_patterns=["config.json", "model.safetensors.index.json", "model*.safetensors"],
    ))


@torch.no_grad()
def load_weights(model, directory: Path) -> None:
    index_path = directory / "model.safetensors.index.json"
    weight_map = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values())) if weight_map else ["model.safetensors"]
    params = model.state_dict(keep_vars=True)
    checkpoint_targets = dict(params)
    packed_parts = {}
    for name, module in model.named_modules():
        if isinstance(module, PackedQKVLinear):
            parent, _, _ = name.rpartition(".")
            for suffix in ("weight", "bias"):
                packed_name = f"{name}.{suffix}"
                if packed_name not in params:
                    continue
                parts = [f"{parent}.{part}_proj.{suffix}" for part in ("q", "k", "v")]
                packed_parts[packed_name] = parts
                checkpoint_targets.update(zip(parts, params[packed_name].split(module.widths, dim=0)))
    has_head = "lm_head.weight" in params
    tied = has_head and model.config.tie_word_embeddings
    loaded = set()
    checkpoint_keys = set()

    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard name: {shard}")
        with safe_open(directory / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name in checkpoint_keys or (weight_map is not None and weight_map.get(name) != shard):
                    raise ValueError(f"unexpected or duplicate weight in {shard}: {name}")
                checkpoint_keys.add(name)
                if not has_head and name == "lm_head.weight":
                    continue
                target = name if has_head else name.removeprefix("model.")
                if target not in checkpoint_targets:
                    raise ValueError(f"unexpected checkpoint weight: {name}")
                tensor = tensors.get_tensor(name)
                if tensor.shape != checkpoint_targets[target].shape:
                    raise ValueError(f"checkpoint shape mismatch for {name}")
                if tied and target == "lm_head.weight":
                    target = "model.embed_tokens.weight"
                if target not in loaded or name == "model.embed_tokens.weight":
                    checkpoint_targets[target].copy_(tensor)
                loaded.add(target)

    if weight_map is not None and checkpoint_keys != weight_map.keys():
        raise ValueError("checkpoint shards do not match the weights listed in the index")
    missing = params.keys() - loaded
    for packed_name, parts in packed_parts.items():
        if packed_name in loaded and loaded.intersection(parts):
            raise ValueError(f"checkpoint mixes packed and separate tensors for {packed_name}")
        if packed_name not in loaded:
            missing.remove(packed_name)
            missing.update(set(parts) - loaded)
    if tied and "model.embed_tokens.weight" in loaded:
        missing.discard("lm_head.weight")
    if missing:
        raise ValueError(f"missing checkpoint weights: {', '.join(sorted(missing))}")
