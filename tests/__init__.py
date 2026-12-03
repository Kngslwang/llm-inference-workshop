"""Shared test utilities and synthetic checkpoint/tokenizer builders for LLM Inference Workshop tests."""

import json
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


def mps_available() -> bool:
    try:
        import torch

        return getattr(torch.backends, "mps", None) is not None and bool(torch.backends.mps.is_available())
    except ImportError:
        return False


def mlx_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def create_tiny_tokenizer(directory: Path, *, vocab_size: int = 128) -> Path:
    """Create a self-contained offline HuggingFace fast tokenizer in ``directory``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2}
    for idx in range(3, vocab_size):
        vocab[f"tok{idx}"] = idx

    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    fast.save_pretrained(str(directory))
    return directory


def _dtype_from_name(name: str):
    import torch

    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def create_tiny_decoder_checkpoint(
    directory: Path,
    *,
    model_type: str = "qwen3",
    torch_dtype: str = "float32",
    tie_word_embeddings: bool = True,
    vocab_size: int = 128,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    max_position_embeddings: int = 256,
    rope_scaling: Optional[dict] = None,
    seed: int = 42,
    sharded: bool = False,
) -> Path:
    """Write a deterministic tiny SafeTensors Qwen3 or Llama3 checkpoint + tokenizer."""
    import torch
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_tokenizer(directory, vocab_size=vocab_size)

    config = {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_position_embeddings,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": rope_scaling,
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": tie_word_embeddings,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": torch_dtype,
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    dtype = _dtype_from_name(torch_dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_weight(shape, scale=0.15):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    def norm_weight(width):
        return (1.0 + torch.randn((width,), generator=gen, dtype=torch.float32) * 0.05).to(dtype)

    q_width = num_attention_heads * head_dim
    kv_width = num_key_value_heads * head_dim

    tensors = {
        "model.embed_tokens.weight": rand_weight((vocab_size, hidden_size), scale=0.2),
        "model.norm.weight": norm_weight(hidden_size),
    }
    for layer in range(num_hidden_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = norm_weight(hidden_size)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = rand_weight((q_width, hidden_size))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = rand_weight((kv_width, hidden_size))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = rand_weight((kv_width, hidden_size))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = rand_weight((hidden_size, q_width))
        if model_type == "qwen3":
            tensors[f"{prefix}.self_attn.q_norm.weight"] = norm_weight(head_dim)
            tensors[f"{prefix}.self_attn.k_norm.weight"] = norm_weight(head_dim)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = norm_weight(hidden_size)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = rand_weight((intermediate_size, hidden_size))
        tensors[f"{prefix}.mlp.up_proj.weight"] = rand_weight((intermediate_size, hidden_size))
        tensors[f"{prefix}.mlp.down_proj.weight"] = rand_weight((hidden_size, intermediate_size))

    if not tie_word_embeddings:
        tensors["lm_head.weight"] = rand_weight((vocab_size, hidden_size), scale=0.2)

    if not sharded:
        save_file(tensors, str(directory / "model.safetensors"))
    else:
        keys = sorted(tensors)
        mid = len(keys) // 2
        shard1 = {k: tensors[k] for k in keys[:mid]}
        shard2 = {k: tensors[k] for k in keys[mid:]}
        name1 = "model-00001-of-00002.safetensors"
        name2 = "model-00002-of-00002.safetensors"
        save_file(shard1, str(directory / name1))
        save_file(shard2, str(directory / name2))
        weight_map = {**{k: name1 for k in shard1}, **{k: name2 for k in shard2}}
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )
    return directory


def create_tiny_qwen3_checkpoint(directory: Path, **kwargs) -> Path:
    return create_tiny_decoder_checkpoint(directory, model_type="qwen3", **kwargs)


def create_tiny_llama_checkpoint(directory: Path, **kwargs) -> Path:
    return create_tiny_decoder_checkpoint(directory, model_type="llama", **kwargs)
