"""Model architecture fields read from a checkpoint's config.json."""

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Optional, Union


@dataclass
class ModelConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: Optional[int] = None
    head_dim: Optional[int] = None
    max_position_embeddings: int = 2048
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[Union[int, list[int]]] = None
    use_cache: bool = True
    use_sliding_window: bool = False
    sliding_window: Optional[int] = None
    torch_dtype: Optional[str] = None
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: Optional[list[int]] = None
    norm_topk_prob: bool = False

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None and self.num_attention_heads > 0:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if (
            self.num_attention_heads <= 0 or self.num_key_value_heads <= 0
            or self.num_attention_heads % self.num_key_value_heads
            or not self.head_dim or self.head_dim % 2 or self.head_dim < 0
        ):
            raise ValueError("invalid query/KV head counts or rotary head dimension")
        if self.model_type == "qwen3_moe" and (
            not 1 <= self.num_experts_per_tok <= self.num_experts
            or self.moe_intermediate_size < 1 or self.decoder_sparse_step < 1
        ):
            raise ValueError("invalid Qwen3 MoE expert count, hidden size, or sparse layer interval")

    @classmethod
    def from_directory(cls, directory: Path):
        path = directory / "config.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected a JSON object")
        if values.get("quantization_config"):
            raise ValueError("quantized checkpoints are not supported")
        values.setdefault("torch_dtype", values.get("dtype"))
        try:
            return cls(**{field.name: values[field.name] for field in fields(cls) if field.name in values})
        except TypeError as error:
            raise ValueError(f"{path}: {error}") from error
