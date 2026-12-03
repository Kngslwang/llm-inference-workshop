"""Model architecture fields read from a checkpoint's config.json."""

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Optional, Union

from ..engine.compression.formats import validate_quantization_config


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
    hidden_activation: Optional[str] = None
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
    max_window_layers: Optional[int] = None
    attn_logit_softcapping: Optional[float] = None
    final_logit_softcapping: Optional[float] = None
    query_pre_attn_scalar: Optional[float] = None
    rope_local_base_freq: Optional[float] = None
    layer_types: Optional[list[str]] = None
    sliding_window_pattern: Optional[int] = None
    torch_dtype: Optional[str] = None
    quantization_config: Optional[dict] = None
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: Optional[list[int]] = None
    norm_topk_prob: bool = False
    # Inkling-2-Loop fields
    unpadded_vocab_size: Optional[int] = None
    swa_num_attention_heads: Optional[int] = None
    swa_num_key_value_heads: Optional[int] = None
    swa_head_dim: Optional[int] = None
    sliding_window_size: Optional[int] = None
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    conv_kernel_size: int = 4
    sconv_kernel_size: Optional[int] = None
    n_routed_experts: int = 0
    n_shared_experts: int = 0
    route_scale: float = 8.0
    scoring_func: str = "sigmoid"
    use_gate_bias: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    loop_config: Optional[dict] = None
    loop_layer_index_start: int = 0
    loop_layer_index_end: int = 0
    loop_num_passes: int = 1
    loop_gate_rank: int = 64
    local_layer_ids: Optional[list[int]] = None

    def __post_init__(self):
        if self.hidden_activation is not None:
            self.hidden_act = self.hidden_activation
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
        validate_quantization_config(self.quantization_config)

        if self.model_type == "qwen3_moe" and (
            not 1 <= self.num_experts_per_tok <= self.num_experts
            or self.moe_intermediate_size < 1 or self.decoder_sparse_step < 1
        ):
            raise ValueError("invalid Qwen3 MoE expert count, hidden size, or sparse layer interval")

        if self.model_type in ("inkling2_loop_text", "inkling2_loop"):
            if self.sconv_kernel_size is not None:
                self.conv_kernel_size = self.sconv_kernel_size
            if self.sliding_window_size is not None:
                self.sliding_window = self.sliding_window_size
            elif self.sliding_window is not None:
                self.sliding_window_size = self.sliding_window
            else:
                self.sliding_window_size = 1024
                self.sliding_window = 1024
            if self.unpadded_vocab_size is None:
                self.unpadded_vocab_size = self.vocab_size
            if self.swa_num_attention_heads is None:
                self.swa_num_attention_heads = self.num_attention_heads
            if self.swa_num_key_value_heads is None:
                self.swa_num_key_value_heads = self.num_key_value_heads
            if self.swa_head_dim is None:
                self.swa_head_dim = self.head_dim
            if self.n_routed_experts <= 0 and self.num_experts > 0:
                self.n_routed_experts = self.num_experts
            if self.num_experts <= 0 and self.n_routed_experts > 0:
                self.num_experts = self.n_routed_experts
            if self.moe_intermediate_size <= 0 and self.intermediate_size > 0:
                self.moe_intermediate_size = self.intermediate_size
            if isinstance(self.loop_config, dict):
                self.loop_layer_index_start = int(
                    self.loop_config.get("core_start", self.loop_layer_index_start)
                )
                self.loop_layer_index_end = int(
                    self.loop_config.get("core_end", self.loop_layer_index_end)
                )
                self.loop_num_passes = int(
                    self.loop_config.get("num_passes", self.loop_num_passes)
                )
                self.loop_gate_rank = int(
                    self.loop_config.get("gate_rank", self.loop_gate_rank)
                )
            if self.layer_types is None:
                if self.local_layer_ids is not None:
                    local_set = set(self.local_layer_ids)
                    self.layer_types = [
                        "hybrid_sliding" if i in local_set else "hybrid"
                        for i in range(self.num_hidden_layers)
                    ]
                else:
                    self.layer_types = [
                        "hybrid" if (i + 1) % max(self.n_layers_per_attn_res_block, 1) == 0 else "hybrid_sliding"
                        for i in range(self.num_hidden_layers)
                    ]
            if self.loop_num_passes < 1:
                raise ValueError("loop_num_passes must be at least 1")
            if self.loop_num_passes > 1:
                block = self.n_layers_per_attn_res_block
                if (
                    self.loop_layer_index_start <= 0
                    or self.loop_layer_index_end <= self.loop_layer_index_start
                    or self.loop_layer_index_end > self.num_hidden_layers
                    or (block > 0 and (self.loop_layer_index_start % block or self.loop_layer_index_end % block))
                ):
                    raise ValueError("invalid Inkling2 loop layer interval")
            if not 1 <= self.num_experts_per_tok <= self.n_routed_experts or self.moe_intermediate_size < 1:
                raise ValueError("invalid Inkling2 MoE expert configuration")

    @property
    def total_num_hidden_layers(self) -> int:
        if self.model_type in ("inkling2_loop_text", "inkling2_loop") and self.loop_num_passes > 1:
            return self.num_hidden_layers + (self.loop_num_passes - 1) * (
                self.loop_layer_index_end - self.loop_layer_index_start
            )
        return self.num_hidden_layers

    @classmethod
    def from_directory(cls, directory: Path):
        path = directory / "config.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected a JSON object")

        validate_quantization_config(values.get("quantization_config"))

        top_dtype = values.get("torch_dtype") or values.get("dtype")
        top_quant = values.get("quantization_config")
        top_eos = values.get("eos_token_id")
        top_pad = values.get("pad_token_id")
        if values.get("model_type") in ("inkling2_loop", "gemma3") and isinstance(values.get("text_config"), dict):
            default_text_type = "inkling2_loop_text" if values["model_type"] == "inkling2_loop" else "gemma3_text"
            merged = dict(values["text_config"])
            merged.setdefault("model_type", default_text_type)
            if top_dtype is not None:
                merged.setdefault("torch_dtype", top_dtype)
            if top_quant is not None:
                merged.setdefault("quantization_config", top_quant)
            if top_eos is not None:
                merged.setdefault("eos_token_id", top_eos)
            if top_pad is not None:
                merged.setdefault("pad_token_id", top_pad)
            values = merged

        values.setdefault("torch_dtype", values.get("dtype"))
        values.setdefault("intermediate_size", values.get("moe_intermediate_size", 0))
        try:
            return cls(**{field.name: values[field.name] for field in fields(cls) if field.name in values})
        except TypeError as error:
            raise ValueError(f"{path}: {error}") from error
