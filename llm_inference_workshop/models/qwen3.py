"""Local dense Qwen3 model, including Q/K normalization before RoPE."""

from ..engine.attention import QKVProjection
from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["Qwen3Attention", "Qwen3MLP", "Qwen3DecoderLayer", "Qwen3Model", "Qwen3ForCausalLM"]


class Qwen3Attention(GroupedQueryAttention):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(
            config, layer_idx, normalize_qk=True, qkv_projection=qkv_projection
        )


class Qwen3MLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=False)


class Qwen3DecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        attention = Qwen3Attention(config, layer_idx, qkv_projection=qkv_projection)
        super().__init__(config, attention, Qwen3MLP(config))


class Qwen3Model(DecoderModel):
    model_type = "qwen3"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        if config.use_sliding_window and config.sliding_window is not None:
            raise ValueError("LLM Inference Workshop Qwen3 currently supports full causal attention")
        super().__init__(config, Qwen3DecoderLayer, qkv_projection=qkv_projection)


class Qwen3ForCausalLM(DecoderForCausalLM):
    model_type = "qwen3"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Qwen3Model, qkv_projection=qkv_projection)
