"""Local Llama 3 text model with optional Llama 3 RoPE scaling."""

from ..engine.attention import QKVProjection
from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["LlamaAttention", "LlamaMLP", "LlamaDecoderLayer", "LlamaModel", "LlamaForCausalLM"]


class LlamaAttention(GroupedQueryAttention):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(
            config, layer_idx, normalize_qk=False, qkv_projection=qkv_projection
        )


class LlamaMLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=config.mlp_bias)


class LlamaDecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        attention = LlamaAttention(config, layer_idx, qkv_projection=qkv_projection)
        super().__init__(config, attention, LlamaMLP(config))


class LlamaModel(DecoderModel):
    model_type = "llama"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, LlamaDecoderLayer, qkv_projection=qkv_projection)


class LlamaForCausalLM(DecoderForCausalLM):
    model_type = "llama"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, LlamaModel, qkv_projection=qkv_projection)
