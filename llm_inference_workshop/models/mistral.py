"""Local Mistral model with sliding-window causal attention."""

from ..engine.attention import QKVProjection
from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["MistralAttention", "MistralMLP", "MistralDecoderLayer", "MistralModel", "MistralForCausalLM"]


class MistralAttention(GroupedQueryAttention):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(
            config,
            layer_idx,
            normalize_qk=False,
            qkv_projection=qkv_projection,
            qkv_bias=False,
            o_proj_bias=False,
            sliding_window=config.sliding_window,
        )


class MistralMLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=False)


class MistralDecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        attention = MistralAttention(config, layer_idx, qkv_projection=qkv_projection)
        super().__init__(config, attention, MistralMLP(config))


class MistralModel(DecoderModel):
    model_type = "mistral"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, MistralDecoderLayer, qkv_projection=qkv_projection)


class MistralForCausalLM(DecoderForCausalLM):
    model_type = "mistral"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, MistralModel, qkv_projection=qkv_projection)
