"""Local dense Qwen2 / Qwen2.5 model with QKV projection biases and optional sliding window."""

from ..engine.attention import QKVProjection
from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["Qwen2Attention", "Qwen2MLP", "Qwen2DecoderLayer", "Qwen2Model", "Qwen2ForCausalLM"]


class Qwen2Attention(GroupedQueryAttention):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        sliding_window = None
        if config.use_sliding_window and config.sliding_window is not None:
            min_window_layer = 0 if config.max_window_layers is None else config.max_window_layers
            if layer_idx >= min_window_layer:
                sliding_window = config.sliding_window
        super().__init__(
            config,
            layer_idx,
            normalize_qk=False,
            qkv_projection=qkv_projection,
            qkv_bias=True,
            o_proj_bias=False,
            sliding_window=sliding_window,
        )


class Qwen2MLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=False)


class Qwen2DecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        attention = Qwen2Attention(config, layer_idx, qkv_projection=qkv_projection)
        super().__init__(config, attention, Qwen2MLP(config))


class Qwen2Model(DecoderModel):
    model_type = "qwen2"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Qwen2DecoderLayer, qkv_projection=qkv_projection)


class Qwen2ForCausalLM(DecoderForCausalLM):
    model_type = "qwen2"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Qwen2Model, qkv_projection=qkv_projection)
