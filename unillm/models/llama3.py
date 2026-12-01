"""Local Llama 3 text model with optional Llama 3 RoPE scaling."""

from transformers import LlamaConfig

from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["LlamaAttention", "LlamaMLP", "LlamaDecoderLayer", "LlamaModel", "LlamaForCausalLM"]


class LlamaAttention(GroupedQueryAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, normalize_qk=False)


class LlamaMLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=config.mlp_bias)


class LlamaDecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, LlamaAttention(config, layer_idx), LlamaMLP(config))


class LlamaModel(DecoderModel):
    config_class = LlamaConfig

    def __init__(self, config):
        super().__init__(config, LlamaDecoderLayer)


class LlamaForCausalLM(DecoderForCausalLM):
    config_class = LlamaConfig

    def __init__(self, config):
        super().__init__(config, LlamaModel)
