"""Local dense Qwen3 model, including Q/K normalization before RoPE."""

from transformers import Qwen3Config

from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention
from ._decoder import DecoderForCausalLM, DecoderModel

__all__ = ["Qwen3Attention", "Qwen3MLP", "Qwen3DecoderLayer", "Qwen3Model", "Qwen3ForCausalLM"]


class Qwen3Attention(GroupedQueryAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, normalize_qk=True)


class Qwen3MLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config, bias=False)


class Qwen3DecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, Qwen3Attention(config, layer_idx), Qwen3MLP(config))


class Qwen3Model(DecoderModel):
    config_class = Qwen3Config

    def __init__(self, config):
        if config.use_sliding_window and config.sliding_window is not None:
            raise ValueError("UniLLM Qwen3 currently supports full causal attention")
        super().__init__(config, Qwen3DecoderLayer)


class Qwen3ForCausalLM(DecoderForCausalLM):
    config_class = Qwen3Config

    def __init__(self, config):
        super().__init__(config, Qwen3Model)
