"""Qwen3 MoE decoder with individually stored expert triplets in SafeTensors."""

from dataclasses import replace

from torch import nn

from ..engine.attention import QKVProjection
from ..engine.parallelism.experts import ExpertParallelMoE
from ..layers.transformer import DecoderLayer, GatedMLP
from ._decoder import DecoderForCausalLM, DecoderModel
from .qwen3 import Qwen3Attention


class Qwen3MoEDecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection):
        attention = Qwen3Attention(config, layer_idx, qkv_projection=qkv_projection)
        sparse = (layer_idx not in (config.mlp_only_layers or ())
                  and (layer_idx + 1) % config.decoder_sparse_step == 0)
        if sparse:
            expert_config = replace(config, intermediate_size=config.moe_intermediate_size)
            experts = [GatedMLP(expert_config, bias=False) for _ in range(config.num_experts)]
            gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
            mlp = ExpertParallelMoE(gate, experts, config.num_experts_per_tok,
                                    normalize=config.norm_topk_prob, shard=False)
        else:
            mlp = GatedMLP(config, bias=False)
        super().__init__(config, attention, mlp)


class Qwen3MoEModel(DecoderModel):
    model_type = "qwen3_moe"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        if config.use_sliding_window and config.sliding_window is not None:
            raise ValueError("LLM Inference Workshop Qwen3 MoE currently supports full causal attention")
        super().__init__(config, Qwen3MoEDecoderLayer, qkv_projection=qkv_projection)


class Qwen3MoEForCausalLM(DecoderForCausalLM):
    model_type = "qwen3_moe"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Qwen3MoEModel, qkv_projection=qkv_projection)


def shard_experts(model):
    for layer in model.model.layers:
        moe = layer.mlp
        if isinstance(moe, ExpertParallelMoE):
            layer.mlp = ExpertParallelMoE(moe.gate, moe.experts, moe.top_k, normalize=moe.normalize)
