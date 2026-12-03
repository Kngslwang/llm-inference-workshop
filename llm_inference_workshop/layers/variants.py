"""Apply layer selections to the loaded single-device reference weights."""

import torch
from torch import nn
from torch.nn import functional as F

from .parallel import (
    GatheredInputLinear, ParallelLMHead, QKVParallelLinear, RowParallelLinear,
    TensorParallel, VocabParallelEmbedding,
)
from .transformer import RMSNorm, _maybe_compile


def _silu_and_mul(packed):
    gate, up = packed.chunk(2, dim=-1)
    return F.silu(gate) * up


_compiled_silu_and_mul = _maybe_compile(_silu_and_mul)


class PackedSwiGLU(nn.Module):
    def __init__(self, mlp, parallel=None):
        super().__init__()
        gate, up = mlp.gate_proj, mlp.up_proj
        weights = (gate.weight, up.weight)
        biases = (gate.bias, up.bias) if gate.bias is not None else ()
        if parallel is not None:
            weights = tuple(parallel.shard(weight, 0) for weight in weights)
            biases = tuple(parallel.shard(bias, 0) for bias in biases)
        self.gate_up_weight = nn.Parameter(torch.cat(weights).detach())
        self.gate_up_bias = nn.Parameter(torch.cat(biases).detach()) if biases else None
        self.down_proj = (
            mlp.down_proj if parallel is None else
            RowParallelLinear(mlp.down_proj, parallel, input_is_sharded=True)
        )

    def forward(self, hidden):
        packed = F.linear(hidden, self.gate_up_weight, self.gate_up_bias)
        activate = _compiled_silu_and_mul if hidden.is_cuda else _silu_and_mul
        return self.down_proj(activate(packed))


def configure_layers(model, options):
    """Shard and fuse selected weights once, before placing the model on device."""
    shard_qkv = options.qkv_projection == "tensor_parallel"
    shard_embedding = options.embedding == "vocab_parallel"
    shard_head = options.lm_head == "vocab_parallel"
    shard_output = options.output_projection == "row_parallel"
    shard_mlp = options.mlp == "tensor_parallel"
    parallel = TensorParallel() if any(
        (shard_qkv, shard_embedding, shard_head, shard_output, shard_mlp)
    ) else None
    body = model.model
    if shard_embedding:
        body.embed_tokens = VocabParallelEmbedding(body.embed_tokens, parallel)
    if shard_head:
        model.lm_head = ParallelLMHead(model.lm_head, parallel)
    if shard_embedding and shard_head and model.config.tie_word_embeddings:
        model.lm_head.weight = body.embed_tokens.weight
    body.rotary_emb.use_cache = options.rope != "standard"
    body.fuse_residual_norm = options.residual_norm == "fused"
    for module in body.modules():
        if isinstance(module, RMSNorm):
            module.use_compiled = options.rms_norm == "compiled"
    for layer in body.layers:
        attention = layer.self_attn
        attention.fuse_rotary = options.rope == "cached-fused"
        attention.fuse_qk_norm = options.rope == "cached-qk-fused"
        if attention.fuse_qk_norm and not isinstance(attention.q_norm, RMSNorm):
            raise ValueError("cached-qk-fused RoPE requires a model with Q/K RMSNorm")
        if shard_qkv:
            attention.qkv_proj = QKVParallelLinear(
                attention.qkv_proj, parallel, attention.head_dim
            )
        if shard_output:
            attention.o_proj = RowParallelLinear(
                attention.o_proj, parallel, input_is_sharded=shard_qkv
            )
        elif shard_qkv:
            attention.o_proj = GatheredInputLinear(attention.o_proj, parallel)
        if options.mlp != "separate":
            layer.mlp = PackedSwiGLU(layer.mlp, parallel if shard_mlp else None)
