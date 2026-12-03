"""Apply layer selections to the loaded single-device reference weights."""

import torch
from torch import nn
from torch.nn import functional as F

from .parallel import (
    GatheredInputLinear, ParallelLMHead, QKVParallelLinear, RowParallelLinear,
    TensorParallel, VocabParallelEmbedding,
)
from .transformer import RMSNorm, _maybe_compile, gated_activation


def _silu_and_mul(packed):
    gate, up = packed.chunk(2, dim=-1)
    return F.silu(gate) * up


_compiled_silu_and_mul = _maybe_compile(_silu_and_mul)


class PackedSwiGLU(nn.Module):
    def __init__(self, mlp, parallel=None, *, hidden_act: str = "silu"):
        super().__init__()
        self.hidden_act = hidden_act
        self._activate = gated_activation(hidden_act)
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
        if self.hidden_act == "silu":
            activate = _compiled_silu_and_mul if hidden.is_cuda else _silu_and_mul
            return self.down_proj(activate(packed))
        gate, up = packed.chunk(2, dim=-1)
        return self.down_proj(self._activate(gate) * up)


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
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    if model_type in ("inkling2_loop", "inkling2_loop_text"):
        if parallel is not None or shard_qkv or shard_embedding or shard_head or shard_output or shard_mlp:
            raise ValueError("Inkling-2-Loop does not support tensor-parallel or vocab-parallel layer sharding")
        if options.mlp != "separate":
            raise ValueError("Inkling-2-Loop requires mlp=separate")
        if options.residual_norm == "fused":
            raise ValueError("Inkling-2-Loop requires residual_norm=separate")
        if options.rope == "cached-qk-fused":
            raise ValueError("Inkling-2-Loop does not support cached-qk-fused RoPE")
        return

    if shard_embedding:
        body.embed_tokens = VocabParallelEmbedding(body.embed_tokens, parallel)
    if shard_head:
        model.lm_head = ParallelLMHead(model.lm_head, parallel)
    if shard_embedding and shard_head and model.config.tie_word_embeddings:
        model.lm_head.weight = body.embed_tokens.weight
    if hasattr(body, "rotary_emb"):
        body.rotary_emb.use_cache = options.rope != "standard"
    if hasattr(body, "rotary_emb_local"):
        body.rotary_emb_local.use_cache = options.rope != "standard"
    body.fuse_residual_norm = options.residual_norm == "fused"
    if body.fuse_residual_norm and any(getattr(layer, "sandwich_norm", False) for layer in body.layers):
        raise ValueError("sandwich-normalized models require residual_norm=separate")
    for module in body.modules():
        if isinstance(module, RMSNorm):
            module.use_compiled = options.rms_norm == "compiled"
    hidden_act = getattr(model.config, "hidden_act", "silu")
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
            layer.mlp = PackedSwiGLU(layer.mlp, parallel if shard_mlp else None, hidden_act=hidden_act)
