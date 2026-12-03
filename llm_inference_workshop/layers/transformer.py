"""Shared building blocks for the local decoder-only models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..engine.attention import QKVProjection
from .projection import PackedQKVLinear


def _rms_norm_math(hidden, weight, eps):
    fp32 = hidden.float()
    norm = fp32 * (fp32.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return weight * norm.to(hidden.dtype)


_NATIVE_RMS_NORM = getattr(F, "rms_norm", None)


def _rms_norm(hidden, weight, eps):
    if _NATIVE_RMS_NORM is not None:
        return _NATIVE_RMS_NORM(hidden, (hidden.size(-1),), weight, eps)
    return _rms_norm_math(hidden, weight, eps)


def _add_rms_norm_math(hidden, residual, weight, eps):
    residual = hidden + residual
    return _rms_norm_math(residual, weight, eps), residual


def _add_rms_norm(hidden, residual, weight, eps):
    residual = hidden + residual
    return _rms_norm(residual, weight, eps), residual


def _maybe_compile(fn):
    try:
        return torch.compile(fn, dynamic=True)
    except Exception:
        return fn


_compiled_rms_norm = _maybe_compile(_rms_norm_math)
_compiled_add_rms_norm = _maybe_compile(_add_rms_norm_math)


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
        self.use_compiled = False

    def forward(self, hidden):
        normalize = _compiled_rms_norm if self.use_compiled and hidden.is_cuda else _rms_norm
        return normalize(hidden, self.weight, self.eps)

    def add_and_normalize(self, hidden, residual):
        fused = _compiled_add_rms_norm if hidden.is_cuda else _add_rms_norm
        return fused(hidden, residual, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        self.theta = config.rope_theta
        self.scaling = config.rope_scaling or {}
        self.rope_type = self.scaling.get("rope_type", self.scaling.get("type", "default"))
        self.use_cache = False
        self.max_positions = config.max_position_embeddings
        self.register_buffer("_cosine", None, persistent=False)
        self.register_buffer("_sine", None, persistent=False)
        if self.rope_type not in {"default", "llama3"}:
            raise ValueError(f"Unsupported RoPE type: {self.rope_type}")

    def forward(self, hidden, position_ids):
        if not self.use_cache:
            return self._angles(hidden, position_ids)
        if self._cosine is None:
            positions = torch.arange(self.max_positions, device=hidden.device)
            self._cosine, self._sine = self._angles(hidden, positions)
        return self._cosine[position_ids], self._sine[position_ids]

    def _angles(self, hidden, position_ids):
        # Build frequencies in FP32, including when weights are loaded in BF16.
        pair_indices = torch.arange(0, self.head_dim, 2, device=hidden.device, dtype=torch.float32)
        frequencies = self.theta ** (-pair_indices / self.head_dim)
        if self.rope_type == "llama3":
            # Llama 3.1 frequency interpolation in Transformers.
            # https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py#L385
            factor = self.scaling["factor"]
            low = self.scaling["low_freq_factor"]
            high = self.scaling["high_freq_factor"]
            cycles = frequencies * self.scaling["original_max_position_embeddings"] / math.tau
            blend = ((cycles - low) / (high - low)).clamp(0, 1)
            frequencies = frequencies * (blend + (1 - blend) / factor)
        angles = position_ids.unsqueeze(-1).float() * frequencies
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos().to(hidden.dtype), angles.sin().to(hidden.dtype)


def apply_rotary(hidden, position_embeddings):
    cosine, sine = position_embeddings
    left, right = hidden.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return hidden * cosine.unsqueeze(1) + rotated * sine.unsqueeze(1)


def _rotary_pair(query, key, position_embeddings):
    return apply_rotary(query, position_embeddings), apply_rotary(key, position_embeddings)


_compiled_rotary_pair = _maybe_compile(_rotary_pair)


def _norm_rotary_pair(query, key, position_embeddings, q_weight, k_weight, q_eps, k_eps):
    query = _rms_norm_math(query, q_weight, q_eps)
    key = _rms_norm_math(key, k_weight, k_eps)
    return apply_rotary(query, position_embeddings), apply_rotary(key, position_embeddings)


_compiled_norm_rotary_pair = _maybe_compile(_norm_rotary_pair)


class GatedMLP(nn.Module):
    def __init__(self, config, *, bias):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported gated MLP activation: {config.hidden_act}")

    def forward(self, hidden):
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class GroupedQueryAttention(nn.Module):
    def __init__(self, config, layer_idx, *, normalize_qk, qkv_projection=QKVProjection.SEPARATE):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.scale = self.head_dim ** -0.5
        self.fuse_rotary = False
        self.fuse_qk_norm = False
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.qkv_projection = QKVProjection(qkv_projection)
        if self.qkv_projection is QKVProjection.TENSOR_PARALLEL:
            raise ValueError("load tensor-parallel QKV using an EngineConfig")
        if self.qkv_projection is QKVProjection.PACKED:
            self.qkv_proj = PackedQKVLinear(
                config.hidden_size, query_width, kv_width, bias=config.attention_bias
            )
        else:
            self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
            self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
            self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if normalize_qk else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if normalize_qk else nn.Identity()

    def _split_heads(self, projected):
        return projected.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

    def forward(self, hidden, position_embeddings, *, attention_kernel, **kernel_kwargs):
        if self.qkv_projection is QKVProjection.PACKED:
            query, key, value = self.qkv_proj(hidden)
        else:
            query, key, value = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)
        if self.fuse_qk_norm and hidden.is_cuda:
            query, key = _compiled_norm_rotary_pair(
                query, key, position_embeddings, self.q_norm.weight, self.k_norm.weight,
                self.q_norm.eps, self.k_norm.eps,
            )
        else:
            query, key = self.q_norm(query), self.k_norm(key)
            if self.fuse_rotary and hidden.is_cuda:
                query, key = _compiled_rotary_pair(query, key, position_embeddings)
            else:
                query, key = apply_rotary(query, position_embeddings), apply_rotary(key, position_embeddings)
        attended = attention_kernel(
            query, key, value, layer_idx=self.layer_idx, scale=self.scale, **kernel_kwargs,
        )
        return self.o_proj(attended.transpose(1, 2).flatten(-2))


class DecoderLayer(nn.Module):
    def __init__(self, config, attention, mlp):
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, position_embeddings, **attention_kwargs):
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), position_embeddings, **attention_kwargs
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))

    def forward_fused(self, hidden, residual, position_embeddings, **attention_kwargs):
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm.add_and_normalize(hidden, residual)
        hidden = self.self_attn(hidden, position_embeddings, **attention_kwargs)
        hidden, residual = self.post_attention_layernorm.add_and_normalize(hidden, residual)
        return self.mlp(hidden), residual
