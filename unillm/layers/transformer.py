"""Shared building blocks for the local decoder-only models."""

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden):
        fp32 = hidden.float()
        normalized = fp32 * (fp32.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return self.weight * normalized.to(hidden.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        scaling = config.rope_scaling or {}
        self.rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if self.rope_type not in {"default", "llama3"}:
            raise ValueError(f"Unsupported RoPE type: {self.rope_type}")

    def forward(self, hidden, position_ids):
        # Build frequencies in FP32, including when weights are loaded in BF16.
        inv_freq, scale = ROPE_INIT_FUNCTIONS[self.rope_type](self.config, hidden.device)
        angles = position_ids.unsqueeze(-1).float() * inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        return (angles.cos() * scale).to(hidden.dtype), (angles.sin() * scale).to(hidden.dtype)


def apply_rotary(hidden, position_embeddings):
    cosine, sine = position_embeddings
    left, right = hidden.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return hidden * cosine.unsqueeze(1) + rotated * sine.unsqueeze(1)


class GatedMLP(nn.Module):
    def __init__(self, config, *, bias):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.down_proj(self.activation(self.gate_proj(hidden)) * self.up_proj(hidden))


class GroupedQueryAttention(nn.Module):
    def __init__(self, config, layer_idx, *, normalize_qk):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.scale = self.head_dim ** -0.5
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if normalize_qk else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if normalize_qk else nn.Identity()

    def _split_heads(self, projected):
        return projected.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

    def forward(self, hidden, position_embeddings, *, attention_kernel, **kernel_kwargs):
        query = self.q_norm(self._split_heads(self.q_proj(hidden)))
        key = self.k_norm(self._split_heads(self.k_proj(hidden)))
        value = self._split_heads(self.v_proj(hidden))
        attended = attention_kernel(
            apply_rotary(query, position_embeddings),
            apply_rotary(key, position_embeddings),
            value, layer_idx=self.layer_idx, scale=self.scale, **kernel_kwargs,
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
