"""Local Thinking Machines Lab Inkling-2-Loop text backbone with looped core passes, attention sinks, and short convolutions."""

from dataclasses import dataclass
import math
import re
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..engine.attention import QKVProjection
from ..engine.compression.formats import (
    dequantize_fp8_tensor,
    dequantize_modelopt_mxfp8,
    dequantize_modelopt_nvfp4,
    validate_quantization_config,
)
from ..engine.kv_cache.contiguous import ContiguousKVCache
from ._decoder import CausalLMOutput, DecoderModule, DecoderOutput, _logical_seq_length
from .checkpoint import _load_all_raw_tensors
from .config import ModelConfig

__all__ = [
    "Inkling2ConvCache",
    "Inkling2LoopTextModel",
    "Inkling2LoopForCausalLM",
]


@dataclass
class Inkling2ConvCache:
    """Store causal short-convolution tails ``(batch, channels, kernel_size - 1)`` per layer visit."""

    def __init__(self):
        self._states: dict[tuple[int, int], Tensor] = {}
        self._lengths: dict[tuple[int, int], int] = {}

    def update(self, hidden: Tensor, cache_layer_idx: int, conv_idx: int, kernel_size: int) -> Tensor:
        key = (cache_layer_idx, conv_idx)
        incoming = hidden.float()
        if kernel_size <= 1:
            self._lengths[key] = self._lengths.get(key, 0) + incoming.size(-1)
            return incoming
        prev = self._states.get(key)
        if prev is None:
            prev = incoming.new_zeros(incoming.size(0), incoming.size(1), kernel_size - 1)
        window_input = torch.cat((prev, incoming), dim=-1)
        self._states[key] = window_input[..., -(kernel_size - 1):].detach().clone()
        self._lengths[key] = self._lengths.get(key, 0) + incoming.size(-1)
        return window_input

    def truncate(self, length: int) -> None:
        if length == 0:
            self.close()
            return
        if any(stored != length for stored in self._lengths.values()):
            raise ValueError("Inkling-2 conv cache cannot truncate mid-sequence")

    def fork(self, length: int) -> "Inkling2ConvCache":
        child = Inkling2ConvCache()
        if length == 0:
            return child
        if any(stored != length for stored in self._lengths.values()):
            raise ValueError("Inkling-2 conv cache cannot fork mid-sequence")
        child._states = {k: v.clone() for k, v in self._states.items()}
        child._lengths = dict(self._lengths)
        return child

    def close(self) -> None:
        self._states.clear()
        self._lengths.clear()


def _get_conv_cache(cache) -> Optional[Inkling2ConvCache]:
    if cache is None:
        return None
    conv = getattr(cache, "_inkling2_conv", None)
    if conv is None:
        conv = Inkling2ConvCache()
        setattr(cache, "_inkling2_conv", conv)
    return conv


def _find_sample_layer_idx(config: ModelConfig, is_sliding: bool) -> int:
    for idx, layer_type in enumerate(config.layer_types):
        if (layer_type == "hybrid_sliding") == is_sliding:
            return idx
    return 0


class Inkling2LoopUnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, hidden: Tensor) -> Tensor:
        dtype = hidden.dtype
        fp32 = hidden.float()
        return (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)).to(dtype)


class Inkling2LoopRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden: Tensor) -> Tensor:
        dtype = hidden.dtype
        fp32 = hidden.float()
        normed = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (self.weight.float() * normed).to(dtype)


class Inkling2LoopSoftcap(nn.Module):
    def __init__(self, softcap: float):
        super().__init__()
        self.softcap = float(softcap)

    def forward(self, hidden: Tensor) -> Tensor:
        return torch.tanh(hidden.float() / self.softcap) * self.softcap


class Inkling2LoopSoftcappedSwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_softcap = Inkling2LoopSoftcap(config.mlp_gate_softcap)
        self.up_softcap = Inkling2LoopSoftcap(config.mlp_up_softcap)

    def forward(self, gate: Tensor, up: Tensor) -> Tensor:
        dtype = gate.dtype
        gate_f, up_f = gate.float(), up.float()
        return (self.gate_softcap(gate_f) * torch.sigmoid(gate_f) * self.up_softcap(up_f)).to(dtype)


class Inkling2LoopL2Clip(nn.Module):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, hidden: Tensor) -> Tensor:
        dtype = hidden.dtype
        fp32 = hidden.float()
        norm = torch.linalg.vector_norm(fp32, dim=-1, keepdim=True)
        return (fp32 * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(dtype)


class Inkling2LoopScaledL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = float(threshold)
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, hidden: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        dtype = hidden.dtype
        fp32 = hidden.float() * self.scale.float()
        norm = torch.linalg.vector_norm(fp32, dim=-1, keepdim=True)
        return (fp32 * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(dtype)


class Inkling2LoopLogScale(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.log_scaling_alpha = float(config.log_scaling_alpha)
        self.log_scaling_n_floor = float(config.log_scaling_n_floor)

    def forward(self, hidden: Tensor, position_ids: Tensor) -> Tensor:
        dtype = hidden.dtype
        scale = 1.0 + self.log_scaling_alpha * torch.log(
            ((position_ids + 1).float() / self.log_scaling_n_floor).clamp(min=1.0)
        )
        return (hidden.float() * scale[..., None, None]).to(dtype)


class Inkling2LoopLogScaledL2Clip(nn.Module):
    def __init__(self, config: ModelConfig, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))
        self.l2_clip = Inkling2LoopL2Clip(threshold)
        self.log_scale = Inkling2LoopLogScale(config)

    def forward(self, hidden: Tensor, position_ids: Tensor) -> Tensor:
        dtype = hidden.dtype
        clipped = self.l2_clip(hidden.float() * self.scale.float()).to(dtype)
        return self.log_scale(clipped, position_ids)


class Inkling2LoopRelativePositionBias(nn.Module):
    def __init__(self, config: ModelConfig, num_heads: int, rel_extent: int, *, log_scaling: bool):
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = nn.Linear(config.hidden_size, num_heads * config.d_rel, bias=False)
        self.norm = (
            Inkling2LoopLogScaledL2Clip(config, num_heads, config.d_rel, config.rel_l2_clip_threshold)
            if log_scaling
            else Inkling2LoopScaledL2Clip(num_heads, config.d_rel, config.rel_l2_clip_threshold)
        )
        self.proj = nn.Parameter(torch.empty(config.d_rel, rel_extent))

    def forward(self, hidden: Tensor, relative_distance: Tensor, position_ids: Tensor) -> Tensor:
        relative_states = self.linear(hidden).view(*hidden.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        rel_logits = (relative_states.float() @ self.proj.float()).transpose(1, 2)
        gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        position_bias = rel_logits.gather(-1, gather_index)
        return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)


class Inkling2LoopShortConvolution(nn.Module):
    def __init__(self, hidden_size: int, conv_kernel_size: int, layer_idx: int, conv_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_idx = conv_idx
        self.conv_kernel_size = conv_kernel_size
        self.conv1d = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            padding=conv_kernel_size - 1,
            bias=False,
        )

    def forward(
        self,
        hidden: Tensor,
        dynamic_input: Optional[Tensor] = None,
        cache=None,
        conv_mask: Optional[Tensor] = None,
        cache_offset: int = 0,
    ) -> Tensor:
        dtype = hidden.dtype
        fp32 = hidden.float()
        if conv_mask is not None:
            fp32 = fp32 * conv_mask[:, :, None].float()
        residual = fp32
        channels = fp32.size(-1)
        seq_in = fp32.transpose(1, 2)
        conv_cache = _get_conv_cache(cache)
        weight = self.conv1d.weight.float()
        if conv_cache is not None:
            context = conv_cache.update(seq_in, self.layer_idx + cache_offset, self.conv_idx, self.conv_kernel_size)
            convolved = F.conv1d(context, weight, bias=None, padding=0, groups=channels)
        else:
            convolved = F.conv1d(
                seq_in, weight, bias=None, padding=self.conv_kernel_size - 1, groups=channels
            )[..., : hidden.size(1)]
        out = (convolved.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(dtype)


class Inkling2LoopDynamicShortConvolution(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        input_size: int,
        num_heads: int,
        conv_kernel_size: int,
        layer_idx: int,
        conv_idx: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_idx = conv_idx
        self.conv_kernel_size = conv_kernel_size
        self.num_heads = num_heads
        self.static_weight = nn.Parameter(torch.zeros(conv_kernel_size, hidden_size))
        self.weight_proj = nn.Linear(input_size, num_heads * conv_kernel_size, bias=False)

    def forward(
        self,
        hidden: Tensor,
        dynamic_input: Tensor,
        cache=None,
        conv_mask: Optional[Tensor] = None,
        cache_offset: int = 0,
    ) -> Tensor:
        dtype = hidden.dtype
        batch_size, seq_len, hidden_size = hidden.shape
        dyn = self.weight_proj(dynamic_input).float().view(
            batch_size, seq_len, self.num_heads, 1, self.conv_kernel_size
        )
        weights = self.static_weight.float().T.view(self.num_heads, -1, self.conv_kernel_size) + dyn

        fp32 = hidden.float()
        if conv_mask is not None:
            fp32 = fp32 * conv_mask[:, :, None].float()
        residual = fp32
        seq_in = fp32.transpose(1, 2)
        conv_cache = _get_conv_cache(cache)
        if conv_cache is not None:
            context = conv_cache.update(seq_in, self.layer_idx + cache_offset, self.conv_idx, self.conv_kernel_size)
        else:
            context = F.pad(seq_in, (self.conv_kernel_size - 1, 0))
        windows = context.unfold(-1, self.conv_kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, self.conv_kernel_size)
        convolved = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        out = (convolved + residual) / math.sqrt(2 * self.conv_kernel_size + 1)
        return out.to(dtype)


class Inkling2LoopQueryProjection(nn.Module):
    def __init__(self, config: ModelConfig, num_heads: int, head_dim: int, *, log_scaling: bool):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.norm = (
            Inkling2LoopLogScaledL2Clip(config, num_heads, head_dim, config.qk_l2_clip_threshold)
            if log_scaling
            else Inkling2LoopScaledL2Clip(num_heads, head_dim, config.qk_l2_clip_threshold)
        )

    def forward(self, hidden: Tensor, position_ids: Tensor) -> Tensor:
        states = self.linear(hidden).view(*hidden.shape[:-1], -1, self.head_dim)
        return self.norm(states, position_ids).transpose(1, 2)


class Inkling2LoopKeyValueProjection(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        conv_idx: int,
        *,
        is_key: bool,
        dynamic: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.sconv = (
            Inkling2LoopDynamicShortConvolution(
                num_heads * head_dim,
                config.hidden_size,
                num_heads,
                config.conv_kernel_size,
                layer_idx,
                conv_idx=conv_idx,
            )
            if dynamic
            else Inkling2LoopShortConvolution(
                num_heads * head_dim, config.conv_kernel_size, layer_idx, conv_idx=conv_idx
            )
        )
        self.norm = (
            Inkling2LoopL2Clip(config.qk_l2_clip_threshold)
            if is_key
            else Inkling2LoopUnweightedRMSNorm(eps=config.rms_norm_eps)
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        cache=None,
        conv_mask: Optional[Tensor] = None,
        cache_offset: int = 0,
    ) -> Tensor:
        states = self.linear(hidden)
        states = self.sconv(states, hidden, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return self.norm(states).transpose(1, 2)


class Inkling2LoopGatedOutputProjection(nn.Module):
    def __init__(self, config: ModelConfig, num_heads: int, head_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.linear = nn.Linear(num_heads * head_dim, config.hidden_size, bias=False)

    def forward(self, attn_output: Tensor, hidden: Tensor) -> Tensor:
        gate = torch.sigmoid(self.gate_proj(hidden).float())
        gated = (attn_output.float() * gate).to(attn_output.dtype)
        return self.linear(gated)


def _sink_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    cache,
    cache_layer_idx: int,
    scale: float,
    sliding_window: Optional[int],
    position_bias: Tensor,
    sinks: Tensor,
    attention_mask: Optional[Tensor],
) -> Tensor:
    past_length = 0 if cache is None else cache.get_seq_length(cache_layer_idx)
    key_length = past_length + key.size(-2)
    if attention_mask is not None and attention_mask.shape != (query.size(0), key_length):
        raise ValueError("attention_mask must cover every cached and current token")

    query_slots = torch.arange(past_length, key_length, device=query.device)
    key_slots = torch.arange(key_length, device=query.device)
    allowed = key_slots <= query_slots[:, None]
    if sliding_window is not None:
        allowed = allowed & ((query_slots[:, None] - key_slots) < sliding_window)
    if attention_mask is not None:
        allowed = allowed & attention_mask[:, None, None, :].to(device=query.device, dtype=torch.bool)

    if cache is not None:
        key, value = cache.update(key, value, cache_layer_idx)

    groups = query.size(1) // key.size(1)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)

    scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) * scale
    scores = scores + position_bias.float()
    scores = scores.masked_fill(~allowed, float("-inf"))
    combined = torch.cat((scores, sinks.float()), dim=-1)
    weights = F.softmax(combined, dim=-1)[..., :-1].to(query.dtype)
    return torch.matmul(weights, value).transpose(1, 2).contiguous()


class _Inkling2LoopAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, *, full: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "hybrid_sliding"
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.num_heads = config.swa_num_attention_heads if self.is_sliding else config.num_attention_heads
        self.num_key_value_heads = (
            config.swa_num_key_value_heads if self.is_sliding else config.num_key_value_heads
        )
        self.sliding_window = config.sliding_window_size if self.is_sliding else None
        self.rel_extent = config.sliding_window_size if self.is_sliding else config.rel_extent
        self.scaling = self.head_dim ** -0.5

        self.q_proj = Inkling2LoopQueryProjection(config, self.num_heads, self.head_dim, log_scaling=full)
        self.k_proj = Inkling2LoopKeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, layer_idx, conv_idx=0, is_key=True, dynamic=full
        )
        self.v_proj = Inkling2LoopKeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, layer_idx, conv_idx=1, is_key=False, dynamic=full
        )
        self.o_proj = Inkling2LoopGatedOutputProjection(config, self.num_heads, self.head_dim)
        self.sink_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.relative_position_bias = Inkling2LoopRelativePositionBias(
            config, self.num_heads, self.rel_extent, log_scaling=full
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        key_hidden: Optional[Tensor] = None,
        value_hidden: Optional[Tensor] = None,
        position_ids: Tensor,
        relative_distance: Tensor,
        attention_mask: Optional[Tensor] = None,
        conv_mask: Optional[Tensor] = None,
        cache=None,
        cache_offset: int = 0,
    ) -> Tensor:
        key_hidden = hidden if key_hidden is None else key_hidden
        value_hidden = hidden if value_hidden is None else value_hidden
        cache_layer_idx = self.layer_idx + cache_offset

        query = self.q_proj(hidden, position_ids)
        key = self.k_proj(key_hidden, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
        value = self.v_proj(value_hidden, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
        position_bias = self.relative_position_bias(hidden, relative_distance, position_ids)
        sinks = self.sink_proj(hidden).transpose(1, 2).unsqueeze(-1)
        attended = _sink_attention_forward(
            query,
            key,
            value,
            cache=cache,
            cache_layer_idx=cache_layer_idx,
            scale=self.scaling,
            sliding_window=self.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            attention_mask=attention_mask,
        )
        return self.o_proj(attended.reshape(*hidden.shape[:-1], -1), hidden)


class Inkling2LoopTopKRouter(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.routed_scaling_factor = float(config.route_scale)
        if config.scoring_func != "sigmoid":
            raise ValueError(f"unsupported Inkling2 router scoring_func: {config.scoring_func}")
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        flat = hidden.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + self.e_score_correction_bias.float(), self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, indices


class Inkling2LoopExperts(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)

    def forward(self, hidden: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        output = torch.zeros_like(hidden, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for row in expert_hit:
            expert_idx = int(row[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            tokens = hidden[token_idx]
            gate, up = F.linear(tokens, self.gate_up_proj[expert_idx].to(tokens.dtype)).chunk(2, dim=-1)
            activated = self.act_fn(gate, up)
            routed = F.linear(activated, self.down_proj[expert_idx].to(tokens.dtype)).float()
            routed = routed * top_k_weights[token_idx, top_k_pos, None]
            output.index_add_(0, token_idx, routed)
        return output.to(hidden.dtype)


class Inkling2LoopSparseMoeBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.experts = Inkling2LoopExperts(config)
        self.gate = Inkling2LoopTopKRouter(config)

    def forward(self, hidden: Tensor) -> Tensor:
        batch, seq_len, dim = hidden.shape
        weights, indices = self.gate(hidden)
        out = self.experts(hidden.view(-1, dim), indices, weights)
        return out.reshape(batch, seq_len, dim)


class Inkling2LoopBlockAttentionResidual(nn.Module):
    def __init__(self, config: ModelConfig, *, num_queries: int = 1):
        super().__init__()
        shape = (config.hidden_size,) if num_queries == 1 else (num_queries, config.hidden_size)
        self.query = nn.Parameter(torch.zeros(*shape))
        self.norm = Inkling2LoopUnweightedRMSNorm()

    def forward(self, block_states: Tensor, partial_block_states: Tensor) -> tuple[Tensor, ...]:
        stacked = torch.cat((block_states, partial_block_states.unsqueeze(-2)), dim=-2).float()
        stacked = self.norm(stacked)
        hidden_size = stacked.size(-1)
        queries = self.query.float().view(-1, hidden_size).expand(*stacked.shape[:-2], -1, -1)
        scores = torch.matmul(queries, stacked.transpose(-1, -2)) * (hidden_size ** -0.5)
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, stacked)
        return out.unbind(-2)


class Inkling2LoopMessageAttentionResidual(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        num_loop_layers = max(config.loop_layer_index_end - config.loop_layer_index_start, 0)
        self.query = nn.Parameter(torch.zeros(num_loop_layers, 4, config.hidden_size))
        self.norm = Inkling2LoopUnweightedRMSNorm()

    def forward(self, block_states: Tensor, partial_block_states: Tensor, loop_layer_idx: int) -> Tensor:
        stacked = torch.cat((block_states, partial_block_states.unsqueeze(-2)), dim=-2).float()
        stacked = self.norm(stacked)
        hidden_size = stacked.size(-1)
        queries = self.query[loop_layer_idx].float().expand(*stacked.shape[:-2], -1, -1)
        scores = torch.matmul(queries, stacked.transpose(-1, -2)) * (hidden_size ** -0.5)
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, stacked)


class Inkling2LoopMessageGate(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm = Inkling2LoopUnweightedRMSNorm(eps=config.rms_norm_eps)
        self.down_proj = nn.Linear(2 * config.hidden_size, config.loop_gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False)
        self.message_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False)

    def forward(self, hidden: Tensor, message: Tensor) -> Tensor:
        h_f, m_f = hidden.float(), message.float()
        gate_in = torch.cat((self.norm(h_f), self.norm(m_f)), dim=-1)
        compressed = F.linear(gate_in, self.down_proj.weight.float())
        forget_gate = torch.tanh(F.linear(compressed, self.forget_gate_proj.weight.float()))
        message_gate = torch.tanh(F.linear(compressed, self.message_gate_proj.weight.float()))
        return (1.0 - forget_gate) * h_f + message_gate * m_f


class Inkling2LoopDecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, *, full: bool, looped: bool):
        super().__init__()
        self.full = full
        self.looped = looped
        self.attention_type = "full_attention" if full else "sliding_attention"
        self.is_block_boundary = (layer_idx % config.n_layers_per_attn_res_block) == 0
        self.attention_input = (
            Inkling2LoopBlockAttentionResidual(config, num_queries=3 if full else 1) if layer_idx > 0 else None
        )
        self.mlp_input = Inkling2LoopBlockAttentionResidual(config)
        self.self_attn = _Inkling2LoopAttention(config, layer_idx, full=full)
        self.mlp = Inkling2LoopSparseMoeBlock(config)
        if full:
            self.q_input_layernorm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
            self.k_input_layernorm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
            self.v_input_layernorm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.input_layernorm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_convolution = Inkling2LoopShortConvolution(
            config.hidden_size, config.conv_kernel_size, layer_idx=layer_idx, conv_idx=2
        )
        self.post_mlp_convolution = Inkling2LoopShortConvolution(
            config.hidden_size, config.conv_kernel_size, layer_idx=layer_idx, conv_idx=3
        )
        if looped:
            self.q_message_gate = Inkling2LoopMessageGate(config)
            self.k_message_gate = Inkling2LoopMessageGate(config)
            self.v_message_gate = Inkling2LoopMessageGate(config)
            self.mlp_message_gate = Inkling2LoopMessageGate(config)

    def forward(
        self,
        hidden: Tensor,
        block_states: Tensor,
        messages: Optional[Tensor] = None,
        *,
        position_ids: Tensor,
        relative_distance: Tensor,
        attention_mask: Optional[Tensor] = None,
        conv_mask: Optional[Tensor] = None,
        cache=None,
        cache_offset: int = 0,
    ) -> Tensor:
        dtype = hidden.dtype
        block_residual = hidden
        if self.attention_input is None:
            q_in = k_in = v_in = hidden
        elif self.full:
            q_in, k_in, v_in = self.attention_input(block_states, hidden)
        else:
            shared = self.attention_input(block_states, hidden)[0]
            q_in = k_in = v_in = shared

        if self.looped and messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = self.q_message_gate(q_in, q_msg)
            k_in = self.k_message_gate(k_in, k_msg)
            v_in = self.v_message_gate(v_in, v_msg)

        if self.full:
            q_in = self.q_input_layernorm(q_in).to(dtype)
            k_in = self.k_input_layernorm(k_in).to(dtype)
            v_in = self.v_input_layernorm(v_in).to(dtype)
        else:
            if messages is None:
                q_in = k_in = v_in = self.input_layernorm(q_in).to(dtype)
            else:
                q_in = self.input_layernorm(q_in).to(dtype)
                k_in = self.input_layernorm(k_in).to(dtype)
                v_in = self.input_layernorm(v_in).to(dtype)

        attn_out = self.self_attn(
            q_in,
            key_hidden=k_in,
            value_hidden=v_in,
            position_ids=position_ids,
            relative_distance=relative_distance,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
        )
        attn_out = self.post_attention_convolution(
            attn_out, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )

        residual = attn_fp32 = attn_out.float()
        if self.is_block_boundary:
            block_states = torch.cat((block_states, block_residual.unsqueeze(-2)), dim=-2)
        else:
            residual = attn_fp32 = block_residual.float() + attn_fp32

        mlp_in = self.mlp_input(block_states, attn_fp32)[0]
        if self.looped and messages is not None:
            mlp_in = self.mlp_message_gate(mlp_in, mlp_msg)
        mlp_out = self.mlp(self.post_attention_layernorm(mlp_in).to(dtype))
        mlp_out = self.post_mlp_convolution(
            mlp_out, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )
        return (residual + mlp_out.float()).to(dtype)


class Inkling2LoopNormedEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: Optional[int], eps: float):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.embed_norm = Inkling2LoopRMSNorm(embedding_dim, eps=eps)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.embed_norm(F.embedding(input_ids, self.weight, padding_idx=self.padding_idx))


class Inkling2LoopTextModel(DecoderModule):
    model_type = "inkling2_loop_text"
    supported_model_types = ("inkling2_loop_text", "inkling2_loop")

    def __init__(self, config: ModelConfig, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config)
        self.embed_tokens = Inkling2LoopNormedEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        self.layers = nn.ModuleList()
        for layer_idx in range(config.num_hidden_layers):
            full = config.layer_types[layer_idx] != "hybrid_sliding"
            looped = config.loop_num_passes > 1 and (
                config.loop_layer_index_start <= layer_idx < config.loop_layer_index_end
            )
            self.layers.append(Inkling2LoopDecoderLayer(config, layer_idx, full=full, looped=looped))
        self.final_input = Inkling2LoopBlockAttentionResidual(config)
        self.norm = Inkling2LoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.message_input = (
            Inkling2LoopMessageAttentionResidual(config) if config.loop_num_passes > 1 else None
        )
        self.pipeline_devices = ()
        self._full_sample_idx = _find_sample_layer_idx(config, is_sliding=False)
        self._sliding_sample_idx = _find_sample_layer_idx(config, is_sliding=True)
        self.apply(self._init_inkling_weights)

    def _init_inkling_weights(self, module):
        self._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Inkling2LoopRMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, Inkling2LoopNormedEmbedding):
            nn.init.normal_(module.weight, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, Inkling2LoopRelativePositionBias):
            nn.init.normal_(module.proj, mean=0.0, std=std)
        elif isinstance(module, Inkling2LoopExperts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Inkling2LoopTopKRouter):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            nn.init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, (Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip)):
            nn.init.ones_(module.scale)
        elif isinstance(module, Inkling2LoopDynamicShortConvolution):
            nn.init.zeros_(module.static_weight)
        elif isinstance(module, (Inkling2LoopBlockAttentionResidual, Inkling2LoopMessageAttentionResidual)):
            nn.init.zeros_(module.query)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, embeddings):
        self.embed_tokens = embeddings

    def _relative_distance(self, q_len: int, cache, *, is_sliding: bool, device: torch.device) -> Tensor:
        if cache is None:
            q_offset, kv_length = 0, q_len
        else:
            layer_idx = self._sliding_sample_idx if is_sliding else self._full_sample_idx
            q_offset = cache.get_seq_length(layer_idx)
            kv_length = q_offset + q_len
        q_pos = torch.arange(q_offset, q_offset + q_len, device=device)
        k_pos = torch.arange(kv_length, device=device)
        return q_pos[:, None] - k_pos[None, :]

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[Tensor] = None,
        attention_kernel=None,
        attention_metadata=None,
    ) -> DecoderOutput:
        if getattr(attention_kernel, "__name__", "") == "flash_attention":
            raise ValueError(
                "Inkling-2-Loop does not support FlashAttention (per-token attention sinks and relative bias require standard, sdpa, or paged)"
            )
        use_cache = self.config.use_cache if use_cache is None else use_cache
        cache = past_key_values
        if use_cache and cache is None:
            cache = ContiguousKVCache()
        if not use_cache and cache is not None:
            raise ValueError("past_key_values requires use_cache=True")

        if cache_position is None:
            offset = _logical_seq_length(cache)
            cache_position = torch.arange(offset, offset + input_ids.size(1), device=input_ids.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        conv_mask = None
        if attention_mask is not None:
            conv_mask = attention_mask[:, -input_ids.size(1):]

        rel_distance = {
            "full_attention": self._relative_distance(input_ids.size(1), cache, is_sliding=False, device=input_ids.device),
            "sliding_attention": self._relative_distance(input_ids.size(1), cache, is_sliding=True, device=input_ids.device),
        }

        hidden = self.embed_tokens(input_ids)
        block_states = hidden.new_zeros(*hidden.shape[:-1], 0, hidden.size(-1))

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_passes = self.config.loop_num_passes

        def run_layer(layer: Inkling2LoopDecoderLayer, h: Tensor, b: Tensor, msgs: Optional[Tensor] = None, offset: int = 0):
            return layer(
                h, b, msgs,
                position_ids=position_ids,
                relative_distance=rel_distance[layer.attention_type],
                attention_mask=attention_mask,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=offset,
            )

        if num_passes <= 1:
            for layer in self.layers:
                new_h = run_layer(layer, hidden, block_states)
                if layer.is_block_boundary:
                    block_states = torch.cat((block_states, hidden.unsqueeze(-2)), dim=-2)
                hidden = new_h
        else:
            for layer in self.layers[:loop_start]:
                new_h = run_layer(layer, hidden, block_states)
                if layer.is_block_boundary:
                    block_states = torch.cat((block_states, hidden.unsqueeze(-2)), dim=-2)
                hidden = new_h

            pre_loop_hidden, pre_loop_blocks = hidden, block_states
            num_pre_loop_blocks = pre_loop_blocks.size(-2)

            for layer in self.layers[loop_start:loop_end]:
                new_h = run_layer(layer, hidden, block_states)
                if layer.is_block_boundary:
                    block_states = torch.cat((block_states, hidden.unsqueeze(-2)), dim=-2)
                hidden = new_h

            num_loop_layers = loop_end - loop_start
            for loop_idx in range(1, num_passes):
                prev_blocks = block_states[..., num_pre_loop_blocks + 1 :, :]
                prev_hidden = hidden
                hidden, block_states = pre_loop_hidden, pre_loop_blocks
                cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
                for loop_layer_idx, layer in enumerate(self.layers[loop_start:loop_end]):
                    msgs = self.message_input(prev_blocks, prev_hidden, loop_layer_idx)
                    new_h = run_layer(layer, hidden, block_states, msgs=msgs, offset=cache_offset)
                    if layer.is_block_boundary:
                        block_states = torch.cat((block_states, hidden.unsqueeze(-2)), dim=-2)
                    hidden = new_h

            for layer in self.layers[loop_end:]:
                new_h = run_layer(layer, hidden, block_states)
                if layer.is_block_boundary:
                    block_states = torch.cat((block_states, hidden.unsqueeze(-2)), dim=-2)
                hidden = new_h

        hidden = self.final_input(block_states, hidden)[0]
        hidden = self.norm(hidden).to(self.embed_tokens.weight.dtype)
        return DecoderOutput(last_hidden_state=hidden, past_key_values=cache)


def _deinterleave_gate_up(tensor: Tensor) -> Tensor:
    num_experts, rows, cols = tensor.shape
    return tensor.reshape(num_experts, rows // 2, 2, cols).transpose(1, 2).reshape(num_experts, rows, cols).contiguous()


def _rename_inkling_key(raw_key: str) -> str:
    key = raw_key
    if key.startswith("model.llm.unembed."):
        return "lm_head." + key[len("model.llm.unembed."):]
    if key.startswith("model.llm."):
        key = "model." + key[len("model.llm."):]

    # Map loop controllers before renaming `.attn.` -> `.self_attn.`.
    key = key.replace("controllers.attn.", "q_message_gate.")
    key = key.replace("controllers.k.", "k_message_gate.")
    key = key.replace("controllers.v.", "v_message_gate.")
    key = key.replace("controllers.mlp.", "mlp_message_gate.")
    key = key.replace("_message_gate.down_weight", "_message_gate.down_proj.weight")
    key = key.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight")
    key = key.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")

    key = key.replace("embed.weight", "embed_tokens.weight")
    key = key.replace("embed_norm.", "embed_tokens.embed_norm.")
    key = key.replace(".attn.", ".self_attn.")
    key = key.replace("self_attn.wq_du", "self_attn.q_proj.linear")
    key = key.replace("self_attn.wk_dv", "self_attn.k_proj.linear")
    key = key.replace("self_attn.wv_dv", "self_attn.v_proj.linear")
    key = key.replace("self_attn.k_sconv.", "self_attn.k_proj.sconv.")
    key = key.replace("self_attn.v_sconv.", "self_attn.v_proj.sconv.")
    key = key.replace("self_attn.rel_logits_proj.", "self_attn.relative_position_bias.")
    key = key.replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
    key = key.replace("self_attn.q_l2_clip.", "self_attn.q_proj.norm.")
    key = key.replace("self_attn.rel_l2_clip.", "self_attn.relative_position_bias.norm.")
    key = key.replace("self_attn.wo_ud", "self_attn.o_proj.linear")
    key = key.replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj")
    key = key.replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
    key = key.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    key = key.replace("attn_sconv.", "post_attention_convolution.")
    key = key.replace("mlp_sconv.", "post_mlp_convolution.")
    key = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", key)
    key = re.sub(r"(convolution|sconv)\.static_w$", r"\1.static_weight", key)
    key = re.sub(r"(convolution|sconv)\.weight_proj$", r"\1.weight_proj.weight", key)
    key = key.replace("mlp_norm", "post_attention_layernorm")
    key = key.replace("attn_norm", "input_layernorm")
    key = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", key)
    key = re.sub(
        r"attn_res\.attn_queries\.(\d+)",
        lambda m: f"layers.{int(m.group(1)) + 1}.attention_input.query",
        key,
    )
    key = re.sub(r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query", key)
    key = key.replace("attn_res.output_query", "final_input.query")
    return key


class Inkling2LoopForCausalLM(DecoderModule):
    model_type = "inkling2_loop_text"
    supported_model_types = ("inkling2_loop_text", "inkling2_loop")

    def __init__(self, config: ModelConfig, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config)
        self.model = Inkling2LoopTextModel(config, qkv_projection=qkv_projection)
        self.lm_head = nn.Linear(config.hidden_size, config.unpadded_vocab_size, bias=False)
        self.logit_softcap = (
            Inkling2LoopSoftcap(config.final_logit_softcapping)
            if config.final_logit_softcapping is not None
            else None
        )
        self._init_weights(self.lm_head)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.model.set_input_embeddings(embeddings)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, embeddings):
        self.lm_head = embeddings

    def compute_logits(self, hidden: Tensor) -> Tensor:
        logits = self.lm_head(hidden)
        if self.logit_softcap is not None:
            logits = self.logit_softcap(logits).to(logits.dtype)
        return logits

    def forward(self, input_ids: Tensor, *, logits_to_keep: int = 0, **model_kwargs) -> CausalLMOutput:
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep cannot be negative")
        output = self.model(input_ids, **model_kwargs)
        hidden = output.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return CausalLMOutput(logits=self.compute_logits(hidden), past_key_values=output.past_key_values)

    def forward_padded(self, sequences, *, past_key_values, attention_kernel=None) -> CausalLMOutput:
        return self.forward_packed(sequences, past_key_values=past_key_values, attention_kernel=attention_kernel)

    def forward_packed(self, sequences, *, past_key_values=None, attention_kernel=None) -> CausalLMOutput:
        if not sequences or any(tokens.ndim != 1 or tokens.numel() == 0 for tokens in sequences):
            raise ValueError("packed inputs must contain non-empty 1-D sequences")
        caches = past_key_values
        if caches is None:
            caches = tuple(ContiguousKVCache() for _ in sequences)
        if len(caches) != len(sequences):
            raise ValueError("packed inputs require one KV cache per sequence")
        logits = torch.cat([
            self.forward(seq.unsqueeze(0), past_key_values=seq_cache, use_cache=True,
                         logits_to_keep=1, attention_kernel=attention_kernel).logits
            for seq, seq_cache in zip(sequences, caches)
        ], dim=0)
        return CausalLMOutput(logits=logits, past_key_values=caches)

    @torch.no_grad()
    def load_checkpoint_weights(self, directory: Path) -> None:
        raw = _load_all_raw_tensors(directory)
        params = self.state_dict(keep_vars=True)
        has_head = "lm_head.weight" in params
        quant_config = getattr(self.config, "quantization_config", None) or {}
        quant_format = validate_quantization_config(quant_config)
        target_dtype = self.model.embed_tokens.weight.dtype

        converted = {}
        consumed = set()

        # Drop vision tower parameters if loading a multimodal Inkling-2-Mini checkpoint.
        for key in list(raw):
            if key.startswith("model.visual."):
                consumed.add(key)

        # Merge raw cross-pass queries into message_input.query when present.
        for prefix in ("model.llm.", "model.", ""):
            q_key = f"{prefix}middle_cycle_cross_pass_queries"
            kv_key = f"{prefix}middle_cycle_cross_pass_kv_queries"
            if q_key in raw and kv_key in raw:
                queries = raw[q_key].unflatten(0, (-1, 2))
                kv_queries = raw[kv_key].unflatten(0, (-1, 2))
                converted["model.message_input.query"] = torch.cat((queries[:, :1], kv_queries, queries[:, 1:]), dim=1)
                consumed.update((q_key, kv_key))

        # Dequantize / deinterleave raw expert weights when stored under w13_weight / w2_weight.
        fp8_dtypes = tuple(
            dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
            if dt is not None
        )
        for key in list(raw):
            if key in consumed:
                continue
            if key.endswith("mlp.experts.w13_weight") or key.endswith("mlp.experts.w2_weight"):
                is_w13 = key.endswith("mlp.experts.w13_weight")
                stem = key[:-len("w13_weight")] if is_w13 else key[:-len("w2_weight")]
                w_name = "w13_weight" if is_w13 else "w2_weight"
                w_short = "w13" if is_w13 else "w2"
                target_leaf = "gate_up_proj" if is_w13 else "down_proj"
                scale_k = f"{stem}{w_name}_scale"
                amax_k = f"{stem}{w_name}_amax"
                denom_k = f"{stem}{w_name}_outer_scale_denominator"
                scale2_k = f"{stem}{w_name}_scale_2"
                if amax_k in raw and scale_k in raw:
                    tensor = dequantize_modelopt_nvfp4(
                        raw[key], raw[scale_k], raw[amax_k], raw.get(denom_k), dtype=target_dtype
                    )
                    consumed.update((key, scale_k, amax_k))
                    if denom_k in raw:
                        consumed.add(denom_k)
                    if scale2_k in raw:
                        consumed.add(scale2_k)
                elif scale2_k in raw and scale_k in raw:
                    tensor = dequantize_modelopt_nvfp4(
                        raw[key], raw[scale_k], raw[scale2_k], None, dtype=target_dtype
                    )
                    consumed.update((key, scale_k, scale2_k))
                elif scale_k in raw:
                    expected_cols = self.config.hidden_size if is_w13 else self.config.moe_intermediate_size
                    if raw[key].size(-1) != expected_cols:
                        raise ValueError(f"incomplete ModelOpt NVFP4 scales for {stem}{w_name}")
                    tensor = dequantize_modelopt_mxfp8(raw[key], raw[scale_k], dtype=target_dtype)
                    consumed.update((key, scale_k))
                else:
                    if raw[key].dtype == torch.uint8 or (fp8_dtypes and raw[key].dtype in fp8_dtypes):
                        raise ValueError(f"missing expert quantization scales for {key}")
                    tensor = raw[key].to(target_dtype)
                    consumed.add(key)
                for aux in (
                    f"{stem}{w_short}_input_scale",
                    f"{stem}{w_short}_input_scale_inv",
                    f"{stem}{w_short}_activation_scale",
                    f"{stem}{w_short}_weight_scale_2",
                    f"{stem}{w_name}_input_scale",
                    f"{stem}{w_name}_input_scale_inv",
                    f"{stem}{w_name}_activation_scale",
                    f"{stem}{w_name}_scale_2",
                ):
                    if aux in raw:
                        consumed.add(aux)
                if is_w13:
                    tensor = _deinterleave_gate_up(tensor)
                mapped_stem = _rename_inkling_key(stem)
                if not has_head:
                    mapped_stem = mapped_stem.removeprefix("model.")
                converted[f"{mapped_stem}{target_leaf}"] = tensor

        # Handle remaining FP8 2-D weights if an Inkling2 checkpoint quantized regular linears too.
        if quant_format == "fp8":
            for key in list(raw):
                if key in consumed or not key.endswith(".weight"):
                    continue
                prefix = key[:-len(".weight")]
                scale_k = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in raw else f"{prefix}.weight_scale"
                if scale_k in raw:
                    tensor = dequantize_fp8_tensor(raw[key], raw[scale_k], target_dtype)
                    consumed.update((key, scale_k))
                    target_name = _rename_inkling_key(key)
                    if target_name == "lm_head.weight":
                        tensor = tensor[: self.config.unpadded_vocab_size].contiguous()
                    converted[target_name] = tensor
                elif (fp8_dtypes and raw[key].dtype in fp8_dtypes) or raw[key].dtype == torch.uint8:
                    raise ValueError(f"missing FP8 weight scale for {key}")

        # Consume scoped quantization auxiliary scales alongside existing linear/attention projections.
        linear_aux = (".activation_scale", ".input_scale", ".input_scale_inv", ".weight_scale_2")
        kv_aux = (".k_scale", ".v_scale", ".kv_scale")
        kv_proj_leaves = ("k_proj", "v_proj", "qkv_proj", "kv_proj", "wk_dv", "wv_dv")
        attn_siblings = (
            "q_proj.weight", "q_proj.qweight", "qkv_proj.weight", "qkv_proj.qweight",
            "o_proj.weight", "o_proj.qweight",
            "wq_du.weight", "wk_dv.weight", "wv_dv.weight", "wo_ud.weight",
            "q_proj.linear.weight", "o_proj.linear.weight",
        )
        for key in list(raw):
            if key in consumed:
                continue
            matched = False
            for suffix in linear_aux:
                if key.endswith(suffix):
                    prefix = key[:-len(suffix)]
                    if f"{prefix}.weight" in raw or f"{prefix}.qweight" in raw:
                        consumed.add(key)
                    matched = True
                    break
            if matched:
                continue
            for suffix in kv_aux:
                if key.endswith(suffix):
                    attn_prefix = key[:-len(suffix)]
                    has_attn_sibling = any(f"{attn_prefix}.{sib}" in raw for sib in attn_siblings)
                    has_kv_proj = attn_prefix.rsplit(".", 1)[-1] in kv_proj_leaves and (
                        f"{attn_prefix}.weight" in raw
                        or f"{attn_prefix}.qweight" in raw
                        or f"{attn_prefix}.linear.weight" in raw
                    )
                    if has_attn_sibling or has_kv_proj:
                        consumed.add(key)
                    break

        for key, tensor in raw.items():
            if key in consumed:
                continue
            target_name = _rename_inkling_key(key)
            if target_name == "lm_head.weight":
                tensor = tensor[: self.config.unpadded_vocab_size].contiguous()
            converted[target_name] = tensor

        loaded = set()
        for name, tensor in converted.items():
            if not has_head and name == "lm_head.weight":
                continue
            target = name if has_head else name.removeprefix("model.")
            if target not in params:
                raise ValueError(f"unexpected checkpoint weight: {name}")
            if tensor.shape != params[target].shape:
                raise ValueError(
                    f"checkpoint shape mismatch for {name}: expected {tuple(params[target].shape)}, got {tuple(tensor.shape)}"
                )
            params[target].copy_(tensor.to(params[target].dtype))
            loaded.add(target)

        # Router e_score_correction_bias is optional in checkpoints when use_gate_bias=False.
        missing = params.keys() - loaded
        if not self.config.use_gate_bias:
            missing = {m for m in missing if not m.endswith(".mlp.gate.e_score_correction_bias")}
        if missing:
            raise ValueError(f"missing checkpoint weights: {', '.join(sorted(missing))}")
