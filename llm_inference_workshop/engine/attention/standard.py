"""Reference causal attention over an append-only KV cache."""

from typing import Optional, Protocol

import torch
from torch import Tensor


class AttentionKernel(Protocol):
    """Accept post-RoPE Q/K/V in [batch, heads, tokens, head_dim] order.

    The kernel owns cache updates and returns attention output in query layout.
    Custom kernels can use metadata for slot mappings or sequence boundaries.
    """

    def __call__(
        self, query: Tensor, key: Tensor, value: Tensor, *,
        layer_idx: int, cache: object, cache_position: Tensor,
        attention_mask: Optional[Tensor], scale: float, metadata: object,
        sliding_window: Optional[int] = None, softcap: Optional[float] = None,
    ) -> Tensor: ...


def build_attention_mask(
    *,
    past_length: int,
    key_length: int,
    device: torch.device,
    cache_position: Optional[Tensor] = None,
    attention_mask: Optional[Tensor] = None,
    sliding_window: Optional[int] = None,
    metadata: object = None,
    logical_past_length: Optional[int] = None,
    prefix_positions: Optional[Tensor] = None,
) -> Tensor:
    """Build causal/sliding/tree boolean visibility mask over ``[past_length + q_len]`` slots."""
    q_len = key_length - past_length
    if sliding_window is not None and sliding_window < 1:
        raise ValueError("sliding_window must be positive")
    tree_mask = getattr(metadata, "tree_mask", None)
    if tree_mask is None and sliding_window is None:
        query_slots = torch.arange(past_length, key_length, device=device)
        key_slots = torch.arange(key_length, device=device)
        allowed = key_slots <= query_slots[:, None]
    else:
        if tree_mask is not None and tree_mask.shape != (q_len, q_len):
            raise ValueError(f"metadata.tree_mask must have shape {(q_len, q_len)}, got {tuple(tree_mask.shape)}")
        if q_len == 0:
            allowed = torch.empty((0, key_length), device=device, dtype=torch.bool)
        else:
            if tree_mask is not None:
                pos = (
                    torch.arange(q_len, device=device)
                    if cache_position is None
                    else cache_position.reshape(-1).to(device)
                )
                depths = pos - pos.min()
                suffix_allowed = tree_mask.to(device=device, dtype=torch.bool)
            else:
                if cache_position is not None and cache_position.numel() == q_len:
                    pos = cache_position.reshape(-1).to(device)
                    depths = pos - pos.min()
                else:
                    pos = None
                    depths = torch.arange(q_len, device=device)
                suffix_allowed = depths[None, :] <= depths[:, None]
            prefix_allowed = torch.ones((q_len, past_length), device=device, dtype=torch.bool)
            if sliding_window is not None:
                if past_length > 0:
                    if logical_past_length is not None:
                        logical_past = max(past_length, int(logical_past_length))
                    elif cache_position is not None:
                        logical_past = max(past_length, int(cache_position.reshape(-1).min().item()))
                    else:
                        logical_past = past_length
                    if prefix_positions is not None:
                        prefix_slots = torch.as_tensor(prefix_positions, device=device, dtype=torch.long).reshape(-1)
                        if prefix_slots.numel() != past_length:
                            raise ValueError(
                                f"prefix_positions must have length {past_length}, got {prefix_slots.numel()}"
                            )
                    else:
                        prefix_slots = torch.arange(past_length, device=device)
                    query_pos = (
                        torch.clamp_min(pos.min(), logical_past) + depths
                        if pos is not None
                        else logical_past + depths
                    )
                    prefix_dist = query_pos[:, None] - prefix_slots[None, :]
                    prefix_allowed = prefix_allowed & (prefix_dist < sliding_window)
                suffix_allowed = suffix_allowed & ((depths[:, None] - depths[None, :]) < sliding_window)
            allowed = torch.cat((prefix_allowed, suffix_allowed), dim=-1)

    if attention_mask is not None:
        allowed = allowed & attention_mask[:, None, None, :].to(device=device, dtype=torch.bool)
    return allowed


def standard_attention(
    query: Tensor, key: Tensor, value: Tensor, *,
    layer_idx: int, cache: object, cache_position: Tensor,
    attention_mask: Optional[Tensor], scale: float, metadata: object,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
) -> Tensor:
    """Compute dense grouped-query attention with optional sliding window, softcap, tree mask, and padding."""
    past_length = 0
    logical_past_length = 0
    prefix_positions = None
    if cache is not None:
        past_length = cache.get_seq_length(layer_idx)
        logical_past_length = (
            cache.get_logical_length(layer_idx)
            if hasattr(cache, "get_logical_length")
            else past_length
        )
        if sliding_window is not None and past_length > 0 and hasattr(cache, "get_prefix_positions"):
            pos_list = cache.get_prefix_positions(layer_idx)
            if pos_list is not None:
                prefix_positions = torch.tensor(pos_list, device=query.device, dtype=torch.long)

    key_length = past_length + key.size(-2)
    if attention_mask is not None and attention_mask.shape != (query.size(0), key_length):
        raise ValueError("attention_mask must cover every cached and current token")

    allowed = build_attention_mask(
        past_length=past_length,
        key_length=key_length,
        device=query.device,
        cache_position=cache_position,
        attention_mask=attention_mask,
        sliding_window=sliding_window,
        metadata=metadata,
        logical_past_length=logical_past_length,
        prefix_positions=prefix_positions,
    )

    if cache is not None:
        key, value = cache.update(key, value, layer_idx)
    groups = query.size(1) // key.size(1)
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scores = (query @ key.transpose(-1, -2)) * scale
    if softcap is not None:
        scores = torch.tanh(scores.float() / softcap).to(scores.dtype) * softcap
    scores = scores.masked_fill(~allowed, float("-inf"))
    # Fully masked rows can occur with left padding.
    scores = scores.masked_fill(~allowed.any(dim=-1, keepdim=True), 0)
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    return weights.masked_fill(~allowed, 0) @ value
