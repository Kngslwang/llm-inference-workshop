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


def standard_attention(
    query: Tensor, key: Tensor, value: Tensor, *,
    layer_idx: int, cache: object, cache_position: Tensor,
    attention_mask: Optional[Tensor], scale: float, metadata: object,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
) -> Tensor:
    """Compute dense grouped-query attention with optional sliding window, softcap, and key padding."""
    past_length = 0
    if cache is not None:
        past_length = cache.get_seq_length(layer_idx)

    key_length = past_length + key.size(-2)
    if attention_mask is not None and attention_mask.shape != (query.size(0), key_length):
        raise ValueError("attention_mask must cover every cached and current token")

    # Dense cache slots use append order. RoPE positions are handled separately.
    query_slots = torch.arange(past_length, key_length, device=query.device)
    key_slots = torch.arange(key_length, device=query.device)
    allowed = key_slots <= query_slots[:, None]
    if sliding_window is not None:
        if sliding_window < 1:
            raise ValueError("sliding_window must be positive")
        allowed = allowed & ((query_slots[:, None] - key_slots) < sliding_window)
    if attention_mask is not None:
        allowed = allowed & attention_mask[:, None, None, :].to(
            device=query.device, dtype=torch.bool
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
