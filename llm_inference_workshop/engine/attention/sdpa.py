"""PyTorch scaled_dot_product_attention backend for MPS, CPU, and eager CUDA."""

from typing import Optional

import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from .standard import build_attention_mask, standard_attention

try:
    from torch.nn.attention.bias import causal_lower_right
except ImportError:
    causal_lower_right = None


def sdpa_attention(
    query: Tensor, key: Tensor, value: Tensor, *,
    layer_idx: int, cache: object, cache_position: Tensor,
    attention_mask: Optional[Tensor], scale: float, metadata: object,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
) -> Tensor:
    """Compute grouped-query causal/tree attention via PyTorch SDPA (or exact eager math when softcapped)."""
    if softcap is not None:
        return standard_attention(
            query, key, value, layer_idx=layer_idx, cache=cache, cache_position=cache_position,
            attention_mask=attention_mask, scale=scale, metadata=metadata,
            sliding_window=sliding_window, softcap=softcap,
        )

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

    tree_mask = getattr(metadata, "tree_mask", None)
    if tree_mask is None and attention_mask is None and sliding_window is None:
        if cache is not None:
            key, value = cache.update(key, value, layer_idx)
        query_len, key_len = query.size(-2), key.size(-2)
        enable_gqa = query.size(1) != key.size(1)
        if query_len == 1:
            return scaled_dot_product_attention(
                query, key, value, is_causal=False, scale=scale, enable_gqa=enable_gqa,
            )
        if query_len == key_len:
            return scaled_dot_product_attention(
                query, key, value, is_causal=True, scale=scale, enable_gqa=enable_gqa,
            )
        if causal_lower_right is not None:
            try:
                bias = causal_lower_right(query_len, key_len)
                return scaled_dot_product_attention(
                    query, key, value, attn_mask=bias, is_causal=False,
                    scale=scale, enable_gqa=enable_gqa,
                )
            except (RuntimeError, NotImplementedError, TypeError):
                pass
        allowed = build_attention_mask(
            past_length=past_length, key_length=key_length, device=query.device,
            cache_position=cache_position, logical_past_length=logical_past_length,
        )
        return scaled_dot_product_attention(
            query, key, value, attn_mask=allowed, is_causal=False, scale=scale, enable_gqa=enable_gqa,
        )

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
    enable_gqa = query.size(1) != key.size(1)
    if attention_mask is not None:
        has_allowed = allowed.any(dim=-1, keepdim=True)
        safe_mask = allowed | ~has_allowed
        output = scaled_dot_product_attention(
            query, key, value, attn_mask=safe_mask, is_causal=False,
            scale=scale, enable_gqa=enable_gqa,
        )
        return output.masked_fill(~has_allowed, 0)
    return scaled_dot_product_attention(
        query, key, value, attn_mask=allowed, is_causal=False,
        scale=scale, enable_gqa=enable_gqa,
    )
