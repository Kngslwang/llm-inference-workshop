"""CUDA FlashAttention selected explicitly through PyTorch SDPA."""

from typing import Optional

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

try:
    from torch.nn.attention.bias import causal_lower_right
except ImportError:
    causal_lower_right = None


def flash_attention(
    query, key, value, *, layer_idx, cache, cache_position,
    attention_mask, scale, metadata,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
):
    if sliding_window is not None or softcap is not None:
        raise ValueError(
            "FlashAttention backend does not support sliding_window or attn_logit_softcapping; "
            "use sdpa or standard attention"
        )
    if getattr(metadata, "tree_mask", None) is not None:
        raise ValueError(
            "FlashAttention backend does not support 2-D tree speculation masks; "
            "use sdpa, standard, or paged attention"
        )
    if (
        not (query.is_cuda and key.is_cuda and value.is_cuda)
        or query.device != key.device
        or query.device != value.device
    ):
        raise ValueError("FlashAttention requires query, key, and value on the same CUDA device")
    if attention_mask is not None:
        raise ValueError("FlashAttention requires CUDA and unpadded packed requests")
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        raise ValueError("FlashAttention requires matching float16 or bfloat16 query, key, and value tensors")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("FlashAttention requires 4-D [batch, heads, tokens, head_dim] tensors")
    if query.size(0) != key.size(0) or key.size(0) != value.size(0):
        raise ValueError("FlashAttention requires matching query, key, and value batch sizes")
    if key.size(-2) != value.size(-2):
        raise ValueError("FlashAttention requires matching key and value sequence lengths")
    if query.size(-1) != key.size(-1) or value.size(-1) != key.size(-1):
        raise ValueError("FlashAttention requires matching query, key, and value head_dim")
    if query.size(-1) > 256:
        raise ValueError(f"FlashAttention supports head_dim <= 256, got {query.size(-1)}")
    if key.size(1) == 0 or key.size(1) != value.size(1) or query.size(1) % key.size(1) != 0:
        raise ValueError("FlashAttention requires query heads divisible by matching key/value heads")
    past_length = cache.get_seq_length(layer_idx) if cache is not None else 0
    query_len = query.size(-2)
    key_len = past_length + key.size(-2)
    if query_len > key_len:
        raise ValueError("FlashAttention requires query length <= key length")
    if 1 < query_len < key_len and causal_lower_right is None:
        raise RuntimeError("PyTorch causal_lower_right bias is required for chunked FlashAttention")
    if cache is not None:
        key, value = cache.update(key, value, layer_idx)
        key_len = key.size(-2)
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    bias = None
    if 1 < query_len < key_len:
        bias = causal_lower_right(query_len, key_len)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return scaled_dot_product_attention(
            query, key, value, attn_mask=bias, is_causal=query_len == key_len,
            scale=scale, enable_gqa=query.size(1) != key.size(1),
        )
