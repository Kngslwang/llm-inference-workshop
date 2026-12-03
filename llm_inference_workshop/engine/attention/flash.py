"""CUDA FlashAttention selected explicitly through PyTorch SDPA."""

from typing import Optional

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
    if not query.is_cuda or attention_mask is not None:
        raise ValueError("FlashAttention requires CUDA and unpadded packed requests")
    if cache is not None:
        key, value = cache.update(key, value, layer_idx)
    query_len, key_len = query.size(-2), key.size(-2)
    bias = None
    if 1 < query_len < key_len:
        if causal_lower_right is None:
            raise RuntimeError("PyTorch causal_lower_right bias is required for chunked FlashAttention")
        bias = causal_lower_right(query_len, key_len)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return scaled_dot_product_attention(
            query, key, value, attn_mask=bias, is_causal=query_len == key_len,
            scale=scale, enable_gqa=query.size(1) != key.size(1),
        )
