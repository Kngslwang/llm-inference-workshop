"""Streaming softmax for paged and context-sharded attention."""

from typing import Optional

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ..compression.kv import dequantize
from ..kv_cache.paged import PagedKVCache
from .standard import build_attention_mask

try:
    from torch.nn.attention.bias import causal_lower_right
except ImportError:
    causal_lower_right = None

_SDPA_GATHER_TOKEN_LIMIT = 1024
_ONLINE_CHUNK_TOKENS = 512


class OnlineSoftmax:
    """Accumulate blockwise attention using an online softmax normalizer.

    See Milakov and Gimelshein, https://arxiv.org/abs/1805.02867.
    """

    def __init__(self, query, kv_heads, scale, *, softcap: Optional[float] = None):
        self.shape = query.shape
        self.dtype = query.dtype
        groups = query.size(1) // kv_heads
        self.query = query.float().unflatten(1, (kv_heads, groups))
        self.scale = scale
        self.softcap = softcap
        self.maximum = self.query.new_full((*self.query.shape[:-1], 1), float("-inf"))
        self.denominator = torch.zeros_like(self.maximum)
        self.numerator = torch.zeros_like(self.query)
        self._initialized = False

    def add(self, key, value, allowed):
        scores = (self.query @ key.float().unsqueeze(2).transpose(-1, -2)) * self.scale
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        scores.masked_fill_(~allowed, float("-inf"))
        chunk_max = scores.amax(dim=-1, keepdim=True)
        if not self._initialized:
            safe = chunk_max.masked_fill(~chunk_max.isfinite(), 0)
            weights = (scores - safe).exp()
            self.maximum = chunk_max
            self.denominator = weights.sum(dim=-1, keepdim=True)
            self.numerator = weights @ value.float().unsqueeze(2)
            self._initialized = True
            return
        maximum = torch.maximum(self.maximum, chunk_max)
        safe = maximum.masked_fill(~maximum.isfinite(), 0)
        adjust = (self.maximum - safe).exp()
        weights = (scores - safe).exp()
        self.denominator = adjust * self.denominator + weights.sum(dim=-1, keepdim=True)
        self.numerator = adjust * self.numerator + weights @ value.float().unsqueeze(2)
        self.maximum = maximum

    def combine_ranks(self):
        global_max = self.maximum.clone()
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
        safe = global_max.masked_fill(~global_max.isfinite(), 0)
        scale = (self.maximum - safe).exp()
        self.denominator.mul_(scale)
        self.numerator.mul_(scale)
        dist.all_reduce(self.denominator)
        dist.all_reduce(self.numerator)

    def finish(self):
        tiny = torch.finfo(torch.float32).tiny
        return (self.numerator / self.denominator.clamp_min(tiny)).reshape(self.shape).to(self.dtype)


def _iter_page_chunks(cache: PagedKVCache, layer_idx: int, dtype: torch.dtype, chunk_tokens: int):
    length = cache.get_seq_length(layer_idx)
    if length == 0:
        return
    size = cache.pool.page_size
    pages = cache.tables.get(layer_idx, ())
    pages_per_chunk = max(1, (chunk_tokens + size - 1) // size)
    is_int8 = cache.pool.int8
    for start_page in range(0, len(pages), pages_per_chunk):
        group = pages[start_page : start_page + pages_per_chunk]
        if len(group) == 1:
            count = min(size, length - start_page * size)
            if count <= 0:
                break
            parts = tuple(tensor[..., :count, :] for tensor in group[0].tensors)
        else:
            slices = []
            for offset_idx, page in enumerate(group, start=start_page):
                count = min(size, length - offset_idx * size)
                if count <= 0:
                    break
                slices.append(tuple(tensor[..., :count, :] for tensor in page.tensors))
            if not slices:
                break
            parts = tuple(torch.cat(comp, dim=-2) for comp in zip(*slices))
        if is_int8:
            yield dequantize(parts[0], parts[1], dtype), dequantize(parts[2], parts[3], dtype)
        else:
            k_chunk, v_chunk = parts[0], parts[1]
            yield (
                k_chunk if k_chunk.dtype == dtype else k_chunk.to(dtype),
                v_chunk if v_chunk.dtype == dtype else v_chunk.to(dtype),
            )


def paged_attention(
    query, key, value, *, layer_idx, cache, cache_position,
    attention_mask, scale, metadata,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
):
    """Compute causal/tree attention over paged KV blocks."""
    if not isinstance(cache, PagedKVCache):
        raise TypeError("paged attention requires paged KV allocation")
    previous = cache.get_seq_length(layer_idx)
    logical_past = cache.get_logical_length(layer_idx)
    prefix_positions = None
    if sliding_window is not None and previous > 0 and hasattr(cache, "get_prefix_positions"):
        pos_list = cache.get_prefix_positions(layer_idx)
        if pos_list is not None:
            prefix_positions = torch.tensor(pos_list, device=query.device, dtype=torch.long)
    end = previous + key.size(-2)
    if attention_mask is not None and attention_mask.shape != (query.size(0), end):
        raise ValueError("attention_mask must cover every cached and current token")

    tree_mask = getattr(metadata, "tree_mask", None)
    use_sdpa = (
        softcap is None
        and end <= _SDPA_GATHER_TOKEN_LIMIT
        and not (query.device.type == "mps" and query.dtype == torch.bfloat16 and query.size(-2) > 1)
    )
    if use_sdpa:
        if tree_mask is None and attention_mask is None and sliding_window is None:
            cache.append(key, value, layer_idx)
            if end == 0:
                k_full, v_full = key, value
            else:
                k_full, v_full = next(_iter_page_chunks(cache, layer_idx, query.dtype, end))
            q_len = query.size(-2)
            enable_gqa = query.size(1) != k_full.size(1)
            if q_len == 1:
                return F.scaled_dot_product_attention(
                    query, k_full, v_full, is_causal=False, scale=scale, enable_gqa=enable_gqa,
                )
            if q_len == end:
                return F.scaled_dot_product_attention(
                    query, k_full, v_full, is_causal=True, scale=scale, enable_gqa=enable_gqa,
                )
            if causal_lower_right is not None:
                try:
                    bias = causal_lower_right(q_len, end)
                    return F.scaled_dot_product_attention(
                        query, k_full, v_full, attn_mask=bias, is_causal=False,
                        scale=scale, enable_gqa=enable_gqa,
                    )
                except (RuntimeError, NotImplementedError, TypeError):
                    pass
            allowed = build_attention_mask(
                past_length=previous,
                key_length=end,
                device=query.device,
                cache_position=cache_position,
                logical_past_length=logical_past,
            )
            return F.scaled_dot_product_attention(
                query, k_full, v_full, attn_mask=allowed, is_causal=False,
                scale=scale, enable_gqa=enable_gqa,
            )

        allowed = build_attention_mask(
            past_length=previous,
            key_length=end,
            device=query.device,
            cache_position=cache_position,
            attention_mask=attention_mask,
            sliding_window=sliding_window,
            metadata=metadata,
            logical_past_length=logical_past,
            prefix_positions=prefix_positions,
        )
        cache.append(key, value, layer_idx)
        if end == 0:
            k_full, v_full = key, value
        else:
            k_full, v_full = next(_iter_page_chunks(cache, layer_idx, query.dtype, end))
        enable_gqa = query.size(1) != k_full.size(1)
        if attention_mask is not None or tree_mask is not None:
            has_allowed = allowed.any(dim=-1, keepdim=True)
            safe_mask = allowed | ~has_allowed
            output = F.scaled_dot_product_attention(
                query, k_full, v_full, attn_mask=safe_mask, is_causal=False,
                scale=scale, enable_gqa=enable_gqa,
            )
            return output.masked_fill(~has_allowed, 0)
        return F.scaled_dot_product_attention(
            query, k_full, v_full, attn_mask=allowed, is_causal=False,
            scale=scale, enable_gqa=enable_gqa,
        )

    allowed_full = build_attention_mask(
        past_length=previous,
        key_length=end,
        device=query.device,
        cache_position=cache_position,
        attention_mask=attention_mask,
        sliding_window=sliding_window,
        metadata=metadata,
        logical_past_length=logical_past,
        prefix_positions=prefix_positions,
    )
    if allowed_full.ndim == 4:
        allowed_full = allowed_full.unsqueeze(1)
    cache.append(key, value, layer_idx)
    softmax = OnlineSoftmax(query, key.size(1), scale, softcap=softcap)
    start = 0
    for chunk_key, chunk_value in _iter_page_chunks(
        cache, layer_idx, query.dtype, _ONLINE_CHUNK_TOKENS
    ):
        stop = start + chunk_key.size(-2)
        softmax.add(chunk_key, chunk_value, allowed_full[..., start:stop])
        start = stop
    return softmax.finish()
