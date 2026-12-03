"""Streaming softmax for paged and context-sharded attention."""

from typing import Optional

import torch
import torch.distributed as dist

from ..kv_cache.paged import PagedKVCache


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

    def add(self, key, value, allowed):
        scores = (self.query @ key.float().unsqueeze(2).transpose(-1, -2)) * self.scale
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        scores.masked_fill_(~allowed, float("-inf"))
        maximum = torch.maximum(self.maximum, scores.amax(dim=-1, keepdim=True))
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


def paged_attention(
    query, key, value, *, layer_idx, cache, cache_position,
    attention_mask, scale, metadata,
    sliding_window: Optional[int] = None, softcap: Optional[float] = None,
):
    """Compute causal attention one physical KV page at a time."""
    if not isinstance(cache, PagedKVCache):
        raise TypeError("paged attention requires paged KV allocation")
    if sliding_window is not None and sliding_window < 1:
        raise ValueError("sliding_window must be positive")
    previous = cache.get_seq_length(layer_idx)
    end = previous + key.size(-2)
    if attention_mask is not None and attention_mask.shape != (query.size(0), end):
        raise ValueError("attention_mask must cover every cached and current token")
    cache.append(key, value, layer_idx)
    query_slots = torch.arange(previous, end, device=query.device)
    softmax = OnlineSoftmax(query, key.size(1), scale, softcap=softcap)
    start = 0
    for page_key, page_value in cache.blocks(layer_idx, query.dtype):
        stop = start + page_key.size(-2)
        slots = torch.arange(start, stop, device=query.device)
        allowed = slots <= query_slots[:, None]
        if sliding_window is not None:
            allowed = allowed & ((query_slots[:, None] - slots) < sliding_window)
        if attention_mask is not None:
            allowed = allowed & attention_mask[:, None, None, None, start:stop].bool()
        softmax.add(page_key, page_value, allowed)
        start = stop
    return softmax.finish()
