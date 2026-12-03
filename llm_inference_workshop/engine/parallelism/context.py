"""Exact causal attention with KV positions split across distributed ranks."""

import torch
import torch.distributed as dist

from ..attention.online import OnlineSoftmax
from ..kv_cache.contiguous import ContiguousKVCache


class ContextKVCache(ContiguousKVCache):
    def __init__(self):
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise ValueError("context parallelism requires at least two torchrun ranks")
        super().__init__()
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.lengths = {}

    def get_seq_length(self, layer_idx=0):
        return self.lengths.get(layer_idx, 0)

    def get_logical_length(self, layer_idx=0):
        return self.get_seq_length(layer_idx)

    def update(self, key, value, layer_idx):
        start = self.get_seq_length(layer_idx)
        offset = (self.rank - start) % self.world
        self.lengths[layer_idx] = start + key.size(-2)
        return super().update(key[..., offset::self.world, :], value[..., offset::self.world, :], layer_idx)

    def truncate(self, length):
        if not 0 <= length <= min(self.lengths.values(), default=0):
            raise ValueError("cache length must be within the stored sequence")
        if length == 0:
            self.close()
            return
        local = max(0, (length + self.world - 1 - self.rank) // self.world)
        self._layers = {
            layer: (key[..., :local, :], value[..., :local, :])
            for layer, (key, value) in self._layers.items()
        }
        self.lengths = dict.fromkeys(self.lengths, length)

    def fork(self, length):
        child = ContextKVCache()
        child._layers = dict(self._layers)
        child.lengths = dict(self.lengths)
        child.truncate(length)
        if length > 0:
            shared = set(child._layers.keys())
            self._shared.update(shared)
            child._shared.update(shared)
        return child

    def close(self):
        super().close()
        self.lengths.clear()


def context_attention(query, key, value, *, layer_idx, cache, cache_position,
                      attention_mask, scale, metadata,
                      sliding_window=None, softcap=None):
    start = cache.get_seq_length(layer_idx)
    key, value = cache.update(key, value, layer_idx)
    softmax = OnlineSoftmax(query, key.size(1), scale, softcap=softcap)
    if key.size(-2):
        slots = cache.rank + torch.arange(key.size(-2), device=query.device) * cache.world
        query_slots = torch.arange(start, start + query.size(-2), device=query.device)
        allowed = slots <= query_slots[:, None]
        if sliding_window is not None:
            allowed = allowed & ((query_slots[:, None] - slots) < sliding_window)
        if attention_mask is not None:
            allowed = allowed & attention_mask.index_select(1, slots)[:, None, None, None, :].bool()
        softmax.add(key, value, allowed)
    softmax.combine_ranks()
    return softmax.finish()
