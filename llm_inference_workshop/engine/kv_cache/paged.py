"""Reference-counted, fixed-size KV pages shared by request block tables."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch

from ..compression.kv import dequantize, quantize
from .contiguous import validate_keep_indices


@dataclass(eq=False)
class Page:
    tensors: tuple
    refs: int = 1


class PagePool:
    """Capacity counts physical pages per layer; free storage is reused."""

    def __init__(self, page_size, capacity, *, int8=False):
        self.page_size = page_size
        self.capacity = capacity
        self.int8 = int8
        self.live = defaultdict(int)
        self.free = defaultdict(list)
        self.evict = lambda: False

    def make_room(self, layer):
        while self.live[layer] == self.capacity and self.evict():
            pass

    def acquire(self, layer, parts):
        self.make_room(layer)
        if self.live[layer] >= self.capacity:
            raise RuntimeError("KV page pool is exhausted")
        if self.free[layer]:
            page = self.free[layer].pop()
            page.refs = 1
        else:
            page = Page(tuple(
                part.new_empty((*part.shape[:-2], self.page_size, part.size(-1)))
                for part in parts
            ))
        self.live[layer] += 1
        return page

    def release(self, layer, page):
        page.refs -= 1
        if page.refs == 0:
            self.live[layer] -= 1
            self.free[layer].append(page)


class PagedKVCache:
    def __init__(self, pool):
        self.pool = pool
        self.tables = {}
        self.lengths = {}
        self._evicted = {}
        self._dtype = None

    def get_seq_length(self, layer_idx=0):
        return self.lengths.get(layer_idx, 0)

    def get_logical_length(self, layer_idx=0):
        return self.get_seq_length(layer_idx) + self._evicted.get(layer_idx, 0)

    def record_eviction(self, layer_idx, dropped):
        if dropped < 0:
            raise ValueError("dropped token count cannot be negative")
        if dropped:
            self._evicted[layer_idx] = self._evicted.get(layer_idx, 0) + dropped

    def append(self, key, value, layer_idx):
        self._dtype = key.dtype
        pages = self.tables.setdefault(layer_idx, [])
        size = self.pool.page_size
        length = self.get_seq_length(layer_idx)
        parts = (*quantize(key), *quantize(value)) if self.pool.int8 else (key, value)
        cursor = 0
        while cursor < key.size(-2):
            offset = length % size
            count = min(size - offset, key.size(-2) - cursor)
            if not offset:
                pages.append(self.pool.acquire(layer_idx, parts))
            elif pages[-1].refs > 1:
                # Eviction can make the tail exclusive and avoid a copy.
                self.pool.make_room(layer_idx)
                tail = pages[-1]
                if tail.refs > 1:
                    replacement = self.pool.acquire(layer_idx, parts)
                    for dest, src in zip(replacement.tensors, tail.tensors):
                        dest[..., :offset, :].copy_(src[..., :offset, :])
                    self.pool.release(layer_idx, tail)
                    pages[-1] = replacement
            for dest, src in zip(pages[-1].tensors, parts):
                dest[..., offset:offset + count, :].copy_(src[..., cursor:cursor + count, :])
            cursor += count
            length += count
            self.lengths[layer_idx] = length

    def blocks(self, layer_idx, dtype):
        length = self.get_seq_length(layer_idx)
        size = self.pool.page_size
        for index, page in enumerate(self.tables.get(layer_idx, ())):
            count = min(size, length - index * size)
            parts = tuple(tensor[..., :count, :] for tensor in page.tensors)
            yield ((dequantize(*parts[:2], dtype), dequantize(*parts[2:], dtype))
                   if self.pool.int8 else parts)

    def update(self, key, value, layer_idx):
        """Gather a dense view for attention backends without a page table."""
        self.append(key, value, layer_idx)
        keys, values = zip(*self.blocks(layer_idx, key.dtype))
        return torch.cat(keys, dim=-2), torch.cat(values, dim=-2)

    def fork(self, length):
        if not 0 <= length <= min(self.lengths.values(), default=0):
            raise ValueError("prefix length must be within the stored sequence")
        child = PagedKVCache(self.pool)
        if length:
            count = (length + self.pool.page_size - 1) // self.pool.page_size
            for layer, table in self.tables.items():
                child.tables[layer] = table[:count]
                child.lengths[layer] = length
                for page in child.tables[layer]:
                    page.refs += 1
            if self._evicted and all(stored == length for stored in self.lengths.values()):
                child._evicted = dict(self._evicted)
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                child._inkling2_conv = conv.fork(length)
        return child

    def truncate(self, length):
        evicted = dict(self._evicted) if length > 0 else {}
        child = self.fork(length)
        self.close()
        self.tables, self.lengths = child.tables, child.lengths
        self._evicted = evicted
        conv = getattr(child, "_inkling2_conv", None)
        if conv is not None:
            self._inkling2_conv = conv
        else:
            self.__dict__.pop("_inkling2_conv", None)

    def compact_suffix(self, base_len: int, keep_offsets: list[int]) -> None:
        if base_len < 0 or any(offset < 0 for offset in keep_offsets):
            raise ValueError("base_len and keep_offsets must be non-negative")
        if not self.tables:
            if base_len or keep_offsets:
                raise ValueError("cannot compact an empty cache")
            return
        if not keep_offsets:
            self.truncate(base_len)
            return
        if keep_offsets == list(range(len(keep_offsets))):
            self.truncate(base_len + len(keep_offsets))
            return
        if len(set(keep_offsets)) != len(keep_offsets) or any(a >= b for a, b in zip(keep_offsets, keep_offsets[1:])):
            raise ValueError("keep_offsets must be strictly increasing")
        dtype = self._dtype or torch.float32
        kept_by_layer = {}
        for layer_idx in list(self.tables):
            stored = self.get_seq_length(layer_idx)
            if base_len > stored or keep_offsets[-1] >= stored - base_len:
                raise ValueError("keep_offsets exceed the stored cache length")
            keys, values = zip(*self.blocks(layer_idx, dtype))
            full_k = torch.cat(keys, dim=-2)
            full_v = torch.cat(values, dim=-2)
            gather_idx = torch.tensor([base_len + o for o in keep_offsets], device=full_k.device, dtype=torch.long)
            kept_by_layer[layer_idx] = (
                full_k.index_select(-2, gather_idx),
                full_v.index_select(-2, gather_idx),
            )
        self.truncate(base_len)
        for layer_idx, (kept_k, kept_v) in kept_by_layer.items():
            self.append(kept_k, kept_v, layer_idx)

    def get_keys(self, layer_idx: int, *, dtype: Optional[torch.dtype] = None):
        if self.get_seq_length(layer_idx) == 0:
            return None
        target_dtype = dtype or self._dtype or torch.float32
        keys = [k for k, _ in self.blocks(layer_idx, target_dtype)]
        return torch.cat(keys, dim=-2)

    def keep_indices(self, layer_idx: int, indices) -> int:
        """Compact ``layer_idx`` pages down to ``indices`` (CoW-safe) and record eviction."""
        stored = self.get_seq_length(layer_idx)
        kept_idx = validate_keep_indices(indices, stored)
        if stored == 0 or kept_idx == list(range(stored)):
            return 0
        dropped = stored - len(kept_idx)
        dtype = self._dtype or torch.float32
        kept_k = kept_v = None
        if kept_idx:
            keys, values = zip(*self.blocks(layer_idx, dtype))
            full_k = torch.cat(keys, dim=-2)
            full_v = torch.cat(values, dim=-2)
            gather = torch.tensor(kept_idx, device=full_k.device, dtype=torch.long)
            kept_k = full_k.index_select(-2, gather)
            kept_v = full_v.index_select(-2, gather)
        for page in self.tables.pop(layer_idx, ()):
            self.pool.release(layer_idx, page)
        self.lengths.pop(layer_idx, None)
        if kept_idx:
            self.append(kept_k, kept_v, layer_idx)
        self.record_eviction(layer_idx, dropped)
        return dropped

    def close(self):
        for layer, pages in self.tables.items():
            for page in pages:
                self.pool.release(layer, page)
        self.tables.clear()
        self.lengths.clear()
        self._evicted.clear()
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.close()
            self.__dict__.pop("_inkling2_conv", None)
