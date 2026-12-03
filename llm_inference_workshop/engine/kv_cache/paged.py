"""Reference-counted, fixed-size KV pages shared by request block tables."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from ..compression.kv import dequantize, quantize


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
