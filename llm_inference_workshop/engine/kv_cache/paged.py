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
        self._positions = {}
        self._dtype = None

    def get_seq_length(self, layer_idx=0):
        return self.lengths.get(layer_idx, 0)

    def get_logical_length(self, layer_idx=0):
        return self.get_seq_length(layer_idx) + self._evicted.get(layer_idx, 0)

    def get_prefix_positions(self, layer_idx=0) -> Optional[list[int]]:
        pos = self._positions.get(layer_idx)
        return None if pos is None else list(pos)

    def record_eviction(
        self, layer_idx, dropped, *, kept_positions: Optional[list[int]] = None,
    ):
        if dropped < 0:
            raise ValueError("dropped token count cannot be negative")
        seq_len = self.get_seq_length(layer_idx)
        if kept_positions is not None and len(kept_positions) > seq_len:
            raise ValueError("kept_positions exceeds stored sequence length")
        if dropped:
            if layer_idx not in self._positions:
                self._positions[layer_idx] = list(range(seq_len))
            if kept_positions is not None:
                prefix_len = seq_len - len(kept_positions)
                self._positions[layer_idx] = (
                    self._positions[layer_idx][:prefix_len] + [int(p) for p in kept_positions]
                )
            self._evicted[layer_idx] = self._evicted.get(layer_idx, 0) + dropped

    def _append_parts(self, parts, layer_idx):
        pages = self.tables.setdefault(layer_idx, [])
        size = self.pool.page_size
        length = self.get_seq_length(layer_idx)
        total = parts[0].size(-2)
        if total > 0 and layer_idx in self._positions:
            start_pos = length + self._evicted.get(layer_idx, 0)
            self._positions[layer_idx].extend(range(start_pos, start_pos + total))
        cursor = 0
        while cursor < total:
            offset = length % size
            count = min(size - offset, total - cursor)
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

    def append(self, key, value, layer_idx):
        self._dtype = key.dtype
        if key.size(-2) == 0:
            self.tables.setdefault(layer_idx, [])
            return
        parts = (*quantize(key), *quantize(value)) if self.pool.int8 else (key, value)
        self._append_parts(parts, layer_idx)

    def _gather_raw_parts(self, layer_idx: int, *, keys_only: bool = False):
        length = self.get_seq_length(layer_idx)
        size = self.pool.page_size
        pages = self.tables.get(layer_idx, ())
        end_idx = 2 if keys_only else 4
        if len(pages) == 1:
            return tuple(tensor[..., :length, :] for tensor in pages[0].tensors[:end_idx])
        slices = [
            tuple(tensor[..., : min(size, length - index * size), :] for tensor in page.tensors[:end_idx])
            for index, page in enumerate(pages)
        ]
        return tuple(torch.cat(comp, dim=-2) for comp in zip(*slices))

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
        if key.size(-2) == 0:
            if self.get_seq_length(layer_idx) == 0:
                return key, value
        else:
            self.append(key, value, layer_idx)
        if self.pool.int8:
            k_data, k_scale, v_data, v_scale = self._gather_raw_parts(layer_idx)
            return dequantize(k_data, k_scale, key.dtype), dequantize(v_data, v_scale, value.dtype)
        keys, values = zip(*self.blocks(layer_idx, key.dtype))
        return torch.cat(keys, dim=-2), torch.cat(values, dim=-2)

    def fork(self, length):
        if not 0 <= length <= min(self.lengths.values(), default=0):
            raise ValueError("prefix length must be within the stored sequence")
        child = PagedKVCache(self.pool)
        child._dtype = self._dtype
        if length:
            stored_lengths = set(self.lengths.values())
            non_ragged = len(stored_lengths) == 1
            orig_len = next(iter(stored_lengths)) if non_ragged else None
            count = (length + self.pool.page_size - 1) // self.pool.page_size
            for layer, table in self.tables.items():
                child.tables[layer] = table[:count]
                child.lengths[layer] = length
                for page in child.tables[layer]:
                    page.refs += 1
            if non_ragged:
                if length == orig_len:
                    if self._evicted:
                        child._evicted = dict(self._evicted)
                    if self._positions:
                        child._positions = {layer: list(pos) for layer, pos in self._positions.items()}
                else:
                    if self._positions:
                        child._positions = {layer: list(pos[:length]) for layer, pos in self._positions.items()}
                    if self._evicted:
                        for layer, ev in self._evicted.items():
                            if layer in child._positions and len(child._positions[layer]) == length:
                                new_ev = max(0, (child._positions[layer][-1] + 1) - length)
                                if new_ev:
                                    child._evicted[layer] = new_ev
                            else:
                                child._evicted[layer] = ev
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                child._inkling2_conv = conv.fork(length)
        return child

    def truncate(self, length):
        if length > 0 and self.lengths and all(stored == length for stored in self.lengths.values()):
            return
        evicted = dict(self._evicted) if length > 0 else {}
        positions = (
            {layer: pos[:length] for layer, pos in self._positions.items()}
            if length > 0 and self._positions else {}
        )
        child = self.fork(length)
        self.close()
        self.tables, self.lengths = child.tables, child.lengths
        self._evicted = evicted
        self._positions = positions
        self._dtype = child._dtype
        conv = getattr(child, "_inkling2_conv", None)
        if conv is not None:
            self._inkling2_conv = conv
        else:
            self.__dict__.pop("_inkling2_conv", None)

    def truncate_suffix(self, drop_count: int) -> None:
        """Discard ``drop_count`` trailing tokens per layer (safe for ragged per-layer lengths)."""
        if drop_count < 0:
            raise ValueError("drop_count must be non-negative")
        if drop_count == 0:
            return
        if not self.tables:
            raise ValueError("cannot truncate an empty cache")
        if any(self.lengths.get(layer, 0) < drop_count for layer in self.tables):
            raise ValueError("drop_count exceeds stored cache length")
        if all(self.lengths.get(layer, 0) == drop_count for layer in self.tables):
            self.close()
            return
        size = self.pool.page_size
        for layer in list(self.tables):
            pages = self.tables[layer]
            new_len = self.lengths[layer] - drop_count
            if new_len == 0:
                for page in pages:
                    self.pool.release(layer, page)
                self.tables.pop(layer, None)
                self.lengths.pop(layer, None)
                self._positions.pop(layer, None)
            else:
                need_pages = (new_len + size - 1) // size
                for page in pages[need_pages:]:
                    self.pool.release(layer, page)
                self.tables[layer] = pages[:need_pages]
                self.lengths[layer] = new_len
                if layer in self._positions:
                    self._positions[layer] = self._positions[layer][:new_len]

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
        size = self.pool.page_size
        start_page = base_len // size
        page_base = start_page * size
        local_offsets = [base_len - page_base + o for o in keep_offsets]
        gather_idx = None
        kept_by_layer = {}
        for layer_idx in list(self.tables):
            stored = self.get_seq_length(layer_idx)
            if base_len > stored or keep_offsets[-1] >= stored - base_len:
                raise ValueError("keep_offsets exceed the stored cache length")
            pages = self.tables[layer_idx]
            suffix_pages = pages[start_page:]
            dev = suffix_pages[0].tensors[0].device
            if gather_idx is None or gather_idx.device != dev:
                gather_idx = torch.tensor(local_offsets, device=dev, dtype=torch.long)
            if len(suffix_pages) == 1:
                count = stored - page_base
                raw_parts = tuple(tensor[..., :count, :] for tensor in suffix_pages[0].tensors)
            else:
                slices = [
                    tuple(
                        tensor[..., : min(size, stored - idx * size), :]
                        for tensor in page.tensors
                    )
                    for idx, page in enumerate(suffix_pages, start=start_page)
                ]
                raw_parts = tuple(torch.cat(comp, dim=-2) for comp in zip(*slices))
            if self.pool.int8:
                k_data = raw_parts[0].index_select(-2, gather_idx)
                k_scale = raw_parts[1].index_select(-2, gather_idx)
                v_data = raw_parts[2].index_select(-2, gather_idx)
                v_scale = raw_parts[3].index_select(-2, gather_idx)
                kept_by_layer[layer_idx] = (
                    dequantize(k_data, k_scale, dtype),
                    dequantize(v_data, v_scale, dtype),
                )
            else:
                kept_by_layer[layer_idx] = (
                    raw_parts[0].index_select(-2, gather_idx),
                    raw_parts[1].index_select(-2, gather_idx),
                )
        self.truncate(base_len)
        for layer_idx, (kept_k, kept_v) in kept_by_layer.items():
            self.append(kept_k, kept_v, layer_idx)

    def compact_suffix_tail(self, suffix_len: int, keep_offsets: list[int]) -> None:
        """Compact accepted tree tokens within the trailing ``suffix_len`` tokens per layer."""
        if suffix_len < 0 or any(offset < 0 for offset in keep_offsets):
            raise ValueError("suffix_len and keep_offsets must be non-negative")
        if not self.tables:
            if suffix_len or keep_offsets:
                raise ValueError("cannot compact an empty cache")
            return
        if not keep_offsets:
            self.truncate_suffix(suffix_len)
            return
        if len(set(keep_offsets)) != len(keep_offsets) or any(a >= b for a, b in zip(keep_offsets, keep_offsets[1:])):
            raise ValueError("keep_offsets must be strictly increasing")
        if any(self.get_seq_length(layer) < suffix_len for layer in self.tables) or keep_offsets[-1] >= suffix_len:
            raise ValueError("keep_offsets exceed the stored cache length")
        if keep_offsets == list(range(len(keep_offsets))):
            self.truncate_suffix(suffix_len - len(keep_offsets))
            return
        size = self.pool.page_size
        gather_cache = {}
        kept_by_layer = {}
        for layer_idx in list(self.tables):
            stored = self.get_seq_length(layer_idx)
            base_len = stored - suffix_len
            start_page = base_len // size
            page_base = start_page * size
            pages = self.tables[layer_idx]
            suffix_pages = pages[start_page:]
            dev = suffix_pages[0].tensors[0].device
            cache_key = (page_base, base_len, dev)
            gather_idx = gather_cache.get(cache_key)
            if gather_idx is None:
                local_offsets = [base_len - page_base + o for o in keep_offsets]
                gather_idx = torch.tensor(local_offsets, device=dev, dtype=torch.long)
                gather_cache[cache_key] = gather_idx
            if len(suffix_pages) == 1:
                count = stored - page_base
                raw_parts = tuple(tensor[..., :count, :] for tensor in suffix_pages[0].tensors)
            else:
                slices = [
                    tuple(
                        tensor[..., : min(size, stored - idx * size), :]
                        for tensor in page.tensors
                    )
                    for idx, page in enumerate(suffix_pages, start=start_page)
                ]
                raw_parts = tuple(torch.cat(comp, dim=-2) for comp in zip(*slices))
            kept_by_layer[layer_idx] = (
                base_len,
                tuple(part.index_select(-2, gather_idx) for part in raw_parts),
            )
        for layer_idx, (base_len, kept_parts) in kept_by_layer.items():
            pages = self.tables[layer_idx]
            need_pages = (base_len + size - 1) // size
            for page in pages[need_pages:]:
                self.pool.release(layer_idx, page)
            self.tables[layer_idx] = pages[:need_pages]
            self.lengths[layer_idx] = base_len
            if layer_idx in self._positions:
                self._positions[layer_idx] = self._positions[layer_idx][:base_len]
            self._append_parts(kept_parts, layer_idx)

    def get_keys(self, layer_idx: int, *, dtype: Optional[torch.dtype] = None):
        if self.get_seq_length(layer_idx) == 0:
            return None
        target_dtype = dtype or self._dtype or torch.float32
        if self.pool.int8:
            k_data, k_scale = self._gather_raw_parts(layer_idx, keys_only=True)
            return dequantize(k_data, k_scale, target_dtype)
        keys = [k for k, _ in self.blocks(layer_idx, target_dtype)]
        return torch.cat(keys, dim=-2)

    def keep_sink_window(self, layer_idx: int, sink_tokens: int, window_tokens: int) -> int:
        """Retain ``[:sink_tokens]`` and ``[stored - window_tokens:]`` directly (CoW-safe)."""
        if sink_tokens < 1 or window_tokens < 1:
            raise ValueError("sink_tokens and window_tokens must be positive")
        stored = self.get_seq_length(layer_idx)
        limit = sink_tokens + window_tokens
        if stored <= limit:
            return 0
        dropped = stored - limit
        tail_start = stored - window_tokens
        size = self.pool.page_size
        pages = self.tables[layer_idx]
        need_pages = (limit + size - 1) // size
        start_p = tail_start // size
        end_p = (stored - 1) // size
        if start_p == end_p:
            lo = tail_start - start_p * size
            hi = stored - start_p * size
            tail_parts = tuple(t[..., lo:hi, :].clone() for t in pages[start_p].tensors)
        else:
            tail_slices = [
                tuple(
                    t[..., max(0, tail_start - p_idx * size):min(size, stored - p_idx * size), :]
                    for t in pages[p_idx].tensors
                )
                for p_idx in range(start_p, end_p + 1)
            ]
            tail_parts = tuple(torch.cat(comp, dim=-2) for comp in zip(*tail_slices))
        for page in pages[need_pages:]:
            self.pool.release(layer_idx, page)
        pages = pages[:need_pages]
        tail_cursor = 0
        first_tail_page = sink_tokens // size
        for p_i in range(first_tail_page, need_pages):
            page_start = p_i * size
            offset = max(0, sink_tokens - page_start)
            count = min(size, limit - page_start) - offset
            page = pages[p_i]
            if page.refs > 1:
                self.pool.make_room(layer_idx)
                if page.refs > 1:
                    replacement = self.pool.acquire(layer_idx, tail_parts)
                    if offset > 0:
                        for dest, src in zip(replacement.tensors, page.tensors):
                            dest[..., :offset, :].copy_(src[..., :offset, :])
                    self.pool.release(layer_idx, page)
                    page = replacement
                    pages[p_i] = page
            for dest, src in zip(page.tensors, tail_parts):
                dest[..., offset:offset + count, :].copy_(src[..., tail_cursor:tail_cursor + count, :])
            tail_cursor += count
        self.tables[layer_idx] = pages
        self.lengths[layer_idx] = limit
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = base_pos[:sink_tokens] + base_pos[tail_start:]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def keep_indices(self, layer_idx: int, indices) -> int:
        """Compact ``layer_idx`` pages down to ``indices`` (CoW-safe, zero double-quant)."""
        stored = self.get_seq_length(layer_idx)
        kept_idx = validate_keep_indices(indices, stored)
        if stored == 0 or len(kept_idx) == stored:
            return 0
        dropped = stored - len(kept_idx)
        if not kept_idx:
            for page in self.tables.pop(layer_idx, ()):
                self.pool.release(layer_idx, page)
            self.lengths.pop(layer_idx, None)
            self._positions[layer_idx] = []
            self.record_eviction(layer_idx, dropped)
            return dropped
        size = self.pool.page_size
        pages = self.tables[layer_idx]
        selected_pages: list[int] = []
        remapped: list[int] = []
        cur_page = -1
        cur_base = 0
        for idx in kept_idx:
            p_idx = idx // size
            if p_idx != cur_page:
                if cur_page >= 0:
                    cur_base += min(size, stored - cur_page * size)
                cur_page = p_idx
                selected_pages.append(p_idx)
            remapped.append(cur_base + (idx - p_idx * size))
        if len(selected_pages) == 1:
            p_idx = selected_pages[0]
            p_len = min(size, stored - p_idx * size)
            dev = pages[p_idx].tensors[0].device
            gather = torch.tensor(remapped, device=dev, dtype=torch.long)
            kept_parts = tuple(t[..., :p_len, :].index_select(-2, gather) for t in pages[p_idx].tensors)
        else:
            slices = [
                tuple(t[..., : min(size, stored - p_idx * size), :] for t in pages[p_idx].tensors)
                for p_idx in selected_pages
            ]
            cat_parts = tuple(torch.cat(comp, dim=-2) for comp in zip(*slices))
            dev = cat_parts[0].device
            gather = torch.tensor(remapped, device=dev, dtype=torch.long)
            kept_parts = tuple(t.index_select(-2, gather) for t in cat_parts)
        new_len = len(kept_idx)
        need_pages = (new_len + size - 1) // size
        for page in pages[need_pages:]:
            self.pool.release(layer_idx, page)
        pages = pages[:need_pages]
        for p_i in range(need_pages):
            page = pages[p_i]
            if page.refs > 1:
                self.pool.make_room(layer_idx)
                if page.refs > 1:
                    replacement = self.pool.acquire(layer_idx, kept_parts)
                    self.pool.release(layer_idx, page)
                    page = replacement
                    pages[p_i] = page
            start = p_i * size
            count = min(size, new_len - start)
            for dest, src in zip(page.tensors, kept_parts):
                dest[..., :count, :].copy_(src[..., start:start + count, :])
        self.tables[layer_idx] = pages
        self.lengths[layer_idx] = new_len
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = [base_pos[i] for i in kept_idx]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def close(self):
        for layer, pages in self.tables.items():
            for page in pages:
                self.pool.release(layer, page)
        self.tables.clear()
        self.lengths.clear()
        self._evicted.clear()
        self._positions.clear()
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.close()
            self.__dict__.pop("_inkling2_conv", None)
