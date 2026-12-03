"""Symmetric INT8 KV storage with one scale per token and head."""

from typing import Optional

import torch

from ..kv_cache.contiguous import ContiguousKVCache, validate_keep_indices


def quantize(tensor):
    data = tensor.float()
    scale = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (data / scale).round().clamp(-127, 127).to(torch.int8), scale


def dequantize(data, scale, dtype):
    return (data.float() * scale).to(dtype)


class QuantizedKVCache(ContiguousKVCache):
    def update(self, key, value, layer_idx):
        if key.size(-2) == 0:
            if layer_idx in self._layers:
                parts = self._layers[layer_idx]
                return dequantize(*parts[:2], key.dtype), dequantize(*parts[2:], value.dtype)
            return key, value
        key_data, key_scale = quantize(key)
        value_data, value_scale = quantize(value)
        incoming = (key_data, key_scale, value_data, value_scale)
        previous = self._layers.get(layer_idx)
        past = 0 if previous is None else previous[0].size(-2)
        end = past + key.size(-2)
        buf = self._buffers.get(layer_idx)
        shape_ok = (
            previous is not None
            and buf is not None
            and len(buf) == 4
            and all(
                prev_part.shape[:-2] == new_part.shape[:-2]
                and prev_part.size(-1) == new_part.size(-1)
                and prev_part.dtype == new_part.dtype
                and prev_part.device == new_part.device
                for prev_part, new_part in zip(previous, incoming)
            )
        )
        can_reuse = (
            layer_idx not in self._shared
            and shape_ok
            and all(
                prev_part.untyped_storage().data_ptr() == buf_part.untyped_storage().data_ptr()
                for prev_part, buf_part in zip(previous, buf)
            )
            and end <= buf[0].size(-2)
        )
        if can_reuse:
            buf_parts = buf
        else:
            prev_cap = buf[0].size(-2) if shape_ok else 0
            target_cap = prev_cap * 2 if end > prev_cap else prev_cap
            capacity = max(end, target_cap, 64)
            buf_parts = tuple(
                torch.empty((*part.shape[:-2], capacity, part.size(-1)), dtype=part.dtype, device=part.device)
                for part in incoming
            )
            if previous is not None and past > 0:
                for dst, src in zip(buf_parts, previous):
                    dst[..., :past, :].copy_(src)
            self._buffers[layer_idx] = buf_parts
            self._shared.discard(layer_idx)
        for dst, src in zip(buf_parts, incoming):
            dst[..., past:end, :].copy_(src)
        parts = tuple(dst[..., :end, :] for dst in buf_parts)
        self._layers[layer_idx] = parts
        return dequantize(*parts[:2], key.dtype), dequantize(*parts[2:], value.dtype)

    def truncate(self, length):
        if length < 0 or any(length > pieces[0].size(-2) for pieces in self._layers.values()):
            raise ValueError("cache length must be within the stored sequence")
        if not self._layers and length:
            raise ValueError("cannot extend an empty cache")
        if length == 0:
            self.close()
        else:
            self._layers = {
                layer: tuple(part[..., :length, :] for part in pieces)
                for layer, pieces in self._layers.items()
            }
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                conv.truncate(length)

    def compact_suffix(self, base_len: int, keep_offsets: list[int]) -> None:
        if base_len < 0 or any(offset < 0 for offset in keep_offsets):
            raise ValueError("base_len and keep_offsets must be non-negative")
        if not self._layers:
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
        end = base_len + len(keep_offsets)
        for layer_idx, pieces in list(self._layers.items()):
            stored = pieces[0].size(-2)
            if base_len > stored or keep_offsets[-1] >= stored - base_len:
                raise ValueError("keep_offsets exceed the stored cache length")
            gather_idx = torch.tensor([base_len + o for o in keep_offsets], device=pieces[0].device, dtype=torch.long)
            kept_pieces = tuple(part.index_select(-2, gather_idx) for part in pieces)
            buf = self._buffers.get(layer_idx)
            can_reuse = (
                layer_idx not in self._shared
                and buf is not None
                and all(
                    part.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                    for part, b in zip(pieces, buf)
                )
                and end <= buf[0].size(-2)
            )
            if can_reuse:
                buf_parts = buf
            else:
                cap = max(end, 64)
                buf_parts = tuple(
                    torch.empty((*part.shape[:-2], cap, part.size(-1)), dtype=part.dtype, device=part.device)
                    for part in pieces
                )
                if base_len > 0:
                    for dst, src in zip(buf_parts, pieces):
                        dst[..., :base_len, :].copy_(src[..., :base_len, :])
                self._buffers[layer_idx] = buf_parts
                self._shared.discard(layer_idx)
            for dst, kept in zip(buf_parts, kept_pieces):
                dst[..., base_len:end, :].copy_(kept)
            self._layers[layer_idx] = tuple(dst[..., :end, :] for dst in buf_parts)

    def get_keys(self, layer_idx: int, *, dtype: Optional[torch.dtype] = None):
        pieces = self._layers.get(layer_idx)
        if pieces is None:
            return None
        return dequantize(*pieces[:2], dtype or torch.float32)

    def keep_indices(self, layer_idx: int, indices) -> int:
        """Retain only ``indices`` at ``layer_idx`` across quantized pieces (CoW-safe)."""
        stored = self.get_seq_length(layer_idx)
        kept_idx = validate_keep_indices(indices, stored)
        if stored == 0 or kept_idx == list(range(stored)):
            return 0
        dropped = stored - len(kept_idx)
        if not kept_idx:
            self._layers.pop(layer_idx, None)
            self._buffers.pop(layer_idx, None)
            self._shared.discard(layer_idx)
            self.record_eviction(layer_idx, dropped)
            return dropped
        pieces = self._layers[layer_idx]
        gather = torch.tensor(kept_idx, device=pieces[0].device, dtype=torch.long)
        kept_pieces = tuple(part.index_select(-2, gather) for part in pieces)
        end = kept_pieces[0].size(-2)
        buf = self._buffers.get(layer_idx)
        can_reuse = (
            layer_idx not in self._shared
            and buf is not None
            and all(
                part.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                for part, b in zip(pieces, buf)
            )
            and end <= buf[0].size(-2)
        )
        if can_reuse:
            buf_parts = buf
        else:
            cap = max(end, 64)
            buf_parts = tuple(
                torch.empty((*part.shape[:-2], cap, part.size(-1)), dtype=part.dtype, device=part.device)
                for part in pieces
            )
            self._buffers[layer_idx] = buf_parts
            self._shared.discard(layer_idx)
        for dst, kept in zip(buf_parts, kept_pieces):
            dst[..., :end, :].copy_(kept)
        self._layers[layer_idx] = tuple(dst[..., :end, :] for dst in buf_parts)
        self.record_eviction(layer_idx, dropped)
        return dropped

    def fork(self, length):
        child = QuantizedKVCache()
        child._layers = dict(self._layers)
        if length > 0 and self._evicted and all(p[0].size(-2) == length for p in self._layers.values()):
            child._evicted = dict(self._evicted)
        child.truncate(length)
        if length > 0:
            shared = set(child._layers.keys())
            self._shared.update(shared)
            child._shared.update(shared)
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                child._inkling2_conv = conv.fork(length)
        return child
