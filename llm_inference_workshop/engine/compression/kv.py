"""Symmetric INT8 KV storage with one scale per token and head."""

from typing import Optional

import torch

from ..kv_cache.contiguous import ContiguousKVCache, validate_keep_indices


def _maybe_compile(fn):
    try:
        return torch.compile(fn, dynamic=True)
    except Exception:
        return fn


def _quantize_impl(tensor):
    data = tensor.float()
    scale_dtype = tensor.dtype if tensor.dtype in (torch.bfloat16, torch.float32) else torch.float32
    tiny = torch.finfo(scale_dtype).tiny
    scale_fp32 = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(tiny)
    q = (data / scale_fp32).round().clamp(-127, 127).to(torch.int8)
    scale = scale_fp32 if scale_dtype == torch.float32 else scale_fp32.to(scale_dtype)
    return q, scale


def _dequantize_impl(data, scale, dtype):
    scale_t = scale if scale.dtype == dtype else scale.to(dtype)
    return data.to(dtype) * scale_t


_compiled_kv_quantize = _maybe_compile(_quantize_impl)
_compiled_kv_dequantize = _maybe_compile(_dequantize_impl)


def quantize(tensor):
    if tensor.is_cuda:
        return _compiled_kv_quantize(tensor)
    return _quantize_impl(tensor)


def dequantize(data, scale, dtype):
    if data.is_cuda:
        return _compiled_kv_dequantize(data, scale, dtype)
    return _dequantize_impl(data, scale, dtype)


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
        if layer_idx in self._positions:
            start_pos = past + self._evicted.get(layer_idx, 0)
            self._positions[layer_idx].extend(range(start_pos, start_pos + key.size(-2)))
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
            for index in list(self._positions):
                self._positions[index] = self._positions[index][:length]
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                conv.truncate(length)

    def truncate_suffix(self, drop_count: int) -> None:
        """Discard ``drop_count`` trailing tokens per layer (safe for ragged per-layer lengths)."""
        if drop_count < 0:
            raise ValueError("drop_count must be non-negative")
        if drop_count == 0:
            return
        if not self._layers:
            raise ValueError("cannot truncate an empty cache")
        if any(pieces[0].size(-2) < drop_count for pieces in self._layers.values()):
            raise ValueError("drop_count exceeds stored cache length")
        if all(pieces[0].size(-2) == drop_count for pieces in self._layers.values()):
            self.close()
            return
        new_layers = {}
        for layer, pieces in self._layers.items():
            new_len = pieces[0].size(-2) - drop_count
            if new_len == 0:
                self._buffers.pop(layer, None)
                self._shared.discard(layer)
                self._positions.pop(layer, None)
            else:
                new_layers[layer] = tuple(part[..., :new_len, :] for part in pieces)
                if layer in self._positions:
                    self._positions[layer] = self._positions[layer][:new_len]
        self._layers = new_layers
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.truncate(conv.get_seq_length() - drop_count)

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
        for pieces in self._layers.values():
            stored = pieces[0].size(-2)
            if base_len > stored or keep_offsets[-1] >= stored - base_len:
                raise ValueError("keep_offsets exceed the stored cache length")
        end = base_len + len(keep_offsets)
        target_offsets = [base_len + o for o in keep_offsets]
        gather_idx: Optional[torch.Tensor] = None
        for layer_idx, pieces in list(self._layers.items()):
            dev = pieces[0].device
            if gather_idx is None or gather_idx.device != dev:
                gather_idx = torch.tensor(target_offsets, device=dev, dtype=torch.long)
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
            if layer_idx in self._positions:
                base_logical = base_len + self._evicted.get(layer_idx, 0)
                self._positions[layer_idx] = (
                    self._positions[layer_idx][:base_len]
                    + list(range(base_logical, base_logical + len(keep_offsets)))
                )

    def compact_suffix_tail(self, suffix_len: int, keep_offsets: list[int]) -> None:
        if suffix_len < 0 or any(offset < 0 for offset in keep_offsets):
            raise ValueError("suffix_len and keep_offsets must be non-negative")
        if not self._layers:
            if suffix_len or keep_offsets:
                raise ValueError("cannot compact an empty cache")
            return
        if not keep_offsets:
            self.truncate_suffix(suffix_len)
            return
        if len(set(keep_offsets)) != len(keep_offsets) or any(a >= b for a, b in zip(keep_offsets, keep_offsets[1:])):
            raise ValueError("keep_offsets must be strictly increasing")
        if any(pieces[0].size(-2) < suffix_len for pieces in self._layers.values()) or keep_offsets[-1] >= suffix_len:
            raise ValueError("keep_offsets exceed the stored cache length")
        if keep_offsets == list(range(len(keep_offsets))):
            self.truncate_suffix(suffix_len - len(keep_offsets))
            return
        gather_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        for layer_idx, pieces in list(self._layers.items()):
            stored = pieces[0].size(-2)
            base_len = stored - suffix_len
            end = base_len + len(keep_offsets)
            dev = pieces[0].device
            cache_key = (base_len, dev)
            gather_idx = gather_cache.get(cache_key)
            if gather_idx is None:
                gather_idx = torch.tensor(
                    [base_len + o for o in keep_offsets], device=dev, dtype=torch.long,
                )
                gather_cache[cache_key] = gather_idx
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
            if layer_idx in self._positions:
                base_logical = base_len + self._evicted.get(layer_idx, 0)
                self._positions[layer_idx] = (
                    self._positions[layer_idx][:base_len]
                    + list(range(base_logical, base_logical + len(keep_offsets)))
                )

    def get_keys(self, layer_idx: int, *, dtype: Optional[torch.dtype] = None):
        pieces = self._layers.get(layer_idx)
        if pieces is None:
            return None
        return dequantize(*pieces[:2], dtype or torch.float32)

    def keep_sink_window(self, layer_idx: int, sink_tokens: int, window_tokens: int) -> int:
        """Retain ``[:sink_tokens]`` and ``[stored - window_tokens:]`` across quantized pieces."""
        if sink_tokens < 1 or window_tokens < 1:
            raise ValueError("sink_tokens and window_tokens must be positive")
        stored = self.get_seq_length(layer_idx)
        end = sink_tokens + window_tokens
        if stored <= end:
            return 0
        dropped = stored - end
        tail_start = stored - window_tokens
        pieces = self._layers[layer_idx]
        buf = self._buffers.get(layer_idx)
        buf_cap = buf[0].size(-2) if buf is not None else 0
        target_cap = max(((end + 63) // 64) * 64, 64)
        should_shrink = (
            buf is not None
            and buf_cap > 64
            and target_cap < buf_cap
            and end * 4 <= buf_cap * 3
        )
        can_reuse = (
            layer_idx not in self._shared
            and buf is not None
            and not should_shrink
            and all(
                part.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                for part, b in zip(pieces, buf)
            )
            and end <= buf_cap
        )
        if can_reuse:
            buf_parts = buf
            overlap = end > tail_start
            for dst, src in zip(buf_parts, pieces):
                tail = src[..., tail_start:stored, :]
                if overlap:
                    tail = tail.clone()
                dst[..., sink_tokens:end, :].copy_(tail)
        else:
            buf_parts = tuple(
                torch.empty((*part.shape[:-2], target_cap, part.size(-1)), dtype=part.dtype, device=part.device)
                for part in pieces
            )
            for dst, src in zip(buf_parts, pieces):
                dst[..., :sink_tokens, :].copy_(src[..., :sink_tokens, :])
                dst[..., sink_tokens:end, :].copy_(src[..., tail_start:stored, :])
            self._buffers[layer_idx] = buf_parts
            self._shared.discard(layer_idx)
        self._layers[layer_idx] = tuple(dst[..., :end, :] for dst in buf_parts)
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = base_pos[:sink_tokens] + base_pos[tail_start:]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def keep_indices(self, layer_idx: int, indices) -> int:
        """Retain only ``indices`` at ``layer_idx`` across quantized pieces (CoW-safe)."""
        stored = self.get_seq_length(layer_idx)
        kept_idx = validate_keep_indices(indices, stored)
        if stored == 0 or len(kept_idx) == stored:
            return 0
        dropped = stored - len(kept_idx)
        if not kept_idx:
            self._layers.pop(layer_idx, None)
            self._buffers.pop(layer_idx, None)
            self._shared.discard(layer_idx)
            self._positions[layer_idx] = []
            self.record_eviction(layer_idx, dropped)
            return dropped
        pieces = self._layers[layer_idx]
        gather = torch.tensor(kept_idx, device=pieces[0].device, dtype=torch.long)
        kept_pieces = tuple(part.index_select(-2, gather) for part in pieces)
        end = kept_pieces[0].size(-2)
        buf = self._buffers.get(layer_idx)
        buf_cap = buf[0].size(-2) if buf is not None else 0
        target_cap = max(((end + 63) // 64) * 64, 64)
        should_shrink = (
            buf is not None
            and buf_cap > 64
            and target_cap < buf_cap
            and end * 4 <= buf_cap * 3
        )
        can_reuse = (
            layer_idx not in self._shared
            and buf is not None
            and not should_shrink
            and all(
                part.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                for part, b in zip(pieces, buf)
            )
            and end <= buf_cap
        )
        if can_reuse:
            buf_parts = buf
        else:
            buf_parts = tuple(
                torch.empty((*part.shape[:-2], target_cap, part.size(-1)), dtype=part.dtype, device=part.device)
                for part in pieces
            )
            self._buffers[layer_idx] = buf_parts
            self._shared.discard(layer_idx)
        for dst, kept in zip(buf_parts, kept_pieces):
            dst[..., :end, :].copy_(kept)
        self._layers[layer_idx] = tuple(dst[..., :end, :] for dst in buf_parts)
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = [base_pos[i] for i in kept_idx]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def fork(self, length):
        child = QuantizedKVCache()
        child._layers = dict(self._layers)
        stored_lengths = {p[0].size(-2) for p in self._layers.values()}
        non_ragged = len(stored_lengths) == 1
        orig_len = next(iter(stored_lengths)) if non_ragged else None
        child.truncate(length)
        if length > 0:
            if non_ragged:
                if length == orig_len:
                    if self._evicted:
                        child._evicted = dict(self._evicted)
                    if self._positions:
                        child._positions = {idx: list(pos) for idx, pos in self._positions.items()}
                else:
                    if self._positions:
                        child._positions = {idx: list(pos[:length]) for idx, pos in self._positions.items()}
                    if self._evicted:
                        for idx, ev in self._evicted.items():
                            if idx in child._positions and len(child._positions[idx]) == length:
                                new_ev = max(0, (child._positions[idx][-1] + 1) - length)
                                if new_ev:
                                    child._evicted[idx] = new_ev
                            else:
                                child._evicted[idx] = ev
            shared = set(child._layers.keys())
            self._shared.update(shared)
            child._shared.update(shared)
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                child._inkling2_conv = conv.fork(length)
        return child
