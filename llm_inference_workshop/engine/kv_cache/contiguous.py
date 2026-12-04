"""Per-request dense KV storage with capacity-doubling buffer reuse."""

from typing import Optional

import torch
from torch import Tensor


def validate_keep_indices(indices, stored: int) -> list[int]:
    kept_idx = indices.tolist() if isinstance(indices, Tensor) else [int(i) for i in indices]
    if stored == 0:
        if kept_idx:
            raise ValueError("cannot keep indices on an empty cache layer")
        return kept_idx
    if any(i < 0 or i >= stored for i in kept_idx) or any(a >= b for a, b in zip(kept_idx, kept_idx[1:])):
        raise ValueError("keep_indices must be strictly increasing integers within cached length")
    return kept_idx


class ContiguousKVCache:
    """Store each layer's keys and values in dense token order."""

    def __init__(self):
        self._layers: dict[int, tuple[Tensor, Tensor]] = {}
        self._buffers: dict[int, tuple[Tensor, Tensor]] = {}
        self._shared: set[int] = set()
        self._evicted: dict[int, int] = {}
        self._positions: dict[int, list[int]] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        pair = self._layers.get(layer_idx)
        return 0 if pair is None else pair[0].size(-2)

    def get_logical_length(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx) + self._evicted.get(layer_idx, 0)

    def get_prefix_positions(self, layer_idx: int = 0) -> Optional[list[int]]:
        pos = self._positions.get(layer_idx)
        return None if pos is None else list(pos)

    def record_eviction(
        self, layer_idx: int, dropped: int, *, kept_positions: Optional[list[int]] = None,
    ) -> None:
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

    def update(self, key: Tensor, value: Tensor, layer_idx: int) -> tuple[Tensor, Tensor]:
        if key.size(-2) == 0:
            return self._layers[layer_idx] if layer_idx in self._layers else (key, value)
        previous = self._layers.get(layer_idx)
        past = 0 if previous is None else previous[0].size(-2)
        end = past + key.size(-2)
        buf = self._buffers.get(layer_idx)
        shape_ok = (
            previous is not None
            and buf is not None
            and previous[0].shape[:-2] == key.shape[:-2]
            and previous[0].size(-1) == key.size(-1)
            and previous[0].dtype == key.dtype
            and previous[0].device == key.device
        )
        can_reuse = (
            layer_idx not in self._shared
            and shape_ok
            and previous[0].untyped_storage().data_ptr() == buf[0].untyped_storage().data_ptr()
            and previous[1].untyped_storage().data_ptr() == buf[1].untyped_storage().data_ptr()
            and end <= buf[0].size(-2)
        )
        if can_reuse:
            buf_k, buf_v = buf
        else:
            prev_cap = buf[0].size(-2) if shape_ok else 0
            target_cap = prev_cap * 2 if end > prev_cap else prev_cap
            capacity = max(end, target_cap, 64)
            buf_shape = (*key.shape[:-2], capacity, key.size(-1))
            buf_k = torch.empty(buf_shape, dtype=key.dtype, device=key.device)
            buf_v = torch.empty(buf_shape, dtype=value.dtype, device=value.device)
            if previous is not None and past > 0:
                buf_k[..., :past, :].copy_(previous[0])
                buf_v[..., :past, :].copy_(previous[1])
            self._buffers[layer_idx] = (buf_k, buf_v)
            self._shared.discard(layer_idx)
        buf_k[..., past:end, :].copy_(key)
        buf_v[..., past:end, :].copy_(value)
        pair = (buf_k[..., :end, :], buf_v[..., :end, :])
        self._layers[layer_idx] = pair
        if layer_idx in self._positions:
            start_pos = past + self._evicted.get(layer_idx, 0)
            self._positions[layer_idx].extend(range(start_pos, start_pos + key.size(-2)))
        return pair

    def truncate(self, length: int) -> None:
        """Discard tokens after the accepted prefix across all layers."""
        if length < 0 or any(length > k.size(-2) for k, _ in self._layers.values()):
            raise ValueError("cache length must be within the stored sequence")
        if not self._layers and length:
            raise ValueError("cannot extend an empty cache")
        if length == 0:
            self.close()
        else:
            self._layers = {
                index: (k[..., :length, :], v[..., :length, :])
                for index, (k, v) in self._layers.items()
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
        if any(k.size(-2) < drop_count for k, _ in self._layers.values()):
            raise ValueError("drop_count exceeds stored cache length")
        if all(k.size(-2) == drop_count for k, _ in self._layers.values()):
            self.close()
            return
        new_layers: dict[int, tuple[Tensor, Tensor]] = {}
        for index, (k, v) in self._layers.items():
            new_len = k.size(-2) - drop_count
            if new_len == 0:
                self._buffers.pop(index, None)
                self._shared.discard(index)
                self._positions.pop(index, None)
            else:
                new_layers[index] = (k[..., :new_len, :], v[..., :new_len, :])
                if index in self._positions:
                    self._positions[index] = self._positions[index][:new_len]
        self._layers = new_layers
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.truncate(conv.get_seq_length() - drop_count)

    def compact_suffix(self, base_len: int, keep_offsets: list[int]) -> None:
        """Compact non-contiguous accepted tree tokens after ``base_len`` in-place (CoW-safe)."""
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
        for _, (k, _) in self._layers.items():
            stored = k.size(-2)
            if base_len > stored or keep_offsets[-1] >= stored - base_len:
                raise ValueError("keep_offsets exceed the stored cache length")
        end = base_len + len(keep_offsets)
        target_offsets = [base_len + o for o in keep_offsets]
        gather_idx: Optional[Tensor] = None
        for layer_idx, (k, v) in list(self._layers.items()):
            if gather_idx is None or gather_idx.device != k.device:
                gather_idx = torch.tensor(target_offsets, device=k.device, dtype=torch.long)
            kept_k = k.index_select(-2, gather_idx)
            kept_v = v.index_select(-2, gather_idx)
            buf = self._buffers.get(layer_idx)
            can_reuse = (
                layer_idx not in self._shared
                and buf is not None
                and k.untyped_storage().data_ptr() == buf[0].untyped_storage().data_ptr()
                and v.untyped_storage().data_ptr() == buf[1].untyped_storage().data_ptr()
                and end <= buf[0].size(-2)
            )
            if can_reuse:
                buf_k, buf_v = buf
            else:
                cap = max(end, 64)
                buf_k = torch.empty((*k.shape[:-2], cap, k.size(-1)), dtype=k.dtype, device=k.device)
                buf_v = torch.empty((*v.shape[:-2], cap, v.size(-1)), dtype=v.dtype, device=v.device)
                if base_len > 0:
                    buf_k[..., :base_len, :].copy_(k[..., :base_len, :])
                    buf_v[..., :base_len, :].copy_(v[..., :base_len, :])
                self._buffers[layer_idx] = (buf_k, buf_v)
                self._shared.discard(layer_idx)
            buf_k[..., base_len:end, :].copy_(kept_k)
            buf_v[..., base_len:end, :].copy_(kept_v)
            self._layers[layer_idx] = (buf_k[..., :end, :], buf_v[..., :end, :])
            if layer_idx in self._positions:
                base_logical = base_len + self._evicted.get(layer_idx, 0)
                self._positions[layer_idx] = (
                    self._positions[layer_idx][:base_len]
                    + list(range(base_logical, base_logical + len(keep_offsets)))
                )

    def compact_suffix_tail(self, suffix_len: int, keep_offsets: list[int]) -> None:
        """Compact accepted tree tokens within the trailing ``suffix_len`` tokens per layer."""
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
        if any(k.size(-2) < suffix_len for k, _ in self._layers.values()) or keep_offsets[-1] >= suffix_len:
            raise ValueError("keep_offsets exceed the stored cache length")
        if keep_offsets == list(range(len(keep_offsets))):
            self.truncate_suffix(suffix_len - len(keep_offsets))
            return
        gather_cache: dict[tuple[int, torch.device], Tensor] = {}
        for layer_idx, (k, v) in list(self._layers.items()):
            stored = k.size(-2)
            base_len = stored - suffix_len
            end = base_len + len(keep_offsets)
            cache_key = (base_len, k.device)
            gather_idx = gather_cache.get(cache_key)
            if gather_idx is None:
                gather_idx = torch.tensor(
                    [base_len + o for o in keep_offsets], device=k.device, dtype=torch.long,
                )
                gather_cache[cache_key] = gather_idx
            kept_k = k.index_select(-2, gather_idx)
            kept_v = v.index_select(-2, gather_idx)
            buf = self._buffers.get(layer_idx)
            can_reuse = (
                layer_idx not in self._shared
                and buf is not None
                and k.untyped_storage().data_ptr() == buf[0].untyped_storage().data_ptr()
                and v.untyped_storage().data_ptr() == buf[1].untyped_storage().data_ptr()
                and end <= buf[0].size(-2)
            )
            if can_reuse:
                buf_k, buf_v = buf
            else:
                cap = max(end, 64)
                buf_k = torch.empty((*k.shape[:-2], cap, k.size(-1)), dtype=k.dtype, device=k.device)
                buf_v = torch.empty((*v.shape[:-2], cap, v.size(-1)), dtype=v.dtype, device=v.device)
                if base_len > 0:
                    buf_k[..., :base_len, :].copy_(k[..., :base_len, :])
                    buf_v[..., :base_len, :].copy_(v[..., :base_len, :])
                self._buffers[layer_idx] = (buf_k, buf_v)
                self._shared.discard(layer_idx)
            buf_k[..., base_len:end, :].copy_(kept_k)
            buf_v[..., base_len:end, :].copy_(kept_v)
            self._layers[layer_idx] = (buf_k[..., :end, :], buf_v[..., :end, :])
            if layer_idx in self._positions:
                base_logical = base_len + self._evicted.get(layer_idx, 0)
                self._positions[layer_idx] = (
                    self._positions[layer_idx][:base_len]
                    + list(range(base_logical, base_logical + len(keep_offsets)))
                )

    def get_keys(self, layer_idx: int, *, dtype: Optional[torch.dtype] = None) -> Optional[Tensor]:
        pair = self._layers.get(layer_idx)
        if pair is None:
            return None
        key = pair[0]
        return key if dtype is None else key.to(dtype)

    def keep_sink_window(self, layer_idx: int, sink_tokens: int, window_tokens: int) -> int:
        """Retain ``[:sink_tokens]`` and ``[stored - window_tokens:]`` directly (CoW-safe)."""
        if sink_tokens < 1 or window_tokens < 1:
            raise ValueError("sink_tokens and window_tokens must be positive")
        stored = self.get_seq_length(layer_idx)
        end = sink_tokens + window_tokens
        if stored <= end:
            return 0
        dropped = stored - end
        tail_start = stored - window_tokens
        k, v = self._layers[layer_idx]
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
            and k.untyped_storage().data_ptr() == buf[0].untyped_storage().data_ptr()
            and v.untyped_storage().data_ptr() == buf[1].untyped_storage().data_ptr()
            and end <= buf_cap
        )
        if can_reuse:
            buf_k, buf_v = buf
            tail_k = k[..., tail_start:stored, :]
            tail_v = v[..., tail_start:stored, :]
            if end > tail_start:
                tail_k = tail_k.clone()
                tail_v = tail_v.clone()
            buf_k[..., sink_tokens:end, :].copy_(tail_k)
            buf_v[..., sink_tokens:end, :].copy_(tail_v)
        else:
            buf_k = torch.empty((*k.shape[:-2], target_cap, k.size(-1)), dtype=k.dtype, device=k.device)
            buf_v = torch.empty((*v.shape[:-2], target_cap, v.size(-1)), dtype=v.dtype, device=v.device)
            buf_k[..., :sink_tokens, :].copy_(k[..., :sink_tokens, :])
            buf_v[..., :sink_tokens, :].copy_(v[..., :sink_tokens, :])
            buf_k[..., sink_tokens:end, :].copy_(k[..., tail_start:stored, :])
            buf_v[..., sink_tokens:end, :].copy_(v[..., tail_start:stored, :])
            self._buffers[layer_idx] = (buf_k, buf_v)
            self._shared.discard(layer_idx)
        self._layers[layer_idx] = (buf_k[..., :end, :], buf_v[..., :end, :])
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = base_pos[:sink_tokens] + base_pos[tail_start:]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def keep_indices(self, layer_idx: int, indices) -> int:
        """Retain only ``indices`` at ``layer_idx`` (CoW-safe) and record evicted count."""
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
        k, v = self._layers[layer_idx]
        gather = torch.tensor(kept_idx, device=k.device, dtype=torch.long)
        kept_k = k.index_select(-2, gather)
        kept_v = v.index_select(-2, gather)
        end = kept_k.size(-2)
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
            and k.untyped_storage().data_ptr() == buf[0].untyped_storage().data_ptr()
            and v.untyped_storage().data_ptr() == buf[1].untyped_storage().data_ptr()
            and end <= buf_cap
        )
        if can_reuse:
            buf_k, buf_v = buf
        else:
            buf_k = torch.empty((*k.shape[:-2], target_cap, k.size(-1)), dtype=k.dtype, device=k.device)
            buf_v = torch.empty((*v.shape[:-2], target_cap, v.size(-1)), dtype=v.dtype, device=v.device)
            self._buffers[layer_idx] = (buf_k, buf_v)
            self._shared.discard(layer_idx)
        buf_k[..., :end, :].copy_(kept_k)
        buf_v[..., :end, :].copy_(kept_v)
        self._layers[layer_idx] = (buf_k[..., :end, :], buf_v[..., :end, :])
        prev_pos = self._positions.get(layer_idx)
        base_pos = prev_pos if prev_pos is not None else list(range(stored))
        self._positions[layer_idx] = [base_pos[i] for i in kept_idx]
        self.record_eviction(layer_idx, dropped)
        return dropped

    def fork(self, length: int):
        child = ContiguousKVCache()
        child._layers = dict(self._layers)
        stored_lengths = {k.size(-2) for k, _ in self._layers.values()}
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

    def close(self):
        self._layers.clear()
        self._buffers.clear()
        self._shared.clear()
        self._evicted.clear()
        self._positions.clear()
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.close()
            self.__dict__.pop("_inkling2_conv", None)
