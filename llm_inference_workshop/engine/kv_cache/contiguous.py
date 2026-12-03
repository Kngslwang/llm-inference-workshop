"""Per-request dense KV storage with capacity-doubling buffer reuse."""

import torch
from torch import Tensor


class ContiguousKVCache:
    """Store each layer's keys and values in dense token order."""

    def __init__(self):
        self._layers: dict[int, tuple[Tensor, Tensor]] = {}
        self._buffers: dict[int, tuple[Tensor, Tensor]] = {}
        self._shared: set[int] = set()
        self._evicted: dict[int, int] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        pair = self._layers.get(layer_idx)
        return 0 if pair is None else pair[0].size(-2)

    def get_logical_length(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx) + self._evicted.get(layer_idx, 0)

    def record_eviction(self, layer_idx: int, dropped: int) -> None:
        if dropped < 0:
            raise ValueError("dropped token count cannot be negative")
        if dropped:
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
            conv = getattr(self, "_inkling2_conv", None)
            if conv is not None:
                conv.truncate(length)

    def fork(self, length: int):
        child = ContiguousKVCache()
        child._layers = dict(self._layers)
        if length > 0 and self._evicted and all(k.size(-2) == length for k, _ in self._layers.values()):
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

    def close(self):
        self._layers.clear()
        self._buffers.clear()
        self._shared.clear()
        self._evicted.clear()
        conv = getattr(self, "_inkling2_conv", None)
        if conv is not None:
            conv.close()
            self.__dict__.pop("_inkling2_conv", None)
