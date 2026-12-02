"""Per-request dense KV storage for standard attention."""

import torch
from torch import Tensor


class ContiguousKVCache:
    """Store each layer's keys and values in dense token order."""

    def __init__(self):
        self._layers: dict[int, tuple[Tensor, Tensor]] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        pair = self._layers.get(layer_idx)
        return 0 if pair is None else pair[0].size(-2)

    def update(self, key: Tensor, value: Tensor, layer_idx: int) -> tuple[Tensor, Tensor]:
        if layer_idx in self._layers:
            previous_key, previous_value = self._layers[layer_idx]
            key = torch.cat((previous_key, key), dim=-2)
            value = torch.cat((previous_value, value), dim=-2)
        self._layers[layer_idx] = (key, value)
        return key, value

    def truncate(self, length: int) -> None:
        """Discard tokens after the accepted prefix across all layers."""
        if length < 0 or any(length > k.size(-2) for k, _ in self._layers.values()):
            raise ValueError("cache length must be within the stored sequence")
        if not self._layers and length:
            raise ValueError("cannot extend an empty cache")
        if length == 0:
            self._layers.clear()
        else:
            self._layers = {
                index: (k[..., :length, :], v[..., :length, :])
                for index, (k, v) in self._layers.items()
            }

    def fork(self, length: int):
        child = ContiguousKVCache()
        child._layers = dict(self._layers)
        child.truncate(length)
        return child

    def close(self):
        self._layers.clear()
