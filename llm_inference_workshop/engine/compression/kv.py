"""Symmetric INT8 KV storage with one scale per token and head."""

import torch

from ..kv_cache.contiguous import ContiguousKVCache


def quantize(tensor):
    data = tensor.float()
    scale = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (data / scale).round().clamp(-127, 127).to(torch.int8), scale


def dequantize(data, scale, dtype):
    return (data.float() * scale).to(dtype)


class QuantizedKVCache(ContiguousKVCache):
    def update(self, key, value, layer_idx):
        key_data, key_scale = quantize(key)
        value_data, value_scale = quantize(value)
        previous = self._layers.get(layer_idx)
        parts = (key_data, key_scale, value_data, value_scale)
        if previous is not None:
            parts = tuple(torch.cat((old, new), dim=-2) for old, new in zip(previous, parts))
        self._layers[layer_idx] = parts
        return dequantize(*parts[:2], key.dtype), dequantize(*parts[2:], value.dtype)

    def truncate(self, length):
        if not 0 <= length <= min((pieces[0].size(-2) for pieces in self._layers.values()), default=0):
            raise ValueError("cache length must be within the stored sequence")
        self._layers = {
            layer: tuple(part[..., :length, :] for part in pieces)
            for layer, pieces in self._layers.items() if length
        }

    def fork(self, length):
        child = QuantizedKVCache()
        child._layers = dict(self._layers)
        child.truncate(length)
        return child
