"""Weight-only INT8 linear and embedding layers with per-row scales."""

import torch
from torch import nn
from torch.nn import functional as F

from ...layers.projection import PackedQKVLinear
from .kv import dequantize, quantize


class WeightRows(nn.Module):
    def __init__(self, weight):
        super().__init__()
        values, scales = quantize(weight.detach())
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)


class Int8Linear(nn.Module):
    def __init__(self, linear, rows):
        super().__init__()
        self.rows = rows
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.widths = linear.widths if isinstance(linear, PackedQKVLinear) else None

    def forward(self, hidden):
        # A large vocabulary head would otherwise dequantize the entire table.
        chunk = 8192
        buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
        outputs = []
        for part, (weights, scales) in enumerate(buffers):
            bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
            outputs.append(F.linear(hidden, dequantize(weights, scales, hidden.dtype), bias))
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return output.split(self.widths, dim=-1) if self.widths else output


class Int8Embedding(nn.Module):
    def __init__(self, embedding, rows):
        super().__init__()
        self.rows = rows
        self.dtype = embedding.weight.dtype

    def forward(self, input_ids):
        return dequantize(self.rows.values[input_ids], self.rows.scales[input_ids], self.dtype)


def quantize_model(model):
    # Tied embedding and LM-head weights share the quantized buffer.
    by_weight = {}

    def convert(parent):
        for name, module in list(parent.named_children()):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                key = id(module.weight)
                if key not in by_weight:
                    by_weight[key] = WeightRows(module.weight)
                cls = Int8Embedding if isinstance(module, nn.Embedding) else Int8Linear
                setattr(parent, name, cls(module, by_weight[key]))
            else:
                convert(module)

    # Keep original parameters alive until all aliases are resolved.
    original_parameters = list(model.parameters())
    convert(model)
    del original_parameters
