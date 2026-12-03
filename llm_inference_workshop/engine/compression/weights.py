"""Weight-only quantization (INT8 per-row, INT4 group-wise, FP8 E4M3FN) for linear and embedding layers."""

import torch
from torch import nn
from torch.nn import functional as F

from ...layers.projection import PackedQKVLinear
from .formats import e4m3fn_to_float, float_to_e4m3fn_u8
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


def _choose_group_size(in_features: int, target_group_size: int = 128) -> int:
    for candidate in (target_group_size, 64, 32, 16, 8, 4, 2):
        if candidate <= in_features and in_features % candidate == 0:
            return candidate
    return in_features


def quantize_int4(weight: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Pack signed symmetric 4-bit weights ``[-7, 7]`` two nibbles per ``uint8`` byte."""
    data = weight.detach().float()
    rows, in_features = data.shape
    group_size = _choose_group_size(in_features, group_size)
    padded_cols = ((in_features + group_size - 1) // group_size) * group_size
    if padded_cols != in_features:
        data = F.pad(data, (0, padded_cols - in_features))
    if padded_cols % 2:
        data = F.pad(data, (0, 1))
        padded_cols += 1
        if group_size == in_features:
            group_size = padded_cols

    grouped = data[:, :padded_cols].view(rows, -1, group_size)
    tiny = torch.finfo(torch.float32).tiny
    scales = (grouped.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(tiny)
    q_nibbles = ((grouped / scales).round().clamp(-7, 7).to(torch.uint8) + 8).view(rows, padded_cols)
    packed = (q_nibbles[:, 0::2] | (q_nibbles[:, 1::2] << 4)).contiguous()
    return packed, scales.squeeze(-1).contiguous(), in_features, group_size


def dequantize_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    low = (packed & 0x0F).to(torch.int16) - 8
    high = (packed >> 4).to(torch.int16) - 8
    unpacked = torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], packed.size(-1) * 2).float()
    num_groups = scales.size(-1)
    grouped = unpacked[..., : num_groups * group_size].view(*packed.shape[:-1], num_groups, group_size)
    return (grouped * scales.unsqueeze(-1)).reshape(*packed.shape[:-1], num_groups * group_size)[..., :in_features].to(dtype)


class Int4WeightRows(nn.Module):
    def __init__(self, weight: torch.Tensor, group_size: int = 128):
        super().__init__()
        packed, scales, in_features, chosen_group = quantize_int4(weight, group_size=group_size)
        self.register_buffer("values", packed)
        self.register_buffer("scales", scales)
        self.in_features = in_features
        self.group_size = chosen_group


class Int4Linear(nn.Module):
    def __init__(self, linear, rows: Int4WeightRows):
        super().__init__()
        self.rows = rows
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.widths = linear.widths if isinstance(linear, PackedQKVLinear) else None

    def forward(self, hidden):
        chunk = 8192
        buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
        outputs = []
        for part, (packed, scales) in enumerate(buffers):
            bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
            weight = dequantize_int4(packed, scales, self.rows.in_features, self.rows.group_size, hidden.dtype)
            outputs.append(F.linear(hidden, weight, bias))
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return output.split(self.widths, dim=-1) if self.widths else output


class Int4Embedding(nn.Module):
    def __init__(self, embedding, rows: Int4WeightRows):
        super().__init__()
        self.rows = rows
        self.dtype = embedding.weight.dtype

    def forward(self, input_ids):
        return dequantize_int4(
            self.rows.values[input_ids],
            self.rows.scales[input_ids],
            self.rows.in_features,
            self.rows.group_size,
            self.dtype,
        )


def quantize_fp8_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows into FP8 E4M3FN byte codes + per-row FP32 scales."""
    data = weight.detach().float()
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    tiny = torch.finfo(torch.float32).tiny
    scales = (data.abs().amax(dim=-1, keepdim=True) / max_fp8).clamp_min(tiny)
    values = float_to_e4m3fn_u8(data / scales).to(weight.device)
    return values, scales.to(torch.float32)


def dequantize_fp8_rows(values: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (e4m3fn_to_float(values) * scales).to(dtype)


class FP8WeightRows(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        values, scales = quantize_fp8_rows(weight)
        # Store raw E4M3FN byte codes in uint8 so MPS and CPU/CUDA can hold identical buffers.
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)


class FP8Linear(nn.Module):
    def __init__(self, linear, rows: FP8WeightRows):
        super().__init__()
        self.rows = rows
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.widths = linear.widths if isinstance(linear, PackedQKVLinear) else None

    def forward(self, hidden):
        chunk = 8192
        buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
        outputs = []
        for part, (weights, scales) in enumerate(buffers):
            bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
            outputs.append(F.linear(hidden, dequantize_fp8_rows(weights, scales, hidden.dtype), bias))
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return output.split(self.widths, dim=-1) if self.widths else output


class FP8Embedding(nn.Module):
    def __init__(self, embedding, rows: FP8WeightRows):
        super().__init__()
        self.rows = rows
        self.dtype = embedding.weight.dtype

    def forward(self, input_ids):
        return dequantize_fp8_rows(self.rows.values[input_ids], self.rows.scales[input_ids], self.dtype)


_QUANT_MODES = {
    "int8": (WeightRows, Int8Linear, Int8Embedding),
    "int4": (Int4WeightRows, Int4Linear, Int4Embedding),
    "fp8": (FP8WeightRows, FP8Linear, FP8Embedding),
}


def quantize_model(model, *, mode: str = "int8"):
    if mode not in _QUANT_MODES:
        raise ValueError(f"unsupported weight quantization mode: {mode}")
    rows_cls, linear_cls, embedding_cls = _QUANT_MODES[mode]

    # Tied embedding and LM-head weights share the quantized buffer.
    by_weight = {}

    def convert(parent):
        for name, module in list(parent.named_children()):
            if isinstance(module, nn.Linear) or type(module) is nn.Embedding:
                key = id(module.weight)
                if key not in by_weight:
                    by_weight[key] = rows_cls(module.weight)
                cls = embedding_cls if isinstance(module, nn.Embedding) else linear_cls
                setattr(parent, name, cls(module, by_weight[key]))
            else:
                convert(module)

    # Keep original parameters alive until all aliases are resolved.
    original_parameters = list(model.parameters())
    convert(model)
    del original_parameters
