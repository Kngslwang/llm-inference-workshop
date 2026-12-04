"""Weight-only quantization (INT8 per-row, NF4 INT4 group-wise, FP8 E4M3FN) for linear and embedding layers."""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import _get_current_dispatch_mode

from ...layers.projection import PackedQKVLinear
from .formats import e4m3fn_to_float, float_to_e4m3fn_u8
from .kv import dequantize, quantize

_LINEAR_CHUNK_SIZE = 65536

_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
_NF4_MIDPOINTS = tuple((a + b) * 0.5 for a, b in zip(_NF4_LEVELS[:-1], _NF4_LEVELS[1:]))

_CPU_NF4_BYTE_LUT: Optional[torch.Tensor] = None
_DEVICE_NF4_BYTE_LUTS: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}
_DEVICE_NF4_MIDPOINTS: dict[tuple[str, int], torch.Tensor] = {}
_UNIT_FP32_SCALES: dict[tuple[str, int], torch.Tensor] = {}


def _maybe_compile(fn):
    try:
        return torch.compile(fn, dynamic=True)
    except Exception:
        return fn


def _cuda_capability(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability(device)


def _unit_fp32_scale(device: torch.device) -> torch.Tensor:
    if _get_current_dispatch_mode() is not None:
        return torch.ones(1, device=device, dtype=torch.float32)
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _UNIT_FP32_SCALES.get(key)
    if cached is None or cached.device != device or type(cached) is not torch.Tensor:
        cached = torch.ones(1, device=device, dtype=torch.float32)
        if type(cached) is torch.Tensor:
            _UNIT_FP32_SCALES[key] = cached
    return cached


def _scale_dtype(weight_dtype: torch.dtype) -> torch.dtype:
    return weight_dtype if weight_dtype in (torch.bfloat16, torch.float32) else torch.float32


def _nf4_midpoints(device: torch.device) -> torch.Tensor:
    if _get_current_dispatch_mode() is not None:
        return torch.tensor(_NF4_MIDPOINTS, dtype=torch.float32).to(device=device)
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _DEVICE_NF4_MIDPOINTS.get(key)
    if cached is None or cached.device != device or type(cached) is not torch.Tensor:
        cached = torch.tensor(_NF4_MIDPOINTS, device=device, dtype=torch.float32)
        if type(cached) is torch.Tensor:
            _DEVICE_NF4_MIDPOINTS[key] = cached
    return cached


def _nf4_byte_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    global _CPU_NF4_BYTE_LUT
    if _get_current_dispatch_mode() is not None:
        levels = torch.tensor(_NF4_LEVELS, dtype=torch.float32)
        indices = torch.arange(256, dtype=torch.long)
        cpu_lut = torch.stack((levels[indices & 0xF], levels[indices >> 4]), dim=-1)
        if device.type == "cpu" and dtype == torch.float32:
            return cpu_lut
        return cpu_lut.to(device=device, dtype=dtype)
    cpu_lut = _CPU_NF4_BYTE_LUT
    if cpu_lut is None:
        levels = torch.tensor(_NF4_LEVELS, dtype=torch.float32)
        indices = torch.arange(256, dtype=torch.long)
        cpu_lut = torch.stack((levels[indices & 0xF], levels[indices >> 4]), dim=-1)
        if type(cpu_lut) is torch.Tensor:
            _CPU_NF4_BYTE_LUT = cpu_lut
    if device.type == "cpu" and dtype == torch.float32:
        return cpu_lut
    key = (device.type, -1 if device.index is None else int(device.index), dtype)
    cached = _DEVICE_NF4_BYTE_LUTS.get(key)
    if cached is None or cached.device != device or cached.dtype != dtype or type(cached) is not torch.Tensor:
        cached = cpu_lut.to(device=device, dtype=dtype)
        if type(cached) is torch.Tensor:
            _DEVICE_NF4_BYTE_LUTS[key] = cached
    return cached


class WeightRows(nn.Module):
    def __init__(self, weight):
        super().__init__()
        values, scales = quantize(weight.detach())
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)


def _int8_cuda_linear_impl(
    hidden_2d: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    tiny = max(torch.finfo(torch.float32).tiny, 1e-12)
    act_scale = (hidden_2d.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp_min(tiny)
    hidden_q = (hidden_2d.float() / act_scale).round().clamp(-127, 127).to(torch.int8)
    out_i32 = torch._int_mm(hidden_q, weights.t())
    out = out_i32.float() * act_scale * scales.float().view(1, -1)
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


_compiled_int8_cuda_linear = _maybe_compile(_int8_cuda_linear_impl)


class Int8Linear(nn.Module):
    def __init__(self, linear, rows):
        super().__init__()
        self.rows = rows
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.widths = linear.widths if isinstance(linear, PackedQKVLinear) else None

    @staticmethod
    def _forward_chunk(hidden: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        if (
            hidden.is_cuda
            and weights.is_cuda
            and hidden.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and weights.dtype == torch.int8
            and weights.ndim == 2
            and weights.is_contiguous()
        ):
            hidden_2d = hidden.reshape(-1, hidden.size(-1))
            m, k = hidden_2d.shape
            n = weights.size(0)
            if (
                m > 16
                and k > 0
                and n > 0
                and k % 8 == 0
                and n % 8 == 0
                and weights.size(1) == k
                and _cuda_capability(hidden.device) >= (7, 5)
            ):
                out_2d = _compiled_int8_cuda_linear(
                    hidden_2d.contiguous(), weights, scales, bias, hidden.dtype
                )
                return out_2d.reshape(*hidden.shape[:-1], n)
        if hidden.dtype in (torch.bfloat16, torch.float32):
            out = F.linear(hidden, weights.to(hidden.dtype))
            row_scale = (scales if scales.dtype == hidden.dtype else scales.to(hidden.dtype)).view(-1)
            out = out * row_scale
            if bias is not None:
                out = out + (bias if bias.dtype == out.dtype else bias.to(out.dtype))
            return out
        # Pre-scale for float16 to avoid unscaled int8 matmul overflow (>65504).
        row_scale = scales if scales.dtype == hidden.dtype else scales.to(hidden.dtype)
        bias_t = None if bias is None else (bias if bias.dtype == hidden.dtype else bias.to(hidden.dtype))
        return F.linear(hidden, weights.to(hidden.dtype) * row_scale, bias_t)

    def forward(self, hidden):
        chunk = _LINEAR_CHUNK_SIZE
        if self.rows.values.size(0) <= chunk:
            output = self._forward_chunk(hidden, self.rows.values, self.rows.scales, self.bias)
        else:
            buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
            outputs = []
            for part, (weights, scales) in enumerate(buffers):
                bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
                outputs.append(self._forward_chunk(hidden, weights, scales, bias))
            output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return output.split(self.widths, dim=-1) if self.widths else output


class Int8Embedding(nn.Module):
    def __init__(self, embedding, rows):
        super().__init__()
        self.rows = rows
        self.dtype = embedding.weight.dtype

    def forward(self, input_ids):
        return dequantize(self.rows.values[input_ids], self.rows.scales[input_ids], self.dtype)


def _choose_group_size(in_features: int, target_group_size: int = 64) -> int:
    for candidate in (target_group_size, 64, 32, 16, 8, 4, 2):
        if candidate <= in_features and in_features % candidate == 0:
            return candidate
    return in_features


def quantize_int4(weight: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Pack NF4 4-bit weights two nibbles per ``uint8`` byte with quantile-optimal levels."""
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
    scale_dtype = _scale_dtype(weight.dtype)
    tiny = max(torch.finfo(scale_dtype).tiny, 1e-12)
    scales = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(tiny).to(scale_dtype)
    q_nibbles = torch.bucketize(grouped / scales.float(), _nf4_midpoints(data.device)).to(torch.uint8).view(rows, padded_cols)
    packed = (q_nibbles[:, 0::2] | (q_nibbles[:, 1::2] << 4)).contiguous()
    return packed, scales.squeeze(-1).contiguous(), in_features, group_size


def _dequantize_int4_exact_impl(
    packed: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    num_groups: int,
    group_size: int,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    unpacked = lut.index_select(0, packed.reshape(-1).to(torch.int32)).view(*packed.shape, 2)
    s = scales if scales.dtype == dtype else scales.to(dtype)
    return (unpacked.view(*packed.shape[:-1], num_groups, group_size) * s.unsqueeze(-1)).reshape(
        *packed.shape[:-1], in_features
    )


_compiled_dequantize_int4_exact = _maybe_compile(_dequantize_int4_exact_impl)


def dequantize_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    lut = _nf4_byte_lut(packed.device, dtype)
    num_groups = scales.size(-1)
    grouped_cols = num_groups * group_size
    if packed.is_cuda and grouped_cols == packed.size(-1) * 2 == in_features:
        return _compiled_dequantize_int4_exact(
            packed, scales, lut, num_groups, group_size, in_features, dtype
        )
    unpacked = lut.index_select(0, packed.reshape(-1).long()).view(*packed.shape, 2)
    s = scales if scales.dtype == dtype else scales.to(dtype)
    if grouped_cols == packed.size(-1) * 2 == in_features:
        return (unpacked.view(*packed.shape[:-1], num_groups, group_size) * s.unsqueeze(-1)).reshape(
            *packed.shape[:-1], in_features
        )
    flat = unpacked.reshape(*packed.shape[:-1], packed.size(-1) * 2)[..., :grouped_cols]
    return (flat.view(*packed.shape[:-1], num_groups, group_size) * s.unsqueeze(-1)).reshape(
        *packed.shape[:-1], grouped_cols
    )[..., :in_features]


class Int4WeightRows(nn.Module):
    def __init__(self, weight: torch.Tensor, group_size: int = 64):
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

    def _forward_chunk(self, hidden: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        in_features = self.rows.in_features
        group_size = self.rows.group_size
        num_groups = scales.size(-1)
        tokens = hidden.numel() // hidden.size(-1)
        if tokens == 0:
            return torch.empty((*hidden.shape[:-1], packed.size(0)), dtype=hidden.dtype, device=hidden.device)
        bias_t = None if bias is None else (bias if bias.dtype == hidden.dtype else bias.to(hidden.dtype))
        if (
            packed.device.type == "mps"
            and 0 < tokens <= 64
            and hidden.dtype in (torch.bfloat16, torch.float32)
            and in_features == num_groups * group_size == packed.size(-1) * 2
        ):
            lut = _nf4_byte_lut(packed.device, hidden.dtype)
            unpacked = lut.index_select(0, packed.reshape(-1).long()).view(packed.size(0), num_groups, group_size)
            x_g = hidden.reshape(tokens, num_groups, group_size).transpose(0, 1)
            partial = torch.bmm(x_g, unpacked.permute(1, 2, 0))
            s = (scales if scales.dtype == hidden.dtype else scales.to(hidden.dtype)).transpose(0, 1).unsqueeze(1)
            out = (partial * s).sum(dim=0).view(*hidden.shape[:-1], packed.size(0))
            if bias_t is not None:
                out = out + bias_t
            return out
        weight = dequantize_int4(packed, scales, in_features, group_size, hidden.dtype)
        return F.linear(hidden, weight, bias_t)

    def forward(self, hidden):
        chunk = _LINEAR_CHUNK_SIZE
        if self.rows.values.size(0) <= chunk:
            output = self._forward_chunk(hidden, self.rows.values, self.rows.scales, self.bias)
        else:
            buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
            outputs = []
            for part, (packed, scales) in enumerate(buffers):
                bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
                outputs.append(self._forward_chunk(hidden, packed, scales, bias))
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
    """Quantize rows into FP8 E4M3FN byte codes + per-row scales."""
    data = weight.detach().float()
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    scale_dtype = _scale_dtype(weight.dtype)
    tiny = max(torch.finfo(scale_dtype).tiny, 1e-12)
    scales = (data.abs().amax(dim=-1, keepdim=True) / max_fp8).clamp_min(tiny).to(scale_dtype)
    values = float_to_e4m3fn_u8(data / scales.float()).to(weight.device)
    return values, scales


def dequantize_fp8_rows(values: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    s = scales if scales.dtype == dtype else scales.to(dtype)
    return e4m3fn_to_float(values, dtype=dtype) * s


class FP8WeightRows(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        values, scales = quantize_fp8_rows(weight)
        # Store raw E4M3FN byte codes in uint8 so MPS and CPU/CUDA can hold identical buffers.
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)


def _fp8_cuda_rowwise_impl(
    hidden_2d: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    tiny = max(torch.finfo(torch.float32).tiny, 1e-12)
    act_scale = (hidden_2d.abs().amax(dim=-1, keepdim=True).float() / max_fp8).clamp_min(tiny)
    x_fp8 = (hidden_2d.float() / act_scale).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn).contiguous()
    w_fp8_t = weights.view(torch.float8_e4m3fn).t()
    w_scale = scales.float().view(1, -1).contiguous()
    mm_out_dt = out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.float32
    out = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=act_scale,
        scale_b=w_scale,
        out_dtype=mm_out_dt,
        use_fast_accum=True,
    )
    if bias is not None:
        out = out + (bias if bias.dtype == out.dtype else bias.to(out.dtype))
    return out if out.dtype == out_dtype else out.to(out_dtype)


def _fp8_cuda_tensorwise_impl(
    hidden_2d: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    tiny = max(torch.finfo(torch.float32).tiny, 1e-12)
    act_scale = (hidden_2d.abs().amax().float() / max_fp8).clamp_min(tiny).reshape(1)
    x_fp8 = (hidden_2d.float() / act_scale).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn).contiguous()
    w_fp8_t = weights.view(torch.float8_e4m3fn).t()
    mm_out_dt = torch.bfloat16 if out_dtype == torch.bfloat16 else torch.float32
    out = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=act_scale,
        scale_b=_unit_fp32_scale(hidden_2d.device),
        out_dtype=mm_out_dt,
        use_fast_accum=True,
    )
    row_scale = (scales if scales.dtype == out.dtype else scales.to(out.dtype)).view(1, -1)
    out = out * row_scale
    if bias is not None:
        out = out + (bias if bias.dtype == out.dtype else bias.to(out.dtype))
    return out if out.dtype == out_dtype else out.to(out_dtype)


_compiled_fp8_cuda_rowwise = _maybe_compile(_fp8_cuda_rowwise_impl)
_compiled_fp8_cuda_tensorwise = _maybe_compile(_fp8_cuda_tensorwise_impl)


class FP8Linear(nn.Module):
    def __init__(self, linear, rows: FP8WeightRows):
        super().__init__()
        self.rows = rows
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.widths = linear.widths if isinstance(linear, PackedQKVLinear) else None

    @staticmethod
    def _forward_chunk(hidden: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        if (
            hidden.is_cuda
            and weights.is_cuda
            and hidden.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and weights.dtype == torch.uint8
            and weights.ndim == 2
            and weights.is_contiguous()
        ):
            hidden_2d = hidden.reshape(-1, hidden.size(-1))
            m, k = hidden_2d.shape
            n = weights.size(0)
            cap = _cuda_capability(hidden.device)
            if (
                m > 0
                and k > 0
                and n > 0
                and k % 16 == 0
                and n % 16 == 0
                and weights.size(1) == k
                and cap >= (8, 9)
            ):
                fn = _compiled_fp8_cuda_rowwise if cap >= (9, 0) else _compiled_fp8_cuda_tensorwise
                return fn(hidden_2d, weights, scales, bias, hidden.dtype).reshape(*hidden.shape[:-1], n)
        bias_t = None if bias is None else (bias if bias.dtype == hidden.dtype else bias.to(hidden.dtype))
        if hidden.dtype in (torch.bfloat16, torch.float32):
            out = F.linear(hidden, e4m3fn_to_float(weights, dtype=hidden.dtype))
            row_scale = (scales if scales.dtype == hidden.dtype else scales.to(hidden.dtype)).view(-1)
            out = out * row_scale
            if bias_t is not None:
                out = out + bias_t
            return out
        # Pre-scale for float16 to avoid unscaled e4m3fn matmul overflow (>65504).
        return F.linear(hidden, dequantize_fp8_rows(weights, scales, hidden.dtype), bias_t)

    def forward(self, hidden):
        chunk = _LINEAR_CHUNK_SIZE
        if self.rows.values.size(0) <= chunk:
            output = self._forward_chunk(hidden, self.rows.values, self.rows.scales, self.bias)
        else:
            buffers = zip(self.rows.values.split(chunk), self.rows.scales.split(chunk))
            outputs = []
            for part, (weights, scales) in enumerate(buffers):
                bias = None if self.bias is None else self.bias[part * chunk:(part + 1) * chunk]
                outputs.append(self._forward_chunk(hidden, weights, scales, bias))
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
