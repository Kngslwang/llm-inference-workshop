"""Pre-quantized checkpoint validation and dequantization helpers (FP8, AWQ, GPTQ, ModelOpt)."""

import math
from typing import Optional

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

_CPU_E4M3FN_LUT: Optional[torch.Tensor] = None
_DEVICE_E4M3FN_LUTS: dict[tuple[str, int], torch.Tensor] = {}
_CPU_E2M1_BYTE_LUT: Optional[torch.Tensor] = None
_DEVICE_E2M1_BYTE_LUTS: dict[tuple[str, int], torch.Tensor] = {}


def validate_quantization_config(quant_config: Optional[dict]) -> Optional[str]:
    """Validate ``config.json`` ``quantization_config`` and return a normalized loader key.

    Supported formats: ``fp8``, ``compressed-tensors`` (FP8 weight scheme),
    ``awq`` (4-bit), ``gptq`` (4-bit), and ``modelopt`` (``NVFP4``, ``MXFP8``, ``FP8``).
    Unknown or unsupported formats raise ``ValueError``.
    """
    if not quant_config:
        return None
    if not isinstance(quant_config, dict):
        raise ValueError(f"unsupported quantization_config: {quant_config!r}")

    method = str(quant_config.get("quant_method", "")).lower()
    if method == "fp8":
        return "fp8"

    if method == "compressed-tensors":
        groups = quant_config.get("config_groups")
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f"unsupported compressed-tensors quantization_config: {quant_config!r}")
        for group in groups.values():
            if not isinstance(group, dict):
                raise ValueError(f"unsupported compressed-tensors group: {group!r}")
            weights = group.get("weights")
            if not isinstance(weights, dict):
                raise ValueError(f"unsupported compressed-tensors group without weights: {group!r}")
            if weights.get("num_bits") != 8 or weights.get("type") != "float":
                raise ValueError(
                    "compressed-tensors checkpoints currently support 8-bit float (FP8) weights only"
                )
        return "fp8"

    if method == "awq":
        bits = quant_config.get("bits")
        group_size = quant_config.get("group_size")
        version = quant_config.get("version")
        if bits != 4 or not isinstance(group_size, int) or group_size <= 0 or version not in (None, "gemm", "gemv"):
            raise ValueError(f"unsupported AWQ quantization_config: {quant_config!r}")
        return "awq"

    if method == "gptq":
        bits = quant_config.get("bits")
        group_size = quant_config.get("group_size")
        if bits != 4 or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError(f"unsupported GPTQ quantization_config: {quant_config!r}")
        return "gptq"

    if method == "modelopt":
        algo = quant_config.get("quant_algo")
        if algo is None and isinstance(quant_config.get("quantization"), dict):
            algo = quant_config["quantization"].get("quant_algo")
        algo_name = str(algo or "").upper()
        if algo_name == "NVFP4":
            return "modelopt_nvfp4"
        if algo_name == "MXFP8":
            return "modelopt_mxfp8"
        if algo_name == "FP8":
            return "fp8"
        raise ValueError(f"unsupported ModelOpt quantization_config: {quant_config!r}")

    raise ValueError(f"unsupported quantization_config: {quant_config!r}")


def _e4m3fn_lut(device: torch.device) -> torch.Tensor:
    global _CPU_E4M3FN_LUT
    if _CPU_E4M3FN_LUT is None:
        raw = torch.arange(256, dtype=torch.uint8)
        _CPU_E4M3FN_LUT = torch.nan_to_num(raw.view(torch.float8_e4m3fn).float(), nan=0.0)
    if device.type == "cpu":
        return _CPU_E4M3FN_LUT
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _DEVICE_E4M3FN_LUTS.get(key)
    if cached is None or cached.device != device:
        cached = _CPU_E4M3FN_LUT.to(device)
        _DEVICE_E4M3FN_LUTS[key] = cached
    return cached


def e4m3fn_to_float(tensor: torch.Tensor) -> torch.Tensor:
    """Decode E4M3FN bytes or ``float8_e4m3fn`` values into float32 across CPU, CUDA, and MPS."""
    if tensor.dtype == torch.uint8:
        if tensor.device.type == "mps":
            return _e4m3fn_lut(tensor.device)[tensor.to(torch.int32)]
        return tensor.view(torch.float8_e4m3fn).float()
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None and tensor.dtype == fp8_dtype:
        return tensor.float()
    return tensor.float()


def float_to_e4m3fn_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Round float32/FP16/BF16 values into E4M3FN codes stored safely as ``torch.uint8``."""
    finfo = torch.finfo(torch.float8_e4m3fn)
    clamped = tensor.detach().cpu().float().clamp(finfo.min, finfo.max)
    return clamped.to(torch.float8_e4m3fn).view(torch.uint8)


def _e2m1_byte_lut(device: torch.device) -> torch.Tensor:
    global _CPU_E2M1_BYTE_LUT
    if _CPU_E2M1_BYTE_LUT is None:
        vals = torch.tensor(E2M1_VALUES, dtype=torch.float32)
        indices = torch.arange(256, dtype=torch.long)
        _CPU_E2M1_BYTE_LUT = torch.stack((vals[indices & 0xF], vals[indices >> 4]), dim=-1)
    if device.type == "cpu":
        return _CPU_E2M1_BYTE_LUT
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _DEVICE_E2M1_BYTE_LUTS.get(key)
    if cached is None or cached.device != device:
        cached = _CPU_E2M1_BYTE_LUT.to(device)
        _DEVICE_E2M1_BYTE_LUTS[key] = cached
    return cached


def _e8m0_scale_to_float(scale: torch.Tensor) -> torch.Tensor:
    f8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if f8_e8m0 is not None and scale.dtype == f8_e8m0:
        return scale.view(torch.uint8).float()
    return scale.float()


def dequantize_fp8_tensor(
    weight: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    *,
    block_size: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """Dequantize scalar, per-row, or 2-D blockwise FP8 weights to ``dtype``."""
    w = e4m3fn_to_float(weight)
    s = scale.float()
    if s.ndim == 0 or s.numel() == 1:
        return (w * s.reshape(())).to(dtype)
    if w.ndim != 2:
        raise ValueError(f"expected 2-D weight tensor for FP8 dequantization, got {tuple(w.shape)}")
    if s.ndim == 1:
        if s.size(0) == w.size(0):
            return (w * s[:, None]).to(dtype)
        if s.size(0) == w.size(1):
            return (w * s[None, :]).to(dtype)
        raise ValueError(f"incompatible 1-D FP8 scale shape {tuple(s.shape)} for {tuple(w.shape)}")
    if s.ndim == 2:
        if s.shape == w.shape or (
            s.size(0) in (1, w.size(0)) and s.size(1) in (1, w.size(1))
        ):
            return (w * s).to(dtype)
        bh, bw = block_size if block_size is not None else (
            math.ceil(w.size(0) / s.size(0)),
            math.ceil(w.size(1) / s.size(1)),
        )
        expanded = s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[: w.size(0), : w.size(1)]
        if expanded.shape != w.shape:
            raise ValueError(f"incompatible 2-D FP8 scale shape {tuple(s.shape)} for {tuple(w.shape)}")
        return (w * expanded).to(dtype)
    raise ValueError(f"unsupported FP8 scale rank: {s.ndim}")


def dequantize_awq_w4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize AutoAWQ 4-bit GEMM tensors ``(in_f, out_f // 8)`` to ``(out_f, in_f)``."""
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    reverse_order = torch.tensor(_AWQ_REVERSE_ORDER, device=qweight.device, dtype=torch.long)

    w_nibbles = (qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    w_nibbles = w_nibbles[..., reverse_order].reshape(qweight.size(0), -1).float()

    z_nibbles = (qzeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    z_nibbles = z_nibbles[..., reverse_order].reshape(qzeros.size(0), -1).float()

    expanded_scales = scales.float().repeat_interleave(group_size, dim=0)[: qweight.size(0)]
    expanded_zeros = z_nibbles.repeat_interleave(group_size, dim=0)[: qweight.size(0)]
    weight_in_out = (w_nibbles - expanded_zeros) * expanded_scales
    return weight_in_out.transpose(0, 1).contiguous().to(dtype)


def pack_awq_w4(weight: torch.Tensor, *, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``(out_f, in_f)`` weight matrix into AutoAWQ GEMM ``(qweight, qzeros, scales)``."""
    w = weight.detach().cpu().float().transpose(0, 1).contiguous()
    in_f, out_f = w.shape
    if in_f % group_size or out_f % 8:
        raise ValueError("AWQ packing requires in_features % group_size == 0 and out_features % 8 == 0")

    grouped = w.view(in_f // group_size, group_size, out_f)
    w_min = grouped.amin(dim=1)
    w_max = grouped.amax(dim=1)
    scales = ((w_max - w_min) / 15.0).clamp_min(1e-8)
    zeros = (-w_min / scales).round().clamp(0, 15).to(torch.int32)

    q_int = (
        (grouped / scales[:, None, :] + zeros[:, None, :]).round().clamp(0, 15).to(torch.int32)
    ).view(in_f, out_f)

    def _pack_cols(mat: torch.Tensor) -> torch.Tensor:
        packed = torch.zeros((mat.size(0), mat.size(1) // 8), dtype=torch.int32)
        grouped_cols = mat.view(mat.size(0), mat.size(1) // 8, 8)
        for nibble_pos, col_idx in enumerate(_AWQ_ORDER):
            packed |= (grouped_cols[:, :, col_idx] & 0xF) << (nibble_pos * 4)
        return packed

    return _pack_cols(q_int), _pack_cols(zeros), scales.to(weight.dtype)


def dequantize_gptq_w4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: Optional[torch.Tensor] = None,
    *,
    group_size: int = 128,
    zero_offset: int = 1,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize AutoGPTQ 4-bit tensors ``(in_f // 8, out_f)`` to ``(out_f, in_f)``."""
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    w_nibbles = (qweight.to(torch.int32).unsqueeze(1) >> shifts[:, None]) & 0xF
    w_unpacked = w_nibbles.reshape(qweight.size(0) * 8, qweight.size(1)).float()

    z_nibbles = (qzeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    zeros = (z_nibbles.reshape(qzeros.size(0), qzeros.size(1) * 8) + zero_offset).float()

    in_f = w_unpacked.size(0)
    if g_idx is None:
        idx = torch.arange(in_f, device=qweight.device, dtype=torch.long) // group_size
    else:
        idx = g_idx.to(device=qweight.device, dtype=torch.long)
    weight_in_out = (w_unpacked - zeros[idx]) * scales.float()[idx]
    return weight_in_out.transpose(0, 1).contiguous().to(dtype)


def pack_gptq_w4(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    zero_offset: int = 1,
    perm: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``(out_f, in_f)`` weight matrix into AutoGPTQ ``(qweight, qzeros, scales, g_idx)``."""
    w = weight.detach().cpu().float().transpose(0, 1).contiguous()
    in_f, out_f = w.shape
    if in_f % group_size or in_f % 8 or out_f % 8:
        raise ValueError("GPTQ packing requires divisible group_size and multiples of 8")

    g_idx = torch.arange(in_f, dtype=torch.int32) // group_size
    if perm is not None:
        perm = perm.to(torch.long)
        inv_perm = torch.argsort(perm)
        w_ordered = w[perm]
    else:
        inv_perm = None
        w_ordered = w

    grouped = w_ordered.view(in_f // group_size, group_size, out_f)
    w_min = grouped.amin(dim=1)
    w_max = grouped.amax(dim=1)
    scales = ((w_max - w_min) / 15.0).clamp_min(1e-8)
    zeros = (-w_min / scales).round().clamp(1 if zero_offset else 0, 15).to(torch.int32)
    q_ordered = (
        (grouped / scales[:, None, :] + zeros[:, None, :]).round().clamp(0, 15).to(torch.int32)
    ).view(in_f, out_f)

    if inv_perm is not None:
        q_int = q_ordered[inv_perm]
        g_idx = g_idx[inv_perm].to(torch.int32)
    else:
        q_int = q_ordered

    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    qweight = ((q_int.view(in_f // 8, 8, out_f) & 0xF) << shifts[None, :, None]).sum(dim=1).to(torch.int32)
    stored_zeros = (zeros - zero_offset).clamp(0, 15).view(scales.size(0), out_f // 8, 8)
    qzeros = ((stored_zeros & 0xF) << shifts[None, None, :]).sum(dim=-1).to(torch.int32)
    return qweight, qzeros, scales.to(weight.dtype), g_idx


def dequantize_modelopt_nvfp4(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_amax: torch.Tensor,
    outer_scale_denominator: Optional[torch.Tensor] = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
    experts_per_chunk: int = 8,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 2-D or 3-D expert tensors to ``dtype``."""
    byte_lut = _e2m1_byte_lut(weight.device)
    denom = 1.0 if outer_scale_denominator is None else outer_scale_denominator.float()
    outer = weight_amax.float() / denom

    if weight.ndim == 2:
        rows, half_cols = weight.shape
        columns = half_cols * 2
        block_scale = e4m3fn_to_float(weight_scale)
        codes = weight.to(torch.uint8).long()
        values = byte_lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
        while outer.ndim < values.ndim:
            outer = outer.unsqueeze(-1)
        return (values * outer).reshape(rows, columns).to(dtype)

    if weight.ndim == 3:
        num_experts, rows, half_cols = weight.shape
        columns = half_cols * 2
        output = torch.empty((num_experts, rows, columns), dtype=dtype, device=weight.device)
        for start in range(0, num_experts, experts_per_chunk):
            experts = slice(start, start + experts_per_chunk)
            block_scale = e4m3fn_to_float(weight_scale[experts])
            codes = weight[experts].to(torch.uint8).long()
            values = byte_lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
            factor = outer if outer.ndim == 0 else outer[experts]
            while factor.ndim < values.ndim:
                factor = factor.unsqueeze(-1)
            output[experts] = (values * factor).reshape(-1, rows, columns).to(dtype)
        return output

    raise ValueError(f"expected 2-D or 3-D NVFP4 weight, got {tuple(weight.shape)}")


def pack_modelopt_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 2-D or 3-D tensor whose last dim is a multiple of 16 into ModelOpt NVFP4 tensors."""
    w = weight.detach().cpu().float()
    if w.size(-1) % 16:
        raise ValueError("NVFP4 packing requires last dimension divisible by 16")
    outer_denom = torch.tensor(6.0 * 448.0, dtype=torch.float32)
    if w.ndim == 3:
        amax = w.abs().amax(dim=(-2, -1)).clamp_min(1e-8)
        outer = (amax / outer_denom)[:, None, None]
    elif w.ndim == 2:
        amax = w.abs().amax().clamp_min(1e-8)
        outer = amax / outer_denom
    else:
        raise ValueError(f"expected 2-D or 3-D weight for NVFP4, got {tuple(w.shape)}")

    blocks = w.view(*w.shape[:-1], w.size(-1) // 16, 16)
    block_max = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    raw_block_scale = (block_max / (6.0 * outer)).clamp_min(1e-12)
    block_scale_u8 = float_to_e4m3fn_u8(raw_block_scale)
    block_scale = e4m3fn_to_float(block_scale_u8)

    eff_scale = (block_scale * outer)[..., None].clamp_min(1e-12)
    normalized = blocks / eff_scale
    palette = torch.tensor(E2M1_VALUES, dtype=torch.float32)
    idx = (normalized.unsqueeze(-1) - palette).abs().argmin(dim=-1).to(torch.uint8)
    packed = (idx[..., 0::2] | (idx[..., 1::2] << 4)).reshape(*w.shape[:-1], w.size(-1) // 2).contiguous()
    return packed, block_scale_u8, amax.to(torch.float32), outer_denom


def dequantize_modelopt_mxfp8(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    experts_per_chunk: int = 8,
) -> torch.Tensor:
    """Dequantize ModelOpt MXFP8 2-D or 3-D expert tensors with E8M0 per-32 scales."""
    if weight.ndim == 2:
        rows, cols = weight.shape
        block_scale = _e8m0_scale_to_float(weight_scale)
        values = e4m3fn_to_float(weight).view(*block_scale.shape, 32)
        values = values * torch.exp2(block_scale - 127.0)[..., None]
        return values.reshape(rows, cols).to(dtype)

    if weight.ndim == 3:
        num_experts, rows, cols = weight.shape
        output = torch.empty((num_experts, rows, cols), dtype=dtype, device=weight.device)
        for start in range(0, num_experts, experts_per_chunk):
            experts = slice(start, start + experts_per_chunk)
            block_scale = _e8m0_scale_to_float(weight_scale[experts])
            values = e4m3fn_to_float(weight[experts]).view(*block_scale.shape, 32)
            values = values * torch.exp2(block_scale - 127.0)[..., None]
            output[experts] = values.reshape(-1, rows, cols).to(dtype)
        return output

    raise ValueError(f"expected 2-D or 3-D MXFP8 weight, got {tuple(weight.shape)}")


def pack_modelopt_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2-D or 3-D tensor whose last dim is a multiple of 32 into ModelOpt MXFP8 tensors."""
    w = weight.detach().cpu().float()
    if w.size(-1) % 32:
        raise ValueError("MXFP8 packing requires last dimension divisible by 32")
    blocks = w.view(*w.shape[:-1], w.size(-1) // 32, 32)
    bmax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(-127, 127)
    scale_u8 = (exp + 127.0).to(torch.uint8)
    scale_val = torch.exp2(scale_u8.float() - 127.0)[..., None]
    q_u8 = float_to_e4m3fn_u8(blocks / scale_val).reshape(w.shape)
    return q_u8, scale_u8
