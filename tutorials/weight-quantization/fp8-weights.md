# FP8 Weights

## Overview

FP8 weight compression (`weight_quantization="fp8"`) quantizes model weights into 8-bit IEEE/OCP **E4M3FN** floating-point codes with per-row FP32 scales, combining 2× memory reduction with floating-point exponent dynamic range that preserves outlier weights better than uniform INT8 grids.
The SafeTensors checkpoint loader also supports pre-quantized **HF FP8**, **compressed-tensors FP8**, and **ModelOpt MXFP8 / FP8** checkpoints out of the box.

## How It Works

Every `nn.Linear` and `nn.Embedding` tensor is scaled per output row to the finite E4M3FN range (`max_fp8 = 448.0`) and cast to `float8_e4m3fn`:

```text
data   = weight.detach().float()
scale  = (data.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
codes  = (data / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
dequant(codes, scale, dtype) = (e4m3fn_to_float(codes) * scale).to(dtype)
```

Because PyTorch MPS does not natively support moving `torch.float8_e4m3fn` storage directly to Metal buffers, `FP8WeightRows` stores raw E4M3FN byte codes as `torch.uint8`:
- On **CPU and CUDA**, `e4m3fn_to_float()` uses zero-copy `.view(torch.float8_e4m3fn).float()`.
- On **Apple Silicon MPS**, `e4m3fn_to_float()` looks up a cached 256-entry FP32 table (`_e4m3fn_lut`), keeping execution fast and bit-exact across devices.

```text
Load SafeTensors ─┬─ Dense BF16 + weight_quantization="fp8" ─► quantize_model(..., mode="fp8")
                  │    └─ FP8Linear / FP8Embedding (uint8 E4M3FN bytes + FP32 row scales)
                  └─ Pre-quantized FP8 / MXFP8 checkpoint ─► dequantize_fp8_tensor / _mxfp8
                       └─ supports scalar, per-row, 2-D blockwise, and E8M0 per-32 scales
```

For pre-quantized checkpoints:
- **HF FP8 / `compressed-tensors` FP8**: multiplies `e4m3fn_to_float(weight)` by scalar, 1-D per-row, or 2-D blockwise `weight_scale_inv` / `weight_scale` factors (`weight_block_size`), dropping auxiliary calibration keys (`input_scale`, `activation_scale`).
- **ModelOpt MXFP8**: multiplies `e4m3fn_to_float(weight)` in 32-element blocks by E8M0 power-of-two block exponents `2 ** (scale - 127)`.

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/formats.py`: provides `e4m3fn_to_float()`, `float_to_e4m3fn_u8()`, `dequantize_fp8_tensor()`, and `dequantize_modelopt_mxfp8()`.
- `llm_inference_workshop/engine/compression/weights.py`: defines `FP8WeightRows`, `FP8Linear`, `FP8Embedding`, `quantize_fp8_rows()`, and `dequantize_fp8_rows()`.
- `llm_inference_workshop/models/checkpoint.py`: handles pre-quantized `fp8`, `compressed-tensors`, and `modelopt_mxfp8` SafeTensors checkpoints during `load_weights()`.
- `llm_inference_workshop/config.py`: exposes `"fp8"` in `ENGINE_CHOICES["weight_quantization"]`.
- `llm_inference_workshop/web/inference.py`: keys cached model reloads on `weight_quantization` so toggling between `none`, `int8`, `int4`, and `fp8` reloads weights cleanly.

## Try It in the Workshop

Start the Web Playground (for example on Apple Metal MPS or NVIDIA CUDA with `mlp=separate`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Run twice on **Original precision** to capture a warm baseline.
2. Click **Weight compression** -> **FP8 weights** under **Batch construction & model runner**.
3. Run again and compare **Peak memory** (~49% weight footprint reduction vs. BF16) and output quality against INT8 and INT4.

To configure FP8 weight compression in an XML preset (`llm_inference_workshop/cli.py`):

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>auto</device>
    <weight_quantization>fp8</weight_quantization>
    <mlp>separate</mlp>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

## Constraints and Trade-offs

- **PyTorch runtime restrictions (`llm_inference_workshop/engine/runner.py`)**: runtime `fp8` shares the same guardrails as `int8` and `int4`—unsharded layers, `mlp=separate`, single-GPU or `pipeline` placement, and no `flash-graph` CUDA graph capture. MLX rejects runtime weight compression (`llm_inference_workshop/engine/mlx_backend.py`).
- **E4M3FN vs. INT8**: 4 exponent bits + 3 mantissa bits represent extreme weight magnitudes up to `±448.0` cleanly with minimal clamping, whereas uniform INT8 devotes all 7 magnitude bits to uniform spacing near zero. Because runtime `FP8Linear` dequantizes slices of up to `chunk = 8192` rows before calling `F.linear`, memory savings are immediate while compute throughput follows dense GEMM speed minus dequantization overhead.
- **References**:
  - Micikevicius et al., *FP8 Formats for Deep Learning* (2022).
  - Open Compute Project, *OCP 8-bit Floating Point Specification (OFP8)* & *OCP Microscaling Formats (MX)*.
