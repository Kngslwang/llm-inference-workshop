# FP8 Weight Compression

## Overview

Runtime FP8 uses the E4M3FN format, with four exponent bits, three mantissa bits and a sign
bit. Its spacing grows with magnitude, and each weight row has a scale. Choose **FP8 weights**
when you want to compare its memory and output quality with INT8 and NF4.

## How It Works

1. Normalize weights per row using the finite E4M3FN limit of 448.
2. Store one E4M3FN code per weight in a `uint8` tensor.
3. On CPU and CUDA, PyTorch can reinterpret the bytes as `float8_e4m3fn`. On MPS, the loader uses a 256-entry lookup table in the requested compute dtype.
4. BF16 and FP32 paths apply row scales after the multiplication. FP16 applies scales first to limit overflow.
5. CUDA can use `torch._scaled_mm` on eligible shapes. SM89 uses tensor-wise scaling and SM90+
can use row-wise scaling. The FP16 fast path requests FP32 output before its final cast.

```text
Weight rows → scaled E4M3FN bytes → dtype-native lookup or float8 view
                                            └→ eligible CUDA scaled matmul
```

## Implementation in This Codebase

| Component | Role |
| --- | --- |
| `quantize_fp8_rows` | Encodes rows and stores scales |
| `FP8Linear` and `FP8Embedding` | Run weight-compressed matrix multiplication and embedding lookup |
| `e4m3fn_to_float` | Decodes raw codes from native views or dtype-specific lookup tables |
| `dequantize_fp8_tensor` | Loads external FP8 checkpoints with supported scale layouts |

See [runtime weight
modules](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/weights.py)
and [checkpoint
formats](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/formats.py).
The PyTorch loader recognizes native FP8, FP8 compressed-tensors without a checkpoint KV
scheme, and ModelOpt FP8 or MXFP8. These formats describe checkpoint storage. The runtime
selection controls how the loaded model stores weights.

## Try It in the Workshop

```bash
python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
```

1. Set **SwiGLU MLP** to **Separate gate + up**.
2. Warm up and record an **Original precision** run. Repeat with **FP8 weights**.
3. Compare memory and latency, then repeat with [INT8 weights](int8-weights.md).

## Constraints and Trade-offs

- With real Qwen3-0.6B weights on an Apple M4 Max (32-core GPU, 410 GB/s), tuned MPS configurations improved from 5.54 to 12.80 tokens/s for 28 input and 32 output tokens. Optimized prefill cosine against dense BF16 was 0.99549. This `batch=1` eager PyTorch MPS run uses `mlp=separate` with no fused Metal GEMV kernel (~2% of 410 GB/s effective weight bandwidth); compare against the dense MPS (`121.86 tok/s`) and MLX (`228.95 tok/s`) baselines in the measurements table. [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)
- Use unsharded PyTorch layers with a separate gate/up MLP. CUDA graph replay and native MLX use original runtime weight precision.
- Local CUDA tests cover eligible dispatch and numerical behavior against a reference. The NVIDIA fast paths still need device benchmarks. [CUDA parity tests](https://github.com/Kngslwang/llm-inference-workshop/blob/main/tests/test_cuda_optimization_and_parity.py)
