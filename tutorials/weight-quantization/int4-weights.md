# INT4 Weights (NF4)

## Overview

Set `weight_quantization=int4` to store weights as 4-bit NormalFloat (NF4) codes. NF4
concentrates more of its codebook near zero, where many model weights lie. The runtime stores
two codes per byte and a scale per group. Try it when model weight storage is the bottleneck,
then measure how the quantized model answers your prompts.

## How It Works

1. Split each output row into groups of 64 columns when the shape allows it. Pick a smaller divisor or a row-wide group for other shapes.
2. Divide each group by its maximum absolute value. Bucket the normalized weights into a 16-entry NF4 codebook, then pack two codes into each byte.
3. Look up the two codes and multiply by the group scale to recover weights in the activation dtype. An eligible MPS workload can use grouped matrix multiplication and apply each scale to the partial result.
4. Keep input embeddings and the LM head tied when the checkpoint ties those weights. Embedding lookup expands only the requested rows.

```text
weights → group scale and nearest NF4 code → packed nibbles
packed nibbles → pair of codebook values → group-scaled result
```

## Implementation in This Codebase

| Component | Role |
| --- | --- |
| `quantize_int4` | Chooses the group size and packs NF4 indices |
| `Int4Linear` | Runs the grouped MPS or dtype-native dequantization path |
| `Int4Embedding` | Dequantizes selected token rows |
| `quantize_model` | Converts eligible modules and preserves packed QKV splits |

See [runtime weight
code](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/weights.py).
CUDA uses an integer lookup table with a dtype-native dequantization path. The current
checkout has local dispatch and numerical coverage for that path.

## Try It in the Workshop

```bash
python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
```

1. Choose **Separate gate + up** for **SwiGLU MLP** and run with **Original precision**.
2. Change **Weight compression** to **INT4 weights**. Warm up after the model reload, then run the same prompt and output limit.
3. Compare **Peak MiB**, **TPOT**, and the answer. Check the answer on your own workload before choosing this precision.

## Constraints and Trade-offs

- On an Apple M4 Max (32-core GPU, 410 GB/s) with Qwen3-0.6B, uniform INT4 generated 4.73 tokens/s and optimized NF4 generated 15.98 tokens/s
  with 28 input and 32 output tokens. Static NF4 weights occupied 302.07 MiB.
  Prefill logit cosine against the same-device dense BF16 reference rose from 0.819 to 0.948.
  The revisions used different RoPE and warm-up settings. This `batch=1` eager PyTorch MPS path uses `mlp=separate` with no fused Metal GEMV kernel (~1% of 410 GB/s effective weight bandwidth); compare against the dense MPS (`121.86 tok/s`) and MLX (`228.95 tok/s`) baselines in the measurements table. [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)
- Runtime weight quantization requires unsharded PyTorch layers, `mlp=separate`, and attention outside CUDA graph replay.
- The PyTorch checkpoint loader supports AWQ GEMM, GPTQ, and ModelOpt NVFP4 as separate disk formats. Loading a supported checkpoint reconstructs floating-point weights. Apply runtime NF4 explicitly if you also want compressed in-memory storage. [Checkpoint loading](original-precision.md)
