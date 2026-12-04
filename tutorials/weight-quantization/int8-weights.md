# INT8 Weight Compression

## Overview

Runtime INT8 quantization replaces floating-point weight rows with signed bytes and row
scales. This reduces resident weight memory. Keep prompt length, output limit, and model fixed
when you compare it with original precision.

## How It Works

1. Compute a scale from the largest absolute weight in each row.
2. Round the scaled weights into `[-127, 127]` and store them as INT8.
3. For BF16 and FP32 activations, the reference path multiplies by the converted INT8 weights and applies row scales to the output. For FP16, it applies the scale before multiplication to avoid overflowing the unscaled result.
4. On supported CUDA shapes and hardware, the compiled INT8 matmul path quantizes activations per row, multiplies INT8 matrices, then rescales the result.

```text
Weight row → row scale + INT8 values
Decode input × converted INT8 rows → apply output scales → logits
```

The runtime splits large output projections into blocks of up to 65,536 rows. For a tied head
and embedding, both modules share the same quantized weight rows. Embedding lookup expands
only the selected rows.

## Implementation in This Codebase

| Component | Role |
| --- | --- |
| `WeightRows` | Stores the quantized values and scales |
| `Int8Linear` | Runs the dtype-native reference or eligible CUDA path |
| `Int8Embedding` | Gathers and expands token rows |
| `load_model` | Validates MLP and sharding choices before converting weights |

See [weight
modules](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/weights.py)
and [model
loading](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/decoding/greedy.py).

## Try It in the Workshop

```bash
python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
```

1. Select **Separate gate + up** and run with **Original precision**.
2. Switch to **INT8 weights**, warm up to reload the model, then repeat the same run.
3. Compare latency, throughput and **Peak MiB**. Judge answer changes on representative prompts.

## Constraints and Trade-offs

- Qwen3-0.6B on an Apple M4 Max (32-core GPU, 410 GB/s) improved from 8.51 to 57.11 tokens/s across the tuned revisions,
  with a 28-token prompt and 32 generated tokens. The optimized weights occupied 569.45 MiB and the prefill cosine against dense BF16 was 0.99909. This `batch=1` eager PyTorch MPS run uses `mlp=separate` with no fused Metal GEMV kernel (~8% of 410 GB/s effective weight bandwidth); compare against the dense MPS (`121.86 tok/s`) and MLX (`228.95 tok/s`) baselines in the measurements table. [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)
- Use PyTorch, unsharded layers and a separate gate/up MLP. Select eager attention for CUDA weight compression.
- CUDA INT8 has local dispatch and numerical coverage. A physical NVIDIA run is still needed to measure kernel throughput. [CUDA parity tests](https://github.com/Kngslwang/llm-inference-workshop/blob/main/tests/test_cuda_optimization_and_parity.py)
