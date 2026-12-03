# INT4 Weights

## Overview

INT4 weight compression (`weight_quantization="int4"`) applies post-load group-wise 4-bit symmetric weight-only quantization to every `nn.Linear` and `nn.Embedding` layer, packing two 4-bit weights into each `uint8` byte to reduce weight footprint by ~75% relative to BF16/FP16.
In addition to runtime compression of dense checkpoints, the SafeTensors loader natively reads pre-quantized 4-bit checkpoints in **AWQ**, **GPTQ**, and **ModelOpt NVFP4** formats.

## How It Works

For runtime `weight_quantization="int4"`, `quantize_int4()` splits each row of shape `(out_features, in_features)` into fixed groups along `dim=-1` (selecting the largest valid group size from `(128, 64, 32, 16, 8, 4, 2)` that divides `in_features`, or falling back to a single row-wide group):

```text
grouped = weight.float().view(rows, num_groups, group_size)
scale   = (grouped.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(tiny)
q_nibs  = ((grouped / scale).round().clamp(-7, 7).to(uint8) + 8)
packed  = q_nibs[:, 0::2] | (q_nibs[:, 1::2] << 4)   # 2 weights per uint8 byte
```

Storing unbiased nibble codes `[1, 15]` lets `dequantize_int4()` reconstruct both even and odd columns cleanly with `(nibble.int16 - 8) * scale` without sign-extension branches across CPU, CUDA, and Apple Silicon MPS.

```text
Runtime INT4 path:
  Load SafeTensors ─► quantize_model(model, mode="int4")
                        ├─ by_weight[id(w)] deduplicates tied embeddings & lm_head
                        ├─ nn.Linear ─► Int4Linear (chunk=8192 row slices -> dequant -> F.linear)
                        └─ nn.Embedding ─► Int4Embedding (gather packed rows -> dequant)

Pre-quantized checkpoint path (AWQ / GPTQ / ModelOpt NVFP4):
  config.json (quantization_config) ─► validate_quantization_config()
                        └─ load_weights() ─► dequantize_*_w4 / _nvfp4 -> target param dtype
```

When loading pre-quantized checkpoints:
- **AWQ W4A16**: unpacks AutoAWQ GEMM `qweight` and `qzeros` nibbles using `AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)` and restores `((w - zeros) * scales).T`.
- **GPTQ W4A16**: unpacks 32-bit `qweight` and `qzeros` (handling `gptq` `+1` zero offset vs `gptq_v2` `0` offset) and indexes group scales/zeros through `g_idx` (supporting both sequential and `desc_act=True` activation order).
- **ModelOpt NVFP4**: decodes pairs of 4-bit `E2M1` codes per byte using E4M3FN per-16-element block scales and per-tensor/per-expert outer scale factors `weight_amax / weight_outer_scale_denominator` (used by `thinkingmachines/Inkling-2-Mini` MoE experts).

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/weights.py`: implements `quantize_int4()`, `dequantize_int4()`, `Int4WeightRows`, `Int4Linear`, `Int4Embedding`, and `quantize_model(model, mode="int4")`.
- `llm_inference_workshop/engine/compression/formats.py`: implements `validate_quantization_config()`, `dequantize_awq_w4()`, `dequantize_gptq_w4()`, and `dequantize_modelopt_nvfp4()`.
- `llm_inference_workshop/models/checkpoint.py`: detects `quantization_config` and reconstructs pre-quantized AWQ, GPTQ, and NVFP4 tensors on load (including packed QKV splitting).
- `llm_inference_workshop/models/config.py`: validates `quantization_config` instead of rejecting supported quantized checkpoints.
- `llm_inference_workshop/engine/decoding/greedy.py`: passes `mode=engine.compression.weight_quantization` into `quantize_model()`.
- `llm_inference_workshop/engine/runner.py`: enables `weight_quantization="int4"` alongside `none`, `int8`, and `fp8`.

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3.xml` or `configs/qwen2.5-0.5b.xml` (switching **SwiGLU MLP** to **Separate gate + up** if your preset uses `packed`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Run twice on **Original precision** and record the second warm run as baseline.
2. Under **Batch construction & model runner**, open **Weight compression** and select **INT4 weights**.
3. Run inference again and check **Compare runs** (`Peak memory` drops by up to ~70–75% of dense BF16 weight bytes, while `TPOT` rises relative to unquantized cuBLAS/MPS GEMM because PyTorch dequantizes groups on the fly).

To run via XML config in the CLI (`llm_inference_workshop/cli.py`):

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen2.5-0.5B-Instruct</model_id>
    <device>auto</device>
    <weight_quantization>int4</weight_quantization>
    <mlp>separate</mlp>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

## Constraints and Trade-offs

- **PyTorch execution & layer constraints (`llm_inference_workshop/engine/runner.py`)**: runtime `int4` weight compression requires `parallelism` != `tensor`/`expert`, unsharded layers, `mlp=separate`, and non-`flash-graph` attention (`attention=flash-graph` forbids weight compression). Apple MLX currently rejects runtime weight compression (`"PyTorch only"`).
- **Pre-quantized memory semantics**: pre-quantized AWQ, GPTQ, and NVFP4 checkpoints are dequantized during `load_weights()` into the target floating-point dtype unless runtime `weight_quantization` is also enabled, allowing reference execution without specialized CUDA W4A16 kernels while validating exact numerical dequantization.
- **Accuracy vs. footprint**: group-wise symmetric INT4 (`group_size <= 128`) trades higher quantization noise than INT8 or FP8 for ~2× smaller weight storage than INT8.
- **References**:
  - Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR 2023).
  - Lin et al., *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration* (MLSys 2024).
