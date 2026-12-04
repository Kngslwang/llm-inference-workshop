# Original Precision

## Overview

Original precision (`weight_quantization=None`) keeps every model weight—token embeddings, attention projections, RMSNorm parameters, MLP projections, and the LM head—in the checkpoint's native floating-point precision (or the backend's preferred floating-point dtype).
It preserves exact checkpoint numerics, shares tied embedding and LM-head weights directly in device memory, and unlocks all fused, tensor-parallel, CUDA graph, and Apple MLX execution paths.

## How It Works

When `CompressionConfig.weight_quantization` is `None`, `load_model()` resolves the PyTorch dtype via `preferred_torch_dtype(device, config)`:

```text
CUDA:  "auto" -> checkpoint config.torch_dtype (bfloat16 / float16 / float32)
MPS:   bfloat16 if mps_supports_bfloat16() else float16 (float32 if checkpoint is float32)
CPU:   torch.float32
MLX:   _mx_dtype_from_config -> mx.bfloat16 / mx.float16 / mx.float32
```

Weights load directly from SafeTensors into `nn.Linear` and `nn.Embedding` (or `PackedQKVLinear`, `PackedSwiGLU`, and sharded parallel layers).
When `config.tie_word_embeddings` is `True` and `engine.embedding == engine.lm_head`, `load_model()` aliases `model.lm_head.weight = model.model.embed_tokens.weight`:

```text
Tied vocabulary table savings (Qwen/Qwen3-0.6B, vocab_size=151936, hidden_size=1024):
  BF16 / FP16 (2 bytes): 151,936 * 1,024 * 2 = 311,164,928 bytes (~296.8 MiB) stored once
  FP32        (4 bytes): 151,936 * 1,024 * 4 = 622,329,856 bytes (~593.5 MiB) stored once
```

The PyTorch loader can reconstruct floating-point weights from supported pre-quantized checkpoints, including FP8, FP8 compressed-tensors, AWQ GEMM, GPTQ, and ModelOpt FP8, NVFP4 and MXFP8. Original runtime precision uses the reconstructed weights when the source checkpoint is quantized.

| Property | Original Precision (`none`) | INT8 Weights (`int8`) |
| --- | --- | --- |
| Weight storage format | Native FP (`bf16` / `fp16` / `fp32`) | `int8` matrix + `fp32` per-row scales |
| Bytes per weight parameter | `2` bytes (`bf16`/`fp16`) or `4` (`fp32`) | `~1` byte + `4` bytes per output row |
| Linear / Embedding forward | Native `F.linear` / table gather | Chunked `dequantize()` to `hidden.dtype` + `F.linear` |
| Tied embedding & LM head | Direct `Parameter` alias | Shared `WeightRows` buffer object |
| Allowed backends & layers | All (`flash-graph`, `packed` MLP, parallel, MLX) | Single/pipeline PyTorch only, `mlp=separate` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/__init__.py`: defines `CompressionConfig` with default `weight_quantization: Optional[str] = None`.
- `llm_inference_workshop/engine/decoding/greedy.py`: `preferred_torch_dtype()`, `mps_supports_bfloat16()`, and `load_model()` load weights in native precision, skip `quantize_model()`, and alias `lm_head.weight` to `embed_tokens.weight` when tied.
- `llm_inference_workshop/models/checkpoint.py` & `llm_inference_workshop/models/_decoder.py`: `DecoderModule.from_pretrained()` and `load_weights()` map checkpoint tensors directly into packed or separate parameters without quantization.
- `llm_inference_workshop/layers/variants.py`: `configure_layers()` fuses `PackedSwiGLU` and shards parallel layers directly on native `nn.Parameter` weights without dequantization wrappers.
- `llm_inference_workshop/engine/mlx_backend.py`: `_mx_dtype_from_config()`, `MLXCausalLM`, and `_load_mlx_weights()` run exclusively in original precision.
- `llm_inference_workshop/web/inference.py`: `InferenceService.validate()` maps UI `"none"` to `None`, and `prepare()` includes `weight_quantization` in `model_key` so changing weight precision triggers a clean model reload (while toggling KV compression or scheduler/prefix settings reuses the loaded weights).

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3.xml` (or `configs/qwen3-graph-optimized.xml` on CUDA with FlashAttention 2, `configs/qwen3-mps.xml`, or `configs/qwen3-mlx.xml`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Under **Batch construction & model runner**, verify **Weight compression** is **Original precision**.
2. Click **Run inference** twice (use the second warm run as baseline), noting **Peak memory**, **Mean memory**, **TTFT**, **TPOT**, and **Output throughput** in **Performance**.
3. Switch **Weight compression** to **INT8 weights** (requires `mlp=separate`, already set in `configs/qwen3.xml`), wait for `"Loading selected layers…"` to finish reloading, run twice, and inspect **Compare runs**.

To configure original precision explicitly in XML (as in `configs/qwen3.xml` for `llm-inference-workshop --config configs/qwen3.xml --prompt "..."` or `bench.py --config configs/qwen3.xml`) and compare against INT8 weights with GPU memory telemetry:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <weight_quantization>none</weight_quantization>
    <mlp>separate</mlp>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'int8-weights:weight_quantization=int8' \
  --prompt "The capital of France is" \
  --output-tokens 64 --warmup 2 --runs 5 --gpu-metrics-device 0 --detailed
```

Compare against **INT8 weights**:
- **Peak memory / Mean memory**: roughly double the resident weight memory in BF16 (~4× in FP32) relative to INT8 weights.
- **TTFT / TPOT**: faster per-step execution because `F.linear` operates directly on resident weights without runtime dequantization, and `flash-graph` + `packed` MLP remain unlocked.
- **reused_tokens**: independent of weight precision (`0` unless **Prefix reuse** is **Hash-based APC** or **Radix tree**).

## Constraints and Trade-offs

- **Checkpoint validation**. The loader reports an explicit error for unsupported formats, including AWQ GEMV or a configured compressed-tensors KV scheme. Native MLX requires unquantized SafeTensors. [Format validation](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/formats.py)
- **Required for advanced execution (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`, `llm_inference_workshop/web/static/app.js`)**: `attention=flash-graph`, `parallelism=tensor`, `parallelism=expert`, `mlp=packed`, tensor-sharded layer choices, and Apple `mlx` all require `weight_quantization=none`.
- **Trade-off**: pays ~2× model weight memory over INT8 (`bf16`/`fp16`), in exchange for exact checkpoint numerics, zero dequantization latency, and full compatibility with fused kernels and CUDA graphs.
- **References**:
  - Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (NeurIPS 2022).
  - Micikevicius et al., *Mixed Precision Training* (ICLR 2018).
