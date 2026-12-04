# INT8 KV Cache

## Overview

INT8 KV cache compression (`kv_cache_quantization="int8"`) quantizes appended keys and values into signed 8-bit integers with one scale per token and KV head, dequantizing back to the attention query dtype when read.
It shrinks KV cache memory nearly in half relative to BF16/FP16 (~4× vs. FP32) and operates across both contiguous and paged KV allocators, including copy-on-write prefix forks.

## How It Works

Given incoming `key` or `value` tensors of shape `(batch, num_kv_heads, tokens, head_dim)`, `quantize(tensor)` in `llm_inference_workshop/engine/compression/kv.py` computes symmetric per-token, per-head scales along `dim=-1`:

```text
data   = tensor.float()
scale_dtype = bfloat16 if tensor.dtype == bfloat16 else float32
scale  = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(finfo(scale_dtype).tiny)
q      = (data / scale).round().clamp(-127, 127).to(int8)
scale  = scale.to(scale_dtype)
dequantize(q, scale, dtype) = q.to(dtype) * scale.to(dtype)
```

For `Qwen/Qwen3-0.6B` (`28` layers, `8` KV heads, `D = head_dim = 128`), BF16 stores `2 * 28 * 8 * 128 * 2 = 114,688 bytes/token` (`112 KiB/token`), whereas INT8 KV with BF16 scales stores `28 * 8 * 2 * (128 + 2) = 58,240 bytes/token` (`56.875 KiB/token`, a 49.2% reduction before allocation overhead). FP16 and FP32 activations use FP32 scales.

```text
K, V [B, H_kv, T, D] (bf16 / fp16 / fp32)
   │
   ▼ quantize()
(K_int8, K_scale), (V_int8, V_scale)   [int8: D elems, 1 scale per token & head]
   ├─► QuantizedKVCache (contiguous): 4 capacity-doubling buffers + _shared CoW fork
   └─► PagedKVCache (PagePool int8=True): 4-tensor Pages of page_size + refs CoW
          │
          ▼ dequantize(..., query.dtype)
          ├─► paged_attention(): dequantizes a full short gather or one chunk at a time
          └─► QuantizedKVCache.update() / PagedKVCache.update(): materializes full [0:end] K, V
```

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/__init__.py`: stores `CompressionConfig(kv_cache_quantization="int8")`.
- `llm_inference_workshop/engine/compression/kv.py`: defines `quantize()`, `dequantize()`, and `QuantizedKVCache` (subclasses `ContiguousKVCache` with 4-tensor per-layer storage `(key_data, key_scale, value_data, value_scale)`, `max(end, target_cap, 64)` buffer growth, `truncate()`, and `_shared` CoW `fork()`).
- `llm_inference_workshop/engine/kv_cache/paged.py`: `PagePool(..., int8=True)` allocates 4-tensor `Page` blocks; `PagedKVCache.append()` writes `(*quantize(key), *quantize(value))` with CoW tail splitting; `PagedKVCache.blocks()` yields `(dequantize(*parts[:2], dtype), dequantize(*parts[2:], dtype))` one page at a time.
- `llm_inference_workshop/engine/attention/online.py`: `paged_attention()` gathers one short KV sequence for SDPA or gathers bounded ranges for `OnlineSoftmax`.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine.__init__()` sets `int8 = options.compression.kv_cache_quantization == "int8"`, passing `int8=int8` to `PagePool` when paged and choosing `QuantizedKVCache` when contiguous.

The dequantizer multiplies in the requested activation dtype. With paged attention, each gathered range expands its KV bytes together. In a `batch=1` eager PyTorch MPS comparison on an Apple M4 Max (32-core GPU, 410 GB/s) with Qwen3-0.6B, paged INT8 KV TPOT improved from 170.36 to 36.71 ms; this eager reference path has no custom Metal kernel and sits separate from the dense BF16 baselines (`121.86 tok/s` MPS, `228.95 tok/s` MLX). [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3-paged.xml` (or `configs/qwen3.xml` for contiguous KV, or `configs/qwen3-mps.xml` on Apple Silicon):

```bash
python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
```

1. Run a baseline batch of 4 long prompts (**Add prompt**) with **Max tokens per prompt** set to `128` or `256` while **KV compression** is on **Original precision** (use a second warm run as baseline).
2. Under **Model execution** -> **Attention ↔ KV cache**, click **KV compression** -> **INT8 KV cache** (changing KV compression recreates the runner without reloading weights) and re-run the same batch.
3. Inspect **Compare runs**; also test **KV allocation** = **Contiguous** + **PyTorch SDPA** vs. **Paged** + **Blockwise paged** to compare full-sequence vs. blockwise dequantization.

To configure INT8 KV cache in XML (for `llm-inference-workshop --config ...`) or benchmark GPU memory and latency with `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>cache-aware</scheduler>
    <kv_cache>paged</kv_cache>
    <prefix>radix</prefix>
    <attention>paged</attention>
    <kv_cache_quantization>int8</kv_cache_quantization>
    <max_new_tokens>128</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3-paged.xml \
  --selection 'int8-kv:kv_cache_quantization=int8' \
  --prompt "Explain paged attention, online softmax, prefix radix trees, and INT8 KV cache scaling in detail." \
  --extra-prompt "Describe copy-on-write page reference counting across shared prompt prefixes." \
  --extra-prompt "Compare contiguous capacity-doubling KV buffers with fixed-size page pools." \
  --extra-prompt "Analyze memory bandwidth vs compute bottlenecks during autoregressive decoding." \
  --output-tokens 128 --warmup 2 --runs 5 --gpu-metrics-device 0 --detailed
```

Note that `bench.py --config` without `--compare-serving` rejects non-default `compression` via `require_layer_runtime()`.
Compare against **Original precision**:
- **Peak memory / Mean memory**: KV growth with batch size and context length drops by nearly 2× vs. BF16 (~4× vs. FP32).
- **TTFT / TPOT**: include the cost of quantization and dequantization. Compare both settings on your sequence lengths and device.
- **reused_tokens**: preserved identically under **Hash-based APC** and **Radix tree** (`QuantizedKVCache.fork` and `PagedKVCache.fork` both keep KV quantized).

## Constraints and Trade-offs

- **Incompatible options (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`, `llm_inference_workshop/web/static/app.js`)**: `attention=flash-graph`, `parallelism=context`, and Apple `mlx` forbid `kv_cache_quantization="int8"`. In the Playground UI, choosing **INT8 KV cache** downgrades `flash-graph` to `flash`, switching to `context` resets KV compression to `none`, and MLX disables `int8` (`"PyTorch only"`).
- **Materialization trade-off (`llm_inference_workshop/engine/compression/kv.py`, `llm_inference_workshop/engine/kv_cache/paged.py`)**: because `standard`, `sdpa`, and `flash` expect dense `(k, v)` tensors, `QuantizedKVCache.update()` and `PagedKVCache.update()` dequantize all `[0:end]` tokens at every decode step; pairing `kv_cache_quantization=int8` with `kv_cache=paged` + `attention=paged` can dequantize gathered pages together. Longer sequences use 512-token blocks for online softmax.
- **Precision vs. capacity**: symmetric per-token, per-head INT8 quantization (`[-127, 127]`) cuts stored BF16 KV tensor bytes by about 49% with minor rounding noise, though extreme channel outliers can perturb borderline logits.
- **References**:
  - Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (ICML 2024).
  - Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization* (NeurIPS 2024).
  - Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
