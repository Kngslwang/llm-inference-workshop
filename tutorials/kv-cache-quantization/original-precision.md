# Original Precision

## Overview

Original precision KV storage (`kv_cache_quantization=None`) keeps cached keys and values in the model's active activation dtype (`bfloat16`, `float16`, or `float32`) without quantizing on write or rescaling on read.
It eliminates KV quantization noise and per-step dequantization compute, and is mandatory for CUDA graph decode (`flash-graph`), context parallelism, and native Apple MLX execution.

## How It Works

Each decoder layer stores keys and values of shape `(batch, num_kv_heads, seq_len, head_dim)` in the active cache allocator:

- **Contiguous (`ContiguousKVCache` / `MLXKVCache`)**: capacity-doubling dense tensors `capacity = max(end, target_cap, 64)`, reusing buffers in-place when unshared and copying on CoW after `fork()`.
- **Paged (`PagedKVCache`)**: fixed-size physical `Page(tensors=(k_page, v_page), refs=1)` blocks of `page_size` tokens managed by `PagePool(page_size, capacity, int8=False)`.
- **CUDA graph arena (`GraphDecoder`)**: preallocated `(2, num_layers, max_batch_size, capacity, num_kv_heads, head_dim)` FP16/BF16 buffer indexed by `cache_batch_idx`.

Per-token KV footprint across all layers grows linearly with context length and active batch size:

```text
bytes_per_token = 2 * num_hidden_layers * num_key_value_heads * head_dim * sizeof(dtype)
Qwen/Qwen3-0.6B (28 layers, 8 KV heads, head_dim=128, BF16 = 2 bytes):
  2 * 28 * 8 * 128 * 2 = 114,688 bytes/token (112 KiB/token; 224 MiB per 2,048 tokens)
```

| Property | Original Precision (`none`) | INT8 KV Cache (`int8`) |
| --- | --- | --- |
| Tensors stored per layer / page | `2` (`key`, `value`) | `4` (`k_data`, `k_scale`, `v_data`, `v_scale`) |
| `Qwen/Qwen3-0.6B` BF16 KV cost | `112 KiB / token` | `57.75 KiB / token` (`~51.6%` of BF16) |
| Read / write overhead | Direct slice copy / read | `quantize()` on append + `dequantize()` on read |
| Compatible backends | All (`flash-graph`, `context`, `mlx`, `paged`) | `contiguous` or `paged` PyTorch (`standard`/`sdpa`/`flash`/`paged`) |

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/__init__.py`: defines `CompressionConfig` with default `kv_cache_quantization: Optional[str] = None`.
- `llm_inference_workshop/engine/kv_cache/contiguous.py`: `ContiguousKVCache` manages uncompressed per-layer `(k, v)` buffers with `update()`, `truncate()`, `fork()`, and `close()`.
- `llm_inference_workshop/engine/kv_cache/paged.py`: `PagePool(..., int8=False)` allocates 2-tensor `Page` blocks, and `PagedKVCache.blocks()` yields uncompressed slices directly to `paged_attention()` or `update()`.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine.__init__()` evaluates `int8 = options.compression.kv_cache_quantization == "int8"`, selecting `ContiguousKVCache` when `not paged and not int8` and `PagePool(..., int8=False)` when paged.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`, `llm_inference_workshop/engine/parallelism/context.py`, and `llm_inference_workshop/engine/mlx_backend.py`: `GraphDecoder`, `ContextKVCache`, and `MLXKVCache` store uncompressed KV tensors natively.

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3.xml` or `configs/qwen3-paged.xml` (or `configs/qwen3-mps.xml` / `configs/qwen3-mlx.xml` on Apple Silicon):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Under **Model execution** -> **Attention ↔ KV cache**, confirm **KV compression** is set to **Original precision**.
2. Click **Add prompt** to submit 4 long prompts (100+ tokens each) with **Max tokens per prompt** set to `256`, and click **Run inference** twice (use the second warm run as baseline).
3. Switch **KV compression** to **INT8 KV cache** (note weight reload is skipped because `kv_cache_quantization` is excluded from `model_key` in `llm_inference_workshop/web/inference.py`), re-run, and compare in **Compare runs**.

To configure original KV precision in XML (as in `configs/qwen3.xml`, runnable via `llm-inference-workshop --config configs/qwen3.xml --prompt "..."` or `bench.py --config configs/qwen3.xml`) and compare against INT8 KV cache via `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <kv_cache>contiguous</kv_cache>
    <kv_cache_quantization>none</kv_cache_quantization>
    <max_new_tokens>128</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'int8-kv:kv_cache_quantization=int8' \
  --prompt "Write a detailed technical comparison of contiguous KV allocation, paged KV allocation, prefix trees, and quantized attention caches across long-context decoding." \
  --extra-prompt "Explain grouped-query attention memory bandwidth bounds in detail." \
  --extra-prompt "Describe CUDA graph capture constraints for variable batch decoding." \
  --extra-prompt "Summarize online softmax across paged KV blocks." \
  --output-tokens 128 --warmup 2 --runs 5 --gpu-metrics-device 0 --detailed
```

Compare against **INT8 KV cache**:
- **Peak memory / Mean memory**: grows faster as sequence length and batch size scale (`112 KiB/tok` vs. `57.75 KiB/tok` for `Qwen/Qwen3-0.6B` BF16).
- **TTFT / TPOT**: faster per step because keys and values are read without per-step quantize/dequantize passes, and `flash-graph` remains usable.
- **reused_tokens**: fully compatible with **Hash-based APC** and **Radix tree** when enabled.

## Constraints and Trade-offs

- **Required for specialized runtimes (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`, `llm_inference_workshop/web/static/app.js`)**: `attention=flash-graph`, `parallelism=context`, and Apple `mlx` all require `kv_cache_quantization=none`. In the Playground UI, switching to `context` resets **KV compression** to **Original precision**, and `int8` is disabled (`"PyTorch only"`) on MLX.
- **Allowed format values (`llm_inference_workshop/config.py`, `llm_inference_workshop/cli.py`)**: `kv_cache_quantization` accepts only `"none"` (`None`) or `"int8"`.
- **Trade-off**: consumes ~2× KV memory per token relative to INT8 KV cache, limiting maximum concurrent sequence capacity on memory-constrained devices in exchange for exact attention numerics and minimal step overhead.
- **References**:
  - Pope et al., *Efficiently Scaling Transformer Inference* (MLSys 2023).
  - Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
