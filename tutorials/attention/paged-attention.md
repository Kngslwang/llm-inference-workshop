# Paged Attention

## Overview

**Paged Attention** (`attention="paged"`, labeled **Blockwise paged** in the Playground) computes causal grouped-query attention directly over non-contiguous physical KV pages managed by `PagedKVCache`, eliminating the temporary contiguous `torch.cat` gather buffer created when non-paged backends read paged storage.

Using `OnlineSoftmax` in `torch.float32`, `paged_attention` streams one physical page (`<= page_size` tokens) at a time during both prefill and decode, shares KV heads across GQA query groups without repeating tensors, and supports per-block `int8` KV decompression natively. It shares this `OnlineSoftmax` accumulator directly with distributed `context_attention`.

## How It Works

Given post-RoPE `query` (`[B, H_q, T_q, D]`) and incoming `key, value` (`[B, H_kv, T_q, D]`) with a `PagedKVCache` instance:

1. **Page append**: `cache.append(key, value, layer_idx)` writes the `T_q` tokens into fixed `page_size` `Page` objects acquired from `PagePool` (handling CoW tail splits if `pages[-1].refs > 1` and quantizing to `int8` + FP32 scales when `pool.int8` is `True`).
2. **GQA-reshaped online softmax**: `OnlineSoftmax(query, kv_heads, scale)` casts `query` to `torch.float32` and reshapes `[B, H_q, T_q, D]` into `[B, H_kv, groups, T_q, D]` (`groups = H_q // H_kv`), initializing running `maximum` (`-inf`), `denominator` (`0`), and `numerator` (`0`).
3. **Blockwise page accumulation**: Iterating `cache.blocks(layer_idx, query.dtype)` yields valid slices `[B, H_kv, count, D]` (`count <= page_size`) across token range `[start, stop)`. Each page builds a causal mask `slots <= query_slots[:, None]` (plus any `attention_mask[:, ..., start:stop]` slice), rescales the running normalizer via Milakov-Gimelshein updates, and returns `numerator / denominator` in `query.dtype`:

```text
query [B, H_kv, G, T_q, D] (fp32)
   │
   ▼  for page_k, page_v in cache.blocks(layer_idx, query.dtype):   # [B, H_kv, count, D], count <= page_size
   │    scores = (query @ page_k.unsqueeze(2)^T) * scale ─► mask(~allowed, -inf)
   │    m_new  = max(maximum, scores.amax(dim=-1, keepdim=True))
   │    adjust = exp(maximum - safe_m_new);  weights = exp(scores - safe_m_new)
   │    denom  = adjust * denom + weights.sum(-1, keepdim=True)
   │    num    = adjust * num   + weights @ page_v.unsqueeze(2)
   ▼
output = (numerator / denominator.clamp_min(tiny)).reshape([B, H_q, T_q, D]).to(query.dtype)
```

| Property | `paged_attention` | `standard` / `sdpa` / `flash` with `PagedKVCache` |
| --- | --- | --- |
| KV read mechanism | Streams `cache.blocks` (`<= page_size` tokens per step) | Calls `PagedKVCache.update`, running `torch.cat` over all pages |
| GQA head sharing | Unflattened `[B, H_kv, G, T_q, D]` broadcasts over `page_k.unsqueeze(2)` | `standard` repeats KV; `sdpa` / `flash` use `enable_gqa` |
| INT8 KV decompression | Dequantizes one page slice at a time inside `blocks` | Dequantizes the entire concatenated sequence into FP16/BF16 |
| Device availability | CUDA, MPS, CPU (PyTorch only) | `standard`/`sdpa`: all devices; `flash`: CUDA only |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/online.py`: Defines `OnlineSoftmax` (`__init__`, `add`, `combine_ranks`, `finish`) and `paged_attention`, enforcing `isinstance(cache, PagedKVCache)` and validating `attention_mask.shape == (query.size(0), previous + key.size(-2))`.
- `llm_inference_workshop/engine/kv_cache/paged.py`: Implements `PagePool` and `PagedKVCache` (`append`, `blocks`, `update`, `fork`, `truncate`, `close`), delegating `int8` compression to `llm_inference_workshop/engine/compression/kv.py`.
- `llm_inference_workshop/engine/parallelism/context.py`: `context_attention` reuses `OnlineSoftmax` and calls `combine_ranks()` to all-reduce partial `maximum`, `denominator`, and `numerator` tensors across distributed ranks.
- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.PAGED` to `paged_attention` and enforces `options.kv_cache == KVCacheAllocation.PAGED`.

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3-paged.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
   ```
2. Confirm **Attention backend** is **Blockwise paged** (`paged`), **KV allocation** is **Paged** (`paged`), **Prefix reuse** is **Radix tree** (`radix`), and **Scheduler** is **Cache-aware batching** (`cache-aware`).
3. Run a 2-prompt batch sharing a system instruction prefix (`Max tokens per prompt` = `32`) twice, then keep **KV allocation** on **Paged** (`paged`), switch **Attention backend** to **PyTorch SDPA** (`sdpa`) or **CUDA FlashAttention** (`flash`), and toggle **KV compression** -> **INT8 KV cache** (`int8`).
4. XML preset (`configs/qwen3-paged.xml`) and `bench.py` comparison against `sdpa` over paged KV:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <scheduler>cache-aware</scheduler>
       <kv_cache>paged</kv_cache>
       <prefix>radix</prefix>
       <attention>paged</attention>
       <page_size>16</page_size>
       <max_cache_pages>512</max_cache_pages>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-paged.xml \
     --selection 'sdpa-paged:attention=sdpa' \
     --prompt "Explain how blockwise online softmax avoids full contiguous KV gathers." \
     --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
5. Compare against `sdpa` over `paged` (or `contiguous`) in **Compare runs**:
   - **TTFT**: higher on cold prompts due to Python page-table iteration, dropping sharply on warm prefix hits (`reused_tokens > 0`).
   - **TPOT & P99 ITL**: higher than `sdpa` / `flash` because each layer iterates over `Page` objects in Python per decode step.
   - **Peak memory / Mean memory**: stays tightly bounded without contiguous gather copies (`torch.cat`)—especially visible with **INT8 KV cache**.
   - **`reused_tokens`**: reports exact shared prefix tokens in `<N> prompt tokens reused` (`0` when `prefix=none`).

## Constraints and Trade-offs

- **Strict KV allocation lock (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/web/static/app.js`)**: `InferenceEngine.validate` raises `ValueError("paged attention requires paged KV allocation")` if `kv_cache != "paged"`. In the UI, choosing **Blockwise paged** sets **KV allocation** to **Paged**; switching **KV allocation** back to **Contiguous** resets **Attention backend** to **Standard**.
- **PyTorch-only (`llm_inference_workshop/engine/mlx_backend.py`)**: `validate_mlx_options` rejects `attention="paged"` (`PyTorch only` in the Playground UI).
- **Incompatible with `context` parallelism (`llm_inference_workshop/engine/runner.py`)**: `parallelism="context"` mandates `attention="standard"` and `kv_cache="contiguous"`.
- **Python loop latency vs. memory savings**: Because `paged_attention` loops over `Page` objects in Python at every layer and step rather than invoking a custom fused CUDA PagedAttention kernel, **TTFT** and **TPOT** lag behind `sdpa` and `flash` on long sequences, while avoiding transient `[B, H_kv, T_k, D]` gather allocations.

### References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018 ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867)).
