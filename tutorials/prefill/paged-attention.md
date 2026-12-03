# Paged Attention

## Overview

In the **prefill** phase, **Paged Attention** writes a prompt's newly projected key and value tensors across fixed-size physical memory blocks (`page_size`, default `16` tokens) instead of allocating one contiguous buffer per request, and then evaluates multi-token causal attention (`T_q > 1`) block-by-block using `OnlineSoftmax`.

This integrates prefill directly with pooled memory (`PagePool`) and zero-copy prefix sharing (`HashPrefixCache` / `RadixPrefixCache`): on a prefix hit, prefill skips the first `reused_tokens` entirely, isolates any shared partial tail page via copy-on-write, and runs attention only over the uncached suffix. The trade-off on cold prompts is higher **TTFT** from Python-level page iteration compared with fused FlashAttention.

## How It Works

When prefilling `T_q` uncached prompt tokens starting at `previous = cache.get_seq_length(layer_idx)` (with `end = previous + T_q`):

1. **Chunked page allocation & tail CoW (`cache.append`)**: `PagedKVCache.append` slices `[B, H_kv, T_q, D]` across `page_size` boundaries. Whenever `length % page_size == 0`, it calls `PagePool.acquire` (evicting cached prefixes via `prefix.evict()` if `live[layer] == capacity`). If a prefix hit ends mid-page (`previous % page_size != 0` and `pages[-1].refs > 1`), `append` runs `make_room` and copies only the `offset` prefix tokens into an exclusive replacement page if `tail.refs > 1` persists.
2. **Optional INT8 quantization**: When `pool.int8` is `True`, `append` quantizes incoming `K, V` into `(int8_data, fp32_scale)` per page, and `cache.blocks(...)` dequantizes one page slice at a time during reads.
3. **Multi-token `OnlineSoftmax` over pages**: `OnlineSoftmax` casts `query` to FP32 and reshapes it to `[B, H_kv, groups, T_q, D]` so GQA heads share KV pages without duplication. Iterating `cache.blocks(layer_idx, query.dtype)` yields `[B, H_kv, count, D]` at `[start, stop)`, builds a `[T_q, count]` causal mask `slots <= query_slots[:, None]` (`query_slots = [previous, ..., end - 1]`), intersects `attention_mask`, and rescales running `maximum`, `denominator`, and `numerator`:

```text
Prefix hit: fork(reused) ─► shared pages [0..reused) ─► CoW tail split if reused % page_size != 0
                                 │
Prompt suffix K, V [B, H_kv, T_q, D] ──► cache.append() ──► Page 0 | Page 1 | ... | Page P-1
                                                               │        │             │
query [B, H_kv, G, T_q, D] (fp32) ─────► OnlineSoftmax.add(page_k, page_v, slots <= query_slots[:, None])
                                                               ▼
                                         OnlineSoftmax.finish() ──► [B, H_q, T_q, D]
```

| Prefill Event | `PagedKVCache` / `PagePool` Action | Effect on Prefill Compute & Memory |
| --- | --- | --- |
| Prefix match (`reused > 0`) | `fork(reused)` increments `page.refs` | Skips QKV, RoPE, and KV writes for `reused` tokens |
| Page-aligned write (`offset == 0`) | `PagePool.acquire` pops `free[layer]` or allocates `page_size` page | Zero internal waste until final partial page |
| Shared tail write (`refs > 1`) | Copies only `offset` prefix tokens to a fresh page | Preserves cached prefix entry intact |
| Blockwise causal loop | Streams `[B, H_kv, count, D]` slices through `OnlineSoftmax` | Avoids `torch.cat` gather buffer; raises cold **TTFT** |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/online.py`: `paged_attention` asserts `isinstance(cache, PagedKVCache)`, calls `cache.append(key, value, layer_idx)` to store the prefill chunk, builds `query_slots = torch.arange(previous, end)`, loops over `cache.blocks(layer_idx, query.dtype)` inside `OnlineSoftmax`, and returns `softmax.finish()`.
- `llm_inference_workshop/engine/kv_cache/paged.py`: `PagePool` tracks per-layer `live` counts, `free` lists, and `evict` callbacks; `PagedKVCache.append` manages cross-page writes and CoW tail splits; `blocks` yields trimmed (and optionally dequantized) page tensors.
- `llm_inference_workshop/engine/runner.py`: Hooks `self.pool.evict = self.prefix.evict`, maps `AttentionBackend.PAGED` to `paged_attention`, initializes `request.prefilled = request.reused` on admission, and calls `self.prefix.remember(req.prompt, req.cache)` once prefill completes.

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3-paged.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
   ```
2. Keep the pipeline toggle on **Prefill** (`Prompt chunks`). Confirm **KV allocation** is **Paged**, **Prefix reuse** is **Radix tree**, and **Attention backend** is **Blockwise paged**.
3. Run a long instruction prompt + short question (`Max tokens per prompt` = `32`). Then keep the instructions identical, edit only the final question, and run again.
4. XML preset (`configs/qwen3-paged.xml`) and `bench.py` comparison against contiguous `standard` prefill:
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
       <prefill_chunk_size>256</prefill_chunk_size>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-paged.xml \
     --selection 'standard-contiguous:attention=standard,kv_cache=contiguous,prefix=none' \
     --prompt "Compare blockwise paged prefill with contiguous prefill when prompts share long system prefixes." \
     --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
5. Observe in **Performance** and **Compare runs**:
   - **TTFT**: higher than `standard` / `flash` on cold prompts (due to Python per-page loop overhead), then drops sharply on warm prefix hits (`reused_tokens > 0`).
   - **TPOT & P99 ITL**: higher than fused kernels during decode due to per-page Python iteration, though consistent across page boundaries.
   - **Peak memory / Mean memory**: stays tightly bounded without capacity-doubling slack or `torch.cat` gather buffers (even lower when **INT8 KV cache** is enabled).
   - **`reused_tokens`**: displays the exact non-block-aligned prefix hit count in `<N> prompt tokens reused` when **Radix tree** is active (`0` on **No reuse**).

## Constraints and Trade-offs

- **Mandatory paged KV (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/attention/online.py`)**: `InferenceEngine.validate` raises `ValueError("paged attention requires paged KV allocation")` if `kv_cache != "paged"`, and `paged_attention` raises `TypeError` for non-`PagedKVCache` instances.
- **PyTorch-only (`llm_inference_workshop/engine/mlx_backend.py`)**: Apple MLX (`validate_mlx_options`) rejects both `attention="paged"` and `kv_cache="paged"` (`PyTorch only` in the UI).
- **Page pool exhaustion (`llm_inference_workshop/engine/kv_cache/paged.py`)**: If active pages plus un-evictable prefix entries exceed `max_cache_pages` per layer in `PagePool.acquire`, the engine raises `RuntimeError("KV page pool is exhausted")`.
- **Cold prefill TTFT vs. memory sharing**: Python iteration over `Page` objects trades slower cold prefill **TTFT** for zero-copy prefix sharing, fine-grained `page_size` allocation, and optional `int8` KV storage.

### References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018 ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867)).
