# Paged Allocation

## Overview

**Paged Allocation** (`kv_cache="paged"`) replaces per-request contiguous KV buffers with a shared pool of fixed-size physical blocks (`PagePool`, where each `Page` holds `page_size` tokens per layer, default `16`). Every active request and cached prefix maintains a per-layer list of `Page` references (`PagedKVCache.tables[layer_idx]`) instead of a single contiguous tensor.

Allocating in fixed pages removes external fragmentation and geometric buffer-doubling copies, bounds internal waste to at most `page_size - 1` tokens on the final page, and enables **reference-counted zero-copy prefix sharing** (`HashPrefixCache` and `RadixPrefixCache`) with copy-on-write isolation limited strictly to shared partial tail pages.

## How It Works

`InferenceEngine` initializes one `PagePool(page_size, max_cache_pages, int8=...)` and hooks `self.pool.evict = self.prefix.evict`. When `PagedKVCache.append(key, value, layer_idx)` writes `T_q` tokens starting at `length = self.lengths.get(layer_idx, 0)`:

```text
Request A (20 tokens, page_size=16):
  tables[layer] = [ Page #4 (refs=2, 16/16 tok) , Page #9 (refs=1, 4/16 tok) ]
                        ▲ pinned by prefix cache
Request B hits 18-token prefix ─► fork(18):
  tables[layer] = [ Page #4 (refs=3, shared)    , Page #7 (CoW copy of Page #9[:2] if refs > 1) ]
```

1. **Page acquisition & LRU eviction**: Whenever `length % page_size == 0`, `append` calls `PagePool.acquire(layer_idx, parts)`. If `live[layer] == capacity`, `make_room` invokes `self.prefix.evict()` repeatedly (returning evicted prefix pages to `free[layer]`) before raising `"KV page pool is exhausted"`.
2. **Copy-on-Write tail protection**: On an unaligned write (`offset = length % page_size != 0`) where `pages[-1].refs > 1`, `append` calls `make_room(layer_idx)` first (eviction alone may drop `refs` back to `1`). Only if `tail.refs > 1` remains does it acquire a replacement page and copy `[:offset]` tokens before writing `[offset : offset + count]`.
3. **Consumption (`blocks` vs `update`)**: `paged_attention` streams `blocks(layer_idx, dtype)` page-by-page (dequantizing `int8` slices on the fly); non-paged PyTorch kernels (`standard`, `sdpa`, `flash`) call `PagedKVCache.update`, which runs `append` and concatenates valid slices with `torch.cat`.

| Property | Paged Allocation (`PagePool` / `PagedKVCache`) | Contiguous Allocation (`ContiguousKVCache`) |
| --- | --- | --- |
| Physical unit | Fixed `page_size` (`16`) token `Page` per layer | Geometric `max(end, 2 × cap, 64)` buffer per layer |
| Scheduler capacity accounting | `max_cache_pages` pages (`ceil((prompt + out) / page_size)`) | `max_cache_pages * page_size` tokens (`prompt + out`) |
| Prefix sharing (`fork`) | Zero-copy `page.refs += 1`; CoW copies at most `page_size - 1` tokens | Marks full layer `_shared`; next write copies full `[:past]` |
| INT8 KV compression | Built into `Page.tensors` (`4` tensors per page) | Handled via `QuantizedKVCache` subclass |

## Implementation in This Codebase

- `llm_inference_workshop/engine/kv_cache/paged.py`: Defines `Page` (`tensors`, `refs`), `PagePool` (`make_room`, `acquire`, `release` tracking `live` and `free` per layer), and `PagedKVCache` (`append`, `blocks`, `update`, `fork`, `truncate`, `close`).
- `llm_inference_workshop/engine/compression/kv.py`: Provides `quantize` and `dequantize` called inside `PagedKVCache.append` and `blocks` when `pool.int8` is `True`.
- `llm_inference_workshop/engine/attention/online.py`: `paged_attention` reads `PagedKVCache.blocks` directly via `OnlineSoftmax` without building a dense gather copy.
- `llm_inference_workshop/engine/runner.py`: Instantiates `PagePool(options.page_size, options.max_cache_pages, int8=int8)`, attaches `self.pool.evict = self.prefix.evict`, and computes `BatchScheduler` reservations in page units (`(length + size - 1) // size`).

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3-paged.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
   ```
2. Verify in **Attention ↔ KV cache** that **KV allocation** is **Paged** (`paged`), **Attention backend** is **Blockwise paged** (`paged`), and **Prefix reuse** is **Radix tree** (`radix`).
3. Run a long prompt twice, then edit only the final sentence and run a third time; next, keep **KV allocation** on **Paged** (`paged`) and compare **Blockwise paged** vs **PyTorch SDPA** (`sdpa`) and **INT8 KV cache** (`int8`).
4. XML preset (`configs/qwen3-paged.xml`) and `bench.py` comparison against `contiguous` + `sdpa`:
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
     --selection 'contiguous-sdpa:kv_cache=contiguous,attention=sdpa' \
     --prompt "Explain how reference-counted KV pages enable zero-copy prefix sharing and copy-on-write." \
     --output-tokens 64 --warmup 2 --runs 5 --detailed
   ```
5. Compare against **Contiguous** allocation in **Compare runs**:
   - **TTFT**: improves sharply on warm prefix hits (`reused_tokens > 0`), while cold prompts trade higher **TTFT** under `attention="paged"` vs `sdpa` / `flash`.
   - **TPOT & P99 ITL**: avoids power-of-two copy spikes (`ContiguousKVCache` reallocations), though Python page iteration in `paged_attention` adds per-step latency compared with fused `sdpa` / `flash`.
   - **Peak memory / Mean memory**: stays tightly proportional to active `ceil(tokens / page_size)` pages without doubling slack (and shrinks further with `int8` KV).
   - **`reused_tokens`**: reports exact reused prefix tokens in `<N> prompt tokens reused` (`Hash-based APC` snaps to `page_size`, `Radix tree` matches exact token boundaries).

## Constraints and Trade-offs

- **Backend incompatibilities (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`)**: `InferenceEngine.validate` rejects `kv_cache="paged"` with `attention="flash-graph"` or `parallelism="context"`; `validate_mlx_options` rejects `kv_cache="paged"` on Apple MLX (`PyTorch only` in the UI).
- **Page pool exhaustion (`llm_inference_workshop/engine/kv_cache/paged.py`)**: `PagePool.acquire` raises `RuntimeError("KV page pool is exhausted")` if active live pages exhaust `max_cache_pages` per layer after evicting all cached prefixes.
- **Prefix boundary matching**: With `HashPrefixCache` (`prefix="apc"`), matches align to `page_size` multiples (plus full stored prompts), whereas `RadixPrefixCache` (`prefix="radix"`) matches arbitrary token lengths and triggers CoW tail replacement when diverging mid-page.
- **Gather copy on non-paged attention**: Pairing `kv_cache="paged"` with `standard`, `sdpa`, or `flash` triggers `PagedKVCache.update`, allocating a temporary `torch.cat` tensor `[B, H_kv, T_k, D]` at every layer and step; only `attention="paged"` reads pages in place.

### References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention), NeurIPS 2024 ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)).
