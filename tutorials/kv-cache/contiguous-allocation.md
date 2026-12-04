# Contiguous Allocation

## Overview

**Contiguous Allocation** (`kv_cache="contiguous"`) stores each request's per-layer keys and values in dense, sequentially ordered tensors (`[B, H_kv, capacity, D]`). Because all stored tokens in `[0, length)` occupy a single contiguous stride, attention kernels (`standard`, `sdpa`, `flash`) can read the full KV history in one memory view without page tables or gather loops.

To avoid reallocating and copying the entire KV history on every newly decoded token, this codebase uses **capacity-doubling buffer reuse** (`ContiguousKVCache`, `QuantizedKVCache`, and `MLXKVCache`) paired with Copy-on-Write (`fork`) for prefix caching—and switches to a preallocated persistent arena (`GraphDecoder.storage`) when `attention="flash-graph"` is enabled.

## How It Works

When `ContiguousKVCache.update(key, value, layer_idx)` appends `T_q = key.size(-2)` tokens after `past` cached tokens (`end = past + T_q`):

1. **In-place reuse check (`can_reuse`)**: If `layer_idx` is not marked shared in `self._shared`, shapes/dtype/device match, `self._layers[layer_idx]` shares backing storage (`untyped_storage().data_ptr()`) with `self._buffers[layer_idx]`, and `end <= buf_cap`, it copies `key, value` directly into `buf[..., past:end, :]` and returns `buf[..., :end, :]`.
2. **Geometric growth or CoW split**: Otherwise, it allocates `capacity = max(end, prev_cap * 2 if end > prev_cap else prev_cap, 64)`, copies `[:past]` from the previous slice into the new `[..., capacity, D]` buffers, clears `layer_idx` from `_shared`, and appends `[past:end]`.
3. **Prefix `fork(length)` & `truncate(length)`**: `truncate` slices views back to `length` in zero-copy fashion (or clears buffers at `0`). `fork` creates a child cache pointing to truncated `_layers` views and marks every shared `layer_idx` in `_shared` on both parent and child so later mutations copy-on-write safely.

```text
Prefill (T_q=24):  alloc capacity = max(24, 64) = 64   ──► view [..., :24, :]
Decode 25..64:     in-place copy into [..., past:end, :] (0 reallocations)
Decode 65 (>64):   alloc capacity = max(65, 128) = 128, copy [:64], write [64:65]
Prefix fork(32):   parent & child share buffers; layer ∈ _shared ─► fresh alloc on next write
```

| Implementation | Backing Storage Layout | Growth & CoW Mechanism |
| --- | --- | --- |
| `ContiguousKVCache` | 2 tensors (`K, V`), `[B, H_kv, cap, D]` per layer | `max(end, 2 × cap, 64)` doubling; `_shared` CoW on `fork` |
| `QuantizedKVCache` | 4 tensors (`k_i8, k_scale, v_i8, v_scale`) per layer | Same doubling + `_shared` CoW; BF16 or FP32 scales `[B, H_kv, cap, 1]` |
| `MLXKVCache` | 2 `mx.array` (`mx.zeros`), `[B, H_kv, cap, D]` per layer | `max(end, 2 × cap, 64)` doubling; `_shared` CoW on `fork` |
| `DecodeSlot` (`flash-graph`) | Shared `GraphDecoder.storage` `[2, L, slots, cap, H_kv, D]` | Preallocated arena (`reserve`); no dynamic doubling |

## Implementation in This Codebase

- `llm_inference_workshop/engine/kv_cache/contiguous.py`: Implements `ContiguousKVCache` (`get_seq_length`, `update`, `truncate`, `fork`, `close`), verifying storage pointer ownership via `untyped_storage().data_ptr()` before mutating in place.
- `llm_inference_workshop/engine/compression/kv.py`: Subclasses `ContiguousKVCache` in `QuantizedKVCache` to store symmetric `int8` keys/values plus `[..., 1]` activation-dependent per-token-head scales while preserving CoW `fork` and doubling reuse.
- `llm_inference_workshop/engine/mlx_backend.py`: Implements `MLXKVCache` with identical capacity-doubling and `_shared` CoW logic for Apple Silicon MLX.
- `llm_inference_workshop/engine/runner.py`: Chooses `QuantizedKVCache` or `ContiguousKVCache` when `kv_cache="contiguous"` (or `GraphDecoder.reserve` under `flash-graph`, or `ContextKVCache` under `parallelism="context"`), and sets `BatchScheduler` capacity to `max_cache_pages * page_size` tokens (`prompt_len + max_new_tokens` reserved per request).

After large prefill evictions, `keep_indices` can replace oversized backing buffers with smaller ones and free capacity. A truncated copy-on-write fork keeps the shared prefix valid.

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3.xml`, `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml` (all use `contiguous` KV allocation):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Check **Attention ↔ KV cache** in the pipeline diagram: **KV allocation** displays **Contiguous** (`contiguous`).
3. Run a prompt with **Max tokens per prompt** set to `128` twice (warm baseline), then switch **KV allocation** -> **Paged** (`paged`) or **KV compression** -> **INT8 KV cache** (`int8`) and run again.
4. XML configuration (`contiguous` + `sdpa` + `radix` CoW reuse) and `bench.py` comparison against `paged` KV:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <kv_cache>contiguous</kv_cache>
       <prefix>radix</prefix>
       <attention>sdpa</attention>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml \
     --selection 'paged:kv_cache=paged,attention=paged' \
     --prompt "Compare contiguous capacity-doubling KV buffers with paged KV blocks." \
     --output-tokens 64 --warmup 2 --runs 5 --detailed
   ```
5. Compare against **Paged** allocation in **Compare runs**:
   - **TTFT & TPOT**: lower than `attention="paged"` when paired with `sdpa` or `flash` because attention reads contiguous strides without Python block loops or `torch.cat` gathers.
   - **P99 ITL**: occasional small jitter occurs at power-of-two reallocations (`64 -> 128 -> 256`) or CoW layer copies, otherwise flat.
   - **Peak memory / Mean memory**: power-of-two doubling can leave up to ~50% unused tail capacity per request (and `flash-graph` preallocates all `slots` upfront).
   - **`reused_tokens`**: reports prefix reuse counts (`> 0`) on repeated prefixes via `ContiguousKVCache.fork` whenever **Hash-based APC** or **Radix tree** is enabled.

## Constraints and Trade-offs

- **Attention & parallelism locks (`llm_inference_workshop/engine/runner.py`)**: `flash-graph` (`GraphDecoder`) and `context` parallelism (`ContextKVCache`) mandate `kv_cache="contiguous"`, while `attention="paged"` is rejected (`ValueError("paged attention requires paged KV allocation")`).
- **MLX requirement (`llm_inference_workshop/engine/mlx_backend.py`)**: `validate_mlx_options` requires `kv_cache="contiguous"` and forbids `paged` KV and `int8` KV compression (`MLXKVCache` is the sole MLX cache).
- **Doubling slack & CoW spikes**: Power-of-two growth over-allocates up to ~2× active sequence tokens and performs a full `[:past]` tensor copy when crossing a capacity boundary or mutating a `fork`-shared layer—unlike `PagedKVCache`, which grows in `page_size` increments and copies only partial tail pages.
- **Scheduler token units (`llm_inference_workshop/engine/runner.py`)**: Under `contiguous`, `InferenceEngine` converts `max_cache_pages * page_size` into a token-level `BatchScheduler` budget (`prompt_len + max_new_tokens` reserved per request) rather than pooling shared physical pages.

### References

- Pope et al., *Efficiently Scaling Transformer Inference*, MLSys 2023 ([arXiv:2211.05102](https://arxiv.org/abs/2211.05102)).
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
