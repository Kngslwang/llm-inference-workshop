# Context Parallel

## Overview

**Context Parallel** (`parallelism="context"`, shown as **Context parallel** in the Playground) replicates model weights across `P >= 2` `torchrun` ranks while sharding the KV cache across the sequence dimension in strided round-robin position order. Every rank computes causal grouped-query attention over its `1/P` fraction of stored key/value tokens and combines partial numerators and denominators across ranks via numerically stable **Online Softmax** (`OnlineSoftmax.combine_ranks`), matching single-GPU `standard_attention` outputs while cutting per-GPU KV cache memory by `1/P`.

## How It Works

`ContextKVCache` stores only global positions `p` satisfying `p % P == rank` using strided slicing `key[..., offset::self.world, :]` (`offset = (self.rank - start) % self.world`). Round-robin striding distributes early and late sequence positions evenly across ranks so causal triangular prefill work stays balanced:

```text
Global sequence positions [0, 1, 2, 3, 4, 5, ...]
  ├──► Rank 0 stores [0, 2, 4, ...]  (K_0, V_0 of length T_local ≈ T_kv / P)
  └──► Rank 1 stores [1, 3, 5, ...]  (K_1, V_1 of length T_local ≈ T_kv / P)

In context_attention (query [B, H_q, T_q, D] replicated on all ranks):
  1. cache.update(k, v) -> K_r, V_r [B, H_kv, T_local, D]; global slots = rank + arange(T_local) * P
  2. allowed = (slots <= query_slots[:, None]) (& attention_mask if present)
  3. OnlineSoftmax.add(K_r, V_r, allowed) -> local (maximum, denominator, numerator) in float32
  4. OnlineSoftmax.combine_ranks():
       global_max = dist.all_reduce(local_max, MAX)
       scale = exp(local_max - global_max)
       denominator *= scale; numerator *= scale
       dist.all_reduce(denominator, SUM); dist.all_reduce(numerator, SUM)
  5. OnlineSoftmax.finish() -> (numerator / denominator).reshape(query.shape).to(query.dtype)
```

| Tensor / Collective | Shape on Rank `r` | Precision | Scaling Dependence |
| --- | --- | --- | --- |
| Stored `K_r`, `V_r` per layer | `[B, H_kv, ≈ T_kv / P, D]` | Model `dtype` | Shrinks linearly with `1/P` across GPUs |
| `global_max` (`all_reduce MAX`) | `[B, H_kv, G, T_q, 1]` | `float32` | Independent of `T_kv` (`T_q = 1` in decode) |
| `denominator` (`all_reduce SUM`) | `[B, H_kv, G, T_q, 1]` | `float32` | Independent of `T_kv` |
| `numerator` (`all_reduce SUM`) | `[B, H_kv, G, T_q, D]` | `float32` | Independent of `T_kv` |

## Implementation in This Codebase

- `ParallelismStrategy.CONTEXT` (`llm_inference_workshop/engine/parallelism/__init__.py`) maps to `"context"`.
- `InferenceEngine.__init__` (`llm_inference_workshop/engine/runner.py`) wires `self.make_cache = ContextKVCache` and `self.attention = context_attention` when `options.parallelism == ParallelismStrategy.CONTEXT`.
- `ContextKVCache` (`llm_inference_workshop/engine/parallelism/context.py`) subclasses `ContiguousKVCache`, tracks logical sequence lengths per layer (`self.lengths`), appends strided `offset::self.world` KV slices, and implements `truncate(length)` (`local = max(0, (length + self.world - 1 - self.rank) // self.world)`) and copy-on-write `fork(length)` (preserving prefix reuse compatibility).
- `context_attention` (`llm_inference_workshop/engine/parallelism/context.py`) computes global `slots` and causal/padding masks, accumulates rank-local KV scores via `OnlineSoftmax.add`, calls `softmax.combine_ranks()`, and returns `softmax.finish()`.
- `OnlineSoftmax` (`llm_inference_workshop/engine/attention/online.py`) implements FP32 online softmax rescaling (following Milakov & Gimelshein) and cross-rank reduction (`combine_ranks`).

## Try It in the Workshop

1. **Web Playground (2+ `torchrun` Ranks):** Launch two ranks with `configs/qwen3.xml` (which already defaults to `standard` attention and `contiguous` KV):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run a long prompt twice under **Single device** as a warm baseline, then under **Batch construction & model runner** click **Parallelism** and select **Context parallel**.
   Notice `llm_inference_workshop/web/static/app.js` automatically switches **Attention backend** to **Standard**, **KV allocation** to **Contiguous**, and **KV compression** to **Original precision**.
   Re-run the prompt and compare **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** in **Compare runs** (remember **Peak memory** sums active ranks, while per-rank KV growth drops to `1/P`).
2. **XML Snippet (Derived from `configs/qwen3.xml` for 2+ Ranks):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <parallelism>context</parallelism>
       <attention>standard</attention>
       <kv_cache>contiguous</kv_cache>
       <kv_cache_quantization>none</kv_cache_quantization>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Serving Benchmark:**
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.cli --config path/to/qwen3-cp.xml \
     --prompt "The capital of France is"
   python bench.py --compare-serving --backends workshop --workshop-url http://127.0.0.1:8765 \
     --config configs/qwen3.xml \
     --selection 'cp:parallelism=context,attention=standard,kv_cache=contiguous,kv_cache_quantization=none' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
   Compare `LLM Inference Workshop/selected` (**Single device**) against `LLM Inference Workshop/cp` (**Context parallel**) across **TTFT P50**, **TPOT P50**, and **Output tok/s**.

## Constraints and Trade-offs

- **Strict validation lock:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) enforces `world_size >= 2`, `attention == AttentionBackend.STANDARD`, `kv_cache == KVCacheAllocation.CONTIGUOUS`, and `kv_cache_quantization is None` (`"context parallelism requires standard attention and uncompressed contiguous KV"`). It also forbids combining `context` with `PARALLEL_LAYER_VALUES`, `flash-graph`, or `mlx`.
- **Weights stay replicated:** Unlike **Tensor Parallel**, every rank stores the full model weights and runs full QKV, output, and MLP GEMMs; only the KV cache shrinks by `1/P`.
- **Prefix reuse compatibility:** Because `ContextKVCache` (`llm_inference_workshop/engine/parallelism/context.py`) implements copy-on-write `fork(length)` and `truncate(length)`, `context` parallelism supports `apc` and `radix` prefix reuse alongside strided KV sharding.
- **Packed and padded batching:** Both `forward_padded` and `forward_packed` (`llm_inference_workshop/models/_decoder.py`) invoke `context_attention` per sequence cache, so `ContextKVCache` tracks logical length independently per layer (`self.lengths`) across active requests.
- **Three collectives per attention layer via eager `OnlineSoftmax`:** `combine_ranks()` runs three blocking `dist.all_reduce` calls per layer and uses PyTorch tensor ops rather than FlashAttention or SDPA, so short single-request runs will show higher **TTFT** and **TPOT** than single-GPU **FlashAttention**, while long-context workloads gain `P ×` aggregate KV capacity.
- **References:**
  - Milakov & Gimelshein, *Online normalizer calculation for softmax* (2018), https://arxiv.org/abs/1805.02867
  - Liu et al., *Ring Attention for Block-Wise Transformers* (2023), https://arxiv.org/abs/2310.01889
