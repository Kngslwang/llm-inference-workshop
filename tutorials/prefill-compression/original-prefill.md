# Original Full-KV Prefill Baseline

## Overview

Original prefill (no compression) retains every key and value vector across all
transformer layers for the full prompt sequence length. No prompt tokens are
pruned mid-layer and no KV slots are evicted after prefill, guaranteeing
exact attention equivalence with uncached full-sequence evaluation at the
cost of linear KV memory growth with context length.

## How It Works

```text
Prompt [p_0 .. p_{L-1}]
   │
   ├──► All layers 0 .. N-1 process all L tokens in parallel (or chunks)
   └──► Store 100% of K/V vectors (L slots per layer, kv_retained_ratio = 1.0)
```

1. Prompt tokens enter batched chunked prefill via packed (`input_layout=packed`)
   or padded (`input_layout=dense`) forward passes in `InferenceEngine._step`.
2. Every layer appends its full chunk keys and values to `ContiguousKVCache`,
   `PagedKVCache`, or `QuantizedKVCache` without dropping intermediate tokens.
3. Prefix caches (`apc` or `radix`) can save and fork committed full-length
   prompt pages safely across requests because physical and logical KV indices
   match `1:1`.
4. Subsequent decode steps read 100% of the stored prompt context.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| `PrefillCompressionStrategy.NONE` | Default `none` compression setting | `llm_inference_workshop/engine/compression/__init__.py` |
| `CompressionConfig` | Holds `prefill_compression=None` default | `llm_inference_workshop/engine/compression/__init__.py`, `llm_inference_workshop/config.py` |
| `InferenceEngine._step` | Runs batched multi-request prefill chunks | `llm_inference_workshop/engine/runner.py` |
| Web metrics & controls | Displays full prefill baseline | `llm_inference_workshop/web/inference.py`, `llm_inference_workshop/web/static/app.js` |

- Because no KV eviction occurs when `prefill_compression == "none"`,
  `kv_retained_ratio` remains unset (`—`) during normal runs, batched multi-prompt
  prefill remains enabled, and all prefix-caching strategies work seamlessly.

## Try It in the Workshop

1. Run standard full-KV prefill via the CLI:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --prefill-compression none --prompt "Summarize the architecture:" --out -
   ```
2. In the Web Playground, click **Prefill compression** inside Stage 3
   (**Attention ↔ KV cache**), select **Original prefill (full KV)**, and run
   identical prompts alongside [Sink + Window](sink-window.md), [SnapKV](snapkv.md),
   and [FastV](fastv.md) to compare generated outputs and **KV retained (%)**.

## Constraints and Trade-offs

- **Zero approximation loss:** Exact prompt recall across arbitrarily distant
  dependencies (`needle-in-a-haystack` retrieval at any position).
- **Linear memory footprint:** Storing all `L` keys and values across `N` layers
  consumes `O(N * L)` memory bandwidth and capacity per active request.
- **Full compatibility:** Supports `flash-graph`, prefix reuse (`apc`, `radix`),
  distributed multi-rank execution, `inkling2_loop`, and native Apple `mlx`.
