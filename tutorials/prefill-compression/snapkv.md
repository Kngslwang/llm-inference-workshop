# SnapKV Observation-Window KV Compression

## Overview

SnapKV selectively retains the most salient key-value positions from a prompt
prefix instead of keeping only a fixed tail window. Using an observation window
made up of the last `window_tokens` queries of each prefill chunk, SnapKV
scores how strongly recent queries attend to earlier prefix positions, applies
1-D max pooling to protect contiguous spans, and evicts low-importance KV entries
layer by layer during prefill.

## How It Works

```text
Chunk Queries [-obs:] ──► Softmax Attention Scores on Prefix [0..prefix_len-1]
                                │
                                ▼ mean(heads, obs) + 1-D max_pool1d (kernel=5)
Retained KV = [0..sink-1]  ∪  top_k(middle)  ∪  [prefix_len..key_len-1]
```

1. After layer `i` computes its attention output in `GroupedQueryAttention.forward`,
   `SnapKVCompressor.score_and_compress_layer` reads layer `i`'s current cached
   keys (`cache.get_keys(i)`), repeats KV heads to match query heads (GQA), and
   slices observation queries `q_obs = query[..., -obs:, :]`.
2. Attention logits `(q_obs @ k_prefix^T) * scale` (including Gemma logit
   softcapping when configured) pass through causal softmax over `[0..prefix_len-1]`.
3. Averaging attention probabilities over batch, heads, and observation queries
   followed by `F.max_pool1d(kernel=5)` preserves full contextual phrases rather
   than isolated sparse tokens.
4. Combined indices preserve attention sinks `[0..sink-1]`, top pooled middle
   entries filling `round(key_len * prefill_keep_ratio)`, and the recent window
   `[prefix_len..key_len-1]`, compacting `cache.keep_indices(i, kept)` CoW-safely.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| `SnapKVCompressor` | Observation scoring + 1-D pooling eviction | `llm_inference_workshop/engine/compression/prefill.py` |
| `PrefillCompressionContext.on_attention` | Per-layer post-attention hook | `llm_inference_workshop/layers/transformer.py` |
| `get_keys` & `keep_indices` | Gathers keys & evicts KV across caches | `llm_inference_workshop/engine/kv_cache/contiguous.py`, `llm_inference_workshop/engine/kv_cache/paged.py`, `llm_inference_workshop/engine/compression/kv.py` |
| Workshop preset | Tuned SnapKV XML configuration (`0.5` keep) | `configs/qwen3-prefill-snapkv.xml` |

- `InferenceEngine` executes SnapKV on single-request prefill chunks across
  `contiguous`, `paged`, and `int8` KV caches, tracking `kv_retained_ratio` in
  `llm_inference_workshop/web/inference.py` and `configs/qwen3-prefill-snapkv.xml`.

## Try It in the Workshop

1. Run the bundled SnapKV preset:
   ```bash
   llm-inference-workshop --config configs/qwen3-prefill-snapkv.xml --prompt "Summarize key design points in a long technical document..." --out -
   ```
2. Tune retention density via `--prefill-keep-ratio 0.35 --prefill-window-tokens 16`.
3. In the Web Playground, choose **SnapKV pooling** in Stage 3 (**Attention ↔ KV cache**)
   and observe **KV retained (%)** compared with **Sink + window**.

## Constraints and Trade-offs

- **Preserves salient distant facts:** Retains sparse high-attention entities
  anywhere in the prompt, dramatically outperforming blind sliding windows on
  long-document QA and code comprehension (Li et al., 2024).
- **Per-layer scoring cost:** Computing observation softmax (`obs x prefix_len`)
  adds small prefill compute overhead in exchange for major decode KV savings.
- **Scope bounds:** Requires `prefix=none`, `single-gpu`, eager/paged PyTorch
  kernels (`flash-graph`, `mlx`, and `inkling2_loop` are disallowed).
