# FastV Early-Layer Prefill Token Pruning

## Overview

Unlike pure KV eviction methods that prune memory after computing every layer's
projections, FastV drops low-importance prompt tokens physically from the hidden
state sequence immediately after an early transformer layer (`fastv_layer`). Both
compute FLOPs and KV cache writes shrink across all remaining deep layers,
accelerating Time-to-First-Token (TTFT) as well as decode memory bandwidth.

## How It Works

```text
Layer 0 .. prune_after_layer:   hidden (B, L, H)    ──► full KV stored (L slots)
   └─ compute chunk importance ─► keep K = round(L * keep_ratio) including sinks + tail
Layer prune_after_layer+1..N-1: hidden (B, K, H)    ──► compact KV stored (K + evicted=L-K)
```

1. During the layer at `prune_after_layer` (derived from 1-based `--fastv-layer`,
   clamped inside `[0, num_layers - 2]`), `FastVTokenPruner.compute_chunk_scores`
   computes causal softmax attention weights from chunk queries onto chunk keys.
2. `maybe_prune_decoder_state` runs immediately after that layer completes,
   keeping `[0..sink-1]` (on the first chunk), top-scoring middle indices up to
   `round(L * prefill_keep_ratio)`, and always the final chunk token `L - 1` so
   next-token `lm_head` logits and speculative hidden states remain aligned.
3. The helper slices `hidden`, `residual` (fused RMSNorm paths), `cache_position`,
   `attention_mask`, and both global/local rotary embeddings (supporting Gemma
   2/3 hybrid dual RoPE) down to length `K`.
4. Every subsequent deep layer runs projections and attention on just `K` tokens
   and calls `cache.record_eviction(layer_idx, L - K)` so all layers share the
   exact same `get_logical_length(layer_idx) == L` during later chunks and decode.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| `FastVTokenPruner` | Chunk attention scoring & index selection | `llm_inference_workshop/engine/compression/prefill.py` |
| `maybe_prune_decoder_state` | Unified sequence, residual, & RoPE slicing | `llm_inference_workshop/engine/compression/prefill.py` |
| Decoder hooks | Triggers pruning in Qwen/Llama/Mistral & Gemma2/3 | `llm_inference_workshop/models/_decoder.py`, `llm_inference_workshop/models/gemma.py` |
| Attention hook | Records `fastv_scores` & deep `record_eviction` | `llm_inference_workshop/layers/transformer.py` |

- `EngineConfig` (`llm_inference_workshop/config.py`) and `llm_inference_workshop/cli.py`
  expose `--fastv-layer` (default `2`) and `--prefill-keep-ratio` (default `0.5`).

## Try It in the Workshop

1. Run FastV token pruning via the CLI:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --device auto --prefill-compression fastv --fastv-layer 2 --prefill-keep-ratio 0.5 --prompt "Explain Transformer prefill scaling bottlenecks..." --out -
   ```
2. In the Web Playground, select **FastV token pruning** in Stage 3
   (**Attention ↔ KV cache**) and compare TTFT and **KV retained (%)** against
   [SnapKV pooling](snapkv.md) and [Original prefill](original-prefill.md).

## Constraints and Trade-offs

- **Faster prefill FLOPs & smaller KV:** Dropping uninformative hidden vectors
  early accelerates MLP and attention matmuls across all deep layers (`> fastv_layer`)
  while keeping early layers intact (Chen et al., 2024).
- **Early-layer pruning irreversibility:** Tokens dropped after `fastv_layer`
  cannot be recovered if a much deeper layer unexpectedly needs them, making
  `fastv_layer >= 2` important so shallow contextual mixing finishes first.
- **Compatibility limits:** Requires `prefix=none`, `single-gpu`, eager/paged
  PyTorch models (`flash-graph`, `mlx`, and `inkling2_loop` are excluded).
