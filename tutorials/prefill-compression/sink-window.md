# Sink + Window KV Cache Compression (StreamingLLM)

## Overview

Sink + Window KV compression retains only two compact regions of the prompt KV
cache once prefill completes: the initial `prefill_sink_tokens` positions
(attention sinks) and the most recent `prefill_window_tokens` positions. Middle
tokens exceeding `sink + window` are evicted from every layer's KV cache while
preserving logical RoPE sequence positions via `record_eviction`.

## How It Works

```text
Prompt KV [0 .. S-1] [  evicted middle tokens  ] [L-W .. L-1]
             ▲ sinks                             ▲ local window
Physical len: min(L, S + W)          Logical RoPE offset: L (preserved!)
```

1. Because autoregressive softmax must sum to `1.0`, early initial tokens
   (`0..S-1`) act as attention sinks stabilizing attention
   distributions even when middle context is discarded (Xiao et al., 2023).
2. During each prefill chunk, all chunk tokens run causally through the model so
   every position receives full local and sink context.
3. Immediately after the chunk completes (`_run_compressed_prefill_chunk`),
   `SinkWindowCompressor.compress_cache` checks each layer `0..N-1`: if
   `seq_len > sink_tokens + window_tokens`, it keeps `[0..sink-1] + [seq_len-window..seq_len-1]`
   via `cache.keep_indices(layer_idx, kept)`.
4. `keep_indices` updates physical storage CoW-safely and adds evicted token
   counts to `_evicted`, keeping `cache.get_logical_length(layer)` equal to `L`
   so subsequent chunks and decode steps preserve exact rotary position spacing.

## Implementation in This Codebase

| Component | Purpose | Source |
| --- | --- | --- |
| `SinkWindowCompressor` | Sinks + window selection across all layers | `llm_inference_workshop/engine/compression/prefill.py` |
| `keep_indices` | CoW-safe eviction across Contiguous/Paged/INT8 KV | `llm_inference_workshop/engine/kv_cache/contiguous.py`, `llm_inference_workshop/engine/kv_cache/paged.py`, `llm_inference_workshop/engine/compression/kv.py` |
| `record_eviction` / `get_logical_length` | Decouples physical KV count from RoPE offset | `llm_inference_workshop/models/_decoder.py` |
| Config & CLI knobs | `--prefill-compression sink-window`, `--prefill-sink-tokens`, `--prefill-window-tokens` | `llm_inference_workshop/config.py`, `llm_inference_workshop/cli.py` |

- `InferenceEngine.validate` requires `prefix=none`, `single-gpu` unsharded layers,
  and eager/paged attention (`standard`, `sdpa`, `flash`, `paged`, excluding
  `flash-graph`), and disallows `mlx` and `inkling2_loop`.

## Try It in the Workshop

1. Run Sink + Window compression from the CLI with compact sink/window limits:
   ```bash
   llm-inference-workshop --config configs/qwen3-cpu.xml --prefill-compression sink-window --prefill-sink-tokens 4 --prefill-window-tokens 16 --prompt "Repeat: A B C D E F G H I J K L M N O P Q R S T" --out -
   ```
2. In the Web Playground, open Stage 3 (**Attention ↔ KV cache**), select
   **Sink + window (StreamingLLM)**, and inspect the **KV retained (%)** metric
   after running a prompt longer than `sink + window`.

## Constraints and Trade-offs

- Each prefill chunk can grow the cache before eviction. After eviction, the cache retains up to `S + W` prompt positions per layer. The cache can grow again as decode adds generated tokens.
- Eviction uses token positions. Contiguous caches shrink backing buffers after substantial eviction, while paged caches release dropped pages for reuse. Repacking retained entries can still cost time.
- **Verbatim middle recall loss:** Facts residing strictly inside evicted middle
  spans (outside sinks and local window) cannot be re-read verbatim during decode.
