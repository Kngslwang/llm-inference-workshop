# No Reuse

## Overview

No reuse (`PrefixStrategy.NONE`) is the default prefix caching policy in the inference engine.
Every admitted request allocates a fresh KV cache, computes prefill attention across all prompt tokens from scratch, and discards its KV state immediately upon completion.
It provides the zero-retention baseline for evaluating prefix caching and is required whenever running CUDA graph decode capture (`flash-graph`).

## How It Works

When `options.prefix` is `PrefixStrategy.NONE`, `InferenceEngine` and `MLXInferenceEngine` instantiate `NoPrefixCache`, which subclasses `PrefixCache` with `capacity = 0`:

```text
remember(tokens, cache):  if not self.capacity: return   (no-op; keeps 0 snapshots)
hit_length(tokens):       match(tokens[:-1]) -> 0
lookup(tokens):           match(tokens[:-1]) -> (0, None)
```

Step-by-step lifecycle per request under `PrefixStrategy.NONE`:
1. On admission in `InferenceEngine._step()`, `prefix.lookup(request.prompt)` returns `(0, None)` so `request.prefilled = request.reused = 0`.
2. `request.cache` is created fresh via `self.make_cache()` (or `self.graph_decoder.reserve(request.reservation)` under `flash-graph`).
3. Every token in `request.prompt` runs through prefill in slices of up to `prefill_chunk_size`.
4. After the final prefill chunk, `self.prefix.remember(req.prompt, req.cache)` returns immediately without forking.
5. Upon EOS or `limit`, `self.cancel(req.id)` closes `req.cache` and returns all KV storage immediately, emitting `GenerationEvent(..., reused_tokens=0)`.

| Policy | Lookup Granularity | Retained Snapshots | Extra KV Memory After Finish | `flash-graph` Compatible |
| --- | --- | --- | --- | --- |
| **No reuse** (`none`) | None (`0` tokens) | `0` | `0` | Yes |
| **Hash-based APC** (`apc`) | `page_size` blocks + prompt tail | Up to `prefix_cache_entries` | Held until LRU or pool eviction | No |
| **Radix tree** (`radix`) | Exact token boundaries | Up to `prefix_cache_entries` | Held until LRU or pool eviction | No |

## Implementation in This Codebase

- `llm_inference_workshop/engine/prefix/__init__.py`: defines `PrefixStrategy.NONE` (`"none"`).
- `llm_inference_workshop/engine/prefix/reuse.py`: `NoPrefixCache` passes `capacity = 0` to `PrefixCache.__init__()` and overrides `match()` to return `(0, None)`.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine.__init__()` instantiates `NoPrefixCache()` when `options.prefix` is `PrefixStrategy.NONE`; `_step()` still invokes `hit_length`, `lookup()`, and `remember()` through the shared interface without retaining snapshots.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine.__init__()` selects `NoPrefixCache()` for `PrefixStrategy.NONE`, and `"none"` is in `SUPPORTED_MLX_PREFIXES`.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`: `GraphDecoder.reserve()` hands each admitted request a private `DecodeSlot` row in the preallocated KV arena with no shared prefix fork state.
- `llm_inference_workshop/config.py`: validates `prefix_cache_entries >= 0` (`default = 16`, ignored when `prefix == PrefixStrategy.NONE`).
- `llm_inference_workshop/web/static/app.js`: hides `#prefixSummary` whenever `chosen.prefix === "none"`.

## Try It in the Workshop

Start the Web Playground with `configs/qwen3.xml` on CUDA (or `configs/qwen3-graph-optimized.xml` with FlashAttention 2, `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Under **Request intake & scheduling**, click **Prefix reuse** and confirm **No reuse** is selected.
2. Enter a long shared instruction prefix (40+ tokens) followed by `"Question 1: What is SRAM?"` and click **Run inference** twice (use the second warm run as baseline).
3. Change only the trailing question to `"Question 2: What is HBM?"` and run once with **No reuse**; then switch **Prefix reuse** to **Radix tree** (or **Hash-based APC**), run Question 1 and Question 2 back-to-back, and compare in **Compare runs**.

You can test the same XML option (`prefix` set to `none`) via `llm-inference-workshop --config configs/qwen3.xml --prompt "..."` or compare against prefix reuse in `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <prefix>none</prefix>
    <attention>flash-graph</attention>
    <input_layout>packed</input_layout>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'radix:prefix=radix' \
  --prompt "You are a systems engineer explaining GPU memory hierarchies, tensor cores, and attention kernels in detail. Question: What is SRAM?" \
  --output-tokens 32 --warmup 2 --runs 5 --detailed
```

Observe these metrics against **Hash-based APC** or **Radix tree**:
- **TTFT**: remains proportional to the full prompt length on repeated runs because zero prefix tokens are skipped.
- **reused_tokens**: `0` (`#prefixSummary` stays hidden in the Web Playground).
- **TPOT**: unaffected during eager decode, and achieves lowest TPOT when paired with `flash-graph`.
- **Peak memory / Mean memory**: releases 100% of request KV buffers or pages immediately after completion.

## Constraints and Trade-offs

- **Mandatory for CUDA graphs and matched-capacity benchmarks (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/serving_bench.py`)**: `InferenceEngine.validate()` enforces `options.prefix == PrefixStrategy.NONE` whenever `attention == AttentionBackend.FLASH_GRAPH` (`"flash-graph requires single-device unsharded layers, contiguous KV, no prefix reuse, and uncompressed weights and KV"`). `matched_capacity()` in `serving_bench.py` likewise requires `prefix == "none"`.
- **Interactive Playground coupling (`llm_inference_workshop/web/static/app.js`)**: `settingsChanged()` automatically downgrades **Attention backend** from **FlashAttention + CUDA graphs** to **CUDA FlashAttention** if you change **Prefix reuse** away from **No reuse**.
- **Capacity zeroing (`llm_inference_workshop/config.py`)**: `prefix_cache_entries` accepts `>= 0`; setting `0` also prevents snapshot storage even under other strategies.
- **Trade-off**: eliminates trie/hash maintenance and cross-request KV memory retention, at the cost of repeating prefill compute on shared prompt prefixes.
- **References**:
  - Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
  - PyTorch CUDA Graphs Note (referenced in `llm_inference_workshop/engine/decoding/cuda_graph.py`).
