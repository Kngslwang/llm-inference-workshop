# Hash-Based APC

## Overview

Hash-based Automatic Prefix Caching (`PrefixStrategy.APC`) stores KV cache snapshots of completed prompts in an LRU-bounded dictionary and indexes them at fixed-size block boundaries (`block_size = page_size`).
When a subsequent request shares one or more leading blocks with a cached prompt, the engine forks the reusable KV prefix instead of recomputing prefill over those tokens.

## How It Works

`HashPrefixCache` subclasses `PrefixCache`, retaining up to `prefix_cache_entries` (default `16`) `(tokens_tuple, forked_cache)` items in an LRU `OrderedDict`.
After a request completes prefill, `remember(tokens, cache)` saves `cache.fork(len(tokens))`, marks `self.dirty = True`, and evicts the oldest entry if capacity is exceeded.

Both `hit_length(tokens)` and `lookup(tokens)` slice `tuple(tokens[:-1])` so at least 1 uncached token runs through the model to generate next-token logits.
When `self.dirty` is `True`, `HashPrefixCache.match()` rebuilds `self.index` across all retained prompts and probes candidate lengths from longest to shortest:

```text
Indexed keys per stored entry:  {*range(block_size, len(entry), block_size), len(entry), len(entry) - 1}
Probe order for query[:-1] (Q): [Q, floor(Q / block_size) * block_size, ..., block_size]
```

```text
Stored prompt (38 tokens, block_size = 16)
  Indexed prefixes:  tokens[:16], tokens[:32], tokens[:37], tokens[:38]
                          │            │
Incoming prompt (42 tokens -> query[:-1] = 41 tokens, diverges at token 35)
  Probe [:41] miss ─► Probe [:32] HIT! ─► fork(32), prefill remaining 10 tokens (32..41)
  (Tokens 32..34 also match, but cannot be reused because 35 < 3 * 16 = 48)
```

On a hit, `lookup()` calls `entries.move_to_end(key)` and returns `(length, entries[key].fork(length))`.
`PagedKVCache.fork()` shares `ceil(length / page_size)` physical `Page` objects (`page.refs += 1`) with copy-on-write on partial trailing pages; `ContiguousKVCache`, `QuantizedKVCache`, `ContextKVCache`, and `MLXKVCache` share layer tensor views marked in `_shared` for CoW isolation.

## Implementation in This Codebase

- `llm_inference_workshop/engine/prefix/__init__.py`: defines `PrefixStrategy.APC` (`"apc"`).
- `llm_inference_workshop/engine/prefix/reuse.py`: implements `PrefixCache` (`remember`, `evict`, `close`, `hit_length`, `lookup`) and `HashPrefixCache` (`block_size`, `index`, `match`).
- `llm_inference_workshop/engine/kv_cache/paged.py`: `PagePool` exposes `self.evict` (wired to `self.prefix.evict` in `InferenceEngine.__init__()`), and `PagedKVCache.fork()` / `append()` share full pages and copy partial tail pages when `tail.refs > 1`.
- `llm_inference_workshop/engine/kv_cache/contiguous.py`, `llm_inference_workshop/engine/compression/kv.py`, `llm_inference_workshop/engine/mlx_backend.py`: provide `fork()` and `_shared` CoW isolation for contiguous, INT8-quantized, and MLX KV caches.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine.__init__()` builds `HashPrefixCache(options.prefix_cache_entries, options.page_size)` when `options.prefix == PrefixStrategy.APC`.

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3-paged.xml` (or `configs/qwen3.xml` / `configs/qwen3-mlx.xml`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
```

1. Under **Request intake & scheduling**, click **Prefix reuse** and switch from **Radix tree** to **Hash-based APC**.
2. Submit a prompt with at least 40 tokens (exceeding `page_size = 16`, e.g., a 35-token instruction prefix followed by `"Task A"`) and click **Run inference** twice (run 1 primes the cache; run 2 reuses `len(prompt) - 1` tokens).
3. Edit only the words after token 32 (`"Task B"`) and run again: observe `"32 prompt tokens reused"` (`reused_tokens = 32`), then compare against **Radix tree** and **No reuse** in **Compare runs**.

To configure APC in XML (for `llm-inference-workshop --config ...`) or benchmark with `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>cache-aware</scheduler>
    <kv_cache>paged</kv_cache>
    <prefix>apc</prefix>
    <attention>paged</attention>
    <page_size>16</page_size>
    <prefix_cache_entries>16</prefix_cache_entries>
    <max_new_tokens>32</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3-paged.xml \
  --selection 'apc:prefix=apc' \
  --selection 'none:prefix=none' \
  --prompt "System context: explain transformer KV caching, page tables, copy-on-write forks, block-aligned prefix hashing, and eviction policies in one concise summary." \
  --output-tokens 32 --warmup 2 --runs 5 --detailed
```

Compare against **No reuse** and **Radix tree**:
- **reused_tokens**: Playground reports `N prompt tokens reused` (`len(prompt) - 1` on exact/1-token-extension matches, or `floor(shared / page_size) * page_size` on divergent suffixes).
- **TTFT**: decreases proportionally to skipped prefill tokens on repeated prefixes.
- **TPOT**: stays constant during decode because attention reads the same number of past KV positions.
- **Peak memory / Mean memory**: stays bounded inside `max_cache_pages` as `PagePool` shares read-only blocks and evicts LRU entries on pressure.

## Constraints and Trade-offs

- **Block alignment (`llm_inference_workshop/engine/prefix/reuse.py`)**: `HashPrefixCache` only indexes sub-prefixes at multiples of `page_size` (default `16`) plus `len(entry) - 1` and `len(entry)`. A suffix diverging at token `31` matches only `16` tokens rather than `31`.
- **Validation & CUDA graphs (`llm_inference_workshop/config.py`, `llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/web/static/app.js`)**: `prefix_cache_entries >= 0` and `page_size >= 1`. `attention=flash-graph` forbids `prefix != none`, so choosing **Hash-based APC** in the UI automatically downgrades `flash-graph` to `flash`. MLX supports `"apc"` over `MLXKVCache` (`kv_cache=contiguous`) using `options.page_size` as block granularity.
- **Completion-time indexing**: `remember()` runs only once a request finishes prefilling (`req.prefilled >= len(req.prompt)`), so concurrent cold prompts in the same initial batch do not share prefixes with each other.
- **References**:
  - vLLM Automatic Prefix Caching documentation (`https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html`).
  - Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
