# Radix Tree

## Overview

Radix tree prefix caching (`PrefixStrategy.RADIX`) organizes retained prompt KV snapshots in a compressed prefix trie.
Unlike block-aligned hashing (`Hash-based APC`), radix edges split dynamically at any token index, allowing incoming prompts to reuse the exact longest common token prefix regardless of `page_size` alignment—which is critical for chat templates, few-shot prompts, and multi-turn branching where divergence falls mid-block.

## How It Works

`RadixPrefixCache` subclasses `PrefixCache`, retaining up to `prefix_cache_entries` (default `16`) `(tokens_tuple, forked_cache)` items in an LRU `OrderedDict`.
Each node in the trie is a `RadixNode(edge: tuple, entry: tuple, children: dict)` keyed in `children` by the first token ID of each outgoing edge.

When `self.dirty` is `True`, `match(tokens)` rebuilds `self.root` by calling `insert(entry)` for every stored prompt.
`insert(entry)` uses `common_prefix(rest, edge.edge)` to walk existing edges; whenever a prompt diverges after `matched < len(edge.edge)` tokens, the node splits into an intermediate `shared` node:

```text
Stored prompts (page_size = 16):  P1 = (t0..t24, A1..A5),  P2 = (t0..t24, B1..B3)

  root ──[t0..t24]──► shared (splits at token 25, NOT a multiple of 16!)
                         ├──[A1]──► [A1..A5] -> P1 snapshot
                         └──[B1]──► [B1..B3] -> P2 snapshot

Query: (t0..t24, C1, C2) -> query[:-1] matches [t0..t24] -> reused = 25 tokens!
(Hash-based APC with page_size=16 would reuse only 16 tokens.)
```

`hit_length(tokens)` and `lookup(tokens)` query `match(tuple(tokens[:-1]))` so at least 1 uncached token runs through the model to emit next-token logits.
On a hit of length `L`, `lookup()` promotes `entries[key]` via `move_to_end` and returns `entries[key].fork(L)`.
Under `PagedKVCache`, `fork(L)` shares `ceil(L / page_size)` physical `Page` objects (`page.refs += 1`), and `PagedKVCache.append()` performs copy-on-write (`if tail.refs > 1`) only on the trailing partial page if a request appends mid-page.

## Implementation in This Codebase

- `llm_inference_workshop/engine/prefix/__init__.py`: defines `PrefixStrategy.RADIX` (`"radix"`).
- `llm_inference_workshop/engine/prefix/reuse.py`: implements `RadixNode`, `common_prefix()`, `RadixPrefixCache.insert()`, and `RadixPrefixCache.match()`, layered atop `PrefixCache` LRU management (`remember`, `evict`, `lookup`, `hit_length`).
- `llm_inference_workshop/engine/kv_cache/paged.py`: `PagePool.make_room()` invokes `self.evict()` (bound to `self.prefix.evict` in `InferenceEngine.__init__()`) when physical pages fill up; `PagedKVCache.fork()` and `append()` handle multi-page sharing and partial-page CoW.
- `llm_inference_workshop/engine/kv_cache/contiguous.py`, `llm_inference_workshop/engine/compression/kv.py`, `llm_inference_workshop/engine/parallelism/context.py`, `llm_inference_workshop/engine/mlx_backend.py`: implement `fork(length)` and `_shared` CoW isolation across contiguous, INT8-quantized, context-parallel, and MLX caches.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine.__init__()` instantiates `RadixPrefixCache(options.prefix_cache_entries)` when `options.prefix == PrefixStrategy.RADIX` and passes `self.prefix.hit_length` into `self.scheduler.admit()`.

## Try It in the Workshop

Start the Web Playground with `configs/qwen3-paged.xml`, which sets `scheduler=cache-aware`, `kv_cache=paged`, `prefix=radix`, `attention=paged`, and `page_size=16` (or use `configs/qwen3-mlx.xml` on Apple Silicon):

```bash
python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
```

1. Under **Request intake & scheduling**, confirm **Prefix reuse** is **Radix tree**.
2. Enter a prompt with an unaligned shared prefix (for example, ~25 tokens ending in `"Summarize A."`) and click **Run inference** to store it in the radix tree.
3. Edit only the final words after token ~25 (`"Summarize B."`) and click **Run inference**, checking `"N prompt tokens reused"` above **Generated output**; then repeat with **Hash-based APC** and **No reuse** and inspect **Compare runs**.

To configure radix reuse in XML (matching `configs/qwen3-paged.xml` for `llm-inference-workshop --config configs/qwen3-paged.xml --prompt "..."`) or compare against APC and no-reuse via `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>cache-aware</scheduler>
    <kv_cache>paged</kv_cache>
    <prefix>radix</prefix>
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
  --prompt "Explain attention KV caching with copy-on-write pages and radix tries, focusing on token 25 divergence." \
  --output-tokens 32 --warmup 2 --runs 5 --detailed
```

Compare against **Hash-based APC** and **No reuse**:
- **reused_tokens**: matches exact token divergence (`N` unaligned tokens instead of snapping down to `floor(N / page_size) * page_size`).
- **TTFT**: drops proportionally to skipped prefill tokens, outperforming APC whenever divergence is not block-aligned.
- **TPOT**: stays identical during decode because total attended history length is unchanged.
- **Peak memory / Mean memory**: stays bounded within `max_cache_pages` via reference-counted page sharing and automatic LRU eviction in `PagePool`.

## Constraints and Trade-offs

- **Validation & CUDA graphs (`llm_inference_workshop/config.py`, `llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/web/static/app.js`)**: `prefix_cache_entries >= 0`. `attention=flash-graph` forbids `prefix != none`, so choosing **Radix tree** in the Playground switches `flash-graph` to `flash`. MLX supports `"radix"` over `MLXKVCache` (`kv_cache=contiguous`) with `standard` or `sdpa` attention.
- **Trie rebuild & partial-page CoW (`llm_inference_workshop/engine/prefix/reuse.py`, `llm_inference_workshop/engine/kv_cache/paged.py`)**: whenever `remember()` or `evict()` runs, `self.dirty = True` triggers a rebuild of `self.root` across the `<= prefix_cache_entries` entries on the next `match()`. On `PagedKVCache`, a mid-page hit leaves `tail.refs > 1` on the boundary page, copying `offset` prefix tokens into a fresh page on write unless `make_room()` evicts the competing reference first.
- **Trade-off**: recovers maximum prefix sharing across arbitrary token boundaries and pairs naturally with `cache-aware` scheduling, at the cost of trie rebuilds on mutation and partial-page CoW copies when `page_size > 1`.
- **References**:
  - Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024).
  - Morrison, *PATRICIA — Practical Algorithm To Retrieve Information Coded In Alphanumeric* (Journal of the ACM, 1968).
