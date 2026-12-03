# Cache-Aware Batching

## Overview

Cache-aware batching (`SchedulerStrategy.CACHE_AWARE`) prioritizes waiting requests by how many prompt tokens already match retained KV snapshots in the prefix cache.
Admitting cache-hitting requests earlier minimizes redundant prefill computation and frees slots faster, while an 8-tick aging threshold guarantees that cold requests cannot starve behind a stream of prefix hits.

## How It Works

Each entry in `BatchScheduler.waiting` stores `(queued_tick, request)`.
On every call to `BatchScheduler.admit(hit_length)`, `self.tick` increments by `1`, and waiting entries are ordered using a 3-tuple key where `age = self.tick - queued_tick`:

```text
sort_key = (age < 8, -hit_length(request.prompt) if age < 8 else 0, queued_tick)
```

`hit_length(tokens)` calls `PrefixCache.match(tuple(tokens[:-1]))` so at least 1 uncached token always runs through the model to emit next-token logits.
Admission then scans `ordered`, skipping oversized young requests rather than stalling behind them:

| Queue Entry State | Tier (`age < 8`) | Secondary Ordering | Action if `reservation > free` |
| --- | --- | --- | --- |
| `age >= 8` (aged) | `False` (`0`, highest priority) | `queued_tick` (strict FIFO) | `break` (prevents starvation) |
| `age < 8` (fresh) | `True` (`1`) | `-hit_length(prompt)`, then `queued_tick` | Skip (`continue` to smaller requests) |

## Implementation in This Codebase

- `llm_inference_workshop/engine/scheduler/__init__.py`: defines `SchedulerStrategy.CACHE_AWARE` (`"cache-aware"`).
- `llm_inference_workshop/engine/scheduler/batching.py`: `BatchScheduler.admit(hit_length)` sorts `self.waiting.values()` with the 8-tick aging guard and applies `elif self.strategy is not SchedulerStrategy.CACHE_AWARE or self.tick - queued >= 8: break` to skip unready large requests only while young.
- `llm_inference_workshop/engine/prefix/reuse.py`: `PrefixCache.hit_length()` returns longest reusable prefix length from `HashPrefixCache` or `RadixPrefixCache` (or `0` from `NoPrefixCache`), and `PrefixCache.lookup()` forks the matched KV state on admission.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine._step()` passes `self.prefix.hit_length` into `self.scheduler.admit(...)`, sets `request.prefilled = request.reused = reused`, and persists finished prefill KV states via `self.prefix.remember(req.prompt, req.cache)`.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine._step()` runs the identical `BatchScheduler` and prefix hit scoring over `MLXKVCache` (`"cache-aware"` is included in `SUPPORTED_MLX_SCHEDULERS`).

## Try It in the Workshop

Start the Web Playground with `configs/qwen3-paged.xml`, which enables `scheduler=cache-aware`, `kv_cache=paged`, `prefix=radix`, `attention=paged`, and `max_batch_size=4`:

```bash
python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
```

1. In **Request intake & scheduling**, verify **Scheduler** is **Cache-aware batching** and **Prefix reuse** is **Radix tree** (or switch to **Hash-based APC**).
2. Run one prompt with a long shared instruction prefix (30+ tokens) so `RadixPrefixCache` stores its KV snapshot.
3. Add 5 prompts via **Add prompt** (`> max_batch_size = 4`): place cold unrelated prompts in **Prompt 1** and **Prompt 2**, and prefix-sharing prompts in **Prompt 4** and **Prompt 5**. Run once, then switch **Scheduler** to **Continuous batching** and re-run as the comparison baseline.

To inspect the XML preset (`configs/qwen3-paged.xml`) or compare `cache-aware` vs. `continuous` via `bench.py` (or run CLI via `llm-inference-workshop --config configs/qwen3-paged.xml --prompt "..."`):

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>cache-aware</scheduler>
    <kv_cache>paged</kv_cache>
    <prefix>radix</prefix>
    <attention>paged</attention>
    <max_batch_size>4</max_batch_size>
    <page_size>16</page_size>
    <max_cache_pages>512</max_cache_pages>
    <prefill_chunk_size>256</prefill_chunk_size>
    <max_new_tokens>32</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3-paged.xml \
  --selection 'continuous:scheduler=continuous' \
  --prompt "Explain paged attention in detail with examples of page tables and copy-on-write." \
  --extra-prompt "Unrelated cold prompt about tensor parallelism across ranks." \
  --extra-prompt "Unrelated cold prompt about RMSNorm numerical stability." \
  --extra-prompt "Explain paged attention in detail with examples of page tables and copy-on-write. Compare block sizes." \
  --extra-prompt "Explain paged attention in detail with examples of page tables and copy-on-write. Summarize eviction." \
  --output-tokens 32 --warmup 2 --runs 5 --detailed
```

Compare against **Continuous batching**:
- **reused_tokens**: Playground displays `N prompt tokens reused` above the output panel when prefix hits occur; cache-aware scheduling lets high-hit prompts claim newly freed slots ahead of cold young requests before cached snapshots get evicted.
- **TTFT**: drops for prefix-hitting prompts because uncached prefill length shrinks to `len(prompt) - reused`.
- **TPOT**: unchanged per decode step, while **Total token rate** increases.
- **Peak memory / Mean memory**: stays bounded within `max_cache_pages` as `PagePool` shares read-only prefix pages (`refs += 1`) and evicts LRU entries when capacity fills.

## Constraints and Trade-offs

- **Prefix pairing & CUDA graphs (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/web/static/app.js`)**: `cache-aware` is valid with `prefix=none`, `apc`, or `radix`, though with `prefix=none` (`NoPrefixCache`) `hit_length` returns `0` so ordering reduces to FIFO for `age < 8` (retaining only non-blocking fit skipping). Prefix reuse (`apc` or `radix`) cannot be combined with `attention=flash-graph`; enabling prefix reuse in the UI switches `flash-graph` to `flash`.
- **MLX support (`llm_inference_workshop/engine/mlx_backend.py`)**: MLX supports `cache-aware` with `prefix=apc` or `prefix=radix`, requiring `kv_cache=contiguous` and `attention` in `("standard", "sdpa")`.
- **Fixed 8-tick aging (`llm_inference_workshop/engine/scheduler/batching.py`)**: the starvation threshold (`self.tick - queued >= 8`) is hardcoded; cold requests may wait up to 8 steps behind prefix hits, trading strict arrival fairness for higher aggregate prefill reuse.
- **References**:
  - Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024).
  - Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
