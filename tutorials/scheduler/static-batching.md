# Static Batching

## Overview

Static batching (`SchedulerStrategy.STATIC`) is the default request admission policy in the inference engine.
An active batch runs as a closed cohort: once any request enters `active`, all newly queued requests wait until every active sequence finishes and frees its slot and KV cache reservation.
Because batch membership remains fixed throughout decoding, static batching avoids mid-batch admission churn and keeps latency predictable for equal-length batches, at the cost of head-of-line blocking when requests finish at different lengths.

## How It Works

`BatchScheduler` maintains two `OrderedDict` queues (`waiting` and `active`), a concurrency limit `slots = max_batch_size`, a KV budget `capacity`, and a monotonic step counter `tick`.
At submission time, `InferenceEngine.submit_tokens()` calculates each `Request`'s worst-case KV reservation across prompt plus generated tokens:

```text
Paged KV:       reservation = ceil((len(prompt) + max_new_tokens) / page_size)   [pages]
Contiguous KV:  reservation = len(prompt) + max_new_tokens                       [tokens]
Pool capacity:  capacity    = max_cache_pages * (1 if paged else page_size)
```

On every `admit(hit_length)` call, static batching checks whether `self.active` is non-empty.
If even one sequence is still decoding, `admit()` returns `[]` immediately.
Only when `self.active` drains to empty does it admit waiting requests in strict FIFO order while `len(self.active) < self.slots` and `request.reservation <= free` (stopping at the first request that exceeds remaining `free` capacity):

```text
Step   Slot 0           Slot 1           Waiting Queue
──────────────────────────────────────────────────────────────────────
  1    Req 0 prefill    Req 1 prefill    Req 2 (queued)
  2    Req 0 decode     Req 1 decode     Req 2 (blocked while active != ∅)
  3    Req 0 finished   Req 1 decode     Req 2 (still blocked by Req 1)
  4    [idle bubble]    Req 1 decode     Req 2 (still blocked by Req 1)
  5    [idle bubble]    Req 1 finished   Req 2 (active == ∅ -> admits next)
  6    Req 2 prefill    ...              ...
```

## Implementation in This Codebase

- `llm_inference_workshop/engine/scheduler/__init__.py`: defines `SchedulerStrategy.STATIC` (`"static"`).
- `llm_inference_workshop/engine/scheduler/batching.py`:
  - `BatchScheduler.enqueue()` validates `request.reservation <= self.capacity` and stores `(self.tick, request)` in `self.waiting`.
  - `BatchScheduler.admit()` enforces `if self.strategy is SchedulerStrategy.STATIC and self.active: return []` before admitting FIFO requests into `self.active`.
- `llm_inference_workshop/engine/runner.py`:
  - `InferenceEngine.__init__()` computes `capacity` and constructs `BatchScheduler(options.scheduler, options.max_batch_size, capacity)`.
  - `InferenceEngine._step()` splits active work into `decodes` (`prefilled == len(prompt)`) and `prefills` (`prefilled < len(prompt)`), assigns `max_step_tokens - len(decodes)` across prefill chunks (`prefill_chunk_size`), and calls `self.cancel(req.id)` when a request reaches EOS or `limit`.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine` shares `BatchScheduler` and allows `"static"` in `SUPPORTED_MLX_SCHEDULERS`.
- `llm_inference_workshop/config.py`: defaults `EngineConfig.scheduler = SchedulerStrategy.STATIC`, `max_batch_size = 4`, `max_step_tokens = 512`, `prefill_chunk_size = 256`, `page_size = 16`, and `max_cache_pages = 512`.

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3.xml` on CUDA (or `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Under **Request intake & scheduling**, click **Scheduler** and verify **Static batching** is selected.
2. Click **Add prompt** until you have 5 prompts (exceeding `max_batch_size = 4`), mixing a short prompt (`"Reply with one word: hello."`) with longer prompts, set **Max tokens per prompt** to `64`, and click **Run inference** twice (use the second warm run as baseline).
3. Switch **Scheduler** to **Continuous batching** and re-run the same 5 prompts, then inspect **Performance** and **Compare runs**.

To compare static and continuous batching via `bench.py`, or run static batching via XML + CLI (`llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is"`):

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>static</scheduler>
    <max_batch_size>4</max_batch_size>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'continuous:scheduler=continuous' \
  --prompt "The capital of France is" \
  --extra-prompt "Explain KV cache memory in one paragraph." \
  --extra-prompt "List three benefits of chunked prefill." \
  --extra-prompt "Describe RoPE rotation." \
  --extra-prompt "Summarize greedy decoding." \
  --output-tokens 64 --warmup 2 --runs 5 --detailed
```

Compare these metrics against continuous batching:
- **TTFT**: rises sharply for queued requests (`Prompt 5`) waiting behind wave 1's slowest completion.
- **TPOT**: stays steady within each active wave because new prefills never interrupt ongoing decodes.
- **reused_tokens**: remains `0` (banner hidden in the Playground) while **Prefix reuse** is **No reuse**.
- **Peak memory / Mean memory**: **Peak memory** stays capped by one active wave, while **Mean memory** falls during trailing idle slot bubbles.

## Constraints and Trade-offs

- **Capacity & token limits (`llm_inference_workshop/config.py`, `llm_inference_workshop/engine/runner.py`)**: `max_batch_size`, `prefill_chunk_size`, `page_size`, and `max_cache_pages` must be `>= 1`; `max_step_tokens >= max_batch_size`. `BatchScheduler.enqueue()` raises `ValueError("request exceeds the configured KV cache capacity")` if `request.reservation > self.capacity`. `submit_tokens()` rejects prompts whose `len(prompt) + max_new_tokens` exceeds `model.config.max_position_embeddings` or `max_sequence_tokens`.
- **Direct `bench.py` vs. serving mode**: `bench.py --config` without `--compare-serving` enforces `EngineConfig.require_layer_runtime()`, which rejects non-default scheduler settings; use `--compare-serving` or `llm-inference-workshop` when comparing scheduler strategies.
- **Backend & UI limits (`llm_inference_workshop/engine/mlx_backend.py`, `llm_inference_workshop/web/inference.py`)**: static batching works on CUDA (including `flash-graph`), MPS, MLX, and CPU; the Web UI bounds each run to `MAX_PROMPTS = 8`, `MAX_PROMPT_TOKENS = 2048`, and `MAX_NEW_TOKENS = 256`.
- **Trade-off**: eliminates prefill interference on active decode steps, but underutilizes GPU slots and inflates queue TTFT whenever output lengths differ.
- **References**:
  - Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
  - Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
