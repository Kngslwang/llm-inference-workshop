# Continuous Batching

## Overview

Continuous batching (`SchedulerStrategy.CONTINUOUS`) replaces request-level batch barriers with iteration-level scheduling at every `InferenceEngine.step()`.
As soon as an active sequence hits EOS or its token limit, `cancel()` releases its slot and KV reservation immediately, letting waiting prompts enter on the next step and co-execute chunked prefills alongside ongoing decodes.

## How It Works

Unlike `STATIC`, `BatchScheduler.admit(hit_length)` admits waiting requests on any step where both a batch slot and KV capacity are available.
It computes remaining capacity (`free = capacity - sum(req.reservation for req in active.values())`) and walks `self.waiting` in strict FIFO order while `len(self.active) < self.slots` and `request.reservation <= free`, stopping at the first head-of-queue request that does not fit.

Inside `InferenceEngine._step()`, active requests partition into `decodes` (`req.prefilled == len(req.prompt)`) and `prefills` (`req.prefilled < len(req.prompt)`).
Decode requests always take 1 token each first, and the remaining `max_step_tokens` budget is split across prefill chunks while reserving at least 1 token (`keep`) for every trailing prefill request:

```text
budget = max_step_tokens - len(decodes)
keep = len(prefills) - index - 1
chunk = min(budget - keep, prefill_chunk_size, len(req.prompt) - req.prefilled)
```

| Step | Slot 0 | Slot 1 | Waiting | Forward Batch Composition |
| --- | --- | --- | --- | --- |
| `t` | Req 0 (decode, EOS) | Req 1 (decode) | Req 2 | 2 decodes (`[1, 1]` tokens) |
| `t+1` | Req 2 (prefill chunk) | Req 1 (decode) | — | 1 decode + 1 prefill (`[1, chunk]` tokens) |
| `t+2` | Req 2 (decode) | Req 1 (decode) | — | 2 decodes (`[1, 1]` tokens) |

## Implementation in This Codebase

- `llm_inference_workshop/engine/scheduler/__init__.py`: defines `SchedulerStrategy.CONTINUOUS` (`"continuous"`).
- `llm_inference_workshop/engine/scheduler/batching.py`: `BatchScheduler.admit()` removes the active-batch guard and pops FIFO candidates while slots and `free` capacity remain.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine._step()` runs `self.scheduler.admit(self.prefix.hit_length)`, packs `decodes` plus chunked `prefills` into `tasks`, dispatches `self._forward_tasks(tasks)` (or `self.graph_decoder.decode(decodes)` followed by eager `_forward_tasks` for `prefills` under `flash-graph`), and frees finished requests immediately via `self.cancel(req.id)`.
- `llm_inference_workshop/models/_decoder.py`: `DecoderForCausalLM.forward_packed()` and `forward_padded()` accept arbitrary per-sequence token lengths (`[1, chunk, ...]`) in the same forward pass.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine._step()` shares the same `BatchScheduler` and budget logic, calling `self._discard_pending()` whenever `self.scheduler.waiting` is non-empty or active keys change so waiting requests are never stalled behind pipelined `mx.async_eval` decode steps.

## Try It in the Workshop

Start the Web Playground with `configs/qwen3.xml` on CUDA (or `configs/qwen3-mlx.xml` / `configs/qwen3-mps.xml` / `configs/qwen3-cpu.xml`):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. In **Request intake & scheduling**, keep **Scheduler** on **Static batching** first, add 5 prompts via **Add prompt** (exceeding `max_batch_size = 4`, mixing short EOS answers with longer prompts), set **Max tokens per prompt** to `64`, and click **Run inference** twice (use the second warm run as baseline).
2. Click **Scheduler** -> **Continuous batching** and re-run the exact same 5 prompts.
3. Toggle **Prefill** / **Decode** inside **Model execution** to follow how prompt chunks and single-token decodes share a step, then compare both runs in **Compare runs**.

To configure continuous batching in XML (for `llm-inference-workshop --config ...`) or compare against static batching via `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <scheduler>continuous</scheduler>
    <max_batch_size>4</max_batch_size>
    <max_step_tokens>512</max_step_tokens>
    <prefill_chunk_size>256</prefill_chunk_size>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'continuous:scheduler=continuous' \
  --prompt "The capital of France is" \
  --extra-prompt "Explain paged KV allocation concisely." \
  --extra-prompt "Why do LLMs use RoPE?" \
  --extra-prompt "Compare GQA and MHA." \
  --extra-prompt "What is RMSNorm?" \
  --output-tokens 64 --warmup 2 --runs 5 --detailed
```

Compare against the **Static batching** baseline:
- **TTFT**: drops for queued requests (`Prompt 5`) because they enter as soon as any wave-1 slot frees.
- **TPOT**: stays similar overall, with occasional higher single-step ITL when a newly admitted prompt's prefill chunk shares a forward pass with active decodes.
- **reused_tokens**: stays `0` unless **Prefix reuse** is switched to **Hash-based APC** or **Radix tree**.
- **Peak memory / Mean memory**: **Peak memory** stays bounded by `max_batch_size` and KV capacity, while **Mean memory** rises slightly due to higher average slot occupancy and higher **Output throughput**.

## Constraints and Trade-offs

- **Validation & backend support (`llm_inference_workshop/config.py`, `llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`)**: `continuous` works across CUDA (including `flash-graph`), MPS, MLX, and CPU, with either `contiguous` or `paged` KV allocation. Config validation enforces `max_step_tokens >= max_batch_size >= 1` and `prefill_chunk_size >= 1`.
- **Strict FIFO head-of-line rule (`llm_inference_workshop/engine/scheduler/batching.py`)**: `BatchScheduler.admit()` under `CONTINUOUS` breaks on the first queued request with `reservation > free` rather than skipping ahead to smaller requests (`CACHE_AWARE` adds non-blocking skip).
- **Serving benchmark caveat (`bench.py`)**: `--compare-serving` sets `ignore_eos=True` and a uniform `max_new_tokens`, so slot turnover comes from exceeding `max_batch_size` or unequal prompt lengths; variable EOS lengths appear naturally in Web Playground runs.
- **Trade-off**: eliminates idle slot bubbles and boosts throughput, at the expense of prefill-decode interference controlled by `prefill_chunk_size` and `max_step_tokens`.
- **References**:
  - Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
  - Agrawal et al., *Taming Throughput-Latency Tradeoffs in LLM Inference with Sarathi-Serve* (OSDI 2024).
