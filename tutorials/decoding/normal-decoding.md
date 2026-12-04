# Normal Greedy Decoding Strategy

## Overview

Normal greedy decoding is the baseline autoregressive generation strategy where
each decode step feeds the single most recently committed token back into the
target model and selects the argmax logit for the next position. Unlike
speculative decoding strategies, normal decoding uses no draft proposer, no
multi-token verification tree masks, and no KV rollback or compaction loop.

Every accepted target forward pass advances a request by exactly one generated
token until an EOS stop ID or the requested `max_new_tokens` budget is reached.

## How It Works

```text
Prefill:  [p_0 .. p_{n-1}] ──► target model ──► t_0 (prefill step, decode_steps = 0)
Decode 1: [t_0]             ──► target model ──► t_1 (1 token/step, decode_steps = 1)
Decode 2: [t_1]             ──► target model ──► t_2 (1 token/step, decode_steps = 1)
```

1. During prefill, chunked or full prompt forward passes fill layer KV caches
   (`0..L-1`) up to `len(prompt)` tokens and select the first output token `t_0`.
2. On each subsequent decode step, the engine packs `req.output[-1]` into a
   shape `(B, 1)` tensor positioned at `prompt_len + len(req.output) - 1`.
3. Every attention layer appends one new KV entry per active request and
   attends across prior cached keys and values (`ContiguousKVCache`,
   `PagedKVCache`, or `QuantizedKVCache`).
4. Final RMSNorm plus `lm_head` projects the last hidden vector into vocabulary
   logits, `.argmax(-1)` chooses the deterministic next token, and stop/limit
   checks retire completed requests.

Because each decode pass inspects only one query vector per request, compute is
almost purely memory-bandwidth bound on loading transformer weights and cached KV.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| Strategy enum | Defines `DecodingStrategy.NORMAL = "normal"` | `llm_inference_workshop/engine/decoding/__init__.py` |
| Config schema | Sets default `decoding` option | `llm_inference_workshop/config.py` |
| Step scheduler | Batches decodes + prefills / CUDA graphs | `llm_inference_workshop/engine/runner.py` |
| Telemetry tracker | Records `decode_steps` for `tokens_per_step = 1.0` | `llm_inference_workshop/web/inference.py` |

- When `decoding == "normal"`, `InferenceEngine._step` packs multiple concurrent
  decode requests together with uncached prefill chunks (`_forward_tasks`), or
  delegates active decodes directly to `GraphDecoder` under `flash-graph`.
- Each normal decode event emits `decode_steps=1` while prefill completion emits
  `decode_steps=0`, providing a clean `1.0 tok/step` baseline metric.

A stop token can take a decode step without adding a visible output token. The web metrics count that step in `decode_steps` and count only emitted tokens in `decode_emitted_tokens`. This keeps tokens per step interpretable for early EOS and mixed-length batches.

## Try It in the Workshop

1. Run baseline greedy generation from the CLI:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --decoding normal --prompt "The capital of France is" --out -
   ```
2. Benchmark batched GPU/MPS throughput on `configs/qwen3-mps.xml` or
   `configs/qwen3-graph-optimized.xml`.
3. In the Web Playground, click **Decoding strategy** in Stage 4, choose
   **Normal greedy**, and inspect `Tokens / step = 1.0` in the comparison table.
4. Related guides: [N-gram Lookup Speculation](ngram-speculation.md) and
   [Draft Model Speculation](draft-model-speculation.md).

## Constraints and Trade-offs

- **Memory-bandwidth ceiling:** Batch-1 autoregressive steps read full layer
  weights to produce just a single token, underutilizing matrix units.
- **Broadest compatibility:** Normal decoding is the only mode available with
  CUDA graphs (`flash-graph`), multi-rank parallelism (`tensor`, `pipeline`,
  `expert`, `context`), looped `inkling2_loop` models, and Apple Silicon `mlx`.
- **Deterministic reference:** Every lossless speculative method (`ngram`,
  `draft`, `tree-speculation`, `medusa`, `eagle`) is tested against `normal`
  decoding for 100% token-for-token greedy identity.
