# Draft Model Speculative Decoding

## Overview

Draft model speculative decoding accelerates autoregressive generation by
pairing a lightweight standalone decoder model (the draft model) with a larger,
higher-accuracy target model that shares the same tokenizer vocabulary. In each
decode round, the draft model speculates `K` continuation tokens cheaply in a
forked scratch cache, and the target model verifies all `K + 1` tokens together.

## How It Works

```text
Draft KV sync ──► fork scratch cache ──► generate [d_1 .. d_K] sequentially
Target verify ──► target([last_tok, d_1 .. d_K]) in 1 parallel forward pass
Prefix match  ──► accept d_1..d_a + bonus target_pred[a], truncate KV cleanly
```

1. `_CachedDraftMixin` maintains a persistent `ContiguousKVCache` for the draft
   model aligned with previously committed tokens (`prompt + output`), syncing
   only newly committed tokens since the last step.
2. `DraftModelProposer.propose` Copy-on-Write forks the draft prefix cache
   (`fork(seq_len)`) and runs `K` single-token draft passes to collect `[d_1 .. d_K]`,
   then closes the temporary fork immediately afterward.
3. `verify_linear` forwards `[last_token, d_1, ..., d_K]` through the target
   model in one parallel step and compares argmax logits against each draft.
4. Matching prefix drafts `0..a-1` plus the target's greedy token at index `a`
   (`1 <= a + 1 <= K + 1` tokens) are committed losslessly, while rejected KV
   states are removed via `cache.truncate(base_len + a + 1)`.

## Implementation in This Codebase

| Component | Purpose | Source |
| --- | --- | --- |
| `_CachedDraftMixin` | CoW-forked prefix sync for draft KV | `llm_inference_workshop/engine/decoding/speculative.py` |
| `DraftModelProposer` | Autoregressive K-token draft generator | `llm_inference_workshop/engine/decoding/speculative.py` |
| `--draft-model` | Draft repo/directory path in CLI & Web | `llm_inference_workshop/config.py`, `llm_inference_workshop/cli.py`, `llm_inference_workshop/web/__main__.py` |
| `_build_proposer` | Validates vocab parity & loads draft model | `llm_inference_workshop/engine/runner.py` |

- `InferenceEngine.validate` raises explicit `ValueError` errors when
  `decoding=draft` is requested without `draft_model_id` (unless an in-memory
  draft decoder is supplied), or when draft/target `vocab_size` differ.
- `InferenceEngine.cancel()` and `close()` release per-request draft caches via
  `proposer.clear_request()` and `proposer.close()`.

## Try It in the Workshop

1. Run CLI draft speculative decoding with a matching-tokenizer draft model:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --decoding draft --draft-model Qwen/Qwen3-0.6B --speculative-tokens 4 --prompt "Explain attention in one paragraph:" --out -
   ```
2. Launch the Web UI with `--draft-model <repo-or-path>` to unlock **Draft model**
   in Stage 4 (**Decoding strategy**) and inspect **Acceptance rate (%)**.
3. References: `llm_inference_workshop/engine/decoding/speculative.py`,
   Leviathan et al. (2023), and Chen et al. (2023).

## Constraints and Trade-offs

- **Strong acceptance on unseen text:** Unlike prompt lookup heuristics, neural
  draft models sustain high acceptance on open-ended reasoning, code synthesis,
  and novel phrasing.
- **Latency ratio requirement:** Wall-clock speedups occur when
  `(target_step_time) >> (K * draft_step_time)`, such as a 7B+ target paired
  with a 0.5B draft; equal-sized models reduce target step count without net
  latency savings.
- **Extra memory & strict exclusions:** Requires device memory for two models;
  disallows `flash-graph`, multi-rank parallelism, `mlx`, and `inkling2_loop`.
