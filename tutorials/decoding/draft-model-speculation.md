# Draft Model Speculative Decoding

## Overview

Draft model speculative decoding accelerates autoregressive generation by
pairing a lightweight standalone decoder model (the draft model) with a larger,
higher-accuracy target model that shares the same tokenizer vocabulary. In each
decode round, the draft model speculates `K` continuation tokens cheaply in its own cache. The target scores the candidates and commits the verified prefix.

## How It Works

```text
Draft KV sync ──► append to draft KV ──► generate [d_1 .. d_K] sequentially
Target verify ──► target([last_tok, d_1 .. d_K]) in 1 parallel forward pass
Prefix match  ──► accept d_1..d_a + bonus target_pred[a], truncate KV cleanly
```

1. `_CachedDraftMixin` maintains a persistent `ContiguousKVCache` for the draft
   model aligned with previously committed tokens (`prompt + output`), syncing
   only newly committed tokens since the last step.
2. `DraftModelProposer.propose` appends candidates to the draft cache and truncates the tentative suffix after proposing. It reuses the common prefix on the next call.
3. `verify_linear` forwards `[last_token, d_1, ..., d_K]` through the target
   model in one parallel step and compares argmax logits against each draft.
4. Matching prefix drafts `0..a-1` plus the target's greedy token at index `a`
   (`1 <= a + 1 <= K + 1` tokens) are committed losslessly, while rejected KV
   states are removed via `cache.truncate(base_len + a + 1)`.

## Implementation in This Codebase

| Component | Purpose | Source |
| --- | --- | --- |
| `_CachedDraftMixin` | Prefix synchronization for draft KV | `llm_inference_workshop/engine/decoding/speculative.py` |
| `DraftModelProposer` | Autoregressive K-token draft generator | `llm_inference_workshop/engine/decoding/speculative.py` |
| `--draft-model` | Draft repo/directory path in CLI & Web | `llm_inference_workshop/config.py`, `llm_inference_workshop/cli.py`, `llm_inference_workshop/web/__main__.py` |
| `_build_proposer` | Validates vocab parity & loads draft model | `llm_inference_workshop/engine/runner.py` |

- `InferenceEngine.validate` raises explicit `ValueError` errors when
  `decoding=draft` is requested without `draft_model_id` (unless an in-memory
  draft decoder is supplied), or when draft/target `vocab_size` differ.
- `InferenceEngine.cancel()` and `close()` release per-request draft caches via
  `proposer.clear_request()` and `proposer.close()`.

Independent draft decoders use SDPA when supported, including with standard target attention. A self-draft can retain the target's standard kernel. On an Apple M4 Max (32-core GPU, 410 GB/s), the `batch=1` eager PyTorch MPS self-draft A/B run took 1,069.8 ms before and 573.6 ms after the optimization for 32 tokens, separate from the dense BF16 baselines (`121.86 tok/s` MPS, `228.95 tok/s` MLX). [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)

## Try It in the Workshop

1. Run CLI draft speculative decoding with a matching-tokenizer draft model:
   ```bash
   llm-inference-workshop --config configs/qwen3-mps.xml --decoding draft --draft-model Qwen/Qwen3-0.6B --speculative-tokens 4 --prompt "Explain attention in one paragraph:" --out -
   ```
2. Launch the Web UI with `--draft-model <repo-or-path>` to unlock **Draft model**
   in Stage 4 (**Decoding strategy**) and inspect **Acceptance rate (%)**.
3. References: `llm_inference_workshop/engine/decoding/speculative.py`,
   Leviathan et al. (2023), and Chen et al. (2023).

## Constraints and Trade-offs

- Acceptance depends on how well the draft predicts the target. Pick a tokenizer-compatible draft and measure on the intended workload.
- **Latency ratio requirement:** Wall-clock speedups occur when
  `(target_step_time) >> (K * draft_step_time)`, such as a 7B+ target paired
  with a 0.5B draft; equal-sized models reduce target step count without net
  latency savings.
- A distinct draft normally adds another set of model weights. An unquantized target can share its weights when you use the same checkpoint. This option uses PyTorch with a single device, unsharded layers and eager or paged target attention.
