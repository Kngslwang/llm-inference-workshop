# N-gram Lookup Speculative Decoding

## Overview

N-gram lookup speculation (prompt lookup decoding) accelerates greedy generation
without loading a secondary draft model or training auxiliary prediction heads.
Whenever the most recent suffix of the combined prompt-plus-output token sequence
matches an earlier sub-sequence in the context, the engine copies the subsequent
tokens as candidate drafts and verifies them all in one parallel target forward.

## How It Works

```text
Context:  ... [A, B, C, D, E] ... [A, B, C]  (suffix matches prior n-gram!)
Propose:  drafts = [D, E]
Verify:   target([C, D, E]) ──► preds = [D, E, F] ──► accept [D, E] + bonus F
Rollback: cache.truncate(base_len + accepted_count + 1)
```

1. `NgramProposer` scans backwards over `history = prompt + generated` for the
   longest matching suffix length `n` from `min(ngram_size, len(history) - 1)`
   down to `1`.
2. From the most recent earlier match at position `p`, it copies up to
   `max_draft` continuation tokens `[history[p + n], ..., history[p + n + max_draft - 1]]`.
3. `verify_linear` executes one causal forward pass of `[last_token, *drafts]`
   through the target model with `logits_to_keep = 1 + len(drafts)`.
4. Comparing target argmax predictions `preds[i]` against `drafts[i]` yields
   the accepted prefix length `a`, commits `[drafts[:a], preds[a]]`, and truncates
   KV cache entries back to `base_len + a + 1`.

Because the target model always validates every draft token and appends its own
exact greedy token at the first mismatch, outputs match `normal` decoding 100%.

## Implementation in This Codebase

| Option / Symbol | Purpose | Source |
| --- | --- | --- |
| `NgramProposer` | Longest-match n-gram lookup over history | `llm_inference_workshop/engine/decoding/speculative.py` |
| `verify_linear` | Single-pass verification and KV truncation | `llm_inference_workshop/engine/decoding/speculative.py` |
| `--decoding ngram` | CLI and XML configuration switch | `llm_inference_workshop/config.py`, `llm_inference_workshop/cli.py` |
| `--speculative-tokens` | Draft window cap (`speculative_tokens=4`) | `llm_inference_workshop/config.py` |
| `InferenceEngine._speculative_decode_step` | Context and `PagePool` slack bounding | `llm_inference_workshop/engine/runner.py` |

- `llm_inference_workshop/engine/kv_cache/contiguous.py`,
  `llm_inference_workshop/engine/kv_cache/paged.py`, and
  `llm_inference_workshop/engine/compression/kv.py` ensure KV truncation leaves
  shared prefix pages intact.
- `llm_inference_workshop/web/inference.py` computes per-run and batch
  `acceptance_rate` and `tokens_per_step` metrics.

Each request indexes prior suffix positions as tokens arrive. In the 4,096-token lookup microbenchmark, a call took 0.0089 ms with the index, compared with 0.5829 ms for the earlier scan. This measures the proposer. Generated tokens per second also depend on how often the target accepts proposals. [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)

## Try It in the Workshop

1. Run the N-gram speculative preset directly from the repository:
   ```bash
   llm-inference-workshop --config configs/qwen3-speculative-ngram.xml --prompt "one two three one two" --out -
   ```
2. Experiment with `--speculative-tokens 6` alongside
   `configs/qwen3-speculative-ngram.xml` on templated prompts.
3. In the Web Playground, select **N-gram lookup** under **Decoding strategy**
   and inspect **Acceptance rate (%)** and **Tokens / step**.
4. References: `configs/qwen3-speculative-ngram.xml` and Saxena et al. (2023),
   *Prompt Lookup Decoding*.

## Constraints and Trade-offs

- **Zero extra memory:** Requires no additional checkpoint or projection heads,
  making it practical even on tight CPU, MPS, and single-GPU VRAM budgets.
- **Structured/repetitive workload affinity:** Code edits, templated XML/JSON
  output, multi-turn repetition, and extractive summarization often accept 2-5
  tokens per target step.
- **Graceful fallback on novel prose:** When no prior suffix matches,
  `propose()` returns `[]` and verification reduces to a normal 1-token pass.
- **Single-device scope:** Runs on PyTorch CPU/MPS/CUDA (`standard`, `sdpa`,
  `flash`, `paged`), excluding `flash-graph`, distributed shards, `mlx`, and
  `inkling2_loop`.
