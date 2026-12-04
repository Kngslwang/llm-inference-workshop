# EAGLE Autoregressive Feature-Level Draft Head

## Overview

EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency) narrows
the accuracy gap between lightweight parallel heads and full draft decoders by
running autoregressive speculation in feature-plus-token space inside a single
transformer decoder layer that shares the target model's embeddings and LM head.

## How It Works

```text
Inputs at step j:  fused_j = fc(concat(embed(tok_j), h_prev)) ──► 1-layer Decoder ──► RMSNorm ──► lm_head
Target verify:     verify_linear([last_tok, d_1 .. d_K], return_hidden=True) ──► hidden_seq[0..a]
Cache alignment:   commit_steps([last_tok, d_1 .. d_a], [h_prior, h(last_tok), .. h(d_{a-1})])
```

1. When prefill finishes, `InferenceEngine` stores `req.last_hidden = h(prompt[-1])`,
   which corresponds to the hidden vector predicting `t_0`.
2. In `EagleHeadAdapter.propose`, EAGLE forks its lightweight per-request
   `ContiguousKVCache` at `base_logical` and autoregressively runs `K` steps:
   embedding lookup (preserving model-specific scaling), linear feature fusion
   `fc([emb, prev_hidden])`, causal GQA + SwiGLU decoder layer, RMSNorm, and
   target `compute_logits`.
3. `verify_linear` verifies `[last_token, d_1, ..., d_K]` in one target forward
   with `return_hidden_states=True`, returning emitted tokens `[d_1, ..., d_a, next_tok]`
   alongside target hidden vectors `[h(last_token), h(d_1), ..., h(d_a)]`.
4. `EagleHeadAdapter.commit_steps` commits the verified `[token, prev_hidden]`
   pairs (`[last_tok, *emitted[:-1]]` paired with `[prior_hidden, *hidden_seq[:-1]]`)
   into EAGLE's persistent cache so rotary positions stay `1:1` synchronized.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| `_EagleDecoderLayer` | 1-layer causal GQA + SwiGLU head block | `llm_inference_workshop/engine/decoding/speculative.py` |
| `EagleHeadAdapter` | Feature fusion `fc`, norm, RoPE & KV sync | `llm_inference_workshop/engine/decoding/speculative.py` |
| Verification alignment | `verify_linear` + `commit_steps` coupling | `llm_inference_workshop/engine/runner.py` |
| Checkpointing | Loads `config.json` + `eagle_head.safetensors` | `llm_inference_workshop/engine/decoding/speculative.py` |

- `EagleHeadAdapter` executes on its own `ContiguousKVCache` using `standard` or
  `sdpa` attention even when the target model runs `paged` attention (`_head_attention_kernel`).
- Per-request EAGLE caches are reclaimed automatically on completion or error in
  `InferenceEngine.cancel()` and `close()`.

The target can reuse a prefix via Hash-based APC or Radix. The EAGLE cache belongs to the request and advances on verified tokens with their logical positions. Compatibility tests use heads derived from target weights to check the interfaces. Use a trained head to evaluate acceptance and speed.

## Try It in the Workshop

1. Point `--draft-model` to an EAGLE head directory containing `config.json` and
   `eagle_head.safetensors`:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --decoding eagle --draft-model /path/to/eagle-head --speculative-tokens 4 --prompt "Write a Fibonacci function:" --out -
   ```
2. Start the Web Playground with `--draft-model /path/to/eagle-head` to unlock
   **EAGLE draft head** in Stage 4 (**Decoding strategy**).
3. References: `llm_inference_workshop/engine/decoding/speculative.py`,
   `llm_inference_workshop/engine/runner.py`, and Li et al. (2024), *EAGLE*.

## Constraints and Trade-offs

- EAGLE conditions each new proposal on the token and preceding feature vector. Acceptance depends on the head and workload.
- **Minimal parameter count:** Shares target token embeddings and `lm_head`,
  storing only the fusion projection (`2H -> H`), one layer, and one RMSNorm.
- **Sequential draft pass:** Generating `K` candidates requires `K` tiny
  1-layer sequential steps before target verification, trading draft loop depth
  for higher acceptance on structured and long-horizon completions.
