# Medusa Multi-Head Speculative Decoding

## Overview

Medusa eliminates the external draft decoder model by attaching `H` lightweight
speculative heads onto the target model's final normalized hidden state
`last_hidden`. Each head `k` predicts the token at future offset `t + k + 1`
in parallel from a single hidden vector, enabling self-speculative generation
with minimal extra memory and zero auxiliary draft KV cache.

## How It Works

```text
Target final hidden h ──┬──► Medusa Head 0 (+1 residual MLP) ──► draft d_1
                        ├──► Medusa Head 1 (+2 residual MLP) ──► draft d_2
                        └──► Medusa Head H-1 (+H residual MLP) ─► draft d_H
Verify: target([last_token, d_1 .. d_H], return_hidden_states=True) ──► accept a + new h_frontier
```

1. When prefill completes, `InferenceEngine` records both the first greedy token
   `t_0` and the normalized final hidden state `req.last_hidden` at `prompt[-1]`.
2. `MedusaHeadAdapter.propose` evaluates `min(max_draft, num_heads)` heads in
   parallel; each head runs residual `Linear + SiLU` layers followed by either
   a dedicated vocabulary head or the shared target `lm_head`.
3. `verify_linear` submits `[last_token, d_1, ..., d_H]` through the target model
   with `return_hidden_states=True`.
4. After accepting `a` matching tokens and emitting the target's bonus token at
   index `a`, `verify_linear` extracts `hidden_states[:, a:a+1, :]` to refresh
   `req.last_hidden` at the exact verified frontier for the next draft step.

## Implementation in This Codebase

| Component | Role | Source |
| --- | --- | --- |
| `_MedusaResidualBlock` | Residual `x + SiLU(Linear(x))` transform | `llm_inference_workshop/engine/decoding/speculative.py` |
| `MedusaHeadAdapter` | SafeTensors loader (`medusa_lm_head.safetensors`) | `llm_inference_workshop/engine/decoding/speculative.py` |
| `CausalLMOutput.last_hidden_state` | Hidden extraction on `forward*` calls | `llm_inference_workshop/models/_decoder.py` |
| Hidden state propagation | Persists `Request.last_hidden` per request | `llm_inference_workshop/engine/runner.py` |

- `MedusaHeadAdapter` reads `config.json` and `medusa_lm_head.safetensors` from
  the directory or repo specified by `--draft-model` (`draft_model_id`), strictly
  validating `hidden_size`, `vocab_size`, `medusa_num_heads`, `share_lm_head`,
  and exact tensor shapes against the target checkpoint.
- Missing `--draft-model` or corrupt/mismatched SafeTensors weights fail fast
  with descriptive `ValueError` exceptions instead of falling back silently.

With MPS BF16 SDPA, runtime INT8 weights and a contiguous INT8 KV cache, the verifier checks proposals one token at a time to keep the greedy result stable across tensor shapes. The counter records each target forward. Use trained head weights to measure acceptance or throughput on your model.

## Try It in the Workshop

1. Point `--draft-model` at a directory with `config.json` and
   `medusa_lm_head.safetensors`:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --decoding medusa --draft-model /path/to/medusa-heads --speculative-tokens 4 --prompt "Hello world" --out -
   ```
2. Launch `llm-inference-workshop-web --draft-model /path/to/medusa-heads` to
   enable **Medusa heads** in Stage 4 (**Decoding strategy**).
3. References: `llm_inference_workshop/engine/decoding/speculative.py`,
   `llm_inference_workshop/models/_decoder.py`, and Cai et al. (2024), *Medusa*.

## Constraints and Trade-offs

- **O(1) draft depth latency:** All candidate offsets are computed in parallel
  without sequential autoregressive drafting passes.
- **No external tokenizer or draft KV cache:** Consumes only the target hidden
  vector, avoiding dual-cache management overhead.
- **Independent offset predictions:** In linear mode, head `k` cannot condition
  on the token chosen by head `k - 1`, so deep-step acceptance decays faster
  unless trained specifically on the target model's hidden distribution.
