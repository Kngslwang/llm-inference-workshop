# Chunked Prefill

## Overview

During **prefill**, an LLM inference engine processes all uncached prompt tokens in parallel to populate each transformer layer's KV cache and compute the first next-token logits. Because hundreds or thousands of prompt tokens share the same weight reads, prefill is **compute-bound** and keeps tensor cores busy—yet running one huge prompt monolithically stalls co-running decode requests and triggers severe inter-token latency (ITL) spikes.

**Chunked prefill** splits long uncached prompts into bounded token slices across consecutive engine steps using `prefill_chunk_size` and `max_step_tokens`. Every active decode request claims `1` token slot first, and the remaining per-step budget is partitioned across waiting prefill chunks—keeping **P99 ITL** and **TPOT** bounded for streaming decodes while preserving steady **TTFT**.

## How It Works

In every `InferenceEngine._step()` (and `MLXInferenceEngine._step()`), admitted requests split into `decodes` (`req.prefilled == len(req.prompt)`) and `prefills` (`req.prefilled < len(req.prompt)`). The engine subtracts one token per decode from `max_step_tokens` and divides the remaining `budget` across `prefills` while reserving `keep = len(prefills) - index - 1` tokens so every waiting prefill advances at least one token:

```text
Step token budget = max_step_tokens (default: 512)
  ├─► Decodes (D active requests): D × 1 tokens (scheduled first)
  └─► Remaining budget B = max_step_tokens - D
        for index, req in enumerate(prefills):
          keep  = len(prefills) - index - 1
          count = min(B - keep, prefill_chunk_size, len(req.prompt) - req.prefilled)
          slice = req.tokens[req.prefilled : req.prefilled + count]
          B    -= count
```

For each prefill chunk of length `T_q = count` starting at `past = req.prefilled` (`reused_tokens` on a prefix hit, or the end of the previous chunk):

1. **Chunk-only projections**: Embedding lookup, `RMSNorm`, QKV projection, and RoPE run only on the `T_q` chunk tokens (`[1, T_q, D_model]` packed or `[B, width, D_model]` padded) with `cache_position = [past, ..., past + T_q - 1]`.
2. **Causal attention over growing KV**: Each layer writes `[B_i, H_kv, T_q, D]` keys and values into cache slots `[past : past + T_q]` and attends causally against all `T_k = past + T_q` keys (`causal_lower_right(T_q, T_k)` when `1 < T_q < T_k`).
3. **Final-chunk emission**: Intermediate chunks discard logits after advancing `req.prefilled += count`. Only when `req.prefilled == len(req.prompt)` does the engine commit the prompt to `self.prefix.remember(...)`, emit the first token (**TTFT**), and promote the request into `decodes`.

| Step Composition | Token Budget Usage | Prefix Cache & Token Output | KV Cache State |
| --- | --- | --- | --- |
| Intermediate prefill chunk | `count <= prefill_chunk_size`, `<= B - keep` | Skips emission (`req.prefilled < len(prompt)`) | Writes `[past : past + count]` |
| Final prefill chunk | Remaining prompt tail (`>= 1` token) | Calls `prefix.remember`; emits first token (**TTFT**) | Full prompt `[0 : len(prompt)]` cached |
| Mixed decode + prefill | `D` decode tokens + bounded prefill slices | Emits decode tokens + any completing prefill's first token | Appends `1` slot/decode + prefill chunk |

## Implementation in This Codebase

- `llm_inference_workshop/config.py`: `EngineConfig` sets defaults `max_step_tokens=512` and `prefill_chunk_size=256`, validating `prefill_chunk_size >= 1` and `max_step_tokens >= max_batch_size`.
- `llm_inference_workshop/engine/runner.py`: `InferenceEngine._step` allocates decode tokens first, slices `req.tokens[req.prefilled:req.prefilled + count]`, executes `self.graph_decoder.decode(decodes)` first when `flash-graph` is enabled followed by eager `self._forward_tasks` on prefill chunks, and gates `GenerationEvent` emission on `req.prefilled == len(req.prompt)`.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine._step` shares the identical decode-first chunking loop, flushes `_PendingDecode` via `_discard_pending()` when prefill work exists, and passes `mask="causal"` when `seq_len > 1` in `_forward_hidden_async`.
- `llm_inference_workshop/models/_decoder.py`: `DecoderForCausalLM.forward_packed` packs unequal chunk lengths into `[1, sum(lengths), ...]` and slices `last_indices` before `compute_logits`; `forward_padded` right-pads unequal chunks to `width = max(lengths)`.
- `llm_inference_workshop/engine/attention/sdpa.py` and `llm_inference_workshop/engine/attention/flash.py`: Build `causal_lower_right(query_len, key_len)` whenever a chunk follows prior cached tokens (`1 < query_len < key_len`).

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3-paged.xml` (`prefill_chunk_size=256`, `scheduler=cache-aware`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
   ```
2. Keep the pipeline toggle on **Prefill** (`Prompt chunks`). Click **Scheduler** -> **Continuous batching** (`continuous`) or **Cache-aware batching** (`cache-aware`), and set **Input layout** -> **Packed tokens** (`packed`).
3. Paste a prompt longer than `256` tokens (up to `2,048` prompt tokens in the UI), click **Add prompt** and add a short second prompt, set **Max tokens per prompt** to `64`, and click **Run inference**.
4. Configure chunk sizes explicitly in XML for `llm-inference-workshop --config ...` or benchmark against full-context prefill (`configs/qwen3-graph-matched.xml` has `prefill_chunk_size=1024`, `max_step_tokens=1024`):
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <scheduler>continuous</scheduler>
       <input_layout>packed</input_layout>
       <attention>flash</attention>
       <prefill_chunk_size>256</prefill_chunk_size>
       <max_step_tokens>512</max_step_tokens>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-paged.xml \
     --prompt "Explain how token-budgeted chunked prefill limits decode tail latency across mixed batches." \
     --extra-prompt "Write a concise summary of KV cache reuse." \
     --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
5. Compare against a monolithic unchunked baseline:
   - **TTFT**: rises slightly on isolated long prompts because model weights are loaded once per chunk instead of once per prompt.
   - **TPOT & P99 ITL**: **P99 ITL** drops sharply for co-running decode requests because no single prefill chunk monopolizes the GPU beyond `prefill_chunk_size` tokens.
   - **Peak memory / Mean memory**: intermediate attention and MLP activation peaks fall proportionally with `prefill_chunk_size`.
   - **`reused_tokens`**: stays `0` on `Prefix reuse: No reuse`; when **Radix tree** or **Hash-based APC** matches `R` prefix tokens, `req.prefilled` initializes at `R` and chunking only runs over `len(prompt) - R` tokens.

## Constraints and Trade-offs

- **Token budget invariants (`llm_inference_workshop/config.py`)**: `EngineConfig.__post_init__` rejects `prefill_chunk_size < 1` or `max_step_tokens < max_batch_size` so every active decode request fits alongside at least one prefill token.
- **Matched-capacity serving validation (`llm_inference_workshop/serving_bench.py`)**: Passing `--match-capacity` to `bench.py --compare-serving` requires `max_sequence_tokens <= prefill_chunk_size <= max_step_tokens` (as in `configs/qwen3-graph-matched.xml`).
- **FlashAttention `causal_lower_right` requirement (`llm_inference_workshop/engine/attention/flash.py`)**: Multi-chunk or prefix-reused prefill (`1 < query_len < key_len`) raises `RuntimeError` if `torch.nn.attention.bias.causal_lower_right` is absent, whereas `sdpa_attention` falls back to an explicit boolean mask.
- **Chunk size trade-off**: Smaller `prefill_chunk_size` caps decode **P99 ITL** stalls and activation **Peak memory**, at the cost of extra per-chunk weight reads that increase single-request **TTFT**.

### References

- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024 ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310)).
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022 ([USENIX OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)).
