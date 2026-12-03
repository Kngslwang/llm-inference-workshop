# Greedy Decoding

## Overview

Once a request finishes prefill (`req.prefilled == len(req.prompt)`), generation shifts into the autoregressive **decode** phase. On every step, the engine feeds `T_q = 1` previously generated token per active request through the decoder stack, appends one new key/value vector per layer to each request's KV cache, projects `[B_d, 1, hidden_size]` through `lm_head`, and picks the top vocabulary ID deterministically via `argmax(-1)`.

Because each decode step performs matrix-vector work on only `1` token per sequence while reading every model weight and all `past_length` cached keys and values from memory, decode is **memory-bandwidth-bound** and sensitive to host Python dispatch latency—directly governing **TPOT** (time per output token) and **P99 ITL** (inter-token latency).

## How It Works

In `InferenceEngine._step()` (when `graph_decoder is None`) and `MLXInferenceEngine._step()`:

1. **Batch formation**: Active requests with `req.prefilled == len(req.prompt)` enter `decodes` (`B_d` requests), consuming `1` token each from `max_step_tokens` via `req.output[-1]` (`torch.long`).
2. **Forward dispatch (`T_q = 1`)**:
   - **Single dense request**: Calls `model(tokens[None], past_key_values=req.cache, use_cache=True, logits_to_keep=1)`, restricting `lm_head` to that single token.
   - **Batched `dense` (`forward_padded`)**: When `width == 1` and `min(lengths) == 1`, stacks tokens into `[B_d, 1]` with per-request `positions` (`[B_d, 1]`), sharing linear projections across the batch while running `attend_decode` per sequence cache.
   - **Batched `packed` (`forward_packed`)**: When `all_ones` is True, flattens tokens into `[1, B_d]` with 1-D `position_ids` (`[B_d]`), splits QKV heads into `1`-token slices per cache (`split_size=1`), and supports mixed decode + prefill batches without padding.
3. **Selection & stop check**: `result.logits[:, 0].argmax(-1)` outputs `[B_d]` token IDs (broadcast from rank `0` via `dist.broadcast` when distributed). Each token checks `self.stop_ids` and `req.limit`, emitting a `GenerationEvent` and freeing finished caches via `cancel(req.id)`.

```text
req.output[-1] (B_d × 1 tokens)
   │
   ▼  Embed + N × [RMSNorm ─► QKV ─► RoPE ─► Attention(T_q=1, T_k=past+1) ─► o_proj ─► MLP]
hidden [B_d, 1, hidden_size]
   │
   ▼  Final RMSNorm ─► lm_head ─► logits [B_d, 1, vocab_size] ─► argmax(-1)
next_token [B_d] ──► in stop_ids or len(output) == limit ? ──► Yes: cancel(req.id) / No: next step
```

| Decode Path | Input Shape | Scheduling & Overlap Model | Target Devices |
| --- | --- | --- | --- |
| `InferenceEngine` (`dense` / `packed`) | `[B_d, 1]` or `[1, B_d]` | Synchronous Python step; mixes with chunked prefills | CUDA eager, MPS, CPU |
| `MLXInferenceEngine` (`_PendingDecode`) | `[1, B_d]` | Speculative 1-step `mx.async_eval` overlapped with host emit | Apple Silicon MLX |
| `greedy_tokens` / `greedy_batch` | `[1, 1]` or `[B, 1]` | Direct single-batch helper loop (no admission queue) | `bench.py`, `tune.py` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/runner.py`: `InferenceEngine._step` builds `decode_tokens`, runs `_forward_tasks` (`result.logits[:, 0].argmax(-1)`), broadcasts `chosen` when `self.distributed` is True, appends `req.output`, and yields `GenerationEvent`.
- `llm_inference_workshop/models/_decoder.py`: `DecoderForCausalLM.forward_padded` (`width == 1` fast decode path), `forward_packed` (`all_ones` path), and `forward(..., logits_to_keep=1)` minimize logits work.
- `llm_inference_workshop/engine/decoding/greedy.py`: Implements `greedy_tokens`, `greedy_batch`, `validate_token_budget`, and `load_model` for standalone layer benchmarking in `bench.py` and `tune.py`.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine._step` queues the next decode step asynchronously (`_forward_decode_async` + `mx.async_eval`) into `_PendingDecode` when `waiting` is empty and all active requests are decoding with budget remaining; `_discard_pending` evaluates and truncates KV (`truncate(base_len)`) on arrival or completion.

## Try It in the Workshop

1. Launch the Web Playground on Apple Silicon, CPU, or eager CUDA:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
   # Or on MLX / CPU / CUDA:
   # python -m llm_inference_workshop.web --config configs/qwen3-mlx.xml
   # python -m llm_inference_workshop.web --config configs/qwen3-cpu.xml
   # python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Click the **Decode** (`One token per sequence`) view toggle inside **Model execution** (`Process one new token per active sequence.`).
3. Run a prompt with **Max tokens per prompt** set to `64` twice (warm baseline), then toggle **QKV projection** (`Packed QKV`) or **SwiGLU MLP** (`Packed gate + up`) and compare in **Compare runs**.
4. Example greedy MLX XML preset (`configs/qwen3-mlx.xml`) and `bench.py` layer comparison:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>mlx</device>
       <attention>sdpa</attention>
       <qkv_projection>packed</qkv_projection>
       <mlp>packed</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --config configs/qwen3-mlx.xml \
     --prompt "Explain why single-token decode is memory-bandwidth bound." \
     --output-tokens 64 --detailed
   ```
5. What to observe relative to unfused `separate` layers (or `flash-graph` on CUDA):
   - **TTFT**: unchanged by decode-only pipelining (`mx.async_eval` starts only after prefill emits the first token).
   - **TPOT & P99 ITL**: packing `qkv_projection` and `mlp` trims eager **TPOT**; on MLX, `mx.async_eval` further lowers **TPOT** by overlapping Python tokenization/streaming with GPU compute, whereas eager CUDA remains bounded by per-layer launch latency until switched to `flash-graph`.
   - **Peak memory / Mean memory**: stays minimal without preallocated graph arenas.
   - **`reused_tokens`**: `0` unless **Prefix reuse** (`apc` / `radix`) matches an earlier prompt.

## Constraints and Trade-offs

- **Greedy-only decoding (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/mlx_backend.py`)**: `InferenceEngine.validate` raises `ValueError("the runner supports normal greedy decoding")` if `options.decoding != "normal"`, and `validate_mlx_options` enforces the same rule; although `DecodingStrategy` in `llm_inference_workshop/engine/decoding/__init__.py` lists `eagle`, `medusa`, `dflash`, and `tree-speculation`, only `normal` greedy decode is wired up.
- **Stop-token semantics**: `self.stop_ids` merges `model.config.eos_token_id` and `tokenizer.eos_token_id`. Stopping sets `GenerationEvent.token_id = None` and `finished = True` unless `ignore_eos=True` (used by `bench.py` for fixed-length timing).
- **MLX async rollback cost (`llm_inference_workshop/engine/mlx_backend.py`)**: When a request completes or a new prompt arrives in `waiting`, `_discard_pending()` evaluates `pending.chosen` and rolls back the speculative KV slot via `req.cache.truncate(base_len)`.
- **Python dispatch ceiling on CUDA**: On fast CUDA GPUs running small models like `Qwen/Qwen3-0.6B`, eager Python dispatch overhead across layers caps **TPOT** until switched to `flash-graph` (`CUDA Graph Decoding`).

### References

- Pope et al., *Efficiently Scaling Transformer Inference*, MLSys 2023 ([arXiv:2211.05102](https://arxiv.org/abs/2211.05102)).
- Apple MLX `mx.async_eval` and lazy computation graph execution ([MLX Documentation](https://ml-explore.github.io/mlx/)).
