# Decoder Forward

## Overview

**Decoder Forward** (`graph_scope="decoder"`) is the default CUDA graph capture scope for **FlashAttention + CUDA graphs** (`attention="flash-graph"`). In this mode, `DecodeGraph` captures the entire transformer body—token embedding lookup, rotary position angles, all `num_hidden_layers` decoder layers (`RMSNorm`, QKV projection, RoPE, `flash_attn_with_kvcache`, `o_proj`, SwiGLU MLP), and the final `RMSNorm`—while keeping the `lm_head` projection and `argmax(-1)` **eager outside the graph**.

Stopping the capture boundary at `last_hidden_state` avoids pinning vocabulary-sized logits allocations (`[B, vocab_size]`) inside each CUDA graph's private memory pool, while still eliminating host launch overhead across all repeated transformer layers during `T_q = 1` decode.

## How It Works

When `GraphDecoder.decode(decodes)` invokes `DecodeGraph.run(requests)` with `self.decoder.scope == GraphScope.DECODER`:

```text
Host pinned host_metadata [3, B] ──(async H2D copy)──► Device metadata [3, B] (tokens, positions, rows)
                                                            │
   ┌────────────────────────────────────────────────────────┴──────────────────────────────────┐
   │ Captured CUDA Graph (DecodeGraph.forward):                                                │
   │   embed_tokens(tokens[None]) ─► rotary_emb ─► L × [RMSNorm ─► QKV ─► RoPE                 │
   │     ─► flash_attn_with_kvcache ─► o_proj ─► MLP] ─► final RMSNorm ─► self.output          │
   └────────────────────────────────────────────────────────┬──────────────────────────────────┘
                                                            ▼  hidden [B, hidden_size]
   Eager post-graph (DecodeGraph.select_tokens):
     compute_logits(self.output) [B, vocab_size] ─► .argmax(-1) ─► next_token [B] (int64)
```

1. **Metadata transfer**: `DecodeGraph.run` writes `(request.output[-1], seq_len, row)` into pinned `host_metadata` (`[3, B]`, `int32`) and issues `self.metadata.copy_(host, non_blocking=True)` into static device memory.
2. **Capture & replay of `DecodeGraph.forward`**: On the first decode call for batch size `B`, `DecodeGraph` executes `self.forward()` twice on `capture_stream` at the current uncommitted slot position, then records `self.output = self.forward()` inside `torch.cuda.graph(graph, stream=stream)`. Every subsequent batch-`B` step calls `self.graph.replay()`, refreshing `self.output` (`[B, hidden_size]`) in one submission.
3. **Eager token selection**: With `capture_greedy == False`, `DecodeGraph.run` calls `self.select_tokens(self.output)` eagerly right after `replay()`, running `lm_head` and `argmax(-1)` on the default stream before `DecodeSlot.advance()`.

| Aspect | `graph_scope="decoder"` | `graph_scope="greedy"` |
| --- | --- | --- |
| Captured callable | `DecodeGraph.forward()` | `DecodeGraph.forward_greedy()` |
| Captured operations | `embed_tokens` through final `RMSNorm` (`DecoderModel`) | Adds `compute_logits` (`lm_head`) + `argmax(-1)` |
| Post-replay eager kernels | `2` (`lm_head` GEMM + `argmax`) | `0` (returns `self.output` `[B]` directly) |
| Graph memory pool output | `[B, hidden_size]` (`fp16` / `bf16`) | `[B, vocab_size]` logits intermediate + `[B]` (`int64`) |

## Implementation in This Codebase

- `llm_inference_workshop/engine/decoding/__init__.py`: Defines `GraphScope.DECODER = "decoder"` and `GraphScope.GREEDY = "greedy"`.
- `llm_inference_workshop/config.py`: Sets `EngineConfig.graph_scope` default to `GraphScope.DECODER`.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`: `DecodeGraph.forward` calls `self.decoder.model.model(..., attention_kernel=self.attend).last_hidden_state[0]`; `DecodeGraph.run` checks `capture_greedy = (self.decoder.scope is GraphScope.GREEDY)` and invokes `self.select_tokens(self.output)` eagerly after `self.graph.replay()` when `False`.
- `llm_inference_workshop/engine/runner.py`: Instantiates `GraphDecoder(..., scope=options.graph_scope)` when `attention == AttentionBackend.FLASH_GRAPH`.
- `llm_inference_workshop/web/static/app.js`: `syncGraphScope` unlocks **CUDA graph scope** (`Decoder forward` vs `Decoder + LM head + greedy selection`) only when `FlashAttention + CUDA graphs` is active (showing `Inactive` otherwise).

## Try It in the Workshop

1. On a CUDA GPU with FlashAttention 2 installed, launch the Web Playground with `configs/qwen3-graph.xml` or `configs/qwen3-graph-optimized.xml` (both default to `graph_scope="decoder"`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
2. Switch the pipeline toggle to **Decode** (`One token per sequence`) and verify **CUDA graph scope** displays **Decoder forward** (`decoder`).
3. Run a prompt with **Max tokens per prompt** set to `64` twice (recording the warm run after capture), then click **CUDA graph scope** -> **Decoder + LM head + greedy selection** (`greedy`), warm up once, and run again.
4. Explicit XML config and CLI / `bench.py` comparison between `decoder` and `greedy`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <qkv_projection>packed</qkv_projection>
       <rope>cached-fused</rope>
       <rms_norm>compiled</rms_norm>
       <residual_norm>fused</residual_norm>
       <mlp>packed</mlp>
       <attention>flash-graph</attention>
       <graph_scope>decoder</graph_scope>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3-graph-optimized.xml --graph-scope decoder \
     --prompt "The capital of France is" --out -

   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'greedy-scope:graph_scope=greedy' \
     --prompt "Compare decoder-only CUDA graph capture with full greedy-selection capture." \
     --output-tokens 64 --warmup 3 --runs 15 --detailed
   ```
5. Compare `decoder` against `greedy` in **Compare runs**:
   - **TTFT**: identical because prefill executes eagerly via `flash_attention` regardless of `graph_scope`.
   - **TPOT & P99 ITL**: already dramatically lower than eager `flash`, with only a small remaining gap vs `greedy` from the two eager post-replay launches (`lm_head` + `argmax`).
   - **Peak memory / Mean memory**: slightly lower than `greedy` per captured batch size because `[B, vocab_size]` logits are not retained in the graph's private memory pool.
   - **`reused_tokens`**: always `0` because `flash-graph` enforces `prefix=none`.

## Constraints and Trade-offs

- **Requires `attention="flash-graph"` (`llm_inference_workshop/web/static/app.js`, `llm_inference_workshop/engine/runner.py`)**: Leaving **Attention backend** on `standard`, `sdpa`, `flash`, or `paged` leaves `self.graph_decoder = None` (`Inactive` in the UI), so `graph_scope="decoder"` has no effect.
- **MLX inert default (`llm_inference_workshop/engine/mlx_backend.py`)**: `validate_mlx_options` permits `graph_scope="decoder"` only as a passive default and raises `ValueError("MLX supports decoder graph_scope only")` for `"greedy"`.
- **Memory vs. launch overhead**: Capturing only up to `last_hidden_state` avoids pinning a `[B, vocab_size]` logits tensor inside each batch size's CUDA graph pool, while keeping two eager launches (`lm_head` + `argmax`) per decode step.
- **Per-batch capture & invalidation**: `GraphDecoder` captures one `DecodeGraph` per encountered active batch size `B` and clears `self.graphs` whenever `reserve(length)` reallocates `storage`.

### References

- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
- FlashAttention repository (`flash_attn_with_kvcache`) ([Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)).
