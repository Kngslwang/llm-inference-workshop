# Decoder with LM Head and Greedy Selection

## Overview

**Decoder with LM Head and Greedy Selection** (`graph_scope="greedy"`) expands CUDA graph capture under **FlashAttention + CUDA graphs** (`attention="flash-graph"`) all the way through next-token selection. Instead of stopping at the decoder's `last_hidden_state` and executing `lm_head` + `argmax(-1)` eagerly in Python, `graph_scope="greedy"` captures `DecodeGraph.forward_greedy` end-to-end—so a single `self.graph.replay()` reads `[B]` input token IDs and writes `[B]` chosen token IDs directly into `self.output`.

Once transformer-block CUDA graph replay shrinks decode time down to a few milliseconds on compact models like `Qwen/Qwen3-0.6B`, folding `lm_head` and `argmax` into the same captured graph removes the final Python-to-CUDA launch gap on every generated token.

## How It Works

When `GraphDecoder.decode(decodes)` calls `DecodeGraph.run(requests)` with `self.decoder.scope == GraphScope.GREEDY`:

```text
Host pinned host_metadata [3, B] ──(async H2D copy)──► Device metadata [3, B] (tokens, positions, rows)
                                                            │
   ┌────────────────────────────────────────────────────────┴──────────────────────────────────┐
   │ Captured CUDA Graph (DecodeGraph.forward_greedy):                                         │
   │   DecodeGraph.forward() ─► hidden [B, hidden_size]                                        │
   │   ─► select_tokens(hidden): compute_logits(hidden) [B, vocab_size] ─► .argmax(-1)         │
   │   ─► self.output [B] (int64 token IDs)                                                    │
   └────────────────────────────────────────────────────────┬──────────────────────────────────┘
                                                            ▼
   DecodeGraph.run returns self.output directly (0 eager GPU kernel launches post-replay)
```

1. **Stream warmup & capture**: Because `capture_greedy` is `True`, `DecodeGraph.run` executes `self.forward_greedy()` twice on `self.capture_stream` without advancing `DecodeSlot` lengths, then captures `self.output = self.forward_greedy()` into `torch.cuda.CUDAGraph`.
2. **Zero-launch post-replay return**: On subsequent decode steps of batch size `B`, `self.graph.replay()` refreshes `self.output` (`[B]`, `int64`) in one submission and `DecodeGraph.run` returns `self.output` immediately to `InferenceEngine._step`, which calls `request.cache.advance()` and reads `chosen.tolist()`.

| Property | `graph_scope="decoder"` | `graph_scope="greedy"` |
| --- | --- | --- |
| Captured entry point | `DecodeGraph.forward` | `DecodeGraph.forward_greedy` |
| Eager GPU launches post-replay | `2` (`compute_logits` + `argmax`) | `0` (`self.output` returned directly) |
| Graph memory pool footprint | Decoder activations (`[B, hidden_size]`) | Decoder activations + `[B, vocab_size]` logits buffer |
| Best suited for | Decoupled sampling or tighter VRAM budgets | Lowest **TPOT** & **P99 ITL** for greedy single-GPU decode |

## Implementation in This Codebase

- `llm_inference_workshop/engine/decoding/__init__.py`: Defines `GraphScope.GREEDY = "greedy"`.
- `llm_inference_workshop/config.py`: `EngineConfig.__post_init__` enforces `if scope is GraphScope.GREEDY and self.attention != AttentionBackend.FLASH_GRAPH: raise ValueError("graph_scope=greedy requires attention=flash-graph")`.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`: `DecodeGraph.select_tokens` computes `self.decoder.model.compute_logits(hidden).argmax(-1)`, `DecodeGraph.forward_greedy` composes `select_tokens(self.forward())`, and `DecodeGraph.run` skips eager `select_tokens` after `replay()` when `capture_greedy` is `True`.
- `llm_inference_workshop/cli.py` and `llm_inference_workshop/web/__main__.py`: Both accept `--graph-scope greedy` on launch without editing XML files.
- `llm_inference_workshop/web/static/app.js`: Displays `greedy` as **Decoder + LM head + greedy selection** under **CUDA graph scope**, enabling selection only when **Attention backend** is **FlashAttention + CUDA graphs**.

## Try It in the Workshop

1. On a CUDA GPU with FlashAttention 2 installed, launch the Web Playground with `configs/qwen3-graph-optimized.xml` and `--graph-scope greedy`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml --graph-scope greedy
   ```
2. Switch the pipeline view to **Decode** (`One token per sequence`), confirm **CUDA graph scope** shows **Decoder + LM head + greedy selection**, and run a prompt with **Max tokens per prompt** set to `64` twice (recording the warm second run).
3. Click **CUDA graph scope** -> **Decoder forward** (`decoder`), warm up once, and run again to compare both capture scopes in **Compare runs**.
4. XML config with `graph_scope=greedy` and `bench.py` / CLI commands:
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
       <graph_scope>greedy</graph_scope>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3-graph-optimized.xml --graph-scope greedy \
     --prompt "The capital of France is" --out -

   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'greedy-scope:graph_scope=greedy' \
     --prompt "Explain why folding lm_head and argmax into a CUDA graph lowers decode TPOT." \
     --output-tokens 64 --warmup 5 --runs 20 --detailed
   ```
5. Compare against the `decoder` scope baseline in **Compare runs**:
   - **TTFT**: identical because prefill executes eagerly with `flash_attention` under both scopes.
   - **TPOT & P99 ITL**: drops slightly further (tightening **P99 ITL** tail latency on small batches) by removing the final two eager launches (`lm_head` and `argmax`).
   - **Peak memory / Mean memory**: marginally higher per captured batch size because the `[B, vocab_size]` logits buffer stays allocated inside each graph's private memory pool.
   - **`reused_tokens`**: always `0` because `flash-graph` enforces `prefix=none`.

## Constraints and Trade-offs

- **Strict `flash-graph` dependency (`llm_inference_workshop/config.py`, `llm_inference_workshop/web/static/app.js`)**: `EngineConfig.__post_init__` raises `ValueError("graph_scope=greedy requires attention=flash-graph")` whenever `greedy` is paired with any other attention backend. In the Playground UI, switching away from `FlashAttention + CUDA graphs` disables **CUDA graph scope** and resets it to `decoder`.
- **Single-GPU, dense FP16/BF16, uncompressed only**: Inherits every `flash-graph` constraint (`single-gpu`, zero sharded layers, `contiguous` KV, `prefix="none"`, uncompressed weights/KV, dense decoder only, FP16/BF16 weights) and is rejected on Apple MLX (`ValueError("MLX supports decoder graph_scope only")` in `llm_inference_workshop/engine/mlx_backend.py`).
- **Deterministic greedy lock-in**: Baking `.argmax(-1)` inside `torch.cuda.CUDAGraph` commits the captured decode pass strictly to greedy selection (`options.decoding == "normal"`); stochastic sampling or logits processors require staying on `graph_scope="decoder"` or adding GPU sampling ops inside the graph.
- **Per-batch logits pool retention**: Each captured batch size `B` keeps a separate `torch.cuda.CUDAGraph` whose private memory pool pins `[B, vocab_size]` logits storage across replays, slightly increasing **Peak memory** when serving many distinct batch sizes.

### References

- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
- Pope et al., *Efficiently Scaling Transformer Inference*, MLSys 2023 ([arXiv:2211.05102](https://arxiv.org/abs/2211.05102)).
