# FlashAttention with CUDA Graphs

## Overview

**FlashAttention with CUDA Graphs** (`attention="flash-graph"`) is the workshop's fastest single-GPU CUDA attention backend. It combines **eager PyTorch FlashAttention** (`flash_attention`) for variable-length prefill with **static CUDA graph replay** over a persistent KV arena (`flash_attn_with_kvcache`) for `T_q = 1` decode—removing Python launch overhead across every transformer layer during token generation.

Because CUDA graphs require fixed tensor addresses and shapes across replays, `flash-graph` owns a preallocated KV arena (`GraphDecoder.storage`) managed via `DecodeSlot` handles rather than dynamic `ContiguousKVCache` or `PagedKVCache` instances, and enables the **CUDA graph scope** selector (`decoder` vs `greedy`).

## How It Works

`InferenceEngine` routes prefill and decode through two coordinated execution paths backed by the same 6-D KV arena (`storage` of shape `[2, L, slots, capacity, H_kv, D]`):

```text
Prefill (T_q >= 1): InferenceEngine._forward_tasks ─► flash_attention (SDPBackend.FLASH_ATTENTION)
                         └─► DecodeSlot.update copies K, V into storage[:, layer, row, past:end]

Decode  (T_q == 1): GraphDecoder.decode(decodes) ─► DecodeGraph.graph.replay()
                         └─► DecodeGraph.attend:
                               query/key/value [1, H, B, D] ─► batch_tokens ─► [B, 1, H, D]
                               flash_attn_with_kvcache(q, keys, values, k=k, v=v,
                                   cache_seqlens=lengths, cache_batch_idx=rows, causal=True)
                               output [B, 1, H_q, D] ─► transpose ─► [1, H_q, B, D]
```

1. **Arena layout & `DecodeSlot` bridge**: `GraphDecoder.storage` holds keys (`storage[0]`) and values (`storage[1]`) in `[L, slots, capacity, H_kv, D]` order (`slots = max_batch_size`), matching `flash_attn_with_kvcache`'s `[batch_arena, max_seqlen, num_kv_heads, head_dim]` format. During eager prefill, `DecodeSlot.update` transposes `[1, H_kv, T_q, D]` into `storage[:, layer_idx, row, start:end]`.
2. **Decode tensor adaptation**: `DecodeGraph.forward` invokes `self.decoder.model.model` with `tokens.unsqueeze(0)` (`[1, B]`), so `GroupedQueryAttention` passes post-RoPE `Q, K, V` to `DecodeGraph.attend` in `[1, H, B, D]`. `batch_tokens` transposes each tensor to `[B, 1, H, D]`, executes `flash_attn_with_kvcache` with dynamic `cache_seqlens` and `cache_batch_idx` (handling GQA natively), and transposes output back to `[1, H_q, B, D]`.
3. **Configurable capture boundary**: `graph_scope="decoder"` ends capture at final `RMSNorm` (`[B, hidden_size]`); `graph_scope="greedy"` captures `lm_head` and `argmax(-1)` inside the graph too.

| Execution Phase | Attention Kernel | KV Read / Write Path | Input Shape / Layout |
| --- | --- | --- | --- |
| Prefill (`T_q >= 1`) | `flash_attention` (`SDPBackend.FLASH_ATTENTION`) | `DecodeSlot.update` writes `[1, H_kv, T_q, D]` to `storage` | `dense` or `packed` (`attention_mask=None`) |
| Decode (`T_q == 1`) | `flash_attn_with_kvcache` (`flash_attn`) | In-place write at `cache_seqlens[rows]` inside CUDA graph | Fixed `[1, B]` via pinned `host_metadata` `[3, B]` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.FLASH_GRAPH` to `flash_attention` in `self.backends`, constructs `GraphDecoder(..., scope=options.graph_scope)`, reserves `DecodeSlot` handles via `self.graph_decoder.reserve(request.reservation)`, and executes `self.graph_decoder.decode(decodes)` during `_step`.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`: Defines `load_flash_kv()`, `DecodeSlot`, `DecodeGraph` (`attend`, `forward`, `forward_greedy`, `select_tokens`, 2-pass `capture_stream` warmup and capture), and `GraphDecoder`.
- `llm_inference_workshop/web/static/app.js`: `settingsChanged` forces `kv_cache="contiguous"`, `prefix="none"`, `weight_quantization="none"`, `kv_cache_quantization="none"`, and `parallelism="single-gpu"` when `FlashAttention + CUDA graphs` is chosen, and unlocks **CUDA graph scope**.

## Try It in the Workshop

1. On a CUDA GPU with FlashAttention 2 installed, launch the Web Playground with `configs/qwen3-graph.xml` (or omit `--config` to start with `configs/qwen3-graph-optimized.xml` defaults):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph.xml
   ```
2. Switch between **Prefill** (`FlashAttention runs eagerly during prefill.`) and **Decode** (`CUDA graphs capture and replay the decode batch.`) in the pipeline diagram.
3. Add two prompts via **Add prompt**, set **Max tokens per prompt** to `32`, and run twice (the first run captures the batch-`2` graph); then switch **Attention backend** to **CUDA FlashAttention** (`flash`) and run again.
4. Optimized CUDA graph XML preset (`configs/qwen3-graph-optimized.xml`) and `bench.py` comparison against eager `flash`:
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
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'eager-flash:attention=flash' \
     --prompt "The capital of France is" \
     --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
5. Compare against eager **CUDA FlashAttention** (`flash`) in **Compare runs**:
   - **TTFT**: nearly unchanged because both `flash` and `flash-graph` execute prefill eagerly with `flash_attention`.
   - **TPOT & P99 ITL**: drop dramatically under `flash-graph` (and drop further with `configs/qwen3-graph-optimized.xml` fusions), boosting **Output throughput**.
   - **Peak memory / Mean memory**: baseline memory increases because `GraphDecoder.storage` preallocates all `max_batch_size` slots upfront plus per-batch graph memory pools.
   - **`reused_tokens`**: always `0` because `flash-graph` enforces `prefix=none`.

## Constraints and Trade-offs

- **Exclusive single-GPU matrix (`llm_inference_workshop/engine/runner.py`)**: `InferenceEngine.validate` raises `ValueError` unless `flash-graph` uses `device_type == "cuda"`, `parallelism == "single-gpu"`, `world == 1`, zero sharded layers, `kv_cache="contiguous"`, `prefix="none"`, and uncompressed weights and KV. Changing any of those in the UI (`llm_inference_workshop/web/static/app.js`) downgrades `attention` to `flash`.
- **Dense FP16/BF16 & `flash_attn` package (`llm_inference_workshop/engine/decoding/cuda_graph.py`)**: Requires `flash_attn.flash_attn_with_kvcache` matching PyTorch/CUDA; `GraphDecoder` rejects `qwen3_moe` and non-FP16/BF16 weights (`Single CUDA device with FlashAttention 2` shown in UI if missing).
- **Preallocated arena vs. capacity growth**: `GraphDecoder.reserve` allocates `storage` across all `max_batch_size` slots upfront (`max_sequence_tokens` or power-of-2 growth up to `max_position_embeddings`), raising baseline **Peak memory** and clearing `self.graphs` whenever capacity expands.
- **No standalone `bench.py` layer mode (`llm_inference_workshop/config.py`)**: `EngineConfig.require_layer_runtime()` rejects `flash-graph`; benchmark via `bench.py --compare-serving` or `llm-inference-workshop`.

### References

- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (`flash_attn_with_kvcache`), ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
- FlashAttention project repository ([Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)).
