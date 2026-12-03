# CUDA Graph Decoding

## Overview

During small-batch `T_q = 1` greedy decoding on CUDA, every transformer layer launches several short GPU kernels (`RMSNorm`, QKV linear, `RoPE`, attention, `o_proj`, residual add, SwiGLU MLP). On compact models like `Qwen/Qwen3-0.6B`, host Python dispatch and CUDA launch latency exceed GPU math duration—bottlenecking **TPOT** and introducing **P99 ITL** jitter.

**CUDA Graph Decoding** (`attention="flash-graph"`) records the entire decode batch forward pass into a static `torch.cuda.CUDAGraph` once per encountered batch size `B` and replays all kernels in one submission. To keep tensor addresses and shapes immutable while cached sequences grow, `GraphDecoder` manages a preallocated KV arena (`storage`) indexed dynamically on GPU via `flash_attn_with_kvcache` and pinned host metadata.

## How It Works

When `attention="flash-graph"`, `InferenceEngine` separates prefill and decode: **prefill runs eagerly** with `flash_attention` into each request's assigned `DecodeSlot` row, while **decode replays a captured CUDA graph** via `GraphDecoder.decode(decodes)`:

```text
Host pinned host_metadata [3, B] = [last_token_ids, cache_seqlens, slot_rows]
   │  copy_(non_blocking=True)
   ▼
Device metadata [3, B] (fixed GPU address)
   │
   ▼  graph.replay()  ──► Captured CUDA graph for batch size B:
   │    embed_tokens(tokens[None]) ─► L × [RMSNorm ─► QKV ─► RoPE
   │      ─► flash_attn_with_kvcache(storage[:, L], cache_seqlens=lengths, cache_batch_idx=rows)
   │      ─► o_proj ─► MLP] ─► final RMSNorm ─► (if scope="greedy": lm_head ─► argmax)
   ▼
DecodeSlot.advance() increments lengths[layer] += 1 across all active requests
```

1. **Preallocated KV arena**: `GraphDecoder.reserve(length)` allocates a 6-D GPU tensor `storage` of shape `[2, num_hidden_layers, slots, capacity, num_kv_heads, head_dim]` (`slots = max_batch_size`) and hands each request a `DecodeSlot(decoder, row)` pointing to one persistent row.
2. **Stream warmup without corrupting KV**: On the first decode call for batch size `B`, `DecodeGraph.run` writes `(last_token, seq_len, row)` into pinned `host_metadata` (`[3, B]`, `int32`), copies asynchronously to `self.metadata`, executes **two warmup passes** on `self.capture_stream` at the current uncommitted `cache_seqlens` (writing into the same next slot so existing prefix KV stays untouched), and records `torch.cuda.CUDAGraph`.
3. **Replay & advance**: Subsequent batch-`B` steps update `self.metadata`, call `self.graph.replay()`, run `select_tokens` eagerly if `graph_scope="decoder"`, and call `request.cache.advance()` after replay.

| Graph Structure | Shape / Type | Lifetime & Purpose |
| --- | --- | --- |
| `GraphDecoder.storage` | `[2, L, slots, capacity, H_kv, D]` (`fp16` / `bf16`) | Fixed-address KV arena shared by eager prefill & graph decode |
| `DecodeGraph.host_metadata` | `[3, B]` (`int32`, pinned host memory) | Stages `(token_id, seq_len, row)` without blocking CPU |
| `DecodeGraph.metadata` | `[3, B]` (`int32`, GPU) | Static addresses read inside the captured CUDA graph |
| `GraphDecoder.graphs[B]` | Dict of `DecodeGraph` keyed by `batch` | One captured `torch.cuda.CUDAGraph` per active batch size `B` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/decoding/cuda_graph.py`: Defines `load_flash_kv()` (`flash_attn.flash_attn_with_kvcache`), `DecodeSlot` (`update` for eager prefill writes, `advance` post-replay), `DecodeGraph` (`attend`, `forward`, `forward_greedy`, `select_tokens`, 2-pass `capture_stream` warmup and capture), and `GraphDecoder` (`reserve`, `decode`, `close`).
- `llm_inference_workshop/engine/runner.py`: Instantiates `self.graph_decoder = GraphDecoder(..., scope=options.graph_scope)` when `attention == AttentionBackend.FLASH_GRAPH`, reserves `DecodeSlot` caches during admission, replays `self.graph_decoder.decode(decodes)` in `_step`, and concatenates eager `_forward_tasks` results when co-running `prefills` exist.
- `llm_inference_workshop/config.py` and `llm_inference_workshop/engine/decoding/__init__.py`: Define `GraphScope.DECODER` and `GraphScope.GREEDY`, selecting whether `lm_head` and `argmax(-1)` execute inside the captured graph.

## Try It in the Workshop

1. On a CUDA GPU with FlashAttention 2 installed, launch the Web Playground with `configs/qwen3.xml` or `configs/qwen3-graph.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Switch the view toggle to **Decode** (`One token per sequence`). Add two prompts via **Add prompt**, set **Max tokens per prompt** to `64`, and run twice to establish a warm eager **Standard** baseline.
3. Click **Attention backend** -> **FlashAttention + CUDA graphs** (`flash-graph`), run once to warm up and capture the batch-`2` graph, and run again (noting `CUDA graphs capture and replay the decode batch.` in the **Decode** note).
4. Minimal CUDA graph XML preset (`configs/qwen3-graph.xml`) and `bench.py` comparison against eager `flash`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <qkv_projection>packed</qkv_projection>
       <rope>cached</rope>
       <attention>flash-graph</attention>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph.xml \
     --selection 'eager-flash:attention=flash' \
     --prompt "Explain how CUDA graphs eliminate decode launch overhead." \
     --extra-prompt "Compare static graph replay with eager PyTorch execution." \
     --output-tokens 64 --warmup 3 --runs 10 --detailed
   ```
5. Observe in **Compare runs** relative to eager `standard` or `flash`:
   - **TTFT**: nearly unchanged compared to eager `flash` because prefill still executes eagerly via `flash_attention`.
   - **TPOT & P99 ITL**: drop dramatically (often 3–5× lower **TPOT** on `Qwen/Qwen3-0.6B`, and even further with `configs/qwen3-graph-optimized.xml`) once Python launch overhead is eliminated.
   - **Peak memory / Mean memory**: baseline allocation increases because `GraphDecoder.storage` preallocates all `max_batch_size` slots upfront plus per-batch graph private pools.
   - **`reused_tokens`**: always `0` because `flash-graph` enforces `prefix=none`.

## Constraints and Trade-offs

- **Exclusive single-GPU policy (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/web/static/app.js`)**: `InferenceEngine.validate` restricts `flash-graph` to `device_type == "cuda"`, `parallelism == "single-gpu"`, `world == 1`, zero sharded layers, `kv_cache="contiguous"`, `prefix="none"`, and uncompressed weights and KV. In the UI, selecting `FlashAttention + CUDA graphs` locks those fields; changing any of them downgrades `attention` to `flash`.
- **Dense FP16/BF16 checkpoints only (`llm_inference_workshop/engine/decoding/cuda_graph.py`)**: `GraphDecoder.__init__` rejects `qwen3_moe` and requires `torch.float16` or `torch.bfloat16` weights.
- **Arena growth invalidates captured graphs (`GraphDecoder.reserve`)**: When `max_sequence_tokens` is `None`, `reserve(length)` grows capacity in powers of two up to `max_position_embeddings` and calls `self.graphs.clear()` on reallocation; setting `max_sequence_tokens` in XML (as in `configs/qwen3-graph-matched.xml`) prevents mid-run re-capture.
- **Standalone `bench.py` guard (`llm_inference_workshop/config.py`)**: `EngineConfig.require_layer_runtime()` rejects `flash-graph` in standalone `bench.py --config`; use `python bench.py --compare-serving` or `llm-inference-workshop`.

### References

- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (`flash_attn_with_kvcache`), ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
- FlashAttention repository and `flash_attn_with_kvcache` API ([Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)).
