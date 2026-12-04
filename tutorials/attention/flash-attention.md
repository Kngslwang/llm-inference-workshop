# FlashAttention

## Overview

**FlashAttention** (`attention="flash"`) locks PyTorch's `scaled_dot_product_attention` dispatcher to `SDPBackend.FLASH_ATTENTION` on CUDA, guaranteeing hardware-fused SRAM-tiled execution for both variable-length prefill and eager single-token decode without falling back to the unfused Math kernel.

Unlike `flash-graph`, `flash` runs **eagerly** through the standard `InferenceEngine` and `DecoderForCausalLM` paths—so it remains compatible with **packed** or **padded** unmasked batches, **prefix reuse** (`apc` / `radix`), **paged KV** allocation, **INT8** weight/KV compression, and multi-GPU (`tensor`, `pipeline`, `expert`) parallelism, trading CUDA graph decode replay for broad feature composability.

## How It Works

`flash_attention` obeys the `AttentionKernel` signature (`[B, H, T_q, D]` post-RoPE tensors, owning `cache.update`) after validating same-device CUDA tensors, matching FP16 or BF16 dtype, heads and sequence dimensions, and an unpadded request.

```text
query [B, H_q, T_q, D], key [B, H_kv, T_q, D], value [B, H_kv, T_q, D]  (CUDA, attention_mask=None)
   │
   ▼  cache.update(key, value, layer_idx) ──► K, V [B, H_kv, T_k, D]
   │
   ├── T_q == 1                 ──► bias=None, is_causal=False               [Eager decode]
   ├── T_q == T_k               ──► bias=None, is_causal=True                [Cold prefill]
   └── 1 < T_q < T_k            ──► bias=causal_lower_right(T_q, T_k)        [Chunked / prefix prefill]
   │
   ▼  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        scaled_dot_product_attention(query, key, value, attn_mask=bias,
                                     is_causal=(T_q == T_k), enable_gqa=(H_q != H_kv))
```

- **Native GQA without duplication**: `enable_gqa = (query.size(1) != key.size(1))` lets FlashAttention index `[B, H_kv, T_k, D]` keys and values directly without `repeat_interleave` copies.
- **Mask-free batching**: Because `flash_attention` rejects 2-D `attention_mask` tensors, `DecoderForCausalLM.forward_packed` packs batched sequences into `[1, H, sum(T_i), D]` and splits each request unpadded inside `attend`, while `forward_padded` slices valid tokens `[row, :, :length]` per request—always passing `attention_mask=None`.
- **Flexible cache backing**: Depending on `kv_cache` and `kv_cache_quantization`, `cache.update(...)` reads/writes `ContiguousKVCache`, dequantizes `QuantizedKVCache`, or gathers `PagedKVCache` pages via `torch.cat`.

| Capability | `sdpa` | `flash` | `flash-graph` |
| --- | --- | --- | --- |
| Backend dispatch | PyTorch heuristic (CUDA/MPS/CPU) | Locked `SDPBackend.FLASH_ATTENTION` (CUDA) | Prefill `flash`, decode `flash_attn_with_kvcache` |
| 2-D `attention_mask` | Supported (`safe_mask`) | Rejected (`ValueError`) | Rejected (`ValueError`) |
| Prefix reuse & INT8 | Supported | Supported | Rejected (`prefix=none`, uncompressed only) |
| Paged KV allocation | Supported (`PagedKVCache.update`) | Supported (`PagedKVCache.update`) | Rejected (`contiguous` only) |
| Multi-GPU parallelism | `tensor`, `pipeline`, `expert` | `tensor`, `pipeline`, `expert` | Rejected (`single-gpu` only) |
| Decode execution | Eager Python loop | Eager Python loop | Static CUDA graph replay |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/flash.py`: Validates Q/K/V and masks before calling `cache.update(...)`, building `causal_lower_right(query_len, key_len)` when `1 < query_len < key_len`, and running `scaled_dot_product_attention` inside `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`.
- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.FLASH` to `flash_attention`; `InferenceEngine.validate` enforces `device_type == "cuda"` and disallows `flash` with `parallelism="context"`.
- `llm_inference_workshop/models/_decoder.py`: `forward_packed` and `forward_padded` invoke `attention_kernel` per unpadded request slice with `attention_mask=None`.

## Try It in the Workshop

1. On a CUDA GPU, launch the Web Playground with `configs/qwen3.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Click **Add prompt** for a 2-prompt batch, set **Input layout** -> **Packed tokens** (`packed`), and run twice with **Attention backend** on **Standard** (`standard`) as your baseline.
3. Click **Attention backend** -> **CUDA FlashAttention** (`flash`), optionally enable **Prefix reuse** (`Radix tree`) or **KV compression** (`INT8 KV cache`), and run again.
4. XML configuration combining `flash` with `packed` inputs and `radix` prefix reuse, plus `bench.py` serving comparison against `standard`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <prefix>radix</prefix>
       <attention>flash</attention>
       <qkv_projection>packed</qkv_projection>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml \
     --selection 'flash:attention=flash,input_layout=packed' \
     --prompt "The capital of France is" \
     --extra-prompt "Explain why packed unmasked batches unlock FlashAttention across variable prompt lengths." \
     --output-tokens 64 --warmup 3 --runs 10 --detailed
   ```
5. Compare against the **Standard** baseline in **Compare runs**:
   - **TTFT**: drops sharply on longer prompts because SRAM tiling eliminates `[B, H_q, T_q, T_k]` HBM score writes.
   - **TPOT & P99 ITL**: faster than `standard` by avoiding GQA `repeat_interleave` copies, though higher than `flash-graph` due to eager per-layer Python dispatch.
   - **Peak memory / Mean memory**: noticeably lower **Peak memory** on long prompts without quadratic score buffers.
   - **`reused_tokens`**: tracks matched prefix tokens (`> 0` on repeated prefix runs when `apc` or `radix` is selected, unlike `flash-graph`).

## Constraints and Trade-offs

- **CUDA & mask-free invariants (`llm_inference_workshop/engine/runner.py`, `llm_inference_workshop/engine/attention/flash.py`)**: `InferenceEngine.validate` raises `ValueError("FlashAttention requires a CUDA device")` on `mps`, `mlx`, or `cpu` (`CUDA only` in the UI), and `flash_attention` raises `ValueError("FlashAttention requires CUDA and unpadded packed requests")` if `attention_mask is not None`.
- Pass matching FP16 or BF16 Q/K/V tensors and a head dimension up to 256. The backend rejects sliding windows, logit softcapping and speculative tree masks before mutating KV. CUDA FakeTensor checks cover validation and dispatch. [CUDA parity tests](https://github.com/Kngslwang/llm-inference-workshop/blob/main/tests/test_cuda_optimization_and_parity.py)
- **Chunked/prefix prefill dependency**: Multi-token continuation (`1 < query_len < key_len`) raises `RuntimeError` if `torch.nn.attention.bias.causal_lower_right` is absent.
- **Eager decode launch ceiling**: Although `flash` eliminates quadratic attention memory and speeds up prefill, single-token decode still pays Python launch latency until switched to `flash-graph`.

### References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)).
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
