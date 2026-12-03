# PyTorch SDPA Attention

## Overview

**PyTorch SDPA Attention** (`attention="sdpa"`) dispatches causal self-attention through `torch.nn.functional.scaled_dot_product_attention` on CUDA, Apple Metal (MPS), and CPU—and through `mx.fast.scaled_dot_product_attention` on Apple Silicon MLX. Unlike `standard_attention`, it uses native grouped-query broadcasting (`enable_gqa=True`) without duplicating `K, V` heads and lets the framework select an optimized hardware kernel automatically.

Because `sdpa` works on every supported device alongside both unpadded and 2-D masked batches, it serves as the portable fast default in `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, and `configs/qwen3-cpu.xml`, as well as a dependency-free speedup over `standard` on CUDA.

## How It Works

`sdpa_attention` obeys the `AttentionKernel` contract (`[B, H, T_q, D]` inputs, owning `cache.update`) and routes execution across four mask paths based on `attention_mask`, `query_len = query.size(-2)`, and `key_len = past_length + key.size(-2)`:

```text
cache.update(key, value, layer_idx) ──► K, V [B, H_kv, key_len, D]
   │
   ├── attention_mask is None:
   │     ├─ query_len == 1        ─► SDPA(..., is_causal=False, enable_gqa)         [Decode]
   │     ├─ query_len == key_len  ─► SDPA(..., is_causal=True,  enable_gqa)         [Cold prefill]
   │     └─ 1 < query_len < key_len:
   │           ├─ try causal_lower_right(query_len, key_len)                        [Chunk / prefix]
   │           └─ except (RuntimeError, NotImplementedError, TypeError): bool mask
   │
   └── attention_mask is not None:
         └─ safe_mask = allowed | ~has_allowed ─► SDPA(attn_mask=safe_mask) ─► masked_fill(~has_allowed, 0)
```

- **Native GQA without KV copies**: Passing `enable_gqa=(query.size(1) != key.size(1))` lets CUDA, MPS, or CPU kernels broadcast `H_kv` heads directly across `H_q // H_kv` query heads.
- **Left-padding safety**: When `attention_mask` leaves an entire row masked (`~has_allowed`), `safe_mask = allowed | ~has_allowed` keeps `softmax` finite, and `output.masked_fill(~has_allowed, 0)` restores exact zeros.
- **Native MLX execution**: `MLXInferenceEngine._forward_hidden_async` invokes `mx.fast.scaled_dot_product_attention(q_i, k_all, v_all, scale=scale, mask=("causal" if seq_len > 1 else None))` directly on Metal `[B, H_kv, T_k, D]` arrays.

| Platform | Underlying Kernel | GQA & Chunked Prefill Support | Workshop Preset |
| --- | --- | --- | --- |
| CUDA (PyTorch) | Auto-selected SDPA (Flash / MemEfficient / Math) | `enable_gqa`, `is_causal`, `causal_lower_right` | Switch `attention` to `sdpa` on `configs/qwen3.xml` |
| Apple MPS (PyTorch) | Metal SDPA (`F.scaled_dot_product_attention`) | `enable_gqa`; boolean fallback if `causal_lower_right` fails | `configs/qwen3-mps.xml` |
| Apple MLX | `mx.fast.scaled_dot_product_attention` | Native GQA, `mask="causal"` (`seq_len > 1`) | `configs/qwen3-mlx.xml` |
| CPU (PyTorch) | Vectorized CPU SDPA | `enable_gqa`, `is_causal`, boolean fallback mask | `configs/qwen3-cpu.xml` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/sdpa.py`: Implements `sdpa_attention`, covering the `query_len == 1` decode path, `query_len == key_len` prefill path, `causal_lower_right` try/except fallback, and `safe_mask` zero-row guard.
- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.SDPA: sdpa_attention` in `self.backends`.
- `llm_inference_workshop/engine/mlx_backend.py`: `MLXInferenceEngine._forward_hidden_async` splits packed tensors per request and invokes `mx.fast.scaled_dot_product_attention`.
- `llm_inference_workshop/engine/decoding/greedy.py`: `mps_supports_bfloat16()` tests `F.scaled_dot_product_attention` on `mps` in BF16 so Apple Silicon runs retain BF16 precision when supported.
- `bench.py` and `tune.py`: Explicitly permit `AttentionBackend.SDPA` in single-module layer timing runs alongside `STANDARD`.

## Try It in the Workshop

1. Launch the Web Playground with an SDPA preset (`configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, `configs/qwen3-cpu.xml`, or switch from `Standard` on CUDA via `configs/qwen3.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
   ```
2. Run a prompt twice with **Max tokens per prompt** set to `64`, then switch **Attention backend** between **Standard** (`standard`) and **PyTorch SDPA** (`sdpa`) in **Compare runs**.
3. Example MPS XML preset (`configs/qwen3-mps.xml`) and cross-Mac `bench.py` comparisons:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>mps</device>
       <attention>sdpa</attention>
       <qkv_projection>packed</qkv_projection>
       <rope>cached</rope>
       <mlp>packed</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --config configs/qwen3-cpu.xml --prompt "The capital of France is" --output-tokens 32
   python bench.py --config configs/qwen3-mps.xml --prompt "The capital of France is" --output-tokens 64
   python bench.py --config configs/qwen3-mlx.xml --prompt "The capital of France is" --output-tokens 64
   ```
4. Compare **PyTorch SDPA** against the **Standard** baseline:
   - **TTFT**: drops substantially on long prompts because fused SDPA kernels avoid writing `[B, H_q, T_q, T_k]` scores to memory.
   - **TPOT & P99 ITL**: faster per-token decode on CUDA and MPS (`enable_gqa` skips `repeat_interleave` copies), with MLX `async_eval` pushing Mac **TPOT** lower still.
   - **Peak memory / Mean memory**: lower **Peak memory** during prefill; telemetry reports `torch.cuda` on CUDA, sampled `torch.mps` on MPS, `mx.get_peak_memory` on MLX, and is unavailable on CPU.
   - **`reused_tokens`**: `0` under `No reuse`, or shows prefix hit length when paired with **Hash-based APC** or **Radix tree**.

## Constraints and Trade-offs

- **Implicit Math fallback (`llm_inference_workshop/engine/attention/sdpa.py`)**: Because `sdpa_attention` does not pin `SDPBackend.FLASH_ATTENTION`, passing an explicit `attention_mask` or hitting the `causal_lower_right` boolean fallback can drop CUDA execution to PyTorch's slower Math kernel.
- **Mask validation (`llm_inference_workshop/engine/attention/sdpa.py`)**: Raises `ValueError("attention_mask must cover every cached and current token")` when `attention_mask.shape != (query.size(0), past_length + key.size(-2))`.
- **Context parallelism & CUDA graphs (`llm_inference_workshop/engine/runner.py`)**: `sdpa` pairs with `contiguous` or `paged` KV (`PagedKVCache.update`), `int8` compression, and `tensor`/`pipeline`/`expert` parallelism, while `context` requires `standard` and CUDA graph decode requires `flash-graph`.
- **MLX option matrix (`llm_inference_workshop/engine/mlx_backend.py`)**: On `device="mlx"`, `validate_mlx_options` restricts attention to `("standard", "sdpa")` and rejects `paged` KV, `int8` compression, `compiled` RMSNorm, `fused` residual norm, and multi-rank execution.

### References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)).
- Apple MLX `mx.fast.scaled_dot_product_attention` ([MLX Documentation](https://ml-explore.github.io/mlx/)).
