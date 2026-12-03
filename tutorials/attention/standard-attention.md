# Standard Attention

## Overview

**Standard Attention** (`attention="standard"`) is the reference implementation of the workshop's `AttentionKernel` protocol. It computes exact causal grouped-query attention directly in PyTorch tensor operations without fused SRAM kernels, implicit backend dispatchers, or page-table loops—exposing every tensor layout transition, GQA head expansion, mask rule, and cache update.

Across both prefill (`T_q > 1`) and decode (`T_q = 1`), `standard_attention` serves as the numerical ground truth verified by the unit test suite, runs on every PyTorch device (CUDA, MPS, CPU), remains accepted on Apple MLX via portable validation, and provides the required base contract for distributed **Context parallel** execution (`context_attention`).

## How It Works

Every attention kernel receives post-RoPE `query` (`[B, H_q, T_q, D]`), `key` (`[B, H_kv, T_q, D]`), and `value` (`[B, H_kv, T_q, D]`), owns `cache.update(...)`, and returns `[B, H_q, T_q, D]`:

```text
query [B, H_q, T_q, D], key [B, H_kv, T_q, D], value [B, H_kv, T_q, D]
   │
   ├─► past_length = cache.get_seq_length(layer_idx); key_length = past_length + T_q
   ├─► allowed = (key_slots <= query_slots[:, None]) [& attention_mask[:, None, None, :]]
   ├─► cache.update(key, value, layer_idx) ──► full K, V [B, H_kv, key_length, D]
   ├─► repeat_interleave(groups = H_q // H_kv, dim=1) ──► K, V [B, H_q, key_length, D]
   └─► scores = (query @ key^T) * scale ─► mask(-inf) ─► softmax(fp32) ─► mask(0) @ value
```

1. **Unified prefill & decode causal mask**: `query_slots` spans `[past_length, ..., key_length - 1]` and `key_slots` spans `[0, ..., key_length - 1]`. For decode (`T_q = 1`), `key_slots <= query_slots[:, None]` permits all `key_length` keys; for prefill (`T_q > 1`), it enforces causal ordering across cached prefix tokens and current tokens.
2. **Explicit GQA expansion**: When `H_q != H_kv`, `repeat_interleave(groups, dim=1)` materializes full `H_q`-head copies of `K` and `V` before matrix multiplication.
3. **Left-padding & numerical stability**: `scores` casts softmax to `torch.float32` before returning to `query.dtype`. Rows where `attention_mask` leaves every key `False` (`~allowed.any(dim=-1, keepdim=True)`) are zeroed before and after softmax so padded batches never generate `NaN`.

| Dimension / Aspect | PyTorch (`standard_attention`) | Apple MLX (`attention="standard"`) |
| --- | --- | --- |
| GQA handling | `repeat_interleave(groups, dim=1)` copy | Native grouped heads in `mx.fast.scaled_dot_product_attention` |
| Score storage | Materializes `[B, H_q, T_q, T_k]` in HBM | Fused Metal kernel (`mask="causal"` if `seq_len > 1` else `None`) |
| KV cache compatibility | `ContiguousKVCache`, `QuantizedKVCache`, `PagedKVCache.update` | `MLXKVCache` (`contiguous` CoW buffers) |
| Distributed / masking | Required by `context` parallelism; supports 2-D `attention_mask` | Single-device only; packed/dense unmasked per slice |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/standard.py`: Defines the `AttentionKernel` protocol and `standard_attention`, including slot masking, `attention_mask` shape validation, `cache.update(...)`, `repeat_interleave`, FP32 softmax, and all-masked row zeroing.
- `llm_inference_workshop/engine/attention/__init__.py`: Defines `AttentionBackend` (`STANDARD = "standard"`).
- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.STANDARD` to `standard_attention`; `InferenceEngine.validate` requires `attention=standard` for `parallelism="context"` (which replaces `self.attention` with `context_attention` from `llm_inference_workshop/engine/parallelism/context.py`).
- `llm_inference_workshop/models/_decoder.py`: `DecoderForCausalLM.forward` calls `attention_kernel` directly for single dense prompts; `forward_padded` and `forward_packed` slice valid tokens per request and pass `attention_mask=None`.
- `llm_inference_workshop/engine/mlx_backend.py`: `validate_mlx_options` accepts `"standard"` alongside `"sdpa"` and runs `_forward_hidden_async` via `mx.fast.scaled_dot_product_attention`.

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3.xml` (which uses `standard` attention):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Run a prompt with **Max tokens per prompt** set to `64` twice (using the second warm run as the **Standard** baseline).
3. Click **Attention backend** in **Model execution**, switch to **PyTorch SDPA** (`sdpa`) or **CUDA FlashAttention** (`flash`), and run again.
4. XML baseline (`configs/qwen3.xml`) and `bench.py` comparison across `standard` vs `sdpa` on MPS/CUDA/CPU:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <attention>standard</attention>
       <qkv_projection>packed</qkv_projection>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --config configs/qwen3.xml --device mps \
     --prompt "Explain how standard attention handles GQA and causal masking." \
     --output-tokens 64 --detailed
   ```
5. Compare against **PyTorch SDPA** or **CUDA FlashAttention** in **Compare runs**:
   - **TTFT**: higher on long prompts because `[B, H_q, T_q, T_k]` scores and FP32 softmax weights write to HBM.
   - **TPOT & P99 ITL**: higher than `sdpa` / `flash` due to `repeat_interleave` KV duplication and extra kernel launches.
   - **Peak memory / Mean memory**: spikes noticeably on long prompts from quadratic score/weight allocations (`Mean memory` unavailable on CPU).
   - **`reused_tokens`**: `0` under default **No reuse**; supports **Hash-based APC** and **Radix tree** when enabled.

## Constraints and Trade-offs

- **HBM bandwidth & memory ceiling (`llm_inference_workshop/engine/attention/standard.py`)**: Materializing `[B, H_q, T_q, T_k]` scores/weights and repeating `K, V` across query groups wastes memory bandwidth in decode and scales quadratically in long-prompt prefill.
- **Mask shape contract**: If `attention_mask` is supplied, its shape must equal `(query.size(0), past_length + key.size(-2))`; mismatches raise `ValueError("attention_mask must cover every cached and current token")`.
- **Context parallelism lock (`llm_inference_workshop/engine/runner.py`)**: `parallelism="context"` raises `ValueError` unless `attention="standard"`, `kv_cache="contiguous"`, and `kv_cache_quantization=None`.
- **MLX dispatch equivalence (`llm_inference_workshop/engine/mlx_backend.py`)**: On `device="mlx"`, choosing `standard` validates cleanly for preset portability while executing Metal's fused `mx.fast.scaled_dot_product_attention`.

### References

- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)).
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023 ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)).
