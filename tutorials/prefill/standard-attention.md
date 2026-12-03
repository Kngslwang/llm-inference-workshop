# Standard Attention

## Overview

In the **prefill** phase, **Standard Attention** computes exact multi-token causal self-attention across all `T_q > 1` prompt (or chunk) tokens in parallel using explicit PyTorch tensor operations. Each layer projects the prompt chunk into `Q`, `K`, and `V`, applies rotary embeddings across `cache_position`, writes the prompt's keys and values into the KV cache, and evaluates every pairwise `[T_q, T_k]` attention score directly in device memory.

Although multi-token QKV and MLP projections keep prefill compute-bound, materializing full `[B, H_q, T_q, T_k]` score and FP32 probability matrices makes attention itself an `O(T_q · T_k)` HBM memory and bandwidth bottleneck as prompts lengthen—establishing the baseline for measuring **TTFT** and **Peak memory** improvements from fused kernels.

## How It Works

Given post-RoPE `query` (`[B, H_q, T_q, D]`), `key` (`[B, H_kv, T_q, D]`), and `value` (`[B, H_kv, T_q, D]`) at `layer_idx`, let `past = cache.get_seq_length(layer_idx)` (`0` on cold prefill, or `reused` / prior chunk length on warm prefill) and `T_k = past + T_q`:

1. **Multi-token causal mask construction**: Build `query_slots = torch.arange(past, T_k)` (`[T_q]`) and `key_slots = torch.arange(T_k)` (`[T_k]`). Broadcasting `key_slots <= query_slots[:, None]` produces a `[T_q, T_k]` lower-trapezoidal causal mask where query `i` attends to `[0, ..., past + i]`. Any 2-D left-padding `attention_mask` (`[B, T_k]`) intersects across `[B, 1, 1, T_k]`.
2. **Initial KV cache write**: `cache.update(key, value, layer_idx)` copies the `T_q` prompt keys and values into slots `[past : T_k]` and returns the full `[B, H_kv, T_k, D]` sequence tensors.
3. **GQA expansion & materialized attention**: Both `key` and `value` expand via `repeat_interleave(H_q // H_kv, dim=1)` to `[B, H_q, T_k, D]`, followed by explicit score matmul, `-inf` fill, FP32 `softmax`, zero-row safety masking, and value projection:

```text
query [B, H_q, T_q, D]  ×  key^T [B, H_q, D, T_k]  ──► scores [B, H_q, T_q, T_k]   (HBM write)
                                                             │  masked_fill(~allowed, -inf)
                                                             │  zero rows (~allowed.any) -> 0
                                                             ▼  softmax(dim=-1, dtype=fp32)
output [B, H_q, T_q, D] ◄──  weights [B, H_q, T_q, T_k] × value [B, H_q, T_k, D]  (HBM read)
```

| Prefill Tensor / Operation | Shape (`T_q > 1`, `T_k = past + T_q`) | Memory / Compute Impact |
| --- | --- | --- |
| Incoming `query` / `key, value` | `[B, H_q, T_q, D]` / `[B, H_kv, T_q, D]` | Compute-bound QKV GEMMs and RoPE across `T_q` tokens |
| Initial KV write (`cache.update`) | `[B, H_kv, T_k, D]` returned slice | Appended at `[past : T_k]` in `Contiguous` / `Quantized` / `Paged` cache |
| Repeated GQA `key, value` | `[B, H_q, T_k, D]` | `repeat_interleave` duplicates KV `H_q / H_kv`× in HBM |
| Materialized `scores` & `weights` | `[B, H_q, T_q, T_k]` | `weights` cast to `float32`; `O(T_q · T_k)` peak HBM footprint |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/standard.py`: `standard_attention` computes `query_slots` / `key_slots` masks, validates `attention_mask.shape == (query.size(0), key_length)`, calls `cache.update(key, value, layer_idx)`, expands GQA via `repeat_interleave`, evaluates `softmax` in `torch.float32`, and zeroes fully masked rows (`~allowed.any(dim=-1, keepdim=True)`).
- `llm_inference_workshop/models/_decoder.py`: `DecoderForCausalLM.forward` passes `logits_to_keep=1` on single-prompt prefill so attention processes all `T_q` tokens while `lm_head` only projects `hidden[:, -1:]`; `forward_padded` and `forward_packed` slice valid tokens per request before calling `standard_attention`.
- `llm_inference_workshop/engine/runner.py`: Maps `AttentionBackend.STANDARD` to `standard_attention` and pairs it with `ContiguousKVCache`, `QuantizedKVCache`, or `PagedKVCache`.
- `llm_inference_workshop/engine/mlx_backend.py`: `validate_mlx_options` accepts `attention="standard"`, executing multi-token prefill via `mx.fast.scaled_dot_product_attention(..., mask="causal")` inside `_forward_hidden_async`.

## Try It in the Workshop

1. Launch the Web Playground with `configs/qwen3.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Keep the pipeline toggle on **Prefill** (`Prompt chunks`). Paste a long prompt (500–1,500 tokens), set **Max tokens per prompt** to `16`, and click **Run inference** twice (recording the second warm run as your baseline).
3. Click **Attention backend**, switch from **Standard** (`standard`) to **PyTorch SDPA** (`sdpa`) or **CUDA FlashAttention** (`flash`), and click **Run inference** again.
4. Equivalent XML configuration (`configs/qwen3.xml` uses `standard` by default) and `bench.py` comparison against `sdpa`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <attention>standard</attention>
       <qkv_projection>packed</qkv_projection>
       <max_new_tokens>16</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml --selection 'sdpa:attention=sdpa' \
     --prompt "Explain in detail why materializing quadratic attention score matrices slows down long-prompt prefill and increases peak device memory." \
     --output-tokens 16 --warmup 2 --runs 5 --detailed
   ```
5. Observe in **Compare runs** relative to `sdpa` / `flash`:
   - **TTFT**: noticeably slower on long prompts because `[B, H_q, T_q, T_k]` scores and FP32 softmax weights saturate HBM bandwidth.
   - **TPOT & P99 ITL**: higher per-token latency in decode due to `repeat_interleave` KV duplication and unfused score reads.
   - **Peak memory / Mean memory**: **Peak memory** spikes sharply during long prefill chunks (`O(T_q · T_k)` transient buffers), whereas tiled `sdpa` / `flash` stay near linear in sequence length.
   - **`reused_tokens`**: `0` under default **No reuse**, or matches the hit length if **Prefix reuse** (`apc` / `radix`) is enabled.

## Constraints and Trade-offs

- **Quadratic prefill HBM growth (`llm_inference_workshop/engine/attention/standard.py`)**: Storing `[B, H_q, T_q, T_k]` `scores` alongside FP32 `weights` limits max prompt/chunk length before hitting device memory limits and degrades **TTFT**.
- **Mask shape contract**: If `attention_mask` is supplied (as in left-padded `greedy_batch`), its shape must equal `(query.size(0), past_length + key.size(-2))` or `standard_attention` raises `ValueError("attention_mask must cover every cached and current token")`.
- **Context-parallel requirement (`llm_inference_workshop/engine/runner.py`)**: `parallelism="context"` requires `attention="standard"` alongside `kv_cache="contiguous"` and uncompressed KV (`kv_cache_quantization=None`).
- **MLX dispatch difference (`llm_inference_workshop/engine/mlx_backend.py`)**: On `device="mlx"`, choosing `standard` validates cleanly for preset portability, while `MLXInferenceEngine` still executes Metal's fused `mx.fast.scaled_dot_product_attention`.

### References

- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)).
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023 ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)).
