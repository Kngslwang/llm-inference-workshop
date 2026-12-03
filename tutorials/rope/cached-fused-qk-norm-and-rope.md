# Cached Fused Q/K Norm and RoPE

## Overview

**Cached Fused Q/K Norm and RoPE** (`rope="cached-qk-fused"`, shown as **Cached + fused Q/K RMSNorm and RoPE** in the Playground) extends **Cached Fused RoPE** by folding per-head `q_norm`, `k_norm`, and both `apply_rotary` rotations into a single `torch.compile(..., dynamic=True)` region on CUDA, paired with the cached `_cosine`/`_sine` table. On models with Q/K RMSNorm—such as Qwen3 and Qwen3 MoE—it avoids materializing post-norm `query` and `key` tensors in HBM between normalization and rotary embedding.

## How It Works

After QKV projection and `_split_heads`, `query` (`[B, H_q, T, D]`) and `key` (`[B, H_kv, T, D]`) normally run separate `q_norm`/`k_norm` kernels before entering rotation. With `cached-qk-fused`, `GroupedQueryAttention.forward` skips separate norm calls on CUDA and passes raw `query`, `key`, norm weights, epsilons, and `(cos, sin)` directly to `_compiled_norm_rotary_pair`:

```text
cached-fused:
  q, k ─► q_norm / k_norm (write HBM) ─► _compiled_rotary_pair (read + write HBM) ─► attention

cached-qk-fused (CUDA):
  q, k, q_weight, k_weight, (cos, sin)
    └─► _compiled_norm_rotary_pair [torch.compile(dynamic=True)]:
          1. _rms_norm_math(q, q_weight, q_eps)  # FP32 square/mean/rsqrt + weight scale
          2. _rms_norm_math(k, k_weight, k_eps)
          3. apply_rotary(q, (cos, sin)), apply_rotary(k, (cos, sin))
        ─► normalized + rotated q, k ─► attention_kernel
```

Crucially, `_norm_rotary_pair` uses `_rms_norm_math` (explicit FP32 reduction arithmetic) instead of `F.rms_norm`, allowing TorchInductor to trace across normalization and half-split rotation within a single fused kernel boundary.

| Property | `cached-fused` | `cached-qk-fused` |
| --- | --- | --- |
| Angle lookup | `_cosine[position_ids]`, `_sine[position_ids]` | `_cosine[position_ids]`, `_sine[position_ids]` |
| Q/K RMSNorm execution | Separate `RMSNorm.forward` (`F.rms_norm` or compiled) | Inlined `_rms_norm_math` inside compiled RoPE |
| Intermediate Q/K HBM traffic | Written after norm, re-read for RoPE | Kept inside compiled region until post-RoPE |
| Architecture support | Any decoder (`qwen3`, `qwen3_moe`, `llama`) | Requires Q/K `RMSNorm` (`qwen3`, `qwen3_moe` only) |

## Implementation in This Codebase

- `LAYER_CHOICES["rope"]` (`llm_inference_workshop/config.py`) includes `"cached-qk-fused"`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.rotary_emb.use_cache = True`, `attention.fuse_qk_norm = (options.rope == "cached-qk-fused")`, and raises `ValueError("cached-qk-fused RoPE requires a model with Q/K RMSNorm")` if `not isinstance(attention.q_norm, RMSNorm)`.
- `_norm_rotary_pair` and `_compiled_norm_rotary_pair` (`llm_inference_workshop/layers/transformer.py`) execute `_rms_norm_math` on `query` and `key` followed by `apply_rotary` for both inside `_maybe_compile`.
- `GroupedQueryAttention.forward` (`llm_inference_workshop/layers/transformer.py`) checks `if self.fuse_qk_norm and hidden.is_cuda:` before running separate `self.q_norm`/`self.k_norm`, routing directly to `_compiled_norm_rotary_pair`.
- `InferenceService.describe` (`llm_inference_workshop/web/inference.py`) sets `"qk_norm_compatible"` (`self.config.model_type in ("qwen3", "qwen3_moe")`) so `llm_inference_workshop/web/static/app.js` enforces architecture compatibility in the Playground UI.

## Try It in the Workshop

1. **Web Playground:** Launch the optimized CUDA graph preset with `--rope cached-qk-fused` on `Qwen/Qwen3-0.6B`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml --rope cached-qk-fused
   ```
   Run once to compile TorchInductor kernels and capture CUDA graphs, then run a second warm pass as your baseline.
   Click **Q/K norm + RoPE** under **Model execution** -> **Transformer block · repeated per layer**, compare **Cached + fused Q/K RMSNorm and RoPE** against **Cached + compiled rotation** and **Cached sin/cos**, and inspect **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs**.
2. **XML Configuration (Derived from `configs/qwen3-graph-optimized.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <qkv_projection>packed</qkv_projection>
       <rope>cached-qk-fused</rope>
       <rms_norm>compiled</rms_norm>
       <residual_norm>fused</residual_norm>
       <mlp>packed</mlp>
       <attention>flash-graph</attention>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Benchmark Ablations:** Override `--rope` from the CLI or sweep all four RoPE modes with `bench.py`:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --rope cached-qk-fused --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer rope \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'qk-fused:rope=cached-qk-fused' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   Observe **TTFT P50**, **TPOT P50**, and **Output tok/s** across the warmed runs in `bench.py` and **Compare runs** in the Playground.

## Constraints and Trade-offs

- **Requires Q/K RMSNorm:** `Qwen3Attention` (`llm_inference_workshop/models/qwen3.py`) passes `normalize_qk=True`, whereas `LlamaAttention` (`llm_inference_workshop/models/llama3.py`) passes `normalize_qk=False` (`nn.Identity`). Selecting `cached-qk-fused` on Llama 3 raises `ValueError` in `configure_layers`, and `app.js` disables the option with `(Requires Q/K RMSNorm)`.
- **CUDA-only fusion:** `GroupedQueryAttention.forward` checks `hidden.is_cuda`; on CPU or MPS, `cached-qk-fused` caches `_cosine`/`_sine` and falls back to eager `self.q_norm`/`self.k_norm` + `apply_rotary`.
- **Rejected on Apple MLX:** `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) allows only `"standard"` and `"cached"`, and `app.js` marks this item `(PyTorch only)`.
- **Heavier initial compile warmup:** Compiling per-head FP32 RMS reductions together with rotary indexing adds initial compilation time on the first batch shape; always measure **TTFT** and **TPOT** on warmed runs.
- **References:**
  - Qwen Team, *Qwen3 Technical Report* (2025), https://arxiv.org/abs/2505.09388
  - Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021), https://arxiv.org/abs/2104.09864
  - PyTorch `torch.compile` documentation, https://docs.pytorch.org/docs/stable/torch.compiler.html
