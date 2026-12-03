# Cached Fused RoPE

## Overview

**Cached Fused RoPE** (`rope="cached-fused"`, shown as **Cached + compiled rotation** in the Playground) pairs the precomputed `_cosine`/`_sine` lookup table from **Cached RoPE** with a TorchInductor-compiled rotation function on CUDA. Instead of launching separate eager `chunk`, negation, `cat`, multiply, and add kernels for `query` and `key` in every layer, it compiles both rotations into one `_compiled_rotary_pair` call. It supports every model architecture in the workshop (`qwen3`, `qwen3_moe`, and `llama`) and is the default RoPE option in `configs/qwen3-graph-optimized.xml`.

## How It Works

Before entering the decoder stack, `RotaryEmbedding` indexes cached `_cosine[position_ids]` and `_sine[position_ids]` (`[B, T, D]`). Inside each `GroupedQueryAttention` layer, `q_norm(query)` and `k_norm(key)` normalize the head-split tensors `[B, H_q, T, D]` and `[B, H_kv, T, D]` first; then on CUDA, `query` and `key` enter a single dynamic-shape `torch.compile` boundary `_compiled_rotary_pair`:

```text
Unfused (cached):
  q ─► q_norm ─► chunk/neg/cat/mul/add (eager ops) ─┐
  k ─► k_norm ─► chunk/neg/cat/mul/add (eager ops) ─┴─► attention_kernel

Cached Fused (cached-fused on CUDA):
  q ─► q_norm ─┐
               ├─► _compiled_rotary_pair(q, k, (cos, sin)) ─► q_rot, k_rot ─► attention_kernel
  k ─► k_norm ─┘   [torch.compile(dynamic=True): fused half-split rotate + cos/sin scale]
```

Fusing both rotations in `_rotary_pair` lets TorchInductor keep half-splits (`left`, `right`, `rotated`) in GPU registers inside generated Triton kernels rather than reading and writing intermediate `[B, H, T, D]` tensors in HBM.

| Aspect | Cached RoPE (`cached`) | Cached Fused RoPE (`cached-fused`) |
| --- | --- | --- |
| Angle lookup | `_cosine[position_ids]`, `_sine[position_ids]` | `_cosine[position_ids]`, `_sine[position_ids]` |
| Q/K norm | Separate `q_norm` / `k_norm` | Separate `q_norm` / `k_norm` |
| Rotation boundary (CUDA) | Two separate eager `apply_rotary` calls | Single `torch.compile(..., dynamic=True)` `_rotary_pair` |
| Rotation boundary (CPU / MPS) | Eager `apply_rotary` | Falls back to eager `apply_rotary` (`not hidden.is_cuda`) |
| Supported models | Qwen3, Qwen3 MoE, Llama 3 | Qwen3, Qwen3 MoE, Llama 3 |

## Implementation in This Codebase

- `LAYER_CHOICES["rope"]` (`llm_inference_workshop/config.py`) exposes `"cached-fused"`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.rotary_emb.use_cache = True` and `attention.fuse_rotary = (options.rope == "cached-fused")`.
- `_maybe_compile` (`llm_inference_workshop/layers/transformer.py`) compiles callables using `torch.compile(fn, dynamic=True)`, falling back to the eager Python function if compilation fails in the runtime environment.
- `_rotary_pair` and `_compiled_rotary_pair` (`llm_inference_workshop/layers/transformer.py`) return `(apply_rotary(query, position_embeddings), apply_rotary(key, position_embeddings))` from one compiled function.
- `GroupedQueryAttention.forward` (`llm_inference_workshop/layers/transformer.py`) runs `query, key = self.q_norm(query), self.k_norm(key)`, then invokes `_compiled_rotary_pair(query, key, position_embeddings)` whenever `self.fuse_rotary and hidden.is_cuda`.
- `InferenceService.__init__` (`llm_inference_workshop/web/inference.py`) selects `rope="cached-fused"` automatically when started on a single FlashAttention 2 CUDA GPU without `--config` (matching `configs/qwen3-graph-optimized.xml` and `configs/qwen3-graph-matched.xml`).

## Try It in the Workshop

1. **Web Playground:** Launch the optimized CUDA graph preset (or omit `--config` on a FlashAttention 2 CUDA GPU):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
   Run once to warm TorchInductor compilation and capture CUDA graphs, then run a second warm pass as your baseline.
   Click **Q/K norm + RoPE** under **Model execution** -> **Transformer block · repeated per layer**, confirm **Cached + compiled rotation** is active, switch to **Cached sin/cos** and re-run, and compare **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs**.
2. **XML Configuration (`configs/qwen3-graph-optimized.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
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
3. **CLI & Benchmark Ablations:** Test eager RoPE fusion or isolate it inside CUDA graph serving with `bench.py`:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --rope cached-fused --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer rope \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'cached-only:rope=cached' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   Expect lower **TPOT P50** and higher **Output tok/s** on warm eager runs compared to `rope=cached`, and fewer captured kernels inside `DecodeGraph` (`configs/qwen3-graph-optimized.xml`).

## Constraints and Trade-offs

- **CUDA-only compilation path:** `GroupedQueryAttention.forward` gates `_compiled_rotary_pair` on `hidden.is_cuda`. Selecting `cached-fused` on CPU or MPS is accepted by `InferenceEngine.validate` and runs the exact same eager rotation path as `cached`.
- **Rejected on Apple MLX:** `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) restricts `rope` to `"standard"` or `"cached"`; `llm_inference_workshop/web/static/app.js` disables **Cached + compiled rotation** with `(PyTorch only)` when `device_type === "mlx"`.
- **Compile warmup latency:** `torch.compile(..., dynamic=True)` avoids recompilation across changing prefill chunk widths (`T`) and decode (`T = 1`), but the very first forward pass pays TorchInductor tracing and codegen latency; keep `warmup >= 2` in benchmarks.
- **Q/K RMSNorm stays separate:** `q_norm` and `k_norm` still execute outside `_compiled_rotary_pair`. On Qwen3 and Qwen3 MoE models, **Cached Fused Q/K Norm and RoPE** (`cached-qk-fused`) folds those normalizations into the same compiled boundary.
- **References:**
  - Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021), https://arxiv.org/abs/2104.09864
  - PyTorch `torch.compile` and TorchInductor documentation, https://docs.pytorch.org/docs/stable/torch.compiler.html
