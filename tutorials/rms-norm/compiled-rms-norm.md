# Compiled RMSNorm

## Overview

Compiled RMSNorm lowers the pure-PyTorch FP32 `RMSNorm` math graph through
`torch.compile(..., dynamic=True)`, enabling TorchInductor to generate a single fused
dynamic-shape Triton kernel on CUDA. It keeps the FP32 squaring, mean reduction, `rsqrt`,
dtype conversion, and weight scaling in registers with one HBM read and one HBM write while
handling varying prefill and decode shapes without re-compiling.

All three optimized CUDA graph presets (`configs/qwen3-graph-optimized.xml`,
`configs/qwen3-graph-separate-qkv.xml`, and `configs/qwen3-graph-matched.xml`) pair
`rms_norm="compiled"` with `residual_norm="fused"` and `rope="cached-fused"`.

## How It Works

When `self.use_compiled` is `True` and `hidden.is_cuda` holds, `RMSNorm.forward` routes
`_rms_norm_math` through TorchInductor instead of eager dispatch:

```text
_rms_norm_math(hidden [..., D], weight [D], eps)
   │  torch.compile(..., dynamic=True)  (compiled once for symbolic B, T)
   ▼
1 fused Triton kernel on CUDA:
  load hidden [..., D] + weight [D] from HBM
  ──► FP32 x^2 sum along D ──► rsqrt(mean + eps) ──► cast to hidden.dtype * weight
  ──► store normalized [..., D] to HBM
```

For 28-layer `Qwen/Qwen3-0.6B` (`hidden_size=1024`, `head_dim=128`), compiled execution
covers `input_layernorm`, `post_attention_layernorm`, and `Final RMSNorm` (`57` calls of
width `1024`), plus `q_norm` and `k_norm` (`56` calls of width `128`) whenever `rope` is not
`"cached-qk-fused"`.

| Property | Eager (`_rms_norm`) | Compiled (`_compiled_rms_norm`) |
| --- | --- | --- |
| Compiled function | None (`F.rms_norm` or math fallback) | `_rms_norm_math` via `torch.compile(..., dynamic=True)` |
| Active devices | CUDA, MPS, CPU (`MLXRMSNorm` on MLX) | CUDA only (`hidden.is_cuda` check; others run eager) |
| Dynamic batch / seq lengths | Direct eager dispatch | Symbolic dimensions (`dynamic=True`) avoid re-tracing |
| First-run behavior | Instant | Triton / Inductor JIT compile on first call or warmup |
| CUDA graph integration | Native kernel captured directly | Warmed twice in `DecodeGraph.run` prior to capture |

## Implementation in This Codebase

- Compiler guard (`llm_inference_workshop/layers/transformer.py`): `_maybe_compile(fn)`
  wraps `torch.compile(fn, dynamic=True)` inside `try/except Exception: return fn` so hosts
  without Triton or a C++ toolchain degrade safely. `_compiled_rms_norm =
  _maybe_compile(_rms_norm_math)` is built at import time.
- Runtime branch (`llm_inference_workshop/layers/transformer.py`): `RMSNorm.forward`
  chooses `_compiled_rms_norm if self.use_compiled and hidden.is_cuda else _rms_norm`.
  Independently, `RMSNorm.add_and_normalize` (for `residual_norm="fused"`) calls
  `_compiled_add_rms_norm` on CUDA regardless of `self.use_compiled`.
- Variant & RoPE interaction (`llm_inference_workshop/layers/variants.py`,
  `llm_inference_workshop/layers/transformer.py`): `configure_layers` sets
  `module.use_compiled = options.rms_norm == "compiled"` across every `RMSNorm` module in
  `model.model`. When `options.rope == "cached-qk-fused"` on CUDA,
  `GroupedQueryAttention.forward` bypasses `q_norm.forward` / `k_norm.forward` in favor of
  `_compiled_norm_rotary_pair`.
- CUDA graph capture (`llm_inference_workshop/engine/decoding/cuda_graph.py`): Inside
  `DecodeGraph.run`, `captured_forward()` runs twice on `capture_stream` before
  `torch.cuda.graph(graph, stream=stream)` records the graph, compiling Triton kernels
  before capture.
- Presets (`configs/qwen3-graph-optimized.xml`, `configs/qwen3-graph-separate-qkv.xml`,
  `configs/qwen3-graph-matched.xml`): Each sets `<rms_norm>compiled</rms_norm>`.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3-graph-optimized.xml` (also the automatic
   default on single-GPU CUDA when FlashAttention 2 is available):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
2. Click **RMSNorm** inside **Transformer block · repeated per layer** and confirm
   **Compiled** is active (check **Final RMSNorm** also reads `Compiled`). Run a prompt
   twice so the first run finishes JIT compilation and CUDA graph capture, then record warm
   **TTFT**, **TPOT**, and **Output throughput** (`tok/s`).
3. Switch **RMSNorm** to **Eager** (baseline), run twice again, and inspect **Compare runs**.
4. Test via XML/CLI or benchmark eager vs. compiled RMSNorm with `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <rms_norm>compiled</rms_norm>
       <attention>flash-graph</attention>
       <input_layout>packed</input_layout>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --config configs/qwen3.xml --ablate-layer rms_norm \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'eager-rms:rms_norm=eager' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Compare **TTFT P50**, **TPOT P50**, and **Output tok/s** across the warm timed runs.

## Constraints and Trade-offs

- **CUDA-only activation**: `RMSNorm.forward` (`llm_inference_workshop/layers/transformer.py`)
  checks `hidden.is_cuda`, so on `cpu` and `mps`, `rms_norm="compiled"` falls back silently
  to eager `_rms_norm`.
- **MLX restriction**: `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) raises `ValueError("MLX requires eager
  rms_norm")` if `"compiled"` is passed; `llm_inference_workshop/web/static/app.js` marks
  **Compiled** as `(PyTorch only)` on MLX.
- **Warmup latency vs. native `F.rms_norm`**: The initial forward pass incurs TorchInductor
  JIT compilation overhead (increasing cold `TTFT` / `TTOF` unless absorbed by warmup). On
  PyTorch releases (`torch >= 2.6`) that already ship native fused `F.rms_norm`, `compiled`
  mainly benefits CUDA graph kernel alignment; if compilation fails, `_maybe_compile`
  falls back silently to `_rms_norm_math`.
- **References**: Zhang & Sennrich, *Root Mean Square Layer Normalization* (NeurIPS 2019);
  Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode
  Transformation and Graph Compilation* (ASPLOS 2024); PyTorch `torch.compile` Dynamic
  Shapes documentation.
