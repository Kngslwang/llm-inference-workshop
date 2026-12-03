# Packed Gate and Up

## Overview

**Packed Gate and Up** (`mlp="packed"`, shown as **Packed gate + up** in the Playground) merges `gate_proj` and `up_proj` into one `[2 × I, H]` linear projection and fuses the trailing `chunk(2)` + `silu(gate) * up` activation on CUDA via `torch.compile`. Packing doubles the GEMM output width, reads the normalized `[B, T, H]` activation vector once instead of twice, and removes intermediate `silu`/`mul` kernel launches—improving **TTFT**, **TPOT**, and **Output throughput** across CUDA (`configs/qwen3-graph-optimized.xml`), Apple MPS (`configs/qwen3-mps.xml`), and Apple MLX (`configs/qwen3-mlx.xml`).

## How It Works

During `configure_layers`, `PackedSwiGLU` concatenates `gate_proj.weight` (`[I, H]`) and `up_proj.weight` (`[I, H]`) along `dim=0` into `gate_up_weight` (`[2 × I, H]`), plus `gate_up_bias` (`[2 × I]`) when `mlp_bias` is enabled. During forward execution on `hidden` (`[B, T, H]`):

```text
hidden [B, T, H]
  └─► F.linear(hidden, gate_up_weight [2*I, H], gate_up_bias) ─► packed [B, T, 2*I]
        │
        ▼  _compiled_silu_and_mul (if hidden.is_cuda) / _silu_and_mul (CPU, MPS)
      gate, up = packed.chunk(2, dim=-1)      # each [B, T, I]
      act = F.silu(gate) * up                 # [B, T, I], fused Triton kernel on CUDA
        │
        ▼
      down_proj(act) [H, I] ─► out [B, T, H]
```

| Stage | Tensor Shape | PyTorch CUDA | PyTorch CPU / MPS | Apple MLX (`packed=True`) |
| --- | --- | --- | --- | --- |
| Packed projection | `[B, T, H]` -> `[B, T, 2 × I]` | Single `F.linear` GEMM | Single `F.linear` GEMM | Single `MLXLinear` (`gate_up_proj`) |
| Split + SiLU + multiply | `[B, T, 2 × I]` -> `[B, T, I]` | `_compiled_silu_and_mul` (`torch.compile`) | Eager `_silu_and_mul` | `mx.split(..., 2)` + `nn.silu(gate) * up` |
| Down projection | `[B, T, I]` -> `[B, T, H]` | Unsharded `mlp.down_proj` | Unsharded `mlp.down_proj` | `MLXLinear` (`down_proj`) |

During single-batch decode (`T = 1`, small `B`), doubling the GEMM output width from `I` to `2 × I` gives higher matrix-unit utilization while eliminating one full read of `hidden` and two eager activation kernels per layer.

## Implementation in This Codebase

- `PackedSwiGLU` (`llm_inference_workshop/layers/variants.py`) packs `(gate.weight, up.weight)` (and optional biases) via `torch.cat` into `self.gate_up_weight` (`self.gate_up_bias`), retains `mlp.down_proj` unsharded when `parallel is None`, and runs `F.linear` followed by `_compiled_silu_and_mul` (on CUDA) or `_silu_and_mul`.
- `_silu_and_mul` and `_compiled_silu_and_mul` (`llm_inference_workshop/layers/variants.py`) compute `gate, up = packed.chunk(2, dim=-1); return F.silu(gate) * up` under `_maybe_compile` (`torch.compile(fn, dynamic=True)`).
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) replaces `layer.mlp` with `PackedSwiGLU(layer.mlp, None)` whenever `options.mlp == "packed"`.
- `InferenceService.__init__` (`llm_inference_workshop/web/inference.py`) defaults to `mlp="packed"` on single-GPU FlashAttention 2 CUDA hosts launched without `--config` (matching `configs/qwen3-graph-optimized.xml` and `configs/qwen3-graph-matched.xml`).
- On Apple MLX, `_load_mlx_weights` and `MLXGatedMLP` (`llm_inference_workshop/engine/mlx_backend.py`) concatenate `gate_proj` and `up_proj` weights along `axis=0` into `gate_up_proj` whenever `options.mlp == "packed"`.

## Try It in the Workshop

1. **Web Playground (CUDA, MPS, or MLX):** Launch any packed-MLP preset (`configs/qwen3-graph-optimized.xml`, `configs/qwen3-mps.xml`, or `configs/qwen3-mlx.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
   Run once to warm TorchInductor compilation of `_compiled_silu_and_mul` and capture CUDA graphs, then run a second warm pass as your baseline.
   Click **SwiGLU MLP** under **Model execution** -> **Transformer block · repeated per layer**, toggle between **Packed gate + up** and **Separate gate + up**, and compare **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs**.
2. **XML Presets (`configs/qwen3-mps.xml` & `configs/qwen3-mlx.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>mlx</device>
       <attention>sdpa</attention>
       <input_layout>dense</input_layout>
       <qkv_projection>packed</qkv_projection>
       <rope>standard</rope>
       <mlp>packed</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Benchmark Ablations:**
   ```bash
   llm-inference-workshop --config configs/qwen3-mps.xml --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer mlp \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --config configs/qwen3-mlx.xml --ablate-layer mlp \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'sep-mlp:mlp=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   Observe lower **TTFT P50**, lower **TPOT P50**, and higher **Output tok/s** with `mlp=packed`.

## Constraints and Trade-offs

- **Incompatible with INT8 weight compression:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) requires `options.mlp == "separate"` when `weight_quantization == "int8"`, because `quantize_model` (`llm_inference_workshop/engine/compression/weights.py`) converts `nn.Linear` layers only, not `PackedSwiGLU`'s `nn.Parameter` `gate_up_weight`.
- **Incompatible with Qwen3 MoE:** `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) rejects `mlp != "separate"` on `qwen3_moe` checkpoints.
- **CUDA-only activation compilation:** `_compiled_silu_and_mul` activates only when `hidden.is_cuda` is true; CPU and MPS PyTorch runs execute eager `_silu_and_mul` while still keeping the single packed GEMM speedup.
- **Same total parameter count:** Concatenating `gate_proj` and `up_proj` keeps all `2 × I × H` weights on one device; use **Tensor Parallel SwiGLU** across 2+ GPUs to shard MLP weights.
- **Reload behavior:** Because `configure_layers` (`llm_inference_workshop/layers/variants.py`) builds `PackedSwiGLU` from `GatedMLP` at model load time, switching between **Separate gate + up** and **Packed gate + up** triggers a model reload (`model_reloaded = true` in `llm_inference_workshop/web/inference.py`); always warm up once after switching.
- **Cross-backend parity:** Packed gate/up works under `single-gpu`, `pipeline`, and `context` parallelism as well as `mps`, `mlx`, and `cpu` (`tests/test_inference_cpu_mps_mlx.py` verifies identical greedy token output across CPU, MPS, and MLX).
- **References:**
  - Shazeer, *GLU Variants Improve Transformer* (2020), https://arxiv.org/abs/2002.05202
  - PyTorch `torch.compile` documentation, https://docs.pytorch.org/docs/stable/torch.compiler.html
