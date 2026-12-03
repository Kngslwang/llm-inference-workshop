# Separate Add and Norm

## Overview

**Separate Add and Norm** (`residual_norm="separate"`, shown as **Separate add + norm** in the Playground) runs every residual stream addition and RMSNorm normalization as two unmerged steps. After attention and after the MLP inside each transformer block, the residual add writes `hidden + branch_output` back to device memory before the next `RMSNorm` reads it again. It is the baseline residual policy in `configs/qwen3.xml`, `configs/qwen3-graph.xml`, `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, and `configs/qwen3-cpu.xml`.

## How It Works

For activation `hidden` with shape `[B, T, H]` (`B = 1` when `input_layout="packed"` prefill; `T = 1` per sequence during decode), `DecoderLayer.forward` executes two `RMSNorm` calls and two explicit tensor additions per decoder layer, followed by `model.norm(hidden)` after the final layer:

```text
hidden [B, T, H]
  ├──► input_layernorm(hidden) ─► self_attn(...) ─► attn_out [B, T, H]
  └────────────────────────── (+) ──────────────────────────► hidden_1 [B, T, H]  (HBM write + read)
  ├──► post_attention_layernorm(hidden_1) ─► mlp(...) ─► mlp_out [B, T, H]
  └────────────────────────── (+) ──────────────────────────► hidden_2 [B, T, H]  (HBM write + read)
```

Inside `RMSNorm.forward`, each normalization promotes inputs to `float32`, divides by `sqrt(mean(x^2) + eps)`, multiplies by `weight`, and casts back to `hidden.dtype`. Even when **RMSNorm** is set to **Compiled** (`rms_norm="compiled"`), the residual `+` stays outside `_compiled_rms_norm` and dispatches separately:

| Dimension | Separate Add + Norm (`separate`) | Fused Add + Norm (`fused`) |
| --- | --- | --- |
| Residual state between layers | Single `hidden` tensor | Dual `(hidden, residual)` tuple |
| Residual `+` HBM round-trips | 2 extra `[B, T, H]` writes + reads per layer | Merged with next `RMSNorm` on CUDA |
| `rms_norm="compiled"` boundary | Compiles norm only (`+` stays separate) | Layer 0 `input_layernorm` honors `rms_norm`; all later adds use `_compiled_add_rms_norm` |
| Pipeline boundary transfer | Transfers `hidden` only | Transfers both `hidden` and `residual` |
| Backend compatibility | CUDA, MPS, MLX, CPU | CUDA compiled; CPU/MPS eager fallback; rejected on MLX |

## Implementation in This Codebase

- `EngineConfig` (`llm_inference_workshop/config.py`) sets `residual_norm: str = "separate"` as the default in `LAYER_CHOICES["residual_norm"]`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.fuse_residual_norm = options.residual_norm == "fused"` (`False` here).
- `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`) keeps `residual = None`, invokes `hidden = layer(hidden, position_embeddings, **attention_kwargs)` for every layer, and runs `hidden = self.norm(hidden)` at the end.
- `DecoderLayer.forward` (`llm_inference_workshop/layers/transformer.py`) evaluates `hidden = hidden + self.self_attn(self.input_layernorm(hidden), ...)` and `return hidden + self.mlp(self.post_attention_layernorm(hidden))`.
- `RMSNorm.forward` (`llm_inference_workshop/layers/transformer.py`) selects `_compiled_rms_norm` when `self.use_compiled and hidden.is_cuda`, or `_rms_norm` (`F.rms_norm` if available, else `_rms_norm_math`) otherwise.
- `InferenceService.describe` and `InferenceService.prepare` (`llm_inference_workshop/web/inference.py`) include `residual_norm` in the model reload key (`self.model_key`), so switching between **Separate add + norm** and **Fused add + norm** triggers a quick `Loading selected layers…` rebuild on the next run.
- On Apple MLX, `MLXInferenceEngine._forward_hidden_async` (`llm_inference_workshop/engine/mlx_backend.py`) performs explicit `hidden = hidden + layer.self_attn.o_proj(attended)` and `hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))` using `MLXRMSNorm` (`mx.fast.rms_norm`).

## Try It in the Workshop

1. **Web Playground:** Launch the baseline CUDA preset (or `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run the prompt twice to collect a warm baseline (`Model warm` in **Latency percentiles**).
   In **Inference pipeline** -> **Model execution** -> **Transformer block · repeated per layer**, click **Residual norm**, verify **Separate add + norm** is active, switch to **Fused add + norm** (on CUDA), and re-run.
   Toggle **Prefill** and **Decode** views and compare **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs**.
   Note that changing **Residual norm** keeps **Peak memory** nearly unchanged, since the same number of activation tensors remain live across the block.
2. **XML Configurations (`configs/qwen3.xml` & `configs/qwen3-cpu.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cpu</device>
       <attention>sdpa</attention>
       <qkv_projection>packed</qkv_projection>
       <rope>standard</rope>
       <residual_norm>separate</residual_norm>
       <mlp>separate</mlp>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Benchmark Ablations:**
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer residual_norm \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'separate-res:residual_norm=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   Expect higher **TPOT P50** and lower **Output tok/s** with `separate`, since each decoder layer launches two unmerged `[B, T, H]` residual addition kernels (`56` extra additions across 28-layer `Qwen/Qwen3-0.6B`).

## Constraints and Trade-offs

- **Extra memory bandwidth and launch gaps:** During decode (`T = 1`), `[B, 1, H]` activation slices are small, making eager execution launch-bound and bandwidth-sensitive; keeping `+` separate doubles global HBM round-trips around every norm boundary, even when CUDA graphs (`configs/qwen3-graph.xml`) remove Python dispatch overhead.
- **Required on Apple MLX:** `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) mandates `options.residual_norm == "separate"`, and `llm_inference_workshop/web/static/app.js` marks **Fused add + norm** as `(PyTorch only)`.
- **Reference baseline & pipeline simplicity:** `separate` sends a single `hidden` tensor between layers, halving stage-boundary copies under `parallelism="pipeline"`, and serves as the numerical reference verified in `tests/test_challenger_regressions.py`.
- **Single-device vs. multi-rank behavior:** `residual_norm="separate"` works identically across single-GPU (`flash-graph` or eager), `tensor`, `pipeline`, `expert`, and `context` parallelism, as well as `int8` weight/KV quantization and Apple MLX (`MLXRMSNorm`).
- **References:**
  - Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019), https://arxiv.org/abs/1910.07467
  - PyTorch `torch.compile` and `F.rms_norm` documentation, https://docs.pytorch.org/docs/stable/torch.compiler.html
