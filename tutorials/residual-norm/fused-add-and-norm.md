# Fused Add and Norm

## Overview

**Fused Add and Norm** (`residual_norm="fused"`, shown as **Fused add + norm** in the Playground) restructures residual connections across the transformer stack so every residual addition is fused into the *following* `RMSNorm` via TorchInductor on CUDA. Carrying `(hidden, residual)` across sublayers and decoder layers removes standalone residual-add kernel launches and eliminates writing intermediate post-add tensors to HBM before normalization. It is enabled in `configs/qwen3-graph-optimized.xml`, `configs/qwen3-graph-matched.xml`, and `configs/qwen3-graph-separate-qkv.xml`.

## How It Works

Instead of adding `residual + branch_out` at the end of a sublayer, `DecoderLayer.forward_fused` defers each residual addition to the next `RMSNorm` boundary (`post_attention_layernorm`, the next layer's `input_layernorm`, and finally `model.norm`):

```text
Layer 0 entry (residual is None):
  residual = hidden;  hidden = layer0.input_layernorm(hidden)        # RMSNorm.forward
        │
        ▼  self_attn(hidden) ─► attn_out [B, T, H]
  hidden, residual = layer0.post_attention_layernorm.add_and_normalize(attn_out, residual)
        │              └─► residual = attn_out + residual; hidden = rms_norm_math(residual)
        ▼  mlp(hidden) ─► mlp_out [B, T, H]  (add deferred to Layer 1)
Layer k >= 1 entry:
  hidden, residual = layer_k.input_layernorm.add_and_normalize(mlp_out, residual)
        ...
After final layer:
  hidden, _ = model.norm.add_and_normalize(last_mlp_out, residual)
```

On CUDA, `RMSNorm.add_and_normalize` calls `_compiled_add_rms_norm` (`torch.compile(_add_rms_norm_math, dynamic=True)`), keeping `residual = hidden + residual` in registers/SRAM alongside the `float32` variance reduction and weight scaling:

| Boundary | Input Tensors | Output Tensors | CUDA Kernel Function |
| --- | --- | --- | --- |
| Layer 0 `input_layernorm` | `hidden` (`residual=None`) | `(normed, residual=hidden)` | `RMSNorm.forward` (`_compiled_rms_norm` or `_rms_norm`) |
| `post_attention_layernorm` | `(attn_out, residual)` | `(normed, updated_residual)` | `_compiled_add_rms_norm` |
| Layer `k >= 1` `input_layernorm` | `(prev_mlp_out, residual)` | `(normed, updated_residual)` | `_compiled_add_rms_norm` |
| Final `model.norm` | `(last_mlp_out, residual)` | `(final_hidden, updated_residual)` | `_compiled_add_rms_norm` |

## Implementation in This Codebase

- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.fuse_residual_norm = options.residual_norm == "fused"`.
- `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`) initializes `residual = None`, loops `hidden, residual = layer.forward_fused(hidden, residual, position_embeddings, **attention_kwargs)` when `self.fuse_residual_norm` is true, and closes the final residual with `hidden, _ = self.norm.add_and_normalize(hidden, residual)`.
- `DecoderLayer.forward_fused` (`llm_inference_workshop/layers/transformer.py`) handles layer 0's `residual is None` entry, calls `self.post_attention_layernorm.add_and_normalize(hidden, residual)` after attention, and returns `(self.mlp(hidden), residual)` so layer `k + 1` fuses the MLP addition.
- `_add_rms_norm_math` and `_compiled_add_rms_norm` (`llm_inference_workshop/layers/transformer.py`) compute `residual = hidden + residual; return _rms_norm_math(residual, weight, eps), residual` under `_maybe_compile`.
- `RMSNorm.add_and_normalize` (`llm_inference_workshop/layers/transformer.py`) runs `_compiled_add_rms_norm` when `hidden.is_cuda` and falls back to eager `_add_rms_norm` on CPU or MPS.
- `InferenceService.__init__` (`llm_inference_workshop/web/inference.py`) selects `residual_norm="fused"` automatically on FlashAttention 2 CUDA hosts launched without `--config`.

## Try It in the Workshop

1. **Web Playground:** Launch the optimized CUDA graph preset (or omit `--config` on a FlashAttention 2 CUDA GPU):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
   Run once to compile TorchInductor kernels and capture CUDA graphs, then run a second warm pass as your baseline.
   Click **Residual norm** under **Model execution** -> **Transformer block · repeated per layer**, switch between **Fused add + norm** and **Separate add + norm**, and compare **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs**.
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
3. **CLI & Benchmark Ablations:**
   ```bash
   python bench.py --config configs/qwen3.xml --ablate-layer residual_norm \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'separate-res:residual_norm=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   To run `residual_norm="fused"` via the CLI (`llm-inference-workshop`), copy `configs/qwen3.xml`, add `<residual_norm>fused</residual_norm>`, and run `llm-inference-workshop --config path/to/config.xml --prompt "The capital of France is"`.

## Constraints and Trade-offs

- **CUDA-only kernel fusion:** `RMSNorm.add_and_normalize` invokes `_compiled_add_rms_norm` only when `hidden.is_cuda` is true; on CPU or MPS, `residual_norm="fused"` silently falls back to eager `_add_rms_norm` with no speedup over `separate`.
- **Interaction with `rms_norm` setting:** Interior `add_and_normalize` calls always use `_compiled_add_rms_norm` on CUDA even when `rms_norm="eager"`, whereas layer 0's `input_layernorm` (where `residual is None`) still respects `self.use_compiled` (`RMSNorm.forward`).
- **Double activation transfer in `pipeline` parallelism:** When `self.pipeline_devices` crosses GPUs, `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`) transfers *both* `hidden` and `residual` via `stage_transfer` (`tensor.cpu().to(device)`).
- **Rejected on Apple MLX:** `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) forbids `residual_norm="fused"`, and `llm_inference_workshop/web/static/app.js` marks it `(PyTorch only)`.
- **References:**
  - Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019), https://arxiv.org/abs/1910.07467
  - PyTorch `torch.compile` and TorchInductor documentation, https://docs.pytorch.org/docs/stable/torch.compiler.html
