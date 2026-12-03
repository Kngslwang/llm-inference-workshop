# Eager RMSNorm

## Overview

Eager RMSNorm runs Root Mean Square Layer Normalization directly in standard eager mode—
dispatching PyTorch's native `torch.nn.functional.rms_norm` on CUDA, MPS, and CPU (with an
eager FP32 math fallback) or Apple MLX's fused `mx.fast.rms_norm` on Apple Silicon. It is
the default `rms_norm` policy (`"eager"`) in `EngineConfig`, providing zero JIT compilation
warmup and predictable first-request latency across every supported hardware target.

Because normalization executes many times per forward pass over relatively small tensors,
RMSNorm is memory-bandwidth bound rather than FLOP bound, making single-kernel execution in
`F.rms_norm` and `mx.fast.rms_norm` valuable even before `torch.compile`.

## How It Works

RMSNorm normalizes each token vector along its last dimension (`D = hidden_size` or
`head_dim`) in FP32 to preserve variance accuracy, casts back to `hidden.dtype`, and scales
by a learned 1-D `weight` parameter:

```text
hidden [..., D] (BF16 / FP16 / FP32)
   │
   ├─► FP32 variance: mean(hidden.float()^2, dim=-1, keepdim=True) + eps
   ├─► rsqrt ──► hidden.float() * inv_rms ──► cast to hidden.dtype
   └─► elementwise scale: * weight [D] ──► output [..., D]
```

In a 28-layer `Qwen/Qwen3-0.6B` forward step (`hidden_size=1024`, `head_dim=128`):
- `57` hidden-width norms run (`28` `input_layernorm` + `28` `post_attention_layernorm` +
  `1` `Final RMSNorm`, width `1024`).
- `56` head-width norms run (`28` `q_norm` + `28` `k_norm`, width `128`), unless
  `rope="cached-qk-fused"` fuses Q/K normalization with RoPE on CUDA. (Llama 3 disables
  `normalize_qk` and substitutes `nn.Identity()`.)

| Execution Path | Trigger Condition | Kernel Launches per Call | Warmup Compile Cost |
| --- | --- | --- | --- |
| PyTorch native (`_NATIVE_RMS_NORM`) | `F.rms_norm` present (`torch >= 2.4`) | 1 native fused kernel | None |
| PyTorch math fallback (`_rms_norm_math`) | `F.rms_norm` unavailable | ~6–7 unfused ops | None |
| Apple MLX (`MLXRMSNorm`) | `device="mlx"` | 1 `mx.fast.rms_norm` Metal kernel | None |

## Implementation in This Codebase

- Kernel dispatch (`llm_inference_workshop/layers/transformer.py`): `_NATIVE_RMS_NORM =
  getattr(F, "rms_norm", None)` selects PyTorch's native functional kernel inside
  `_rms_norm` (falling back to `_rms_norm_math` only when `F.rms_norm` is missing).
  `RMSNorm.__init__` defaults `self.use_compiled = False`, and `RMSNorm.forward` invokes
  `_rms_norm` whenever `not (self.use_compiled and hidden.is_cuda)`.
- Decoder call sites (`llm_inference_workshop/models/_decoder.py`,
  `llm_inference_workshop/models/qwen3.py`, `llm_inference_workshop/models/llama3.py`,
  `llm_inference_workshop/models/qwen3_moe.py`): `DecoderLayer` creates `input_layernorm`
  and `post_attention_layernorm`, `DecoderModel` creates final `self.norm`, and
  `GroupedQueryAttention` creates `q_norm` / `k_norm` with `normalize_qk=True` for Qwen3 /
  Qwen3 MoE (`False` for Llama 3).
- Variant wiring (`llm_inference_workshop/layers/variants.py`): `configure_layers` walks
  `body.modules()` and sets `module.use_compiled = options.rms_norm == "compiled"` on every
  `RMSNorm` instance.
- Apple MLX (`llm_inference_workshop/engine/mlx_backend.py`): `MLXRMSNorm.__call__` calls
  `mx.fast.rms_norm(hidden, self.weight, self.eps)` unconditionally, and
  `validate_mlx_options` enforces `options.rms_norm == "eager"`.
- Presets (`configs/qwen3.xml`, `configs/qwen3-graph.xml`, `configs/qwen3-mps.xml`,
  `configs/qwen3-mlx.xml`, `configs/qwen3-cpu.xml`): All baseline XML presets default to
  `eager` RMSNorm.

## Try It in the Workshop

1. Launch the Playground with `configs/qwen3.xml` (or `configs/qwen3-mps.xml` /
   `configs/qwen3-mlx.xml` on Mac):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. In **Model execution** -> **Transformer block · repeated per layer**, click **RMSNorm**
   and verify **Eager** is active (confirm **Final RMSNorm** under **Token selection &
   streaming** also displays `Eager`).
3. Run a prompt twice to get a warm baseline (`TTFT`, `TPOT`, `Output throughput`), then
   switch **RMSNorm** to **Compiled** (on CUDA), run twice more, and inspect **Compare
   runs**.
4. Run via CLI or compare eager vs. compiled RMSNorm with `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <rms_norm>eager</rms_norm>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3-mlx.xml --prompt "The capital of France is"
   ```
   ```bash
   python bench.py --config configs/qwen3.xml --ablate-layer rms_norm \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'eager-rms:rms_norm=eager' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 3 --runs 10
   ```
   Observe `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: because `torch >= 2.6` provides
   native `F.rms_norm`, `eager` avoids cold-start compilation while running in 1 kernel.

## Constraints and Trade-offs

- **Validation & device rules**: `EngineConfig.rms_norm`
  (`llm_inference_workshop/config.py`) accepts `"eager"` or `"compiled"`. On MLX,
  `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) raises
  `ValueError("MLX requires eager rms_norm")` (`llm_inference_workshop/web/static/app.js`
  disables **Compiled** as `(PyTorch only)`). On CPU and MPS, `RMSNorm.forward` falls back
  to `_rms_norm` because `hidden.is_cuda` is `False`.
- **Interaction with `residual_norm="fused"`**: When **Residual norm** is **Fused add +
  norm**, `DecoderLayer.forward_fused` calls `RMSNorm.add_and_normalize`, which dispatches
  `_compiled_add_rms_norm` on CUDA regardless of `rms_norm`
  (`llm_inference_workshop/layers/transformer.py`).
- **Trade-offs**: Eager `F.rms_norm` / `mx.fast.rms_norm` eliminates JIT warmup latency and
  runs identically across CUDA, MPS, MLX, and CPU. On CUDA graphs, TorchInductor
  (`compiled`) can still edge ahead slightly depending on PyTorch/Triton release.
- **References**: Zhang & Sennrich, *Root Mean Square Layer Normalization* (NeurIPS 2019);
  PyTorch `torch.nn.functional.rms_norm` documentation; Apple MLX `mlx.core.fast.rms_norm`
  documentation.
