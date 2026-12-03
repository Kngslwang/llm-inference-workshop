# Separate Gate and Up

## Overview

**Separate Gate and Up** (`mlp="separate"`, shown as **Separate gate + up** in the Playground) evaluates the SwiGLU feed-forward block using three independent `nn.Linear` layers—`gate_proj`, `up_proj`, and `down_proj`—and eager elementwise `F.silu(gate) * up`. Each layer reads the normalized `[B, T, H]` activation twice from device memory and materializes intermediate `[B, T, I]` buffers between projections. It is the baseline MLP setting in `configs/qwen3.xml`, `configs/qwen3-cpu.xml`, and `configs/qwen3-paged.xml`, and is mandatory for INT8 weight compression and Qwen3 MoE models.

## How It Works

Given normalized input `X` of shape `[B, T, H]` (`H = hidden_size`; `B = 1` in packed layout prefill, `T = 1` per request in decode) and MLP intermediate width `I` (`intermediate_size`), SwiGLU executes four steps:

```text
1. gate = X @ W_gate^T (+ b_gate)   # [B, T, H] x [H, I] -> [B, T, I]  (read X #1)
2. up   = X @ W_up^T   (+ b_up)     # [B, T, H] x [H, I] -> [B, T, I]  (read X #2)
3. act  = silu(gate) * up           # [B, T, I], silu(z) = z * sigmoid(z)
4. out  = act @ W_down^T (+ b_down) # [B, T, I] x [I, H] -> [B, T, H]
```

```text
                ┌─► gate_proj [I, H] ─► [B, T, I] ─► F.silu ─┐
hidden [B, T, H]┤                                            ├─► (*) ─► down_proj [H, I] ─► [B, T, H]
                └─► up_proj   [I, H] ─► [B, T, I] ───────────┘
```

| Property | Separate Gate + Up (`separate`) | Packed Gate + Up (`packed`) |
| --- | --- | --- |
| Projection parameters | `gate_proj` `[I, H]`, `up_proj` `[I, H]` | Single `gate_up_weight` `[2 × I, H]` |
| Input `hidden` reads | 2 HBM reads (`gate_proj` + `up_proj`) | 1 HBM read (`gate_up_weight` GEMM) |
| Activation boundary | Eager `F.silu(gate) * up` | `_compiled_silu_and_mul` on CUDA (`torch.compile`) |
| INT8 weight compression | Supported (required by `InferenceEngine.validate`) | Rejected (`PackedSwiGLU` uses raw `nn.Parameter`) |
| Qwen3 MoE checkpoints | Supported (required by `load_model`) | Rejected (`ExpertParallelMoE` uses `GatedMLP` experts) |

## Implementation in This Codebase

- `EngineConfig` (`llm_inference_workshop/config.py`) sets `mlp: str = "separate"` as the default in `LAYER_CHOICES["mlp"]`.
- `GatedMLP` (`llm_inference_workshop/layers/transformer.py`) builds `self.gate_proj`, `self.up_proj`, and `self.down_proj`, verifies `config.hidden_act == "silu"`, and returns `self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))`.
- `Qwen3MLP` (`llm_inference_workshop/models/qwen3.py`) disables bias (`bias=False`), `LlamaMLP` (`llm_inference_workshop/models/llama3.py`) sets `bias=config.mlp_bias`, and `Qwen3MoEDecoderLayer` (`llm_inference_workshop/models/qwen3_moe.py`) constructs each MoE expert (and any dense layer) as `GatedMLP(..., bias=False)`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) leaves `layer.mlp` unmodified when `options.mlp == "separate"`, allowing `quantize_model` (`llm_inference_workshop/engine/compression/weights.py`) to convert each `nn.Linear` (`gate_proj`, `up_proj`, `down_proj`) into `Int8Linear`.
- On Apple MLX, `MLXGatedMLP(..., packed=False)` (`llm_inference_workshop/engine/mlx_backend.py`) mirrors this three-matrix layout via `MLXLinear` and `nn.silu(gate) * up`.

## Try It in the Workshop

1. **Web Playground (CUDA, MPS, MLX, or CPU):** Launch the baseline preset:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run the prompt twice to measure a warm baseline (`Model warm` in **Latency percentiles**).
   In **Inference pipeline** -> **Model execution** -> **Transformer block · repeated per layer**, click **SwiGLU MLP**, confirm **Separate gate + up** is active, switch to **Packed gate + up**, and re-run.
   Compare **TTFT**, **TPOT**, **Output throughput**, **P99 ITL**, and **Peak memory** in **Compare runs** (you can also switch **Weight compression** to **INT8 weights** only while **Separate gate + up** is selected).
2. **XML Presets (`configs/qwen3.xml` & `configs/qwen3-paged.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <qkv_projection>packed</qkv_projection>
       <rope>standard</rope>
       <residual_norm>separate</residual_norm>
       <mlp>separate</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Benchmark Ablations:**
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer mlp \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --config configs/qwen3-mlx.xml --ablate-layer mlp \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'sep-mlp:mlp=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```
   Compare `baseline` (`mlp=separate`) against `mlp=packed` across **TTFT P50**, **TPOT P50**, and **Output tok/s**.

## Constraints and Trade-offs

- **Twice the projection launches and smaller GEMM shapes:** In decode (`T = 1`, small `B`), two `[B, I]` GEMMs read `hidden` twice and utilize matrix units less efficiently than one `[B, 2 × I]` GEMM, while eager `F.silu(gate) * up` writes and re-reads `[B, T, I]` buffers in HBM.
- **Mandatory for INT8 weight quantization:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) enforces `options.mlp == "separate"` when `weight_quantization == "int8"`, because `quantize_model` (`llm_inference_workshop/engine/compression/weights.py`) quantizes `nn.Linear` submodules rather than `PackedSwiGLU.gate_up_weight` (`nn.Parameter`).
- **Mandatory for Qwen3 MoE:** `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) raises `ValueError("Qwen3 MoE requires the separate MLP selection")` if `engine.mlp != "separate"`.
- **Single-device vs. multi-GPU parity:** All three MLP options (`separate`, `packed`, `tensor_parallel`) stay mathematically equivalent up to floating-point accumulation order (`tests/test_inference_cpu_mps_mlx.py` checks greedy output parity between `separate` and `packed` across CPU, MPS, and MLX).
- **Reload behavior:** Switching between **Separate gate + up** and **Packed gate + up** updates `self.model_key` in `InferenceService` (`llm_inference_workshop/web/inference.py`), so discard the first run (`model_reloaded = true`) when measuring steady-state latency.
- **References:**
  - Shazeer, *GLU Variants Improve Transformer* (2020), https://arxiv.org/abs/2002.05202
  - Qwen Team, *Qwen3 Technical Report* (2025), https://arxiv.org/abs/2505.09388
