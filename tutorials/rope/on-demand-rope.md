# On-Demand RoPE

## Overview

**On-Demand RoPE** (`rope="standard"`, shown as **Compute on demand** in the Playground) is the default positional encoding mode in this workshop. Instead of preallocating sine and cosine tables across the full `max_position_embeddings` range, it evaluates Rotary Position Embedding (`cos` and `sin`) angles dynamically from `position_ids` once per forward step and applies separate eager Q/K normalization and rotation ops in each attention layer. This keeps static RoPE table memory at zero and works identically across CUDA, MPS, MLX, and CPU.

## How It Works

Given head dimension `D` (`head_dim`, validated to be positive and even in `ModelConfig`), `RotaryEmbedding._angles` computes `D/2` inverse frequencies in `float32` from `rope_theta`:

```text
pair_indices = [0, 2, ..., D - 2]                  # [D/2], float32
frequencies  = rope_theta ** (-pair_indices / D)   # [D/2], float32
```

When `rope_type == "llama3"`, Llama 3.1 frequency interpolation smoothly scales lower frequencies relative to `original_max_position_embeddings` using `low_freq_factor`, `high_freq_factor`, and `factor`:

```text
cycles = frequencies * original_max_position_embeddings / (2 * pi)
blend  = clamp((cycles - low_freq_factor) / (high_freq_factor - low_freq_factor), 0, 1)
frequencies = frequencies * (blend + (1 - blend) / factor)
```

Next, `angles = cat([pos.float() * frequencies, pos.float() * frequencies], dim=-1)` builds `[B, T, D]` angles (or `[1, sum(T_i), D]` when `input_layout="packed"`), evaluates `cos` and `sin`, and casts to `hidden.dtype`. Inside each `GroupedQueryAttention` block, `_split_heads` reshapes `query` to `[B, H_q, T, D]` and `key` to `[B, H_kv, T, D]`, applies Q/K norm, and calls `apply_rotary`:

```text
DecoderModel.forward (once per step):
  hidden [B, T, H], position_ids [B, T] ─► _angles() ─► (cos, sin) [B, T, D]

GroupedQueryAttention.forward (repeated per layer):
  query [B, H_q, T, D]  ─► q_norm ─► apply_rotary(q, (cos, sin)) ─┐
  key   [B, H_kv, T, D] ─► k_norm ─► apply_rotary(k, (cos, sin)) ─┴─► attention_kernel
```

Inside `apply_rotary(x, (cos, sin))`, `left, right = x.chunk(2, dim=-1)`, `rotated = cat((-right, left), dim=-1)`, and the rotated tensor is `x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)`.

| Execution Stage | Tensor Shape | Precision | Memory & Launch Behavior |
| --- | --- | --- | --- |
| Frequency vector | `[D/2]` | `float32` | Rebuilt every step via `arange` and `pow` |
| `cos` and `sin` | `[B, T, D]` | Model `dtype` | Computed for active tokens only (`0` cached table bytes) |
| Q/K norm (Qwen3) | `[B, H_q/kv, T, D]` | `float32` internal | Separate `RMSNorm` calls (`nn.Identity` on Llama 3) |
| Q/K rotation | `[B, H_q/kv, T, D]` | Model `dtype` | Two separate eager `apply_rotary` call chains per layer |

## Implementation in This Codebase

- `EngineConfig` (`llm_inference_workshop/config.py`) sets `rope: str = "standard"` as the default in `LAYER_CHOICES["rope"]`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.rotary_emb.use_cache = options.rope != "standard"` (`False`) and keeps `attention.fuse_rotary = False` and `attention.fuse_qk_norm = False`.
- `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`) invokes `self.rotary_emb(hidden, position_ids)` once before looping over `self.layers`, passing the shared `(cosine, sine)` tuple into every block.
- `RotaryEmbedding` (`llm_inference_workshop/layers/transformer.py`) registers non-persistent `_cosine` and `_sine` buffers, skips caching when `not self.use_cache`, and validates `rope_type in {"default", "llama3"}`.
- `GroupedQueryAttention.forward` (`llm_inference_workshop/layers/transformer.py`) applies `self.q_norm(query)` and `self.k_norm(key)` (`RMSNorm` in `Qwen3Attention` from `llm_inference_workshop/models/qwen3.py`; `nn.Identity` in `LlamaAttention` from `llm_inference_workshop/models/llama3.py`), then runs `apply_rotary` separately on `query` and `key`.
- On Apple MLX, `MLXRoPE.__call__` (`llm_inference_workshop/engine/mlx_backend.py`) calls `mx.fast.rope(tensor, self.head_dim, traditional=False, base=self.theta, scale=1.0, offset=offset)` directly for `"default"` RoPE without preallocating a position table, and computes `mx.cos`/`mx.sin` on demand for `"llama3"`.

## Try It in the Workshop

1. **Web Playground:** Launch the baseline CUDA, MLX, or CPU preset (all three configure `<rope>standard</rope>`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run the prompt twice so the second run shows warm steady-state metrics (`Model warm` in **Latency percentiles**).
   In **Inference pipeline**, toggle between **Prefill** and **Decode**, then click **Q/K norm + RoPE** under **Model execution** -> **Transformer block · repeated per layer** and verify **Compute on demand** is selected.
   Switch to **Cached sin/cos** and re-run to compare **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** in **Compare runs**.
2. **CLI & Layer Ablation:** Override `--rope` from the CLI or sweep all four RoPE modes with `bench.py`:
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --rope standard --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer rope \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   ```
   Compare `baseline` (`rope=standard`) against `rope=cached`, `rope=cached-fused`, and `rope=cached-qk-fused` across **TTFT P50**, **TPOT P50**, and **Output tok/s**.
   To measure the overhead of on-demand angle recomputation inside the optimized CUDA graph pipeline (`configs/qwen3-graph-optimized.xml`), run:
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml --selection 'on-demand:rope=standard' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```

## Constraints and Trade-offs

- **Zero static table memory vs. repeated trig kernels:** Keeping `use_cache = False` avoids allocating `[max_position_embeddings, head_dim]` `cos`/`sin` buffers on device, at the cost of executing `arange`, `pow`, `cos`, and `sin` on every prefill chunk and decode step.
- **Unfused per-layer memory traffic:** Eager `q_norm`, `k_norm`, and separate `apply_rotary` calls incur multiple kernel launches and `[B, H, T, D]` HBM round-trips per layer unless captured inside a CUDA graph (`configs/qwen3-graph.xml`).
- **Apple MLX behavior:** `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) accepts `"standard"` and `"cached"` and routes both through `MLXRoPE` (`mx.fast.rope` for `"default"` RoPE).
- **References:**
  - Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021), https://arxiv.org/abs/2104.09864
  - Llama Team, AI @ Meta, *The Llama 3 Herd of Models* (2024), https://arxiv.org/abs/2407.21783
  - Hugging Face Transformers v4.51.3 `modeling_rope_utils.py`, https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py#L385
