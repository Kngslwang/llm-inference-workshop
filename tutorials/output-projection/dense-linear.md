# Dense Linear

## Overview

**Dense Linear** (`output_projection="dense"`, shown as **Dense linear** in the Playground) executes the attention output projection `o_proj` as an unsharded linear layer mapping all attention heads back to `hidden_size`. On a single GPU, CPU, or Apple Silicon device it runs directly with zero collective communication. When combined with multi-rank **Tensor parallel** QKV projections while keeping **Output projection** set to **Dense linear**, the workshop wraps `o_proj` in `GatheredInputLinear` to reconstruct the full head vector via `dist.all_gather` before running the replicated GEMM.

## How It Works

Each attention kernel produces `attended` with shape `[B, H_q, T, D]`, where `H_q` is `num_attention_heads`, `D` is `head_dim`, and `T` is the active step token count (`B = 1` with `T = sum(lengths)` under `input_layout="packed"` prefill; `T = 1` per active request during decode). `GroupedQueryAttention.forward` reshapes `attended.transpose(1, 2).flatten(-2)` into `X` (`[B, T, Q_w]`, where `Q_w = H_q × D`) and projects to `[B, T, H]` (`H = hidden_size`):

```text
Single device / unsharded QKV:
  attended [B, H_q, T, D] ─► transpose(1, 2).flatten(-2) ─► X [B, T, Q_w]
                                                                 │
                                           o_proj: X @ W_o^T (+ b_o) ─► out [B, T, H]

Multi-rank with qkv_projection=tensor_parallel and output_projection=dense:
  local attended_r [B, H_q/P, T, D] ─► local X_r [B, T, Q_w/P]
                                            │
                          GatheredInputLinear: dist.all_gather ─► X [B, T, Q_w]
                                                                       │
                                           replicated o_proj: X @ W_o^T ─► out [B, T, H]
```

Because `Q_w` (`num_attention_heads × head_dim`) can exceed `hidden_size` when `head_dim` is explicitly specified in `config.json`, `o_proj.weight` always has shape `[H, Q_w]`.

| Configuration | `o_proj` Weight per Rank | Input to `o_proj` | Collective Op | Compute per Rank |
| --- | --- | --- | --- | --- |
| Single device (`dense`) | `[H, Q_w]` | Full `[B, T, Q_w]` | None | `1 ×` GEMM (`2 × B × T × Q_w × H` FLOPs) |
| `qkv=tensor_parallel`, `output=dense` | `[H, Q_w]` (replicated) | Gathered `[B, T, Q_w]` | `dist.all_gather` (`[B, T, Q_w]`) | `1 ×` GEMM (duplicated on all `P` ranks) |
| `qkv=tensor_parallel`, `output=row_parallel` | `[H, Q_w / P]` (sharded) | Local `[B, T, Q_w / P]` | `dist.all_reduce` (`[B, T, H]`) | `1/P ×` GEMM |

## Implementation in This Codebase

- `EngineConfig` (`llm_inference_workshop/config.py`) sets `output_projection: str = "dense"` as the default in `LAYER_CHOICES["output_projection"]`.
- `GroupedQueryAttention` (`llm_inference_workshop/layers/transformer.py`) initializes `self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)`, and `forward` returns `self.o_proj(attended.transpose(1, 2).flatten(-2))`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) checks `shard_output = options.output_projection == "row_parallel"` and `shard_qkv = options.qkv_projection == "tensor_parallel"`. When `not shard_output and shard_qkv`, it wraps `attention.o_proj` in `GatheredInputLinear(attention.o_proj, parallel)` (`llm_inference_workshop/layers/parallel.py`), allocating writable gather buffers (`with torch.inference_mode(False):`) for `dist.all_gather`.
- Under `weight_quantization="int8"`, `quantize_model` (`llm_inference_workshop/engine/compression/weights.py`) replaces `o_proj` with `Int8Linear`, using dtype-native math and splitting output projections above 65,536 rows.
- On Apple MLX, `MLXAttention` (`llm_inference_workshop/engine/mlx_backend.py`) builds `self.o_proj = MLXLinear(self.query_width, config.hidden_size, ...)`, and `validate_mlx_options` requires `output_projection == "dense"`.

## Try It in the Workshop

1. **Web Playground (Single Device & Multi-Rank):**
   - On one GPU, MPS, MLX, or CPU, launch `configs/qwen3.xml`, `configs/qwen3-graph-optimized.xml`, `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml`:
     ```bash
     python -m llm_inference_workshop.web --config configs/qwen3.xml
     ```
     Click **Output projection** under **Model execution** -> **Transformer block · repeated per layer** and verify **Dense linear** is active.
   - To compare **Dense linear** (`GatheredInputLinear` fallback) against **Row parallel** under multi-rank execution, start two `torchrun` ranks:
     ```bash
     torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
     ```
     Run once to warm up, switch **QKV projection** to **Tensor parallel**, and compare **Output projection** set to **Dense linear** vs. **Row parallel** in **Compare runs**.
     Observe **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** across both **Prefill** and **Decode** phase views.
2. **XML Configuration (`configs/qwen3.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>dense</input_layout>
       <embedding>dense</embedding>
       <qkv_projection>packed</qkv_projection>
       <rope>standard</rope>
       <output_projection>dense</output_projection>
       <residual_norm>separate</residual_norm>
       <mlp>separate</mlp>
       <lm_head>dense</lm_head>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Distributed Benchmark Ablation:**
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is"
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer output_projection --prompt "The capital of France is" \
     --warmup 3 --runs 10 --detailed
   ```
   Compare `baseline` (`output_projection=dense`) against `output_projection=row_parallel` on **TTFT P50**, **TPOT P50**, and **Output tok/s**.

## Constraints and Trade-offs

- **No weight or FLOP sharding on multi-GPU:** Keeping `output_projection="dense"` stores `[H, Q_w]` on every rank. Paired with `qkv_projection="tensor_parallel"`, `GatheredInputLinear` transfers `Q_w` elements per token (`all_gather`) and computes the full GEMM redundantly on every rank.
- **Required for single-device and non-tensor modes:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) requires `output_projection="dense"` for `attention="flash-graph"`, `weight_quantization="int8"`, `parallelism` in `("single-gpu", "pipeline", "expert", "context")`, and `device="mlx"` (`validate_mlx_options` in `llm_inference_workshop/engine/mlx_backend.py`).
- **Overridden by Tensor Parallelism:** `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) forces `output_projection="row_parallel"` when `parallelism="tensor"`, and `llm_inference_workshop/web/static/app.js` locks the **Output projection** selector.
- **References:**
  - Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019), https://arxiv.org/abs/1909.08053
  - PyTorch `torch.nn.Linear` documentation, https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
