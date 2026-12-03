# Tensor Parallel SwiGLU

## Overview

**Tensor Parallel SwiGLU** (`mlp="tensor_parallel"`, shown as **Tensor parallel** in the Playground) shards the entire SwiGLU MLP across `P >= 2` `torchrun` ranks using a Megatron-LM column-parallel first projection paired with a row-parallel `down_proj`. Each rank packs only its `1/P` slices of `gate_proj` and `up_proj`, evaluates `silu(gate) * up` locally with zero communication, and synchronizes once after `down_proj` via `dist.all_reduce`.

## How It Works

Because `F.silu(gate) * up` acts elementwise along the intermediate width `I` (`intermediate_size`), sharding `gate_proj` and `up_proj` along `dim=0` (`[I, H] -> [I / P, H]`) keeps each rank's intermediate activations independent until `down_proj` contracts `I / P -> H`:

```text
Replicated hidden [B, T, H]
  │
  ▼  Rank r packs: gate_up_weight = cat([shard(W_gate, 0), shard(W_up, 0)])  [2*(I/P), H]
local packed [B, T, 2*(I/P)]
  │
  ▼  _compiled_silu_and_mul (CUDA) / _silu_and_mul (zero communication)
local act [B, T, I/P]
  │
  ▼  RowParallelLinear(down_proj, input_is_sharded=True): W_down_r [H, I/P], bias on rank 0 only
partial out_r [B, T, H] ──► dist.all_reduce(SUM) ──► Replicated out [B, T, H]
```

Sharding `gate` and `up` *before* concatenation is essential: each rank must hold the matching `1/P` rows of `gate` *and* the matching `1/P` rows of `up` so elementwise multiplication aligns, whereas chunking an already-concatenated `[2 × I, H]` matrix across two ranks would give rank 0 all of `gate` and rank 1 all of `up`.

| Stage on Rank `r` | Tensor Shape | Sharding Axis | Communication |
| --- | --- | --- | --- |
| Packed `gate_up_weight` | `[2 × (I / P), H]` (`+ bias [2 × (I / P)]`) | `dim=0` (`I` split per projection) | None (replicated input) |
| SwiGLU activation | `[B, T, 2 × (I / P)]` -> `[B, T, I / P]` | `dim=-1` | None (elementwise) |
| `down_proj` weight | `[H, I / P]` (`bias` on rank 0 only) | `dim=1` (input `I` split) | None before GEMM |
| Output sync | `[B, T, H]` | Replicated across ranks | `1 × dist.all_reduce` (`SUM`) |

## Implementation in This Codebase

- `PackedSwiGLU.__init__` (`llm_inference_workshop/layers/variants.py`) takes `parallel`, slices `(gate.weight, up.weight)` (and biases if present) individually along `dim=0` via `parallel.shard(..., 0)`, concatenates them into `self.gate_up_weight` / `self.gate_up_bias`, and replaces `down_proj` with `RowParallelLinear(mlp.down_proj, parallel, input_is_sharded=True)`.
- `RowParallelLinear` (`llm_inference_workshop/layers/parallel.py`) shards `down_proj.weight` along `dim=1`, retains `down_proj.bias` only on `parallel.rank == 0`, computes `F.linear` directly on the sharded `[B, T, I / P]` activation, and reduces via `self.parallel.sum` (`dist.all_reduce`).
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) enables `PackedSwiGLU(layer.mlp, parallel)` when `options.mlp == "tensor_parallel"`.
- `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) forces `mlp="tensor_parallel"` whenever `parallelism == "tensor"`, mirrored by `tensorLayers` and `syncTensor` in `llm_inference_workshop/web/static/app.js`.

## Try It in the Workshop

1. **Web Playground (2+ `torchrun` Ranks):** Launch two ranks using `<device>cuda</device>` in `configs/qwen3.xml` (without `:index`):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run a prompt twice under **Separate gate + up** or **Packed gate + up** for a warm baseline.
   Click **SwiGLU MLP** under **Model execution** -> **Transformer block · repeated per layer** and switch to **Tensor parallel** (or switch **Parallelism** to **Tensor parallel** to shard the full block).
   Re-run and inspect **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** in **Compare runs** (`Peak memory` sums allocations across active ranks, while per-rank MLP weights shrink to `1/P`).
2. **XML Snippet (Derived from `configs/qwen3.xml` for 2+ Ranks):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <mlp>tensor_parallel</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Distributed Benchmark Ablation:**
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.cli --config path/to/qwen3-tp-mlp.xml \
     --prompt "The capital of France is"
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer mlp --prompt "The capital of France is" \
     --warmup 3 --runs 10 --detailed
   ```
   Or benchmark `packed` vs. `tensor_parallel` against the running 2-rank web server via `bench.py`:
   ```bash
   python bench.py --compare-serving --backends workshop --workshop-url http://127.0.0.1:8765 \
     --config configs/qwen3.xml --selection 'packed:mlp=packed' --selection 'tp-mlp:mlp=tensor_parallel' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```

## Constraints and Trade-offs

- **Multi-rank launch and divisibility:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) and `TensorParallel.__init__` require `torchrun` with `world_size >= 2`, and `intermediate_size` must divide evenly by `world_size` (`TensorParallel.shard` raises `ValueError` otherwise). Single-rank Playground launches disable **Tensor parallel** with `(2+ ranks)`.
- **Incompatible engine options:** `InferenceEngine.validate` rejects `mlp="tensor_parallel"` with `attention="flash-graph"`, `weight_quantization="int8"`, `parallelism` in `("context", "pipeline", "expert")`, and `device="mlx"` (`validate_mlx_options` allows only `"separate"` and `"packed"`).
- **Dense models only:** `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) rejects `mlp != "separate"` on `qwen3_moe` checkpoints—use **Expert Parallel** (`parallelism="expert"`) to distribute MoE experts instead.
- **Synchronization floor on small models:** Each layer adds one `dist.all_reduce` on `[B, T, H]`; for small models (`Qwen/Qwen3-0.6B`) at `batch=1` over PCIe or CPU Gloo, communication latency can outweigh compute savings during decode.
- **Isolated vs. full tensor parallelism:** `mlp="tensor_parallel"` can be toggled independently of **QKV projection** when **Parallelism** is **Single device** under `torchrun`, letting you measure MLP sharding alone before locking all five layer options with **Parallelism** -> **Tensor parallel**.
- **Bias placement:** When `config.mlp_bias` is true (as on architectures with MLP bias), `PackedSwiGLU` shards `gate.bias` and `up.bias` along `dim=0` (`[2 × (I / P)]`) while `RowParallelLinear` preserves `down_proj.bias` on `rank == 0` only so `dist.all_reduce` sums the bias once.
- **References:**
  - Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019), https://arxiv.org/abs/1909.08053
  - Shazeer, *GLU Variants Improve Transformer* (2020), https://arxiv.org/abs/2002.05202
