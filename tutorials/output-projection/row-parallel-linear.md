# Row Parallel Linear

## Overview

**Row Parallel Linear** (`output_projection="row_parallel"`, shown as **Row parallel** in the Playground) partitions the attention output projection `o_proj` across `P >= 2` `torchrun` ranks along its input dimension (`dim=1` of the `[H, Q_w]` weight matrix). When paired with **Tensor parallel** QKV projections (`qkv_projection="tensor_parallel"`), each rank projects only its local attention head slice with `1/P` of the weights and GEMM FLOPs, then sums partial outputs once across ranks via `dist.all_reduce`.

## How It Works

In PyTorch `nn.Linear`, `o_proj.weight` has shape `[H, Q_w]` (`out_features = hidden_size`, `in_features = num_attention_heads × head_dim`), so `W_o^T` has shape `[Q_w, H]`. Slicing `weight` along `dim=1` divides `W_o^T` row-wise across ranks `r = 0, ..., P - 1`:

```text
Rank r holds: W_r of shape [H, Q_w / P], bias b (on rank 0 only; None on rank > 0)

Path A (qkv_projection = tensor_parallel, input_is_sharded = True):
  local attended_r ─► X_r [B, T, Q_w / P]  (head-sharded attention output)
                          │
                          ▼  F.linear(X_r, W_r, b_r)
                       Y_r [B, T, H]  ──► dist.all_reduce(SUM) ──► Y [B, T, H] (replicated)

Path B (qkv_projection = separate or packed, input_is_sharded = False):
  replicated X [B, T, Q_w] ─► shard(X, -1) ─► X_r [B, T, Q_w / P] ─► F.linear ─► all_reduce ─► Y
```

Because `X @ W_o^T + b = sum_r (X_r @ W_r^T) + b`, placing `bias` solely on `rank == 0` avoids multiplying the bias vector by `P` during `dist.all_reduce`.

| Configuration | `input_is_sharded` | `o_proj` Weight per Rank | Collective Op | Purpose |
| --- | --- | --- | --- | --- |
| `qkv=tensor_parallel`, `output=row_parallel` | `True` | `[H, Q_w / P]` | `all_reduce` (`[B, T, H]`) | Standard Megatron-LM attention pair |
| `qkv=packed`/`separate`, `output=row_parallel` | `False` | `[H, Q_w / P]` | `all_reduce` (`[B, T, H]`) | Isolates `o_proj` sharding (QKV/attn replicated) |
| `qkv=tensor_parallel`, `output=dense` | N/A (`GatheredInputLinear`) | `[H, Q_w]` | `all_gather` (`[B, T, Q_w]`) | Baseline showing unsharded `o_proj` redundancy |

## Implementation in This Codebase

- `RowParallelLinear` (`llm_inference_workshop/layers/parallel.py`) slices `linear.weight` with `parallel.shard(linear.weight, 1)` (requiring `Q_w % P == 0`), retains `linear.bias` only when `parallel.rank == 0`, and in `forward` consumes `hidden` directly if `self.input_is_sharded` else calls `self.parallel.shard(hidden, -1)` before returning `self.parallel.sum(F.linear(local, self.weight, self.bias))`.
- `TensorParallel` (`llm_inference_workshop/layers/parallel.py`) enforces `dist.is_initialized() and dist.get_world_size() >= 2`, provides `shard(tensor, dim)` via `tensor.chunk(self.size, dim=dim)[self.rank]`, and implements `sum` with `dist.all_reduce(tensor)`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) replaces `attention.o_proj` with `RowParallelLinear(attention.o_proj, parallel, input_is_sharded=shard_qkv)` whenever `options.output_projection == "row_parallel"`.
- `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) locks `output_projection="row_parallel"` when `parallelism == "tensor"`, mirrored by `tensorLayers` and `syncTensor` in `llm_inference_workshop/web/static/app.js`.

## Try It in the Workshop

1. **Web Playground (2+ `torchrun` Ranks):** Launch two ranks with `<device>cuda</device>` in `configs/qwen3.xml` (without `:index`):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run a prompt twice under **Dense linear** to obtain a warm baseline.
   Click **Output projection** under **Model execution** -> **Transformer block · repeated per layer** and select **Row parallel** (pair it with **QKV projection** -> **Tensor parallel** to avoid slicing replicated attention outputs).
   Re-run and inspect **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** in **Compare runs** (`Peak memory` reports the sum across all active ranks, while each GPU stores `1/P` of `o_proj`).
2. **XML Snippet (Derived from `configs/qwen3.xml` for 2+ Ranks):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <qkv_projection>tensor_parallel</qkv_projection>
       <output_projection>row_parallel</output_projection>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Distributed Benchmark Ablation:**
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.cli --config path/to/qwen3-row-o.xml \
     --prompt "The capital of France is"
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer output_projection --prompt "The capital of France is" \
     --warmup 3 --runs 10 --detailed
   ```
   Or benchmark pairs against the running 2-rank Playground server via `bench.py`:
   ```bash
   python bench.py --compare-serving --backends workshop --workshop-url http://127.0.0.1:8765 \
     --config configs/qwen3.xml \
     --selection 'tp-qkv-dense-o:qkv_projection=tensor_parallel' \
     --selection 'tp-qkv-row-o:qkv_projection=tensor_parallel,output_projection=row_parallel' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Compare `tp-qkv-dense-o` (`GatheredInputLinear`) vs. `tp-qkv-row-o` (`RowParallelLinear`) across **TTFT P50**, **TPOT P50**, **Output tok/s**, and **E2E P99**.
   Note that in **Performance**, `GpuMemory` sums allocated bytes across all active CUDA ranks (`dist.reduce` in `llm_inference_workshop/web/inference.py`), so per-GPU savings show up directly when inspecting `nvidia-smi` per rank.

## Constraints and Trade-offs

- **Multi-rank launch and divisibility:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) and `TensorParallel.__init__` reject `world_size < 2`, and `app.js` disables **Row parallel** with `(2+ ranks)`. `query_width` (`num_attention_heads × head_dim`) must divide evenly by `world_size`.
- **Forbidden engine modes:** `InferenceEngine.validate` rejects `output_projection="row_parallel"` with `attention="flash-graph"`, `weight_quantization="int8"`, `parallelism` in `("context", "pipeline", "expert")`, and `device="mlx"` (`validate_mlx_options` requires `output_projection == "dense"`).
- **Synchronization vs. sharding gains:** Isolating `row_parallel` without `tensor_parallel` QKV adds `num_hidden_layers` `all_reduce` barriers while still computing full QKV and attention on every rank; pairing it with `tensor_parallel` QKV eliminates `GatheredInputLinear` and cuts attention FLOPs and KV cache per GPU by `1/P`.
- **References:**
  - Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019), https://arxiv.org/abs/1909.08053
  - PyTorch Distributed `torch.distributed` documentation, https://docs.pytorch.org/docs/stable/distributed.html
