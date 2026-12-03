# Tensor Parallel QKV

## Overview

Tensor-parallel QKV (`"tensor_parallel"`) shards the packed Q, K, and V weights
column-wise across `P` distributed ranks so each rank computes `1 / P` of the attention
heads in a single local GEMM. Because attention heads operate independently, Q/K RMSNorm,
RoPE, KV cache storage, and attention all stay rank-local with zero inter-rank
communication until `o_proj`.

Rather than naively slicing `[W_Q; W_K; W_V]` across ranks, `QKVParallelLinear` shards
each of `W_Q`, `W_K`, and `W_V` individually before re-packing per rank, keeping GQA query
heads aligned with their corresponding KV head groups.

## How It Works

Given `P = world_size` ranks, `QKVParallelLinear` splits the packed parameter along
`dim=0` by `(query_width, kv_width, kv_width)`, extracts shard `r` of each component, and
re-concatenates `[W_Q_r; W_K_r; W_V_r]`:

```text
Replicated normalized hidden [B, T, D_model]
   │
   ├─► Rank 0: W_qkv_0 [(H_q/P + 2*H_kv/P)*D_head, D_model] ──► Q_0, K_0, V_0 ──► local KV cache & attn (1/P)
   └─► Rank 1: W_qkv_1 [(H_q/P + 2*H_kv/P)*D_head, D_model] ──► Q_1, K_1, V_1 ──► local KV cache & attn (1/P)
                                                                                         │
   ├─ output_projection == "row_parallel":  RowParallelLinear(o_proj) ──► 1 × AllReduce ─┤
   └─ output_projection == "dense":         GatheredInputLinear(o_proj) -> AllGather ────┘
```

On `Qwen/Qwen3-0.6B` (`16` query heads, `8` KV heads, `head_dim=128`) at `P = 2`, each
rank holds `8` query heads (`1024`) and `4` KV heads (`512`), halving both QKV weight
memory and per-rank KV cache storage.

| Property | Packed QKV (`1` rank) | Tensor Parallel QKV (`P` ranks) |
| --- | --- | --- |
| Weight shape per rank | `[query_width + 2*kv_width, D_model]` | `[(query_width + 2*kv_width) / P, D_model]` |
| Heads computed per rank | `H_q` query, `H_kv` KV | `H_q / P` query, `H_kv / P` KV |
| Collectives inside QKV | `0` | `0` (`hidden` is already replicated) |
| KV cache memory per rank | Full `H_kv` heads | `1 / P` of `H_kv` heads |
| Downstream `o_proj` collective | `0` | `1 × AllReduce` (`row_parallel`) or `1 × AllGather` (`dense`) |

## Implementation in This Codebase

- Column-parallel module (`llm_inference_workshop/layers/parallel.py`):
  `QKVParallelLinear.__init__` validates `any(width // head_dim % parallel.size for width
  in packed.widths)` (requiring both `num_attention_heads` and `num_key_value_heads` to
  divide evenly by `world_size`), sets `self.widths = tuple(width // parallel.size for
  width in packed.widths)`, and invokes `_pack_shards` to split `(W_Q, W_K, W_V)` along
  `dim=0`, shard each slice, and concatenate rank `r`'s packed weight (and optional bias).
  `forward` runs `F.linear(hidden, self.weight, self.bias).split(self.widths, dim=-1)`.
- Loading guard & variant wiring (`llm_inference_workshop/layers/transformer.py`,
  `llm_inference_workshop/engine/decoding/greedy.py`,
  `llm_inference_workshop/layers/variants.py`): Constructing `GroupedQueryAttention`
  directly with `QKVProjection.TENSOR_PARALLEL` raises `ValueError("load tensor-parallel
  QKV using an EngineConfig")`. Instead, `load_model` temporarily loads `"packed"`, and
  `configure_layers` replaces `attention.qkv_proj` with `QKVParallelLinear`.
- Downstream `o_proj` handling (`llm_inference_workshop/layers/variants.py`): When
  `output_projection == "row_parallel"`, `configure_layers` builds
  `RowParallelLinear(attention.o_proj, parallel, input_is_sharded=True)` (`1 × AllReduce`).
  When `output_projection == "dense"`, it wraps `attention.o_proj` in
  `GatheredInputLinear` (`dist.all_gather` before dense linear).
- Engine & UI wiring (`llm_inference_workshop/engine/runner.py`,
  `llm_inference_workshop/web/static/app.js`): `InferenceEngine.effective_options` selects
  `qkv_projection="tensor_parallel"` under `parallelism == "tensor"`, and `app.js` locks
  **QKV projection** to **Tensor parallel**.

## Try It in the Workshop

1. Launch the Playground across two ranks with `torchrun` (`configs/qwen3.xml` on 2+ CUDA
   GPUs via NCCL, or `configs/qwen3-cpu.xml` on CPU via Gloo):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. In **Model execution** -> **Transformer block · repeated per layer**, click **QKV
   projection** and select **Tensor parallel** (pair with **Output projection** -> **Row
   parallel**, or set **Parallelism** -> **Tensor parallel** to coordinate all TP layers).
   Run your prompt twice and compare against **Packed QKV** in **Compare runs**.
3. Test via XML + `torchrun` or run a two-rank ablation in `bench.py` (`baseline` is
   `separate`, alongside `packed` and `tensor_parallel`):
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <qkv_projection>tensor_parallel</qkv_projection>
       <output_projection>row_parallel</output_projection>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer qkv_projection --prompt "The capital of France is" \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Observe `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: notice that ablating
   `qkv_projection` without `row_parallel` inserts `GatheredInputLinear` (`AllGather`) at
   `o_proj`, whereas pairing both replaces `AllGather` with one `AllReduce`.

## Constraints and Trade-offs

- **Head divisibility**: `QKVParallelLinear` (`llm_inference_workshop/layers/parallel.py`)
  requires both `num_attention_heads % world_size == 0` and `num_key_value_heads %
  world_size == 0` (`Qwen/Qwen3-0.6B` with `16` Q heads and `8` KV heads supports `2`,
  `4`, or `8` ranks, not `16`).
- **Engine & backend rules**: `InferenceEngine.validate`
  (`llm_inference_workshop/engine/runner.py`) requires `torchrun` (`world >= 2`) and
  forbids combining `"tensor_parallel"` with `flash-graph`, `context`, `pipeline`,
  `expert`, or `weight_quantization="int8"`. `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) rejects `"tensor_parallel"`. `app.js`
  disables it as `(2+ ranks)` on 1 rank and `(PyTorch only)` on MLX.
- **Trade-offs**: Column-parallel QKV cuts per-GPU projection weights, attention FLOPs, and
  KV cache memory by `P`x with zero communication prior to attention. On small models at
  `B = 1` decode, downstream collective synchronization can exceed the compute savings.
- **References**: Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* (arXiv:1909.08053); Ainslie et al., *GQA: Training
  Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (EMNLP 2023).
