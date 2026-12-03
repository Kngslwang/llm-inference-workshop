# Packed QKV

## Overview

Packed QKV concatenates `q_proj`, `k_proj`, and `v_proj` along the output-channel
dimension into a single `PackedQKVLinear` projection. It is the default `qkv_projection`
policy in `EngineConfig` (`"packed"`), collapsing three separate QKV GEMMs per decoder
block into one wider matrix multiplication followed by zero-copy tensor splits.

Because `Q`, `K`, and `V` share the exact same normalized input `hidden`, packing them
eliminates two redundant HBM reads of `hidden` per layer, cuts QKV launch count by `3x`,
and gives cuBLAS and Metal wider output tiles during bandwidth-bound decode.

## How It Works

Given `query_width = H_q * D_head` and `kv_width = H_kv * D_head`, `PackedQKVLinear`
stacks `[W_Q; W_K; W_V]` into one `[query_width + 2 * kv_width, D_model]` weight matrix
and splits the linear output along the last dimension:

```text
hidden [..., D_model]   (read ONCE from HBM per decoder block)
   │
   ▼  1 × GEMM with W_qkv [4096, 1024]  (Qwen3-0.6B: 2048 + 1024 + 1024)
qkv_out [..., 4096]
   │
   ▼  .split((2048, 1024, 1024), dim=-1)   (zero-copy strided views)
Q [..., 2048] ,  K [..., 1024] ,  V [..., 1024] ──► _split_heads ──► Q/K norm + RoPE
```

| Property | Separate QKV (`3` GEMMs/layer) | Packed QKV (`1` GEMM/layer) |
| --- | --- | --- |
| Weight shape | `[query_width, H]`, `[kv_width, H]`, `[kv_width, H]` | `[query_width + 2 * kv_width, H]` |
| GEMMs per pass (`Qwen3-0.6B`, `L=28`) | `84` launches | `28` launches (`3x` fewer) |
| HBM reads of `hidden` per layer | `3` reads | `1` read |
| Output split cost | None | Zero-copy `split(self.widths, dim=-1)` |
| SafeTensors weight loading | Direct parameter copy | In-place `split(module.widths, dim=0)` copy |

During decode (`M = B` small), issuing one `[B, 1024] @ [1024, 4096]` GEMM instead of
three narrower matmuls improves Tensor Core / SIMD occupancy and trims launch overhead—most
noticeably when CUDA graphs (`flash-graph`) or Apple MLX remove surrounding Python overhead.

## Implementation in This Codebase

- Packed projection (`llm_inference_workshop/layers/projection.py`): `PackedQKVLinear`
  subclasses `nn.Linear(input_width, query_width + 2 * kv_width, bias=bias)`, stores
  `self.widths = (query_width, kv_width, kv_width)`, and returns
  `super().forward(hidden).split(self.widths, dim=-1)`.
- Attention wiring (`llm_inference_workshop/layers/transformer.py`):
  `GroupedQueryAttention.__init__` constructs `self.qkv_proj = PackedQKVLinear(...)` when
  `qkv_projection is QKVProjection.PACKED` and calls `query, key, value =
  self.qkv_proj(hidden)` in `forward`.
- Zero-copy loader (`llm_inference_workshop/models/checkpoint.py`): `load_weights` scans
  for `PackedQKVLinear` modules and maps `q_proj`, `k_proj`, and `v_proj` keys onto
  `params[packed_name].split(module.widths, dim=0)`, loading HuggingFace SafeTensors
  directly into the contiguous packed buffer (and rejecting checkpoints mixing packed and
  separate keys).
- INT8 & MLX (`llm_inference_workshop/engine/compression/weights.py`,
  `llm_inference_workshop/engine/mlx_backend.py`): `Int8Linear` preserves `self.widths =
  linear.widths` for `PackedQKVLinear` and splits chunked dequantized outputs along
  `dim=-1`. `MLXAttention` concatenates `q_proj`, `k_proj`, `v_proj` along `axis=0` in
  `_load_mlx_weights` and unpacks via `mx.split(...)` in `project_qkv`.
- XML presets (`configs/qwen3.xml`, `configs/qwen3-cpu.xml`, `configs/qwen3-mps.xml`,
  `configs/qwen3-mlx.xml`, `configs/qwen3-graph.xml`, `configs/qwen3-graph-optimized.xml`,
  `configs/qwen3-graph-matched.xml`): All seven presets configure
  `<qkv_projection>packed</qkv_projection>`.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3-graph-optimized.xml` (or `configs/qwen3-mlx.xml`
   / `configs/qwen3-mps.xml` / `configs/qwen3.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
2. In **Model execution** -> **Transformer block · repeated per layer**, click **QKV
   projection** and verify **Packed QKV** is selected. Run your prompt twice to warm up,
   then switch **QKV projection** to **Separate Q, K, V** (baseline), run twice again,
   and inspect **Compare runs**.
3. Test via XML/CLI or benchmark packed vs. separate QKV with `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <qkv_projection>packed</qkv_projection>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'separate-qkv:qkv_projection=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   ```bash
   python bench.py --config configs/qwen3-mlx.xml --qkv-projection both \
     --prompt "The capital of France is" --output-tokens 64 --warmup 2 --runs 5
   ```
   Observe **TTFT**, **TPOT**, and **Output tok/s**: `packed` trims decode step time
   (**TPOT**) and raises **Output tok/s** when attention is fast enough not to hide GEMM
   launch latency.

## Constraints and Trade-offs

- **Backend support**: `"packed"` works on CUDA, MPS, MLX (`SUPPORTED_MLX_QKV =
  ("separate", "packed")`), and CPU, and is compatible with `flash-graph`, `int8` weight
  quantization, and `pipeline` / `context` / `expert` parallelism.
- **Tensor-parallel bridge**: In `load_model`
  (`llm_inference_workshop/engine/decoding/greedy.py`), `"tensor_parallel"` loads through
  `QKVProjection.PACKED` first before `configure_layers`
  (`llm_inference_workshop/layers/variants.py`) shards `qkv_proj` into
  `QKVParallelLinear`.
- **Trade-offs**: Packing weights improves memory locality and cuts GEMM launch count by
  `3x` with identical parameter count. The split slices share one contiguous backing tensor
  and produce non-contiguous views until `_split_heads` transposes them prior to attention.
- **References**: NVIDIA cuBLAS GEMM Optimization Guide; Shoeybi et al., *Megatron-LM:
  Training Multi-Billion Parameter Language Models Using Model Parallelism*
  (arXiv:1909.08053); Kwon et al., *Efficient Memory Management for Large Language Model
  Serving with PagedAttention* (SOSP 2023).
