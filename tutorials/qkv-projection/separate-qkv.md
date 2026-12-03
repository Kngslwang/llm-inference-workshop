# Separate QKV

## Overview

Separate QKV keeps `q_proj`, `k_proj`, and `v_proj` as three independent `nn.Linear`
projections inside every attention block. It matches standard HuggingFace SafeTensors
checkpoints directly without concatenating weights at load time, serving as the baseline
`qkv_projection` layout in `LAYER_CHOICES` (`"separate"`).

Because all three projections multiply the exact same normalized `hidden` tensor, keeping
them separate trades higher kernel launch counts and repeated HBM reads of `hidden` for
independent per-projection weight management and quantization granularity.

## How It Works

Each decoder block passes the normalized hidden state (`[B, T, D_model]` dense or
`[1, T_total, D_model]` packed) through three sequential linear layers sized by
Grouped-Query Attention (GQA) dimensions `query_width = H_q * D_head` and `kv_width =
H_kv * D_head`:

```text
hidden [..., D_model]   (D_model = 1024 on Qwen/Qwen3-0.6B)
   ├──► q_proj [2048, 1024]  (16 Q heads * 128)  ──► Q [..., 2048]
   ├──► k_proj [1024, 1024]  ( 8 K heads * 128)  ──► K [..., 1024]
   └──► v_proj [1024, 1024]  ( 8 V heads * 128)  ──► V [..., 1024]
          │
          ▼  _split_heads -> [B, H, T, 128] -> optional Q/K RMSNorm -> RoPE
```

| Property | Separate QKV (`Qwen/Qwen3-0.6B`, `L=28`) | Packed QKV (`Qwen/Qwen3-0.6B`, `L=28`) |
| --- | --- | --- |
| Linear modules per layer | 3 (`q_proj`, `k_proj`, `v_proj`) | 1 (`qkv_proj`) |
| GEMM launches per forward | `3 * L` (`84` kernels) | `1 * L` (`28` kernels) |
| Reads of `hidden` from HBM | `3` reads per layer | `1` read per layer |
| Output tensor layout | Three distinct contiguous tensors | One `[..., 4096]` tensor split into views |
| Weight memory footprint | `4096 * 1024` params/layer | Identical (`4096 * 1024` params/layer) |

Notice that in `Qwen/Qwen3-0.6B`, `query_width` (`2048`) is double `hidden_size` (`1024`)
because `16 * 128 = 2048`, while `kv_width` is `8 * 128 = 1024`.

## Implementation in This Codebase

- Attention module (`llm_inference_workshop/layers/transformer.py`):
  `GroupedQueryAttention.__init__` computes `query_width` and `kv_width`, and under
  `QKVProjection.SEPARATE` constructs `self.q_proj`, `self.k_proj`, and `self.v_proj`. In
  `forward`, it evaluates `(self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden))`
  prior to `_split_heads`.
- Checkpoint loader (`llm_inference_workshop/models/checkpoint.py`): `load_weights` copies
  `model.layers.{i}.self_attn.{q,k,v}_proj.weight` (and optional `.bias`) directly into the
  three module parameters without slicing or concatenating.
- INT8 weight quantization (`llm_inference_workshop/engine/compression/weights.py`):
  `quantize_model` converts `q_proj`, `k_proj`, and `v_proj` into three distinct
  `Int8Linear` modules (`widths=None`), each with its own `WeightRows` scales and values.
- Apple MLX (`llm_inference_workshop/engine/mlx_backend.py`): `MLXAttention` instantiates
  three `MLXLinear` layers when `packed_qkv=False`, loads their weights directly, and
  invokes all three inside `MLXAttention.project_qkv`.
- Baseline & preset (`llm_inference_workshop/config.py`,
  `configs/qwen3-graph-separate-qkv.xml`): `LAYER_CHOICES["qkv_projection"]` lists
  `"separate"` first, and `configs/qwen3-graph-separate-qkv.xml` pairs
  `<qkv_projection>separate</qkv_projection>` with `flash-graph`, `compiled` RMSNorm, and
  `fused` residual norm to isolate QKV packing.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3-graph-separate-qkv.xml` (on CUDA with FA2) or
   `configs/qwen3.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-separate-qkv.xml
   ```
2. In **Model execution** -> **Transformer block · repeated per layer**, click **QKV
   projection**, confirm **Separate Q, K, V** is active, run your prompt twice, and use
   the second warm run as your baseline in **Compare runs**.
3. Switch **QKV projection** to **Packed QKV**, run twice again, and compare **TTFT**,
   **TPOT**, and **Output throughput** (`tok/s`).
4. Run via CLI or compare separate vs. packed with `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <qkv_projection>separate</qkv_projection>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --config configs/qwen3.xml --qkv-projection both \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'separate-qkv:qkv_projection=separate' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Compare `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: under `flash-graph` decode
   (`configs/qwen3-graph-optimized.xml`), eliminating 56 extra GEMM ops reduces **TPOT P50**
   and boosts **Output tok/s**.

## Constraints and Trade-offs

- **Broad backend support**: `EngineConfig` (`llm_inference_workshop/config.py`) and
  `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) allow
  `"separate"` across CUDA, MPS, MLX, and CPU, as well as `flash-graph`, `int8` weight
  quantization, and `pipeline` / `context` / `expert` parallelism.
- **Default note**: Although `LAYER_CHOICES["qkv_projection"][0]` is `"separate"` (the
  baseline in `bench.py --ablate-layer qkv_projection`), `EngineConfig.qkv_projection`
  defaults to `QKVProjection.PACKED` (`"packed"`).
- **Trade-offs**: Separate projections align 1-to-1 with HuggingFace checkpoints and isolate
  Q, K, and V into separate `Int8Linear` modules, at the expense of `3x` GEMM kernel
  launches and `3x` repeated reads of `hidden` from memory per layer.
- **References**: Vaswani et al., *Attention Is All You Need* (NeurIPS 2017); Ainslie et
  al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints* (EMNLP 2023); NVIDIA cuBLAS Matrix Multiplication Performance Guide.
