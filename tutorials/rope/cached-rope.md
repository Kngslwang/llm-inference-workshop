# Cached RoPE

## Overview

**Cached RoPE** (`rope="cached"`, shown as **Cached sin/cos** in the Playground) eliminates per-step inverse-frequency exponentiation and trigonometric `cos`/`sin` evaluation by precomputing a device table across all `max_position_embeddings` positions on the first forward pass. Every subsequent prefill chunk or decode step indexes `_cosine[position_ids]` and `_sine[position_ids]` once before the layer loop. It works across CUDA, MPS, and CPU, and serves as the RoPE baseline in `configs/qwen3-graph.xml` and `configs/qwen3-mps.xml`.

## How It Works

On the first forward pass (`self._cosine is None`), `RotaryEmbedding` constructs `positions = arange(max_position_embeddings)` on `hidden.device`, calls `_angles(hidden, positions)` once in `float32` (including Llama 3.1 frequency interpolation when `rope_type == "llama3"`), and saves two non-persistent `[max_positions, D]` buffers in `hidden.dtype`:

```text
First forward step only (self._cosine is None):
  arange(max_positions) ─► _angles() ─► _cosine, _sine  [max_positions, D] in model dtype

Every subsequent forward step (Prefill [B, T] / Packed [1, sum(T_i)] / Decode [B, 1]):
  position_ids ─► (_cosine[position_ids], _sine[position_ids]) ─► (cos, sin) [B, T, D]
                        │
                        ▼
  Layer i: q_norm(q), k_norm(k) ─► apply_rotary(q, (cos, sin)) ─► apply_rotary(k, (cos, sin))
```

Inside each `GroupedQueryAttention` block, `query` (`[B, H_q, T, D]`) and `key` (`[B, H_kv, T, D]`) still execute eager `q_norm`/`k_norm` and two separate `apply_rotary` calls (`chunk`, negation, `cat`, broadcast `*`, and `+`). Only the front-of-model angle generation before layer 0 is replaced by an index lookup:

| Aspect | On-Demand RoPE (`standard`) | Cached RoPE (`cached`) |
| --- | --- | --- |
| Angle setup once per step | `arange`, FP32 `pow`, Llama 3 blend, `cos`, `sin` | `_cosine[position_ids]`, `_sine[position_ids]` |
| Static device table size | `0` bytes | `2 × max_position_embeddings × head_dim × bytes_per_elem` |
| Q/K norm per layer | Separate eager `q_norm` and `k_norm` | Separate eager `q_norm` and `k_norm` |
| Q/K rotation per layer | Separate eager `apply_rotary(q)` + `apply_rotary(k)` | Separate eager `apply_rotary(q)` + `apply_rotary(k)` |
| CUDA graph compatibility | Recomputes trig ops inside graph capture | Fixed buffer gather inside graph capture |

## Implementation in This Codebase

- `configure_layers` (`llm_inference_workshop/layers/variants.py`) sets `body.rotary_emb.use_cache = options.rope != "standard"` (`True` for `"cached"`), while leaving `attention.fuse_rotary = False` and `attention.fuse_qk_norm = False`.
- `RotaryEmbedding.__init__` (`llm_inference_workshop/layers/transformer.py`) registers non-persistent buffers (`persistent=False`) `_cosine` and `_sine`, ensuring SafeTensors checkpoint loading (`load_weights` in `llm_inference_workshop/models/checkpoint.py`) ignores these runtime-generated tables.
- `RotaryEmbedding.forward` (`llm_inference_workshop/layers/transformer.py`) populates `_cosine` and `_sine` lazily on the first invocation so the module can be initialized on CPU and moved to GPU/MPS before materializing device tables.
- `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`) slices `position_embeddings` once per step and passes `(cos, sin)` across all layers (staging only the active step slice via `stage_transfer` when `pipeline_devices` crosses GPUs).
- On Apple MLX (`llm_inference_workshop/engine/mlx_backend.py`), `validate_mlx_options` permits `rope="cached"`, while `MLXRoPE.__call__` continues using `mx.fast.rope` for `"default"` RoPE and precomputed `self.frequencies` for `"llama3"`.

## Try It in the Workshop

1. **Web Playground:** Launch either the CUDA graph baseline or Apple MPS preset (both specify `<rope>cached</rope>`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph.xml
   ```
   Or launch `configs/qwen3.xml`, run twice to record a warm baseline (`Model warm` in **Latency percentiles**), then click **Q/K norm + RoPE** under **Model execution** -> **Transformer block · repeated per layer** and switch from **Compute on demand** to **Cached sin/cos**.
   Re-run the same prompt (and optionally click **Add prompt** to inspect multi-request **Decode** steps) and compare **TTFT**, **TPOT**, **Output throughput**, and **Peak memory** in **Compare runs**.
2. **XML Configuration (`configs/qwen3-graph.xml` & `configs/qwen3-mps.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <qkv_projection>packed</qkv_projection>
       <rope>cached</rope>
       <attention>flash-graph</attention>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI, Eager Ablation & CUDA Graph Comparison:**
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --rope cached --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer rope \
     --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python bench.py --config configs/qwen3-mps.xml \
     --prompt "The capital of France is" --output-tokens 64 --warmup 2 --runs 5
   ```
   Under CUDA graphs (`configs/qwen3-graph.xml`), compare `cached` directly against `standard`:
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph.xml --selection 'on-demand:rope=standard' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Expect slightly faster **TTFT** and **TPOT** (and higher **Output tok/s**) on eager PyTorch runs, alongside a modest static **Peak memory** increase for the `_cosine` and `_sine` buffers.

## Constraints and Trade-offs

- **Memory footprint scales with `max_position_embeddings`:** `_cosine` and `_sine` allocate `2 × max_position_embeddings × head_dim × sizeof(dtype)` bytes on device on first run, regardless of `max_sequence_tokens` or actual request length.
- **Per-layer rotation stays unfused:** Caching removes trig work before layer 0, but each attention layer still executes separate `q_norm`, `k_norm`, `apply_rotary(query)`, and `apply_rotary(key)`. On CUDA, `cached-fused` and `cached-qk-fused` eliminate those per-layer kernel launch gaps.
- **Cross-backend availability:** Validated across CUDA, MPS, MLX, and CPU (`InferenceEngine.validate` and `validate_mlx_options`). Under `torchrun` tensor or context parallelism, each rank caches its own identical `_cosine` and `_sine` buffers independently on device.
- **Bitwise mathematical equivalence:** Because `_angles` computes frequencies and trig values in `float32` before casting to `hidden.dtype`, `cached` matches `standard` numerically (`tests/test_inference_cpu_mps_mlx.py` and `tests/test_challenger_regressions.py` verify parity across backends).
- **References:**
  - Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021), https://arxiv.org/abs/2104.09864
  - Llama Team, AI @ Meta, *The Llama 3 Herd of Models* (2024), https://arxiv.org/abs/2407.21783
