# INT8 Weights

## Overview

INT8 weight compression (`weight_quantization="int8"`) applies post-load symmetric per-row weight-only quantization to every `nn.Linear` and `nn.Embedding` module.
Weights are stored as `torch.int8` with one `torch.float32` scale factor per output row while activations stay in floating point, cutting weight memory roughly in half relative to BF16/FP16 (~4× vs. FP32).

## How It Works

`quantize_model(model)` converts weights on CPU before `model.to(device)`.
For each tensor of shape `(out_features, in_features)` (or `(vocab_size, hidden_size)` for embeddings), `quantize(tensor)` in `llm_inference_workshop/engine/compression/kv.py` computes per-row symmetric scales along `dim=-1`:

```text
data   = weight.detach().float()
scale  = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
values = (data / scale).round().clamp(-127, 127).to(torch.int8)
dequantize(values, scale, dtype) = (values.float() * scale).to(dtype)
```

For a row of width `K`, BF16 requires `2K` bytes whereas `WeightRows` uses `K + 4` bytes (`values` in `int8` + `scales` in `float32`), saving `(K - 4) / (2K)` (~49.8% when `K = 1024`).

```text
Load SafeTensors (CPU) ─► quantize_model(model)
                             ├─ by_weight[id(w)] deduplicates tied embed_tokens & lm_head
                             ├─ nn.Embedding ─► Int8Embedding (row gather -> dequantize)
                             └─ nn.Linear / PackedQKVLinear ─► Int8Linear
                                  └─ forward(): split rows by chunk=8192 -> dequantize -> F.linear
```

`Int8Linear.forward(hidden)` processes rows in slices of `chunk = 8192` so a large vocabulary `lm_head` (`vocab_size = 151936` on `Qwen/Qwen3-0.6B`) never dequantizes its entire floating-point matrix at once; each slice dequantizes to `hidden.dtype`, runs `F.linear`, and concatenates along `dim=-1` (splitting by `self.widths` when wrapping `PackedQKVLinear`).

## Implementation in This Codebase

- `llm_inference_workshop/engine/compression/__init__.py`: stores `CompressionConfig(weight_quantization="int8")`.
- `llm_inference_workshop/engine/compression/weights.py`: implements `WeightRows`, `Int8Linear`, `Int8Embedding`, and `quantize_model()` (deduplicating tied weights via `by_weight = {}` while keeping `original_parameters` alive until all aliases resolve).
- `llm_inference_workshop/engine/compression/kv.py`: defines the shared `quantize()` and `dequantize()` helpers used for both weights and KV cache tensors.
- `llm_inference_workshop/engine/decoding/greedy.py`: `load_model()` runs `quantize_model(model)` before transferring the model to `device` (or `place_pipeline`) and skips re-tying `lm_head.weight = embed_tokens.weight` since `WeightRows` is already shared.
- `llm_inference_workshop/web/inference.py`: includes `weight_quantization` in `InferenceService.prepare()`'s `model_key` so toggling weight quantization triggers a model reload.

## Try It in the Workshop

Launch the Web Playground with `configs/qwen3.xml` (which already uses `mlp=separate` and `parallelism=single-gpu`; `configs/qwen3-cpu.xml` works on CPU):

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Run twice with **Weight compression** on **Original precision** (keep the second warm run as baseline).
2. Under **Batch construction & model runner**, click **Weight compression** -> **INT8 weights**.
3. Click **Run inference** (the UI shows `"Loading selected layers…"` while quantizing on CPU and moving `int8` buffers to device), run a second warm pass, and inspect **Compare runs**.

To configure INT8 weights via XML (for `llm-inference-workshop --config ...`) or compare GPU memory and speed via `bench.py`:

```xml
<llm-inference-workshop>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <weight_quantization>int8</weight_quantization>
    <mlp>separate</mlp>
    <max_new_tokens>64</max_new_tokens>
</llm-inference-workshop>
```

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3.xml \
  --selection 'int8-weights:weight_quantization=int8' \
  --prompt "The capital of France is" \
  --output-tokens 64 --warmup 2 --runs 5 --gpu-metrics-device 0 --detailed
```

Note that `bench.py --config` without `--compare-serving` rejects non-default `compression` via `require_layer_runtime()`, and starting from a `mlp=packed` preset like `configs/qwen3-mps.xml` requires passing `mlp=separate,weight_quantization=int8` in `--selection`.
Compare against **Original precision**:
- **Peak memory / Mean memory**: drops sharply (~45–50% weight savings vs. BF16; ~75% vs. FP32 on CPU).
- **TTFT / TPOT**: increases because this reference PyTorch path dequantizes `int8` weights to `hidden.dtype` before calling `F.linear` rather than executing fused W8A16 GEMM kernels.
- **reused_tokens**: unaffected (`0` unless **Prefix reuse** is enabled).

## Constraints and Trade-offs

- **Layer & parallelism restrictions (`llm_inference_workshop/engine/runner.py`)**: `InferenceEngine.validate()` enforces `INT8 weights require unsharded layers and a separate gate/up MLP`, rejecting `parallelism=tensor`, `parallelism=expert`, any `tensor_parallel`/`vocab_parallel`/`row_parallel` layer selection, and `mlp=packed` (`pipeline` placement remains allowed). `attention=flash-graph` also forbids `weight_quantization`.
- **MLX & UI enforcement (`llm_inference_workshop/engine/mlx_backend.py`, `llm_inference_workshop/web/static/app.js`)**: MLX rejects `weight_quantization="int8"` (`"PyTorch only"` in the Playground dropdown). Selecting **INT8 weights** in the UI while `flash-graph` is active downgrades **Attention backend** to `flash`.
- **Trade-off**: halves resident weight memory (while bounding peak LM-head dequantization via `chunk = 8192`) with minor rounding error, at the cost of extra per-forward dequantization work and incompatibility with `PackedSwiGLU` and CUDA graphs.
- **References**:
  - Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (NeurIPS 2022).
  - Lin et al., *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration* (MLSys 2024).
