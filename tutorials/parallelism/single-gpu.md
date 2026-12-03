# Single GPU

## Overview

**Single GPU** (`parallelism="single-gpu"`, shown as **Single device** in the Playground) runs the entire model, KV cache, prefix index, and scheduler inside one process on one target device (`cuda`, `mps`, `mlx`, or `cpu`). With zero inter-process communication or `torch.distributed` barriers, it provides the lowest launch overhead for models that fit on one accelerator and is the only mode compatible with CUDA graph capture (`flash-graph`), paged KV allocation (`paged`), INT8 compression (`int8`), Apple MPS, and native Apple MLX.

## How It Works

Every request in `InferenceEngine` (or `MLXInferenceEngine` on Apple Silicon) runs its complete forward pass—from `embed_tokens` through all `num_hidden_layers` transformer blocks to `lm_head` and greedy `argmax`—on a single device without collective synchronization:

```text
Prompts ─► BatchScheduler (static | continuous | cache-aware)
                │
                ▼
         Single Device (CUDA GPU / Apple MPS / Apple MLX / CPU):
           embed_tokens [V, H] ─► N × DecoderLayer (full Q/K/V, full KV cache, full MLP)
                                ─► norm ─► lm_head ─► greedy argmax ─► token stream
```

Because `WORLD_SIZE <= 1` and no layer sharding flags are set, `InferenceEngine._step` skips `dist.broadcast`, and `GpuMemory` records memory directly from that single device (`torch.cuda.max_memory_allocated`, sampled `torch.mps.current_allocated_memory`, or `mx.get_peak_memory`).

| Property | Single Device (`single-gpu`) | Multi-Device Strategies (`tensor`, `pipeline`, `expert`, `context`) |
| --- | --- | --- |
| Process launch | Normal Python / CLI (`WORLD_SIZE == 1`) | `torchrun --nproc_per_node=P` (or single-process 2+ GPUs for `pipeline`) |
| Collectives per step | None (`0` barriers, `0` host copies) | `all_reduce` / `all_gather` / `stage_transfer` / `broadcast` |
| CUDA graphs (`flash-graph`) | Supported (`decoder` and `greedy` scope) | Rejected by `InferenceEngine.validate` |
| Quantization (`int8` weights/KV) | Supported (PyTorch CUDA / MPS / CPU) | Rejected with `tensor`/`expert` weights or `context` KV |
| Apple Silicon (`mps`, `mlx`) | Supported (`MLXInferenceEngine` requires `single-gpu`) | Rejected (`mps` and `mlx` support single device only) |

## Implementation in This Codebase

- `ParallelismStrategy.SINGLE_GPU` (`llm_inference_workshop/engine/parallelism/__init__.py`) defines `"single-gpu"`, which `EngineConfig` (`llm_inference_workshop/config.py`) uses by default.
- `inference_device` (`llm_inference_workshop/engine/parallelism/runtime.py`) resolves `"auto"` (preferring CUDA, then MPS, else CPU), returns `MLX_DEVICE` when `name == "mlx"`, and skips `dist.init_process_group` when `WORLD_SIZE <= 1`.
- `InferenceEngine.requires_distributed` (`llm_inference_workshop/engine/runner.py`) returns `False` when `parallelism == "single-gpu"` and `sharded_layers(options)` is `False`, keeping `InferenceEngine._step` free of `dist.broadcast`.
- `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) enables `AttentionBackend.FLASH_GRAPH` (`GraphDecoder` in `llm_inference_workshop/engine/decoding/cuda_graph.py`), `PagedKVCache`, prefix reuse, and `int8` compression under `single-gpu`.
- `validate_mlx_options` (`llm_inference_workshop/engine/mlx_backend.py`) locks `parallelism == "single-gpu"` for `MLXInferenceEngine`.

## Try It in the Workshop

1. **Web Playground:** Launch any single-device XML preset (or omit `--config` to auto-select optimized CUDA graphs when FlashAttention 2 is installed):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
   Try `configs/qwen3.xml` (eager CUDA), `configs/qwen3-paged.xml` (paged KV + radix prefix reuse), `configs/qwen3-mps.xml` (Apple MPS), `configs/qwen3-mlx.xml` (Apple MLX), or `configs/qwen3-cpu.xml` (CPU).
   Under **Batch construction & model runner**, click **Parallelism** and verify **Single device** is selected.
   Toggle **Prefill** and **Decode** views, run prompts twice for warm metrics, and observe **TTFT**, **TPOT**, **Output throughput**, **Peak memory**, and **Mean memory** in **Performance** and **Compare runs** (GPU memory telemetry displays `—` on CPU).
2. **XML Preset Example (`configs/qwen3-paged.xml`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <scheduler>cache-aware</scheduler>
       <kv_cache>paged</kv_cache>
       <prefix>radix</prefix>
       <attention>paged</attention>
       <max_batch_size>4</max_batch_size>
       <page_size>16</page_size>
       <max_cache_pages>512</max_cache_pages>
       <prefill_chunk_size>256</prefill_chunk_size>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI, Layer Ablation & Tuning:**
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --device auto --prompt "The capital of France is"
   python bench.py --config configs/qwen3.xml --ablate-layer all --prompt "The capital of France is" --warmup 3 --runs 10 --detailed
   python tune.py --config configs/qwen3-mps.xml --device mps
   ```
   To compare eager single-GPU execution against the fastest CUDA graph preset on one GPU:
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml \
     --selection 'graph-opt:input_layout=packed,qkv_projection=packed,rope=cached-fused,rms_norm=compiled,residual_norm=fused,mlp=packed,attention=flash-graph' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed --gpu-metrics-device 0
   ```

## Constraints and Trade-offs

- **Single-device memory limit:** All weights (`embed_tokens`, `num_hidden_layers`, `lm_head`) and the entire KV cache reservation (`max_cache_pages` / `ContiguousKVCache` / `GraphDecoder.storage`) must fit on one device. Use `weight_quantization="int8"` / `kv_cache_quantization="int8"` to shrink memory on one device, or switch to `tensor`, `pipeline`, `expert`, or `context` when scaling across multiple GPUs.
- **Layer-level sharding overrides `single-gpu`:** Setting any `PARALLEL_LAYER_VALUES` choice (`vocab_parallel`, `tensor_parallel`, or `row_parallel`) while leaving `parallelism="single-gpu"` causes `InferenceEngine.requires_distributed` to return `True` and fails `InferenceEngine.validate` unless running with 2+ `torchrun` ranks.
- **CPU telemetry limitation:** `GpuMemory` (`llm_inference_workshop/web/inference.py`) tracks `"cuda"`, `"mps"`, and `"mlx"` allocations only; **Peak memory** and **Mean memory** display `—` on CPU.
- **References:**
  - PyTorch CUDA Graphs documentation, https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
  - Qwen Team, *Qwen3 Technical Report* (2025), https://arxiv.org/abs/2505.09388
