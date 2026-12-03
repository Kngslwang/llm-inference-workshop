# Pipeline Parallel

## Overview

**Pipeline Parallel** (`parallelism="pipeline"`, shown as **Pipeline placement** in the Playground) partitions a model's decoder blocks contiguously across two or more visible CUDA GPUs inside a **single Python process** (`torchrun` is not used). By placing subsets of layers and their per-layer KV caches on separate GPUs without `torch.distributed` collectives or head/MLP divisibility constraints, it enables running models larger than a single GPU's VRAM, trading sequential inter-GPU stage copies for simplicity.

## How It Works

`place_pipeline(model, entry_device)` constructs a GPU order starting with `entry_device` followed by remaining visible CUDA devices (`indices[:len(body.layers)]`), and assigns decoder layer `index` to `stages[index] = devices[index * len(devices) // len(body.layers)]`:

```text
GPU 0 (devices[0]):   embed_tokens, rotary_emb ─► layers [0 .. L/D - 1]
                                                       │  stage_transfer: tensor.cpu().to(gpu1)
GPU 1 (devices[1]):                             layers [L/D .. 2L/D - 1]
                                                       │  ...
GPU D-1 (stages[-1]):                           layers [...] ─► body.norm
                                                       │  stage_transfer: tensor.cpu().to(gpu0)
GPU 0 (devices[0]):                             lm_head ─► logits ─► argmax
```

Whenever `hidden.device != self.pipeline_devices[index]`, `DecoderModel.forward` transfers `hidden`, `residual` (when `residual_norm="fused"`), `position_embeddings`, `cache_position`, and `attention_mask` through `stage_transfer(tensor, device)` (`tensor.cpu().to(device)`). Each layer's KV cache entries are automatically allocated on that layer's GPU when `cache.update(key, value, layer_idx)` receives stage-local `key` and `value` tensors.

| Property | Pipeline Placement (`pipeline`) | Tensor Parallel (`tensor`) |
| --- | --- | --- |
| Process architecture | Single process (`world == 1`), `2+` CUDA GPUs | `torchrun` with `2+` ranks |
| Partition axis | Inter-layer (`layers` divided into contiguous stages) | Intra-layer (heads, MLP, vocab) |
| Communication mechanism | Host-staged `tensor.cpu().to(device)` copies | `nccl` `all_reduce` / `all_gather` |
| Concurrency | Sequential stage execution per step (no 1F1B microbatching) | Parallel GPU execution on every layer |
| Compatible features | `int8` weights & KV, `paged` KV, `apc`/`radix`, `sdpa`/`flash` | Uncompressed weights, no `flash-graph` |

## Implementation in This Codebase

- `ParallelismStrategy.PIPELINE` (`llm_inference_workshop/engine/parallelism/__init__.py`) maps to `"pipeline"`.
- `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) runs `configure_layers` and optional `quantize_model` (`weight_quantization="int8"`), then invokes `place_pipeline(model, device)` (`llm_inference_workshop/engine/parallelism/pipeline.py`).
- `place_pipeline` (`llm_inference_workshop/engine/parallelism/pipeline.py`) orders visible GPUs starting from `entry_device` (capping at `len(body.layers)` devices), places `embed_tokens`, `rotary_emb`, and `lm_head` on `devices[0]`, distributes `body.layers` across `devices`, places `body.norm` on `stages[-1]`, and attaches `body.pipeline_devices = stages` and `body.pipeline_transfer = stage_transfer`.
- `stage_transfer` (`llm_inference_workshop/engine/parallelism/pipeline.py`) copies tensors via `tensor.cpu().to(device)` so placement works reliably even without CUDA peer-to-peer (P2P) access.
- `DecoderModel.forward` and `DecoderForCausalLM.compute_logits` (`llm_inference_workshop/models/_decoder.py`) migrate activations across `pipeline_devices` and return the final hidden state to `devices[0]` before `lm_head`.
- `DecoderForCausalLM.forward_padded` and `forward_packed` (`llm_inference_workshop/models/_decoder.py`) inherit this stage routing transparently because both wrap `self.model(...)` and finish with `self.compute_logits(hidden)`.
- `InferenceService.generate` (`llm_inference_workshop/web/inference.py`) passes `self.model.model.pipeline_devices` to `GpuMemory` so **Peak memory** and **Mean memory** reflect total allocation across all participating GPUs.

## Try It in the Workshop

1. **Web Playground (Single Process, 2+ Visible CUDA GPUs):** Launch without `torchrun` on a multi-GPU CUDA machine:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run twice under **Single device** to establish a warm baseline.
   Click **Parallelism** under **Batch construction & model runner** and select **Pipeline placement**.
   Re-run the prompt across **Prefill** and **Decode** views and inspect **TTFT**, **TPOT**, **Output throughput**, **Peak memory**, and **Mean memory** in **Compare runs** (expect higher **TTFT** and **TPOT** on small models due to sequential stage execution and host-staged activation copies, while per-GPU VRAM splits across GPUs).
2. **XML Snippet (Derived from `configs/qwen3.xml` for 2+ GPUs):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <parallelism>pipeline</parallelism>
       <attention>sdpa</attention>
       <kv_cache>paged</kv_cache>
       <prefix>radix</prefix>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Serving Benchmark:**
   ```bash
   llm-inference-workshop --config path/to/qwen3-pipeline.xml --prompt "The capital of France is"
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml --selection 'pipeline:parallelism=pipeline' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
   Compare **TTFT P50**, **TPOT P50**, and **Output tok/s** against the **Single device** baseline, and verify per-GPU allocation balances across visible CUDA devices via `nvidia-smi`.

## Constraints and Trade-offs

- **Process and hardware guards:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) and `place_pipeline` require `world <= 1`, `device_type == "cuda"`, `torch.cuda.device_count() >= 2`, and `len(body.layers) >= 2`. In `llm_inference_workshop/web/static/app.js`, **Pipeline placement** is disabled with `(1 process, 2+ GPUs)` under `torchrun` or single-GPU machines.
- **Forbidden combinations:** `InferenceEngine.validate` rejects combining `pipeline` with `flash-graph` or any `PARALLEL_LAYER_VALUES` (`vocab_parallel`, `tensor_parallel`, `row_parallel`), and `validate_mlx_options` rejects it on MLX.
- **Compatible single-process optimizations:** Unlike `tensor` or `expert`, `pipeline` works with `weight_quantization="int8"` (applied before `place_pipeline` in `load_model`), `kv_cache="paged"`, `kv_cache_quantization="int8"`, and `apc`/`radix` prefix reuse.
- **Stage boundary inputs:** Whenever `hidden.device` switches between consecutive decoder stages in `DecoderModel.forward` (`llm_inference_workshop/models/_decoder.py`), `stage_transfer` also migrates `position_embeddings` (`cosine`, `sine`), `cache_position`, and `attention_mask` (if present) onto the destination stage device.
- **Host-staged copy latency:** Because `stage_transfer` copies via CPU (`tensor.cpu().to(device)`), stage boundary latency grows with tensor size and doubles if `residual_norm="fused"` carries both `hidden` and `residual` across stages. Unlike GPipe microbatch training, inference runs stages sequentially per batch step—optimizing VRAM fit rather than single-request **TPOT**.
- **Single-process GPU selection:** `place_pipeline` orders GPUs starting from `entry_device` (for example `cuda:0`) and uses at most `len(body.layers)` devices; if visible CUDA GPUs are restricted via `CUDA_VISIBLE_DEVICES`, at least two must remain visible.
- **References:**
  - Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* (2018), https://arxiv.org/abs/1811.06965
  - PyTorch CUDA Semantics documentation, https://docs.pytorch.org/docs/stable/notes/cuda.html
