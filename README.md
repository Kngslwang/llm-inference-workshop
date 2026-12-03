# LLM Inference Workshop

[English](README.md) · [简体中文](README.zh-CN.md)

## Overview

LLM Inference Workshop is a hands-on, modular inference stack for running
`Qwen2 / Qwen2.5`, `Qwen3`, `Qwen3 MoE`, `Mistral`, `Llama 3`, `Gemma 2 / 3`, and
`Inkling-2-Loop` models across **NVIDIA CUDA**, **Apple Silicon (PyTorch MPS & native MLX)**,
and **CPU**. Follow a request from prefill to decode inside a clickable pipeline
playground, swap individual engine policies, quantization schemes (`int8`, `int4`,
`fp8`), or model layers, read component tutorials inline, and measure the exact impact
on latency, throughput, and memory.

## Key Innovations

- **Modular local PyTorch engine:** Owns the model forward pass (`qwen2`,
  `qwen3`, `qwen3_moe`, `llama`, `mistral`, `gemma2`, `gemma3_text`,
  `inkling2_loop`), KV cache allocators, prefix reuse trees, scheduler,
  runtime (`int8`, `int4`, `fp8`) and pre-quantized (`FP8`, `AWQ`, `GPTQ`,
  `ModelOpt NVFP4 / MXFP8`) weight paths, and multi-GPU parallelism strategies
  with explicit compatibility validation.
- **Batched decode with CUDA graph replay:** Persistent KV rows with
  FlashAttention 2 (`flash-graph`), preallocated pinned host metadata, and
  configurable capture scope (`decoder` forward or `decoder + lm_head + argmax`).
- **Native Apple Silicon acceleration:** Cross-platform PyTorch SDPA (`sdpa`),
  MPS BF16 probing with native `F.rms_norm`, and an optional native MLX engine
  (`llm_inference_workshop/engine/mlx_backend.py`) featuring capacity-doubling CoW KV reuse and
  1-step `mx.async_eval` decode pipelining.
- **Controlled ablations & serving comparisons:** Benchmark one layer at a time
  with `bench.py` and `tune.py`, or compare matched-capacity HTTP serving
  against Nano-vLLM, SGLang, and vLLM.

## Interactive Pipeline Architecture

Every request in the Web Playground (`llm_inference_workshop.web`) and
`InferenceEngine` flows through four configurable stages:

```text
Prompt / Token IDs
  │
  ▼
[1. Request intake & scheduling]   scheduler (static | continuous | cache-aware)
  │                                prefix    (none | apc | radix)
  ▼
[2. Batch & model runner]          input_layout (dense | packed)
  │                                parallelism  (single-gpu | tensor | pipeline | expert | context)
  │                                weight_quantization (none | int8 | int4 | fp8)
  ▼
[3. Model execution (Prefill / Decode)]
  │  ├─ embedding (dense | vocab_parallel), graph_scope (decoder | greedy)
  │  └─ Transformer block × N:
  │       rms_norm ─► qkv_projection ─► rope ─► attention ◄──► KV cache (contiguous | paged, none | int8, sink-window | snapkv | fastv)
  │                                               │
  │                                               ▼
  │                                     output_projection ─► residual_norm ─► mlp
  ▼
[4. Token selection & streaming]   final RMSNorm ─► lm_head ─► decoding (normal | ngram | draft | tree-speculation | medusa | eagle) ─► EOS / limit check
```

## Quick Start & XML Presets

Use Python 3.9 or later. The first run downloads `Qwen/Qwen3-0.6B` if it is
not already in your Hugging Face cache (or pass `--model /path/to/checkpoint`).

### NVIDIA CUDA

```bash
python -m pip install -r requirements.txt
python -m llm_inference_workshop.web
```

When FlashAttention 2 is installed on a single-GPU launch without `--config`,
the playground starts with the optimized CUDA graph preset
(`configs/qwen3-graph-optimized.xml`). Otherwise it falls back to standard
attention. Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

### Apple Silicon (MPS & MLX)

```bash
python -m pip install -e '.[inference,mlx]'
python -m llm_inference_workshop.web --config configs/qwen3-mlx.xml
# Or run via PyTorch Metal (MPS):
python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
```

### CPU

```bash
python -m pip install -e '.[inference]'
python -m llm_inference_workshop.web --config configs/qwen3-cpu.xml
```

### Included XML Presets

| Preset | Device | Attention | Key Selections | Purpose |
| --- | --- | --- | --- | --- |
| [`qwen3.xml`](configs/qwen3.xml) | `cuda` | `standard` | `qkv=packed`, dense baseline | Baseline comparison preset |
| [`qwen3-paged.xml`](configs/qwen3-paged.xml) | `cuda` | `paged` | `scheduler=cache-aware`, `kv_cache=paged`, `prefix=radix` | Paged KV + prefix reuse demo |
| [`qwen3-speculative-ngram.xml`](configs/qwen3-speculative-ngram.xml) | `auto` | `sdpa` | `decoding=ngram`, `speculative_tokens=4`, `ngram_size=3` | Zero-overhead N-gram speculative preset |
| [`qwen3-prefill-snapkv.xml`](configs/qwen3-prefill-snapkv.xml) | `auto` | `sdpa` | `prefill_compression=snapkv`, `keep_ratio=0.5`, `prefix=none` | SnapKV prefill KV compression preset |
| [`qwen3-graph.xml`](configs/qwen3-graph.xml) | `cuda` | `flash-graph` | `input_layout=packed`, `rope=cached` | CUDA graph baseline |
| [`qwen3-graph-separate-qkv.xml`](configs/qwen3-graph-separate-qkv.xml) | `cuda` | `flash-graph` | `qkv=separate`, compiled/fused layers | Separate-QKV graph ablation |
| [`qwen3-graph-optimized.xml`](configs/qwen3-graph-optimized.xml) | `cuda` | `flash-graph` | `qkv=packed`, `rope=cached-fused`, `rms_norm=compiled`, `residual_norm=fused`, `mlp=packed` | Fastest single-GPU CUDA preset |
| [`qwen3-graph-matched.xml`](configs/qwen3-graph-matched.xml) | `cuda` | `flash-graph` | 256 max seq, 4 slots, 64×16 KV pages | Matched-capacity serving benchmark |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) | `mps` | `sdpa` | `qkv=packed`, `rope=cached`, `mlp=packed` | Apple Metal (PyTorch MPS) preset |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) | `mlx` | `sdpa` | `qkv=packed`, `rope=standard`, `mlp=packed` | Native Apple Silicon MLX preset |
| [`qwen3-cpu.xml`](configs/qwen3-cpu.xml) | `cpu` | `sdpa` | `qkv=packed`, `mlp=separate`, 32 max tokens | Portable CPU preset |
| [`qwen2.5-0.5b.xml`](configs/qwen2.5-0.5b.xml) | `auto` | `sdpa` | `qkv=packed`, `rope=cached`, `mlp=packed` | Qwen2.5 (`qkv_bias=True`) preset |
| [`mistral-7b.xml`](configs/mistral-7b.xml) | `auto` | `sdpa` | `qkv=packed`, `rope=cached`, sliding window | Mistral 7B sliding-window preset |
| [`gemma3-1b.xml`](configs/gemma3-1b.xml) | `auto` | `sdpa` | `qkv=packed`, hybrid global/sliding dual RoPE | Gemma 3 1B text preset |
| [`inkling2-mini.xml`](configs/inkling2-mini.xml) | `auto` | `standard` | `qkv=separate`, `mlp=separate`, looped core | Inkling-2-Mini NVFP4 MoE preset |

## Hands-on Experiments

### 1. NVIDIA CUDA: Eager Attention vs. CUDA Graph Decoding

Install a FlashAttention 2 wheel matching your Python, PyTorch, and CUDA build
([FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases)),
then launch with the baseline preset:

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Enter `The capital of France is`, click **Add prompt** and enter
   `The capital of Spain is`, set the output limit to **32**, and run twice
   (the first run loads the model; use the second warm run as baseline).
2. Click **Attention backend** in the diagram and switch to
   **FlashAttention + CUDA graphs**, switch the view to **Decode**, warm up
   once to capture the batch-2 graph, and run again.
3. In **Compare runs**, compare **TTFT** and **TPOT**. TPOT drops sharply
   because CUDA graphs replay the decode step without Python launch overhead.
   [Batched KV attention and replay](llm_inference_workshop/engine/decoding/cuda_graph.py#L59)

Verified `Qwen/Qwen3-0.6B` milestone progression on one **NVIDIA RTX 6000 Ada**
(PyTorch 2.8, BF16, 2 prompts `[5, 19]` tokens, 32 output tokens/prompt, 5 warmup + 30 timed batches):

| Milestone Configuration | TTFT P50 | TPOT P50 | Output tok/s |
| --- | ---: | ---: | ---: |
| Separate QKV + `standard` attention | 19.79 ms | 18.50 ms | 107.59 |
| Pack QKV | 20.32 ms | 19.05 ms | 104.70 |
| Switch to eager `flash` attention | 14.01 ms | 13.10 ms | 151.56 |
| Pack inputs + cache RoPE | 13.38 ms | 12.37 ms | 161.05 |
| Batched KV + `flash-graph` replay | 14.56 ms | 3.75 ms | 487.09 |
| Compiled RMSNorm/RoPE + fused residual + packed SwiGLU | 15.94 ms | 2.18 ms | **761.21** |

### 2. Apple Silicon: CPU vs. PyTorch MPS SDPA vs. Native MLX

Compare the Mac presets directly on `Qwen/Qwen3-0.6B`:

```bash
python bench.py --config configs/qwen3-cpu.xml --prompt "The capital of France is" --output-tokens 32
python bench.py --config configs/qwen3-mps.xml --prompt "The capital of France is" --output-tokens 64
python bench.py --config configs/qwen3-mlx.xml --prompt "The capital of France is" --output-tokens 64
```

Verified `Qwen/Qwen3-0.6B` measurements on an **Apple M4 Max** (`"The capital of France is"`):

| Preset / Backend | Precision | Batch Size | Out Tokens | TTFT | TPOT | Output tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU (`sdpa`, `qkv=packed`) | `fp32` | 1 | 32 | 65.27 ms | 24.78 ms | 38.39 |
| MPS (`standard`, `qkv=packed`) | `bf16` | 1 | 32 | 19.27 ms | 17.92 ms | 55.65 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 1 | 64 | 9.32 ms | 8.19 ms | 121.86 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 2 / 4 | 64 | 17.37 / 22.47 ms | — | 195.42 / 377.34 |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 1 | 64 | 8.04 ms | 4.31 ms | **228.95** |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 2 / 4 | 64 | 12.45 / 15.36 ms | — | **426.98 / 794.23** |

### 3. CLI, Single-Module Ablation & Layer Tuning

```bash
# Single-request or batched CLI generation (supports --device, --rope, --graph-scope)
llm-inference-workshop --config configs/qwen3.xml --device auto --prompt "The capital of France is" --out -

# Compare packed vs. separate QKV on the optimized CUDA graph preset
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3-graph-optimized.xml \
  --selection 'separate-qkv:qkv_projection=separate' \
  --prompt "The capital of France is" \
  --extra-prompt "The capital of Spain is" \
  --output-tokens 32 --warmup 3 --runs 10 --detailed

# Sweep single-device layer combinations on CUDA or MPS
python tune.py --config configs/qwen3-mps.xml --device mps
```

Compare **TPOT P50** and **Output tok/s**, or swap `--selection 'eager-rms:rms_norm=eager'`
to isolate TorchInductor compilation gains. See
[Packed projection](llm_inference_workshop/layers/projection.py#L6) and
[RMSNorm](llm_inference_workshop/layers/transformer.py#L22).

## Hardware & Feature Support Matrix

| Feature / Policy | NVIDIA CUDA | Apple MPS | Apple MLX | CPU |
| --- | --- | --- | --- | --- |
| Attention (`standard`, `sdpa`, `paged`) | Yes | Yes | `standard`, `sdpa` | Yes |
| Attention (`flash`, `flash-graph`) | Yes (FA2 + CUDA) | No | No | No |
| CUDA Graph Scope (`decoder`, `greedy`) | Yes (`flash-graph`) | No | `decoder` only (no-op) | No |
| KV Cache (`contiguous`, `paged`) | Yes | Yes | `contiguous` (CoW) | Yes |
| Prefix Reuse (`none`, `apc`, `radix`) | Yes | Yes | Yes | Yes |
| Quantization (INT8 / INT4 / FP8 weights, INT8 KV) | Yes | Yes | No | Yes |
| Model Families (PyTorch) | `qwen2`, `qwen3`, `qwen3_moe`, `llama`, `mistral`, `gemma2`, `gemma3_text`, `inkling2_loop` | Same as CUDA | `qwen2`, `qwen3`, `llama`, `mistral` | Same as CUDA |
| RoPE (`standard`, `cached`) | Yes | Yes | Yes | Yes |
| RoPE (`cached-fused`, `cached-qk-fused`) | Yes | Eager fallback | No | Eager fallback |
| RMSNorm (`compiled`), Residual (`fused`) | Yes | Eager fallback | No (`eager` / `separate`) | Eager fallback |
| MLP (`separate`, `packed`) | Yes | Yes | Yes | Yes |
| Parallelism (`tensor`, `pipeline`, `expert`, `context`) | Yes (`torchrun` / multi-GPU) | `single-gpu` only | `single-gpu` only | `single-gpu` only |
| Web Memory Telemetry (`Peak` / `Mean MiB`) | Yes (`torch.cuda`) | Yes (sampled `torch.mps`) | Yes (`mx.get_peak_memory`) | Unavailable |

## Tutorials Index (64 Guides Across 21 Topics)

Every interactive component in the Web Playground links directly to its
corresponding Markdown guide (served at `/tutorials/<topic>/<guide>.md`):

| Stage / Topic | Tutorials |
| --- | --- |
| **Scheduler** | [Static Batching](tutorials/scheduler/static-batching.md) · [Continuous Batching](tutorials/scheduler/continuous-batching.md) · [Cache-Aware Batching](tutorials/scheduler/cache-aware-batching.md) |
| **Prefix Reuse** | [No Reuse](tutorials/prefix-reuse/no-reuse.md) · [Hash-Based APC](tutorials/prefix-reuse/hash-based-apc.md) · [Radix Tree](tutorials/prefix-reuse/radix-tree.md) |
| **Input Layout** | [Dense Tokens](tutorials/input-layout/dense-tokens.md) · [Packed Tokens](tutorials/input-layout/packed-tokens.md) |
| **Parallelism** | [Single GPU](tutorials/parallelism/single-gpu.md) · [Tensor Parallel](tutorials/parallelism/tensor-parallel.md) · [Pipeline Parallel](tutorials/parallelism/pipeline-parallel.md) · [Expert Parallel](tutorials/parallelism/expert-parallel.md) · [Context Parallel](tutorials/parallelism/context-parallel.md) |
| **Weight Compression** | [Original Precision](tutorials/weight-quantization/original-precision.md) · [INT8 Weights](tutorials/weight-quantization/int8-weights.md) · [INT4 Weights](tutorials/weight-quantization/int4-weights.md) · [FP8 Weights](tutorials/weight-quantization/fp8-weights.md) |
| **Prefill Phase** | [Chunked Prefill](tutorials/prefill/chunked-prefill.md) · [Standard Attention](tutorials/prefill/standard-attention.md) · [FlashAttention](tutorials/prefill/flash-attention.md) · [Paged Attention](tutorials/prefill/paged-attention.md) |
| **Prefill Compression** | [Original Prefill](tutorials/prefill-compression/original-prefill.md) · [Sink + Window](tutorials/prefill-compression/sink-window.md) · [SnapKV Pooling](tutorials/prefill-compression/snapkv.md) · [FastV Token Pruning](tutorials/prefill-compression/fastv.md) |
| **Decode Phase** | [Greedy Decoding](tutorials/decode/greedy-decoding.md) · [CUDA Graph Decoding](tutorials/decode/cuda-graph-decoding.md) |
| **Decoding Strategy** | [Normal Greedy](tutorials/decoding/normal-decoding.md) · [N-gram Lookup](tutorials/decoding/ngram-speculation.md) · [Draft Model](tutorials/decoding/draft-model-speculation.md) · [Tree Speculation](tutorials/decoding/tree-speculation.md) · [Medusa Heads](tutorials/decoding/medusa-heads.md) · [EAGLE Draft Head](tutorials/decoding/eagle-draft-head.md) |
| **Embedding & LM Head** | [Dense Embedding](tutorials/embedding/dense-embedding.md) · [Vocab Parallel Embedding](tutorials/embedding/vocab-parallel-embedding.md) · [Dense LM Head](tutorials/lm-head/dense-lm-head.md) · [Vocab Parallel LM Head](tutorials/lm-head/vocab-parallel-lm-head.md) |
| **CUDA Graph Scope** | [Decoder Forward](tutorials/cuda-graph-scope/decoder-forward.md) · [Decoder + LM Head + Greedy](tutorials/cuda-graph-scope/decoder-with-lm-head-and-greedy-selection.md) |
| **RMSNorm & Residual** | [Eager RMSNorm](tutorials/rms-norm/eager-rms-norm.md) · [Compiled RMSNorm](tutorials/rms-norm/compiled-rms-norm.md) · [Separate Add + Norm](tutorials/residual-norm/separate-add-and-norm.md) · [Fused Add + Norm](tutorials/residual-norm/fused-add-and-norm.md) |
| **QKV & Output Proj** | [Separate QKV](tutorials/qkv-projection/separate-qkv.md) · [Packed QKV](tutorials/qkv-projection/packed-qkv.md) · [Tensor Parallel QKV](tutorials/qkv-projection/tensor-parallel-qkv.md) · [Dense Linear](tutorials/output-projection/dense-linear.md) · [Row Parallel Linear](tutorials/output-projection/row-parallel-linear.md) |
| **Q/K Norm & RoPE** | [On-Demand RoPE](tutorials/rope/on-demand-rope.md) · [Cached RoPE](tutorials/rope/cached-rope.md) · [Cached Fused RoPE](tutorials/rope/cached-fused-rope.md) · [Cached Fused Q/K Norm + RoPE](tutorials/rope/cached-fused-qk-norm-and-rope.md) |
| **Attention Backends** | [Standard Attention](tutorials/attention/standard-attention.md) · [PyTorch SDPA Attention](tutorials/attention/sdpa-attention.md) · [FlashAttention](tutorials/attention/flash-attention.md) · [FlashAttention + CUDA Graphs](tutorials/attention/flash-attention-with-cuda-graphs.md) · [Paged Attention](tutorials/attention/paged-attention.md) |
| **KV Cache & Quant** | [Contiguous Allocation](tutorials/kv-cache/contiguous-allocation.md) · [Paged Allocation](tutorials/kv-cache/paged-allocation.md) · [Original Precision](tutorials/kv-cache-quantization/original-precision.md) · [INT8 KV Cache](tutorials/kv-cache-quantization/int8-kv-cache.md) |
| **SwiGLU MLP** | [Separate Gate and Up](tutorials/swiglu-mlp/separate-gate-and-up.md) · [Packed Gate and Up](tutorials/swiglu-mlp/packed-gate-and-up.md) · [Tensor Parallel SwiGLU](tutorials/swiglu-mlp/tensor-parallel-swiglu.md) |

## Testing & Verification

Run the offline synthetic test suite (MLX tests automatically skip when `mlx` is not installed):

```bash
python -m unittest discover -s tests -v
```

[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
