# LLM Inference Workshop

[English](README.md) · [简体中文](README.zh-CN.md)

Run a language model locally and see how inference works. The playground lets you follow a request through the scheduler, prompt processing, and token generation. Change one setting at a time and compare latency, throughput, and GPU memory across runs. Each setting links to a tutorial and its implementation.

[Quick start](#quick-start) · [First experiment](#first-experiment) · [Supported configurations](#supported-configurations) · [Measurements](#measurements) · [Tutorial index](#tutorial-index) · [Verification](#verification)

## Quick start

Run from the repository root in a Python environment with PyTorch support. Python 3.12 is a starting point for a fresh installation.

```bash
python -m pip install -e '.[inference]'
```

Choose the command for your device.

| Device | Launch command |
| --- | --- |
| CPU | `python -m llm_inference_workshop.web --config configs/qwen3-cpu.xml` |
| Apple Silicon with PyTorch MPS | `python -m llm_inference_workshop.web --config configs/qwen3-mps.xml` |
| NVIDIA CUDA with a CUDA-enabled PyTorch build | `python -m llm_inference_workshop.web --config configs/qwen3.xml` |

On Apple Silicon, install `python -m pip install -e '.[inference,mlx]'` to try native MLX, then launch with `--config configs/qwen3-mlx.xml`. Use a PyTorch preset for the quantization, prefill compression, and speculative decoding exercises.

Open [the local playground](http://127.0.0.1:8765), enter `The capital of France is`, and select **Run inference**. The preset uses `Qwen/Qwen3-0.6B`. The first run can download its weights and tokenizer from Hugging Face. To use a local checkpoint, append `--model /path/to/checkpoint` to the web command.

For a terminal run, the CLI reads its model and default token limit from the XML file. Repeat `--prompt` to submit a batch.

```bash
llm-inference-workshop --config configs/qwen3-cpu.xml \
  --prompt "The capital of France is" --out -
```

## First experiment

1. Launch a PyTorch preset from the quick start. Paste `Repeat exactly: alpha beta gamma delta. alpha beta gamma` and set **Max tokens per prompt** to 32.
2. Run the prompt twice with **Normal greedy** so you have a warm baseline. In the **Decode** view, set **Decoding strategy** to **N-gram lookup**, warm up once, then run the same prompt again.
3. In **Compare runs**, check the output and compare time per output token (TPOT). **Acceptance rate** tells you how often the target accepted draft tokens. **Tokens / step** divides decode tokens, including a stop token, by target forward steps. Repetitions give the lookup more chances to propose tokens. [N-gram tutorial](tutorials/decoding/ngram-speculation.md)

For a second experiment, use a long prompt and switch **Prefill compression** from **Original prefill (full KV)** to **SnapKV pooling**. Compare KV retained ratio, time to first token (TTFT), and the answer itself. Prefill compression removes context, so evaluate answer quality on prompts you care about. For the **CUDA graph** exercise, install a compatible FlashAttention 2 build, launch the optimized graph preset, and warm up each batch shape before timing. [SnapKV tutorial](tutorials/prefill-compression/snapkv.md) · [CUDA graph tutorial](tutorials/decode/cuda-graph-decoding.md)

## Follow a request

**Schedule → Prefill → Decode → Stream**

- The scheduler admits requests, packs or pads their inputs, and checks for reusable prompt prefixes. [Continuous batching](tutorials/scheduler/continuous-batching.md) · [Radix reuse](tutorials/prefix-reuse/radix-tree.md)
- Prefill processes the prompt and writes attention keys and values to the KV cache. Paged allocation changes where those tensors live. Prefill compression changes which prompt positions stay in the cache. [Chunked prefill](tutorials/prefill/chunked-prefill.md) · [Paged allocation](tutorials/kv-cache/paged-allocation.md)
- Decode reads the cache and emits tokens. Speculative modes propose several candidates and use the target model to verify them. CUDA graphs replay supported decode workloads. [Greedy decode](tutorials/decode/greedy-decoding.md) · [Draft-model speculation](tutorials/decoding/draft-model-speculation.md)

The CLI and playground use the same configurable engine. Use [bench.py](bench.py) to compare settings and [tune.py](tune.py) to sweep local layer choices. Keep the model, prompts, output budget, and warm-up protocol fixed when comparing runs.

## Supported configurations

The PyTorch backend covers Qwen2/2.5, Qwen3 and Qwen3 MoE, Llama 3, Mistral, Gemma 2, Gemma 3 text, and Inkling-2-Loop. The MLX backend covers Qwen2/2.5, Qwen3, Llama 3, and Mistral with unquantized checkpoints. Checkpoint architecture and runtime settings both affect compatibility.

| Feature | PyTorch CPU / MPS / CUDA | Native MLX |
| --- | --- | --- |
| Attention and KV allocation | Standard, SDPA, paged. Eager FlashAttention uses PyTorch on CUDA. Graph replay also requires FlashAttention 2. | Standard, SDPA, contiguous KV |
| Scheduler and prefix reuse | Static, continuous, cache-aware. Hash-based APC and radix when the cache settings allow reuse. | Same schedulers and prefix policies |
| Runtime quantization | INT8, NF4 under `int4`, and FP8 weights. Optional INT8 KV. | Original precision |
| Pre-quantized checkpoints | FP8, FP8 compressed-tensors, AWQ GEMM, GPTQ, ModelOpt FP8/NVFP4/MXFP8. The loader reconstructs floating-point weights before optional runtime quantization. | Unquantized checkpoints |
| Decode | Greedy, n-gram, draft model, tree speculation, Medusa, EAGLE | Greedy |
| Prefill compression | Sink + window, SnapKV, FastV | Original prefill |
| Parallelism | Single device. CUDA also supports tensor, pipeline, expert, and context parallelism with compatible models and layer settings. | Single device |

- Runtime weight quantization requires unsharded layers and a separate gate/up MLP. CUDA graphs require a supported full-attention dense decoder, original precision, contiguous KV, and a single CUDA device. [Weight precision](tutorials/weight-quantization/original-precision.md) · [CUDA graph constraints](tutorials/attention/flash-attention-with-cuda-graphs.md)
- Prefill compression requires a single PyTorch device and `prefix=none`. You can combine it with paged INT8 KV and supported speculative modes. FastV requires `1 <= fastv_layer < num_hidden_layers`. Inkling-2-Loop uses normal decoding and original prefill. [FastV](tutorials/prefill-compression/fastv.md)
- N-gram needs no auxiliary weights. Draft-model decoding needs a compatible tokenizer, and Medusa and EAGLE need model-compatible head weights. Pass these with `--draft-model`. [Decode tutorials](#decode-and-weight-storage)

<details>
<summary>All 15 XML presets</summary>

| Preset | Device | Attention | Key Selections | Purpose |
| --- | --- | --- | --- | --- |
| [`qwen3.xml`](configs/qwen3.xml) | `cuda` | `standard` | `qkv=packed`, dense baseline | Baseline comparison preset |
| [`qwen3-paged.xml`](configs/qwen3-paged.xml) | `cuda` | `paged` | `scheduler=cache-aware`, `kv_cache=paged`, `prefix=radix` | Paged KV + prefix reuse demo |
| [`qwen3-speculative-ngram.xml`](configs/qwen3-speculative-ngram.xml) | `auto` | `sdpa` | `decoding=ngram`, `speculative_tokens=4`, `ngram_size=3` | N-gram without auxiliary weights |
| [`qwen3-prefill-snapkv.xml`](configs/qwen3-prefill-snapkv.xml) | `auto` | `sdpa` | `prefill_compression=snapkv`, `prefill_keep_ratio=0.5`, `prefix=none` | SnapKV prefill KV compression preset |
| [`qwen3-graph.xml`](configs/qwen3-graph.xml) | `cuda` | `flash-graph` | `input_layout=packed`, `rope=cached` | CUDA graph baseline |
| [`qwen3-graph-separate-qkv.xml`](configs/qwen3-graph-separate-qkv.xml) | `cuda` | `flash-graph` | `qkv=separate`, compiled/fused layers | Separate-QKV graph ablation |
| [`qwen3-graph-optimized.xml`](configs/qwen3-graph-optimized.xml) | `cuda` | `flash-graph` | `qkv=packed`, `rope=cached-fused`, `rms_norm=compiled`, `residual_norm=fused`, `mlp=packed` | Fused single-GPU CUDA graph preset |
| [`qwen3-graph-matched.xml`](configs/qwen3-graph-matched.xml) | `cuda` | `flash-graph` | 256 max seq, 4 slots, 64×16 KV pages | Matched-capacity serving benchmark |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) | `mps` | `sdpa` | `qkv=packed`, `rope=cached`, `mlp=packed` | Apple Metal (PyTorch MPS) preset |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) | `mlx` | `sdpa` | `qkv=packed`, `rope=standard`, `mlp=packed` | Native Apple Silicon MLX preset |
| [`qwen3-cpu.xml`](configs/qwen3-cpu.xml) | `cpu` | `sdpa` | `qkv=packed`, `mlp=separate`, 32 max tokens | Portable CPU preset |
| [`qwen2.5-0.5b.xml`](configs/qwen2.5-0.5b.xml) | `auto` | `sdpa` | `qkv=packed`, `rope=cached`, `mlp=packed` | Qwen2.5 (`qkv_bias=True`) preset |
| [`mistral-7b.xml`](configs/mistral-7b.xml) | `auto` | `sdpa` | `qkv=packed`, `rope=cached`, sliding window | Mistral 7B sliding-window preset |
| [`gemma3-1b.xml`](configs/gemma3-1b.xml) | `auto` | `sdpa` | `qkv=packed`, hybrid global/sliding dual RoPE | Gemma 3 1B text preset |
| [`inkling2-mini.xml`](configs/inkling2-mini.xml) | `auto` | `standard` | `qkv=separate`, `mlp=separate`, looped core | Inkling-2-Mini NVFP4 MoE preset |

</details>

## Measurements

### Dense baselines (`Qwen/Qwen3-0.6B`)

Unquantized `Qwen/Qwen3-0.6B` presets (~1.19 GB / 1,136.88 MiB in BF16) set the baseline throughput on each backend. Batch-1 decoding is memory-bandwidth bound on Apple Silicon, and batching amortizes each weight read across sequences. Batched `Output tok/s` values below are aggregate throughput across the batch.

#### Apple M4 Max (32-core GPU, 410 GB/s unified memory)

Runs used `The capital of France is` with the batch sizes and output budgets below. Compare presets on your machine with matching `--output-tokens`. `Effective weight BW` is algorithmic `static_weight_GB × Output tok/s` at batch 1 (excluding KV reads); batch 2 / 4 reuse each weight read across sequences, and CPU cores do not saturate the full GPU memory fabric.

| Preset / Backend | Precision | Batch Size | Out Tokens | TTFT | TPOT | Output tok/s | Effective weight BW (of 410 GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 1 | 64 | 8.04 ms | 4.31 ms | **228.95** | ~273 GB/s (~66%) |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 2 / 4 | 64 | 12.45 / 15.36 ms | — | **426.98 / 794.23** | — |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 1 | 64 | 9.32 ms | 8.19 ms | 121.86 | ~145 GB/s (~35%) |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 2 / 4 | 64 | 17.37 / 22.47 ms | — | 195.42 / 377.34 | — |
| MPS (`standard`, `qkv=packed`) | `bf16` | 1 | 32 | 19.27 ms | 17.92 ms | 55.65 | ~66 GB/s (~16%) |
| CPU (`sdpa`, `qkv=packed`) | `fp32` | 1 | 32 | 65.27 ms | 24.78 ms | 38.39 | — |

#### NVIDIA RTX 6000 Ada (earlier CUDA graph baseline)

This hardware run predates the quantization, prefill, and speculative changes below. It used PyTorch 2.8, BF16, two prompts of 5 and 19 tokens (`batch=2`), 32 outputs per prompt, five warm-ups, and 30 timed batches. `Output tok/s` is aggregate across both prompts.

| Milestone Configuration | TTFT P50 | TPOT P50 | Output tok/s |
| --- | ---: | ---: | ---: |
| Separate QKV + `standard` attention | 19.79 ms | 18.50 ms | 107.59 |
| Pack QKV | 20.32 ms | 19.05 ms | 104.70 |
| Switch to eager `flash` attention | 14.01 ms | 13.10 ms | 151.56 |
| Pack inputs + cache RoPE | 13.38 ms | 12.37 ms | 161.05 |
| Batched KV + `flash-graph` replay | 14.56 ms | 3.75 ms | 487.09 |
| Compiled RMSNorm/RoPE + fused residual + packed SwiGLU | 15.94 ms | 2.18 ms | **761.21** |

### PyTorch eager ablations (`batch=1` on Apple M4 Max)

These runs compare before-and-after code changes on the same Apple M4 Max (32-core GPU, 410 GB/s) with `Qwen/Qwen3-0.6B` and PyTorch 2.9.1. Runtime weight quantization uses eager PyTorch with `mlp=separate` and no custom fused Metal GEMV kernel, prioritizing lower memory footprint and readable reference code. Paged attention on MPS uses an eager reference path as well.

On the 28-prompt, 32-output end-to-end workload, dense BF16 on MPS reached `86.37 tok/s` (~103 GB/s, ~25% of 410 GB/s). The eager runtime quantized paths stream ~8% of 410 GB/s for INT8 (`57.11 tok/s`, ~34 GB/s), ~1% for NF4 (`15.98 tok/s`, ~5 GB/s), and ~2% for FP8 (`12.80 tok/s`, ~8 GB/s). macOS `IOAccelerator` telemetry on a 28-token chat prompt shows why: native MLX holds ~96% GPU activity (~53% effective weight BW end-to-end), dense MPS averages ~58% GPU activity because of eager Python dispatch gaps, INT8 averages ~59%, and NF4 and FP8 average ~89% GPU activity while spending cycles on unfused lookup and temporary unpack tensors.

| Change | Workload and metric (`batch=1`) | Before → After |
| --- | --- | ---: |
| INT8 weight scaling | MPS, 28 prompt tokens and 32 generated tokens, end-to-end throughput | 8.51 → 57.11 tok/s |
| Uniform INT4 → NF4 (groups of 64) | Same MPS workload, end-to-end throughput | 4.73 → 15.98 tok/s |
| FP8 lookup and scaling | Same MPS workload, end-to-end throughput | 5.54 → 12.80 tok/s |
| Indexed n-gram lookup | CPU, 4,096-token history, proposer time | 0.5829 → 0.0089 ms/call |
| Shared weights and in-place draft cache | MPS, self-draft A/B, time to generate 32 tokens | 1,069.8 → 573.6 ms |
| Chunked SnapKV | MPS, 256 prompt tokens, 64-token chunks and 128-token window, prefill time | 508.36 → 111.77 ms |
| Paged attention | MPS, 256 prompt tokens, 16-token pages, original KV precision, TPOT | 175.15 → 19.97 ms |
| Paged attention with INT8 KV | Same MPS workload, INT8 KV, TPOT | 170.36 → 36.71 ms |

The weight comparisons use each revision's tuned settings. Earlier runs used standard RoPE and one warm-up, while optimized MPS runs used cached RoPE and three warm-ups. With NF4, static weights shrank to 302.07 MiB (from 1,136.88 MiB in BF16) and prefill logit cosine similarity against same-device dense BF16 rose from 0.819 to 0.948. SnapKV retained 51.56% of the prompt KV after the budget fix, up from 26.56%, and used 25% fewer backing-buffer bytes in that run. The short-context paged attention test matched SDPA token IDs.

### CUDA verification

The current CUDA changes cover input guards, quantized matrix multiplication dispatch, fused RMSNorm selection, and graph validation. The verification uses static checks, CUDA FakeTensor dispatch and shape checks, and CPU numerical comparisons. Measurements above are Apple Silicon results (plus the earlier RTX 6000 Ada dense baseline). Current NVIDIA kernel execution, compilation, and graph replay still need a physical-device run. [CUDA parity tests](tests/test_cuda_optimization_and_parity.py)

## Tutorial index

Start with [chunked prefill](tutorials/prefill/chunked-prefill.md), [paged allocation](tutorials/kv-cache/paged-allocation.md), and [greedy decoding](tutorials/decode/greedy-decoding.md) to trace a request from input to output. The index and the playground cover the same 64 guides across 21 topics.

### Requests and model execution

| Stage / Topic | Tutorials |
| --- | --- |
| **Scheduler** | [Static Batching](tutorials/scheduler/static-batching.md) · [Continuous Batching](tutorials/scheduler/continuous-batching.md) · [Cache-Aware Batching](tutorials/scheduler/cache-aware-batching.md) |
| **Prefix Reuse** | [No Reuse](tutorials/prefix-reuse/no-reuse.md) · [Hash-Based APC](tutorials/prefix-reuse/hash-based-apc.md) · [Radix Tree](tutorials/prefix-reuse/radix-tree.md) |
| **Input Layout** | [Dense Tokens](tutorials/input-layout/dense-tokens.md) · [Packed Tokens](tutorials/input-layout/packed-tokens.md) |
| **Parallelism** | [Single GPU](tutorials/parallelism/single-gpu.md) · [Tensor Parallel](tutorials/parallelism/tensor-parallel.md) · [Pipeline Parallel](tutorials/parallelism/pipeline-parallel.md) · [Expert Parallel](tutorials/parallelism/expert-parallel.md) · [Context Parallel](tutorials/parallelism/context-parallel.md) |
| **Embedding & LM Head** | [Dense Embedding](tutorials/embedding/dense-embedding.md) · [Vocab Parallel Embedding](tutorials/embedding/vocab-parallel-embedding.md) · [Dense LM Head](tutorials/lm-head/dense-lm-head.md) · [Vocab Parallel LM Head](tutorials/lm-head/vocab-parallel-lm-head.md) |
| **RMSNorm & Residual** | [Eager RMSNorm](tutorials/rms-norm/eager-rms-norm.md) · [Compiled RMSNorm](tutorials/rms-norm/compiled-rms-norm.md) · [Separate Add + Norm](tutorials/residual-norm/separate-add-and-norm.md) · [Fused Add + Norm](tutorials/residual-norm/fused-add-and-norm.md) |
| **QKV & Output Proj** | [Separate QKV](tutorials/qkv-projection/separate-qkv.md) · [Packed QKV](tutorials/qkv-projection/packed-qkv.md) · [Tensor Parallel QKV](tutorials/qkv-projection/tensor-parallel-qkv.md) · [Dense Linear](tutorials/output-projection/dense-linear.md) · [Row Parallel Linear](tutorials/output-projection/row-parallel-linear.md) |
| **Q/K Norm & RoPE** | [On-Demand RoPE](tutorials/rope/on-demand-rope.md) · [Cached RoPE](tutorials/rope/cached-rope.md) · [Cached Fused RoPE](tutorials/rope/cached-fused-rope.md) · [Cached Fused Q/K Norm + RoPE](tutorials/rope/cached-fused-qk-norm-and-rope.md) |
| **SwiGLU MLP** | [Separate Gate and Up](tutorials/swiglu-mlp/separate-gate-and-up.md) · [Packed Gate and Up](tutorials/swiglu-mlp/packed-gate-and-up.md) · [Tensor Parallel SwiGLU](tutorials/swiglu-mlp/tensor-parallel-swiglu.md) |

### Prefill, attention, and cache

| Stage / Topic | Tutorials |
| --- | --- |
| **Prefill Phase** | [Chunked Prefill](tutorials/prefill/chunked-prefill.md) · [Standard Attention](tutorials/prefill/standard-attention.md) · [FlashAttention](tutorials/prefill/flash-attention.md) · [Paged Attention](tutorials/prefill/paged-attention.md) |
| **Attention Backends** | [Standard Attention](tutorials/attention/standard-attention.md) · [PyTorch SDPA Attention](tutorials/attention/sdpa-attention.md) · [FlashAttention](tutorials/attention/flash-attention.md) · [FlashAttention + CUDA Graphs](tutorials/attention/flash-attention-with-cuda-graphs.md) · [Paged Attention](tutorials/attention/paged-attention.md) |
| **KV Cache & Quant** | [Contiguous Allocation](tutorials/kv-cache/contiguous-allocation.md) · [Paged Allocation](tutorials/kv-cache/paged-allocation.md) · [Original Precision](tutorials/kv-cache-quantization/original-precision.md) · [INT8 KV Cache](tutorials/kv-cache-quantization/int8-kv-cache.md) |
| **Prefill Compression** | [Original Prefill](tutorials/prefill-compression/original-prefill.md) · [Sink + Window](tutorials/prefill-compression/sink-window.md) · [SnapKV Pooling](tutorials/prefill-compression/snapkv.md) · [FastV Token Pruning](tutorials/prefill-compression/fastv.md) |

### Decode and weight storage

| Stage / Topic | Tutorials |
| --- | --- |
| **Decode Phase** | [Greedy Decoding](tutorials/decode/greedy-decoding.md) · [CUDA Graph Decoding](tutorials/decode/cuda-graph-decoding.md) |
| **Decoding Strategy** | [Normal Greedy](tutorials/decoding/normal-decoding.md) · [N-gram Lookup](tutorials/decoding/ngram-speculation.md) · [Draft Model](tutorials/decoding/draft-model-speculation.md) · [Tree Speculation](tutorials/decoding/tree-speculation.md) · [Medusa Heads](tutorials/decoding/medusa-heads.md) · [EAGLE Draft Head](tutorials/decoding/eagle-draft-head.md) |
| **CUDA Graph Scope** | [Decoder Forward](tutorials/cuda-graph-scope/decoder-forward.md) · [Decoder + LM Head + Greedy](tutorials/cuda-graph-scope/decoder-with-lm-head-and-greedy-selection.md) |
| **Weight Compression** | [Original Precision](tutorials/weight-quantization/original-precision.md) · [INT8 Weights](tutorials/weight-quantization/int8-weights.md) · [INT4 Weights](tutorials/weight-quantization/int4-weights.md) · [FP8 Weights](tutorials/weight-quantization/fp8-weights.md) |

## Verification

Run the unit and integration tests from the repository root. Install the `mlx` extra on Apple Silicon to include the native-backend tests.

```bash
python -m unittest discover -s tests -v
```

The suite also checks that all 64 tutorials match their playground links and package data, and that the web server renders each guide.

[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
