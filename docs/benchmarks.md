# UniLLM benchmarks

## CUDA graph benchmarks

On one RTX 6000 Ada with PyTorch 2.6, the same Qwen3-0.6B workload used two
prompts, 32 output tokens per prompt, and 100 timed batches per mode.

| UniLLM attention | TTFT P50 | TPOT P50 | Batch latency P99 | Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FlashAttention | 13.28 ms | 12.97 ms | 425.33 ms | 153.28 |
| Batched FlashAttention + CUDA graphs | 14.75 ms | 4.53 ms | 158.44 ms | 408.16 |

For the additional Q/K fusion and graph scope options, see the
[kernel and graph combinations](kernel-graph-combinations.md).

### Layer ablation with CUDA graphs

The graph backend also benefits from reducing the number of kernels inside
the captured forward pass. The four switches below can be changed independently
in the playground and in XML. Compiled RMSNorm combines the reduction and
pointwise work. Cached and compiled RoPE combines the rotation operations
for Q and K. Fused residual normalization and packed SwiGLU reuse the
existing layer choices.

The ablation used the same two Qwen3-0.6B prompts and PyTorch 2.6, with
five warmup batches and 24 timed batches per case. Each single change was
measured against the original CUDA graph preset.

| Layer change | TPOT P50 | Output tok/s |
| --- | ---: | ---: |
| Original CUDA graph preset | 4.53 ms | 408.47 |
| `rms_norm=compiled` | 3.53 ms | 502.54 |
| `rope=cached-fused` | 4.14 ms | 437.95 |
| `residual_norm=fused` | 3.99 ms | 452.70 |
| `mlp=packed` | 4.46 ms | 408.37 |
| All four | 3.02 ms | 574.89 |

Start the combined configuration with the optimized preset. It uses packed
QKV and inputs, compiled RMSNorm and RoPE, fused residual normalization,
packed SwiGLU, and batched CUDA graph decode. The first run for a new shape
includes compilation and graph capture.

```bash
python -m unillm.web --config configs/qwen3-graph-optimized.xml
```

Changing only QKV on the optimized stack gave the following results on
one RTX 6000 Ada with PyTorch 2.8, using 100 timed two-prompt batches per
case and 32 output tokens per prompt. Load `configs/qwen3-graph-separate-qkv.xml`
to use separate projections with the rest of the optimized stack.

| QKV projection | TTFT P50 | TPOT P50 | Batch latency P99 | Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| Separate | 16.48 ms | 2.44 ms | 94.04 ms | 691.70 |
| Packed | 15.83 ms | 2.18 ms | 85.63 ms | 763.06 |
| Separate, repeated after packed | 16.47 ms | 2.44 ms | 94.08 ms | 690.90 |

With the same PyTorch 2.8 and FlashAttention 2.8.3 installation, the optimized
preset with packed QKV and Nano-vLLM ran sequentially on one RTX 6000 Ada for 100 timed
batches each. The batch contained two prompts and generated 32 tokens per
prompt. Nano-vLLM used its native sampler at a near-greedy temperature.

| Backend | TTFT P50 | TPOT P50 | Batch latency P99 | Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| UniLLM optimized CUDA graphs, packed QKV | 15.88 ms | 2.18 ms | 85.27 ms | 761.97 |
| Nano-vLLM defaults | 13.93 ms | 2.51 ms | 92.69 ms | 696.76 |

## Compare UniLLM, vLLM, SGLang, and Nano-vLLM

The [performance walkthrough](unillm-performance-evolution.md) traces
the first working generation loop through the optimized CUDA graph path
and links the code and measurements for each step.

`bench.py --compare-serving` compares the UniLLM XML selection and extra named
selections against reference engines with their default settings. The default
backend list is UniLLM, vLLM, and SGLang. Add `nano-vllm` to include Nano-vLLM
through a loopback streaming adapter that calls its native engine. Install the
reference engines in separate environments to run them one at a time on the
same GPU.

The Nano-vLLM adapter was verified with Python 3.12, PyTorch 2.8.0 with
CUDA 12.8, and FlashAttention 2.8.3. Install a FlashAttention build that
matches your PyTorch, Python, and CUDA versions, then install the tested
Nano-vLLM revision in that environment. [FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)

```bash
/path/to/nano-env/bin/python -m pip install 'transformers==4.57.1' \
  'git+https://github.com/GeeeekExplorer/nano-vllm.git@bb823b3e06983d71485a8e1f23715ebd87d98ef8'
```

```bash
CUDA_VISIBLE_DEVICES=0 python bench.py --compare-serving --launch-defaults \
  --config configs/qwen3.xml \
  --backends unillm vllm sglang nano-vllm \
  --vllm-python /path/to/vllm-env/bin/python \
  --sglang-python /path/to/sglang-env/bin/python \
  --nano-python /path/to/nano-env/bin/python \
  --prompt "The capital of France is" \
  --extra-prompt "A traveler comparing several capitals in Western Europe begins her itinerary in the capital of Spain, which is" \
  --selection 'separate:qkv_projection=separate' \
  --selection 'flash:attention=flash' \
  --selection 'paged:scheduler=cache-aware,kv_cache=paged,prefix=radix,attention=paged' \
  --output-tokens 32 --warmup 3 --runs 100 --detailed
```

Omit `--launch-defaults` to use running servers. The defaults are UniLLM at
`127.0.0.1:8765`, vLLM at `127.0.0.1:8000`, and SGLang at
`127.0.0.1:30000`. Override them with `--unillm-url`, `--vllm-url`, and
`--sglang-url`, or use `--backends` to measure a subset. Start the UniLLM web
server with the same XML file so its batch, chunk, and cache limits match.
To use an already running Nano-vLLM adapter, start
`python -m unillm.nano_server --model Qwen/Qwen3-0.6B` from the Nano-vLLM
environment and pass `--nano-vllm-url http://127.0.0.1:8766`.
Set `--served-model` if the reference servers expose a different API alias.
See the [vLLM serving docs](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)
and [SGLang serving docs](https://docs.sglang.ai/basic_usage/openai_api_completions.html).

Each server receives the same pretokenized prompts, generates a fixed number
of tokens with EOS ignored, and finishes one HTTP batch before the next batch
starts. Nano-vLLM uses its native sampler at temperature `1e-5` because it
requires a positive temperature. The other engines use greedy decoding.
Nano-vLLM's HTTP timings include the adapter's detokenization and streaming.
Warmup is excluded from the serving results.
Repeated prompts can benefit from each server's configured prefix cache.
The table reports client time to first text, estimated TPOT, end-to-end
batch latency, and output token and request throughput. Add `--detailed`
for time to second and last text, request completion latency, inter-chunk
gaps, input and total token throughput, and per-request output throughput.
Latency distributions include mean, standard deviation, min, max, and
P50/P90/P95/P99. Text deltas can combine or omit tokens, so inter-chunk
gaps are a client-side ITL proxy. Request completion is timestamped per
response. The batch timestamp also includes final stream metadata.

Optional `--slo-ttft-ms`, `--slo-tpot-ms`, and `--slo-latency-ms` flag requests
that meet all supplied goals. The benchmark reports qualifying requests
per second and the percentage that qualified. The latency goal is measured
per request. Use `--gpu-metrics-device 0` to sample device-wide NVIDIA
memory use, GPU utilization, and power every 100 ms. The device index is the
physical `nvidia-smi` index. The sampled memory includes reserved caches and
other processes on that GPU. Use `--json-out results.json` to save all metrics.
[NVIDIA AIPerf metrics](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference),
[vLLM benchmarking](https://docs.vllm.ai/en/stable/benchmarking/cli/)

### Compare with matched cache capacity

Use `--match-capacity` with `--launch-defaults` to compare equal serving
limits. Its default preset uses one GPU, BF16, greedy decoding, 256 total
tokens per request, four active request slots, and 1,024 usable KV token
slots. The benchmark sends identical input token IDs and requests 32
output tokens per prompt unless overridden. Prefix reuse is disabled in
UniLLM, vLLM, and SGLang. Nano-vLLM cannot reuse a prefix on the accepted
single-block prompts.

```bash
CUDA_VISIBLE_DEVICES=0 python bench.py --compare-serving --launch-defaults --match-capacity \
  --backends unillm nano-vllm sglang vllm \
  --nano-python /path/to/nano-env/bin/python \
  --sglang-python /path/to/sglang-env/bin/python \
  --vllm-python /path/to/vllm-env/bin/python \
  --prompt "The capital of France is" \
  --extra-prompt "A traveler comparing several capitals in Western Europe begins her itinerary in the capital of Spain, which is" \
  --warmup 5 --runs 100 --gpu-metrics-device 0 --detailed --json-out matched.json
```

The matched mode uses the pinned reference engine versions documented in
the serving comparison. It accounts for vLLM V1's reserved cache block and
SGLang 0.5.5's reserved context positions. CUDA graphs, page formats, and
runtime workspaces are engine-specific, so equal usable KV capacity can
still produce different device-wide VRAM readings.

Matched run on the RTX 6000 Ada with the 5- and 19-token prompts, 32 output
tokens per prompt, five warmup batches, and 100 timed batches per backend.

| Backend | TTFT P50 | TPOT P50 | Batch latency P99 | Output tok/s | Sampled peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| UniLLM optimized | 15.99 ms | 2.26 ms | 88.10 ms | 739.64 | 1,927 MiB |
| Nano-vLLM | 14.19 ms | 2.35 ms | 88.59 ms | 733.67 | 1,939 MiB |
| SGLang | 9.71 ms | 2.18 ms | 78.24 ms | 828.24 | 2,630 MiB |
| vLLM | 7.10 ms | 2.76 ms | 95.61 ms | 681.50 | 2,003 MiB |

### Qwen3-0.6B serving comparison

Measured on one RTX 6000 Ada with 5- and 19-token prompts, 32 output tokens
per prompt, 3 warmup batches, and 12 timed batches per case.

| Backend or selection | TTFT P50 | TPOT P50 | Batch latency P99 | Output throughput |
| --- | ---: | ---: | ---: | ---: |
| UniLLM XML default | 19.94 ms | 19.25 ms | 623.30 ms | 103.36 tok/s |
| UniLLM separate QKV | 20.37 ms | 19.48 ms | 636.76 ms | 102.06 tok/s |
| UniLLM FlashAttention | 14.57 ms | 13.99 ms | 456.97 ms | 142.22 tok/s |
| UniLLM paged attention with radix reuse | 30.42 ms | 34.36 ms | 1,104.93 ms | 58.27 tok/s |
| vLLM 0.10.2 defaults | 4.87 ms | 2.72 ms | 91.86 ms | 702.69 tok/s |
| SGLang 0.5.5 defaults | 10.62 ms | 2.17 ms | 87.57 ms | 811.35 tok/s |
| Nano-vLLM 0.2.0 defaults (`bb823b3`) | 14.36 ms | 2.51 ms | 92.93 ms | 694.19 tok/s |

SGLang used the same local checkpoint and the matching FlashInfer CUDA 12.8
JIT-cache wheel. Interpret batch P99 as exploratory at this sample size.
This workload measures warm, sequential HTTP batches.

### UniLLM decode profile

The profile used 12 warmed, synchronized calls to `InferenceEngine.step()`
with the same two prompts, followed by four decode steps in PyTorch
Profiler. Each step produced one token per prompt.

| UniLLM attention | Median step wall time | `cudaLaunchKernel` calls per step | Sum of CUDA activity durations per step |
| --- | ---: | ---: | ---: |
| Standard | 18.39 ms | 2,487 | 5.73 ms |
| FlashAttention | 16.36 ms | 1,542 | 4.54 ms |

The wall times exclude HTTP, tokenization, and streaming. CUDA activity
durations come from the separate profiler run and can overlap. The gap,
together with the high launch count, points to substantial eager execution
overhead. Standard attention also expands the grouped-query K and V heads
and executes separate score, mask, softmax, and value operations. Both
paths call `aten::cat` 198 times per step. That includes 112 K/V cache
concatenations across 28 layers and two requests, repeatedly copying the
stored history. Both paths dispatch attention once per request per layer.

Nano-vLLM batches attention over the active requests, writes new K/V into a
preallocated paged cache, compiles pointwise operations, and replays CUDA
graphs for decode. With the same Nano-vLLM engine, toggling graph replay
changed median decode step time from **12.05 ms** in eager mode to **2.44 ms**
with graphs (104 steps per mode, excluding the first batch in each mode).
The UniLLM paged reference path iterates through blocks with PyTorch
operations, which adds overhead on this short workload.
[Nano-vLLM model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py),
[Nano-vLLM attention](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py)

### Nano-vLLM module ablation

Run both directions in the same Nano-vLLM environment with the pinned revision
above. Set `QWEN3_CHECKPOINT` to a local Qwen3-0.6B snapshot containing weights
and tokenizer files.

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/nano-env/bin/python bench_nano_modules.py \
  --model "$QWEN3_CHECKPOINT" --warmup 15 --runs 60
CUDA_VISIBLE_DEVICES=0 /path/to/nano-env/bin/python bench_nano_modules.py \
  --model "$QWEN3_CHECKPOINT" --warmup 15 --runs 60 --on-unillm
```

The first command starts with the upstream model and substitutes one reference
module at a time. The second runs the original Nano-vLLM RMSNorm, RoPE, and
SwiGLU code inside UniLLM with layout adapters and the existing checkpoint
weights. Experiments apply only to the benchmark process. Each variant reports
the median synchronized model step, a nearby control, top-1 agreement, and
mean absolute logit difference. The Nano-vLLM control is its eager model
with compiled layers. The UniLLM control is dense input with FlashAttention.

The RTX 6000 Ada experiment used BF16, two fixed decode tokens, and context
lengths of 6 and 20. Prefill, scheduling, token sampling, and streaming are
outside the timing. The cache comparisons cover one page per request.
[Upstream Qwen3 modules](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py)

| Change inside Nano-vLLM | Median step | Δ versus nearby eager control |
| --- | ---: | ---: |
| CUDA graph replay | 2.26 ms | −9.36 ms |
| Original eager model | 11.64 ms | — |
| Dense token embedding | 11.64 ms | −0.04 ms |
| Separate Q, K, V projections | 11.92 ms | +0.29 ms |
| Eager Q/K RMSNorm | 13.17 ms | +1.53 ms |
| UniLLM on-demand RoPE | 13.34 ms | +1.75 ms |
| Dense output and MLP down projections | 11.46 ms | −0.05 ms |
| Separate residual add and compiled RMSNorm | 11.74 ms | +0.18 ms |
| Separate residual add and eager RMSNorm | 13.33 ms | +1.81 ms |
| Separate gate/up and eager SwiGLU | 11.57 ms | +0.01 ms |
| Dense LM head | 11.53 ms | +0.01 ms |
| Per-request paged FlashAttention | 12.77 ms | +1.20 ms |
| Per-request SDPA over paged views | 15.11 ms | +3.54 ms |
| Per-request SDPA with dense in-place KV | 14.17 ms | +2.69 ms |
| Per-request SDPA with append-only KV | 14.04 ms | +2.47 ms |
| Per-request standard attention with append-only KV | 21.59 ms | +9.99 ms |
| Reference layers and standard attention together | 22.83 ms | +11.26 ms |

CUDA graph replay accounts for the largest measured change. The standard
attention path adds about 7.5 ms over per-request SDPA with the same
append-only cache. Serializing the upstream paged kernel adds 1.20 ms.
Both dense cache-write strategies are within 0.2 ms of each other here.

| Change inside UniLLM | Median step | Δ versus nearby FlashAttention control |
| --- | ---: | ---: |
| Standard attention | 17.64 ms | +4.99 ms |
| Dense inputs with FlashAttention | 12.59 ms | — |
| Packed inputs with FlashAttention | 11.86 ms | −0.77 ms |
| Original Nano-vLLM Q/K RMSNorm | 13.35 ms | +0.65 ms |
| Original Nano-vLLM fused residual RMSNorm | 12.92 ms | +0.19 ms |
| Original Nano-vLLM cached and compiled RoPE | 13.28 ms | +0.54 ms |
| Original Nano-vLLM packed SwiGLU | 13.94 ms | +1.22 ms |
| All four original layer transplants together | 11.91 ms | −0.82 ms |

The four transplanted layer variants improved UniLLM by about 6% together.
Their individual effects depend on the surrounding layout and dispatch
path, so the deltas are measured independently. All rows agreed on both
next-token argmax values against their corresponding baseline. The largest
mean absolute logit difference was 0.0524. Longer contexts and multi-GPU
collectives fall outside this experiment.

### Decode trace for the fastest UniLLM selection

The serving sweep selected packed inputs, packed QKV, cached RoPE, and
FlashAttention. On the same RTX 6000 Ada with the same two Qwen3-0.6B prompts,
the full engine step gave these results. The time column is the median of
72 warmed, synchronized decode steps. Launch counts come from five
separately profiled steps. Direct launches sum the
`cudaLaunchKernel` and `cuLaunchKernel` host API calls.

| Engine | Median decode step | Direct launches per step | Graph launches per step |
| --- | ---: | ---: | ---: |
| UniLLM selected | 12.12 ms | 1,698 | 0 |
| Nano-vLLM, eager dispatch | 13.48 ms | 401 | 0 |
| Nano-vLLM, graph replay | 2.51 ms | 10 | 1 |

UniLLM packs tokens for projections but splits Q/K/V by request at every
layer. For two requests and 28 layers, this means 56 FlashAttention calls
and 112 K/V history concatenations per step. Nano-vLLM writes both requests'
new K/V into preallocated cache slots and runs one batched paged attention
call per layer. The runner updates fixed-size token, position, slot, and
block-table buffers and replays a captured forward pass. The LM head and
sampling run after replay. One graph launch submits many CUDA kernels.
[Nano-vLLM model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L195),
[Nano-vLLM attention](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py)

In a separate host-side timing pass, Nano-vLLM's `prepare_decode` took
about 0.06 ms in either mode. Time spent on the host inside `run_model`
dropped from 11.23 ms in eager mode to 0.08 ms with graph replay.
Graph submission is asynchronous. The full step includes waiting for
in-flight GPU work when sampled token IDs are copied back to the host.

## Playground metrics

| Metric | What it measures |
| --- | --- |
| Output and total token throughput | Generated tokens per second and prompt-plus-output tokens per second, including prefill |
| End-to-end latency | Browser request start to receiving the final output and metrics |
| Server latency | Wall-clock generation time, excluding model loading and tokenization |
| TTFT and TTST | Server time to the first and second output tokens |
| TPOT | Mean time per output token after the first, computed per request |
| ITL | Individual gaps between consecutive output tokens |
| TTOF | Browser time from clicking Run to the first visible text, including model loading when needed |
| Peak memory | Peak PyTorch-allocated GPU memory during generation, summed across active devices |
| Mean memory | Time-weighted PyTorch-allocated GPU memory sampled every 20 ms, summed across active devices |

For batched runs, the latest metrics average TTFT, TTST, and TPOT across
prompts and report total throughput and allocated GPU memory for the batch.
The latency table reports mean, P50, P90, P95, and P99 for matching prompt
batches, output limits, settings, prefix hits, and model-load states.
Server latency, TTFT, and TPOT use per-request samples. Browser latency and
TTOF use one sample per run. ITL uses per-token gaps. Request P99 is
exploratory below 100 observations. The displayed request rate excludes
idle time between runs.
[vLLM benchmark metric conventions](https://docs.vllm.ai/en/stable/cli/bench/serve/)

Both memory metrics include the resident model weights and are unavailable
for CPU runs. Use `--model` to point the web server at a different supported
checkpoint or `--device cpu` to run without a GPU.

For repeatable in-process measurements, use `bench.py --detailed` to show
P50/P90/P95/P99 and request throughput. Optional SLO thresholds report goodput,
counting only requests that meet all the supplied thresholds.

```bash
python bench.py --config configs/qwen3.xml --prompt "The capital of France is" \
  --output-tokens 32 --warmup 3 --runs 100 --detailed \
  --slo-ttft-ms 50 --slo-tpot-ms 20
```
