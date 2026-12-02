# How UniLLM got faster

The largest improvement came from changing what happened on every decode step.
Early UniLLM submitted many small PyTorch operations and ran attention separately
for each request. The optimized path batches attention against reusable KV
storage, replays the decoder as a CUDA graph, and compiles several layer
operations inside the graph. The model is Qwen3-0.6B throughout the benchmarks.

## The same-workload comparison

On one RTX 6000 Ada, median time per output token (TPOT) fell from
**18.50 ms to 2.18 ms** and output throughput rose from **107.59 to
761.21 tok/s**. That is **7.1×** the output throughput. Median time to
first token (TTFT) moved from **19.79 ms to 15.94 ms**. The short batch
spent most of its time producing tokens after the first one.

| Milestone configuration | TTFT P50 | TPOT P50 | Output tok/s |
| --- | ---: | ---: | ---: |
| Naive-style path with separate Q/K/V and standard attention | 19.79 ms | 18.50 ms | 107.59 |
| Pack QKV | 20.32 ms | 19.05 ms | 104.70 |
| Switch to eager FlashAttention | 14.01 ms | 13.10 ms | 151.56 |
| Pack inputs and cache RoPE | 13.38 ms | 12.37 ms | 161.05 |
| Batch KV attention and replay CUDA graphs | 14.56 ms | 3.75 ms | 487.09 |
| Compile RMSNorm and RoPE, fuse residual norm, and pack SwiGLU, with packed QKV | 15.94 ms | 2.18 ms | 761.21 |

The sweep ran all six configurations in the current serving harness with
PyTorch 2.8, BF16, two prompts of 5 and 19 tokens, and 32 generated tokens
per prompt. Each configuration had five warmup batches and 30 timed
batches. The naive-style row recreates the early layer and attention
choices in the current batched runner. The historical code itself handled
one request. The graph row changes cache writes, attention batching, and
launch mode together. The profiler and ablations below help explain those
effects. [Serving harness](../unillm/serving_bench.py#L458)

## 1. The first working implementation

The first code-bearing commit was `2434bec`. The earlier `93e5d3e` commit
contained only the README. The first generation loop handled one request.
It passed the full prompt into the first forward pass, selected the next token
with `argmax`, then fed that one token into each subsequent forward pass.
It kept a KV cache and projected only the last hidden position to logits.
Every iteration used `current.item()` to bring the sampled token back to the
CPU so Python could check for EOS. [Original greedy loop](https://github.com/Kngslwang/uni-llm/blob/2434bec7a8306793807abff95536d3dd26c6092b/unillm/engine/decoding/greedy.py#L41)

The decoder layers and attention math were local. Transformers supplied the
initial `DynamicCache`. Separate linear layers projected Q, K, and V.
The attention code expanded K and V to match the query head count, built a
causal mask, multiplied Q by K, masked the scores, applied softmax, and
multiplied the resulting weights by V. Each tensor operation could enqueue
its own GPU work. [Original decoder cache](https://github.com/Kngslwang/uni-llm/blob/2434bec7a8306793807abff95536d3dd26c6092b/unillm/models/_decoder.py#L56)
· [Original Q/K/V projections](https://github.com/Kngslwang/uni-llm/blob/2434bec7a8306793807abff95536d3dd26c6092b/unillm/layers/transformer.py#L67)
· [Original attention math](https://github.com/Kngslwang/uni-llm/blob/2434bec7a8306793807abff95536d3dd26c6092b/unillm/engine/attention/standard.py#L40)

Use Git to inspect the historical loop in a checkout.

```bash
git show 2434bec:unillm/engine/decoding/greedy.py | nl -ba
```

## 2. Local cache and batching made the engine configurable

Commit `d626fc4` introduced the local contiguous KV cache. It keeps one
key/value pair per layer and appends the next token with two `torch.cat`
calls. Concatenation allocates a new tensor and copies the old history.
With two requests and 28 layers, that is **112 KV concatenations per decode
step**. The scheduler later grouped requests into steps, admitted them
against slot and cache budgets, and tracked prefill separately from decode.
[First local KV cache](https://github.com/Kngslwang/uni-llm/blob/d626fc486a64029d13008518ffe380ae468ce720/unillm/engine/kv_cache/contiguous.py#L17)
· [Current cache update](../unillm/engine/kv_cache/contiguous.py#L17)
· [Scheduler admission](../unillm/engine/scheduler/batching.py#L22)
· [Prefill and decode scheduling](../unillm/engine/runner.py#L224)

Packed QKV replaced three projection calls with one larger linear call and
split its output into Q, K, and V. Packed inputs also let the embedding and
projection layers process real tokens together without padding each prompt
to the longest one. The original packed forward still split Q/K/V back into
requests in each layer's attention callback. With two requests and 28 layers,
that meant **56 separate attention calls per step**. [Packed QKV](../unillm/layers/projection.py#L11)
· [Pack inputs and positions](../unillm/models/_decoder.py#L224)
· [Split per-request attention](../unillm/models/_decoder.py#L236)

Packing QKV alone delivered no throughput gain in this sweep. The benefit
from eliminating two projection launches was small beside the cost of
eager attention and the rest of the decoder. A follow-up ablation changed
only QKV on the fully optimized stack. Packed QKV reached **763.06 tok/s**
with **2.18 ms TPOT P50**. Separate QKV reached **691.70 tok/s** with
**2.44 ms TPOT P50**, and the repeat gave **690.90 tok/s**. The effect
depends on the surrounding implementation. [Optimized-stack QKV ablation](benchmarks.md#layer-ablation-with-cuda-graphs)

## 3. FlashAttention removed much of the eager attention work

The `flash` selection delegates scaled dot-product attention to PyTorch's
CUDA FlashAttention backend and enables grouped-query support. This avoids
the reference path's explicit head replication and separate score, mask,
softmax, and value operations. It still updates the cache and runs the
kernel individually for each request. Cached RoPE also reuses precomputed
sine and cosine tables. [Standard attention](../unillm/engine/attention/standard.py#L45)
· [PyTorch FlashAttention](../unillm/engine/attention/flash.py#L8)
· [Cached RoPE lookup](../unillm/layers/transformer.py#L58)

An earlier direct GPU profile counted **2,487** `cudaLaunchKernel` host calls
per standard decode step and **1,542** per FlashAttention decode step.
At these short contexts, swapping dense in-place KV for append-only KV in a
separate per-request SDPA ablation changed median time by less than 0.2 ms.
That points to attention execution and dispatch as the immediate costs,
while in-place KV becomes important for giving CUDA graph replay stable
storage. The separate blockwise paged implementation loops over blocks
with PyTorch operations and was slower on this workload. [Decode profile](benchmarks.md#unillm-decode-profile)
· [Attention and KV ablation](benchmarks.md#nano-vllm-module-ablation)
· [Blockwise paged attention](../unillm/engine/attention/online.py#L46)

## 4. Batched attention and CUDA graph replay changed the hot loop

The `flash-graph` selection preallocates a KV arena with reusable rows.
Prefill writes K/V into its row. At decode, all active requests' token IDs,
positions, and row indices go into a fixed-size GPU metadata tensor.
FlashAttention receives the batch's queries, cached lengths, and row indices
in a single call per layer. The same call appends the new keys and values
in place. Each row attends to its own history up to its current length.
That reduces the two-request workload to **28 batched attention calls per
step** and removes the recurring KV history concatenations.
[Prefill writes](../unillm/engine/decoding/cuda_graph.py#L25)
· [Batched KV attention](../unillm/engine/decoding/cuda_graph.py#L52)
· [Arena sizing](../unillm/engine/decoding/cuda_graph.py#L121)

For each batch size, UniLLM warms the decoder and captures its forward
pass. Later decode steps copy new metadata into the same buffers and call
`graph.replay()`. The launch submits the captured sequence of GPU work
without Python dispatching each operation again. In the default
`decoder` scope, the LM head and greedy selection run after replay.
The optional [`greedy` scope](kernel-graph-combinations.md) captures both.
Prefill takes the regular forward path.
Growing the arena invalidates the captured graphs because their buffers
move. [Prefill/decode routing](../unillm/engine/runner.py#L250)
· [Graph capture and replay](../unillm/engine/decoding/cuda_graph.py#L74)
· [Arena growth](../unillm/engine/decoding/cuda_graph.py#L131)

The Nano-vLLM control confirmed the effect of replay on the same engine.
Disabling it raised median engine decode time from **2.51 ms to 13.48 ms**.
The replay path used **10 direct host kernel launches and one CUDA graph
launch** per step. The eager path used **401 direct launches**.
The graph still executes its captured GPU kernels.
[Engine-step profiler results](benchmarks.md#decode-trace-for-the-fastest-unillm-selection)
· [Nano-vLLM replay source](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L195)

## 5. Layer fusion reduced the GPU work inside each replay

| Layer change | What it does | TPOT P50 |
| --- | --- | ---: |
| Original CUDA graph preset | Control | 4.53 ms |
| Compiled RMSNorm | Compiles normalization reductions and pointwise operations for Q/K and the decoder | 3.53 ms |
| Cached, compiled RoPE | Reuses sine and cosine tables and compiles the Q/K rotations | 4.14 ms |
| Fused residual add + RMSNorm | Carries the residual through the decoder and combines the add and normalization | 3.99 ms |
| Packed SwiGLU | Uses one gate/up projection and a compiled activation and multiply | 4.46 ms |
| All four | Combined preset | **3.02 ms** |

Each single change was measured independently against the original graph
preset on PyTorch 2.6 with 24 timed batches. Compiled RMSNorm delivered
the largest individual gain. Packed SwiGLU barely moved aggregate
throughput on its own, and a later combined test showed a small benefit.
These changes affect overlapping costs, so their isolated gains cannot be
added together. [RMSNorm](../unillm/layers/transformer.py#L13)
· [RoPE compilation](../unillm/layers/transformer.py#L89)
· [Fused residual flow](../unillm/layers/transformer.py#L168)
· [Packed SwiGLU](../unillm/layers/variants.py#L22)
· [Layer ablation results](benchmarks.md#layer-ablation-with-cuda-graphs)

## 6. Memory is a separate result

The large default-server VRAM difference reflected how many KV tokens
were reserved. The short-request UniLLM preset reserved four rows of
64 tokens, or **28 MiB** of BF16 KV. The matched-capacity preset reserved
four rows of 256 tokens, or **112 MiB**, and set the reference engines to
the same **1,024 usable KV token slots**. At equal serving limits, sampled
peak VRAM was **1,927 MiB for UniLLM**, **1,939 MiB for Nano-vLLM**,
**2,630 MiB for SGLang**, and **2,003 MiB for vLLM**. Those totals also
include weights and runtime buffers. [Matched preset](../configs/qwen3-graph-matched.xml#L12)
· [Capacity settings](../unillm/serving_bench.py#L206)
· [Matched benchmark results](benchmarks.md#compare-with-matched-cache-capacity)

## Ablation from the optimized preset

✓ means enabled. Each layer row switches off one optimization from the
current preset. Packed inputs and the cached RoPE tables are held fixed
except in the naive-style baseline, which uses dense inputs and
on-demand RoPE.
The last column shows median engine decode time for a two-request batch
on the RTX 6000 Ada with PyTorch 2.8. The timed steps use the same prompt
and continuation token IDs and exclude HTTP and prefill.

| Module switched off | Packed QKV | FlashAttention | Batched KV | CUDA graphs | Compiled RMSNorm | Compiled RoPE | Fused residual norm | Packed SwiGLU | Decode step ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Full optimized preset** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **2.15 ms** |
| Packed QKV | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 2.40 ms |
| Compiled RMSNorm | ✓ | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | 2.69 ms |
| Compiled RoPE | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ | ✓ | 2.54 ms |
| Fused residual norm | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ | 2.19 ms |
| Packed SwiGLU | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | 2.23 ms |
| CUDA graphs | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | ✓ | 11.90 ms |
| Batched KV and CUDA graphs | ✓ | ✓ | — | — | ✓ | ✓ | ✓ | ✓ | 13.44 ms† |
| FlashAttention, batched KV, and CUDA graphs | ✓ | — | — | — | ✓ | ✓ | ✓ | ✓ | 19.51 ms† |
| **All listed optimizations (naive-style baseline)** | — | — | — | — | — | — | — | — | **18.14 ms** |

The CUDA graph path calls batched FlashAttention with preallocated KV.
Turning off only replay retains that kernel and cache. Switching to
per-request FlashAttention also switches off graph replay and batched KV.
† The two marked rows are a separate paired run. That pair isolates switching
from per-request FlashAttention to standard attention while both use eager
execution and per-request KV.

The naive-style baseline uses separate Q, K, and V projections, standard
attention, and the append-only KV cache that supports autoregressive
decoding. It uses the current two-request benchmark harness. The full
optimized preset reduces median decode step time from **18.14 ms to
2.15 ms**, about **8.5×**. The naive-style baseline resets several settings
together. Use the marked pair to isolate FlashAttention.
[Graph and attention path](../unillm/engine/decoding/cuda_graph.py#L52)

## Does packed QKV depend on another optimization?

A paired decode ablation held the checkpoint, prompts, and continuation
token IDs fixed. Each row alternated packed and separate QKV over six
warmed 32-token generations per option. The numbers are medians of the
per-generation median decode step times, excluding the initial and final
steps. This measures engine time on the RTX 6000 Ada with PyTorch 2.8.
HTTP and streaming are outside this test.

| Surrounding configuration | Packed | Separate | Time saved by packing |
| --- | ---: | ---: | ---: |
| Historical-style standard attention | 17.90 ms | 18.14 ms | 0.24 ms |
| Eager per-request PyTorch FlashAttention with optimized layers | 15.20 ms | 15.59 ms | 0.39 ms |
| Eager batched FlashAttention with optimized layers | 11.90 ms | 12.18 ms | 0.28 ms |
| CUDA graph with original layers | 3.76 ms | 4.00 ms | 0.24 ms |
| CUDA graph without compiled RMSNorm | 2.69 ms | 2.93 ms | 0.25 ms |
| CUDA graph without compiled RoPE | 2.54 ms | 2.79 ms | 0.25 ms |
| CUDA graph without fused residual normalization | 2.19 ms | 2.45 ms | 0.26 ms |
| CUDA graph without packed SwiGLU | 2.23 ms | 2.49 ms | 0.25 ms |
| Fully optimized CUDA graph | 2.15 ms | 2.40 ms | 0.25 ms |

The batched eager and fully optimized graph rows use the same cache,
attention kernel, and optimized layers. The absolute QKV saving changes
by about **0.03 ms** between them. Its share of the separate-QKV step rises
from **2.3% to 10.6%** after replay shrinks the rest of the step. Removing
any one of the four layer optimizations leaves roughly the same absolute
saving on the graph path. The original HTTP milestone sweep showed a small
reversal on standard attention. The controlled decode test and a follow-up
HTTP sweep both favored packing. The HTTP sweep held the other settings
fixed and tested separate, packed, packed, separate in that order, with
five warmup and 15 timed batches per case. Packed QKV gave 18.36 ms TPOT
P50 in both runs. Separate QKV gave 18.59 and 18.52 ms. The difference
is small enough that the standard-attention ranking should be treated
as workload- and run-dependent. [QKV dispatch](../unillm/layers/transformer.py#L136)
· [Batched decode and graph replay](../unillm/engine/decoding/cuda_graph.py#L74)

The profiler counted **56 fewer GEMM/GEMV kernel events per step** with
packed QKV in both the eager batched and graphed variants. That matches
two fewer projections in each of the 28 decoder layers. Both graph
variants submitted one graph replay per step. The reduced number of GPU
kernel events is inside that replay. [Three projections or one](../unillm/layers/transformer.py#L137)
· [Packed projection](../unillm/layers/projection.py#L11)

## Run the optimized path

```bash
python -m unillm.web --config configs/qwen3-graph-optimized.xml
```

The preset selects packed inputs and QKV, compiled RMSNorm and RoPE, fused
residual normalization, packed SwiGLU, and batched graph decode. The first
run for a new shape can include compilation and graph capture. The
playground exposes the individual layer switches. [Optimized XML](../configs/qwen3-graph-optimized.xml#L5)
· [Layer configuration](../unillm/layers/variants.py#L61)
· [FlashAttention setup](configuration.md#batched-cuda-graph-decoding)

The separate-QKV preset keeps the same settings for every other layer.
[Separate-QKV XML](../configs/qwen3-graph-separate-qkv.xml#L6)
