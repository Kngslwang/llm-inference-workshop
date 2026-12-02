# UniLLM layer selections

Compare individual model layers and their input layout with the same
checkpoint. Every selectable row below can run independently of the other
selections. UniLLM uses standard causal attention and contiguous KV across
the comparisons.

## Layer comparison

The rows follow the model from input IDs to logits. The baseline symbols
are in [Hugging Face's Qwen3 implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py).

| Stage | Hugging Face Qwen3 reference | Nano-vLLM original implementation | UniLLM selection status |
| --- | --- | --- | --- |
| Input layout | Dense `input_ids` shaped `[batch, sequence]`, with a mask for padding | Packed input IDs in [`ModelRunner.prepare_prefill`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py) | `input_layout`: `dense`, `packed` |
| Token embedding | `Qwen3Model.embed_tokens` uses `nn.Embedding` | [`VocabParallelEmbedding`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py) | `embedding`: `dense`, `vocab_parallel` |
| QKV projection | `Qwen3Attention.q_proj`, `k_proj`, and `v_proj` | [`QKVParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) | `qkv_projection`: `separate`, `packed`, `tensor_parallel` |
| QK normalization and RoPE | QK `Qwen3RMSNorm` and `Qwen3RotaryEmbedding` | [Qwen3 QK normalization](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/models/qwen3.py) and [rotary embedding](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/rotary_embedding.py) | `rms_norm`: `eager`, `compiled`. `rope`: `standard`, `cached`, `cached-fused` |
| Attention | `Qwen3Attention` calls an attention backend | [`Attention`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py) uses FlashAttention with paged KV support | Standard causal attention for all ablations |
| Output projection | `Qwen3Attention.o_proj` uses `nn.Linear` | [`RowParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) | `output_projection`: `dense`, `row_parallel` |
| Residual and RMSNorm | Separate residual add and `Qwen3RMSNorm` | [`RMSNorm.add_rms_forward`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py) | `residual_norm`: `separate`, `fused` |
| SwiGLU MLP | `Qwen3MLP` uses separate gate and up projections | [`MergedColumnParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) and [`SiluAndMul`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/activation.py) | `mlp`: `separate`, `packed`, `tensor_parallel` |
| Final RMSNorm | `Qwen3Model.norm` | [`RMSNorm.rms_forward`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py) | Shared norm, optionally fused with the final residual add |
| LM head | `Qwen3ForCausalLM.lm_head` uses `nn.Linear` | [`ParallelLMHead`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py) | `lm_head`: `dense`, `vocab_parallel` |

## Packed input tokens

For requests with three and two tokens, dense input has shape `[2, 3]`
and one padding slot. A packed prefill has five token IDs in one buffer
and cumulative query lengths `[0, 3, 5]`. UniLLM runs the linear layers on
the flat buffer and uses those boundaries to call standard attention
separately for each request, with independent positions and KV caches.
[Nano-vLLM prefill input preparation](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)

## Token embedding

`nn.Embedding` keeps the full vocabulary table on one device and looks up
each input token directly. With Nano-vLLM's `VocabParallelEmbedding`, each
GPU holds a range of vocabulary rows. Each rank looks up its local tokens
and contributes zeros for the rest. An all-reduce reconstructs the same
embedding output on each rank. The comparison should report per-GPU weight
memory and lookup latency including communication. [Nano-vLLM embedding implementation](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py)

For checkpoints with tied weights, the embedding and LM head need compatible
vocabulary shards so they can keep sharing the same weights.

## Output projection

A dense `nn.Linear` consumes the full attention output. With
`RowParallelLinear`, each rank consumes its shard of the input features
and multiplies by the corresponding weight columns. An all-reduce sums the
partial outputs, and the bias is added only once. [Nano-vLLM linear implementation](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py)

## QKV projection

| Config value | Computation | Checkpoint loading |
| --- | --- | --- |
| `separate` (ablation baseline) | Three linears compute Q, K, and V independently | Load weights into three projections |
| `packed` (Qwen3 XML and web default) | One linear produces a wider output, which is split into Q, K, and V | Copy the original Q, K, and V tensors into slices of one projection |
| `tensor_parallel` | Each rank projects and attends over its local heads | Shard the packed weights over whole query and KV heads |

Packing and optional sharding happen at load time. If only QKV is sharded,
the ranks gather attention outputs before the dense output projection.
Enabling `output_projection=row_parallel` with sharded QKV consumes the
local attention outputs directly.

Set `qkv_projection` in [the XML config](../configs/qwen3.xml) to `separate`
or `packed`, then run the same command for each configuration.

```xml
<uni-llm>
    <model_id>Qwen/Qwen3-0.6B</model_id>
    <device>cuda</device>
    <qkv_projection>packed</qkv_projection>
    <max_new_tokens>64</max_new_tokens>
</uni-llm>
```

```bash
uni-llm --config configs/qwen3.xml --prompt "The capital of France is" --out completion.txt
```

Python callers can pass the same value to
`Qwen3ForCausalLM.from_pretrained(model_id, qkv_projection="packed")` or the
equivalent Llama loader.

## Single-GPU default

On an RTX 6000 Ada, `tune.py` screened all 32 single-device combinations
with the full Qwen3-0.6B checkpoint in BF16. Each trial used one warm chat
request with a 28- or 96-token input and a fixed 32-token output. The
finalists and baseline were measured seven times per prompt. Configurations
are ranked by the average of the two per-prompt median generation latencies.

| Configuration | Generation latency | TTFT | Output throughput |
| --- | ---: | ---: | ---: |
| Dense baseline with separate QKV | 411.13 ms | 13.41 ms | 77.83 tok/s |
| Packed QKV with all other settings at baseline | 398.27 ms | 13.10 ms | 80.35 tok/s |

The packed QKV setup is the default in [`configs/qwen3.xml`](../configs/qwen3.xml).
It delivered 3.2% higher output throughput on this workload. The sweep
does not rank tensor-parallel setups or concurrent workloads.

```bash
CUDA_VISIBLE_DEVICES=0 python tune.py --config configs/qwen3.xml
```

## Run layer ablations

The full comparison starts from the dense baseline and changes one setting
per row. The example uses the same two unequal-length prompts for every row.
Run it with at least two GPUs to include the sharded choices.

```bash
torchrun --standalone --nproc-per-node=2 bench.py --config configs/qwen3.xml \
  --prompt "The capital of France is" \
  --extra-prompt "Explain in a few sentences why an inference engine stores keys and values for tokens it has already processed. Then give a concrete example using a conversation with two turns. Keep the explanation clear and use plain language." \
  --ablate-layer all --output-tokens 32 --warmup 2 --runs 5
```

Replace `all` with a field name such as `mlp` to compare only that layer.
With plain `python bench.py`, `all` runs the single-device variants.
If direct NCCL peer traffic stalls on your host, try prefixing the
`torchrun` command with `NCCL_P2P_DISABLE=1`.
The sharded choices require vocabulary size, feature widths, and relevant
head counts to divide evenly across ranks. Each rank loads the standard
checkpoint on the host and transfers its selected shards to its GPU.
Independent embedding or LM-head ablations keep the other side dense.
Selecting both sharded variants preserves tied weights on each rank.
The parallel LM head gathers vocabulary logits on every rank so the
existing greedy loop can select the same tokens on all ranks.

CUDA fusion uses TorchInductor for the residual add and normalization
and for SwiGLU activation. Warmup runs cover compilation. Timings exclude
checkpoint loading and tokenization and use the slowest rank per run.
TPOT is time per subsequent token for each request. Throughput counts
output tokens across the prompt batch, including prefill time.

### Qwen3-0.6B results

Full Qwen3-0.6B in BF16 on two RTX 6000 Ada GPUs, with 5- and 42-token
prompts and 32 generated tokens per request. The host needed
`NCCL_P2P_DISABLE=1` for this run. The baseline and nonsharded variants
replicate the workload on both ranks. The sharded variants include the
cost of inter-GPU communication. Results are medians over five timed runs.

| Selection | TTFT (ms) | TPOT (ms) | Total (ms) | Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 14.37 | 13.88 | 445.20 | 143.76 |
| `input_layout=packed` | 18.02 | 18.29 | 585.10 | 109.38 |
| `embedding=vocab_parallel` | 14.37 | 13.93 | 446.28 | 143.41 |
| `qkv_projection=packed` | 13.81 | 13.55 | 433.91 | 147.50 |
| `qkv_projection=tensor_parallel` | 16.93 | 16.39 | 525.05 | 121.89 |
| `rope=cached` | 14.33 | 13.81 | 442.42 | 144.66 |
| `output_projection=row_parallel` | 16.20 | 15.84 | 507.31 | 126.16 |
| `residual_norm=fused` | 16.45 | 15.09 | 483.57 | 132.35 |
| `mlp=packed` | 16.72 | 15.91 | 510.14 | 125.46 |
| `mlp=tensor_parallel` | 18.33 | 17.49 | 560.26 | 114.23 |
| `lm_head=vocab_parallel` | 14.08 | 13.67 | 437.93 | 146.14 |

Packed QKV had the highest observed throughput on this workload. Packed input
saves padding work in the linear layers, but the packed path calls the standard
attention backend separately for each request in every layer. This result
measures that implementation with dense attention.

On the same two prompts, every individual variant and the combined variant
selected the same top token as the baseline at prefill and at one forced
cached decode step. The largest per-prompt relative L2 difference in BF16
logits was 2.85% across the individual variants and 2.52% for the combined
configuration. These checks cover those two steps.

## QKV comparison metrics

Run both QKV choices on the same checkpoint and prompt from the repository
root after installing the inference dependencies:

```bash
python bench.py --config configs/qwen3.xml \
  --prompt "The capital of France is" \
  --qkv-projection both --output-tokens 32 --warmup 2 --runs 5
```

Use `--qkv-projection separate` or `--qkv-projection packed` for one choice.
Omitting the flag uses the XML selection. The benchmark reports medians for
time to first token (TTFT), mean time per output token after the first (TPOT),
total generation latency, and output tokens per second including prefill.
Each run generates the same fixed number of tokens, continuing past EOS for
consistent work. Model loading and tokenization happen outside the timer.

On an RTX 6000 Ada, the command above generated 32 tokens from a 5-token
prompt with the full Qwen3-0.6B checkpoint.

| QKV | TTFT | TPOT | Total latency | Output throughput |
| --- | ---: | ---: | ---: | ---: |
| Separate | 13.40 ms | 13.21 ms | 423.48 ms | 75.56 tok/s |
| Packed | 13.18 ms | 12.93 ms | 414.84 ms | 77.14 tok/s |

The projection-only microbenchmark below used synthetic BF16 weights with
Qwen3-0.6B dimensions on an RTX 6000 Ada. Latency is the median of seven
rounds, each averaging 250 calls timed with CUDA events.

| Batch | Tokens per request | Separate latency | Packed latency | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 20.76 µs | 8.94 µs | 2.32× |
| 16 | 1 | 21.84 µs | 9.17 µs | 2.38× |
| 1 | 128 | 26.11 µs | 9.09 µs | 2.87× |
| 1 | 1,024 | 50.76 µs | 38.21 µs | 1.33× |

Both paths stayed below 0.25% relative L2 error against an FP32 projection
reference. Compare each layer with the same weights, input shape, and dtype,
and report the GPU count for any sharded variant.
