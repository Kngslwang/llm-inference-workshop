# UniLLM layer selections

Compare individual model layers and their input layout with the same
checkpoint. UniLLM currently runs the dense baseline and offers two QKV
choices. The table links the original implementations for the other choices
so they can be evaluated one layer at a time.

## Layer comparison

The rows follow the model from input IDs to logits. The baseline symbols
are in [Hugging Face's Qwen3 implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py).

| Stage | Hugging Face Qwen3 reference | Nano-vLLM original implementation | UniLLM selection status |
| --- | --- | --- | --- |
| Input layout | Dense `input_ids` shaped `[batch, sequence]`, with a mask for padding | Packed input IDs in [`ModelRunner.prepare_prefill`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py) | Dense today. Packed planned. |
| Token embedding | `Qwen3Model.embed_tokens` uses `nn.Embedding` | [`VocabParallelEmbedding`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py) | Dense today. Vocabulary sharding planned. |
| QKV projection | `Qwen3Attention.q_proj`, `k_proj`, and `v_proj` | [`QKVParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) | `separate` and `packed` runnable on one device. Tensor sharding planned. |
| QK normalization and RoPE | QK `Qwen3RMSNorm` and `Qwen3RotaryEmbedding` | [Qwen3 QK normalization](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/models/qwen3.py) and [rotary embedding](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/rotary_embedding.py) | Shared by both QKV choices. |
| Attention | `Qwen3Attention` calls an attention backend | [`Attention`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py) uses FlashAttention with paged KV support | Standard causal attention today. FlashAttention and paged KV planned. |
| Output projection | `Qwen3Attention.o_proj` uses `nn.Linear` | [`RowParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) | Dense today. Row-parallel planned. |
| Residual and RMSNorm | Separate residual add and `Qwen3RMSNorm` | [`RMSNorm.add_rms_forward`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py) | Separate today. Fused planned. |
| SwiGLU MLP | `Qwen3MLP` uses separate gate and up projections | [`MergedColumnParallelLinear`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py) and [`SiluAndMul`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/activation.py) | Separate today. Packed gate and up planned. |
| Final RMSNorm | `Qwen3Model.norm` | [`RMSNorm.rms_forward`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py) | Shared by both QKV choices. |
| LM head | `Qwen3ForCausalLM.lm_head` uses `nn.Linear` | [`ParallelLMHead`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py) | Dense today. Vocabulary sharding planned. |

## Packed input tokens

For requests with three and two tokens, dense input has shape `[2, 3]`
and one padding slot. A packed prefill has five token IDs in one buffer
and cumulative query lengths `[0, 3, 5]`. Per-token positions preserve each
request's positions, and the boundaries tell attention which tokens can
attend to one another. [Nano-vLLM prefill input preparation](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)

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
| `separate` (default) | Three linears compute Q, K, and V independently | Load weights into three projections |
| `packed` | One linear produces a wider output, which is split into Q, K, and V | Copy the original Q, K, and V tensors into slices of one projection |

Packing happens once at load time. It applies on a single device. Tensor
parallelism is a separate setting and would shard the projection across
devices.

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
