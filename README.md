# UniLLM

UniLLM is a scaffold for a configurable GPU inference engine targeting
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). `EngineConfig` defines
the model, device, and component choices.
The repository includes runnable PyTorch model implementations, a single-prompt
generation CLI, and a timed QKV comparison. Engine scheduling and batched
benchmarking are future work.

```text
unillm/
├── engine/
│   ├── scheduler/
│   ├── kv_cache/
│   ├── prefix/
│   ├── attention/
│   ├── decoding/
│   ├── compression/
│   └── parallelism/
├── layers/
├── models/
│   ├── qwen3.py
│   └── llama3.py
├── utils/
├── chat.py
└── config.py
bench.py
example.py
.gitignore
```

## Selections

### Model layers

| Stage | Runnable today | Planned alternatives |
| --- | --- | --- |
| Input layout | Dense token IDs with optional padding mask | Packed token IDs with sequence boundaries |
| Token embedding | `nn.Embedding` | `VocabParallelEmbedding` |
| QKV projection | Separate Q, K, V (`separate`) or one packed linear (`packed`) | Tensor-parallel `QKVParallelLinear` |
| QK normalization and RoPE | Qwen3 QK RMSNorm and rotary embeddings | |
| Attention | Standard causal attention | FlashAttention, paged attention |
| Output projection | `nn.Linear` | `RowParallelLinear` |
| Residual and RMSNorm | Separate residual add and RMSNorm | Fused add and RMSNorm |
| SwiGLU MLP | Separate gate and up projections | Packed gate and up projections, tensor-parallel SwiGLU |
| Final RMSNorm | RMSNorm | |
| LM head | Dense vocabulary projection | `ParallelLMHead` |

Set `<qkv_projection>separate</qkv_projection>` or
`<qkv_projection>packed</qkv_projection>` in [`configs/qwen3.xml`](configs/qwen3.xml).
Both paths load the same checkpoint. The [layer comparison](docs/module-selections.md)
links the original implementations and includes the latency and throughput benchmark.

### Engine components

| Component | Runnable today | Planned alternatives |
| --- | --- | --- |
| Scheduler | One request at a time | Static batching, continuous batching, cache-aware scheduling |
| KV cache manager | Contiguous KV cache | Paged KV cache |
| Prefix reuse | No reuse across requests | Hash-based automatic prefix caching (APC), tree-based RadixAttention |
| Attention backend | Standard causal attention | FlashAttention, paged attention |
| Decoding | Greedy autoregressive decoding | Sampling, speculative decoding with EAGLE, Medusa, DFlash, or tree speculation |
| Compression | Model and KV cache in floating point | Weight quantization and KV cache quantization as independent choices |
| Parallelism | Single GPU | Tensor, pipeline, expert, and sequence/context parallelism |

In the planned runtime, the scheduler groups requests for prefill and decode.
The prefix system checks for reusable KV states, and the KV cache manager
allocates storage for new states. Model layers use the configured attention
kernel to access those states during execution. The decoding strategy handles
token selection and, for speculative methods, candidate verification. For
example, the planned PagedAttention path pairs paged cache allocation with the
paged attention kernel. The scaffold accepts strategy selections without
checking their runtime compatibility.

## Local models

`unillm.models.qwen3` and `unillm.models.llama3` are plain PyTorch modules.
UniLLM owns the model configuration, RoPE, forward pass, output types, and
KV cache. Its checkpoint loader reads local or Hub `config.json` files and
loads single-file or sharded SafeTensors checkpoints. Transformers is used
for tokenization in the examples and CLI; the model and attention modules
can be imported independently of it.

```python
import torch
from transformers import AutoTokenizer

from unillm.models import QWEN3_0_6B
from unillm.models.qwen3 import Qwen3ForCausalLM

tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
model = Qwen3ForCausalLM.from_pretrained(QWEN3_0_6B).to("cuda").eval()
input_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to("cuda")

with torch.inference_mode():
    prefill = model(input_ids, use_cache=True, logits_to_keep=1)
    next_id = prefill.logits.argmax(dim=-1)
    decode = model(next_id, past_key_values=prefill.past_key_values, logits_to_keep=1)
```

The standard backend handles dense causal attention and accepts a 2-D padding
mask spanning the cached and current tokens. Its
[`ContiguousKVCache`](unillm/engine/kv_cache/contiguous.py) stores K/V by layer.
The local models cover full causal Qwen3 and text-only Llama 3, with default
or Llama 3 RoPE scaling.

Pass an `attention_kernel` to either model to change how it reads and writes
the cache. The kernel receives post-RoPE Q/K/V, layer index, cache positions,
and optional `attention_metadata` for data like a paged cache's block table
and slot mapping. If the custom cache does not expose `get_seq_length()`,
pass `cache_position` explicitly. See
[`AttentionKernel`](unillm/engine/attention/standard.py) for the full contract.

A future decode accelerator can submit multiple candidate tokens in one
forward call and inspect their logits. The standard cache updates in place.
Call `cache.truncate(accepted_length)` with the total length of the accepted
prefix to drop rejected candidates from every layer. FlashAttention, paged
cache allocation, and speculative verification are still to be implemented.

## Command line

From the repository root, install the CLI into your Python environment and run
the included [Qwen3 config](configs/qwen3.xml).

```bash
python -m pip install -e '.[inference]'
uni-llm --config configs/qwen3.xml --prompt "The capital of France is" --out completion.txt
```

Use `--out -`, `--out ''`, or omit `--out` to write to stdout. A file receives
only the generated text and is overwritten if it already exists. The CLI uses
standard attention and greedy decoding. It treats the prompt as raw text, so
it does not apply a chat template.

The XML accepts `model_id` (a Qwen3 or text Llama repository ID or local
checkpoint directory), `device` (the sample uses `cuda`, with `cpu` also
available), `max_new_tokens` (a positive integer), and `qkv_projection`
(`separate` or `packed`). The included config selects separate QKV for
Qwen3-0.6B on CUDA with up to 64 generated tokens. See
[layer selections](docs/module-selections.md) for the model layers and
[benchmark command](docs/module-selections.md#qkv-comparison-metrics).

## TODO

### Single-GPU baseline

- [x] Implement local Qwen3 and Llama 3 model classes, standard causal attention,
  and cached prefill and decode.
- [x] Compare logits against Transformers on small CPU checkpoints and verify
  cached decoding and custom attention kernel dispatch.
- [x] Own the model runtime and dense KV cache in UniLLM, and load SafeTensors
  checkpoints directly.
- [ ] Validate the full Qwen3-0.6B checkpoint on CUDA with and without caching.
- [ ] Add an engine runner that wires `EngineConfig` to implemented backends
  and rejects unsupported combinations.
- [x] Add single-prompt greedy generation with EOS stopping and an XML-driven CLI.
- [ ] Add sampling and connect the generation loop to `chat.py`.
- [x] Time single-request generation for separate and packed QKV in `bench.py`.
- [ ] Measure peak GPU memory and benchmark batched workloads.

### Batching, cache, and attention

- [ ] Implement static batching, then continuous batching with request
  admission and completion between decode steps.
- [ ] Add a paged KV cache manager with block allocation, slot mapping, and
  reclamation when requests finish.
- [ ] Add FlashAttention and paged attention backends. Check prefill and
  decode logits against standard attention before comparing performance.
- [ ] Add hash-based automatic prefix caching (APC), then radix-tree reuse
  and cache-aware scheduling. Measure prefix hit rate and prefill savings.

### Decode acceleration, compression, and parallelism

- [ ] Build a speculative decoding loop with candidate verification and KV
  cache rollback. Add EAGLE, Medusa, DFlash, and tree speculation incrementally.
- [ ] Add weight and KV cache quantization independently. Measure their
  effects on output quality, throughput, and GPU memory.
- [ ] Add tensor and pipeline parallelism, then explore sequence/context
  parallelism and expert parallelism for a future mixture-of-experts model.

## Try the scaffold

Run these from the repository root with Python 3.9 or later. The previews use
the standard library and run without a GPU or model downloads.

```bash
python example.py
python -m unillm.chat "What is a KV cache?"
python bench.py --batch-size 4 --input-tokens 128 --output-tokens 32
```
