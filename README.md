# UniLLM

UniLLM is a scaffold for a configurable GPU inference engine targeting
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). `EngineConfig` defines
the model, device, and component choices.
The repository includes runnable PyTorch model implementations, a single-prompt
generation CLI, and configuration previews. Engine scheduling and benchmark
timing are future work.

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

| Component | Configuration choices |
| --- | --- |
| Scheduler | Static batching, continuous batching, cache-aware scheduling |
| KV cache manager | Contiguous allocation, paged allocation |
| Prefix reuse | No reuse, hash-based APC, tree-based RadixAttention |
| Attention | Standard, FlashAttention, paged attention |
| Decoding | Normal decoding, EAGLE, Medusa, DFlash, tree speculation |
| Compression | Independent weight and KV cache quantization settings |
| Parallelism | Single GPU, tensor, pipeline, expert, sequence/context parallelism |

In the planned runtime, the scheduler groups requests for prefill and decode.
The prefix system checks for reusable KV states, and the KV cache manager
allocates storage for new states. Model layers use the configured attention
kernel to access those states during execution. The decoding strategy handles
token selection and, for speculative methods, candidate verification. For
example, the planned PagedAttention path pairs paged cache allocation with the
paged attention kernel. The scaffold accepts strategy selections without
checking their runtime compatibility.

## Local models

`unillm.models.qwen3` and `unillm.models.llama3` define the model classes locally.
The projections, Qwen3 Q/K normalization, rotary embedding application, MLP,
and decoder loop live in UniLLM. PyTorch provides tensor operations, and
Transformers provides configuration, checkpoint loading, RoPE frequency
initialization, and the default append-only cache. The models were tested
with PyTorch 2.6 and Transformers 4.51.3.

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
mask spanning the cached and current tokens. The local models cover full
causal Qwen3 and text-only Llama 3, with default or Llama 3 RoPE scaling.

Pass an `attention_kernel` to either model to change how it reads and writes
the cache. The kernel receives post-RoPE Q/K/V, layer index, cache positions,
and optional `attention_metadata` for data like a paged cache's block table
and slot mapping. If the custom cache does not expose `get_seq_length()`,
pass `cache_position` explicitly. See
[`AttentionKernel`](unillm/engine/attention/standard.py) for the full contract.

A future decode accelerator can submit multiple candidate tokens in one
forward call and inspect their logits. The standard cache is updated in
place, so the accelerator will need to roll it back when candidates are
rejected. FlashAttention, paged cache allocation, and speculative
verification are still to be implemented.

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
available), and `max_new_tokens` (a positive integer). The included
config defaults to Qwen3-0.6B on CUDA with up to 64 generated tokens.

## TODO

### Single-GPU baseline

- [x] Implement local Qwen3 and Llama 3 model classes, standard causal attention,
  and cached prefill and decode.
- [x] Compare logits against Transformers on small CPU checkpoints and verify
  cached decoding and custom attention kernel dispatch.
- [ ] Validate the full Qwen3-0.6B checkpoint on CUDA with and without caching.
- [ ] Add an engine runner that wires `EngineConfig` to implemented backends
  and rejects unsupported combinations.
- [x] Add single-prompt greedy generation with EOS stopping and an XML-driven CLI.
- [ ] Add sampling and connect the generation loop to `chat.py`.
- [ ] Turn `bench.py` into a baseline benchmark for time to first token,
  output tokens per second, and peak GPU memory.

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
