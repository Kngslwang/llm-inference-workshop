# UniLLM configuration

## Requirements

| Use case | Requirements |
| --- | --- |
| Inference CLI or playground | Python 3.9 or later. Install UniLLM, PyTorch, SafeTensors, Hugging Face Hub, and Transformers with `python -m pip install -r requirements.txt` from the repository root. |
| CUDA inference | An NVIDIA GPU and driver compatible with the installed CUDA-enabled PyTorch build. |
| FlashAttention CUDA graph preset | A FlashAttention 2 build matching Python, PyTorch, and CUDA. See [wheel setup](#batched-cuda-graph-decoding). |
| Checkpoint with a SentencePiece tokenizer | Install the tokenizer extra with `python -m pip install -e '.[inference,sentencepiece]'`. It adds SentencePiece and protobuf for the Transformers tokenizer. |
| GPU telemetry in the benchmark | `nvidia-smi` on the machine running the benchmark. |
| Nano-vLLM, SGLang, or vLLM comparison | Separate installations for the reference engines. Use their respective Python executables when launching the [serving benchmark](benchmarks.md#compare-unillm-vllm-sglang-and-nano-vllm). |

Inference needs a local checkpoint or network access to download its weights
and tokenizer. [Dependency declarations](../pyproject.toml) ·
[Transformers SentencePiece tokenizer](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/tokenization_llama.py)

## Selections

### Model layers

| XML selection | Baseline | Other runnable choices |
| --- | --- | --- |
| `input_layout` | `dense` | `packed` token IDs with per-request boundaries |
| `embedding` | `dense` (`nn.Embedding`) | `vocab_parallel` |
| `qkv_projection` | `separate` | `packed`, `tensor_parallel` |
| `rope` | `standard` | `cached` sine and cosine tables, `cached-fused` compiled Q/K rotation, `cached-qk-fused` joint Q/K RMSNorm and rotation |
| `rms_norm` | `eager` | `compiled` RMSNorm for Q/K, decoder, and final norm |
| `output_projection` | `dense` (`nn.Linear`) | `row_parallel` |
| `residual_norm` | `separate` | `fused` add and RMSNorm on CUDA |
| `mlp` | `separate` gate and up | `packed`, `tensor_parallel` SwiGLU |
| `lm_head` | `dense` vocabulary projection | `vocab_parallel` |

QK RMSNorm and final RMSNorm are shared. The fused residual path can combine
the last residual add with final RMSNorm. The layer ablations use standard
causal attention and contiguous KV. Edit [`configs/qwen3.xml`](../configs/qwen3.xml) to
choose a variant. Parallel choices require a multi-rank `torchrun` launch.
The [layer comparison](module-selections.md) links the upstream
implementations. See the [ablation command and results](module-selections.md#run-layer-ablations)
for Qwen3-0.6B latency and throughput with one selection changed at a time.

### Engine components

| XML field | Implemented choices |
| --- | --- |
| `scheduler` | `static`, `continuous`, `cache-aware` |
| `kv_cache` | `contiguous`, `paged` |
| `prefix` | `none`, `apc` (hash-indexed), `radix` (compressed token tree) |
| `attention` | `standard`, `flash` (PyTorch FlashAttention), `flash-graph` (batched FlashAttention with CUDA graph replay), `paged` (blockwise PyTorch reference) |
| `graph_scope` | `decoder` captures the decoder forward, `greedy` also captures the LM head and token selection |
| `weight_quantization` | `none`, `int8` per output row |
| `kv_cache_quantization` | `none`, `int8` per token and KV head |
| `parallelism` | `single-gpu`, `tensor`, `pipeline`, `expert`, `context` |

The runner batches requests at model-step boundaries. Static mode waits for
the current batch to finish before admitting more requests. Continuous mode
fills available slots between steps. Cache-aware mode prioritizes resident
prefix hits and ages queued requests. Paged caches use fixed-size blocks
with reference counting and copy-on-write for shared tails.
[PagedAttention design](https://arxiv.org/abs/2309.06180) ·
[APC design](https://docs.vllm.ai/en/v0.10.0/design/automatic_prefix_caching.html) ·
[RadixAttention design](https://arxiv.org/abs/2312.07104)

## Local models

`unillm.models.qwen3`, `unillm.models.llama3`, and `unillm.models.qwen3_moe`
are plain PyTorch modules.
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
[`ContiguousKVCache`](../unillm/engine/kv_cache/contiguous.py) stores K/V by layer.
The local models cover full causal Qwen3 and text-only Llama 3, with default
or Llama 3 RoPE scaling.

Pass an `attention_kernel` to either model to change how it reads and writes
the cache. The kernel receives post-RoPE Q/K/V, layer index, cache positions,
and optional `attention_metadata` for data like a paged cache's block table
and slot mapping. If the custom cache does not expose `get_seq_length()`,
pass `cache_position` explicitly. See
[`AttentionKernel`](../unillm/engine/attention/standard.py) for the full contract.

A future decode accelerator can submit multiple candidate tokens in one
forward call and inspect their logits. The standard cache updates in place.
Call `cache.truncate(accepted_length)` with the total length of the accepted
prefix to drop rejected candidates from every layer. A speculative
verification loop is future work.

## Command line

From the repository root, install the CLI into your Python environment and run
the included [Qwen3 config](../configs/qwen3.xml).

```bash
python -m pip install -e '.[inference]'
uni-llm --config configs/qwen3.xml --prompt "The capital of France is" --out completion.txt
```

Use `--out -`, `--out ''`, or omit `--out` to write to stdout. A file receives
only the generated text and is overwritten if it already exists. The CLI uses
the selected attention backend and greedy decoding. Prompts are raw text.
Repeat `--prompt` for a batch. Batched completions are written as a JSON array
in input order.

The XML accepts `model_id` (a Qwen3, Qwen3 MoE, or text Llama repository ID or local
checkpoint directory), `device` (the sample uses `cuda`, with `cpu` also
available), `max_new_tokens` (a positive integer), and the
[layer selections](#model-layers). The included config selects packed QKV
and otherwise keeps the dense baseline for Qwen3-0.6B on CUDA with up to 64
generated tokens. See the [single-GPU tuning results](module-selections.md#single-gpu-default)
for the comparison. If you select
a sharded layer, launch with `torchrun --standalone --nproc-per-node=2
--module unillm.cli` followed by the same CLI arguments.

### Run the engine

```bash
python -m unillm.cli --config configs/qwen3-paged.xml \
  --prompt "The capital of France is" \
  --prompt "The capital of Spain is"
```

Set `max_batch_size`, `max_step_tokens`, and `prefill_chunk_size` to bound
each step. `page_size` and `max_cache_pages` bound paged KV storage per layer,
with conservative admission reservations for active requests. Set
`prefix_cache_entries` to cap retained prompt snapshots. To reuse prefixes
across batches, keep a Python runner open in the same trust domain:

```python
from pathlib import Path
from unillm.cli import read_config
from unillm.engine.runner import InferenceEngine

request = read_config(Path("configs/qwen3-paged.xml"))
with InferenceEngine.from_pretrained(request.engine) as engine:
    engine.generate(["The capital of France is"], max_new_tokens=1)
    engine.submit("The capital of France is known for", max_new_tokens=16)
    while engine.has_work:
        for event in engine.step():
            print(event)
```

The runner supports greedy decoding. FlashAttention requires CUDA.
Paged attention requires paged allocation and reads blocks directly.
The paged backend and INT8 dequantization are reference PyTorch
implementations. INT8 weights require unsharded layers and separate MLP
projections. Context parallelism shards KV positions across ranks using
standard attention and uncompressed contiguous KV. Tensor, context, and
expert modes require a multi-rank `torchrun` launch with the same requests
on each rank. Expert mode requires a Qwen3 MoE checkpoint with
individually named expert weights. Pipeline
mode shards layers across visible GPUs in one process using host-staged
copies. It executes stages sequentially without microbatch overlap.

The playground and CLI both use the engine runner. `bench.py` and
`tune.py` measure model layer choices with the baseline engine settings.

### Batched CUDA graph decoding

Use `configs/qwen3-graph.xml` to select packed inputs, packed QKV, cached RoPE,
and `flash-graph`. The same backend is available under **Attention backend**
in the playground when FlashAttention 2 is available. It uses a single CUDA
device with an FP16 or BF16 dense decoder, contiguous KV, and prefix reuse and
quantization disabled.

Install a FlashAttention 2 wheel that matches your Python, PyTorch, and
CUDA build. The CUDA 12 wheel for PyTorch 2.6, Python 3.9, and the old C++
ABI was verified with version 2.7.4.post1. The CUDA 12 wheel for PyTorch
2.8, Python 3.12, and the new C++ ABI was verified with version 2.8.3.
[FlashAttention 2.7.4.post1 wheels](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1),
[FlashAttention 2.8.3 wheels](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)

For the project's Python 3.9 and PyTorch 2.6 CUDA environment, install the
verified wheel with:

```bash
python -m pip install \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp39-cp39-linux_x86_64.whl'
```

```bash
python -m unillm.web --config configs/qwen3-graph.xml
python -m unillm.cli --config configs/qwen3-graph.xml --prompt "The capital of France is" --out -
```

Prefill writes K/V to a persistent batch arena. Decode appends K/V in place
and attends to the active requests in one call per layer. The engine captures
a graph on the first decode for each batch size and recaptures when the arena
grows. Subsequent steps reuse the graph across requests. The graph and its
eager batched kernel produced identical logits in the parity check.
The PyTorch `flash` path can differ on close BF16 logits because it uses a
different attention kernel.

## Inference playground

Install the inference dependencies and start the local web server on the
machine running the model.

```bash
python -m pip install -e '.[inference]'
python -m unillm.web --config configs/qwen3.xml
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). For a remote GPU machine,
forward port 8765 over SSH, for example with
`ssh -L 8765:127.0.0.1:8765 user@gpu-host`. To enable the tensor-parallel
choices on two GPUs, start the server with:

```bash
torchrun --standalone --nproc-per-node=2 --module unillm.web --config configs/qwen3.xml
```

On hosts where NCCL peer traffic stalls, prefix that command with
`NCCL_P2P_DISABLE=1`. Use the **Engine choices** and **Model layers**
sections to configure a run. Start with `--config configs/qwen3-paged.xml`
to preset cache-aware batching, paged attention, and radix prefix reuse.
Use **Add prompt** to submit up to eight prompts as a batch. The page
streams each completion separately and shows how many prompt tokens were
reused. Repeated runs with the same configuration retain prefix state.
The server accepts one browser run at a time, and the scheduler operates
on the prompts in that run.

The page compares the latest eight runs and keeps up to 200 measurements
in memory for percentile summaries. Refreshing the page clears them.

The playground applies the checkpoint's chat template when it provides one.
For Qwen3 it requests a direct answer with thinking mode disabled. The CLI
and benchmark continue to use raw prompts.

## Try the scaffold

Run these from the repository root with Python 3.9 or later. The previews use
the standard library and run without a GPU or model downloads.

```bash
python example.py
python -m unillm.chat "What is a KV cache?"
python bench.py --batch-size 4 --input-tokens 128 --output-tokens 32
```
