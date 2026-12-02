# UniLLM

UniLLM is a scaffold for a configurable GPU inference engine targeting
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). `EngineConfig` defines
the model, device, and component choices.
The repository includes runnable PyTorch model implementations, a single-prompt
generation CLI, a browser-based inference playground, and timed layer
ablations. The CLI and Python engine support request scheduling, prefix
reuse, and several KV cache and attention backends.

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

| XML selection | Baseline | Other runnable choices |
| --- | --- | --- |
| `input_layout` | `dense` | `packed` token IDs with per-request boundaries |
| `embedding` | `dense` (`nn.Embedding`) | `vocab_parallel` |
| `qkv_projection` | `separate` | `packed`, `tensor_parallel` |
| `rope` | `standard` | `cached` sine and cosine tables |
| `output_projection` | `dense` (`nn.Linear`) | `row_parallel` |
| `residual_norm` | `separate` | `fused` add and RMSNorm on CUDA |
| `mlp` | `separate` gate and up | `packed`, `tensor_parallel` SwiGLU |
| `lm_head` | `dense` vocabulary projection | `vocab_parallel` |

QK RMSNorm and final RMSNorm are shared. The fused residual path can combine
the last residual add with final RMSNorm. The layer ablations use standard
causal attention and contiguous KV. Edit [`configs/qwen3.xml`](configs/qwen3.xml) to
choose a variant. Parallel choices require a multi-rank `torchrun` launch.
The [layer comparison](docs/module-selections.md) links the upstream
implementations. See the [ablation command and results](docs/module-selections.md#run-layer-ablations)
for Qwen3-0.6B latency and throughput with one selection changed at a time.

### Engine components

| XML field | Implemented choices |
| --- | --- |
| `scheduler` | `static`, `continuous`, `cache-aware` |
| `kv_cache` | `contiguous`, `paged` |
| `prefix` | `none`, `apc` (hash-indexed), `radix` (compressed token tree) |
| `attention` | `standard`, `flash` (CUDA PyTorch FlashAttention), `paged` (blockwise PyTorch reference) |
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
prefix to drop rejected candidates from every layer. A speculative
verification loop is future work.

## Command line

From the repository root, install the CLI into your Python environment and run
the included [Qwen3 config](configs/qwen3.xml).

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
generated tokens. See the [single-GPU tuning results](docs/module-selections.md#single-gpu-default)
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

## Compare UniLLM, vLLM, and SGLang

`bench.py --compare-serving` compares the UniLLM XML selection and any extra
named selections against vLLM and SGLang with their default serving settings.
To compare on the same GPU, install the reference servers in separate Python
environments and launch them one at a time:

```bash
CUDA_VISIBLE_DEVICES=0 python bench.py --compare-serving --launch-defaults \
  --config configs/qwen3.xml \
  --vllm-python /path/to/vllm-env/bin/python \
  --sglang-python /path/to/sglang-env/bin/python \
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
Set `--served-model` if the reference servers expose a different API alias.
See the [vLLM serving docs](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)
and [SGLang serving docs](https://docs.sglang.ai/basic_usage/openai_api_completions.html).

Each server receives the same pretokenized prompts, greedily generates a
fixed number of tokens with EOS ignored, and finishes one HTTP batch before
the next batch starts. Warmup is excluded from the serving results.
Repeated prompts can benefit from each server's configured prefix cache.
The table reports client time to first text, estimated TPOT from streamed
text, end-to-end batch latency, and token and request throughput. Detailed
output adds P50/P90/P95/P99, inter-chunk gaps, and total token throughput.
Optional SLO flags measure goodput. Use `--json-out results.json` to save the
comparison. GPU allocation is outside this HTTP comparison because the
providers do not share a memory metric.

### Qwen3-0.6B serving comparison

Measured on one RTX 6000 Ada with 5- and 19-token prompts, 32 output tokens
per prompt, 3 warmup batches, and 12 timed batches per case.

| Backend or selection | TTFT P50 | TPOT P50 | Batch latency P99 | Output throughput |
| --- | ---: | ---: | ---: | ---: |
| UniLLM XML default | 19.78 ms | 19.16 ms | 619.76 ms | 103.96 tok/s |
| UniLLM separate QKV | 20.04 ms | 19.39 ms | 629.30 ms | 102.63 tok/s |
| UniLLM FlashAttention | 14.57 ms | 13.80 ms | 445.92 ms | 144.18 tok/s |
| UniLLM paged attention with radix reuse | 30.38 ms | 34.49 ms | 1,118.45 ms | 58.07 tok/s |
| vLLM 0.10.2 defaults | 4.81 ms | 2.71 ms | 91.54 ms | 705.10 tok/s |
| SGLang 0.5.5 defaults | 10.99 ms | 2.17 ms | 79.61 ms | 816.20 tok/s |

SGLang used the same local checkpoint and the matching FlashInfer CUDA 12.8
JIT-cache wheel. Interpret batch P99 as exploratory at this sample size.
This workload measures warm, sequential HTTP batches.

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

## TODO

### Single-GPU baseline

- [x] Implement local Qwen3 and Llama 3 model classes, standard causal attention,
  and cached prefill and decode.
- [x] Compare logits against Transformers on small CPU checkpoints and verify
  cached decoding and custom attention kernel dispatch.
- [x] Own the model runtime and dense KV cache in UniLLM, and load SafeTensors
  checkpoints directly.
- [ ] Validate the full Qwen3-0.6B checkpoint on CUDA with and without caching.
- [x] Add an engine runner that wires `EngineConfig` to implemented backends
  and rejects unsupported combinations.
- [x] Add single-prompt greedy generation with EOS stopping and an XML-driven CLI.
- [ ] Add sampling and connect the generation loop to `chat.py`.
- [x] Time separate and packed QKV and other layer variants in `bench.py`.
- [ ] Measure peak GPU memory and benchmark scheduler-managed workloads.

### Batching, cache, and attention

- [x] Implement static batching, then continuous batching with request
  admission and completion between decode steps.
- [x] Add a paged KV cache manager with block allocation, block tables, and
  reclamation when requests finish.
- [x] Add FlashAttention and blockwise paged attention backends.
- [x] Add hash-based automatic prefix caching (APC), then radix-tree reuse
  and cache-aware scheduling.
- [ ] Benchmark scheduler throughput, prefix hit rate, and paged attention.

### Decode acceleration, compression, and parallelism

- [ ] Build a speculative decoding loop with candidate verification and KV
  cache rollback. Add EAGLE, Medusa, DFlash, and tree speculation incrementally.
- [x] Add independent INT8 weight and KV cache quantization.
- [ ] Measure quantization effects on output quality, throughput, and GPU memory.
- [x] Add layer-level tensor parallelism for embedding, QKV, output projection,
  SwiGLU, and LM head.
- [x] Add pipeline placement, context-sharded KV, and expert sharding for Qwen3 MoE.
- [ ] Overlap pipeline microbatches and optimize expert dispatch.

## Try the scaffold

Run these from the repository root with Python 3.9 or later. The previews use
the standard library and run without a GPU or model downloads.

```bash
python example.py
python -m unillm.chat "What is a KV cache?"
python bench.py --batch-size 4 --input-tokens 128 --output-tokens 32
```
