# UniLLM

## Idea

UniLLM is a configurable GPU inference engine for learning how serving
optimizations affect a real model. Start with Qwen3-0.6B, change one component
at a time, and measure how it affects latency, throughput, and memory.

## Innovations

- **A local, modular inference stack.** UniLLM owns the PyTorch model forward
  pass, KV cache, and scheduler. Attention, cache allocation, prefix reuse,
  and model layers are independently selectable where compatible.
- **Batched decode with CUDA graph replay.** FlashAttention reads
  preallocated KV rows, appends new keys and values in place, and processes
  active requests together. The engine replays the captured decoder
  forward pass for each supported batch size.
- **Layer-by-layer performance experiments.** Compare separate and packed
  QKV, compiled RMSNorm and RoPE, fused residual normalization, and packed
  SwiGLU. The benchmark can compare UniLLM with Nano-vLLM, SGLang, and vLLM
  using the same prompts and matched KV capacity.

## How to use

### Install

From the repository root, install UniLLM and its inference dependencies. The optimized
CUDA graph preset also requires a FlashAttention 2 build that matches your
Python, PyTorch, and CUDA versions. [FlashAttention setup](docs/configuration.md#batched-cuda-graph-decoding)

```bash
python -m pip install -r requirements.txt
```

### Web playground

```bash
python -m unillm.web --config configs/qwen3-graph-optimized.xml
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Enter a prompt, select
the engine and layer options, and run inference. Use **Add prompt** to
benchmark a batch.

### Command line

```bash
uni-llm --config configs/qwen3-graph-optimized.xml \
  --prompt "The capital of France is" --out -
```

Use `configs/qwen3.xml` for the standard-attention preset. Repeat
`--prompt` to submit a batch. Use a file path with `--out` to save the
completion.

[Configuration reference](docs/configuration.md) ·
[Kernel and graph combinations](docs/kernel-graph-combinations.md) ·
[Benchmarks](docs/benchmarks.md) ·
[Performance walkthrough](docs/unillm-performance-evolution.md) ·
[Source attribution](docs/source-attribution.md) ·
[Roadmap](docs/roadmap.md) ·
[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
