# LLM Inference Workshop

## Idea

LLM Inference Workshop is a hands-on tutorial built around the UniLLM
engine. Run Qwen3-0.6B on a GPU, follow a request from prefill to decode,
and measure what changes when you swap an attention kernel or a model
layer.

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

### 1. Run a baseline

Use Python 3.9 or later and CUDA-enabled PyTorch on an NVIDIA GPU. Run
these commands from the repository root. The first run downloads the
Qwen3-0.6B checkpoint if it is missing from your cache.

```bash
python -m pip install -r requirements.txt
uni-llm --config configs/qwen3.xml --prompt "The capital of France is" --out -
```

The baseline uses standard attention and a per-request KV cache. During
**prefill**, the model reads the prompt and saves the keys and values.
During **decode**, it reuses that history and processes one new token at
a time. [Engine step](unillm/engine/runner.py#L224) ·
[Standard attention](unillm/engine/attention/standard.py#L22)

### 2. Try CUDA graph decoding in the playground

Install a FlashAttention 2 build that matches your Python, PyTorch, and
CUDA versions. Then start the playground with the same baseline.
[FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases)

```bash
python -m unillm.web --config configs/qwen3.xml
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and try this experiment.

1. Enter `The capital of France is`. Use **Add prompt** to enter
   `The capital of Spain is` and set the output limit to **32**.
2. Run twice. The first run includes model loading. Use the warm run
   as your standard-attention result.
3. Under **Engine choices**, set **Attention backend** to
   **FlashAttention + CUDA graphs**. Keep the same prompts and limit.
   Run once to warm the graph, then run again.
4. In **Compare runs**, look at **TTFT** (time to first token) and
   **TPOT** (time per output token after the first). Which changes more?

The graph setting changes the attention kernel, KV storage, and decode
dispatch together. TPOT is the metric most directly affected because
the graph replays during decode. If the browser stops early at an EOS
token, use the fixed-length benchmark in the next lesson to compare
equal amounts of work. [Batched KV attention and replay](unillm/engine/decoding/cuda_graph.py#L58)

### 3. Measure one module at a time

Run a controlled comparison of packed and separate QKV on the optimized
preset. The benchmark supplies the same prompt token IDs and requests
exactly 32 output tokens for each prompt in both cases.

```bash
python bench.py --compare-serving --launch-defaults --backends unillm \
  --config configs/qwen3-graph-optimized.xml \
  --selection 'separate-qkv:qkv_projection=separate' \
  --prompt "The capital of France is" \
  --extra-prompt "The capital of Spain is" \
  --output-tokens 32 --warmup 3 --runs 10 --detailed
```

Compare **TPOT P50** and **Output tok/s**. The packed projection makes
one linear call per layer and splits its output into Q, K, and V. The
separate version makes three calls. To continue the tutorial, use the
same command with `--selection 'eager-rms:rms_norm=eager'` and see how
much compilation contributes. [Packed projection](unillm/layers/projection.py#L11) ·
[RMSNorm implementation](unillm/layers/transformer.py#L28)

[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
