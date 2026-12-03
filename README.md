# LLM Inference Workshop

## Idea

LLM Inference Workshop is a hands-on tutorial for running Qwen3-0.6B on
a GPU. Follow a request from prefill to decode in a clickable pipeline,
swap components in the engine, and measure the effect on latency, throughput,
and memory.

## Innovations

- **A local, modular inference stack.** The engine implements the PyTorch
  model forward pass, KV cache, and scheduler. Attention, cache allocation,
  prefix reuse, and model layers are independently selectable where compatible.
- **Batched decode with CUDA graph replay.** FlashAttention reads
  preallocated KV rows, appends new keys and values in place, and processes
  active requests together. The engine replays the captured decoder
  forward pass for each supported batch size.
- **Layer-by-layer performance experiments.** Compare separate and packed
  QKV, compiled RMSNorm and RoPE, fused residual normalization, and packed
  SwiGLU. Compare the workshop engine with Nano-vLLM, SGLang, and vLLM using
  the same prompts and matched KV capacity.

## How to use

### 1. Open the playground

Use Python 3.9 or later and CUDA-enabled PyTorch on an NVIDIA GPU. Run
these commands from the repository root. The first run downloads the
Qwen3-0.6B checkpoint if it is missing from your cache.

```bash
python -m pip install -r requirements.txt
python -m llm_inference_workshop.web
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Click a component in
the pipeline to change its implementation. Use **Prefill** to follow the
prompt through the model and **Decode** to follow generation one token
at a time. Enter prompts and run inference on the right. The performance
panel shows throughput, latency, and GPU memory. **Reset** restores the
startup settings.

With FlashAttention 2 available on a single-GPU launch, the playground
starts with packed QKV, compiled RMSNorm, and CUDA graph decoding. When
graph decoding is unavailable, it uses the baseline layers and standard
attention. [Optimized preset](configs/qwen3-graph-optimized.xml)

### 2. Compare eager attention and CUDA graph decoding

Install a FlashAttention 2 build that matches your Python, PyTorch, and
CUDA versions. Start the playground with the baseline XML.
[FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases)

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. Enter `The capital of France is`. Use **Add prompt** to enter
   `The capital of Spain is` and set the output limit to **32**.
2. Run twice. The first run includes model loading. Use the warm run
   as your standard-attention result.
3. In the pipeline diagram, click **Attention backend** and choose
   **FlashAttention + CUDA graphs**. Switch to **Decode** to see where
   the graph replays. Keep the same prompts and limit. Run once to warm
   the graph, then run again.
4. In **Compare runs**, look at **TTFT** (time to first token) and
   **TPOT** (time per output token after the first). Which changes more?

The graph setting changes the attention kernel, KV storage, and decode
dispatch together. TPOT is the metric most directly affected because
the graph replays during decode. If the browser stops early at an EOS
token, use the fixed-length benchmark in the next lesson to compare
equal amounts of work. [Batched KV attention and replay](llm_inference_workshop/engine/decoding/cuda_graph.py#L58)

### 3. Run from the terminal

Run a single prompt with the baseline and write the response to stdout.

```bash
llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is" --out -
```

To measure one module at a time, compare packed and separate QKV on the
optimized preset. The benchmark supplies the same prompt token IDs and requests
exactly 32 output tokens for each prompt in both cases.

```bash
python bench.py --compare-serving --launch-defaults --backends workshop \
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
much compilation contributes. [Packed projection](llm_inference_workshop/layers/projection.py#L11) ·
[RMSNorm implementation](llm_inference_workshop/layers/transformer.py#L22)

### 4. Run on Apple Silicon / Mac (MPS, MLX, and CPU)

On Apple Silicon Macs, install the inference stack plus optional native MLX
dependencies:

```bash
python -m pip install -e '.[inference,mlx]'
```

Use the included presets with PyTorch SDPA (`sdpa`), Apple MLX (`mlx`), or CPU:

- [MPS preset](configs/qwen3-mps.xml) (PyTorch Metal via `sdpa` attention)
- [MLX preset](configs/qwen3-mlx.xml) (native Apple Silicon MLX backend)
- [CPU preset](configs/qwen3-cpu.xml) (PyTorch CPU with `sdpa` attention)

Pass `--device` (`cuda`, `mps`, `mlx`, `cpu`, or `auto`) to
`llm-inference-workshop`, `python -m llm_inference_workshop.web`, `bench.py`,
or `tune.py` to override the XML device selection.

[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
