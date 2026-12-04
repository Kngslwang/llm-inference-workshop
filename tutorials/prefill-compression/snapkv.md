# SnapKV Observation-Window Compression

## Overview

SnapKV keeps prompt positions that recent queries attended to, along with the first few tokens
and the recent observation window. It reduces the KV cache used by later decode steps. The
selected positions can differ across layers.

## How It Works

```text
Final observation queries → score earlier keys → pool neighboring scores
Retained KV = initial sinks + highest-scoring middle positions + observation window
```

1. Process each prefill chunk and collect the queries that overlap the final observation window.
2. At the end of prefill, score the earlier cached keys against those queries. Average the attention probabilities across heads and queries, then max-pool neighboring scores.
3. Compute the target budget from the full logical prompt length and `prefill_keep_ratio`, with room for the sinks and observation window.
4. Keep sinks, the highest-scoring middle positions that fit, and the window itself. The cache keeps the original logical positions for decode.

The final prefill chunk may be shorter than the observation window. Carrying queries across
chunks allows scoring once with the whole window and prevents repeated pruning from
compounding the budget.

## Implementation in This Codebase

| Component | Role |
| --- | --- |
| `PrefillCompressionContext` | Collects observation queries across chunks |
| `SnapKVCompressor.score_and_compress_layer` | Ranks the middle positions for each layer |
| `keep_indices` and `keep_sink_window` | Compact retained KV entries and release eligible backing storage |
| `InferenceEngine` | Clears per-request observation state on completion or cancellation |

See [compression
code](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/compression/prefill.py)
and [request
runner](https://github.com/Kngslwang/llm-inference-workshop/blob/main/llm_inference_workshop/engine/runner.py).
When the target budget leaves room only for the sinks and window, compression skips gathering
and scoring the keys.

## Try It in the Workshop

```bash
python -m llm_inference_workshop.web --config configs/qwen3-prefill-snapkv.xml
```

1. Use a prompt longer than the sink and recent observation window. Place a fact near the beginning and ask for it at the end.
2. Compare **SnapKV pooling** with **Original prefill (full KV)**. Read the answers and compare **KV retained (%)** and **TTFT**.
3. Try an observation window of 16 tokens using `--prefill-window-tokens 16`, or change the budget with `--prefill-keep-ratio 0.35`.

## Constraints and Trade-offs

- SnapKV scores the prefix once per layer at the final chunk. Its score matrix grows with the observation window and the prefix length.
- On an Apple M4 Max (32-core GPU, 410 GB/s) with Qwen3-0.6B, a 256-token prompt split into 64-token chunks with a 128-token observation window retained 51.56% after the budget fix, up from 26.56%. Prefill improved from 508.36 to 111.77 ms in that `batch=1` eager PyTorch MPS ablation, separate from the dense BF16 baselines (`121.86 tok/s` MPS, `228.95 tok/s` MLX). [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)
- Use a single PyTorch device with unsharded layers and `prefix=none`. Contiguous, paged and INT8 KV are available with compatible attention. Quote or retrieve details from your own prompts to check what remains after compression.
