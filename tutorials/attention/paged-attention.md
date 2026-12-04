# Paged Attention

## Overview

Paged attention reads the KV cache through a page table. Requests can grow, share a prefix,
and release cache pages without reserving one large contiguous allocation per request. In the
Playground, **Blockwise paged** selects this attention backend. **Paged** under **KV
allocation** selects the storage layout.

## How It Works

1. Append new keys and values to the request's page table. If the request shares a partially filled tail page, copy the page before writing to it.
2. For sequences up to 1,024 KV positions, use one gather and PyTorch SDPA when the inputs allow it. For longer sequences, attention softcapping, or MPS BF16 with more than one query token, use the online softmax path.
3. The online path gathers up to 512 tokens at a time. Update the running row maximum, denominator and weighted sum in FP32. Normalize once after the final chunk.
4. When KV uses INT8 storage, expand the gathered keys and values to the query dtype. Logical positions preserve causal and sliding-window masks after eviction.

```text
Page table → gather K/V
             ├─ short compatible sequence → SDPA
             └─ chunked reads → FP32 running softmax → attention output
```

## Implementation in This Codebase

| Component | Role |
| --- | --- |
| `PagedKVCache` | Manages per-request block tables, shared pages and copy-on-write |
| `PagePool` | Recycles physical pages across requests |
| `paged_attention` | Selects SDPA or chunked online softmax |
| `OnlineSoftmax` | Accumulates masked grouped-query attention and supports context-parallel reduction |

See `llm_inference_workshop/engine/attention/online.py`,
`llm_inference_workshop/engine/kv_cache/paged.py`, and
`llm_inference_workshop/engine/parallelism/context.py`.

## Try It in the Workshop

```bash
python -m llm_inference_workshop.web --config configs/qwen3-paged.xml
```

1. Launch with the CUDA preset above, or add `--device mps` or `--device cpu` to use another PyTorch device.
2. Run a batch of two prompts sharing a long prefix. On a repeat run, check the reused token count with **Prefix reuse** set to **Radix tree**.
3. Hold allocation and cache precision fixed, switch between **Blockwise paged** and **PyTorch SDPA**, then warm up each setting. Compare **TTFT**, **TPOT**, and output.

## Constraints and Trade-offs

- Select **Paged** KV allocation for blockwise attention. Native MLX uses contiguous KV. Context parallelism has its own backend with original-precision contiguous storage.
- For short contexts, one gather can reuse the SDPA kernels at the cost of a temporary contiguous view of the sequence. Chunked online softmax bounds the size of its working tensors. Measure both on your prompt lengths.
- On an Apple M4 Max (32-core GPU, 410 GB/s) with Qwen3-0.6B, a 256-token prompt and 16-token pages, original-precision paged TPOT improved from 175.15 to 19.97 ms. With INT8 KV it improved from 170.36 to 36.71 ms. These runs matched SDPA on the generated token IDs. Both numbers come from a `batch=1` eager PyTorch MPS reference path without a custom Metal kernel; see the dense MPS (`121.86 tok/s`) and MLX (`228.95 tok/s`) baselines in the measurements table. [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)

### References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018 ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867)).
