# FlashAttention

## Overview

In the **prefill** phase, **FlashAttention** computes exact causal self-attention across all `T_q > 1` prompt tokens by tiling `Q`, `K`, and `V` inside GPU on-chip SRAM with online softmax rescaling—never materializing the quadratic `[B, H_q, T_q, T_k]` attention matrix in HBM. Because prefill passes a matrix of queries into Tensor Cores while cutting HBM traffic from `O(T_q · T_k)` to `O((T_q + T_k) · D)`, it substantially lowers **TTFT** and **Peak memory** on long prompts.

In this workshop, **both `flash` and `flash-graph` run eager FlashAttention during prefill**. CUDA graph capture (`GraphDecoder`) only handles `T_q = 1` decode steps; every new prompt or chunked prefill slice runs eagerly via `flash_attention`, writes initial keys and values into cache (or `DecodeSlot`), and emits the first output token before graph replay starts.

## How It Works

Given CUDA post-RoPE `query` (`[B, H_q, T_q, D]`), `key` (`[B, H_kv, T_q, D]`), and `value` (`[B, H_kv, T_q, D]`) with `attention_mask is None`:

1. **Initial KV cache write**: `cache.update(key, value, layer_idx)` writes the prompt chunk into `[past : past + T_q]` of `ContiguousKVCache` (or `DecodeSlot.update` directly into `GraphDecoder.storage` when `flash-graph` is enabled, or `PagedKVCache.update` when paired with `paged` allocation), returning `K, V` of length `T_k = past + T_q`.
2. **Causal mode dispatch for prefill**:
   - **Full cold prefill (`query_len == key_len`, `past == 0`)**: Sets `attn_mask=None` and `is_causal=True`, skipping upper-triangular tiles (`j > i`) entirely for ~2× lower attention FLOPs.
   - **Chunked or prefix-reused prefill (`1 < query_len < key_len`, `past > 0`)**: Sets `is_causal=False` and builds `causal_lower_right(query_len, key_len)` so query `i` attends to all `past` cached keys plus `[past, ..., past + i]`.
3. **Tiled SRAM execution & native GQA**: Inside `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`, `scaled_dot_product_attention` enables `enable_gqa=(H_q != H_kv)`, reading grouped KV heads directly without `repeat_interleave` duplication.

```text
Cold prefill (T_q == T_k, is_causal=True)     Chunked / prefix prefill (1 < T_q < T_k, causal_lower_right)
  k: 0 . . . . . T_k-1                          k: 0 . . past-1 | past . . T_k-1
q 0 [■ · · · · ·]                             q 0 [■ ■ ■ ■ ■ ■ | ■ · · ·]
  : [■ ■ · · · ·]  upper triangle skipped       : [■ ■ ■ ■ ■ ■ | ■ ■ · ·]  bottom-right trapezoid
T_q [■ ■ ■ ■ ■ ■]                             T_q [■ ■ ■ ■ ■ ■ | ■ ■ ■ ■]
```

| Prefill Regime | Condition | Arguments to `scaled_dot_product_attention` | Cache Target |
| --- | --- | --- | --- |
| Cold full prompt | `query_len == key_len` (`past == 0`) | `attn_mask=None, is_causal=True` | `ContiguousKVCache`, `DecodeSlot`, or `PagedKVCache` |
| Chunked / prefix hit | `1 < query_len < key_len` (`past > 0`) | `attn_mask=causal_lower_right(T_q, T_k), is_causal=False` | Appended at `[past : past + T_q]` |
| Single-token prompt tail | `query_len == 1` (`past >= 0`) | `attn_mask=None, is_causal=False` | Appended at `past`; attends to `[0 : T_k]` |

## Implementation in This Codebase

- `llm_inference_workshop/engine/attention/flash.py`: `flash_attention` enforces `query.is_cuda` and `attention_mask is None`, updates `cache`, constructs `causal_lower_right(query_len, key_len)` when `1 < query_len < key_len`, and enters `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`.
- `llm_inference_workshop/engine/runner.py`: Assigns `flash_attention` to both `AttentionBackend.FLASH` and `AttentionBackend.FLASH_GRAPH`; during `_step`, `prefills` run eagerly through `self._forward_tasks` even when `self.graph_decoder` is present.
- `llm_inference_workshop/engine/decoding/cuda_graph.py`: `DecodeSlot.update` transposes prefill `[1, H_kv, T_q, D]` keys and values into `GraphDecoder.storage[:, layer_idx, row, start:end]` and records `self.lengths[layer_idx] = end`.
- `llm_inference_workshop/models/_decoder.py`: With `input_layout="packed"`, `forward_packed` packs batched prompt chunks into `[1, sum(lengths), D_model]` without padding and invokes `flash_attention` per request slice (`attention_mask=None`).

## Try It in the Workshop

1. On a CUDA GPU with FlashAttention 2 installed, launch the Web Playground with `configs/qwen3.xml`:
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Keep the **Prefill** phase toggle selected (`Prompt chunks`). Paste a long prompt (500–1,500 tokens), set **Max tokens per prompt** to `16`, and run twice to establish a warm **Standard** baseline.
3. Click **Input layout** -> **Packed tokens** (`packed`), click **Attention backend** -> **CUDA FlashAttention** (`flash`), and run again; then also try **FlashAttention + CUDA graphs** (`flash-graph`) and note the **Prefill** message (`FlashAttention runs eagerly during prefill.`).
4. XML configuration and `bench.py` comparison contrasting `standard` vs `flash` prefill:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <attention>flash</attention>
       <qkv_projection>packed</qkv_projection>
       <max_new_tokens>16</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3.xml \
     --selection 'flash-packed:attention=flash,input_layout=packed' \
     --prompt "Explain how SRAM tiling in FlashAttention eliminates quadratic HBM writes during long-context prefill." \
     --output-tokens 16 --warmup 2 --runs 5 --detailed
   ```
5. Compare against the **Standard** baseline:
   - **TTFT**: drops substantially on long prompts because `O(T_q · T_k)` HBM traffic disappears and Tensor Cores stay saturated.
   - **TPOT & P99 ITL**: eager `flash` lowers **TPOT** moderately over `standard`, while switching to `flash-graph` slashes decode **TPOT** and **P99 ITL** without changing prefill **TTFT**.
   - **Peak memory / Mean memory**: **Peak memory** drops sharply on long prompts because `[B, H_q, T_q, T_k]` score tensors are never allocated.
   - **`reused_tokens`**: `0` under `flash-graph` (`prefix=none` required), or tracks reused prompt tokens when `flash` is combined with **Hash-based APC** or **Radix tree**.

## Constraints and Trade-offs

- **CUDA + unpadded input contract (`llm_inference_workshop/engine/attention/flash.py`)**: `flash_attention` raises `ValueError("FlashAttention requires CUDA and unpadded packed requests")` if called on non-CUDA tensors or with `attention_mask is not None`. `InferenceEngine.validate` rejects `flash` and `flash-graph` on `mps`, `mlx`, and `cpu`.
- **`causal_lower_right` requirement (`llm_inference_workshop/engine/attention/flash.py`)**: Chunked or prefix-reused prefill (`1 < query_len < key_len`) raises `RuntimeError("PyTorch causal_lower_right bias is required for chunked FlashAttention")` if `causal_lower_right` is missing from PyTorch.
- **Precision & SM architecture**: `SDPBackend.FLASH_ATTENTION` requires FP16 or BF16 inputs on SM80+ CUDA GPUs; FP32 weights fail dispatch (and `GraphDecoder` explicitly requires FP16/BF16 checkpoints).
- **Short vs. long prompt payoff**: For tiny prompts (`< 32` tokens), linear projections dominate **TTFT**; FlashAttention's prefill speedup and memory gains stand out once prompts span hundreds or thousands of tokens.

### References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)).
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
