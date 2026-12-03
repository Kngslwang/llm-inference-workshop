# Packed Tokens

## Overview

Packed tokens concatenate all active sequences in a step into one unpadded 1-D token
stream (`[1, T_total]`, where `T_total = sum(L_i)`). By eliminating padding slots before
embedding lookup and splitting only inside attention, every `RMSNorm`, QKV projection,
`o_proj`, and SwiGLU MLP executes exclusively on real tokens without a 2-D padding mask.

This layout is crucial for continuous batching when a step combines single-token decodes
(`L_i = 1`) with long prefill chunks (`L_j = 256`), and it pairs with `flash-graph`
presets so eager prefill chunks satisfy FlashAttention's `attention_mask is None` rule.

## How It Works

Given `B` active tasks with lengths `L_0, ..., L_{B-1}` and KV cache offsets
`start_0, ..., start_{B-1}`, `forward_packed` builds a single flat batch of size `1`:

1. **Concatenation**: `input_ids = torch.cat(sequences).unsqueeze(0)` yields shape
   `[1, T_total]`, while `position_ids` packs per-request ranges `[start_i, ..., start_i +
   L_i - 1]` into `[T_total]` (expanded to `[1, T_total]` in `DecoderModel.forward`).
2. **Dense token-wise backbone**: `embed_tokens`, `RMSNorm`, `qkv_proj`, RoPE, `o_proj`,
   and MLP execute on `[1, T_total, H]` with zero padding compute.
3. **Per-sequence attention split**: Inside `attend`, `query`, `key`, `value`, and
   `cache_position` are split along `dim=-2` by `lengths` (`split_size = 1` when
   `all_ones` is true), passed separately to `attention_kernel(..., attention_mask=None)`,
   and concatenated back along `dim=-2`.
4. **Last-token extraction**: For mixed/prefill steps, `index_select(0, last_indices)`
   extracts only the `B` final token states (`[B, 1, H]`) before `compute_logits`. When
   `all_ones` holds, `last_hidden_state[0].unsqueeze(1)` avoids index gathering.

```text
Request 0 (L0 = 5, start=0): [t0, t1, t2, t3, t4]
Request 1 (L1 = 1, start=9): [d9]                  (decode token in mixed batch)
                       │
                       ▼  torch.cat(sequences).unsqueeze(0)
input_ids:    [1, 6]   = [[t0, t1, t2, t3, t4, d9]]
position_ids: [6]      =  [ 0,  1,  2,  3,  4,  9]
                       │
  token-wise projections execute on 6 tokens (vs. 10 in dense [2, 5])
  attention splits dim=-2 by (5, 1) -> attention_mask=None -> FlashAttention / SDPA / standard
                       │
  last_indices = [4, 5] -> index_select -> [B=2, 1, H] -> lm_head
```

| Property | Dense (`forward_padded`) | Packed (`forward_packed`) |
| --- | --- | --- |
| `input_ids` shape | `[B, T_max]` (or `[B, 1]` decode) | `[1, T_total]` (`T_total = sum(L_i)`) |
| Token-wise GEMM rows (`M`) | `B * T_max` | `T_total` (0 wasted compute) |
| Padding mask required | Yes (`greedy_batch`) or `[:L_i]` slices | None (`attention_mask=None` per split) |
| FlashAttention compatibility | Blocked if `attention_mask` is passed | Fully compatible on CUDA |
| Pure decode (`L_i = 1`) | `[B, 1]`, no padding | `[1, B]`, `split_size = 1` |

## Implementation in This Codebase

- Packed forward (`llm_inference_workshop/models/_decoder.py`):
  `DecoderForCausalLM.forward_packed` validates non-empty 1-D sequences and 1-to-1 KV
  cache matching, packs `input_ids`, builds `position_ids` and `last_indices` (skipping
  index tables when `all_ones` holds), splits Q/K/V along `dim=-2` inside `attend`, and
  gathers `last_indices` before `compute_logits`.
- Engine & benchmark dispatch (`llm_inference_workshop/engine/runner.py`,
  `llm_inference_workshop/engine/decoding/greedy.py`): `InferenceEngine._forward_tasks`
  routes to `self.model.forward_packed` whenever `options.input_layout == "packed"`. In
  offline benchmarks, `greedy_tokens` and `greedy_batch` pass `packed=True` to invoke
  `model.forward_packed`.
- FlashAttention & graph presets (`llm_inference_workshop/engine/attention/flash.py`,
  `configs/qwen3-graph.xml`, `configs/qwen3-graph-optimized.xml`,
  `configs/qwen3-graph-separate-qkv.xml`, `configs/qwen3-graph-matched.xml`):
  `flash_attention` requires `attention_mask is None`, and all four CUDA graph XML presets
  configure `<input_layout>packed</input_layout>`.
- Apple MLX (`llm_inference_workshop/engine/mlx_backend.py`):
  `MLXInferenceEngine._forward_tasks_async` packs active sequences into `[1, T_total]`
  (`mx.array([flat_tokens], dtype=mx.int32)`) and splits along `axis=2` in
  `_forward_hidden_async` for both `"dense"` and `"packed"`.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3-graph.xml` (or `configs/qwen3.xml` on non-FA2
   devices):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph.xml
   ```
2. In **Batch construction & model runner**, click **Input layout** and confirm **Packed
   tokens** is selected. Click **Add prompt** to submit a short prompt (`"The capital of
   France is"`) plus a longer prompt, set **Max tokens per prompt** to `32`, and run twice.
3. Switch **Input layout** to **Dense tokens** (baseline), run again, and compare **TTFT**,
   **TPOT**, and **Output throughput** (`tok/s`) in **Compare runs**.
4. Test packed batches with XML/CLI or measure serving impact against
   `configs/qwen3-graph-optimized.xml` via `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>packed</input_layout>
       <attention>flash-graph</attention>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   python bench.py --compare-serving --launch-defaults --backends workshop \
     --config configs/qwen3-graph-optimized.xml \
     --selection 'dense-layout:input_layout=dense' \
     --prompt "The capital of France is" \
     --extra-prompt "Write three detailed sentences explaining why unpadded ragged packing eliminates wasted prefill compute when request lengths differ." \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Compare **TTFT P50**, **TPOT P50**, and **Output tok/s**: `packed` reduces **TTFT P50**
   on asymmetric prefill batches while keeping **TPOT P50** steady inside `GraphDecoder`.

## Constraints and Trade-offs

- **Sequence invariants**: `DecoderForCausalLM.forward_packed`
  (`llm_inference_workshop/models/_decoder.py`) raises `ValueError` if any input sequence
  is empty, not 1-D, or if `len(caches) != len(lengths)`.
- **Backend compatibility**: `LAYER_CHOICES["input_layout"]`
  (`llm_inference_workshop/config.py`) and `SUPPORTED_MLX_INPUT_LAYOUTS`
  (`llm_inference_workshop/engine/mlx_backend.py`) accept `"packed"` on CUDA, MPS, MLX,
  and CPU. Under `flash-graph`, `llm_inference_workshop/web/static/app.js` notes that
  decode runs through CUDA graphs with one token per active sequence.
- **Trade-offs**: Packed tokens eliminate `O((B * T_max - T_total) * H)` wasted compute on
  skewed or mixed batches. However, `attend` executes Python `split` + per-request
  `attention_kernel` + `cat` per layer; when `B = 1` or prompt lengths match, packing saves
  zero FLOPs and adds minor view-concatenation overhead.
- **References**: Zhai et al., *ByteTransformer: A High-Performance Transformer Boosted for
  Variable-Length Inputs* (IPDPS 2023); Dao et al., *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness* (NeurIPS 2022); Kwon et al.,
  *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP
  2023).
