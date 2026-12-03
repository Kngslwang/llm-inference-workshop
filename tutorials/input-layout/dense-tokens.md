# Dense Tokens

## Overview

Dense tokens pack a step's active requests into a rectangular 2-D `input_ids` tensor of
shape `[B, T]`, padding shorter sequences up to the longest sequence in the batch. It is
the default `input_layout` (`"dense"`) in `EngineConfig`, keeping single-request forwards
and uniform pure-decode steps simple with minimal tensor-manipulation overhead.

Because linear projections and RMSNorm layers operate token-by-token, dense layout treats
each batch as a uniform grid so standard PyTorch indexing works throughout the backbone,
leaving sequence boundaries to attention slicing or an explicit `attention_mask`.

## How It Works

An inference step falls into one of three regimes depending on batch size `B` and the
per-request token counts `L_0, ..., L_{B-1}` scheduled in that step:

1. **Single-request step (`B = 1`)**: `tokens[None]` has shape `[1, T]` with zero padding
   tokens. Only the final position (`logits_to_keep=1`) reaches `lm_head`.
2. **Pure decode batch (`width == 1`)**: `forward_padded` stacks the `B` single-token
   vectors into `[B, 1]` with zero padding, runs projections on `B` rows, and invokes
   `attention_kernel` per sequence (`attend_decode`).
3. **Ragged prefill or mixed batch (`width > 1`)**: Shorter sequences are padded to
   `width = max(L_i)` (`[B, T_max]`). Token-wise layers process all `B * T_max` slots,
   attention runs only over valid tokens, and `hidden[rows, last]` extracts each request's
   final valid position before `lm_head`.

```text
Request 0 (L0 = 5): [t0, t1, t2, t3, t4]              -> [t0, t1, t2, t3, t4]
Request 1 (L1 = 2): [s0, s1]          + 3 pad slots   -> [s0, s1,  0,  0,  0]
                                                               │
  embed_tokens, RMSNorm, QKV, RoPE, o_proj, MLP run on [B=2, T_max=5, H] (10 slots)
  attention slices [:5] for req 0 and [:2] for req 1 (pad slots never enter KV cache)
  last valid hidden per row: hidden[[0, 1], [4, 1]] ──► [B=2, 1, H] ──► lm_head
```

| Execution Case | `input_ids` Shape | GEMM Rows | Attention Handling | Logit Selection |
| --- | --- | --- | --- | --- |
| Single request (`B = 1`) | `[1, T]` | `T` (0 pad) | Direct `attention_kernel` call | `hidden[:, -1:]` (`logits_to_keep=1`) |
| Uniform decode (`width == 1`) | `[B, 1]` | `B` (0 pad) | `B` per-request slices, `cat(..., dim=0)` | `[B, 1, H]` directly |
| Engine ragged (`forward_padded`) | `[B, T_max]` | `B * T_max` | Slice `[:L_i]` per row, right-pad out | `hidden[rows, last].unsqueeze(1)` |
| Offline (`greedy_batch`) | `[B, T_max]` | `B * T_max` | Left-pad + `[B, T_max]` `attention_mask` | `logits_to_keep=1` at last col |

## Implementation in This Codebase

- Configuration (`llm_inference_workshop/config.py`): `LAYER_CHOICES["input_layout"]`
  defines `("dense", "packed")`, with `EngineConfig.input_layout` defaulting to `"dense"`.
- Engine dispatch (`llm_inference_workshop/engine/runner.py`): In
  `InferenceEngine._forward_tasks`, single-task dense steps (`len(tasks) == 1`) call
  `self.model(tokens[None], past_key_values=req.cache, use_cache=True, logits_to_keep=1, attention_kernel=self.attention)`.
  Multi-task dense steps call `self.model.forward_padded`.
- Right-padded forward (`llm_inference_workshop/models/_decoder.py`):
  `DecoderForCausalLM.forward_padded` implements the `width == 1` stack fast path
  (`attend_decode`) and the general right-padded prefill path (`torch.nn.functional.pad`
  with `0`, masked `positions`, per-sequence `attend` slicing `[:length]`, and
  `hidden[rows, last]` extraction).
- Left-padded benchmark (`llm_inference_workshop/engine/decoding/greedy.py`):
  `greedy_batch(..., packed=False)` left-pads prompts with `pad_id`, builds a `[B, width]`
  boolean `attention_mask`, and appends one `True` column per decode step.
- Apple MLX (`llm_inference_workshop/engine/mlx_backend.py`):
  `SUPPORTED_MLX_INPUT_LAYOUTS` allows `"dense"`, while
  `MLXInferenceEngine._forward_tasks_async` internally flattens tokens into `[1, T_total]`.
- Presets (`configs/qwen3.xml`, `configs/qwen3-cpu.xml`, `configs/qwen3-mps.xml`,
  `configs/qwen3-mlx.xml`): All baseline XML presets set `<input_layout>dense</input_layout>`.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3.xml` (or `configs/qwen3-mps.xml` /
   `configs/qwen3-cpu.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Under **Batch construction & model runner**, click **Input layout** and verify **Dense
   tokens** is active. Click **Add prompt**, enter a short prompt (`"The capital of France
   is"`) and a longer paragraph, set **Max tokens per prompt** to `32`, and click **Run
   inference** twice (use the second warm run as baseline).
3. Switch **Input layout** to **Packed tokens**, run again, and compare **TTFT**,
   **TPOT**, and **Output throughput** (`tok/s`) in **Compare runs**.
4. Test a dense batch directly via XML/CLI or run an unequal-prompt ablation in `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <input_layout>dense</input_layout>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3.xml \
     --prompt "The capital of France is" \
     --prompt "Explain how KV caching reduces redundant attention work across decoding steps."
   ```
   ```bash
   python bench.py --config configs/qwen3.xml --ablate-layer input_layout \
     --prompt "The capital of France is" \
     --extra-prompt "Describe step by step how attention keys and values are cached during prefill and reused across decoding iterations." \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Observe `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: `dense` matches `packed` on
   `width = 1` decode, while showing higher `TTFT` when prompt lengths diverge.

## Constraints and Trade-offs

- **Validation & mask rules**: `EngineConfig.__post_init__`
  (`llm_inference_workshop/config.py`) restricts `input_layout` to `"dense"` or
  `"packed"`. In `bench.py`, multi-prompt `dense` runs use `greedy_batch` (which creates a
  boolean `attention_mask`), requiring `standard` or `sdpa` attention because
  `flash_attention` (`llm_inference_workshop/engine/attention/flash.py`) rejects non-`None`
  masks.
- **CUDA graph decode interaction**: When **Attention backend** is **FlashAttention +
  CUDA graphs** and the view is **Decode**, `llm_inference_workshop/web/static/app.js`
  notes that CUDA graphs batch one token per active sequence directly in
  `GraphDecoder.decode` (`llm_inference_workshop/engine/decoding/cuda_graph.py`), so
  `input_layout` applies only to eager prefill or mixed forwards (`_forward_tasks`).
- **Trade-offs**: Dense layout avoids `torch.cat` / `split` tensor shuffling on
  single-request (`B = 1`) and uniform decode (`T = 1`) steps with zero wasted FLOPs. Under
  skewed prompt batches or mixed prefill-plus-decode continuous batching, padding inflates
  GEMM compute and activation memory by `B * max(L_i) / sum(L_i)`.
- **References**: Vaswani et al., *Attention Is All You Need* (NeurIPS 2017); Yu et al.,
  *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022);
  Zhai et al., *ByteTransformer: A High-Performance Transformer Boosted for Variable-Length
  Inputs* (IPDPS 2023).
