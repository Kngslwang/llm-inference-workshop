# Vocab Parallel Embedding

## Overview

Vocabulary-parallel embedding (`"vocab_parallel"`) partitions the `[V, H]` token embedding
matrix row-wise across `P` distributed ranks so each rank holds only `[V / P, H]` rows. On
every forward pass, each rank looks up only the token IDs inside its local `[start, start +
V / P)` range, zeros out unowned positions, and sums across ranks with one `AllReduce(SUM)`
to produce identical replicated `[B, T, H]` hidden states.

Sharding the embedding table prevents replicating large-vocabulary weights across multiple
GPUs and pairs cleanly with `vocab_parallel` LM head so tied checkpoints stay weight-shared
within each rank's vocabulary shard.

## How It Works

Given `P = world_size` ranks and `V_local = V / P` rows per rank, rank `r` owns global
token IDs satisfying `r * V_local <= id < (r + 1) * V_local`:

1. **Offset & ownership mask**: Shift `local = input_ids - start` (`start = r * V_local`)
   and compute boolean mask `owned = (local >= 0) & (local < V_local)`.
2. **Safe local lookup**: Clamp unowned positions to `0` (`local.masked_fill(~owned, 0)`)
   so `F.embedding` stays in bounds, returning `[B, T, H]` (or `[1, T_total, H]`).
3. **Zero-mask & sum**: Zero out unowned rows (`embedded.masked_fill(~owned.unsqueeze(-1),
   0)`) and run `dist.all_reduce(tensor)` (`SUM`) across all `P` ranks. Because each token
   ID belongs to exactly one rank, summing reproduces the exact dense embedding on all
   ranks.

```text
Global input_ids [B, T] (replicated across P ranks)
   │
   ├─► Rank 0 (owns [0, V/P)):   local = ids,       mask ~owned ──► F.embedding ──► partial_0 [B, T, H]
   └─► Rank 1 (owns [V/P, V)):   local = ids - V/P, mask ~owned ──► F.embedding ──► partial_1 [B, T, H]
                                                                                          │
                                            dist.all_reduce(SUM) ─────────────────────────┘
                                                    │
                                                    ▼
                                  Replicated hidden [B, T, H] on all ranks
```

| Property | Dense Embedding (`1` rank) | Vocab Parallel Embedding (`P` ranks) |
| --- | --- | --- |
| Weight shape per rank | `[V, H]` | `[V / P, H]` |
| Embedding VRAM per rank (`Qwen3-0.6B`, BF16, `P=2`) | `296.75 MiB` | `148.38 MiB` (`P`x reduction) |
| Extra masking ops | None | Index shift + 2 × `masked_fill` |
| Collective per forward | `0` | `1 × dist.all_reduce` (`B * T * H` elements) |
| Output tensor state | Replicated `[B, T, H]` | Replicated `[B, T, H]` |

## Implementation in This Codebase

- Process-group helper (`llm_inference_workshop/layers/parallel.py`): `TensorParallel`
  checks `dist.is_initialized()` and `dist.get_world_size() >= 2`, enforces divisibility in
  `shard(tensor, dim)` (`ValueError` if `tensor.size(dim) % self.size != 0`), and wraps
  `dist.all_reduce` in `sum(tensor)`.
- Sharded embedding module (`llm_inference_workshop/layers/parallel.py`):
  `VocabParallelEmbedding.__init__` slices `embedding.weight` along `dim=0`, clones it into
  a rank-local `nn.Parameter`, and records `self.start = parallel.rank * self.weight.size(0)`.
  `VocabParallelEmbedding.forward` performs the index shift, `owned` mask, clamped lookup,
  zero-masking, and `self.parallel.sum(...)`.
- Variant wiring & weight tying (`llm_inference_workshop/layers/variants.py`):
  `configure_layers` replaces `body.embed_tokens` with
  `VocabParallelEmbedding(body.embed_tokens, parallel)` when `options.embedding ==
  "vocab_parallel"`. When `options.lm_head == "vocab_parallel"` and
  `model.config.tie_word_embeddings` is `True`, line 60 re-ties `model.lm_head.weight =
  body.embed_tokens.weight`.
- Engine & UI wiring (`llm_inference_workshop/engine/runner.py`,
  `llm_inference_workshop/web/static/app.js`): `InferenceEngine.effective_options` sets
  `embedding="vocab_parallel"` when `parallelism == "tensor"`, and `app.js` locks **Token
  embedding** to **Vocabulary parallel** under **Tensor parallel**.

## Try It in the Workshop

1. Start the Playground under `torchrun` with at least two ranks (`configs/qwen3.xml` on 2+
   CUDA GPUs via NCCL, or `configs/qwen3-cpu.xml` on CPU via Gloo):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. In **Model execution**, click **Token embedding** and select **Vocabulary parallel** (or
   select **Parallelism** -> **Tensor parallel** to shard all TP layers together). Run your
   prompt twice and compare **TTFT**, **TPOT**, **Output throughput** (`tok/s`), and **Peak
   memory** (`MiB`) against **Dense embedding** in **Compare runs**.
3. Run a two-rank ablation in `bench.py` (`baseline` is `dense`) or test via XML + `torchrun`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <embedding>vocab_parallel</embedding>
       <lm_head>vocab_parallel</lm_head>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer embedding --prompt "The capital of France is" \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Observe `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: `vocab_parallel` halves embedding
   memory per rank at `P = 2` while adding one `[B, T, H]` `AllReduce` per step.

## Constraints and Trade-offs

- **Rank count & vocabulary divisibility**: `TensorParallel`
  (`llm_inference_workshop/layers/parallel.py`) requires `torchrun` with `world_size >= 2`
  and `vocab_size % world_size == 0` (`151936` in `Qwen/Qwen3-0.6B` divides evenly by `2`,
  `4`, and `8`, not `3` or `6`).
- **Engine & UI restrictions**: `InferenceEngine.validate`
  (`llm_inference_workshop/engine/runner.py`) lists `"vocab_parallel"` in
  `PARALLEL_LAYER_VALUES`, disallowing `flash-graph`, `context`, `pipeline`, `expert`, and
  `weight_quantization="int8"`. `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) rejects `"vocab_parallel"`.
  `llm_inference_workshop/web/static/app.js` disables it as `(2+ ranks)` on 1 rank and
  `(PyTorch only)` on MLX.
- **Trade-offs**: Cuts per-GPU embedding footprint by `P`x and preserves `tie_word_embeddings`
  when paired with `vocab_parallel` LM head. Because lookup itself is cheap, adding an
  `AllReduce` slightly increases `B = 1` decode latency on small models that fit on one GPU.
- **References**: Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* (arXiv:1909.08053); PyTorch `torch.distributed`
  documentation.
