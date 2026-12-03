# Vocab Parallel LM Head

## Overview

Vocabulary-parallel LM head (`"vocab_parallel"`) splits the `[V, H]` output vocabulary
projection row-wise across `P` tensor-parallel ranks so each rank stores and computes only
`[V / P, H]` rows. Each rank produces its local `[B, 1, V / P]` logit slice and performs
one `AllGather` collective to assemble the full `[B, 1, V]` logits in canonical
vocabulary order before greedy token selection.

Sharding the LM head shrinks vocabulary weight memory and per-token GEMM bandwidth reads
by `P`x, and keeps `tie_word_embeddings` active whenever `embedding` is also set to
`vocab_parallel`.

## How It Works

Given a replicated final hidden state `last_hidden` (`[B, 1, H]`) after `Final RMSNorm`,
rank `r` multiplies only its vocabulary shard `[r * V/P, (r + 1) * V/P)` and gathers
across all `P` ranks:

```text
Replicated last_hidden [B, 1, H] (from Final RMSNorm)
   │
   ├─► Rank 0: F.linear(last_hidden, W_0 [V/P, H]) ──► partial_0 [B, 1, V/P]
   └─► Rank 1: F.linear(last_hidden, W_1 [V/P, H]) ──► partial_1 [B, 1, V/P]
                                                             │
                          dist.all_gather + cat(dim=-1) ─────┘
                                  │
                                  ▼
                  Full logits [B, 1, V] in canonical vocab order on every rank
                                  │
                                  ▼  argmax(-1) + dist.broadcast(chosen, src=0)
                            chosen token [B]
```

| Property | Dense LM Head (`1` rank) | Vocab Parallel LM Head (`P` ranks) |
| --- | --- | --- |
| Weight shape per rank | `[V, H]` | `[V / P, H]` (`P`x less VRAM) |
| VRAM per rank (`Qwen3-0.6B`, BF16, `P=2`) | `296.75 MiB` | `148.38 MiB` (aliased if `embedding=vocab_parallel`) |
| GEMM FLOPs & weight reads per rank | `2 * B * V * H` FLOPs | `2 * B * (V / P) * H` FLOPs |
| Collective per step | `0` | `1 × dist.all_gather` transferring `[B, 1, V]` logits |
| `Qwen/Qwen3-0.6B` `AllGather` payload (`B=1`, BF16) | `0` bytes | `151,936 × 2` bytes (`296.75 KiB` per token) |

Gathering `[B, 1, V]` in original vocabulary order ensures every rank runs `argmax(-1)`
over identical coordinates without needing a custom distributed top-1 reduction.

## Implementation in This Codebase

- Sharded LM head (`llm_inference_workshop/layers/parallel.py`): `ParallelLMHead.__init__`
  slices `lm_head.weight` along `dim=0` via `parallel.shard(lm_head.weight, 0)` (requiring
  `vocab_size % world_size == 0`) and clones it into a rank-local `nn.Parameter`.
  `ParallelLMHead.forward` computes `F.linear(hidden, self.weight)` and passes the `[...,
  V / P]` result to `self.parallel.gather(...)`, which allocates output buffers under
  `torch.inference_mode(False)`, runs `dist.all_gather`, and concatenates along `dim=-1`.
- Variant wiring & weight tying (`llm_inference_workshop/layers/variants.py`):
  `configure_layers` converts `model.lm_head` to `ParallelLMHead(model.lm_head, parallel)`
  when `options.lm_head == "vocab_parallel"`. If `options.embedding == "vocab_parallel"`
  and `model.config.tie_word_embeddings` holds, line 60 re-ties `model.lm_head.weight =
  body.embed_tokens.weight` so both share one `[V / P, H]` shard.
- Engine synchronization (`llm_inference_workshop/engine/runner.py`): After
  `result.logits[:, 0].argmax(-1)` chooses the next token ID, `InferenceEngine._step` runs
  `dist.broadcast(chosen, src=0)` whenever `self.distributed` is `True`, keeping every rank
  locked on the exact same token sequence. `InferenceEngine.effective_options` also sets
  `lm_head="vocab_parallel"` automatically under `parallelism="tensor"`.

## Try It in the Workshop

1. Start the Playground under `torchrun` with two or more ranks (`configs/qwen3.xml` on 2+
   CUDA GPUs via NCCL, or `configs/qwen3-cpu.xml` on CPU via Gloo):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. In **Token selection & streaming**, click **LM head** and select **Vocabulary parallel**
   (also set **Token embedding** to **Vocabulary parallel** to keep `tie_word_embeddings`
   shared, or select **Parallelism** -> **Tensor parallel**).
3. Run your prompt twice and compare **TTFT**, **TPOT**, **Output throughput** (`tok/s`),
   and **Peak memory** (`MiB`) against **Dense logits** in **Compare runs**.
4. Test via XML + `torchrun` or run a two-rank ablation in `bench.py` (`baseline` is
   `dense`):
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
     --ablate-layer lm_head --prompt "The capital of France is" \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Observe `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: `vocab_parallel` cuts per-GPU
   LM-head memory and GEMM reads by `P`x, traded against one `[B, 1, V]` `AllGather` per
   generated token.

## Constraints and Trade-offs

- **Rank count & vocabulary divisibility**: `TensorParallel`
  (`llm_inference_workshop/layers/parallel.py`) requires `torchrun` with `world_size >= 2`
  and `vocab_size % world_size == 0` (`151936` in `Qwen/Qwen3-0.6B` divides evenly by `2`,
  `4`, and `8`, not `3` or `6`).
- **Engine & UI rules**: `InferenceEngine.validate`
  (`llm_inference_workshop/engine/runner.py`) lists `"vocab_parallel"` in
  `PARALLEL_LAYER_VALUES`, forbidding `flash-graph` (and `graph_scope="greedy"`),
  `context`, `pipeline`, `expert`, and `weight_quantization="int8"`. `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) rejects `"vocab_parallel"`.
  `llm_inference_workshop/web/static/app.js` marks it `(2+ ranks)` on 1 rank and `(PyTorch
  only)` on MLX.
- **Trade-offs**: Essential for multi-GPU serving of large-vocabulary models when `[V, H]`
  constrains VRAM or single-GPU decode memory bandwidth. On small single-GPU-sized models
  at `B = 1`, `AllGather` over `[B, 1, V]` logits adds communication latency that can
  offset the matmul speedup.
- **References**: Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* (arXiv:1909.08053); Press & Wolf, *Using the Output
  Embedding to Improve Language Models* (EACL 2017); PyTorch `torch.distributed.all_gather`
  documentation.
