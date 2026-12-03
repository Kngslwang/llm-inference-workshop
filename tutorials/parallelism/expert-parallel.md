# Expert Parallel

## Overview

**Expert Parallel** (`parallelism="expert"`, shown as **Expert parallel** in the Playground) shards sparse Mixture-of-Experts (MoE) feed-forward layers across `P >= 2` `torchrun` ranks on `qwen3_moe` checkpoints. Each rank stores only `1/P` of the experts per sparse layer in round-robin order, routes tokens locally using a replicated router gate, computes only the experts it owns, and sums partial outputs once per sparse layer via `dist.all_reduce`.

## How It Works

In `Qwen3MoEDecoderLayer`, layers where `layer_idx not in mlp_only_layers` and `(layer_idx + 1) % decoder_sparse_step == 0` replace the dense MLP with `ExpertParallelMoE`. Attention projections, KV caches, `gate`, embeddings, and `lm_head` are replicated on every rank, while `self.experts` keeps only indices `(rank, rank + P, rank + 2P, ...)`:

```text
Replicated hidden [B, T, H] ─► flatten ─► flat [N, H] (N = B * T)
  │
  ├─► gate(flat).float().softmax(-1).topk(top_k, dim=-1) ─► weights [N, k], routing [N, k]
  │   (optional renormalization: weights /= weights.sum(dim=-1, keepdim=True))
  ├─► For local (idx, expert) in zip(self.indices, self.experts):
  │     rows, slots = where(routing == idx)
  │     if rows.numel():
  │       output[rows] += expert(flat[rows]) * weights[rows, slots, None]
  └─► dist.all_reduce(output, SUM) ─► reshape_as(hidden) ─► [B, T, H]
```

Because `InferenceEngine` replicates identical prompt batches across all ranks, every rank computes identical routing decisions locally—avoiding token All-to-All dispatch/combine steps while executing only `1/P` of the experts and synchronizing once per sparse layer:

| Component in `Qwen3MoEForCausalLM` | Placement across `P` Ranks | Shape / Details | Collective per Layer |
| --- | --- | --- | --- |
| `embed_tokens`, `self_attn`, `lm_head` | Replicated on all ranks | Full KV cache per rank | None |
| Router `gate` | Replicated (`nn.Linear`) | `[num_experts, H]` -> FP32 `softmax` + `topk` | None |
| Sparse experts (`self.experts`) | Round-robin (`rank::world`) | `GatedMLP` with `moe_intermediate_size` | None |
| Sparse MoE output | Partial accumulation -> summed | `[N, H]` `index_add_` into zeros | `1 × dist.all_reduce` (`SUM`) |

## Implementation in This Codebase

- `ParallelismStrategy.EXPERT` (`llm_inference_workshop/engine/parallelism/__init__.py`) maps to `"expert"`.
- `ModelConfig` (`llm_inference_workshop/models/config.py`) parses and validates `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `decoder_sparse_step`, `mlp_only_layers`, and `norm_topk_prob` for `model_type == "qwen3_moe"`.
- `Qwen3MoEDecoderLayer`, `Qwen3MoEModel`, `Qwen3MoEForCausalLM`, and `shard_experts` (`llm_inference_workshop/models/qwen3_moe.py`) instantiate `ExpertParallelMoE(..., shard=False)` on load and re-shard `self.experts` (`shard=True`) when `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) sees `engine.parallelism == "expert"`.
- `ExpertParallelMoE` (`llm_inference_workshop/engine/parallelism/experts.py`) executes FP32 top-k routing, sparse local expert evaluation (`torch.where`, `index_select`, `index_add_`), and `dist.all_reduce(output)`.
- `InferenceService.describe` (`llm_inference_workshop/web/inference.py`) computes `"expert_compatible"` (`self.config.model_type == "qwen3_moe"`), and `InferenceService.validate` rejects `parallelism == "expert"` on dense checkpoints like `Qwen/Qwen3-0.6B`.
- `InferenceEngine._step` (`llm_inference_workshop/engine/runner.py`) broadcasts sampled token IDs from rank 0 (`dist.broadcast(chosen, src=0)`) so all ranks advance identical active sequences into the next decode step.

## Try It in the Workshop

1. **Web Playground (2+ `torchrun` Ranks with a Qwen3 MoE Checkpoint):** Launch the Playground with `--model` set to a local or Hugging Face `qwen3_moe` checkpoint (`configs/qwen3.xml` provides `<device>cuda</device>` and `<mlp>separate</mlp>`):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml \
     --model /path/to/qwen3-moe-checkpoint
   ```
   Run a prompt twice under **Single device** as baseline, then under **Batch construction & model runner** click **Parallelism** and select **Expert parallel**.
   Toggle **Prefill** and **Decode** views, re-run, and inspect **Peak memory**, **Mean memory**, **TTFT**, **TPOT**, and **Output throughput** in **Compare runs** (per-GPU expert weight memory scales down by `1/P`, while **Peak memory** sums allocations across active ranks).
2. **XML Snippet (Derived from `configs/qwen3.xml` for `qwen3_moe`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>/path/to/qwen3-moe-checkpoint</model_id>
       <device>cuda</device>
       <parallelism>expert</parallelism>
       <attention>sdpa</attention>
       <mlp>separate</mlp>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Serving Benchmark:**
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.cli --config path/to/qwen3-moe-ep.xml \
     --prompt "The capital of France is"
   python bench.py --compare-serving --backends workshop --workshop-url http://127.0.0.1:8765 \
     --config path/to/qwen3-moe-ep.xml --selection 'single:parallelism=single-gpu' \
     --prompt "The capital of France is" --output-tokens 32 --warmup 2 --runs 5 --detailed
   ```
   Compare `single-gpu` vs. `expert` on **TTFT P50**, **TPOT P50**, **Output tok/s**, and per-GPU expert VRAM footprint.

## Constraints and Trade-offs

- **MoE checkpoint and `torchrun` requirements:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) enforces `world_size >= 2`, and `load_model` (`llm_inference_workshop/engine/decoding/greedy.py`) and `InferenceService.validate` reject non-MoE checkpoints (`config.model_type != "qwen3_moe"`). In `llm_inference_workshop/web/static/app.js`, the control shows `(MoE checkpoint)` or `(2+ ranks)` when disabled.
- **Must use `mlp="separate"`:** `load_model` raises `ValueError("Qwen3 MoE requires the separate MLP selection")` if `engine.mlp != "separate"`.
- **Other incompatibilities:** `InferenceEngine.validate` rejects combining `expert` with `PARALLEL_LAYER_VALUES` (`tensor_parallel`, `vocab_parallel`, `row_parallel`), `flash-graph`, `weight_quantization="int8"`, or `mlx`. `Qwen3MoEModel.__init__` also rejects sliding-window configs (`use_sliding_window` with non-null `sliding_window`).
- **Sparse vs. dense layers in `qwen3_moe`:** `Qwen3MoEDecoderLayer` (`llm_inference_workshop/models/qwen3_moe.py`) keeps any layer listed in `mlp_only_layers` (or outside `decoder_sparse_step`) as a replicated `GatedMLP`, while sharding sparse layers across ranks.
- **Token-selection sync & telemetry:** Like `tensor` and `context`, `InferenceEngine._step` runs `dist.broadcast(chosen, src=0)` after logits argmax, and `InferenceService.generate` reduces step timings (`MAX`) and sums `GpuMemory` across ranks.
- **Load balance & replicated attention:** Round-robin placement (`range(rank, num_experts, world)`) balances static expert memory evenly even if `num_experts` is not divisible by `world`, though if routed tokens skew toward one rank's experts during a step, all ranks wait at `dist.all_reduce(output)`. Attention weights and KV cache remain replicated on every rank.
- **References:**
  - Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding* (2020), https://arxiv.org/abs/2006.16668
  - Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* (2021), https://arxiv.org/abs/2101.03961
  - Qwen Team, *Qwen3 Technical Report* (2025), https://arxiv.org/abs/2505.09388
