# Tensor Parallel

## Overview

**Tensor Parallel** (`parallelism="tensor"`, shown as **Tensor parallel** in the Playground) shards every weight matrix, attention head, and KV cache slice across `P >= 2` `torchrun` ranks. Each GPU stores `1/P` of the vocabulary embeddings, QKV/output projections, KV heads, MLP weights, and LM head, and executes every token step in parallel across ranks synchronized by `dist.all_reduce`, `dist.all_gather`, and token `dist.broadcast`.

## How It Works

`InferenceEngine` replicates identical request schedules and `input_ids` across all `P` ranks. When `parallelism="tensor"`, `InferenceEngine.effective_options` locks all five layer sharding options into the Megatron-LM tensor-parallel layout:

```text
Replicated input_ids [B, T]
  ├─► VocabParallelEmbedding (V/P rows/rank) ──[dist.all_reduce SUM]──► hidden [B, T, H]
  │
  ▼  Repeated for each decoder layer:
  ├─► QKVParallelLinear (H_q/P, H_kv/P heads; 0 comm) ─► local attn + 1/P KV cache
  ├─► RowParallelLinear (Q_w/P cols, input_is_sharded=True) ──[dist.all_reduce SUM]──► + residual
  └─► PackedSwiGLU (gate_up [2*I/P, H] -> silu*mul -> down [H, I/P]) ─[dist.all_reduce SUM]──► + residual
  │
  ▼
  ParallelLMHead (V/P rows/rank) ─[dist.all_gather]─► logits [B, T, V] ─► rank 0 argmax ─[broadcast]─► token
```

| Layer Component | Forced Choice | Weight Shard per Rank | Collective per Forward Step |
| --- | --- | --- | --- |
| `embedding` | `vocab_parallel` | `[V / P, H]` | `1 × dist.all_reduce` (`[B, T, H]`) |
| `qkv_projection` | `tensor_parallel` | `[(Q_w + 2 × KV_w) / P, H]` | None |
| `output_projection` | `row_parallel` | `[H, Q_w / P]` | `1 × dist.all_reduce` per layer (`[B, T, H]`) |
| `mlp` | `tensor_parallel` | `[2 × I / P, H]` + `[H, I / P]` | `1 × dist.all_reduce` per layer (`[B, T, H]`) |
| `lm_head` | `vocab_parallel` | `[V / P, H]` | `1 × dist.all_gather` (`[B, 1, V]`) |

Each step adds `1 + 2 × num_hidden_layers` `all_reduce` calls, `1` `all_gather` for logits, and `1` `dist.broadcast(chosen, src=0)` in `InferenceEngine._step` so all ranks stay in lockstep on generated tokens and EOS stopping.

## Implementation in This Codebase

- `ParallelismStrategy.TENSOR` (`llm_inference_workshop/engine/parallelism/__init__.py`) maps to `"tensor"`.
- `inference_device` (`llm_inference_workshop/engine/parallelism/runtime.py`) initializes `nccl` on CUDA (assigning `LOCAL_RANK` via `torch.cuda.set_device`) or `gloo` on CPU when `WORLD_SIZE > 1`.
- `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) sets `embedding="vocab_parallel"`, `qkv_projection="tensor_parallel"`, `output_projection="row_parallel"`, `mlp="tensor_parallel"`, and `lm_head="vocab_parallel"` whenever `options.parallelism == ParallelismStrategy.TENSOR`.
- `configure_layers` (`llm_inference_workshop/layers/variants.py`) builds `TensorParallel`, `VocabParallelEmbedding`, `QKVParallelLinear`, `RowParallelLinear`, `PackedSwiGLU(..., parallel)`, and `ParallelLMHead` (`llm_inference_workshop/layers/parallel.py`), re-tying `model.lm_head.weight = body.embed_tokens.weight` when `tie_word_embeddings` is enabled.
- `InferenceService` (`llm_inference_workshop/web/inference.py`) uses a CPU `gloo` `command_group` for control-plane `dispatch`/`work` broadcasts and reduces per-rank timings (`MAX`) and sums `GpuMemory` allocations across ranks.

## Try It in the Workshop

1. **Web Playground (2+ `torchrun` Ranks):** Launch across two CUDA GPUs (keeping `<device>cuda</device>` in `configs/qwen3.xml`, without `:index`):
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
   Run a prompt twice under **Single device** as your warm baseline.
   Under **Batch construction & model runner**, click **Parallelism** and select **Tensor parallel**—`app.js` (`syncTensor`) automatically sets and locks **Token embedding**, **QKV projection**, **Output projection**, **SwiGLU MLP**, and **LM head**.
   Re-run the prompt across **Prefill** and **Decode** views and inspect **TTFT**, **TPOT**, **Output throughput**, **Peak memory**, and **Mean memory** in **Compare runs** (`Peak memory` sums `torch.cuda.max_memory_allocated` across all active ranks, while per-GPU memory shrinks by `1/P`).
2. **XML Snippet (Derived from `configs/qwen3.xml` for `torchrun`):**
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <parallelism>tensor</parallelism>
       <attention>flash</attention>
       <input_layout>packed</input_layout>
       <max_new_tokens>64</max_new_tokens>
   </llm-inference-workshop>
   ```
3. **CLI & Serving Benchmark Comparison:**
   ```bash
   torchrun --nproc_per_node=2 -m llm_inference_workshop.cli --config path/to/qwen3-tp.xml \
     --prompt "The capital of France is"
   python bench.py --compare-serving --backends workshop --workshop-url http://127.0.0.1:8765 \
     --config configs/qwen3.xml --selection 'tp:parallelism=tensor' \
     --prompt "The capital of France is" --extra-prompt "The capital of Spain is" \
     --output-tokens 32 --warmup 3 --runs 10 --detailed
   ```
   Compare `LLM Inference Workshop/selected` (**Single device**) against `LLM Inference Workshop/tp` (**Tensor parallel**) across **TTFT P50**, **TPOT P50**, **Output tok/s**, and **E2E P99**.

## Constraints and Trade-offs

- **Multi-rank launch and divisibility:** `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) requires `torchrun` with `world_size >= 2`. `vocab_size`, `num_attention_heads`, `num_key_value_heads`, and `intermediate_size` must all divide evenly by `world_size`. Under CUDA `torchrun`, `inference_device` forbids explicit indices like `cuda:0`.
- **Incompatible modes:** Rejected with `attention="flash-graph"`, `weight_quantization="int8"`, `device="mlx"`, and `qwen3_moe` checkpoints (`load_model` in `llm_inference_workshop/engine/decoding/greedy.py` enforces `mlp == "separate"` for `qwen3_moe`, conflicting with `effective_options` forcing `mlp="tensor_parallel"`).
- **Control vs. compute groups:** `InferenceService.__init__` (`llm_inference_workshop/web/inference.py`) maintains a separate CPU `gloo` `command_group` for broadcasting web jobs while keeping GPU tensor collectives (`all_reduce`, `all_gather`, `broadcast`) on `nccl`—avoiding idle GPU polling between requests.
- **KV cache memory scaling:** Because `QKVParallelLinear` shards `num_key_value_heads` across ranks (`dim=0`), each rank's `ContiguousKVCache` or `PagedKVCache` stores only `num_key_value_heads / P` heads, reducing KV VRAM alongside weights.
- **Interconnect sensitivity:** Because each forward pass incurs `2 × num_hidden_layers + 1` `all_reduce` barriers plus `all_gather` and `broadcast`, small models (`Qwen/Qwen3-0.6B`) at `batch=1` can show higher **TPOT** over PCIe or Gloo than **Single device**, while larger models and long-prompt prefill benefit from parallel GEMMs and `1/P` per-GPU VRAM.
- **References:**
  - Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019), https://arxiv.org/abs/1909.08053
  - PyTorch Distributed `torch.distributed` documentation, https://docs.pytorch.org/docs/stable/distributed.html
