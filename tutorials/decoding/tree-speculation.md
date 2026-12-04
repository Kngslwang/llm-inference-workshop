# Tree Speculative Decoding

## Overview

Tree speculative decoding verifies a branching candidate tree of multiple
plausible continuations inside a single target forward pass rather than testing
only one linear draft path. By branching `tree_width` candidates at each draft
depth and applying a 2-D ancestor mask (`TreeAttentionMetadata`), the target
model evaluates shared prefixes once and accepts the deepest matching path.

## How It Works

```text
          last_token (0)
         /              \
      d_1 (1)          d_2 (2)     <-- sibling branches masked out in 2-D mask
      /     \
   d_3 (3) d_4 (4)
```

1. `TreeDraftProposer.propose_tree` expands a breadth-first
   `DraftTree(tokens, parents, depths)` rooted at `node 0 = last_token` up to
   depth `speculative_tokens` and node budget `max_nodes`, using either
   top-`tree_width` draft-model candidates or multi-branch N-gram continuations.
2. `DraftTree.build_mask` builds a boolean `(N, N)` ancestor matrix so node `u`
   can attend only to shared KV prefix entries plus ancestors on `root -> u`.
3. `verify_tree` passes all `N` nodes simultaneously through the target model with
   per-node rotary positions (`base_logical + depths`) and `TreeAttentionMetadata`.
4. Walking greedily from node `0`, `verify_tree` follows matching children down
   the winning branch until no child matches the target argmax token, emitting
   one final bonus token.
5. `cache.compact_suffix(base_len, accepted_nodes)` gathers only the winning
   branch slots into contiguous sequential KV positions after `base_len`.

## Implementation in This Codebase

| Component | Purpose | Source |
| --- | --- | --- |
| `DraftTree`, `TreeDraftProposer` | Branching tree construction (`ngram` or draft) | `llm_inference_workshop/engine/decoding/speculative.py` |
| `verify_tree`, `TreeAttentionMetadata` | 2-D ancestor verification & compaction | `llm_inference_workshop/engine/decoding/speculative.py` |
| `build_attention_mask` | Combines causal and 2-D `tree_mask` | `llm_inference_workshop/engine/attention/standard.py`, `llm_inference_workshop/engine/attention/sdpa.py`, `llm_inference_workshop/engine/attention/online.py` |
| `compact_suffix` | CoW-safe branch compaction across caches | `llm_inference_workshop/engine/kv_cache/contiguous.py`, `llm_inference_workshop/engine/kv_cache/paged.py`, `llm_inference_workshop/engine/compression/kv.py` |

- `llm_inference_workshop/engine/attention/flash.py` rejects `tree_mask` with an
  explicit `ValueError` because FlashAttention kernels do not accept custom 2-D
  intra-query ancestor masks.
- `llm_inference_workshop/engine/runner.py` caps `max_nodes` safely against both
  context limits and `PagedKVCache` free page slack inside `_speculative_decode_step`.

A draft model with a compatible batch forward scores one frontier of the tree at a time. For sliding-window attention after KV eviction, the ancestor mask uses logical token distance. On an Apple M4 Max (32-core GPU, 410 GB/s), the `batch=1` eager PyTorch MPS draft-frontier A/B run improved from 11.76 to 16.44 tokens/s, separate from the dense BF16 baselines (`121.86 tok/s` MPS, `228.95 tok/s` MLX). [Measurement details](https://github.com/Kngslwang/llm-inference-workshop#measurements)

## Try It in the Workshop

1. Run N-gram tree speculation immediately with zero extra weights:
   ```bash
   llm-inference-workshop --config configs/qwen3-mps.xml --decoding tree-speculation --speculative-tokens 4 --prompt "alpha beta gamma alpha beta" --out -
   ```
2. Add `--draft-model <repo-or-path>` to branch over top-`k` draft probabilities.
3. In the Web Playground, choose **PyTorch SDPA** or **Blockwise paged**,
   select **Tree speculation** in Stage 4, and compare **Tokens / step** with
   linear **N-gram lookup**.
4. References: `llm_inference_workshop/engine/decoding/speculative.py` and Miao et al. (2024), *SpecInfer*.

## Constraints and Trade-offs

- **Higher step acceptance:** Branching protects against early mismatches when
  two draft continuations tie closely at depth 1 or 2.
- **Compute vs. branch width:** Flattening `N` tree nodes amortizes KV reads,
  but excessive branching raises `N x N` query attention compute; start with the preset width and measure both tokens per step and wall time.
- **Attention backend requirements:** Compatible with `standard`, `sdpa`, and
  `paged`; disallowed with `flash`, `flash-graph`, `mlx`, and distributed shards.
