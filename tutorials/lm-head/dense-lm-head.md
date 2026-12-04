# Dense LM Head

## Overview

Dense LM head projects each request's final normalized hidden state onto the full
vocabulary matrix (`[V, H]`) on one device to produce next-token logits (`[B, 1, V]`). It
is the default `lm_head` policy (`"dense"`) in `EngineConfig`, supporting input/output
weight tying, chunked INT8 dequantization, and full CUDA graph capture through greedy
token selection.

Because modern LLM vocabularies exceed `100K` entries (`151,936` in `Qwen/Qwen3-0.6B`),
slicing down to only the last valid token per sequence before `lm_head` and preserving
weight sharing with `embed_tokens` are critical for both memory footprint and latency.

## How It Works

Before calling `compute_logits`, `DecoderForCausalLM` drops all non-final prompt positions
and retains exactly one hidden vector per active request:

```text
Final RMSNorm output: [B, T, H] (dense)  or  [1, T_total, H] (packed)
   │
   ▼  last-token slice (logits_to_keep=1 / hidden[rows, last] / index_select)
last_hidden [B, 1, H]
   │
   ▼  1 × GEMM: F.linear(last_hidden, W_lm_head [V, H])  (no bias)
logits [B, 1, V] ──► logits[:, 0].argmax(-1) ──► next_token_id [B]
```

On `Qwen/Qwen3-0.6B` (`H=1024`, `V=151936`), `W_lm_head` takes `296.75 MiB` in BF16 and
aliases `embed_tokens.weight` (`tie_word_embeddings=True`). During a `1,024`-token
single-request prefill, slicing with `logits_to_keep=1` shrinks the logit output tensor
from `~297 MiB` to `296.75 KiB`.

| Property | Dense LM Head (`Qwen/Qwen3-0.6B`, BF16) | Dense LM Head (`int8` quantized) |
| --- | --- | --- |
| Weight matrix shape | `[151936, 1024]` (`296.75 MiB`) | `[151936, 1024]` (`INT8`) + scales (`~148.96 MiB`) |
| Sharing with `embed_tokens` | Aliased when `tie_word_embeddings=True` | Shared `WeightRows` buffer via `id(weight)` |
| GEMM input rows | `B` (last token per sequence only) | `B` (up to 65,536 output rows per slice) |
| CUDA graph capture | Optional via `graph_scope="greedy"` | Disallowed with `flash-graph` |
| Collectives per step | `0` (or `pipeline_transfer` to `devices[0]`) | `0` |

## Implementation in This Codebase

- Projection & tying (`llm_inference_workshop/models/_decoder.py`,
  `llm_inference_workshop/engine/decoding/greedy.py`): `DecoderForCausalLM.__init__` builds
  `self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)` and
  aliases `self.lm_head.weight = self.model.embed_tokens.weight` when
  `config.tie_word_embeddings` is `True` (`load_model` preserves this tie whenever
  unquantized and `engine.embedding == engine.lm_head`).
- Last-token slicing (`llm_inference_workshop/models/_decoder.py`): `forward` slices
  `hidden[:, -logits_to_keep:]`; `forward_padded` indexes `hidden[rows,
  last].unsqueeze(1)`; `forward_packed` extracts
  `output.last_hidden_state[0].index_select(0, indices).unsqueeze(1)` (or
  `[0].unsqueeze(1)` on `all_ones` decode). `compute_logits` transfers `hidden` to
  `devices[0]` when `pipeline_devices` is set
  (`llm_inference_workshop/engine/parallelism/pipeline.py` places `lm_head` on
  `devices[0]`).
- CUDA graph scope (`llm_inference_workshop/engine/decoding/cuda_graph.py`): Under
  `graph_scope="decoder"`, `DecodeGraph.forward()` stops at `last_hidden_state[0]` and
  `select_tokens` runs `compute_logits` + `argmax` eagerly. Under `graph_scope="greedy"`,
  `DecodeGraph.forward_greedy()` captures `compute_logits(hidden).argmax(-1)` inside the
  CUDA graph.
- INT8 & MLX (`llm_inference_workshop/engine/compression/weights.py`,
  `llm_inference_workshop/engine/mlx_backend.py`): `Int8Linear.forward` splits `self.rows`
  into slices of up to 65,536 output rows, which bounds the temporary buffer for large vocabularies. `MLXCausalLM.compute_logits` uses `self.embed_tokens` directly when `self.lm_head
  is None` (`tie_word_embeddings=True`) and computes `hidden @ weight.T` on `last_hidden`.

## Try It in the Workshop

1. Start the Playground with `configs/qwen3-graph-optimized.xml` (or `configs/qwen3.xml` /
   `configs/qwen3-mps.xml` / `configs/qwen3-mlx.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3-graph-optimized.xml
   ```
2. In **Token selection & streaming**, verify **LM head** is set to **Dense logits**. On
   CUDA with **FlashAttention + CUDA graphs**, also switch **CUDA graph scope** between
   **Decoder forward** (`decoder`) and **Decoder + LM head + greedy selection** (`greedy`),
   run twice per mode, and compare **TPOT** in **Compare runs**.
3. Test via XML/CLI or compare **Dense logits** (`baseline`) against **Vocabulary
   parallel** across two ranks using `torchrun` + `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <lm_head>dense</lm_head>
       <embedding>dense</embedding>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3-graph-optimized.xml --graph-scope greedy --prompt "The capital of France is"
   ```
   ```bash
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer lm_head --prompt "The capital of France is" \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Inspect `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: on `Qwen/Qwen3-0.6B`, `dense`
   avoids an `AllGather` over `151,936` logits per generated token.

## Constraints and Trade-offs

- **Default & backend rules**: `EngineConfig.lm_head` defaults to `"dense"`
  (`llm_inference_workshop/config.py`). `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) enforces `options.lm_head == "dense"`,
  and `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) requires
  `"dense"` on single-rank launches, `flash-graph` (including `graph_scope="greedy"`),
  `pipeline`, `context`, `expert`, and `weight_quantization="int8"`.
- **Automatic TP override**: Choosing `parallelism="tensor"` triggers
  `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) and
  `syncTensor()` (`llm_inference_workshop/web/static/app.js`), locking **LM head** to
  **Vocabulary parallel**.
- **Trade-offs**: Dense LM head keeps logit computation collective-free and shares
  `embed_tokens` memory on one GPU. For small hidden sizes paired with huge vocabularies at
  `B = 1`, streaming the full `[V, H]` matrix dominates decode memory bandwidth.
- **References**: Press & Wolf, *Using the Output Embedding to Improve Language Models*
  (EACL 2017); Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* (arXiv:1909.08053); PyTorch CUDA Graphs documentation.
