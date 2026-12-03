# Dense Embedding

## Overview

Dense embedding keeps the full `[V, H]` token embedding matrix replicated on a single
device (or on GPU 0 under pipeline placement) and maps discrete token IDs to hidden
vectors via direct row indexing. It is the default `embedding` policy (`"dense"`) in
`EngineConfig`, incurring zero distributed collectives and preserving weight sharing with a
dense LM head.

Unlike dense transformer linear layers, embedding lookup executes zero GEMMs—it simply
gathers `N_tok` rows (`N_tok = B * T` or `T_total`) from memory, so replicating or keeping
it dense avoids cross-rank synchronization while fitting cleanly when `tie_word_embeddings`
is enabled.

## How It Works

Given int64 token IDs `input_ids` (`[B, T]` in dense layout or `[1, T_total]` in packed
layout), `embed_tokens` indexes rows directly out of `W_embed`:

```text
input_ids [B, T] (int64) ──► row gather W_embed[input_ids] ──► hidden [B, T, H]
                                    ▲
                      W_embed [V, H] (BF16: [151936, 1024] = 296.75 MiB on Qwen3-0.6B)
                      ▲                                  │
                      └── shared via tie_word_embeddings ┘ (with dense lm_head.weight)
```

When `weight_quantization="int8"` is enabled, `Int8Embedding` stores `W_embed` as INT8
values plus per-row FP32 scales and dequantizes only the `N_tok` indexed rows
(`rows.values[input_ids]`, `rows.scales[input_ids]`) instead of materializing the full
`[V, H]` matrix.

| Property | Dense Embedding (Unquantized) | Dense Embedding (`int8`) |
| --- | --- | --- |
| Weight shape (`Qwen/Qwen3-0.6B`) | `[151936, 1024]` (`BF16`) | `[151936, 1024]` (`INT8`) + `[151936, 1]` scales |
| Table VRAM footprint | `296.75 MiB` (shared if tied) | `~148.96 MiB` (shared via `WeightRows`) |
| Compute per step | `0` GEMMs (`O(N_tok * H)` gather) | `0` GEMMs (dequant only indexed `N_tok` rows) |
| Communication collectives | `0` | `0` |
| Pipeline placement device | `devices[0]` (co-located with `lm_head`) | `devices[0]` (via `place_pipeline`) |

## Implementation in This Codebase

- Module & weight tying (`llm_inference_workshop/models/_decoder.py`):
  `DecoderModel.__init__` creates `self.embed_tokens = nn.Embedding(config.vocab_size,
  config.hidden_size, padding_idx=config.pad_token_id)` (zeroing `padding_idx` in
  `_init_weights`) and calls it inside `DecoderModel.forward`. In
  `DecoderForCausalLM.__init__`, `config.tie_word_embeddings` ties `self.lm_head.weight =
  self.model.embed_tokens.weight`.
- Loader re-tying (`llm_inference_workshop/engine/decoding/greedy.py`): `load_model`
  re-enforces `model.lm_head.weight = model.model.embed_tokens.weight` whenever weights are
  unquantized, `config.tie_word_embeddings` is `True`, and `engine.embedding ==
  engine.lm_head`.
- INT8 embedding (`llm_inference_workshop/engine/compression/weights.py`): `quantize_model`
  deduplicates shared weights by `id(module.weight)` into a single `WeightRows` buffer so
  tied `embed_tokens` and `lm_head` share one INT8 table, wrapping `embed_tokens` in
  `Int8Embedding`.
- Pipeline & Apple MLX (`llm_inference_workshop/engine/parallelism/pipeline.py`,
  `llm_inference_workshop/engine/mlx_backend.py`): `place_pipeline` keeps `embed_tokens`
  and `lm_head` on `devices[0]`. In Apple MLX, `MLXCausalLM.embed` performs
  `self.embed_tokens[input_ids]` on the unified `[vocab_size, hidden_size]` array.
- Presets (`configs/qwen3.xml`, `configs/qwen3-cpu.xml`, `configs/qwen3-mps.xml`,
  `configs/qwen3-mlx.xml`): All single-device XML presets set `<embedding>dense</embedding>`.

## Try It in the Workshop

1. Start the Playground with any single-device preset (`configs/qwen3.xml`,
   `configs/qwen3-mps.xml`, `configs/qwen3-mlx.xml`, or `configs/qwen3-cpu.xml`):
   ```bash
   python -m llm_inference_workshop.web --config configs/qwen3.xml
   ```
2. Under **Model execution**, click **Token embedding** and verify **Dense embedding** is
   selected (keep **LM head** at **Dense logits** to preserve `tie_word_embeddings`). Run
   your prompt twice and check warm **TTFT**, **TPOT**, **Output throughput** (`tok/s`),
   and **Peak memory** (`MiB`).
3. Run via CLI (`llm-inference-workshop`) or compare **Dense embedding** (`baseline`) against
   **Vocabulary parallel** on two ranks using `torchrun` + `bench.py`:
   ```xml
   <llm-inference-workshop>
       <model_id>Qwen/Qwen3-0.6B</model_id>
       <device>cuda</device>
       <embedding>dense</embedding>
       <lm_head>dense</lm_head>
       <max_new_tokens>32</max_new_tokens>
   </llm-inference-workshop>
   ```
   ```bash
   llm-inference-workshop --config configs/qwen3.xml --prompt "The capital of France is"
   ```
   ```bash
   torchrun --nproc_per_node=2 bench.py --config configs/qwen3.xml \
     --ablate-layer embedding --prompt "The capital of France is" \
     --output-tokens 32 --warmup 2 --runs 5
   ```
   Compare `TTFT (ms)`, `TPOT (ms)`, and `Output tok/s`: `dense` avoids the per-step
   `AllReduce`, maintaining slightly lower `TPOT` when the table fits on one GPU.

## Constraints and Trade-offs

- **Default & backend rules**: `EngineConfig.embedding` defaults to `"dense"`
  (`llm_inference_workshop/config.py`). `validate_mlx_options`
  (`llm_inference_workshop/engine/mlx_backend.py`) enforces `options.embedding == "dense"`,
  and `InferenceEngine.validate` (`llm_inference_workshop/engine/runner.py`) requires
  `"dense"` on single-rank launches, `flash-graph`, `pipeline`, `context`, `expert`, and
  `weight_quantization="int8"`.
- **Automatic TP override**: Choosing `parallelism="tensor"` triggers
  `InferenceEngine.effective_options` (`llm_inference_workshop/engine/runner.py`) and
  `syncTensor()` (`llm_inference_workshop/web/static/app.js`), locking **Token embedding**
  to **Vocabulary parallel**.
- **Trade-offs**: Dense embedding incurs zero collective overhead and preserves tied
  `devices[0]` placement in pipeline mode. Its drawback is holding the full `[V, H]` table
  unsharded, which becomes costly only on very large vocabularies or strict per-GPU tensor
  parallel memory budgets.
- **References**: Press & Wolf, *Using the Output Embedding to Improve Language Models*
  (EACL 2017); Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* (arXiv:1909.08053); PyTorch `torch.nn.Embedding`
  documentation.
