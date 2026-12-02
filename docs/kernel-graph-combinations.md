# Q/K fusion and CUDA graph scope

Start with the [optimized preset](../configs/qwen3-graph-optimized.xml).
These two controls let you vary what happens inside a decode step while
holding the remaining layer, cache, and scheduler choices fixed.

## Choices and compatibility

| UI control | XML field | Value | Effect |
| --- | --- | --- | --- |
| RoPE | `rope` | `standard` | Calculate sine and cosine on demand and rotate Q/K with eager operations. |
| RoPE | `rope` | `cached` | Look up sine and cosine and rotate Q/K with eager operations. |
| RoPE | `rope` | `cached-fused` | Look up sine and cosine and compile the Q/K rotations. RMSNorm runs separately. |
| RoPE | `rope` | `cached-qk-fused` | Look up sine and cosine and compile Q/K RMSNorm and rotation together. Requires a model with Q/K RMSNorm, such as Qwen3. |
| CUDA graph scope | `graph_scope` | `decoder` | Replay the decoder forward. Compute logits and select the next token after replay. This is the default. |
| CUDA graph scope | `graph_scope` | `greedy` | Capture the decoder forward, LM head, and greedy `argmax` together. |

Every RoPE choice supported by the model can be combined with either CUDA
graph scope under `attention=flash-graph`. With `standard`, `flash`, or
`paged` attention, the graph scope control is unavailable and the eager
attention path uses the selected RoPE implementation. The compiled routes
run on CUDA. CPU execution uses the eager operations. With
`cached-qk-fused`, `rms_norm` still selects the standalone normalization
implementation elsewhere in the model. [Layer configuration](../unillm/layers/variants.py#L61)
· [Engine compatibility](configuration.md#engine-components)
· [Other layer selections](module-selections.md)

## Use in the playground and CLI

```bash
python -m unillm.web --config configs/qwen3-graph-optimized.xml \
  --rope cached-qk-fused --graph-scope greedy
```

Change **RoPE** and **CUDA graph scope** independently in the playground
to compare runs. Select **FlashAttention + CUDA graphs** to enable the
scope control.

```bash
python -m unillm.cli --config configs/qwen3-graph-optimized.xml \
  --rope cached-qk-fused --graph-scope greedy \
  --prompt "The capital of France is" --out -
```

To save a custom configuration, set `<rope>cached-qk-fused</rope>` and
`<graph_scope>greedy</graph_scope>` in the XML. The command-line flags
override the XML values.

## Compare the four combinations

The sweep used Qwen3-0.6B in BF16 on one RTX 6000 Ada with PyTorch 2.8
and FlashAttention 2.8.3. Each case ran five warmup and 50 timed batches
of two prompts, with 32 generated tokens per prompt. The baseline repeat
ran last.

| Case | RoPE | Graph scope | TTFT P50 | TPOT P50 | Batch latency P99 | Output tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Current optimized preset | `cached-fused` | `decoder` | 15.78 ms | 2.17 ms | 85.77 ms | 764.21 |
| Joint Q/K RMSNorm + RoPE | `cached-qk-fused` | `decoder` | 14.15 ms | 2.11 ms | 81.00 ms | 798.82 |
| Capture LM head + greedy selection | `cached-fused` | `greedy` | 15.70 ms | 2.17 ms | 86.08 ms | 765.74 |
| Both | `cached-qk-fused` | `greedy` | 14.22 ms | 2.10 ms | 82.12 ms | 799.95 |
| Baseline repeat | `cached-fused` | `decoder` | 15.78 ms | 2.18 ms | 85.16 ms | 762.88 |

Joint Q/K RMSNorm and RoPE increased output throughput by about 4.5%.
Expanding graph capture alone had little effect on this workload. Batch
P99 is exploratory with 50 timed batches.

Changing graph scope preserved generated token IDs for both RoPE choices
in single-request, two-request, and reversed-batch checks. Joint Q/K
fusion changes BF16 rounding relative to the separately compiled stages.
With identical input and continuation tokens, the fused and separate
variants agreed on 62 of 64 next-token choices, with a mean absolute
logit difference of 0.037. The existing optimized preset keeps
`cached-fused` and `decoder`. Select the new options to try them.

```bash
python bench.py --compare-serving --launch-defaults --backends unillm \
  --config configs/qwen3-graph-optimized.xml \
  --selection 'qk-rope:rope=cached-qk-fused' \
  --selection 'greedy-graph:graph_scope=greedy' \
  --selection 'both:rope=cached-qk-fused,graph_scope=greedy' \
  --selection 'baseline-repeat:graph_scope=decoder' \
  --prompt "The capital of France is" \
  --extra-prompt "A traveler comparing several capitals in Western Europe begins her itinerary in the capital of Spain, which is" \
  --output-tokens 32 --warmup 5 --runs 50 --detailed
```

Graphs are captured for each active batch shape. Warmup matters with both
scopes because compilation and capture can affect the first request.
