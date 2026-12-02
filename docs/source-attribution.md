# Source attribution and code comparison

This audit examined the 52 tracked Python files at UniLLM commit
`eb7a7d1`, the playground JavaScript, HTML and CSS, and selected earlier
revisions of the decoder, layers, and graph runner. The findings describe
the sources checked and how they relate to UniLLM's implementation.

## Code adaptations and short matches

| UniLLM code | Finding | Public source |
| --- | --- | --- |
| [Fixed Nano-vLLM cache adapter](../unillm/nano_server.py#L15) | Adapts the Nano-vLLM allocation formula. UniLLM solves the same formula for a memory fraction that yields a requested block count, calls the upstream allocator, and checks the resulting count. | [Nano-vLLM allocation](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L103) |
| [Nano-vLLM QKV ablation shim](../bench_nano_modules.py#L37) | Follows upstream Qwen3 attention's Q/K normalization, rotation, attention, and output projection sequence. The shim substitutes three linear projections backed by slices of the upstream packed weight. | [Nano-vLLM Qwen3 attention](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L72) |
| [Reverse layer ablation](../bench_nano_modules.py#L271) | Imports and runs upstream RMSNorm, rotary embedding, and SiLU multiplication in the ablation. The local code adapts weights and tensor layouts at the boundary. | [Nano-vLLM layer sources](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers) |
| [Chat template call](../unillm/utils/tokenizer.py#L29) | The one-message template call shares a 24-token sequence with Nano-vLLM's example. Both use the Transformers chat-template API with a user role and a generation prompt. | [Nano-vLLM example](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/example.py#L17) · [Transformers chat templating](https://huggingface.co/docs/transformers/v4.51.3/chat_templating) |
| [Decoder initialization](../unillm/models/_decoder.py#L58) | Exact token runs occur in ordinary PyTorch initialization, constructor setup, embedding declarations, and model API accessors across Transformers and other runtimes. The reviewed matches were short fragments shared across unrelated model files. | [Transformers Qwen3 model](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py#L324) · [Transformers VAN weight initialization](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/deprecated/van/modeling_van.py#L370) |

The Nano-vLLM copyright and MIT license text accompany the identified
adaptations in [NOTICE.md](../NOTICE.md). The repository had no
project-wide license file at the audited commit. The [project license](../LICENSE)
now records the MIT terms for UniLLM.

## Architecture, algorithms, and APIs

| UniLLM component | Reference and relationship |
| --- | --- |
| [Local Qwen3 decoder](../unillm/models/qwen3.py) and [Llama decoder](../unillm/models/llama3.py) | The local classes use the published model architecture and checkpoint field names. The earliest UniLLM decoder imported Transformers' model base class and `DynamicCache`. The current runtime owns those pieces locally. [Qwen3 report](https://arxiv.org/abs/2505.09388) · [Transformers Qwen3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) · [Transformers Llama](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py) |
| [Llama 3.1 RoPE scaling](../unillm/layers/transformer.py#L66) | The clamped interpolation expresses the same frequency scaling as the Transformers reference using different tensor operations. The original code called the Transformers RoPE helper. [RoFormer](https://arxiv.org/abs/2104.09864) · [Transformers scaling formula](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py#L385) |
| [Packed SwiGLU](../unillm/layers/variants.py#L14) and [tensor-parallel layers](../unillm/layers/parallel.py) | Nano-vLLM provides comparison implementations of compiled SiLU multiplication, packed projections, and parallel layers. UniLLM's layer adapters shard or pack weights from its own checkpoint-loaded layers. [Nano-vLLM activation](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/activation.py) · [Nano-vLLM parallel linear layers](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/linear.py) · [Megatron-LM](https://arxiv.org/abs/1909.08053) |
| [CUDA graph decode](../unillm/engine/decoding/cuda_graph.py#L51) | Uses the graph-per-batch approach examined in Nano-vLLM and the standard PyTorch capture, fixed-buffer update, and replay API. UniLLM batches over contiguous KV rows through the FlashAttention API. [Nano-vLLM graph capture](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L223) · [PyTorch CUDA graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) · [FlashAttention KV-cache API](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1464) |
| [Blockwise attention](../unillm/engine/attention/online.py#L9) and [prefix reuse](../unillm/engine/prefix/reuse.py#L58) | The PyTorch reference uses the online softmax recurrence. Its paged cache, hash lookup, and radix-tree lookup use ideas described by the cited serving systems. [Online softmax](https://arxiv.org/abs/1805.02867) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [vLLM prefix caching](https://docs.vllm.ai/en/v0.10.0/design/automatic_prefix_caching.html) · [SGLang RadixAttention](https://arxiv.org/abs/2312.07104) |

## How the comparison was done

- Compared contiguous Python token sequences across Nano-vLLM `bb823b3`,
  Transformers 4.57.1, vLLM 0.10.2, and SGLang 0.5.5, with additional
  Transformers 4.51.3 model and cache files, PyTorch 2.8 CUDA, NN and
  distributed sources, and FlashAttention 2.8.3's Python interface. Removed
  comments, docstrings, and formatting from the comparison. Flagged
  sequences spanning multiple lines with at least 20 exact tokens.
- Repeated the scan using identifier and literal normalization on related
  source families, then inspected the candidates and compared short
  routines manually. This catches some adaptations below the exact
  threshold. Many normalized candidates were import lists or common
  constructor patterns.
- Reviewed the playground source and compared its JavaScript against public
  streaming implementations. The longest exact runs in the targeted
  comparison were nine lexemes against OpenAI's streaming module and six
  against `eventsource-parser`. The browser reads newline-delimited JSON
  from UniLLM's web server. [OpenAI streaming source](https://github.com/openai/openai-node/blob/main/src/core/streaming.ts) · [eventsource-parser](https://github.com/rexxars/eventsource-parser/blob/main/src/parse.ts)
  The reference playground named during the UI design was unavailable
  during this audit, so its served assets could not be compared.

The review found no long verbatim model, scheduler, cache, or playground
implementation in the sources checked. Token matching can miss heavily
rewritten code, shorter snippets, and sources outside this corpus.
