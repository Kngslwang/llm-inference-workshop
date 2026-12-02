# UniLLM roadmap

## Single-GPU baseline

- [x] Implement local Qwen3 and Llama 3 model classes, standard causal attention,
  and cached prefill and decode.
- [x] Compare logits against Transformers on small CPU checkpoints and verify
  cached decoding and custom attention kernel dispatch.
- [x] Own the model runtime and dense KV cache in UniLLM, and load SafeTensors
  checkpoints directly.
- [ ] Validate the full Qwen3-0.6B checkpoint on CUDA with and without caching.
- [x] Add an engine runner that wires `EngineConfig` to implemented backends
  and rejects unsupported combinations.
- [x] Add single-prompt greedy generation with EOS stopping and an XML-driven CLI.
- [ ] Add sampling and connect the generation loop to `chat.py`.
- [x] Time separate and packed QKV and other layer variants in `bench.py`.
- [ ] Measure peak GPU memory and benchmark scheduler-managed workloads.

## Batching, cache, and attention

- [x] Implement static batching, then continuous batching with request
  admission and completion between decode steps.
- [x] Add a paged KV cache manager with block allocation, block tables, and
  reclamation when requests finish.
- [x] Add FlashAttention and blockwise paged attention backends.
- [x] Add hash-based automatic prefix caching (APC), then radix-tree reuse
  and cache-aware scheduling.
- [ ] Benchmark scheduler throughput, prefix hit rate, and paged attention.

## Decode acceleration, compression, and parallelism

- [ ] Build a speculative decoding loop with candidate verification and KV
  cache rollback. Add EAGLE, Medusa, DFlash, and tree speculation incrementally.
- [x] Add independent INT8 weight and KV cache quantization.
- [ ] Measure quantization effects on output quality, throughput, and GPU memory.
- [x] Add layer-level tensor parallelism for embedding, QKV, output projection,
  SwiGLU, and LM head.
- [x] Add pipeline placement, context-sharded KV, and expert sharding for Qwen3 MoE.
- [ ] Overlap pipeline microbatches and optimize expert dispatch.
