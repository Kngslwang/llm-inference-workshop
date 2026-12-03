"""Reciprocal decode ablation using Nano-vLLM modules and LLM Inference Workshop references.

The Nano-side QKV shim follows Nano-vLLM's Qwen3Attention.forward. The
upstream layers used in the reverse experiment are imported directly.
See NOTICE.md for the pinned sources and MIT notice.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention.flash import flash_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.layers.transformer import RotaryEmbedding, _rms_norm, apply_rotary


PROMPTS = (
    "The capital of France is",
    "A traveler comparing several capitals in Western Europe begins her itinerary in the capital of Spain, which is",
)


def linear_slice(linear, start, width):
    weight = linear.weight.narrow(0, start, width)
    bias = None if linear.bias is None else linear.bias.narrow(0, start, width)
    return lambda x: F.linear(x, weight, bias)


def separate_qkv(attention):
    q = linear_slice(attention.qkv_proj, 0, attention.q_size)
    k = linear_slice(attention.qkv_proj, attention.q_size, attention.kv_size)
    v = linear_slice(attention.qkv_proj, attention.q_size + attention.kv_size, attention.kv_size)
    # Nano-vLLM's attention caller unpacks a single tensor. Substitute that caller too
    # so the three GEMMs do not incur an extra concatenation in this case.
    def forward(positions, hidden):
        query = attention.q_norm(q(hidden).view(-1, attention.num_heads, attention.head_dim))
        key = attention.k_norm(k(hidden).view(-1, attention.num_kv_heads, attention.head_dim))
        value = v(hidden).view_as(key)
        query, key = attention.rotary_emb(positions, query, key)
        return attention.o_proj(attention.attn(query, key, value).flatten(1, -1))

    return forward


def separate_swiglu(mlp):
    width = mlp.down_proj.weight.size(1)
    gate = linear_slice(mlp.gate_up_proj, 0, width)
    up = linear_slice(mlp.gate_up_proj, width, width)
    return lambda hidden: mlp.down_proj(F.silu(gate(hidden)) * up(hidden))


def install_reference_layers(stack, model, config, changes):
    def substitute(module, fn):
        stack.enter_context(patch.object(module, "forward", fn))

    def eager_norm(norm):
        return lambda hidden: _rms_norm(hidden, norm.weight, norm.eps)

    def separate_residual(norm):
        normalize = eager_norm(norm) if "eager_residual_norm" in changes else norm.rms_forward

        def forward(hidden, residual=None):
            if residual is None:
                return normalize(hidden)
            residual = hidden + residual
            return normalize(residual), residual
        return forward

    body = model.model
    if "embedding" in changes:
        substitute(body.embed_tokens, lambda ids: F.embedding(ids, body.embed_tokens.weight))
    if "lm_head" in changes:
        substitute(model.lm_head, lambda hidden: F.linear(hidden, model.lm_head.weight))
    if "residual" in changes:
        substitute(body.norm, separate_residual(body.norm))
    if "rope" in changes:
        rotary_reference = RotaryEmbedding(config)
        original_forward = body.forward
        angles = None

        def forward_body(input_ids, positions):
            nonlocal angles
            angles = rotary_reference(body.embed_tokens.weight, positions.unsqueeze(0))
            return original_forward(input_ids, positions)

        def forward_rope(positions, query, key):
            def apply(tensor):
                rotated = apply_rotary(tensor.transpose(0, 1).unsqueeze(0), angles)
                return rotated[0].transpose(0, 1).contiguous()
            return apply(query), apply(key)

        substitute(body, forward_body)
        # The pinned Nano-vLLM model shares a single RoPE module across layers.
        substitute(body.layers[0].self_attn.rotary_emb, forward_rope)
    for layer in body.layers:
        attention = layer.self_attn
        if "qkv" in changes:
            substitute(attention, separate_qkv(attention))
        if "qk_norm" in changes:
            substitute(attention.q_norm, eager_norm(attention.q_norm))
            substitute(attention.k_norm, eager_norm(attention.k_norm))
        if "row_linear" in changes:
            output = attention.o_proj
            down = layer.mlp.down_proj
            substitute(output, linear_slice(output, 0, output.weight.size(0)))
            substitute(down, linear_slice(down, 0, down.weight.size(0)))
        if "residual" in changes:
            substitute(layer.input_layernorm, separate_residual(layer.input_layernorm))
            substitute(layer.post_attention_layernorm, separate_residual(layer.post_attention_layernorm))
        if "swiglu" in changes:
            substitute(layer.mlp, separate_swiglu(layer.mlp))


def reference_attention(module, mode, block_ids, lengths):
    from flash_attn import flash_attn_with_kvcache
    from nanovllm.layers.attention import store_kvcache
    from nanovllm.utils.context import get_context

    key_cache, value_cache = module.k_cache, module.v_cache
    append = mode in {"append_flash", "append_standard"}
    dense = mode == "dense_preallocated"
    if append or dense:
        prefixes = [
            tuple(cache[block, :length - 1].transpose(0, 1).unsqueeze(0).contiguous()
                  for cache in (key_cache, value_cache))
            for block, length in zip(block_ids, lengths)
        ]
    if append:
        history = [ContiguousKVCache() for _ in lengths]
    if dense:
        buffers = [
            tuple(torch.cat((prefix, torch.zeros_like(prefix[..., :1, :])), dim=-2) for prefix in pair)
            for pair in prefixes
        ]
    kernel = standard_attention if mode == "append_standard" else flash_attention

    def forward(query, key, value):
        context = get_context()
        if not (append or dense):
            store_kvcache(key, value, key_cache, value_cache, context.slot_mapping)
        rows = []
        for index, (block, length) in enumerate(zip(block_ids, lengths)):
            row = slice(index, index + 1)
            if mode == "serial_paged":
                output = flash_attn_with_kvcache(
                    query[row].unsqueeze(1), key_cache, value_cache,
                    cache_seqlens=context.context_lens[row], block_table=context.block_tables[row],
                    softmax_scale=module.scale, causal=True,
                )
            else:
                q = query[row].unsqueeze(0).transpose(1, 2)
                if append:
                    cache = history[index]
                    cache._layers[0] = prefixes[index]
                    k, v = (tensor[row].unsqueeze(0).transpose(1, 2) for tensor in (key, value))
                elif dense:
                    cache = None
                    k, v = buffers[index]
                    k[..., -1:, :].copy_(key[row].unsqueeze(0).transpose(1, 2))
                    v[..., -1:, :].copy_(value[row].unsqueeze(0).transpose(1, 2))
                else:
                    cache = None
                    k, v = (tensor[block, :length].transpose(0, 1).unsqueeze(0)
                            for tensor in (key_cache, value_cache))
                output = kernel(q, k, v, layer_idx=0, cache=cache, cache_position=None,
                                attention_mask=None, scale=module.scale, metadata=None).transpose(1, 2)
            rows.append(output)
        return torch.cat(rows, dim=0)

    return forward


def synchronized_median(forward, warmup, runs):
    for _ in range(warmup):
        forward()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(runs):
        start = perf_counter()
        forward()
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed)


@torch.inference_mode()
def measure(engine, warmup, runs):
    from nanovllm.engine.sequence import Sequence
    from nanovllm.utils.context import reset_context

    runner = engine.model_runner
    if runner.world_size != 1:
        raise ValueError("the ablation requires a single GPU")
    sequences = [Sequence(engine.tokenizer.encode(prompt, add_special_tokens=False)) for prompt in PROMPTS]
    block_ids = tuple(range(len(sequences)))
    for seq, block in zip(sequences, block_ids):
        seq.block_table = [block]
        seq.num_scheduled_tokens = len(seq)
        if len(seq) + 1 > runner.block_size:
            raise ValueError("the fixed decode workload must fit one page per request")
    ids, positions = runner.prepare_prefill(sequences)
    first_tokens = runner.run_model(ids, positions, True).argmax(dim=-1).tolist()
    for seq, token in zip(sequences, first_tokens):
        seq.append_token(token)
    reset_context()
    ids, positions = runner.prepare_decode(sequences)
    lengths = tuple(map(len, sequences))
    layers = {
        "embedding": "Dense token embedding",
        "qkv": "Separate Q, K and V GEMMs",
        "qk_norm": "Eager Q/K RMSNorm",
        "rope": "LLM Inference Workshop on-demand RoPE",
        "row_linear": "Dense output and MLP down projections",
        "residual": "Separate add + compiled RMSNorm",
        "swiglu": "Separate MLP gate/up + eager SwiGLU",
        "lm_head": "Dense LM head",
    }
    layer_changes = tuple(layers)
    cases = [
        ("Nano-vLLM / CUDA graph", (), None, False),
        ("Nano-vLLM / eager dispatch", (), None, True),
        *[(label, (change,), None, True) for change, label in layers.items()],
        ("Residual add + eager RMSNorm", ("residual", "eager_residual_norm"), None, True),
        ("Attention / serial paged FlashAttention", (), "serial_paged", True),
        ("Attention / serial SDPA, paged KV views", (), "serial_preallocated", True),
        ("Attention / serial SDPA, dense in-place KV", (), "dense_preallocated", True),
        ("Attention / serial SDPA, append KV", (), "append_flash", True),
        ("Attention / serial standard, append KV", (), "append_standard", True),
        ("Reference layers + standard attention", (*layer_changes, "eager_residual_norm"), "append_standard", True),
    ]
    print(f"One fixed decode step, context lengths {lengths}, decode IDs {first_tokens}, "
          f"{warmup} warmups + {runs} runs per case")
    print(f"{'Variant':<45} {'Median ms':>10} {'Control ms':>10} {'Δ ms':>8} {'Top-1':>7} {'Mean |Δ logit|':>15}",
          flush=True)
    baseline = None
    runner.enforce_eager = True

    def run_step():
        return runner.run_model(ids, positions, False)

    for label, changes, attention_mode, eager in cases:
        with ExitStack() as stack:
            stack.enter_context(patch.object(runner, "enforce_eager", eager))
            install_reference_layers(stack, runner.model, runner.config.hf_config, changes)
            if attention_mode:
                for layer in runner.model.model.layers:
                    attention = layer.self_attn.attn
                    stack.enter_context(patch.object(
                        attention, "forward", reference_attention(attention, attention_mode, block_ids, lengths),
                    ))
            output = run_step()
            if baseline is None:
                baseline = output.clone()
            agreement = (output.argmax(-1) == baseline.argmax(-1)).sum().item()
            error = (output.float() - baseline.float()).abs().mean().item()
            time_ms = synchronized_median(run_step, warmup, runs)
        control = time_ms if eager and not (changes or attention_mode) else synchronized_median(run_step, warmup, runs)
        print(f"{label:<45} {time_ms:10.2f} {control:10.2f} {time_ms - control:+8.2f} "
              f"{f'{agreement}/{len(lengths)}':>7} {error:15.4f}", flush=True)
    reset_context()


def install_nano_layers(stack, model, changes):
    from nanovllm.layers.activation import SiluAndMul
    from nanovllm.layers.layernorm import RMSNorm as NanoRMSNorm
    from nanovllm.layers.rotary_embedding import RotaryEmbedding as NanoRotaryEmbedding

    def transplant_norm(norm):
        with torch.device("meta"):
            native = NanoRMSNorm(norm.weight.numel(), norm.eps)
        native.weight = norm.weight
        stack.enter_context(patch.object(norm, "forward", native.forward))
        stack.enter_context(patch.object(norm, "add_and_normalize", native.forward))

    def transplant_mlp(mlp):
        merged = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
        activation = SiluAndMul()
        stack.enter_context(patch.object(
            mlp, "forward", lambda hidden: mlp.down_proj(activation(F.linear(hidden, merged))),
        ))

    def transplant_rope(attention, rotary):
        def forward(hidden, positions, *, attention_kernel, **kwargs):
            q, k, v = (attention._split_heads(tensor) for tensor in attention.qkv_proj(hidden))
            q, k = attention.q_norm(q), attention.k_norm(k)
            batch, _, width, head_dim = q.shape
            q, k = rotary(positions.reshape(-1),
                          q.transpose(1, 2).reshape(batch * width, -1, head_dim),
                          k.transpose(1, 2).reshape(batch * width, -1, head_dim))
            q = q.reshape(batch, width, -1, head_dim).transpose(1, 2)
            k = k.reshape(batch, width, -1, head_dim).transpose(1, 2)
            output = attention_kernel(q, k, v, layer_idx=attention.layer_idx, scale=attention.scale, **kwargs)
            return attention.o_proj(output.transpose(1, 2).flatten(-2))
        stack.enter_context(patch.object(attention, "forward", forward))

    body = model.model
    if "rope" in changes:
        config = body.config
        rotary = NanoRotaryEmbedding(config.head_dim, config.head_dim,
                                    config.max_position_embeddings, config.rope_theta)
        rotary.to(body.embed_tokens.weight.device)
        stack.enter_context(patch.object(body.rotary_emb, "forward", lambda hidden, positions: positions))
    if "residual" in changes:
        stack.enter_context(patch.object(body, "fuse_residual_norm", True))
        transplant_norm(body.norm)
    for layer in body.layers:
        if "qk_norm" in changes:
            transplant_norm(layer.self_attn.q_norm)
            transplant_norm(layer.self_attn.k_norm)
        if "residual" in changes:
            transplant_norm(layer.input_layernorm)
            transplant_norm(layer.post_attention_layernorm)
        if "rope" in changes:
            transplant_rope(layer.self_attn, rotary)
        if "swiglu" in changes:
            transplant_mlp(layer.mlp)


@torch.inference_mode()
def measure_workshop(checkpoint, warmup, runs):
    from llm_inference_workshop.engine.runner import InferenceEngine

    options = EngineConfig(model_id=str(checkpoint))
    changes = {
        "qk_norm": "Nano-vLLM Q/K RMSNorm",
        "residual": "Nano-vLLM fused residual RMSNorm",
        "rope": "Nano-vLLM cached and compiled RoPE",
        "swiglu": "Nano-vLLM packed SwiGLU",
    }
    with InferenceEngine.from_pretrained(options, device="cuda") as engine:
        model = engine.model
        tokens = tuple(engine.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
                       .input_ids[0].to(engine.device) for prompt in PROMPTS)
        caches = tuple(ContiguousKVCache() for _ in tokens)
        prefill = model.forward_padded(tokens, past_key_values=caches, attention_kernel=flash_attention)
        step_tokens = prefill.logits[:, 0].argmax(-1).split(1)
        histories = tuple(cache._layers.copy() for cache in caches)

        def trial(forward, kernel):
            for cache, history in zip(caches, histories):
                cache._layers = history.copy()
            start = perf_counter()
            output = forward(step_tokens, past_key_values=caches, attention_kernel=kernel)
            torch.cuda.synchronize()
            return output.logits[:, 0], (perf_counter() - start) * 1000

        baseline, _ = trial(model.forward_padded, flash_attention)
        print(f"LLM Inference Workshop, context lengths {tuple(t.numel() + 1 for t in tokens)}, "
              f"decode IDs {[token.item() for token in step_tokens]}, "
              f"{warmup} warmups + {runs} runs per case")
        print(f"{'Variant':<45} {'Median ms':>10} {'Control ms':>10} {'Δ ms':>8} {'Top-1':>7} {'Mean |Δ logit|':>15}",
              flush=True)
        cases = [
            ("LLM Inference Workshop / standard attention", (), standard_attention, model.forward_padded),
            ("LLM Inference Workshop / FlashAttention", (), flash_attention, model.forward_padded),
            ("LLM Inference Workshop / packed inputs + FlashAttention", (), flash_attention, model.forward_packed),
            *[(label, (change,), flash_attention, model.forward_padded) for change, label in changes.items()],
            ("All four Nano-vLLM layer transplants", tuple(changes), flash_attention, model.forward_padded),
        ]
        def timed(forward, kernel):
            for _ in range(warmup):
                trial(forward, kernel)
            return median(trial(forward, kernel)[1] for _ in range(runs))

        for label, selected, kernel, forward in cases:
            with ExitStack() as stack:
                install_nano_layers(stack, model, selected)
                output, _ = trial(forward, kernel)
                agreement = (output.argmax(-1) == baseline.argmax(-1)).sum().item()
                error = (output.float() - baseline.float()).abs().mean().item()
                time_ms = timed(forward, kernel)
            control = time_ms if label == "LLM Inference Workshop / FlashAttention" else timed(model.forward_padded, flash_attention)
            print(f"{label:<45} {time_ms:10.2f} {control:10.2f} {time_ms - control:+8.2f} "
                  f"{f'{agreement}/{len(tokens)}':>7} {error:15.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Qwen3-0.6B checkpoint and tokenizer directory")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--on-workshop", action="store_true", help="Transplant original Nano-vLLM layers onto LLM Inference Workshop")
    args = parser.parse_args()
    if args.warmup < 1 or args.runs < 1 or not args.model.is_dir():
        parser.error("use a local checkpoint directory and positive warmup and run counts")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; Nano-vLLM and FlashAttention 2 require CUDA.")

    checkpoint = args.model.resolve()
    if args.on_workshop:
        measure_workshop(checkpoint, args.warmup, args.runs)
    else:
        from nanovllm import LLM

        measure(LLM(str(checkpoint)), args.warmup, args.runs)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(f"bench_nano_modules.py: {error}")
