"""Single-request greedy text generation using the standard attention backend."""

from functools import lru_cache
import os

import torch
from torch.nn import functional as F

from ...config import EngineConfig
from ...layers.variants import configure_layers
from ...models.registry import get_model_spec, resolve_model_class
from ..parallelism.runtime import (
    BackendDevice as BackendDevice,
    MLX_DEVICE as MLX_DEVICE,
    device_name as device_name,
    generation_device as generation_device,
    mlx_is_available as mlx_is_available,
    mps_is_available,
    resolve_device_name as resolve_device_name,
    resolve_target_device as resolve_target_device,
    synchronize_device as synchronize_device,
)


@lru_cache(maxsize=1)
def mps_supports_bfloat16() -> bool:
    if not mps_is_available():
        return False
    try:
        q = torch.ones((1, 1, 2, 4), device="mps", dtype=torch.bfloat16)
        k = torch.ones_like(q)
        v = torch.ones_like(q)
        scores = (q @ k.transpose(-1, -2)).float()
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()
        return bool(scores.isfinite().all().item() and out.float().isfinite().all().item())
    except Exception:
        return False


def preferred_torch_dtype(device: torch.device, config=None):
    if device.type == "cuda":
        return "auto"
    if device.type == "mps":
        override = os.environ.get("UNILLM_MPS_DTYPE", "").strip().lower()
        if override:
            mapping = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            if override not in mapping:
                raise ValueError(f"unsupported UNILLM_MPS_DTYPE: {override}")
            return mapping[override]
        dtype = getattr(config, "torch_dtype", None)
        if dtype == "bfloat16":
            return torch.bfloat16 if mps_supports_bfloat16() else torch.float16
        if dtype == "float16":
            return torch.float16
        if dtype in ("float32", None):
            return torch.float32
        return "auto"
    return torch.float32


def load_model(checkpoint, config, device, engine):
    quant_mode = engine.compression.weight_quantization
    if quant_mode is not None:
        if quant_mode not in ("int8", "int4", "fp8"):
            raise ValueError(f"unsupported weight quantization mode: {quant_mode}")
        parallel_vals = {"tensor_parallel", "vocab_parallel", "row_parallel"}
        sharded = any(
            getattr(engine, field_name) in parallel_vals
            for field_name in ("embedding", "qkv_projection", "output_projection", "mlp", "lm_head")
        )
        if sharded or engine.parallelism in ("tensor", "expert") or engine.mlp != "separate":
            raise ValueError("quantized weights require unsharded layers and a separate gate/up MLP")
        if config.model_type in ("inkling2_loop", "inkling2_loop_text"):
            raise ValueError("Inkling-2-Loop does not support runtime weight quantization")

    spec = get_model_spec(config.model_type)
    if engine.parallelism == "expert" and not spec.supports_expert_parallel:
        raise ValueError("expert parallelism requires a MoE checkpoint, such as Qwen3 MoE")
    if engine.mlp != "separate" and spec.requires_separate_mlp:
        raise ValueError(f"{spec.family} requires the separate MLP selection")
    if engine.residual_norm == "fused" and not spec.supports_fused_residual_norm:
        raise ValueError(f"{spec.family} requires separate residual normalization")
    if engine.attention == "flash-graph":
        has_sliding_window = (
            (getattr(config, "use_sliding_window", False) and getattr(config, "sliding_window", None) is not None)
            or (config.model_type == "mistral" and getattr(config, "sliding_window", None) is not None)
        )
        if not spec.supports_flash_graph:
            raise ValueError(f"{spec.family} does not support flash-graph")
        if (
            has_sliding_window
            or getattr(config, "attn_logit_softcapping", None) is not None
            or getattr(config, "final_logit_softcapping", None) is not None
        ):
            raise ValueError(f"{spec.family} requires a full-attention dense decoder checkpoint for flash-graph")

    model_class = resolve_model_class(config.model_type)
    qkv_projection = engine.qkv_projection
    if not spec.supports_packed_qkv:
        if qkv_projection == "tensor_parallel":
            raise ValueError(f"{spec.family} does not support tensor_parallel QKV projection")
        qkv_projection = "separate"
    elif qkv_projection == "tensor_parallel":
        qkv_projection = "packed"
    model = model_class.from_pretrained(
        checkpoint,
        config=config,
        torch_dtype=preferred_torch_dtype(device, config),
        qkv_projection=qkv_projection,
    )
    configure_layers(model, engine)
    if engine.parallelism == "expert":
        from ...models.qwen3_moe import shard_experts

        shard_experts(model)
    quant_mode = engine.compression.weight_quantization
    if quant_mode is not None:
        from ..compression.weights import quantize_model

        quantize_model(model, mode=quant_mode)
    if engine.parallelism == "pipeline":
        from ..parallelism.pipeline import place_pipeline

        model = place_pipeline(model, device)
    else:
        model = model.to(device)
    if quant_mode is None and config.tie_word_embeddings and engine.embedding == engine.lm_head:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.eval()


def validate_token_budget(input_ids, max_new_tokens, config):
    if input_ids.size(1) == 0:
        raise ValueError("the prompt did not produce any tokens")
    if input_ids.size(1) + max_new_tokens > config.max_position_embeddings:
        raise ValueError("prompt and requested completion exceed the model context length")


def greedy_tokens(model, input_ids, max_new_tokens, stop_ids=(), *, packed=False, attention_kernel=None):
    current = input_ids
    cache = None
    kernel_kwargs = {"attention_kernel": attention_kernel} if attention_kernel is not None else {}
    for _ in range(max_new_tokens):
        if packed:
            result = model.forward_packed(current.unbind(), past_key_values=cache, **kernel_kwargs)
        else:
            result = model(current, past_key_values=cache, use_cache=True, logits_to_keep=1, **kernel_kwargs)
        current = result.logits.argmax(dim=-1)
        token_id = current.item()
        if token_id in stop_ids:
            break
        cache = result.past_key_values
        yield token_id


def greedy_batch(model, sequences, max_new_tokens, *, packed, pad_id, attention_kernel=None):
    """Generate fixed-length batches with left padding or explicit sequence boundaries."""
    cache = None
    kernel_kwargs = {"attention_kernel": attention_kernel} if attention_kernel is not None else {}
    if not packed:
        width = max(tokens.numel() for tokens in sequences)
        current = torch.stack([
            torch.nn.functional.pad(tokens, (width - tokens.numel(), 0), value=pad_id)
            for tokens in sequences
        ])
        lengths = torch.tensor([tokens.numel() for tokens in sequences], device=current.device)
        steps = torch.arange(width, device=current.device)
        mask = steps >= (width - lengths[:, None])
        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
    for _ in range(max_new_tokens):
        if packed:
            result = model.forward_packed(sequences, past_key_values=cache, **kernel_kwargs)
        else:
            result = model(
                current, attention_mask=mask, position_ids=positions,
                past_key_values=cache, use_cache=True, logits_to_keep=1, **kernel_kwargs,
            )
        cache = result.past_key_values
        current = result.logits.argmax(dim=-1)
        # Synchronize token delivery on CUDA, as the single-request generator does.
        yield current.view(-1).tolist()
        if packed:
            sequences = current.unbind()
        else:
            mask = torch.cat((mask, mask.new_ones((mask.size(0), 1))), dim=1)
            positions = positions[:, -1:] + 1


def complete(engine: EngineConfig, prompt: str, max_new_tokens: int, *, device=None) -> str:
    from ..runner import InferenceEngine

    with InferenceEngine.from_pretrained(engine, device=device) as runner:
        return runner.generate([prompt], max_new_tokens)[0]
