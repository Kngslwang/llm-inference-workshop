"""Resolve model checkpoints and copy SafeTensors weights into local modules."""

import json
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open

from ..engine.compression.formats import (
    dequantize_awq_w4,
    dequantize_fp8_tensor,
    dequantize_gptq_w4,
    dequantize_modelopt_mxfp8,
    dequantize_modelopt_nvfp4,
    validate_quantization_config,
)
from ..layers.projection import PackedQKVLinear


def resolve_checkpoint(source: str, *, allow_patterns=None) -> Path:
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    patterns = allow_patterns or ["config.json", "model.safetensors.index.json", "model*.safetensors"]
    return Path(snapshot_download(
        repo_id=source,
        allow_patterns=patterns,
    ))


def _read_shard_plan(directory: Path):
    index_path = directory / "model.safetensors.index.json"
    weight_map = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values())) if weight_map else ["model.safetensors"]
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard name: {shard}")
    return weight_map, shards


def _checkpoint_targets(model):
    params = model.state_dict(keep_vars=True)
    checkpoint_targets = dict(params)
    packed_parts = {}
    for name, module in model.named_modules():
        if isinstance(module, PackedQKVLinear):
            parent, _, _ = name.rpartition(".")
            for suffix in ("weight", "bias"):
                packed_name = f"{name}.{suffix}"
                if packed_name not in params:
                    continue
                parts = [f"{parent}.{part}_proj.{suffix}" for part in ("q", "k", "v")]
                packed_parts[packed_name] = parts
                checkpoint_targets.update(zip(parts, params[packed_name].split(module.widths, dim=0)))
    return params, checkpoint_targets, packed_parts


def _target_dtype(model, params: dict) -> torch.dtype:
    for tensor in params.values():
        if tensor.is_floating_point():
            return tensor.dtype
    dtype_name = getattr(model.config, "torch_dtype", None)
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype_name, torch.float32)


def _apply_tensors_to_model(model, tensor_stream: Iterable[tuple[str, torch.Tensor]]) -> None:
    params, checkpoint_targets, packed_parts = _checkpoint_targets(model)
    has_head = "lm_head.weight" in params
    tied = has_head and model.config.tie_word_embeddings
    loaded = set()

    for name, tensor in tensor_stream:
        if not has_head and name == "lm_head.weight":
            continue
        target = name if has_head else name.removeprefix("model.")
        if target not in checkpoint_targets:
            raise ValueError(f"unexpected checkpoint weight: {name}")
        if tensor.shape != checkpoint_targets[target].shape:
            raise ValueError(f"checkpoint shape mismatch for {name}")
        if tied and target == "lm_head.weight":
            target = "model.embed_tokens.weight"
        if target not in loaded or name == "model.embed_tokens.weight":
            checkpoint_targets[target].copy_(tensor)
        loaded.add(target)

    missing = params.keys() - loaded
    for packed_name, parts in packed_parts.items():
        if packed_name in loaded and loaded.intersection(parts):
            raise ValueError(f"checkpoint mixes packed and separate tensors for {packed_name}")
        if packed_name not in loaded:
            missing.remove(packed_name)
            missing.update(set(parts) - loaded)
    if tied and "model.embed_tokens.weight" in loaded:
        missing.discard("lm_head.weight")
    if missing:
        raise ValueError(f"missing checkpoint weights: {', '.join(sorted(missing))}")


def _load_all_raw_tensors(directory: Path) -> dict[str, torch.Tensor]:
    weight_map, shards = _read_shard_plan(directory)
    raw = {}
    for shard in shards:
        with safe_open(directory / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name in raw or (weight_map is not None and weight_map.get(name) != shard):
                    raise ValueError(f"unexpected or duplicate weight in {shard}: {name}")
                raw[name] = tensors.get_tensor(name)
    if weight_map is not None and raw.keys() != weight_map.keys():
        raise ValueError("checkpoint shards do not match the weights listed in the index")
    return raw


def _consume_aux_scales(raw: dict[str, torch.Tensor], dense: dict[str, torch.Tensor]) -> None:
    linear_suffixes = (".activation_scale", ".input_scale", ".input_scale_inv", ".weight_scale_2")
    kv_suffixes = (".k_scale", ".v_scale", ".kv_scale")
    kv_proj_leaves = ("k_proj", "v_proj", "qkv_proj", "kv_proj")
    for key in list(raw):
        matched = False
        for suffix in linear_suffixes:
            if key.endswith(suffix):
                prefix = key[: -len(suffix)]
                if f"{prefix}.weight" in raw or f"{prefix}.weight" in dense or f"{prefix}.qweight" in raw:
                    raw.pop(key, None)
                matched = True
                break
        if matched:
            continue
        for suffix in kv_suffixes:
            if key.endswith(suffix):
                attn_prefix = key[: -len(suffix)]
                has_attn_sibling = any(
                    f"{attn_prefix}.{proj}.{w}" in raw or f"{attn_prefix}.{proj}.{w}" in dense
                    for proj in ("q_proj", "k_proj", "v_proj", "qkv_proj", "o_proj")
                    for w in ("weight", "qweight")
                )
                has_kv_proj = attn_prefix.rsplit(".", 1)[-1] in kv_proj_leaves and (
                    f"{attn_prefix}.weight" in raw
                    or f"{attn_prefix}.weight" in dense
                    or f"{attn_prefix}.qweight" in raw
                )
                if has_attn_sibling or has_kv_proj:
                    raw.pop(key, None)
                break


def _dequantize_checkpoint_tensors(
    raw: dict[str, torch.Tensor],
    quant_config: dict,
    quant_format: str,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    dense: dict[str, torch.Tensor] = {}
    fp8_dtypes = tuple(
        dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
        if dt is not None
    )

    if quant_format == "fp8":
        block_size = None
        wb = quant_config.get("weight_block_size")
        if isinstance(wb, (list, tuple)) and len(wb) == 2:
            block_size = (int(wb[0]), int(wb[1]))
        for key in list(raw):
            if key not in raw or not key.endswith(".weight"):
                continue
            prefix = key[: -len(".weight")]
            scale_key = (
                f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in raw
                else f"{prefix}.weight_scale" if f"{prefix}.weight_scale" in raw
                else None
            )
            if scale_key is None:
                if (fp8_dtypes and raw[key].dtype in fp8_dtypes) or raw[key].dtype == torch.uint8:
                    raise ValueError(f"missing FP8 weight scale for {key}")
                continue
            weight = raw.pop(key)
            scale = raw.pop(scale_key)
            dense[key] = dequantize_fp8_tensor(weight, scale, dtype, block_size=block_size)

    elif quant_format == "awq":
        group_size = quant_config["group_size"]
        for key in list(raw):
            if key not in raw or not key.endswith(".qweight"):
                continue
            prefix = key[: -len(".qweight")]
            z_key, s_key = f"{prefix}.qzeros", f"{prefix}.scales"
            if z_key not in raw or s_key not in raw:
                raise ValueError(f"incomplete AWQ tensors for {prefix}")
            dense[f"{prefix}.weight"] = dequantize_awq_w4(
                raw.pop(key), raw.pop(z_key), raw.pop(s_key), group_size=group_size, dtype=dtype
            )

    elif quant_format == "gptq":
        group_size = quant_config["group_size"]
        zero_offset = 0 if quant_config.get("checkpoint_format") == "gptq_v2" else 1
        for key in list(raw):
            if key not in raw or not key.endswith(".qweight"):
                continue
            prefix = key[: -len(".qweight")]
            z_key, s_key = f"{prefix}.qzeros", f"{prefix}.scales"
            if z_key not in raw or s_key not in raw:
                raise ValueError(f"incomplete GPTQ tensors for {prefix}")
            g_key = f"{prefix}.g_idx"
            g_idx = raw.pop(g_key, None)
            dense[f"{prefix}.weight"] = dequantize_gptq_w4(
                raw.pop(key), raw.pop(z_key), raw.pop(s_key), g_idx,
                group_size=group_size, zero_offset=zero_offset, dtype=dtype,
            )

    elif quant_format == "modelopt_nvfp4":
        for key in list(raw):
            if key not in raw or not key.endswith(".weight"):
                continue
            prefix = key[: -len(".weight")]
            scale_key = f"{prefix}.weight_scale"
            if scale_key not in raw:
                if raw[key].dtype == torch.uint8:
                    raise ValueError(f"incomplete ModelOpt NVFP4 scales for {prefix}")
                continue
            amax_key = f"{prefix}.weight_amax"
            denom_key = f"{prefix}.weight_outer_scale_denominator"
            scale2_key = f"{prefix}.weight_scale_2"
            if amax_key in raw:
                outer = raw.pop(amax_key)
                denom = raw.pop(denom_key, None)
                raw.pop(scale2_key, None)
            elif scale2_key in raw:
                outer = raw.pop(scale2_key)
                denom = None
            else:
                raise ValueError(f"incomplete ModelOpt NVFP4 scales for {prefix}")
            dense[key] = dequantize_modelopt_nvfp4(
                raw.pop(key), raw.pop(scale_key), outer, denom, dtype=dtype
            )

    elif quant_format == "modelopt_mxfp8":
        for key in list(raw):
            if key not in raw or not key.endswith(".weight"):
                continue
            prefix = key[: -len(".weight")]
            scale_key = f"{prefix}.weight_scale"
            if scale_key not in raw:
                if (fp8_dtypes and raw[key].dtype in fp8_dtypes) or raw[key].dtype == torch.uint8:
                    raise ValueError(f"missing MXFP8 weight scale for {key}")
                continue
            dense[key] = dequantize_modelopt_mxfp8(
                raw.pop(key), raw.pop(scale_key), dtype=dtype
            )

    _consume_aux_scales(raw, dense)
    for key in list(raw):
        dense[key] = raw.pop(key)
    return dense


@torch.no_grad()
def load_weights(model, directory: Path) -> None:
    custom_loader = getattr(model, "load_checkpoint_weights", None)
    if callable(custom_loader):
        custom_loader(directory)
        return

    quant_config = getattr(model.config, "quantization_config", None)
    quant_format = validate_quantization_config(quant_config)
    if quant_format is not None:
        raw = _load_all_raw_tensors(directory)
        dtype = _target_dtype(model, model.state_dict(keep_vars=True))
        dense = _dequantize_checkpoint_tensors(raw, quant_config, quant_format, dtype)
        _apply_tensors_to_model(model, dense.items())
        return

    weight_map, shards = _read_shard_plan(directory)
    checkpoint_keys = set()

    def iter_tensors():
        for shard in shards:
            with safe_open(directory / shard, framework="pt", device="cpu") as tensors:
                for name in tensors.keys():
                    if name in checkpoint_keys or (weight_map is not None and weight_map.get(name) != shard):
                        raise ValueError(f"unexpected or duplicate weight in {shard}: {name}")
                    checkpoint_keys.add(name)
                    yield name, tensors.get_tensor(name)
        if weight_map is not None and checkpoint_keys != weight_map.keys():
            raise ValueError("checkpoint shards do not match the weights listed in the index")

    _apply_tensors_to_model(model, iter_tensors())
