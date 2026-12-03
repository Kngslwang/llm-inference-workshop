"""Native Apple Silicon MLX inference backend for LLM Inference Workshop."""

from dataclasses import dataclass, field
from itertools import accumulate, count
import json
import math
from pathlib import Path
from typing import Optional

from .attention import AttentionBackend, QKVProjection
from .kv_cache import KVCacheAllocation
from .parallelism import ParallelismStrategy
from .parallelism.runtime import MLX_DEVICE, resolve_target_device
from .prefix import PrefixStrategy
from .prefix.reuse import HashPrefixCache, NoPrefixCache, RadixPrefixCache
from .scheduler.batching import BatchScheduler
from ..models.checkpoint import resolve_checkpoint
from ..models.config import ModelConfig
from ..models.registry import SUPPORTED_MLX_MODEL_TYPES
from ..utils.tokenizer import load_tokenizer
SUPPORTED_MLX_SCHEDULERS = ("static", "continuous", "cache-aware")
SUPPORTED_MLX_PREFIXES = ("none", "apc", "radix")
SUPPORTED_MLX_ATTENTIONS = ("standard", "sdpa")
SUPPORTED_MLX_INPUT_LAYOUTS = ("dense", "packed")
SUPPORTED_MLX_QKV = ("separate", "packed")
SUPPORTED_MLX_ROPE = ("standard", "cached")
SUPPORTED_MLX_MLP = ("separate", "packed")


def validate_mlx_options(options, *, model_type: Optional[str] = None) -> None:
    """Enforce the locked LLM Inference Workshop option matrix supported by Apple MLX."""
    if model_type is not None and model_type not in SUPPORTED_MLX_MODEL_TYPES:
        raise ValueError(f"MLX backend supports {', '.join(SUPPORTED_MLX_MODEL_TYPES)}, got {model_type}")
    scheduler = getattr(options.scheduler, "value", options.scheduler)
    kv_cache = getattr(options.kv_cache, "value", options.kv_cache)
    prefix = getattr(options.prefix, "value", options.prefix)
    attention = getattr(options.attention, "value", options.attention)
    graph_scope = getattr(options.graph_scope, "value", options.graph_scope)
    parallelism = getattr(options.parallelism, "value", options.parallelism)
    decoding = getattr(options.decoding, "value", options.decoding)
    qkv_projection = QKVProjection(options.qkv_projection).value
    quant = options.compression

    if scheduler not in SUPPORTED_MLX_SCHEDULERS:
        raise ValueError(f"MLX does not support scheduler={scheduler}")
    if kv_cache != KVCacheAllocation.CONTIGUOUS.value:
        raise ValueError("MLX requires contiguous KV cache allocation")
    if prefix not in SUPPORTED_MLX_PREFIXES:
        raise ValueError(f"MLX does not support prefix={prefix}")
    if attention not in SUPPORTED_MLX_ATTENTIONS:
        raise ValueError("MLX supports standard or sdpa attention only")
    if graph_scope != "decoder":
        raise ValueError("MLX supports decoder graph_scope only")
    if parallelism != ParallelismStrategy.SINGLE_GPU.value:
        raise ValueError("MLX supports single-gpu execution only")
    if decoding != "normal":
        raise ValueError("MLX supports normal greedy decoding only")
    if quant.weight_quantization is not None or quant.kv_cache_quantization is not None:
        raise ValueError("MLX does not support runtime weight or KV compression")
    if quant.prefill_compression is not None:
        raise ValueError("MLX does not support prefill compression")
    if options.input_layout not in SUPPORTED_MLX_INPUT_LAYOUTS:
        raise ValueError(f"MLX does not support input_layout={options.input_layout}")
    if options.embedding != "dense":
        raise ValueError("MLX requires dense token embedding")
    if qkv_projection not in SUPPORTED_MLX_QKV:
        raise ValueError("MLX supports separate or packed qkv_projection only")
    if options.rope not in SUPPORTED_MLX_ROPE:
        raise ValueError("MLX supports standard or cached rope only")
    if options.output_projection != "dense":
        raise ValueError("MLX requires dense output_projection")
    if options.rms_norm != "eager":
        raise ValueError("MLX requires eager rms_norm")
    if options.residual_norm != "separate":
        raise ValueError("MLX requires separate residual_norm")
    if options.mlp not in SUPPORTED_MLX_MLP:
        raise ValueError("MLX supports separate or packed mlp only")
    if options.lm_head != "dense":
        raise ValueError("MLX requires dense lm_head")


def _mx_dtype_from_config(mx, config: ModelConfig):
    dtype = config.torch_dtype
    if dtype == "bfloat16":
        return mx.bfloat16
    if dtype == "float16":
        return mx.float16
    if dtype in ("float32", None):
        return mx.float32
    raise ValueError(f"unsupported checkpoint dtype: {dtype}")


class MLXKVCache:
    """Per-request MLX KV storage with capacity-doubling buffers and CoW fork."""

    def __init__(self):
        self._buffers: dict[int, tuple] = {}
        self._lengths: dict[int, int] = {}
        self._shared: set[int] = set()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._lengths.get(layer_idx, 0)

    def get_logical_length(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def update(self, key, value, layer_idx: int):
        import mlx.core as mx

        count = int(key.shape[-2])
        past = self._lengths.get(layer_idx, 0)
        if count == 0:
            if layer_idx in self._buffers and past > 0:
                buf_k, buf_v = self._buffers[layer_idx]
                return buf_k[:, :, :past, :], buf_v[:, :, :past, :]
            return key, value
        end = past + count
        buf = self._buffers.get(layer_idx)
        shape_ok = (
            buf is not None
            and tuple(buf[0].shape[:-2]) == tuple(key.shape[:-2])
            and int(buf[0].shape[-1]) == int(key.shape[-1])
            and buf[0].dtype == key.dtype
        )
        can_reuse = (
            layer_idx not in self._shared
            and shape_ok
            and end <= int(buf[0].shape[-2])
        )
        if can_reuse:
            buf_k, buf_v = buf
        else:
            prev_cap = int(buf[0].shape[-2]) if shape_ok else 0
            target_cap = prev_cap * 2 if end > prev_cap else prev_cap
            capacity = max(end, target_cap, 64)
            buf_shape = (*key.shape[:-2], capacity, int(key.shape[-1]))
            buf_k = mx.zeros(buf_shape, dtype=key.dtype)
            buf_v = mx.zeros(buf_shape, dtype=value.dtype)
            if buf is not None and past > 0:
                buf_k[:, :, :past, :] = buf[0][:, :, :past, :]
                buf_v[:, :, :past, :] = buf[1][:, :, :past, :]
            self._buffers[layer_idx] = (buf_k, buf_v)
            self._shared.discard(layer_idx)
        buf_k[:, :, past:end, :] = key
        buf_v[:, :, past:end, :] = value
        self._lengths[layer_idx] = end
        return buf_k[:, :, :end, :], buf_v[:, :, :end, :]

    def truncate(self, length: int) -> None:
        if length < 0 or any(length > stored for stored in self._lengths.values()):
            raise ValueError("cache length must be within the stored sequence")
        if not self._lengths and length:
            raise ValueError("cannot extend an empty cache")
        if length == 0:
            self.close()
        else:
            self._lengths = dict.fromkeys(self._lengths, length)

    def fork(self, length: int):
        child = MLXKVCache()
        child._buffers = dict(self._buffers)
        child._lengths = dict(self._lengths)
        child.truncate(length)
        if length > 0:
            shared = set(child._buffers.keys())
            self._shared.update(shared)
            child._shared.update(shared)
        return child

    def close(self) -> None:
        self._buffers.clear()
        self._lengths.clear()
        self._shared.clear()


class MLXRMSNorm:
    def __init__(self, width: int, eps: float, dtype):
        import mlx.core as mx

        self.weight = mx.ones((width,), dtype=dtype)
        self.eps = eps

    def __call__(self, hidden):
        import mlx.core as mx

        return mx.fast.rms_norm(hidden, self.weight, self.eps)


class MLXRoPE:
    def __init__(self, config: ModelConfig):
        import mlx.core as mx

        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.theta = float(config.rope_theta)
        self.scaling = config.rope_scaling or {}
        self.rope_type = self.scaling.get("rope_type", self.scaling.get("type", "default"))
        if self.rope_type not in {"default", "llama3", "linear"}:
            raise ValueError(f"Unsupported RoPE type: {self.rope_type}")
        self.rope_scale = 1.0 / float(self.scaling["factor"]) if self.rope_type == "linear" else 1.0
        self.frequencies = None
        if self.rope_type == "llama3":
            pair_indices = mx.arange(0, self.head_dim, 2, dtype=mx.float32)
            frequencies = self.theta ** (-pair_indices / self.head_dim)
            factor = float(self.scaling["factor"])
            low = float(self.scaling["low_freq_factor"])
            high = float(self.scaling["high_freq_factor"])
            cycles = frequencies * (float(self.scaling["original_max_position_embeddings"]) / math.tau)
            blend = mx.clip((cycles - low) / (high - low), 0.0, 1.0)
            self.frequencies = frequencies * (blend + (1.0 - blend) / factor)

    def __call__(self, tensor, offset: int):
        import mlx.core as mx

        if self.rope_type in ("default", "linear"):
            return mx.fast.rope(
                tensor, self.head_dim, traditional=False, base=self.theta, scale=self.rope_scale, offset=offset,
            )
        seq_len = int(tensor.shape[-2])
        positions = mx.arange(offset, offset + seq_len, dtype=mx.float32)[:, None]
        angles = positions * self.frequencies[None, :]
        angles = mx.concatenate([angles, angles], axis=-1)
        cos = mx.cos(angles).astype(tensor.dtype)[None, None, :, :]
        sin = mx.sin(angles).astype(tensor.dtype)[None, None, :, :]
        half = self.head_dim // 2
        left, right = tensor[..., :half], tensor[..., half:]
        rotated = mx.concatenate([-right, left], axis=-1)
        return tensor * cos + rotated * sin


class MLXLinear:
    def __init__(self, in_features: int, out_features: int, *, bias: bool, dtype):
        import mlx.core as mx

        self.weight = mx.zeros((out_features, in_features), dtype=dtype)
        self.bias = mx.zeros((out_features,), dtype=dtype) if bias else None

    def __call__(self, x):
        import mlx.core as mx

        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class MLXGatedMLP:
    def __init__(self, config: ModelConfig, *, packed: bool, bias: bool, dtype):
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported gated MLP activation: {config.hidden_act}")
        self.packed = packed
        if packed:
            self.gate_up_proj = MLXLinear(config.hidden_size, 2 * config.intermediate_size, bias=bias, dtype=dtype)
        else:
            self.gate_proj = MLXLinear(config.hidden_size, config.intermediate_size, bias=bias, dtype=dtype)
            self.up_proj = MLXLinear(config.hidden_size, config.intermediate_size, bias=bias, dtype=dtype)
        self.down_proj = MLXLinear(config.intermediate_size, config.hidden_size, bias=bias, dtype=dtype)

    def __call__(self, hidden):
        import mlx.core as mx
        import mlx.nn as nn

        if self.packed:
            gate, up = mx.split(self.gate_up_proj(hidden), 2, axis=-1)
        else:
            gate, up = self.gate_proj(hidden), self.up_proj(hidden)
        return self.down_proj(nn.silu(gate) * up)


class MLXAttention:
    def __init__(self, config: ModelConfig, layer_idx: int, *, normalize_qk: bool, packed_qkv: bool, dtype):
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.scale = self.head_dim ** -0.5
        self.packed_qkv = packed_qkv
        self.query_width = self.num_heads * self.head_dim
        self.kv_width = self.num_kv_heads * self.head_dim
        is_qwen2 = config.model_type == "qwen2"
        is_mistral = config.model_type == "mistral"
        qkv_bias = True if is_qwen2 else bool(config.attention_bias)
        o_proj_bias = False if is_qwen2 else bool(config.attention_bias)
        self.sliding_window = None
        if is_mistral:
            self.sliding_window = config.sliding_window
        elif is_qwen2 and config.use_sliding_window and config.sliding_window is not None:
            min_layer = 0 if config.max_window_layers is None else config.max_window_layers
            if layer_idx >= min_layer:
                self.sliding_window = config.sliding_window
        if packed_qkv:
            self.qkv_proj = MLXLinear(
                config.hidden_size, self.query_width + 2 * self.kv_width,
                bias=qkv_bias, dtype=dtype,
            )
        else:
            self.q_proj = MLXLinear(config.hidden_size, self.query_width, bias=qkv_bias, dtype=dtype)
            self.k_proj = MLXLinear(config.hidden_size, self.kv_width, bias=qkv_bias, dtype=dtype)
            self.v_proj = MLXLinear(config.hidden_size, self.kv_width, bias=qkv_bias, dtype=dtype)
        self.o_proj = MLXLinear(self.query_width, config.hidden_size, bias=o_proj_bias, dtype=dtype)
        self.q_norm = MLXRMSNorm(self.head_dim, config.rms_norm_eps, dtype) if normalize_qk else None
        self.k_norm = MLXRMSNorm(self.head_dim, config.rms_norm_eps, dtype) if normalize_qk else None

    def project_qkv(self, hidden):
        import mlx.core as mx

        batch, seq_len, _ = hidden.shape
        if self.packed_qkv:
            qkv = self.qkv_proj(hidden)
            q, k, v = mx.split(qkv, [self.query_width, self.query_width + self.kv_width], axis=-1)
        else:
            q = self.q_proj(hidden)
            k = self.k_proj(hidden)
            v = self.v_proj(hidden)
        q = q.reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


class MLXDecoderLayer:
    def __init__(self, config: ModelConfig, layer_idx: int, *, normalize_qk: bool,
                 packed_qkv: bool, packed_mlp: bool, mlp_bias: bool, dtype):
        self.self_attn = MLXAttention(
            config, layer_idx, normalize_qk=normalize_qk, packed_qkv=packed_qkv, dtype=dtype,
        )
        self.mlp = MLXGatedMLP(config, packed=packed_mlp, bias=mlp_bias, dtype=dtype)
        self.input_layernorm = MLXRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = MLXRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)


class MLXCausalLM:
    def __init__(self, config: ModelConfig, options, dtype):
        import mlx.core as mx

        self.config = config
        self.dtype = dtype
        self.pipeline_devices = ()
        normalize_qk = config.model_type == "qwen3"
        mlp_bias = bool(config.mlp_bias) if config.model_type == "llama" else False
        packed_qkv = QKVProjection(options.qkv_projection) is QKVProjection.PACKED
        packed_mlp = options.mlp == "packed"

        self.embed_tokens = mx.zeros((config.vocab_size, config.hidden_size), dtype=dtype)
        self.layers = [
            MLXDecoderLayer(
                config, layer_idx, normalize_qk=normalize_qk,
                packed_qkv=packed_qkv, packed_mlp=packed_mlp, mlp_bias=mlp_bias, dtype=dtype,
            )
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.norm = MLXRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.rotary_emb = MLXRoPE(config)
        self.lm_head = None if config.tie_word_embeddings else mx.zeros(
            (config.vocab_size, config.hidden_size), dtype=dtype,
        )

    def embed(self, input_ids):
        return self.embed_tokens[input_ids]

    def compute_logits(self, hidden):
        weight = self.embed_tokens if self.lm_head is None else self.lm_head
        return hidden @ weight.T


def _load_mlx_weights(model: MLXCausalLM, directory: Path, options) -> None:
    import mlx.core as mx

    index_path = directory / "model.safetensors.index.json"
    weight_map = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values())) if weight_map else ["model.safetensors"]

    tensors = {}
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard name: {shard}")
        loaded = mx.load(str(directory / shard))
        for name, array in loaded.items():
            if name in tensors or (weight_map is not None and weight_map.get(name) != shard):
                raise ValueError(f"unexpected or duplicate weight in {shard}: {name}")
            tensors[name] = array

    if weight_map is not None and set(tensors) != set(weight_map):
        raise ValueError("checkpoint shards do not match the weights listed in the index")

    dtype = model.dtype

    def take(name: str):
        if name not in tensors:
            raise ValueError(f"missing checkpoint weight: {name}")
        return tensors.pop(name).astype(dtype)

    model.embed_tokens = take("model.embed_tokens.weight")
    if model.config.tie_word_embeddings:
        tensors.pop("lm_head.weight", None)
    else:
        model.lm_head = take("lm_head.weight")
    model.norm.weight = take("model.norm.weight")

    packed_qkv = QKVProjection(options.qkv_projection) is QKVProjection.PACKED
    packed_mlp = options.mlp == "packed"
    for idx, layer in enumerate(model.layers):
        prefix = f"model.layers.{idx}"
        layer.input_layernorm.weight = take(f"{prefix}.input_layernorm.weight")
        layer.post_attention_layernorm.weight = take(f"{prefix}.post_attention_layernorm.weight")

        attn = layer.self_attn
        if packed_qkv:
            if f"{prefix}.self_attn.qkv_proj.weight" in tensors:
                attn.qkv_proj.weight = take(f"{prefix}.self_attn.qkv_proj.weight")
            else:
                attn.qkv_proj.weight = mx.concatenate([
                    take(f"{prefix}.self_attn.q_proj.weight"),
                    take(f"{prefix}.self_attn.k_proj.weight"),
                    take(f"{prefix}.self_attn.v_proj.weight"),
                ], axis=0)
            if attn.qkv_proj.bias is not None:
                if f"{prefix}.self_attn.qkv_proj.bias" in tensors:
                    attn.qkv_proj.bias = take(f"{prefix}.self_attn.qkv_proj.bias")
                else:
                    attn.qkv_proj.bias = mx.concatenate([
                        take(f"{prefix}.self_attn.q_proj.bias"),
                        take(f"{prefix}.self_attn.k_proj.bias"),
                        take(f"{prefix}.self_attn.v_proj.bias"),
                    ], axis=0)
        else:
            attn.q_proj.weight = take(f"{prefix}.self_attn.q_proj.weight")
            attn.k_proj.weight = take(f"{prefix}.self_attn.k_proj.weight")
            attn.v_proj.weight = take(f"{prefix}.self_attn.v_proj.weight")
            if attn.q_proj.bias is not None:
                attn.q_proj.bias = take(f"{prefix}.self_attn.q_proj.bias")
                attn.k_proj.bias = take(f"{prefix}.self_attn.k_proj.bias")
                attn.v_proj.bias = take(f"{prefix}.self_attn.v_proj.bias")

        attn.o_proj.weight = take(f"{prefix}.self_attn.o_proj.weight")
        if attn.o_proj.bias is not None:
            attn.o_proj.bias = take(f"{prefix}.self_attn.o_proj.bias")
        if attn.q_norm is not None:
            attn.q_norm.weight = take(f"{prefix}.self_attn.q_norm.weight")
        if attn.k_norm is not None:
            attn.k_norm.weight = take(f"{prefix}.self_attn.k_norm.weight")

        mlp = layer.mlp
        if packed_mlp:
            mlp.gate_up_proj.weight = mx.concatenate([
                take(f"{prefix}.mlp.gate_proj.weight"),
                take(f"{prefix}.mlp.up_proj.weight"),
            ], axis=0)
            if mlp.gate_up_proj.bias is not None:
                mlp.gate_up_proj.bias = mx.concatenate([
                    take(f"{prefix}.mlp.gate_proj.bias"),
                    take(f"{prefix}.mlp.up_proj.bias"),
                ], axis=0)
        else:
            mlp.gate_proj.weight = take(f"{prefix}.mlp.gate_proj.weight")
            mlp.up_proj.weight = take(f"{prefix}.mlp.up_proj.weight")
            if mlp.gate_proj.bias is not None:
                mlp.gate_proj.bias = take(f"{prefix}.mlp.gate_proj.bias")
                mlp.up_proj.bias = take(f"{prefix}.mlp.up_proj.bias")
        mlp.down_proj.weight = take(f"{prefix}.mlp.down_proj.weight")
        if mlp.down_proj.bias is not None:
            mlp.down_proj.bias = take(f"{prefix}.mlp.down_proj.bias")

    if tensors:
        raise ValueError(f"unexpected checkpoint weights: {', '.join(sorted(tensors))}")

    arrays = [model.embed_tokens, model.norm.weight]
    if model.lm_head is not None:
        arrays.append(model.lm_head)
    for layer in model.layers:
        arrays.extend((layer.input_layernorm.weight, layer.post_attention_layernorm.weight))
        attn = layer.self_attn
        if packed_qkv:
            arrays.append(attn.qkv_proj.weight)
            if attn.qkv_proj.bias is not None:
                arrays.append(attn.qkv_proj.bias)
        else:
            arrays.extend((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight))
            if attn.q_proj.bias is not None:
                arrays.extend((attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias))
        arrays.append(attn.o_proj.weight)
        if attn.o_proj.bias is not None:
            arrays.append(attn.o_proj.bias)
        if attn.q_norm is not None:
            arrays.append(attn.q_norm.weight)
        if attn.k_norm is not None:
            arrays.append(attn.k_norm.weight)
        mlp = layer.mlp
        if packed_mlp:
            arrays.append(mlp.gate_up_proj.weight)
            if mlp.gate_up_proj.bias is not None:
                arrays.append(mlp.gate_up_proj.bias)
        else:
            arrays.extend((mlp.gate_proj.weight, mlp.up_proj.weight))
            if mlp.gate_proj.bias is not None:
                arrays.extend((mlp.gate_proj.bias, mlp.up_proj.bias))
        arrays.append(mlp.down_proj.weight)
        if mlp.down_proj.bias is not None:
            arrays.append(mlp.down_proj.bias)
    mx.eval(*arrays)


@dataclass
class MLXRequest:
    id: int
    prompt: tuple[int, ...]
    tokens: list[int]
    limit: int
    reservation: int
    ignore_eos: bool = False
    cache: object = None
    prefilled: int = 0
    reused: int = 0
    output: list[int] = field(default_factory=list)


@dataclass
class _PendingDecode:
    req_ids: tuple[int, ...]
    base_lengths: dict[int, int]
    chosen: object


def _normalize_token_list(tokens) -> list[int]:
    if hasattr(tokens, "tolist") and hasattr(tokens, "ndim"):
        ndim = int(tokens.ndim)
        raw = tokens.tolist()
        if ndim == 2:
            if len(raw) != 1:
                raise ValueError("submit_tokens expects one row of integer token IDs")
            raw = raw[0]
        elif ndim != 1:
            raise ValueError("submit_tokens expects one row of integer token IDs")
        values = [int(item) for item in raw]
    elif isinstance(tokens, (list, tuple)):
        if tokens and isinstance(tokens[0], (list, tuple)):
            if len(tokens) != 1:
                raise ValueError("submit_tokens expects one row of integer token IDs")
            raw = tokens[0]
        else:
            raw = tokens
        values = [int(item) for item in raw]
    else:
        raise ValueError("submit_tokens expects one row of integer token IDs")
    if not values:
        raise ValueError("the prompt did not produce any tokens")
    return values


class MLXInferenceEngine:
    """Step-driven Apple MLX inference engine matching LLM Inference Workshop's InferenceEngine API."""

    def __init__(self, model: MLXCausalLM, tokenizer, options, device=MLX_DEVICE):
        self.model = model
        self.tokenizer = tokenizer
        self.options = options
        self.device = device
        validate_mlx_options(options, model_type=model.config.model_type)
        if options.max_sequence_tokens is not None and options.max_sequence_tokens > model.config.max_position_embeddings:
            raise ValueError("max_sequence_tokens exceeds the checkpoint context length")
        self.distributed = False
        self.ids = count()
        self.pool = None
        if options.prefix == PrefixStrategy.APC:
            self.prefix = HashPrefixCache(options.prefix_cache_entries, options.page_size)
        elif options.prefix == PrefixStrategy.RADIX:
            self.prefix = RadixPrefixCache(options.prefix_cache_entries)
        else:
            self.prefix = NoPrefixCache()
        self.make_cache = MLXKVCache
        capacity = options.max_cache_pages * options.page_size
        self.scheduler = BatchScheduler(options.scheduler, options.max_batch_size, capacity)
        eos = model.config.eos_token_id
        self.stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        if tokenizer.eos_token_id is not None:
            self.stop_ids.add(tokenizer.eos_token_id)
        self._pending: Optional[_PendingDecode] = None

    @classmethod
    def validate(cls, options, device=MLX_DEVICE, *, model_type: Optional[str] = None):
        if getattr(device, "type", str(device)) != "mlx":
            raise ValueError("MLXInferenceEngine requires device='mlx'")
        validate_mlx_options(options, model_type=model_type)

    @classmethod
    def from_pretrained(cls, options, *, device=None, checkpoint=None, config=None, tokenizer=None):
        target = resolve_target_device("mlx" if device is None else device)
        if getattr(target, "type", None) != "mlx":
            raise ValueError("MLXInferenceEngine requires device='mlx'")
        validate_mlx_options(options)

        import mlx.core as mx

        checkpoint = Path(checkpoint) if checkpoint is not None else resolve_checkpoint(options.model_id)
        config = config if config is not None else ModelConfig.from_directory(checkpoint)
        validate_mlx_options(options, model_type=config.model_type)
        if config.quantization_config:
            raise ValueError("MLX backend requires unquantized SafeTensors checkpoints")
        if config.model_type == "qwen3" and config.use_sliding_window and config.sliding_window is not None:
            raise ValueError("LLM Inference Workshop Qwen3 currently supports full causal attention")

        dtype = _mx_dtype_from_config(mx, config)
        model = MLXCausalLM(config, options, dtype)
        _load_mlx_weights(model, checkpoint, options)
        tokenizer = tokenizer if tokenizer is not None else load_tokenizer(options.model_id)
        return cls(model, tokenizer, options, target)

    def submit(self, prompt: str, max_new_tokens: int) -> int:
        encoded = self.tokenizer(prompt)
        ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
        return self.submit_tokens(ids, max_new_tokens)

    def submit_tokens(self, tokens, max_new_tokens: int, *, ignore_eos: bool = False) -> int:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        token_list = _normalize_token_list(tokens)
        length = len(token_list) + max_new_tokens
        if length > self.model.config.max_position_embeddings:
            raise ValueError("prompt and requested completion exceed the model context length")
        if self.options.max_sequence_tokens is not None and length > self.options.max_sequence_tokens:
            raise ValueError("prompt and requested completion exceed max_sequence_tokens")
        request = MLXRequest(
            next(self.ids),
            tuple(token_list),
            token_list,
            max_new_tokens,
            length,
            ignore_eos=ignore_eos,
        )
        self.scheduler.enqueue(request)
        return request.id

    def _discard_pending(self) -> None:
        if self._pending is None:
            return
        import mlx.core as mx

        pending = self._pending
        self._pending = None
        mx.eval(pending.chosen)
        for req_id, base_len in pending.base_lengths.items():
            req = self.scheduler.active.get(req_id)
            if req is not None and req.cache is not None and req.cache.get_seq_length() > base_len:
                req.cache.truncate(base_len)

    def cancel(self, request_id: int) -> bool:
        if self._pending is not None and request_id in self._pending.base_lengths:
            self._discard_pending()
        request = self.scheduler.remove(request_id)
        if request is None:
            return False
        if request.cache is not None:
            request.cache.close()
        return True

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work

    def step(self):
        try:
            return self._step()
        except Exception:
            self._discard_pending()
            for request_id in tuple(self.scheduler.active):
                self.cancel(request_id)
            raise

    def _step(self):
        import mlx.core as mx
        from .runner import GenerationEvent

        if self._pending is not None and (
            self.scheduler.waiting
            or tuple(self.scheduler.active.keys()) != self._pending.req_ids
        ):
            self._discard_pending()

        if self._pending is not None:
            pending = self._pending
            self._pending = None
            decodes = [self.scheduler.active[req_id] for req_id in pending.req_ids]
            tasks = [(req, None, 0) for req in decodes]
            chosen_arr = pending.chosen
            if not self.scheduler.waiting and all(len(req.output) + 1 < req.limit for req in decodes):
                base_lengths = {req.id: req.cache.get_seq_length() for req in decodes}
                next_chosen = self._forward_decode_async(decodes, chosen_arr)
                mx.async_eval(next_chosen)
                self._pending = _PendingDecode(pending.req_ids, base_lengths, next_chosen)
            chosen = [int(item) for item in chosen_arr.tolist()]
        else:
            for request in self.scheduler.admit(self.prefix.hit_length):
                reused, cache = self.prefix.lookup(request.prompt)
                request.cache = cache if cache is not None else self.make_cache()
                request.prefilled = request.reused = reused
            if not self.scheduler.active:
                return []
            active = list(self.scheduler.active.values())
            decodes = [req for req in active if req.prefilled == len(req.prompt)]
            prefills = [req for req in active if req.prefilled < len(req.prompt)]
            budget = self.options.max_step_tokens - len(decodes)
            tasks = [(req, [req.output[-1]], 0) for req in decodes]
            for index, req in enumerate(prefills):
                keep = len(prefills) - index - 1
                count = min(budget - keep, self.options.prefill_chunk_size, len(req.prompt) - req.prefilled)
                tasks.append((req, req.tokens[req.prefilled:req.prefilled + count], count))
                budget -= count

            chosen_arr = self._forward_tasks_async(tasks)
            chosen = [int(item) for item in chosen_arr.tolist()]

        events = []
        for (req, _, consumed), token in zip(tasks, chosen):
            req.prefilled += consumed
            if req.prefilled < len(req.prompt):
                continue
            if consumed:
                self.prefix.remember(req.prompt, req.cache)
            stopped = not req.ignore_eos and token in self.stop_ids
            if not stopped:
                req.output.append(token)
            finished = stopped or len(req.output) == req.limit
            events.append(
                GenerationEvent(
                    req.id, None if stopped else token, finished, req.reused,
                    decode_steps=1 if consumed == 0 else 0,
                )
            )
            if finished:
                self._discard_pending()
                self.cancel(req.id)

        if self._pending is None and not self.scheduler.waiting and self.scheduler.active:
            remaining = list(self.scheduler.active.values())
            if all(req.prefilled == len(req.prompt) and len(req.output) < req.limit for req in remaining):
                base_lengths = {req.id: req.cache.get_seq_length() for req in remaining}
                next_ids = mx.array([req.output[-1] for req in remaining], dtype=mx.int32)
                next_chosen = self._forward_decode_async(remaining, next_ids)
                mx.async_eval(next_chosen)
                self._pending = _PendingDecode(
                    tuple(req.id for req in remaining), base_lengths, next_chosen,
                )
        return events

    def _forward_hidden_async(self, hidden, caches, lengths):
        import mlx.core as mx

        single = len(caches) == 1
        splits = len(caches) if all(length == 1 for length in lengths) else list(accumulate(lengths[:-1]))
        for layer_idx, layer in enumerate(self.model.layers):
            normed = layer.input_layernorm(hidden)
            q, k, v = layer.self_attn.project_qkv(normed)
            if single:
                q_parts, k_parts, v_parts = [q], [k], [v]
            else:
                q_parts = mx.split(q, splits, axis=2)
                k_parts = mx.split(k, splits, axis=2)
                v_parts = mx.split(v, splits, axis=2)

            attn_parts = []
            window = layer.self_attn.sliding_window
            for q_i, k_i, v_i, cache, seq_len in zip(q_parts, k_parts, v_parts, caches, lengths):
                offset = cache.get_seq_length(layer_idx)
                q_i = self.model.rotary_emb(q_i, offset)
                k_i = self.model.rotary_emb(k_i, offset)
                k_all, v_all = cache.update(k_i, v_i, layer_idx)
                if window is None:
                    mask = "causal" if seq_len > 1 else None
                else:
                    total_len = int(k_all.shape[-2])
                    past = total_len - seq_len
                    q_slots = mx.arange(past, total_len)[:, None]
                    k_slots = mx.arange(total_len)[None, :]
                    mask = (k_slots <= q_slots) & ((q_slots - k_slots) < window)
                attn_i = mx.fast.scaled_dot_product_attention(
                    q_i, k_all, v_all, scale=layer.self_attn.scale, mask=mask,
                )
                attn_parts.append(attn_i)

            attended = attn_parts[0] if single else mx.concatenate(attn_parts, axis=2)
            total_tokens = hidden.shape[1]
            attended = attended.transpose(0, 2, 1, 3).reshape(1, total_tokens, layer.self_attn.query_width)
            hidden = hidden + layer.self_attn.o_proj(attended)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        if all(length == 1 for length in lengths):
            last_hidden = hidden[0]
        else:
            last_indices = mx.array([end - 1 for end in accumulate(lengths)], dtype=mx.int32)
            last_hidden = hidden[0, last_indices, :]
        last_hidden = self.model.norm(last_hidden)
        logits = self.model.compute_logits(last_hidden)
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    def _forward_tasks_async(self, tasks):
        import mlx.core as mx

        lengths = [len(toks) for _, toks, _ in tasks]
        flat_tokens = [tok for _, toks, _ in tasks for tok in toks]
        input_ids = mx.array([flat_tokens], dtype=mx.int32)
        hidden = self.model.embed(input_ids)
        return self._forward_hidden_async(hidden, [req.cache for req, _, _ in tasks], lengths)

    def _forward_decode_async(self, decodes, token_ids_mx):
        hidden = self.model.embed(token_ids_mx[None])
        return self._forward_hidden_async(hidden, [req.cache for req in decodes], [1] * len(decodes))

    def _forward_tasks(self, tasks) -> list[int]:
        chosen = self._forward_tasks_async(tasks)
        return [int(item) for item in chosen.tolist()]

    def generate(self, prompts, max_new_tokens: int) -> list[str]:
        if self.has_work:
            raise RuntimeError("generate requires an idle engine; use step for queued work")
        outputs = {}
        try:
            for prompt in prompts:
                outputs[self.submit(prompt, max_new_tokens)] = []
            while self.has_work:
                for event in self.step():
                    if event.token_id is not None:
                        outputs[event.request_id].append(event.token_id)
        except Exception:
            for request_id in outputs:
                self.cancel(request_id)
            raise
        return [self.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in outputs.values()]

    def close(self) -> None:
        self._discard_pending()
        for request_id in (*self.scheduler.active, *self.scheduler.waiting):
            self.cancel(request_id)
        self.prefix.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
